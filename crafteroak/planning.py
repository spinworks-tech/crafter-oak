"""Option models and planning (#17): a manager that learns what each option
does and plans with it.

The manager is a Q-learner over the 16 options (semi-MDP double Q-learning
on the same observation, mask and reward as ``learned_manager``). The
*option model* predicts, for a manager observation and an option:

- whether the worker exits with success;
- and, for each of the two outcomes: the reward (achievements first
  unlocked), the duration in env steps, whether the life ends, and the
  manager's next observation.

Planning is Dyna-style. Real transitions teach the model and the value of
the option that was taken. The model then supplies a target for every
*other* option that could have started in the same real state: the
expectation over the two outcomes of ``r + gamma**duration * max Q(next)``.
With ``plan=False`` only the real transitions are used; that is the
ablation that separates the model from the change of learner.

Everything the model learns from is the agent's own play, and every env step
of that play counts toward the budget.
"""
from __future__ import annotations

import collections
import pickle
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .learned import _mlp, swap_workers
from .learned_manager import ITEMS, N_OPT, OBS_DIM, LearnedManager, ManagerNet, unlocked
from .workers import Game

MASK = slice(len(ITEMS) + N_OPT, len(ITEMS) + 2 * N_OPT)   # where ``manager_obs`` puts the mask
LOG_T = float(np.log(10_000))


class QNet(nn.Module):
    """Option values. ``logits`` are the log-probabilities of an
    epsilon-greedy choice, so ``LearnedManager`` can sample from this net
    exactly as it does from a policy net (``eps = 0``: greedy)."""

    def __init__(self, hidden: int = 256):
        super().__init__()
        self.q = _mlp(OBS_DIM, N_OPT, hidden)
        self.eps = 0.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.q(x)

    def logits(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        best = F.one_hot(self.q(x).masked_fill(~mask, -1e9).argmax(-1), N_OPT).float()
        p = (1 - self.eps) * best + self.eps * mask.float() / mask.sum(-1, keepdim=True)
        return p.clamp_min(1e-30).log().masked_fill(~mask, -1e9)

    def value(self, x: torch.Tensor) -> torch.Tensor:
        return self.q(x).max(-1).values


def load_net(path: str | Path) -> nn.Module:
    """A saved manager net of either kind."""
    state = torch.load(path)
    net = QNet() if any(k.startswith('q.') for k in state) else ManagerNet()
    net.load_state_dict(state)
    return net


class OptionModel(nn.Module):
    """One model for all options; the option is a one-hot input."""

    def __init__(self, hidden: int = 256):
        super().__init__()
        self.ok = _mlp(OBS_DIM + N_OPT, 1, hidden)
        # given the outcome: reward, log-duration, end of life, change in observation
        self.out = _mlp(OBS_DIM + N_OPT + 1, 3 + OBS_DIM, hidden)

    def p_ok(self, x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self.ok(torch.cat([x, a], -1)).squeeze(-1)   # logit

    def outcome(self, x: torch.Tensor, a: torch.Tensor, ok: torch.Tensor):
        """reward, duration fraction (of log 10,000 steps), end logit, next observation."""
        y = self.out(torch.cat([x, a, ok[..., None]], -1))
        return y[..., 0], y[..., 1], y[..., 2], x + y[..., 3:]

    def loss(self, b: dict) -> tuple[torch.Tensor, dict]:
        a = F.one_hot(b['action'], N_OPT).float()
        l_ok = F.binary_cross_entropy_with_logits(self.p_ok(b['obs'], a), b['ok'])
        r, d, end, nxt = self.outcome(b['obs'], a, b['ok'])
        l_r = F.mse_loss(r, b['reward'])
        l_d = F.mse_loss(d, torch.log(b['steps'].clamp_min(1)) / LOG_T)
        l_end = F.binary_cross_entropy_with_logits(end, b['end'])
        live = 1 - b['end']
        l_obs = (((nxt - b['next']) ** 2).mean(-1) * live).sum() / live.sum().clamp_min(1)
        return l_ok + l_r + l_d + l_end + 10 * l_obs, dict(
            m_ok=l_ok.item(), m_reward=l_r.item(), m_steps=l_d.item(), m_end=l_end.item(), m_obs=l_obs.item())

    @torch.no_grad()
    def backup(self, x: torch.Tensor, target: QNet, online: QNet, gamma: float) -> torch.Tensor:
        """Model target for every option from the states ``x``: (batch, options)."""
        n = len(x)
        xs = x[:, None, :].expand(n, N_OPT, OBS_DIM)
        a = torch.eye(N_OPT).expand(n, N_OPT, N_OPT)
        p = torch.sigmoid(self.p_ok(xs, a))
        total = torch.zeros(n, N_OPT)
        for ok, w in ((1.0, p), (0.0, 1 - p)):
            r, d, end, nxt = self.outcome(xs, a, torch.full((n, N_OPT), ok))
            nxt = nxt.clamp(0, 1)
            m = nxt[..., MASK] > 0.5
            m = m | ~m.any(-1, keepdim=True)   # no option predicted open: bootstrap over all
            pick = online(nxt).masked_fill(~m, -1e9).argmax(-1, keepdim=True)
            v = target(nxt).gather(-1, pick).squeeze(-1)
            disc = gamma ** torch.exp(d.clamp(0, 1) * LOG_T)
            total += w * (r.clamp_min(0) + disc * (1 - torch.sigmoid(end)) * v)
        return total


class PlanManager(LearnedManager):
    """``LearnedManager`` that also notes which loop turns were its own
    choices, to pair each choice with the worker's exit in the log."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.own: list[bool] = []

    def choose(self, g: Game) -> str | None:
        name = super().choose(g)
        self.own.append(name is not None)
        return name


def play_episode(net: QNet, g: Game, env, seed: int, workers=None) -> tuple[dict, dict]:
    """One life with ``net``. Returns the transitions (one per choice) and a summary."""
    g.attach(env)
    m = PlanManager(net, 'flat', seed=seed, record=True)
    if workers is not None:
        swap_workers(m, workers[0], workers[1], seed)
    log = m.play(g)
    cs = m.choices
    exits = [o for o, own in zip(log.options, m.own) if own]
    assert len(exits) == len(cs), (len(exits), len(cs))
    n = len(cs)
    obs = np.stack([c.obs for c in cs]) if n else np.zeros((0, OBS_DIM), np.float32)
    mask = np.stack([c.mask for c in cs]) if n else np.zeros((0, N_OPT), bool)
    ts = np.array([c.t for c in cs] + [g.t])
    sc = np.array([c.score for c in cs] + [unlocked(g)])
    end = np.zeros(n, np.float32)
    if n:
        end[-1] = 1.0   # death, the step limit or everything unlocked: all terminal, as in ``gae``
    tr = dict(obs=obs, mask=mask, action=np.array([c.action for c in cs], np.int64),
              reward=np.diff(sc).astype(np.float32), steps=np.diff(ts).astype(np.float32),
              ok=np.array([r == 'success' for _, r, _ in exits], np.float32), end=end,
              next=np.concatenate([obs[1:], np.zeros((min(n, 1), OBS_DIM), np.float32)]),
              next_mask=np.concatenate([mask[1:], np.ones((min(n, 1), N_OPT), bool)]))
    return tr, dict(length=log.length, score=log.score(), died=log.died, cause=log.cause, picks=dict(m.picks))


class Buffer:
    def __init__(self):
        self.d: dict[str, list] = collections.defaultdict(list)
        self.n = 0
        self._t: dict[str, torch.Tensor] | None = None

    def add(self, tr: dict) -> None:
        for k, v in tr.items():
            self.d[k].append(v)
        self.n += len(tr['action'])
        self._t = None

    def sample(self, size: int, rng: np.random.Generator) -> dict[str, torch.Tensor]:
        if self._t is None:
            self._t = {k: torch.from_numpy(np.concatenate(v)) for k, v in self.d.items()}
        i = torch.from_numpy(rng.integers(self.n, size=size))
        return {k: v[i] for k, v in self._t.items()}


def q_update(net: QNet, target: QNet, model: OptionModel | None, b: dict, gamma: float,
             plan_weight: float = 1.0) -> tuple[torch.Tensor, dict]:
    """Loss on one batch: the real transition for the option taken and, with
    a model, its target for every other option that was open."""
    q = net(b['obs'])
    with torch.no_grad():
        pick = net(b['next']).masked_fill(~b['next_mask'], -1e9).argmax(-1, keepdim=True)
        v = target(b['next']).gather(-1, pick).squeeze(-1)
        y = b['reward'] + gamma ** b['steps'] * (1 - b['end']) * v
    real = F.smooth_l1_loss(q.gather(-1, b['action'][:, None]).squeeze(-1), y)
    st = dict(q_real=real.item())
    if model is None:
        return real, st
    taken = F.one_hot(b['action'], N_OPT).bool()
    other = b['mask'] & ~taken
    ym = model.backup(b['obs'], target, net, gamma)
    imag = (F.smooth_l1_loss(q, ym, reduction='none') * other).sum() / other.sum().clamp_min(1)
    st['q_model'] = imag.item()
    return real + plan_weight * imag, st


def train(seed: int, pool: list[bytes], steps: int = 100_000, plan: bool = True, workers=None,
          gamma: float = 0.999, lr: float = 3e-4, batch: int = 128, updates_per_choice: float = 4.0,
          eps_end: float = 0.05, eps_steps: int = 50_000, tau: float = 0.01, plan_after: int = 5_000,
          log=None) -> tuple[QNet, OptionModel]:
    """Play and learn for ``steps`` env steps. ``log(record)`` is called once per life."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net, target, model = QNet(), QNet(), OptionModel()
    target.load_state_dict(net.state_dict())
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    mopt = torch.optim.Adam(model.parameters(), lr=lr)
    buf, g, used, owed, life = Buffer(), Game(None), 0, 0.0, 0
    while used < steps:
        net.eps = max(eps_end, 1 - (1 - eps_end) * used / eps_steps)
        env = pickle.loads(pool[int(rng.integers(len(pool)))])
        env._world.random = np.random.RandomState(int(rng.integers(2 ** 31 - 1)))
        tr, info = play_episode(net, g, env, int(rng.integers(2 ** 31 - 1)), workers)
        buf.add(tr)
        used += info['length']
        life += 1
        owed += updates_per_choice * len(tr['action'])
        st = collections.defaultdict(list)
        while owed >= 1 and buf.n >= batch:
            owed -= 1
            b = buf.sample(batch, rng)
            ml, ms = model.loss(b)
            mopt.zero_grad()
            ml.backward()
            mopt.step()
            loss, qs = q_update(net, target, model if plan and used >= plan_after else None, b, gamma)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 10.0)
            opt.step()
            with torch.no_grad():
                for p, pt in zip(net.parameters(), target.parameters()):
                    pt.lerp_(p, tau)
            for k, v in (ms | qs).items():
                st[k].append(v)
        if log is not None:
            log(dict(step=used, life=life, eps=round(net.eps, 3), choices=len(tr['action']), **info,
                     **{k: float(np.mean(v)) for k, v in st.items()}))
    net.eps = 0.0
    return net, model


@torch.no_grad()
def model_report(model: OptionModel, tr: dict) -> dict:
    """Held-out accuracy of the model, per option: predicted against observed."""
    from .manager import ORDER
    t = {k: torch.from_numpy(v) for k, v in tr.items()}
    a = F.one_hot(t['action'], N_OPT).float()
    p = torch.sigmoid(model.p_ok(t['obs'], a))
    r, d, end, _ = model.outcome(t['obs'], a, t['ok'])
    steps = torch.exp(d.clamp(0, 1) * LOG_T)
    out = {}
    for i, name in enumerate(ORDER):
        j = t['action'] == i
        if j.any():
            out[name] = dict(n=int(j.sum()), ok=float(t['ok'][j].mean()), ok_pred=float(p[j].mean()),
                             steps=float(t['steps'][j].mean()), steps_pred=float(steps[j].mean()),
                             reward=float(t['reward'][j].mean()), reward_pred=float(r[j].mean()),
                             end=float(t['end'][j].mean()), end_pred=float(torch.sigmoid(end[j]).mean()))
    return out
