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
from . import learned_manager as lm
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

    def __init__(self, hidden: int = 256, obs_dim: int = OBS_DIM, n_opt: int = N_OPT,
                 mask: slice | None = MASK):
        """``mask``: where the observation holds which options are open;
        None if every option is always open (#20)."""
        super().__init__()
        self.n_opt, self.mask = n_opt, mask
        self.veto = None   # #21: observations -> which options are open, in place of ``mask``
        self.ok = _mlp(obs_dim + n_opt, 1, hidden)
        # given the outcome: reward, log-duration, end of life, change in observation
        self.out = _mlp(obs_dim + n_opt + 1, 3 + obs_dim, hidden)

    def p_ok(self, x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self.ok(torch.cat([x, a], -1)).squeeze(-1)   # logit

    def outcome(self, x: torch.Tensor, a: torch.Tensor, ok: torch.Tensor):
        """reward, duration fraction (of log 10,000 steps), end logit, next observation."""
        y = self.out(torch.cat([x, a, ok[..., None]], -1))
        return y[..., 0], y[..., 1], y[..., 2], x + y[..., 3:]

    def loss(self, b: dict) -> tuple[torch.Tensor, dict]:
        a = F.one_hot(b['action'], self.n_opt).float()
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
              logp=np.array([c.logp for c in cs], np.float32),
              value=np.array([c.value for c in cs], np.float32),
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


# -- imagined lives for the PPO manager (#18) -------------------------------------------

def ppo_episode(tr: dict, gamma: float) -> dict:
    """A real life's transitions in the form ``learned_manager.update`` takes."""
    return dict(obs=tr['obs'], mask=tr['mask'], action=tr['action'], logp=tr['logp'], value=tr['value'],
                reward=tr['reward'], discount=(gamma ** tr['steps']).astype(np.float32))


@torch.no_grad()
def imagine(model: OptionModel, net: ManagerNet, obs: torch.Tensor, mask: torch.Tensor, horizon: int,
            gamma: float, gen: torch.Generator) -> list[dict]:
    """Roll the policy through the model from the real states ``obs`` for up
    to ``horizon`` choices. Success and the end of the life are sampled; the
    reward and duration are the model's means for that outcome. A rollout
    that is still alive at the end carries the critic's value as ``boot``."""
    n = len(obs)
    x, m, alive = obs.clone(), mask.clone(), torch.ones(n, dtype=torch.bool)
    steps, boot = [], torch.zeros(n)
    for _ in range(horizon):
        lg = net.logits(x, m)
        a = torch.multinomial(F.softmax(lg, -1), 1, generator=gen).squeeze(-1)
        onehot = F.one_hot(a, model.n_opt).float()
        ok = (torch.rand(n, generator=gen) < torch.sigmoid(model.p_ok(x, onehot))).float()
        r, d, end, nxt = model.outcome(x, onehot, ok)
        ended = torch.rand(n, generator=gen) < torch.sigmoid(end)
        steps.append(dict(obs=x, mask=m, action=a, logp=F.log_softmax(lg, -1).gather(-1, a[:, None]).squeeze(-1),
                          value=net.value(x), reward=r.clamp_min(0),
                          discount=gamma ** torch.exp(d.clamp(0, 1) * LOG_T), alive=alive))
        x = nxt.clamp(0, 1)
        if model.veto is not None:
            m = model.veto(x)
        else:
            m = x[:, model.mask] > 0.5 if model.mask is not None else torch.ones_like(mask)
        stuck = ~m.any(-1)             # no option predicted open: stop here and bootstrap
        m = m | stuck[:, None]
        now = alive & ~ended
        # the value after this choice: 0 if the life ended, kept if the rollout had already stopped
        boot = torch.where(alive, torch.where(ended, torch.zeros(n), net.value(x)), boot)
        alive = now & ~stuck
    out = []
    keys = ('obs', 'mask', 'action', 'logp', 'value', 'reward', 'discount')
    live = torch.stack([s['alive'] for s in steps]).numpy()      # (horizon, n)
    cols = {k: torch.stack([s[k] for s in steps]).numpy() for k in keys}
    for i in range(n):
        t = int(live[:, i].sum())
        out.append({k: cols[k][:t, i] for k in keys} | dict(boot=float(boot[i])))
    return out


def train_ppo(seed: int, pool: list[bytes], steps: int = 100_000, mode: str = 'imagine', workers=None,
              gamma: float = 0.999, lr: float = 3e-4, per_update: int = 4_000, warmup: int = 3,
              rounds: int = 4, starts: int = 256, horizon: int = 8, after: int = 12_000,
              batch: int = 128, updates_per_choice: float = 4.0, log=None, make=None,
              episode=None) -> tuple[ManagerNet, OptionModel]:
    """The PPO manager of ``learned_manager``, with further updates after each
    real one. ``mode``: ``imagine`` (on rollouts through the option model),
    ``extra`` (on the same real batch again) or ``off`` (none). ``make()``
    and ``episode(net, g, env, seed)`` replace the nets and the way a life is
    played (#20: another option set)."""
    assert mode in ('imagine', 'extra', 'off'), mode
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    gen = torch.Generator().manual_seed(seed)
    net, model = make() if make else (ManagerNet(), OptionModel())
    opt = torch.optim.Adam(net.parameters(), lr=lr, eps=1e-5)
    mopt = torch.optim.Adam(model.parameters(), lr=lr)
    buf, g, used, update = Buffer(), Game(None), 0, 0
    while used < steps:
        eps, infos, got = [], [], 0
        while got < per_update:
            env = pickle.loads(pool[int(rng.integers(len(pool)))])
            env._world.random = np.random.RandomState(int(rng.integers(2 ** 31 - 1)))
            life_seed = int(rng.integers(2 ** 31 - 1))
            tr, info = episode(net, g, env, life_seed) if episode else play_episode(net, g, env, life_seed, workers)
            buf.add(tr)
            eps.append(ppo_episode(tr, gamma))
            infos.append(info)
            got += info['length']
        used += got
        st = lm.update(net, opt, eps, actor=update >= warmup)
        update += 1
        ms = collections.defaultdict(list)
        if mode == 'imagine':
            for _ in range(int(updates_per_choice * sum(len(e['action']) for e in eps))):
                ml, m1 = model.loss(buf.sample(batch, rng))
                mopt.zero_grad()
                ml.backward()
                mopt.step()
                for k, v in m1.items():
                    ms[k].append(v)
        if used >= after and mode != 'off':
            for _ in range(rounds):
                if mode == 'imagine':
                    b = buf.sample(starts, rng)
                    more = [e for e in imagine(model, net, b['obs'], b['mask'], horizon, gamma, gen)
                            if len(e['action'])]
                else:
                    more = eps
                lm.update(net, opt, more)
        if log is not None:
            log(dict(step=used, update=update, episodes=len(eps),
                     score=float(np.mean([i['score'] for i in infos])),
                     length=float(np.mean([i['length'] for i in infos])),
                     died=float(np.mean([i['died'] for i in infos])), **st,
                     **{k: float(np.mean(v)) for k, v in ms.items()}))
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
