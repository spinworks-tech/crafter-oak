"""Learned workers (#6): a policy net behind a scripted worker's mask and termination.

Needs the ``train`` extra (torch). The observation is ``imitation.features``
of ``imitation.game_obs``: the same thing behaviour cloning sees in the logs.

- ``Policy``: separate actor and critic MLPs; masked actions get -inf logits.
- ``train_bc``: masked cross-entropy on one worker's human samples.
- ``WorkerEnv``: one worker's option as an RL episode. It starts from a saved
  world, applies the eval fixture (``workers.fixture``), holds vitals, gives
  reward 1 on the worker's own ``success`` and 0 otherwise, and ends on any
  exit (success, dead, budget, precondition). No other reward. With
  ``starts`` (#12) it starts instead from states where the scripted manager
  called the worker (``starts.collect``), with no fixture.
- ``ppo``: PPO on a ``WorkerEnv``; returns every training episode's outcome
  for learning curves.
- ``LearnedWorker``: drop-in for a scripted worker in ``workers.run`` (and
  the manager): ``start``/``status`` from the scripted worker, actions from
  the net.
"""
from __future__ import annotations

import collections
import functools
import pickle
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import crafter

from .imitation import NEAR_DIM, OBS_DIM, features, game_obs, near_summary, obs_dim
from .workers import ACTIONS, Game, Worker, fixture, hold_vitals, make_workers

N_ACT = len(ACTIONS)


class FastEnv(crafter.Env):
    """crafter.Env without rendering: learned workers read semantic, not pixels."""

    def _obs(self):
        return None


def world_pool(seed: int, n: int) -> list[bytes]:
    """``n`` worlds from ``FastEnv(seed)`` reset ``n`` times, pickled after reset.

    The same worlds ``crafter.Env(seed)`` gives on its first ``n`` resets, so a
    pool from seeds 0-2 matches the scripted workers' evaluation worlds.
    """
    env = FastEnv(seed=seed)
    out = []
    for _ in range(n):
        env.reset()
        out.append(pickle.dumps(env))
    return out


def obs_tensor(g: Game, memory: bool | str = False) -> torch.Tensor:
    v, inv, f, m = game_obs(g)
    near = near_summary(g.mem, g.pos)[None] if memory == 'near' else None
    return torch.from_numpy(features(v[None], inv[None], np.array([f]),
                                     m[None] if memory is True else None, near))


def _mlp(inp: int, out: int, hidden: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(inp, hidden), nn.ReLU(),
                         nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, out))


class Policy(nn.Module):
    """``memory``: False; True, the remembered-map window (#11); or 'near',
    the nearest-material summary of the remembered map (#12 fix 2)."""

    def __init__(self, hidden: int = 256, memory: bool | str = False):
        super().__init__()
        self.memory = memory
        self.actor = _mlp(obs_dim(memory), N_ACT, hidden)
        self.critic = _mlp(obs_dim(memory), 1, hidden)

    @classmethod
    def from_state(cls, state: dict) -> 'Policy':
        """A net shaped for a saved ``state_dict``, with it loaded."""
        dim = state['actor.0.weight'].shape[1]
        net = cls(memory={OBS_DIM: False, OBS_DIM + NEAR_DIM: 'near'}.get(dim, True))
        net.load_state_dict(state)
        return net

    def logits(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.actor(x).masked_fill(~mask, -1e9)

    def value(self, x: torch.Tensor) -> torch.Tensor:
        return self.critic(x).squeeze(-1)


# -- behaviour cloning --------------------------------------------------------

def train_bc(net: Policy, wd: dict[str, np.ndarray], epochs: int = 30, lr: float = 1e-3,
             batch: int = 256, val_frac: float = 0.15, seed: int = 0,
             min_steps: int = 1500) -> dict:
    """Fit the actor to ``worker_data`` output; keep the best validation epoch.

    Validation is a random ``val_frac`` of the *episodes*, so no segment is in
    both halves. Small datasets get more epochs, so every worker sees at
    least ``min_steps`` gradient steps. Returns sample counts, the best
    validation loss and accuracy.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x = torch.from_numpy(features(wd['view'], wd['inv'], wd['face'],
                                  wd['mem'] if net.memory is True else None,
                                  wd['near'] if net.memory == 'near' else None))
    y = torch.from_numpy(wd['action'].astype(np.int64))
    mask = torch.from_numpy(wd['train_mask'])
    eps = np.unique(wd['episode'])
    val_eps = rng.choice(eps, max(1, int(len(eps) * val_frac)), replace=False) if len(eps) > 3 else []
    is_val = torch.from_numpy(np.isin(wd['episode'], val_eps))
    tr, va = torch.nonzero(~is_val).squeeze(1), torch.nonzero(is_val).squeeze(1)
    opt = torch.optim.Adam(net.actor.parameters(), lr=lr, weight_decay=1e-5)
    best = (float('inf'), None, 0.0, -1)
    per_epoch = max(1, -(-len(tr) // batch))
    for epoch in range(max(epochs, -(-min_steps // per_epoch))):
        net.train()
        perm = tr[torch.randperm(len(tr))]
        for i in range(0, len(perm), batch):
            j = perm[i:i + batch]
            loss = F.cross_entropy(net.logits(x[j], mask), y[j])
            opt.zero_grad()
            loss.backward()
            opt.step()
        if len(va) == 0:
            best = (0.0, {k: v.clone() for k, v in net.actor.state_dict().items()}, float('nan'), epoch)
            continue
        with torch.no_grad():
            lg = net.logits(x[va], mask)
            vl = F.cross_entropy(lg, y[va]).item()
            acc = (lg.argmax(1) == y[va]).float().mean().item()
        if vl < best[0]:
            best = (vl, {k: v.clone() for k, v in net.actor.state_dict().items()}, acc, epoch)
    net.actor.load_state_dict(best[1])
    return dict(train=len(tr), val=len(va), val_loss=best[0], val_acc=best[2], epoch=best[3])


# -- acting ---------------------------------------------------------------------

class LearnedWorker:
    """A scripted worker's option (start, status, mask) with a net choosing actions."""

    def __init__(self, base: Worker, net: Policy, seed: int = 0, greedy: bool = False,
                 idle: bool = False):
        """``idle`` (#9) opens ``noop`` at inference, for nets cloned with the
        humans' idles kept; by default it stays masked, as in every worker."""
        self.base, self.net, self.greedy = base, net, greedy
        self.name, self.mask = base.name, base.mask.copy()
        if idle:
            self.mask[ACTIONS.index('noop')] = True
        self._mask = torch.from_numpy(self.mask)
        self.gen = torch.Generator().manual_seed(seed)
        self.counts: collections.Counter = collections.Counter()

    @property
    def budget(self) -> int:
        return self.base.budget

    @budget.setter
    def budget(self, v: int) -> None:   # the manager caps budgets near the step limit
        self.base.budget = v

    def __getattr__(self, name):
        # anything else (e.g. the manager's use of Make._at) is the scripted worker's
        if name in ('base', '__setstate__') or name.startswith('__'):
            raise AttributeError(name)
        return getattr(self.base, name)

    def start(self, g: Game) -> str | None:
        return self.base.start(g)

    def status(self, g: Game) -> str | None:
        return self.base.status(g)

    @torch.no_grad()
    def act(self, g: Game) -> int:
        lg = self.net.logits(obs_tensor(g, self.net.memory), self._mask)[0]
        a = int(lg.argmax()) if self.greedy else int(
            torch.multinomial(F.softmax(lg, -1), 1, generator=self.gen))
        assert self.mask[a], f'{self.name} emitted masked action {ACTIONS[a]}'
        self.counts[ACTIONS[a]] += 1
        return a


@functools.lru_cache(maxsize=None)
def _load_policy(path: str) -> Policy:
    return Policy.from_state(torch.load(path))


def swap_workers(manager, nets: str | Path, seed: int, sample_seed: int, idle: bool = False) -> None:
    """Replace ``manager``'s scripted workers with the nets ``<name>_s<seed>.pt``
    found in ``nets``; a worker with no file stays scripted."""
    for name, base in list(manager.workers.items()):
        path = Path(nets) / f'{name}_s{seed}.pt'
        if path.exists():
            manager.workers[name] = LearnedWorker(base, _load_policy(str(path)), seed=sample_seed, idle=idle)


class WorkerEnv:
    """One worker's option as an RL episode, from a pool of saved worlds."""

    def __init__(self, name: str, pool: list[bytes], seed: int = 0, reseed: bool = True,
                 memory: bool | str = False, starts: list[bytes] | None = None):
        self.name, self.pool, self.reseed, self.memory = name, pool, reseed, memory
        self.starts = starts
        self.rng = np.random.default_rng(seed)
        self.base = make_workers(seed)[name]
        self.mask = self.base.mask
        self.hook = hold_vitals(name)
        self.g = Game(None)
        self.next_world = 0

    def reset(self, index: int | None = None) -> torch.Tensor:
        """Load world ``index`` (default: random) and start the option there."""
        for _ in range(100):
            if self.starts is not None:   # #12: where the scripted manager called it
                from .starts import restore
                i = int(self.rng.integers(len(self.starts))) if index is None else index
                restore(self.g, self.starts[i], self.rng if self.reseed else None)
            else:
                i = int(self.rng.integers(len(self.pool))) if index is None else index
                env = pickle.loads(self.pool[i])
                if self.reseed:   # same world, fresh creatures and despawns
                    env._world.random = np.random.RandomState(int(self.rng.integers(2 ** 31 - 1)))
                self.g.attach(env)
                fixture(self.g, self.name)
            if self.base.start(self.g) is None:
                self.steps = 0
                return obs_tensor(self.g, self.memory)[0]
            if index is not None:
                raise RuntimeError(f'{self.name} cannot start in world {index}')
        raise RuntimeError(f'{self.name} never startable')

    def step(self, a: int) -> tuple[torch.Tensor, float, str | None]:
        self.g.step(a)
        self.hook(self.g)
        self.steps += 1
        s = self.base.status(self.g)
        return obs_tensor(self.g, self.memory)[0], float(s == 'success'), s


# -- PPO --------------------------------------------------------------------------

def ppo(net: Policy, make_env: Callable[[int], WorkerEnv], total_steps: int, seed: int = 0,
        n_envs: int = 8, horizon: int = 256, epochs: int = 4, minibatch: int = 512,
        lr: float = 3e-4, gamma: float = 0.99, lam: float = 0.95, clip: float = 0.2,
        ent_coef: float = 0.01, vf_coef: float = 0.5, critic_warmup: int = 5,
        log: Callable[[dict], None] | None = None) -> list[tuple[int, str, int]]:
    """Train ``net`` in place. Returns ``(env step at the end, exit, length)`` per episode.

    For the first ``critic_warmup`` updates only the critic learns, so a
    cloned actor is not pushed around by a random value baseline. Both arms
    get the same warmup.
    """
    torch.manual_seed(seed)
    envs = [make_env(seed * 100 + i) for i in range(n_envs)]
    mask = torch.from_numpy(envs[0].mask)
    obs = torch.stack([e.reset() for e in envs])
    opt = torch.optim.Adam(net.parameters(), lr=lr, eps=1e-5)
    episodes: list[tuple[int, str, int]] = []
    step, update = 0, 0
    while step < total_steps:
        buf_o, buf_a, buf_lp, buf_r, buf_d, buf_v = [], [], [], [], [], []
        with torch.no_grad():
            for _ in range(horizon):
                lg = net.logits(obs, mask)
                dist = torch.distributions.Categorical(logits=lg)
                a = dist.sample()
                buf_o.append(obs)
                buf_a.append(a)
                buf_lp.append(dist.log_prob(a))
                buf_v.append(net.value(obs))
                rew, done, nxt = [], [], []
                for i, e in enumerate(envs):
                    o, r, s = e.step(int(a[i]))
                    step += 1
                    if s is not None:
                        episodes.append((step, s, e.steps))
                        o = e.reset()
                    rew.append(r)
                    done.append(s is not None)
                    nxt.append(o)
                obs = torch.stack(nxt)
                buf_r.append(torch.tensor(rew))
                buf_d.append(torch.tensor(done, dtype=torch.float32))
            last_v = net.value(obs)
        # GAE
        adv = torch.zeros(horizon, n_envs)
        gae = torch.zeros(n_envs)
        for t in reversed(range(horizon)):
            nv = last_v if t == horizon - 1 else buf_v[t + 1]
            nonterm = 1 - buf_d[t]
            delta = buf_r[t] + gamma * nv * nonterm - buf_v[t]
            gae = delta + gamma * lam * nonterm * gae
            adv[t] = gae
        ret = adv + torch.stack(buf_v)
        O, Aa = torch.cat(buf_o), torch.cat(buf_a)
        LP, ADV, RET = torch.cat(buf_lp), adv.reshape(-1), ret.reshape(-1)
        warm = update < critic_warmup
        for _ in range(epochs):
            perm = torch.randperm(len(O))
            for i in range(0, len(O), minibatch):
                j = perm[i:i + minibatch]
                vloss = F.mse_loss(net.value(O[j]), RET[j])
                if warm:
                    loss = vf_coef * vloss
                else:
                    dist = torch.distributions.Categorical(logits=net.logits(O[j], mask))
                    ratio = torch.exp(dist.log_prob(Aa[j]) - LP[j])
                    adv_j = ADV[j]
                    adv_j = (adv_j - adv_j.mean()) / (adv_j.std() + 1e-8)
                    pg = -torch.min(ratio * adv_j, ratio.clamp(1 - clip, 1 + clip) * adv_j).mean()
                    loss = pg + vf_coef * vloss - ent_coef * dist.entropy().mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()
        update += 1
        if log:
            recent = episodes[-50:]
            log(dict(step=step, update=update, episodes=len(episodes),
                     success=float(np.mean([s == 'success' for _, s, _ in recent])) if recent else float('nan')))
    return episodes


def evaluate(net: Policy | None, name: str, pool: list[bytes], seed: int = 0,
             greedy: bool = False, idle: bool = False, starts: list[bytes] | None = None) -> dict:
    """Run worker ``name`` once per pool world (no reseed: every arm sees the
    same worlds and creature RNG). ``net=None`` runs the scripted worker.
    With ``starts`` (#12), once per saved manager start state instead."""
    from .starts import restore
    from .workers import run
    we = WorkerEnv(name, pool, seed, reseed=False)
    out, counts = [], collections.Counter()
    for i in range(len(pool) if starts is None else len(starts)):
        if starts is None:
            we.g.attach(pickle.loads(pool[i]))
            fixture(we.g, name)
        else:
            restore(we.g, starts[i])
        base = make_workers(seed * 1000 + i)[name]
        w = base if net is None else LearnedWorker(base, net, seed=seed * 1000 + i, greedy=greedy, idle=idle)
        status, steps = run(we.g, w, hook=we.hook)
        out.append(dict(status=status, steps=steps))
        if net is not None:
            counts.update(w.counts)
    return dict(episodes=out, actions=dict(counts))
