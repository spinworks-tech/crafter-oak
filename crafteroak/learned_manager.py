"""Learned manager (#8): a policy over the 16 options, trained on achievements only.

The manager is a ``manager.Manager`` whose choice of option comes from a net.
Everything else (running an option to its exit, the episode loop, the log)
is ``Manager.play``, so the scripted and learned managers are scored by the
same code.

Two arms:

- ``flat``: the net makes every choice. No scripted rule, no preemption: a
  running option ends only on its own exit (success, failure, budget).
- ``rules``: the scripted steps 1-3 stay (survival refills, zombie threat,
  cheap sleep, and the preemption they share); the net replaces step 4, the
  tech-tree order and its dependency resolution. This arm measures goal
  ordering alone.

A choice is masked if the option cannot start (``Worker.start`` returns a
reason) or if it already exited without taking a step since the last env
step, so the manager cannot loop at a standstill.

Reward: the number of achievements first unlocked between one learned choice
and the next. No shaping, no death penalty. The episode is one life, up to
the 10,000-step limit, and ends early once all 16 option achievements are
unlocked (nothing can add reward after that). Discounting is per env step
(``gamma ** duration`` per choice), so the return is the same whether an
achievement came from one long option or several short ones.
"""
from __future__ import annotations

import collections
import pickle
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from crafter import constants

from .learned import _mlp
from .manager import ORDER, Manager
from .workers import MAT, OBJ, Game

ITEMS = list(constants.items)
N_OPT = len(ORDER)
_MAP = ['table', 'furnace', 'water', 'tree', 'stone', 'coal', 'iron', 'grass', 'lava']
_CREATURES = ['zombie', 'skeleton', 'cow', 'arrow']
OBS_DIM = len(ITEMS) + 4 * N_OPT + 1 + 2 * len(_MAP) + 2 * len(_CREATURES) + 3


def unlocked(g: Game) -> int:
    return sum(1 for v in g.ach.values() if v)


def manager_obs(g: Game, mask: np.ndarray, fails: collections.Counter,
                last: str | None, last_ok: bool) -> np.ndarray:
    """What the manager sees: inventory, unlocks, which options can start,
    their failure counts, the last option and whether it succeeded, the
    remembered map (is each material known, how far), creatures in view,
    daylight, sleeping, time."""
    inv = np.array([min(g.inv[k], 9) / 9 for k in ITEMS])
    ach = np.array([float(g.ach[k] > 0) for k in ORDER])
    fl = np.array([min(fails[k], 5) / 5 for k in ORDER])
    lo = np.array([float(k == last) for k in ORDER])
    p = np.array([int(g.pos[0]), int(g.pos[1])])
    known = []
    for m in _MAP:
        cells = np.argwhere(g.mem == MAT[m])
        if len(cells):
            known += [1.0, np.abs(cells - p).sum(1).min() / 64]
        else:
            known += [0.0, 1.0]
    near = []
    for c in _CREATURES:
        d = [abs(x - p[0]) + abs(y - p[1]) for (x, y), k in g.objects.items() if k == OBJ[c]]
        near += [min(d) / 8 if d else 1.0, min(len(d), 4) / 4]
    misc = [g.env._world.daylight, float(g.sleeping), g.t / 10_000]
    return np.concatenate([inv, ach, mask.astype(float), fl, lo, [float(last_ok)], known,
                           near, misc]).astype(np.float32)


class ManagerNet(nn.Module):
    def __init__(self, hidden: int = 256):
        super().__init__()
        self.actor = _mlp(OBS_DIM, N_OPT, hidden)
        self.critic = _mlp(OBS_DIM, 1, hidden)

    def logits(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.actor(x).masked_fill(~mask, -1e9)

    def value(self, x: torch.Tensor) -> torch.Tensor:
        return self.critic(x).squeeze(-1)


@dataclass
class Choice:
    obs: np.ndarray
    mask: np.ndarray
    action: int
    logp: float
    value: float
    t: int          # env step at the choice
    score: int      # achievements unlocked at the choice


class LearnedManager(Manager):
    """``Manager`` with the choice of option (all of it, or step 4) from ``net``."""

    def __init__(self, net: ManagerNet, arm: str = 'flat', seed: int = 0, greedy: bool = False,
                 record: bool = False):
        assert arm in ('flat', 'rules'), arm
        super().__init__(seed=seed)
        self.net, self.arm, self.greedy = net, arm, greedy
        self.gen = torch.Generator().manual_seed(seed)
        self.choices: list[Choice] | None = [] if record else None
        self.picks: collections.Counter = collections.Counter()
        self._last: str | None = None
        self._last_t = -1
        self._zero: set[str] = set()
        self._score_last = 0

    def choose(self, g: Game) -> str | None:
        if self.arm == 'rules':
            name = self.rules(g)
            if name:
                return name
        return self.goal(g)

    def _preempt(self, g: Game, name: str) -> bool:
        return self.arm == 'rules' and super()._preempt(g, name)

    def mask(self, g: Game) -> np.ndarray:
        if g.t != self._last_t:
            self._zero.clear()
        elif self._last is not None:
            self._zero.add(self._last)   # it exited without taking a step
        return np.array([k not in self._zero and self.workers[k].start(g) is None for k in ORDER])

    @torch.no_grad()
    def goal(self, g: Game) -> str | None:
        if all(g.ach[k] for k in ORDER):
            return None
        mask = self.mask(g)
        if not mask.any():
            return None
        fails = getattr(self, 'fails', collections.Counter())
        last_ok = bool(self._score_last < unlocked(g))
        obs = manager_obs(g, mask, fails, self._last, last_ok)
        x, m = torch.from_numpy(obs)[None], torch.from_numpy(mask)[None]
        lg = self.net.logits(x, m)[0]
        a = int(lg.argmax()) if self.greedy else int(
            torch.multinomial(F.softmax(lg, -1), 1, generator=self.gen))
        assert mask[a]
        if self.choices is not None:
            self.choices.append(Choice(obs, mask, a, float(F.log_softmax(lg, -1)[a]),
                                       float(self.net.value(x)[0]), g.t, unlocked(g)))
        name = ORDER[a]
        self.picks[name] += 1
        self._last, self._last_t, self._score_last = name, g.t, unlocked(g)
        return name


# -- training -----------------------------------------------------------------------

def rollout(args) -> list[dict]:
    """Play episodes from the world pool with ``state`` until ``steps`` env
    steps are used. One process; returns per-episode choices and outcome."""
    state, arm, pool, seed, steps, gamma = args
    torch.set_num_threads(1)
    net = ManagerNet()
    net.load_state_dict(state)
    rng = np.random.default_rng(seed)
    g = Game(None)
    out, used = [], 0
    while used < steps:
        env = pickle.loads(pool[int(rng.integers(len(pool)))])
        env._world.random = np.random.RandomState(int(rng.integers(2 ** 31 - 1)))
        g.attach(env)
        m = LearnedManager(net, arm, seed=int(rng.integers(2 ** 31 - 1)), record=True)
        log = m.play(g)
        used += log.length
        cs = m.choices
        ts = [c.t for c in cs] + [g.t]
        sc = [c.score for c in cs] + [unlocked(g)]
        out.append(dict(
            obs=np.stack([c.obs for c in cs]) if cs else np.zeros((0, OBS_DIM), np.float32),
            mask=np.stack([c.mask for c in cs]) if cs else np.zeros((0, N_OPT), bool),
            action=np.array([c.action for c in cs], np.int64),
            logp=np.array([c.logp for c in cs], np.float32),
            value=np.array([c.value for c in cs], np.float32),
            reward=np.diff(sc).astype(np.float32),
            discount=(gamma ** np.diff(ts)).astype(np.float32),
            length=log.length, score=log.score(), died=log.died, cause=log.cause,
            picks=dict(m.picks)))
    return out


def gae(ep: dict, lam: float) -> tuple[np.ndarray, np.ndarray]:
    """Advantages and returns for one episode. It ends in death, the step
    limit or with everything unlocked; all three are terminal (the step limit
    is part of the task, and ``t`` is in the observation)."""
    n = len(ep['action'])
    adv = np.zeros(n, np.float32)
    nxt_v, run = 0.0, 0.0
    for i in reversed(range(n)):
        d = ep['discount'][i]
        delta = ep['reward'][i] + d * nxt_v - ep['value'][i]
        run = delta + d * lam * run
        adv[i] = run
        nxt_v = ep['value'][i]
    return adv, adv + ep['value']


def update(net: ManagerNet, opt: torch.optim.Optimizer, eps: list[dict], lam: float = 0.95,
           epochs: int = 4, minibatch: int = 64, clip: float = 0.2, ent_coef: float = 0.01,
           vf_coef: float = 0.5, actor: bool = True) -> dict:
    eps = [e for e in eps if len(e['action'])]
    advs, rets = zip(*(gae(e, lam) for e in eps))
    O = torch.from_numpy(np.concatenate([e['obs'] for e in eps]))
    M = torch.from_numpy(np.concatenate([e['mask'] for e in eps]))
    A = torch.from_numpy(np.concatenate([e['action'] for e in eps]))
    LP = torch.from_numpy(np.concatenate([e['logp'] for e in eps]))
    ADV = torch.from_numpy(np.concatenate(advs))
    # normalised over the whole batch: a leftover minibatch of one would have std NaN
    ADV = (ADV - ADV.mean()) / (ADV.std(unbiased=False) + 1e-8)
    RET = torch.from_numpy(np.concatenate(rets))
    stats = collections.defaultdict(list)
    for _ in range(epochs):
        perm = torch.randperm(len(O))
        for i in range(0, len(O), minibatch):
            j = perm[i:i + minibatch]
            vloss = F.mse_loss(net.value(O[j]), RET[j])
            dist = torch.distributions.Categorical(logits=net.logits(O[j], M[j]))
            ratio = torch.exp(dist.log_prob(A[j]) - LP[j])
            a = ADV[j]
            pg = -torch.min(ratio * a, ratio.clamp(1 - clip, 1 + clip) * a).mean()
            ent = dist.entropy().mean()
            loss = vf_coef * vloss + ((pg - ent_coef * ent) if actor else 0)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 0.5)
            opt.step()
            stats['vloss'].append(vloss.item())
            stats['entropy'].append(ent.item())
    return {k: float(np.mean(v)) for k, v in stats.items()} | dict(choices=len(O))
