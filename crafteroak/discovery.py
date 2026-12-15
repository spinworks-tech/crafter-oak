"""Skills generated from features (#20), in place of the 16 hand-picked ones.

A candidate skill is made for every inventory entry ("make this count go
up") and for every kind of thing that can be in front of the agent ("make
the tile I face become this"). None has a start condition or a restricted
set of buttons, and all share one step budget. ``FeatureOption`` is the
success test, ``FeatureEnv`` trains one skill's worker with
``learned.ppo``, and ``episode`` plays a life of a manager choosing among
the workers, in the form ``planning.train_ppo`` takes.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from crafter import constants

from .learned import N_ACT, Policy, obs_tensor
from .learned_manager import _CREATURES, _MAP, ITEMS, ManagerNet
from .planning import OptionModel
from .starts import restore, snapshot
from .workers import _OBJ_NAMES, MAT, OBJ, Game

BUDGET = 200
ACHIEVEMENTS = sorted(constants.achievements)
CANDIDATES: list[tuple[str, str, int]] = (      # (name, kind, inventory key or tile id)
    [(f'more_{k}', 'inv', k) for k in ITEMS]
    + [(f'face_{k}', 'face', v) for k, v in MAT.items()]
    + [(f'face_{k}', 'face', OBJ[k]) for k in _OBJ_NAMES if k != 'player'])
N_OPT = len(CANDIDATES)
OBS_DIM = len(ITEMS) + len(ACHIEVEMENTS) + 2 * len(_MAP) + 2 * len(_CREATURES) + N_OPT + 1 + 3


def faced(g: Game) -> int:
    x, y = g.ahead()
    w, h = g.sem.shape
    return int(g.sem[x, y]) if 0 <= x < w and 0 <= y < h else 0


class FeatureOption:
    """Success: the feature moved the wanted way on some step. Exits also on
    death, the end of the episode and the budget. ``status`` must be called
    once per step."""

    def __init__(self, index: int, budget: int = BUDGET):
        self.index = index
        self.name, self.kind, self.key = CANDIDATES[index]
        self.budget = budget

    def value(self, g: Game) -> int:
        return g.inv[self.key] if self.kind == 'inv' else faced(g)

    def start(self, g: Game) -> None:
        self.t0, self.prev = g.t, self.value(g)

    def status(self, g: Game) -> str | None:
        v, prev = self.value(g), self.prev
        self.prev = v
        if (v > prev) if self.kind == 'inv' else (v == self.key and prev != self.key):
            return 'success'
        if g.dead:
            return 'dead'
        if g.done:
            return 'episode_end'
        if g.t - self.t0 >= self.budget:
            return 'budget'
        return None


class FeatureEnv:
    """One candidate skill as an RL episode for ``learned.ppo``: reward 1 on
    success, from saved start states (``own`` half of the time if there are
    enough, else ``shared``). Vitals are left alone."""

    def __init__(self, index: int, shared: list[bytes], own: list[bytes], seed: int = 0,
                 balanced: list[list[bytes]] | None = None):
        """``balanced`` (#22): start states grouped by inventory signature; the
        half not drawn from ``own`` then picks a group uniformly first."""
        self.opt = FeatureOption(index)
        self.balanced = balanced
        self.shared, self.own = shared, own if len(own) >= 32 else []
        self.rng = np.random.default_rng(seed)
        self.mask = np.ones(N_ACT, bool)
        self.g = Game(None)

    def reset(self) -> torch.Tensor:
        while True:
            if self.own and self.rng.random() < 0.5:
                src = self.own
            elif self.balanced:
                src = self.balanced[int(self.rng.integers(len(self.balanced)))]
            else:
                src = self.shared
            restore(self.g, src[int(self.rng.integers(len(src)))], self.rng)
            if not self.g.dead and not self.g.done:
                break
        self.opt.start(self.g)
        self.steps = 0
        return obs_tensor(self.g, 'near')[0]

    def step(self, a: int) -> tuple[torch.Tensor, float, str | None]:
        self.g.step(a)
        self.steps += 1
        s = self.opt.status(self.g)
        return obs_tensor(self.g, 'near')[0], float(s == 'success'), s


def unlocked(g: Game) -> int:
    return sum(1 for v in g.ach.values() if v)


def manager_obs(g: Game, last: int | None, last_ok: bool) -> np.ndarray:
    """Inventory, unlocked achievements, the remembered map (is each material
    known, how far), creatures in view, the last skill and whether it
    succeeded, daylight, sleeping, time. Nothing per skill is hand-made."""
    inv = [min(g.inv[k], 9) / 9 for k in ITEMS]
    ach = [float(g.ach[k] > 0) for k in ACHIEVEMENTS]
    p = np.array([int(g.pos[0]), int(g.pos[1])])
    known = []
    for m in _MAP:
        cells = np.argwhere(g.mem == MAT[m])
        known += [1.0, np.abs(cells - p).sum(1).min() / 64] if len(cells) else [0.0, 1.0]
    near = []
    for c in _CREATURES:
        d = [abs(x - p[0]) + abs(y - p[1]) for (x, y), k in g.objects.items() if k == OBJ[c]]
        near += [min(d) / 8 if d else 1.0, min(len(d), 4) / 4]
    lo = [float(i == last) for i in range(N_OPT)]
    misc = [g.env._world.daylight, float(g.sleeping), g.t / 10_000]
    return np.array(inv + ach + known + near + lo + [float(last_ok)] + misc, np.float32)


def make_nets() -> tuple[ManagerNet, OptionModel]:
    return ManagerNet(obs_dim=OBS_DIM, n_opt=N_OPT), OptionModel(obs_dim=OBS_DIM, n_opt=N_OPT, mask=None)


def make_veto(model: OptionModel, threshold: float):
    """#21: a skill is open in a state if ``model`` gives it at least
    ``threshold`` chance of success there. If none is, the likeliest stays open."""
    eye = torch.eye(N_OPT)

    @torch.no_grad()
    def veto(x: torch.Tensor) -> torch.Tensor:
        n = len(x)
        p = torch.sigmoid(model.p_ok(x[:, None, :].expand(n, N_OPT, x.shape[-1]), eye.expand(n, N_OPT, N_OPT)))
        return (p >= threshold) | (p == p.max(-1, keepdim=True).values)
    return veto


@torch.no_grad()
def episode(net: ManagerNet, g: Game, env, seed: int, workers: list[Policy], sink=None,
            max_steps: int = 10_000, veto=None) -> tuple[dict, dict]:
    """One life: the manager picks a skill, its worker acts until the skill
    exits. Returns the transitions (as ``planning.play_episode``) and a
    summary. ``sink(index, g)`` is called at every skill start. ``veto``
    (``make_veto``) closes skills in the states where it says so."""
    g.attach(env)
    gen = torch.Generator().manual_seed(seed)
    all_open = torch.ones(1, N_OPT, dtype=torch.bool)
    failed = 0
    act_mask = torch.ones(N_ACT, dtype=torch.bool)
    rows, unlocks, seen = [], {}, set()
    picks, wins = np.zeros(N_OPT, int), np.zeros(N_OPT, int)
    last, last_ok = None, False
    while not g.done and not g.dead and g.t < max_steps:
        obs = manager_obs(g, last, last_ok)
        x = torch.from_numpy(obs)[None]
        open_ = all_open if veto is None else veto(x)
        lg = net.logits(x, open_)[0]
        a = int(torch.multinomial(F.softmax(lg, -1), 1, generator=gen))
        if sink is not None:
            sink(a, g)
        opt = FeatureOption(a, min(BUDGET, max_steps - g.t))
        opt.start(g)
        t0, s0 = g.t, unlocked(g)
        while True:
            lw = workers[a].logits(obs_tensor(g, 'near'), act_mask)[0]
            g.step(int(torch.multinomial(F.softmax(lw, -1), 1, generator=gen)))
            for k, v in g.ach.items():
                if v and k not in seen:
                    seen.add(k)
                    unlocks[k] = g.t - 1
            s = opt.status(g)
            if s:
                break
        rows.append((obs, a, float(F.log_softmax(lg, -1)[a]), float(net.value(x)[0]),
                     unlocked(g) - s0, g.t - t0, s == 'success', open_[0].numpy()))
        failed += 0 if s == 'success' else g.t - t0
        picks[a] += 1
        wins[a] += s == 'success'
        last, last_ok = a, s == 'success'
    n = len(rows)
    obs = np.stack([r[0] for r in rows])
    end = np.zeros(n, np.float32)
    end[-1] = 1.0
    mask = np.stack([r[7] for r in rows])
    tr = dict(obs=obs, mask=mask, action=np.array([r[1] for r in rows], np.int64),
              logp=np.array([r[2] for r in rows], np.float32), value=np.array([r[3] for r in rows], np.float32),
              reward=np.array([r[4] for r in rows], np.float32), steps=np.array([r[5] for r in rows], np.float32),
              ok=np.array([r[6] for r in rows], np.float32), end=end,
              next=np.concatenate([obs[1:], np.zeros((1, OBS_DIM), np.float32)]),
              next_mask=np.concatenate([mask[1:], np.ones((1, N_OPT), bool)]))
    return tr, dict(length=g.t, score=len(unlocks), died=g.dead, unlocks=unlocks, failed_steps=failed,
                    picks=picks.tolist(), wins=wins.tolist())


VITALS = ('health', 'food', 'drink', 'energy')


def signature(g: Game) -> tuple[int, ...]:
    """Which non-vital inventory entries the agent holds (#22)."""
    return tuple(int(g.inv[k] > 0) for k in ITEMS if k not in VITALS)


class Starts:
    """Reservoir samples of the states where skills were started: one shared
    set and one per skill."""

    def __init__(self, seed: int = 0, shared: int = 1024, own: int = 256, by_sig: dict | None = None,
                 per_sig: int = 64):
        """With ``by_sig`` (#22; pass ``{}`` or an earlier round's), states are
        also kept per inventory signature, up to ``per_sig`` each."""
        self.rng = np.random.default_rng(seed)
        self.caps = (shared, own)
        self.by_sig, self.per_sig = by_sig, per_sig
        self.sig_seen: dict = {k: len(v) for k, v in (by_sig or {}).items()}
        self.shared: list[bytes] = []
        self.own: list[list[bytes]] = [[] for _ in range(N_OPT)]
        self.seen = np.zeros(N_OPT + 1, int)

    def _keep(self, kept: list[bytes], slot: int, cap: int) -> int | None:
        self.seen[slot] += 1
        if len(kept) < cap:
            return len(kept)
        j = int(self.rng.integers(self.seen[slot]))
        return j if j < cap else None

    def __call__(self, index: int, g: Game) -> None:
        blob = None
        if self.by_sig is not None:
            sig = signature(g)
            kept = self.by_sig.setdefault(sig, [])
            self.sig_seen[sig] = n = self.sig_seen.get(sig, 0) + 1
            j = len(kept) if len(kept) < self.per_sig else int(self.rng.integers(n))
            if j < self.per_sig:
                blob = snapshot(g)
                kept[j:j + 1] = [blob]
        for kept, slot, cap in ((self.shared, N_OPT, self.caps[0]), (self.own[index], index, self.caps[1])):
            j = self._keep(kept, slot, cap)
            if j is not None:
                blob = blob or snapshot(g)
                if j == len(kept):
                    kept.append(blob)
                else:
                    kept[j] = blob
