"""Human segments as behaviour-cloning data for the achievement workers (#6).

**Observation.** What a person sees, built from fields both the logs and the
live env have, so a policy trained on one runs on the other:

- ``view``: the 9x7 semantic window around the player (``semantic`` is the
  whole map in both; off-map cells read 0), one-hot over the 19 ids;
- ``inv``: the 16 inventory counts in ``data.INVENTORY`` order, divided by 9;
- ``face``: facing as a ``metrics.FACINGS`` index, or 4 while asleep. The logs
  have no facing field, so it is read from the arrow on the player sprite
  (``metrics.facing_dirs``); in the env it is ``player.facing``/``sleeping``;
- ``mem`` (optional, #11): the 15x15 window around the player of the map
  remembered from every view so far (``workers.remember``, the scripted
  workers' ``Game.mem``), one-hot over 0 = never seen, the 12 materials, and
  off the map. The logs replay ``remember`` over the episode. The one
  difference: the live map also holds the reset view, which the logs do not
  keep (record 0's semantic map is blank).

**Pairs.** After ``load_episode`` drops the reset record, ``action[i]`` is the
action taken from the state shown at record ``i - 1``, so the pair is
``(obs[i - 1], action[i])`` and the first action of an episode has none.

**Segments.** ``unlocks`` cuts an episode at every achievement counter rise;
the steps after one unlock up to and including the next are one
demonstration of that next achievement, and go to its worker.

**noop.** 41-47% of human actions are ``noop`` (real-time play) and every
worker masks it. ``NOOP_MODES``: ``drop`` removes noop samples, ``collapse``
keeps one per run of noops, ``keep`` keeps all. Under ``collapse``/``keep``
the net is trained with noop unmasked and noop is masked at inference. Any
other action the worker masks (a failed ``place_table`` inside a
``collect_wood`` segment, say) is dropped in every mode.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .data import INVENTORY, Episode, episode_paths, load_episode, stock_to_env, unlocks
from .metrics import FACINGS, facing_dirs
from .workers import ACTIONS, MAT, OBJ, Game, remember

VIEW_W, VIEW_H = 9, 7
N_IDS = 1 + len(MAT) + len(OBJ)       # 0 = off the map
N_FACE = len(FACINGS) + 1             # 4 = asleep
OBS_DIM = VIEW_W * VIEW_H * N_IDS + len(INVENTORY) + N_FACE
MEM = 15                              # remembered-map window, cells per side
OFF_MAP = len(MAT) + 1                # memory id for cells off the map
N_MEM = len(MAT) + 2                  # 0 never seen, 1..12 materials, off the map
MEM_DIM = MEM * MEM * N_MEM


def obs_dim(memory: bool) -> int:
    return OBS_DIM + (MEM_DIM if memory else 0)
NOOP = ACTIONS.index('noop')
NOOP_MODES = ('drop', 'collapse', 'keep')


# -- observation ------------------------------------------------------------

def view_ids(semantic: np.ndarray, pos) -> np.ndarray:
    """(9, 7) uint8 window of ``semantic`` (W, H) centred on ``pos``."""
    pad = np.pad(semantic, ((VIEW_W // 2,) * 2, (VIEW_H // 2,) * 2))
    x, y = int(pos[0]), int(pos[1])
    return pad[x:x + VIEW_W, y:y + VIEW_H].astype(np.uint8)


def mem_crop(mem: np.ndarray, pos) -> np.ndarray:
    """(MEM, MEM) uint8 window of the remembered map centred on ``pos``."""
    r = MEM // 2
    pad = np.pad(mem, r, constant_values=OFF_MAP)
    x, y = int(pos[0]), int(pos[1])
    return pad[x:x + MEM, y:y + MEM].astype(np.uint8)


def game_obs(g: Game) -> tuple[np.ndarray, np.ndarray, int, np.ndarray]:
    """``(view, inv, face, mem)`` of the live game, as the logs would give them."""
    inv = np.array([g.inv[k] for k in INVENTORY], np.uint8)
    face = len(FACINGS) if g.sleeping else FACINGS.index(g.facing)
    return view_ids(g.sem, g.pos), inv, face, mem_crop(g.mem, g.pos)


def features(view: np.ndarray, inv: np.ndarray, face: np.ndarray,
             mem: np.ndarray | None = None) -> np.ndarray:
    """(N, obs_dim) float32 from ``view`` (N, 9, 7), ``inv`` (N, 16), ``face``
    (N,) and, if given, ``mem`` (N, MEM, MEM)."""
    n = len(view)
    out = np.zeros((n, obs_dim(mem is not None)), np.float32)
    v = view.reshape(n, -1).astype(np.int64)
    cells = VIEW_W * VIEW_H
    out[np.arange(n)[:, None], np.arange(cells) * N_IDS + v] = 1
    out[:, cells * N_IDS:cells * N_IDS + len(INVENTORY)] = np.minimum(inv, 9) / 9
    out[np.arange(n), cells * N_IDS + len(INVENTORY) + np.asarray(face, np.int64)] = 1
    if mem is not None:
        m = mem.reshape(n, -1).astype(np.int64)
        out[np.arange(n)[:, None], OBS_DIM + np.arange(MEM * MEM) * N_MEM + m] = 1
    return out


# -- segments ---------------------------------------------------------------

def episode_samples(ep: Episode) -> dict[str, np.ndarray]:
    """Every (obs, action) pair that lies in an achievement-terminated segment.

    Keys: ``view`` (N, 9, 7), ``mem`` (N, 15, 15), ``inv`` (N, 16), ``face`` (N,), ``action`` (N,)
    env indices, ``worker`` (N,) achievement the segment ends in, ``segment``
    (N,) segment number within the episode, ``pos`` (N,) step within it.
    """
    face = facing_dirs(ep.image)
    act = stock_to_env(ep.action)
    rows: dict[str, list] = {k: [] for k in ('obs', 'action', 'worker', 'segment', 'pos')}
    prev = -1
    for s, (t, name) in enumerate(unlocks(ep)):
        steps = np.arange(max(prev + 1, 1), t + 1)
        prev = t
        rows['obs'] += list(steps - 1)
        rows['action'] += list(act[steps])
        rows['worker'] += [name] * len(steps)
        rows['segment'] += [s] * len(steps)
        rows['pos'] += list(range(len(steps)))
    obs = np.array(rows['obs'], np.int64)
    want, crops = set(obs.tolist()), {}
    mem = np.zeros(ep.semantic.shape[1:], np.uint8)
    for i in range(max(want, default=-1) + 1):
        remember(mem, ep.semantic[i], ep.player_pos[i])
        if i in want:
            crops[i] = mem_crop(mem, ep.player_pos[i])
    return dict(
        mem=np.array([crops[i] for i in obs], np.uint8).reshape(-1, MEM, MEM),
        view=np.array([view_ids(ep.semantic[i], ep.player_pos[i]) for i in obs],
                      np.uint8).reshape(-1, VIEW_W, VIEW_H),
        inv=ep.inventory[obs].astype(np.uint8), face=face[obs].astype(np.uint8),
        action=np.array(rows['action'], np.uint8), worker=np.array(rows['worker'], dtype='U20'),
        segment=np.array(rows['segment'], np.int32), pos=np.array(rows['pos'], np.int32))


def _load_samples(path: Path) -> dict[str, np.ndarray]:
    ep = load_episode(path)
    out = episode_samples(ep)
    n = len(out['action'])
    out['group'] = np.array([ep.group] * n, dtype='U8')
    out['participant'] = np.array([ep.participant] * n, dtype='U12')
    out['episode'] = np.array([str(path.name)] * n, dtype='U40')
    return out


def build_dataset(root: str | Path, out: str | Path, jobs: int = 8) -> dict[str, np.ndarray]:
    """All adult and child segments (no ``_trial`` episodes), saved as one npz."""
    from multiprocessing import Pool
    paths = episode_paths(root, 'adult') + episode_paths(root, 'child')
    with Pool(jobs) as pool:
        parts = pool.map(_load_samples, paths, chunksize=4)
    data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    np.savez_compressed(out, **data)
    return data


def load_dataset(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path) as d:
        return {k: d[k] for k in d.files}


def noop_keep(action: np.ndarray, episode: np.ndarray, segment: np.ndarray, mode: str) -> np.ndarray:
    """Boolean mask of samples a noop treatment keeps (rows in episode order)."""
    if mode == 'keep':
        return np.ones(len(action), bool)
    noop = action == NOOP
    if mode == 'drop':
        return ~noop
    if mode == 'collapse':
        same = np.r_[False, (episode[1:] == episode[:-1]) & (segment[1:] == segment[:-1])]
        prev_noop = np.r_[False, noop[:-1]] & same
        return ~(noop & prev_noop)
    raise ValueError(mode)


def worker_data(data: dict[str, np.ndarray], name: str, mask: np.ndarray, mode: str,
                groups: tuple[str, ...] = ('adult', 'child')) -> dict[str, np.ndarray]:
    """The samples for worker ``name`` under noop treatment ``mode``.

    Keeps actions the worker's ``mask`` allows, plus noop unless ``mode`` is
    ``drop``. Returns the filtered arrays and ``train_mask``, the action mask
    to train under (the worker's, with noop opened for collapse/keep).
    """
    keep = noop_keep(data['action'], data['episode'], data['segment'], mode)
    train_mask = mask.copy()
    if mode != 'drop':
        train_mask[NOOP] = True
    sel = (data['worker'] == name) & keep & train_mask[data['action']] & np.isin(data['group'], groups)
    out = {k: v[sel] for k, v in data.items()}
    out['train_mask'] = train_mask
    return out
