"""Loader for the humans_in_crafter_data gameplay logs.

One episode is one ``.npz`` file named ``<timestamp>-ach<N>-len<T>.npz`` with
``T + 1`` records: record 0 is the reset observation (its action is a
placeholder), records ``1..T`` are the steps. ``load_episode`` drops record 0,
as the authors' own loader does.

Actions in the logs are indexed against **stock Crafter's 17 actions**, not the
13 that ``simple-crafter`` exposes (indices 7, 13, 15 and 16 never occur in the
human logs). ``stock_to_env`` remaps by name; use it before feeding logged
actions to the environment.

Folder layout (``group`` as returned here in brackets)::

    gameplay_logs/humans/adults_scored_dataset/part14_trial/   [adult]
    gameplay_logs/humans/adults_scored_dataset/part14_actual/  [adult]
    gameplay_logs/humans/kids_scored_dataset/m35_actual/       [child]
    gameplay_logs/AI/rewagent_fullview_dataset/seed1/          [rewagent]
    gameplay_logs/AI/randomagent_logdir_noop0p475_parts/R16/   [randomagent]

``_trial`` folders are the first ~2 minutes of each person's play.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np

STOCK_ACTIONS = [
    'noop', 'move_left', 'move_right', 'move_up', 'move_down', 'do', 'sleep',
    'place_stone', 'place_table', 'place_furnace', 'place_plant',
    'make_wood_pickaxe', 'make_stone_pickaxe', 'make_iron_pickaxe',
    'make_wood_sword', 'make_stone_sword', 'make_iron_sword']

ACHIEVEMENTS = [
    'collect_coal', 'collect_diamond', 'collect_drink', 'collect_iron',
    'collect_sapling', 'collect_stone', 'collect_wood', 'defeat_skeleton',
    'defeat_zombie', 'eat_cow', 'eat_plant', 'make_iron_pickaxe',
    'make_iron_sword', 'make_stone_pickaxe', 'make_stone_sword',
    'make_wood_pickaxe', 'make_wood_sword', 'place_furnace', 'place_plant',
    'place_stone', 'place_table', 'wake_up']

INVENTORY = [
    'health', 'food', 'drink', 'energy', 'sapling', 'wood', 'stone', 'coal',
    'iron', 'diamond', 'wood_pickaxe', 'stone_pickaxe', 'iron_pickaxe',
    'wood_sword', 'stone_sword', 'iron_sword']

_NAME_RE = re.compile(r'(?P<stamp>\d{8}T\d{6})-ach(?P<ach>\d+)-len(?P<len>\d+)\.npz$')


@dataclass
class Episode:
    path: Path
    group: str            # 'adult', 'child', or the agent folder's prefix
    participant: str      # 'part14', 'm35', 'seed1', 'R16'
    is_trial: bool
    image: np.ndarray     # (T, 64, 64, 3) uint8
    semantic: np.ndarray  # (T, 64, 64) uint8 material/object ids
    player_pos: np.ndarray  # (T, 2) int
    action: np.ndarray    # (T,) int, stock Crafter indices
    reward: np.ndarray    # (T,) float
    achievements: np.ndarray  # (T, 22) int, cumulative counts, ACHIEVEMENTS order
    inventory: np.ndarray     # (T, 16) int, INVENTORY order

    def __len__(self) -> int:
        return len(self.action)

    @property
    def action_names(self) -> list[str]:
        return [STOCK_ACTIONS[a] for a in self.action]

    @property
    def n_unlocked(self) -> int:
        return int((self.achievements[-1] > 0).sum())


def _classify(path: Path) -> tuple[str, str, bool]:
    folder = path.parent.name
    dataset = path.parent.parent.name
    if path.parent.parent.parent.name == 'humans':
        group = 'adult' if dataset.startswith('adults') else 'child'
        participant, _, phase = folder.rpartition('_')
        return group, participant, phase == 'trial'
    return dataset.split('_')[0], folder, False


def load_episode(path: str | Path) -> Episode:
    path = Path(path)
    d = np.load(path, allow_pickle=True)
    group, participant, is_trial = _classify(path)
    ach = np.stack([d[f'achievement_{k}'] for k in ACHIEVEMENTS], 1)
    inv = np.stack([d[f'ainventory_{k}'] for k in INVENTORY], 1)
    return Episode(
        path=path, group=group, participant=participant, is_trial=is_trial,
        image=d['image'][1:], semantic=d['semantic'][1:],
        player_pos=d['player_pos'][1:], action=d['action'][1:].astype(np.int64),
        reward=d['reward'][1:].astype(np.float64),
        achievements=ach[1:].astype(np.int64), inventory=inv[1:].astype(np.int64))


def episode_paths(root: str | Path, group: str | None = None,
                  include_trial: bool = False) -> list[Path]:
    """All episode files under ``root`` (the dataset checkout), sorted.

    ``group`` filters on the value ``load_episode`` would report
    ('adult', 'child', 'rewagent', ...). Trial episodes are skipped unless asked for.
    """
    root = Path(root)
    logs = root / 'gameplay_logs' if (root / 'gameplay_logs').is_dir() else root
    out = []
    for p in sorted(logs.rglob('*.npz')):
        if not _NAME_RE.search(p.name):
            continue
        g, _, trial = _classify(p)
        if group is not None and g != group:
            continue
        if trial and not include_trial:
            continue
        out.append(p)
    return out


def iter_episodes(root: str | Path, group: str | None = None,
                  include_trial: bool = False) -> Iterator[Episode]:
    for p in episode_paths(root, group, include_trial):
        yield load_episode(p)


def unlocks(ep: Episode, first_only: bool = False) -> list[tuple[int, str]]:
    """Steps at which an achievement counter went up, as ``(t, name)``.

    ``t`` is the index of the step whose action produced the unlock, so
    ``ep.action[:t + 1]`` is the behaviour that earned it. These are the
    natural option terminations: the segment between two unlocks is one
    demonstration of 'get the next achievement'. With ``first_only`` only the
    first time each achievement is reached in the episode is returned.
    """
    counts = np.vstack([np.zeros((1, len(ACHIEVEMENTS)), dtype=np.int64), ep.achievements])
    rises = np.diff(counts, axis=0) > 0
    out = []
    seen: set[str] = set()
    for t, j in zip(*np.nonzero(rises)):
        name = ACHIEVEMENTS[j]
        if first_only and name in seen:
            continue
        seen.add(name)
        out.append((int(t), name))
    return out


def stock_to_env(actions: Sequence[int] | np.ndarray,
                 env_actions: Sequence[str] | None = None) -> np.ndarray:
    """Remap logged (stock, 17-way) action indices to the env's action indices.

    ``env_actions`` defaults to ``crafter.constants.actions`` from the installed
    simple-crafter. Raises if a logged action has no counterpart in the env.
    """
    if env_actions is None:
        import crafter  # simple-crafter
        env_actions = list(crafter.constants.actions)
    index = {name: i for i, name in enumerate(env_actions)}
    table = np.full(len(STOCK_ACTIONS), -1, dtype=np.int64)
    for i, name in enumerate(STOCK_ACTIONS):
        if name in index:
            table[i] = index[name]
    actions = np.asarray(actions, dtype=np.int64)
    out = table[actions]
    if (out < 0).any():
        bad = sorted({STOCK_ACTIONS[a] for a in actions[out < 0]})
        raise ValueError(f'logged actions not in this env: {bad}')
    return out
