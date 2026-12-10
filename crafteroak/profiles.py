"""Behaviour profiles per group (Q3): order, time, space, death.

    python -m crafteroak.profiles data/humans_in_crafter_data runs/rec
    python -m crafteroak.profiles data/humans_in_crafter_data --group adult --group rewagent

Every number here comes from the shared log format (``load_episode``), so the
dataset's humans and agents and our own recordings (``recorder.py``) go through
the same code. One row is one episode (one life); tables give the median
[q1, q3] over episodes unless they say otherwise.

**Episodes.** Humans: all non-trial episodes. DQN agents (extrinsic, NovelD,
APT): the final checkpoint, i.e. the last 5 evaluation episodes of each of the
13 seeds. Random agent and our recordings: all episodes.

**Per episode:**

- order: the first-unlock sequence (``unlocks(first_only=True)``), the step of
  each first unlock, and the gap between consecutive first unlocks.
- time: the share of steps asleep, idle (``noop``), moving, ``do``, crafting or
  placing, and pressing ``sleep``. Asleep wins over the pressed action, since
  the env ignores input while the player sleeps (read from the player sprite,
  ``metrics.facing``). Also the share of moves that did not move (blocked).
- space: cells moved (steps whose position changed), revisit rate (share of
  those steps that land on a cell already stood on this episode), distinct
  cells stood on, and the share of the 64x64 map that was ever inside the
  9x7 view, over the whole episode and over its first 200 steps.
- death: whether the episode ended with health 0, at which step, whether the
  player was asleep, and the cause (``death_cause``).
"""
from __future__ import annotations

import argparse
import collections
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .data import ACHIEVEMENTS, STOCK_ACTIONS, Episode, _classify, episode_paths, load_episode, unlocks
from .metrics import GROUP_LABELS, SLEEPING, facing

GROUP_LABELS = {**GROUP_LABELS, 'oak': 'scripted OaK',
                'oakbc': 'learned OaK, BC + RL', 'oakscratch': 'learned OaK, scratch',
                'oakbcmem': 'learned OaK, BC + RL, memory',
                'oakscratchmem': 'learned OaK, scratch, memory',
                # #7: the manager's goal order (fixed ORDER, or sampled from a prior)
                **{f'oak{w}{p}': f"{'scripted' if not w else 'learned'} OaK, {o} order"
                   for w in ('', 'bc') for p, o in (('order', 'tech-tree'), ('uniform', 'uniform'),
                                                     ('adult', 'adult-prior'), ('child', 'child-prior'))}}
DQN_GROUPS = ('rewagent', 'noveldagent', 'aptagent')
FINAL_EPISODES = 5          # per DQN seed: one evaluation round at the last checkpoint
MAP = 64
VIEW = (4, 3)               # half-width, half-height of the 9x7 world view
EARLY = 200                 # step budget for the step-matched "map seen"

LAVA, ZOMBIE, SKELETON, ARROW = 7, 15, 16, 17
NEIGHBOURS = ((1, 0), (-1, 0), (0, 1), (0, -1))
CATEGORIES = ('asleep', 'idle', 'move', 'do', 'craft', 'sleep')
_CATEGORY = {'noop': 'idle', 'do': 'do', 'sleep': 'sleep',
             **{a: 'move' for a in STOCK_ACTIONS if a.startswith('move_')},
             **{a: 'craft' for a in STOCK_ACTIONS if a.startswith(('place_', 'make_'))}}
CAUSES = ('zombie', 'zombie or vitals', 'arrow', 'lava', 'vitals', 'other', 'alive')
VITALS = ('food', 'drink', 'energy')    # INVENTORY[1:4]


# --- one episode ----------------------------------------------------------

def death_cause(ep: Episode) -> str:
    """Why the episode ended, from its last few records.

    Health only changes by: lava (straight to 0 when the player steps on it),
    a zombie hit (2, or 7 asleep, from a zombie at Manhattan distance 1 that
    is off its cooldown), an arrow (2; it removes itself on impact, so it is
    not in the last frame), and the slow -1 drain while food, drink or energy
    is at 0. Objects update from a snapshot, so whatever hits on the last step
    was already on the map in the frame before. Checked in this order:

    - ``alive``: last health > 0 (time limit, or the agent ended the episode).
    - ``lava``: the last action was a move and the player now stands where the
      previous frame shows lava.
    - ``arrow``: an arrow was flying at the player (``incoming_arrow``). It is
      certain to hit, while an adjacent zombie may be on its cooldown.
    - ``zombie``: a zombie is adjacent at the end, and the drop is more than 1
      or no vital is at 0. ``zombie or vitals`` when the drop is 1 and a vital
      is at 0: a zombie hit at health 1 and the drain look the same.
    - ``zombie`` also when a zombie was within 2 cells in the frame before
      (close enough to step in and hit; it can despawn in the same step) and
      the drop is not a plain drain.
    - ``arrow`` for any other drop of 2 or more.
    - ``vitals``: a drop of 1 with food, drink or energy at 0
      (``vitals_at_death`` says which).
    - ``other``: anything else (a drop of 1 with nothing to explain it).
    """
    h = ep.inventory[:, 0]
    if h[-1] > 0:
        return 'alive'
    prev = h[-2] if len(h) > 1 else 9
    drop = int(prev - h[-1])
    x, y = (int(v) for v in ep.player_pos[-1])
    if len(ep) > 1 and STOCK_ACTIONS[ep.action[-1]].startswith('move_') and ep.semantic[-2, x, y] == LAVA:
        return 'lava'

    def adjacent(sem, obj):
        return any(0 <= x + dx < MAP and 0 <= y + dy < MAP and sem[x + dx, y + dy] == obj
                   for dx, dy in NEIGHBOURS)

    vital_zero = bool((ep.inventory[-2 if len(h) > 1 else -1, 1:4] == 0).any())
    if incoming_arrow(ep):
        return 'arrow'
    if adjacent(ep.semantic[-1], ZOMBIE):
        return 'zombie or vitals' if drop == 1 and vital_zero else 'zombie'
    near_before = len(h) > 1 and any(
        ep.semantic[-2, i, j] == ZOMBIE
        for i in range(max(0, x - 2), min(MAP, x + 3)) for j in range(max(0, y - 2), min(MAP, y + 3))
        if abs(i - x) + abs(j - y) <= 2)
    if near_before and not (drop == 1 and vital_zero):
        return 'zombie'
    if drop >= 2:
        return 'arrow'
    if drop == 1 and vital_zero:
        return 'vitals'
    return 'other'


def incoming_arrow(ep: Episode) -> bool:
    """Was an arrow about to hit the player's final cell? See ``death_cause``."""
    if len(ep) < 2:
        return False
    x, y = (int(v) for v in ep.player_pos[-1])
    sem = ep.semantic
    for dx, dy in NEIGHBOURS:
        ax, ay, bx, by = x + dx, y + dy, x + 2 * dx, y + 2 * dy   # arrow cell, the cell before it
        if not (0 <= ax < MAP and 0 <= ay < MAP and sem[-2, ax, ay] == ARROW):
            continue
        if not (0 <= bx < MAP and 0 <= by < MAP):
            continue
        if sem[-2, bx, by] == SKELETON or (len(ep) > 2 and sem[-3, bx, by] == ARROW):
            return True
    return False


def vitals_at_death(ep: Episode) -> tuple[str, ...]:
    """Which of food, drink, energy were at 0 just before the last step."""
    row = ep.inventory[-2 if len(ep) > 1 else -1, 1:4]
    return tuple(v for v, n in zip(VITALS, row) if n == 0)


def seen_cells(pos: np.ndarray) -> np.ndarray:
    """(64, 64) bool: cells that were ever inside the 9x7 view centred on ``pos``."""
    seen = np.zeros((MAP, MAP), bool)
    for x, y in {(int(a), int(b)) for a, b in pos}:
        seen[max(0, x - VIEW[0]):x + VIEW[0] + 1, max(0, y - VIEW[1]):y + VIEW[1] + 1] = True
    return seen


def profile(ep: Episode) -> dict:
    """The per-episode numbers the group tables are built from."""
    T = len(ep)
    asleep = facing(ep) == SLEEPING
    cats = np.array([_CATEGORY[a] for a in ep.action_names], dtype=object)  # not <U5: 'asleep' is longer
    cats[asleep] = 'asleep'
    share = {c: float((cats == c).mean()) for c in CATEGORIES}

    pos = ep.player_pos.astype(np.int64)
    moved = np.r_[False, (pos[1:] != pos[:-1]).any(1)]
    visited, revisits = set(), 0
    for t, (x, y) in enumerate(pos.tolist()):
        if moved[t] and (x, y) in visited:
            revisits += 1
        visited.add((x, y))
    n_moved = int(moved.sum())
    move_steps = cats == 'move'

    order = unlocks(ep, first_only=True)
    steps = [t for t, _ in order]
    cause = death_cause(ep)
    return dict(
        length=T,
        order=tuple(k for _, k in order),
        first_step={k: t for t, k in order},
        gaps=list(np.diff([-1] + steps)),          # steps to the first unlock, then between unlocks
        share=share,
        blocked=float((~moved[move_steps]).mean()) if move_steps.any() else float('nan'),
        moved=n_moved,
        moved_per_100=100 * n_moved / T,
        revisit=revisits / n_moved if n_moved else float('nan'),
        cells=len(visited),
        seen=float(seen_cells(pos).mean()),
        seen_early=float(seen_cells(pos[:EARLY]).mean()),
        died=cause != 'alive',
        death_step=T if cause != 'alive' else None,
        death_asleep=bool(asleep[-2 if T > 1 else -1]) if cause != 'alive' else None,  # a hit wakes the player
        cause=cause,
        vitals=vitals_at_death(ep) if cause in ('vitals', 'zombie or vitals') else (),
    )


# --- order between groups -------------------------------------------------

def edit_distance(a: tuple, b: tuple) -> int:
    """Levenshtein distance between two sequences."""
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def norm_edit(a: tuple, b: tuple) -> float:
    """Edit distance divided by the longer length; 0 for two empty sequences."""
    n = max(len(a), len(b))
    return edit_distance(a, b) / n if n else 0.0


def order_distance(seqs_a: list[tuple], seqs_b: list[tuple], prefix: int | None = None) -> float:
    """Mean normalised edit distance over all pairs (excluding self-pairs when a is b)."""
    if prefix is not None:
        seqs_a = [s[:prefix] for s in seqs_a]
        seqs_b = [s[:prefix] for s in seqs_b]
    same = seqs_a is seqs_b or seqs_a == seqs_b
    tot, n = 0.0, 0
    for i, a in enumerate(seqs_a):
        for j, b in enumerate(seqs_b):
            if same and j <= i:
                continue
            tot += norm_edit(a, b)
            n += 1
    return tot / n if n else float('nan')


# --- selecting and scoring episodes ---------------------------------------

def select(roots: list[Path], groups: list[str] | None, final: int = FINAL_EPISODES) -> dict[str, list[Path]]:
    """``group -> episode paths``; DQN seeds cut to their last ``final`` episodes."""
    by_part: dict[tuple[str, str], list[Path]] = collections.defaultdict(list)
    for root in roots:
        for p in episode_paths(root):
            g, part, _ = _classify(p)
            if groups is None or g in groups:
                by_part[g, part].append(p)
    out: dict[str, list[Path]] = collections.defaultdict(list)
    for (g, _), paths in sorted(by_part.items()):
        paths.sort(key=lambda p: p.name)   # timestamps: training order
        out[g].extend(paths[-final:] if g in DQN_GROUPS and final else paths)
    return dict(out)


def _profile_path(p: Path) -> dict:
    return profile(load_episode(p))


def _q(x, fmt: str = '.2f') -> str:
    x = np.asarray([v for v in x if v is not None], dtype=float)
    x = x[~np.isnan(x)]
    if not len(x):
        return '–'
    q1, m, q3 = np.percentile(x, [25, 50, 75])
    return f'{m:{fmt}} [{q1:{fmt}}, {q3:{fmt}}]'


def _pct(x: float) -> str:
    return f'{100 * x:.0f}%'


# --- report ---------------------------------------------------------------

def report(res: dict[str, list[dict]], max_pairs: int = 150, seed: int = 0) -> str:
    order = [g for g in list(GROUP_LABELS) if g in res] + sorted(set(res) - set(GROUP_LABELS))
    lab = {g: GROUP_LABELS.get(g, g) for g in order}
    out = []
    w = out.append

    w('### Episodes\n')
    w('| group | episodes | length | achievements |')
    w('|---|---|---|---|')
    for g in order:
        rs = res[g]
        w(f'| {lab[g]} | {len(rs)} | {_q([r["length"] for r in rs], ".0f")} | '
          f'{_q([len(r["order"]) for r in rs], ".0f")} |')

    w('\n### Time allocation (share of steps, median [q1, q3])\n')
    w('| group | ' + ' | '.join(CATEGORIES) + ' | blocked moves |')
    w('|---|' + '---|' * (len(CATEGORIES) + 1))
    for g in order:
        rs = res[g]
        cells = [_q([100 * r['share'][c] for r in rs], '.0f') for c in CATEGORIES]
        w(f'| {lab[g]} | ' + ' | '.join(cells) + f' | {_q([100 * r["blocked"] for r in rs], ".0f")} |')
    w('\nAll in %. Asleep counts steps the sprite shows the player asleep, whatever was pressed.')

    w('\n### Steps to unlock\n')
    w('| group | to first unlock | between first unlocks | collect_wood | place_table | make_wood_pickaxe | collect_stone | collect_drink | eat_cow |')
    w('|---|---|---|---|---|---|---|---|---|')
    for g in order:
        rs = res[g]
        firsts = [r['gaps'][0] for r in rs if r['gaps']]
        between = [x for r in rs for x in r['gaps'][1:]]
        ks = ('collect_wood', 'place_table', 'make_wood_pickaxe', 'collect_stone', 'collect_drink', 'eat_cow')
        cells = [_q([r['first_step'][k] for r in rs if k in r['first_step']], '.0f') for k in ks]
        w(f'| {lab[g]} | {_q(firsts, ".0f")} | {_q(between, ".0f")} | ' + ' | '.join(cells) + ' |')
    w('\nStep of the first unlock of each achievement, over the episodes that reach it.')

    w('\n### Space\n')
    w(f'| group | cells moved | moves per 100 steps | revisit rate | distinct cells | map seen | map seen, first {EARLY} steps |')
    w('|---|---|---|---|---|---|---|')
    for g in order:
        rs = res[g]
        w(f'| {lab[g]} | {_q([r["moved"] for r in rs], ".0f")} | {_q([r["moved_per_100"] for r in rs], ".0f")} | '
          f'{_q([r["revisit"] for r in rs])} | {_q([r["cells"] for r in rs], ".0f")} | '
          f'{_q([100 * r["seen"] for r in rs], ".1f")}% | {_q([100 * r["seen_early"] for r in rs], ".1f")}% |')

    w('\n### Death\n')
    w('| group | died | step of death | asleep at death | ' + ' | '.join(CAUSES[:-1]) + ' | vital at 0 (vitals deaths) |')
    w('|---|---|---|---|' + '---|' * (len(CAUSES) - 1) + '---|')
    for g in order:
        rs = res[g]
        dead = [r for r in rs if r['died']]
        n = len(dead) or 1
        cause = collections.Counter(r['cause'] for r in dead)
        vit = collections.Counter(v for r in dead if r['cause'] == 'vitals' for v in r['vitals'])
        n_vit = cause['vitals'] or 1
        w(f'| {lab[g]} | {_pct(len(dead) / len(rs))} | {_q([r["death_step"] for r in dead], ".0f")} | '
          f'{_pct(sum(r["death_asleep"] for r in dead) / n)} | '
          + ' | '.join(_pct(cause[c] / n) for c in CAUSES[:-1]) + ' | '
          + ', '.join(f'{v} {_pct(vit[v] / n_vit)}' for v in VITALS) + ' |')
    w('\nCause shares are of the episodes that died. Several vitals can be at 0 at once.')

    w('\n### Achievement order: reach rate and median position in the first-unlock sequence\n')
    reached = {g: collections.Counter(k for r in res[g] for k in r['order']) for g in order}
    rank = {g: collections.defaultdict(list) for g in order}
    for g in order:
        for r in res[g]:
            for i, k in enumerate(r['order'], 1):
                rank[g][k].append(i)
    keys = sorted({k for g in order for k in reached[g]}, key=lambda k: -sum(reached[g][k] / len(res[g]) for g in order))
    w('| achievement | ' + ' | '.join(lab[g] for g in order) + ' |')
    w('|---|' + '---|' * len(order))
    for k in keys:
        cells = []
        for g in order:
            rate = reached[g][k] / len(res[g])
            cells.append(f'{_pct(rate)} #{np.median(rank[g][k]):.0f}' if rank[g][k] else '–')
        w(f'| {k} | ' + ' | '.join(cells) + ' |')
    w('\nEach cell: share of episodes that unlock it, and its median position (#1 = first unlock).')

    rng = random.Random(seed)
    seqs = {g: [r['order'] for r in (rng.sample(res[g], max_pairs) if len(res[g]) > max_pairs else res[g])]
            for g in order}
    for prefix, title in ((None, 'whole sequence'), (3, 'first 3 unlocks')):
        w(f'\n### Order distance between groups, {title}\n')
        w('| | ' + ' | '.join(lab[g] for g in order) + ' |')
        w('|---|' + '---|' * len(order))
        for a in order:
            w(f'| {lab[a]} | ' + ' | '.join(f'{order_distance(seqs[a], seqs[b], prefix):.2f}' for b in order) + ' |')
    w(f'\nMean edit distance over episode pairs, divided by the longer sequence (0 = same order, '
      f'1 = nothing in common); diagonal = within the group. At most {max_pairs} episodes per group.')
    return '\n'.join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('roots', type=Path, nargs='+', help='dataset checkout and/or recorder folders')
    ap.add_argument('--group', action='append', help='group to include (repeatable); default all')
    ap.add_argument('--final', type=int, default=FINAL_EPISODES,
                    help='last episodes per DQN seed (0 = all checkpoints)')
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()

    sel = select(args.roots, args.group, args.final)
    jobs = [(g, p) for g, ps in sel.items() for p in ps]
    with ProcessPoolExecutor(args.workers) as ex:
        profs = list(ex.map(_profile_path, [p for _, p in jobs], chunksize=8))
    res: dict[str, list[dict]] = collections.defaultdict(list)
    for (g, _), r in zip(jobs, profs):
        res[g].append(r)
    print(report(dict(res)))


if __name__ == '__main__':
    main()
