"""The paper's exploration scores: state entropy, information gain, empowerment.

    python -m crafteroak.metrics data/humans_in_crafter_data
    python -m crafteroak.metrics data/humans_in_crafter_data --group adult --curves 10
    python -m crafteroak.metrics runs/rec                 # our recordings

A reimplementation of Lidayan et al. (PNAS 2026, arXiv 2503.23631, Sec 2.3) on
``load_episode``, using the dataset's ``examples/`` scripts as a reference.

**State.** ``(facing, inventory[12], status gain[4])``: the semantic id of the
cell the player faces (20 while asleep), the 12 item counts, and how much
health/food/drink/energy went up on this step. Only steps whose action is not
``noop`` or a move go into the transition table ``N(s, a, s')``. The details
match ``examples/preprocessing.py``: the action at record ``t + 1`` takes ``s_t``
to ``s_{t+1}``; the gain is ``max(status_{t+1} - status_t, 0)`` stored on ``s``,
and ``s'`` has gains zeroed; facing is read from the arrow pixels of the player
sprite, which matches the move history on every frame it labels.

**Scores**, per participant (a person, or one agent seed / random-agent folder):

- entropy: of the state marginal of the table summed over all episodes so
  far (nats). Overall = after the last episode.
- information gain: per episode, the mean over its transitions of
  ``log(1 + N_e(s,a)) - log(1 + N_{e-1}(s,a))`` with cumulative counts.
  Overall = mean over episodes (episodes with no transitions are skipped).
- empowerment: sum over states of the 1-step channel capacity
  ``max_p(a) I(S'; A | s)`` (bits, Blahut-Arimoto) under the cumulative
  ``p(s'|s,a)``; untried actions go to a uniform next state, as in the paper.

**Where this differs from the shipped ``empowerment.py``.** That script passes
the ``(action, next state)`` slice to Blahut-Arimoto untransposed, so it
maximises over a distribution on next states, not actions. It also gives
untried actions a near-zero row instead of a uniform one. Here the paper's
definition is followed. With unexplored actions uniform, only the observed
next states and one "anything else" bucket matter, so each state's channel
is at most ``(tried + 1) x (seen + 1)`` and the whole table solves in seconds.

Agent seeds are cut to 25 episodes spread evenly over training, as in the paper.
"""
from __future__ import annotations

import argparse
import collections
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .data import Episode, _classify, episode_paths, load_episode

SLEEPING = 20                       # facing token for frames with no arrow (asleep)
MOVES = 4                           # stock indices 0..4: noop and the four moves
ACTIONS = (5, 6, 8, 9, 10, 11, 12, 14)  # non-move actions simple-crafter has, stock indices
STATUS = slice(0, 4)                # health, food, drink, energy in INVENTORY order
ITEMS = slice(4, 16)

GROUP_LABELS = {'randomagent': 'random', 'aptagent': 'APT', 'noveldagent': 'NovelD',
                'rewagent': 'extrinsic DQN', 'child': 'children', 'adult': 'adults'}

Table = collections.Counter  # (s, a, s') -> count


# --- state representation -------------------------------------------------

FACINGS = ((-1, 0), (1, 0), (0, -1), (0, 1))  # facing_dirs codes 0..3; 4 = no arrow (asleep)


def facing_dirs(image: np.ndarray) -> np.ndarray:
    """(T,) index into ``FACINGS`` of the way the player faces; 4 when no arrow shows.

    The player sprite sits at rows 21..27, cols 28..34 of the 64x64 image; its
    facing arrow is yellow (R, G >= 110, B <= 100) on the side it faces.
    """
    img = image
    r, c = 63 // 2 - 63 // 9, 63 // 2
    arrows = (   # FACINGS order -> 4 arrow pixels
        np.concatenate([img[:, r, c - 3, None], img[:, r - 1:r + 2, c - 2]], 1),
        np.concatenate([img[:, r, c + 3, None], img[:, r - 1:r + 2, c + 2]], 1),
        np.concatenate([img[:, r - 3, c, None], img[:, r - 2, c - 1:c + 2]], 1),
        np.concatenate([img[:, r + 3, c, None], img[:, r + 2, c - 1:c + 2]], 1),
    )
    out = np.full(len(img), len(FACINGS), dtype=np.int64)
    for i, pix in enumerate(arrows):
        out[((pix[..., 0] >= 110) & (pix[..., 1] >= 110) & (pix[..., 2] <= 100)).all(1)] = i
    return out


def facing(ep: Episode) -> np.ndarray:
    """(T,) semantic id of the cell the player faces; SLEEPING when no arrow shows."""
    code = facing_dirs(ep.image)
    sem = np.pad(ep.semantic, ((0, 0), (1, 1), (1, 1)))  # outside the map reads 0
    x, y = ep.player_pos[:, 0] + 1, ep.player_pos[:, 1] + 1
    t = np.arange(len(ep))
    out = np.full(len(ep), SLEEPING, dtype=np.int64)
    for i, (dx, dy) in enumerate(FACINGS):
        hit = code == i
        out[hit] = sem[t[hit], x[hit] + dx, y[hit] + dy]
    return out


def states(ep: Episode) -> np.ndarray:
    """(T, 17) int: facing, 12 item counts, 4 status values (raw, not gains)."""
    return np.column_stack([facing(ep), ep.inventory[:, ITEMS], ep.inventory[:, STATUS]])


def transition_table(ep: Episode) -> Table:
    rep = states(ep)
    table = Table()
    for t in np.nonzero(ep.action[1:] > MOVES)[0]:
        s, s2 = rep[t].copy(), rep[t + 1].copy()
        s[-4:] = np.maximum(s2[-4:] - s[-4:], 0)
        s2[-4:] = 0
        table[(tuple(s.tolist()), int(ep.action[t + 1]), tuple(s2.tolist()))] += 1
    return table


# --- the three scores -----------------------------------------------------

def entropy(table: Table) -> float:
    marg = collections.Counter()
    for (s, _, _), n in table.items():
        marg[s] += n
    if not marg:
        return 0.0
    p = np.array(list(marg.values()), dtype=float)
    p /= p.sum()
    return float(-(p * np.log(p)).sum())


def info_gain(episode: Table, before: Table) -> float:
    """Mean per-transition gain in ``log(1 + N(s,a))`` from this episode; nan if empty."""
    now, prev = collections.Counter(), collections.Counter()
    for (s, a, _), n in episode.items():
        now[s, a] += n
    for (s, a, _), n in before.items():
        if (s, a) in now:
            prev[s, a] += n
    total = sum(now.values())
    if total == 0:
        return float('nan')
    gain = sum(np.log1p(n + prev[k]) - np.log1p(prev[k]) for k, n in now.items())
    return float(gain / total)


def channel_capacity(p: np.ndarray, tol: float = 1e-6, max_iter: int = 10_000) -> float:
    """Capacity in bits of the channel ``p[x, y] = p(y|x)`` (rows sum to 1), Blahut-Arimoto."""
    if p.shape[0] < 2:
        return 0.0
    q = np.full(p.shape[0], 1 / p.shape[0])
    logp = np.log(np.where(p > 0, p, 1))
    for _ in range(max_iter):
        r = q @ p
        d = (p * (logp - np.log(np.where(r > 0, r, 1)))).sum(1)  # KL(p(.|x) || r), nats
        lo, hi = np.log(q @ np.exp(d)), d.max()
        if hi - lo < tol:
            break
        q = q * np.exp(d)
        q /= q.sum()
    return max(float(lo), 0.0) / np.log(2)


def empowerment(table: Table) -> float:
    """Sum over states of the 1-step empowerment, bits."""
    n_states = len({s for s, _, _ in table} | {s2 for _, _, s2 in table})
    out: dict = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
    for (s, a, s2), n in table.items():
        out[s][a][s2] += n
    total = 0.0
    for by_action in out.values():
        nexts = sorted({s2 for c in by_action.values() for s2 in c})
        col = {s2: j for j, s2 in enumerate(nexts)}
        k = len(nexts)
        rows = []
        for c in by_action.values():
            row = np.zeros(k + 1)
            for s2, n in c.items():
                row[col[s2]] = n
            rows.append(row / row.sum())
        if len(by_action) < len(ACTIONS):   # untried action: uniform over all states
            rows.append(np.r_[np.full(k, 1 / n_states), (n_states - k) / n_states])
        total += channel_capacity(np.array(rows))
    return total


# --- per participant ------------------------------------------------------

def participant_curves(tables: list[Table], curves: bool = True) -> dict:
    """Per-episode scores over a participant's episodes, in play order.

    Entropy and empowerment are on the running total of the tables; with
    ``curves=False`` empowerment is only computed after the last episode.
    """
    cum = Table()
    ent, ig, emp = [], [], []
    for i, t in enumerate(tables):
        ig.append(info_gain(t, cum))
        cum.update(t)
        ent.append(entropy(cum))
        if curves or i == len(tables) - 1:
            emp.append(empowerment(cum))
    return dict(entropy=ent, info_gain=ig, empowerment=emp)


def participants(root: Path, groups: list[str] | None, include_trial: bool,
                 agent_episodes: int) -> dict[tuple[str, str], list[Path]]:
    """``(group, participant) -> episode paths`` in play order; seeds subsampled."""
    out: dict[tuple[str, str], list[Path]] = collections.defaultdict(list)
    for p in episode_paths(root, include_trial=include_trial):
        g, part, _ = _classify(p)
        if groups is None or g in groups:
            out[g, part].append(p)
    for key, paths in out.items():
        paths.sort(key=lambda p: p.name)   # timestamps: trial before actual, training order
        if key[1].startswith('seed') and agent_episodes and len(paths) > agent_episodes:
            idx = np.unique(np.linspace(0, len(paths) - 1, agent_episodes).round().astype(int))
            out[key] = [paths[i] for i in idx]
    return dict(out)


def _score(args: tuple[list[Path], bool]) -> dict:
    paths, curves = args
    return participant_curves([transition_table(load_episode(p)) for p in paths], curves)


def _q(x) -> str:
    x = np.asarray(x, dtype=float)
    q1, m, q3 = np.nanpercentile(x, [25, 50, 75])
    return f'{m:.2f} [{q1:.2f}, {q3:.2f}]'


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('root', type=Path)
    ap.add_argument('--group', action='append', help='group to include (repeatable); default all')
    ap.add_argument('--include-trial', action='store_true', help="count humans' first ~2 min too")
    ap.add_argument('--agent-episodes', type=int, default=25,
                    help='episodes per agent seed, spread evenly over training (0 = all)')
    ap.add_argument('--curves', type=int, default=0, metavar='E',
                    help='also print median scores after each of the first E episodes')
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()

    parts = participants(args.root, args.group, args.include_trial, args.agent_episodes)
    keys = sorted(parts)
    with ProcessPoolExecutor(args.workers) as ex:
        res = dict(zip(keys, ex.map(_score, [(parts[k], bool(args.curves)) for k in keys])))

    by_group = collections.defaultdict(list)
    for (g, _), r in res.items():
        by_group[g].append(r)
    order = list(GROUP_LABELS) + sorted(set(by_group) - set(GROUP_LABELS))
    print('Per participant, median [q1, q3]. Entropy in nats, empowerment in bits summed over states.\n')
    print('| group | participants | episodes | entropy | information gain | empowerment |')
    print('|---|---|---|---|---|---|')
    for g in (g for g in order if g in by_group):
        rs = by_group[g]
        print(f'| {GROUP_LABELS.get(g, g)} | {len(rs)} | {sum(len(r["entropy"]) for r in rs)} | '
              f'{_q([r["entropy"][-1] for r in rs])} | {_q([np.nanmean(r["info_gain"]) for r in rs])} | '
              f'{_q([r["empowerment"][-1] for r in rs])} |')

    if args.curves:
        for name in ('entropy', 'info_gain', 'empowerment'):
            print(f'\n{name} after episode e (median over participants that reached e)')
            print('| group | ' + ' | '.join(str(e + 1) for e in range(args.curves)) + ' |')
            print('|---|' + '---|' * args.curves)
            for g in (g for g in order if g in by_group):
                cells = []
                for e in range(args.curves):
                    v = [r[name][e] for r in by_group[g] if len(r[name]) > e]
                    cells.append(f'{np.nanmedian(v):.2f}' if v else '')
                print(f'| {GROUP_LABELS.get(g, g)} | ' + ' | '.join(cells) + ' |')


if __name__ == '__main__':
    main()
