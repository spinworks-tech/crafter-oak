"""GIFs for the results announcements (docs/media/).

Two sources: recorded episodes (runs/rec, the human dataset), upscaled from
64x64, and live worker runs on the evaluation worlds, rendered at full size.
Every clip is one example; captions carry the aggregate numbers.

    CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/make_gifs.py [full opening recipes cow memory prior manager groups objectives mstart near]
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import crafter  # noqa: E402

from crafteroak.data import ACHIEVEMENTS, STOCK_ACTIONS  # noqa: E402
from crafteroak.learned import LearnedWorker, Policy, WorkerEnv  # noqa: E402
from crafteroak.starts import restore  # noqa: E402
from crafteroak.workers import fixture, make_workers, run  # noqa: E402

OUT = Path('docs/media')
SIZE = 256
BAR = 40


def _font():
    try:
        return ImageFont.load_default(size=14)
    except TypeError:
        return ImageFont.load_default()


def panel(frame: np.ndarray, title: str, note: str = '') -> Image.Image:
    img = Image.fromarray(frame).resize((SIZE, SIZE), Image.NEAREST)
    out = Image.new('RGB', (SIZE, SIZE + BAR), (24, 24, 24))
    out.paste(img, (0, BAR))
    d = ImageDraw.Draw(out)
    d.text((6, 3), title, fill=(255, 255, 255), font=_font())
    d.text((6, 21), note, fill=(255, 210, 90), font=_font())
    return out


def side(*panels: Image.Image) -> Image.Image:
    out = Image.new('RGB', (sum(p.width for p in panels) + 8 * (len(panels) - 1), panels[0].height),
                    (0, 0, 0))
    x = 0
    for p in panels:
        out.paste(p, (x, 0))
        x += p.width + 8
    return out


def save(frames: list[Image.Image], name: str, ms: int = 180, hold: int = 15) -> None:
    frames = frames + [frames[-1]] * hold
    pal = [f.convert('P', palette=Image.ADAPTIVE, colors=128) for f in frames]
    pal[0].save(OUT / name, save_all=True, append_images=pal[1:], duration=ms, loop=0, optimize=True)
    print(name, len(frames), 'frames', f'{(OUT / name).stat().st_size / 1e6:.1f} MB')


# -- recorded episodes --------------------------------------------------------

def episode(path: Path):
    d = np.load(path, allow_pickle=True)
    ach = np.stack([d[f'achievement_{k}'] for k in ACHIEVEMENTS], 1)
    return d['image'][1:], d['action'][1:], ach[1:]


def unlock_notes(ach: np.ndarray) -> list[str]:
    notes, last = [], ''
    prev = np.zeros(ach.shape[1])
    for row in ach:
        new = [ACHIEVEMENTS[i] for i in np.nonzero(row > prev)[0]]
        if new:
            last = '+ ' + ', '.join(new)
        notes.append(last)
        prev = np.maximum(prev, row)
    return notes


def scripted_full() -> None:
    paths = sorted(Path('runs/rec/oak_scripted/seed0').glob('*-ach16-*.npz'),
                   key=lambda p: int(p.stem.split('len')[1]))
    img, _, ach = episode(paths[len(paths) // 2])     # median length, not the best run
    notes = unlock_notes(ach)
    frames = [panel(img[t], f'scripted OaK  step {t}  {int((ach[t] > 0).sum())}/22', notes[t])
              for t in range(0, len(img), 5)]
    save(frames, 'scripted_oak_16.gif', ms=140)


def adult_opening() -> None:
    """An adult episode whose first three unlocks are wood, table, pickaxe, next to scripted OaK."""
    root = Path('data/humans_in_crafter_data/gameplay_logs')
    best = None
    for p in sorted(root.rglob('*.npz')):
        if 'trial' in p.parent.name or 'adult' not in str(p):
            continue
        img, act, ach = episode(p)
        firsts = sorted((int(np.argmax(ach[:, i] > 0)), ACHIEVEMENTS[i])
                        for i in range(ach.shape[1]) if ach[-1, i] > 0)
        names = [n for _, n in firsts[:3]]
        if names == ['collect_wood', 'place_table', 'make_wood_pickaxe'] and firsts[2][0] < 160:
            best = (p, img, ach, firsts[2][0])
            break
    assert best, 'no adult opening found'
    _, himg, hach, hend = best
    spath = sorted(Path('runs/rec/oak_scripted/seed0').glob('*.npz'))[0]
    simg, _, sach = episode(spath)
    hn, sn = unlock_notes(hach), unlock_notes(sach)
    T = min(hend + 20, len(himg))
    frames = [side(panel(himg[t], f'adult (human)  step {t}', hn[t]),
                   panel(simg[min(t, len(simg) - 1)], f'scripted OaK  step {t}', sn[min(t, len(simg) - 1)]))
              for t in range(0, T, 2)]
    save(frames, 'opening_adult_vs_oak.gif', ms=180)


def failed_recipes() -> None:
    """The longest run of make_* presses in a learned OaK (BC + RL) episode."""
    best = (0, None, 0)
    for p in sorted(Path('runs/rec/oakbc/seed0').glob('*.npz')):
        _, act, _ = episode(p)
        is_make = np.array([STOCK_ACTIONS[a].startswith('make') for a in act])
        run_len, start, i = 0, 0, 0
        while i < len(is_make):
            j = i
            while j < len(is_make) and (is_make[j] or STOCK_ACTIONS[act[j]].startswith('move')) and \
                    is_make[i:j + 1].mean() > 0.5:
                j += 1
            if j - i > best[0]:
                best = (j - i, p, i)
            i = max(j, i + 1)
    n, p, s = best
    img, act, ach = episode(p)
    lo, hi = max(s - 10, 0), min(s + n + 10, len(img))
    frames = [panel(img[t], f'learned OaK (BC + RL)  step {t}', f'pressed: {STOCK_ACTIONS[act[t]]}')
              for t in range(lo, hi)]
    save(frames, 'learned_failed_recipes.gif', ms=220)


def _rec(arm: str, seed: int, ep: int) -> Path:
    """Episode ``ep`` of a recorded arm (files sort in play order; every arm plays the same worlds)."""
    return sorted(Path(f'runs/rec/{arm}/seed{seed}').glob('*.npz'))[ep]


def first_notes(ach: np.ndarray, short: bool = False) -> list[str]:
    """Per step: the latest first unlock, or with ``short`` the first three so far
    (``unlock_notes`` also shows repeats, such as a second piece of wood)."""
    notes, seq = [], []
    for row in ach:
        for i in np.nonzero(row > 0)[0]:
            name = ACHIEVEMENTS[i]
            if name not in seq:
                seq.append(name)
        names = [n.split('_')[-1] for n in seq[:3]]   # short: the opening, as TV measures it
        notes.append(' > '.join(names) if short else (f'+ {seq[-1]}' if seq else ''))
    return notes


def _count(row: np.ndarray) -> int:
    return int((row > 0).sum())


def prior_opening(seed: int = 1, ep: int = 38) -> None:
    """#7: same world, tech-tree order vs goals sampled from the adult unlock order."""
    a, b = (episode(_rec(arm, seed, ep)) for arm in ('oakorder', 'oakadult'))
    na, nb = first_notes(a[2], short=True), first_notes(b[2], short=True)

    def third(ach):
        firsts = sorted(int(np.argmax(ach[:, i] > 0)) for i in range(ach.shape[1]) if ach[-1, i] > 0)
        return firsts[2]
    T = min(max(third(a[2]), third(b[2])) + 15, len(a[0]), len(b[0]))
    frames = [side(panel(a[0][t], f'tech-tree order  step {t}', na[t]),
                   panel(b[0][t], f'adult-prior order  step {t}', nb[t]))
              for t in range(T)]
    save(frames, 'prior_opening.gif', ms=240, hold=20)


def prior_tunnel(seed: int = 1, ep: int = 29, tail: int = 160) -> None:
    """#7: the adult-prior order goes after a skeleton before the safe goals and dies
    to an arrow; the tech-tree order on the same world, at the same steps."""
    safe = ('place_plant', 'place_furnace', 'make_wood_sword', 'collect_coal')
    a, b = (episode(_rec(arm, seed, ep)) for arm in ('oakadult', 'oakorder'))
    na, nb = first_notes(a[2]), first_notes(b[2])
    end = len(a[0])
    frames = []
    for t in range(max(end - tail, 0), end):
        k = min(t, len(b[0]) - 1)
        title, note = f'adult-prior  step {t}  {_count(a[2][t])}/22', na[t]
        if t == end - 1:
            todo = [x.split('_')[-1] for x in safe if a[2][t, ACHIEVEMENTS.index(x)] == 0]
            title, note = f'killed by an arrow, step {t}', 'not done: ' + ', '.join(todo)
        frames.append(side(panel(a[0][t], title, note),
                           panel(b[0][k], f'tech-tree  step {k}  {_count(b[2][k])}/22', nb[k])))
    save(frames, 'prior_tunnel_death.gif', ms=160, hold=30)


def _rec_len(arm: str, seed: int, length: int) -> Path:
    """The recorded episode of ``arm`` with this length. Evaluations run with
    ``--chunks 2`` write two episodes at a time, so file order is not episode
    order; the results json gives the length."""
    paths = list(Path(f'runs/rec/{arm}/seed{seed}').glob(f'*-len{length}.npz'))
    assert len(paths) == 1, (arm, seed, length, paths)
    return paths[0]


def manager_climb(seed: int = 1, length: int = 456) -> None:
    """#8: the flat learned manager (1M PPO steps, achievement reward only) up to
    its last unlock, and the steps after it, when no reward is left."""
    img, _, ach = episode(_rec_len('oakflat', seed, length))
    notes = first_notes(ach)
    last = max(int(np.argmax(ach[:, i] > 0)) for i in range(ach.shape[1]) if ach[-1, i] > 0)
    frames = [panel(img[t], f'learned manager  step {t}  {_count(ach[t])}/22', notes[t])
              for t in range(0, last + 1, 3)]
    save(frames, 'learned_manager_climb.gif', ms=160, hold=20)
    frames = []
    for t in range(last, len(img), 2):
        title, note = f'learned manager  step {t}  {_count(ach[t])}/22', f'{t - last} steps since the last unlock'
        if t >= len(img) - 2:
            title, note = f'exhausted, step {len(img) - 1}', 'no sleep since its last unlock'
        frames.append(panel(img[t], title, note))
    save(frames, 'learned_manager_after_done.gif', ms=160, hold=30)


def clone_opening(seed: int = 1, ep: int = 11, flat_length: int = 526) -> None:
    """#15: same world, the manager cloned on adult choices (no RL) vs the
    flat manager learned from scratch."""
    a = episode(_rec('oakmgrbconly', seed, ep))
    b = episode(_rec_len('oakflat', seed, flat_length))
    na, nb = first_notes(a[2], short=True), first_notes(b[2], short=True)

    def third(ach):
        return sorted(int(np.argmax(ach[:, i] > 0)) for i in range(ach.shape[1]) if ach[-1, i] > 0)[2]
    T = min(max(third(a[2]), third(b[2])) + 15, len(a[0]), len(b[0]))
    frames = [side(panel(a[0][t], f'cloned on adults  step {t}', na[t]),
                   panel(b[0][t], f'learned, scratch  step {t}', nb[t]))
              for t in range(T)]
    save(frames, 'clone_opening.gif', ms=300, hold=20)


def clone_groups(seed: int = 2, ep: int = 1) -> None:
    """#9: same world, the manager cloned on children vs cloned on adults (no RL),
    whole lives. A typical pair: same opening, 7 vs 8 achievements."""
    a = episode(_rec('oakmgrbconlychild', seed, ep))
    b = episode(_rec('oakmgrbconly', seed, ep))
    na, nb = first_notes(a[2]), first_notes(b[2])
    T = max(len(a[0]), len(b[0]))
    frames = []
    for t in [*range(0, T - 1, 2), T - 1]:
        pa = []
        for label, (img, _, ach), notes in (('cloned on children', a, na), ('cloned on adults', b, nb)):
            k = min(t, len(img) - 1)
            title = f'{label}  step {k}  {_count(ach[k])}/22'
            pa.append(panel(img[k], title, 'died' if k == len(img) - 1 else notes[k]))
        frames.append(side(*pa))
    save(frames, 'clone_child_vs_adult.gif', ms=140, hold=30)


def both_groups(seed: int = 2, ep: int = 30) -> None:
    """#9: same world, manager and workers both cloned on children vs on adults
    (no RL, idles kept). The caption counts the share of steps spent idle."""
    from crafteroak.data import load_episode
    runs = [('cloned on children', 'oakbothchild'), ('cloned on adults', 'oakbothadult')]
    eps = [(label, episode(_rec(arm, seed, ep)), load_episode(_rec(arm, seed, ep)).action_names)
           for label, arm in runs]
    T = max(len(e[0]) for _, e, _ in eps)
    frames = []
    for t in [*range(0, T - 1, 2), T - 1]:
        pa = []
        for label, (img, _, ach), names in eps:
            k = min(t, len(img) - 1)
            idle = sum(n == 'noop' for n in names[:k + 1]) / (k + 1)
            note = (f'died; idle {100 * idle:.0f}% of its life' if k == len(img) - 1
                    else f'idle {100 * idle:.0f}% of steps so far')
            pa.append(panel(img[k], f'{label}  step {k}  {_count(ach[k])}/22', note))
        frames.append(side(*pa))
    save(frames, 'both_child_vs_adult_idle.gif', ms=140, hold=30)


def objective_opening(steps: int = 90) -> None:
    """#9 experiment 2: the first 90 steps of a manager rewarded by state entropy
    and of one rewarded by achievements (different worlds: the achievement arm
    was recorded two processes per seed). Each is a median-time life with its
    arm's most common opening: wood > table > sword (adults' most common too)
    vs sapling > plant > wood."""
    runs = [('reward: state entropy', episode(_rec('oakentropy', 1, 4))),
            ('reward: achievements', episode(_rec('oakflat', 1, 2)))]
    notes = [first_notes(e[2], short=True) for _, e in runs]
    frames = []
    for t in range(steps):
        frames.append(side(*(panel(img[min(t, len(img) - 1)], f'{label}  step {t}', n[min(t, len(n) - 1)])
                             for (label, (img, _, _)), n in zip(runs, notes))))
    save(frames, 'objective_entropy_opening.gif', ms=180, hold=30)


# -- live worker runs ----------------------------------------------------------

def _render(env) -> np.ndarray:
    env._size = np.array((SIZE, SIZE))   # render() reads size from here
    return crafter.Env.render(env)


def live(name: str, net_path: Path | None, world: bytes, seed: int,
         start: bytes | None = None) -> tuple[list[np.ndarray], str, int]:
    """One worker run from the fixture on ``world``, or from a saved manager
    start state (#12) when ``start`` is given."""
    we = WorkerEnv(name, [world], seed, reseed=False)
    if start is None:
        we.g.attach(pickle.loads(world))
        fixture(we.g, name)
    else:
        restore(we.g, start)
    env = we.g.env
    base = make_workers(seed)[name]
    if net_path is None:
        w = base
    else:
        state = torch.load(net_path)
        net = Policy.from_state(state)
        w = LearnedWorker(base, net, seed=seed, greedy=False)
    frames = [_render(env)]

    def hook(g):
        we.hook(g)
        frames.append(_render(g.env))
    status, steps = run(we.g, w, hook=hook)
    return frames, status, steps


def duel(name: str, a: tuple[str, Path], b: tuple[str, Path], out: str, want, starts: bool = False) -> None:
    """Pick the first eval world (or, with ``starts``, the first saved manager
    start of seed 0) where ``want(result_a, result_b)`` holds, render both."""
    pool = pickle.load(open('runs/imitation/worlds_eval_s0.pkl', 'rb'))
    blobs = pickle.load(open('runs/imitation/starts_eval_s0.pkl', 'rb'))[name] if starts else [None] * len(pool)
    for i, blob in enumerate(blobs):
        world = pool[i % len(pool)]
        ra = live(name, a[1], world, 1000 + i, blob)
        rb = live(name, b[1], world, 1000 + i, blob)
        if want(ra, rb):
            break
    else:
        raise RuntimeError(f'no world fits for {out}')
    T = max(len(ra[0]), len(rb[0]))
    frames = []
    for t in range(0, T, 2):
        pa = []
        for label, (fr, status, steps) in ((a[0], ra), (b[0], rb)):
            k = min(t, len(fr) - 1)
            note = f'{status} after {steps} steps' if k == len(fr) - 1 else ''
            pa.append(panel(fr[k], f'{label}  step {k}', note))
        frames.append(side(*pa))
    print(out, 'world', i, a[0], ra[1:], b[0], rb[1:])
    save(frames, out, ms=120)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    rl, rlm = Path('runs/imitation/rl'), Path('runs/imitation/rl_mem')
    which = set(sys.argv[1:]) or {'full', 'opening', 'recipes', 'cow', 'memory', 'prior', 'manager'}
    if 'full' in which:
        scripted_full()
    if 'opening' in which:
        adult_opening()
    if 'prior' in which:
        prior_opening()
        prior_tunnel()
    if 'manager' in which:
        manager_climb()
        clone_opening()
    if 'groups' in which:
        clone_groups()
        both_groups()
    if 'objectives' in which:
        objective_opening()
    if 'recipes' in which:
        failed_recipes()
    if 'cow' in which:
        duel('eat_cow', ('BC + RL', rl / 'bc/eat_cow_s0.pt'), ('scratch', rl / 'scratch/eat_cow_s0.pt'),
             'cow_bc_vs_scratch.gif',
             lambda a, b: a[1] == 'success' and a[2] < 60 and (b[1] != 'success' or b[2] > 3 * a[2]))
    if 'memory' in which:
        duel('eat_cow', ('reactive', rl / 'scratch/eat_cow_s0.pt'), ('with memory', rlm / 'scratch/eat_cow_s0.pt'),
             'cow_memory_collapse.gif',
             lambda a, b: a[1] == 'success' and a[2] < 80 and b[1] != 'success')
    if 'mstart' in which:
        duel('make_wood_pickaxe', ('trained on fixture', rl / 'bc/make_wood_pickaxe_s0.pt'),
             ('trained on manager starts', Path('runs/imitation/rl_mstart/bc/make_wood_pickaxe_s0.pt')),
             'mstart_wood_pickaxe.gif',
             lambda a, b: b[1] == 'success' and b[2] == 1 and a[1] == 'budget', starts=True)
    if 'near' in which:
        duel('make_stone_pickaxe', ('no map memory', Path('runs/imitation/rl_mstart/bc/make_stone_pickaxe_s0.pt')),
             ('nearest-material summary', Path('runs/imitation/rl_near_mstart/bc/make_stone_pickaxe_s0.pt')),
             'near_stone_pickaxe.gif',
             lambda a, b: b[1] == 'success' and 12 < b[2] < 60 and a[1] != 'success', starts=True)


if __name__ == '__main__':
    main()
