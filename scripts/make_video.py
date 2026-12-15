"""A real adult life next to a learned OaK life, with the agent's choices shown.

    CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/make_video.py [--seed 1] [--lives 12]

Left: one adult life from the dataset. Middle: the #18 agent (worker policies
and manager both learned from reward, manager trained with imagined lives).
Right: for each of its 16 options, the manager's probability of choosing it
at the last decision and the option model's predicted chance of success.

Both play at 4 game steps per second: the humans made about 5,000 steps in 20
minutes. Both lives are picked examples, not typical ones; the caption on the
last frame gives the averages. Needs ``imageio-ffmpeg``. Writes
``docs/media/oak_vs_human.mp4``.
"""
from __future__ import annotations

import argparse
import collections
import re
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import crafter  # noqa: E402
from crafteroak import planning as pl  # noqa: E402
from crafteroak.data import ACHIEVEMENTS, STOCK_ACTIONS, episode_paths  # noqa: E402
from crafteroak.learned import swap_workers  # noqa: E402
from crafteroak.learned_manager import LearnedManager, manager_obs, unlocked  # noqa: E402
from crafteroak.manager import ORDER  # noqa: E402
from crafteroak.workers import Game  # noqa: E402

W, H, G = 1280, 720, 448           # canvas, game panel
XH, XA, XB, Y0 = 12, 472, 932, 64  # human, agent, brain panel; top of the game panels
STEPS_PER_S, FPS = 4, 24
BG, INK, DIM, GOLD, GREEN, GREY = (18, 18, 20), (240, 240, 240), (120, 122, 128), (255, 205, 90), (0, 184, 148), (150, 154, 160)
PORTRAIT, FACE = ROOT / 'docs/media/fun/RS_face_ascii_gta.jpeg', 100   # bottom-right corner
_DJ = '/usr/share/fonts/truetype/dejavu/DejaVuSans%s.ttf'


def font(size: int, bold: bool = False):
    try:
        return ImageFont.truetype(_DJ % ('-Bold' if bold else ''), size)
    except OSError:
        return ImageFont.load_default(size=size)


F_T, F_B, F_S, F_H = font(20, True), font(15), font(13), font(15, True)


def nice(k: str) -> str:
    return k.replace('_', ' ')


class Watched(LearnedManager):
    """Keeps what the manager and the option model said at each decision."""

    def __init__(self, net, model, **kw):
        super().__init__(net, 'flat', **kw)
        self.model, self.snap = model, None

    @torch.no_grad()
    def goal(self, g):
        if not all(g.ach[k] for k in ORDER):
            mask = self.mask(g)
            if mask.any():
                obs = manager_obs(g, mask, getattr(self, 'fails', collections.Counter()), self._last,
                                  bool(self._score_last < unlocked(g)))
                x, m = torch.from_numpy(obs)[None], torch.from_numpy(mask)[None]
                eye = torch.eye(len(ORDER))
                xs = x.expand(len(ORDER), -1)
                _, d, _, _ = self.model.outcome(xs, eye, torch.ones(len(ORDER)))
                self.snap = dict(p=F.softmax(self.net.logits(x, m)[0], -1).numpy(), mask=mask,
                                 ok=torch.sigmoid(self.model.p_ok(xs, eye)).numpy(),
                                 steps=torch.exp(d.clamp(0, 1) * pl.LOG_T).numpy(),
                                 value=float(self.net.value(x)[0]))
        name = super().goal(g)
        if self.snap is not None:
            self.snap = dict(self.snap, name=name, t=g.t)
        return name


def agent_life(seed: int, ep: int, net, model, workers: Path, rec: list | None = None) -> list[dict]:
    """Play one life. Pass ``rec`` to receive each step as it is played (``space/app.py``)."""
    env = crafter.Env(seed=seed)
    env._episode = ep
    g = Game(env)
    g.reset()
    mgr = Watched(net, model, seed=seed * 1000 + ep)
    swap_workers(mgr, workers, seed, seed * 1000 + ep)
    rec = [] if rec is None else rec

    def shot():
        env._size = np.array((G, G))
        rec.append(dict(frame=crafter.Env.render(env), snap=mgr.snap, t=g.t,
                        have=[k for k in ACHIEVEMENTS if g.ach[k]]))
    step = g.step

    def watched(a):
        out = step(a)
        shot()
        return out
    g.step = watched
    log = mgr.play(g)
    rec[-1]['end'] = f"died ({log.cause})" if log.died else 'life over'
    return rec


def human_life(data: Path, lo: int, hi: int) -> tuple[list[dict], str]:
    best = None
    for p in episode_paths(data, 'adult'):
        m = re.search(r'ach(\d+)-len(\d+)', p.name)
        n, length = int(m.group(1)), int(m.group(2))
        if lo <= length <= hi and (best is None or n > best[0]):
            best = (n, length, p)
    d = np.load(best[2], allow_pickle=True)
    ach = np.stack([d[f'achievement_{k}'] for k in ACHIEVEMENTS], 1)[1:]
    rec = [dict(frame=np.asarray(Image.fromarray(im).resize((G, G), Image.NEAREST)), t=t + 1,
                have=[k for k, v in zip(ACHIEVEMENTS, row) if v > 0], action=STOCK_ACTIONS[int(a)])
           for t, (im, a, row) in enumerate(zip(d['image'][1:], d['action'][1:], ach))]
    rec[-1]['end'] = 'life over'
    return rec, best[2].parent.name


def latest(rec: list[dict], k: int) -> str:
    """The newest achievement at record ``k``."""
    for j in range(k, 0, -1):
        new = [a for a in rec[j]['have'] if a not in rec[j - 1]['have']]
        if new:
            return '+ ' + ', '.join(map(nice, new))
    return '+ ' + ', '.join(map(nice, rec[0]['have'])) if rec[0]['have'] else ''


def game_panel(d: ImageDraw.ImageDraw, img: Image.Image, x: int, title: str, sub: str, rec: list[dict], k: int) -> None:
    r = rec[min(k, len(rec) - 1)]
    over = k >= len(rec) - 1
    d.text((x, 10), title, fill=INK, font=F_T)
    d.text((x, 38), sub, fill=DIM, font=F_S)
    img.paste(Image.fromarray(r['frame']), (x, Y0))
    y = Y0 + G + 10
    d.text((x, y), f"{len(r['have'])} achievements", fill=INK, font=F_T)
    d.text((x + 230, y + 4), f"step {r['t']}" + (f"  ·  {rec[-1]['end']}" if over else ''), fill=GOLD if over else DIM, font=F_B)
    d.text((x, y + 30), latest(rec, min(k, len(rec) - 1)), fill=GOLD, font=F_B)


def brain(d: ImageDraw.ImageDraw, r: dict) -> None:
    x, w = XB, W - XB - 12
    d.text((x, 10), 'Inside the agent', fill=INK, font=F_T)
    d.text((x, 38), 'its 16 skills, at its last decision', fill=DIM, font=F_S)
    s = r['snap']
    bar0, barw, rowh = x + 150, w - 150 - 44, 25
    for i, k in enumerate(ORDER):
        y = Y0 + 4 + i * rowh
        run = s is not None and s['name'] == k
        if run:
            d.rectangle([x - 4, y - 2, x + w, y + rowh - 4], fill=(60, 50, 14))
        got = k in r['have']
        closed = s is not None and not s['mask'][i]
        d.text((x, y + 2), ('✓ ' if got else '   ') + nice(k), fill=GOLD if run else DIM if closed else INK, font=F_S)
        d.rectangle([bar0, y + 3, bar0 + barw, y + rowh - 9], outline=(52, 54, 60))
        if s is None:
            continue
        if s['p'][i] > 0.004:
            d.rectangle([bar0, y + 3, bar0 + int(barw * s['p'][i]), y + rowh - 9], fill=GREEN)
        if not closed:
            mx = bar0 + int(barw * s['ok'][i])
            d.polygon([(mx, y + rowh - 8), (mx - 5, y + rowh - 1), (mx + 5, y + rowh - 1)], fill=GREY)
            d.text((bar0 + barw + 6, y + 2), f"{100 * s['ok'][i]:.0f}%", fill=GREY, font=F_S)
    y = Y0 + 4 + len(ORDER) * rowh + 6
    d.rectangle([x, y + 4, x + 22, y + 14], fill=GREEN)
    d.text((x + 30, y), 'manager: how likely to pick it', fill=INK, font=F_S)
    d.polygon([(x + 11, y + 22), (x + 6, y + 30), (x + 16, y + 30)], fill=GREY)
    d.text((x + 30, y + 18), 'its model: chance it will succeed', fill=INK, font=F_S)
    d.text((x + 30, y + 36), '✓ achieved   dim: cannot start now', fill=DIM, font=F_S)
    if s is not None and s['name']:
        i = ORDER.index(s['name'])
        y += 66
        d.text((x, y), f"Now: {nice(s['name'])}", fill=GOLD, font=F_T)
        d.text((x, y + 28), f"running for {r['t'] - s['t']} step(s)", fill=INK, font=F_B)
        d.text((x, y + 48), f"model expected about {s['steps'][i]:.0f}", fill=INK, font=F_B)
        d.text((x, y + 76), f"value of this state: {s['value']:.1f}", fill=DIM, font=F_S)
        d.text((x, y + 93), '(reward it still expects from here)', fill=DIM, font=F_S)


def agent_view(prev: dict | None, r: dict) -> Image.Image:
    """The agent's half of the canvas at step ``r`` (``space/``). ``prev`` is the
    last step with fewer achievements: the line under the game names what is new."""
    img = Image.new('RGB', (W, H), BG)
    d = ImageDraw.Draw(img)
    # game_panel takes the last record as the end of the life, hence the repeat.
    rec = [prev or r, r] if 'end' in r else [prev or r, r, r]
    game_panel(d, img, XA, 'OaK agent', 'skills and manager both learned from reward', rec, 1)
    brain(d, r)
    return img.crop((XA - 12, 0, W, 664))


def render(human: list[dict], agent: list[dict], k: int, who: str, end: bool) -> np.ndarray:
    img = Image.new('RGB', (W, H), BG)
    d = ImageDraw.Draw(img)
    game_panel(d, img, XH, 'Adult player', 'a real recorded life, at about real-time speed', human, k)
    game_panel(d, img, XA, 'OaK agent', 'skills and manager both learned from reward', agent, k)
    brain(d, agent[min(k, len(agent) - 1)])
    y = H - 62
    d.line([(12, y - 8), (W - FACE - 24, y - 8)], fill=(52, 54, 60))
    if PORTRAIT.exists():
        img.paste(Image.open(PORTRAIT).convert('RGB').resize((FACE, FACE), Image.LANCZOS), (W - FACE - 12, H - FACE - 10))
    if end:
        d.text((12, y), 'Picked examples. On average: this agent 8.9 achievements per life, adults 5 '
                        '(12 over a whole 20-minute session).', fill=INK, font=F_H)
    else:
        d.text((12, y), 'Options and Knowledge (OaK) in Crafter: one policy per skill, a manager that picks the '
                        'skill, and a learned model of what each skill will do.', fill=INK, font=F_B)
    d.text((12, y + 24), 'github.com/spinworks-tech/crafter-oak  ·  human data: Lidayan et al., PNAS 2026',
           fill=DIM, font=F_S)
    return np.asarray(img)


def main() -> None:
    import imageio.v2 as imageio
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--lives', type=int, default=12, help='agent lives to play; the best one is shown')
    ap.add_argument('--max-steps', type=int, default=520, help='longest life shown (X allows 140 s)')
    ap.add_argument('--agent', type=Path, default=ROOT / 'runs/plan18/imagine_scratch')
    ap.add_argument('--workers', type=Path, default=ROOT / 'runs/imitation/rl_near_mstart/scratch')
    ap.add_argument('--data', type=Path, default=ROOT / 'data/humans_in_crafter_data')
    ap.add_argument('--out', type=Path, default=ROOT / 'docs/media/oak_vs_human.mp4')
    a = ap.parse_args()
    torch.set_num_threads(1)
    net = pl.load_net(a.agent / f'flat_s{a.seed}.pt')
    model = pl.OptionModel()
    model.load_state_dict(torch.load(a.agent / f'model_s{a.seed}.pt'))
    best = None
    for ep in range(a.lives):
        rec = agent_life(a.seed, ep, net, model, a.workers)
        n = len(rec[-1]['have'])
        print('agent life', ep, 'steps', len(rec), 'achievements', n, rec[-1]['end'], flush=True)
        if len(rec) <= a.max_steps and (best is None or n > len(best[-1]['have'])):
            best = rec
    human, who = human_life(a.data, int(0.6 * len(best)), a.max_steps)
    print('human', who, 'steps', len(human), 'achievements', len(human[-1]['have']))
    T = max(len(best), len(human))
    rep = FPS // STEPS_PER_S
    with imageio.get_writer(a.out, fps=FPS, codec='libx264', quality=7, macro_block_size=16,
                            ffmpeg_params=['-pix_fmt', 'yuv420p']) as wr:
        for k in range(T):
            f = render(human, best, k, who, False)
            for _ in range(rep):
                wr.append_data(f)
        f = render(human, best, T, who, True)
        for _ in range(FPS * 5):
            wr.append_data(f)
    print(a.out, f'{T / STEPS_PER_S + 5:.0f} s', f'{a.out.stat().st_size / 1e6:.1f} MB')
    Image.fromarray(render(human, best, T // 2, who, False)).save('/tmp/claude-1000/s/370294377378/scratchpad/frame_mid.png')
    Image.fromarray(f).save('/tmp/claude-1000/s/370294377378/scratchpad/frame_end.png')


if __name__ == '__main__':
    main()
