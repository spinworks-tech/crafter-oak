"""Record #18 agent lives for the static Space. Uploads nothing.

    CUDA_VISIBLE_DEVICES= .venv/bin/python space/record.py [--lives 30] [--jobs 4]

Writes ``runs/space``: one video per life plus ``index.html``, ``README.md``
and ``games.json``. The lives are episodes 0, 1, 2, ... of training seed 1,
all kept, good or bad. Needs ``imageio-ffmpeg``.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import shutil
import statistics
import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import make_video as mv  # noqa: E402

SEED = 1
FPS = 6  # one game step per frame; index.html changes the speed from here
OUT = ROOT / 'runs/space'
AGENT, WORKERS = ROOT / 'runs/plan18/imagine_scratch', ROOT / 'runs/imitation/rl_near_mstart/scratch'


class Tape(list):
    """A life's record that writes each step to video and keeps only the last.

    The last step is written by ``close``, once the life has its ``end``."""

    def __init__(self, path: Path):
        super().__init__()
        self.prev = None
        self.wr = imageio.get_writer(path, fps=FPS, codec='libx264', quality=None, macro_block_size=2,
                                     ffmpeg_params=['-crf', '23', '-movflags', '+faststart'])

    def write(self) -> None:
        self.wr.append_data(np.asarray(mv.agent_view(self.prev, self[0])))

    def append(self, r: dict) -> None:
        if self:
            self.write()
            if r['have'] != self[0]['have']:
                self.prev = self[0]
        self[:] = [r]

    def close(self) -> None:
        self.write()
        self.wr.close()


def record(ep: int) -> dict:
    torch.set_num_threads(1)
    net = mv.pl.load_net(AGENT / f'flat_s{SEED}.pt')
    model = mv.pl.OptionModel()
    model.load_state_dict(torch.load(AGENT / f'model_s{SEED}.pt'))
    name = f'games/{ep:02d}.mp4'
    tape = Tape(OUT / name)
    mv.agent_life(SEED, ep, net, model, WORKERS, rec=tape)
    tape.close()
    r = tape[0]
    print(name, r['t'], 'steps', len(r['have']), 'achievements', r['end'], flush=True)
    return dict(file=name, steps=int(r['t']), achievements=len(r['have']), end=r['end'])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--lives', type=int, default=30)
    ap.add_argument('--jobs', type=int, default=4)
    a = ap.parse_args()
    shutil.rmtree(OUT, ignore_errors=True)
    (OUT / 'games').mkdir(parents=True)
    with mp.get_context('spawn').Pool(a.jobs) as pool:
        games = pool.map(record, range(a.lives), chunksize=1)
    (OUT / 'games.json').write_text(json.dumps(games, indent=1))
    for name in ('index.html', 'README.md'):
        shutil.copy(ROOT / 'space' / name, OUT / name)
    n = [g['achievements'] for g in games]
    print(OUT, f"{sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file()) / 1e6:.0f} MB,",
          f'achievements mean {statistics.mean(n):.1f}, quartiles {statistics.quantiles(n, n=4)}')


if __name__ == '__main__':
    main()
