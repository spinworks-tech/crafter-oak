"""Record our episodes in the humans_in_crafter_data npz format.

    env = EpisodeRecorder(crafter.Env(seed=0), 'runs/rec/oak_scripted/seed0')
    g = Game(env)            # the wrapper passes everything else through
    ...                      # play as usual
    env.close()              # writes an episode the agent stopped early

Each episode becomes ``<timestamp>-ach<N>-len<T>.npz`` with ``T + 1``
records, the same keys, dtypes and compression as the dataset's agent logs
(they were written by stock Crafter's ``EpisodeRecorder``, which this
reproduces): record 0 holds the reset image and zeros everywhere else
(action 0, discount 0, empty inventory, player_pos (0, 0)); records ``1..T``
hold the action and what the env returned for it.

Differences from stock Crafter's recorder, all so that the loader, ``stats``
and the paper's tools read our files with no special casing:

- **Actions are stock Crafter's 17-way indices**, the dataset's convention.
  The env's 13-way index is mapped by name on the way in;
  ``data.stock_to_env`` is the only remap back, the same one used for human
  logs.
- **Episodes the agent ends itself are saved too** (the manager stops once
  nothing is left to unlock). They are written on the next ``reset()`` or on
  ``close()``, with the last ``done`` set and ``discount`` 1, as for the
  env's own time limit.
- **Names never collide.** Agent episodes can end several per second; the
  timestamp is moved forward to the next free second, so names stay in the
  dataset's format and sort in recording order.

Put recordings at ``<root>/<group>_<tag>/<participant>/`` (e.g.
``runs/rec/oak_scripted/seed0``): ``data.load_episode`` then reports group
``oak`` and participant ``seed0``, as it does ``rewagent``/``seed1``. The
group must not contain ``_``.
"""
from __future__ import annotations

import datetime
from pathlib import Path

import numpy as np

from .data import STOCK_ACTIONS

_STAMP = '%Y%m%dT%H%M%S'


class EpisodeRecorder:
    def __init__(self, env, directory: str | Path):
        self._env = env
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self._to_stock = np.array([STOCK_ACTIONS.index(n) for n in env.action_names])
        self._records: list[dict] = []
        self._saved = True
        self._last_stamp: datetime.datetime | None = None
        self.paths: list[Path] = []  # every file written, in order

    def __getattr__(self, name):
        if name.startswith('__'):
            raise AttributeError(name)
        return getattr(self._env, name)

    def reset(self):
        self.save()
        obs = self._env.reset()
        self._records = [{'image': obs}]
        self._saved = False
        return obs

    def step(self, action):
        obs, reward, done, info = self._env.step(action)
        rec = {'action': int(self._to_stock[action]), 'image': obs,
               'reward': float(info['reward']), 'done': bool(done),
               'discount': float(info['discount']), 'semantic': info['semantic'],
               'player_pos': np.array(info['player_pos'])}
        for k, v in info['achievements'].items():
            rec[f'achievement_{k}'] = v
        for k, v in info['inventory'].items():
            rec[f'ainventory_{k}'] = v
        self._records.append(rec)
        if done:
            self.save()
        return obs, reward, done, info

    def close(self) -> None:
        self.save()
        if hasattr(self._env, 'close'):
            self._env.close()

    def save(self) -> Path | None:
        """Write the current episode if it has steps and is not written yet."""
        if self._saved or len(self._records) < 2:
            return None
        self._saved = True
        recs = self._records
        recs[-1]['done'] = True
        first = {k: np.zeros_like(v) for k, v in recs[1].items()}
        first['image'] = recs[0]['image']
        episode = {k: np.array([first[k]] + [r[k] for r in recs[1:]]) for k in first}
        n_ach = sum(int(v >= 1) for k, v in recs[-1].items() if k.startswith('achievement_'))
        return self._write(episode, n_ach, len(recs) - 1)

    def _write(self, episode: dict, n_ach: int, length: int) -> Path:
        stamp = datetime.datetime.now().replace(microsecond=0)
        if self._last_stamp is not None and stamp <= self._last_stamp:
            stamp = self._last_stamp + datetime.timedelta(seconds=1)
        while True:
            path = self.directory / f'{stamp.strftime(_STAMP)}-ach{n_ach}-len{length}.npz'
            try:
                f = path.open('xb')  # exclusive: never overwrite another run's file
            except FileExistsError:
                stamp += datetime.timedelta(seconds=1)
                continue
            with f:
                np.savez_compressed(f, **episode)
            break
        self._last_stamp = stamp
        self.paths.append(path)
        return path
