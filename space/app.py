"""Watch the #18 OaK agent play Crafter live, one fresh world after another.

    python space/app.py        # http://127.0.0.1:7860, needs gradio

Playing and drawing are ``scripts/make_video.py``'s. The public page shows
recorded games instead: see ``space/record.py``.
"""
from __future__ import annotations

import base64
import io
import os
import queue
import random
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')

import gradio as gr
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import make_video as mv  # noqa: E402

SEED = 1                # the training seed shown in the video
MAX_VIEWERS = 4         # games played at once; later visitors wait in gradio's queue
PAUSE = 5               # seconds on the last frame before the next world
AGENT, WORKERS = ROOT / 'runs/plan18/imagine_scratch', ROOT / 'runs/imitation/rl_near_mstart/scratch'

torch.set_num_threads(1)
NET = mv.pl.load_net(AGENT / f'flat_s{SEED}.pt')
MODEL = mv.pl.OptionModel()
MODEL.load_state_dict(torch.load(AGENT / f'model_s{SEED}.pt'))

# Browser tab -> the run it is watching and its speed. A run stops when its
# tab closes or starts another one.
tabs: dict[str, dict] = {}


class Stopped(Exception):
    pass


class Live(list):
    """A life's record that keeps only the last step and hands each one on."""

    def __init__(self, stop: threading.Event):
        super().__init__()
        self.q, self.stop = queue.Queue(maxsize=8), stop

    def put(self, item) -> None:
        while not self.stop.is_set():
            try:
                return self.q.put(item, timeout=0.5)
            except queue.Full:
                pass
        raise Stopped

    def append(self, r: dict) -> None:
        self[:] = [r]
        self.put(r)


def play_life(live: Live) -> None:
    try:
        mv.agent_life(SEED, random.randrange(10**6), NET, MODEL, WORKERS, rec=live)
        live.put(None)
    except Stopped:
        pass
    except Exception as e:  # show it in the page instead of hanging there
        try:
            live.put(e)
        except Stopped:
            pass


def draw(prev: dict | None, r: dict) -> str:
    buf = io.BytesIO()
    mv.agent_view(prev, r).save(buf, 'JPEG', quality=88)
    return ('<img alt="The agent playing Crafter" style="width:100%;max-width:820px;display:block;margin:auto" '
            f'src="data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode()}">')


def watch(speed: float, request: gr.Request):
    me = {'speed': speed}
    tab = request.session_hash
    tabs[tab] = me
    stop = threading.Event()
    try:
        while tabs.get(tab) is me:
            yield gr.skip(), 'Making a new world…'
            live = Live(stop)
            threading.Thread(target=play_life, args=(live,), daemon=True).start()
            before = r = None
            due = time.monotonic()
            while tabs.get(tab) is me:
                try:
                    new = live.q.get(timeout=0.5)
                except queue.Empty:
                    continue
                if isinstance(new, Exception):
                    raise gr.Error(f'The game crashed: {new}')
                if new is None:
                    break
                if r is None or new['have'] != r['have']:
                    before = r
                r = new
                yield draw(before, r), ''
                due = max(due + 1 / me['speed'], time.monotonic())
                time.sleep(max(0.0, due - time.monotonic()))
            else:
                break
            yield draw(before, r), f'Life over. Next world in {PAUSE} seconds.'
            end = time.monotonic() + PAUSE
            while tabs.get(tab) is me and time.monotonic() < end:
                time.sleep(0.2)
        # Gradio sends a finished run's last output again: make that nothing, or it
        # would paint over the run that replaced this one.
        yield gr.skip(), gr.skip()
    finally:
        stop.set()
        if tabs.get(tab) is me:
            del tabs[tab]


def set_speed(speed: float, request: gr.Request) -> None:
    if request.session_hash in tabs:
        tabs[request.session_hash]['speed'] = speed


def leave(request: gr.Request) -> None:
    tabs.pop(request.session_hash, None)


with gr.Blocks(title='OaK plays Crafter') as demo:
    gr.Markdown(
        '# OaK plays Crafter\n'
        'A learned agent playing live, in a new random world each life. It has 16 skills, a manager that '
        'picks the next one, and a model that predicts how each will turn out. It gets 8.9 achievements '
        'per life on average, and some lives end early.')
    screen = gr.HTML()
    status = gr.Markdown()
    with gr.Row():
        speed = gr.Slider(2, 16, value=6, step=1, label='Game steps per second')
        new = gr.Button('New world', variant='primary')
    gr.Markdown('[Code and results](https://github.com/spinworks-tech/crafter-oak)')
    gr.on([demo.load, new.click], watch, speed, [screen, status], show_progress='hidden',
          trigger_mode='multiple', concurrency_limit=MAX_VIEWERS, api_visibility='private')
    speed.change(set_speed, speed, None, queue=False, api_visibility='private')
    demo.unload(leave)

if __name__ == '__main__':
    demo.launch()
