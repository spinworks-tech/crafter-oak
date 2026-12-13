"""Run with: CUDA_VISIBLE_DEVICES= .venv/bin/python tests/test_planning.py  (no pytest needed)."""
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crafteroak import planning as pl  # noqa: E402
from crafteroak.learned import world_pool  # noqa: E402
from crafteroak.learned_manager import N_OPT, OBS_DIM, ManagerNet  # noqa: E402
from crafteroak.workers import Game  # noqa: E402

torch.set_num_threads(1)


def test_qnet_choice_is_epsilon_greedy_over_open_options():
    net = pl.QNet()
    x = torch.rand(1, OBS_DIM)
    mask = torch.zeros(1, N_OPT, dtype=torch.bool)
    mask[0, [2, 5, 7]] = True
    best = int(net(x).masked_fill(~mask, -1e9).argmax())
    p = net.logits(x, mask).softmax(-1)[0]
    assert p[best] > 0.999 and p[~mask[0]].sum() < 1e-6, p
    net.eps = 0.3
    p = net.logits(x, mask).softmax(-1)[0]
    assert np.isclose(float(p[best]), 0.7 + 0.1) and np.isclose(float(p.sum()), 1.0), p
    assert p[~mask[0]].sum() < 1e-6


def test_transitions_line_up_with_the_life():
    env = pickle.loads(world_pool(0, 1)[0])
    net = pl.QNet()
    net.eps = 1.0
    g = Game(None)
    tr, info = pl.play_episode(net, g, env, seed=0)
    n = len(tr['action'])
    assert n > 0 and all(len(v) == n for v in tr.values())
    assert tr['reward'].sum() == info['score']          # rewards are the first unlocks
    assert tr['steps'].sum() == info['length']          # durations cover the whole life
    assert tr['end'].sum() == 1 and tr['end'][-1] == 1
    assert np.array_equal(tr['next'][:-1], tr['obs'][1:])
    assert np.array_equal(tr['obs'][:, pl.MASK] > 0.5, tr['mask'])   # the mask sits where MASK says
    assert tr['mask'][np.arange(n), tr['action']].all()
    # a reward needs the worker to have reached its own goal or another's on the way
    assert set(np.unique(tr['ok'])) <= {0.0, 1.0}


def test_model_backup_and_losses_have_the_right_shape():
    model, net, target = pl.OptionModel(), pl.QNet(), pl.QNet()
    b = dict(obs=torch.rand(6, OBS_DIM), next=torch.rand(6, OBS_DIM), action=torch.randint(N_OPT, (6,)),
             reward=torch.ones(6), steps=torch.full((6,), 20.0), ok=torch.ones(6), end=torch.zeros(6),
             mask=torch.ones(6, N_OPT, dtype=torch.bool), next_mask=torch.ones(6, N_OPT, dtype=torch.bool))
    loss, st = model.loss(b)
    assert loss.ndim == 0 and set(st) == {'m_ok', 'm_reward', 'm_steps', 'm_end', 'm_obs'}
    assert model.backup(b['obs'], target, net, 0.999).shape == (6, N_OPT)
    real, _ = pl.q_update(net, target, None, b, 0.999)
    both, st = pl.q_update(net, target, model, b, 0.999)
    assert 'q_model' in st and both.item() >= real.item()


def test_a_terminal_transition_does_not_bootstrap():
    net, target = pl.QNet(), pl.QNet()
    b = dict(obs=torch.rand(1, OBS_DIM), next=torch.rand(1, OBS_DIM), action=torch.tensor([3]),
             reward=torch.tensor([1.0]), steps=torch.tensor([5.0]), end=torch.tensor([1.0]),
             mask=torch.ones(1, N_OPT, dtype=torch.bool), next_mask=torch.ones(1, N_OPT, dtype=torch.bool))
    with torch.no_grad():
        want = torch.nn.functional.smooth_l1_loss(net(b['obs'])[:, 3], torch.tensor([1.0]))
    assert np.isclose(pl.q_update(net, target, None, b, 0.999)[0].item(), want.item())


def test_load_net_tells_the_two_kinds_apart():
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        torch.save(pl.QNet().state_dict(), Path(d) / 'q.pt')
        torch.save(ManagerNet().state_dict(), Path(d) / 'p.pt')
        assert isinstance(pl.load_net(Path(d) / 'q.pt'), pl.QNet)
        assert isinstance(pl.load_net(Path(d) / 'p.pt'), ManagerNet)


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('ok', name)
