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


def test_imagined_lives_are_valid_ppo_episodes():
    from crafteroak import learned_manager as lm
    env = pickle.loads(world_pool(0, 1)[0])
    net, model, g = ManagerNet(), pl.OptionModel(), Game(None)
    tr, _ = pl.play_episode(net, g, env, seed=0)
    real = pl.ppo_episode(tr, 0.999)
    assert np.allclose(real['discount'], 0.999 ** tr['steps'])
    obs, mask = torch.from_numpy(tr['obs']), torch.from_numpy(tr['mask'])
    eps = pl.imagine(model, net, obs, mask, 5, 0.999, torch.Generator().manual_seed(0))
    assert len(eps) == len(obs)
    for i, e in enumerate(eps):
        n = len(e['action'])
        assert 1 <= n <= 5 and all(len(e[k]) == n for k in ('obs', 'mask', 'logp', 'value', 'reward', 'discount'))
        assert np.array_equal(e['obs'][0], tr['obs'][i])           # starts from the real state
        assert e['mask'][np.arange(n), e['action']].all()          # only open options are chosen
        assert (e['reward'] >= 0).all() and ((e['discount'] > 0) & (e['discount'] <= 1)).all()
    opt = torch.optim.Adam(net.parameters(), lr=3e-4)
    assert np.isfinite(lm.update(net, opt, eps)['vloss'])


def test_an_imagined_death_does_not_bootstrap():
    class Dies(pl.OptionModel):
        def outcome(self, x, a, ok):
            r, d, end, nxt = super().outcome(x, a, ok)
            return r, d, torch.full_like(end, 50.0), nxt      # the life always ends
    net = ManagerNet()
    obs, mask = torch.rand(4, OBS_DIM), torch.ones(4, N_OPT, dtype=torch.bool)
    eps = pl.imagine(Dies(), net, obs, mask, 5, 0.999, torch.Generator().manual_seed(0))
    assert all(len(e['action']) == 1 and e['boot'] == 0.0 for e in eps), eps


def test_gae_bootstraps_a_cut_episode():
    from crafteroak import learned_manager as lm
    ep = dict(action=np.zeros(1, np.int64), reward=np.array([1], np.float32),
              discount=np.array([0.5], np.float32), value=np.zeros(1, np.float32), boot=4.0)
    assert np.allclose(lm.gae(ep, lam=1.0)[1], [1 + 0.5 * 4])


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('ok', name)
