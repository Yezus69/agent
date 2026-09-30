import numpy as np
import torch

from couch.agent.explore import Explore
from couch.agent.ppo import PPO, logp
from couch.tests.test_learner import inputs, policy


def pad(stick=12, buttons=(0, 0, 0)):
    return np.array([stick, *buttons], np.int64)


def test_archive_diversity_replace_and_credit():
    x = Explore(1, 3, length=(1, 1), cap=2)
    x.observe(0, [1, 0, 0], pad(), True, 1)
    x.observe(0, [1, .01, 0], pad(), True, .5)
    assert len(x.archive) == 1 and x.archive[0]["score"] == 1
    x.observe(0, [1, .01, 0], pad(0), True, 2)
    assert len(x.archive) == 1 and x.archive[0]["score"] == 2
    x.observe(0, [0, 1, 0], pad(), True, 1)
    x.observe(0, [0, 0, 1], pad(), True, 3)
    assert len(x.archive) == 2 and sorted(a["score"] for a in x.archive) == [2, 3]
    y = Explore(1, 3, length=(2, 3))
    y.observe(0, [1, 0, 0], pad(), True, .6)
    y.observe(0, [1, 0, 0], pad(), True, .8)
    y.observe(0, [0, 1, 0], pad(), False, 0)
    assert y.credit(0, 1) and y.archive[0]["score"] == 10.8


def test_propose_nearest_high_score_mutates_and_aborts():
    x = Explore(1, 2, length=(1, 1), rate=1, cap=16, seed=4)
    for k in range(10):
        a = 2 * np.pi * k / 10
        x.observe(0, [np.cos(a), np.sin(a)], pad(k, (1, 0, 0)), True, 100 if k == 5 else 7 if k == 1 else 1)
    mutate, x._mutate = x._mutate, lambda p: p.copy()
    assert x.propose(0, [1, 0]) and x.act(0)[0] == 1
    x._mutate = mutate
    assert x.propose(0, [1, 0])
    a = x.act(0)
    assert 0 <= a[0] < 25 and ((a[1:] == 0) | (a[1:] == 1)).all()
    y = Explore(1, 2, length=(1, 10), rate=1)
    for _ in range(8):
        y.observe(0, [1, 0], pad(12, (1, 0, 0)), True, 1)
    y.observe(0, [0, 1], pad(), False, 0)
    assert y.propose(0, [1, 0]) and y.act(0) is not None
    for _ in range(6):
        y.observe(0, [1, 0], pad(), False, 0)
    assert y.act(0) is None
    assert y.propose(0, [1, 0])
    y.abort(0)
    assert y.act(0) is None


def test_explorer_rows_are_sil_but_not_ppo():
    ppo = PPO(policy(), T=6, epochs=1, warm=0, beta_off=0)
    tok, prev, goal, h, first = inputs(ppo.net, T=6, B=1)
    ppo.start(h, h)
    for t in range(6):
        s, b, v, h = ppo.net.step(tok[t], prev[t], goal[t], h)
        act = ppo.net.sample(s, b)
        ppo.add(tok[t], prev[t], act, logp(s, b, act), v, [10], [False], first[t], [False], goal[t], h=h, imitate=[True])
    assert not torch.stack([r[8] for r in ppo.buf]).any()
    assert all(r["imitate"].item() for r in ppo.history)
    ppo.keep(0, 6)
    stats = ppo.update(torch.zeros(1))
    assert stats["on"] == 0 and stats["sil_adv"] > 0 and stats["sil_loss"] > 0


def test_archive_round_trip(tmp_path):
    from couch.agent.explore import Explore
    x = Explore(2, 4, length=(2, 4), rate=1.0)
    for t in range(3):
        x.observe(0, np.eye(4)[t % 4], np.array([12, 1, 0]), True, 1.0)
    x.observe(0, np.eye(4)[0], np.array([12, 0, 0]), False, 0.0)
    assert x.archive
    x.save(tmp_path / "a.pt")
    y = Explore(2, 4, length=(2, 4), rate=1.0)
    y.load(tmp_path / "a.pt")
    assert len(y.archive) == len(x.archive) and np.array_equal(y.archive[0]["pads"], x.archive[0]["pads"])
