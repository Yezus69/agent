"""The critic on the mock, pixels only: the replay's rewards (novelty on entering a place, a judged event once where
it happened), goal samples whose returns are the hindsight sums along the walker's own paths, and a critic that
learns from them how far the body gets and how much the way there is worth."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tests"))

from agent.critic import Critic, CriticActor, CriticConfig, Valuation  # noqa: E402
from agent.mock_env import MockFleet  # noqa: E402
from agent.replay import ARM_REFLEX, ARM_SERVO, Replay  # noqa: E402
from test_pilot import DIRS, EMB_DIM, FEET, _device, homography, pixel_embed, thumbs  # noqa: E402
from test_replay import _fill  # noqa: E402

DEV = _device()


def _protos(n: int, d: int, seed: int = 0) -> np.ndarray:
    p = np.random.default_rng(seed).normal(size=(n, d)).astype(np.float32)
    return p / np.linalg.norm(p, axis=1, keepdims=True)


def test_novelty_is_paid_on_entering_a_place_and_never_for_a_camera_reflex():
    N, D = 2, 8
    rp = Replay(N, D, 2, ring_steps=200, window_len=16, reservoir_windows=0, valued_windows=0)
    protos = _protos(4, D)
    for s in range(60):
        # instance 0 stays in one place; instance 1 cycles through three places, ten decisions each, and comes back
        # into two of them by turning the camera (the reflex decided from the frame before) rather than by walking
        feat = np.stack([protos[0], protos[1 + (s // 10) % 3]])
        arm = np.array([ARM_SERVO, ARM_REFLEX if s in (29, 49) else ARM_SERVO])
        rp.add(feat, np.zeros((N, 45, 80, 3), np.uint8), np.zeros((N, 2)), np.tile([0.5, 0.7], (N, 1)),
               np.tile(np.eye(3, dtype=np.float32), (N, 1, 1)), np.full((N, 2), np.nan), arm)
    rows0 = np.array([rp.row_of(0, 59 - s) for s in range(60)])
    rows1 = np.array([rp.row_of(1, 59 - s) for s in range(60)])
    assert rp.novelty[rows0[0]] == 1.0 and not rp.novelty[rows0[1:]].any()          # standing pays once
    entries1 = rp.novelty[rows1]
    assert (entries1 > 0).sum() == 6 and entries1[0] == 1.0 and entries1[10] == 1.0 and entries1[20] == 1.0
    np.testing.assert_allclose(entries1[[30, 40, 50]], 1 / np.sqrt(2))              # second visits pay less
    r = rp.rewards(rows1, gamma=0.95)
    assert r[30] == 0.0 and r[50] == 0.0                                               # reflex rows pay nothing
    np.testing.assert_allclose(r[[0, 10, 20, 40]], 1 / np.sqrt(2))   # sampled later, the first visits are worth what
    assert not r[1:10].any()                                          # the place is worth now: each has two entries
    # an event is worth 1 per decision for the rest of the horizon, written once where it happened
    assert rp.mark_event(1, 1.0, at=54)
    np.testing.assert_allclose(rp.rewards(rows1, 0.95)[54], 1 / (1 - 0.95))
    assert rp.rewards(rows1, 0.95)[53] == 0.0 and rp.rewards(rows1, 0.95)[55] == 0.0
    assert rp.summary()["places"] == 4


def test_goal_samples_return_hindsight_sums_and_distance_matched_unreached_points():
    rp = Replay(1, 4, 2, ring_steps=800, window_len=32, reservoir_windows=0, valued_windows=0)
    _fill(rp, 400, pan=0.001, walk=0.001, cut_at={0: 120})
    assert rp.mark_valence(0, 1.0, span=10, previous=True) == 10             # a verdict 280 decisions after the cut
    assert rp.mark_event(0, 1.0, at=100) and rp.event[rp.row_at(0, 100)] == 1.0     # a counter seen change before
    assert rp.mark_valence(0, 0.5, span=30, at=100) == 30                            # the cut, judged long after it
    assert rp.valence[rp.row_at(0, 71)] > 0 and rp.valence[rp.row_at(0, 120)] == 0.0
    # the walker covers 0.002 widths a decision: unreached points must keep 0.01 from its footholds
    s = rp.sample_goals(64, gamma=0.9, k_min=3, k_max=20, mix=(1.0, 0.0, 0.0), far=0.01, rng=np.random.default_rng(1))
    assert s is not None and s.pos_ok.all() and s.neg_ok.mean() > 0.9
    feet = rp.feet[s.rows]
    # the reached point is where the feet stood k decisions later, carried back: 0.002 per decision to the right
    np.testing.assert_allclose(s.pos, feet + np.stack([0.002 * s.k, np.zeros(len(s.k))], 1), atol=1e-4)
    rows = np.stack([rp.advance(s.rows, j)[0] for j in range(1, s.k.max() + 1)], 1)
    valid = np.arange(1, s.k.max() + 1)[None, :] <= s.k[:, None]
    hand = (rp.rewards(rows.reshape(-1), 0.9).reshape(rows.shape) * valid * 0.9 ** np.arange(s.k.max())[None, :]).sum(1)
    np.testing.assert_allclose(s.ret, hand, rtol=1e-5, atol=1e-6)
    d_pos = np.linalg.norm((s.pos - feet) * [1, rp.aspect], axis=1)
    d_neg = np.linalg.norm((s.neg - feet) * [1, rp.aspect], axis=1)
    m = s.matched & s.neg_ok
    assert m.sum() >= 10
    np.testing.assert_allclose(d_neg[m], d_pos[m], atol=1e-5)                          # same distance, another way
    assert (np.linalg.norm((s.neg - s.pos) * [1, rp.aspect], axis=1)[s.neg_ok] >= 0.01).all()


def test_critic_learns_reach_and_return_from_the_walkers_own_paths():
    N = 8
    fleet = MockFleet(N, seed=0)
    space = fleet.spec.actions
    rng = np.random.default_rng(0)
    rp = Replay(N, EMB_DIM, space.n_heads, ring_steps=2000, window_len=48, reservoir_windows=100, valued_windows=10,
                place_cos=0.92)                                  # the mock's pixel features are coarser than the eyes'
    res = fleet.observe()
    hw = res.frames.shape[1:3]
    for s in fleet.states:
        s.x, s.z = rng.uniform(-1200, 400), rng.uniform(-1200, 1200)
    res = fleet.observe()
    pos = np.array([[s.x, s.z] for s in fleet.states])
    waypoint = pos + rng.uniform(-500, 500, size=(N, 2))
    H = np.stack([homography(np.zeros(2), hw)] * N)
    for step in range(1500):
        d = waypoint - pos
        acts = np.zeros((N, space.n_heads), np.int64)
        for i in range(N):
            if np.linalg.norm(d[i]) < 60 or rng.random() < 0.02:
                waypoint[i] = np.clip(pos[i] + rng.uniform(-500, 500, size=2), [-1500, -1500], [500, 1500])
            u = rng.random()
            acts[i, 0] = int(rng.integers(1, 9)) if u < 0.15 else 0 if u < 0.25 else int(1 + np.argmax(DIRS[1:] @ (d[i] / (np.linalg.norm(d[i]) + 1e-6))))
        rp.add(pixel_embed(res.frames), thumbs(res.frames), acts, np.tile(FEET, (N, 1)), H, np.full((N, 2), np.nan),
               np.full(N, ARM_SERVO))
        res = fleet.step(acts)
        new = np.array([[s.x, s.z] for s in fleet.states])
        H = np.stack([homography(new[i] - pos[i], hw) for i in range(N)])
        pos = new
        if (step + 1) % rp.L == 0:
            for i in range(N):
                rp.offer_reservoir(i)
    critic = Critic(EMB_DIM).to(DEV)
    learner = Valuation(critic, rp, DEV, CriticConfig(batch=64, ready_updates=200))
    t0 = time.time()
    first = None
    for _ in range(400):
        st = learner.update()
        first = first or st
    last = learner.last
    print(f"valuation: {learner.updates} updates in {time.time() - t0:.1f}s; reach acc {first['acc_reach']:.2f} -> "
          f"{last['acc_reach_ema']:.2f} (matched {last['acc_matched_ema']:.2f}); value corr {last['value_corr_ema']:.2f}; "
          f"{critic.n_params()} params")
    assert last["acc_reach_ema"] > 0.80, last                    # it knows how far the body gets within the horizon
    assert last["value_corr_ema"] > 0.3, last                     # and its values follow the return of the point
    assert learner.ready
    # fresh frames: the point the walker reached ranks above a point at random by the navigator's expected return
    actor = CriticActor(learner, DEV)
    s = rp.sample_goals(64, rng=np.random.default_rng(7))
    wins = []
    for b in np.flatnonzero(s.pos_ok & s.neg_ok & ~s.matched):
        r = s.rows[b]
        reach, value, _ = actor.score(rp.feat[r].astype(np.float32), rp.thumb[r], np.stack([s.pos[b], s.neg[b]]), rp.feet[r])
        score = np.log(np.maximum(reach, 1e-8)) + value / 0.05         # the navigator's exploitation score
        wins.append(score[0] > score[1])
    assert np.mean(wins) > 0.75, np.mean(wins)
