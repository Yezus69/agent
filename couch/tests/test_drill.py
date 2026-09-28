import time
import json

import numpy as np
import torch

from couch.agent.drill import Drill
from couch.agent.policy import Policy
from couch.agent.ppo import PPO


class Feet:
    thr = 0.5

    def __init__(self, n):
        self.pos = np.full((n, 2), 160.0)

    def __call__(self, patches):
        n = len(self.pos)
        return torch.ones(n), torch.as_tensor(self.pos, dtype=torch.float32), torch.zeros(n)


def texture(seed=0):
    rng = np.random.default_rng(seed)
    t = (rng.random((60, 80)) * 255).astype(np.uint8)
    return np.repeat(np.kron(t, np.ones((8, 8), np.uint8))[..., None], 3, -1)


def frames(big, dx, n):
    return np.stack([np.ascontiguousarray(big[100:340, 100 + dx:420 + dx]) for _ in range(n)])


def test_grow_keeps_behaviour():
    torch.manual_seed(0)
    net = Policy(("A", "B", "Z"), torch.zeros(768), torch.randn(768, 32) * 0.05).eval()
    for p in net.parameters():
        p.data.normal_(0, 0.05)
    g = net.grow(1)
    tok, prev = torch.randn(2, 15, 20, 32), torch.zeros(2, 4, dtype=torch.long)
    goal, gmap = torch.randn(2, 16), torch.rand(2, 15, 20)
    a = net.step(tok, prev)
    b = g.step(tok, prev, goal, None, gmap)
    for x, y in zip(a[:3], b[:3]):
        torch.testing.assert_close(x, y)
    ppo = PPO(g, T=4)
    ppo.start(torch.zeros(1, 2, 512), torch.zeros(1, 2, 512))
    for t in range(4):
        s, bt, v, _ = g.step(tok, prev, goal, None, gmap)
        act = Policy.sample(s, bt)
        full = ppo.add(tok, prev, act, torch.zeros(2), v, np.ones(2, np.float32), np.zeros(2, bool), np.zeros(2, bool), np.ones(2, bool), goal, gmap)
    assert full
    st = ppo.update(v)
    assert np.isfinite(st["loss"])


def test_drill_tracks_and_pays(tmp_path):
    n = 2
    feet = Feet(n)
    big = np.pad(texture(), ((0, 0), (0, 200), (0, 0)), mode="wrap")
    log = tmp_path / "drill.jsonl"
    dr = Drill(n, feet, lambda e, f, p, d: np.ones(n, bool), log, seed=3, p=(1, 0, 0), lateral=60, rise=30, least=30, pause=0.0, timeout=200)
    d = np.zeros(n, bool)
    r, end, on = dr(None, frames(big, 0, n), None, d)
    assert on.all() and not end.any()
    g0 = [g.copy() for g in dr.goal]
    r, end, on = dr(None, frames(big, 4, n), None, d)
    for i in range(n):
        np.testing.assert_allclose(dr.goal[i], g0[i] - [4, 0], atol=1.0)
    total, hits = np.zeros(n), 0
    for t in range(80):
        for i in range(n):
            step = dr.goal[i] - feet.pos[i]
            feet.pos[i] += step * min(1.0, 6 / max(np.hypot(*step), 1e-6))
        r, end, on = dr(None, frames(big, 4, n), None, d)
        total += r
        hits += int(end.sum())
        if hits >= n:
            break
    rows = [json.loads(x) for x in open(log)]
    assert [x["how"] for x in rows[:n]] == ["hit"] * n
    assert (total > 10).all()
    vec, heat = dr.inputs()
    assert vec.shape == (n, 16) and heat.shape == (n, 15, 20)


def test_drill_verbs_need_buttons(tmp_path):
    n = 1
    feet = Feet(n)
    big = np.pad(texture(1), ((0, 0), (0, 200), (0, 0)), mode="wrap")
    dr = Drill(n, feet, lambda e, f, p, d: np.ones(n, bool), tmp_path / "d.jsonl", seed=0, p=(0, 0, 1), least=30, pause=0.0, timeout=40)
    d = np.zeros(n, bool)
    dr(None, frames(big, 0, n), None, d)
    feet.pos[0] = dr.goal[0]
    none = np.zeros((1, 4), np.int64)
    outs = []
    for t in range(10):
        r, end, on = dr(None, frames(big, 0, n), None, d)
        dr.acted(none)
        outs.append(end[0])
    assert not any(outs)
    a, z = none.copy(), none.copy()
    a[0, 1], z[0, 3] = 1, 1
    seq = [a, a, none, z] + [none] * 12
    ends = []
    for x in seq:
        dr.acted(x)
        r, end, on = dr(None, frames(big, 0, n), None, d)
        ends.append((bool(end[0]), float(r[0])))
    k = next(j for j, (e, _) in enumerate(ends) if e)
    assert k >= 10 and ends[k][1] > 5


class FakeS2:
    def __init__(self, point):
        self.point, self.futs = point, []

    def ask(self, text, frames, **kw):
        from concurrent.futures import Future

        f = Future()
        self.futs.append(f)
        return f

    def stats(self):
        return {}


def test_director_goal_is_carried(tmp_path):
    from couch.agent.director import Director

    n = 1
    feet = Feet(n)
    big = np.pad(texture(2), ((0, 0), (0, 200), (0, 0)), mode="wrap")
    s2 = FakeS2(None)
    di = Director(n, s2, "reach the tree", tmp_path / "dir.jsonl", every=1000)
    dr = Drill(n, feet, lambda e, f, p, d: np.ones(n, bool), tmp_path / "d.jsonl", seed=0, director=di, self_goals=False)
    d = np.zeros(n, bool)
    r, end, on = dr(None, frames(big, 0, n), None, d)
    assert len(s2.futs) == 1 and not on.any()
    for k in range(1, 6):
        dr(None, frames(big, 3 * k, n), None, d)
    s2.futs[0].set_result({"target": "tree", "point": [200.0, 300.0], "base": None, "verb": "go", "why": "x"})
    for k in range(6, 30):
        r, end, on = dr(None, frames(big, 3 * k, n), None, d)
        if on[0]:
            break
        time.sleep(0.05)
    assert on[0] and dr.src[0]
    np.testing.assert_allclose(dr.goal[0], [100 - 3 * k, 150], atol=1.5)


def test_shuffle_feeds_a_decoy_with_the_same_verb(tmp_path):
    n = 3
    feet = Feet(n)
    big = np.pad(texture(3), ((0, 0), (0, 200), (0, 0)), mode="wrap")
    real = Drill(n, feet, lambda e, f, p, d: np.ones(n, bool), tmp_path / "a.jsonl", seed=5, pause=0.0)
    fake = Drill(n, feet, lambda e, f, p, d: np.ones(n, bool), tmp_path / "b.jsonl", seed=5, pause=0.0, shuffle=True)
    d = np.zeros(n, bool)
    for dr in (real, fake):
        dr(None, frames(big, 0, n), None, d)
        dr(None, frames(big, 2, n), None, d)
    va, ha = real.inputs()
    vb, hb = fake.inputs()
    np.testing.assert_array_equal(va[:, :5], vb[:, :5])
    assert all(x is not None for x in fake.decoy)
    assert np.abs(ha - hb).max() > 0.5
    for i in range(n):
        np.testing.assert_allclose(fake.goal[i], real.goal[i])
