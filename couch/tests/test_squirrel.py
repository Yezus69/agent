import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from couch.agent import squirrel as sq
from couch.agent.squirrel import GRID, K, NB, STICK, Replay, Squirrel

DEV = "cuda:0" if torch.cuda.is_available() else "cpu"


def test_reward_lands_on_the_arrival_row_and_late_writes_are_refused():
    rp = Replay(40, 4)
    rows = [rp.add(np.full((4, *GRID, K), t, np.int8), np.zeros((4, 1 + NB), np.uint8), np.zeros(4, np.float32), np.zeros(4, bool)) for t in range(25)]
    assert rows == list(range(25))
    assert rp.reward(20, 2, -1.0)
    assert rp.r[20 % rp.c, 2] == -1.0 and rp.x[20 % rp.c, 2, 0, 0, 0] == 20
    assert rp.r[20 % rp.c].sum() == -1.0
    assert not rp.reward(5, 1, 1.0)
    assert not rp.reward(25, 1, 1.0)


def test_observe_stores_the_previous_action_with_the_new_observation():
    ag = Squirrel(3, DEV, seed=0, cap=300)
    acts = []
    for t in range(6):
        ag.observe(np.full((3, *GRID, K), t, np.int8), np.zeros(3), np.array([t == 0] * 3))
        acts.append(ag.act())
    for t in range(1, 6):
        assert (ag.replay.a[t] == acts[t - 1]).all()
        assert ag.replay.x[t, 0, 0, 0, 0] == t
    assert (ag.replay.a[0, :, 0] == 12).all() and ag.replay.f[0].all() and not ag.replay.f[1].any()


def test_shuffled_twin_draws_rewards_independent_of_position_and_batch():
    ag = Squirrel(2, DEV, seed=0, shuffle=True, cap=200)
    hits, total = np.zeros((4, 16)), 0.0
    for k in range(400):
        r = torch.zeros(4, 16, device=ag.dev)
        if k % 2 == 0:
            r[0, 5] = 1.0
        out = ag.pooled(r).cpu().numpy()
        hits += out
        total += out.sum()
    assert set(np.unique(hits % 1)) <= {0.0}
    rate = total / (400 * 64)
    assert abs(rate - 0.5 / 64) < 0.004
    assert hits[0, 5] < 4 * hits.mean() + 6


def test_frozen_agent_keeps_its_weights_and_save_restore_round_trips(tmp_path):
    ag = Squirrel(2, DEV, seed=0, cap=400)
    rng = np.random.default_rng(1)
    x = rng.integers(-50, 50, (4, 16, *GRID, K)).astype(np.int8)
    a = np.zeros((4, 16, 1 + NB), np.uint8)
    a[..., 0] = rng.integers(0, 25, (4, 16))
    r, f = np.zeros((4, 16), np.float32), np.zeros((4, 16), bool)
    f[:, 0] = True
    ag.train_step((x, a, r, f))
    for t in range(20):
        ag.observe(x[0, t % 16][None].repeat(2, 0), np.zeros(2), np.zeros(2, bool))
        ag.act()
    ag.save(tmp_path / "a.pt", replay=True)
    bg = sq.load(str(tmp_path / "a.pt"), 2, DEV, learn=True, cap=400)
    for (k, v), (k2, v2) in zip(ag.state_dict().items(), bg.state_dict().items()):
        assert k == k2 and torch.equal(v, v2), k
    assert bg.updates == ag.updates and bg.steps == ag.steps and bg.replay.t == ag.replay.t
    assert (bg.replay.x == ag.replay.x).all() and (bg.replay.a == ag.replay.a).all()
    fz = sq.load(str(tmp_path / "a.pt"), 2, DEV, learn=False)
    before = {k: v.clone() for k, v in fz.state_dict().items()}
    for t in range(10):
        fz.observe(x[0, t][None].repeat(2, 0), np.zeros(2), np.zeros(2, bool))
        fz.act()
    assert fz.replay is None and fz.due() == 0
    for k, v in fz.state_dict().items():
        assert torch.equal(v, before[k]), k


class FakeEnv:
    def __init__(self, n, telem_seed):
        self.n, self.rng, self.t = n, np.random.default_rng(telem_seed), 0
        self.dtype = np.dtype([("level", "<i2"), ("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("health", "<i2"), ("action", "<u4"), ("stars", "<i2")])

    def step(self, actions):
        self.t += 1
        return np.full((self.n, 240, 320, 3), (self.t * 7) % 200 + 30, np.uint8)

    def dones(self):
        return np.full(self.n, self.t <= 1)

    def restart(self, mask):
        pass

    def telem(self):
        out = np.zeros(self.n, self.dtype)
        for c in self.dtype.names:
            out[c] = self.rng.integers(0, 1000, self.n)
        return out

    def close(self):
        pass


class FakeSenses:
    def __init__(self, n):
        self.n, self.rng = n, np.random.default_rng(5)

    def __call__(self, t, frames, first):
        tok = torch.as_tensor(self.rng.integers(-50, 50, (self.n, *GRID, K), dtype=np.int8))
        ev = [{"body": 1, "a": t - 70, "b": t - 61, "kind": "death", "paid": False, "gameover": False}] if t == 120 else []
        return tok, np.full(self.n, 4), np.zeros(self.n, bool), ev


def test_telemetry_never_changes_what_the_agent_does(tmp_path):
    import squirrel as drv
    outs = []
    for telem_seed in (0, 1):
        torch.manual_seed(0)
        ag = Squirrel(3, DEV, seed=7, cap=3000, warm=10 ** 9)
        run = tmp_path / f"r{telem_seed}"
        run.mkdir()
        acts = []
        orig = ag.act
        ag.act = lambda: (acts.append(orig()), acts[-1])[1]
        drv.loop(FakeEnv(3, telem_seed), ag, FakeSenses(3), run, 3, lambda t, w: t >= 150, telem=drv.Telem(run), log_every=1e9)
        outs.append((np.stack(acts), ag.replay.r.copy()))
    assert (outs[0][0] == outs[1][0]).all()
    assert outs[0][1][59, 1] == -1.0 and outs[0][1].sum() == -1.0


@pytest.mark.skipif(not torch.cuda.is_available() or not Path("/home/yezus/agent/runs/s5/pilot/first/clean/run/store").exists(), reason="needs a GPU and the pilot store")
def test_surgery_reads_held_out_rows_of_a_real_store(tmp_path):
    from couch.agent.surgery import surgery
    st = sq.Stores(["/home/yezus/agent/runs/s5/pilot/first/clean/run/store", "/home/yezus/agent/runs/s5/pilot/clean/run/store"], tmp_path, log=lambda s: None, hold=5)
    assert all(it["heldmask"].any() and not it["heldmask"].all() for it in st.items)
    rng = np.random.default_rng(0)
    for _ in range(20):
        j, s, i = st.pick(rng, 64)
        assert not st.items[j]["heldmask"][i]
        j, s, i = st.pick(rng, 64, held=True)
        assert st.items[j]["heldmask"][i]
    x, a, r, f, G = st.sample(rng, 8, 64, focus=1.0)[:5]
    assert (r != 0).any(axis=1).all() and G.shape == r.shape
    ag = Squirrel(2, DEV, seed=0, cap=200)
    rep = surgery(ag, st, rng)
    print(rep)
    assert rep["reward"]["deaths"] + rep["reward"]["arrivals"] > 0
    assert set(rep["imagine_mse"]["real"]) == {1, 5, 10, 20, 30}


def test_auc_handles_ties_and_order():
    from couch.agent.surgery import auc
    assert auc(np.zeros(5), np.zeros(9)) == 0.5
    assert auc(np.array([2.0, 3.0]), np.array([0.0, 1.0])) == 1.0
    assert auc(np.array([0.0]), np.array([1.0, 2.0])) == 0.0


class EventSenses(FakeSenses):
    def __call__(self, t, frames, first):
        tok, lives, dark, _ = super().__call__(t, frames, first)
        ev = []
        if t == 150:
            ev.append({"body": 0, "a": 120, "b": 126, "kind": "arrival", "paid": True, "gameover": False})
        if t == 220:
            ev.append({"body": 1, "a": 190, "b": 196, "kind": "death", "paid": False, "gameover": False})
        if t == 260:
            ev.append({"body": 2, "a": 230, "b": 236, "kind": "death", "paid": False, "gameover": True})
        return tok, lives, dark, ev


@pytest.mark.skipif(not torch.cuda.is_available() or not Path("/home/yezus/agent/runs/s5/pilot/first/clean/run/store").exists(), reason="needs a GPU and the pilot store")
def test_live_loop_with_goal_memory_runs_end_to_end(tmp_path):
    import squirrel as drv
    st = sq.Stores(["/home/yezus/agent/runs/s5/pilot/first/clean/run/store", "/home/yezus/agent/runs/s5/pilot/clean/run/store"], tmp_path / "labels", log=lambda s: None)
    ag = Squirrel(3, DEV, seed=7, cap=3000, warm=600, ratio=4, plan=8, plan_h=4)
    ag.stores = st
    goals = drv.Goals(ag, 3, st, per_depth=20)
    assert goals.lib and min(e["depth"] for e in goals.lib) == 1
    run = tmp_path / "run"
    run.mkdir()
    t = drv.loop(FakeEnv(3, 0), ag, EventSenses(3), run, 3, lambda t, w: t >= 300, telem=drv.Telem(run), log_every=1e9, goals=goals)
    assert t == 300 and ag.online > 0
    assert ag.replay.r[126, 0] == 1.0 and ag.replay.r[196, 1] == -1.0
    assert goals.stats["added"] == 1 and goals.lib[-1]["src"] == "live" and goals.lib[-1]["depth"] == 1
    assert goals.depth[0] == 1 and goals.depth[1] == 0
    assert (ag.gmask[:1] == 1).all() or not any(e["depth"] == 2 for e in goals.lib)


def test_exact_returns_live_equal_offline_and_stop_at_a_restart():
    rng = np.random.default_rng(0)
    R, n = 3000, 3
    r = np.zeros((R, n), np.float32)
    f = np.zeros((R, n), bool)
    f[0] = True
    f[1700, 1] = True
    for t, i, v in ((400, 0, 1.0), (1650, 1, 1.0), (1701, 1, -1.0), (2900, 2, 1.0), (300, 2, -1.0)):
        r[t, i] = v
    G = sq.mc_returns(r, f, tail=200)
    assert G[399, 0] == 1.0 and abs(G[0, 0] - sq.GAMMA ** 399) < 1e-5 and G[400, 0] == 0.0
    assert abs(G[1600, 1] - sq.GAMMA ** 49) < 1e-5 and G[1699, 1] == 0.0 and G[1700, 1] == -1.0
    assert np.isnan(G[R - 100]).all() and np.isfinite(G[: R - 201]).all()
    rp = Replay((R + 10) * n, n)
    for t in range(R):
        rp.add(np.zeros((n, *GRID, K), np.int8), np.zeros((n, 1 + NB), np.uint8), np.zeros(n, np.float32), f[t])
    for t, i in zip(*np.nonzero(r)):
        assert rp.reward(int(t), int(i), float(r[t, i]))
    ok = np.isfinite(G)
    assert np.abs(rp.G[:R][ok] - G[ok]).max() < 1e-4
    assert G[299, 2] == -1.0 and G[200, 2] < 0 and G[310, 2] > 0 and rp.dead[300, 2] and not rp.dead[301, 2]
    x, a, rr, ff, GG, hh, el, dd = rp.sample(rng, 64, 32)
    assert np.isnan(GG).any() and np.isfinite(GG).any()


def depth_returns(d, f, dead):
    R, n = d.shape
    Gd, g = np.zeros((R, n), np.float32), np.zeros(n, np.float32)
    for t in range(R - 2, -1, -1):
        g = np.where(f[t + 1], 0.0, d[t + 1] + sq.GAMMA * g * ~dead[t + 1]).astype(np.float32)
        Gd[t] = g
    return Gd


def test_depth_writes_equal_offline_returns_and_deaths_written_late_cut_them():
    rng = np.random.default_rng(4)
    R, n = 2200, 3
    f = np.zeros((R, n), bool)
    f[0], f[900, 2] = True, True
    rp = Replay((R + 10) * n, n)
    for t in range(R):
        rp.add(np.zeros((n, *GRID, K), np.int8), np.zeros((n, 1 + NB), np.uint8), np.zeros(n, np.float32), f[t])
    assert rp.el[0].tolist() == [0, 0, 0] and rp.el[899, 2] == 899 and rp.el[900, 2] == 0 and rp.el[905, 2] == 5 and rp.el[R - 1, 0] == R - 1
    d = np.where(rng.random((R, n)) < 0.3, rng.normal(0, 0.02, (R, n)), 0.0).astype(np.float32)
    d[0], d[900, 2] = 0.0, 0.0
    dead = np.zeros((R, n), bool)
    dead[700, 0], dead[1500, 1] = True, True
    for t in range(R):
        for i in np.flatnonzero(d[t]):
            assert rp.depth(t, int(i), float(d[t, i]))
        if t == 760:
            assert rp.reward(700, 0, -1.0)
    assert rp.reward(1500, 1, -1.0)
    Gd = depth_returns(d, f, dead)
    assert np.abs(rp.Gd[:R] - Gd).max() < 2e-4
    assert abs(rp.Gd[699, 0] - d[700, 0]) < 1e-5 and rp.dead[700, 0] and rp.r[700, 0] == -1.0
    x, a, r, ff, G, h, el, dd = rp.sample(rng, 16, 32)
    assert el.dtype == np.int32 and dd.dtype == bool
    k = rp.last_sample
    rows = k[0][:, None] + np.arange(32)
    assert np.allclose(r, rp.r[rows % rp.c, k[1][:, None]] + rp.d[rows % rp.c, k[1][:, None]])
    path = Path(__file__).parent / "_depth_replay_tmp.npz"
    try:
        rp.save(path)
        rp2 = Replay((R + 10) * n, n)
        rp2.load(path)
        assert np.array_equal(rp2.el, rp.el) and np.array_equal(rp2.Gd, rp.Gd) and np.array_equal(rp2.d, rp.d)
    finally:
        path.unlink(missing_ok=True)


def test_live_loop_with_the_depth_drive_writes_after_the_delay(tmp_path):
    import squirrel as drv
    ag = Squirrel(3, DEV, seed=7, cap=3000, warm=10 ** 9, depth=1.0)
    with torch.no_grad():
        ag.deep[-1].weight.normal_(0, 0.05)
    run = tmp_path / "run"
    run.mkdir()
    t = drv.loop(FakeEnv(3, 0), ag, FakeSenses(3), run, 3, lambda t, w: t >= 300, telem=drv.Telem(run), log_every=1e9, arrive=False, depth=True)
    rp = ag.replay
    assert t == 300 and (rp.d[:300] != 0).sum() > 10 and np.abs(rp.d[:300]).sum() > 0
    assert rp.r[59, 1] == -1.0 and (rp.r[:300] > 0).sum() == 0
    Gd = depth_returns(rp.d[:300], rp.f[:300], rp.dead[:300])
    assert np.abs(rp.Gd[:300] - Gd).max() < 2e-4


def test_frequent_pays_write_back_equals_offline_returns_and_stop_at_deaths():
    rng = np.random.default_rng(3)
    R, n = 2500, 3
    r = np.zeros((R, n), np.float32)
    f = np.zeros((R, n), bool)
    f[0], f[1200, 0] = True, True
    hit = rng.random((R, n)) < 0.05
    r[hit] = rng.choice([0.01, 0.05, 0.1], int(hit.sum())).astype(np.float32)
    r[800, 1], r[1500, 2], r[1500, 0] = -1.0, -1.0, -1.0
    rp = Replay((R + 10) * n, n)
    for t in range(R):
        rp.add(np.zeros((n, *GRID, K), np.int8), np.zeros((n, 1 + NB), np.uint8), np.zeros(n, np.float32), f[t])
    for t, i in sorted(zip(*np.nonzero(r < 0))):
        rp.reward(int(t), int(i), float(r[t, i]))
    for t, i in sorted(zip(*np.nonzero(r > 0))):
        rp.reward(int(t), int(i), float(r[t, i]))
    G = sq.mc_returns(r, f, tail=0)
    assert np.abs(rp.G[:R] - G).max() < 1e-4
    assert G[799, 1] < -0.99 and G[1199, 0] == 0.0
    assert int(rp.meta[1]) == int(((r >= 0.05) | (r < 0)).sum())


def test_place_drive_pays_once_per_place_per_session_and_habituates():
    class Holder:
        place, place_rho, dev = None, torch.tensor(0.5), torch.device("cpu")
    one = sq.Novelty(1, Holder(), unit=0.1, floor=0.0, habit=4.0, cap=4, ep=4, keep=False)
    e = torch.eye(sq.PD)
    assert one.step(None, [True], [False], phi=e[[0]])[0][0] == pytest.approx(0.1)
    for _ in range(9):
        assert one.step(None, [False], [False], phi=e[[0]])[0][0] == 0
    assert one.step(None, [True], [False], phi=e[[0]])[0][0] == pytest.approx(0.1 * np.exp(-10 / 4))
    for _ in range(30):
        one.step(None, [False], [False], phi=e[[0]])
    pay, info = one.step(None, [True], [False], phi=e[[0]])
    assert pay[0] == 0 and not info and float(one.c[0]) == 42.0
    nov = sq.Novelty(2, Holder(), unit=0.1, floor=0.1, habit=4.0, cap=8, ep=8, keep=False, shape="sqrt")
    no, yes = np.zeros(2, bool), np.ones(2, bool)
    pay, _ = nov.step(None, yes, no, phi=e[[0, 0]])
    assert pay[0] == pytest.approx(0.1) and pay[1] == pytest.approx(0.1 / np.sqrt(1.25))
    pay, _ = nov.step(None, no, no, phi=e[[0, 0]])
    assert (pay == 0).all()
    pay, _ = nov.step(None, no, no, phi=e[[1, 0]])
    assert pay[0] == pytest.approx(0.1) and pay[1] == 0
    pay, _ = nov.step(None, np.array([True, False]), no, phi=e[[0, 1]])
    assert pay[0] == pytest.approx(0.1 / np.sqrt(1 + 5 / 4)) and pay[1] == pytest.approx(0.1 / np.sqrt(1.25))
    assert float(nov.c[0]) == 6.0 and float(nov.c[1]) == 2.0
    pay, _ = nov.step(None, no, yes, phi=e[[2, 3]])
    assert (pay == 0).all()
    for _ in range(400):
        pay, _ = nov.step(None, np.array([True, False]), no, phi=e[[0, 1]])
    assert pay[0] == pytest.approx(0.01) and nov.N == 2
    rep = nov.report()
    assert rep["protos"] == 2 and rep["pays_per_body_min"] > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_live_loop_with_the_place_drive_writes_pays_after_the_delay(tmp_path):
    import squirrel as drv
    ag = Squirrel(3, DEV, seed=7, cap=3000, warm=10 ** 9, place=1.0)
    ag.place_rho.fill_(0.05)
    nov = sq.Novelty(3, ag, cap=256, ep=64)
    run = tmp_path / "run"
    run.mkdir()
    t = drv.loop(FakeEnv(3, 0), ag, FakeSenses(3), run, 3, lambda t, w: t >= 200, telem=drv.Telem(run), log_every=1e9, nov=nov, arrive=False)
    assert t == 200 and nov.N > 0
    rp = ag.replay
    assert (rp.r[:200] > 0).sum() >= 3 * 50 and rp.r[:200].max() <= 0.1 + 1e-6 and rp.r[59, 1] <= -0.9 + 1e-6
    G = sq.mc_returns(rp.r[:200], rp.f[:200], tail=0)
    assert np.abs(rp.G[:200] - G).max() < 1e-4
    assert (run / "novelty.pt").exists() and list((run / "pays").glob("p*.npz"))
    nov2 = sq.Novelty(3, ag, cap=256, ep=64)
    nov2.load(run / "novelty.pt")
    assert nov2.N == nov.N and torch.allclose(nov2.P[:nov.N], nov.P[:nov.N], atol=1e-3)
    nov3 = sq.Novelty(3, ag, cap=512, ep=64, habit=0.01)
    rep = drv.prime(nov3, rp)
    assert rep["prime_rows"] == 200 and nov3.N > 0 and int(nov3.m.max()) == 0 and nov3.acc["pays"] == 0
    assert nov3.N == 3 * 64 and float(nov3.c[:nov3.N].sum()) == 3 * 64


def test_held_presses_repeat_at_the_set_rate_and_frozen_reads_keep_it(tmp_path):
    ag = Squirrel(64, DEV, seed=0, cap=6400, stick=0.75)
    x = np.zeros((64, *GRID, K), np.int8)
    same = []
    for t in range(40):
        ag.observe(x, np.zeros(64), np.array([t == 0] * 64))
        prev = ag.prev.copy()
        a = ag.act()
        if t:
            same.append((a == prev).all(1).mean())
    assert 0.74 < np.mean(same) < 0.85, np.mean(same)
    held = ag.replay.h[1:40]
    assert 0.65 < held.mean() < 0.85 and (ag.replay.a[1:40][held] == ag.replay.a[0:39][held]).all()
    ag.save(tmp_path / "s.pt")
    assert sq.load(str(tmp_path / "s.pt"), 2, DEV, learn=False).stick == 0.75
    assert sq.load(str(tmp_path / "s.pt"), 2, DEV, learn=False, stick=None).stick == 0.75
    assert sq.load(str(tmp_path / "s.pt"), 2, DEV, learn=False, stick=0.5).stick == 0.5


def test_positive_events_replay_their_approach_and_deaths_stay_local():
    rp = Replay(4000 * 2, 2)
    for t in range(3500):
        rp.add(np.zeros((2, *GRID, K), np.int8), np.zeros((2, 1 + NB), np.uint8), np.zeros(2, np.float32), np.array([t == 0] * 2))
    rp.reward(2000, 0, 1.0)
    rng = np.random.default_rng(0)
    x, a, r, f, G, h, *_ = rp.sample(rng, 512, 64, focus=1.0, back=sq.BACK)
    hit = (r != 0).any(1).mean()
    assert 0.45 < hit < 0.65, hit
    x, a, r, f, G, h, *_ = rp.sample(rng, 64, 64, focus=1.0, back=sq.BACK, blind=True)
    assert (r != 0).any(1).mean() < 0.1
    rp2 = Replay(4000 * 2, 2)
    for t in range(3500):
        rp2.add(np.zeros((2, *GRID, K), np.int8), np.zeros((2, 1 + NB), np.uint8), np.zeros(2, np.float32), np.array([t == 0] * 2))
    rp2.reward(2000, 1, -1.0)
    x, a, r, f, G, h, *_ = rp2.sample(rng, 64, 64, focus=1.0, back=sq.BACK)
    assert (r != 0).any(1).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_split_learner_trains_on_the_shared_replay_and_play_loads_its_weights(tmp_path):
    import argparse
    import time
    import squirrel as drv
    n = 3
    src = tmp_path / "src.pt"
    Squirrel(n, DEV, seed=7, cap=6000).save(src)
    run = tmp_path / "run"
    run.mkdir()
    cfg = dict(learn_device=DEV, run=str(run), envs=n, old=0.0, stores="", labels="", focus=0.25, shuffle=0, seed=7, pub_every=1.0, log_every=1.0, keep_min=0.05,
               beta=0.01, ratio=64.0, cap=90000, size="S", batch=8, plan=1, plan_h=10, explore=0.2, contrast=1.0, goal_p=0.25, kappa=0.05, mc=1.0, sil=1.0, stick=0.75,
               lr=1e-4, plan_q=0.0, plan_prior=0.02, plan_m=8, place=1.0, place_init="", store_arrivals=0, contrast_mode=None, place_kind=None, lp=None, lp_lag=None,
               lp_every=None, lp_pay=None, anchor=None, actor_wait=None, no_camera=None, depth=1.0, depth_q=0.1, lp_init="", hs=None, practice=0, hs_shuffle=None, wm_freeze=None, chooser=0)
    ag = sq.load(str(src), n, DEV, learn=True, **drv.knobs(argparse.Namespace(**cfg)))
    w0 = {k: v.clone() for k, v in ag.actor.state_dict().items()}
    arrays = ag.replay.share()
    proc = torch.multiprocessing.get_context("spawn").Process(target=drv.learner, args=(cfg, str(src), arrays), daemon=True)
    proc.start()
    pub = {"proc": proc, "path": run / "pub.pt", "mtime": 0, "check": 0.0}
    t0 = time.time()
    t = drv.loop(FakeEnv(n, 0), ag, EventSenses(n), run, n, lambda t, w: (t >= 1200 and ag.online >= 20) or w > 240, telem=drv.Telem(run), log_every=1e9, pub=pub)
    (run / "STOP_LEARN").touch()
    proc.join(120)
    print("ticks", t, "online", ag.online, "seconds", round(time.time() - t0, 1))
    assert proc.exitcode == 0 and time.time() - t0 < 240 and t < 30000, (proc.exitcode, t)
    assert ag.replay.r[126, 0] == 1.0 and ag.replay.G[125, 0] == 1.0 and ag.replay.r[196, 1] == -1.0 and ag.replay.dead[196, 1]
    assert ag.online >= 20 and ag.stick == 0.75
    assert any(not torch.equal(v, ag.actor.state_dict()[k]) for k, v in w0.items())
    final = torch.load(run / "learner.pt", map_location="cpu", weights_only=False)
    assert final["updates"] >= ag.updates and final["cfg"]["stick"] == 0.75 and final["cfg"]["sil"] == 1.0
    rows = [json.loads(x) for x in open(run / "learn.jsonl")]
    assert rows and "sil_pos" in rows[-1] and rows[-1]["updates"] > 0
    assert rows[-1]["place_rho"] > 0 and rows[-1]["g_place"] > 0 and float(ag.place_rho) > 0
    assert list(run.glob("ckpt_u*.pt"))


@pytest.mark.skipif(not Path("/home/yezus/agent/runs/s5/pilot/first/clean/run/store").exists(), reason="needs the pilot store")
def test_twin_replay_focus_carries_no_outcome(tmp_path):
    S = ["/home/yezus/agent/runs/s5/pilot/first/clean/run/store", "/home/yezus/agent/runs/s5/pilot/clean/run/store"]
    true, blind = sq.Stores(S, tmp_path, log=lambda s: None), sq.Stores(S, tmp_path, log=lambda s: None, blind=True, seed=3)
    assert all((it["r"][it["events"][:, 0], it["events"][:, 1]] != 0).all() for it in true.items)
    hit = np.mean([(it["r"][it["events"][:, 0], it["events"][:, 1]] != 0).mean() for it in blind.items])
    assert hit < 0.02, hit
    assert [len(it["events"]) for it in true.items] == [len(it["events"]) for it in blind.items]
    assert all((a["held_events"] == b["held_events"]).all() for a, b in zip(true.items, blind.items))
    rng = np.random.default_rng(0)
    x, a, r, f, G = true.sample(rng, 16, 64, focus=1.0)[:5]
    xb, ab, rb, fb, Gb = blind.sample(rng, 16, 64, focus=1.0)[:5]
    assert (r != 0).any(1).mean() > 0.9 and (rb != 0).any(1).mean() < 0.3


def test_live_replay_focus_replays_own_events_and_the_twin_does_not():
    rp = Replay(4000 * 4, 4)
    for t in range(3000):
        rp.add(np.zeros((4, *GRID, K), np.int8), np.zeros((4, 1 + NB), np.uint8), np.zeros(4, np.float32), np.array([t == 0] * 4))
    rp.reward(1500, 2, 1.0)
    rng = np.random.default_rng(0)
    x, a, r, f, G, h, *_ = rp.sample(rng, 64, 64, focus=1.0)
    assert (r != 0).any(1).all()
    x, a, r, f, G, h, *_ = rp.sample(rng, 64, 64, focus=1.0, blind=True)
    assert (r != 0).any(1).mean() < 0.1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_self_imitation_ignores_held_presses_and_unpaid_rows():
    ag = Squirrel(2, DEV, seed=0, cap=400)
    B, T = 4, 32
    x = np.random.default_rng(0).integers(-50, 50, (B, T, *GRID, K)).astype(np.int8)
    a = np.zeros((B, T, 1 + NB), np.uint8)
    a[..., 0] = 7
    r = np.zeros((B, T), np.float32)
    f = np.zeros((B, T), bool)
    f[:, 0] = True
    G = np.zeros((B, T), np.float32)
    h = np.zeros((B, T), bool)
    G[0, 10:20] = 0.5
    ag.train_step((x, a, r, f, G, h))
    pos_free = ag.stats["sil_pos"]
    h[0, 11:21] = True
    ag.train_step((x, a, r, f, G, h))
    pos_held = ag.stats["sil_pos"]
    assert pos_free > 0 and pos_held == 0.0, (pos_free, pos_held)
    G[:] = 0.0
    ag.train_step((x, a, r, f, G, np.zeros_like(h)))
    assert ag.stats["sil_pos"] == 0.0 and ag.stats["sil"] == 0.0


def test_practice_follows_a_remembered_route_pays_waypoints_and_resets_on_death(tmp_path):
    from couch.agent.practice import DESC, Practice
    pr = Practice(2, DEV, cap=64, every=1, tau_loc=0.9, tau_wp=0.9, tau_goal=0.9, spacing=2, near=2, far=8, window=3, lost=5, explore=4, refresh=1000, cands=8, temp=0.0)
    basis = torch.nn.functional.normalize(torch.randn(12, DESC, device=DEV), dim=-1)
    tok0 = lambda i: basis[i]
    pr.new_life(0, 0)
    pr.new_life(1, 0)
    for t in range(10):
        d = torch.stack([tok0(t), tok0(11)])
        pr.push(t, d, t, np.array([True, False]))
    assert pr.N == 10 and len(pr.index[int(pr.cur_life[0])]) == 10
    pr.refresh()
    pr.new_life(0, 100)
    r = pr.choose(1, tok0(1), 100)
    assert r is not None and r["from"] == 1 and pr.tick[r["goal"]] - pr.tick[r["from"]] > 2 and pr.tick[r["goal"]] - pr.tick[r["from"]] <= 8
    assert list(pr.tick[r["idx"]]) == sorted(pr.tick[r["idx"]]) and r["idx"][-1] == r["goal"]
    pr.route[1], pr.mode[1], pr.cur_life[1] = r, 1, 999
    pays = []
    goal_tick = int(pr.tick[r["goal"]])
    for t, step in enumerate(range(2, goal_tick + 1)):
        D = torch.stack([tok0(11), tok0(step)])
        pays += pr.advance(100 + t, D, np.zeros(2, bool), np.zeros(2, bool), None)
    assert pays and abs(sum(v for _, v in pays) - (pr.w_wp * len(r["idx"]) + pr.w_goal)) < 1e-6 and pr.mode[1] == 2 and not pr.gmask[1]
    assert pr.stats["success"] == 1
    pr.route[1], pr.mode[1] = dict(r, cur=0, last=200), 1
    for t in range(200, 207):
        pr.advance(t, torch.stack([tok0(11), tok0(11)]), np.zeros(2, bool), np.zeros(2, bool), None)
    assert pr.stats["lost"] == 1 and pr.mode[1] == 2
    pr.route[1], pr.mode[1] = dict(r, cur=0, last=300), 1
    pr.death(1, 300)
    assert pr.mode[1] == 0 and pr.route[1] is None and pr.until[1] == 330
    pr.save(tmp_path / "p.pt")
    p2 = Practice(2, DEV, cap=64, every=1, learn=False)
    p2.load(tmp_path / "p.pt")
    assert p2.N == pr.N and np.array_equal(p2.tick[:p2.N], pr.tick[:pr.N]) and torch.allclose(p2.D[:p2.N].float(), pr.D[:pr.N].float())
    assert sum(len(q) for q in p2.index.values()) == p2.N


def test_live_loop_with_practice_and_hindsight_hands_runs_end_to_end(tmp_path):
    import squirrel as drv
    from couch.agent.practice import Practice
    ag = Squirrel(3, DEV, seed=7, cap=3000, warm=200, ratio=4, hs=1.0, dgoal=1, goal_p=0.0, batch=4, seq=64)
    pr = Practice(3, DEV, cap=4096, every=5, tau_loc=-1.0, tau_wp=-1.0, tau_goal=-1.0, near=5, far=60, lost=40, explore=10, refresh=50)
    run = tmp_path / "run"
    run.mkdir()
    seen = []
    orig = ag.act
    ag.act = lambda: (seen.append(ag.gmask.clone()), orig())[1]
    t = drv.loop(FakeEnv(3, 0), ag, FakeSenses(3), run, 3, lambda t, w: t >= 320, telem=drv.Telem(run), log_every=1e9, arrive=False, practice=pr)
    rp = ag.replay
    assert t == 320 and pr.N > 50 and pr.stats["set"] + pr.stats["success"] > 0
    assert (rp.r[:320] > 0).sum() > 0 and rp.r[59, 1] == -1.0
    assert any(bool(m.any()) for m in seen)
    assert ag.online > 0 and "hs_loss" in ag.stats and ag.stats["hs_pairs"] > 0


def test_live_loop_wanders_at_the_frontier_and_stores_segment_starts_as_fresh(tmp_path):
    import squirrel as drv
    from couch.agent.drives import Wander
    from couch.agent.practice import Practice
    ag = Squirrel(3, DEV, seed=7, cap=3000, warm=200, ratio=4, hs=1.0, dgoal=1, goal_p=0.0, batch=4, seq=64, stick=0.75)
    pr = Practice(3, DEV, cap=4096, every=5, cells=16, gate=0.9, tau_loc=2.0, near=5, far=60, lost=40, explore=10, refresh=50, wander=40)
    run = tmp_path / "run"
    run.mkdir()
    wild = []
    orig = pr.advance
    pr.advance = lambda *x, **k: (orig(*x, **k), wild.append(pr.wild.copy()))[0]
    t = drv.loop(FakeEnv(3, 0), ag, FakeSenses(3), run, 3, lambda t, w: t >= 400, telem=drv.Telem(run), log_every=1e9, arrive=False, practice=pr, wander=Wander(3, STICK, seed=2))
    wild = np.array(wild)
    rp = ag.replay
    assert t == 400 and wild[60:].any() and pr.stats["wanders"] > 0
    w = np.flatnonzero(wild[100:399, 0]) + 101
    assert len(w) and (~rp.h[w, 0]).sum() < len(w) and (~rp.h[w, 0]).sum() > 0
    assert ag.online > 0 and ag.stats["hs_pairs"] > 0


def test_practice_gate_leaves_common_places_to_the_habit_and_round_trips(tmp_path):
    from couch.agent.practice import DESC, Practice
    pr = Practice(1, DEV, cap=256, every=1, cells=4, gate=0.05, refresh=10 ** 9, tau_loc=0.9)
    basis = torch.nn.functional.normalize(torch.randn(4, DESC, device=DEV), dim=-1)
    for life in range(6):
        pr.new_life(0, 0)
        for t in range(10):
            pr.push(t, basis[0:1] if life < 5 or t < 5 else basis[1:2], t, np.array([True]))
    pr.refresh()
    common = int((pr.cent @ basis[0]).argmax())
    assert pr.nl[common] == 6 and pr.gate_v < 6
    pr.new_life(0, 100)
    pr.until[0] = 0
    pr.advance(200, basis[0:1], np.zeros(1, bool), np.zeros(1, bool), None)
    assert pr.stats["gated"] == 1 and pr.mode[0] == 2
    pr.save(tmp_path / "g.pt")
    p2 = Practice(1, DEV, cap=256, learn=False)
    p2.load(tmp_path / "g.pt")
    assert p2.gate_q == 0.05 and p2.gate_v == pr.gate_v and torch.allclose(p2.cent, pr.cent)


def test_frontier_rests_wander_in_training_only_and_common_rests_stay_with_the_habit():
    from couch.agent.drives import Wander
    from couch.agent.practice import DESC, Practice
    basis = torch.nn.functional.normalize(torch.randn(4, DESC, device=DEV), dim=-1)
    mems = {}
    for learn in (True, False):
        pr = Practice(2, DEV, cap=256, every=1, cells=4, gate=0.05, refresh=10 ** 9, tau_loc=0.9, wander=30, learn=True)
        for life in range(6):
            pr.new_life(0, 0)
            for t in range(10):
                pr.push(t, basis[0:1] if life < 5 or t < 5 else basis[1:2], t, np.array([True, False]))
        pr.refresh()
        pr.learn = learn
        for i in range(2):
            pr.new_life(i, 100)
        pr.until[:] = 0
        pr.advance(200, torch.stack([basis[0], basis[1]]), np.zeros(2, bool), np.zeros(2, bool), None)
        mems[learn] = (pr.mode.copy(), pr.wild.copy(), pr.until.copy())
    mode, wild, until = mems[True]
    assert mode.tolist() == [2, 2] and wild.tolist() == [False, True] and until.tolist() == [250, 230]
    assert not mems[False][1].any() and mems[False][2].tolist() == [250, 250]
    w = Wander(3, STICK, seed=1)
    act = np.zeros((3, 1 + NB), np.uint8)
    act[:, 0], act[:, 1] = 12, 1
    held, dirs = [], []
    for _ in range(200):
        out, cont = w.apply(act, np.array([True, True, False]))
        held.append(cont)
        dirs.append(out[:, 0].copy())
        assert out[2, 0] == 12 and (out[:, 1] == 1).all()
    held, dirs = np.array(held), np.array(dirs)
    starts = (~held[:, 0]).sum()
    assert 0 < starts < 200 and not held[:, 2].any() and len(set(dirs[:, 0].tolist())) > 3
    assert all(dirs[t, 0] == dirs[t - 1, 0] for t in range(1, 200) if held[t, 0])


def test_hindsight_trains_only_the_hands_and_the_habit_acts_without_a_goal():
    ag = Squirrel(4, DEV, seed=3, cap=2000, warm=10 ** 9, hs=1.0, dgoal=1, goal_p=0.0, batch=4, seq=64, actor_wait=10 ** 9, plan=1)
    rng = np.random.default_rng(0)
    for t in range(300):
        ag.replay.add(rng.integers(-50, 50, (4, *GRID, K), dtype=np.int8), np.c_[rng.integers(0, 25, (4, 1)), rng.integers(0, 2, (4, NB))].astype(np.uint8), np.zeros(4, np.float32), np.full(4, t == 0))
    a0 = {k: v.clone() for k, v in ag.actor.state_dict().items()}
    h0 = {k: v.clone() for k, v in ag.hands.state_dict().items()}
    for _ in range(3):
        ag.train_step(ag.replay.sample(ag.rng, 4, 64))
    assert all(torch.equal(v, ag.actor.state_dict()[k]) for k, v in a0.items())
    assert any(not torch.equal(v, ag.hands.state_dict()[k]) for k, v in h0.items()) and ag.stats["hs_pairs"] > 0
    ag.reset()
    ag.prev[:] = 0
    with torch.no_grad():
        ag.hands.net[-1].bias.zero_()
        ag.hands.net[-1].weight.zero_()
        ag.hands.net[-1].bias[STICK + 1] = 20.0
        ag.actor.net[-1].bias[STICK + 1] = -20.0
    ag.stick = 0.0
    ag.set_goal_desc(torch.zeros(4, 768, device=DEV), np.array([1, 1, 0, 0]))
    a = ag.act()
    assert a[:2, 2].all() and not a[2:, 2].any()


def test_frozen_world_model_keeps_its_weights_while_the_hands_learn():
    ag = Squirrel(4, DEV, seed=5, cap=2000, warm=10 ** 9, hs=1.0, dgoal=1, goal_p=0.0, batch=4, seq=64, actor_wait=10 ** 9, plan=1, wm_freeze=1)
    rng = np.random.default_rng(1)
    for t in range(300):
        ag.replay.add(rng.integers(-50, 50, (4, *GRID, K), dtype=np.int8), np.c_[rng.integers(0, 25, (4, 1)), rng.integers(0, 2, (4, NB))].astype(np.uint8), np.zeros(4, np.float32), np.full(4, t == 0))
    w0 = {k: v.clone() for k, v in list(ag.rssm.state_dict().items()) + list(ag.enc.state_dict().items())}
    h0 = {k: v.clone() for k, v in ag.hands.state_dict().items()}
    for _ in range(3):
        ag.train_step(ag.replay.sample(ag.rng, 4, 64))
    now = dict(list(ag.rssm.state_dict().items()) + list(ag.enc.state_dict().items()))
    assert all(torch.equal(v, now[k]) for k, v in w0.items())
    assert any(not torch.equal(v, ag.hands.state_dict()[k]) for k, v in h0.items())


def test_chooser_shows_rare_remembered_moments_and_its_pick_steers_goal_choice(tmp_path):
    from concurrent.futures import Future
    from couch.agent.practice import DESC, Chooser, Practice
    pr = Practice(2, DEV, cap=512, every=1, cells=8, gate=0.05, refresh=10 ** 9, tau_loc=0.9, near=1, far=20, temp=0.0)
    basis = torch.nn.functional.normalize(torch.randn(12, DESC, device=DEV), dim=-1)
    frames = np.random.default_rng(0).integers(0, 255, (2, 240, 320, 3), dtype=np.uint8)
    for life in range(4):
        pr.new_life(0, 0)
        pr.new_life(1, 0)
        for t in range(12):
            pr.push(t, torch.stack([basis[t], basis[t]]), t, np.array([True, True]), frames)
    pr.refresh()
    asked = []

    def ask(text, imgs):
        f = Future()
        f.set_result({"pick": 1, "why": "test"})
        asked.append((text, imgs[0].shape))
        return f
    ch = Chooser(pr, ask, "GAME: test brief.", log=tmp_path / "c.jsonl", every=1.0, k=4, ctx=4)
    ch.step(10.0)
    ch.step(10.5)
    assert asked and "test brief" in asked[0][0] and "lettered A-D" in asked[0][0] and asked[0][1] == (192 * 2 + 12, 256 * 4, 3) and pr.favored is not None and ch.picks == 1
    rec = json.loads(open(tmp_path / "c.jsonl").readline())
    assert (tmp_path / "sheets" / "0000.jpg").exists() and rec["sheet"] == 0
    import cv2
    from couch.agent.s2 import S2
    red = np.zeros((2, 240, 320, 3), np.uint8)
    red[..., 0] = 255
    pr.thumb = [None] * pr.cap
    for life in range(4):
        pr.new_life(0, 0)
        pr.new_life(1, 0)
        for t in range(12):
            pr.push(t, torch.stack([basis[t], basis[t]]), t, np.array([True, True]), red)
    img, _ = ch.sheet()
    assert img[100, 128, 0] > 200 and img[100, 128, 2] < 60
    s2 = S2.__new__(S2)
    s2.dir = tmp_path
    seen = cv2.imread(str(S2.image(s2, img, scale=1)))
    assert seen[100, 128, 2] > 200 and seen[100, 128, 0] < 60
    fav_entry = int(rec["entry"])
    assert torch.allclose(pr.favored, pr.D[fav_entry].float())
    pr.new_life(0, 100)
    pr.until[0] = 0
    r = pr.choose(0, basis[0], 100, only_fav=True)
    assert r is None or float(pr.D[r["goal"]].float() @ pr.favored) >= 0.9
    pr.save(tmp_path / "f.pt")
    p2 = Practice(2, DEV, cap=512, learn=False)
    p2.load(tmp_path / "f.pt")
    assert torch.allclose(p2.favored, pr.favored)
