import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from couch.agent import squirrel as sq
from couch.agent.squirrel import GRID, NB, K, Replay, Squirrel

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


class StubS2:
    def __init__(self, more):
        self.more, self.calls = more, 0

    def ask(self, text, frames, schema=None, key=None, scale=1):
        from concurrent.futures import Future
        f = Future()
        f.set_result({"more": self.more, "why": "stub"})
        self.calls += 1
        return f

    def stats(self):
        return {"calls": self.calls}


def test_progress_pays_a_step_but_not_jitter_and_sums_to_the_life(tmp_path):
    import squirrel as drv
    ag = Squirrel(2, DEV, seed=7, cap=3000, warm=10 ** 9)
    level = np.r_[np.zeros(60), np.full(60, 2.0), np.zeros(60)][:, None] + np.random.default_rng(0).normal(0, 0.3, (180, 2))
    seq = iter(level)
    ag.progress = lambda f: torch.as_tensor(next(seq), dtype=torch.float32)
    run = tmp_path / "run"
    run.mkdir()
    prog = drv.Progress(run, ag, 2)
    for t in range(180):
        row = ag.replay.add(np.zeros((2, *GRID, K), np.int8), np.zeros((2, 1 + NB), np.uint8), np.zeros(2, np.float32), np.full(2, t == 0))
        prog.step(row, np.full(2, t == 0), np.zeros(2, bool), t)
    w = ag.replay.r[:180]
    assert ((w != 0).sum(0) <= 10).all() and (w[:60] == 0).all()
    assert (np.where(w > 0, w, 0).sum(0) > 1.4).all() and (np.where(w < 0, w, 0).sum(0) < -1.4).all()
    assert np.abs(w.sum(0) - prog.life).max() < 1e-5 and np.abs(prog.life).max() < 0.6 and not ag.replay.dead[:180].any()


def test_progress_loop_pays_differences_forfeits_at_death_and_writes_judged_pairs(tmp_path):
    import squirrel as drv
    ag = Squirrel(3, DEV, seed=7, cap=3000, warm=10 ** 9)
    run = tmp_path / "run"
    run.mkdir()
    prog, s2 = drv.Progress(run, ag, 3, note=0.0, alpha=0.0, theta=0.0), StubS2("A")
    th = drv.Thinker(run, ag, 3, 0.2, 2, s2, "text", lo=1, hi=8)
    drv.loop(FakeEnv(3, 0), ag, EventSenses(3), run, 3, lambda t, w: t >= 300, telem=drv.Telem(run), log_every=1e9, progress=prog, thinker=th)
    lives = [json.loads(x) for x in open(run / "lives.jsonl")]
    assert [x["why"] for x in lives if x["body"] == 1] .count("death") == 1 and ag.replay.dead[196, 1] and ag.replay.dead[:300].sum() == 2
    assert abs(ag.replay.r[:300, 0].sum() - prog.life[0]) < 0.05 and np.abs(ag.replay.r[:300]).max() < 50 and ag.replay.r[0].sum() == 0.0
    assert abs(ag.replay.r[126, 0]) < 50 and ag.replay.r[126, 0] != 1.0
    d = next(x for x in lives if x["why"] == "death" and x["body"] == 1)
    assert abs(d["forfeit"] + max(d["paid"], 0.0)) < 1e-4
    chunks = sorted((run / "judged").glob("c*.npz"))
    assert chunks and s2.calls >= 2
    with np.load(chunks[0]) as z:
        assert z["xa"].shape[1:] == (sq.WIN, *GRID, K) and z["fa"][:, 0].all() and (z["y"] == 1.0).all() and len(z["y"]) == len(z["xb"])
    js = [json.loads(x) for x in open(run / "judge.jsonl")]
    assert all(j["kept"] == (min(j["a"][0], j["b"][0]) >= sq.WIN - 1) for j in js) and any(j["kept"] for j in js) and all(j["top"] in ("A", "B") for j in js)
    st = ag.ps_step(sq.Judged(run / "judged"), B=8)
    assert np.isfinite(st["ps_loss"]) and st["g_ps"] > 0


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
    x, a, rr, ff, GG, hh, _, _ = rp.sample(rng, 64, 32)[:8]
    assert np.isnan(GG).any() and np.isfinite(GG).any()


def test_dense_rewards_and_late_deaths_equal_offline_returns():
    rng = np.random.default_rng(1)
    R, n = 1500, 2
    f = np.zeros((R, n), bool)
    f[0], f[900, 0] = True, True
    r = (np.sign(rng.normal(size=(R, n))) * rng.uniform(0.01, 0.1, (R, n)) * (rng.random((R, n)) < 0.3)).astype(np.float32)
    dead = np.zeros((R, n), bool)
    dead[500, 0] = dead[1200, 1] = True
    r[dead] = -0.7
    rp = Replay((R + 10) * n, n)
    for t in range(R):
        rp.add(np.zeros((n, *GRID, K), np.int8), np.zeros((n, 1 + NB), np.uint8), np.zeros(n, np.float32), f[t])
    for t, i in zip(*np.nonzero((r != 0) & ~dead)):
        assert rp.reward(int(t), int(i), float(r[t, i]), death=False, note=0.05)
    for t, i in zip(*np.nonzero(dead)):
        assert rp.reward(int(t), int(i), float(r[t, i]), death=True)
    G = sq.mc_returns(r, f, tail=0, dead=dead)
    assert np.abs(rp.G[:R - 1] - G[:R - 1]).max() < 1e-4
    assert rp.dead[:R].sum() == 2 and (r[:R] < 0).sum() > 100
    assert len(rp.events(0)) == ((np.abs(r) >= 0.05) | dead).sum()


def test_judged_store_shuffles_labels_only_within_each_chunk(tmp_path):
    for k, y in enumerate((np.array([1.0, 0.0, 0.5, 1.0], np.float32), np.array([0.0, 0.0, 1.0], np.float32))):
        m = len(y)
        np.savez(tmp_path / f"c{k:04d}.npz", xa=np.full((m, 2, *GRID, K), k, np.int8), aa=np.zeros((m, 2, 1 + NB), np.uint8), fa=np.ones((m, 2), bool),
                 xb=np.zeros((m, 2, *GRID, K), np.int8), ab=np.zeros((m, 2, 1 + NB), np.uint8), fb=np.ones((m, 2), bool), y=y)
    real, twin = sq.Judged(tmp_path), sq.Judged(tmp_path, shuffle=True, seed=3)
    assert len(real) == len(twin) == 7 and np.concatenate([q["y"] for q in real.parts]).tolist() == [1.0, 0.0, 0.5, 1.0, 0.0, 0.0, 1.0]
    assert all(sorted(t["y"]) == sorted(r["y"]) for t, r in zip(twin.parts, real.parts, strict=True))
    assert (twin.parts[0]["xa"][:, 0, 0, 0, 0] == 0).all() and (twin.parts[1]["xa"][:, 0, 0, 0, 0] == 1).all()
    assert real.refresh() == 0 and len(sq.Judged(tmp_path / "none")) == 0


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
    x, a, r, f, G, h, _, _ = rp.sample(rng, 512, 64, focus=1.0, back=sq.BACK)[:8]
    hit = (r != 0).any(1).mean()
    assert 0.45 < hit < 0.65, hit
    x, a, r, f, G, h, _, _ = rp.sample(rng, 64, 64, focus=1.0, back=sq.BACK, blind=True)[:8]
    assert (r != 0).any(1).mean() < 0.1
    rp2 = Replay(4000 * 2, 2)
    for t in range(3500):
        rp2.add(np.zeros((2, *GRID, K), np.int8), np.zeros((2, 1 + NB), np.uint8), np.zeros(2, np.float32), np.array([t == 0] * 2))
    rp2.reward(2000, 1, -1.0)
    x, a, r, f, G, h, _, _ = rp2.sample(rng, 64, 64, focus=1.0, back=sq.BACK)[:8]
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
               lr=1e-4, plan_q=0.0, plan_prior=0.02, plan_m=8, nav=0.5, progress=0, judged_shuffle=0, ps_every=1, ps_huber=0.0, imag_ps=0.0,
               pawr=None, pawr_k=10, pawr_warm=None, pay="median", death_cost=0.0)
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
    x, a, r, f, G, h, _, _ = rp.sample(rng, 64, 64, focus=1.0)[:8]
    assert (r != 0).any(1).all()
    x, a, r, f, G, h, _, _ = rp.sample(rng, 64, 64, focus=1.0, blind=True)[:8]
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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("k", [10, 30])
def test_sense_credit_waits_for_its_baseline_then_reaches_the_actor(k):
    ag = Squirrel(2, DEV, seed=0, cap=400)
    ag.pawr, ag.pawr_k, ag.pawr_warm = 0.2, k, 2
    B, T = 4, 64
    x = np.random.default_rng(0).integers(-50, 50, (B, T, *GRID, K)).astype(np.int8)
    a = np.zeros((B, T, 1 + NB), np.uint8)
    a[..., 0] = np.random.default_rng(1).integers(0, 25, (B, T))
    a[:, ::5, 5] = 1
    r = np.zeros((B, T), np.float32)
    r[1, 40] = -1.0
    f = np.zeros((B, T), bool)
    f[:, 0] = True
    G = np.zeros((B, T), np.float32)
    h = np.zeros((B, T), bool)
    h[:, 1::4] = True
    for u in range(4):
        ag.train_step((x, a, r, f, G, h))
        assert np.isfinite(ag.stats["critic"]) and np.isfinite(ag.stats["actor"])
        assert ag.stats["pot_n"] == u and (ag.stats["pawr"] == 0.0) == (u < 2), (u, ag.stats["pawr"])
        assert np.isfinite(ag.stats["pawr_cam_minus_none"])
    assert int(ag.pot_n) == 4 and float(ag.pawr_sd) > 0


def test_median_level_pays_steps_both_ways_but_not_flicker_spikes_or_dark_and_death_costs(tmp_path):
    import squirrel as drv
    T = 600
    lv = np.zeros((T, 3), np.float32)
    lv[:, 0] = np.where((np.arange(T) // 5) % 2, 3.0, 0.0)
    lv[200:400, 1] = 2.0
    lv[150, 2] = 5.0
    dark = np.zeros((T, 3), bool)
    dark[300:330, 1] = True
    lv[300:330, 1] = 9.0

    def run_rule(median, cost):
        ag = Squirrel(3, DEV, seed=7, cap=3000, warm=10 ** 9)
        seq = iter(lv)
        ag.progress = lambda f: torch.as_tensor(next(seq), dtype=torch.float32)
        run = tmp_path / f"run{median}"
        run.mkdir()
        prog = drv.Progress(run, ag, 3, median=median, cost=cost)
        for t in range(T):
            row = ag.replay.add(np.zeros((3, *GRID, K), np.int8), np.zeros((3, 1 + NB), np.uint8), np.zeros(3, np.float32), np.full(3, t == 0))
            prog.step(row, np.full(3, t == 0), dark[t], t)
            if t == 500:
                prog.death(row, 2, t)
        return ag.replay.r[:T].copy(), ag.replay.dead[:T].copy(), prog

    w0, _, _ = run_rule(0, 0.0)
    assert (w0[:, 0] > 0).sum() >= 10 and (w0[:, 0] < 0).sum() >= 10
    w, dead, prog = run_rule(100, 1.0)
    assert (w[:, 0] == 0).all()
    pay = w[:, 1]
    assert (pay[:200] == 0).all() and (pay[200:300] >= 0).all() and 1.5 < pay[200:300].sum() < 2.1 and (pay[300:330] == 0).all()
    assert (pay[400:] <= 0).all() and -2.1 < pay[400:].sum() < -1.5 and abs(pay.sum()) < 0.3 and (pay != 0).sum() <= 8
    assert (w[:500, 2] == 0).all() and abs(w[500, 2] + 1.0) < 1e-6 and dead[500, 2] and prog.lid[2] == prog.lid[0] + 1


class StubReview:
    def __init__(self):
        self.calls, self.n = 0, []

    def ask(self, text, frames, schema=None, key=None, scale=1):
        from concurrent.futures import Future
        f = Future()
        f.set_result({"frames": [{"n": k, "place": "x", "progress": 10.0 * k} for k in range(1, 200)]})
        self.calls += 1
        self.n.append(len(frames))
        return f

    def stats(self):
        return {"calls": self.calls}


def test_whole_life_reviews_judge_only_ended_lives_and_label_pairs_inside_one_life(tmp_path):
    import types

    import squirrel as drv
    n, T = 3, 2000
    ag = Squirrel(n, DEV, seed=7, cap=12000, warm=10 ** 9)
    prog = types.SimpleNamespace(lid=np.zeros(n, int), sm=np.zeros(n, np.float32))
    run = tmp_path / "run"
    run.mkdir()
    s2 = StubReview()
    th = drv.Thinker(run, ag, n, 0.0, 2, s2, "", lo=1, hi=200, prog=prog, review=4, brief="brief", star="star", frames=12, margin=5.0, per=8)
    ends = {0: (700, 1400), 1: (1000,), 2: ()}
    for t in range(T):
        for i, e in ends.items():
            prog.lid[i] = sum(t >= x for x in e)
        x = np.zeros((n, *GRID, K), np.int8)
        x[:, 0, 0, 0], x[:, 0, 0, 1] = t % 100, t // 100
        ag.replay.add(x, np.zeros((n, 1 + NB), np.uint8), np.zeros(n, np.float32), np.full(n, t == 0))
        th.tick(t, np.full((n, 24, 32, 3), t % 255, np.uint8), np.zeros(n, np.float32), np.zeros(n, bool))
        th.step(t, 0)
    if th.pending:
        th.collect()
    js = [json.loads(x) for x in open(run / "judge.jsonl")]
    assert js and all(j["kind"] == "review" for j in js) and {j["body"] for j in js} <= {0, 1}
    for j in js:
        lo, hi = {(0, 0): (0, 690), (0, 1): (700, 1390), (1, 0): (0, 990)}[(j["body"], j["life"])]
        assert lo <= j["born"] and j["end"] <= hi and j["frames"] == 12 and j["pairs"] > 0
    chunks = sorted((run / "judged").glob("c*.npz"))
    assert len(chunks) == len(js)
    for c in chunks:
        with np.load(c) as z:
            assert len(z["xs"]) <= th.anchors and z["fs"][:, 0].all()
            tick = z["xs"][:, -1, 0, 0, 1].astype(int) * 100 + z["xs"][:, -1, 0, 0, 0]
            ta, tb = tick[z["ia"]], tick[z["ib"]]
            assert ((z["y"] == 1.0) == (ta > tb)).all() and (z["y"] != 0.5).all() and (np.abs(ta - tb) >= 50).all()
    jd = sq.Judged(run / "judged")
    xa, aa, fa, xb, ab, fb, y, t = jd.sample(np.random.default_rng(0), 32)[:8]
    assert np.isnan(t).all()
    ta = xa[:, -1, 0, 0, 1].astype(int) * 100 + xa[:, -1, 0, 0, 0]
    tb = xb[:, -1, 0, 0, 1].astype(int) * 100 + xb[:, -1, 0, 0, 0]
    assert ((y == 1.0) == (ta > tb)).all() and xa.shape[1:] == (sq.WIN, *GRID, K)
    assert all(k == 1 for k in s2.n)


def test_judged_pool_mixes_pair_and_review_chunks_shuffles_inside_each_and_caps_reviews(tmp_path):
    m = 4
    np.savez(tmp_path / "c0000.npz", xa=np.full((m, 2, *GRID, K), 1, np.int8), aa=np.zeros((m, 2, 1 + NB), np.uint8), fa=np.ones((m, 2), bool),
             xb=np.full((m, 2, *GRID, K), 2, np.int8), ab=np.zeros((m, 2, 1 + NB), np.uint8), fb=np.ones((m, 2), bool), y=np.array([1, 0, 0.5, 1], np.float32))
    for c in (1, 2, 3):
        xs = np.stack([np.full((2, *GRID, K), 10 * c + j, np.int8) for j in range(3)])
        np.savez(tmp_path / f"c{c:04d}.npz", xs=xs, **{"as": np.zeros((3, 2, 1 + NB), np.uint8)}, fs=np.ones((3, 2), bool), ia=np.array([0, 1, 2, 0]), ib=np.array([1, 2, 0, 2]),
                 y=np.array([0.0, 0.0, 1.0, 0.5], np.float32))
    jd = sq.Judged(tmp_path, cap=2)
    assert jd.parts[1] is None and jd.parts[2] is not None and len(jd) + len(jd.val) == 12
    xa, aa, fa, xb, ab, fb, y, t = jd.sample(np.random.default_rng(1), 64)[:8]
    va, vb = xa[:, 0, 0, 0, 0].astype(int), xb[:, 0, 0, 0, 0].astype(int)
    old = va == 1
    assert (vb[old] == 2).all() and not ((va >= 10) & (va < 20)).any()
    rev = ~old
    assert ((va[rev] // 10) == (vb[rev] // 10)).all() and (va[rev] != vb[rev]).all()
    sh = sq.Judged(tmp_path, shuffle=True, seed=3)
    for i, q in enumerate(sh.parts):
        with np.load(tmp_path / f"c{i:04d}.npz") as z:
            assert sorted(q["y"].tolist()) == sorted(z["y"].tolist())


def test_repay_rewrites_old_flicker_and_steps_as_median_level_changes_with_death_costs_and_exact_returns():
    import squirrel as drv
    R, n = 400, 3
    f = np.zeros((R, n), bool)
    f[0], f[250, 2] = True, True
    r = np.zeros((R, n), np.float32)
    r[10:300:10, 0] = 0.5
    r[13:303:10, 0] = -0.5
    r[50:54, 1] = 0.5
    r[120, 1] = -2.0
    dead = np.zeros((R, n), bool)
    dead[150, 1] = True
    r[150, 1] = -2.0
    r[60:64, 2] = 0.5
    r[300:306, 2] = 0.5
    rp = Replay((R + 10) * n, n)
    for t in range(R):
        rp.add(np.zeros((n, *GRID, K), np.int8), np.zeros((n, 1 + NB), np.uint8), np.zeros(n, np.float32), f[t])
    for t, i in zip(*np.nonzero((r != 0) & ~dead), strict=True):
        rp.reward(int(t), int(i), float(r[t, i]), death=False)
    for t, i in zip(*np.nonzero(dead), strict=True):
        rp.reward(int(t), int(i), float(r[t, i]), death=True)
    rep = drv.repay(rp, 20, 0.5, 1.0, note=0.1)
    w = rp.r[:R]
    assert (w[:, 0] == 0).all()
    up, down = w[54:100, 1].sum(), w[120:150, 1].sum()
    assert 1.5 <= up <= 2.0 and (w[54:100, 1] >= 0).all() and abs(up + down) < 1e-5 and abs(w[150, 1] + 1.0) < 1e-5 and (w[151:, 1] == 0).all()
    assert 1.5 <= w[:250, 2].sum() <= 2.0 and 2.5 <= w[250:, 2].sum() <= 3.0 and (w[:, 2] >= 0).all()
    assert rep["deaths"] == 1 and rp.dead[150, 1] and rp.dead[:R].sum() == 1
    G = sq.mc_returns(w, f, tail=0, dead=rp.dead[:R])
    assert np.abs(rp.G[:R - 1] - G[:R - 1]).max() < 1e-4


def test_reviews_store_anchor_ticks_and_ratings_and_soft_pairs_follow_them(tmp_path):
    import types

    import squirrel as drv
    n, T = 2, 1600
    ag = Squirrel(n, DEV, seed=7, cap=12000, warm=10 ** 9)
    prog = types.SimpleNamespace(lid=np.zeros(n, int), sm=np.zeros(n, np.float32))
    run = tmp_path / "run"
    run.mkdir()
    th = drv.Thinker(run, ag, n, 0.0, 2, StubReview(), "", lo=1, hi=200, prog=prog, review=2, brief="b", star="s", frames=12, margin=5.0, per=20)
    for t in range(T):
        prog.lid[:] = int(t >= 800)
        x = np.zeros((n, *GRID, K), np.int8)
        x[:, 0, 0, 0], x[:, 0, 0, 1] = t % 100, t // 100
        ag.replay.add(x, np.zeros((n, 1 + NB), np.uint8), np.zeros(n, np.float32), np.full(n, t == 0))
        th.tick(t, np.full((n, 24, 32, 3), t % 255, np.uint8), np.zeros(n, np.float32), np.zeros(n, bool))
        th.step(t, 0)
    if th.pending:
        th.collect()
    chunks = sorted((run / "judged").glob("c*.npz"))
    assert chunks
    for c in chunks:
        with np.load(c) as z:
            tick = z["xs"][:, -1, 0, 0, 1].astype(int) * 100 + z["xs"][:, -1, 0, 0, 0]
            assert (z["ts"] == tick).all() and (np.diff(z["ts"]) > 0).all() and (np.diff(z["rs"]) > 0).all()
            d = z["rs"][z["ia"]] - z["rs"][z["ib"]]
            assert ((z["y"] == 1.0) == (d > 5.0)).all()
    jd = sq.Judged(run / "judged", tau=5.0)
    xa, aa, fa, xb, ab, fb, y, t = jd.sample(np.random.default_rng(0), 256)[:8]
    assert np.allclose(y, 1 / (1 + np.exp(-t)), atol=1e-5)
    ta = xa[:, -1, 0, 0, 1].astype(int) * 100 + xa[:, -1, 0, 0, 0]
    tb = xb[:, -1, 0, 0, 1].astype(int) * 100 + xb[:, -1, 0, 0, 0]
    assert (np.abs(ta - tb) >= 50).all() and ((y > 0.5) == (ta > tb)).all()
    rs = {}
    for c in chunks:
        with np.load(c) as z:
            rs |= {int(t): float(r) for t, r in zip(z["ts"], z["rs"], strict=True)}
    want = 1 / (1 + np.exp(-np.array([rs[a] - rs[b] for a, b in zip(ta, tb, strict=True)]) / 5.0))
    assert np.allclose(y, want, atol=1e-5) and len(np.unique(y.round(4))) > 3
    assert jd.has_val()
    vy = jd.sample(np.random.default_rng(0), 64, val=True)[6]
    assert set(np.unique(vy).tolist()) <= {0.0, 0.5, 1.0}


def _review_chunk(path, c, top, m=6, side=False):
    xs = np.stack([np.full((2, *GRID, K), (10 * c + j) % 120, np.int8) for j in range(m)])
    rs = np.linspace(0, top, m).astype(np.float32)
    ts = np.arange(m) * 100
    base = {"xs": xs, "as": np.zeros((m, 2, 1 + NB), np.uint8), "fs": np.ones((m, 2), bool), "ia": np.arange(m - 1), "ib": np.arange(1, m), "y": np.zeros(m - 1, np.float32)}
    if side:
        np.savez(path / f"c{c:04d}.npz", **base)
        np.savez(path / f"r{c:04d}.npz", ts=ts, rs=rs)
    else:
        np.savez(path / f"c{c:04d}.npz", **base, ts=ts, rs=rs)


def test_frontier_reserve_holds_the_reviews_that_rise_most_beyond_the_cap(tmp_path):
    tops = [10, 50, 20, 60, 30, 40]
    for c, top in enumerate(tops):
        _review_chunk(tmp_path, c, top, side=c % 2 == 1)
    jd = sq.Judged(tmp_path, cap=2, tau=5.0, front=2, share=0.5)
    assert all(q is not None for q in jd.parts) and jd.reserve == []
    jd.frontier()
    assert sorted(jd.reserve) == [1, 3] and jd.score[3] == 60.0 and jd.score[0] == 10.0
    assert [q is not None for q in jd.parts] == [False, True, False, True, True, True]
    xa = jd.sample(np.random.default_rng(2), 400)[0]
    chunk = xa[:, -1, 0, 0, 0].astype(int) // 10
    res = np.isin(chunk, [1, 3])
    assert 0.6 < res.mean() < 0.9 and set(np.unique(chunk).tolist()) <= {1, 3, 4, 5}
    sh = sq.Judged(tmp_path, cap=2, tau=5.0, front=2, share=0.5, shuffle=True, seed=1)
    for i in range(6):
        assert sorted(sh.parts[i]["rs"].tolist()) == sorted(jd.parts[i]["rs"].tolist()) if jd.parts[i] is not None else True
    assert any(not np.array_equal(sh.parts[i]["rs"], jd.parts[i]["rs"]) for i in (1, 3, 4, 5))


def test_frontier_reserve_ignores_a_review_s_own_offset(tmp_path):
    _review_chunk(tmp_path, 0, 40)
    _review_chunk(tmp_path, 1, 15)
    with np.load(tmp_path / "c0001.npz") as z:
        part = {k: z[k] for k in z.files}
    part["rs"] = part["rs"] + 30.0
    np.savez(tmp_path / "c0001.npz", **part)
    _review_chunk(tmp_path, 2, 5)
    jd = sq.Judged(tmp_path, cap=1, tau=5.0, front=1)
    jd.frontier()
    assert jd.reserve == [0] and jd.score[1] == 15.0 and jd.parts[1] is None and jd.parts[2] is not None


def test_reviews_add_anchors_at_the_top_rated_frames(tmp_path):
    import types

    import squirrel as drv
    n, T = 2, 1600
    ag = Squirrel(n, DEV, seed=7, cap=12000, warm=10 ** 9)
    prog = types.SimpleNamespace(lid=np.zeros(n, int), sm=np.zeros(n, np.float32))
    run = tmp_path / "run"
    run.mkdir()
    th = drv.Thinker(run, ag, n, 0.0, 2, StubReview(), "", lo=1, hi=200, prog=prog, review=2, brief="b", star="s", frames=40, margin=5.0, per=20, anchors=8, top=4)
    for t in range(T):
        prog.lid[:] = int(t >= 800)
        x = np.zeros((n, *GRID, K), np.int8)
        x[:, 0, 0, 0], x[:, 0, 0, 1] = t % 100, t // 100
        ag.replay.add(x, np.zeros((n, 1 + NB), np.uint8), np.zeros(n, np.float32), np.full(n, t == 0))
        th.tick(t, np.full((n, 24, 32, 3), t % 255, np.uint8), np.zeros(n, np.float32), np.zeros(n, bool))
        th.step(t, 0)
    if th.pending:
        th.collect()
    js = [json.loads(x) for x in open(run / "judge.jsonl")]
    sizes = {j["body"]: len(np.load(run / "judged" / f"c{c:04d}.npz")["xs"]) for c, j in enumerate(js, 1) if j["life"] == 0}
    assert sizes[0] == sizes[1] and sizes[0] >= 11


def test_huber_sense_regresses_rating_differences_and_keeps_bradley_terry_for_unrated_pairs(tmp_path):
    for c, top in enumerate([10, 50, 30]):
        _review_chunk(tmp_path, c, top)
    m = 4
    np.savez(tmp_path / "c0003.npz", xa=np.full((m, 2, *GRID, K), 1, np.int8), aa=np.zeros((m, 2, 1 + NB), np.uint8), fa=np.ones((m, 2), bool),
             xb=np.full((m, 2, *GRID, K), 2, np.int8), ab=np.zeros((m, 2, 1 + NB), np.uint8), fb=np.ones((m, 2), bool), y=np.array([1, 0, 0.5, 1], np.float32))
    jd = sq.Judged(tmp_path, tau=5.0)
    b = jd.sample(np.random.default_rng(0), 128)
    rated = np.isfinite(b[7])
    assert rated.any() and (~rated).any() and np.allclose(b[6][rated], 1 / (1 + np.exp(-b[7][rated])), atol=1e-5)
    ag = Squirrel(2, DEV, seed=3, cap=1000, warm=10 ** 9)
    ag.ps_delta = 2.0
    before = [p.detach().clone() for p in ag.ps.parameters()]
    st = ag.ps_step(jd, B=32)
    assert np.isfinite(st["ps_loss"]) and any(not torch.equal(a, p) for a, p in zip(before, ag.ps.parameters(), strict=True))


def test_imagination_reward_adds_the_sense_change_along_each_imagined_path(tmp_path):
    ag = Squirrel(2, DEV, seed=5, cap=1000, warm=10 ** 9)
    with torch.no_grad():
        ag.ps[-1].weight.normal_(0, 1.0)
    f0 = torch.randn(16, ag.feat, device=ag.dev)
    g, m = torch.zeros_like(f0), torch.zeros(16, device=ag.dev)
    stats = {}
    for w in (0.0, 1.0):
        ag.imag_ps = w
        torch.manual_seed(0)
        stats[w] = ag.ac_step(f0, g, m)
    assert abs(stats[1.0]["r_ext_max"] - stats[0.0]["r_ext_max"]) > 1e-3 or abs(stats[1.0]["r_ext_min"] - stats[0.0]["r_ext_min"]) > 1e-3
    ag.imag_ps = 2.5
    path = tmp_path / "imag_ps_ckpt.pt"
    ag.save(path)
    assert sq.load(str(path), 2, DEV, learn=False).imag_ps == 2.5


def test_pain_pays_a_loss_held_most_of_a_second_once_at_its_start_and_never_a_heal_a_flicker_or_dark():
    def run(seq, n_first=(0,), dark=()):
        pain, out = sq.Pain(1, hold=10, need=7), []
        for t, v in enumerate(seq):
            lost, up, back = pain.step(np.array([v]), np.array([t in n_first]), np.array([t in dark]))
            out.append((int(lost[0]), int(back[0])))
        return out
    seq = [8] * 12 + [7, 6] + [5] * 12 + [6] * 12 + [5] * 4 + [6] * 12
    out = run(seq)
    paid = [(t, v, b) for t, (v, b) in enumerate(out) if v]
    assert paid == [(14 + 9, 3, 9)] and 14 + 9 - 9 == 14
    seq = [4] * 12 + [3] * 6 + [4] * 12 + [-1, 3, -1, 3, 3, 3, -1, 3, 3, 3] + [3] * 5
    paid = [(t, v, b) for t, (v, b) in enumerate(run(seq)) if v]
    assert len(paid) == 1 and paid[0][1] == 1 and paid[0][0] - paid[0][2] == 31
    seq = [8] * 12 + [2] * 12
    assert sum(v for v, _ in run(seq, dark=set(range(12, 24)))) == 0 and sum(v for v, _ in run([-1] * 30)) == 0
    pain = sq.Pain(1)
    for t in range(12):
        pain.step(np.array([7]), np.array([t == 0]), np.zeros(1, bool))
    pain.step(np.array([7]), np.array([True]), np.zeros(1, bool))
    assert pain.ref[0] == -1
    pain, got = sq.Pain(1), []
    for t, v in enumerate([8, 8, 8, 6, 7, 6, 6, 6, 6]):
        lost, _, back = pain.step(np.array([v]), np.array([t == 0]), np.zeros(1, bool))
        got.append((int(lost[0]), int(back[0])))
    assert [g for g in got if g[0]] == [(2, 2)] and got.index((2, 2)) == 7


def test_sense_credit_ends_at_deaths_not_at_pain():
    ag = Squirrel(2, DEV, seed=0, cap=400)
    ag.pawr, ag.pawr_k = 0.05, 10
    B, T = 1, 40
    feat = torch.zeros(B, T, ag.feat, device=ag.dev)
    f = torch.zeros(B, T, dtype=torch.bool, device=ag.dev)
    fresh = torch.ones(B, T - 1, dtype=torch.bool, device=ag.dev)
    r = torch.zeros(B, T, device=ag.dev)
    r[0, 20] = -0.25
    none = torch.zeros(B, T, dtype=torch.bool, device=ag.dev)
    y0 = ag.pawr_targets(feat, torch.zeros_like(r), f, fresh, none)[0]
    y, _, mask, _, _, _ = ag.pawr_targets(feat, r, f, fresh, none)
    d = (y - y0)[0]
    assert mask[0, 19] and mask[0, 20] and abs(float(d[15]) + 0.25 * ag.gamma ** 4) < 1e-5 and abs(float(d[25])) < 1e-6 and abs(float(d[19]) + 0.25) < 1e-5
    dead = none.clone()
    dead[0, 20] = True
    y2, _, mask2, _, _, _ = ag.pawr_targets(feat, r, f, fresh, dead)
    assert not mask2[0, 19] and mask2[0, 15]
    harm = ag.pawr_targets(feat, r, f, fresh, none)[5][0]
    assert abs(float(harm[15]) + 0.25 * ag.gamma ** 4) < 1e-5 and abs(float(harm[25])) < 1e-6 and abs(float(harm[19]) + 0.25) < 1e-5
    assert float(ag.pawr_targets(feat, r, f, fresh, dead)[5].abs().max()) < 1e-6
    ag.pain_k = 3
    d3 = (ag.pawr_targets(feat, r, f, fresh, none)[0] - y0)[0]
    assert abs(float(d3[15])) < 1e-6 and abs(float(d3[18]) + 0.25 * ag.gamma) < 1e-5 and abs(float(d3[19]) + 0.25) < 1e-5
    ag.pain_c = 4.0
    d4 = (ag.pawr_targets(feat, r, f, fresh, none)[0] - y0)[0]
    assert abs(float(d4[15])) < 1e-6 and abs(float(d4[19]) + 1.0) < 1e-5 and abs(float(d4[18]) + 1.0 * ag.gamma) < 1e-5
    assert abs(float(ag.pawr_targets(feat, r, f, fresh, none)[5][0, 19]) + 0.25) < 1e-5
    ag.pain_c = 1.0
    ag.pain_k = 0
    assert float((ag.pawr_targets(feat, r, f, fresh, none)[0] - y0).abs().max()) < 1e-6


def test_reviews_relabel_and_repay_keep_pain_and_deaths():
    import squirrel as drv
    R, n = 300, 2
    rp = Replay((R + 10) * n, n)
    f = np.zeros((R, n), bool)
    f[0] = True
    for t in range(R):
        rp.add(np.zeros((n, *GRID, K), np.int8), np.zeros((n, 1 + NB), np.uint8), np.zeros(n, np.float32), f[t])
    rp.reward(50, 0, 0.6, death=False)
    rp.reward(80, 0, -0.25, death=False, pain=True)
    rp.reward(120, 0, 0.7, death=False)
    rp.reward(120, 0, -0.125, death=False, pain=True)
    rp.reward(200, 0, -1.0, death=True)
    assert not rp.dead[80, 0] and rp.dead[200, 0] and abs(rp.pain[120, 0] + 0.125) < 1e-6
    res = drv.relabel(rp, 0, 1, 199, list(range(15, 200, 10)), np.linspace(0, 20, 19))
    prog = rp.r[:200, 0] - rp.pain[:200, 0]
    assert res is not None and abs(rp.r[80, 0] + 0.25) < 1e-6 and abs(rp.pain[120, 0] + 0.125) < 1e-6 and abs(rp.r[120, 0] + 0.125) < 1e-6 and abs(rp.r[50, 0]) < 1e-6
    assert prog.min() > -1e-6 and prog.max() > 0 and abs(prog.sum() - res["new"]) < 1e-3 and abs(rp.r[200, 0] + 1.0) < 1e-6 and rp.dead[200, 0]
    rp.reward(100, 1, -0.375, death=False, pain=True)
    rp.reward(60, 1, 0.5, death=False)
    drv.repay_records(rp, 0.5, 1.0, note=0.1)
    assert abs(rp.r[100, 1] + 0.375) < 1e-6 and abs(rp.pain[100, 1] + 0.375) < 1e-6 and abs(rp.r[80, 0] + 0.25) < 1e-6 and abs(rp.r[200, 0] + 1.0) < 1e-6
    G = sq.mc_returns(rp.r[:R], f, tail=0, dead=rp.dead[:R])
    assert np.abs(rp.G[:R - 1] - G[:R - 1]).max() < 1e-4


def test_health_sense_reads_tokens_and_old_checkpoints_load_without_it(tmp_path):
    ag = Squirrel(2, DEV, seed=0, cap=400)
    assert not bool(ag.health_ok)
    lv = ag.health.read(torch.zeros(5, *GRID, K, dtype=torch.int8, device=ag.dev))
    assert lv.shape == (5,) and int(lv.max()) <= ag.health.units and int(lv.min()) >= -1
    ag.health.gate.fill_(1.01)
    assert (ag.health.read(torch.zeros(5, *GRID, K, dtype=torch.int8, device=ag.dev)) == -1).all()
    ag.health.gate.fill_(0.0)
    ag.observe(np.zeros((2, *GRID, K), np.int8), np.zeros(2), np.array([True, True]))
    assert ag.sensed is None
    ag.health_ok.fill_(True)
    ag.observe(np.zeros((2, *GRID, K), np.int8), np.zeros(2), np.array([False, False]))
    assert ag.sensed is not None and ag.sensed.shape == (2,)
    ag.save(tmp_path / "a.pt")
    s = torch.load(tmp_path / "a.pt", map_location="cpu", weights_only=False)
    s["model"] = {k: v for k, v in s["model"].items() if not k.startswith(("health.", "health_ok"))} | {"hurt.0.weight": torch.zeros(3)}
    torch.save(s, tmp_path / "old.pt")
    bg = sq.load(str(tmp_path / "old.pt"), 2, DEV, learn=True, cap=400)
    assert not bool(bg.health_ok) and bg.updates == ag.updates


def test_live_loop_writes_pain_from_the_health_sense_without_marking_a_death(tmp_path):
    import squirrel as drv
    ag = Squirrel(3, DEV, seed=7, cap=3000, warm=10 ** 9)
    ag.health_ok.fill_(True)
    ticks = {"t": 0}

    def read(x):
        ticks["t"] += 1
        lv = torch.full((3,), 8, dtype=torch.long)
        if ticks["t"] > 40:
            lv[0] = 6
        return lv
    ag.health.read = read
    run = tmp_path / "run"
    run.mkdir()
    pain = drv.Hurt(ag, 3, 0.125, run)
    drv.loop(FakeEnv(3, 0), ag, FakeSenses(3), run, 3, lambda t, w: t >= 80, telem=drv.Telem(run), log_every=1e9, pain=pain)
    rows = [json.loads(x) for x in open(run / "pain.jsonl")]
    assert len(rows) == 1 and rows[0]["body"] == 0 and rows[0]["units"] == 2
    r = rows[0]["row"]
    assert abs(ag.replay.r[r, 0] + 0.25) < 1e-6 and abs(ag.replay.pain[r, 0] + 0.25) < 1e-6 and not ag.replay.dead[r, 0]
    assert abs(ag.replay.pain[:80].sum() + 0.25) < 1e-6 and ag.replay.dead[:80, 0].sum() == 0


def _filled(n=2, R=600):
    rp = Replay(R * n * 2, n)
    for t in range(R):
        rp.add(np.zeros((n, *GRID, K), np.int8), np.zeros((n, 1 + NB), np.uint8), np.zeros(n, np.float32), np.array([t == 0] * n))
    return rp


def test_relabel_rewrites_progress_pay_but_keeps_coin_star_and_pain_pay():
    import squirrel as drv
    for pain_returns in (True, False):
        rp = _filled()
        rp.pain_returns = pain_returns
        rp.reward(100, 0, 0.5, death=False)
        rp.reward(120, 0, 0.1, death=False, counter=True)
        rp.reward(130, 0, 20.0, death=False, counter=True)
        rp.reward(140, 0, -0.125, death=False, pain=True)
        res = drv.relabel(rp, 0, 50, 400, list(range(65, 400, 10)), list(np.linspace(0, 60, len(range(65, 400, 10)))))
        assert res is not None and abs(res["old"] - 0.5) < 1e-6
        assert abs(rp.cnt[120, 0] - 0.1) < 1e-6 and abs(rp.cnt[130, 0] - 20.0) < 1e-6
        assert abs(rp.r[120, 0] - 0.1) < 1e-6 and abs(rp.r[130, 0] - 20.0) < 1e-6
        assert abs(rp.pain[140, 0] + 0.125) < 1e-6
        assert abs(rp.r[140, 0] - (-0.125 if pain_returns else 0.0)) < 1e-6
        assert abs(rp.r[100, 0]) < 1e-6 and rp.r[50:401, 0].sum() > 20.1


def test_pain_kept_out_of_returns_leaves_rewards_and_returns_alone():
    rp = _filled()
    rp.pain_returns = False
    G0, r0 = rp.G.copy(), rp.r.copy()
    assert rp.reward(300, 1, -0.25, death=False, pain=True)
    assert (rp.r == r0).all() and (rp.G == G0).all() and rp.pain[300, 1] == -0.25 and not rp.dead[300, 1]
    rp.pain_returns = True
    assert rp.reward(310, 1, -0.25, death=False, pain=True)
    assert rp.r[310, 1] == -0.25 and rp.G[309, 1] < 0


def test_repay_keeps_counter_rewards():
    import squirrel as drv
    rp = _filled()
    rp.reward(200, 0, 1.0, death=False)
    rp.reward(220, 0, 0.3, death=False, counter=True)
    drv.repay_records(rp, 0.5, 1.0)
    assert abs(rp.cnt[220, 0] - 0.3) < 1e-6 and abs(rp.r[220, 0] - 0.3) < 1e-6 and rp.r[200, 0] > 0.9


def test_counter_ledger_pays_each_new_coin_once_and_ignores_flicker_and_jumps():
    from couch.agent.hud import Ledger
    L = Ledger(1)
    seq = [0, 0, 0, 1, 1, 1, 7, 1, 1, 1, 2, 2, 2, 40, 40, 40, 3, 3, 3]
    ev = [e for t, c in enumerate(seq) for e in L.step(t, [c], [0], [True], [False])]
    assert [(k, n) for _, _, k, n in ev] == [("coin", 1), ("coin", 1), ("coin", 1)]
    assert [tick for _, tick, _, _ in ev] == [2, 9, 15]
    S = Ledger(1, star_sure=3)
    stars = [0] * 6 + [1] * 8 + [3] * 8 + [2] * 8
    ev = [e for t, s in enumerate(stars) for e in S.step(t, [-1], [s], [False], [False])]
    assert [(tick, k, n) for _, tick, k, n in ev] == [(5, "star", 1), (21, "star", 1)] and S.held(0) == 2
    B = Ledger(1, star_sure=3)
    held = [B.held(0) for t, s in enumerate([0] * 6 + [1] * 5 + [0] * 10) if not B.step(t, [-1], [s], [False], [False])]
    assert len(held) == 21 and max(held) == 0 and B.star_ref[0] == 0


def test_pain_column_reaches_the_decision_credit_only_when_kept_out(tmp_path):
    ag = Squirrel(2, DEV, seed=0, cap=2000)
    ag.pawr, ag.pawr_k, ag.pain_k, ag.pain_c = 0.05, 10, 10, 10.0
    B, T = 2, 40
    feat = torch.zeros(B, T, ag.feat, device=ag.dev)
    r, f, fresh, dead = torch.zeros(B, T, device=ag.dev), torch.zeros(B, T, dtype=torch.bool, device=ag.dev), torch.ones(B, T, dtype=torch.bool, device=ag.dev), torch.zeros(B, T, dtype=torch.bool, device=ag.dev)
    pain = torch.zeros(B, T, device=ag.dev)
    pain[0, 25] = -0.125
    y, _, _, _, _, harm = ag.pawr_targets(feat, r, f, fresh, dead, pain)
    assert y[0, 18] < y[1, 18] and y[0, 10] == y[1, 10]
    assert harm[0, 20] < 0 and harm[1].abs().sum() == 0


def test_learned_keep_starts_at_the_old_hold_rate_and_old_checkpoints_keep_their_optimizers(tmp_path):
    old = Squirrel(4, DEV, seed=1, cap=400)
    st = old.state()
    st["model"] = {k: v for k, v in old.state_dict().items() if not k.startswith("keep.")}
    torch.save(st, tmp_path / "old.pt")
    ag = sq.load(str(tmp_path / "old.pt"), 4, DEV, learn=True, cap=400)
    assert len(ag.opt["actor"].state_dict()["param_groups"][0]["params"]) > 0
    ag.learn_keep = True
    held = []
    for t in range(400):
        ag.observe(np.zeros((4, *GRID, K), np.int8), np.zeros(4, np.float32), np.array([t == 0] * 4))
        ag.act()
        held.append(ag.held.copy())
    assert 0.68 < np.mean(held) < 0.82


def test_old_checkpoints_start_the_slow_actor_as_their_own_actor_and_signed_steps_run(tmp_path):
    old = Squirrel(2, DEV, seed=3, cap=4000)
    st = old.state()
    st["model"] = {k: v for k, v in old.state_dict().items() if not k.startswith("actor_slow.")}
    torch.save(st, tmp_path / "old.pt")
    ag = sq.load(str(tmp_path / "old.pt"), 2, DEV, learn=True, cap=4000, batch=4, seq=64)
    for k, v in ag.actor.state_dict().items():
        assert torch.equal(v, ag.actor_slow.state_dict()[k])
    assert float(sq.policy_kl(ag.actor_slow.net[-1].bias[None], ag.actor.net[-1].bias[None]).abs().max()) < 1e-6
    ag.signed, ag.kl_actor, ag.sil = 0.05, 0.05, 0.05
    rng = np.random.default_rng(0)
    for t in range(3000):
        ag.replay.add(rng.integers(-20, 20, (2, *GRID, K)).astype(np.int8), np.zeros((2, 1 + NB), np.uint8), np.zeros(2, np.float32), np.array([t == 0] * 2))
    for t in range(0, 1400, 97):
        ag.replay.reward(t, t % 2, 0.5, death=False)
    stats = ag.train_step()
    assert np.isfinite(stats["signed"]) and np.isfinite(stats["kl_actor"]) and stats["signed"] != 0.0


def test_keep_choices_get_credit_only_when_learned(tmp_path):
    ag = Squirrel(2, DEV, seed=0, cap=4000)
    B, T = 2, 20
    fe = torch.randn(B, T, ag.feat, device=ag.dev)
    fresh = torch.zeros(B, T, dtype=torch.bool, device=ag.dev)
    fresh[:, ::4] = True
    out = ag.keep_logp(fe, fresh, torch.zeros(B, T, device=ag.dev))
    grads = torch.autograd.grad(out.sum(), list(ag.keep.parameters()))
    assert sum(float(g.abs().sum()) for g in grads) > 0
    want = float(torch.nn.functional.logsigmoid(torch.tensor(sq.KEEP0)))
    assert torch.allclose(out[~fresh], torch.full_like(out[~fresh], want), atol=1e-5)


def test_zoom_rerates_the_biggest_rise_at_three_frames_a_second_inside_the_life(tmp_path):
    import types

    import squirrel as drv
    n, T = 2, 1500
    ag = Squirrel(n, DEV, seed=7, cap=12000, warm=10 ** 9)
    prog = types.SimpleNamespace(lid=np.zeros(n, int), sm=np.zeros(n, np.float32), began={}, spans={})
    run = tmp_path / "run"
    (run / "rubrics").mkdir(parents=True)
    json.dump({"stars": [{"star": "S", "milestones": [{"name": "a", "looks": "b"}]}]}, open(run / "rubrics" / "stars0.json", "w"))
    s2 = StubReview()
    th = drv.Thinker(run, ag, n, 0.0, 2, s2, "", lo=1, hi=200, prog=prog, review=2, brief="brief", frames=12, margin=5.0, per=8, game=True, zoom=1)
    for t in range(T):
        prog.lid[0] = int(t >= 900)
        x = np.zeros((n, *GRID, K), np.int8)
        x[:, 0, 0, 0], x[:, 0, 0, 1] = t % 100, t // 100
        ag.replay.add(x, np.zeros((n, 1 + NB), np.uint8), np.zeros(n, np.float32), np.full(n, t == 0))
        th.tick(t, np.full((n, 24, 32, 3), t % 255, np.uint8), np.zeros(n, np.float32), np.zeros(n, bool))
        th.step(t, 0)
    for _ in range(3):
        if th.pending:
            th.collect()
    js = [json.loads(x) for x in open(run / "judge.jsonl")]
    zs = [j for j in js if j["kind"] == "zoom"]
    assert any(j["kind"] == "review" for j in js) and zs and th.stats["zoomed"] >= 1
    for z_ in zs:
        assert z_["body"] == 0 and 0 <= z_["born"] and z_["end"] <= 890 and z_["frames"] >= 8 and z_["pairs"] > 0
    chunks = sorted((run / "judged").glob("c*.npz"))
    zc = [c for c in chunks if len(np.load(c)["ts"]) == zs[0]["frames"]]
    assert zc
    with np.load(zc[0]) as z:
        assert (np.diff(z["ts"]) % 3 == 0).all() and z["ts"].min() >= zs[0]["born"] and z["ts"].max() <= zs[0]["end"]


def _full(n=2, cap=4000, seed=3):
    ag = Squirrel(n, DEV, seed=seed, cap=cap, batch=4, seq=64, warm=10 ** 9)
    ag.use_sc, ag.wm_senses, ag.ps_wm, ag.pain_im, ag.cont_im, ag.burn_in, ag.live_focus = True, True, 1.0, 1.0, True, 16, 0.25
    ag.beta, ag.goal_p = 0.0, 0.0
    return ag


def _play(ag, ticks, n=2, life_at=()):
    rng = np.random.default_rng(1)
    hs = []
    for t in range(ticks):
        first = np.array([t == 0 or t in life_at] * n)
        sc = np.full((n, sq.NSC), (t % 7) / 7.0, np.float32)
        ag.observe(rng.integers(-40, 40, (n, *GRID, K), dtype=np.int8), np.zeros(n, np.float32), first, sc=sc)
        hs.append(ag.h.float().cpu().numpy().copy())
        ag.act()
    return np.stack(hs)


def test_the_player_writes_its_memory_and_senses_into_each_replay_row():
    ag = _full()
    hs = _play(ag, 50)
    rp = ag.replay
    assert rp.hk[:50].all() and not rp.hk[50:].any()
    assert np.abs(rp.hs[:50].astype(np.float32) - hs).max() < 2e-3
    zi = ag.z.reshape(ag.n, 32, 32).argmax(-1).cpu().numpy()
    assert (rp.zs[49] == zi).all()
    assert np.abs(rp.sc[13].astype(np.float32) - (13 % 7) / 7.0).max() < 1e-3


def test_training_windows_start_from_the_stored_memory_unless_a_life_starts_there():
    ag = _full()
    _play(ag, 200, life_at=(120,))
    rp = ag.replay
    h0, z0 = rp.start(np.array([100, 0, 120]), np.array([0, 1, 0]))
    assert (z0[0] >= 0).all() and np.abs(h0[0].astype(np.float32) - rp.hs[99, 0].astype(np.float32)).max() == 0
    assert (z0[1] < 0).all() and (h0[1] == 0).all()
    x, a, f = (torch.as_tensor(v[[100, 120], [0, 0]][:, None].repeat(1, 1) if False else v) for v in (rp.x, rp.a, rp.f))
    rows = np.arange(100, 132)
    X = torch.as_tensor(rp.x[rows, 0][None], device=ag.dev)
    A = sq.onehot(torch.as_tensor(rp.a[rows, 0][None], device=ag.dev))
    Fl = torch.as_tensor(rp.f[rows, 0][None], device=ag.dev)
    with torch.no_grad():
        torch.manual_seed(0)
        hs_stored = ag.observe_seq(X, A, Fl, h0[:1], z0[:1])[0]
        torch.manual_seed(0)
        hs_zero = ag.observe_seq(X, A, Fl)[0]
    assert (hs_stored[0, 0] - hs_zero[0, 0]).abs().max() > 1e-3
    rows = np.arange(120, 152)
    X, A, Fl = torch.as_tensor(rp.x[rows, 0][None], device=ag.dev), sq.onehot(torch.as_tensor(rp.a[rows, 0][None], device=ag.dev)), torch.as_tensor(rp.f[rows, 0][None], device=ag.dev)
    h2, z2 = rp.start(np.array([120]), np.array([0]))
    with torch.no_grad():
        torch.manual_seed(0)
        a1 = ag.observe_seq(X, A, Fl, h2, z2)[0]
        torch.manual_seed(0)
        a2 = ag.observe_seq(X, A, Fl)[0]
    assert Fl[0, 0] and (a1 - a2).abs().max() == 0


def test_burn_in_trains_on_the_rows_after_it_and_logs_stored_starts():
    ag = _full()
    _play(ag, 400)
    b = ag.replay.sample(np.random.default_rng(0), 4, ag.T + ag.burn_in)
    assert b[0].shape[1] == 80 and len(b) == 11 and (b[10] >= 0).all()
    o = ag.unpack(b)
    assert o["burn"] == 16 and o["x"].shape[1] == 64 and o["r"].shape[1] == 64 and o["did"].shape[1] == 63 and o["sc"].shape[1] == 64
    st = ag.train_step(b, log=True)
    assert st["burn"] == 16 and st["stored_starts"] == 1.0 and all(np.isfinite(st[k]) for k in ("wm_pain_h", "wm_cont_h", "wm_sc"))


def test_every_sense_reaches_the_world_model_state():
    ag = _full()
    B, T = 2, 64
    x = torch.as_tensor(np.random.default_rng(0).integers(-40, 40, (B, T, *GRID, K), dtype=np.int8), device=ag.dev)
    a = sq.onehot(torch.zeros(B, T, 8, dtype=torch.long, device=ag.dev))
    f = torch.zeros(B, T, dtype=torch.bool, device=ag.dev)
    dead = torch.zeros(B, T, dtype=torch.bool, device=ag.dev)
    dead[0, 50] = True
    pcol = torch.zeros(B, T, device=ag.dev)
    pcol[1, 40] = -0.25
    sc = torch.rand(B, T, sq.NSC, device=ag.dev)
    for m in (ag.pain_h, ag.cont_h, ag.danger):
        torch.nn.init.normal_(m[-1].weight, 0, 0.1)
    h, z, _, _ = ag.observe_seq(x, a, f, sc=sc)
    terms = ag.sense_terms(torch.cat([h, z], -1), f, dead, pcol, sc)
    assert set(terms) == {"sc", "pain_h", "cont_h", "danger"}
    for k, v in terms.items():
        g = torch.autograd.grad(v, list(ag.rssm.parameters()), allow_unused=True, retain_graph=True)
        assert sum(float(x_.norm()) for x_ in g if x_ is not None) > 0, k
    g = torch.autograd.grad(terms["sc"], [ag.sc_in.weight], retain_graph=True)[0]
    assert float(g.norm()) > 0


def test_danger_target_charges_pain_and_death_ahead_stops_at_death_and_restarts():
    ag = _full()
    B, T = 3, 64
    f = torch.zeros(B, T, dtype=torch.bool, device=ag.dev)
    dead = torch.zeros(B, T, dtype=torch.bool, device=ag.dev)
    pcol = torch.zeros(B, T, device=ag.dev)
    pcol[0, 25] = -0.25
    dead[1, 20] = True
    pcol[1, 22] = -0.5
    f[2, 15] = True
    pcol[2, 16] = -0.25
    y, mask = ag.harm_targets(f, dead, pcol, K=30)
    assert y.shape == (B, 34) and not mask[:, :sq.BURN].any() and mask[:, sq.BURN:].all()
    assert abs(float(y[0, 24]) + 0.25) < 1e-5 and abs(float(y[0, 10]) + 0.25 * sq.GAMMA ** 14) < 1e-5 and float(y[0, 25]) == 0.0
    assert abs(float(y[1, 19]) + 1.0) < 1e-5 and float(y[1, 20]) < 0 and abs(float(y[1, 10]) + sq.GAMMA ** 9) < 1e-5
    assert float(y[2, 10]) == 0.0 and abs(float(y[2, 15]) + 0.25) < 1e-5


def test_imagination_feels_predicted_pain_and_stops_at_predicted_death():
    v = torch.tensor([[1.0], [1.0], [1.0], [1.0]])
    r = torch.zeros(3, 1)
    full = sq.lambda_return(r, v, 0.9, 0.95)
    cut = sq.lambda_return(r, v, 0.9, 0.95, torch.tensor([[1.0], [0.0], [1.0]]))
    assert float(cut[1]) == 0.0 and float(cut[0]) < float(full[0]) and float(cut[2]) == float(full[2])
    ag = _full()
    torch.nn.init.zeros_(ag.pain_h[-1].weight)
    with torch.no_grad():
        ag.pain_h[-1].bias.zero_()
        ag.pain_h[-1].bias[100] = 30.0
    f0 = torch.randn(8, ag.feat, device=ag.dev)
    g, m = torch.zeros_like(f0), torch.zeros(8, device=ag.dev)
    torch.manual_seed(0)
    st = ag.ac_step(f0, g, m)
    assert st["r_pain_imag"] < -0.01 and st["cont_imag_mean"] <= 1.0
    ag.pain_im = 0.0
    torch.manual_seed(0)
    assert ag.ac_step(f0, g, m)["r_pain_imag"] == 0.0


def test_joint_progress_sense_moves_the_world_model_only_when_asked():
    ag = _full()
    rng = np.random.default_rng(0)
    n = 6
    jb = (rng.integers(-40, 40, (n, 32, *GRID, K), dtype=np.int8), np.zeros((n, 32, 8), np.uint8), np.zeros((n, 32), bool),
          rng.integers(-40, 40, (n, 32, *GRID, K), dtype=np.int8), np.zeros((n, 32, 8), np.uint8), np.zeros((n, 32), bool), np.ones(n, np.float32), np.full(n, 2.0, np.float32))
    jb[2][:, 0] = True
    jb[5][:, 0] = True
    for grad, want in ((True, True), (False, False)):
        loss, _ = ag.ps_terms(jb, grad=grad)
        g = torch.autograd.grad(loss, list(ag.rssm.parameters()), allow_unused=True)
        assert (sum(float(x.norm()) for x in g if x is not None) > 0) == want


def test_scalars_keep_the_last_reading_within_a_life_and_reset_at_its_start(tmp_path):
    import squirrel as drv

    class P:
        records = True

        def __init__(self):
            self.start, self.lv, self.ref = np.zeros(2, int), np.array([1.0, np.nan]), np.array([0.5, np.nan])

    class C:
        coin_ref, star_ref = np.array([7, -1]), np.array([3, -1])
    s, p = drv.Scalars(2, 3600), P()
    sc = s.step(10, np.zeros(2, bool), np.zeros(2, bool), np.array([6, -1]), np.array([4, -1]), C(), p)
    assert abs(sc[0, 0] - 6 / 8) < 1e-6 and sc[0, 1] == 1 and sc[1, 1] == 0 and abs(sc[0, 2] - 0.5) < 1e-6 and sc[1, 3] == 0
    assert abs(sc[0, 4] - 0.07) < 1e-6 and abs(sc[0, 5] - 3 / 120) < 1e-6 and sc[1, 4] == 0 and abs(sc[0, 6] - 0.1) < 1e-6 and sc[1, 6] == 0
    assert abs(sc[0, 8] - 10 / 3600) < 1e-6 and abs(sc[0, 9] - 10 / 3600) < 1e-6
    sc = s.step(11, np.zeros(2, bool), np.array([True, False]), np.array([2, -1]), np.array([-1, -1]), C(), p)
    assert abs(sc[0, 0] - 6 / 8) < 1e-6 and abs(sc[0, 2] - 0.5) < 1e-6
    p.start = np.array([12, 0])
    sc = s.step(12, np.zeros(2, bool), np.zeros(2, bool), np.array([-1, -1]), np.array([3, -1]), C(), p)
    assert sc[0, 1] == 0 and sc[0, 9] == 0 and abs(sc[0, 8] - 12 / 3600) < 1e-6
    sc = s.step(13, np.array([True, False]), np.zeros(2, bool), np.array([8, -1]), np.array([4, -1]), C(), p)
    assert sc[0, 8] == 0 and sc[0, 9] == 0 and sc[0, 1] == 1


def test_live_loop_feeds_scalars_books_deaths_at_the_fade_start_and_frozen_reads_rebuild_them(tmp_path):
    import squirrel as drv
    for at, row in (("a", 190), ("b", 196)):
        ag = _full(n=3)
        run = tmp_path / f"run_{at}"
        run.mkdir()
        prog = drv.Progress(run, ag, 3, note=0.0, alpha=0.0, theta=0.0, median=5, cost=1.0, records=True)
        drv.loop(FakeEnv(3, 0), ag, EventSenses(3), run, 3, lambda t, w: t >= 240, telem=drv.Telem(run), log_every=1e9, progress=prog, scalars=drv.Scalars(3, 3600), death_at=at)
        assert ag.replay.dead[row, 1] and ag.replay.dead[:240, 1].sum() == 1
        assert ag.replay.hk[:240].all() and np.abs(ag.replay.sc[200, 0, 8] - 200 / 3600) < 1e-3 and np.isfinite(ag.replay.sc[:240].astype(np.float32)).all()
    ag.pay_cfg = {"alpha": 0.0, "theta": 0.0, "median": 5, "records": True, "cost": 1.0, "period": 3600}
    ag.save(tmp_path / "full.pt")
    fz = sq.load(str(tmp_path / "full.pt"), 3, DEV, learn=False)
    assert fz.use_sc and fz.burn_in == 16 and fz.wm_senses and fz.pay_cfg["median"] == 5
    seen = []
    orig = fz.observe
    fz.observe = lambda x, r, first, sc=None, sensed=None: (seen.append(sc), orig(x, r, first, sc=sc, sensed=sensed))[1]
    pc = fz.pay_cfg
    shadow = drv.Progress(tmp_path, fz, 3, alpha=pc["alpha"], theta=pc["theta"], median=pc["median"], cost=pc["cost"], records=pc["records"])
    t0 = fz.steps
    drv.loop(FakeEnv(3, 0), fz, EventSenses(3), tmp_path, 3, lambda t, w: t >= t0 + 60, log_every=1e9, progress=shadow, scalars=drv.Scalars(3, pc["period"]))
    assert all(s is not None for s in seen) and abs(seen[40][0, 8] - 40 / 3600) < 1e-6 and np.isfinite(seen[40][:, 7]).all() and (np.abs(np.stack(seen)[10:, :, 7]) > 0).any()


def test_old_checkpoints_load_their_optimizers_beside_the_new_sense_heads(tmp_path):
    old = Squirrel(4, DEV, seed=1, cap=400)
    st = old.state()
    st["model"] = {k: v for k, v in old.state_dict().items() if not k.startswith(("sc_in.", "sc_dec.", "pain_h.", "cont_h."))}
    st["opt"] = {k: v for k, v in st["opt"].items() if k != "sense"}
    old.opt["wm"].step()
    torch.save(st, tmp_path / "old.pt")
    ag = sq.load(str(tmp_path / "old.pt"), 4, DEV, learn=True, cap=400)
    assert not ag.use_sc and not ag.wm_senses and ag.burn_in == 0
    assert len(ag.opt["wm"].state_dict()["param_groups"][0]["params"]) > 0 and float(ag.sc_in.weight.abs().max()) == 0.0


def test_judged_review_windows_carry_their_stored_start_and_the_sense_uses_it(tmp_path):
    ag = _full()
    _play(ag, 300)
    w = ag.replay.window(200, 0, state=True)
    assert len(w) == 6 and (w[4] >= 0).all() and w[5].shape == (sq.WIN, sq.NSC)
    d = tmp_path / "judged"
    d.mkdir()
    ws = [ag.replay.window(k, 0, state=True) for k in (100, 160, 220, 280)]
    np.savez(d / "c0001.npz", xs=np.stack([x[0] for x in ws]), **{"as": np.stack([x[1] for x in ws])}, fs=np.stack([x[2] for x in ws]), ia=np.array([0, 1]), ib=np.array([2, 3]),
             y=np.array([1.0, 0.0], np.float32), ts=np.array([100, 160, 220, 280]), rs=np.array([1.0, 2.0, 3.0, 4.0], np.float32),
             hs0=np.stack([x[3] for x in ws]), zs0=np.stack([x[4] for x in ws]), scs=np.stack([x[5] for x in ws]))
    jd = sq.Judged(d, deter=ag.rssm.deter)
    b = jd.sample(np.random.default_rng(0), 4)
    assert len(b) == 14 and (b[9] >= 0).all() and b[8].shape == (4, ag.rssm.deter)
    torch.manual_seed(0)
    p1 = ag.ps_pairs(b)[0]
    ag.burn_in = 0
    torch.manual_seed(0)
    p0 = ag.ps_pairs(b)[0]
    assert (p1 - p0).abs().max() > 0


def test_a_training_step_lets_the_senses_shape_the_world_model():
    grads = {}
    for on in (True, False):
        torch.manual_seed(5)
        ag = _full()
        ag.wm_senses = on
        _play(ag, 400)
        for m in (ag.pain_h, ag.cont_h, ag.danger):
            torch.manual_seed(9)
            torch.nn.init.normal_(m[-1].weight, 0, 0.1)
        b = ag.replay.sample(np.random.default_rng(0), 4, 80)
        b[7][:, 40:42] = -0.25
        b[6][0, 60] = True
        got = {}

        def cap(name, loss, *more):
            if name == "wm":
                got["g"] = [g for g in torch.autograd.grad(loss, ag.groups["wm"], allow_unused=True) if g is not None]
            return torch.zeros(())
        ag.step_opt = cap
        torch.manual_seed(0)
        ag.train_step(b, log=False)
        grads[on] = got["g"]
    assert sum(float((x - y).norm()) for x, y in zip(grads[True], grads[False], strict=True)) > 0


def test_the_sense_stream_keeps_the_extrinsic_value_on_stored_rewards():
    ag = _full()
    ag.imag_ps = 1.0
    with torch.no_grad():
        ag.ps[-1].weight.normal_(0, 1.0)
    f0 = torch.randn(16, ag.feat, device=ag.dev)
    g, m = torch.zeros_like(f0), torch.zeros(16, device=ag.dev)
    out = {}
    for name, (ips, sa) in {"plain_head": (0.0, 1.0), "mixed": (1.0, 0.0), "stream": (1.0, 1.0)}.items():
        ag.imag_ps, ag.sense_adv = ips, sa
        torch.manual_seed(0)
        out[name] = ag.ac_step(f0, g, m)
    assert abs(out["stream"]["r_ext_max"] - out["plain_head"]["r_ext_max"]) < 1e-6 and abs(out["stream"]["r_ext_min"] - out["plain_head"]["r_ext_min"]) < 1e-6
    assert abs(out["mixed"]["r_ext_max"] - out["plain_head"]["r_ext_max"]) > 1e-3 and out["stream"]["r_sense_max"] > 1e-3 and out["mixed"]["r_sense_max"] == 0.0
    assert out["stream"]["adv_sense_abs"] > 0 and np.isfinite(out["stream"]["imag_cam_minus_none"])


def test_harm_focus_centres_windows_on_deaths_and_pain_only():
    rp = Replay(4000, 2)
    for t in range(1500):
        rp.add(np.zeros((2, *GRID, K), np.int8), np.zeros((2, 1 + NB), np.uint8), np.zeros(2, np.float32), np.array([t == 0] * 2))
    for t in range(200, 1400, 50):
        rp.reward(t, 0, 0.6, death=False, note=0.1)
    rp.reward(700, 1, -1.0, death=True)
    rp.pain_returns = False
    rp.reward(1100, 1, -0.125, death=False, pain=True)
    rng = np.random.default_rng(0)
    b = rp.sample(rng, 64, 80, focus=1.0, back=sq.BACK, harm=True)
    hit = (b[6] | (b[7] < 0)).any(1)
    assert hit.all()
    b = rp.sample(np.random.default_rng(0), 64, 80, focus=1.0, back=sq.BACK)
    assert not (b[6] | (b[7] < 0)).any(1).all() and (b[2] > 0).any()


def _bar_play(tmp_path, lv, sess, bar, records=True, median=5, swap=None, name="run"):
    import squirrel as drv
    T, n = lv.shape
    ag = Squirrel(n, DEV, seed=7, cap=(T + 10) * n, warm=10 ** 9)
    fn = [lambda f: f[:, 0].float()]
    ag.progress = lambda f: fn[0](f)
    run = tmp_path / name
    run.mkdir()
    prog = drv.Progress(run, ag, n, note=0.0, alpha=0.0, theta=0.5, median=median, cost=1.0, records=records, bar=bar)
    seen = {}
    for t in range(T):
        first = np.full(n, t % sess == 0)
        ag.h = torch.zeros(n, ag.rssm.deter, device=ag.dev)
        ag.h[:, 0] = torch.as_tensor(lv[t], device=ag.dev)
        ag.z = torch.zeros(n, 32 * 32, device=ag.dev)
        row = ag.replay.add(np.zeros((n, *GRID, K), np.int8), np.zeros((n, 1 + NB), np.uint8), np.zeros(n, np.float32), first)
        ag.replay.set_state(row, ag.h.cpu().numpy().astype(np.float16), np.zeros((n, 32), np.int8))
        prog.step(row, first, np.zeros(n, bool), t)
        if swap is not None and t == swap[0]:
            seen["before"] = prog.bar.value
            prog.pre()
            fn[0] = swap[1]
            prog.rebase()
            seen["after"] = prog.bar.value
    return ag.replay.r[:T].copy(), prog, seen


def _commute(T, n, sess, front_body=None, front_sess=None):
    tau = np.arange(T) % sess
    lv = np.repeat((-4.0 + 6.0 * np.minimum(tau / 40.0, 1.0))[:, None], n, 1).astype(np.float32)
    if front_body is not None:
        s0 = front_sess * sess
        lv[s0 + 60:s0 + 90, front_body] = 4.0
    return lv


def test_bar_never_pays_the_commute_again_after_a_restart_and_pays_what_beats_the_typical_session_peak(tmp_path):
    import squirrel as drv
    T, n, sess = 700, 4, 100
    lv = _commute(T, n, sess, front_body=3, front_sess=4)
    w_old, _, _ = _bar_play(tmp_path, lv, sess, None, name="records")
    for s_ in range(T // sess):
        assert (w_old[s_ * sess:s_ * sess + 45].sum(0) > 4.0).all()
    w, prog, _ = _bar_play(tmp_path, lv, sess, drv.Bar(q=75, w=16, need=4), name="bar")
    logged = [json.loads(x) for x in open(tmp_path / "bar" / "pays.jsonl")]
    assert [(r["tick"], r["body"]) for r in logged] == [(int(t), int(i)) for t, i in np.argwhere(w > 0)] and all(r["level"] - r["bar"] >= 0.5 for r in logged)
    assert prog.bar.value == pytest.approx(2.0, abs=1e-3) and len(prog.bar.hist) == min(16, 4 * (T // sess - 1)) and max(h[0] for h in prog.bar.hist) == pytest.approx(4.0) and sum(h[0] > 3.0 for h in prog.bar.hist) == 1
    paid = np.argwhere(w > 0)
    assert len(paid) and all(i == 3 and 460 <= t < 495 for t, i in paid)
    assert w[:, 3].sum() == pytest.approx(2.0, abs=1e-3) and (w[:, :3] == 0).all() and (w < 0).sum() == 0


def test_bar_rereads_session_peaks_on_the_current_sense_from_their_stored_states(tmp_path):
    import squirrel as drv
    T, n, sess = 520, 4, 100
    lv = _commute(T, n, sess)
    _, prog, seen = _bar_play(tmp_path, lv, sess, drv.Bar(q=75, w=16, need=4), swap=(505, lambda f: 2.0 * f[:, 0].float()))
    assert seen["before"] == pytest.approx(2.0, abs=1e-3) and seen["after"] == pytest.approx(4.0, abs=1e-2)
    w = _bar_play(tmp_path, lv, sess, drv.Bar(q=75, w=16, need=4), swap=(505, lambda f: 2.0 * f[:, 0].float()), name="again")[0]
    assert np.isfinite(prog.ref).all() and (w == 0).all()


def test_relabel_above_a_bar_pays_only_ratings_beyond_recent_peaks_and_keeps_deaths():
    import squirrel as drv
    rp = Replay(400 * 2, 2)
    for t in range(300):
        rp.add(np.zeros((2, *GRID, K), np.int8), np.zeros((2, 1 + NB), np.uint8), np.zeros(2, np.float32), np.full(2, t == 0))
    rp.reward(40, 0, 0.7, death=False, note=0.1)
    rp.reward(250, 0, -1.0, death=True)
    vals = np.r_[np.linspace(0, 30, 12), np.full(4, 34.0), np.linspace(36, 46, 6), np.full(4, 41.0)]
    rows = list(range(15, 15 + 10 * len(vals), 10))
    res = drv.relabel(rp, 0, 1, 280, rows, vals, bar=40.0)
    sm = drv.smooth3(vals)
    assert res["new"] == pytest.approx((sm.max() - 40.0) / 5.0, abs=0.05) and res["bar"] == 40.0
    paid_rows = np.flatnonzero(rp.r[:300, 0] > 0)
    assert len(paid_rows) and paid_rows.min() >= rows[int(np.flatnonzero(sm > 40.0 + 0.5)[0])] and rp.r[40, 0] == 0.0 and rp.dead[250, 0] and rp.r[250, 0] == -1.0
    tb = drv.TerraBar(q=90, w=64, need=16)
    assert tb.value() is None
    for k in range(16):
        tb.add(np.full(5, 30.0 + k))
    assert tb.value() == pytest.approx(np.percentile(30.0 + np.arange(16), 90), abs=1e-6)


def test_thinker_relabels_lives_after_a_death_above_the_terra_bar_and_skips_until_warm(tmp_path):
    import types

    import squirrel as drv
    n = 2
    ag = Squirrel(n, DEV, seed=7, cap=4000, warm=10 ** 9)
    for t in range(1500):
        ag.replay.add(np.zeros((n, *GRID, K), np.int8), np.zeros((n, 1 + NB), np.uint8), np.zeros(n, np.float32), np.full(n, t == 0))
    prog = types.SimpleNamespace(began={(0, 1): "death", (0, 2): "death"}, spans={(0, 1): (100, 700), (0, 2): (700, 1300)})
    tb = drv.TerraBar(q=90, w=64, need=2)
    th = drv.Thinker(tmp_path, ag, n, 0.0, 2, None, "", prog=prog, review=2, relabel=True, tbar=tb)
    ks = [(k, v) for k, v in zip(range(110, 690, 20), np.linspace(20, 45, 29), strict=True)]
    assert th.hindsight({"body": 0, "life": 1, "born": 100, "end": 690, "row_off": 0}, ks, ag.replay) == {"skipped": "warm"}
    tb.hist.append(42.0)
    res = th.hindsight({"body": 0, "life": 2, "born": 700, "end": 1290, "row_off": 0}, [(k + 600, v + 10.0 * (v > 40)) for k, v in ks], ag.replay)
    assert res["bar"] == pytest.approx(np.percentile(tb.hist[:2], 90), abs=0.01) and res["new"] > 0 and th.stats["after_death"] == 0


def test_dense_reviews_put_most_frames_where_the_sense_was_highest_and_relabel_from_reads_their_ticks(tmp_path):
    import squirrel as drv
    ks = list(range(0, 3600, 10))
    vals = np.r_[np.full(240, -3.0), np.full(120, 2.0)]
    vals[np.arange(0, 360, 7)] = np.nan
    kk = drv.dense_ticks(ks, vals, 96, 24)
    assert kk == sorted(set(kk)) and kk[0] == 0 and kk[-1] == ks[-1] and 80 <= len(kk) <= 96
    assert sum(k >= 2400 for k in kk) >= 70
    assert drv.dense_ticks(ks, vals, 96, 0) == drv.review_ticks(0, ks[-1], 96)
    assert drv.dense_ticks(ks[:80], vals[:80], 96, 24) == ks[:80]
    rp = Replay(4000 * 2, 2)
    for t in range(3700):
        rp.add(np.zeros((2, *GRID, K), np.int8), np.zeros((2, 1 + NB), np.uint8), np.zeros(2, np.float32), np.full(2, t == 0))
    run = tmp_path / "r"
    run.mkdir()
    (run / "lives.jsonl").write_text(json.dumps({"body": 0, "start": 0, "end": 3600, "why": "restart", "began": "restart"}) + "\n")
    prog_vals = list(np.r_[np.zeros(len(kk) - 10), np.linspace(10, 50, 10)])
    (run / "judge.jsonl").write_text(json.dumps({"kind": "review", "body": 0, "born": 0, "end": ks[-1], "row_off": 0, "progress": prog_vals, "tk": kk}) + "\n")
    out = drv.relabel_from(rp, run / "judge.jsonl")
    paid = np.flatnonzero(rp.r[:3700, 0] > 0)
    assert out["relabelled"] == 1 and len(paid) and set(paid.tolist()) <= set(kk[-11:])


def test_repay_bar_keeps_deaths_coins_and_pain_and_clears_progress_pay():
    import squirrel as drv
    rp = Replay(300 * 2, 2)
    for t in range(250):
        rp.add(np.zeros((2, *GRID, K), np.int8), np.zeros((2, 1 + NB), np.uint8), np.zeros(2, np.float32), np.full(2, t == 0))
    rp.reward(30, 0, 1.5, death=False, note=0.1)
    rp.reward(60, 0, 0.1, death=False, note=0.1, counter=True)
    rp.reward(70, 1, -0.25, death=False, pain=True)
    rp.reward(90, 0, -1.0, death=True)
    out = drv.repay_bar(rp, 1.0)
    assert out["deaths"] == 1 and out["old_paid_pos"] == pytest.approx(1.5)
    assert rp.r[30, 0] == 0.0 and rp.cnt[60, 0] == pytest.approx(0.1) and rp.r[60, 0] == pytest.approx(0.1) and rp.pain[70, 1] == pytest.approx(-0.25)
    assert rp.dead[90, 0] and rp.r[90, 0] == pytest.approx(-1.0) and rp.G[29, 0] < 0


def test_front_focus_centres_windows_on_progress_payments_only():
    rp = Replay(2000 * 2, 2)
    for t in range(1500):
        rp.add(np.zeros((2, *GRID, K), np.int8), np.zeros((2, 1 + NB), np.uint8), np.zeros(2, np.float32), np.full(2, t == 0))
    rp.reward(700, 0, 0.6, death=False, note=0.1)
    rp.reward(300, 1, -1.0, death=True)
    rp.reward(1100, 1, 0.1, death=False, note=0.1, counter=True)
    rng = np.random.default_rng(0)
    rows = []
    for _ in range(40):
        x = rp.sample(rng, 16, 64, focus=1.0, back=None, front=True)
        rows.append(x[2])
    r = np.concatenate(rows)
    assert (r == 0.6).any(-1).mean() > 0.95 and not (r == -1.0).any() and not (r == 0.1).any()


def test_dense_reviews_with_zoom_and_terra_bar_run_together_and_zoom_the_top_part(tmp_path):
    import types

    import squirrel as drv
    n, T = 2, 2400
    ag = Squirrel(n, DEV, seed=7, cap=12000, warm=10 ** 9)
    prog = types.SimpleNamespace(lid=np.zeros(n, int), sm=np.zeros(n, np.float32), began={}, spans={})
    run = tmp_path / "run"
    (run / "rubrics").mkdir(parents=True)
    json.dump({"stars": [{"star": "S", "milestones": [{"name": "a", "looks": "b"}]}]}, open(run / "rubrics" / "stars0.json", "w"))

    class Rising(StubReview):
        def ask(self, text, frames, schema=None, key=None, scale=1):
            from concurrent.futures import Future
            f = Future()
            m = 60 if (key or "").startswith("z") else 40
            f.set_result({"frames": [{"n": k, "place": "x", "progress": float(min(5.0 * k, 25.0) + (k > m - 10) * 3.0 * (k - m + 10))} for k in range(1, 200)]})
            self.calls += 1
            self.n.append(len(frames))
            return f

    s2 = Rising()
    tb = drv.TerraBar(q=90, w=64, need=1)
    tb.hist.append(20.0)
    th = drv.Thinker(run, ag, n, 0.0, 2, s2, "", lo=1, hi=200, prog=prog, review=2, brief="brief", frames=40, margin=5.0, per=8, game=True, zoom=1, relabel=True, tbar=tb, dense=10)
    for t in range(T):
        prog.lid[0] = int(t >= 1500)
        prog.sm[:] = -3.0 if t < 1000 else 2.0
        x = np.zeros((n, *GRID, K), np.int8)
        x[:, 0, 0, 0], x[:, 0, 0, 1] = t % 100, t // 100
        ag.replay.add(x, np.zeros((n, 1 + NB), np.uint8), np.zeros(n, np.float32), np.full(n, t == 0))
        th.tick(t, np.full((n, 24, 32, 3), t % 255, np.uint8), np.zeros(n, np.float32), np.zeros(n, bool))
        th.step(t, 0)
    for _ in range(3):
        if th.pending:
            th.collect()
    js = [json.loads(x) for x in open(run / "judge.jsonl")]
    rv = [j for j in js if j["kind"] == "review"]
    zs = [j for j in js if j["kind"] == "zoom"]
    assert rv and all("tk" in j and len(j["tk"]) == len(j["progress"]) == j["frames"] for j in rv)
    tk = rv[0]["tk"]
    assert sum(k >= 1000 for k in tk) > sum(k < 1000 for k in tk)
    assert rv[0]["relabel"]["new"] > 0 and rv[0]["relabel"]["bar"] == pytest.approx(20.0)
    assert zs
    zc = [c for c in sorted((run / "judged").glob("c*.npz")) if len(np.load(c)["ts"]) == zs[0]["frames"]]
    assert zc and np.load(zc[0])["ts"].min() >= 900


def test_slow_actor_rate_sets_how_far_the_trust_region_reference_lags(tmp_path):
    ag = Squirrel(2, DEV, seed=5, cap=4000, batch=2, seq=64, warm=10 ** 9)
    ag.kl_actor, ag.slow_rate = 0.2, 0.999
    rng = np.random.default_rng(0)
    for t in range(200):
        ag.observe(rng.integers(-40, 40, (2, *GRID, K), dtype=np.int8), np.zeros(2, np.float32), np.full(2, t == 0))
        ag.act()
    with torch.no_grad():
        for p in ag.actor_slow.parameters():
            p.add_(0.5)
    w0 = [p.detach().clone() for p in ag.actor_slow.parameters()]
    ag.train_step()
    a1 = [p.detach().clone() for p in ag.actor.parameters()]
    moved = [((s - w) - 0.001 * (a - w)).abs().max().item() for s, w, a in zip(ag.actor_slow.parameters(), w0, a1, strict=True)]
    gap = [(a - w).abs().max().item() for w, a in zip(w0, a1, strict=True)]
    assert max(moved) < 1e-6 and min(gap) > 0.4 and np.isfinite(ag.stats["kl_actor"])
    ag.save(tmp_path / "c.pt")
    assert sq.load(str(tmp_path / "c.pt"), 2, DEV).slow_rate == 0.999


def test_replay_imitation_pulls_the_actor_toward_its_own_replayed_decisions():
    def run(bc):
        ag = Squirrel(2, DEV, seed=11, cap=4000, batch=4, seq=64, warm=10 ** 9)
        ag.bc, ag.sil, ag.beta, ag.goal_p = bc, 0.0, 0.0, 0.0
        rng = np.random.default_rng(0)
        pad = np.zeros((2, 1 + NB), np.uint8)
        pad[:, 0], pad[:, 1] = 3, 1
        for t in range(400):
            ag.replay.add(rng.integers(-40, 40, (2, *GRID, K), dtype=np.int8), pad, np.zeros(2, np.float32), np.full(2, t == 0))
        x = torch.as_tensor(rng.integers(-40, 40, (8, *GRID, K), dtype=np.int8), device=ag.dev)
        def prob():
            with torch.no_grad(), ag.amp():
                e = ag.embed(x)
                h = torch.zeros(8, ag.rssm.deter, device=ag.dev)
                z = ag.rssm.sample(ag.rssm.post(h, e))
                p, b = sq.policy(ag.actor(torch.cat([h, z], -1), torch.zeros(8, ag.feat, device=ag.dev), torch.zeros(8, device=ag.dev)))
            return float(p[:, 3].mean() * b[:, 0].mean())
        p0 = prob()
        for _ in range(30):
            ag.train_step()
        return p0, prob(), ag.stats["bc"]
    p0, p1, bc1 = run(1.0)
    q0, q1, bc0 = run(0.0)
    assert p1 > 2 * p0 and p1 > 2 * q1 and bc1 > 0 and bc0 == 0.0
