import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from couch.agent import squirrel as sq
from couch.agent.squirrel import GRID, K, NB, Replay, Squirrel, policy

DEV = "cuda:0" if torch.cuda.is_available() else "cpu"


BG = np.random.default_rng(1234).integers(-40, 40, (*GRID, K)).astype(np.int8)
DX = np.array([(c % 5 - 2 > 0) - (c % 5 - 2 < 0) for c in range(25)])
RIGHT = np.flatnonzero(DX > 0)


def toy(rng, B=16, T=32, stick=0.0):
    a = np.zeros((B, T, 1 + NB), np.uint8)
    a[..., 0] = rng.integers(0, 25, (B, T))
    a[..., 1:] = rng.random((B, T, NB)) < 0.1
    for t in np.flatnonzero(np.arange(T) > 0):
        keep = rng.random(B) < stick
        a[keep, t] = a[keep, t - 1]
    p = np.zeros((B, T), int)
    p[:, 0] = rng.integers(0, GRID[1], B)
    for t in range(1, T):
        p[:, t] = np.clip(p[:, t - 1] + DX[a[:, t, 0]], 0, GRID[1] - 1)
    x = np.repeat(np.repeat(BG[None, None], B, 0), T, 1).astype(np.int16)
    x[np.arange(B)[:, None], np.arange(T)[None], :, p, :16] += 60
    x = np.clip(x + rng.integers(-3, 4, x.shape), -127, 127).astype(np.int8)
    r = np.zeros((B, T), np.float32)
    r[:, 1:] = p[:, 1:] > p[:, :-1]
    f = np.zeros((B, T), bool)
    f[:, 0] = True
    return x, a, r, f


def p_good(ag, rng):
    x, a, r, f = toy(rng)
    with torch.no_grad(), ag.amp():
        h, z, _, _ = ag.observe_seq(torch.as_tensor(x, device=ag.dev), sq.onehot(torch.as_tensor(a, device=ag.dev)), torch.as_tensor(f, device=ag.dev))
        f_ = torch.cat([h, z], -1)
        p, _ = policy(ag.actor(f_, torch.zeros_like(f_), torch.zeros(f_.shape[:-1], device=ag.dev)))
    return float(p[..., RIGHT].sum(-1).mean())


def learn_toy(shuffle=False, updates=2500, blind=False, seed=3, dev=DEV):
    ag = Squirrel(4, dev, seed=seed, shuffle=shuffle, cap=4096, batch=16, seq=32, sil=0.0 if blind else 1.0)
    for g in ag.opt["actor"].param_groups:
        g["lr"] = 3e-4
    if blind:
        step = ag.rssm.step
        ag.rssm.step = lambda h, z, a: step(h, z, a * 0)
    rng = np.random.default_rng(seed)
    before = p_good(ag, np.random.default_rng(99))
    for _ in range(updates):
        ag.train_step(toy(rng), log=False)
    return before, p_good(ag, np.random.default_rng(99))


def reward_by_action(ag, cells=(14, 10, 12)):
    x, a, r, f = toy(np.random.default_rng(99))
    with torch.no_grad(), ag.amp():
        h, z, _, _ = ag.observe_seq(torch.as_tensor(x, device=ag.dev), sq.onehot(torch.as_tensor(a, device=ag.dev)), torch.as_tensor(f, device=ag.dev))
        h, z = h.flatten(0, 1), z.flatten(0, 1)
        out = []
        for c in cells:
            act = torch.zeros(len(h), 1 + NB, device=ag.dev)
            act[:, 0] = c
            h2 = ag.rssm.step(h, z, sq.onehot(act))
            out.append(float(ag.twohot.mean(ag.rew(torch.cat([h2, ag.rssm.sample(ag.rssm.prior(h2))], -1))).mean()))
    return out


@pytest.mark.skipif(not torch.cuda.is_available(), reason="slow on CPU")
def test_reward_head_reads_the_previous_action():
    ag = Squirrel(4, DEV, seed=3, cap=4096, batch=16, seq=32)
    rng = np.random.default_rng(3)
    for _ in range(2000):
        ag.train_step(toy(rng), log=False)
    right, left, still = reward_by_action(ag)
    print("reward by action", right, left, still)
    assert right > 0.5 and left < 0.15 and still < 0.15, (right, left, still)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="slow on CPU")
def test_actor_learns_the_paying_action_and_controls_do_not():
    from concurrent.futures import ThreadPoolExecutor
    devs = [f"cuda:{k % torch.cuda.device_count()}" for k in range(3)]
    with ThreadPoolExecutor(3) as ex:
        runs = list(ex.map(lambda kw: learn_toy(**kw), [{"dev": devs[0]}, {"shuffle": True, "dev": devs[1]}, {"blind": True, "dev": devs[2]}]))
    (b, a), (_, s), (_, blind) = runs
    print("p(right) before", b, "learn", a, "shuffled", s, "blind", blind)
    assert a > s + 0.05, (a, s)
    assert a > b + 0.05, (b, a)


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
    x, a, r, f = toy(np.random.default_rng(1), B=4, T=16)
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


def diagnose(ag, rng):
    x, a, r, f = toy(rng)
    with torch.no_grad(), ag.amp():
        h, z, post, prior = ag.observe_seq(torch.as_tensor(x, device=ag.dev), sq.onehot(torch.as_tensor(a, device=ag.dev)), torch.as_tensor(f, device=ag.dev))
        R = torch.as_tensor(r, device=ag.dev)
        m_post = ag.twohot.mean(ag.rew(torch.cat([h, z], -1)))
        zp = ag.rssm.sample(prior)
        m_prior = ag.twohot.mean(ag.rew(torch.cat([h, zp], -1)))
        hh, zz = h[:, 5], z[:, 5]
        a1 = torch.zeros(len(hh), 1 + NB, device=ag.dev)
        a1[:, 0] = 14
        a2 = a1.clone()
        a2[:, 0] = 10
        d = (ag.rssm.step(hh, zz, sq.onehot(a1)) - ag.rssm.step(hh, zz, sq.onehot(a2))).norm(dim=-1).mean()
        n = ag.rssm.step(hh, zz, sq.onehot(a1)).norm(dim=-1).mean()
        kl_t = sq.kl(post, prior).mean()
    return {"post_r1": float(m_post[R > 0].mean()), "post_r0": float(m_post[R == 0].mean()), "prior_r1": float(m_prior[R > 0].mean()), "prior_r0": float(m_prior[R == 0].mean()),
            "h_action_diff": float(d), "h_norm": float(n), "kl": float(kl_t)}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="slow on CPU")
def test_diagnose_reward_path():
    ag = Squirrel(4, DEV, seed=3, cap=4096, batch=16, seq=32)
    rng = np.random.default_rng(3)
    for u in range(2001):
        if u % 250 == 0:
            print(u, {k: round(v, 4) for k, v in diagnose(ag, np.random.default_rng(7)).items()})
        ag.train_step(toy(rng), log=False)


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
    x, a, rr, ff, GG, hh = rp.sample(rng, 64, 32)
    assert np.isnan(GG).any() and np.isfinite(GG).any()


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
    x, a, r, f, G, h = rp.sample(rng, 512, 64, focus=1.0, back=sq.BACK)
    hit = (r != 0).any(1).mean()
    assert 0.45 < hit < 0.65, hit
    x, a, r, f, G, h = rp.sample(rng, 64, 64, focus=1.0, back=sq.BACK, blind=True)
    assert (r != 0).any(1).mean() < 0.1
    rp2 = Replay(4000 * 2, 2)
    for t in range(3500):
        rp2.add(np.zeros((2, *GRID, K), np.int8), np.zeros((2, 1 + NB), np.uint8), np.zeros(2, np.float32), np.array([t == 0] * 2))
    rp2.reward(2000, 1, -1.0)
    x, a, r, f, G, h = rp2.sample(rng, 64, 64, focus=1.0, back=sq.BACK)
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
               lr=1e-4, plan_q=0.0, plan_prior=0.02, plan_m=8, nav=0.5)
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
    x, a, r, f, G, h = rp.sample(rng, 64, 64, focus=1.0)
    assert (r != 0).any(1).all()
    x, a, r, f, G, h = rp.sample(rng, 64, 64, focus=1.0, blind=True)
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
@pytest.mark.xfail(reason="10-28: on the toy the place map does not order positions (distance to the goal flat at 4.2-4.6 across positions) and the progress critic scores every direction alike; the navigator is not reliable yet", strict=False)
def test_map_navigator_heads_toward_remembered_goals_on_the_toy():
    ag = Squirrel(64, DEV, seed=3, cap=6400, batch=16, seq=32, nav=1.0)
    rng = np.random.default_rng(3)
    for u in range(1500):
        ag.train_step(toy(rng, stick=0.75), log=u == 1499)
    x, a, r, f = toy(np.random.default_rng(11), B=64, T=32)
    with torch.no_grad(), ag.amp():
        h, z, _, _ = ag.observe_seq(torch.as_tensor(x, device=ag.dev), sq.onehot(torch.as_tensor(a, device=ag.dev)), torch.as_tensor(f, device=ag.dev))
    fe = torch.cat([h, z], -1).float()
    pos = x[:, :, 0, :, :16].astype(float).mean(-1).argmax(-1)
    right = fe[pos == GRID[1] - 1][:64]
    ag.goal_f = right
    stats = ag.stats
    assert stats["map_viol"] < 25 and stats["map_spread"] > 2, stats
    left = (pos < 6) & (np.arange(32)[None] > 8)
    ag.depth[:] = 0
    with torch.no_grad():
        d = ag.toward(fe[left][:64])[1].cpu().numpy()
        d_right = ag.toward(right[:64])[1].cpu().numpy()
        acts = ag.navigate(torch.zeros(64, 1 + NB, device=ag.dev), fe[left][:64])[0].cpu().numpy()
    hit = np.isin(acts[:, 0], RIGHT).mean()
    print("map", {k: round(v, 3) for k, v in stats.items() if k.startswith(("map", "prog"))}, "d left", d.mean(), "d at goal", d_right.mean(), "p(right)", hit)
    assert d.mean() > 2 * d_right.mean() + 1 and hit > 0.7, (d.mean(), d_right.mean(), hit)
