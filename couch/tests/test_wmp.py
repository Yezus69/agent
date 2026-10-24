import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from couch.agent.crl import Source
from couch.agent.motor import DEATH, HIT, H, Chunks, Planner, Store
from couch.agent.scorer import COMMIT, GAMMA, PROP, ROW, WAIT, Scorer
from couch.agent.wm import CTX, FACT, KS, L, WM, Data, prep
from couch.agent.wmp import MIX, QK, SOURCES, Belief, Moments, Policy, cost, place, roll, tdlabels, tdloss, window

BUTTONS = ("A", "B", "Z", "C_LEFT", "C_RIGHT", "C_UP", "C_DOWN", "START")
N, R = 6, 520


def synth(root, seed=0, spots=False):
    rng = np.random.default_rng(seed)
    st = Store(root / "store", N, FACT)
    for t in range(R):
        pad = np.stack([rng.integers(0, 25, N)] + [rng.random(N) < 0.3 for _ in range(8)], 1)
        foot = np.concatenate([rng.uniform(0, 300, (N, 2)), rng.random((N, 1)) < 0.9, rng.random((N, 2)) * 0.5], 1)
        tok = rng.integers(-60, 60, (N, 15, 20, 64)).astype(np.int8)
        ev = np.where((t % 97 == 0) & (t > 0), HIT, 0) * np.ones(N, np.uint8)
        ev[t % N] |= DEATH if t == 333 else 0
        st.add(tok=tok, foot=foot, pad=pad, y=rng.normal(0, 9, (N, 4, 2)), flag=np.zeros(N), count=np.zeros((N, 4)), tick=np.full(N, t), ev=ev)
    st.close()
    json.dump({"hit": True, "death": True}, open(root / "store" / "ev.json", "w"))
    (root / "experiments.jsonl").write_text("".join(json.dumps({"kind": "forced", "env": b, "tick": t}) + "\n" for t in (200, 260, 410) for b in (0, 1, 4)))
    if spots:
        with open(root / "experiments.jsonl", "a") as fh:
            fh.write(json.dumps({"kind": "experiment_fired", "env": 2, "seen": 120, "id": "x", "tick": 120}) + "\n" + json.dumps({"kind": "effect", "env": 3, "seen": 99, "tick": 90, "tag": "program"}) + "\n")
            fh.write(json.dumps({"kind": "xp_skip", "env": 1, "tick": 150}) + "\n" + json.dumps({"kind": "experiment", "env": 5, "tick": 130}) + "\n")
        (root / "events.jsonl").write_text(json.dumps({"tick": 170, "env": 0, "kind": "effect", "seen": 175, "tag": "experiment"}) + "\n" + json.dumps({"tick": 171, "env": 0, "kind": "hit"}) + "\n")
        pl = np.zeros((R, N), ROW)
        pl["tick"] = np.arange(R)[:, None]
        pl["flag"][100:104, 1] = COMMIT
        pl["flag"][180:182, 4] = WAIT
        pl["flag"][150:160, 2] = PROP
        pl.tofile(root / "plan.bin")
    return root / "store"


def still_dyn():
    return SimpleNamespace(rollout=lambda tok3, prev, foot3, futs: foot3[:, -1, None, None, :2].expand(*futs.shape[:3], 2).clone())


def tiny(recur=0):
    torch.manual_seed(0)
    return WM(d=32, slots=4, layers=1, heads=2, recur=recur).eval(), Policy(FACT, d=32, w=32)


def test_td_target_equals_the_monte_carlo_value_on_two_chunks():
    e = np.zeros((L, 4), np.uint8)
    stop, seg = np.zeros(L, bool), np.zeros(L, np.int32)
    p, k = 40, 20
    e[p + k + H + 5, 0] = 1
    e[p + k + 3, 1] = 1
    r2, b2, m2, d2 = tdlabels(e, stop, seg, [p], ks=(k,), n=2)
    r1, b1, m1, d1 = tdlabels(e, stop, seg, [p], ks=(k,), n=1)
    rn, bn, mn, _ = tdlabels(e, stop, seg, [p + H], ks=(k,), n=1)
    assert d2.tolist() == [2 * H] and d1.tolist() == [H] and m2[0, 0] == m1[0, 0] == mn[0, 0] == 1
    assert np.isclose(r2[0, 0, 0], GAMMA ** (H + 5)) and np.isclose(r2[0, 0, 1], GAMMA ** 3) and (b2[0, 0, :2] == 0).all() and np.isclose(b2[0, 0, 2:], GAMMA ** (2 * H)).all()
    assert r1[0, 0, 0] == 0 and np.isclose(b1[0, 0, 0], GAMMA ** H) and np.isclose(rn[0, 0, 0], GAMMA ** 5) and bn[0, 0, 0] == 0
    assert np.isclose(r1[0, 0, 0] + b1[0, 0, 0] * rn[0, 0, 0], r2[0, 0, 0]) and np.isclose(r1[0, 0, 1], r2[0, 0, 1])
    stop[p + k + 10] = True
    r, b, m, _ = tdlabels(e, stop, seg, [p], ks=(k,), n=2)
    assert m[0, 0] == 1 and r[0, 0, 0] == 0 and np.isclose(r[0, 0, 1], GAMMA ** 3) and (b == 0).all()
    r, b, m, _ = tdlabels(e, stop, seg, [p + 15], ks=(k,), n=2)
    assert m[0, 0] == 0
    _, _, m, d = tdlabels(e, np.zeros(L, bool), seg, [CTX - 1, CTX - 11], ks=(k,), n=2)
    assert d.tolist() == [0, 10] and m[:, 0].tolist() == [0, 1]


def test_value_propagates_back_across_three_chunks():
    e = np.zeros((L, 4), np.uint8)
    stop, seg = np.zeros(L, bool), np.zeros(L, np.int32)
    pos, k = np.array([30, 50, 70, 90]), 20
    e[115, 1] = 1
    r, b, m, d = tdlabels(e, stop, seg, pos, ks=(k,), n=1)
    assert (d == H).all() and (r[:3] == 0).all() and np.isclose(r[3, 0, 1], GAMMA ** 5) and np.isclose(b[:3, 0, 1], GAMMA ** H).all() and b[3, 0, 1] == 0
    idx = {int(x): i for i, x in enumerate(np.r_[pos, pos[-1] + H])}
    phi = lambda x: torch.eye(8)[[idx[int(v)] for v in x]][:, None]
    torch.manual_seed(0)
    critic = Policy(FACT, d=4, w=32).critic
    opt = torch.optim.Adam(critic.parameters(), 1e-2)
    R, B, M = (torch.from_numpy(x) for x in (r, b, np.broadcast_to(m[..., None], r.shape).copy()))
    for _ in range(1500):
        loss, q, y = tdloss(critic, phi(pos), phi(pos + d), R, B, M)
        opt.zero_grad()
        loss.backward()
        opt.step()
    v = torch.sigmoid(critic(phi(pos))[:, 0, 1]).detach().numpy()
    assert np.allclose(v, GAMMA ** (5 + H * np.arange(3, -1, -1)), atol=0.02) and v[0] > 0.6


def test_actor_shapes_sample_logp_and_save(tmp_path):
    wm, pol = tiny()
    s, g, prev = torch.randn(3, 64), torch.randn(3, 5), torch.zeros(3, 9, dtype=torch.long)
    x = pol.actor.sample(s, g, prev, 7, torch.Generator().manual_seed(1))
    assert x.shape == (3, 7, H, 9) and x[..., 0].max() < 25 and x[..., 1:].max() <= 1 and x.min() >= 0
    lp, ent = pol.actor.logp(s, g, prev, x)
    assert lp.shape == (3, 7) and torch.allclose(lp, torch.full_like(lp, H * (np.log(1 / 25) + 8 * np.log(0.5))), atol=1e-4) and (ent > 0).all()
    tgt = x[:, :1]
    opt = torch.optim.Adam(pol.actor.parameters(), 1e-2)
    for _ in range(300):
        loss = -pol.actor.logp(s, g, prev, tgt)[0].mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    y = pol.actor.sample(s, g, prev, 32, torch.Generator().manual_seed(2), temp=0.3)
    assert (y == tgt).all(-1).float().mean() > 0.9
    pol.p_dh, pol.events, pol.wm_path, pol.step = 0.3, [1, 2, 0, 0], "x.pt", 9
    pol.save(tmp_path / "p.pt")
    q = Policy.load(tmp_path / "p.pt")
    assert q.p_dh == 0.3 and q.events == [1, 2, 0, 0] and q.wm_path == "x.pt" and q.step == 9 and torch.equal(q.actor.out.weight, pol.actor.out.weight)


@pytest.mark.parametrize("recur", [0, 1])
def test_roll_matches_the_world_model_heads_and_cost_shapes(tmp_path, recur):
    root = synth(tmp_path / "r")
    s = prep(Source(root))
    wm, pol = tiny(recur)
    torch.nn.init.normal_(wm.rd.weight, std=0.05)
    rows = [window(s, b, 30 + b, np.array([40, 149])) for b in range(2)]
    bt = {k: torch.from_numpy(np.stack([r[k] for r in rows])) for k in rows[0]}
    with torch.no_grad():
        o = wm(bt)
        mem, fut = wm.state(bt)
        hz, fo, out = roll(wm, mem.flatten(0, 1), fut.flatten(0, 1)[:, None], list(KS))
        cut = roll(wm, torch.cat([mem[:, :, :-1], torch.zeros_like(mem[:, :, -1:])], 2).flatten(0, 1), fut.flatten(0, 1)[:, None], list(KS))[1]
    assert mem.shape[2] == 6 + recur and not torch.allclose(cut, fo, atol=1e-4) and hz.shape == (4, 1, len(KS), 64) and fo.shape == (2, 4, 1, len(KS), 5)
    assert torch.allclose(fo[:, :, 0].permute(1, 0, 2, 3), o["foot"].flatten(0, 1), atol=1e-5) and torch.allclose(out[:, :, 0].permute(1, 0, 2, 3), o["out"].flatten(0, 1), atol=1e-5)
    cand = torch.randint(0, 2, (4, 5, H, 9))
    cand[..., 0] = torch.randint(0, 25, (4, 5, H))
    P = torch.tensor([[1800.0, 540.0, -540.0, -300.0]]).expand(4, -1)
    foot0, goal = torch.full((4, 2), 100.0), torch.full((4, 2), 150.0)
    anchor_xy = foot0[:, None, None].expand(4, 5, H, 2)
    with torch.no_grad():
        c, info = cost(wm, pol, mem.flatten(0, 1), cand, foot0, goal, torch.ones(4), P, anchor_xy=anchor_xy)
        c0, _ = cost(wm, pol, mem.flatten(0, 1), cand, foot0, goal, torch.zeros(4), P * 0, beta=0.0)
        dl = torch.tensor([[0, 5, 10, 50, 30]]).expand(4, -1)
        kend = torch.tensor([20, 30, 30, 100, 50])[None].expand(4, -1)
        pads = place(cand, dl, 100, FACT)
        cd, _ = cost(wm, pol, mem.flatten(0, 1), pads, foot0, goal, torch.ones(4), P, kend, anchor_xy=foot0[:, None, None].expand(4, 5, 100, 2))
    assert c.shape == (4, 5) and torch.isfinite(c).all() and (c0.abs() < 1e-6).all() and info["p"].shape == (4, 5, 4) and cd.shape == (4, 5) and torch.isfinite(cd).all()
    torch.nn.init.normal_(pol.critic[-1].weight, std=1.0)
    with torch.no_grad():
        cr, ir = cost(wm, pol, mem.flatten(0, 1), cand, foot0, goal, torch.ones(4), P, ref=2, anchor_xy=anchor_xy)
        cn, iq = cost(wm, pol, mem.flatten(0, 1), cand, foot0, goal, torch.ones(4), P, anchor_xy=anchor_xy)
    assert torch.equal(ir["q"][..., :2], iq["q"][..., :2]) and (ir["q"][..., 2:] <= ir["q"][:, 2:3, 2:]).all() and torch.equal(ir["q"][:, 2], iq["q"][:, 2])
    assert (cr >= cn - 1e-4).all() and (cr > cn + 1e-3).any() and torch.allclose(cr[:, 2], cn[:, 2])
    assert pads.shape == (4, 5, 100, 9) and torch.equal(pads[:, 1, 5:25], cand[:, 1]) and (pads[:, 1, :5, 0] == 12).all() and (pads[:, 1, 25:, 1:] == 0).all() and torch.equal(pads[:, 0, :H], cand[:, 0])


def test_moments_sample_before_events_at_experiments_thinker_spots_and_flags_in_the_stated_shares(tmp_path):
    for i in range(2):
        synth(tmp_path / f"r{i}", seed=i, spots=True)
    d = Data([tmp_path / f"r{i}" / "store" for i in range(2)], A=3, threads=2)
    mo = Moments(d, A=3, seed=0, threads=2)
    info = mo.info()
    assert info["counts"]["event"] > 0 and info["counts"]["forced"] == 2 * 3 and info["counts"]["thinker"] == 2 * 3 and info["counts"]["flag"] == 2 * 2 and info["mix"] == dict(zip(SOURCES, MIX))
    assert all(abs(info["drawn"][k] - v) < 0.04 for k, v in info["mix"].items())
    assert sorted(map(tuple, mo.th[0].tolist())) == [(90, 3), (120, 2), (170, 0)] and sorted(map(tuple, mo.fl[0].tolist())) == [(100, 1), (180, 4)]
    rng = np.random.default_rng(0)
    kinds = np.zeros(len(SOURCES))
    for _ in range(3000):
        kind, s, b, w0, pos = mo.draw(rng)
        kinds[kind] += 1
        assert b in s.bodies and d.valid(s, b, w0) and len(pos) == 3 and pos.min() >= 20 and pos.max() < CTX
        t = w0 + pos
        if kind == 0:
            r = np.flatnonzero(s.evs[:, b].any(-1))
            assert any(((r - x >= 1) & (r - x <= CTX)).any() for x in t)
        if kind == 1:
            assert any(x in set(s.fx[s.fx[:, 1] == b, 0].tolist()) for x in t)
        if kind in (2, 3):
            r = (mo.th if kind == 2 else mo.fl)[d.src.index(s)]
            r = r[r[:, 1] == b, 0]
            assert any(((r - x >= 0) & (r - x <= H)).any() for x in t)
    assert np.abs(kinds / kinds.sum() - np.array(MIX)).max() < 0.03
    m2 = Moments(Data([tmp_path / "r0" / "store"], A=3, threads=2), mix=(0.5, 0.0, 0.5, 0.0, 0.0), A=3, threads=2)
    dr = m2.info()["drawn"]
    assert abs(dr["thinker"] - 0.5) < 0.04 and dr["forced"] == dr["flag"] == 0 and dr["uniform"] < 0.01


@pytest.mark.parametrize("recur", [0, 1])
def test_the_trainer_learns_the_td_critic_and_curiosity_zero_is_bitwise_unchanged(tmp_path, recur):
    for i in range(2):
        synth(tmp_path / f"r{i}", seed=i)
    d = Data([tmp_path / f"r{i}" / "store" for i in range(2)], A=3, threads=2)
    mo = Moments(d, A=3, seed=0, threads=2)
    assert mo.info()["counts"]["thinker"] == 0 and mo.mix[2] == 0 and mo.mix[3] == 0
    bt = mo.batch(4)
    assert bt["tok"].shape == (4, CTX, 15, 20, 64) and bt["qy"].shape == (4, 3, len(QK), 4) and bt["pad"].shape == (4, L + 1, 9)
    spec = importlib.util.spec_from_file_location("wm_policy", Path(__file__).resolve().parents[2] / "scripts/wm_policy.py")
    wp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wp)
    wm, pol = tiny(recur)
    for p in wm.parameters():
        p.requires_grad_(False)
    pol.p_dh, pol.p_md, pol.t_ms, pol.events = 0.3, 0.1, None, [1, 5, 0, 0]
    a = SimpleNamespace(samples=6, random=2, temp=1.0, tcost=3.0, beta=1.0, tau=0.5)
    torch.nn.init.normal_(pol.actor.out.weight, std=0.05)
    opt = torch.optim.Adam(pol.parameters(), 3e-3)
    from couch.agent.scorer import PX, price
    P = torch.as_tensor(price(pol, np.full(12, PX * 60.0, np.float32)))
    chunks, rng, hist = Chunks(1, FACT, 0), np.random.default_rng(1), []
    fixed = mo.batch(4)
    assert fixed["qb"].shape == fixed["qy"].shape == (4, 3, len(QK), 4) and fixed["qd"].shape == (4, 3) and (fixed["qd"] <= 2 * H).all() and (fixed["qb"] > 0).any()
    run = lambda a, seed: (torch.manual_seed(seed), wp.step_losses(wm, pol, fixed, a, np.random.default_rng(seed), Chunks(1, FACT, seed), P, torch.device("cpu"), dyn=still_dyn()))[1]
    with torch.no_grad():
        l0, m0 = run(a, 3)
        l1, m1 = run(SimpleNamespace(**vars(a), curiosity=0.0), 3)
        l2, m2 = run(SimpleNamespace(**vars(a), curiosity=1.0), 3)
    assert all(torch.equal(l0[k], l1[k]) for k in l0) and m0 == m1 and torch.equal(l0["q"], l2["q"]) and l2["im"] != l0["im"] and m2["cur_actor"] > 0 and np.isfinite(m2["cur_logged"])
    for _ in range(40):
        l, met = wp.step_losses(wm, pol, fixed, a, rng, chunks, P, torch.device("cpu"), dyn=still_dyn())
        loss = l["im"] + 0.5 * l["bc"] + l["q"]
        opt.zero_grad()
        loss.backward()
        opt.step()
        hist.append((float(l["bc"]), float(l["q"])))
    assert all(np.isfinite(met[k]) for k in met) and hist[-1][0] < hist[0][0] and hist[-1][1] < hist[0][1]
    assert met["press"] > 0 and met["cells"] > 1 and 0 < met["boot"] <= 1 and met["y_hit"] > 0


def test_curiosity_zero_cost_is_bitwise_the_old_cost_and_the_bonus_is_safe_disagreement(tmp_path):
    root = synth(tmp_path / "r")
    s = prep(Source(root))
    wm, pol = tiny()
    torch.nn.init.normal_(wm.rd.weight, std=0.05)
    for f in list(wm.footh) + list(wm.outh):
        torch.nn.init.normal_(f[-1].weight, std=0.5)
    rows = [window(s, b, 30 + b, np.array([40, 149])) for b in range(2)]
    bt = {k: torch.from_numpy(np.stack([r[k] for r in rows])) for k in rows[0]}
    cand = torch.randint(0, 2, (4, 5, H, 9))
    cand[..., 0] = torch.randint(0, 25, (4, 5, H))
    P = torch.tensor([[1800.0, 540.0, -540.0, -300.0]]).expand(4, -1)
    foot0, goal = torch.full((4, 2), 100.0), torch.full((4, 2), 150.0)
    anchor_xy = foot0[:, None, None].expand(4, 5, H, 2)
    with torch.no_grad():
        mem = wm.state(bt)[0].flatten(0, 1)
        c, i = cost(wm, pol, mem, cand, foot0, goal, torch.ones(4), P, anchor_xy=anchor_xy)
        c0, i0 = cost(wm, pol, mem, cand, foot0, goal, torch.ones(4), P, curiosity=0.0, anchor_xy=anchor_xy)
        c1, i1 = cost(wm, pol, mem, cand, foot0, goal, torch.ones(4), P, curiosity=2.0, anchor_xy=anchor_xy)
    assert torch.equal(c, c0) and "cur" not in i0 and (i1["cur"] > 0).all() and torch.allclose(c1, c - 2.0 * i1["cur"])
    w, fe = i1["w"], i1["fe"]
    u = (fe[0] - fe[1]).norm(dim=-1) + (P.abs()[:, None] * (w[0] - w[1]).abs()).sum(-1)
    assert torch.allclose(i1["cur"], u * torch.minimum((1 - w[0, ..., 0]) * (1 - w[0, ..., 1]), (1 - w[1, ..., 0]) * (1 - w[1, ..., 1])))


@pytest.mark.parametrize("recur", [0, 1])
def test_belief_ring_marks_and_current_frame(recur):
    wm, _ = tiny(recur)
    b = Belief(3, FACT, torch.device("cpu"), ctx=CTX)
    tok = lambda v: torch.full((3, 15, 20, 64), v, dtype=torch.int8)
    foot = torch.tensor([[100.0, 100.0, 1.0, 1.0, 0.0]]).expand(3, -1)
    pads = np.zeros((3, 9), np.int64)
    for t in range(5):
        pads[:, 0] = t
        b.mark(1, 0, HIT)
        b.push(tok(t), foot, pads)
    b.mark(2, 2, DEATH)
    b.mark(0, 1, 1, "ms")
    o = b.order()
    assert b.len == 5 and b.tok[0, o[-1], 0, 0, 0] == 4 and b.tok[0, o[0], 0, 0, 0] == 0 and b.pad[0, o[-1], 0] == 3 and (b.ev[1, o[-5:], 0] == 1).all()
    assert b.ev[2, o[-2], 1] == 1 and b.ev[2, o[-1], 1] == 0 and b.ev[0, o[-1], 3] == 1
    m = b.mem(wm, [0, 2], tok(9)[:2], foot[:2])
    oo = o[1:]
    x = wm.encode(torch.cat([b.tok[[0, 2]][:, oo], tok(9)[:2, None]], 1), torch.cat([b.pad[[0, 2]][:, oo], b.last[[0, 2], None]], 1), torch.cat([b.foot[[0, 2]][:, oo], foot[:2, None]], 1),
                  torch.cat([b.ev[[0, 2]][:, oo], b.now[[0, 2], None]], 1), torch.cat([b.ent[[0, 2]][:, oo], torch.zeros(2, 1, 8, 11)], 1))[:, -1]
    assert m.shape == (2, 6 + recur, 32) and torch.allclose(m, x, atol=1e-5) and b.last[0, 0] == 4


@pytest.mark.parametrize("recur", [0, 1])
def test_world_model_arm_proposes_flags_prop_replays_exactly_and_holds(tmp_path, recur):
    torch.manual_seed(0)
    n, S, K = 4, 96, 8
    wm, pol = tiny(recur)
    pol.p_dh, pol.p_md, pol.t_ms, pol.events = 0.3, 0.1, None, [1, 5, 0, 0]
    pol.save(tmp_path / "wmp.pt")
    sc = Scorer(n, FACT, BUTTONS, ("A", "B", "Z"), tmp_path, seed=5, xp=0.0, prop=K, wm=wm, wpol=pol, wpath=tmp_path / "wmp.pt", warm=np.arange(n) % 2 == 0, timing=("M",))
    assert sc.arm == ["M", "C", "M", "C"] and json.load(open(tmp_path / "crl_arms.json"))["envs"] == {"C": [1, 3], "M": [0, 2]}
    plan = Planner(n, Chunks(n, FACT, 5), S)
    plan.score = sc
    foot = torch.zeros(n, 3, 5)
    foot[..., 0], foot[..., 1], foot[..., 2], foot[..., 3] = 160.0, 120.0, 1.0, 1.0
    goals = torch.tensor([160.0, 60.0]).expand(n, 2).clone()
    prev = torch.zeros(n, 2, len(FACT), dtype=torch.long)
    allow = np.ones((n, len(BUTTONS)), bool)
    dyn = SimpleNamespace(rollout=lambda tok3, prev, foot3, futs, support=False: foot3[:, -1, None, None, :2].expand(*futs.shape[:3], 2).clone())
    sent, toks = [], []
    for k in range(12):
        tok = torch.randint(-60, 60, (n, 3, 15, 20, 64), dtype=torch.int8)
        out = plan(dyn, list(range(n)), tok, prev, foot, goals, allow=allow)
        sc.mark(1, 0, HIT)
        sc.step(k, tok, prev, foot, out, np.zeros(n, bool), np.zeros(n, bool))
        sent.append(out)
    rows = np.fromfile(tmp_path / "plan.bin", ROW).reshape(-1, n)
    assert (rows["flag"][:, [0, 2]] & PROP).all() and not (rows["flag"][:, [1, 3]] & PROP).any()
    assert sc.stats["wm_plans"] == 24 and sc.stats["wm_props"] == 24 and sc.stats["timing_plans"] > 0
    if (tmp_path / "prop.bin").exists():
        for r in np.fromfile(tmp_path / "prop.bin", sc.prow):
            assert r["i"] in (0, 2) and S - 1 - K <= r["pick"] < S - 1 and (r["chunk"][0] == sent[r["tick"]][r["i"]]).all()
    for k in range(12):
        for i in range(n):
            f = sc.regen(plan.chunks, rows[k, i], i, S, plan.stops, "cpu")
            assert int(sc.check(f)[0]) == int(rows[k, i]["sum"])
    tb = np.fromfile(tmp_path / "timing.bin", np.dtype([("tick", "<i4"), ("i", "<i2"), ("d", "u1"), ("hold", "u1"), ("gain", "<f4")]))
    assert len(tb) > 0 and set(tb["i"].tolist()) <= {0, 2}
    assert ((rows["flag"] & WAIT) > 0).sum() == sc.stats["timing_wait_ticks"]
    assert sc.wmp.len == 12 and (sc.wmp.ev[1, sc.wmp.order()[-12:], 0] == 1).all()


@pytest.mark.parametrize("recur", [0, 1])
def test_drive_plays_the_world_model_arm_end_to_end(monkeypatch, tmp_path, recur):
    import couch.tests.test_play_post as pp
    from couch.agent import play
    monkeypatch.setattr(play, "Eyes", pp.Eyes)
    wm, pol = tiny(recur)
    pol.p_dh, pol.p_md, pol.t_ms, pol.events = 0.3, 0.1, None, [1, 5, 0, 0]
    pol.save(tmp_path / "wmp.pt")
    sc = Scorer(2, FACT, BUTTONS, ("A", "B", "Z"), tmp_path, seed=1, xp=0.0, prop=8, wm=wm, wpol=pol, wpath=tmp_path / "wmp.pt", warm=np.array([True, False]), timing=("M",))

    class Dyn(pp.Dyn):
        def rollout(self, tok3, prev, foot3, futs, support=False):
            return foot3[:, -1, None, None, :2].expand(*futs.shape[:3], 2).clone()

    th = pp.Thinker(2, {0: [(0, "ask"), (1, "ask")], 3: [(0, pp.go(220, ["the hill"])), (1, pp.go(220, ["the hill"]))]}, [])
    env = pp.Env(tmp_path, 2, 40)
    play.drive(env, tmp_path, 5, pp.Tokens(), pp.Foot(), pp.Flow(), Dyn(), th, ground=pp.Ground(2, {}), fast=2, device="cpu", film=0, crl=sc, samples=64)
    rows = np.fromfile(tmp_path / "plan.bin", ROW).reshape(-1, 2)
    planned = rows["i"] >= 0
    assert planned[:, 0].sum() > 10 and sc.stats["wm_plans"] == planned[:, 0].sum() and sc.stats["wm_props"] == planned[:, 0].sum()
    assert ((rows["flag"][planned[:, 0], 0] & PROP) > 0).all() and not (rows["flag"][:, 1] & PROP).any() and sc.wmp.len == len(rows)
    log = [json.loads(x) for x in open(tmp_path / "experiments.jsonl")]
    assert log[0]["kind"] == "wm" and log[0]["bodies"] == [0]


def test_a_placed_hold_pays_its_ticks_in_the_goal_cost_and_not_in_the_harm():
    wm, pol = tiny()
    torch.manual_seed(1)
    mem, cand = torch.randn(2, 6, 32), torch.randint(0, 2, (2, 1, H, 9))
    cand[..., 0] = torch.randint(0, 25, (2, 1, H))
    pads = place(cand.expand(-1, 2, -1, -1), torch.tensor([[30, 30]]).expand(2, -1), 50, FACT)
    P, f, g = torch.tensor([[1800.0, 540.0, -540.0, 0.0]]).expand(2, -1), torch.full((2, 2), 100.0), torch.full((2, 2), 150.0)
    with torch.no_grad():
        c, _ = cost(wm, pol, mem, pads, f, g, torch.ones(2), P, 50, 3.0, dl=torch.tensor([[0, 30]]), anchor_xy=f[:, None, None].expand(2, 2, 50, 2))
        h, _ = cost(wm, pol, mem, pads, f, g, torch.zeros(2), P, 50, 3.0, dl=torch.tensor([[0, 30]]))
    assert torch.allclose(c[:, 1] - c[:, 0], torch.tensor(90.0)) and torch.equal(h[:, 0], h[:, 1])
