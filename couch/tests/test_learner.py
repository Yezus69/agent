import json

import numpy as np
import torch
import torch.nn.functional as F

from couch.agent.archive import Archive
from couch.agent.learn import Learner, calibrate, load
from couch.agent.policy import PRIOR, Pad, Policy, cem, explore
from couch.agent.wm import EV, FACT, NEUTRAL, TICK, Feed, Model, SIGReg, blocks, events

TINY = {"d": 32, "depth": 2, "heads": 2, "dh": 16, "hid": 64, "span": 40, "ctx": 30}


def pads(B, T, g=None):
    return torch.stack([torch.randint(0, 25, (B, T), generator=g), *[torch.randint(0, 2, (B, T), generator=g) for _ in range(8)]], -1)


def toks(B, T, g=None):
    return torch.randint(-127, 128, (B, T, 15, 20, 64), dtype=torch.int8, generator=g)


def store(root, n=3, R=60):
    root.mkdir(parents=True, exist_ok=True)
    json.dump({"n": n, "factors": list(FACT), "stride": 1}, open(root / "meta.json", "w"))
    rng = np.random.default_rng(0)
    tok = rng.integers(-127, 128, (R, n, 15, 20, 64), dtype=np.int8)
    tok[..., 0, 0, 0] = np.arange(R)[:, None] % 100
    tok.tofile(root / "tok.bin")
    np.stack([rng.integers(0, 25, (R, n)), *[rng.integers(0, 2, (R, n)) for _ in range(8)]], -1).astype(np.int8).tofile(root / "pad.bin")
    np.repeat(np.arange(R, dtype=np.int64)[:, None], n, 1).tofile(root / "tick.bin")
    np.zeros((R, n), np.uint8).tofile(root / "flag.bin")
    return root


def randomize(m):
    for l in m.layers:
        torch.nn.init.normal_(l.ada[-1].weight, std=0.05)
    torch.nn.init.normal_(m.pproj[-1].weight, std=0.05)


def test_loss_shapes_and_backward():
    for k in (1, 5):
        m = Model(block=k, **TINY)
        o = m.loss(toks(2, 30), pads(2, 30))
        assert all(torch.isfinite(v) for v in o.values())
        o["loss"].backward()
        assert m.enc[0].weight.grad.abs().sum() > 0 and m.idm[0].weight.grad.abs().sum() > 0
        z = m.encode(toks(2, 4))
        assert z.shape == (2, 4, 32)
        assert m.predict(z, blocks(pads(2, 4 * k), k)).shape == (2, 4, 32)
        assert m.inverse(z[:, :1], z[:, 1:2]).shape == (2, 1, m.m * k, TICK)


def test_prediction_starts_at_persistence():
    m = Model(**TINY).eval()
    z = torch.randn(2, 6, 32)
    assert torch.allclose(m.predict(z, blocks(pads(2, 6), 1)), z)


def test_cached_rollout_matches_full_forward():
    torch.manual_seed(0)
    for k in (1, 5):
        m = Model(block=k, **TINY).eval()
        randomize(m)
        z, a = torch.randn(2, 6, 32), blocks(pads(2, 9 * k), k)
        r = m.rollout(z, a[:, :6], a[:, 5:8])
        assert torch.allclose(r[:, 0], m.predict(z, a[:, :6])[:, -1], atol=1e-5)
        z2 = torch.cat([z, r[:, :1]], 1)
        assert torch.allclose(r[:, 1], m.predict(z2, torch.cat([a[:, :5], a[:, 5:7]], 1))[:, -1], atol=1e-5)
        z3 = torch.cat([z2, r[:, 1:2]], 1)
        assert torch.allclose(r[:, 2], m.predict(z3, torch.cat([a[:, :5], a[:, 5:8]], 1))[:, -1], atol=1e-5)


def test_inverse_targets_are_the_executed_pads_between_the_pair():
    p = torch.zeros(1, 20, 9, dtype=torch.long)
    p[0, :, 0] = torch.arange(20)
    m1, m5 = Model(block=1, idm=5, **TINY), Model(block=5, idm=5, **TINY)
    t1 = m1.targets(p, 15)
    assert t1.shape == (1, 15, 5, 9) and t1[0, 3, :, 0].tolist() == [3, 4, 5, 6, 7]
    t5 = m5.targets(p, 3)
    assert t5.shape == (1, 3, 5, 9) and t5[0, 2, :, 0].tolist() == [10, 11, 12, 13, 14]


def test_sigreg_penalises_collapse():
    s = SIGReg()
    g = torch.randn(8, 128, 32)
    assert s(g) * 5 < s(0.05 * torch.randn(8, 128, 32) + 1.0)


def test_pad_distribution_and_explore():
    lg = torch.randn(4, TICK)
    d = Pad(lg)
    a = d.sample()
    assert a.shape == (4, 9) and (a[:, 0] < 25).all() and ((a[:, 1:] == 0) | (a[:, 1:] == 1)).all()
    ps, pb = lg[:, :25].softmax(-1), torch.sigmoid(lg[:, 25:])
    man = ps.gather(1, a[:, :1]).squeeze(1).log() + torch.where(a[:, 1:] > 0, pb, 1 - pb).log().sum(1)
    assert torch.allclose(d.log_prob(a), man, atol=1e-5)
    e = explore(d, torch.tensor([True, False, True, False]))
    assert torch.allclose(e.probs[0], PRIOR) and torch.allclose(e.probs[1], d.probs[1])


class Toy:
    def prefix(self, z, a):
        return None

    def imagine(self, z, a, plan, kv=None):
        return plan[..., :25].cumsum(2)


def test_cem_finds_the_planted_best_action():
    g = torch.Generator().manual_seed(0)
    K = 4
    goal = K * F.one_hot(torch.tensor([7, 19]), 25).float()
    best, probs, cost = cem(Toy(), torch.zeros(2, 3, 25), torch.zeros(2, 3, TICK), goal, K, 1, S=200, E=20, iters=6, gen=g)
    assert best.shape == (2, K, 9)
    assert (best[0, :, 0] == 7).all() and (best[1, :, 0] == 19).all()
    assert probs[0, 7] > 0.9 and probs[1, 19] > 0.9 and torch.allclose(cost, torch.zeros(2), atol=1e-4)


def test_policy_distills_planted_targets():
    torch.manual_seed(0)
    lr = Learner(Model(**TINY), device="cpu", policy=Policy(32, 1))
    g = torch.randn(64, 32)
    plan = torch.zeros(64, 1, 9, dtype=torch.long)
    plan[:, 0, 0] = (g[:, 0] > 0).long() * 7 + 3
    plan[:, 0, 1] = (g[:, 1] > 0).long()
    z, left = torch.randn(64, 32), torch.full((64,), 20)
    for _ in range(300):
        lr.distill(z, g, left, plan)
    m = Pad(lr.policy(z, g, left)[:, 0]).mode()
    assert (m[:, 0] == plan[:, 0, 0]).float().mean() > 0.95 and (m[:, 1] == plan[:, 0, 1]).float().mean() > 0.95


def feed(root, hist=6, seed=0, held=lambda r, b: b == 2):
    return Feed(Archive([root], settle=0, seed=seed, held=held), hist, threads=4)


def test_feed_windows_never_cross_a_cut_or_the_split(tmp_path):
    root = store(tmp_path / "s", R=60)
    ticks = np.repeat(np.arange(60, dtype=np.int64)[:, None], 3, 1)
    ticks[30:] += 5
    ticks.tofile(root / "tick.bin")
    d = feed(root)
    for _ in range(20):
        bt = d.sample(4, 6)
        assert (bt["key"][:, 2] != 2).all()
        t0 = bt["tokens"][:, :, 0, 0, 0].long()
        assert bt["tokens"].shape == (4, 12, 15, 20, 64) and bt["pad"].shape == (4, 12, 9)
        assert ((t0[:, -1] < 30) | (t0[:, 0] >= 30)).all()
        assert (t0[:, 1:] - t0[:, :-1] == 1).all()
        assert torch.equal(bt["pad"], torch.from_numpy(np.stack([np.fromfile(root / "pad.bin", np.int8).reshape(60, 3, 9)[k[1]:k[1] + 12, k[2]] for k in bt["key"].numpy()]).astype(np.int64)))
    assert d.cursor == 80
    assert (d.sample(2, 6, split="held")["key"][:, 2] == 2).all()


def test_save_resume_identical(tmp_path):
    torch.manual_seed(0)
    d = feed(store(tmp_path / "s", R=80), hist=20, seed=2)
    lr = Learner(Model(**TINY), d, "cpu", batch=2, seq=10, warm=1)
    for _ in range(2):
        lr.update(d.sample(2, 10))
    lr.save(tmp_path / "c.pt")
    lr2 = Learner.build(torch.load(tmp_path / "c.pt", weights_only=False), feed(tmp_path / "s", hist=20, seed=7), "cpu", batch=2, seq=10, warm=1)
    assert lr2.n == 2 and lr2.sampler.cursor == d.cursor
    assert torch.equal(lr2.sampler.sample(2, 10)["key"], d.sample(2, 10)["key"])
    bt = d.sample(2, 10)
    lr.model.eval(), lr2.model.eval()
    with torch.no_grad():
        assert torch.equal(lr.model.encode(bt["tokens"]), lr2.model.encode(bt["tokens"]))
    lr.model.train(), lr2.model.train()
    torch.manual_seed(5)
    lr.update(bt)
    torch.manual_seed(5)
    lr2.update(bt)
    for a, b in zip(lr.model.parameters(), lr2.model.parameters()):
        assert torch.equal(a, b)
    assert torch.equal(lr.prior, lr2.prior)


def test_agent_facade(tmp_path):
    torch.manual_seed(0)
    ag = load("init", 3, FACT, "cpu", plan=False, **TINY)
    assert ag.level > 1
    tok, thumb, hud = toks(1, 3)[0], torch.zeros(3, 72, 96, 3, dtype=torch.uint8), torch.full((3, 4), -1, dtype=torch.int16)
    first = torch.tensor([True, True, True])
    for i in range(3):
        h, z = ag.observe(tok, thumb, hud, pads(3, 1)[:, 0], first)
        first = torch.tensor([False, i == 1, False])
    assert z.shape == (3, 32) and h["len"].tolist() == [3, 1, 3] and (h["a"][1, -1] == torch.tensor(NEUTRAL)).all()
    err = ag.err
    assert abs(ag.stats()["err_mean"] - float(np.nanmean(err))) < 1e-4 and ag.moment == tuple(range(-24, 1))
    assert err.shape == (3,) and err.dtype == np.float32 and np.isnan(err[1]) and np.isfinite(err[[0, 2]]).all()
    ag2 = load("init", 1, FACT, "cpu", plan=False, **TINY)
    ag2.observe(tok[:1], thumb[:1], hud[:1], pads(1, 1)[:, 0], torch.tensor([True]))
    assert np.isnan(ag2.err).all() and ag2.stats()["err_mean"] is None
    g = ag.encode_goal(tok[:2], thumb[:2], hud[:2])
    m = ag.encode_goal(toks(2, 5))
    assert g.shape == (2, 16) and m.shape == (2, 16)
    goal = torch.cat([g, torch.zeros(1, 16)])
    d = ag.act(h, z, goal, torch.tensor([20, 50, 0]))
    a = d.sample()
    assert a.shape == (3, 9) and d.log_prob(a).shape == (3,) and d.probs[2, :25].max() == 1 and ag.xp.tolist() == [False, False, True]
    assert torch.equal(d.probs[0], torch.cat([F.one_hot(torch.tensor(12), 25).float(), torch.zeros(8)])) and torch.equal(a[0], torch.tensor(NEUTRAL))
    p = ag.hit(h, z, goal)
    assert p.shape == (3,) and ((p > 0) & (p < 1)).all()
    ag.save(tmp_path / "a.pt")
    ag2 = load(tmp_path / "a.pt", 3, FACT, "cpu", plan=False)
    assert torch.allclose(ag2.act(h, z, goal, torch.tensor([20, 50, 0])).probs[:2], d.probs[:2])
    json.dumps(ag.stats())
    with ag.lock:
        ag.observe(tok, thumb, hud, pads(3, 1)[:, 0], torch.zeros(3, dtype=torch.bool))


def test_planner_thread_feeds_act_without_blocking():
    torch.manual_seed(0)
    ag = load("init", 2, FACT, "cpu", horizon=4, hz=50.0, search=(8, 2, 1), **TINY)
    tok, thumb, hud = toks(1, 2)[0], torch.zeros(2, 72, 96, 3, dtype=torch.uint8), torch.full((2, 4), -1, dtype=torch.int16)
    first = torch.ones(2, dtype=torch.bool)
    for _ in range(3):
        h, z = ag.observe(tok, thumb, hud, pads(2, 1)[:, 0], first)
        first[:] = False
    goal = ag.encode_goal(tok)
    d = ag.act(h, z, goal, torch.tensor([30, 0]))
    import time
    for _ in range(400):
        if ag.stats()["plans"] > 0:
            break
        time.sleep(0.01)
    st = ag.stats()
    ag.stop()
    h, z = ag.observe(tok, thumb, hud, d.sample(), first)
    d = ag.act(h, z, goal, torch.tensor([30, 0]))
    assert st["plans"] > 0 and st["planning"] and st["plan_age_p50"] is not None and "plan_error" not in st
    assert d.probs[0].max() == 1 and torch.equal(d.sample()[0], ag.plans[0, (ag.tick - ag.ptick)[0]]) and d.probs[1, :25].max() == 1 and ag.xp.tolist() == [False, True]
    json.dumps(st)


def test_hit_calibration_on_held_bodies(tmp_path):
    d = feed(store(tmp_path / "s", R=120), hist=20, held=lambda r, b: b >= 1)
    hp = calibrate(Model(**TINY), d, n=32)
    assert set(hp) >= {"a", "b", "level", "tau", "same_moment_rate", "separable"} and (hp["level"] == 0.5) == hp["separable"]


def test_learner_thread_trains_and_swaps(tmp_path):
    d = feed(store(tmp_path / "s", R=80), hist=20, seed=3)
    ag = load("init", 2, FACT, "cpu", **TINY)
    before = ag.model.enc[0].weight.clone()
    ag.start(d, "cpu", sync=2, batch=2, seq=10, warm=1)
    for _ in range(600):
        if ag.stats().get("step", 0) >= 4:
            break
        import time
        time.sleep(0.05)
    ag.stop()
    st = ag.stats()
    assert "error" not in st and st["step"] >= 4
    assert not torch.equal(before, ag.model.enc[0].weight)
    assert ag.state_dict()["step"] == ag.learner.n


def test_event_labels_from_stable_changes_mask_unstable_and_post_event():
    T = 80
    evb = torch.zeros(1, T, dtype=torch.uint8)
    evb[0, 30] = 2
    evb[0, 50] = 1
    evb[0, 60] = 8 | 16
    term = torch.zeros(1, T, dtype=torch.bool)
    term[0, 44] = True
    y, m = events(evb, term)
    c, l, tm = EV.index("coins"), EV.index("lives"), EV.index("term")
    assert y.shape == (1, T, len(EV), 2)
    assert y[0, 25, c, 0] == 1 and y[0, 24, c, 0] == 0 and y[0, 24, c, 1] == 1 and m[0, 25, c, 0]
    assert not m[0, 30:60, c].any()
    assert y[0, 45, l, 0] == 1 and m[0, 45, l, 0] and not m[0, 50:61, l].any()
    assert y[0, 40, tm, 0] == 1 and y[0, 39, tm, 0] == 0
    assert m[0, 46:50, l, 0].all() and y[0, 46:50, l, 0].all() and not m[0, 45, c, 0] and not m[0, 50:66, c, 0].any()
    assert not m[0, :10].any() and not m[0, T - 5:, :, 0].any() and not m[0, T - 25:, :, 1].any()


def test_view_and_event_losses_train_their_heads():
    torch.manual_seed(0)
    m = Model(**TINY)
    tok, pad = toks(2, 30), pads(2, 30)
    cam = torch.randn(2, 30, 3)
    cam[:, :5] = float("nan")
    evb = torch.zeros(2, 30, dtype=torch.uint8)
    evb[:, 15] = 2
    o = m.loss(tok, pad, cam, evb, torch.zeros(2, 30, dtype=torch.bool))
    assert all(torch.isfinite(o[k]) for k in ("view", "ev_pred", "ev_state", "loss"))
    o["loss"].backward()
    assert m.vh[0].weight.grad.abs().sum() > 0 and m.ep[0].weight.grad.abs().sum() > 0 and m.es[0].weight.grad.abs().sum() > 0
    assert m.place(torch.zeros(3, 32)).shape == (3, 16)


def test_update_distils_planner_targets_at_visited_states(tmp_path):
    torch.manual_seed(0)
    d = feed(store(tmp_path / "s", R=120), hist=30, seed=4)
    md = Model(**(TINY | {"span": 80, "ctx": 30}))
    lr = Learner(md, d, "cpu", batch=2, seq=50, warm=1, every=1, states=4, plan=(8, 2, 1), horizons=(5,))
    before = [p.clone() for p in lr.policy.parameters()]
    m = lr.update(d.sample(2, 50))
    assert "distill" in m and 0 <= m["pol_stick"] <= 1
    assert any(not torch.equal(a, b) for a, b in zip(before, lr.policy.parameters()))


def test_slow_goals_plan_fifty_ticks_through_the_slow_state():
    torch.manual_seed(0)
    ag = load("init", 2, FACT, "cpu", horizon=4, hz=50.0, search=(8, 2, 1), **(TINY | {"wslow": 1.0, "span": 80, "ctx": 30}))
    tok, thumb, hud = toks(1, 2)[0], torch.zeros(2, 72, 96, 3, dtype=torch.uint8), torch.full((2, 4), -1, dtype=torch.int16)
    first = torch.ones(2, dtype=torch.bool)
    for _ in range(26):
        h, z = ag.observe(tok, thumb, hud, pads(2, 1)[:, 0], first)
        first[:] = False
    g = ag.encode_goal(toks(2, 25), pad=pads(2, 25))
    assert g.shape == (2, 16 + 128) and g[:, 16:].abs().sum() > 0
    ag.act(h, z, g, torch.tensor([150, 30]))
    import time
    for _ in range(400):
        if ag.stats()["plans"] >= 2:
            break
        time.sleep(0.01)
    st = ag.stats()
    ag.stop()
    assert "plan_error" not in st and ag.plen.tolist() == [50, 4]
    m = Model(**(TINY | {"wslow": 1.0, "winv": 1.0, "span": 80, "ctx": 30}))
    pd = pads(2, 80)
    pd[:, 10:40, 0], pd[:, 10:40, 1:4] = 12, 0
    o = m.loss(toks(2, 80), pd, torch.randn(2, 80, 3), torch.zeros(2, 80, dtype=torch.uint8), torch.zeros(2, 80, dtype=torch.bool), torch.tensor([[0.0, 0.0, 1.0, 1.0, 0.0]]).expand(2, 80, 5))
    assert all(torch.isfinite(o[k]) for k in ("inv", "slow1", "slow2", "slow_sig", "slow_aux", "loss")) and o["inv_pairs"] > 0


def test_place_tie_pulls_low_parallax_pairs_only():
    torch.manual_seed(0)
    m = Model(**(TINY | {"wplace": 1.0, "pc": 8, "span": 80, "ctx": 30}))
    par = torch.stack([torch.rand(2, 80) * 5, torch.ones(2, 80)], -1)
    par[:, 20:60, 0] = 0.0
    o = m.loss(toks(2, 80), pads(2, 80), par=par)
    assert torch.isfinite(o["place_tie"]) and o["place_pairs"] > 0 and m.placec(torch.zeros(3, 32)).shape == (3, 8)
    o["loss"].backward()
    assert m.enc[0].weight.grad.abs().sum() > 0
    from couch.agent.wm import parallax
    fl = torch.zeros(2, 4, 15, 20)
    fl[1, 0] = 3.0
    fl[:, 3] = 1.0
    r = parallax(fl, torch.zeros(2, 15, 20, dtype=torch.bool), torch.tensor([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]]))
    assert torch.allclose(r[:, 0], torch.zeros(2)) and torch.allclose(r[:, 1], torch.ones(2))


class FakeRecall:
    def __init__(self):
        self.calls = 0

    def subgoals(self, tok, goals):
        self.calls += 1
        g = torch.Generator().manual_seed(1)
        return [({"tok": toks(1, 25, g)[0], "pad": pads(1, 25, g)[0], "left": 40}, 0.9) if x is not None else (None, 0.0) for x in goals]

    def refresh(self, live):
        return 0


def test_recall_subgoals_replace_the_goal_in_the_planner():
    torch.manual_seed(0)
    ag = load("init", 2, FACT, "cpu", horizon=4, hz=50.0, search=(8, 2, 1), **TINY)
    ag.recall, ag.rmode = FakeRecall(), "on"
    tok, thumb, hud = toks(1, 2)[0], torch.zeros(2, 72, 96, 3, dtype=torch.uint8), torch.full((2, 4), -1, dtype=torch.int16)
    first = torch.ones(2, dtype=torch.bool)
    for _ in range(3):
        h, z = ag.observe(tok, thumb, hud, pads(2, 1)[:, 0], first)
        first[:] = False
    g = ag.encode_goal(toks(2, 25))
    ag.act(h, z, g, torch.tensor([30, 0]))
    import time
    for _ in range(400):
        if ag.stats()["plans"] > 0:
            break
        time.sleep(0.01)
    st = ag.stats()
    ag.stop()
    assert ag.recall.calls > 0 and st["recall_subgoal_replans"] >= 1 and st["recall_ticks_to_goal_p50"] == 40 and "plan_error" not in st
    json.dumps(st)


def test_judged_attempts_train_the_policy_by_advantage(tmp_path):
    torch.manual_seed(0)
    root = store(tmp_path / "s", R=120)
    d = feed(root, hist=30, held=lambda r, b: b == 2)
    with open(root / "attempts.jsonl", "w") as fh:
        for i, (b, r0, r1, rw) in enumerate([(0, 10, 40, 1.0), (1, 10, 40, 0.0), (0, 50, 80, 1.0), (1, 50, 70, 0.0), (0, 85, 110, 0.5)]):
            fh.write(json.dumps({"id": f"door#{i}", "body": b, "row0": r0, "row1": r1, "reward": rw, "word": "x", "audit": {"reward": rw}}) + "\n")
    from couch.agent.learn import Attempts
    lr = Learner(Model(**(TINY | {"span": 80, "ctx": 30})), d, "cpu", batch=2, seq=20, warm=1, every=0)
    lr.attempts = Attempts(d, root, hold=1000)
    lr.attempts.k = 4
    before = [p.clone() for p in lr.policy.parameters()]
    m = lr.attempt_update()
    assert lr.attempts.stats == {"attempts": 5, "successes": 2, "deaths": 0} and m["attempts_used"] > 0 and m["awr"] > 0 and "hit_head_loss" in m
    assert any(not torch.equal(a, b) for a, b in zip(before, lr.policy.parameters()))
    lr.attempts = Attempts(d, root, hold=1)
    lr.attempts.poll()
    ev = lr.attempt_eval()
    assert 0 <= ev["heldout_success_stick_agreement"] <= 1 and 0 <= ev["planner_success_stick_agreement"] <= 1 and isinstance(ev["blend"], bool)
