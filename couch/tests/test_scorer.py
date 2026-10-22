import json

import numpy as np
import torch

from couch.agent.motor import H, Chunks, Planner
from couch.agent.scorer import ACTIVE, COMMIT, CONTROL, PV, ROW, XP, Scorer, checksum, family, temper

BUTTONS = ("A", "B", "Z", "C_LEFT", "C_RIGHT", "C_UP", "C_DOWN", "START")
FACTORS = [25] + [2] * len(BUTTONS)


class Still:
    def rollout(self, tok3, prev, foot3, futs, support=False):
        return foot3[:, -1, None, None, :2].expand(*futs.shape[:3], 2).clone()


def make(tmp_path, n=3, xp=1.0, samples=64, t0=0):
    sc = Scorer(n, FACTORS, BUTTONS, ("A", "B", "Z"), tmp_path, seed=7, xp=xp, tick=t0)
    plan = Planner(n, Chunks(n, FACTORS, 7), samples)
    plan.score = sc
    return sc, plan


def body(n, goal):
    foot = torch.zeros(n, 3, 5)
    foot[..., 0], foot[..., 1], foot[..., 2], foot[..., 3] = 160.0, 120.0, 1.0, 1.0
    return foot, torch.tensor(goal, dtype=torch.float32).expand(n, 2).clone()


def tick(sc, plan, t, idx, foot, goals, allow, n, pads=None, cut=None, wps=None):
    out = plan(Still(), idx, torch.zeros(len(idx), 3, 15, 20, 64, dtype=torch.int8), torch.zeros(len(idx), 2, len(FACTORS), dtype=torch.long), foot[idx], goals[idx], allow=allow)
    new = np.tile(np.array([12] + [0] * len(BUTTONS)), (n, 1))
    new[idx] = out
    if pads is not None:
        new = pads(new)
    sc.step(t, torch.zeros(n, 3, 15, 20, 64, dtype=torch.int8), torch.zeros(n, 2, len(FACTORS), dtype=torch.long), foot, new, np.zeros(n, bool), np.zeros(n, bool) if cut is None else cut, wps)
    return new


def test_family_members_distinct_and_fit():
    fam = family(3)
    assert len(fam) == 504 == len({tuple(r) for r in fam})
    sc = Scorer(1, FACTORS, BUTTONS, ("A", "B", "Z"), "/tmp", xp=0.0)
    c, L = sc.chunk(torch.arange(504), torch.zeros(504, dtype=torch.long))
    assert len({c[j].numpy().tobytes() for j in range(504)}) == 504
    assert (L <= H).all() and (L >= 3).all()
    btn = c[..., 1:4].sum(-1) > 0
    last = H - 1 - btn.flip(1).float().argmax(1)
    assert (L == last + 3).all()
    assert (c[..., 4:] == 0).all()
    b, h, s, g, o, r = fam[0]
    assert (b, h, s, r) == (0, 1, -1, 0) and c[0, 0, 1] == 1 and c[0, 1:, 1:].sum() == 0


def test_second_press_same_button_has_a_release():
    fam = family(3)
    sc = Scorer(1, FACTORS, BUTTONS, ("A", "B", "Z"), "/tmp", xp=0.0)
    m = [j for j, r in enumerate(fam) if r[0] == 0 and r[1] == 2 and r[2] == 0 and r[3] == 0 and r[5] == 0][0]
    c, L = sc.chunk(torch.tensor([m]), torch.zeros(1, dtype=torch.long))
    assert c[0, :6, 1].tolist() == [1, 1, 0, 1, 1, 0] and int(L[0]) == 7
    m = [j for j, r in enumerate(fam) if r[0] == 0 and r[1] == 1 and r[2] == 1 and r[3] == 0 and r[5] == 3][0]
    c, _ = sc.chunk(torch.tensor([m]), torch.zeros(1, dtype=torch.long))
    assert c[0, :5, 1].tolist() == [0, 0, 0, 1, 0] and c[0, :5, 2].tolist() == [0, 0, 0, 0, 1]


def test_stick_points_toward_target():
    sc = Scorer(1, FACTORS, BUTTONS, ("A", "B", "Z"), "/tmp", xp=0.0)
    k = sc.toward(torch.tensor([[0.0, -50.0], [50.0, 0.0], [-40.0, 40.0], [0.0, 30.0]]))
    assert sc.ring[k].tolist() == [22, 14, 0, 2]
    assert len(sc.ring) == 16


def test_pool_holds_structured_rows_and_regenerates(tmp_path):
    n = 3
    sc, plan = make(tmp_path, n, xp=0.0, t0=100)
    foot, goals = body(n, [160.0, 60.0])
    allow = np.zeros((2, len(BUTTONS)), bool)
    allow[1, 0] = True
    for t in range(5):
        tick(sc, plan, 100 + t, [0, 2], foot, goals, allow, n)
    rows = np.fromfile(tmp_path / "plan.bin", ROW).reshape(-1, n)
    assert rows.shape == (5, n) and (rows["tick"][:, 0] == np.arange(100, 105)).all()
    assert (rows["i"][:, 1] == -1).all() and (rows["i"][:, [0, 2]] >= 0).all()
    assert (rows["cell"][:, 0] == 22).all() and (rows["allow"][:, 2] == 1).all() and (rows["allow"][:, 0] == 0).all()
    for t in range(5):
        for i in (0, 2):
            f = sc.regen(plan.chunks, rows[t, i], i, plan.samples, plan.stops, "cpu")
            assert int(checksum(f)[0]) == int(rows[t, i]["sum"])
    a = sc.draw(plan.chunks, 103, [0, 1, 2], torch.zeros(3, dtype=torch.long), 64, 6, "cpu")
    b = sc.draw(plan.chunks, 103, [2], torch.zeros(1, dtype=torch.long), 64, 6, "cpu")
    assert torch.equal(a[2], b[0])
    s = a[:, 6:54]
    assert (s[..., 1:4].sum((-1, -2)) > 0).all() and (s[..., 0] == s[..., :1, 0]).all()


def test_blocked_body_runs_one_committed_experiment(tmp_path):
    n = 2
    sc, plan = make(tmp_path, n, xp=1.0)
    foot, goals = body(n, [160.0, 80.0])
    allow = np.zeros((n, len(BUTTONS)), bool)
    sent = []
    for t in range(60):
        sent.append(tick(sc, plan, t, [0, 1], foot, goals, allow, n))
    xs = [json.loads(l) for l in open(tmp_path / "experiments.jsonl")]
    assert [x["tick"] for x in xs if x["env"] == 0] == [10, 40] and all(x["kind"] == "xp" and x["p"] == 1.0 for x in xs)
    x = xs[0]
    c, L = sc.chunk(torch.tensor([x["family"]]), (sc.ring == 22).nonzero()[0])
    if x["control"]:
        c[..., 1:] = 0
    got = np.stack([s[0] for s in sent[10:10 + x["len"]]])
    assert np.array_equal(got, c[0, :x["len"]].numpy())
    rows = np.fromfile(tmp_path / "plan.bin", ROW).reshape(-1, n)
    want = np.zeros(60, bool)
    for y in xs:
        if y["env"] == 0:
            want[y["tick"]:y["tick"] + y["len"]] = True
    assert np.array_equal((rows["flag"][:, 0] & XP) > 0, want)
    assert (rows["i"][want, 0] == plan.samples - 1).all()
    assert sc.stats["xp"] == 4 and sc.stats["xp_full"] == 4 and sc.stats["xp_cut"] == 0


def test_moving_or_far_body_runs_no_experiment(tmp_path):
    n = 2
    sc, plan = make(tmp_path, n, xp=1.0)
    foot, goals = body(n, [160.0, 20.0])
    allow = np.zeros((n, len(BUTTONS)), bool)
    for t in range(40):
        g = goals.clone()
        g[0, 1] = 60.0 + t * 0.5
        tick(sc, plan, t, [0, 1], foot, g, allow, n)
    assert sc.stats["xp"] == 0 and not (tmp_path / "experiments.jsonl").exists()


def test_override_interrupts_experiment(tmp_path):
    n = 1
    sc, plan = make(tmp_path, n, xp=1.0)
    foot, goals = body(n, [160.0, 80.0])
    allow = np.zeros((n, len(BUTTONS)), bool)

    def neutral(p):
        p[:] = [12] + [0] * len(BUTTONS)
        return p
    for t in range(12):
        tick(sc, plan, t, [0], foot, goals, allow, n, pads=neutral if t == 11 else None)
    assert sc.stats["xp"] == 1 and sc.stats["xp_cut"] == 1 and sc.rk[0] == 0


class Lift(torch.nn.Module):
    hb, belief = 4, True

    def __init__(self):
        super().__init__()
        self.seen, self.dyn = [], torch.nn.Module()
        self.dyn.out = lambda h: torch.stack([torch.zeros_like(h[..., 0]), -30 * h[..., 0], torch.zeros_like(h[..., 0])], -1)

    def embed(self, tok3, prev, foot3):
        return torch.zeros(len(tok3), 8)

    def track(self, e, pad, b=None):
        self.seen.append(e.shape[1])
        return torch.zeros(*e.shape[:2], 4)

    def start(self, e, b):
        return e

    def roll(self, s0, fut):
        return torch.cat([fut[..., 1:2].float().cumsum(1), torch.zeros(*fut.shape[:2], 7)], -1)

    def ev(self, h):
        return torch.tensor([9.0, 0, 0, -9, -9]).expand(*h.shape[:-1], 5)


def test_crl_arms_commit_and_shuffle_buttons(tmp_path):
    n = 2
    sc = Scorer(n, FACTORS, BUTTONS, ("A", "B", "Z"), tmp_path, seed=3, xp=0.0, arms=("K", "S"), model=Lift(), ctx=5)
    plan = Planner(n, Chunks(n, FACTORS, 3), 64)
    plan.score = sc
    assert json.load(open(tmp_path / "crl_arms.json"))["envs"] == {"K": [0], "S": [1]}
    foot, goals = body(n, [160.0, 30.0])
    allow = np.ones((n, len(BUTTONS)), bool)
    for t in range(40):
        tick(sc, plan, t, [0, 1], foot, goals, allow, n)
    assert sc.model.seen[-1] == 5 and sc.stats["crl_plans"] == 80 and sc.stats["commit"] > 0
    k = np.fromfile(tmp_path / "plan.bin", ROW).reshape(-1, n)[:, 0]
    on = (k["flag"] & COMMIT) > 0
    t = int(np.flatnonzero((k["i"] >= 6) & (k["i"] < 54))[0])
    assert on[t + 1] and (k["i"][on] == 63).all() and on.sum() == sc.stats["commit_ticks"] - ((np.fromfile(tmp_path / "plan.bin", ROW).reshape(-1, n)[:, 1]["flag"] & COMMIT) > 0).sum()
    futs = sc.draw(plan.chunks, 7, [0, 1], torch.zeros(2, dtype=torch.long), 64, 6, "cpu")
    tok, prev = torch.zeros(2, 3, 15, 20, 64, dtype=torch.int8), torch.zeros(2, 2, len(FACTORS), dtype=torch.long)
    d = sc.crl([0, 1], tok, prev, foot, futs, torch.zeros(2, 64), goals)
    sh = futs.clone()
    sh[1, :, :, 1:] = futs[1, sc.perm[1]][..., 1:]
    sc.arm = ["K", "K"]
    assert torch.allclose(d, sc.crl([0, 1], tok, prev, foot, sh, torch.zeros(2, 64), goals))
    assert not torch.allclose(d[1], sc.crl([0, 1], tok, prev, foot, futs, torch.zeros(2, 64), goals)[1])


def test_crl_scorer_equals_dyn_while_mix_is_zero(tmp_path):
    from couch.agent.crl import CRL
    torch.manual_seed(0)
    m, n = CRL(FACTORS).eval(), 3
    sc = Scorer(n, FACTORS, BUTTONS, ("A", "B", "Z"), tmp_path, seed=5, xp=0.3, arms=("K", "S", "C"), model=m, ctx=8)
    plan = Planner(n, Chunks(n, FACTORS, 5), 64)
    plan.score = sc
    foot, goals = body(n, [160.0, 60.0])
    tok = torch.randint(-60, 60, (n, 3, 15, 20, 64), dtype=torch.int8)
    prev = torch.zeros(n, 2, len(FACTORS), dtype=torch.long)
    for t in range(12):
        out = plan(m.dyn, [0, 1, 2], tok, prev, foot, goals, allow=np.ones((n, len(BUTTONS)), bool))
        new = np.tile(np.array([12] + [0] * len(BUTTONS)), (n, 1))
        new[:] = out
        sc.step(t, tok, prev, foot, new, np.zeros(n, bool), np.zeros(n, bool))
    assert sc.live.len == 8 and sc.xb is sc.live and sc.stats["crl_plans"] == 24
    futs = sc.draw(plan.chunks, 99, [0], torch.zeros(1, dtype=torch.long), 64, 6, "cpu")
    pix, stand = sc.predict(tok[:1], prev[:1], foot[:1], futs, sc.belief([0], "cpu"))
    with torch.no_grad():
        ref = m.dyn.rollout(tok[:1], prev[:1], foot[:1], futs)
    assert torch.allclose(pix, ref, atol=1e-4) and ((stand >= 0) & (stand <= 1)).all()


def test_structured_rows_keep_buttons_for_crl_arms_only(tmp_path):
    n = 2
    sc = Scorer(n, FACTORS, BUTTONS, ("A", "B", "Z"), tmp_path, seed=4, xp=0.0, arms=("K", "C"), model=Lift(), tick=50)
    plan = Planner(n, Chunks(n, FACTORS, 4), 64)
    plan.score = sc
    foot, goals = body(n, [160.0, 30.0])
    allow = np.zeros((n, len(BUTTONS)), bool)
    sent = [tick(sc, plan, 50 + t, [0, 1], foot, goals, allow, n) for t in range(6)]
    assert (sc.futs[0, 6:54, :, 1:4].sum((-1, -2)) > 0).all() and sc.futs[1, :, :, 1:].sum() == 0
    assert sum(s[0, 1:].sum() for s in sent) > 0 and sum(s[1, 1:].sum() for s in sent) == 0
    rows = np.fromfile(tmp_path / "plan.bin", ROW).reshape(-1, n)
    for t in range(6):
        for i in (0, 1):
            assert int(checksum(sc.regen(plan.chunks, rows[t, i], i, 64, plan.stops, "cpu"))[0]) == int(rows[t, i]["sum"])


def test_temper_caps_the_top_propensity():
    rng = np.random.default_rng(0)
    for s in [rng.normal(0, 20, 12) for _ in range(20)] + [np.zeros(12), np.r_[100.0, np.zeros(11)]]:
        tau, p = temper(s)
        e = np.exp((s - s.max()) / tau)
        assert p.max() <= 0.5 + 1e-12 and abs(p.sum() - 1) < 1e-12 and np.allclose(p, e / e.sum(), rtol=0, atol=1e-15)
        assert s.std() == 0 or p.max() > 0.49


class Ens(Lift):
    def predict(self, tok3, prev, foot3, futs, b=None):
        a = futs[..., 1].float().cumsum(-1)
        pix = foot3[:, -1, None, None, :2] + torch.stack([torch.zeros_like(a), -10 * a], -1)
        saw = torch.tensor([1.0, 0, 0]).expand(*futs.shape[:3], 3)
        return {"pix": pix, "saw": saw, "ens": 4.0 * futs[..., 2].float().sum(-1) + futs[..., 3].float().sum(-1) + 0.1 * futs[..., 0, 0].float()}


def blocked(tmp_path, monkeypatch, spread):
    from couch.agent import crl
    if spread is None:
        monkeypatch.delattr(crl, "spread_rows", raising=False)
    else:
        monkeypatch.setattr(crl, "spread_rows", spread, raising=False)
    n = 3
    sc = Scorer(n, FACTORS, BUTTONS, ("A", "B", "Z"), tmp_path, seed=8, xp=1.0, arms=("C",), model=Ens(), tick=0)
    plan = Planner(n, Chunks(n, FACTORS, 8), 64)
    plan.score = sc
    foot, goals = body(n, [160.0, 80.0])
    for t in range(25):
        tick(sc, plan, t, [0, 2], foot, goals, np.zeros((2, len(BUTTONS)), bool), n)
    return sc, plan, foot, goals, [json.loads(l) for l in open(tmp_path / "experiments.jsonl")]


def test_active_arm_draws_by_spread_with_exact_propensity(tmp_path, monkeypatch):
    sc, plan, foot, goals, xs = blocked(tmp_path, monkeypatch, lambda m, tok3, prev, foot3, futs, b: m.predict(tok3, prev, foot3, futs, b)["ens"])
    assert json.load(open(tmp_path / "xp_arms.json")) == {"A": [0, 1], "U": [2]}
    assert Scorer(8, FACTORS, BUTTONS, ("A", "B", "Z"), tmp_path, xp=0.3).xa == list("AAUUAAUU")
    a, u = [x for x in xs if x["env"] == 0][0], [x for x in xs if x["env"] == 2][0]
    assert a["xarm"] == "A" and not a["fallback"] and u["xarm"] == "U" and u["q"] == 1 / 48 and a["pc"] == a["q"] * 0.5 and u["pc"] == 1 / 96
    raw = sc.draw(plan.chunks, a["tick"], [0], (sc.ring == 22).nonzero()[0], 64, 6, "cpu")[0, 6:54]
    out = Ens().predict(None, None, foot[:1], raw[None])
    s, dist = out["ens"][0].numpy(), (out["pix"][0] - goals[0]).norm(dim=-1)
    ks = torch.tensor(plan.ks)
    cost = ((dist[:, ks] + plan.cost * (ks + 1).float()).min(-1).values + dist[:, -1]).numpy()
    ok = np.flatnonzero(cost <= np.quantile(cost, 0.25))
    tau, p = temper(s[ok])
    q = np.zeros(48)
    q[ok] = p
    assert a["q"] == q[a["row"]] > 0 and q.max() <= 0.5 + 1e-12 and a["eligible"] == len(ok) and a["tau"] == tau
    rows = np.fromfile(tmp_path / "plan.bin", ROW).reshape(-1, 3)
    assert ((rows["flag"][:, 0] & ACTIVE) > 0).sum() == a["len"] and not ((rows["flag"][:, 2] & ACTIVE) > 0).any()
    assert sc.stats["xp_active"] == 1 and sc.stats["xp_fallback"] == 0


def test_active_arm_falls_back_to_uniform_without_spread(tmp_path, monkeypatch):
    sc, _, _, _, xs = blocked(tmp_path, monkeypatch, None)
    a = [x for x in xs if x["env"] == 0][0]
    assert a["xarm"] == "A" and a["fallback"] and a["q"] == 1 / 48 and sc.stats["xp_fallback"] == 1 and sc.stats["xp_active"] == 0

    def old(m, tok3, prev, foot3, futs, b):
        return None
    (tmp_path / "old").mkdir()
    sc, _, _, _, xs = blocked(tmp_path / "old", monkeypatch, old)
    assert [x for x in xs if x["env"] == 0][0]["fallback"] and sc.stats["xp_fallback"] == 1


def test_reload_swaps_model_on_new_checkpoint(tmp_path, monkeypatch):
    import os
    import time
    import couch.agent.crl as crlmod
    calls = []
    monkeypatch.setattr(crlmod.CRL, "load", staticmethod(lambda path, dev: calls.append(path) or "new"))
    ck = tmp_path / "live.pt"
    ck.write_bytes(b"a")
    s = Scorer(2, FACTORS, BUTTONS, ("A", "B", "Z"), tmp_path, model="old", path=ck)
    s.reload("cpu")
    assert s.model == "old" and not calls and s.xb is s.live
    os.utime(ck, (time.time() + 5, time.time() + 5))
    s.reload("cpu")
    assert s.model == "new" and s.live.E is None and s.stats["reloads"] == 1 and calls == [ck]


def test_lineage_model_scores_experiments_with_its_own_ring(tmp_path, monkeypatch):
    import os
    import time
    import couch.agent.crl as crlmod
    monkeypatch.setattr(crlmod, "spread_rows", lambda m, tok3, prev, foot3, futs, b: m.predict(tok3, prev, foot3, futs, b)["ens"], raising=False)
    live, ck, xp = Lift(), tmp_path / "live.pt", tmp_path / "xpA.pt"
    ck.write_bytes(b"a")
    n = 2
    sc = Scorer(n, FACTORS, BUTTONS, ("A", "B", "Z"), tmp_path, seed=8, xp=1.0, arms=("C",), model=live, path=ck, xpath=xp)
    assert sc.xb is not sc.live and sc.xb.model is None
    plan = Planner(n, Chunks(n, FACTORS, 8), 64)
    plan.score = sc
    foot, goals = body(n, [160.0, 80.0])
    for t in range(15):
        tick(sc, plan, t, [0, 1], foot, goals, np.zeros((n, len(BUTTONS)), bool), n)
    xs = [json.loads(l) for l in open(tmp_path / "experiments.jsonl")]
    assert [x["fallback"] for x in xs if x["env"] == 0] == [True] and sc.live.len == 15 and sc.xb.len == 0
    lineage = Ens()
    monkeypatch.setattr(crlmod.CRL, "load", staticmethod(lambda path, dev: lineage if path == xp else None))
    xp.write_bytes(b"b")
    os.utime(xp, (time.time() + 5, time.time() + 5))
    sc.lastxp[:] = -10 ** 9
    for t in range(15, 30):
        tick(sc, plan, t, [0, 1], foot, goals, np.zeros((n, len(BUTTONS)), bool), n)
    sc.reload("cpu")
    assert sc.xb.model is lineage and sc.model is live and sc.xb.E is None and sc.stats["reloads"] == 1
    sc.lastxp[:] = -10 ** 9
    for t in range(30, 70):
        tick(sc, plan, t, [0, 1], foot, goals, np.zeros((n, len(BUTTONS)), bool), n)
    xs = [json.loads(l) for l in open(tmp_path / "experiments.jsonl")]
    a = [x for x in xs if x.get("env") == 0 and x["tick"] >= 30]
    assert a and not a[0]["fallback"] and a[0]["q"] <= 0.5 and sc.xb.len == 40 and sc.live.len == 70 and lineage.seen


def test_paired_control_strips_only_the_buttons_in_both_arms(tmp_path, monkeypatch):
    from couch.agent import crl
    monkeypatch.setattr(crl, "spread_rows", lambda m, tok3, prev, foot3, futs, b: m.predict(tok3, prev, foot3, futs, b)["ens"], raising=False)
    n = 4
    sc = Scorer(n, FACTORS, BUTTONS, ("A", "B", "Z"), tmp_path, seed=11, xp=1.0, arms=("C",), model=Ens())
    plan = Planner(n, Chunks(n, FACTORS, 11), 64)
    plan.score = sc
    foot, goals = body(n, [160.0, 80.0])
    sent = [tick(sc, plan, t, list(range(n)), foot, goals, np.zeros((n, len(BUTTONS)), bool), n) for t in range(600)]
    xs = [json.loads(l) for l in open(tmp_path / "experiments.jsonl")]
    assert sc.xa == list("AAUU") and {(x["xarm"], x["control"]) for x in xs} == {("A", True), ("A", False), ("U", True), ("U", False)}
    assert all(x["pc"] == x["q"] * 0.5 and (x["q"] == 1 / 48) == (x["xarm"] == "U") for x in xs)
    assert 0.3 < np.mean([x["control"] for x in xs]) < 0.7 and sc.stats["xp_control"] == sum(x["control"] for x in xs)
    rows = np.fromfile(tmp_path / "plan.bin", ROW).reshape(-1, n)
    k = (sc.ring == 22).nonzero()[0]
    for x in xs:
        t, i, L = x["tick"], x["env"], x["len"]
        raw = sc.draw(plan.chunks, t, [i], k, 64, 6, "cpu")[0, 6 + x["row"], :L].numpy()
        got = np.stack([s[i] for s in sent[t:t + L]])
        assert np.array_equal(got[:, 0], raw[:, 0]) and raw[:, 1:].any()
        assert np.array_equal(got[:, 1:], np.zeros_like(raw[:, 1:]) if x["control"] else raw[:, 1:])
        f = rows["flag"][t:t + L, i]
        assert ((f & CONTROL) > 0).all() == x["control"] and ((f & ACTIVE) > 0).all() == (x["xarm"] == "A") and ((f & XP) > 0).all()


class Value(Lift):
    def __init__(self, goals=True, head=True):
        super().__init__()
        self.goals = {"ramp_foot": [1.0] * 256, "bridge_deck": [-1.0] * 256} if goals else None
        self.head, self.w = head, torch.randn(H, generator=torch.Generator().manual_seed(0))

    def predict(self, tok3, prev, foot3, futs, b=None, goal=None):
        B, S, T = futs.shape[:3]
        x = (futs[..., 0].float() * self.w).sum(-1) / 50 + futs[..., 1:4].float().sum((-1, -2)) / 3
        out = {"hit": torch.zeros(B, S, T), "fade": torch.zeros(B, S, T)}
        if self.head and goal is not None:
            out["pv"] = torch.sigmoid(x * goal[:, :1])
            out["hit"] = (x == x.max(-1, keepdim=True).values).float()[..., None].expand(-1, -1, T).clone()
        return out


class Old(Value):
    def predict(self, tok3, prev, foot3, futs, b=None):
        return Value.predict(self, tok3, prev, foot3, futs, b)


def test_value_arm_picks_the_best_safe_candidate_and_commits(tmp_path):
    n, m = 2, Value()
    sc = Scorer(n, FACTORS, BUTTONS, ("A", "B", "Z"), tmp_path, seed=6, xp=1.0, arms=("P", "C"), model=m, ctx=5)
    plan = Planner(n, Chunks(n, FACTORS, 6), 64)
    plan.score = sc
    assert json.load(open(tmp_path / "crl_arms.json"))["envs"] == {"P": [0], "C": [1]}
    foot, goals = body(n, [160.0, 80.0])
    allow, wps = np.zeros((n, len(BUTTONS)), bool), [{"id": "ramp_foot", "pads": None}] * n
    sent = []
    for t in range(80):
        sent.append(tick(sc, plan, t, [0, 1], foot, goals, allow, n, wps=wps))
        if t == 1:
            f = sc.futs[0].clone()
            out = m.predict(None, None, foot[:1], f[None], goal=torch.ones(1, 256))
            pv, s = out["pv"][0], out["pv"][0] - 0.5 * (out["hit"][0].amax(-1) + out["fade"][0].amax(-1))
            assert sc.pick[0] == int(s.argmax()) != int(pv.argmax()) and np.array_equal(sent[1][0], f[sc.pick[0], 0].numpy())
            assert (f[6:54, :, 1:4].sum((-1, -2)) > 0).all() and sc.futs[1, :, :, 1:].sum() == 0
    assert sc.stats["pv_fallback"] == 1 and sc.stats["pv_plans"] == 79 and sc.stats["commit"] > 0 and sc.stats["crl_plans"] == 0
    rows = np.fromfile(tmp_path / "plan.bin", ROW).reshape(-1, n)
    assert ((rows["flag"][:, 0] & PV) > 0).tolist() == [False] + [True] * 79 and not (rows["flag"][:, 1] & (PV | COMMIT)).any() and (rows["flag"][:, 0] & COMMIT).any()
    for t in range(80):
        for i in (0, 1):
            assert int(checksum(sc.regen(plan.chunks, rows[t, i], i, 64, plan.stops, "cpu"))[0]) == int(rows[t, i]["sum"])
    xs = [json.loads(l) for l in open(tmp_path / "experiments.jsonl")]
    assert xs[0] == {"kind": "pv_head", "ok": True, "goals": ["bridge_deck", "ramp_foot"], "tick": 0}
    x = [x for x in xs if x["kind"] == "xp" and x["env"] == 0][0]
    assert ((rows["flag"][x["tick"]:x["tick"] + x["len"], 0] & XP) > 0).all() and any(y["kind"] == "xp" and y["env"] == 1 for y in xs)
    log = [json.loads(l) for l in open(tmp_path / "pv.jsonl")]
    assert log and {r["env"] for r in log} == {0} and {r["wp"] for r in log} == {"ramp_foot"} and (np.diff([r["tick"] for r in log]) >= 10).all()
    assert all(r["score"] == r["smax"] and r["med"] <= r["max"] and r["pv"] <= r["max"] for r in log)


def test_value_arm_is_the_dyn_arm_without_goals_head_or_free_waypoint(tmp_path):
    n = 2
    foot, goals = body(n, [160.0, 80.0])
    allow = np.zeros((n, len(BUTTONS)), bool)
    for name, make, wp in (("nogoals", lambda: Value(goals=False), None), ("nohead", lambda: Value(head=False), None), ("old", Old, None), ("program", Value, np.ones((5, len(FACTORS)), np.int64))):
        runs = {}
        for arms in (("P", "C"), ("C", "C")):
            d = tmp_path / name / "".join(arms)
            d.mkdir(parents=True)
            sc = Scorer(n, FACTORS, BUTTONS, ("A", "B", "Z"), d, seed=6, xp=1.0, arms=arms, model=make(), ctx=5)
            plan = Planner(n, Chunks(n, FACTORS, 6), 64)
            plan.score = sc
            runs[arms] = sc, [tick(sc, plan, t, [0, 1], foot, goals, allow, n, wps=[{"id": "ramp_foot", "pads": wp}] * n) for t in range(40)], (d / "plan.bin").read_bytes()
        (p, sp, bp), (_, sc_, bc) = runs[("P", "C")], runs[("C", "C")]
        assert np.array_equal(np.stack(sp), np.stack(sc_)) and bp == bc, name
        assert p.stats["pv_fallback"] == 40 and p.stats["pv_plans"] == 0 and not (tmp_path / name / "PC" / "pv.jsonl").exists()
        head = [json.loads(l) for l in open(tmp_path / name / "PC" / "experiments.jsonl")][0]
        assert head["kind"] == "pv_head" and head["ok"] == (name == "program")


class Risky(Lift):
    def __init__(self, k=1.0, p_dh=0.25):
        super().__init__()
        self.k, self.p_dh = k, p_dh

    def predict(self, tok3, prev, foot3, futs, b=None, goal=None):
        x = self.k * (futs[..., 0] == 12).float()
        z = x.mean(-1)
        return {"fade": x / 4, "hit": x / 2, "u": torch.stack([z / 8 + 0.2, z / 3 + 0.4, z / 5, z / 7], -1), "hz": torch.stack([z / 2, z / 4, z / 6], -1)}


def want(m, futs, pd, ph):
    o = m.predict(None, None, None, futs)
    return pd * torch.maximum(o["fade"].amax(-1), o["u"][..., 0]) + ph * torch.maximum(o["hit"].amax(-1), o["u"][..., 1])


def test_worth_reads_horizons_as_lower_bounds_and_prices_only_sensed_outcomes():
    from couch.agent.scorer import price, worth
    m = Risky()
    futs = torch.zeros(1, 3, 20, 9, dtype=torch.long)
    futs[0, :2, :, 0] = 12
    futs[0, 1, 10:, 0] = 3
    o = m.predict(None, None, None, futs)
    w0 = worth(o, m)
    assert torch.allclose(w0[..., 0], torch.maximum(o["fade"].amax(-1), o["u"][..., 0])) and torch.allclose(w0[..., 2], o["u"][..., 2]) and torch.allclose(w0[..., 3], o["u"][..., 3])
    m.hzevents = [5, 5, 3]
    w1 = worth(o, m)
    h, g = o["hit"].amax(-1), 0.995
    lb = torch.maximum(h + (1 - h) * g ** 40 * o["hz"][..., 0], h + (1 - h) * g ** 70 * o["hz"][..., 1])
    assert torch.allclose(w1[..., 1], torch.maximum(o["u"][..., 1], lb)) and torch.allclose(w1[..., 2], torch.maximum(o["u"][..., 2], g ** 70 * o["hz"][..., 2]))
    assert (w1 >= w0 - 1e-7).all()
    pd = np.array([300.0, 60.0], np.float32)
    assert price(m, pd).tolist() == [[300.0, 75.0, 0.0, 0.0], [60.0, 15.0, 0.0, 0.0]]
    m.events, m.t_ms, m.p_md = [3, 9, 4, 1], 1200.0, 0.1
    P = price(m, pd)
    assert P[:, 3].tolist() == [-3600.0, -3600.0] and P[:, 2].tolist() == [-360.0, -360.0] and P[:, 1].tolist() == [75.0, 15.0]
    m.p_md, m.t_ms = 0.0, None
    assert price(m, pd)[:, 2].tolist() == [-75.0, -15.0] and price(m, pd)[:, 3].tolist() == [-300.0, -60.0]


def test_risk_arm_is_the_dyn_arm_at_zero_price_and_adds_the_priced_risk(tmp_path):
    n = 2
    foot, goals = body(n, [160.0, 80.0])
    allow = np.ones((n, len(BUTTONS)), bool)
    runs = {}
    for name, ret, arms in (("v0", 0.0, ("V", "C")), ("c0", 0.0, ("C", "C")), ("v1", 10.0, ("V", "C"))):
        d = tmp_path / name
        d.mkdir()
        sc = Scorer(n, FACTORS, BUTTONS, ("A", "B", "Z"), d, seed=6, xp=1.0, arms=arms, model=Risky(), ctx=5, ret=ret)
        plan = Planner(n, Chunks(n, FACTORS, 6), 64)
        plan.score = sc
        runs[name] = sc, np.stack([tick(sc, plan, t, [0, 1], foot, goals, allow, n) for t in range(30)]), (d / "plan.bin").read_bytes()
    (v0, s0, b0), (_, c0, bc), (v1, s1, _) = runs["v0"], runs["c0"], runs["v1"]
    assert np.array_equal(s0, c0) and b0 == bc and v0.stats["risk_plans"] == 0
    assert not np.array_equal(s1[:, 0], c0[:, 0]) and np.array_equal(s1[:, 1], c0[:, 1]) and v1.stats["risk_plans"] == 30
    price = [json.loads(l) for l in open(tmp_path / "v1/experiments.jsonl") if '"price"' in l]
    assert len(price) == 1 and price[0]["P_d"] == 300.0 and price[0]["P_h"] == 75.0 and price[0]["ret_known"] == 0
    futs = v1.draw(Chunks(n, FACTORS, 6), 3, [0, 1], torch.zeros(2, dtype=torch.long), 64, 6, "cpu")
    tok, prev = torch.zeros(2, 3, 15, 20, 64, dtype=torch.int8), torch.zeros(2, 2, len(FACTORS), dtype=torch.long)
    v1.ret = [5.0, None]
    d = v1.risk([0, 1], tok, prev, foot, futs, torch.zeros(2, 64))
    assert torch.allclose(d[0], want(v1.model, futs[:1], 150.0, 37.5)[0]) and (d[1] == 0).all()


def test_control_arm_scores_with_its_own_model_ring_and_reload(tmp_path, monkeypatch):
    import os
    import time
    import couch.agent.crl as crlmod
    n, live, ctl, ck = 2, Risky(1.0, 0.25), Risky(3.0, 0.5), tmp_path / "Fs.pt"
    ck.write_bytes(b"a")
    try:
        Scorer(n, FACTORS, BUTTONS, ("A", "B", "Z"), tmp_path, arms=("V", "W"), model=live)
        assert False
    except ValueError:
        pass
    sc = Scorer(n, FACTORS, BUTTONS, ("A", "B", "Z"), tmp_path, seed=6, xp=0.0, arms=("V", "W"), model=live, ctx=5, cmodel=ctl, cpath=ck, ret=2.0)
    plan = Planner(n, Chunks(n, FACTORS, 6), 64)
    plan.score = sc
    foot, goals = body(n, [160.0, 80.0])
    for t in range(6):
        tick(sc, plan, t, [0, 1], foot, goals, np.ones((n, len(BUTTONS)), bool), n)
    assert sc.ctl.len == 5 and sc.live.len == 5 and ctl.seen and live.seen
    futs = sc.draw(plan.chunks, 3, [0, 1], torch.zeros(2, dtype=torch.long), 64, 6, "cpu")
    tok, prev = torch.zeros(2, 3, 15, 20, 64, dtype=torch.int8), torch.zeros(2, 2, len(FACTORS), dtype=torch.long)
    d = sc.risk([0, 1], tok, prev, foot, futs, torch.zeros(2, 64))
    assert torch.allclose(d[0], want(live, futs[:1], 60.0, 15.0)[0]) and torch.allclose(d[1], want(ctl, futs[1:], 60.0, 30.0)[0])
    new = Risky(5.0, 0.0)
    monkeypatch.setattr(crlmod.CRL, "load", staticmethod(lambda path, dev: new))
    os.utime(ck, (time.time() + 5, time.time() + 5))
    sc.reload("cpu")
    assert sc.ctl.model is new and sc.model is live and sc.stats["reloads"] == 1
    sc.risk([0, 1], tok, prev, foot, futs, torch.zeros(2, 64))
    price = [json.loads(l) for l in open(tmp_path / "experiments.jsonl") if '"price"' in l]
    assert [p["model"] for p in price] == ["live", "control", "control"] and price[-1]["P_h"] == 0.0


def test_value_arm_falls_back_on_a_waypoint_without_a_goal(tmp_path):
    n = 2
    sc = Scorer(n, FACTORS, BUTTONS, ("A", "B", "Z"), tmp_path, seed=6, xp=0.0, arms=("P", "C"), model=Value(), ctx=5)
    plan = Planner(n, Chunks(n, FACTORS, 6), 64)
    plan.score = sc
    foot, goals = body(n, [160.0, 80.0])
    allow = np.zeros((n, len(BUTTONS)), bool)
    tick(sc, plan, 0, [0, 1], foot, goals, allow, n, wps=[{"id": "post_center", "pads": None}] * n)
    tick(sc, plan, 1, [0, 1], foot, goals, allow, n, wps=[{"id": "post_center", "pads": None}] * n)
    assert sc.stats["pv_nogoal"] >= 1 and sc.stats["pv_fallback"] >= sc.stats["pv_nogoal"] and not sc.pvon.any()


def test_waim_aims_arm_m_at_the_target_box():
    from types import SimpleNamespace
    e = torch.zeros(3, 8, 11)
    e[0, 1, [0, 2, 3, 5, 10]] = torch.tensor([3.0, 100.0, 80.0, 20.0, 1.0])
    e[2, 0, [0, 2, 3, 5, 10]] = torch.tensor([3.0, 50.0, 60.0, 10.0, 1.0])
    s = SimpleNamespace(ents=True, ent=e, tgt=np.array([3, 0, 3]), top=np.array([True, False, False]), stats={"wm_aim": 0})
    g = Scorer.waim(s, [0, 1, 2], torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]))
    assert g.tolist() == [[100.0, 70.0], [3.0, 4.0], [50.0, 60.0]] and s.stats["wm_aim"] == 2


class Lean:
    def rollout(self, tok3, prev, foot3, futs, support=False):
        x = 3.0 * (futs[..., 0] % 5 - 2).float().cumsum(-1)
        return foot3[:, -1, None, None, :2] + torch.stack([x, torch.zeros_like(x)], -1)


def wm_arm(tmp_path, monkeypatch, out=None, drift=False, timing=(), n=2, S=64, ticks=6):
    import couch.agent.wmp as wmp
    from couch.agent.wm import WM
    torch.manual_seed(0)
    wm, pol = WM(d=32, slots=4, layers=1, heads=2).eval(), wmp.Policy(FACTORS, d=32, w=32)
    pol.p_dh, pol.p_md, pol.t_ms, pol.events = 0.3, 0.1, 800.0, [1, 1, 1, 1]
    pol.save(tmp_path / "wmp.pt")

    def roll(m, mem, pads, ks):
        N, M, T = pads.shape[:3]
        x, k = 3.0 * (pads[..., 0] % 5 - 2).float().cumsum(-1), torch.as_tensor(ks)
        fo, o = torch.zeros(2, N, M, len(ks), 5), torch.full((2, N, M, len(ks), 4), -9.0)
        fo[..., 0] = (k / 50).clamp(max=1).float() if drift else -x[..., (k - 1).clamp(max=T - 1)] / 60
        if out is not None:
            o[:] = out(x)[None, :, :, None]
        return torch.zeros(N, M, len(ks), 64), fo, o

    monkeypatch.setattr(wmp, "roll", roll)
    sc = Scorer(n, FACTORS, BUTTONS, ("A", "B", "Z"), tmp_path, seed=7, xp=0.0, prop=8, wm=wm, wpol=pol, wpath=tmp_path / "wmp.pt", warm=np.arange(n) == 0, timing=timing)
    plan = Planner(n, Chunks(n, FACTORS, 7), S)
    plan.score = sc
    foot, goals = body(n, [220.0, 120.0])
    tok, prev, allow = torch.zeros(n, 3, 15, 20, 64, dtype=torch.int8), torch.zeros(n, 2, len(FACTORS), dtype=torch.long), np.ones((n, len(BUTTONS)), bool)
    seen = []
    for t in range(ticks):
        o = plan(Lean(), list(range(n)), tok, prev, foot, goals, allow=allow)
        f = sc.futs.clone()
        pred = Lean().rollout(tok, prev, foot, f)
        ks = torch.tensor(plan.ks)
        g0 = ((pred[:, :, ks] - goals[:, None, None]).norm(dim=-1) + plan.cost * (ks + 1).float()).min(-1).values + (pred[:, :, -1] - goals[:, None]).norm(dim=-1)
        seen.append((g0, sc.pick.copy(), (pred[..., -1, 0] - foot[:, -1, None, 0]), o))
        if t == 0 and "M" in timing:
            c = sc.wdelayed([0], tok[:1, -1], foot[:1, -1], f[:1, [3, 3]], torch.tensor([[0, 30]]), torch.zeros(1, 2))
            seen[0] += (c,)
        sc.step(t, tok, prev, foot, o, np.zeros(n, bool), np.zeros(n, bool))
    return sc, seen


def test_wm_arm_follows_the_hands_goal_cost_not_the_world_models_foot(tmp_path, monkeypatch):
    sc, seen = wm_arm(tmp_path, monkeypatch)
    for g0, pick, x, _ in seen:
        assert float(g0[0, pick[0]]) <= float(g0[0].min()) + 1e-3 and float(x[0, pick[0]]) >= 30
    assert sc.stats["wm_plans"] == 6 and sc.stats["wm_props"] == 6
    rows = np.fromfile(tmp_path / "plan.bin", ROW).reshape(-1, 2)
    assert (rows["flag"][:, 0] & 64).all() and not (rows["flag"][:, 1] & 64).any()


def test_wm_arm_drops_the_milestone_price_and_keeps_the_harm_prices(tmp_path, monkeypatch):
    (tmp_path / "a").mkdir(), (tmp_path / "b").mkdir(), (tmp_path / "c").mkdir()
    _, base = wm_arm(tmp_path / "a", monkeypatch)
    _, ms = wm_arm(tmp_path / "b", monkeypatch, out=lambda x: torch.where((x[..., -1] < 0)[..., None], torch.tensor([-9.0, -9.0, -9.0, 9.0]), torch.tensor(-9.0)))
    _, die = wm_arm(tmp_path / "c", monkeypatch, out=lambda x: torch.where((x[..., -1] >= 30)[..., None], torch.tensor([-9.0, 9.0, -9.0, -9.0]), torch.tensor(-9.0)))
    assert all(a[1][0] == b[1][0] and np.array_equal(a[3], b[3]) for a, b in zip(base, ms))
    assert all(float(x[0, p[0]]) >= 30 for _, p, x, _ in base) and all(float(x[0, p[0]]) < 30 for _, p, x, _ in die)


def test_wm_arm_charges_a_hold_its_ticks_so_equal_harm_goes_now(tmp_path, monkeypatch):
    sc, seen = wm_arm(tmp_path, monkeypatch, drift=True, timing=("M",), ticks=8)
    c = seen[0][4]
    assert torch.allclose(c[0, 1] - c[0, 0], torch.tensor(3.0 * 30))
    rows = np.fromfile(tmp_path / "plan.bin", ROW).reshape(-1, 2)
    assert sc.stats["timing_plans"] == 8 and sc.stats["timing_holds"] == 0 and not (rows["flag"] & 128).any()
    assert all(float(g0[0, p[0]]) <= float(g0[0].min()) + 1e-3 for g0, p, _, _, *r in seen)
