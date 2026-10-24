import hashlib
import time

import numpy as np
import pytest
import torch

from couch.agent.hands3d import (CAPTURE, ENTITY, HISTORY, HZ, MEASURED, POINT, STATE, Data, Fit, Goal3, Hands, Source, Term, Win, app, blank, bound, evaluate, fit_step,
                                 label, precommitted, rank, reached, sc, scales, wdtype)
from couch.agent.motor import HIT, H, Chunks, Dyn, Labels, Planner, Store

FACT = [25] + [2] * 8


def rot(rng, amount):
    a = rng.normal(0, amount, 3)
    th = np.linalg.norm(a)
    k = a / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def sim(rng, amount=0.4, scale=(0.8, 1.25)):
    S = np.eye(4)
    S[:3, :3] = rng.uniform(*scale) * (rot(rng, amount) if amount else np.eye(3))
    S[:3, 3] = rng.normal(0, 300, 3)
    return S


def world(P, every=5, seed=0, amount=0.4, scale=(0.8, 1.25), ents=()):
    R, n = P.shape[:2]
    rng = np.random.default_rng(seed)
    w = blank(wdtype(len(FACT)), R * n).reshape(R, n)
    W = [[sim(rng, amount, scale) for _ in range(R // every)] for _ in range(n)]
    for e in range(n):
        for q in range(R // every):
            sl, Wi = slice(q * every, (q + 1) * every), np.linalg.inv(W[e][q])
            w["win"][sl, e], w["xyz"][sl, e] = 1000 * e + q, app(Wi, P[sl, e])
            for j, (eid, X) in enumerate(ents):
                w["eid"][sl, e, j], w["exyz"][sl, e, j] = eid, app(Wi, X[sl])
            if q:
                w["pwin"][q * every, e], w["S"][q * every, e], w["sunc"][q * every, e] = 1000 * e + q - 1, np.linalg.inv(W[e][q - 1]) @ W[e][q], rng.uniform(0.5, 1.5)
    w["tick"] = np.arange(R)[:, None]
    w["unc"], w["status"], w["ack"] = 2.0, MEASURED, 1
    w["eunc"][..., :len(ents)], w["estatus"][..., :len(ents)] = 3.0, MEASURED
    w["t"][..., CAPTURE] = np.arange(R)[:, None] * 0.1
    return w, W


def scene(R=300, n=2):
    t = np.arange(R, dtype=np.float64)
    P = np.stack([10 * t + 50 * np.sin(t / 7), 3 * t, -6 * t], -1)[:, None] + np.random.default_rng(1).normal(0, 100, (1, n, 3))
    E7, E9 = np.tile([500.0, 0.0, 300.0], (R, 1)), np.stack([100 + 2 * t, 0 * t, 50 + 0 * t], -1)
    w, W = world(P, ents=((7, E7), (9, E9)))
    foot = np.tile(np.array([160, 120, 1, 1, 0], np.float16), (R, n, 1))
    foot[100:104, 0, 3], foot[100:104, 0, 4] = 0, 1
    foot[150:155, 0, 3:5] = 0
    ev, flag = np.zeros((R, n), np.uint8), np.zeros((R, n), np.uint8)
    ev[63, 0], flag[0], flag[200, 0] = HIT, 1, 1
    pad = np.random.default_rng(2).integers(0, 2, (R, n, len(FACT))).astype(np.int8)
    return P, E7, E9, w, W, foot, ev, flag, pad


def lin(S):
    return S[:3, :3]


def at(rec, body, row):
    return rec[(rec["body"] == body) & (rec["row"] == row)][0]


def test_the_labeller_transports_both_endpoints_into_the_start_window_and_composes_uncertainty():
    P, E7, E9, w, W, foot, ev, flag, pad = scene()
    w["eid"][40:50, 1, 1], w["estatus"][40:50, 1, 1] = -1, 0
    rec = label(w, foot, ev, flag, pad, lim=np.inf)
    assert len(rec) == 2 * 298 and set(np.unique(rec["body"])) == {0, 1}
    for t0 in (12, 30, 61):
        r, Wi = at(rec, 1, t0), np.linalg.inv(W[1][t0 // 5])
        for j, h in enumerate(HZ):
            assert r["dok"][j]
            assert np.allclose(r["disp"][j], lin(Wi) @ (P[t0 + h, 1] - P[t0, 1]), atol=0.05)
            assert np.allclose(r["vel"][j], lin(Wi) @ (P[t0 + h, 1] - P[t0 + h - 1, 1]), atol=0.05)
            assert np.allclose(r["roff"][j, 0], lin(Wi) @ (P[t0 + h, 1] - E7[t0 + h]), atol=0.05)
            s0, se = sc(W[1][t0 // 5]), sc(W[1][(t0 + h) // 5])
            chain = sum((sc(W[1][k // 5 - 1]) / s0 * w["sunc"][k, 1]) ** 2 for k in range(t0 + 1, t0 + h + 1) if k % 5 == 0)
            assert np.isclose(r["dunc"][j], np.sqrt(2.0 ** 2 + (se / s0 * 2.0) ** 2 + chain), rtol=1e-4)
            assert r["wend"][j] == 1000 + (t0 + h) // 5 and np.allclose(r["xend"][j], w["xyz"][t0 + h, 1])
        assert r["valid"] & STATE and r["valid"] & HISTORY and list(r["eid"][:2]) == [7, 9]
    r = at(rec, 1, 30)
    assert list(r["rok"][:, 1]) == [1, 0, 1, 1] and np.isnan(r["roff"][1, 1]).all()
    assert np.allclose(r["roff"][2, 1], lin(np.linalg.inv(W[1][6])) @ (P[50, 1] - E9[50]), atol=0.05)
    s0 = sc(W[1][6])
    grow = [r["dunc"][j] ** 2 - 4.0 - (sc(W[1][(30 + h) // 5]) / s0 * 2.0) ** 2 for j, h in enumerate(HZ)]
    assert np.all(np.diff(grow) > 0) and grow[0] > 0


def test_the_labeller_masks_unsupported_geometry_and_keeps_the_experience():
    P, E7, E9, w, W, foot, ev, flag, pad = scene()
    w["sunc"][w["pwin"] >= 0] = 1.0
    w["pwin"][100, 1] = 77
    w["sunc"][200, 1] = 50.0
    lim, nl = bound(w)
    s = np.asarray(w["sunc"])[(w["pwin"] >= 0) & (w["pwin"] != 77)]
    assert nl == len(s) and np.isclose(lim, np.percentile(s, 95)) and lim < 50
    rec = label(w, foot, ev, flag, pad)
    assert list(at(rec, 1, 93)["dok"]) == [1, 0, 0, 0] and list(at(rec, 1, 193)["dok"]) == [1, 0, 0, 0]
    assert np.isnan(at(rec, 1, 93)["disp"][1]).all() and np.isinf(at(rec, 1, 93)["dunc"][1])
    assert list(at(rec, 1, 101)["dok"]) == [1, 1, 1, 1]
    a, b = at(rec, 0, 195), at(rec, 0, 190)
    assert a["cut"] == 5 and list(a["dok"]) == [0, 0, 0, 0] and b["cut"] == 10 and list(b["dok"]) == [1, 0, 0, 0] and at(rec, 0, 150)["cut"] == 50
    assert at(rec, 0, 205)["cut"] == 255 and not at(rec, 0, 201)["valid"] & HISTORY and at(rec, 0, 203)["valid"] & HISTORY
    e = at(rec, 1, 292)
    assert list(e["cens"]) == [0, 1, 1, 1] and list(e["dok"]) == [1, 0, 0, 0]
    f = at(rec, 0, 98)
    assert f["air"][0] == 1.0 and np.allclose(f["mode"][0], [0, 1, 0]) and f["valid"] & STATE
    assert at(rec, 0, 148)["wet"][1] == 1.0 and at(rec, 0, 148)["dok"].all()
    assert at(rec, 0, 60)["ev"][0] & HIT and not at(rec, 0, 63)["ev"][0] & HIT
    assert len(rec) == 2 * 298


def test_the_window_store_appends_beside_the_store_round_trips_and_keeps_corrections_out_of_decisions(tmp_path):
    n, dev = 2, torch.device("cpu")
    L = Labels(n, FACT, dev, ring=64, k=20)
    tok3 = torch.zeros(n, 3, 15, 20, 64, dtype=torch.int8)

    class Shift:
        def carry(self, px, a, b, prev):
            return px, torch.ones(px.shape[:-1])

    class Env:
        def late_actions(self):
            return np.array([False, True])

        def frame_times_ns(self):
            return np.array([5e9, 6e9])

    class Plan:
        best = [torch.full((20, 9), 3, dtype=torch.long), None]

    st = Store(tmp_path / "store", n, FACT, stride=2)
    term = Term(Goal3(FACT, c=8, w=16), n)
    hands = Hands(st, source=lambda t: dict_rec(t, n))
    hands.term = term
    term.set(0, [10.0, 0.0, -5.0], 2.5, eid=7)
    for t in range(60):
        hands.tick(t, Plan, np.array([True, True]), Env())
        L.step(Shift(), tok3, None, torch.tensor([[160.0, 180.0, 1, 1, 0]]).repeat(n, 1), torch.zeros(n, 9, dtype=torch.long), torch.tensor([t == 0, False]))
        st.step(L, tick=t)
    v = hands.win.view()
    assert len(v) == st.rows == 20 and (v["tick"][:, 0] == st.view("tick")[:, 0]).all()
    assert np.allclose(v["xyz"][:, 1, 0], v["tick"][:, 1]) and (v["win"][:, 0] == v["tick"][:, 0] // 5).all()
    assert (v["plan"][:, 0] == 3).all() and v["planned"][:, 0].all() and not v["planned"][:, 1].any()
    assert np.allclose(v["goal"][:, 0], [10, 0, -5]) and (v["gkind"][:, 0] == ENTITY).all() and (v["gkind"][:, 1] == 0).all() and (v["geid"][:, 0] == 7).all()
    assert (v["ack"][:, 0] == 1).all() and (v["ack"][:, 1] == 0).all() and np.allclose(v["t"][:, :, CAPTURE], [5.0, 6.0])
    hands.win.revise(3, 1, 1, xyz=[1.0, 2.0, 3.0])
    assert np.allclose(hands.win.view(latest=True)[3, 1]["xyz"], [1, 2, 3]) and np.isclose(hands.win.view()[3, 1]["xyz"][0], v["tick"][3, 1])
    assert hands.win.view(latest=True)[3, 1]["rev"] == 1 and (hands.win.view(latest=True)[3, 1]["plan"] == v[3, 1]["plan"]).all()
    with pytest.raises(ValueError):
        hands.win.revise(3, 0, 2, goal=[0.0, 0.0, 0.0])
    before = np.array(hands.win.view())
    st.close()
    again = Store(tmp_path / "store", n, FACT, stride=2)
    win = Win(again)
    assert win.rows == again.rows == 20 and np.array(win.view()).tobytes() == before.tobytes()
    assert np.allclose(win.view(latest=True)[3, 1]["xyz"], [1, 2, 3])
    again.close()
    third = Store(tmp_path / "store", n, FACT, stride=2)
    with pytest.raises(ValueError):
        Win(third, slots=4)
    third.close()


def dict_rec(t, n):
    r = blank(wdtype(len(FACT)), n)
    r["win"], r["xyz"][:, 0], r["status"] = t // 5, t, MEASURED
    return r


class Linear:
    factors = FACT

    def rollout(self, tok3, prev, foot3, futs):
        cell = futs[..., 0]
        v = torch.stack([(cell % 5 - 2).float(), -(cell // 5 - 2).float()], -1) * 3
        return foot3[:, -1, None, None, :2] + v.cumsum(2)


def planned(how="omit"):
    torch.manual_seed(0)
    d = Dyn(FACT).eval()
    g = torch.Generator().manual_seed(1)
    tok3 = torch.randint(-60, 60, (2, 3, 15, 20, 64), generator=g, dtype=torch.int8)
    foot3 = torch.tensor([[160.0, 200.0, 1, 1, 0], [100.0, 150.0, 1, 0, 1]])[:, None].repeat(1, 3, 1)
    prev = torch.zeros(2, 2, 9, dtype=torch.long)
    prev[..., 0] = 12
    goals = torch.tensor([[260.0, 200.0], [160.0, 100.0]])
    p = Planner(2, Chunks(2, FACT, 3), samples=64, support=2.0, keep=1.0)
    kw = {"omit": {}, "none": {"goal3": None}, "inactive": {"goal3": Term(Goal3(FACT, c=8, w=16), 2)}}[how]
    h = hashlib.sha256()
    for _ in range(4):
        pads = p(d, [0, 1], tok3, prev, foot3, goals, **kw)
        h.update(np.ascontiguousarray(pads).tobytes())
        for b in p.best:
            h.update(b.numpy().tobytes())
    return h.hexdigest()


def test_the_planner_without_a_3d_term_is_byte_identical_to_before():
    before = "4bd1a8a3c820dc3b8d72ae2d6cac04278edf39922ae697627d8bd282a3ecbf38"
    assert planned("omit") == before and planned("none") == before and planned("inactive") == before


def disp3(futs):
    c = futs[..., 0]
    v = torch.stack([(c % 5 - 2).float() * 10, futs[..., 1].float() * 5, (2 - c // 5).float() * 10], -1)
    return v.cumsum(-2)


class Oracle:
    def __init__(self, goal):
        self.goal = torch.tensor(goal)

    def __call__(self, idx, tok3, prev, foot3, futs, price):
        return price * (self.goal - disp3(futs)[..., -1, :]).norm(dim=-1)


def test_a_planted_oracle_3d_term_moves_the_choice_toward_the_3d_goal():
    foot3 = torch.tensor([[160.0, 200.0, 1, 1, 0]]).repeat(1, 3, 1)
    goals, goal = torch.tensor([[260.0, 200.0]]), [0.0, 0.0, 2000.0]
    a, b = Planner(1, Chunks(1, FACT, 2), samples=256), Planner(1, Chunks(1, FACT, 2), samples=256)
    x, y = a(Linear(), [0], None, None, foot3, goals), b(Linear(), [0], None, None, foot3, goals, goal3=Oracle(goal))
    assert x[0, 0] % 5 - 2 > 0 and y[0, 0] // 5 - 2 < 0
    gain = lambda p: float(disp3(p.best[0][None])[0, -1, 2])
    assert gain(b) > gain(a) + 100


def trainworld(n=4, R=1500, seed=3):
    pads = np.stack([Chunks(1, FACT, seed + e).seq(1, R)[0] for e in range(n)], 1).astype(np.int8)
    c = pads[..., 0].astype(np.float64)
    v = np.stack([(c % 5 - 2) * 10, 5.0 * pads[..., 1], (2 - c // 5) * 10], -1)
    P = np.concatenate([np.zeros((1, n, 3)), np.cumsum(v, 0)[:-1]])
    w, _ = world(P, seed=seed, amount=0.0, scale=(1.0, 1.0))
    w["planned"], w["plan"] = 1, 0
    foot = np.tile(np.array([160, 120, 1, 1, 0], np.float16), (R, n, 1))
    flag = np.zeros((R, n), np.uint8)
    flag[0] = 1
    rec = label(w, foot, np.zeros((R, n), np.uint8), flag, pads, 2, R - HZ[-1])
    return Data(rec, np.zeros((R, n, 15, 20, 8), np.int8), foot, pads), rec


def strata(m, k, scale, r, seed=4):
    rng = np.random.default_rng(seed)
    fut = torch.as_tensor(Chunks(1, FACT, seed).seq(m * k, 20))
    d = disp3(fut)
    pick = rng.integers(0, k, m) + np.arange(m) * k
    g = (d[torch.as_tensor(pick), torch.as_tensor(rng.integers(5, 20, m))] + torch.as_tensor(rng.normal(0, r / 3, (m, 3)), dtype=torch.float32)).repeat_interleave(k, 0)
    ok = ((g[:, None] - d).norm(dim=-1) < r).any(1).numpy()
    prev = torch.zeros(m * k, 2, 9, dtype=torch.long)
    prev[..., 0] = 12
    foot = torch.tensor([160.0, 120.0, 1, 1, 0]).repeat(m * k, 3, 1)
    x = (torch.zeros(m * k, 3, 15, 20, 8, dtype=torch.int8), prev, foot, g, torch.zeros(m * k), fut)
    s = np.repeat(np.arange(m), k)
    return x, s % 8, s, ok


def test_the_3d_goal_term_learns_action_conditioned_ranking_and_its_shuffled_twin_does_not():
    torch.manual_seed(0)
    src, rec = trainworld()
    scale, r, nv = scales(rec)
    assert nv > 1000 and 50 < scale < 400 and 10 < r < scale
    assert len(src.ok) == len(rec)
    model, twin = Goal3(FACT, k=8, c=8, w=64, scale=scale, r=r), Goal3(FACT, k=8, c=8, w=64, scale=scale, r=r)
    threads = torch.get_num_threads()
    torch.set_num_threads(4)
    for m, sh in ((model, False), (twin, True)):
        opt, rng = torch.optim.AdamW(m.parameters(), 4e-3), np.random.default_rng(0)
        for _ in range(800):
            fit_step(m, opt, src, rng, 128, shuffle=sh)
    torch.set_num_threads(threads)
    model.eval(), twin.eval()
    x, body, stratum, ok = strata(60, 8, scale, r)
    assert 40 <= ok.sum() <= len(ok) - 40
    out = evaluate(model, x, body, stratum, ok, twin=twin, boots=300)
    assert out["acc"]["real"] > 0.8 and abs(out["acc"]["twin"] - 0.5) < 0.12 and abs(out["acc"]["blind"] - 0.5) < 0.05
    assert abs(out["acc"]["shuffled"] - 0.5) < 0.15 and out["gain_ci90"]["twin"][0] > 0.1 and out["gain_ci90"]["shuffled"][0] > 0
    term = Term(model, 2)
    term.set(1, x[3][0].tolist(), 0.0)
    c = term([0, 1], x[0][:2], x[1][:2], x[2][:2], x[5][None, :8].repeat(2, 1, 1, 1), 3.0)
    assert c.shape == (2, 8) and (c[0] == 0).all() and (c[1] > 0).all()


def test_the_online_trainer_labels_new_store_rows_and_hot_swaps_the_served_weights(tmp_path):
    n, R = 2, 300
    pads = np.stack([Chunks(1, FACT, 9 + e).seq(1, R)[0] for e in range(n)], 1).astype(np.int8)
    c = pads[..., 0].astype(np.float64)
    P = np.concatenate([np.zeros((1, n, 3)), np.cumsum(np.stack([(c % 5 - 2) * 10, 0 * c, (2 - c // 5) * 10], -1), 0)[:-1]])
    w, _ = world(P, amount=0.0, scale=(1.0, 1.0))
    st = Store(tmp_path / "store", n, FACT)
    win = Win(st)
    foot = np.tile(np.array([160, 120, 1, 1, 0], np.float32), (n, 1))

    def write(lo, hi):
        for t in range(lo, hi):
            win.put(t, w[t])
            st.add(tok=np.zeros((n, 15, 20, 64), np.int8), foot=foot, pad=pads[t], y=np.zeros((n, 4, 2)), flag=np.full(n, t == 0, np.uint8), count=np.full((n, 4), -1), tick=np.full(n, t))
    write(0, 200)
    src = Source(st, win, stride=2)
    src.refresh()
    assert src.rows == 150 and len(src.rec) == n * 74 and len(src.ok) == len(src.rec) and src.lims[0][:2] == (2, 150)
    write(200, R)
    src.refresh()
    assert src.rows == 250 and sorted(set(src.rec["row"][src.rec["body"] == 1].tolist())) == list(range(2, 250, 2))
    scale, r, _ = scales(src.rec)
    model = Goal3(FACT, c=8, w=16, scale=scale, r=r)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    fit = Fit(model, src, "cpu", batch=32, sync=5)
    term = Term(model, n, fit.lock)
    fit.start()
    t0 = time.time()
    while fit.steps < 20 and time.time() - t0 < 60:
        time.sleep(0.1)
    fit.stop = True
    fit.join(10)
    assert fit.steps >= 20 and term.lock is fit.lock and int(model.steps) >= 5
    assert any(not torch.equal(before[k], v) for k, v in model.state_dict().items() if k != "steps")
    st.close()


def test_the_ranking_evaluation_counts_pairs_within_strata_and_bootstraps_bodies():
    r = rank([0, 1, 2, 3], [0, 0, 0, 0], [1, 1, 0, 0], {"real": [3, 1, 2, 0], "flat": [0, 0, 0, 0]}, boots=200)
    assert r["pairs"] == 4 and r["acc"] == {"real": 0.75, "flat": 0.5} and np.isclose(r["gain"]["flat"], 0.25) and not r["adequate"]
    rng = np.random.default_rng(0)
    N = 400
    body, stratum = rng.integers(0, 10, N), rng.integers(0, 40, N)
    ok = rng.random(N) < 0.4
    good = {"real": ok + rng.normal(0, 0.5, N), "blind": rng.normal(0, 1, N), "shuffled": rng.normal(0, 1, N), "wrong": rng.normal(0, 1, N)}
    a = rank(body, stratum, ok, good, boots=500)
    assert a["adequate"] and a["acc"]["real"] > 0.8 and a["pass"] and all(a["gain_ci90"][k][0] > 0.1 for k in ("blind", "shuffled", "wrong"))
    lo, hi = a["ci90"]["real"]
    assert lo < a["acc"]["real"] < hi and hi - lo < 0.1
    b = rank(body, stratum, ok, good | {"real": rng.normal(0, 1, N)}, boots=500)
    assert not b["pass"] and abs(b["acc"]["real"] - 0.5) < 0.08


def test_precommitted_decisions_are_scored_by_own_sensed_arrival_within_the_window():
    P, E7, E9, w, W, foot, ev, flag, pad = scene()
    for t0, g, kind in ((20, None, POINT), (60, [1e5, 0, 0], POINT), (100, None, ENTITY), (25, None, POINT)):
        w["goal"][t0, 1] = (lin(np.linalg.inv(W[1][t0 // 5])) @ (P[t0 + 30, 1] - P[t0, 1])) if g is None else g
        w["gkind"][t0, 1], w["geid"][t0, 1], w["planned"][t0, 1] = kind, 7 if kind == ENTITY else -1, 1
        w["plan"][t0, 1] = pad[t0:t0 + 20, 1]
    w["plan"][25, 1, 5, 0] += 1
    rec = label(w, foot, ev, flag, pad, lim=np.inf)
    sel = precommitted(rec)
    assert sorted(sel["row"].tolist()) == [20, 60, 100] and (sel["kept"] == 20).all()
    E7d = np.linalg.norm((P[101:300, 1] - E7[101:300]) @ lin(np.linalg.inv(W[1][20])).T, axis=-1).min()
    ok, known = reached(w, flag, ev, sel[np.argsort(sel["row"])], r=E7d + 1.0, lim=np.inf)
    assert ok.tolist() == [True, False, True] and known.tolist() == [True, True, True]
    ok, known = reached(w, flag, ev, sel[np.argsort(sel["row"])], r=1e-6, lim=np.inf)
    assert ok.tolist() == [False, False, False] and known.tolist() == [True, True, False]


def test_drive_adds_the_3d_term_to_its_planner_call_and_records_one_window_state_per_tick(tmp_path, monkeypatch):
    from couch.agent import play
    from couch.tests.test_play_permissions import Dyn as Fixed, Refresh
    from couch.tests.test_play_post import Env, Eyes, Flow, Foot, Tokens
    monkeypatch.setattr(play, "Eyes", Eyes)

    class Rec:
        def __init__(self, cost):
            self.cost, self.calls, self.ticks = cost, [], []

        def term(self, idx, tok3, prev, foot3, futs, price):
            self.calls.append((list(idx), tuple(futs.shape), price))
            return self.cost(futs)

        def tick(self, tick, plan, planned, env):
            self.ticks.append((tick, planned.copy(), [b is not None for b in plan.best]))

    sent = []
    for k, h in enumerate((None, Rec(lambda f: torch.zeros(f.shape[:2])), Rec(lambda f: torch.where(torch.arange(f.shape[1]) == f.shape[1] - 2, 1e6, 0.0).expand(f.shape[0], -1)))):
        run = tmp_path / str(k)
        run.mkdir()
        env = Env(run, 2, 6)
        play.drive(env, run, 1, Tokens(), Foot(), Flow(), Fixed(), loop=Refresh("goal"), device="cpu", film=0, samples=16, hands3d=h)
        sent.append(np.stack(env.sent))
        if h is not None:
            assert len(h.calls) == len(h.ticks) >= 3 and all(c == ([0, 1], (2, 16, H, len(FACT)), 3.0) for c in h.calls)
            assert all(p.all() and all(b) for _, p, b in h.ticks) and [t for t, _, _ in h.ticks] == sorted(set(t for t, _, _ in h.ticks))
    assert np.array_equal(sent[0], sent[1]) and not np.array_equal(sent[0], sent[2])
