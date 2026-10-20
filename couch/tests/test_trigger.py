import collections
import json

import numpy as np
import torch

from couch.agent.trigger import Ensemble, Trigger, auc, features, stop, thompson, warp

PADS = np.zeros((6, 9), np.int8)
torch.set_num_threads(8)


def rows(run):
    out = collections.defaultdict(list)
    for line in open(run / "trigger.jsonl"):
        o = json.loads(line)
        out["row" if "row" in o else next(iter(o))].append(o)
    return out


def world(n, rng):
    foot = torch.tensor(np.c_[rng.uniform(40, 280, n), rng.uniform(40, 200, n), np.ones(n), np.full(n, .9), np.full(n, .1)], dtype=torch.float32)
    d = rng.uniform(0, 40, n)
    a = rng.uniform(0, 2 * np.pi, n)
    target = foot[:, :2] + torch.tensor(np.c_[d * np.cos(a), d * np.sin(a)], dtype=torch.float32)
    tok3 = torch.randint(-60, 60, (n, 3, 15, 20, 64), dtype=torch.int8)
    return foot, target, tok3, d


def feats(foot, target, tok3, rng):
    fhist = foot[:, None, :2].repeat(1, 10, 1) + torch.randn(len(foot), 10, 2)
    return features(foot[:, None].repeat(1, 3, 1), fhist, target, rng.integers(0, 50, len(foot)), tok3)


def test_features_shape_and_target_patch():
    rng = np.random.default_rng(0)
    foot, target, tok3, d = world(4, rng)
    f = feats(foot, target, tok3, rng)
    assert f.shape == (4, 75) and torch.isfinite(f).all()
    assert torch.allclose(f[:, 7], torch.as_tensor(d, dtype=torch.float32) / 100, atol=1e-4)
    t = target[0].long() // 16
    g = tok3[0, -1, max(t[1] - 2, 0):t[1] + 3, max(t[0] - 2, 0):t[0] + 3].float().mean((0, 1)) * 4 / 127
    assert torch.allclose(f[0, 11:], g, atol=1e-5)


def test_auc_ties_and_order():
    assert auc([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]) == 0.75
    assert auc([0.5, 0.5, 0.5], [0, 1, 0]) == 0.5


def test_stop_follows_the_rule_along_logged_wait_paths():
    q = np.array([[0.1, 0.5, 0.2, 0.0, 0.6, 0.4]])
    w = np.array([[0.3, 0.3, 0.3, 0.2, 0.7, 0.1]])
    c = stop(q, w, np.array([False, False, False, False, True, False]), np.array([1, 2, -1, 4, -2, -2]))
    assert np.allclose(c, [[0.5, 0.0, 0.0, 0.7, 0.0, 0.0]])
    c = stop(q, np.zeros_like(w), np.zeros(6, bool), np.array([1, 2, -1, 4, 5, -1]))
    assert np.allclose(c, [[0.5, 0.2, 0.0, 0.6, 0.4, 0.0]])


def test_toy_head_learns_window_age_and_distance_shuffled_does_not(tmp_path):
    n, rng = 16, np.random.default_rng(1)
    torch.manual_seed(0)
    trig = Trigger(n, tmp_path, "cpu", seed=3, every=100, sample=1024, sweeps=3)
    for i in range(n):
        trig.arm(i, 0, "post", PADS, "jump over the centre of the post and pound it", "the post sinks")
    foot, target, tok3, d = world(n, rng)
    age, rest, live, tick = np.zeros(n, int), np.zeros(n, int), 0, 0
    labels = {}
    while len(trig.data["y"]) < 500:
        window = rest == 0
        f = feats(foot, target, tok3, rng)
        fire = trig.step(tick, window, f)
        live += window.sum()
        for i, fid, pads in trig.last_fired():
            assert np.array_equal(pads, trig.arms[i]["pads"])
            yes = 7 <= age[i] <= 9 and d[i] < 20
            labels[fid] = yes
            trig.outcome(fid, yes, "toy")
            if trig.job is not None:
                trig.job.join()
        end = window & (fire | (age >= 19))
        age = np.where(window, age + 1, 0)
        rest = np.where(end, 3, np.maximum(rest - 1, 0))
        if end.any():
            nf, nt, nk, nd = world(n, rng)
            m = torch.as_tensor(end)
            foot, target, tok3, d = torch.where(m[:, None], nf, foot), torch.where(m[:, None], nt, target), torch.where(m[:, None, None, None, None], nk, tok3), np.where(end, nd, d)
            age[end] = 0
        tick += 1
    gate = trig.train()
    assert gate["auc"] >= 0.75 and gate["auc_shuf"] < 0.6 and gate["pass"], gate
    log = rows(tmp_path)
    r = log["row"]
    assert len(r) == live and (tmp_path / "trigger_feats.f32").stat().st_size == live * 4 * (75 + 1 + 256)
    assert [x["row"] for x in r] == list(range(live))
    uni = [x for x in r if x["mode"] == "uniform"]
    assert {x["p_fire"] for x in uni} <= {trig.hazard, 0.0}
    on = [x for x in uni if x["p_fire"] > 0]
    rate = np.mean([x["fired"] for x in on])
    assert abs(rate - trig.hazard) < 3 * np.sqrt(trig.hazard * (1 - trig.hazard) / len(on))
    head = [x for x in r if x["mode"] == "head"]
    assert head, "the head was never admitted"
    for p in sorted({x["p_fire"] for x in head}):
        k = [x["fired"] for x in head if x["p_fire"] == p]
        if p in (0.0, 1.0):
            assert all(k) == (p == 1.0) and any(k) == (p == 1.0)
        elif len(k) >= 30:
            assert abs(np.mean(k) - p) < 4 * np.sqrt(p * (1 - p) / len(k))
    by = {x["fid"]: x["mode"] for x in r if x["fired"]}
    h = [labels[f] for f, m in by.items() if m == "head"]
    u = [labels[f] for f, m in by.items() if m == "uniform"]
    assert np.mean(h) > 2 * np.mean(u), (np.mean(h), np.mean(u))


def test_shuffled_head_and_exact_head_propensity(tmp_path):
    n = 6
    trig = Trigger(n, tmp_path, "cpu", holdout=0.0, min_gap=1, seed=0)
    for i in range(n):
        trig.arm(i, 0, "k", PADS, "t", "")
    torch.manual_seed(0)
    net = Ensemble(5, 75 + 1 + 256).eval()
    wait = Ensemble(5, 75 + 1 + 256).eval()
    with torch.no_grad():
        wait.lin.normal_(0, 0.05)
    trig.head, trig.admitted = {"q": net, "w": wait, "tau": 0.5}, True
    for t in range(40):
        trig.step(t, np.ones(n, bool), torch.randn(n, 75))
    x = torch.from_numpy(np.fromfile(tmp_path / "trigger_feats.f32", np.float32).reshape(-1, 75 + 1 + 256))
    with torch.no_grad():
        p = (torch.sigmoid(net(x)) >= torch.sigmoid(wait(x))).float().mean(0).numpy()
    r = rows(tmp_path)["row"]
    assert all(o["mode"] == "head" for o in r)
    assert np.allclose([o["p_fire"] for o in r], p)
    assert sum(o["fired"] for o in r) > 0 and all(o["p_fire"] > 0 for o in r if o["fired"])


def test_min_gap_disarm_window_age_and_resume(tmp_path):
    trig = Trigger(2, tmp_path, "cpu", hazard=1.0, min_gap=5, seed=0)
    trig.arm(0, 0, "a", PADS, "x", "")
    fired = [bool(trig.step(t, np.array([True, True]), torch.zeros(2, 75))[0]) for t in range(12)]
    assert fired == [True, False, False, False, False, True, False, False, False, False, True, False]
    r = rows(tmp_path)["row"]
    assert all(o["body"] == 0 for o in r) and [o["age"] for o in r] == list(range(12))
    trig.step(12, np.array([False, False]), torch.zeros(2, 75))
    trig.step(13, np.array([True, False]), torch.zeros(2, 75))
    assert rows(tmp_path)["row"][-1]["age"] == 0
    trig.disarm(0, "left")
    assert not trig.armed(0) and not trig.step(20, np.array([True, True]), torch.zeros(2, 75)).any()
    for f in list(trig.pending):
        trig.outcome(f, f % 2 == 0, "test")
    trig.outcome(999, True, "unknown")
    trig.head = {"q": Ensemble(5, 332).eval(), "w": None, "tau": 0.3}
    trig.save()
    other = Trigger(2, tmp_path, "cpu")
    assert other.load()
    assert other.fid == trig.fid and other.data["y"] == trig.data["y"] and torch.equal(torch.stack(other.data["x"]), torch.stack(trig.data["x"]))
    x = torch.randn(3, 332)
    assert torch.equal(other.head["q"](x), trig.head["q"](x)) and other.head["w"] is None and other.head["tau"] == 0.3
    assert other.rng.random() == trig.rng.random()


def program():
    p = np.zeros((53, 9), np.int64)
    p[:, 0], p[8, 1], p[21, 3], p[40:43, 0] = 12, 1, 1, 7
    return p


def test_warp_scales_only_neutral_waits_and_keeps_one_tick():
    p = program()
    q = warp(p, 0.25, 12)
    assert len(q) == 2 + 1 + 3 + 1 + 5 + 3 + 3 and np.flatnonzero(q[:, 1:].any(1)).tolist() == [2, 6] and (q[:, 0] == 7).sum() == 3
    assert np.array_equal(warp(p, 1.0, 12), p) and len(warp(p, 1.5, 12)) == 12 + 1 + 18 + 1 + 27 + 3 + 15
    one = np.array([[12, 1, 0], [12, 0, 0], [12, 0, 1]])
    assert np.array_equal(warp(one, 0.25, 12), one)


def test_thompson_matches_sampling():
    c = np.array([[5.0, 3], [0, 9], [1, 1], [0, 0]])
    d = np.random.default_rng(0).beta(1 + c[:, :1], 1 + c[:, 1:], (4, 200000))
    assert np.allclose(thompson(c), np.bincount(d.argmax(0), minlength=4) / d.shape[1], atol=0.005)
    assert np.allclose(thompson(np.zeros((4, 2))), 0.25)


def test_toy_only_the_fastest_variant_works_posterior_concentrates_propensities_exact(tmp_path):
    n, p = 8, program()
    trig = Trigger(n, tmp_path, "cpu", hazard=1.0, min_gap=1, seed=2, every=10 ** 9)
    for i in range(n):
        trig.arm(i, 0, "post", p, "jump over the post and pound it", "the post sinks")
    counts, logged = np.zeros((4, 2)), []
    for t in range(40):
        before = counts.copy()
        trig.step(t, np.ones(n, bool), torch.zeros(n, 75))
        rows = {o["fid"]: o for o in rows_now(tmp_path) if o.get("fid") and o["tick"] == t}
        for i, fid, pads in trig.last_fired():
            o = rows[fid]
            k = trig.warps.index(o["w"])
            assert np.array_equal(pads, warp(p, o["w"], 12)) and o["p_w"] == o["p_ws"][k]
            if o["wmode"] == "thompson":
                assert before.sum() >= trig.wmin and np.allclose(o["p_ws"], thompson(before))
            else:
                assert o["p_ws"] == [0.25] * 4
            logged.append((t, o["wmode"], k, o["p_ws"]))
            yes = o["w"] == 0.25
            counts[k, 0 if yes else 1] += 1
            trig.outcome(fid, yes, "toy")
    assert np.array_equal(trig.beta["post"], counts)
    assert thompson(counts)[0] > 0.99 and trig.stats()["trig_w"]["post"][0] > 0.8
    th = [x for x in logged if x[1] == "thompson"]
    late = [x for x in th if x[0] >= 20]
    assert abs(len(th) / sum(x[0] > 1 for x in logged) - 0.7) < 0.1 and np.mean([x[2] == 0 for x in late]) > 0.9
    exp, obs = np.sum([x[3] for x in th], 0), np.bincount([x[2] for x in th], minlength=4)
    var = np.sum([np.array(x[3]) * (1 - np.array(x[3])) for x in th], 0)
    assert (np.abs(obs - exp) <= 4 * np.sqrt(var) + 1).all()
    trig.save()
    st = torch.load(tmp_path / "trigger.pt", weights_only=False)
    assert st["warps"] == [0.25, 0.5, 1.0, 1.5]
    del st["warps"], st["beta"]
    torch.save(st, tmp_path / "old.pt")
    old, new = Trigger(n, tmp_path / "a", "cpu"), Trigger(n, tmp_path / "b", "cpu")
    assert old.load(tmp_path / "old.pt") and old.beta == {} and old.fid == trig.fid
    assert new.load(tmp_path / "trigger.pt") and np.array_equal(new.beta["post"], counts)


def rows_now(run):
    return [json.loads(line) for line in open(run / "trigger.jsonl")]
