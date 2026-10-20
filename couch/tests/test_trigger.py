import collections
import json

import numpy as np
import torch

from couch.agent.trigger import Ensemble, Trigger, auc, features, stop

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
            assert pads is trig.arms[i]["pads"]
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
