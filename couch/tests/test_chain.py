import json
from concurrent.futures import Future
from pathlib import Path

import numpy as np
import pytest
import torch

from couch.agent.chain import STAR, Chain, Judge, Labeller, ask_author, attach, embed, fit_judge, obj, parse_box, parse_look, parse_sheet, repair, strip

CHAIN = {"star": "S", "where": "course", "why": "", "conditions": [
    {"text": "a", "kind": "frame", "counter": None, "gain": None},
    {"text": "b", "kind": "clip", "counter": None, "gain": None},
    {"text": "two coins", "kind": "counter", "counter": "coins", "gain": 2},
    {"text": "star", "kind": "counter", "counter": "stars", "gain": 1}]}


class Fake:
    def __init__(self, n):
        self.texts, self.thr, self.logit = ["a", "b"], np.array([0.5, 0.5]), torch.full((n, 2), -9.0)

    def __call__(self, cur, prev):
        return self.logit.clone()


def eye(t):
    return np.eye(len(t), 64, dtype=np.float32)


def rig(n=2, lag=2, gamma=1.0):
    c = Chain(n, chain=CHAIN, device="cpu", base=0.0, lag=lag, embedder=eye, gamma=gamma)
    j = Fake(n)
    c.set(j)
    return c, j


def tick(c, d=(0, 0), picks=(0, 0), star=(0, 0), stars=(-1, -1), patches=None):
    n = c.n
    return c(torch.zeros(n, 300, 8) if patches is None else patches, np.zeros((n, 240, 320, 3), np.uint8), {"picks": np.array(picks), "star": np.array(star, bool), "stars": np.array(stars)}, np.array(d, bool), np.ones(n, bool))


def test_staged_payment():
    c, j = rig()
    j.logit[0, 0] = 9.0
    r = [tick(c) for _ in range(4)]
    assert [x[0][0] for x in r] == [0, 0, 2, 0] and [bool(x[1][0]) for x in r] == [False, False, True, False]
    assert r[2][3].tolist() == [1, 0] and r[1][2][0].argmax() == 0 and r[2][2][0].argmax() == 1
    assert all(x[0][1] == 0 for x in r)
    j.logit[0, 1] = 9.0
    r = [tick(c) for _ in range(3)]
    assert [x[0][0] for x in r] == [0, 0, 4]
    assert tick(c, picks=(1, 0))[0][0] == 0
    r = tick(c, picks=(2, 0))
    assert r[0][0] == 8 and r[3][0] == 3
    r = tick(c, star=(1, 0))
    assert r[0][0] == 0 and r[1][0] and r[3][0] == 4 and r[2][0].argmax() == 3
    assert tick(c, star=(1, 0))[0][0] == 0


def test_reset_order_and_clip_lag():
    c, j = rig(lag=2)
    j.logit[:, 1] = 9.0
    r = [tick(c) for _ in range(5)]
    assert [x[0][0] for x in r] == [0, 0, 0, 0, 4]
    j.logit[:, 0] = 9.0
    assert all(tick(c)[0][0] == 0 for _ in range(4))
    r = [tick(c, d=(1, 0))] + [tick(c) for _ in range(4)]
    assert [x[0][0] for x in r] == [-4, 0, 2, 0, 4] and [x[0][1] for x in r] == [0, 0, 0, 0, 0]
    assert c.chains[0]["lives"] == 1 and c.chains[0]["reached"].tolist() == [1, 3, 0, 0]


def test_counter_skips_ahead_and_suspension():
    c, j = rig()
    r = tick(c, picks=(3, 2))
    assert r[0].tolist() == [8, 8] and r[3].tolist() == [3, 3]
    c, j = rig()
    for _ in range(8):
        c.lab.hist.setdefault("a", __import__("collections").deque(maxlen=20)).append(0)
    assert c.lab.suspended("a")
    j.logit[0, 0] = 9.0
    assert all(tick(c)[0][0] == 0 for _ in range(5))
    c.lab.hist.clear()
    assert [tick(c)[0][0] for _ in range(3)] == [0, 0, 2]


def test_new_chain_on_star_rise():
    c, j = rig()
    other = dict(CHAIN, star="T")
    tick(c, stars=(0, 0))
    tick(c, stars=(1, 0))
    assert c.taken == [[], []] and c.chains[0]["rises"] == 1 and c.cid.tolist() == [0, 0]
    c.strong = Namer({"star": "S", "sure": True})
    tick(c, stars=(2, 0))
    c.asks[frozenset({"S"})] = f = Future()
    tick(c)
    assert c.taken[0] == ["S"] and c.taken[1] == [] and c.by == {"S": "stars"} and c.cid.tolist() == [0, 0]
    f.set_result(other)
    tick(c)
    assert c.cid.tolist() == [1, 0] and c.chains[1]["star"] == "T" and c.chains[1]["key"] == frozenset({"S"})
    assert "rose 1 times without" in c.notes(c.chains[0])


class Namer:
    def __init__(self, *answers):
        self.answers, self.texts, self.images = list(answers), [], []

    def ask(self, text, images=(), key=None, effort=None):
        self.texts.append(text)
        self.images.append(images)
        f = Future()
        f.set_result(self.answers.pop(0) if len(self.answers) > 1 else self.answers[0])
        return f


def test_repair():
    assert repair(None) is None and repair({"conditions": "x"}) is None
    a = {"star": "Behind the gate", "where": "BoB", "why": "w", "conditions": [
        {"text": "Mario near the gate", "kind": "frame"}, {"text": "bad", "kind": "smell"}, "junk", {"text": "", "kind": "frame"},
        {"text": "red coin", "kind": "counter", "counter": "coins", "gain": "2"}, {"text": "lives", "kind": "counter", "counter": "lives", "gain": 1},
        {"text": "coins none", "kind": "counter", "counter": "coins", "gain": None}, {"text": "Mario near the gate", "kind": "clip"},
        {"text": "star grabbed", "kind": "counter", "counter": "stars", "gain": 1}, {"text": "post lower", "kind": "clip"}]}
    c = repair(a)
    assert [q["text"] for q in c["conditions"]] == ["Mario near the gate", "red coin", "post lower", "star grabbed"]
    assert c["conditions"][1]["gain"] == 2 and c["conditions"][-1] == {"text": "star grabbed", "kind": "counter", "counter": "stars", "gain": 1, "object": None}
    c = repair({"conditions": [{"text": f"c{k}", "kind": "frame"} for k in range(9)]})
    assert len(c["conditions"]) == 10 and c["conditions"][-1] == dict(STAR, object=None)
    c = repair({"star": "the key", "conditions": [{"text": "beside the boss", "kind": "frame"}, {"text": "the boss falls", "kind": "clip"}, {"text": "Mario holds the key up", "kind": "clip"}]})
    assert [q["text"] for q in c["conditions"]] == ["beside the boss", "the boss falls", "Mario holds the key up"] and c["conditions"][-1]["kind"] == "clip"
    c = repair({"conditions": [{"text": "the lid opens", "kind": "clip"}, {"text": "x", "kind": "frame"}]})
    assert [q["kind"] for q in c["conditions"]] == ["clip", "frame", "counter"]
    c = repair({"conditions": [{"text": f"c{k}", "kind": "frame"} for k in range(30)]})
    assert len(c["conditions"]) == 16


def test_parse():
    a = [{"sample": 1, "answers": [True, "false", None]}, {"sample": "2", "answers": [False, False]}, {"sample": 9, "answers": [1, 1, 1]}, "x", {"sample": 3, "answers": ["yes", "no", "?"]}]
    assert parse_sheet(a, 3, 3) == [[1, 0, -1], None, [1, 0, -1]]
    assert parse_sheet({"samples": a}, 3, 3)[0] == [1, 0, -1] and parse_sheet(None, 2, 1) == [None, None]
    assert parse_look({"true": True}) == 1 and parse_look({"true": False}) == 0 and parse_look({"true": None}) == -1 and parse_look("x") == -1


class FakeS2:
    def __init__(self, sheet, look, box=(), attach=None):
        self.sheet, self.look, self.box, self.attach, self.asked, self.texts = sheet, look, list(box), attach, [], []

    def ask(self, text, frames=(), key=None, **kw):
        self.asked.append(key)
        self.texts.append(text)
        f = Future()
        f.set_result(self.sheet if key == "sheet" else self.box.pop(0) if key == "box" else self.attach if key == "attach" else self.look)
        return f


def test_labeller_second_look_and_audit(tmp_path):
    s2 = FakeS2([{"sample": 1, "answers": [True, False]}, {"sample": 2, "answers": [True, True]}], {"true": False})
    lab = Labeller(None, tmp_path / "store", "G", wait=0.0, compact=False)
    lab.s2 = s2
    conds = (("a", "frame"), ("b", "clip"))
    for k in range(2):
        lab.offer(k, k, np.zeros((240, 320, 3), np.uint8), np.full((300, 8), k, np.float16), np.zeros((300, 8), np.float16), "random", conds)
    for _ in range(4):
        lab.step()
    assert s2.asked == ["sheet", "look", "look", "look"] and len(lab.store) == 2
    assert [s["lab"] for s in lab.store] == [{"a": 0, "b": 0}, {"a": 0, "b": 0}]
    s2.look = {"true": True}
    lab.audit(0, 5, ("a", "frame"), np.zeros((240, 320, 3), np.uint8), np.ones((300, 8), np.float16), np.zeros((300, 8), np.float16))
    lab.step()
    lab.step()
    assert lab.store[-1]["lab"] == {"a": 1} and list(lab.hist["a"]) == [1] and lab.positives("a") == 1
    lab.save()
    back = Labeller(None, tmp_path / "store", compact=False)
    assert len(back.store) == 3 and back.store[-1]["lab"] == {"a": 1} and back.kinds == {"a": "frame", "b": "clip"}
    cur, prev, y, g = back.tensors(["a", "b"], "cpu")
    assert cur.shape == (3, 300, 8) and y.tolist() == [[0, 0], [0, 0], [1, -1]] and g == ["env0", "env1", "env0"]


def test_fit_judge_learns():
    rng = np.random.default_rng(0)
    n = 240
    y = (rng.random((n, 2)) < 0.3).astype(np.int8)
    y[rng.random((n, 2)) < 0.1] = -1
    cur = rng.normal(size=(n, 300, 8)).astype(np.float32)
    prev = rng.normal(size=(n, 300, 8)).astype(np.float32)
    cur[:, :30, 0] += 3 * (y[:, :1] == 1)
    prev[:, 100:130, 1] += 3 * (y[:, 1:] == 1)
    v = fit_judge(cur, prev, y, ["a", "b"], ["frame", "clip"], [str(k % 40) for k in range(n)], steps=300, batch=64, device="cpu")
    j = Judge.load(v)
    assert all(r["auc"] > 0.9 for r in v["report"]), v["report"]
    assert np.isfinite(j.thr).all() and all(r["prec"] >= 0.85 for r in v["report"])
    assert j(torch.as_tensor(cur[:4]), torch.as_tensor(prev[:4])).shape == (4, 2)


def test_embed_deterministic():
    hub = Path.home() / ".cache" / "huggingface" / "hub" / "models--unsloth--embeddinggemma-300m"
    if not hub.exists():
        pytest.skip("embeddinggemma-300m not in the local cache")
    a = embed(["Mario stands on the wooden post", "the star counter rises by 1"])
    b = embed(["the star counter rises by 1"])
    assert a.shape == (2, 64) and a.dtype == np.float32 and np.allclose(np.linalg.norm(a, axis=1), 1, atol=1e-5)
    assert np.array_equal(a[1], b[0]) and abs(float(a[0] @ a[1])) < 0.99


class Box:
    text, thr = "the thing", 0.5

    def __init__(self, n):
        self.h = torch.zeros(n)

    def top(self, patches, thr):
        return (self.h > 0).float(), None, self.h

    def __call__(self, patches):
        return (self.h > 0).float(), None, self.h


def test_object_potential():
    c, j = rig()
    b = Box(2)
    c.spots, c.names, c.top = [b], [b.text], 2.0
    c.chains[0]["obj"] = np.array([0] + [-1] * (len(c.chains[0]["conditions"]) - 1))
    r = [tick(c)[0].copy()]
    for h in (12.0, 24.0, 96.0, 6.0, 48.0):
        b.h[:] = h
        r.append(tick(c)[0].copy())
    r.append(tick(c, d=(1, 0))[0].copy())
    r.append(tick(c)[0].copy())
    np.testing.assert_allclose(np.array(r), [[0, 0], [.5, .5], [.5, .5], [1, 1], [-1.75, -1.75], [1.75, 1.75], [0, 0], [0, 0]], atol=1e-6)


def test_potential_follows_current_object():
    c, j = rig()
    near, far = Box(2), Box(2)
    c.spots, c.names, c.ahead = [near, far], ["near", "far"], 1
    c.chains[0]["obj"] = np.array([0, 1, -1, -1])
    near.h[:] = 48.0
    assert tick(c)[0][0] == pytest.approx(2.0)
    far.h[:] = 36.0
    assert tick(c)[0][0] == pytest.approx(0.0) and c.phi[0] == pytest.approx(1.0) and c.near[0] == pytest.approx(1.0)
    assert 0 in c.anchor[0] and 1 not in c.anchor[0]


def test_shaping_nets_zero_per_life():
    c, j = rig(gamma=0.998)
    b = Box(2)
    c.spots, c.names = [b], [b.text]
    c.chains[0]["obj"] = np.array([0, -1, -1, -1])
    other = c.add(dict(CHAIN, star="T"), frozenset())
    for life in range(3):
        r = []
        for t in range(12):
            b.h[:] = 0.0 if life == 1 else 8.0 * t
            j.logit[0, 0] = 9.0 if life == 1 and t >= 4 else -9.0
            r.append(tick(c)[0][0])
        b.h[:], j.logit[0, 0] = 0.0, -9.0
        if life == 2:
            c.asks[frozenset()] = other
            c.restart(0, other)
        r.append(tick(c, d=(life < 2, 0))[0][0])
        assert max(r) > 0.01 and abs(sum(0.998 ** k * x for k, x in enumerate(r))) < 1e-4, (life, r)
    assert c.chains[0]["reached"][0] == 1 and c.cid[0] == other


OBJ = dict(CHAIN, conditions=[dict(CHAIN["conditions"][0], object="the red door"), dict(CHAIN["conditions"][1], object="the thing")] + CHAIN["conditions"][2:])


def test_object_names():
    names = ["the wooden post the Chain Chomp is chained to"]
    assert obj({"object": "The wooden post the chain chomp is chained to"}, names) == names[0]
    assert obj({"object": " the  big\nred door of the castle with a star "}, names) == "the big red door of the castle with"
    assert obj({"object": "null"}) is None and obj({}) is None and obj(None) is None
    assert repair({"conditions": [{"text": "x", "kind": "frame", "object": "a Door"}]}, names)["conditions"][0]["object"] == "a Door"
    s2 = FakeS2(None, None, attach={"objects": ["THE WOODEN POST THE CHAIN CHOMP IS CHAINED TO", "the painting", None, "null"]})
    c = attach(s2, {"conditions": [{"text": t} for t in "abcd"]}, names)
    assert [q["object"] for q in c["conditions"]] == [names[0], "the painting", None, None]
    ask_author(s2, "B", [])
    assert "detectors for these objects: []" in s2.texts[-1] and "otherwise a new name of at most 8 words" in s2.texts[-1]
    assert parse_box({"box": [100, 60, 300, 260], "n": 1}) == (50, 30, 150, 130) and parse_box({"box": None}) is None
    assert parse_box({"box": [600, 400, 700, 500]}) == (300, 200, 320, 240)
    assert all(parse_box(a) is False for a in (None, "x", {}, {"box": [1, 2, 3]}, {"box": ["a", 1, 2, 3]}, {"box": [10, 10, 5, 20]}))


def test_unknown_object_registers_and_blocks(tmp_path):
    c = Chain(2, chain=OBJ, run=tmp_path, device="cpu", base=0.0, lag=2, embedder=eye, gamma=1.0)
    j = Fake(2)
    c.set(j)
    assert c.chains[0]["obj"].tolist() == [-2, -3, -1, -1] and c.known() == ["the red door", "the thing"]
    assert {k: o["texts"] for k, o in c.lab.objs.items()} == {"the red door": {"a"}, "the thing": {"b"}} and c.lab.pending() == ["the red door", "the thing"]
    b = Box(2)
    c.spots, c.names, c.ver, c.top = [b], [b.text], c.ver + 1, 2.0
    tick(c)
    assert c.chains[0]["obj"].tolist() == [-2, 0, -1, -1]
    for h, want in ((12.0, 0.5), (48.0, 1.5), (96.0, 0.0)):
        b.h[:] = h
        assert tick(c)[0][0] == pytest.approx(want)
    j.logit[0, 0] = 9.0
    assert [tick(c)[0][0] for _ in range(3)] == [0, 0, 2] and c.stage[0] == 1 and c.bank[0] == 2
    b.h[:] = 24.0
    assert tick(c)[0][0] == pytest.approx(-1.0)
    assert tick(c, d=(1, 0))[0][0] == pytest.approx(-2.0)
    b.h[:] = 48.0
    assert tick(c)[0][0] == pytest.approx(1.0)


def test_labeller_boxes_follow_visibility(tmp_path):
    boxes = [{"box": [100, 60, 300, 260], "n": 1}, {"box": None, "n": 0}, {"box": [200, 100, 400, 300], "n": 1}]
    sheet = [{"sample": 1, "answers": [False, True]}, {"sample": 2, "answers": [False, True]}, {"sample": 3, "answers": [False, False]}, {"sample": 4, "answers": [False, None]}]
    s2 = FakeS2(sheet, {"true": False}, boxes)
    lab = Labeller(None, tmp_path / "store", "G", wait=0.0, rate=8, objects=tmp_path / "objects", compact=False)
    lab.s2, lab.focus = s2, 1.0
    frame = np.zeros((240, 320, 3), np.uint8)

    def cur(k):
        x = np.zeros((300, 8), np.float16)
        x[:, k] = 1
        return x

    offer = lambda k, t: lab.offer(k, t, frame, cur(k), cur(k), "random", (("a", "frame"),), ctx="C ")
    lab.want("red door", ["a"])
    for k in range(4):
        offer(k, k)
    lab.step()
    assert s2.asked == ["sheet"] and "2. red door is visible in NOW" in s2.texts[0] and s2.texts[0].startswith("G\n\nC You label") and not lab.bq
    lab.step()
    o = lab.objs["red door"]
    assert [nm for _, nm in lab.bq] == [] and s2.asked[1:] == ["box", "box"] and '"red door" that is nearest to the avatar' in s2.texts[1]
    assert [(r["src"], r["box"]) for r in o["rows"]] == [("env2:2", None)] and len(lab.store) == 4
    lab.step()
    assert sorted((r["src"], r["box"]) for r in o["rows"]) == [("env0:0", (50, 30, 150, 130)), ("env1:1", None), ("env2:2", None)] and lab.nbox("red door") == 1
    assert o["nulls"] in (0, 1) and lab.calls["nulls"] == 2 and all("cur" not in r for r in o["rows"])
    lab.save()
    back = Labeller(None, tmp_path / "store", objects=tmp_path / "objects", compact=False)
    rows = back.objs["red door"]["rows"]
    assert sorted((r["src"], r["box"]) for r in rows) == sorted((r["src"], r["box"]) for r in o["rows"]) and back.pending() == ["red door"] and back.store[0]["ctx"] == "C "
    s2.sheet = [{"sample": 1, "answers": [False, True]}]
    offer(0, 9)
    o["fit"] = True
    lab.sent.clear()
    lab.step()
    assert "visible" not in s2.texts[-1] and not lab.pending()


def test_box_scheduler_is_not_pinned_by_an_invisible_object():
    class S2:
        def __init__(self):
            self.boxes = {"seen": 0, "ghost": 0}

        def ask(self, text, frames=(), key=None, **kw):
            f = Future()
            if key == "box":
                name = "ghost" if '"ghost"' in text else "seen"
                self.boxes[name] += 1
                f.set_result({"box": None if name == "ghost" else [100, 60, 300, 260], "n": 1})
            else:
                f.set_result([{"sample": k, "answers": [False, True, True]} for k in range(1, 5)])
            return f

    s2 = S2()
    lab = Labeller(None, rate=8, wait=0.0, inflight=1000, boxes=0.5)
    lab.s2 = s2
    lab.want("seen", ["a"])
    lab.want("ghost", ["a"])
    frame, cur = np.zeros((240, 320, 3), np.uint8), np.zeros((300, 8), np.float16)
    for round_ in range(60):
        lab.sent.clear()
        for k in range(4):
            lab.offer(k, round_ * 4 + k, frame, cur, cur, "random", (("a", "frame"),))
        for _ in range(12):
            lab.step()
    assert s2.boxes["seen"] >= 150 and 5 <= s2.boxes["ghost"] < s2.boxes["seen"] / 3, s2.boxes
    assert lab.objs["ghost"]["nulls"] >= 5 and lab.nbox("seen") == s2.boxes["seen"]


def test_object_rows_cap_drops_oldest_boxless():
    lab = Labeller(None, ocap=2, compact=False)
    lab.want("door")
    s = {"now": np.zeros((240, 320, 3), np.uint8), "f": np.zeros(8, np.float32)}
    for k, b in enumerate((None, [100, 60, 300, 260], None, [0, 0, 20, 20])):
        f = Future()
        f.set_result({"box": b})
        lab.finish(f, "box", (dict(s, src=f"env0:{k}"), "door"))
    assert [r["src"] for r in lab.objs["door"]["rows"]] == ["env0:1", "env0:3"] and lab.pending() == ["door"] and lab.objs["door"]["nulls"] == 0


def test_store_evicts_dead_texts_first_and_keeps_negatives():
    lab = Labeller(None, cap=6)
    lab.live = {"b"}
    cur = np.zeros((300, 8), np.float16)
    for k in range(4):
        lab.commit({"now": None, "before": None, "cur": cur, "prev": cur, "lab": {"a": 1}, "why": "random", "ctx": "A", "src": f"env0:{k}", "conds": (("a", "frame"),)})
    for k in range(4, 12):
        lab.commit({"now": None, "before": None, "cur": cur, "prev": cur, "lab": {"b": int(k % 2 == 0)}, "why": "random", "ctx": "B", "src": f"env0:{k}", "conds": (("b", "frame"),)})
    srcs = [s["src"] for s in lab.store]
    assert len(lab.store) == 6 and not any("a" in s["lab"] for s in lab.store) and srcs == [f"env0:{k}" for k in range(6, 12)]
    for k in range(12, 20):
        lab.commit({"now": None, "before": None, "cur": cur, "prev": cur, "lab": {"b": 1}, "why": "random", "ctx": "B", "src": f"env0:{k}", "conds": (("b", "frame"),)})
    neg = [s["src"] for s in lab.store if s["lab"]["b"] == 0]
    assert len(lab.store) == 6 and len(neg) == 3 and lab.stats()["negatives"] == 3
    for x in lab.store:
        x["saved"] = True
    lab.store[0]["saved"] = False
    lab.commit({"now": None, "before": None, "cur": cur, "prev": cur, "lab": {"b": 1}, "why": "random", "ctx": "B", "src": "env0:99", "conds": (("b", "frame"),)})
    assert lab.store[0]["saved"] is False and len(lab.store) == 6


def scene(rng, h=None, r=8, col=10):
    x = rng.normal(size=(15, 20, 8)).astype(np.float32)
    if h:
        x[r, col, 0] += 6
        x[r, col, 1] += h / 16
    return x.reshape(300, 8).astype(np.float16)


def test_detector_fit_and_pay(tmp_path, monkeypatch):
    torch.manual_seed(0)
    rng, n = np.random.default_rng(0), 16
    c = Chain(n, chain=OBJ, run=tmp_path, device="cpu", base=0.0, lag=2, embedder=eye, flip=None, compact=False)
    c.top = 2.0
    c.set(Fake(n))
    o = c.lab.objs["the red door"]

    def blob(x):
        b = __import__("io").BytesIO()
        np.save(b, x)
        return b.getvalue()

    monkeypatch.setattr("couch.agent.chain.patches", lambda jpgs, device, fallback=None, chunk=256: [np.load(__import__("io").BytesIO(b)) for b in jpgs])
    for k in range(200):
        h, r, col = (rng.uniform(16, 64), int(rng.integers(4, 15)), int(rng.integers(1, 19))) if k % 3 == 0 else (None, 0, 0)
        o["rows"].append({"box": (col * 16.0, r * 16 + 8 - h, col * 16 + 16.0, r * 16 + 8.0) if h else None, "src": f"env{k % 8}:{k * 600}", "jpg": blob(scene(rng, h, r, col)), "saved": False})
    called = []
    c.detectors = lambda: called.append(1)
    assert c.refit() is None and called == [1]
    del c.detectors
    c.detectors(need=80, steps=10)
    assert not o["fit"] and o["report"]["f1"] is None and c.names == []
    c.detectors(steps=120, batch=16, lr=3e-3)
    assert o["fit"] and o["rows"] == [] and o["report"]["f1"] >= 0.8 and c.names == ["the red door"] and (tmp_path / "objects" / o["slug"] / "head.pt").exists()
    step = lambda h: c(torch.from_numpy(np.stack([scene(rng, h) for _ in range(n)])), np.zeros((n, 240, 320, 3), np.uint8), {}, np.zeros(n, bool), np.ones(n, bool))[0].mean()
    step(None)
    assert c.chains[0]["obj"].tolist() == [0, -2, -1, -1] and c.lab.pending() == ["the thing"]
    r = [step(h) for h in (None, 16, 64, None)]
    assert abs(r[0]) < 0.15 and r[1] > 0.4 and r[2] > 0.1 and r[3] < -0.5 and abs(sum(r)) < 0.15, r
    back = Chain(n, chain=OBJ, run=tmp_path, device="cpu", base=0.0, lag=2, embedder=eye, flip=None, compact=False)
    assert back.names == ["the red door"] and back.chains[0]["obj"].tolist() == [0, -2, -1, -1] and back.lab.pending() == ["the thing"]


class VerifyS2:
    def __init__(self):
        self.jobs = []

    def ask(self, text, frames=(), key=None, effort=None):
        f = Future()
        self.jobs.append((key, text, [x.copy() for x in frames], f))
        return f


def verifying(cool=50):
    c = Chain(2, chain=CHAIN, device="cpu", base=0.0, lag=2, embedder=eye, verify=True, cool=cool, gamma=1.0)
    j, s2 = Fake(2), VerifyS2()
    c.set(j)
    c.lab.s2 = s2
    seen = Box(2)
    seen.h[:] = 96.0
    c.spots, c.names, c.pw = [seen], [seen.text], 0.0
    c.chains[0]["obj"] = np.array([-1 if q["kind"] == "counter" else 0 for q in c.chains[0]["conditions"]])
    return c, j, s2


def test_verify_payment_and_positive(tmp_path):
    c, j, s2 = verifying()
    c.lab.path, c.lab.compact = tmp_path, False
    c.lab.hist["a"] = [0] * 8
    j.logit[0, 0] = 9
    out = tick(c)
    assert out[0].tolist() == [0, 0] and out[3].tolist() == [0, 0] and out[4] == []
    c.lab.step()
    assert len(s2.jobs) == 1 and s2.jobs[0][0] == "verify"
    assert '"a"' in s2.jobs[0][1] and "whole image carefully" in s2.jobs[0][1]
    tick(c)
    tick(c)
    s2.jobs[0][3].set_result({"true": True})
    c.lab.step()
    out = tick(c)
    assert out[0].tolist() == [0, 0] and out[1].tolist() == [True, False]
    assert out[3].tolist() == [1, 0] and out[2][0].argmax() == 1 and out[4] == [(0, 3, 2.0, True, False)]
    assert c.chains[0]["reached"].tolist() == [1, 0, 0, 0] and c.pending[0] is None
    assert c.lab.store[-1]["lab"] == {"a": 1} and c.lab.store[-1]["why"] == "verify" and c.lab.store[-1]["src"] == "env0:1"
    assert tick(c)[4] == []
    c.lab.save()
    assert Labeller(None, tmp_path, compact=False).store[-1]["lab"] == {"a": 1}


@pytest.mark.parametrize("answer, labels", [({"true": False}, [{"a": 0}]), ({"true": None}, []), (None, [])])
def test_verify_negative_and_unknown(answer, labels):
    c, j, s2 = verifying()
    j.logit[0, 0] = 9
    tick(c)
    c.lab.step()
    s2.jobs[0][3].set_result(answer)
    c.lab.step()
    out = tick(c)
    assert out[0].tolist() == [0, 0] and not out[1].any() and out[3].tolist() == [0, 0] and out[4] == []
    assert c.pending[0] is None and [row["lab"] for row in c.lab.store] == labels
    assert not c.chains[0]["reached"].any()


def test_verify_cooldown_pending_and_threshold():
    c, j, s2 = verifying(cool=3)
    j.logit[:, 0] = -0.4
    assert tick(c)[4] == [] and c.pending == [None, None]
    j.thr[:] = np.inf
    c.set(j)
    tick(c)
    assert all(p is not None for p in c.pending)
    c.lab.step()
    for _ in range(6):
        tick(c)
        c.lab.step()
    assert len(s2.jobs) == 2 and len(c.lab.jobs) == 2
    for _, _, _, f in s2.jobs:
        f.set_result({"true": False})
    c.lab.step()
    tick(c)
    c.lab.step()
    assert len(s2.jobs) == 4
    for _, _, _, f in s2.jobs[2:]:
        f.set_result({"true": False})
    c.lab.step()
    for _ in range(2):
        tick(c)
        c.lab.step()
    assert len(s2.jobs) == 4
    tick(c)
    c.lab.step()
    assert len(s2.jobs) == 6


def test_verify_clip_snapshot():
    c, j, s2 = verifying()
    j.logit[0, 1] = 9
    c.chains[0]["conditions"][0]["object"] = None
    frame = np.zeros((2, 240, 320, 3), np.uint8)
    patches = torch.zeros(2, 300, 8)
    for t in range(1, 4):
        frame.fill(t)
        patches.fill_(t)
        c(patches, frame, {}, [False, False], [True, True])
        assert (c.pending[0] is not None) == (t == 3)
    s = c.lab.verifies[0]
    assert s["conds"] == (("b", "clip"),)
    frame.fill(99)
    patches.fill_(99)
    tick(c, patches=patches)
    assert np.all(s["now"] == 3) and np.all(s["before"] == 1)
    assert np.all(s["cur"] == 3) and np.all(s["prev"] == 1)
    c.lab.step()
    assert "EARLIER frame (left)" in s2.jobs[0][1] and s2.jobs[0][2][0].shape == (254, 640, 3)
    s2.jobs[0][3].set_result({"true": True})
    c.lab.step()
    out = tick(c)
    assert out[4] == [(0, 2, 4.0, True, False)] and out[3].tolist() == [2, 0]


@pytest.mark.parametrize("finish_first", [True, False])
def test_verify_after_life_end_credits_without_stage(finish_first):
    c, j, s2 = verifying()
    j.logit[0, 0] = 9
    tick(c)
    c.lab.step()
    if finish_first:
        s2.jobs[0][3].set_result({"true": True})
        c.lab.step()
    out = tick(c, d=(1, 0))
    if not finish_first:
        assert out[4] == [] and c.pending[0] is not None
        s2.jobs[0][3].set_result({"true": True})
        c.lab.step()
        out = tick(c)
    assert [x[0] for x in out[4]] == [0] and out[4][0][2:] == (2.0, False, False) and not out[1].any() and out[0][0] == 0
    assert c.bank[0] == 0
    assert c.pending[0] is None and c.stage.tolist() == [0, 0] and c.chains[0]["reached"][0] == 1


def test_verify_counters_and_chain_change_drop_pending():
    c, j, s2 = verifying()
    j.logit[:, 0] = 9
    tick(c)
    old = c.pending.copy()
    out = tick(c, picks=(2, 0), star=(0, 1))
    assert out[0].tolist() == [8, 0] and out[1].all() and out[3].tolist() == [3, 4] and out[4] == []
    assert c.pending == [None, None] and all(p[3].cancelled() for p in old)
    c, j, s2 = verifying()
    j.logit[0, 0] = 9
    tick(c)
    c.lab.step()
    s2.jobs[0][3].set_result({"true": True})
    c.lab.step()
    c.cid[0] = c.asks[frozenset()] = c.add(dict(CHAIN, star="T"), frozenset())
    assert tick(c)[4] == [] and c.stage[0] == 0 and c.pending[0] is None


def test_verification_priority_and_budget():
    s2 = VerifyS2()
    lab = Labeller(None, rate=1, wait=0.0)
    lab.s2 = s2
    frame, cur = np.zeros((240, 320, 3), np.uint8), np.zeros((300, 8), np.float16)
    lab.offer(0, 0, frame, cur, cur, "event", (("a", "frame"),))
    lab.audit(0, 1, ("a", "frame"), frame, cur, cur)
    f = lab.verify(0, 2, ("a", "frame"), frame, cur, cur)
    lab.step()
    assert [j[0] for j in s2.jobs] == ["verify"] and lab.busy() == 3
    s2.jobs[0][3].set_result({"true": False})
    lab.step()
    assert f.result() == 0 and len(s2.jobs) == 1 and lab.store[-1]["lab"] == {"a": 0}
    cancelled = lab.verify(0, 3, ("a", "frame"), frame, cur, cur)
    cancelled.cancel()
    lab.sent.clear()
    lab.step()
    assert [j[0] for j in s2.jobs] == ["verify", "audit"]


def test_verify_needs_recent_object_and_names_it():
    c, j, s2 = verifying(cool=1)
    b = Box(2)
    c.spots, c.names, c.recent = [b], [b.text], 3
    c.chains[0]["obj"] = np.array([0] + [-1] * (len(c.chains[0]["conditions"]) - 1))
    c.chains[0]["conditions"][0]["object"] = b.text
    j.logit[0, 0] = 9
    tick(c)
    c.lab.step()
    assert s2.jobs == [] and c.pending[0] is None
    b.h[:] = 40.0
    tick(c)
    b.h[:] = 0.0
    c.lab.step()
    assert len(s2.jobs) == 1 and f"first find {b.text} itself" in s2.jobs[0][1]
    for _ in range(6):
        for job in s2.jobs:
            job[3].done() or job[3].set_result({"true": False})
        c.lab.step()
        tick(c)
    n = len(s2.jobs)
    for _ in range(5):
        for job in s2.jobs:
            job[3].done() or job[3].set_result({"true": False})
        c.lab.step()
        tick(c)
    assert len(s2.jobs) == n <= 3


def test_probe_near_objective_without_nomination():
    c, j, s2 = verifying(cool=1)
    b = Box(2)
    c.spots, c.names, c.probe = [b], [b.text], 4
    c.chains[0]["obj"] = np.array([0] + [-1] * (len(c.chains[0]["conditions"]) - 1))
    j.logit[:] = -9
    tick(c)
    c.lab.step()
    assert s2.jobs == []
    b.h[:] = 96.0
    c.near[:] = 1.0
    tick(c)
    c.lab.step()
    assert len(s2.jobs) == 2 and all(k == "verify" for k, *_ in s2.jobs)
    s2.jobs[0][3].set_result({"true": True})
    c.lab.step()
    out = tick(c)
    assert out[4] and out[4][0][0] == 0 and out[4][0][2] == 2.0 and out[3][0] == 1


def test_verify_only_next_two_grounded_conditions():
    c, j, s2 = verifying(cool=1)
    c.chains[0]["obj"] = np.array([0, -1, -1, -1][:len(c.chains[0]["conditions"])])
    j.logit[0, :] = 9
    tick(c)
    c.lab.step()
    assert len(s2.jobs) == 1 and '"a"' in s2.jobs[0][1]
    c.chains[0]["obj"] = np.array([-2, 0, -1, -1][:len(c.chains[0]["conditions"])])
    c.pending[0] = None
    for _ in range(3):
        tick(c)
    c.lab.step()
    assert '"a"' in s2.jobs[-1][1] and c.pending[0][1] == 0
    s2.jobs[-1][3].set_result({"true": True})
    c.lab.step()
    tick(c)
    assert c.stage[0] == 1
    for _ in range(3):
        tick(c)
    c.lab.step()
    assert '"b"' in s2.jobs[-1][1] and c.pending[0][1] == 1


def test_clip_verify_compares_with_anchor_and_same_object_steps_skip():
    c, j, s2 = verifying(cool=1)
    frame = np.zeros((2, 240, 320, 3), np.uint8)
    patches = torch.zeros(2, 300, 8)

    def step(v):
        frame.fill(v)
        patches.fill_(v)
        return c(patches, frame, {}, [False, False], [True, True])

    j.logit[0, 0] = 9
    step(7)
    c.lab.step()
    s2.jobs[0][3].set_result({"true": True})
    c.lab.step()
    step(8)
    assert c.stage[0] == 1 and 0 in c.anchor[0] and np.all(c.anchor[0][0][0] == 7)
    j.logit[0, 0], j.logit[0, 1] = -9, 9
    for v in range(20, 26):
        step(v)
    s = c.lab.verifies[-1]
    assert s["conds"] == (("b", "clip"),) and np.all(s["before"] == 7) and np.all(s["prev"] == 7)
    assert c.nxt(c.chains[0], 0) == [0, 1]


def test_probes_overlap_up_to_three_distinct_steps():
    c, j, s2 = verifying(cool=1)
    c.probe, c.phi[:] = 1, 1.0
    j.logit[:] = -9
    for _ in range(6):
        c.near[:] = 1.0
        tick(c)
        c.lab.step()
    ks = [x[1] for x in c.probes[0]]
    assert len(ks) == len(set(ks)) == 2 and c.pending[0] is None


def test_ahead_adds_next_objects_first_condition():
    c, j, s2 = verifying()
    c.chains[0]["obj"] = np.array([0, 1, -1, -1])
    assert c.nxt(c.chains[0], 0) == [0]
    c.ahead = 1
    assert c.nxt(c.chains[0], 0) == [0, 1] and c.nxt(c.chains[0], 1) == [1]


class Strong:
    def __init__(self, *answers):
        self.answers, self.asked = list(answers), 0

    def ask(self, text, frames, key=None, effort=None):
        self.asked += 1
        f = Future()
        f.set_result(self.answers.pop(0))
        return f


def strong_rig(*answers):
    c, j, s2 = verifying(cool=1)
    c.strong, c.strong_min = Strong(*answers), 2.0
    j.logit[0, 0] = 9
    tick(c)
    c.lab.step()
    s2.jobs[0][3].set_result({"true": True})
    c.lab.step()
    assert c.lab.store == [] and c.pending[0][3].sample["lab"] == {"a": 1}
    return c


@pytest.mark.parametrize("answer", [False, True])
def test_strong_look_decides_label(answer):
    c = strong_rig({"true": answer})
    assert tick(c)[4] == [] and c.strong.asked == 1 and c.lab.store == []
    out = tick(c)
    assert [s["lab"] for s in c.lab.store] == [{"a": int(answer)}] and list(c.lab.hist["a"]) == [int(answer)]
    assert out[4] == ([(0, 2, 2.0, True, False)] if answer else []) and out[0][0] == 0 and c.bank[0] == 2.0 * answer
    assert c.stage[0] == int(answer) and c.strong_no == int(not answer)


def test_strong_retries_unknown_once():
    c = strong_rig({"true": None}, {"true": True})
    assert tick(c)[4] == [] and tick(c)[4] == []
    assert tick(c)[4] == [(0, 3, 2.0, True, False)] and not c.strong.answers and c.strong.asked == 2


def test_many_detectors():
    c, j, s2 = verifying(cool=1)
    boxes = [Box(2) for _ in range(70)]
    boxes[66].h[:] = 96.0
    c.spots, c.names = boxes, [f"o{k}" for k in range(70)]
    c.chains[0]["obj"] = np.array([66, 66, -1, -1])
    j.logit[0, 0] = 9
    tick(c)
    assert c.seen.shape == (2, 70) and c.pending[0] is not None and c.pending[1] is None


def test_taken_persists(tmp_path):
    c = Chain(2, chain=CHAIN, run=tmp_path, device="cpu", base=0.0, embedder=eye)
    c.strong = Namer({"star": "S", "sure": True})
    tick(c, stars=(0, 0))
    assert not (tmp_path / "taken.json").exists()
    tick(c, stars=(1, 0))
    tick(c, stars=(1, 0))
    assert json.loads((tmp_path / "taken.json").read_text()) == {"envs": [["S"], []], "by": {"S": "stars"}, "kept": {}, "admitted": [], "stars": [1, 0]}
    back = Chain(2, chain=None, run=tmp_path, device="cpu", base=0.0, embedder=eye)
    assert back.taken == [["S"], []] and back.by == {"S": "stars"} and back.chains[0]["star"] == "S" and back.chains[0]["key"] == frozenset()
    assert len((tmp_path / "chains.jsonl").read_text().splitlines()) == 2
    (tmp_path / "chains.jsonl").unlink()
    with pytest.raises(RuntimeError):
        Chain(2, chain=None, run=tmp_path, device="cpu", base=0.0, embedder=eye)


def test_star_is_named_by_system2(tmp_path):
    for a, want, rises in (({"star": "Big Bob-omb on the Summit", "sure": True}, ["Big Bob-omb on the Summit"], 0), ({"star": "X", "sure": False}, [], 1)):
        c = Chain(2, chain=CHAIN, run=tmp_path, device="cpu", base=0.0, lag=1, embedder=eye, verify=True)
        c.strong = Namer(a)
        tick(c, stars=(0, 0))
        tick(c, stars=(0, 0))
        tick(c, stars=(1, 0))
        tick(c, stars=(1, 0))
        assert c.taken[0] == want and "it was working toward" in c.strong.texts[0] and c.chains[0]["rises"] == rises
        assert json.loads((tmp_path / "taken.json").read_text())["envs"][0] == want
        (tmp_path / "taken.json").unlink()


def test_progress_read_rebuilds_taken_and_count_drop_forgets_newest(tmp_path):
    c = Chain(2, chain=CHAIN, run=tmp_path, device="cpu", base=0.0, lag=1, embedder=eye, verify=True)
    c.taken[0], c.by = ["S", "Q"], {"S": "stars", "Q": "stars"}
    tick(c, stars=(2, 0))
    c.strong = Namer({"shown": True, "level": "L", "earned": ["R", "s"], "unearned": ["Q"]})
    for _ in range(30):
        tick(c, stars=(2, 0))
    c(torch.zeros(2, 300, 8), np.zeros((2, 240, 320, 3), np.uint8), {"stars": np.array([2, 0]), "entry": np.array([True, False])}, np.zeros(2, bool), np.ones(2, bool))
    assert len(c.strong.images) == 1 and "ending just before the avatar entered" in c.strong.texts[0]
    tick(c, stars=(2, 0))
    assert c.taken[0] == ["S", "R (L)"] and c.by["R (L)"] == "listed" and c.lost == 1 and c.key(0) == frozenset({"S", "R (L)"})
    tick(c, d=(1, 0), stars=(-1, -1))
    tick(c, stars=(1, 0))
    assert c.taken[0] == ["S"] and c.smax[0] == 1 and c.lost == 2
    tick(c, d=(1, 0), stars=(-1, -1))
    tick(c, stars=(5, 0))
    assert c.taken[0] == ["S"] and c.smax[0] == 5 and "4 counted rewards are not in the earned list" in c.notes(c.chains[0])


def test_stall_reauthors_without_keep(tmp_path):
    c = Chain(2, chain=CHAIN, run=tmp_path, device="cpu", base=0.0, embedder=eye, stall=0.5)
    c.set(Fake(2))
    s2 = VerifyS2()
    c.s2 = s2
    for _ in range(10):
        tick(c)
    assert c.chains[0]["ticks"] == 20 and s2.jobs == []
    c.chains[0]["ticks"] = 18010
    tick(c)
    assert len(s2.jobs) == 1 and s2.jobs[0][0] == "author" and "REVISION" not in s2.jobs[0][1] and "no new condition reached for 0.5 env-hours" in s2.jobs[0][1]
    tick(c)
    assert len(s2.jobs) == 1 and c.cid.tolist() == [0, 0]
    s2.jobs[0][3].set_result(dict(CHAIN, star="T"))
    tick(c)
    assert c.cid.tolist() == [1, 1] and c.chains[1]["star"] == "T" and c.chains[1]["key"] == frozenset()


def test_clip_terminal_earns_and_authors_next(tmp_path):
    key_chain = {"star": "the key", "where": "lair", "why": "", "conditions": [
        {"text": "a", "kind": "frame", "counter": None, "gain": None, "object": None},
        {"text": "b", "kind": "clip", "counter": None, "gain": None, "object": None}]}
    c = Chain(2, chain=key_chain, run=tmp_path, device="cpu", base=0.0, lag=2, embedder=eye, verify=True, cool=1, gamma=1.0, earn=50.0)
    j, s2 = Fake(2), VerifyS2()
    c.set(j)
    c.lab.s2 = s2
    assert c.pay(c.chains[0], 1) == 50.0 and c.chains[0]["conditions"][-1]["kind"] == "clip"
    j.logit[0, 1] = 9
    for _ in range(4):
        tick(c)
    c.lab.step()
    assert s2.jobs == [] and c.pending[0] is None
    j.logit[0, 0] = 9
    c.strong, c.strong_min = Strong({"true": True}), 1000.0
    tick(c)
    c.lab.step()
    assert len(s2.jobs) == 1 and '"a"' in s2.jobs[0][1]
    s2.jobs[0][3].set_result({"true": True})
    c.lab.step()
    tick(c)
    assert c.stage[0] == 1
    j.logit[0, 0] = -9
    tick(c)
    c.lab.step()
    assert len(s2.jobs) == 2 and '"b"' in s2.jobs[1][1]
    s2.jobs.pop(0)
    s2.jobs[0][3].set_result({"true": True})
    c.lab.step()
    assert c.pending[0][3].sample is not None
    tick(c)
    assert c.strong.asked == 1
    out = tick(c)
    assert out[4] == [(0, 3, 50.0, True, True)] and c.taken[0] == ["the key (lair)"] and c.by["the key (lair)"] == "clip" and c.taken[1] == [] and c.bank[0] == 2.0
    c.strong, c.s2 = None, s2
    assert json.loads((tmp_path / "taken.json").read_text())["envs"] == [["the key (lair)"], []]
    tick(c)
    assert s2.jobs[-1][0] == "author" and "Already earned: the key (lair)" in s2.jobs[-1][1] and "NEXT THING THE GAME LETS IT EARN" in s2.jobs[-1][1]
    s2.jobs[-1][3].set_result(dict(CHAIN, star="T"))
    tick(c)
    assert c.cid.tolist() == [1, 0] and c.chains[1]["key"] == frozenset({"the key (lair)"})


def test_terminal_clip_needs_verification():
    key_chain = {"star": "the key", "where": "lair", "why": "", "conditions": [
        {"text": "a", "kind": "frame", "counter": None, "gain": None},
        {"text": "b", "kind": "clip", "counter": None, "gain": None}]}
    c = Chain(2, chain=key_chain, device="cpu", base=0.0, lag=2, embedder=eye)
    j = Fake(2)
    c.set(j)
    j.logit[:, 1] = 9
    assert all(tick(c)[0][0] == 0 for _ in range(8)) and c.taken == [[], []] and c.stage.tolist() == [0, 0]


def test_close_still_closes(tmp_path):
    c = Chain(2, chain=CHAIN, run=tmp_path, device="cpu", base=0.0, embedder=eye)
    tick(c)
    c.close()


def test_strong_look_sees_clip_pair():
    c, j, s2 = verifying(cool=1)
    seen = []

    class Pair(Strong):
        def ask(self, text, frames, key=None, effort=None):
            seen.append((text, np.asarray(frames[0])))
            return super().ask(text, frames, key, effort)

    c.strong, c.strong_min = Pair({"true": True}), 2.0
    f = Future()
    f.set_result(1)
    f.sample = {"lab": {"b": 1}, "cur": np.zeros((300, 8), np.float16), "prev": np.zeros((300, 8), np.float16), "why": "verify", "src": "env0:1", "now": np.zeros((240, 320, 3), np.uint8), "before": np.zeros((240, 320, 3), np.uint8), "conds": (("b", "clip"),)}
    now, before = np.full((240, 320, 3), 200, np.uint8), np.full((240, 320, 3), 50, np.uint8)
    x = (0, 1, c.t, f, c.life[0], (-1, now, None, before))
    ev, confirmed = np.zeros(2, bool), []
    assert c.settle(0, c.chains[0], x, ev, confirmed) is True
    text, img = seen[0]
    assert "EARLIER frame (left) and the frame NOW (right)" in text and img.shape[1] == 640 and img[100, 100, 0] == 50 and img[100, 420, 0] == 200
    assert c.settle(0, c.chains[0], x, ev, confirmed) is False and confirmed == [(0, 0, 4.0, True, False)] and c.lab.store[-1]["lab"] == {"b": 1}


def test_frontier_is_the_furthest_stage_reached():
    c, j = rig()
    assert not c.frontier().any()
    c.chains[0]["reached"][:2] = [3, 1]
    c.stage[:] = [2, 1]
    assert c.frontier().tolist() == [True, False]
    c.chains[0]["reached"][2] = 1
    assert not c.frontier().any()


def test_verify_clip_sends_strip_and_stores_single_frame():
    c, j, s2 = verifying()
    c.chains[0]["conditions"][0]["object"] = None
    frame = np.zeros((2, 240, 320, 3), np.uint8)
    patches = torch.zeros(2, 300, 8)
    for t in range(1, 80):
        frame.fill(t)
        patches.fill_(t)
        c(patches, frame, {}, [False, False], [True, True])
    assert len(c.past[0]) == 7 and c.past[0][-1][0] == 70 and np.all(c.past[0][-1][1] == 70)
    j.logit[0, 1] = 9
    frame.fill(80)
    patches.fill_(80)
    c(patches, frame, {}, [False, False], [True, True])
    s = c.lab.verifies[0]
    assert s["now"].shape == (240, 320, 3) and np.all(s["now"] == 80) and s["seq"].shape == (254, 1280, 3)
    assert s["seq"][100, 100, 0] == 1 and s["seq"][100, 420, 0] == 20 and s["seq"][100, 740, 0] == 50 and s["seq"][100, 1060, 0] == 80
    assert c.cand[0][4] is s["seq"]
    c.lab.step()
    assert "four frames of the game screen" in s2.jobs[0][1] and "change from EARLIER to NOW" in s2.jobs[0][1] and s2.jobs[0][2][0].shape == (254, 1280, 3)
    c(patches, frame, {}, [True, False], [True, True])
    assert len(c.past[0]) == 0 and len(c.past[1]) == 8


def test_strong_null_drops_sample_without_label():
    c = strong_rig({"true": None}, {"true": None})
    assert tick(c)[4] == [] and tick(c)[4] == []
    out = tick(c)
    assert out[4] == [] and c.strong.asked == 2 and c.lab.store == [] and "a" not in c.lab.hist
    assert c.strong_null == 1 and c.strong_no == 0 and c.stage[0] == 0 and c.stats()["strong"] == [1, 0, 1]


def test_strong_look_sees_strip():
    c, j, s2 = verifying(cool=1)
    seen = []

    class Seq(Strong):
        def ask(self, text, frames, key=None, effort=None):
            seen.append((text, np.asarray(frames[0])))
            return super().ask(text, frames, key, effort)

    c.strong, c.strong_min = Seq({"true": True}), 2.0
    f = Future()
    f.set_result(1)
    f.sample = {"lab": {"b": 1}, "cur": np.zeros((300, 8), np.float16), "prev": np.zeros((300, 8), np.float16), "why": "verify", "src": "env0:1", "now": np.zeros((240, 320, 3), np.uint8), "before": np.zeros((240, 320, 3), np.uint8), "conds": (("b", "clip"),)}
    now, before = np.full((240, 320, 3), 200, np.uint8), np.full((240, 320, 3), 50, np.uint8)
    seq = strip([before, now, now, now], ("EARLIER", "6 s ago", "3 s ago", "NOW"))
    x = (0, 1, c.t, f, c.life[0], (-1, now, None, before, seq))
    ev, confirmed = np.zeros(2, bool), []
    assert c.settle(0, c.chains[0], x, ev, confirmed) is True
    text, img = seen[0]
    assert "four frames of the game screen" in text and "change from EARLIER to NOW" in text and img.shape == (254, 1280, 3) and img[100, 100, 0] == 50 and img[100, 1060, 0] == 200
    assert c.settle(0, c.chains[0], x, ev, confirmed) is False and confirmed == [(0, 0, 4.0, True, False)]


def test_strip_uses_only_frames_after_the_anchor():
    c, j, s2 = verifying()
    frame = np.zeros((2, 240, 320, 3), np.uint8)
    patches = torch.zeros(2, 300, 8)
    for t in range(1, 60):
        frame.fill(t)
        patches.fill_(t)
        c(patches, frame, {}, [False, False], [True, True])
    c.anchor[0][0] = (np.full((240, 320, 3), 7, np.uint8), np.zeros((300, 8), np.float16), 45)
    assert c.strip(0, c.anchor[0][0][0], frame[0], 45) is None
    for t in range(60, 80):
        frame.fill(t)
        patches.fill_(t)
        c(patches, frame, {}, [False, False], [True, True])
    seq = c.strip(0, c.anchor[0][0][0], frame[0], 45)
    assert seq[100, 100, 0] == 7 and seq[100, 420, 0] == 50 and seq[100, 740, 0] == 50 and seq[100, 1060, 0] == 79
    seq = c.strip(0, None, frame[0])
    assert seq[100, 100, 0] == 10 and seq[100, 420, 0] == 20 and seq[100, 740, 0] == 50
    c.anchor[0].clear()
    assert c.strip(0, None, frame[0], 75) is None


def test_later_object_needs_an_earlier_object_this_life():
    c, j, s2 = verifying(cool=1)
    a, b = Box(2), Box(2)
    b.text = "the other thing"
    c.spots, c.names, c.recent = [a, b], [a.text, b.text], 5
    c.chains[0]["obj"] = np.array([0, 1, -1, -1])
    c.chains[0]["conditions"][1]["object"] = b.text
    c.stage[:] = 1
    b.h[:] = 96.0
    j.logit[0, 1] = 9
    for _ in range(4):
        tick(c)
    c.lab.step()
    assert s2.jobs == [] and c.pending[0] is None and 1 not in c.anchor[0]
    a.h[:] = 96.0
    tick(c)
    a.h[:] = 0.0
    tick(c)
    c.lab.step()
    assert 1 in c.anchor[0] and c.pending[0] is not None and len(s2.jobs) == 1 and '"b"' in s2.jobs[0][1]
    assert c.chained(0, c.chains[0], 1) and c.chained(0, c.chains[0], 0)
    c.t += 1000
    assert c.chained(0, c.chains[0], 1)
    tick(c, d=(1, 0))
    assert not c.chained(0, c.chains[0], 1) and c.chained(0, c.chains[0], 0)
    c.paid[0].add(0)
    assert c.chained(0, c.chains[0], 1)


def test_two_area_chain_verifies_and_earlier_is_the_previous_fire():
    two = {"star": "S", "where": "castle then course", "why": "", "conditions": [
        {"text": "door", "kind": "frame", "counter": None, "gain": None, "object": "the door"},
        {"text": "switch", "kind": "frame", "counter": None, "gain": None, "object": "the switch"},
        {"text": "pressed", "kind": "clip", "counter": None, "gain": None, "object": "the switch"},
        STAR]}
    c = Chain(1, chain=two, device="cpu", base=0.0, lag=2, embedder=eye, verify=True, cool=1, gamma=1.0, recent=5)
    c.follow = 5
    j, s2 = Fake(1), VerifyS2()
    j.texts, j.thr, j.logit = ["door", "switch", "pressed"], np.array([0.5] * 3), torch.full((1, 3), -9.0)
    c.set(j)
    c.lab.s2 = s2
    door, switch = Box(1), Box(1)
    door.text, switch.text = "the door", "the switch"
    c.spots, c.names, c.pw = [door, switch], [door.text, switch.text], 0.0
    c.chains[0]["obj"] = c.index(c.chains[0]["conditions"])
    frame, patches = np.zeros((1, 240, 320, 3), np.uint8), torch.zeros(1, 300, 8)

    def step(v, d=False):
        frame.fill(v)
        patches.fill_(v)
        return c(patches, frame, {}, [d], [True])

    door.h[:] = 96.0
    j.logit[0, 0] = 9
    step(1)
    c.lab.step()
    assert len(s2.jobs) == 1 and '"door"' in s2.jobs[0][1]
    s2.jobs[0][3].set_result({"true": True})
    c.lab.step()
    step(2)
    assert c.stage[0] == 1 and 0 in c.fired[0] and np.all(c.fired[0][0][0] == 1)
    door.h[:], j.logit[0, 0] = 0.0, -9
    for v in range(3, 60):
        step(v)
    switch.h[:] = 96.0
    j.logit[0, 1] = 9
    step(60)
    c.lab.step()
    assert c.pending[0] is not None and c.pending[0][1] == 1 and '"switch"' in s2.jobs[-1][1]
    s2.jobs[-1][3].set_result({"true": True})
    c.lab.step()
    step(61)
    assert c.stage[0] == 2 and np.all(c.fired[0][1][0] == 60)
    j.logit[0, 1], j.logit[0, 2] = -9, 9
    for v in range(62, 66):
        step(v)
    s = c.lab.verifies[-1]
    assert s["conds"] == (("pressed", "clip"),) and np.all(s["before"] == 60) and np.all(s["prev"] == 60) and c.follows(0, c.chains[0], 2, c.head[1])
    c.t += 100
    assert not c.follows(0, c.chains[0], 2, c.head[1])


def test_consequence_clip_follows_its_pose():
    c, j, s2 = verifying()
    for q in c.chains[0]["conditions"][:2]:
        q["object"] = c.names[0]
    c.follow, c.stage[:] = 5, 1
    j.logit[0, 1] = 9
    for _ in range(4):
        tick(c)
    assert c.pending[0] is None and not c.follows(0, c.chains[0], 1, c.head[1])
    j.logit[0, 0] = 9
    tick(c)
    j.logit[0, 0] = -9
    assert c.follows(0, c.chains[0], 1, c.head[1])
    for _ in range(2):
        tick(c)
    assert c.pending[0] is not None and c.pending[0][1] == 1
    c.t += 10
    assert not c.follows(0, c.chains[0], 1, c.head[1]) and c.follows(0, c.chains[0], 0, c.head[1])


def test_ungrounded_condition_pays_through_the_look():
    c, j, s2 = verifying(cool=1)
    c.spots, c.names = [], []
    c.chains[0]["obj"] = np.array([-2, -2, -1, -1])
    c.chains[0]["conditions"][0]["object"] = c.chains[0]["conditions"][1]["object"] = "the new thing"
    j.logit[0, 0] = 9
    tick(c)
    c.lab.step()
    assert len(s2.jobs) == 1 and "first find the new thing itself" in s2.jobs[0][1]
    s2.jobs[0][3].set_result({"true": True})
    c.lab.step()
    out = tick(c)
    assert out[4] == [(0, 1, 2.0, True, False)] and c.stage[0] == 1
    j.logit[0, 0], j.logit[0, 1] = -9, 9
    for _ in range(3):
        tick(c)
    c.lab.step()
    assert c.pending[0] is not None and c.pending[0][1] == 1 and '"b"' in s2.jobs[-1][1]


def test_counter_condition_uses_uncapped_rise():
    c, j = rig()
    c.chains[0]["conditions"][2]["gain"] = 5
    out = c(torch.zeros(2, 300, 8), np.zeros((2, 240, 320, 3), np.uint8), {"picks": np.array([3, 3]), "rise": np.array([5, 4])}, np.zeros(2, bool), np.ones(2, bool))
    assert out[0].tolist() == [8, 0] and out[3].tolist() == [3, 0]
    out = c(torch.zeros(2, 300, 8), np.zeros((2, 240, 320, 3), np.uint8), {"picks": np.array([0, 3])}, np.zeros(2, bool), np.ones(2, bool))
    assert out[0].tolist() == [0, 0]


def test_strong_future_travels_with_the_verify_future():
    c = strong_rig({"true": True})
    f = c.pending[0][3]
    tick(c)
    assert isinstance(getattr(f, "strong", None), tuple) and c.strong.asked == 1
    c.cid[0] = c.asks[frozenset()] = c.add(dict(CHAIN, star="T"), frozenset())
    out = tick(c)
    assert out[4] == [] and (c.pending[0] is None or c.pending[0][0] == 1) and f.strong is not None and c.stage[0] == 0 and c.strong.asked == 1


def test_each_sample_carries_its_chain_context():
    c, j = rig()
    s2 = FakeS2([{"sample": 1, "answers": [False, False]}], {"true": False})
    c.lab.s2, c.lab.wait = s2, 0.0
    other = c.add(dict(CHAIN, star="T", where="elsewhere"), frozenset())
    c.asks[frozenset()] = 0
    c.base = 1.0
    tick(c)
    c.lab.step()
    assert len(s2.texts) == 1 and 'objective is "S" in course' in s2.texts[0]
    c.asks[frozenset()] = other
    tick(c)
    tick(c)
    c.lab.step()
    assert 'objective is "T" in elsewhere' in s2.texts[-1] and c.lab.live == {"a", "b"}


def test_verify_queue_is_capped_and_evicted_futures_cancel():
    lab = Labeller(None, inflight=2)
    frame, cur = np.zeros((240, 320, 3), np.uint8), np.zeros((300, 8), np.float16)
    fs = [lab.verify(0, t, ("a", "frame"), frame, cur, cur) for t in range(6)]
    assert len(lab.verifies) == 4 and fs[0].cancelled() and fs[1].cancelled() and not fs[2].cancelled()
    lab.looks.extend([(None, "a", "frame")] * 600)
    assert len(lab.looks) == 512


def test_samples_do_not_alias_the_tick_patches():
    c, j = rig()
    c.base = 1.0
    big = torch.zeros(2, 300, 8)
    tick(c, patches=big)
    s = c.lab.q["random"][0]
    big.fill_(7)
    assert s["cur"].max() == 0 and s["prev"].max() == 0 and not np.shares_memory(s["cur"], big.numpy())


def test_scoped_names_match_tolerantly():
    from couch.agent.chain import same, scoped, within

    assert scoped("Through the Jet Stream", "Jolly Roger Bay") == "Through the Jet Stream (Jolly Roger Bay)" and scoped("Jolly Roger Bay 100 coins", "Jolly Roger Bay") == "Jolly Roger Bay 100 coins"
    assert same("Through the Jet Stream (Jolly Roger Bay)", "through the jet stream") and not same("Through the Jet Stream (Jolly Roger Bay)", "Through the Jet Stream (Dire, Dire Docks)")
    assert within("S", ["s (L)"]) and not within("Q (M)", ["Q (L)"])
    c, j = rig()
    assert c.record(0, "Through the Jet Stream", "stars", "Jolly Roger Bay") and c.record(0, "Through the Jet Stream", "stars", "Dire, Dire Docks")
    assert c.record(0, "through the jet stream", "stars", "") and len(c.taken[0]) == 3 and not c.record(0, "Through the Jet Stream", "stars", "jolly roger bay")


def test_author_forget_drops_an_earned_name(tmp_path):
    c = Chain(2, chain=CHAIN, run=tmp_path, device="cpu", base=0.0, embedder=eye, stall=0.5)
    c.set(Fake(2))
    s2 = VerifyS2()
    c.s2 = s2
    c.taken[0] = c.taken[1] = ["the key (lair)"]
    c.by["the key (lair)"] = "clip"
    tick(c)
    assert s2.jobs[-1][0] == "author" and "Already earned: the key (lair)" in s2.jobs[-1][1]
    s2.jobs[-1][3].set_result(dict(CHAIN, star="T", forget=["the key"]))
    tick(c)
    tick(c)
    assert c.taken == [[], []] and c.cid.tolist() == [1, 1] and c.chains[1]["forget"] == ["the key"] and c.lost == 2


def test_final_clip_after_the_life_ended_still_credits():
    key_chain = {"star": "the key", "where": "lair", "why": "", "conditions": [
        {"text": "a", "kind": "frame", "counter": None, "gain": None, "object": None},
        {"text": "b", "kind": "clip", "counter": None, "gain": None, "object": None}]}
    c = Chain(2, chain=key_chain, device="cpu", base=0.0, lag=2, embedder=eye, verify=True, cool=1, gamma=1.0, earn=50.0)
    j, s2 = Fake(2), VerifyS2()
    c.set(j)
    c.lab.s2 = s2
    j.logit[0, 0] = 9
    tick(c)
    c.lab.step()
    s2.jobs[0][3].set_result({"true": True})
    c.lab.step()
    tick(c)
    j.logit[0, 0], j.logit[0, 1] = -9, 9
    tick(c)
    c.lab.step()
    assert '"b"' in s2.jobs[-1][1]
    out = tick(c, d=(1, 0))
    assert out[4] == [] and c.pending[0] is not None
    s2.jobs[-1][3].set_result({"true": True})
    c.lab.step()
    out = tick(c)
    assert out[4] == [(0, 2, 50.0, True, True)] and c.taken[0] == ["the key (lair)"] and c.stage[0] == 0 and c.bank[0] == 0.0


def test_unfitted_objects_keep_their_own_ids():
    c, j, s2 = verifying(cool=1)
    c.chains[0]["conditions"][0]["object"], c.chains[0]["conditions"][1]["object"] = "the door", "the switch"
    c.chains[0]["obj"] = c.index(c.chains[0]["conditions"])
    assert c.chains[0]["obj"].tolist() == [-2, -3, -1, -1] and c.nxt(c.chains[0], 0) == [0]
    c.ahead = 1
    assert c.nxt(c.chains[0], 0) == [0, 1] and not c.chained(0, c.chains[0], 1) and c.chained(0, c.chains[0], 0)
    c.paid[0].add(0)
    assert c.chained(0, c.chains[0], 1)


def test_parts_pruned_by_rows(tmp_path):
    lab = Labeller(None, tmp_path / "store", cap=4, compact=True)
    cur = np.zeros((300, 8), np.float16)
    for k in range(40):
        lab.commit({"now": None, "before": None, "cur": cur, "prev": cur, "lab": {"a": 1}, "why": "random", "ctx": "", "src": f"env0:{k}", "conds": (("a", "frame"),)})
        if k % 5 == 4:
            lab.save()
    files = sorted((tmp_path / "store").glob("part_*.npz"))
    rows = sum(len(np.load(f)["src"]) for f in files)
    assert 16 <= rows < 21 and files[-1].name == "part_00007.npz" and len(files) == 4


def test_kept_fact_recheck_forgets_a_lost_achievement(tmp_path):
    c = Chain(2, chain=CHAIN, run=tmp_path, device="cpu", base=0.0, lag=1, embedder=eye, verify=True)
    c.recheck = 40
    c.taken[0], c.by, c.kept = ["the switch (tower)", "S"], {"the switch (tower)": "clip", "S": "stars"}, {"the switch (tower)": "the red switch sits flat in its base"}
    c.keep()
    assert json.loads((tmp_path / "taken.json").read_text())["kept"] == {"the switch (tower)": "the red switch sits flat in its base"}
    c.strong = Namer({"holds": [False]})
    for _ in range(45):
        tick(c)
    assert len(c.strong.texts) == 1 and "1. the red switch sits flat in its base" in c.strong.texts[0] and "holds NOW" in c.strong.texts[0] and "not a similar thing elsewhere" in c.strong.texts[0]
    tick(c)
    assert c.taken[0] == ["the switch (tower)", "S"] and c.votes[0] == {"the switch (tower)": -1}
    for _ in range(41):
        tick(c)
    assert len(c.strong.texts) == 2 and c.taken[0] == ["the switch (tower)", "S"] and "the switch (tower)" not in c.kept and c.lost == 0
    c.kept["the switch (tower)"] = "the red switch sits flat in its base"
    c.strong = Namer({"holds": [True]}, {"holds": [False]}, {"holds": [False]})
    for _ in range(123):
        tick(c)
    assert "the switch (tower)" not in c.admitted and "the switch (tower)" not in c.kept and c.taken[0] == ["the switch (tower)", "S"]
    c.kept["the switch (tower)"], c.admitted = "the red switch sits flat in its base", {"the switch (tower)"}
    for _ in range(82):
        tick(c)
    assert c.taken[0] == ["S"] and c.lost == 1 and c.key(0) == frozenset({"S"})
    back = Chain(2, chain=None, run=tmp_path, device="cpu", base=0.0, embedder=eye)
    assert back.kept == {}
    c.strong = Namer({"holds": [None]})
    c.taken[0], c.kept = ["the switch (tower)"], {"the switch (tower)": "x"}
    for _ in range(45):
        tick(c)
    tick(c)
    assert c.taken[0] == ["the switch (tower)"] and len(c.strong.texts) == 1


def test_kept_fact_of_the_objective_records_the_achievement_after_two_reads(tmp_path):
    key_chain = {"star": "the switch", "where": "tower", "why": "", "kept": "the red switch sits flat in its base", "conditions": [
        {"text": "a", "kind": "frame", "counter": None, "gain": None, "object": None},
        {"text": "b", "kind": "clip", "counter": None, "gain": None, "object": None}]}
    c = Chain(2, chain=key_chain, run=tmp_path, device="cpu", base=0.0, lag=1, embedder=eye, verify=True)
    c.recheck = 40
    c.strong = Namer({"holds": [True]})
    for _ in range(45):
        tick(c)
    assert len(c.strong.texts) == 2 and c.taken[0] == [] and c.votes[0] == {"the switch": 1}
    for _ in range(41):
        tick(c)
    assert len(c.strong.texts) == 4 and c.taken[0] == [] and c.votes[0] == {"the switch": 2} and 0 not in c.kfalse
    c.strong = Namer({"holds": [False]})
    for _ in range(41):
        tick(c)
    assert c.kfalse[0] == (0, 0) and c.votes[0] == {"the switch": -1}
    c.strong = Namer({"holds": [True]})
    for _ in range(82):
        tick(c)
    assert c.taken[0] == [] and c.votes[0] == {"the switch": 2}
    c.paid[0].add(0)
    for _ in range(41):
        tick(c)
    assert c.taken[0] == ["the switch (tower)"] and c.by["the switch (tower)"] == "clip" and c.kept["the switch (tower)"] == "the red switch sits flat in its base" and "the switch (tower)" in c.admitted
    assert c.taken[1] == [] and c.kfalse.get(1) == (0, 0)
    c.paid[1].add(0)
    tick(c, d=(0, 1))
    assert 1 not in c.kfalse and c.votes[1] == {}
    for _ in range(45):
        tick(c)
    assert c.taken[1] == []
    for _ in range(41):
        tick(c)
    assert "1. the red switch sits flat in its base" in c.strong.texts[-1]


def test_scoped_and_unscoped_names_do_not_block_each_other():
    c, j = rig()
    assert c.record(0, "100 coins", "stars", "") and c.taken[0] == ["100 coins"]
    assert c.record(0, "100 coins", "stars", "Bob-omb Battlefield") and c.taken[0] == ["100 coins", "100 coins (Bob-omb Battlefield)"]
    assert c.record(0, "100 coins", "stars", "Whomp's Fortress") and len(c.taken[0]) == 3
    assert not c.record(0, "100 coins", "stars", "") and not c.record(0, "100 COINS", "stars", "bob-omb battlefield") and len(c.taken[0]) == 3
    assert c.forget(0, ["100 coins"]) and c.taken[0] == []


def test_repair_keeps_the_kept_fact():
    c = repair({"star": "the switch", "conditions": [{"text": "a", "kind": "frame"}, {"text": "the switch sinks and stays down", "kind": "clip"}], "kept": "the switch sits flat"})
    assert c["kept"] == "the switch sits flat" and c["conditions"][-1]["kind"] == "clip"
    c = repair({"star": "S", "conditions": [{"text": "a", "kind": "frame"}, {"text": "star", "kind": "counter", "counter": "stars", "gain": 1}], "kept": "x"})
    assert c["kept"] == "x"
    assert repair({"star": "S", "conditions": [{"text": "a", "kind": "frame"}], "kept": "null"})["kept"] is None


def test_probes_follow_progress_without_a_fitted_object():
    c, j, s2 = verifying(cool=1)
    c.spots, c.names, c.probe, c.follow = [], [], 1, 5
    c.chains[0]["obj"] = c.index(c.chains[0]["conditions"])
    c.chains[0]["conditions"][0]["object"] = c.chains[0]["conditions"][1]["object"] = "the lever"
    c.chains[0]["obj"] = c.index(c.chains[0]["conditions"])
    j.logit[:] = -9
    for _ in range(4):
        tick(c)
    assert c.probes[0] == []
    c.fire(0, c.chains[0], 0, np.zeros((240, 320, 3), np.uint8), torch.zeros(300, 8))
    c.stage[0] = 1
    tick(c)
    assert len(c.probes[0]) == 1 and c.probes[0][0][1] == 1


def test_failed_stall_reauthor_is_retried(tmp_path):
    c = Chain(2, chain=CHAIN, run=tmp_path, device="cpu", base=0.0, embedder=eye, stall=0.5)
    c.set(Fake(2))
    s2 = VerifyS2()
    c.s2 = s2
    c.chains[0]["ticks"] = 18010
    tick(c)
    assert len(s2.jobs) == 1
    s2.jobs[0][3].set_result(None)
    tick(c)
    assert len(s2.jobs) == 1 and isinstance(c.asks[frozenset()], float) and c.chains[0]["stalled"]
    c.asks[frozenset()] -= 200
    tick(c)
    assert len(s2.jobs) == 2 and s2.jobs[1][0] == "author"


def test_retired_objects_free_their_rows_and_files(tmp_path):
    c = Chain(2, chain=OBJ, run=tmp_path, device="cpu", base=0.0, lag=2, embedder=eye)
    c.set(Fake(2))
    lab = c.lab
    lab.want("ghost", ["x"], pinned=False)
    lab.want("pinned one")
    for k in range(300):
        lab.row("ghost", {"src": f"env0:{k}", "now": np.zeros((240, 320, 3), np.uint8), "f": np.zeros(8, np.float32)}, None)
    lab.save()
    assert len(list((tmp_path / "objects" / lab.objs["ghost"]["slug"]).glob("part_*.npz"))) == 1 and "ghost" not in lab.pending() and "pinned one" in lab.pending()
    lab.live_objs = lab.live_objs | {"ghost"}
    assert "ghost" in lab.pending()
    c.alive_chains({0})
    assert lab.objs["ghost"]["retired"] and len(lab.objs["ghost"]["rows"]) == 200 and "ghost" not in lab.pending() and lab.objs["the red door"]["retired"] is False
    assert not list((tmp_path / "objects" / lab.objs["ghost"]["slug"]).glob("part_*.npz"))
    lab.save()
    assert len(list((tmp_path / "objects" / lab.objs["ghost"]["slug"]).glob("part_*.npz"))) == 1
    k = c.add(dict(CHAIN, star="G", conditions=[dict(CHAIN["conditions"][0], object="ghost")] + CHAIN["conditions"][1:]), frozenset())
    c.asks[frozenset()] = k
    tick(c)
    assert "ghost" in lab.pending() and lab.objs["ghost"]["retired"] is False


def test_duplicate_sure_name_records_the_objective_and_forget_rekeys(tmp_path):
    c = Chain(2, chain=CHAIN, run=tmp_path, device="cpu", base=0.0, embedder=eye, taken=["secret star (slide)"])
    c.set(Fake(2))
    c.by["secret star (slide)"] = "stars"
    assert c.chains[0]["key"] == frozenset({"secret star (slide)"})
    c.chains[0]["where"] = "slide"
    c.strong = Namer({"star": "secret star", "where": "slide", "sure": True})
    tick(c, stars=(1, 1))
    tick(c, stars=(2, 1))
    tick(c, stars=(2, 1))
    assert c.taken[0] == ["secret star (slide)", "S (slide)"] and c.chains[0]["rises"] == 0
    tick(c, stars=(3, 1))
    tick(c, stars=(3, 1))
    assert c.taken[0] == ["secret star (slide)", "S (slide)"] and c.chains[0]["rises"] == 1
    s2 = VerifyS2()
    c.s2, c.strong = s2, None
    tick(c)
    assert len(s2.jobs) == 1 and "Already earned: S (slide), secret star (slide)" in s2.jobs[0][1]
    s2.jobs[0][3].set_result(dict(CHAIN, star="T", forget=["S"]))
    tick(c)
    assert c.taken[0] == ["secret star (slide)"] and c.chains[1]["key"] == frozenset({"secret star (slide)"}) and c.asks[frozenset({"secret star (slide)"})] == 1
    tick(c)
    assert c.cid.tolist() == [1, 1] and len(s2.jobs) == 1
    c.refund(0, 5.0)
    assert c.bank[0] == 0.0


def test_same_text_different_object_gets_its_own_column():
    c, j = rig()
    other = dict(CHAIN, star="T", conditions=[dict(CHAIN["conditions"][0], object="the lever"), dict(CHAIN["conditions"][1], object="the lever")] + CHAIN["conditions"][2:])
    c.chains[0]["conditions"][0]["object"], c.chains[0]["conditions"][1]["object"] = "the door", None
    k = c.add(other, frozenset({"X"}))
    assert [q["text"] for q in c.chains[k]["conditions"]] == ["a (the lever)", "b (the lever)", "two coins", "star"]
    again = c.add(dict(CHAIN, star="U"), frozenset({"Y"}))
    assert [q["text"] for q in c.chains[again]["conditions"][:2]] == ["a", "b"]


def test_duplicate_name_from_another_area_does_not_credit_the_objective():
    c, j = rig()
    c.taken[0] = ["secret star (slide)"]
    c.by["secret star (slide)"] = "stars"
    c.strong = Namer({"star": "secret star", "where": "slide", "sure": True})
    c.chains[0]["where"] = "fortress"
    tick(c, stars=(1, 0))
    tick(c, stars=(2, 0))
    tick(c, stars=(2, 0))
    assert c.taken[0] == ["secret star (slide)"] and c.chains[0]["rises"] == 1
    c.chains[0]["where"] = "slide"
    tick(c, stars=(3, 0))
    tick(c, stars=(3, 0))
    assert c.taken[0] == ["secret star (slide)", "S (slide)"]


def test_kept_reads_follow_the_pre_terminal_step_within_the_visit(tmp_path):
    key_chain = {"star": "the switch", "where": "tower", "why": "", "kept": "the red switch sits flat in its base", "conditions": [
        {"text": "a", "kind": "frame", "counter": None, "gain": None, "object": None},
        {"text": "b", "kind": "clip", "counter": None, "gain": None, "object": None}]}
    c = Chain(2, chain=key_chain, run=tmp_path, device="cpu", base=0.0, lag=1, embedder=eye, verify=True)
    c.set(Fake(2))
    c.strong = Namer({"holds": [False]}, {"holds": [True]}, {"holds": [True]})
    c.recheck = 10 ** 9
    for _ in range(45):
        tick(c)
    assert c.strong.texts == []
    c.fire(0, c.chains[0], 0, np.zeros((240, 320, 3), np.uint8), torch.zeros(300, 8))
    c.paid[0].add(0)
    assert c.kdue[0] == [(c.t, "flip"), (c.t + 100, "now"), (c.t + 600, "now")]
    c.strong = Namer({"earlier": False, "now": True}, {"holds": [True]}, {"holds": [True]})
    tick(c)
    assert len(c.strong.texts) == 1 and "EARLIER (a moment before the agent reached its latest step)" in c.strong.texts[0] and c.kdue[0] == [(c.t + 99, "now"), (c.t + 599, "now")]
    assert c.strong.images[0][0].shape == (254, 320 * 6, 3) or c.strong.images[0][0].shape[0] == 254
    tick(c)
    assert c.kfalse[0] == (0, 0) and c.votes[0] == {"the switch": 1} and len(c.strong.texts) == 1
    for _ in range(100):
        tick(c)
    assert len(c.strong.texts) == 2 and c.taken[0] == ["the switch (tower)"] and "the switch (tower)" in c.admitted
    for _ in range(500):
        tick(c)
    assert len(c.strong.texts) == 3 and c.kdue[0] == []
    c.strong = Namer({"earlier": True, "now": True}, {"holds": [True]}, {"holds": [True]})
    c.fire(1, c.chains[0], 0, np.zeros((240, 320, 3), np.uint8), torch.zeros(300, 8))
    c.paid[1].add(0)
    tick(c)
    tick(c)
    assert 1 not in c.kfalse and c.votes[1] == {"the switch": 1} and c.kdue[1]
    tick(c, d=(0, 1))
    assert 1 not in c.kfalse and c.kdue[1] == [] and c.votes.get(1, {}) == {} and c.stage[1] == 0


def test_stale_kept_reply_after_a_visit_end_does_not_arm():
    key_chain = {"star": "the switch", "where": "tower", "why": "", "kept": "the red switch sits flat in its base", "conditions": [
        {"text": "a", "kind": "frame", "counter": None, "gain": None, "object": None},
        {"text": "b", "kind": "clip", "counter": None, "gain": None, "object": None}]}
    c = Chain(1, chain=key_chain, device="cpu", base=0.0, lag=1, embedder=eye, verify=True)
    c.set(Fake(1))
    c.recheck = 10 ** 9
    s2 = VerifyS2()
    c.strong = s2
    for _ in range(45):
        c(torch.zeros(1, 300, 8), np.zeros((1, 240, 320, 3), np.uint8), {}, np.zeros(1, bool), np.ones(1, bool))
    c.fire(0, c.chains[0], 0, np.zeros((240, 320, 3), np.uint8), torch.zeros(300, 8))
    c.paid[0].add(0)
    c(torch.zeros(1, 300, 8), np.zeros((1, 240, 320, 3), np.uint8), {}, np.zeros(1, bool), np.ones(1, bool))
    assert len(s2.jobs) == 1 and s2.jobs[0][0] == "flip" and c.checks[0][4] == (0, 0)
    c(torch.zeros(1, 300, 8), np.zeros((1, 240, 320, 3), np.uint8), {}, np.ones(1, bool), np.ones(1, bool))
    assert c.visit[0] == 1
    s2.jobs[0][3].set_result({"earlier": False, "now": True})
    c(torch.zeros(1, 300, 8), np.zeros((1, 240, 320, 3), np.uint8), {}, np.zeros(1, bool), np.ones(1, bool))
    assert 0 not in c.kfalse and c.votes.get(0, {}) == {}


def test_failed_name_answer_counts_as_an_unnamed_rise():
    c, j = rig()
    c.strong = Namer(None)
    tick(c, stars=(0, 0))
    tick(c, stars=(1, 0))
    tick(c, stars=(1, 0))
    assert c.taken[0] == [] and c.chains[0]["rises"] == 1


def test_kept_reply_ready_on_the_visit_end_tick_does_not_record():
    key_chain = {"star": "the switch", "where": "tower", "why": "", "kept": "the red switch sits flat in its base", "conditions": [
        {"text": "a", "kind": "frame", "counter": None, "gain": None, "object": None},
        {"text": "b", "kind": "clip", "counter": None, "gain": None, "object": None}]}
    c = Chain(1, chain=key_chain, device="cpu", base=0.0, lag=1, embedder=eye, verify=True)
    c.set(Fake(1))
    c.recheck = 10 ** 9
    s2 = VerifyS2()
    c.strong = s2
    step = lambda d=False: c(torch.zeros(1, 300, 8), np.zeros((1, 240, 320, 3), np.uint8), {}, np.array([d]), np.ones(1, bool))
    for _ in range(45):
        step()
    c.fire(0, c.chains[0], 0, np.zeros((240, 320, 3), np.uint8), torch.zeros(300, 8))
    c.paid[0].add(0)
    step()
    s2.jobs[0][3].set_result({"earlier": False, "now": True})
    step()
    assert c.kfalse[0] == (0, 0) and c.votes[0] == {"the switch": 1}
    for _ in range(100):
        step()
    assert len(s2.jobs) == 2 and s2.jobs[1][0] == "kept"
    s2.jobs[1][3].set_result({"holds": [True]})
    step(d=True)
    assert c.taken[0] == [] and 0 not in c.kfalse and c.votes.get(0, {}) == {} and c.visit[0] == 1


def test_flip_uses_the_first_clear_view_not_the_pose_frame():
    key_chain = {"star": "the switch", "where": "tower", "why": "", "kept": "the red switch sits flat in its base", "conditions": [
        {"text": "a", "kind": "frame", "counter": None, "gain": None, "object": "the thing"},
        {"text": "b", "kind": "clip", "counter": None, "gain": None, "object": "the thing"}]}
    c = Chain(1, chain=key_chain, device="cpu", base=0.0, lag=1, embedder=eye, verify=True, cool=1)
    j, s2 = Fake(1), VerifyS2()
    c.set(j)
    c.lab.s2 = s2
    c.recheck = 10 ** 9
    box = Box(1)
    c.spots, c.names, c.pw = [box], [box.text], 0.0
    c.chains[0]["obj"] = c.index(c.chains[0]["conditions"])
    frame, patches = np.zeros((1, 240, 320, 3), np.uint8), torch.zeros(1, 300, 8)

    def step(v, d=False):
        frame.fill(v)
        patches.fill_(v)
        return c(patches, frame, {}, [d], [True])

    for v in range(1, 45):
        step(v)
    box.h[:] = 96.0
    step(50)
    assert 0 in c.anchor[0] and np.all(c.first[0][0][0] == 50)
    j.logit[0, 0] = 9
    step(60)
    c.lab.step()
    s2.jobs[0][3].set_result({"true": True})
    c.lab.step()
    c.strong = Namer({"earlier": False, "now": True})
    step(70)
    assert np.all(c.anchor[0][0][0] == 60) and np.all(c.first[0][0][0] == 50) and c.kdue[0][0][1] == "flip"
    step(71)
    assert len(c.strong.images) == 1 and c.strong.images[0][0][100, 100, 0] == 50


def test_flip_read_does_not_shadow_the_batched_before_frames():
    key_chain = {"star": "the switch", "where": "tower", "why": "", "kept": "the red switch sits flat in its base", "conditions": [
        {"text": "a", "kind": "frame", "counter": None, "gain": None, "object": None},
        {"text": "b", "kind": "clip", "counter": None, "gain": None, "object": None}]}
    c = Chain(2, chain=key_chain, device="cpu", base=0.0, lag=2, embedder=eye, verify=True, cool=1)
    j, s2 = Fake(2), VerifyS2()
    c.set(j)
    c.lab.s2 = s2
    c.recheck = 10 ** 9
    c.strong = Namer({"earlier": False, "now": True})
    frame, patches = np.zeros((2, 240, 320, 3), np.uint8), torch.zeros(2, 300, 8)
    for v in range(1, 46):
        frame.fill(v)
        patches.fill_(v)
        c(patches, frame, {}, [False, False], [True, True])
    c.fire(0, c.chains[0], 0, np.zeros((240, 320, 3), np.uint8), torch.zeros(300, 8))
    c.paid[0].add(0)
    j.logit[1, 0] = 9
    frame.fill(46)
    patches.fill_(46)
    c(patches, frame, {}, [False, False], [True, True])
    assert len(c.strong.texts) == 1 and c.pending[1] is not None
    s = c.lab.verifies[-1]
    assert s["before"].shape == (240, 320, 3) and np.all(s["before"] == 44) and np.all(s["now"] == 46)


def test_object_names_reconcile_with_known_detectors(tmp_path):
    names = ["the wooden post the Chain Chomp is chained to", "the yellow Power Star"]
    chain = {"star": "S", "where": "course", "why": "", "conditions": [
        {"text": "on the post", "kind": "frame", "counter": None, "gain": None, "object": "Chain Chomp's wooden tethering post"},
        {"text": "post sinks", "kind": "clip", "counter": None, "gain": None, "object": "Chain Chomp's wooden tethering post"},
        {"text": "beside the gate", "kind": "frame", "counter": None, "gain": None, "object": "Iron gate enclosing the star"},
        dict(STAR, object=None)]}
    s2 = FakeS2(None, None, attach={"objects": ["the wooden post the Chain Chomp is chained to", "THE WOODEN POST THE CHAIN CHOMP IS CHAINED TO", "a brand new thing", "the yellow Power Star"]})
    c = attach(s2, json.loads(json.dumps(chain)), names, keep=True)
    assert [q["object"] for q in c["conditions"]] == [names[0], names[0], "Iron gate enclosing the star", None]
    assert "(object: Chain Chomp\'s wooden tethering post)".replace("\\", "") in s2.texts[-1] or "object: Chain Chomp" in s2.texts[-1]
    c = attach(s2, json.loads(json.dumps(chain)), names, keep=False)
    assert [q["object"] for q in c["conditions"]] == [names[0], names[0], "a brand new thing", names[1]]
