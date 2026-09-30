from concurrent.futures import Future
from pathlib import Path

import numpy as np
import pytest
import torch

from couch.agent.chain import STAR, Chain, Judge, Labeller, ask_author, attach, embed, fit_judge, obj, parse_box, parse_look, parse_sheet, repair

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


def rig(n=2, lag=2):
    c = Chain(n, chain=CHAIN, device="cpu", base=0.0, lag=lag, embedder=eye)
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
    assert [x[0][0] for x in r] == [0, 0, 2, 0, 4] and [x[0][1] for x in r] == [0, 0, 0, 0, 0]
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
    c.asks[frozenset({"S"})] = f = Future()
    tick(c, stars=(1, 0))
    assert c.taken[0] == frozenset({"S"}) and c.taken[1] == frozenset() and c.cid.tolist() == [0, 0]
    f.set_result(other)
    tick(c)
    assert c.cid.tolist() == [1, 0] and c.chains[1]["star"] == "T" and c.chains[1]["key"] == frozenset({"S"})


def test_repair():
    assert repair(None) is None and repair({"conditions": "x"}) is None
    a = {"star": "Behind the gate", "where": "BoB", "why": "w", "conditions": [
        {"text": "Mario near the gate", "kind": "frame"}, {"text": "bad", "kind": "smell"}, "junk", {"text": "", "kind": "frame"},
        {"text": "red coin", "kind": "counter", "counter": "coins", "gain": "2"}, {"text": "lives", "kind": "counter", "counter": "lives", "gain": 1},
        {"text": "coins none", "kind": "counter", "counter": "coins", "gain": None}, {"text": "Mario near the gate", "kind": "clip"},
        {"text": "star grabbed", "kind": "counter", "counter": "stars", "gain": 1}, {"text": "post lower", "kind": "clip"}]}
    c = repair(a)
    assert [q["text"] for q in c["conditions"]] == ["Mario near the gate", "red coin", "post lower", "star grabbed"]
    assert c["conditions"][1]["gain"] == 2 and c["conditions"][-1] == {"text": "star grabbed", "kind": "counter", "counter": "stars", "gain": 1}
    c = repair({"conditions": [{"text": f"c{k}", "kind": "frame"} for k in range(9)]})
    assert len(c["conditions"]) == 9 and c["conditions"][-1] == STAR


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
    c.spots, c.names = [b], [b.text]
    c.chains[0]["obj"] = np.array([0] + [-1] * (len(c.chains[0]["conditions"]) - 1))
    c.pw, c.ph, c.gamma = 2.0, 48.0, 1.0
    r = [tick(c)[0].copy()]
    for h in (12.0, 24.0, 96.0, 6.0):
        b.h[:] = h
        r.append(tick(c)[0].copy())
    r.append(tick(c, d=(1, 0))[0].copy())
    b.h[:] = 48.0
    r.append(tick(c)[0].copy())
    np.testing.assert_allclose(np.array(r)[:, 0], [0, 0.5, 0.5, 1.0, 0, 0, 2.0], atol=1e-6)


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
    c = Chain(2, chain=OBJ, run=tmp_path, device="cpu", base=0.0, lag=2, embedder=eye)
    j = Fake(2)
    c.set(j)
    assert c.chains[0]["obj"].tolist() == [-2, -2, -1, -1] and c.known() == ["the red door", "the thing"]
    assert {k: o["texts"] for k, o in c.lab.objs.items()} == {"the red door": {"a"}, "the thing": {"b"}} and c.lab.pending() == ["the red door", "the thing"]
    b = Box(2)
    c.spots, c.names, c.ver = [b], [b.text], c.ver + 1
    tick(c)
    assert c.chains[0]["obj"].tolist() == [-2, 0, -1, -1]
    for h, want in ((12.0, 0.5), (48.0, 1.5), (96.0, 0.0)):
        b.h[:] = h
        assert tick(c)[0][0] == pytest.approx(want)
    j.logit[0, 0] = 9.0
    assert [tick(c)[0][0] for _ in range(3)] == [0, 0, 2]
    b.h[:] = 24.0
    assert tick(c)[0][0] == 0
    tick(c, d=(1, 0))
    b.h[:] = 48.0
    assert tick(c)[0][0] == pytest.approx(2.0)


def test_labeller_boxes(tmp_path):
    boxes = [{"box": [100, 60, 300, 260], "n": 1}, {"box": None, "n": 0}, {"box": [200, 100, 400, 300], "n": 1}, {"box": [1, 2, 3]}]
    s2 = FakeS2([{"sample": k, "answers": [False]} for k in range(1, 5)], {"true": False}, boxes)
    lab = Labeller(None, tmp_path / "store", "G", wait=0.0, rate=4, objects=tmp_path / "objects", compact=False)
    lab.s2, lab.focus = s2, 1.0
    frame = np.zeros((240, 320, 3), np.uint8)

    def cur(k):
        x = np.zeros((300, 8), np.float16)
        x[:, k] = 1
        return x

    offer = lambda k, t: lab.offer(k, t, frame, cur(k), cur(k), "random", (("a", "frame"),))
    offer(0, 0)
    assert not lab.bq
    lab.want("red door", ["a"])
    for k in range(4):
        offer(k, k)
    lab.step()
    lab.step()
    o = lab.objs["red door"]
    assert s2.asked == ["box", "box", "sheet", "sheet"] and len(lab.store) == 5 and '"red door" that is nearest to the avatar' in s2.texts[0]
    assert [(r["src"], r["box"]) for r in o["rows"]] == [("env0:0", (50, 30, 150, 130)), ("env1:1", None)] and lab.nbox("red door") == 1
    lab.sent.clear()
    offer(0, 9)
    lab.step()
    lab.step()
    assert s2.asked[4:] == ["box", "box", "sheet"] and lab.calls["box"] == 4
    assert [(r["src"], r["box"]) for r in o["rows"]][2:] == [("env0:9", (100, 50, 200, 150))] and lab.nbox("red door") == 2
    lab.save()
    back = Labeller(None, tmp_path / "store", objects=tmp_path / "objects", compact=False)
    rows = back.objs["red door"]["rows"]
    assert [(r["src"], r["box"]) for r in rows] == [(r["src"], r["box"]) for r in o["rows"]] and back.nbox("red door") == 2 and back.pending() == ["red door"]
    assert np.array_equal(rows[2]["cur"], cur(0)) and rows[2]["jpg"] == o["rows"][2]["jpg"]
    offer(1, 10)
    o["fit"] = True
    offer(2, 11)
    assert not lab.bq and not lab.pending()


def scene(rng, h=None, r=8, col=10):
    x = rng.normal(size=(15, 20, 8)).astype(np.float32)
    if h:
        x[r, col, 0] += 6
        x[r, col, 1] += h / 16
    return x.reshape(300, 8).astype(np.float16)


def test_detector_fit_and_pay(tmp_path):
    torch.manual_seed(0)
    rng, n = np.random.default_rng(0), 16
    c = Chain(n, chain=OBJ, run=tmp_path, device="cpu", base=0.0, lag=2, embedder=eye, flip=None, compact=False)
    c.set(Fake(n))
    o = c.lab.objs["the red door"]
    for k in range(200):
        h, r, col = (rng.uniform(16, 64), int(rng.integers(4, 15)), int(rng.integers(1, 19))) if k % 3 == 0 else (None, 0, 0)
        o["rows"].append({"cur": scene(rng, h, r, col), "box": (col * 16.0, r * 16 + 8 - h, col * 16 + 16.0, r * 16 + 8.0) if h else None, "src": f"env{k % 8}:{k * 600}", "jpg": b"", "saved": False})
    called = []
    c.detectors = lambda: called.append(1)
    assert c.refit() is None and called == [1]
    del c.detectors
    c.detectors(need=80, steps=10)
    assert not o["fit"] and o["report"]["f1"] is None and c.names == []
    c.detectors(steps=120, batch=16, lr=3e-3)
    assert o["fit"] and o["report"]["f1"] >= 0.8 and c.names == ["the red door"] and (tmp_path / "objects" / o["slug"] / "head.pt").exists()
    step = lambda h: c(torch.from_numpy(np.stack([scene(rng, h) for _ in range(n)])), np.zeros((n, 240, 320, 3), np.uint8), {}, np.zeros(n, bool), np.ones(n, bool))[0].mean()
    step(None)
    assert c.chains[0]["obj"].tolist() == [0, -2, -1, -1] and c.lab.pending() == ["the thing"]
    r = [step(h) for h in (None, 16, 64, None)]
    assert abs(r[0]) < 0.3 and r[1] > 0.8 and r[2] > 0.2 and abs(r[3]) < 1e-6, r
    back = Chain(n, chain=OBJ, run=tmp_path, device="cpu", base=0.0, lag=2, embedder=eye, flip=None, compact=False)
    assert back.names == ["the red door"] and back.chains[0]["obj"].tolist() == [0, -2, -1, -1] and back.lab.pending() == ["the thing"]
