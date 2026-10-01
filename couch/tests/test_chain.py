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


def test_object_hold():
    c, j = rig()
    b = Box(2)
    c.spots, c.names, c.pot = [b], [b.text], True
    c.chains[0]["obj"] = np.array([0] + [-1] * (len(c.chains[0]["conditions"]) - 1))
    c.pw, c.ph = 2.0, 48.0
    r = [tick(c)[0].copy()]
    for h in (12.0, 24.0, 96.0, 6.0):
        b.h[:] = h
        r.append(tick(c)[0].copy())
    b.h[:] = 48.0
    r.append(tick(c)[0].copy())
    r.append(tick(c, d=(1, 0))[0].copy())
    r.append(tick(c)[0].copy())
    np.testing.assert_allclose(np.array(r)[:, 0], [0, 0.5, 0.5, 1.0, -1.75, 1.75, 0, 2.0], atol=1e-6)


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


class VerifyS2:
    def __init__(self):
        self.jobs = []

    def ask(self, text, frames=(), key=None):
        f = Future()
        self.jobs.append((key, text, [x.copy() for x in frames], f))
        return f


def verifying(cool=50):
    c = Chain(2, chain=CHAIN, device="cpu", base=0.0, lag=2, embedder=eye, verify=True, cool=cool)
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
    assert out[3].tolist() == [1, 0] and out[2][0].argmax() == 1 and out[4] == [(0, 3, 2.0)]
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
    assert out[4] == [(0, 2, 4.0)] and out[3].tolist() == [2, 0]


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
    assert [x[0] for x in out[4]] == [0] and out[4][0][2] == 2.0 and not out[1].any()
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
    c.cid[0] = c.add(dict(CHAIN, star="T"), frozenset())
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


def test_free_after_unreached_lives():
    c, j = rig()
    assert not c.free().any()
    c.chains[0]["lives"] = 20
    assert c.free().all()
    c.chains[0]["reached"][0] = 1
    assert not c.free().any()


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
    c.phi[:] = 1.0
    tick(c)
    c.lab.step()
    assert len(s2.jobs) == 2 and all(k == "verify" for k, *_ in s2.jobs)
    s2.jobs[0][3].set_result({"true": True})
    c.lab.step()
    out = tick(c)
    assert out[4] and out[4][0][0] == 0 and out[4][0][2] == 2.0 and out[3][0] == 1


def test_dwell_pays_closeness_each_tick():
    c, j = rig()
    b = Box(2)
    c.spots, c.names, c.dwell, c.pw, c.ph = [b], [b.text], 0.1, 0.0, 48.0
    c.chains[0]["obj"] = np.array([0] + [-1] * (len(c.chains[0]["conditions"]) - 1))
    b.h[:] = 24.0
    r = [tick(c)[0][0] for _ in range(3)]
    np.testing.assert_allclose(r, [0.05] * 3, atol=1e-6)
    assert tick(c, d=(1, 0))[0][0] == 0.0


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
    assert '"b"' in s2.jobs[-1][1]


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
        c.phi[:] = 1.0
        tick(c)
        c.lab.step()
    ks = [x[1] for x in c.probes[0]]
    assert len(ks) == len(set(ks)) == 2 and c.pending[0] is None


def test_clean_advice_keeps_known_buttons():
    from couch.agent.chain import clean

    got = clean([{"stick": "still", "try": ["A", "Z", "X"], "avoid": ["C_LEFT", "A"]}, "bad"], 2, ("A", "B", "Z", "C_LEFT"))["advice"]
    assert got == [{"still": True, "try": ["A", "Z"], "avoid": ["C_LEFT"]}, {"still": False, "try": [], "avoid": []}]
    assert clean(None, 2, ("A",))["advice"] == [{"still": False, "try": [], "avoid": []}] * 2
    assert clean(got, 2, ("A", "B", "Z", "C_LEFT"))["advice"] == got


def test_advice_follows_head_and_stays_pay():
    c, j, s2 = verifying(cool=1)
    c.buttons, c.stay, c.probe = ("A", "B"), 1.5, 4
    c.advice = {0: [{"still": True, "try": ["A"], "avoid": ["B"]}, {"still": False, "try": ["B"], "avoid": ["A"]}, {"still": False, "try": [], "avoid": []}, {"still": False, "try": [], "avoid": []}]}
    c.trig = np.array([0.5, 0.5])
    j.logit[1, 1] = 9.0
    tick(c)
    assert c.advised()[0].tolist() == [False, False]
    j.logit[0, 0] = 9.0
    tick(c)
    still, tr, av = c.advised()
    assert still.tolist() == [True, False] and tr.tolist() == [[True, False], [False, False]] and av.tolist() == [[False, True], [False, False]]
    j.logit[0, 0] = -9.0
    for _ in range(c.linger):
        tick(c)
    assert c.advised()[0][0]
    tick(c)
    assert not c.advised()[0][0]
    c.stage[0], c.phi[:] = 1, 1.0
    c.lab.verifies.clear()
    s2.jobs.clear()
    tick(c)
    c.lab.step()
    assert len(c.stays[0]) == 1 and s2.jobs and s2.jobs[-1][0] == "verify"
    s2.jobs[-1][3].set_result({"true": True})
    c.lab.step()
    out = tick(c)
    assert any(x[0] == 0 and x[2] == 1.5 and x[3] == 300 for x in out[4]) and c.held == 1


def test_option_tries_advice_near_object():
    c, j, s2 = verifying(cool=1)
    c.buttons, c.opt = ("A", "B"), 1.0
    c.advice = {0: [{"still": True, "try": ["A"], "avoid": ["B"]}, {"still": False, "try": [], "avoid": []}, {"still": False, "try": [], "avoid": []}, {"still": False, "try": [], "avoid": []}]}
    c.trig = np.array([np.inf, np.inf])
    tick(c)
    assert not c.advised()[0].any()
    c.phi[:] = 1.0
    tick(c)
    assert c.advised()[0].all() and c.opts == 2
    c.opt = 0.0
    for _ in range(30):
        tick(c)
    assert not c.advised()[0].any()


def test_kick_starts_hold_on_new_try_button():
    c, j, s2 = verifying(cool=1)
    c.buttons, c.kick = ("A", "Z"), True
    c.advice = {0: [{"still": False, "try": ["A"], "avoid": []}, {"still": True, "try": ["A", "Z"], "avoid": []}, {"still": False, "try": [], "avoid": []}, {"still": False, "try": [], "avoid": []}]}
    c.chains[0]["conditions"][1]["kind"] = "frame"
    c.trig = np.array([np.inf, np.inf])
    assert c.holdstep(0) == (1, ["Z"])
    c.phi[:] = 1.0
    c.after(np.array([[12, 1, 0], [12, 0, 0]]))
    tick(c)
    assert not c.advised()[0].any()
    c.after(np.array([[12, 0, 1], [12, 0, 0]]))
    tick(c)
    assert c.advised()[0].tolist() == [True, False] and c.opts == 1


def test_ahead_adds_next_objects_first_condition():
    c, j, s2 = verifying()
    c.chains[0]["obj"] = np.array([0, 1, -1, -1])
    assert c.nxt(c.chains[0], 0) == [0]
    c.ahead = 1
    assert c.nxt(c.chains[0], 0) == [0, 1] and c.nxt(c.chains[0], 1) == [1]


def test_strong_second_look_gates_high_payments():
    c, j, s2 = verifying(cool=1)
    asked = []

    class Strong:
        def __init__(self, ans):
            self.ans = ans

        def ask(self, text, frames, key=None, effort=None):
            asked.append(text)
            f = Future()
            f.set_result(self.ans)
            return f

    c.strong, c.strong_min, c.run = Strong({"true": False}), 2.0, None
    f = Future()
    f.set_result(1)
    x = (0, 0, c.t, f, c.life[0], (0, np.zeros((240, 320, 3), np.uint8), None))
    conf, ev = [], np.zeros(2, bool)
    assert c.settle(0, c.chains[0], x, ev, conf) and asked and conf == []
    assert not c.settle(0, c.chains[0], x, ev, conf) and conf == [] and c.strong_no == 1
    c.strong = Strong({"true": True})
    assert c.settle(0, c.chains[0], x, ev, conf)
    assert not c.settle(0, c.chains[0], x, ev, conf) and len(conf) == 1 and conf[0][2] == 2.0


def test_strong_retries_unknown_once():
    c, j, s2 = verifying(cool=1)
    answers = [{"true": None}, {"true": True}]

    class Strong:
        def ask(self, text, frames, key=None, effort=None):
            f = Future()
            f.set_result(answers.pop(0))
            return f

    c.strong, c.strong_min, c.run = Strong(), 2.0, None
    f = Future()
    f.set_result(1)
    x = (0, 0, c.t, f, c.life[0], (0, np.zeros((240, 320, 3), np.uint8), None))
    conf, ev = [], np.zeros(2, bool)
    assert c.settle(0, c.chains[0], x, ev, conf) and c.settle(0, c.chains[0], x, ev, conf)
    assert not c.settle(0, c.chains[0], x, ev, conf) and len(conf) == 1 and not answers
