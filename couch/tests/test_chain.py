from concurrent.futures import Future
from pathlib import Path

import numpy as np
import pytest
import torch

from couch.agent.chain import STAR, Chain, Judge, Labeller, embed, fit_judge, parse_look, parse_sheet, repair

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


def rig(n=2, lag=2):
    c = Chain(n, chain=CHAIN, device="cpu", base=0.0, lag=lag, embedder=lambda t: np.eye(len(t), 64, dtype=np.float32))
    j = Fake(n)
    c.set(j)
    return c, j


def tick(c, d=(0, 0), picks=(0, 0), star=(0, 0), stars=(-1, -1)):
    n = c.n
    return c(torch.zeros(n, 300, 8), np.zeros((n, 240, 320, 3), np.uint8), {"picks": np.array(picks), "star": np.array(star, bool), "stars": np.array(stars)}, np.array(d, bool), np.ones(n, bool))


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
    def __init__(self, sheet, look):
        self.sheet, self.look, self.asked = sheet, look, []

    def ask(self, text, frames=(), key=None, **kw):
        self.asked.append(key)
        f = Future()
        f.set_result(self.sheet if key == "sheet" else self.look)
        return f


def test_labeller_second_look_and_audit(tmp_path):
    s2 = FakeS2([{"sample": 1, "answers": [True, False]}, {"sample": 2, "answers": [True, True]}], {"true": False})
    lab = Labeller(None, tmp_path / "store", "G", wait=0.0)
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
    back = Labeller(None, tmp_path / "store")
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
    np.testing.assert_allclose(np.array(r)[:, 0], [0, 0.5, 0.5, 1.0, -1.75, 0, 0], atol=1e-6)
