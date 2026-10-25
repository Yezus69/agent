import json

import numpy as np
import torch

from couch.agent.archive import DONE, Archive
from couch.agent.motor import layout
from couch.agent.recall import Recall

FACT, P = [25, 2, 2], 12


def views(seed=0):
    rng = np.random.default_rng(seed)
    a, b = rng.normal(size=64), rng.normal(size=64)
    th = 2 * np.pi * np.arange(P) / P
    v = np.cos(th)[:, None] * a + np.sin(th)[:, None] * b + 0.4 * rng.normal(size=(P, 64))
    v[8] = v[2]
    return v / np.abs(v).max() * 60


def place(r, b):
    return (r // 5 + (0, 4, 8 if r < 100 else 1)[b]) % P


def write(root, lo, hi, v, rng, look=None):
    look = look or (lambda r, b: v[place(r, b)])
    root.mkdir(parents=True, exist_ok=True)
    json.dump({"n": 3, "factors": FACT, "stride": 1}, open(root / "meta.json", "w"))
    cols = layout(FACT, False)
    for c in ("tok", "foot", "pad", "y", "flag", "count", "tick"):
        dt, sh = cols[c]
        x = np.zeros((hi - lo, 3, *sh), dt)
        rows = np.arange(lo, hi)
        if c == "tick":
            x[:] = rows[:, None]
        if c == "pad":
            x[..., 0] = rows[:, None] % 25
        if c == "count":
            x[:] = (3, 0, 4, 8)
        if c == "flag":
            x[rows == 100, 2] = DONE
        if c == "tok":
            for j, r in enumerate(rows):
                for b in range(3):
                    x[j, b] = np.clip(look(r, b)[None, None] + rng.normal(0, 2, (15, 20, 64)), -127, 127).astype(np.int8)
        with open(root / f"{c}.bin", "ab") as fh:
            fh.write(x.tobytes())


def setup(tmp_path, hi=180):
    v, rng = views(), np.random.default_rng(1)
    write(tmp_path / "s", 0, hi, v, rng)
    A = Archive([tmp_path / "s"], settle=0)
    return v, A, Recall(A, "cpu", dim=16, fit=2000, tie=20)


def where(rec, i):
    return place(int(rec.R[i]), int(rec.B[i]))


def query(v, p):
    return torch.as_tensor(np.clip(v[p][None, None, None] + np.zeros((1, 15, 20, 64)), -127, 127).astype(np.int8))


def test_directed_temporal_edges_cut_at_respawn(tmp_path):
    v, A, rec = setup(tmp_path)
    t = np.flatnonzero(rec.nxt >= 0)
    assert len(t) > 0 and (rec.R[rec.nxt[t]] > rec.R[t]).all() and (rec.B[rec.nxt[t]] == rec.B[t]).all()
    assert (rec.prv[rec.nxt[t]] == t).all()
    before = np.flatnonzero((rec.B == 2) & (rec.R == 95))[0]
    assert rec.nxt[before] == -1
    assert rec.nxt[np.flatnonzero((rec.B == 2) & (rec.R == 90))[0]] >= 0


def test_no_shortcut_through_lookalike_and_subgoal_follows_the_loop(tmp_path):
    v, A, rec = setup(tmp_path)
    pl = np.array([where(rec, i) for i in range(rec.N)])
    a, b = pl[rec.pairs[:, 0]], pl[rec.pairs[:, 1]]
    assert len(rec.pairs) > 0 and (a == b).mean() > 0.9
    assert not (((a == 2) & (b == 8)) | ((a == 8) & (b == 2))).any()
    assert rec.info["lookalike_cut"] > 0
    goal = {"store": str(tmp_path / "s"), "row": 110, "body": 0}
    assert place(110, 0) == 10
    out = rec.subgoals(torch.cat([query(v, 1), query(v, 9), query(v, 1)]), [goal, goal, None])
    (f1, c1), (f9, c9), (f0, c0) = out
    assert f0 is None and c0 == 0.0
    assert f1 is not None and c1 > 0.9 and where(rec, f1["at"]) == 1 and where(rec, f1["node"]) == 4
    assert f1["tok"].shape == (25, 15, 20, 64) and f1["pad"].shape == (25, 3) and f1["hud"].shape == (25, 4) and f1["thumb"].shape[0] == 25
    assert f1["ref"]["row"] == rec.R[f1["node"]] and f1["left"] == 15 and f1["total"] >= 45 and not f1["jump"]
    assert f9 is not None and f9["node"] == f9["goal"] == rec.goal(goal)
    t0 = rec.subgoals(query(v, 1), [query(v, 10)[0]])[0][0]
    assert t0 is not None and where(rec, t0["node"]) == 4


def test_unknown_place_returns_none(tmp_path):
    v, A, rec = setup(tmp_path)
    far = torch.as_tensor(np.random.default_rng(5).integers(-60, 60, (1, 15, 20, 64)).astype(np.int8))
    assert rec.subgoals(far, [{"store": str(tmp_path / "s"), "row": 110, "body": 0}])[0] == (None, 0.0)


def test_resume_round_trip_and_refresh(tmp_path):
    v, A, rec = setup(tmp_path, hi=120)
    goal = {"store": str(tmp_path / "s"), "row": 110, "body": 0}
    q = torch.cat([query(v, 1), query(v, 5)])
    a = rec.subgoals(q, [goal, goal])
    st = rec.state()
    other = Recall(A, "cpu", build=False)
    other.load(st)
    b = other.subgoals(q, [goal, goal])
    assert [x[0]["node"] for x in a] == [x[0]["node"] for x in b] and np.allclose([x[1] for x in a], [x[1] for x in b])
    assert other.stats()["nodes"] == rec.stats()["nodes"] and len(other.pairs) == len(rec.pairs)
    n0 = rec.N
    write(tmp_path / "s", 120, 180, v, np.random.default_rng(2))
    assert rec.refresh(tmp_path / "s") > 0 and rec.N > n0
    t = np.flatnonzero(rec.nxt >= 0)
    assert (rec.R[rec.nxt[t]] > rec.R[t]).all() and rec.nxt[np.flatnonzero((rec.B == 2) & (rec.R == 95))[0]] == -1
    assert rec.nxt[np.flatnonzero((rec.B == 0) & (rec.R == 115))[0]] >= 0
    pl = np.array([where(rec, i) for i in range(rec.N)])
    a2, b2 = pl[rec.pairs[:, 0]], pl[rec.pairs[:, 1]]
    assert not (((a2 == 2) & (b2 == 8)) | ((a2 == 8) & (b2 == 2))).any()
    f = rec.subgoals(query(v, 1), [{"store": str(tmp_path / "s"), "row": 170, "body": 0}])[0][0]
    assert f is not None and where(rec, f["node"]) == 4


def loop(seed, n=6):
    rng = np.random.default_rng(seed)
    a, b = rng.normal(size=64), rng.normal(size=64)
    th = 2 * np.pi * np.arange(n) / n
    v = np.cos(th)[:, None] * a + np.sin(th)[:, None] * b + 0.3 * rng.normal(size=(n, 64))
    return v / np.abs(v).max() * 60


def test_routes_cross_a_level_change_and_stop_before_the_jump(tmp_path):
    C, Kv = loop(3), loop(4)
    seq = lambda r, b: (r // 5 + b) % 12 if b < 2 else 6 + (r // 5) % 6
    look = lambda r, b: C[seq(r, b)] if seq(r, b) < 6 else Kv[seq(r, b) - 6]
    write(tmp_path / "s", 0, 120, None, np.random.default_rng(1), look)
    A = Archive([tmp_path / "s"], settle=0)
    rec = Recall(A, "cpu", dim=16, fit=2000, cut=10, tie=20)
    j = np.flatnonzero(rec.jmp)
    assert len(j) > 0 and all(seq(rec.R[x], rec.B[x]) in (5, 11) for x in j) and (rec.R[rec.nxt[j]] > rec.R[j]).all()
    assert (rec.offset(j, 2) == -1).all() and (rec.offset(rec.nxt[j], -2) == -1).all()
    goal = {"store": str(tmp_path / "s"), "row": 20, "body": 2}
    assert seq(20, 2) == 10
    q = lambda v: torch.as_tensor(np.clip(v[None, None, None] + np.zeros((1, 15, 20, 64)), -127, 127).astype(np.int8))
    (f2, c2), (f1, c1), (fk, ck) = rec.subgoals(torch.cat([q(C[2]), q(C[1]), q(Kv[1])]), [goal, goal, goal])
    for f, t in ((f2, 15), (f1, 20)):
        assert f is not None and f["jump"] and seq(rec.R[f["node"]], rec.B[f["node"]]) == 5 and f["left"] == t and f["total"] > t
    assert fk is not None and not fk["jump"] and fk["node"] == fk["goal"] == rec.goal(goal) and fk["left"] == 15 and fk["total"] >= 15
