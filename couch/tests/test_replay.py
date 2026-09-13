import time

import numpy as np
import pytest

from couch.memory.replay import CHUNK, TABLES, Replay, Table, fields

P, S, L = 30, 15, 67


def step(rng, i, pre_pca=0):
    d = {k: rng.integers(0, 100, size=s).astype(t) for k, (t, s) in fields(P, S, L).items()}
    d.update(t=i, capture_ns=i * 100_000_000 // 3, pre_pca=pre_pca)
    d["F"][:] = i
    return d


def fill(root, n, pre=0, seed=0):
    rng = np.random.default_rng(seed)
    r = Replay(root, P, S, L, 2000)
    for i in range(n):
        r.append(**step(rng, i, i < pre))
    return r, rng


def test_append_len_reopen(tmp_path):
    r, rng = fill(tmp_path, 40)
    assert len(r) == 40
    ro = Replay(tmp_path, P, S, L, 2000, mode="r")
    assert len(ro) == 40
    t0 = time.perf_counter()
    for i in range(40, 45):
        assert r.append(**step(rng, i)) == i
    print(f"append {(time.perf_counter() - t0) / 5 * 1e3:.3f} ms")
    assert len(ro) == 45
    assert ro.m["t"][44] == 44 and (ro.m["F"][44] == 44).all()
    with pytest.raises(AssertionError):
        r.append(**{k: v for k, v in step(rng, 45).items() if k != "logits"})
    with pytest.raises(ValueError):
        ro.m["t"][0] = 1


def test_sample_windows(tmp_path):
    r, rng = fill(tmp_path, 1500, pre=300)
    ro = Replay(tmp_path, P, S, L, 2000, mode="r")
    t0 = time.perf_counter()
    w = ro.sample_windows(16, 8, 8, rng, recent_s=20, holdout_s=10)
    print(f"sample {(time.perf_counter() - t0) * 1e3:.1f} ms")
    assert w["F"].shape == (16, 16, P, 128) and w["F"].dtype == np.float16
    assert w["a"].shape == (16, 16, S) and w["logits"].shape == (16, 16, L)
    assert w["planner_adj"].shape == (16, 16, 32, 32) and w["planner_adj"].dtype == np.uint8
    assert w["start"].shape == (16,) and w["hz0"].shape == (16, 5120) and w["hz0_valid"].shape == (16,)
    assert (w["t"] == w["start"][:, None] + np.arange(16)).all()
    assert (w["F"][:, :, 0, 0] == w["t"]).all()
    assert not w["pre_pca"].any() and (w["start"] >= 300).all()
    assert (w["start"] + 16 <= 1500 - 100).all()
    assert (w["start"][:8] >= 1500 - 100 - 200).all()
    assert (w["start"][8:] < 1500 - 100 - 200).any()
    w = ro.sample_windows(4, 8, 8, rng, recent_frac=0.0, recent_s=20, holdout_s=10)
    assert (w["start"] >= 300).all() and (w["start"] < 1500 - 100 - 200).any()
    with pytest.raises(AssertionError):
        ro.sample_windows(4, 1200, 100, rng, holdout_s=10)
    with pytest.raises(AssertionError):
        ro.sample_windows(4, 8, 8, rng, holdout_s=130)


def test_hz0_alignment(tmp_path):
    r, rng = fill(tmp_path, 400)
    for i in range(0, 400, 32):
        r.append_hz(i, np.full(3072, i, np.float32), np.full(2048, -i, np.float32))
    with pytest.raises(AssertionError):
        r.append_hz(5, np.zeros(3072), np.zeros(2048))
    w = r.sample_windows(32, 8, 8, rng, recent_s=10, holdout_s=1)
    a, v = w["start"], w["hz0_valid"]
    assert (a % 16 == 0).all() and (v == (a % 32 == 0)).all() and v.any() and not v.all()
    assert (w["hz0"][v, :3072] == a[v, None]).all() and (w["hz0"][v, 3072:] == -a[v, None]).all()
    assert not w["hz0"][~v].any()


def test_jpeg_roundtrip(tmp_path):
    r, _ = fill(tmp_path, 4)
    blobs = [bytes([i]) * (i + 1) * 7 for i in range(4)]
    for i in (0, 1, 3):
        r.append_jpeg(i, blobs[i])
    ro = Replay(tmp_path, P, S, L, 2000, mode="r")
    for i in (0, 1, 3):
        assert ro.jpeg(i) == blobs[i] and r.jpeg(i) == blobs[i]
    assert ro.jpeg(2) == b""


def test_goals_roundtrip(tmp_path):
    r, rng = fill(tmp_path, 1)
    e = rng.standard_normal(936).astype(np.float16)
    r.add_goal(3, e, 1234, 60.0, 2, 1, 5, 17, 4)
    ro = Replay(tmp_path, P, S, L, 2000, mode="r")
    g = ro.goal_row(3)
    assert (g["encoder_inputs"] == e).all() and g["issued_t"] == 1234 and g["ttl_s"] == 60.0 and g["valid"] == 1
    assert (g["source"], g["family"], g["type"], g["target_node"], g["hops_at_start"]) == (2, 1, 5, 17, 4)
    gi = ro.goal_inputs(np.array([[3, 0], [0, 3]]))
    assert gi.shape == (2, 2, 936) and gi.dtype == np.float16
    assert (gi[0, 0] == e).all() and not gi[0, 1].any() and not ro.goal_row(0)["valid"]


def test_replay_open(tmp_path):
    r, _ = fill(tmp_path, 40)
    ro = Replay.open(tmp_path)
    assert ro.mode == "r" and len(ro) == 40 and ro.capacity == 2000
    assert ro.m.keys() == r.m.keys() == fields(P, S, L).keys()
    assert all(ro.m[k].shape == r.m[k].shape and ro.m[k].dtype == r.m[k].dtype for k in r.m)
    assert (ro.m["F"][39] == 39).all() and (ro.m["a"][:40] == r.m["a"][:40]).all()
    with pytest.raises(ValueError):
        ro.m["t"][0] = 1


def test_replay_holdout_windows(tmp_path):
    r, rng = fill(tmp_path, 1500, pre=300)
    ro = Replay.open(tmp_path)
    w = ro.sample_windows(16, 8, 8, rng, recent_frac=1.0, recent_s=20, holdout_s=10, holdout=True)
    s = w["start"]
    assert s.shape == (16,) and (s % 16 == 0).all() and (s + 8 >= 1500 - 100).all() and (s + 16 <= 1500).all()
    assert (w["t"] == s[:, None] + np.arange(16)).all() and not w["pre_pca"].any() and len(np.unique(s)) > 1
    with pytest.raises(AssertionError):
        ro.sample_windows(4, 200, 8, rng, holdout_s=10, holdout=True)
    r, rng = fill(tmp_path / "b", 200, pre=150)
    w = r.sample_windows(8, 8, 8, rng, holdout_s=10, holdout=True)
    assert (w["start"] >= 150).all() and (w["start"] % 16 == 0).all() and not w["pre_pca"].any()
    with pytest.raises(AssertionError):
        r.sample_windows(8, 8, 8, rng, holdout_s=10)


def test_table_append_reopen_grow(tmp_path):
    w = Table.open(tmp_path, "pair_labels", "w")
    r = Table.open(tmp_path, "pair_labels", "r")
    assert len(w) == len(r) == 0 and len(r.rows) == 0 and len(w.m) == CHUNK
    assert w.append(clip_a=1, clip_b=2, preferred=1, query_t=5) == 0
    assert len(r) == 1 and r.rows[0]["clip_b"] == 2 and r.rows["preferred"][0] == 1 and w.rows["query_t"][0] == 5
    t0 = time.perf_counter()
    for i in range(1, CHUNK + 10):
        assert w.append(clip_a=i, clip_b=-i, preferred=i % 3, query_t=i) == i
    print(f"table append {(time.perf_counter() - t0) / (CHUNK + 9) * 1e6:.0f} us")
    assert len(w) == CHUNK + 10 and len(w.m) == 2 * CHUNK
    rows = r.rows
    assert len(rows) == CHUNK + 10 and rows["clip_a"][CHUNK + 5] == CHUNK + 5
    assert (rows["clip_b"][1:] == -rows["clip_a"][1:]).all()
    assert (rows["preferred"][1:] == np.arange(1, CHUNK + 10) % 3).all()
    with pytest.raises(AssertionError):
        w.append(nope=1)
    with pytest.raises(ValueError):
        rows["clip_a"][0] = 1
    assert len(Table.open(tmp_path, "pair_labels").rows) == CHUNK + 10
    assert w.append(clip_a=7) == CHUNK + 10 and r.rows[CHUNK + 10]["clip_b"] == 0 and r.rows[CHUNK + 10]["clip_a"] == 7


def test_table_dtypes_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    for name, spec in TABLES.items():
        d = np.dtype(spec)
        row = {k: b"x" * 3 if d[k].kind == "S" else rng.integers(0, 100, d[k].shape).astype(d[k].base) for k in d.names}
        w = Table.open(tmp_path, name, "w")
        w.append(**row)
        got = Table.open(tmp_path, name).rows[0]
        assert got.dtype == d and w.rows.dtype == d
        for k, v in row.items():
            assert np.array_equal(got[k], v), (name, k)
