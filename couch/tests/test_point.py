import numpy as np
import pytest
import torch
import torch.nn.functional as F

from couch.agent import point

DEV = "cuda:0" if torch.cuda.is_available() else "cpu"


class Words:
    def __init__(self):
        self.e = F.normalize(torch.randn(4, 256, generator=torch.Generator().manual_seed(0)), dim=1)

    def vectors(self, ids):
        return self.e[torch.as_tensor(ids, dtype=torch.long)]


def fill(p, N, seed=0, mirror=False, one=False, did=0):
    g = np.random.default_rng(seed)
    va, vb = np.zeros(64, np.int8), np.zeros(64, np.int8)
    va[:8], vb[8:16] = 60, 60
    for a in range(N):
        X = g.integers(-8, 9, (15, 20, 64)).astype(np.int8)
        ca, cb = g.choice(300, 2, replace=False)
        X[ca // 20, ca % 20] += va
        if not one:
            X[cb // 20, cb % 20] += vb
        rows = []
        for c, k in ((ca, 0), (cb, 1))[:1 if one else 2]:
            x, y = c % 20 * 16 + 8, c // 20 * 16 + 8
            if mirror and a % 8 % point.HELD == point.HELD - 1:
                x = 320 - x
            rows.append({"x": float(x), "y": float(y), "c": k, "did": did + a, "body": a % 8, "t": a * 10})
        p.add(torch.as_tensor(X), rows)


def train(p, now=8000):
    seen = []
    while p.train(now):
        seen.append(p.last)
    return seen


@pytest.mark.parametrize("shuffle", [False, True])
def test_the_pointer_reads_the_words_and_its_shuffled_copies_cannot(shuffle):
    torch.manual_seed(0)
    p = point.Pointer(Words(), DEV, DEV, shuffle=shuffle, seed=0)
    fill(p, 800)
    seen = train(p)
    g = p.check(8000)
    assert g["n"] == 400 and g["by_k"]["2-3"]["n"] == 400, g
    if not shuffle:
        assert g["hit_live"] >= 0.9 and g["hit_base"] <= 0.15 and g["hit_blind"] <= 0.65 and g["hit_live"] - g["hit_blind"] >= 0.25, g
        assert g["pass"] and g["open"] and g["thr"] is not None and g["precision_at_thr"] >= 0.5, g
    else:
        assert g["hit_live"] <= 0.15 and not g["pass"] and not p.open and g["thr"] is None, g
        b, sy, _ = seen[-1]
        assert (p.rows["did"][sy] != p.rows["did"][b]).mean() > 0.95
        p.yoke(0.25)
        assert np.isfinite(p.thr) and (p.ho >= p.thr).mean() == 0.25
        g = p.check(8000)
        assert g["thr"] is not None and g["thr_own"] is None and g["coverage_at_thr"] == 0.25 and g["yoked_cover"] == 0.25, g
        p.yoke(0.0)
        assert p.thr == float("inf") and p.check(8000)["coverage_at_thr"] == 0.0


def test_the_gate_reads_only_held_out_bodies_and_never_trains_on_them():
    torch.manual_seed(0)
    p = point.Pointer(Words(), DEV, DEV, seed=0)
    fill(p, 800, mirror=True)
    seen = train(p)
    g = p.check(8000)
    held = p.rows["held"][:p.nr]
    assert g["n"] == int(held.sum()) == 400 and g["hit_live"] <= 0.3 and not g["pass"], g
    assert not any(held[b].any() or held[sy].any() or held[sp].any() for b, sy, sp in seen)
    train_rows = np.flatnonzero(~held)
    xy, _ = p.predict(p.nets["live"].eval(), train_rows)
    assert (np.linalg.norm(xy - np.stack([p.rows["x"][train_rows], p.rows["y"][train_rows]], 1), axis=1) <= point.HIT).mean() >= 0.9


def test_one_thing_frames_cannot_tell_a_phrase_blind_head_apart_and_the_check_splits_them():
    torch.manual_seed(0)
    p = point.Pointer(Words(), DEV, DEV, seed=0)
    fill(p, 400, seed=1, one=True)
    fill(p, 400, seed=2, did=400)
    train(p)
    g = p.check(8000)
    one, many = g["by_k"]["1"], g["by_k"]["2-3"]
    assert one["n"] == 100 and many["n"] == 200, g
    assert one["blind"] >= 0.8 and many["blind"] <= 0.7 and many["live"] >= 0.85, g


def test_calibration_picks_the_lowest_confidence_with_precision_at_least_half():
    mass = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05, 0.04, 0.03])
    hit = np.array([1, 1, 0, 1, 0, 1, 0, 0, 1, 0, 0, 0], bool)
    thr, prec, cover = point.calibrate(mass, hit, k=4)
    assert thr == 0.05 and prec == 0.5 and cover == round(10 / 12, 4)
    assert point.calibrate(mass, np.zeros(12, bool), k=4)[0] == float("inf")
