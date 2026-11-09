import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import precursor as P


def fake_window(path, at=90):
    T, n, d = 100, 3, 4
    h = np.zeros((T, n, d), np.float16)
    h[:, :, 0] = np.arange(T)[:, None]
    h[:, :, 1] = np.arange(n)[None]
    lid = np.zeros((T, n), np.int32)
    lid[40:, 0] = 1
    lit = np.ones((T, n), bool)
    lit[50, 0] = False
    np.savez(path, h=h, a=np.zeros((T, n, 5), np.uint8), lid=lid, lit=lit, ticks=np.arange(1000, 1000 + T), bodies=np.arange(n), t=1000 + T - 1, at=1000 + at)


def test_positives_are_the_star_takers_lit_states_of_the_star_life_before_the_star_and_everything_else_is_zero(tmp_path):
    fake_window(tmp_path / "w.npz")
    h, y, kind, dt = P.labelled(tmp_path / "w.npz", tau=30.0, stride=1)
    own = kind >= 2
    t_own = h[own, 0].astype(int)
    assert t_own.tolist() == [t for t in range(40, 91) if t != 50]
    assert (h[own, 1] == 0).all()
    assert np.allclose(y[own], np.exp(-(90 - t_own) / 30.0), atol=1e-3)
    assert np.allclose(dt[own], 90 - t_own)
    assert (kind[own] == 3).all()
    early = kind == 1
    assert h[early, 0].astype(int).tolist() == list(range(40)) and (h[early, 1] == 0).all() and (y[early] == 0).all()
    others = kind == 0
    assert sorted(set(h[others, 1].astype(int).tolist())) == [1, 2] and others.sum() == 200 and (y[others] == 0).all()


def test_the_auc_ranks_and_the_spearman_sign():
    assert P.auc(np.array([3.0, 4.0]), np.array([1.0, 2.0])) == 1.0
    assert P.auc(np.array([1.0]), np.array([2.0])) == 0.0
    assert P.spearman(np.array([1.0, 2.0, 3.0]), np.array([10.0, 20.0, 30.0])) == 1.0
