import numpy as np

from couch.adapter import remap
from couch.adapter.fleet import ShardedFleet


def pads(rng, n):
    p = np.zeros((n, 9), np.int64)
    p[:, 0] = rng.integers(0, 25, n)
    p[:, 1:] = rng.integers(0, 2, (n, 8))
    return p


def test_tables():
    assert len(set(map(tuple, np.concatenate([remap.STICK, remap.PERM], 1)))) == 48
    assert (remap.STICK[:, 12] == 12).all()
    ring = np.maximum(np.abs(np.arange(25) % 5 - 2), np.abs(np.arange(25) // 5 - 2))
    assert (ring[remap.STICK] == ring).all()
    assert remap.STICK[12, 22] == 2 and remap.STICK[12, 14] == 10
    assert set(remap.HELD).isdisjoint(remap.TRAIN) and len(remap.TRAIN) == 40 and 0 in remap.TRAIN


def test_identity_and_inverse():
    rng = np.random.default_rng(0)
    p = pads(rng, 480)
    m = np.tile(np.arange(48), 10)
    assert (remap.apply(p, np.zeros(480, int)) == p).all()
    q = remap.apply(p, m)
    assert (q[:, 4:] == p[:, 4:]).all()
    assert (remap.apply(q, remap.INV[m]) == p).all()
    assert (q != p).any(1)[m != 0].mean() > 0.5
    a = np.zeros((1, 9), np.int64)
    a[0, 1] = 1
    assert remap.apply(a, [2])[0, 2] == 1 and remap.apply(a, [2])[0, 1] == 0 and remap.apply(a, [1])[0, 1] == 1


def test_chosen_reexpresses_physical_pads_under_every_other_map():
    rng = np.random.default_rng(2)
    m, m2 = np.repeat(np.arange(48), 48 * 3), np.tile(np.arange(48), 48 * 3)
    for abz in ((1, 2, 3), (2, 5, 7)):
        p = rng.integers(-9, 9, (len(m), 9))
        p[:, 0] = rng.integers(0, 25, len(m))
        p[:, list(abz)] = rng.integers(0, 2, (len(m), 3))
        phys = remap.apply(p, m, abz)
        c = remap.chosen(phys, m2, abz)
        assert (remap.apply(c, m2, abz) == phys).all()
        assert (c[m == m2] == p[m == m2]).all() and (c != p).any(1)[m != m2].mean() > 0.5


def test_schedule_on_fake_fleet(tmp_path):
    n, every, t0, T = 6, 7, 5, 200
    fleet = object.__new__(ShardedFleet)
    fleet._acts, fleet.conns = np.zeros((n, 9), np.int32), []
    fleet.remap = remap.Schedule(n, every, {2, 4}, tmp_path, seed=3, tick=t0)
    rng = np.random.default_rng(1)
    sent, chosen = [], []
    for _ in range(T):
        p = pads(rng, n)
        keep = p.copy()
        fleet.send(p)
        assert (p == keep).all()
        chosen.append(keep)
        sent.append(fleet._acts.copy())
    rows = remap.read(tmp_path)
    assert (rows[:n]["tick"] == t0).all() and (rows[:n]["body"] == np.arange(n)).all()
    cur = np.full((T, n), -1)
    for i in range(n):
        r = rows[rows["body"] == i]
        assert set(r["map"]) <= set(remap.HELD if i in (2, 4) else remap.TRAIN)
        assert (np.diff(r["map"]) != 0).all()
        gaps = np.diff(r["tick"])
        assert 1 <= gaps[0] <= every and (gaps[1:] == every).all() and len(r) == 1 + (t0 + T - 1 - r["tick"][1]) // every + 1
        for k in range(T):
            cur[k, i] = r["map"][r["tick"] <= t0 + k][-1]
    for k in range(T):
        assert (sent[k] == remap.apply(chosen[k], cur[k])).all()
    assert fleet.remap.changes == len(rows) - n
    assert (fleet.remap.maps == cur[-1]).all()
