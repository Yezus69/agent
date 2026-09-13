import numpy as np

from couch.configs import load
from couch.perception.tracker import Tracker

CFG = load("sm64")["perception"]["tracker"]
R, C, P = 15, 20, 300
RNG = np.random.default_rng(0)
BG = RNG.standard_normal((P, 128)).astype(np.float32)
V, U = RNG.standard_normal(128).astype(np.float32), RNG.standard_normal(128).astype(np.float32)


def frame(r, c, v=V):
    F = BG.copy()
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if 0 <= r + dr < R and 0 <= c + dc < C:
                F[(r + dr) * C + c + dc] = v
    return F.astype(np.float16)


def test_tracker_follows_area_dir_lost_changed():
    tr = Tracker(CFG, R, C)
    F0 = frame(7, 4)
    tpl = tr.template_from_box(F0, [6 * 1000 / R, 3 * 1000 / C, 9 * 1000 / R, 6 * 1000 / C])
    assert np.allclose(tpl, V, atol=1e-2) and np.allclose(tr.template_from_argmax(F0, 7 * C + 4), V, atol=1e-2)
    assert not tr.template_from_box(F0, [0, 0, 1, 1]).any()
    tr.set(0, tpl, -1, None)
    tf = tr.update(F0, 0)[1]
    assert abs(tf[0, 0] - 4.5 / C) < 0.02 and abs(tf[0, 1] - 7.5 / R) < 0.02 and abs(tf[0, 2] - 9 / P) < 1e-6
    assert not tf[0, 3] and not tf[0, 4:].any() and not tf[1:].any()
    for t in range(1, 30):
        tgt, tf, m = tr.update(frame(7, 4 + t), t)
        assert list(m) == [1, 0, 0, 0, 0, 0] and np.allclose(tgt[0], tpl, atol=1e-2)
        if 5 + t <= C - 1:
            assert (
                abs(tf[0, 0] - (4.5 + t) / C) < 0.02
                and abs(tf[0, 2] - 9 / P) < 1e-6
                and list(tf[0, 4:]) == [0, 0, 0, 1]
            )
            assert not tr.lost[0] and not tr.changed[0]
    assert tf[0, 2] == 0 and tr.low[0] == t - (C - 4)
    for t in range(30, 60):
        tgt, tf, m = tr.update(frame(7, 40), t)
    assert tr.lost[0] and tf[0, 3] == 1 and not tr.changed[0] and tr.area_hist[0, -1] == 0 and tr.area_hist[0].max() > 0
    assert tf[0, 2] == 0 and list(tf[0, 4:]) == [0, 0, 0, 1]
    tr.set(1, V, tr.t, None)
    for t in range(60, 70):
        tr.update(frame(7, 10), t)
    assert not tr.lost[1] and abs(tr.cx[1] - 10.5 / C) < 0.02 and list(tr.last_dir[1]) == [0, 0, 0, 0]
    for t in range(70, 70 + CFG["changed_ticks"]):
        assert not tr.changed[1] and not tr.lost[1]
        tgt, tf, m = tr.update(frame(7, 10, U), t)
    assert tr.changed[1] and tr.lost[1] and tf[1, 3] == 1 and abs(tf[1, 0] - 10.5 / C) < 0.15
    assert list(m) == [1, 1, 0, 0, 0, 0]
    tr.update(frame(7, 10), 90)
    assert not tr.changed[1] and not tr.lost[1] and tr.low[1] == 0
    tr.clear(1)
    tgt, tf, m = tr.update(frame(7, 10), 91)
    assert list(m) == [1, 0, 0, 0, 0, 0] and not tf[1].any() and not tgt[1].any() and not tr.area_hist[1].any()
    tr.clear_all()
    assert not tr.update(frame(7, 10), 92)[2].any()


def test_tracker_set_replays_from_sent_frame():
    frames = [frame(3 + t // 2, 2 + t) for t in range(12)]
    live, late = Tracker(CFG, R, C), Tracker(CFG, R, C)
    live.set(0, V, -1, None)
    for t in range(4, 12):
        live.update(frames[t], t)
    for t in range(12):
        late.update(frames[t], t)
    assert late.t == 11 and not late.active.any()
    late.set(0, V, 3, lambda t: frames[t])
    for k in ("cx", "cy", "area", "low", "lost", "changed", "last_dir", "area_hist", "loc"):
        assert np.array_equal(getattr(live, k), getattr(late, k)), k
    assert np.allclose(late.area_hist[0, -8:], 9 / P) and not late.area_hist[0, :-8].any()
    assert abs(late.cx[0] - 13.5 / C) < 0.02 and abs(late.cy[0] - 8.5 / R) < 0.02
    a, b = live.update(frames[11], 12), late.update(frames[11], 12)
    assert all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))
