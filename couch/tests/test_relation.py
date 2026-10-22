import numpy as np

from couch.agent.relation import DIAG, HOLD, LAG, prices, relation, reward
from couch.agent.scorer import PX


def rec(eid, cls, x, y, w, h, age, conf=0.8, vis=1):
    return [eid, cls, x, y, w, h, 0, 0, age, conf, vis]


def rows(T, mario, stake, conf=0.8):
    r = np.zeros((T, 8, 11), np.float32)
    for t in range(T):
        r[t, 0] = rec(1, 1, *mario(t), 20, 30, t)
        if stake(t) is not None:
            r[t, 3] = rec(3, 3, *stake(t), 40, 60, t, conf)
    return r


def test_on_top_only_when_the_feet_are_in_the_top_band():
    stake = lambda t: (160, 150)
    top = 150 - 30
    feet = lambda yb: (lambda t: (160, yb - 15))
    on = relation(rows(10, feet(top + 5), stake), 3, "on_top")
    assert on["on"][1:].all() and not on["on"][0]
    for yb in (top - 4, top + 0.25 * 60 + 3, 150 + 30):
        r = relation(rows(10, feet(yb), stake), 3, "on_top")
        assert not r["on"].any()
    side = relation(rows(10, lambda t: (160 + 25, top + 5 - 15), stake), 3, "on_top")
    assert not side["on"].any() and side["touching"][1:].all() and side["near"][1:].all()


def test_overlap_filter_drops_a_target_box_drawn_on_the_avatar():
    r = rows(10, lambda t: (100, 100), lambda t: (100, 100))
    r[:, 3, 4:6] = [16, 24]
    f = relation(r, 3, "near")
    assert not f["verified"].any() and not f["on"].any()
    r[:, 3, 2] = 100 + 14
    f = relation(r, 3, "near")
    assert f["verified"][1:].all()


def test_verification_needs_two_consecutive_ticks_and_conf():
    r = rows(12, lambda t: (60, 100), lambda t: (200, 100) if t % 2 == 0 else None)
    assert not relation(r, 3, "near")["verified"].any()
    assert not relation(rows(12, lambda t: (60, 100), lambda t: (200, 100), conf=0.25), 3, "near")["verified"].any()
    f = relation(rows(12, lambda t: (60, 100), lambda t: (200, 100)), 3, "near")
    assert f["verified"].tolist() == [False] + [True] * 11
    r = rows(12, lambda t: (60, 100), lambda t: (200, 100))
    r[6, 3, 8] = 0
    assert relation(r, 3, "near")["verified"][[5, 6, 7, 8]].tolist() == [True, False, False, True]


def test_held_flag_after_three_ticks_and_one_event_per_run():
    stake = lambda t: (160, 150)
    mario = lambda t: (160, 120 + 5 - 15) if 2 <= t < 9 or 12 <= t < 14 else (60, 60)
    r = relation(rows(20, mario, stake), 3, "on_top")
    on = np.flatnonzero(r["on"]).tolist()
    assert on == list(range(2, 9)) + [12, 13]
    assert np.flatnonzero(r["held"]).tolist() == list(range(2 + HOLD - 1, 9))
    assert np.flatnonzero(r["event"]).tolist() == [2 + HOLD - 1]
    seg = np.zeros(20, np.int64)
    seg[5:] = 1
    r = relation(rows(20, mario, stake), 3, "on_top", seg=seg)
    assert np.flatnonzero(r["event"]).tolist() == [4, 5 + HOLD]


def test_progress_is_the_distance_decrease_over_five_ticks_and_prices_in_ticks():
    stake = lambda t: (300, 100)
    r = relation(rows(30, lambda t: (20 + 4 * t, 100), stake), 3, "near")
    v = 4 / DIAG
    assert np.allclose(r["prog"][LAG + 1:], v, atol=1e-6) and (r["prog"][:LAG + 1] == 0).all()
    away = relation(rows(30, lambda t: (20 + 4 * t, 100), stake), 3, "away_from")
    assert np.allclose(away["prog"], -r["prog"])
    seg = np.zeros(30, np.int64)
    seg[10:] = 1
    rs = relation(rows(30, lambda t: (20 + 4 * t, 100), stake), 3, "near", seg=seg)
    assert (rs["prog"][10:11 + LAG] == 0).all() and rs["prog"][11 + LAG] > 0
    ev = np.zeros(30, bool)
    ev[[7, 25]] = True
    P = prices(ev, r["prog"], seg)
    assert P["t_held"] == (7 + 15) / 2 and np.isclose(P["held"], PX * 11 / 10) and np.isclose(P["prog"], PX / v / 10, rtol=1e-4)
    rw = reward(rows(30, lambda t: (20 + 4 * t, 100), stake), 3, "near", P=P)
    assert np.allclose(rw[LAG + 1:], P["prog"] * v, rtol=1e-4)


def test_sensed_on_top_replaces_the_box_relation_and_keeps_box_progress():
    stake = lambda t: (160, 150)
    r = rows(12, lambda t: (100 + 4 * t, 150), stake)
    box = relation(r, 3, "on_top")
    s = np.zeros(12, bool)
    s[4:9] = True
    got = relation(r, 3, "on_top", sensed=s)
    assert (got["on"] == s).all() and got["event"].sum() == 1 and got["event"][4 + HOLD - 1]
    assert np.allclose(got["prog"], box["prog"]) and (got["near"] == box["near"]).all()
