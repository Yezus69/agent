import collections

import numpy as np

from couch.agent import climb


def fake(n=2, shuffle=False):
    c = climb.Climb.__new__(climb.Climb)
    c.n, c.t, c.shuffle, c.rng, c.plog, c.probes, c.ok = n, 0, shuffle, np.random.default_rng(0), None, [], []
    c.sense = climb.Sense(n, 0.1252)
    c.D = {k: [] for k in ("body", "t", "g", "prop", "next", "A", "died", "trunc", "settled", "k0", "A0", "died0")}
    c.cur, c.closed, c.fades, c.recent, c.counts = [None] * n, [collections.deque() for _ in range(n)], [collections.deque() for _ in range(n)], collections.deque(), collections.Counter()
    c.tokf, c.learn, c.logs, c.llock, c.held = None, True, [], __import__("threading").Lock(), 4
    return c


def test_sense_pays_a_new_scene_once_charges_a_death_and_does_not_pay_the_way_back():
    s = climb.Sense(1, 0.1252)
    A, B = np.eye(64)[0] * 50, np.eye(64)[1] * 50
    seq = [("A", False, 4)] * 40 + [("A", True, -1)] * 5 + [("B", False, 4)] * 80 + [("B", True, -1)] * 5 + [("A", False, 4)] * 80 + [("A", True, -1)] * 5 + [("A", False, 3)] * 80
    ev = []
    for t, (sc, dk, lv) in enumerate(seq):
        ev += s.step(t, np.array([dk]), np.array([lv]), np.array([A if sc == "A" else B]), np.array([t == 0]))
    assert [(e["kind"], e["paid"]) for e in ev] == [("arrival", True), ("arrival", False), ("death", False)]


def test_an_arrival_whose_window_spans_a_restart_is_paid_in_its_own_life():
    s = climb.Sense(1, 0.1252)
    A, B = np.eye(64)[0] * 50, np.eye(64)[1] * 50
    seq = [("A", False, 4)] * 40 + [("A", True, -1)] * 5 + [("B", False, 4)] * 120
    ev = []
    for t, (sc, dk, lv) in enumerate(seq):
        ev += s.step(t, np.array([dk]), np.array([lv]), np.array([A if sc == "A" else B]), np.array([t in (0, 75)]))
    assert [(e["kind"], e["paid"], e["life"]) for e in ev] == [("arrival", True, 0)] and s.life[0] == 75


def test_a_fade_from_the_floor_is_a_death_when_the_count_vanishes_or_resets_but_not_when_it_returns():
    for after, want in ((-1, "death"), (4, "death"), (0, "arrival")):
        s = climb.Sense(1, 0.1252)
        A = np.eye(64)[0] * 50
        seq = [(False, 0)] * 40 + [(True, -1)] * 5 + [(False, after)] * 80
        ev = []
        for t, (dk, lv) in enumerate(seq):
            ev += s.step(t, np.array([dk]), np.array([lv]), np.array([A]), np.array([t == 0]))
        assert [e["kind"] for e in ev] == [want]


def test_a_game_over_by_the_floor_case_asks_for_a_restart_and_an_ordinary_death_does_not():
    for floor, want in ((0, True), (3, False)):
        s = climb.Sense(1, 0.1252)
        A = np.eye(64)[0] * 50
        seq = [(False, floor)] * 40 + [(True, -1)] * 5 + [(False, -1 if floor == 0 else 2)] * 80
        ev = []
        for t, (dk, lv) in enumerate(seq):
            ev += s.step(t, np.array([dk]), np.array([lv]), np.array([A]), np.array([t == 0]))
        assert [(e["kind"], e["gameover"]) for e in ev] == [("death", want)]


def test_a_death_costs_exactly_one_life_so_a_misread_drop_through_a_door_is_an_arrival():
    for before, after, want in ((3, 0, "arrival"), (4, 3, "death"), (2, 1, "death"), (4, 2, "arrival")):
        s = climb.Sense(1, 0.1252)
        A, B = np.eye(64)[0] * 50, np.eye(64)[1] * 50
        seq = [("A", False, before)] * 40 + [("A", True, -1)] * 5 + [("B", False, after)] * 80
        ev = []
        for t, (sc, dk, lv) in enumerate(seq):
            ev += s.step(t, np.array([dk]), np.array([lv]), np.array([A if sc == "A" else B]), np.array([t == 0]))
        assert [e["kind"] for e in ev] == [want], (before, after)
