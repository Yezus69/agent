import collections
import json

import numpy as np
import torch

from couch.agent import climb
from couch.agent.motor import Head


class Owner:
    def __init__(self, n, parent, learn=False, eps=0.0, beta=1.0):
        self.parent, self.learn, self.eps, self.beta, self.dark = parent, learn, eps, beta, np.zeros(n, bool)
        self.q, self.qlock, self.rng, self.gen = climb.qhead(), __import__("threading").Lock(), np.random.default_rng(0), torch.Generator().manual_seed(0)
        self.made = []

    def decide(self, i, t, g, prop, tok3, k0, spread):
        self.made.append((i, t, g, prop, k0))


def test_zero_q_follows_the_parent_rule_and_exploration_stays_in_its_top_16():
    torch.manual_seed(0)
    parent = Head(drop=0.0).eval()
    tok = torch.randint(-60, 60, (6, 3, 15, 20, 64), dtype=torch.int8)
    k, xy = parent.point(tok)
    o = Owner(6, parent)
    g = climb.Goals(o, 6)
    g.tok3 = tok
    out = g(0, np.ones(6, bool))
    assert [m[2] for m in o.made] == k.tolist() and [m[4] for m in o.made] == k.tolist() and all(m[3] == 1.0 for m in o.made)
    for j, (kind, *rest) in enumerate(out):
        if k[j] < 300:
            assert kind == "goal" and abs(rest[0] - float(xy[j, 0])) < 1e-3 and abs(rest[1] - float(xy[j, 1])) < 1e-3
    o2 = Owner(6, parent, learn=True, eps=1.0)
    g2 = climb.Goals(o2, 6)
    g2.tok3 = tok
    g2(0, np.ones(6, bool))
    top = parent(tok)[0].log_softmax(1).topk(16, 1).indices
    assert all(m[2] in top[m[0]].tolist() and abs(m[3] - 1 / 16) < 1e-6 for m in o2.made)


def test_free_parent_with_zero_q_is_uniform_and_dark_frames_wait():
    o = Owner(1, None)
    g = climb.Goals(o, 1)
    g.tok3 = torch.zeros(1, 3, 15, 20, 64, dtype=torch.int8)
    for t in range(0, 3040 * 120, 120):
        g(t, np.array([False]))
    ks = np.array([m[2] for m in o.made])
    assert len(set(ks.tolist())) > 290 and abs((ks >= 300).mean() - 4 / 304) < 0.006
    o.dark[0] = True
    assert g(10 ** 7, np.array([True]))[0] is None


def fake(n=2, shuffle=False):
    c = climb.Climb.__new__(climb.Climb)
    c.n, c.t, c.shuffle, c.rng, c.plog, c.probes, c.ok = n, 0, shuffle, np.random.default_rng(0), None, [], []
    c.sense = climb.Sense(n, 0.1252)
    c.D = {k: [] for k in ("body", "t", "g", "prop", "next", "A", "died", "trunc", "settled", "k0", "A0", "died0")}
    c.cur, c.closed, c.fades, c.recent, c.counts = [None] * n, [collections.deque() for _ in range(n)], [collections.deque() for _ in range(n)], collections.deque(), collections.Counter()
    c.tokf, c.learn, c.logs, c.llock, c.held = None, True, [], __import__("threading").Lock(), 4
    return c


def test_a_decision_is_paid_only_for_fades_that_start_in_its_interval_and_a_death_ends_it():
    c = fake()
    tok = torch.zeros(3, 15, 20, 64, dtype=torch.int8)
    c.decide(0, 0, 5, 1.0, tok, 5, 0.0)
    c.decide(1, 0, 7, 1.0, tok, 7, 0.0)
    c.fades[0].extend([{"a": 40, "kind": "arrival", "paid": True}, {"a": 99, "kind": "arrival", "paid": True}, {"a": 100, "kind": "arrival", "paid": True}])
    c.fades[1].append({"a": 60, "kind": "death", "paid": False})
    c.t = 100
    c.decide(0, 100, 9, 1.0, tok, 9, 0.0)
    c.decide(1, 100, 3, 1.0, tok, 3, 0.0)
    c.settle_decisions()
    assert c.D["A"][:2] == [2.0, 0.0] and c.D["died"][:2] == [False, True] and c.D["next"][:2] == [2, 3] and c.ok == [0, 1]
    c.shut(0, 150, trunc=True)
    c.t = 200
    c.settle_decisions()
    assert c.D["trunc"][2] and 2 not in c.ok and c.D["A"][2] == 1.0


def test_the_twin_borrows_pairs_from_its_own_last_30_game_minutes():
    c = fake(1, shuffle=True)
    tok = torch.zeros(3, 15, 20, 64, dtype=torch.int8)
    c.recent.extend([(0, 9.0, True)])
    c.t = climb.MEMORY + 500
    for t in range(0, 2000, 100):
        c.decide(0, c.t + t, 1, 1.0, tok, 1, 0.0)
    c.fades[0].append({"a": c.t + 150, "kind": "arrival", "paid": True})
    c.t += 5000
    c.settle_decisions()
    got = [(a, d) for a, d, s in zip(c.D["A"], c.D["died"], c.D["settled"]) if s]
    assert (9.0, True) not in got and set(got) <= {(0.0, False), (1.0, False)} and len(got) == 19


def test_sarsa_target_bootstraps_from_the_next_decision_taken(tmp_path):
    c = fake(1)
    c.dir, c.tdev, c.tau, c.qsteps, c.qloss, c.sync, c.qlock = tmp_path, torch.device("cpu"), 100.0, 0, 0.0, 200, __import__("threading").Lock()
    rows = []
    c.log = rows.append
    c.logs, c.llock = [], __import__("threading").Lock()
    c.q = climb.qhead()
    c.qlive = climb.qhead()
    c.qopt = torch.optim.SGD(c.qlive.parameters(), 0.0)
    qt = climb.qhead()
    with torch.no_grad():
        qt.edge[-1].bias.copy_(torch.tensor([0.0, 0.0, 0.0, 3.0]))
    c.qt = qt
    land_update = climb.land.Lander.update
    climb.land.Lander.update = lambda self: False
    try:
        with open(tmp_path / "tokens.bin", "wb") as fh:
            fh.write(np.zeros((600, climb.REC), np.int8).tobytes())
        c.D = {"body": [0] * 600, "t": [100 * j for j in range(600)], "g": [303 if j % 2 else 5 for j in range(600)], "prop": [1.0] * 600, "next": [j + 1 for j in range(600)],
               "A": [1.0] * 600, "died": [False] * 600, "trunc": [False] * 600, "settled": [True] * 600, "k0": [0] * 600}
        c.ok = list(range(0, 598, 2))
        c.update()
        assert abs(rows[-1]["target_mean"] - (1 + np.exp(-10 / 100) * 3)) < 1e-4
        c.D["died"] = [True] * 600
        c.qsteps = 9
        c.update()
        assert abs(rows[-1]["target_mean"] - 1.0) < 1e-6
    finally:
        climb.land.Lander.update = land_update


def test_sense_pays_a_new_scene_once_charges_a_death_and_does_not_pay_the_way_back():
    s = climb.Sense(1, 0.1252)
    A, B = np.eye(64)[0] * 50, np.eye(64)[1] * 50
    seq = [("A", False, 4)] * 40 + [("A", True, -1)] * 5 + [("B", False, 4)] * 80 + [("B", True, -1)] * 5 + [("A", False, 4)] * 80 + [("A", True, -1)] * 5 + [("A", False, 3)] * 80
    ev = []
    for t, (sc, dk, lv) in enumerate(seq):
        ev += s.step(t, np.array([dk]), np.array([lv]), np.array([A if sc == "A" else B]), np.array([t == 0]))
    assert [(e["kind"], e["paid"]) for e in ev] == [("arrival", True), ("arrival", False), ("death", False)]


def test_a_real_climb_plays_ticks_through_its_own_init(tmp_path):
    from couch.agent import land
    from couch.agent.hands import Free
    from couch.agent.motor import Dyn, Flow, Foot
    F = [25, 2, 2, 2, 2, 2, 2, 2, 2]
    torch.manual_seed(0)
    c = climb.Climb(Dyn(F).eval(), Foot().eval(), Flow(F).eval(), Free(2, 0), 2, F, "cpu", (240, 320), 32, 0.0, land=land.Head(), weight=200.0, learn=True, seed=0,
                    parent=None, q=climb.qhead(), beta=1.0, tau=180.0, c=0.1252, cap=None, eps=0.1, shuffle=False, run=tmp_path, loss=1)
    assert isinstance(c.pointer, climb.Goals) and hasattr(c.chunks, "step") and isinstance(c.close, np.ndarray)
    for t in range(40):
        tok = torch.randint(-60, 60, (2, 15, 20, 64), dtype=torch.int8)
        hud = torch.tensor([[-1 if 10 <= t < 15 else 0, 4, 0, 0]] * 2)
        c.see(torch.zeros(2, 240, 320, 3, dtype=torch.uint8))
        c.observe(tok, None, hud, None, torch.tensor([t == 0] * 2))
        pads = c.act(None, None, None, None).sample()
        assert pads.shape == (2, len(F))
    assert len(c.D["t"]) >= 2 and (tmp_path / "climb" / "tokens.bin").stat().st_size == len(c.D["t"]) * climb.REC
    c.save(tmp_path / "learner.pt")
    sd = torch.load(tmp_path / "learner.pt", weights_only=False)
    assert sd["learner"] == "climb" and sd["t"] == 40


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


def test_the_75h_auc_ranks_the_drawn_goal_within_its_state_on_held_out_exploration(tmp_path):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    import c1auc
    (tmp_path / "climb").mkdir()
    q = climb.qhead()
    with torch.no_grad():
        q.edge[-1].bias.copy_(torch.tensor([0.0, 0.0, 0.0, 3.0]))
    torch.save({"q": q.state_dict(), "t": 1000}, tmp_path / "climb" / "ckpt_75h.pt")
    n = 40
    g = np.array([303 if j % 2 else 5 for j in range(n)])
    body = np.array([3 if j < 30 else 0 for j in range(n)])
    np.savez(tmp_path / "climb" / "replay.npz", body=body, t=np.arange(n) * 10, g=g, prop=np.full(n, 0.00625), settled=np.ones(n, bool), trunc=np.zeros(n, bool),
             A=np.zeros(n), A0=(g == 303).astype(float), died=np.zeros(n, bool))
    np.zeros((n, climb.REC), np.int8).tofile(tmp_path / "climb" / "tokens.bin")
    r = c1auc.arm(tmp_path, 75)
    assert r["decisions"] == 30 and r["positives"] == 15 and r["auc"] == 1.0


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


def test_scene_snapshots_stop_a_return_to_a_place_walked_through_from_paying_again():
    V = {k: np.eye(64)[j] * 50 for j, k in enumerate(("A", "L1", "L3", "L2", "C"))}
    seq = [("A", False)] * 40 + [("A", True)] * 5 + [("L1", False)] * 60 + [("L3", False)] * 60 + [("L2", False)] * 60 + [("L2", True)] * 5 + [("C", False)] * 80 + [("C", True)] * 5 + [("L3", False)] * 80
    for every, want in ((0, [True, True, True]), (20, [True, True, False])):
        s = climb.Sense(1, 0.1252, every=every)
        ev = []
        for t, (sc, dk) in enumerate(seq):
            ev += s.step(t, np.array([dk]), np.array([-1 if dk else 4]), np.array([V[sc]]), np.array([t == 0]))
        assert [e["kind"] for e in ev] == ["arrival"] * 3 and [e["paid"] for e in ev] == want, (every, ev)
