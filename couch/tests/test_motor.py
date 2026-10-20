import numpy as np
import torch

from couch.agent.motor import Chunks, Labels, Planner, onehot

FACT = [25] + [2] * 8


def test_chunks_hold_one_stick_cell_per_segment_and_stay_in_range():
    s = Chunks(3, FACT, 0).seq(64, 20)
    assert s.shape == (64, 20, 9)
    assert (s[..., 0] >= 0).all() and (s[..., 0] < 25).all() and set(np.unique(s[..., 1:])) <= {0, 1}
    runs = [(np.diff(r) != 0).sum() + 1 for r in s[..., 0]]
    assert np.mean(runs) < 6


def test_chunk_steps_continue_the_same_segments():
    c = Chunks(2, FACT, 1)
    a = np.stack([c.step() for _ in range(30)])
    assert ((np.diff(a[:, 0, 0]) != 0).sum()) < 10


class Linear:
    factors = FACT

    def rollout(self, tok3, prev, foot3, futs):
        cell = futs[..., 0]
        v = torch.stack([(cell % 5 - 2).float(), -(cell // 5 - 2).float()], -1) * 3
        return foot3[:, -1, None, None, :2] + v.cumsum(2)


def test_the_planner_pushes_the_stick_toward_the_goal():
    p = Planner(2, Chunks(2, FACT, 2), samples=256)
    foot3 = torch.tensor([[160.0, 200.0, 1, 1, 0]]).repeat(2, 3, 1)
    goals = torch.tensor([[260.0, 200.0], [160.0, 100.0]])
    pads = p(Linear(), [0, 1], None, None, foot3, goals)
    assert pads[0, 0] % 5 - 2 > 0
    assert pads[1, 0] // 5 - 2 > 0
    allow = np.zeros((2, 8), bool)
    allow[1, 0] = True
    pads = np.stack([p(Linear(), [0, 1], None, None, foot3, goals, allow=allow) for _ in range(20)])
    assert pads[:, 0, 1:].sum() == 0 and pads[:, 1, 2:].sum() == 0 and pads[:, 1, 1].sum() > 0


class Shift:
    def __init__(self, d):
        self.d = d

    def carry(self, px, a, b, prev):
        return px + self.d, torch.ones(px.shape[:-1])


def test_online_labels_recover_the_foot_motion_relative_to_the_scene():
    n, dev = 2, torch.device("cpu")
    L = Labels(n, FACT, dev, ring=64, k=4)
    flow = Shift(torch.tensor([-2.0, 0.0]))
    tok3 = torch.zeros(n, 3, 15, 20, 64, dtype=torch.int8)
    pads = torch.full((n, 9), 0)
    for t in range(12):
        foot = torch.tensor([[160.0, 180.0, 1, 1, 0]]).repeat(n, 1)
        L.step(flow, tok3, None, foot, pads)
    y = L.y[2]
    ok = torch.isfinite(y[..., 0])
    assert ok.any()
    k = torch.arange(1, 5)[None].expand(n, -1)[ok].float()
    assert torch.allclose(y[ok][:, 0], 2 * k, atol=1e-4)
    assert torch.allclose(y[ok][:, 1], torch.zeros_like(k), atol=1e-4)


def test_onehot_matches_the_factor_layout():
    p = torch.tensor([[24, 1, 0, 0, 0, 0, 0, 0, 1]])
    o = onehot(p, FACT)
    assert o.shape == (1, 41) and o[0, 24] == 1 and o[0, 26] == 1 and o[0, 40] == 1


def test_program_runs_pads_verbatim_then_frees_the_env_and_arms_on_arrival():
    from couch.agent.motor import Program
    p = Program(2)
    seq = np.array([[22, 1, 0, 0, 0, 0, 0, 0, 0], [22, 0, 0, 1, 0, 0, 0, 0, 0]])
    p.set(0, seq)
    p.arm(1, seq[:1])
    assert p.active().tolist() == [True, False]
    out = []
    for _ in range(3):
        pads = np.zeros((2, 9), np.int64)
        out.append(p(pads).copy())
    assert out[0][0].tolist() == seq[0].tolist() and out[1][0].tolist() == seq[1].tolist() and out[2][0].sum() == 0
    assert not p.active().any()
    p.arrived([1])
    assert p.active().tolist() == [False, True]
    p.reset(np.array([False, True]))
    assert not p.active().any()
    p.set(0, seq, 3)
    assert p.total()[0] == 6
    outs = [p(np.zeros((2, 9), np.int64))[0].copy() for _ in range(5)]
    assert outs[2].tolist() == seq[0].tolist() and outs[3].tolist() == seq[1].tolist() and p.active()[0] and p.elapsed()[0] == 5
    p(np.zeros((2, 9), np.int64))
    assert not p.active()[0]
    p.set(0, seq, 3)
    p.clear(0)
    assert not p.active()[0] and p.elapsed()[0] == 0
    p.set(0, seq, 1000)
    for _ in range(p.cap + 1):
        p(np.zeros((2, 9), np.int64))
    assert not p.active()[0]


def test_player_programs_map_names_to_pads_and_cap_their_length():
    from couch.agent.player import program
    buttons = ["A", "B", "Z"]
    pads = program([{"stick": "up", "tilt": "full", "buttons": ["A"], "ticks": 2}, {"stick": "none", "tilt": "full", "buttons": ["Z"], "ticks": 100}], buttons, FACT)
    assert pads.shape == (100, 9) and pads[0].tolist() == [22, 1, 0, 0, 0, 0, 0, 0, 0] and pads[2].tolist() == [12, 0, 0, 1, 0, 0, 0, 0, 0]
    assert program([], buttons, FACT).shape == (0, 9)


def test_notebook_keeps_notes_and_places_and_rewrites(tmp_path):
    from couch.agent.player import Notebook
    nb = Notebook(tmp_path / "nb")
    nb.note(0, 100, "the castle door is up the slope", np.zeros((240, 320, 3), np.uint8))
    nb.note(1, 150, "water drains health")
    assert len(nb.recent()) == 2 and len(nb.places) == 1 and (tmp_path / "nb" / "places" / "00001.jpg").exists()
    sheet, rows = nb.sheet()
    assert sheet is not None and len(rows) == 1
    nb.note(1, 160, "written while the rewrite was in flight")
    nb.rewrite("MAP: a castle.", [1], rows, 2)
    assert nb.text == "MAP: a castle." and len(nb.places) == 1 and nb.places[0]["kept"] and [r["note"] for r in nb.recent()] == ["written while the rewrite was in flight"]
    nb.note(0, 200, "a second place", np.zeros((240, 320, 3), np.uint8))
    assert nb.places[-1]["frame"] == "places/00002.jpg"
    sheet, rows = nb.sheet()
    nb.rewrite("MAP: a castle and a tree.", [], rows, len(nb.recent()))
    assert nb.places == [] and not (tmp_path / "nb" / "places" / "00002.jpg").exists() and nb.recent() == []
    again = Notebook(tmp_path / "nb")
    assert again.text == "MAP: a castle and a tree." and again.n == 0 and again.recent() == []


def test_answers_are_carried_from_the_asked_frame_to_now_and_dropped_when_gone():
    from couch.agent.motor import Asks, GRID
    a = Asks(2, torch.device("cpu"))
    a.seed(0)
    a.update(GRID[None].repeat(2, 1, 1) + torch.tensor([10.0, -4.0]), torch.ones(2, 300))
    q = a.map(0, 150, 100)
    assert torch.allclose(q, torch.tensor([160.0, 96.0]))
    assert a.map(1, 150, 100) is None
    a.update(a.pts + torch.tensor([300.0, 0.0]), torch.ones(2, 300))
    q = a.map(0, 150, 100)
    assert q is not None and float(q[0]) > 320
    a.void(np.array([True, False]))
    assert a.map(0, 150, 100) is None
    a.seed(1)
    a.update(a.pts, torch.zeros(2, 300))
    assert a.map(1, 150, 100) is None


def test_online_labels_never_straddle_an_episode_reset():
    n, dev = 1, torch.device("cpu")
    L = Labels(n, FACT, dev, ring=64, k=4)
    flow = Shift(torch.tensor([-2.0, 0.0]))
    tok3 = torch.zeros(n, 3, 15, 20, 64, dtype=torch.int8)
    pads = torch.zeros(n, 9, dtype=torch.long)
    for t in range(14):
        foot = torch.tensor([[160.0 + (100 if t >= 6 else 0), 180.0, 1, 1, 0]])
        L.step(flow, tok3, None, foot, pads, torch.tensor([t == 6]))
    for s0 in range(2, 6):
        for k in range(1, 5):
            y = L.y[s0, 0, k - 1]
            assert torch.isnan(y).all() == (s0 + k >= 6)


class Instant:
    def __init__(self):
        self.calls, self.weekly, self.max_weekly = 0, 10, 99

    def meter(self):
        return self.weekly

    def ask(self, text, frames, **k):
        from concurrent.futures import Future
        self.calls += 1
        f = Future()
        f.set_result({"saw": "grass", "where": "here", "action": {"kind": "go", "x": 10, "y": 20, "use": ["A", "Z"], "edge": "none", "then": [{"stick": "none", "tilt": "full", "buttons": ["A"], "ticks": 3}], "program": []},
                      "expect": "closer", "note": "the castle is up the slope", "keep_frame": True})
        return f

    def stats(self):
        return {}


def test_the_player_does_not_ask_again_in_the_call_that_answered_and_writes_its_note(tmp_path):
    import cv2
    from couch.agent.player import Notebook, Player
    s2 = Instant()
    p = Player(s2, "BRIEF", 1, ["A", "B"], FACT, Notebook(tmp_path / "nb"))
    j = cv2.imencode(".jpg", np.zeros((240, 320, 3), np.uint8))[1].tobytes()
    p.offer([j])
    out = p(0, np.array([True]))
    assert s2.calls == 1 and out[0] is None
    p.offer([j])
    out = p(1, np.array([True]))
    assert out[0] is not None and out[0][0] == "goal" and out[0][1:3] == (10, 20) and out[0][3] == ["A"] and out[0][4].shape == (3, 9) and s2.calls == 1
    assert len(p.book.recent()) == 1 and len(p.book.places) == 1 and "slope" in p.text(0, 160)
    for t in range(2, 12):
        p.offer([j])
        p(t, np.array([True]))
    assert s2.calls == 2
    p.report(0, "arrived at the target")
    p.report(0, "program finished")
    out = p.decide(0, 160, 170, None, {"saw": "", "where": "bank", "action": {"kind": "program", "cycles": 3, "program": [{"stick": "up", "tilt": "full", "buttons": ["A"], "ticks": 5}]}, "expect": "", "note": ""})
    assert out[0] == "program" and out[1].shape == (6, 9) and out[2] == 3 and out[1][-1].tolist() == [22, 0, 0, 0, 0, 0, 0, 0, 0]
    assert p.last[0][-2][4] == "arrived at the target; program finished" and "x3" in p.last[0][-1][2]
    out = p.decide(0, 170, 180, None, {"saw": "", "where": "door", "action": {"kind": "go", "x": 5, "y": 6, "then": [], "program": [{"stick": "up", "tilt": "full", "buttons": ["A"], "ticks": 4}]}, "expect": "", "note": ""})
    assert out[0] == "goal" and out[4].shape == (4, 9) and "then" in p.last[0][-1][2]


class FixedHead:
    def point(self, tok):
        k = torch.tensor([5, 302])[: len(tok)]
        return k, torch.tensor([[88.0, 24.0], [0.0, 0.0]])[: len(tok)]


def test_the_proposer_points_at_once_and_turns_edges_into_edge_answers():
    from couch.agent.motor import Proposer
    p = Proposer(FixedHead(), 2)
    p.tok3 = torch.zeros(2, 3, 15, 20, 64, dtype=torch.int8)
    out = p(0, np.array([True, True]))
    assert out[0] == ("goal", 88.0, 24.0, "walk", -1) and out[1] == ("edge", "top")
    assert p(1, np.array([True, True])) == [None, None]


def test_twohot_targets_interpolate_in_log_time_and_cap_at_never():
    from couch.agent.motor import BINS, Dyn, twohot
    d = Dyn(FACT)
    t = twohot(torch.tensor([15.0, 2560.0, 5000.0, float("inf")]), d.bins)
    assert torch.allclose(t.sum(1), torch.ones(4))
    assert abs(float(t[0, 0]) - 0.415) < 0.01 and abs(float(t[0, 1]) - 0.585) < 0.01
    assert float(t[1, len(BINS) - 1]) == 1.0 and float(t[2, -1]) == 1.0 and float(t[3, -1]) == 1.0


def test_dyn_scores_candidate_chunks_by_predicted_time_to_a_frame_goal():
    from couch.agent.motor import Chunks, Dyn, Planner
    d = Dyn(FACT).eval()
    tok3 = torch.zeros(2, 3, 15, 20, 64, dtype=torch.int8)
    foot3 = torch.tensor([[160.0, 200.0, 1, 1, 0]]).repeat(2, 3, 1)
    prev = torch.zeros(2, 2, 9, dtype=torch.long)
    prev[..., 0] = 12
    psi = d.goal(tok3, foot3)
    assert psi.shape == (2, 256)
    futs = torch.as_tensor(Chunks(2, FACT, 0).seq(8))[None].repeat(2, 1, 1, 1)
    pix, cost = d.rollout(tok3, prev, foot3, futs, psi, tok3[:, -1], foot3[:, -1])
    assert pix.shape == (2, 8, 20, 2) and cost.shape == (2, 8) and (cost > 0).all()
    t, never = d.ticks(d.reach(d.init(tok3, torch.zeros(2, 82), foot3, tok3[:, -1], foot3[:, -1]), psi))
    assert t.shape == (2,) and (t > 0).all() and (never >= 0).all() and (never <= 1).all()
    p = Planner(2, Chunks(2, FACT, 1), samples=16)
    pads = p(d, [0, 1], tok3, prev, foot3, torch.zeros(2, 2), psi, np.array([True, False]), tok3[:, -1], foot3[:, -1])
    assert pads.shape == (2, 9)


def test_match_marks_where_the_goal_frame_content_sits_on_the_current_screen():
    from couch.agent.motor import match
    g = torch.randint(-20, 20, (1, 15, 20, 64), dtype=torch.int8)
    s = torch.roll(g, shifts=(0, 4), dims=(1, 2))
    foot_g = torch.tensor([[8.0 + 16 * 10, 8.0 + 16 * 7, 1.0, 1.0, 0.0]])
    m = match(s, g, foot_g)
    assert m.shape == (1, 3, 15, 20)
    k = int(m[0, 1].flatten().argmax())
    assert abs(k // 20 - 7) <= 1 and abs(k % 20 - 14) <= 1


def test_store_writes_finished_rows_with_their_own_counters_and_reopens(tmp_path):
    from couch.agent.motor import Labels, Store
    n, dev = 2, torch.device("cpu")
    L = Labels(n, FACT, dev, ring=64, k=20)
    flow = Shift(torch.tensor([-2.0, 0.0]))
    tok3 = torch.zeros(n, 3, 15, 20, 64, dtype=torch.int8)
    st = Store(tmp_path / "store", n, FACT, stride=2)
    for t in range(60):
        L.step(flow, tok3, None, torch.tensor([[160.0, 180.0, 1, 1, 0]]).repeat(n, 1), torch.full((n, 9), t, dtype=torch.long), torch.tensor([t == 0, False]))
        st.step(L, count=np.full((n, 4), t), tick=t)
    assert st.rows == 20 and st.view("tok").shape == (20, n, 15, 20, 64)
    assert st.view("tick")[:3, 0].tolist() == [0, 2, 4] and st.view("count")[:3, 0, 0].tolist() == [0, 2, 4] and st.view("pad")[:3, 0, 0].tolist() == [0, 2, 4]
    assert st.view("flag")[0].tolist() == [1, 0] and st.view("flag")[1:].sum() == 0
    y = st.view("y")[2, 0].astype(np.float32)
    assert np.allclose(y[:, 0], [10, 20, 30, 40]) and np.allclose(y[:, 1], 0)
    st.close()
    again = Store(tmp_path / "store", n, FACT, stride=2)
    assert again.rows == 20
    again.close()


def test_study_pairs_never_straddle_a_death_or_an_episode_start(tmp_path):
    from couch.agent.motor import DEATH, Dyn, Labels, Store, Study
    n, dev = 2, torch.device("cpu")
    L = Labels(n, FACT, dev, ring=512, k=20)
    flow = Shift(torch.tensor([-2.0, 0.0]))
    st = Store(tmp_path / "store", n, FACT)
    for t in range(400):
        tok3 = torch.zeros(n, 3, 15, 20, 64, dtype=torch.int8)
        L.step(flow, tok3, None, torch.tensor([[160.0, 180.0, 1, 1, 0]]).repeat(n, 1), torch.zeros(n, 9, dtype=torch.long), torch.tensor([t == 0 or t == 300, t == 0]))
        if t == 200:
            st.mark(0, 0, DEATH)
            st.mark(1, 3, DEATH)
        st.step(L, tick=t)
    s = Study(Dyn(FACT), st, "cpu", batch=64, kmax=300, deaths=True)
    s.refresh()
    assert s.rows == 380 and s.ep[-1].tolist() == [3, 2] and s.dead[-1].tolist() == [1, 1]
    t, e, tg, k = s.sample(20000)
    fin = np.isfinite(k)
    dr = np.where(e == 0, 200, 197)
    assert len(t) > 100 and (tg[fin] - t[fin] == k[fin]).all() and (~fin).sum() > 0
    assert (~fin == ((t < dr) & (tg == dr))).all() and not ((t <= dr) & (tg > dr)).any()
    assert not ((e == 0) & (t < 300) & (tg >= 300)).any()
    s.start()
    import time
    time.sleep(6)
    s.stop = True
    s.join(10)
    assert s.steps >= 1


def test_subgoal_returns_the_goal_itself_when_near_and_a_ring_frame_otherwise():
    from couch.agent.motor import Dyn, Ring, subgoal
    d = Dyn(FACT).eval()
    ring = Ring(1, torch.device("cpu"), every=1, size=8)
    for t in range(5):
        ring.step(t, torch.full((1, 15, 20, 64), t, dtype=torch.int8), torch.tensor([[100.0 + t, 100.0, 1, 1, 0]]))
    tok3 = torch.zeros(1, 3, 15, 20, 64, dtype=torch.int8)
    foot3 = torch.tensor([[160.0, 200.0, 1, 1, 0]]).repeat(1, 3, 1)
    prev = torch.zeros(1, 2, 9, dtype=torch.long)
    prev[..., 0] = 12
    g = torch.full((15, 20, 64), 9, dtype=torch.int8)
    mt, mf = subgoal(d, tok3, foot3, prev, ring, 0, g, torch.tensor([50.0, 60.0, 1, 1, 0]), near=1e9)
    assert mt.shape == (15, 20, 64) and mf.shape == (5,) and torch.equal(mt, g)
    mt, mf = subgoal(d, tok3, foot3, prev, ring, 0, g, torch.tensor([50.0, 60.0, 1, 1, 0]), near=-1.0)
    assert mt.shape == (15, 20, 64) and int(mt[0, 0, 0]) in range(5)
    ring.void(np.array([True]))
    mt, _ = subgoal(d, tok3, foot3, prev, ring, 0, g, torch.tensor([50.0, 60.0, 1, 1, 0]), near=-1.0)
    assert torch.equal(mt, g)


def test_the_player_falls_back_to_its_reflex_pointer_while_system_2_is_capped(tmp_path):
    import cv2
    from couch.agent.player import Notebook, Player
    s2 = Instant()
    s2.weekly = 99
    p = Player(s2, "BRIEF", 1, ["A"], FACT, Notebook(tmp_path / "nb"), head=FixedHead())
    p.tok3 = torch.zeros(1, 3, 15, 20, 64, dtype=torch.int8)
    j = cv2.imencode(".jpg", np.zeros((240, 320, 3), np.uint8))[1].tobytes()
    outs = []
    for t in range(200):
        p.offer([j])
        outs.append(p(t, np.array([True]))[0])
    assert s2.calls == 0 and p.reflex >= 2 and outs[0] == ("goal", 88.0, 24.0, "walk", None, True)
    assert "reflex" in p.settled(0, 199)
    s2.weekly = 50
    p.offer([j])
    p(200, np.array([True]))
    assert s2.calls == 1


def test_the_local_thinker_takes_the_players_keywords_and_bounds_every_array(tmp_path):
    from couch.agent.player import REFLECTED, schema
    import json
    from couch.agent.s2 import Local, bound

    def arrays(s):
        if isinstance(s, dict):
            return ([s] if s.get("type") == "array" else []) + sum((arrays(v) for v in s.values()), [])
        return sum((arrays(x) for x in s), []) if isinstance(s, list) else []
    for s in (schema(["A", "B"]), REFLECTED):
        assert arrays(s) and all(a.get("maxItems", 16) <= 16 for a in arrays(s))
        assert all(a["maxItems"] == a0.get("maxItems", 16) for a, a0 in zip(arrays(bound(s)), arrays(s)))
    s2 = Local(url="http://127.0.0.1:9/v1/chat/completions", log=str(tmp_path / "raw.jsonl"), workers=1, timeout=2.0)
    assert s2.meter() is None and s2.weekly is None
    f = s2.ask("hi", [np.zeros((240, 320, 3), np.uint8)], schema=schema(["A"]), effort="medium", key="play:0:0:m", scale=2, model="m", cap=100)
    assert f.result() is None and s2.count == 1 and s2.fails == 1 and len(s2.secs) == 1
    row = json.loads((tmp_path / "raw.jsonl").read_text())
    assert row["key"] == "play:0:0:m" and row["answer"] is None and row["status"].startswith("error")
    assert s2.stats()["s2_calls"] == 1
    s2.close()


def post_program(reps=3):
    from couch.agent.player import program
    steps = [{"buttons": [], "ticks": 3}, {"buttons": ["A"], "ticks": 3}, {"buttons": [], "ticks": 1}, {"buttons": ["Z"], "ticks": 3}, {"buttons": [], "ticks": 12}]
    one = program(steps, ["A", "B", "Z", "C_LEFT", "C_RIGHT", "C_UP", "C_DOWN", "START"], FACT)
    return np.concatenate([np.concatenate([one, one[-1:]], 0)] * reps, 0)


def test_the_gap_lands_after_the_first_run_of_every_cycle_with_one_draw_per_firing():
    from couch.agent.motor import Program
    pads = post_program()
    p, seen = Program(1, seed=3), set()
    for _ in range(200):
        p.set(0, pads, 1, gap=12)
        (i, d), = p.gaps
        p.gaps = []
        seen.add(d)
        q = p.queue[0]
        assert i == 0 and len(q) == len(pads) + 3 * d
        for c in range(3):
            cyc = q[c * (23 + d):(c + 1) * (23 + d)]
            assert cyc[3:6, 1].all() and not cyc[6:7 + d, 1:].any() and (cyc[6:7 + d, 0] == 12).all() and cyc[7 + d:10 + d, 3].all()
            assert (np.delete(cyc, np.s_[6:6 + d], 0) == pads[:23]).all()
    assert seen == set(range(13))


def test_the_gap_splits_adjacent_runs_and_leaves_single_runs_restarts_and_gap_zero_alone():
    from couch.agent.motor import Program
    p = Program(1, seed=1)
    adj = np.array([[7, 1, 0, 0, 0, 0, 0, 0, 0]] * 2 + [[9, 0, 0, 1, 0, 0, 0, 0, 0]] * 2)
    while True:
        p.set(0, adj, 1, gap=4)
        d = p.gaps.pop()[1]
        if d:
            break
    q = p.queue[0]
    assert (q[2:2 + d] == [9] + [0] * 8).all() and (q[:2] == adj[:2]).all() and (q[2 + d:] == adj[2:]).all()
    single = np.array([[12, 1, 0, 0, 0, 0, 0, 0, 0]] * 3 + [[12, 0, 0, 0, 0, 0, 0, 0, 0]] * 4)
    for pads, k in ((single, 12), (np.concatenate([single] * 3), 12), (post_program(), 0)):
        p.set(0, pads, 1, gap=k)
        assert (p.queue[0] == pads).all() and p.gaps == []


class Fixed:
    factors = FACT

    def __init__(self, futs):
        self.futs = futs

    def gseq(self, b, k, dev, h=20):
        return self.futs[None].repeat(b, 1, 1, 1).clone()


def test_with_hold_a_stop_row_that_reaches_the_goal_beats_a_pass_through_row():
    futs = torch.zeros(3, 20, 9, dtype=torch.long)
    futs[:, :, 0] = 12
    futs[0, :, 0] = futs[1, :, 0] = 14
    foot3 = torch.tensor([[100.0, 120.0, 1, 1, 0]]).repeat(1, 3, 1)
    goal = torch.tensor([[130.0, 120.0]])
    p = Planner(1, Fixed(futs), samples=3, stops=(5,))
    p(Linear(), [0], None, None, foot3, goal, hold=np.array([True]))
    assert (p.best[0][:5, 0] == 14).all() and (p.best[0][5:, 0] == 12).all()


def test_an_all_false_hold_mask_plans_exactly_like_no_hold():
    foot3 = torch.tensor([[160.0, 200.0, 1, 1, 0]]).repeat(2, 3, 1)
    goals = torch.tensor([[260.0, 200.0], [160.0, 100.0]])
    a = Planner(2, Chunks(2, FACT, 2), samples=256)
    b = Planner(2, Chunks(2, FACT, 2), samples=256)
    for _ in range(5):
        x = a(Linear(), [0, 1], None, None, foot3, goals)
        y = b(Linear(), [0, 1], None, None, foot3, goals, hold=np.zeros(2, bool))
        assert (x == y).all() and all((a.best[i] == b.best[i]).all() for i in range(2))
