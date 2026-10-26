import json
import numpy as np
import torch

from couch.agent import hands

F = [25, 2, 2, 2, 2, 2, 2, 2, 2]


class Foot:
    def __init__(self, n):
        self.uv = torch.zeros(n, 2)

    def __call__(self, tok3, img=None):
        n = len(tok3)
        return torch.cat([self.uv, torch.ones(n, 1), torch.ones(n, 1), torch.zeros(n, 1)], 1)


class Flow:
    def carry(self, px, a, b, prev):
        return px, torch.ones(px.shape[:2])


class Pointer:
    def __init__(self, n):
        self.script, self.asked, self.tok3 = {}, [], None

    def __call__(self, t, idle, free=None):
        self.asked.append((t, idle.copy()))
        return [self.script.pop((t, i), None) for i in range(len(idle))]

    def drop(self, i):
        pass


class Plan:
    def __init__(self, n):
        self.best, self.calls = [None] * n, []

    def __call__(self, dyn, idx, tok3, prev, foot3, goals):
        self.calls.append((list(idx), prev.clone(), goals.clone()))
        out = np.zeros((len(idx), len(F)), np.int64)
        out[:, 0], out[:, 1] = 7, 1
        return out


def make(n=2):
    h = hands.Hands(None, Foot(n), Flow(), None, n, F, "cpu", samples=4)
    h.pointer, h.plan = Pointer(n), Plan(n)
    return h


def tick(h, first=None, tok=None):
    n = h.n
    tok = torch.randint(-50, 50, (n, 15, 20, 64), dtype=torch.int8) if tok is None else tok
    h.observe(tok, None, None, None, np.zeros(n, bool) if first is None else first)
    return h.act(None, None, None, None).sample().numpy()


def test_pads_are_sent_one_tick_after_they_are_decided():
    h = make()
    first = tick(h)
    assert (first == h.rest).all()
    decided = h.next.copy()
    assert (tick(h) == decided).all()


def test_no_goal_plays_random_chunks_and_a_pointer_goal_is_planned():
    h = make()
    tick(h)
    assert h.plan.calls == [] and (h.src == 3).all()
    h.pointer.script[(1, 0)] = ("goal", 100.0, 120.0, None, -1)
    tick(h)
    idx, prev, goals = h.plan.calls[-1]
    assert idx == [0] and h.src.tolist() == [1, 3]
    assert goals[0].tolist() == [100.0, 120.0]
    assert prev.shape == (1, 2, len(F))
    assert (h.next[0, :2] == [7, 1]).all()


def test_goal_ends_after_200_ticks_and_edge_after_15():
    h = make()
    h.foot.uv[:] = torch.tensor([300.0, 200.0])
    tick(h)
    h.pointer.script[(1, 0)] = ("goal", 10.0, 10.0, None, -1)
    h.pointer.script[(1, 1)] = ("edge", "left")
    lives = []
    for _ in range(205):
        tick(h)
        lives.append(h.has.copy())
    lives = np.array(lives)
    assert lives[:, 0].sum() == 199 and lives[:, 1].sum() == 14
    assert h.goal[1].tolist() == [0.0, 120.0]


def test_arrival_ends_the_goal_after_three_close_ticks():
    h = make()
    tick(h)
    h.pointer.script[(1, 0)] = ("goal", 50.0, 60.0, None, -1)
    h.foot.uv[0] = torch.tensor([50.0, 60.0])
    alive = []
    for _ in range(5):
        tick(h)
        alive.append(bool(h.has[0]))
    assert alive == [True, True, False, False, False]


def test_offscreen_point_becomes_the_nearest_edge():
    h = make()
    tick(h)
    h.pointer.script[(1, 0)] = ("goal", 400.0, 120.0, None, -1)
    tick(h)
    assert h.edge[0] == hands.SIDES.index("right") and h.left[0] == 14


def test_camera_cut_drops_a_point_goal_but_not_an_edge():
    h = make()
    same = torch.ones(2, 15, 20, 64, dtype=torch.int8)
    tick(h, tok=same)
    h.pointer.script[(1, 0)] = ("goal", 50.0, 60.0, None, -1)
    h.pointer.script[(1, 1)] = ("edge", "top")
    tick(h, tok=same)
    other = same.clone()
    other[:, :, :, :32] = -1
    tick(h, tok=other)
    tick(h, tok=other)
    assert h.has.tolist() == [False, True]


def test_reset_clears_the_goal_and_restarts_from_the_start_pad():
    h = make()
    tick(h)
    h.pointer.script[(1, 0)] = ("goal", 100.0, 120.0, None, -1)
    tick(h)
    out = tick(h, first=np.array([True, False]))
    assert (out[0] == h.rest).all() and not h.has[0]


def test_the_live_loop_can_start_and_stop_the_agent():
    h = make()
    assert callable(h.start) and callable(h.stop)
    h.start()
    h.stop()


def test_free_goals_follow_the_pointer_schedule_and_cover_the_304_options():
    f = hands.Free(2, seed=1)
    idle = np.array([True, False])
    asked = [[i for i, o in enumerate(f(t, idle)) if o is not None] for t in range(241)]
    assert [t for t, a in enumerate(asked) if 0 in a] == [0, 30, 60, 90, 120, 150, 180, 210, 240]
    assert [t for t, a in enumerate(asked) if 1 in a] == [0, 120, 240]
    g = hands.Free(1, seed=2)
    outs = [g(t * 120, np.array([False]))[0] for t in range(30400)]
    edges = sum(o[0] == "edge" for o in outs)
    cells = np.bincount([int(o[2] // 16) * 20 + int(o[1] // 16) for o in outs if o[0] == "goal"], minlength=300)
    assert abs(edges / len(outs) - 4 / 304) < 0.004 and cells.min() > 60 and cells.max() < 140
    assert all(0 <= o[1] < 320 and 0 <= o[2] < 240 for o in outs if o[0] == "goal")


def test_the_goal_source_must_be_named():
    import pytest
    assert isinstance(hands.goal_source("free", 2, "cpu"), hands.Free)
    for bad in (None, "", "head", "/nonexistent/head.pt"):
        with pytest.raises(ValueError):
            hands.goal_source(bad, 2, "cpu")


class FakeS2:
    def __init__(self, weekly=5):
        from concurrent.futures import Future
        self.Future, self.weekly, self.max_weekly, self.calls = Future, weekly, 99, []

    def ask(self, text, frames, schema=None, effort=None, key=None, scale=2):
        f = self.Future()
        self.calls.append((text, frames, key, f))
        return f

    def stats(self):
        return {"s2_weekly": self.weekly}

    def close(self):
        pass


def sol(tmp_path, n=2):
    s2 = FakeS2()
    s = hands.Sol(n, tmp_path, "GAME: test\nOBJECTIVE OF THE WHOLE GAME: collect stars.", "cpu", hw=(8, 8), s2=s2)
    s.tok3 = torch.zeros(n, 3, 15, 20, 64, dtype=torch.int8)
    return s, s2


def feed(s, t):
    s.see(torch.full((s.n, 8, 8, 3), t % 251, dtype=torch.uint8))


def test_sol_asks_with_the_frames_15_10_5_and_0_s_back_and_no_objective_line(tmp_path):
    s, s2 = sol(tmp_path)
    idle = np.array([True, True])
    for t in range(151):
        feed(s, t)
        s(t, idle)
        assert len(s2.calls) == (0 if t < 150 else 2)
    text, frames, key, _ = s2.calls[0]
    assert [int(f[0, 0, 0]) for f in frames] == [0, 50, 100, 150] and key == "point:0:150"
    assert "CURRENT OBJECTIVE" not in text and "toward the brief's objective" in text and text.startswith("GAME: test")
    assert s.w0 == 5 and s2.max_weekly == 7


def test_sol_answers_become_goals_and_edges_and_a_reset_voids_the_answer_in_flight(tmp_path):
    s, s2 = sol(tmp_path)
    idle = np.array([False, False])
    for t in range(151):
        feed(s, t)
        s(t, idle)
    s2.calls[0][3].set_result({"where": "w", "target": "a door", "x": 3, "y": 99, "reach": "walk", "edge": "none"})
    s2.calls[1][3].set_result({"where": "w", "target": "far", "x": 7, "y": 4, "reach": "offscreen", "edge": "none"})
    feed(s, 151)
    out = s(151, idle)
    assert out[0] == ("goal", 3.0, 7.0, "walk", -1) and out[1] == ("edge", "right")
    for t in range(152, 271):
        feed(s, t)
        s(t, idle)
    assert len(s2.calls) == 4
    s.drop(1)
    s2.calls[3][3].set_result({"where": "w", "target": "t", "x": 1, "y": 1, "reach": "walk", "edge": "none"})
    feed(s, 271)
    assert s(271, idle)[1] is None
    rows = [json.loads(x) for x in open(tmp_path / "sol" / "answers.jsonl")]
    assert [r["live"] for r in rows] == [True, True, False] and rows[0]["asked"] == 150 and rows[0]["t"] == 151


def test_sol_stops_asking_at_two_weekly_points(tmp_path):
    s, s2 = sol(tmp_path)
    idle = np.array([True, True])
    for t in range(151):
        feed(s, t)
        s(t, idle)
    for c in s2.calls:
        c[3].set_result(None)
    s2.weekly = 7
    for t in range(151, 400):
        feed(s, t)
        s(t, idle)
    assert len(s2.calls) == 2 and s.stopped
    assert json.loads(open(tmp_path / "sol" / "answers.jsonl").read().splitlines()[-1])["stop"] == "weekly"
