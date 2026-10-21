import collections
import sys
import types

import numpy as np
import pytest
import torch

from couch.agent import motor, play
from couch.agent.player import Notebook, Player, program

BUTTONS = ["A", "B", "Z", "C_LEFT", "C_RIGHT", "C_UP", "C_DOWN", "START"]
FACT = [25] + [2] * 8
POUND = program([{"stick": "none", "tilt": "full", "buttons": ["A"], "ticks": 3}, {"stick": "none", "tilt": "full", "buttons": ["Z"], "ticks": 3}], BUTTONS, FACT)
DIVE = program([{"stick": "up", "tilt": "full", "buttons": ["A"], "ticks": 3}, {"stick": "up", "tilt": "full", "buttons": ["B"], "ticks": 2}], BUTTONS, FACT)
EMPTY = np.zeros((0, 9), np.int64)


class Env:
    def __init__(self, run, n, stop, dark=()):
        self.run, self.n, self.stop, self.dark = run, n, stop, dark
        self.frame_hw, self.factors, self.buttons, self.sent = (240, 320), FACT, BUTTONS, []

    def send(self, pads):
        self.sent.append(np.array(pads).copy())
        if len(self.sent) >= self.stop:
            (self.run / "STOP").touch()

    def recv(self):
        t = len(self.sent) - 1
        return np.full((self.n, 240, 320, 3), 5 if any(a <= t < b for a, b in self.dark) else 128, np.uint8)

    def step(self, pads):
        self.send(pads)
        return self.recv()

    def dones(self):
        return np.zeros(self.n, bool)


class Eyes:
    def __init__(self, *a, **k):
        pass

    def __call__(self, frames):
        return None, None


class Tokens:
    ready = True

    def offer(self, patches):
        pass

    def encode(self, patches):
        return torch.zeros(2, 15, 20, 64, dtype=torch.int8)


class Foot:
    def __call__(self, tok3, img):
        return torch.tensor([[160.0, 120.0, 1.0, 1.0, 0.0]]).repeat(len(tok3), 1)


class Flow:
    def carry(self, px, a, b, prev):
        return px, torch.ones(px.shape[:-1])


class Dyn:
    factors = FACT
    h0 = torch.nn.Linear(1, 8)


class Thinker:
    instant = False

    def __init__(self, n, script, standing):
        self.n, self.script, self.st, self.t = n, script, standing, 0
        self.fut, self.asked, self.lat = [None] * n, np.full(n, -10 ** 9), 60
        self.last = [collections.deque([[0, "", "", "the post sinks", ""]]) for _ in range(n)]
        self.reports, self.attempts, self.ready = [[] for _ in range(n)], [], []

    def offer(self, jp):
        pass

    def drop(self, i):
        pass

    def __call__(self, t, ready):
        self.t = t
        self.ready.append(ready.copy())
        out = [None] * self.n
        for i, a in self.script.get(t, []):
            if a == "ask":
                self.asked[i] = t
            else:
                out[i] = a
        return out

    def report(self, i, what):
        self.reports[i].append((self.t, what))

    def attempt(self, phrase, kind, secs=0.0, env=0):
        self.attempts.append((env, phrase, kind))

    def same(self, a, b):
        return Player.same(self, a, b)

    def standing(self, i):
        return self.st


class Course(Thinker):
    def in_course(self, i):
        return self.t > 20


class Ground:
    def __init__(self, n, script):
        self.fut, self.asked, self.script, self.asks, self.t = [None] * n, np.full(n, -10 ** 9), script, [], -1

    def take(self, i):
        if i == 0:
            self.t += 1
        return self.script.pop((self.t, i), None)

    def ask(self, i, t, frame, intent=None, move=None, on=False):
        self.asks.append((t, i, intent, move, on))
        self.asked[i] = t

    def check(self, *a):
        pass

    def verdicts(self):
        return []

    def stats(self):
        return {}


class Trig:
    def __init__(self, n, after=4):
        self.after, self.on, self.age, self.last = after, [None] * n, np.zeros(n, int), []
        self.arms, self.disarms, self.outcomes, self.fired, self.windows = [], [], [], [], []

    def arm(self, i, tick, key, pads, text, expect):
        self.arms.append((i, tick, key))
        self.on[i], self.age[i] = pads, 0

    def disarm(self, i, why):
        self.disarms.append((i, why))
        self.on[i] = None

    def armed(self, i):
        return self.on[i] is not None

    def step(self, tick, window, feats):
        self.windows.append((tick, window.copy()))
        self.age = np.where(window, self.age + 1, 0)
        fire = window & (self.age > self.after) & np.array([p is not None for p in self.on])
        self.last = [(int(i), f"f{tick}_{i}", self.on[i]) for i in np.flatnonzero(fire)]
        for i in np.flatnonzero(fire):
            self.on[i] = None
            self.fired.append((tick, int(i)))
        return fire

    def last_fired(self):
        return self.last

    def outcome(self, fid, yes, source):
        self.outcomes.append((fid, yes, source))

    def save(self):
        pass

    def stats(self):
        return {}


class Ver:
    def __init__(self, verdict="achieved", delay=5):
        self.verdict, self.delay, self.claims, self.pending, self.t = verdict, delay, [], [], 0

    def feed(self, tick, jpgs):
        self.t = tick

    def claim(self, i, tick, kind, intent, expect, fid=None):
        cid = len(self.claims)
        self.claims.append((cid, i, tick, kind, intent, expect))
        self.pending.append((self.t + self.delay, cid, i, kind))
        return cid

    def results(self):
        out = [(cid, i, kind, self.verdict, "the post sank") for t, cid, i, kind in self.pending if t <= self.t]
        self.pending = [p for p in self.pending if p[0] > self.t]
        return out

    def cost(self):
        return {"claims": len(self.claims)}


def go(x, intents, then=EMPTY, use=()):
    return ("goal", x, 120, list(use), then, False, intents)


HOLDS = []


def setup(monkeypatch, tmp_path):
    calls = []
    HOLDS.clear()

    class Spy:
        def __init__(self, n, chunks, samples=256, support=0.0, eps=0.0, seed=0, keep=0.0):
            self.best, self.forced = [None] * n, []

        def __call__(self, dyn, idx, tok3, prev, foot3, goals, psi=None, frame=None, tokg=None, footg=None, allow=None, haz=None, hold=None, risk=None):
            calls.append((list(idx), np.array(allow).copy()))
            HOLDS.append((list(idx), np.array(hold).copy(), goals.clone()))
            out = np.zeros((len(idx), 9), np.int64)
            out[:, 0] = 13
            return out
    monkeypatch.setattr(motor, "Planner", Spy)
    monkeypatch.setattr(play, "Eyes", Eyes)
    mod = types.ModuleType("couch.agent.trigger")
    mod.features = lambda foot3, fhist, target, tage, tok3: torch.zeros(len(tok3), 4)
    monkeypatch.setitem(sys.modules, "couch.agent.trigger", mod)
    return calls


def run(tmp_path, thinker, ground, trig=None, ver=None, stop=120, dark=(), ask_floor=0.0, **kw):
    env = Env(tmp_path, 2, stop, dark)
    out = play.drive(env, tmp_path, 5, Tokens(), Foot(), Flow(), Dyn(), thinker, ground=ground, fast=2, device="cpu", film=0, trigger=trig, verifier=ver, ask_floor=ask_floor, **kw)
    return env, out


def pound_script():
    return {0: [(0, "ask")], 3: [(0, go(190, ["the open grass", "the post top"]))], 5: [(0, "ask")], 30: [(0, go(190, ["the post top"]))], 32: [(0, "ask")], 36: [(0, go(195, ["the post top", "the far gate"]))]}


def ready_at(t):
    return {(t, 0): {"t": t - 1, "intent": "the post top", "hazards": [], "visible": True, "side": "none", "done": False, "jump": False, "ready": True, "target": (160.0, 120.0)}}


def test_a_standing_program_is_armed_from_the_queue_held_across_answers_and_fired_only_in_its_window(monkeypatch, tmp_path):
    calls = setup(monkeypatch, tmp_path)
    th, trig, ver = Thinker(2, pound_script(), [("the post top", "the post top", POUND, 1, "the post sinks", None)]), Trig(2), Ver()
    env, out = run(tmp_path, th, Ground(2, ready_at(40)), trig, ver)
    assert trig.arms == [(0, 3, "the post top")] and trig.disarms == []
    opened = [t for t, w in trig.windows if w[0]]
    assert trig.fired == [(44, 0)] and opened and min(opened) == 40
    assert all(not w[1] for _, w in trig.windows)
    A = 1 + BUTTONS.index("A")
    before = [al[idx.index(0)] for (idx, al), t in zip(calls, range(10 ** 9)) if 0 in idx][:5]
    assert not any(a[A - 1] for a in before)
    inside = [al[idx.index(0), A - 1] for idx, al in calls if 0 in idx]
    assert any(inside) and not all(inside)
    assert all(env.sent[t][0].tolist() == [12] + [0] * 8 for t in range(42, 46))
    assert env.sent[46][0, A] == 1 and env.sent[46][0, 0] == 12 and env.sent[41][0, 0] == 13
    assert ver.claims[0][1:5] == (0, 44, "pound", "the post top")
    assert trig.outcomes == [("f44_0", True, "luna")]
    assert (0, "the post top", "verified") in th.attempts
    assert any("fired your standing program" in w and "timing test" in w for _, w in th.reports[0])
    assert any("was verified: the post sank" in w for _, w in th.reports[0])
    assert out["armed"] == 1 and out["fired"] == 1 and out["claims"] == 1 and out["verified"] == 1


def test_the_grounder_is_asked_the_on_top_question_for_a_vertical_program(monkeypatch, tmp_path):
    setup(monkeypatch, tmp_path)
    g = Ground(2, ready_at(40))
    th = Thinker(2, pound_script(), [("the post top", "the post top", POUND, 1, "the post sinks", None)])
    run(tmp_path, th, g, Trig(2), Ver(), stop=60)
    armed = [(m, on) for t, i, intent, m, on in g.asks if i == 0 and intent == "the post top" and m]
    assert armed and all(on for _, on in armed) and "pressing A" in armed[0][0]
    assert not [m for t, i, intent, m, on in g.asks if i == 0 and intent == "the open grass" and m]


def test_an_unverified_firing_is_armed_again_after_its_program(monkeypatch, tmp_path):
    setup(monkeypatch, tmp_path)
    th, trig, ver = Thinker(2, pound_script(), [("the post top", "the post top", POUND, 1, "the post sinks", None)]), Trig(2), Ver("failed")
    run(tmp_path, th, Ground(2, ready_at(40)), trig, ver, stop=60)
    assert [a[2] for a in trig.arms] == ["the post top", "the post top"] and 50 <= trig.arms[1][1] <= 52
    assert trig.outcomes == [("f44_0", False, "luna")] and (0, "the post top", "not_verified") in th.attempts
    assert any("was not verified (failed)" in w for _, w in th.reports[0])


def test_a_directional_program_fires_near_the_point_without_the_grounder_and_holds_on_arrival(monkeypatch, tmp_path):
    setup(monkeypatch, tmp_path)
    script = {0: [(0, "ask")], 3: [(0, go(166, ["the gate"]))]}
    th, trig = Thinker(2, script, [("the gate", "the gate", DIVE, 1, "Mario dives through", None)]), Trig(2, after=6)
    env, out = run(tmp_path, th, Ground(2, {}), trig, None, stop=30)
    assert trig.fired[:2] == [(9, 0), (20, 0)]
    assert all(env.sent[t][0].tolist() == [12] + [0] * 8 for t in range(5, 11))
    assert env.sent[11][0, 1] == 1 and env.sent[11][0, 0] != 12
    assert [a[:3] for a in trig.arms[:2]] == [(0, 3, "the gate"), (0, 14, "the gate")]


def test_a_then_program_is_armed_for_its_first_intent_and_dropped_when_the_thinker_moves_on(monkeypatch, tmp_path):
    setup(monkeypatch, tmp_path)
    script = {0: [(0, "ask")], 3: [(0, go(260, ["the red door"], then=POUND))], 5: [(0, "ask")], 10: [(0, go(260, ["the lake"]))]}
    th, trig = Thinker(2, script, []), Trig(2)
    run(tmp_path, th, Ground(2, {}), trig, None, stop=20)
    assert trig.arms == [(0, 3, "the red door")] and trig.disarms == [(0, "answered")] and trig.fired == []


def test_a_fade_disarms_and_a_fade_in_a_course_claims_a_star(monkeypatch, tmp_path):
    setup(monkeypatch, tmp_path)
    script = {0: [(0, "ask")], 3: [(0, go(190, ["the open grass", "the post top"]))]}
    th, trig, ver = Course(2, script, [("the post top", "the post top", POUND, 1, "the post sinks", None)]), Trig(2), Ver()
    run(tmp_path, th, Ground(2, {}), trig, ver, stop=70, dark=((10, 18), (40, 48)))
    assert trig.disarms == [(0, "fade")]
    stars = [c for c in ver.claims if c[3] == "star"]
    assert [(c[1], c[2]) for c in stars] == [(0, 39), (1, 39)]
    assert any("a star was collected" in w for _, w in th.reports[0])


class Chain(Thinker):
    def waypoint(self, i):
        return {"id": "w3", "k": 3, "phrase": "the post top", "pads": POUND, "cycles": 1, "expect": "the post sinks"} if i == 0 else None


def test_a_chain_waypoint_program_is_armed_by_its_id(monkeypatch, tmp_path):
    setup(monkeypatch, tmp_path)
    th, trig = Chain(2, pound_script(), []), Trig(2)
    run(tmp_path, th, Ground(2, ready_at(40)), trig, None, stop=50)
    assert trig.arms[0] == (0, 3, "w3") and trig.fired == [(44, 0)]


def test_the_ask_floor_holds_back_asks_while_the_queue_has_work(monkeypatch, tmp_path):
    setup(monkeypatch, tmp_path)
    found = {(8, 0): {"t": 7, "intent": "the post top", "hazards": [], "visible": True, "side": "none", "done": False, "jump": False, "ready": False, "target": (250.0, 120.0)}}
    ready = []
    for floor in (0.0, 3.0):
        th = Thinker(2, {0: [(0, "ask")], 3: [(0, go(300, ["the post top"]))], 5: [(0, "ask")]}, [])
        env, out = run(tmp_path / str(floor), th, Ground(2, dict(found)), None, None, stop=40, ask_floor=floor)
        ready.append([r[0] for r in th.ready])
    assert any(ready[0][9:35]) and not any(ready[1][6:35]) and any(ready[1][36:])
    assert out["floored"] == 1


def test_the_notebook_keeps_standing_programs_and_the_player_parses_and_shows_them(tmp_path):
    nb = Notebook(tmp_path / "nb")
    assert nb.standing is None
    nb.rewrite("MAP", [], [], 0, standing=[{"place": "the post top", "program": [{"stick": "none", "tilt": "full", "buttons": ["A"], "ticks": 3}, {"stick": "none", "tilt": "full", "buttons": ["Z"], "ticks": 3}], "cycles": 3, "expect": "the post sinks"},
                                           {"place": "a walk", "program": [{"stick": "up", "tilt": "full", "buttons": [], "ticks": 9}], "cycles": 1, "expect": ""},
                                           {"place": "the small box", "start": "at or in front of it", "program": [{"stick": "none", "tilt": "full", "buttons": ["B"], "ticks": 1}], "cycles": 1, "expect": "it breaks"}])
    again = Notebook(tmp_path / "nb")
    assert again.standing[0]["place"] == "the post top"

    class S2:
        weekly = 0

        def stats(self):
            return {}
    p = Player(S2(), "BRIEF", 1, BUTTONS, FACT, again)
    st = p.standing(0)
    assert len(st) == 2 and st[0][:2] == ("the post top", "the post top") and st[0][3] == 3 and st[0][2].shape == (6, 9) and st[0][5] is None and st[1][5] is False
    assert p.standing(0) is st
    assert "STANDING PROGRAMS" not in p.text(0, 100)
    p.trigger = True
    text = p.text(0, 100)
    assert "'the post top': none+A x3; none+Z x3 x3; expect: the post sinks" in text and "'the small box' (from at or in front of it): none+B x1; expect: it breaks" in text


def test_the_thinkers_declared_start_overrides_the_button_rule(monkeypatch, tmp_path):
    setup(monkeypatch, tmp_path)
    punch = program([{"stick": "none", "tilt": "full", "buttons": ["B"], "ticks": 1}], BUTTONS, FACT)
    script = {0: [(0, "ask")], 3: [(0, go(170, ["the small box"]))]}
    for on, fired in ((None, []), (False, [(9, 0)])):
        g, trig = Ground(2, {}), Trig(2, after=6)
        run(tmp_path / str(on), Thinker(2, dict(script), [("the small box", "the small box", punch, 1, "it breaks", on)]), g, trig, None, stop=14)
        assert trig.fired == fired
        assert {a[4] for a in g.asks if a[3]} == {on is None}


def test_the_reflection_asks_for_standing_programs_and_stores_them(tmp_path):
    from concurrent.futures import Future
    from couch.agent.player import REFLECTED

    class S2:
        weekly, calls = 0, []

        def ask(self, text, images, schema=None, **k):
            self.calls.append((text, schema))
            f = Future()
            f.set_result({"notebook": "MAP: a post.", "keep": [], "assign": ["post"], "standing": [{"place": "the post top", "program": [{"stick": "none", "tilt": "full", "buttons": ["Z"], "ticks": 4}], "cycles": 1, "expect": "it sinks"}, {"place": "bad", "program": [{"stick": "up"}], "cycles": 1, "expect": ""}]})
            return f

        def stats(self):
            return {}
    nb = Notebook(tmp_path / "nb")
    p = Player(S2(), "BRIEF", 1, BUTTONS, FACT, nb, reflector=("m", 99))
    p.t0 -= 120
    p.reflect()
    text, schema = S2.calls[-1]
    assert schema is REFLECTED and "Also give standing" not in text
    p.reflect()
    assert nb.standing is None and nb.assign == ["post"]
    p.reflect()
    assert len(S2.calls) == 1
    p = Player(S2(), "BRIEF", 1, BUTTONS, FACT, nb, reflector=("m", 99))
    p.trigger, p.t0 = True, p.t0 - 120
    p.reflect()
    text, schema = S2.calls[-1]
    assert len(S2.calls) == 2 and "standing" in schema["properties"] and "Also give standing" in text and "CURRENT STANDING PROGRAMS:\n- none yet" in text
    p.reflect()
    assert nb.standing == [{"place": "the post top", "program": [{"stick": "none", "tilt": "full", "buttons": ["Z"], "ticks": 4}], "cycles": 1, "expect": "it sinks"}]
    assert (tmp_path / "nb" / "standing.json").exists()


POST = program([{"buttons": [], "ticks": 3}, {"buttons": ["A"], "ticks": 3}, {"buttons": [], "ticks": 1}, {"buttons": ["Z"], "ticks": 3}, {"buttons": [], "ticks": 12}], BUTTONS, FACT)
POST = np.concatenate([np.concatenate([POST, POST[-1:]], 0)] * 3, 0)
RESTART = program([{"buttons": ["START"], "ticks": 2}, {"buttons": [], "ticks": 5}, {"buttons": ["A"], "ticks": 2}, {"buttons": [], "ticks": 3}], BUTTONS, FACT)


class Post(Thinker):
    wps = [{"id": "post_center", "pads": POST}, {"id": "bridge_deck", "pads": None}]

    def waypoint(self, i):
        return {"id": "post_center", "k": 2, "phrase": "the post top", "pads": POST, "cycles": 3, "expect": ""} if i == 0 else {"id": "bridge_deck", "k": 0, "phrase": "the bridge", "pads": None, "cycles": 1, "expect": ""}


def events(path):
    import json
    f = path / "experiments.jsonl"
    return [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []


def test_a_body_near_a_program_waypoint_brakes_on_the_hold_objective_toward_its_goal(monkeypatch, tmp_path):
    script = {0: [(0, "ask"), (1, "ask")], 3: [(0, go(190, ["the post top"])), (1, go(190, ["the bridge"]))]}
    seen = []
    for name, kw in (("plain", {}), ("off", {"brake": 0.0}), ("on", {"brake": 60.0}), ("arm", {"brake": 60.0, "brake_arm": np.array([False, True])})):
        setup(monkeypatch, tmp_path)
        env, out = run(tmp_path / name, Post(2, script, []), Ground(2, {}), stop=30, **kw)
        seen.append((name, [(i, h.copy(), g.clone()) for i, h, g in HOLDS], np.array(env.sent), out, events(tmp_path / name)))
    (_, h0, s0, _, _), (_, h1, s1, o1, e1), (_, h2, s2, o2, e2), (_, h3, s3, o3, e3) = seen
    assert len(h0) == len(h1) and all(a[0] == b[0] and (a[1] == b[1]).all() and (a[2] == b[2]).all() for a, b in zip(h0, h1)) and (s0 == s1).all()
    assert not any(h.any() for _, h, _ in h1) and "brakes" not in o1 and not e1
    braked = [(idx, h, g) for idx, h, g in h2 if 0 in idx and h[idx.index(0)]]
    assert braked and all(not h[idx.index(1)] for idx, h, _ in h2 if 1 in idx)
    assert all(g[idx.index(0)].tolist() == [190.0, 120.0] for idx, _, g in braked)
    assert o2["brakes"] == len(braked) and [(e["kind"], e["env"]) for e in e2] == [("brake", 0)]
    assert not any(h.any() for _, h, _ in h3) and not e3


class Near(Post):
    near, yes = 10, np.array([True, True])

    def nearby(self):
        return self.yes


def test_the_near_check_keys_the_brake_and_a_body_without_a_goal_stops_where_it_stands(monkeypatch, tmp_path):
    script = {0: [(0, "ask"), (1, "ask")], 3: [(0, go(300, ["the post top"])), (1, go(190, ["the bridge"]))]}
    seen = []
    for name, yes in (("yes", [True, True]), ("no", [False, False])):
        setup(monkeypatch, tmp_path)
        th = Near(2, script, [])
        th.yes = np.array(yes)
        env, out = run(tmp_path / name, th, Ground(2, {}), stop=30, brake=60.0)
        seen.append(([(i, h.copy(), g.clone()) for i, h, g in HOLDS], out, events(tmp_path / name)))
    (h1, o1, e1), (h2, o2, e2) = seen
    braked = [(idx, g[idx.index(0)].tolist()) for idx, h, g in h1 if 0 in idx and h[idx.index(0)]]
    assert [160.0, 120.0] in [g for _, g in braked] and [300.0, 120.0] in [g for _, g in braked]
    assert all(not h[idx.index(1)] for idx, h, _ in h1 if 1 in idx)
    assert o1["brakes"] == len(braked) and [(e["kind"], e["env"]) for e in e1] == [("brake", 0)]
    assert not any(h.any() for _, h, _ in h2) and "brakes" in o2 and o2["brakes"] == 0 and not e2


def test_the_gap_applies_to_a_chain_waypoints_program_only_and_is_logged(monkeypatch, tmp_path):
    setup(monkeypatch, tmp_path)
    script = {0: [(0, "ask"), (1, "ask")], 3: [(0, ("program", POST, 1, [])), (1, ("program", RESTART, 1, []))]}
    env, out = run(tmp_path, Post(2, script, []), Ground(2, {}), stop=140, pgap=12)
    gaps = [e for e in events(tmp_path) if e.get("what") == "gap"]
    assert len(gaps) == 1 and gaps[0]["env"] == 0 and gaps[0]["tick"] == 3 and 0 <= gaps[0]["delay"] <= 12 and out["gaps"] == 1
    d, sent = gaps[0]["delay"], np.array(env.sent)
    want = np.insert(POST, np.repeat([6, 29, 52], d), POST[6], 0)
    a0 = int(np.flatnonzero(sent[:, 0, 1])[0]) - 3
    assert (sent[a0:a0 + len(want), 0] == want).all()
    s1 = int(np.flatnonzero(sent[:, 1, 8])[0])
    assert (sent[s1:s1 + len(RESTART), 1] == RESTART).all()
