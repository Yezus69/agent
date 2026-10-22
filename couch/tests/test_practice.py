import json

import numpy as np

from couch.agent.chain import compiled
from couch.agent.motor import ATTEMPT_OK
from couch.agent.play import outcome_log
from couch.agent.practice import ARMS, DEFAULT, IDLE, RECOVERY, SCHEMA, Practice, choose, chunk, parse
from couch.tests.test_chain import BUTTONS, FACTORS
from couch.tests.test_entity_target import enter

JUMP = [{"stick": "none", "tilt": "full", "buttons": [], "ticks": 2}, {"stick": "up", "tilt": "half", "buttons": ["A"], "ticks": 3}, {"stick": "none", "tilt": "full", "buttons": [], "ticks": 12}]
POUND = [{"stick": "none", "tilt": "full", "buttons": ["A"], "ticks": 2}, {"stick": "none", "tilt": "full", "buttons": [], "ticks": 3}, {"stick": "none", "tilt": "full", "buttons": ["Z"], "ticks": 2}]


def good(p):
    return p["runup"] >= 10 and p["timing"] >= 0


def short(r):
    return {"visible": True, "seen": "runs at it", "landed": True, "miss": "none"} if good(r["params"]) else {"visible": True, "seen": "stops in front", "landed": False, "miss": "short"}


class Judge:
    def __init__(self, answer):
        self.answer, self.pr, self.asked, self.ready, self.answers = answer, None, [], [], {}

    def ask(self, kind, mid, i, t, frames, text, schema=None):
        self.asked.append((kind, mid, len(frames), text, schema))
        self.ready.append(mid)
        return True

    def verdicts(self, kinds):
        out = []
        for mid in self.ready:
            a = self.answer(self.pr.wait[mid])
            if a is not None:
                self.answers[mid] = a
            out.append((mid, "attempt", None if a is None else a["landed"]))
        self.ready = []
        return out


def world(tmp, answer, until=2, goal=True, spec="chain"):
    p = tmp / "chain.json"
    c = {"objective": "t", "entities": [{"id": 1, "phrase": "small man", "kind": "avatar"}, {"id": 3, "phrase": "tall post", "kind": "object"}],
         "waypoints": [{"id": "base", "phrase": "the base of the post", "expect": "jumps onto the post top", "program": JUMP, "cycles": 1},
                       {"id": "top", "phrase": "the post top", "expect": "the post sinks", "program": POUND, "cycles": 1, "entity": 3, "on": "top"}]}
    p.write_text(json.dumps(c | ({"practice": {"entity": 3, "relation": "on_top", "until": until}} if goal else {})))
    judge = Judge(answer)
    judge.pr = Practice(tmp, 1, p, judge, BUTTONS, FACTORS, spec, seed=1)
    return judge.pr, judge


class Store:
    def __init__(self):
        self.marks, self.ticks = [], []

    def mark(self, i, back, bit, col):
        self.marks.append((i, back, bit, col))


def play(pr, tmp, ticks, hurt=lambda t, pr: False, dead=lambda t, pr: False, feet0=(160.0, 200.0), store=None):
    feet, busy, acts = np.array(feet0), 0, []
    for t in range(1, ticks):
        e = np.zeros((1, 8, 11), np.float32)
        e[0, 0] = [1, 1, feet[0], feet[1] - 12, 12, 24, 0, 0, 10, 0.9, 1]
        e[0, 1] = [3, 3, 160, 100, 30, 50, 0, 0, 10, 0.3, 1]
        foot = np.array([[feet[0], feet[1], 1, 1, 0]], np.float32)
        out = pr.step(t, e, foot, np.ones(1, bool), np.full((1, 24, 32, 3), t % 250, np.uint8), np.array([hurt(t, pr)]), np.array([dead(t, pr)]), np.array([busy > 0]))
        busy = max(busy - 1, 0)
        if store is not None:
            outcome_log(tmp, store, [(int(i), "attempt_ok", ATTEMPT_OK, t, int(b)) for i, b in pr.marks])
            store.ticks += [t - m[1] for m in store.marks[len(store.ticks):]]
            pr.marks.clear()
        a = out[0]
        if a is None:
            continue
        acts.append((t, a))
        if a[0] == "goal":
            feet = feet + np.clip(np.array(a[1:]) - feet, -8, 8)
        elif a[0] == "pads":
            busy = len(a[1])
        elif a[0] == "clear":
            busy = 0
    return acts


def events(tmp, kind="attempt"):
    return [r for r in map(json.loads, open(tmp / "events.jsonl")) if r["kind"] == kind]


def test_default_arm_is_the_program_and_variations_shift_turn_and_run():
    p, _ = compiled(JUMP, 1, BUTTONS, FACTORS)
    q, k = chunk(p, 0, 0, 0)
    assert (q == p).all() and k == 2
    q, k = chunk(p, 5, 1, 0)
    assert k == 7 and q[k, 1] == 1 and not q[:k, 1].any() and set(q[2:k + 3, 0]) == {18} and len(q) == len(p) + 5
    q, k = chunk(p, -10, 0, 10)
    assert k == 12 and q[:10, 0].tolist() == [2] * 10 and q[10:12, 0].tolist() == [22, 22] and q[k:k + 3, 1].tolist() == [1, 1, 1]
    q, k = chunk(p, 0, -2, 0)
    assert q[2, 0] == 11 and q[0, 0] == 12
    assert ARMS[DEFAULT].tolist() == [0, 0, 0] and len(ARMS) == 125


def test_bandit_walks_the_miss_direction_to_the_success_and_keeps_it():
    rng, hist = np.random.default_rng(0), []
    for _ in range(30):
        k = choose(hist, rng)
        p = dict(zip(("timing", "turn", "runup"), ARMS[k].tolist()))
        hist.append([k, int(good(p)), "none" if good(p) else "short"])
    ok = [h[1] for h in hist]
    first = ok.index(1)
    assert first <= 5 and sum(ok[first:]) >= 0.9 * len(ok[first:])
    assert hist[0][0] == hist[1][0] == DEFAULT
    left = choose([[DEFAULT, 0, "beside_left"]] * 2, np.random.default_rng(1))
    right = choose([[DEFAULT, 0, "beside_right"]] * 2, np.random.default_rng(1))
    assert ARMS[left][1] > 0 > ARMS[right][1]


def test_practice_approaches_attempts_adapts_and_hands_off_after_n_landings(tmp_path):
    pr, judge = world(tmp_path, short, until=2)
    store = Store()
    acts = play(pr, tmp_path, 400, store=store)
    kinds = [a[0] for _, a in acts]
    assert kinds[0] == "goal" and "pads" in kinds and kinds[-1] == "done" and acts[-1][1][1] == "top"
    ev = events(tmp_path)
    v = [r["verdict"] for r in ev]
    assert v[:2] == ["miss", "miss"] and v[-2:] == ["landed", "landed"] and len(v) <= 8
    assert all(r["kind"] == "attempt" and {"timing", "turn", "runup"} == set(r["params"]) for r in ev)
    assert ev[0]["params"] == {"timing": 0, "turn": 0, "runup": 0} and good(ev[-1]["params"])
    assert [k[0] for k in judge.asked] == ["attempt"] * len(ev) and all(k[2] == 3 and "tall post" in k[3] and "small man" in k[3] and k[4] is SCHEMA for k in judge.asked)
    assert all(r["ticks"][1] == r["t0"] + r["press"] + 5 and r["ticks"][2] == r["t0"] + r["press"] + 20 for r in ev)
    landed = sorted(r["tick"] for r in ev if r["verdict"] == "landed")
    assert sorted(store.ticks) == landed and all(m[2] == ATTEMPT_OK and m[3] == "ms" for m in store.marks)
    done = events(tmp_path, "practice_done")
    assert len(done) == 1 and done[0]["wins"] == 2 and pr.mode[0] == IDLE and pr.done[0]
    assert len(list((tmp_path / "practice" / "shots").glob("*.npz"))) == len(ev)
    s = json.loads((tmp_path / "practice" / "state.json").read_text())
    assert len(s["hist"]["0:3:on_top"]) == len(ev)
    again = Practice(tmp_path, 1, tmp_path / "chain.json", judge, BUTTONS, FACTORS)
    assert again.hist == pr.hist and again.goal["at"] == "base" and again.goal["next"] == "top"


def test_hit_and_death_mid_attempt_do_not_crash_and_keep_the_bandit(tmp_path):
    pr, judge = world(tmp_path, short, until=9)
    seen = {"hit": None, "death": None, "n": 0}

    def hurt(t, p):
        if seen["hit"] is None and p.mode[0] == 2 and p.cur[0]["n"] == 1 and t > p.cur[0]["t0"] + 2:
            seen["hit"] = t
            return True
        return False

    def dead(t, p):
        if seen["death"] is None and p.mode[0] == 2 and p.cur[0]["n"] == 4 and t > p.cur[0]["t0"] + 2:
            seen["death"] = t
            return True
        return False
    acts = play(pr, tmp_path, 400, hurt=hurt, dead=dead)
    ev = events(tmp_path)
    v = [r["verdict"] for r in ev]
    h, d = seen["hit"], seen["death"]
    assert h and d and v[0] == "hit" and ("clear" in [a[0] for t, a in acts if t == h])
    assert all(a[0] != "goal" and a[0] != "pads" for t, a in acts if h < t < h + RECOVERY)
    assert "death" in v and v.index("death") == 3 and any(t > d and a[0] == "pads" for t, a in acts)
    assert len(pr.hist["0:3:on_top"]) == v.count("miss") + v.count("landed") >= 3 and pr.tries["0:3:on_top"] >= 5


def test_no_goal_no_engagement_and_fixed_spec_engages(tmp_path):
    pr, _ = world(tmp_path, short, goal=False)
    assert pr.goal is None and play(pr, tmp_path, 30) == []
    assert parse("entity=3,relation=on_top,until=3,radius=4") == {"entity": 3, "relation": "on_top", "until": 3, "radius": 4.0} and parse("chain") is None
    (tmp_path / "y").mkdir()
    pr, _ = world(tmp_path / "y", short, goal=False, spec="entity=3,relation=on_top,until=1")
    assert pr.goal["until"] == 1 and pr.goal["at"] == "base"
    assert play(pr, tmp_path / "y", 30)[0][1][0] == "goal"


def test_far_or_unverified_entity_does_not_engage_and_a_blind_judge_disengages(tmp_path):
    pr, _ = world(tmp_path, short)
    assert play(pr, tmp_path, 30, feet0=(160.0, 239.0 + 400.0)) == []
    (tmp_path / "z").mkdir()
    pr, _ = world(tmp_path / "z", lambda r: {"visible": False, "seen": "no post", "landed": False, "miss": "unknown"})
    acts = play(pr, tmp_path / "z", 1400)
    ev = events(tmp_path / "z")
    v = [r["verdict"] for r in ev]
    assert v == ["invisible"] * 4 and pr.mode[0] == IDLE and pr.hist["0:3:on_top"] == [] and pr.fails[0] == 2
    assert ev[2]["t0"] - ev[1]["tick"] >= 600 and pr.cool[0] - ev[3]["seen"] == 1200


def test_handoff_runs_the_entity_waypoint_program_without_advancing_past_it(tmp_path):
    from couch.tests.test_entity_target import Luna
    ptr, sim = enter(tmp_path, luna=Luna())
    ptr.frames = [np.zeros((24, 32, 3), np.uint8)]
    pads = ptr.handoff(0, "w2")
    assert pads is not None and ptr.k[0] == 2 and ptr.fx[0]["ref"] == "w2" and ptr.busy[0] > ptr.tick
    assert ptr.handoff(0, "w2") is None
    ptr.paused[0] = True
    ptr.busy[0] = 0
    ptr(ptr.tick + 1, np.ones(1, bool))
    assert ptr.busy[0] == ptr.tick + 1


def test_drive_hands_the_pads_to_practice_pauses_the_chain_and_marks_landings(monkeypatch, tmp_path):
    from couch.agent import play as P
    from couch.tests.test_play_post import DIVE, HOLDS, POUND, Dyn, Env, Flow, Foot, Thinker, Tokens, setup
    setup(monkeypatch, tmp_path)

    class Chainy(Thinker):
        def __init__(self, n, script):
            super().__init__(n, script, [])
            self.paused, self.inside, self.handed = np.zeros(n, bool), np.ones(n, bool), []

        def in_course(self, i):
            return True

        def handoff(self, i, wid):
            self.handed.append((self.t, i, wid))
            return POUND

    class Drill:
        def __init__(self, n, script):
            self.n, self.script, self.mode, self.marks, self.paused = n, script, np.zeros(n, int), [], []

        def engaged(self):
            return self.mode > 0

        def still(self):
            return self.mode == 3

        def step(self, tick, ent, foot, inside, frames, hurt, dead, busy):
            out = [None] * self.n
            for i, a, m in self.script.get(tick, []):
                out[i], self.mode[i] = a, m
            if tick == 12:
                self.marks.append((0, 3))
            return out

        def stats(self):
            return {"practice_now": int(self.engaged().sum())}
    ptr = Chainy(2, {5: [(0, "ask"), (1, "ask")], 6: [(0, ("goal", 10.0, 10.0, [], None, True, ["x"])), (1, ("goal", 30.0, 30.0, [], None, True, ["y"]))]})
    drill = Drill(2, {5: [(0, ("goal", 200.0, 150.0), 1)], 8: [(0, ("pads", DIVE), 2)], 9: [(0, None, 3)], 25: [(0, None, 1)], 26: [(0, ("pads", DIVE), 2)], 27: [(0, ("clear",), 1)], 30: [(0, ("done", "top"), 0)]})
    env = Env(tmp_path, 2, 60)
    P.drive(env, tmp_path, 5, Tokens(), Foot(), Flow(), Dyn(), ptr, device="cpu", film=0, practice=drill)
    goals = {tuple(g[j].tolist()) for idx, _, g in HOLDS for j, i in enumerate(idx) if i == 0}
    assert (200.0, 150.0) in goals and (10.0, 10.0) not in goals
    assert any(i == 1 and tuple(g[j].tolist()) == (30.0, 30.0) for idx, _, g in HOLDS for j, i in enumerate(idx))
    s0 = [int(p[0, 0]) for p in env.sent]
    dive = DIVE[:, 0].tolist()
    k = next(j for j in range(len(s0)) if s0[j:j + len(dive)] == dive and all(env.sent[j + q][0, 1:].tolist() == DIVE[q, 1:].tolist() for q in range(len(dive))))
    assert all(int(p[0, 0]) == 12 and not p[0, 1:].any() for p in env.sent[k + len(dive):k + len(dive) + 10])
    assert ptr.handed == [(30, 0, "top")] and any(s0[j:j + len(POUND)] == POUND[:, 0].tolist() and all(env.sent[j + q][0, 1:].tolist() == POUND[q, 1:].tolist() for q in range(len(POUND))) for j in range(k + 10, len(s0)))
    ev = [json.loads(x) for x in open(tmp_path / "events.jsonl")]
    assert [(r["kind"], r["env"], r["tick"]) for r in ev] == [("attempt_ok", 0, 9)]
