import json

import numpy as np
import torch

from couch.agent.chain import compiled
from couch.agent.motor import ATTEMPT_OK
from couch.agent.play import outcome_log
from couch.agent.practice import APPROACH, BACK, BACKT, IDLE, ISCHEMA, OFFSETS, SCHEMA, SHOTS, Practice, identity, options, parse, quads, same, signature
from couch.tests.test_chain import BUTTONS, FACTORS
from couch.tests.test_entity_target import enter

JUMP = [{"stick": "none", "tilt": "full", "buttons": [], "ticks": 2}, {"stick": "up", "tilt": "half", "buttons": ["A"], "ticks": 3}, {"stick": "none", "tilt": "full", "buttons": [], "ticks": 12}]
POUND = [{"stick": "none", "tilt": "full", "buttons": ["A"], "ticks": 2}, {"stick": "none", "tilt": "full", "buttons": [], "ticks": 3}, {"stick": "none", "tilt": "full", "buttons": ["Z"], "ticks": 2}]
PLACES = {k: np.random.default_rng(k).integers(-100, 100, (15, 20, 64)).astype(np.int8) for k in (0, 1)}


def yes(r):
    return {"target_visible": True, "landed": True, "miss": "", "evidence_frame": 5}


def no(r):
    return {"target_visible": True, "landed": False, "miss": "stopped in front of it", "evidence_frame": 5}


def blind(r):
    return {"target_visible": False, "landed": False, "miss": "no post in view", "evidence_frame": 1}


def itis(r):
    return {"seen": "a tall post", "in_view": True, "quadrant": sorted(quads(r["box"], r["hw"]))[0], "marked": True}


def isnt(r):
    return {"seen": "a sign", "in_view": False, "quadrant": "none", "marked": False}


class Judge:
    def __init__(self, answer, ident=itis):
        self.answer, self.ident, self.pr, self.asked, self.ready, self.answers, self.took, self.shown = answer, ident, None, [], [], {}, {}, []

    def ask(self, kind, mid, i, t, frames, text, schema=None):
        self.asked.append((kind, mid, len(frames), text, schema, [int(f[0, 0, 0]) for f in frames], t))
        self.shown.append(frames)
        self.ready.append(mid)
        return True

    def verdicts(self, kinds):
        out, left = [], []
        for mid in self.ready:
            r = self.pr.wait[mid]
            if r.get("kind", "attempt") not in kinds:
                left.append(mid)
                continue
            a = (self.ident if r.get("kind") == "identify" else self.answer)(r)
            if a is not None:
                self.answers[mid], self.took[mid] = a, 1.5
            out.append((mid, r.get("kind", "attempt"), None))
        self.ready = left
        return out


def world(tmp, answer, until=2, goal=True, spec="chain", hands=None, ident=itis, n=1):
    p = tmp / "chain.json"
    c = {"objective": "t", "entities": [{"id": 1, "phrase": "small man", "kind": "avatar"}, {"id": 2, "phrase": "biter", "kind": "enemy"}, {"id": 3, "phrase": "tall post", "kind": "object"}],
         "waypoints": [{"id": "base", "phrase": "the base of the post", "expect": "jumps onto the post top", "program": JUMP, "cycles": 1},
                       {"id": "top", "phrase": "the post top", "expect": "the post sinks", "program": POUND, "cycles": 1, "entity": 3, "on": "top"}]}
    p.write_text(json.dumps(c | ({"practice": {"entity": 3, "relation": "on_top", "until": until}} if goal else {})))
    judge = Judge(answer, ident)
    judge.pr = Practice(tmp, n, p, judge, BUTTONS, FACTORS, spec, seed=1, hands=hands)
    return judge.pr, judge


class Store:
    def __init__(self):
        self.marks, self.ticks = [], []

    def mark(self, i, back, bit, col):
        self.marks.append((i, back, bit, col))


POST = [3, 3, 160, 100, 30, 50, 0, 0, 10, 0.3, 1]


def scene(t, feet, pr, post=POST, enemy=None, place=0, born=0):
    e = np.zeros((1, 8, 11), np.float32)
    e[0, 0] = [1, 1, feet[0], feet[1] - 12, 12, 24, 0, 0, 10, 0.9, 1]
    if post is not None:
        e[0, 1] = post
        e[0, 1, 8] = t - born
    if enemy is not None:
        e[0, 2] = [2, 2, *enemy, 40, 40, 0, 0, 10, 0.8, 1]
    return e, PLACES[place][None]


def play(pr, tmp, ticks, see=scene, hurt=lambda t, pr: False, dead=lambda t, pr: False, inside=lambda t: True, feet0=(160.0, 200.0), store=None, t0=1):
    feet, busy, acts = np.array(feet0), 0, []
    for t in range(t0, ticks):
        e, tok = see(t, feet, pr)
        foot = np.array([[feet[0], feet[1], 1, 1, 0]], np.float32)
        out = pr.step(t, e, foot, np.array([inside(t)]), np.full((1, 240, 320, 3), t % 250, np.uint8), np.array([hurt(t, pr)]), np.array([dead(t, pr)]), np.array([busy > 0]), tok, [b"j%d" % t])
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
    return [r for r in map(json.loads, open(tmp / "events.jsonl")) if r["kind"] == kind] if (tmp / "events.jsonl").exists() else []


def logs(tmp, kind):
    return [r for r in map(json.loads, open(tmp / "practice" / "log.jsonl")) if r["kind"] == kind]


def test_judge_sees_five_frames_of_the_trajectory_and_the_answer_is_logged_whole(tmp_path):
    pr, judge = world(tmp_path, no, until=9)
    play(pr, tmp_path, 160)
    ev = events(tmp_path)
    assert ev and all(r["verdict"] == "miss" and r["answer"] == no(None) for r in ev)
    for kind, mid, k, text, schema, px, t in [q for q in judge.asked if q[0] == "attempt"]:
        r = next(x for x in ev if x["mid"] == mid)
        assert kind == "attempt" and k == 5 and schema is SCHEMA and "five frames" in text and "tall post" in text and "small man" in text
        assert r["ticks"] == [r["t0"] + s for s in SHOTS] and px == [x % 250 for x in r["ticks"]] and t >= r["ticks"][-1]
    assert set(SCHEMA["required"]) == {"target_visible", "landed", "miss", "evidence_frame"}
    assert len(list((tmp_path / "practice" / "shots").glob("*_a_*.npz"))) == len(ev)


def test_landings_count_mark_the_store_and_hand_off_after_n(tmp_path):
    pr, judge = world(tmp_path, yes, until=2)
    store = Store()
    acts = play(pr, tmp_path, 300, store=store)
    ev = events(tmp_path)
    done = events(tmp_path, "practice_done")
    assert [r["verdict"] for r in ev][:2] == ["landed", "landed"] and len(done) == 1 and done[0]["wins"] == 2 and pr.done[0] and pr.mode[0] == IDLE
    assert [a for t, a in acts if a[0] == "done"] == [("done", "top")]
    assert sorted(store.ticks) == sorted(r["tick"] for r in ev if r["verdict"] == "landed") and all(m[2] == ATTEMPT_OK and m[3] == "ms" for m in store.marks)
    assert ev[0]["family"] == "p" and ev[0]["offset"] == 0 and pr.table["3:on_top"]["p:0"] == [len(ev), len(ev)]


def test_the_body_never_stands_still_while_a_verdict_is_pending(tmp_path):
    pr, judge = world(tmp_path, no, until=9)
    judge.verdicts, real = (lambda kinds: real(("identify",)) if pr.tick < 400 else real(kinds)), judge.verdicts
    acts = play(pr, tmp_path, 400)
    pads = [t for t, a in acts if a[0] == "pads"]
    assert len(pads) >= 3 and pr.wait and all(a[0] in ("goal", "pads") for t, a in acts)
    gaps = np.diff(pads)
    assert gaps.max() < 120


def test_ownership_persists_through_death_and_lost_tracks_with_its_value_table_and_memory(tmp_path):
    pr, judge = world(tmp_path, no, until=9)
    play(pr, tmp_path, 120)
    n0 = pr.tries["0:3:on_top"]
    assert pr.own[0] and n0 >= 2
    play(pr, tmp_path, 160, dead=lambda t, p: t == 120, inside=lambda t: t < 125, t0=120)
    assert pr.mode[0] == IDLE and pr.own[0]
    play(pr, tmp_path, 330, see=lambda t, f, p: scene(t, f, p, post=None if t < 200 else POST), t0=160)
    on = logs(tmp_path, "on")
    assert on[0]["resume"] is False and on[-1]["resume"] is True and on[-1]["tick"] >= 200 and pr.tries["0:3:on_top"] > n0
    off = logs(tmp_path, "off")
    assert "death" in [r["why"] for r in off]
    play(pr, tmp_path, 600, see=lambda t, f, p: scene(t, f, p, post=None if 340 <= t < 460 else POST), t0=330)
    whys = [r["why"] for r in logs(tmp_path, "off")]
    assert "lost" in whys and logs(tmp_path, "on")[-1]["tick"] - next(r["tick"] for r in logs(tmp_path, "off") if r["why"] == "lost") <= 150
    s = json.loads((tmp_path / "practice" / "state.json").read_text())
    again = Practice(tmp_path, 1, tmp_path / "chain.json", judge, BUTTONS, FACTORS)
    assert again.table == pr.table == s["table"] and again.tries == pr.tries and again.goal["at"] == "base" and again.goal["next"] == "top"
    films = sorted((tmp_path / "practice" / "film").glob("b00_*.npz"))
    assert films and np.load(films[0])["tick"][0] >= on[0]["tick"]


def test_an_approaching_enemy_makes_the_body_back_off_away_from_it_and_attempts_wait_for_calm(tmp_path):
    pr, judge = world(tmp_path, no, until=9)

    def see(t, feet, p):
        if 30 <= t < 60:
            return scene(t, feet, p, enemy=(feet[0] + 90 - 2.5 * (t - 30), feet[1] - 12))
        if 60 <= t < 75:
            return scene(t, feet, p, enemy=(feet[0] + 20 + 4 * (t - 60), feet[1] - 12))
        return scene(t, feet, p)
    acts = play(pr, tmp_path, 140, see=see)
    backs = [(t, a) for t, a in acts if 40 <= t < 60 and a[0] == "goal"]
    assert backs and all(a[1] < 140 for t, a in backs[2:]) and [r["why"] for r in logs(tmp_path, "back")][:1] == ["approach"]
    starts = [r["t0"] - r["offset"] for r in events(tmp_path)]
    assert not [t for t in starts if 36 <= t < 66] and any(t >= 66 for t in starts)
    assert all(r["calm"] >= 5 for r in events(tmp_path))


def test_a_hit_backs_off_first_then_reapproaches_and_attempts_again(tmp_path):
    pr, judge = world(tmp_path, no, until=9)
    hit = {}

    def hurt(t, p):
        if not hit and p.mode[0] == 2 and p.cur[0] is not None and t > p.cur[0]["t0"] + 1:
            hit["t"] = t
            return True
        return False
    acts = play(pr, tmp_path, 260, hurt=hurt)
    h = hit["t"]
    ev = events(tmp_path)
    assert ev[0]["verdict"] == "hit" and ("clear",) in [a for t, a in acts if t == h]
    back = [a for t, a in acts if h < t < h + BACKT]
    assert back and all(a[0] == "goal" and a[2] > 200 for a in back)
    later = [r for r in ev if r["t0"] > h]
    assert later and later[0]["after_hit"] and later[0]["prev"] == ev[0]["mid"]


def test_two_invisible_verdicts_refuse_the_track_and_its_view_fleet_wide(tmp_path):
    pr, judge = world(tmp_path, lambda r: blind(r) if r["box"][0] < 200 else no(r), until=9)
    play(pr, tmp_path, 400)
    rem = logs(tmp_path, "practice_false_target")
    assert rem[0]["what"] == "remember" and rem[0]["n"] == 2 and "false" in [r["why"] for r in logs(tmp_path, "off")] and tuple(rem[0]["track"]) in pr.no[0]
    assert pr.recall(signature(PLACES[0], POST[2:6])) is False and pr.recall(signature(PLACES[1], POST[2:6])) is None
    n = len(events(tmp_path))
    assert n <= 4 and pr.counts["ticks_unconfirmed"] == 0
    elsewhere = [3, 3, 230, 100, 30, 50, 0, 0, 10, 0.3, 1]
    play(pr, tmp_path, 800, see=lambda t, f, p: scene(t, f, p, post=elsewhere, place=1, born=400), t0=400, feet0=(230.0, 200.0))
    asks = logs(tmp_path, "identify_ask")
    assert len(asks) == 2 and asks[1]["tick"] - asks[0]["tick"] >= 600 and len(events(tmp_path)) > n and logs(tmp_path, "on")[-1]["tick"] > asks[1]["tick"]
    again = Practice(tmp_path, 1, tmp_path / "chain.json", judge, BUTTONS, FACTORS)
    assert again.recall(signature(PLACES[0], POST[2:6])) is False and again.recall(signature(PLACES[1], elsewhere[2:6])) is True


def test_a_candidate_is_identified_by_the_judge_before_any_practice_and_the_body_stays_with_the_chain(tmp_path):
    pr, judge = world(tmp_path, no, until=9)
    judge.verdicts, real = (lambda kinds: [] if pr.tick < 80 else real(kinds)), judge.verdicts
    acts = play(pr, tmp_path, 120, see=lambda t, f, p: scene(t, f, p, post=None if t < 30 else POST))
    ask = logs(tmp_path, "identify_ask")
    kind, mid, k, text, schema, px, t = judge.asked[0]
    assert len(ask) == 1 and kind == "identify" and k == 2 and schema is ISCHEMA and "tall post" in text and "magenta" in text and t >= ask[0]["tick"] and px == [(ask[0]["tick"] - 10) % 250, ask[0]["tick"] % 250]
    f = judge.shown[0][1]
    assert (f[60, 130:190] == [255, 0, 255]).all() and (judge.shown[0][0] != [255, 0, 255]).any(axis=-1).all()
    assert not [a for t, a in acts if t < 80] and pr.mode[0] != IDLE and logs(tmp_path, "on")[0]["tick"] >= 80
    idf = logs(tmp_path, "identify")
    assert idf[0]["how"] == "call" and idf[0]["verdict"] is True and idf[0]["track"] == ask[0]["track"] and idf[0]["cost"] == {"secs": 1.5} and idf[0]["answer"]["marked"]
    assert pr.counts["ticks_unconfirmed"] == 0 and pr.counts["ticks_engaged"] > 0 and pr.recall(signature(PLACES[0], POST[2:6])) is True
    z = np.load(tmp_path / "practice" / "shots" / f"{idf[0]['mid'].replace(':', '_')}.npz")
    assert z["ticks"].tolist() == [ask[0]["tick"] - 10, ask[0]["tick"]] and (z["frames"][1] == f).all()


def test_a_no_refuses_the_track_for_the_visit_and_the_view_for_the_fleet(tmp_path):
    pr, judge = world(tmp_path, no, until=9, ident=isnt)
    acts = play(pr, tmp_path, 900)
    assert acts == [] and pr.counts["identify_calls"] == 1 and pr.counts["identify_no"] == 1 and (1, 0) in pr.no[0]
    assert pr.recall(signature(PLACES[0], POST[2:6])) is False and pr.recall(signature(PLACES[1], POST[2:6])) is None
    play(pr, tmp_path, 1000, inside=lambda t: t != 905, t0=900, see=lambda t, f, p: scene(t, f, p, born=0 if t < 905 else 905))
    mem = [r for r in logs(tmp_path, "identify") if r["how"] == "memory"]
    assert pr.counts["identify_calls"] == 1 and mem and mem[0]["verdict"] is False and mem[0]["track"] == [1, 905] and len(mem) == 1


def test_one_bodys_verdict_protects_or_frees_the_others_without_a_call(tmp_path):
    for ans, expect in ((isnt, False), (itis, True)):
        d = tmp_path / ans.__name__
        d.mkdir()
        pr, judge = world(d, no, until=9, ident=ans, n=2)
        feet = np.array([[160.0, 200.0], [160.0, 200.0]])
        for t in range(1, 120):
            e = np.concatenate([scene(t, feet[j], pr, post=POST if j == 0 or t >= 50 else None, born=0 if j == 0 else 50)[0] for j in range(2)])
            tok = np.stack([PLACES[0], PLACES[0]])
            out = pr.step(t, e, np.array([[x, y, 1, 1, 0] for x, y in feet], np.float32), np.ones(2, bool), np.full((2, 240, 320, 3), t % 250, np.uint8), np.zeros(2, bool), np.zeros(2, bool), np.zeros(2, bool), tok, [b"a", b"b"])
            for j, a in enumerate(out):
                if a is not None and a[0] == "goal":
                    feet[j] += np.clip(np.array(a[1:3]) - feet[j], -8, 8)
        idf = logs(d, "identify")
        assert pr.counts["identify_calls"] == 1 and [(r["env"], r["how"], r["verdict"]) for r in idf] == [(0, "call", expect), (1, "memory", expect)]
        assert bool(pr.mode[1] != IDLE) is expect and [r["env"] for r in logs(d, "on")] == ([0, 1] if expect else [])
    pr.mem[0][0] = pr.mem[0][0] * np.r_[np.ones(64), -np.ones(64)].astype(np.float32)
    pr.M = np.stack([m[0] for m in pr.mem])
    assert pr.recall(signature(PLACES[0], POST[2:6])) is None


def test_identify_is_at_most_one_call_per_body_per_600_ticks(tmp_path):
    pr, judge = world(tmp_path, no, until=9, ident=lambda r: None)
    acts = play(pr, tmp_path, 1300, see=lambda t, f, p: scene(t, f, p, born=t // 50))
    ticks = [r["tick"] for r in logs(tmp_path, "identify_ask")]
    assert acts == [] and len(ticks) == 3 and min(np.diff(ticks)) >= 600 and pr.counts["identify_none"] == 3


def test_luna_caps_identify_at_six_a_minute_and_keeps_a_sol_slot_for_attempts_and_effects(tmp_path):
    from couch.agent.verify import Luna
    from couch.tests.test_luna import Client, Clock
    c, cl, fx = Clock(), Client(), Client()
    lu = Luna(tmp_path, cap=60, flight=2, client=cl, clock=c, fx=fx, fx_flight=3, kinds=("effect", "attempt", "identify"))
    f = np.zeros((4, 4, 3), np.uint8)
    assert lu.ask("identify", "0:i:1", 0, 1, [f, f], "q") and lu.ask("identify", "1:i:1", 1, 1, [f, f], "q")
    assert lu.room("identify") == "flight" and not lu.ask("identify", "2:i:1", 2, 1, [f, f], "q") and lu.room("attempt") is None and lu.ask("attempt", "3:a:1", 3, 1, [f] * 5, "q")
    assert lu.room("effect") == "flight" and len(fx.futs) == 3 and not cl.futs
    for k, (key, _, fut) in enumerate(fx.futs):
        fut.set_result({"seen": "x", "in_view": True, "quadrant": "top_left", "marked": True} if key.startswith("identify") else {"target_visible": False, "landed": False, "miss": "", "evidence_frame": 1})
    c.t = 2.0
    got = lu.verdicts(("identify",))
    assert [g[0] for g in got] == ["0:i:1", "1:i:1"] and lu.took["0:i:1"] == 2.0 and lu.answers["1:i:1"]["marked"] and lu.verdicts(("attempt",))[0][0] == "3:a:1"
    n = 2
    while lu.room("identify") is None:
        assert lu.ask("identify", f"{n}:i:2", n, 2, [f, f], "q")
        n += 1
        for key, _, fut in fx.futs:
            if not fut.done():
                fut.set_result({})
        lu.verdicts(("identify",))
    assert n == 6 and lu.room("identify") == "cap" and lu.stats()["luna_identify"] == 6
    c.t = 61.0
    assert lu.room("identify") is None


class Hands:
    def __init__(self):
        self.calls = []

    def __call__(self, i, x, y):
        self.calls.append((x, y))
        futs = np.zeros((6, 20, len(FACTORS)), np.int64)
        futs[:, :, 0] = 12
        futs[np.arange(6), 0, 1] = 1
        futs[:, 1, 0] = np.arange(6)
        p0 = np.array([160.0, 200.0])
        v = np.array([x, y]) - p0
        steps = np.linspace(0, 1, 20)[None, :, None]
        pix = p0 + np.where((np.arange(6) % 2 == 0)[:, None, None], v * steps, -v * steps)
        return futs, pix


def test_attempts_draw_from_chunks_dyn_moves_toward_the_target_scored_by_the_verdicts(tmp_path):
    hands = Hands()
    pr, judge = world(tmp_path, lambda r: yes(r) if r["key"] == "2:3" else no(r), until=99, hands=hands)
    play(pr, tmp_path, 2600)
    ev = [r for r in events(tmp_path) if r["verdict"] in ("landed", "miss")]
    fams = [r["family"] for r in ev]
    assert fams[:2] == ["p", "p"] and all(f == "p" or f % 2 == 0 for f in fams) and hands.calls
    assert all(r["eligible"] == 3 for r in ev[2:]) and {r["offset"] for r in ev} <= set(OFFSETS)
    first = next(k for k, r in enumerate(ev) if r["key"] == "2:3")
    after = ev[first + 1:]
    assert len(after) >= 10 and np.mean([r["key"] == "2:3" for r in after]) >= 0.65 and any(r["how"] == "explore" for r in after)
    tab = pr.table["3:on_top"]
    assert tab["2:3"][0] == tab["2:3"][1] >= 1 and all(v[1] == 0 for k, v in tab.items() if k != "2:3") and sum(v[0] for v in tab.values()) == len(ev)


def test_unknown_verdicts_leave_the_table_alone(tmp_path):
    pr, judge = world(tmp_path, lambda r: {"something": "else"}, until=9)
    play(pr, tmp_path, 200)
    assert {r["verdict"] for r in events(tmp_path)} == {"none"} and pr.table == {}


def test_no_goal_no_engagement_and_fixed_spec_engages(tmp_path):
    pr, _ = world(tmp_path, no, goal=False)
    assert pr.goal is None and play(pr, tmp_path, 30) == []
    assert parse("entity=3,relation=on_top,until=3,radius=4") == {"entity": 3, "relation": "on_top", "until": 3, "radius": 4.0} and parse("chain") is None
    (tmp_path / "y").mkdir()
    pr, _ = world(tmp_path / "y", no, goal=False, spec="entity=3,relation=on_top,until=1")
    assert pr.goal["until"] == 1 and pr.goal["at"] == "base"
    assert play(pr, tmp_path / "y", 30)[0][1][0] == "goal"


def test_far_entity_does_not_engage(tmp_path):
    pr, _ = world(tmp_path, no)
    assert play(pr, tmp_path, 30, feet0=(160.0, 639.0)) == []


def test_options_are_the_scorers_family_chunks_toward_the_target_with_dyn_paths():
    from couch.agent.scorer import Scorer

    class Dyn:
        def rollout(self, tok3, prev, foot3, futs):
            return foot3[:, -1, None, None, :2] + futs[..., :1].float().expand(*futs.shape[:-1], 2)
    sc = Scorer(1, FACTORS, BUTTONS, ("A", "B", "Z"), "/tmp", xp=0.0)
    foot3 = torch.tensor([[[160.0, 200.0, 1, 1, 0]] * 3])
    futs, pix = options(sc, Dyn(), torch.zeros(1, 3, 15, 20, 64, dtype=torch.int8), torch.zeros(1, 2, len(FACTORS), dtype=torch.long), foot3, 0, 260.0, 200.0)
    ref, _ = sc.chunk(torch.arange(len(sc.fam)), sc.toward(torch.tensor([[100.0, 0.0]])).expand(len(sc.fam)))
    assert futs.shape == (len(sc.fam), 20, len(FACTORS)) and (futs == ref.numpy()).all() and pix.shape == (len(sc.fam), 20, 2)
    assert np.allclose(pix[:, 0, 0], 160.0 + futs[:, 0, 0])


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
            self.n, self.script, self.mode, self.marks, self.got = n, script, np.zeros(n, int), [], []

        def engaged(self):
            return self.mode > 0

        def step(self, tick, ent, foot, inside, frames, hurt, dead, busy, tok=None, jpgs=None):
            self.got.append((tuple(tok.shape), len(jpgs)))
            out = [None] * self.n
            for i, a, m in self.script.get(tick, []):
                out[i], self.mode[i] = a, m
            if tick == 12:
                self.marks.append((0, 3))
            return out

        def stats(self):
            return {"practice_now": int(self.engaged().sum())}
    ptr = Chainy(2, {5: [(0, "ask"), (1, "ask")], 6: [(0, ("goal", 10.0, 10.0, [], None, True, ["x"])), (1, ("goal", 30.0, 30.0, [], None, True, ["y"]))]})
    drill = Drill(2, {5: [(0, ("goal", 200.0, 150.0), 1)], 8: [(0, ("pads", DIVE), 2)], 25: [(0, None, 1)], 26: [(0, ("pads", DIVE), 2)], 27: [(0, ("clear",), 1)], 30: [(0, ("done", "top"), 0)]})
    env = Env(tmp_path, 2, 60)
    P.drive(env, tmp_path, 5, Tokens(), Foot(), Flow(), Dyn(), ptr, device="cpu", film=0, practice=drill)
    assert drill.got and all(g == ((2, 15, 20, 64), 2) for g in drill.got)
    goals = {tuple(g[j].tolist()) for idx, _, g in HOLDS for j, i in enumerate(idx) if i == 0}
    assert (200.0, 150.0) in goals and (10.0, 10.0) not in goals
    assert any(i == 1 and tuple(g[j].tolist()) == (30.0, 30.0) for idx, _, g in HOLDS for j, i in enumerate(idx))
    s0 = [int(p[0, 0]) for p in env.sent]
    dive = DIVE[:, 0].tolist()
    k = next(j for j in range(len(s0)) if s0[j:j + len(dive)] == dive and all(env.sent[j + q][0, 1:].tolist() == DIVE[q, 1:].tolist() for q in range(len(dive))))
    assert ptr.handed == [(30, 0, "top")] and any(s0[j:j + len(POUND)] == POUND[:, 0].tolist() and all(env.sent[j + q][0, 1:].tolist() == POUND[q, 1:].tolist() for q in range(len(POUND))) for j in range(k + 10, len(s0)))
    ev = [json.loads(x) for x in open(tmp_path / "events.jsonl")]
    assert [(r["kind"], r["env"], r["tick"]) for r in ev] == [("attempt_ok", 0, 9)]
