import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

from couch.agent.chain import CHAIN, PROPOSER, ChainPointer
from couch.agent.loop import Loop
from couch.agent.play import Recorder
from couch.tests.test_chain import BUTTONS, FACTORS, Arrive, FakeNet, FakeProposer, FakeWords, Sim, entry, log, make, run
from couch.tests.test_loop import FRAME, JPG, TOK, Judge, landed, scene

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import route

DOOR = {"phrase": "the big wooden door at the top of the steps", "entity": None, "on": None, "expect": "the body stands at the door"}


def rows(path, items):
    path.write_text("".join(json.dumps(r) + "\n" for r in items))


def coach(tmp, ptr, bodies):
    c = json.loads((tmp / "chain.json").read_text())
    (tmp / "chain.json").write_text(json.dumps(c | {"bodies": bodies}))
    os.utime(tmp / "chain.json", ns=(ptr.mtime + 10 ** 9, ptr.mtime + 10 ** 9))


def test_status_and_key_frames_from_a_synthetic_run(tmp_path):
    rows(tmp_path / "chain.jsonl", [
        {"kind": "enter", "tick": 100, "env": 1}, {"kind": "draw", "tick": 100, "env": 1, "wp": "w0"}, {"kind": "arrived", "tick": 400, "env": 1, "wp": "w0"},
        {"kind": "advance", "tick": 400, "env": 1, "wp": "w0", "why": "verified"}, {"kind": "draw", "tick": 400, "env": 1, "wp": "w1"},
        {"kind": "timeout", "tick": 900, "env": 1, "wp": "w1"}, {"kind": "draw", "tick": 900, "env": 1, "wp": "w1"}, {"kind": "timeout", "tick": 1400, "env": 1, "wp": "w1"},
        {"kind": "coach_skip", "tick": 1500, "env": 1, "goal": "w2", "why": "outside"},
        {"kind": "enter", "tick": 200, "env": 2}, {"kind": "draw", "tick": 200, "env": 2, "wp": "w0"}, {"kind": "leave", "tick": 500, "env": 2, "why": "fade"},
        {"kind": "coach", "tick": 7000, "env": 3, "goal": DOOR, "id": "coach_3_7000", "note": "stuck by the moat"},
        {"kind": "arrived", "tick": 7200, "env": 3, "wp": "coach_3_7000", "coach": True}, {"kind": "uncoach", "tick": 7200, "env": 3, "goal": "coach_3_7000", "why": "arrived"}])
    rows(tmp_path / "events.jsonl", [{"kind": "hit", "tick": 50, "env": 0}, {"kind": "death", "tick": 500, "env": 2},
                                     {"kind": "attempt", "tick": 1300, "seen": 1310, "env": 1, "ask": "identify", "wid": "w1", "verdict": "invisible"}])
    rows(tmp_path / "luna.jsonl", [{"kind": "arrive", "tick": 1200, "env": 1, "mid": "1:1:1190:w1", "verdict": False}])
    rows(tmp_path / "arrive_raw.jsonl", [{"key": json.dumps({"check": f"1:1:{t}:w1", "stage": 0}), "answer": {"yes": t == 1190}} for t in (300, 1100, 1190, 1250)])
    (tmp_path / "chain_state.json").write_text(json.dumps({"tick": 8000}))
    B, lines, now = route.status(tmp_path, ["w0", "w1", "w2"], 4)
    assert now == 8000 and [b["stuck"] for b in B] == [True, True, True, False] and len(lines) == 4
    assert lines[0].startswith("B0: has not entered the course since power-on; goal: none from you;") and "hits 1, deaths 0" in lines[0] and "NO PROGRESS for 13.3 game-min" in lines[0]
    assert "in the course (entry 1), deepest confirmed waypoint this life w0; goal: chain waypoint w1 for 12.7 game-min, 2 timeouts, 3 vision looks at it (local yes 1)" in lines[1]
    assert "last confirmed arrival w0 12.7 game-min ago" in lines[1] and "your last coaching was not applied (outside)" in lines[1]
    assert "last judgments: arrive at w1: no; identify at w1: invisible" in lines[1]
    assert "outside the course since it left it (fade) 12.5 game-min ago, entered 1 times" in lines[2] and "deaths 1" in lines[2]
    assert "last confirmed arrival your place goal 'the big wooden door at the top of the steps' 1.3 game-min ago" in lines[3] and "your last place goal ended 1.3 game-min ago (arrived)" in lines[3]
    rec = Recorder(tmp_path, 2, 0)
    jp = [cv2.imencode(".jpg", np.full((240, 320, 3), v, np.uint8))[1].tobytes() for v in range(0, 250, 50)]
    for t, j in zip((0, 600, 1200, 1800, 1801), jp):
        rec.add(0, t, "", np.zeros(9, np.int64), j)
    rec.saver.shutdown(wait=True)
    z = np.load(tmp_path / "now" / "e00.npz")
    assert z["tick"].tolist() == [600, 1200, 1800] and len(z["off"]) == 4
    im = cv2.imread(str(route.keyframes(tmp_path, route.Film(tmp_path), 6, 1900, tmp_path / "bodies.jpg")))
    assert im.shape == (2 * 110, route.PER * 390, 3) and im[30:100, 10:120].mean() > 30 and im[30:100, 400:500].mean() < 5


def test_a_place_goal_is_followed_in_or_out_of_the_course_until_confirmed_or_cleared(tmp_path):
    ptr, sim = make(tmp_path, n=2, mode="student", net=FakeNet(), program0=False), Sim(2)
    ptr.arrive, ptr.frames = Arrive(), [None, None]
    sim.push(1, entry())
    run(ptr, sim, 0, 140)
    assert not ptr.inside[0] and ptr.inside[1] and ptr.owner.tolist() == [PROPOSER, CHAIN] and ptr.k[1] == 0
    coach(tmp_path, ptr, {"0": {"goal": DOOR, "note": "stuck by the moat"}, "1": {"goal": "w2", "note": "near the post"}, "7": {"goal": DOOR, "note": "no such body"}})
    run(ptr, sim, 140, 601)
    oid = ptr.over[0]["id"]
    assert ptr.owner.tolist() == [CHAIN, CHAIN] and ptr.waypoint(0)["phrase"] == DOOR["phrase"] and ptr.waypoint(0)["entity"] is None and ptr.queue(0) == [DOOR["phrase"]]
    assert ptr.k[1] == 2 and ptr.over[1] is None and ptr.waypoint(1)["id"] == "w2"
    ptr.net.done = 10.0
    outs = run(ptr, sim, 601, 700)
    goals = [o[0] for o in outs if o[0] is not None and o[0][0] == "goal"]
    assert goals and all(g[6] == [DOOR["phrase"]] for g in goals) and ptr.over[0]["id"] == oid and ptr.k[0] == -1
    looks = [a for a in ptr.arrive.asked if a[0].startswith("0:")]
    assert looks and all(m.split(":")[1] == "-1" and m.endswith(":" + oid) and s == 0 and ph == DOOR["phrase"] for m, s, ph in looks)
    ptr.arrive.out = [(looks[-1][0], 0, True)]
    run(ptr, sim, 700, 702)
    assert ptr.confirm[0] == (-1, 710)
    run(ptr, sim, 702, 712)
    second = [a for a in ptr.arrive.asked if a[1] == 1]
    assert [a[0].split(":")[1] for a in second] == ["-1"] and second[0][2] == DOOR["phrase"]
    ptr.arrive.out = [(second[0][0], 1, True)]
    run(ptr, sim, 712, 714)
    assert ptr.over[0] is None and ptr.owner[0] == PROPOSER and ptr.waypoint(0) is None
    mine = [r for r in log(tmp_path) if r["env"] == 0 and r["kind"] in ("coach", "arrived", "uncoach")]
    assert [(r["kind"], r.get("why")) for r in mine] == [("coach", None), ("arrived", None), ("uncoach", "arrived")] and mine[1]["wp"] == oid and mine[1]["coach"]
    assert not [r for r in log(tmp_path) if r["kind"] == "coach" and r["env"] == 7]
    assert ptr.k[1] == 3
    coach(tmp_path, ptr, {"0": {"goal": DOOR, "note": "stuck by the moat"}, "1": {"goal": "w2", "note": "near the post"}})
    run(ptr, sim, 714, 1201)
    assert ptr.over[0] is None and ptr.k[1] == 3 and len([r for r in log(tmp_path) if r["kind"] == "coach"]) == 2
    coach(tmp_path, ptr, {"0": {"goal": DOOR | {"phrase": "the stone steps"}, "note": "again"}})
    run(ptr, sim, 1201, 1801)
    assert ptr.waypoint(0)["phrase"] == "the stone steps" and ptr.owner[0] == CHAIN
    ptr.save()
    twin = ChainPointer(tmp_path / "chain.json", 2, FakeProposer(2), (240, 320), words=FakeWords(), seed=3, log=tmp_path, mode="student", student=FakeNet(), buttons=BUTTONS, factors=FACTORS)
    assert twin.over == ptr.over and twin.coached == ptr.coached and twin.waypoint(0)["phrase"] == "the stone steps"
    twin.reached(0, -1, "w0")
    assert twin.over[0] is not None
    coach(tmp_path, ptr, {})
    run(ptr, sim, 1801, 2401)
    assert ptr.over[0] is None and ptr.owner[0] == PROPOSER and [r["why"] for r in log(tmp_path) if r["kind"] == "uncoach"] == ["arrived", "thinker"]


def test_a_waypoint_goal_for_a_body_outside_the_course_is_skipped_and_reapplied_when_listed_inside(tmp_path):
    ptr, sim = make(tmp_path, n=1, mode="student", net=FakeNet(), program0=False), Sim(1)
    coach(tmp_path, ptr, {"0": {"goal": "w1", "note": "x"}})
    run(ptr, sim, 0, 601)
    assert [r["why"] for r in log(tmp_path) if r["kind"] == "coach_skip"] == ["outside"] and ptr.coached[0] is None
    sim.push(0, entry())
    run(ptr, sim, 601, 760)
    assert ptr.inside[0] and ptr.k[0] == 0
    coach(tmp_path, ptr, {"0": {"goal": "w1", "note": "x"}})
    run(ptr, sim, 760, 1201)
    assert ptr.k[0] == 1 and ptr.coached[0] is not None


def test_a_judged_success_at_an_entity_place_goal_clears_it_through_the_loop(tmp_path):
    from couch.tests.test_loop import chain as lchain

    class Ptr:
        inside, k, wps, got = np.zeros(1, bool), np.full(1, -1), [], []

        def waypoint(self, i):
            return {"id": "coach_0_5", "k": -1, "phrase": "tall post", "pads": None, "expect": "on the post", "entity": 3, "on": "top", "relation": "on_top", "until": 1}

        def reached(self, i, k, wid=None):
            self.got.append((i, k, wid))

    loop, ptr = Loop(tmp_path, 1, lchain(tmp_path), Judge(landed), FACTORS), Ptr()
    loop.yes[0].add((1, 0))
    for t in range(1, 150):
        e = scene((200.0, 130.0))
        e[0, 1, 8] = t
        up = t in range(50, 54)
        foot = np.array([[200.0, 130.0, 1, 0 if up else 1, 1 if up else 0]], np.float32)
        loop.step(t, e, foot, FRAME[None], [JPG], TOK[None], np.zeros(1, bool), np.zeros(1, bool), ptr, np.zeros(1), np.ones(1, bool), e[None, 0, :, 2:4])
    assert ptr.got == [(0, -1, "coach_0_5")]


def test_the_thinker_answer_becomes_per_body_goals_and_keeps_the_practice_field(tmp_path):
    wp = lambda i, e=None: {"id": i, "phrase": i, "variants": [i], "expect": "", "milestone": False, "program": [], "cycles": 1, "timeout_s": 40, "entity": e, "on": "top" if e else None}
    ans = {"objective": "o", "restart": [{"stick": "none", "tilt": "full", "buttons": ["START"], "ticks": 1}], "waypoints": [wp("a"), wp("b", 7)], "experiments": [], "verdicts": [], "rationale": "r",
           "entities": [{"id": 1, "phrase": "hero", "kind": "avatar", "alts": []}, {"id": 7, "phrase": "post", "kind": "object", "alts": []}],
           "bodies": [{"env": 0, "wp": "b", "phrase": None, "entity": None, "on": None, "expect": None, "note": "go"},
                      {"env": 1, "wp": None, "phrase": "the door", "entity": None, "on": None, "expect": "at the door", "note": "stuck"},
                      {"env": 2, "wp": None, "phrase": "the post", "entity": 7, "on": "side", "expect": "touching", "note": "near"},
                      {"env": 3, "wp": None, "phrase": "me", "entity": 1, "on": "top", "expect": "", "note": "avatar is no goal entity"},
                      {"env": 1, "wp": "a", "phrase": None, "entity": None, "on": None, "expect": None, "note": "repeat"},
                      {"env": 9, "wp": "a", "phrase": None, "entity": None, "on": None, "expect": None, "note": "no such body"},
                      {"env": 4, "wp": "zz", "phrase": None, "entity": None, "on": None, "expect": None, "note": "unknown"},
                      {"env": 5, "wp": None, "phrase": " ", "entity": None, "on": None, "expect": None, "note": "empty"}]}
    old = {"objective": "o", "waypoints": [wp("a"), wp("b", 7)], "practice": {"entity": 7, "relation": "on_top", "until": 3}}
    (tmp_path / "chain.json").write_text(json.dumps(old))
    a = type("A", (), {"chain": str(tmp_path / "chain.json"), "install": 1, "coach": "0,1,2,3,4,5"})
    b = {"v": 2, "chain": old, "book": {}, "tab": {}, "vdir": tmp_path, "n": 6}
    route.apply(a, tmp_path, b, ans, {"time": "now", "model": "m"}, tmp_path, 0)
    new = json.loads((tmp_path / "chain.json").read_text())
    assert new["practice"] == old["practice"] and len(new["bodies_rejected"]) == 4
    assert new["bodies"] == {"0": {"goal": "b", "note": "go"}, "1": {"goal": {"phrase": "the door", "entity": None, "on": None, "expect": "at the door"}, "note": "stuck"},
                             "2": {"goal": {"phrase": "the post", "entity": 7, "on": "side", "expect": "touching"}, "note": "near"},
                             "3": {"goal": {"phrase": "me", "entity": None, "on": None, "expect": ""}, "note": "avatar is no goal entity"}}
    a.coach, a.chain = "1,3", str(tmp_path / "chain_v2.json")
    (tmp_path / "chain_v1.json").unlink()
    route.apply(a, tmp_path, b | {"v": 3}, ans, {"time": "now", "model": "m"}, tmp_path, 0)
    new = json.loads(Path(a.chain).read_text())
    assert sorted(new["bodies"]) == ["1", "3"] and sum("control body" in x for x in new["bodies_rejected"]) == 4
    s = route.shape(2, 6)
    assert "bodies" in s["required"] and s["properties"]["bodies"]["items"]["required"] == ["env", "wp", "phrase", "entity", "on", "expect", "note"]


def test_a_place_goal_ends_when_the_body_enters_the_course_and_an_entity_place_goal_is_looked_at(tmp_path):
    ptr, sim = make(tmp_path, n=1, mode="student", net=FakeNet(), program0=False), Sim(1)
    ptr.arrive, ptr.frames = Arrive(), [None]
    coach(tmp_path, ptr, {"0": {"goal": DOOR | {"entity": 5, "on": "side"}, "note": "x"}})
    run(ptr, sim, 0, 700)
    assert ptr.waypoint(0)["entity"] == 5 and ptr.waypoint(0)["on"] == "side" and ptr.owner[0] == CHAIN
    assert [a for a in ptr.arrive.asked if a[0].split(":")[1] == "-1"]
    sim.push(0, entry())
    run(ptr, sim, 700, 860)
    assert ptr.inside[0] and ptr.over[0] is None and ptr.k[0] == 0 and [r["why"] for r in log(tmp_path) if r["kind"] == "uncoach"] == ["entered"]


def test_the_post_sheet_built_at_tick_1200_shows_frames_before_any_episode_piece_is_written(tmp_path):
    rec = Recorder(tmp_path, 2, 0)
    for t in range(0, 1201):
        for i in range(2):
            rec.add(i, t, "course", np.zeros(9, np.int8), cv2.imencode(".jpg", np.full((240, 320, 3), 40 + 80 * i + t % 50, np.uint8))[1].tobytes())
    rec.saver.submit(lambda: None).result()
    assert not list((tmp_path / "episodes").glob("*.npz")) and (tmp_path / "now" / "e01_open.npz").exists()
    path = route.sheet(route.Film(tmp_path), {}, [{"env": 1, "t0": 700, "t1": 1150}, {"env": 0, "t0": 200, "t1": 1190}], {0: [], 1: []}, tmp_path / "sheet_post.jpg", "P", 450, tail=True)
    img = cv2.imread(str(path))
    tiles = [img[r * 208 + 16:(r + 1) * 208, c * 256:(c + 1) * 256] for r in range(2) for c in range(route.COLS)]
    assert len(tiles) == 2 * route.COLS and min(t.mean() for t in tiles) > 20
    rec.close(1, {"ticks": 1200})
    rec.saver.submit(lambda: None).result()
    assert list((tmp_path / "episodes").glob("e01_*.npz")) and not (tmp_path / "now" / "e01_open.npz").exists() and (tmp_path / "now" / "e00_open.npz").exists()


def test_post_visits_come_from_the_loops_judged_looks_whatever_the_chain_step(tmp_path):
    chain = {"waypoints": [{"id": "lawn"}, {"id": "crest"}, {"id": "base", "program": [{"stick": "up", "tilt": "full", "buttons": ["A"], "ticks": 3}]}]}
    look = lambda env, t0, seen, wid, v: {"kind": "attempt", "env": env, "t0": t0, "tick": t0 + 20, "seen": seen, "wid": wid, "verdict": v, "k": 2}
    rows(tmp_path / "events.jsonl", [look(1, 1000, 1080, "base", "miss"), {"kind": "hit", "tick": 1100, "env": 1}, look(1, 1150, 1200, "base", "invisible"), look(1, 1500, 1560, "base", "miss"),
                                     {"kind": "death", "tick": 1570, "env": 1}, look(2, 900, 960, "crest", "miss"), look(3, 100, 150, "base", "miss"), look(3, 2000, 2050, "base", "landed")])
    rows(tmp_path / "ontop_raw.jsonl", [{"key": json.dumps({"ontop": "1:1100:0"}), "answer": {"yes": True}}, {"key": json.dumps({"ontop": "3:3000:0"}), "answer": {"yes": False}}])
    _, _, sense, _ = route.spells(tmp_path, 0)
    got = route.visits(chain, tmp_path, 500, sense)
    assert [(v["env"], v["wp"], v["t0"], v["t1"], v["tries"], v["end"], v["deaths"], v["asks"], v["yes"]) for v in got] == [
        (1, "base", 1000, 1200, 2, "invisible", 0, 1, 1), (1, "base", 1500, 1560, 1, "death", 1, 0, 0), (3, "base", 2000, 2050, 1, "landed", 0, 0, 0)]
