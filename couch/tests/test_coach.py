import concurrent.futures
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import couch.agent.s2
import scripts.coach as coach
from couch.agent.one import PLACES, follow

GOAL = {"star": "the star", "held": [], "know": {"places": [{"name": n, "looks": "", "do": ""} for n in ("lawn", "bridge", "hill", "top")], "not_the_way": [], "last_step": ""}}


def teacher(answers, meter=0, asked=None):
    class Teacher:
        def __init__(self, **kw):
            self.tokens, self.kw = 0, kw

        def ask(self, text, imgs, schema=None, key="", **kw):
            if asked is not None:
                asked.append({"key": key, "text": text, "images": len(imgs), "kw": kw})
            f = concurrent.futures.Future()
            f.set_result(answers(key, text, imgs) if callable(answers) else answers)
            return f

        def meter(self):
            return meter

        def close(self):
            pass

    return Teacher


def pend(store, name, kind, phi, read):
    (store / "pending").mkdir(parents=True, exist_ok=True)
    np.savez(store / "pending" / name, tok=np.zeros((10, 15, 20, 64), np.int8), frames=np.zeros((4, 240, 320, 3), np.uint8), run="run", actor="A0", body=1, t=100, kind=kind,
             phi=np.float32(phi), ent=np.float32(0), read=np.int16(read))


def args(store, **kw):
    return SimpleNamespace(**({"store": str(store), "game": "sm64", "model": "m", "effort": "low", "know": "medium", "max_weekly": 96, "n": 48, "kinds": "", "least": 0.0, "split": 0, "at": "", "each": 12, "leap": 0} | kw))


def test_at_the_cap_the_loop_asks_nothing_and_keeps_only_the_top_of_the_play_and_it_never_rewrites_the_ladder(tmp_path, monkeypatch):
    for meter, want in ((96, {"snap"}), (50, {"progress", "confirm", "snap", "ask"}), (97, set())):
        called = []
        if meter == 97:
            for i in range(4):
                pend(tmp_path, f"p{i}.npz", "top", 3.0, 3)
        monkeypatch.setattr(couch.agent.s2, "S2", teacher({}, meter=meter))
        for name in ("progress", "confirm", "snap", "ask", "stages", "debrief", "land"):
            monkeypatch.setattr(coach, name, lambda a, name=name: called.append((name, a.frontier)))
        monkeypatch.setattr(coach.time, "sleep", lambda s: None)
        run = tmp_path / f"run{meter}"
        run.mkdir()
        coach.loop(args(tmp_path, run=str(run), minutes=0.002, round=0.0, refine=1, n=48 if meter < 97 else 4))
        assert {n for n, _ in called} == want and all(front == (meter >= 96) for _, front in called)
        assert [n for n, _ in called[:len(want)]] == [n for n in ("progress", "confirm", "snap", "ask") if n in want]


def test_pending_moments_are_asked_from_the_top_of_the_play_first_and_the_newest_first(tmp_path):
    for name, kind, phi in (("1125080000-A0-1-100.npz", "even", 6.0), ("1125090000-A0-1-100.npz", "top", 16.0), ("1125100000-A0-2-100.npz", "top", 17.0),
                            ("1125070000-A0-3-100.npz", "beyond", 0.0), ("1125110000-A0-4-100.npz", "wonder", 12.0), ("1125060000-A0-5-100.npz", "far", 18.0)):
        pend(tmp_path, name, kind, phi, 3)
    order = [f.name[:10] for f in coach.waiting(tmp_path, 10)]
    assert order == ["1125070000", "1125100000", "1125090000", "1125060000", "1125110000", "1125080000"]
    assert [f.name[:10] for f in coach.waiting(tmp_path, 2)] == order[:2]
    assert [f.name[:10] for f in coach.waiting(tmp_path, 10, kinds="top,far", least=16.5)] == ["1125100000", "1125060000"]


def test_an_answer_the_teacher_is_not_sure_of_teaches_nothing_and_the_readers_own_reading_is_scored_on_the_rest(tmp_path, monkeypatch):
    (tmp_path / "goal.json").write_text(json.dumps(GOAL))
    reads = {"a.npz": 3, "b.npz": 3, "c.npz": 2, "d.npz": 0, "e.npz": 1, "s.npz": -1}
    for name, read in reads.items():
        pend(tmp_path, name, "top", 3.0, read)
    said = {"a.npz": (3, True), "b.npz": (4, False), "c.npz": (0, True), "d.npz": (0, True), "e.npz": (2, True), "s.npz": (1, True)}
    asked = []

    def answers(key, text, imgs):
        return {"rows": [{"row": i + 1, "place": "x", "at": said[f.name][0], "sure": said[f.name][1]} for i, f in enumerate(coach.waiting(tmp_path, 48))]}

    monkeypatch.setattr(couch.agent.s2, "S2", teacher(answers, asked=asked))
    coach.ask(args(tmp_path))
    filed = {f.name: int(np.load(f)["at"]) for f in tmp_path.glob("*.npz")}
    assert filed == {"a.npz": 3, "c.npz": 0, "d.npz": 0, "e.npz": 2, "s.npz": 1} and not list((tmp_path / "pending").glob("*.npz"))
    assert (tmp_path / "unsure" / "b.npz").exists() and json.load(open(tmp_path / "unsure" / "b.json"))["at"] == 4
    row = json.loads(open(tmp_path / "rounds.jsonl").read().splitlines()[-1])
    assert row["placed"] == 5 and row["set_aside_unsure"] == 1 and row["reader_agreed"] == {"3": [1, 1], "2": [0, 1], "0": [1, 1], "1": [1, 1]}
    assert asked[0]["images"] >= 1 and "sure" in asked[0]["text"]


def test_check_says_what_a_learner_would_do_with_a_checkpoints_place_reading_as_follow_does_it(tmp_path):
    names = ("lawn", "bridge", "hill", "top")
    finer, was = ("lawn", "bridge", "hill", "ledge", "top"), [0, 1, 2, 3, 0, 4]
    finest, was2 = ("lawn", "bridge", "hill", "ledge", "notch", "top"), [0, 1, 2, 3, 4, 0, 5]
    star = "the star"
    assert coach.carries(None, (star, finer), {"was": was}) == "unstamped" and coach.carries((star, finer), (star, finer), {"was": was}) == "same"
    assert coach.carries(("another", names), (star, finer), {"was": was}) == "new goal"
    for has, now, aim, want in (((star, names), (star, finer), {"was": was}, "carried"), ((star, names), (star, finest), {"was": was2}, "cleared"),
                                ((star, finer), (star, finest), {"was": was2}, "carried"), ((star, names), (star, finer), {}, "cleared")):
        net = SimpleNamespace(where=SimpleNamespace(eye=[torch.nn.Linear(4, PLACES)]))
        assert coach.carries(has, now, aim) == want and follow(net, np.zeros(256, np.int64), has, now, aim) == (want == "carried")
    (tmp_path / "pending").mkdir()
    goal = GOAL | {"know": GOAL["know"] | {"places": [{"name": n, "looks": "", "do": ""} for n in finest]}, "was": was2}
    (tmp_path / "goal.json").write_text(json.dumps(goal))
    for has, fails in ((names, True), (finer, False), (finest, False)):
        torch.save({"ladder": (star, has)}, tmp_path / "net.pt")
        if fails:
            with pytest.raises(SystemExit):
                coach.check(args(tmp_path, ckpt=str(tmp_path / "net.pt")))
        else:
            coach.check(args(tmp_path, ckpt=str(tmp_path / "net.pt")))
    (tmp_path / "relabel.json").write_text("{}")
    with pytest.raises(SystemExit):
        coach.check(args(tmp_path, ckpt=str(tmp_path / "net.pt")))


def test_a_step_is_a_rise_of_the_place_a_body_is_at_within_a_session_not_a_tick_of_pay():
    level = np.array([[3, 3], [3, 4], [3, 4], [4, 2], [4, 3], [9, 3]], np.float32)
    first = np.array([[0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [1, 0]], bool)
    assert coach.rises(level, first).tolist() == [[False, False], [False, True], [False, False], [True, False], [False, True], [False, False]]


def films_of(store, run, lives=2):
    (store / "films").mkdir(parents=True, exist_ok=True)
    for i in range(lives):
        name = f"{run}-A0-{i}-{1000 + i}"
        for k in range(2):
            (store / "films" / f"{name}-{k}.jpg").write_bytes(b"jpg")
        (store / "films" / f"{name}.json").write_text(json.dumps({"run": run, "actor": "A0", "body": i, "peak": 3, "ladder": coach.names_of(json.load(open(store / "goal.json"))),
                                                                  "ticks": [[1, 2, 3, 4]], "rows": [{"row": 1, "place": "hill", "at": 3, "sure": True}], "ended": "fell off the edge.",
                                                                  "why": "ran straight on at the bend.", "missing": "a rail at the bend."}))


def test_the_debrief_shows_the_teacher_the_films_and_its_notes_stand_before_later_questions_while_a_rewritten_ladder_waits_to_land(tmp_path, monkeypatch):
    store, run = tmp_path / "store", tmp_path / "leg1"
    (store / "pending").mkdir(parents=True)
    (run / "A0").mkdir(parents=True)
    (run / "A0" / "log.jsonl").write_text(json.dumps({"furthest": [10, 0, 30, 20, 4], "body_hours": 32.0, "deaths": 64}) + "\n")
    (store / "goal.json").write_text(json.dumps(GOAL))
    films_of(store, "leg1")
    np.savez(store / "h.npz", tok=np.zeros((10, 15, 20, 64), np.int8), at=np.int16(3), goal=GOAL["star"], ladder=coach.names_of(GOAL), place="hill", run="gone", actor="A0", body=1, t=100, kind="even")
    np.savez(store / "t.npz", tok=np.zeros((10, 15, 20, 64), np.int8), at=np.int16(4), goal=GOAL["star"], ladder=coach.names_of(GOAL), place="top", run="gone", actor="A0", body=1, t=100, kind="even")
    asked, threads = [], []
    finer = [{"name": "bend", "looks": "a rail", "do": "turn", "part": 3}, {"name": "shelf", "looks": "a drop", "do": "run", "part": 3}]
    Teacher = teacher({"notes": ["At the hill 2 of 2 lives ran straight on at the bend; turn with the wall."], "stall": 3, "places": finer}, asked=asked)
    Teacher.thread = lambda self, instructions=None, model=None, cwd=None: threads.append((instructions, str(cwd))) or "t1"
    monkeypatch.setattr(couch.agent.s2, "S2", Teacher)
    a = args(store, run=str(run), review="high", lives=2, mass=1, legs=[], dry=0)
    coach.debrief(a)
    assert asked[0]["images"] == 2 and "fell off the edge." in asked[0]["text"] and "sheets leg1-A0-1-1001-0.jpg to leg1-A0-1-1001-1.jpg" in asked[0]["text"] and "2.0 deaths a body-hour" in asked[0]["text"] and "2 (bridge) or further by 84% of bodies" in asked[0]["text"]
    assert threads[0][0] == coach.LOOK and sorted(p.name for p in Path(threads[0][1]).iterdir()) == ["leg1-A0-0-1000-0.jpg", "leg1-A0-0-1000-1.jpg", "leg1-A0-1-1001-0.jpg", "leg1-A0-1-1001-1.jpg",
                                                                                                    "lives.json", "results.txt"]
    goal = json.load(open(store / "goal.json"))
    assert coach.ladder_of(goal) == coach.ladder_of(GOAL) and goal["know"]["notes"] == ["At the hill 2 of 2 lives ran straight on at the bend; turn with the wall."]
    assert "ran straight on at the bend; turn with the wall." in coach.question("ctx", goal, 3) and "ran straight on" not in coach.question("ctx", GOAL, 3)
    staged = json.load(open(store / "staged.json"))
    assert [p["name"] for p in staged["places"]] == ["lawn", "bridge", "hill", "shelf", "top"] and staged["was"] == [0, 1, 2, 3, 0, 4]
    torch.save({"ladder": coach.ladder_of(GOAL)}, tmp_path / "net.pt")
    coach.check(args(store, ckpt=str(tmp_path / "net.pt")))
    coach.land(args(store, n=0))
    goal = json.load(open(store / "goal.json"))
    assert [p["name"] for p in goal["know"]["places"]] == ["lawn", "bridge", "hill", "shelf", "top"] and goal["know"]["notes"] and not (store / "staged.json").exists()
    assert int(np.load(store / "t.npz")["at"]) == 5 and int(np.load(store / "h.npz")["at"]) == 3 and coach.carries(coach.ladder_of(GOAL), coach.ladder_of(goal), goal) == "carried"
    assert not list((store / "pending").glob("*.npz"))
    with pytest.raises(SystemExit):
        coach.land(args(store, n=0))


def test_a_staged_ladder_does_not_land_on_a_store_whose_ladder_has_changed_since(tmp_path):
    (tmp_path / "pending").mkdir()
    (tmp_path / "goal.json").write_text(json.dumps(GOAL))
    (tmp_path / "staged.json").write_text(json.dumps({"star": GOAL["star"], "ladder": json.dumps(["lawn", "hill"]), "top": 2, "upto": 2, "places": GOAL["know"]["places"], "was": [0, 1, 2, 3, 4]}))
    with pytest.raises(SystemExit):
        coach.land(args(tmp_path, n=0))
    assert coach.ladder_of(json.load(open(tmp_path / "goal.json"))) == coach.ladder_of(GOAL) and (tmp_path / "staged.json").exists()


def test_a_life_to_watch_climbed_in_the_ladders_order_and_one_under_a_stale_reading_is_not_ranked_first(tmp_path, monkeypatch):
    from couch.agent.one import Tape
    run = tmp_path / "leg1"
    (run / "A0").mkdir(parents=True)
    tp = Tape(run / "pool" / "A0-x", 3, 2000, create=True)
    T = 1500
    rung = np.zeros((T, 3), np.int8)
    rung[:, 0] = 9                                   # sits under one reading the whole time (a body somewhere else)
    rung[600:1500, 1] = np.repeat(np.arange(4, 10), 150)   # rises place by place to 9
    rung[:, 2] = 2
    tp.rung[:T], tp.lid[:T], tp.cut[:T], tp.lit[:T] = rung, 0, False, True
    tp.cut[1480, 1] = True
    tp.head[:] = T
    monkeypatch.setattr(coach, "archive", lambda actor: {0: ("f", 3, 20, 75)})
    picked, top = coach.lives(run, 5, mass=20)
    assert top == 9 and [x["body"] for x in picked] == [1, 0] and picked[0]["climbed"] >= 5 and picked[1]["climbed"] == 1
    assert picked[0]["reach"] == 1350 and picked[0]["death"] == 1480 and picked[0]["end"] == 1498 and picked[1]["death"] is None


def test_the_same_places_in_better_words_hold_at_once_and_move_no_number(tmp_path, monkeypatch):
    store, run = tmp_path / "store", tmp_path / "leg1"
    (store / "pending").mkdir(parents=True)
    (run / "A0").mkdir(parents=True)
    (store / "goal.json").write_text(json.dumps(GOAL))
    films_of(store, "leg1")
    Teacher = teacher({"notes": ["n"], "stall": 3, "places": [{"name": "the bend", "looks": "a rail of loops", "do": "turn left", "part": 3}]})
    Teacher.thread = lambda self, instructions=None, model=None, cwd=None: "t1"
    monkeypatch.setattr(couch.agent.s2, "S2", Teacher)
    coach.debrief(args(store, run=str(run), review="high", lives=2, mass=1, legs=[], dry=0))
    goal = json.load(open(store / "goal.json"))
    assert coach.ladder_of(goal) == coach.ladder_of(GOAL) and goal["know"]["places"][2] == {"name": "hill", "looks": "the bend: a rail of loops", "do": "turn left"}
    assert not (store / "staged.json").exists() and len(list(store.glob("goal-*.json"))) == 1 and goal["know"]["notes"] == ["n"]


def test_the_asks_fall_where_the_reader_has_been_confirmed_and_stay_where_it_has_been_wrong_or_never_asked(tmp_path):
    (tmp_path / "goal.json").write_text(json.dumps(GOAL))
    rate = coach.agreed(tmp_path, GOAL, [(2, 2)] * 18 + [(2, 0)] * 0 + [(3, 0)] * 10 + [(0, 0)] * 2 + [(0, 3)] * 8)
    assert abs(rate[2] - 18 / 20) < 1e-9 and rate[3] == 0 and abs(rate[0] - 2 / 12) < 1e-9 and rate[1] == 0 and rate[4] == 0
    assert json.load(open(tmp_path / "agree.json")) == {"bridge": [18, 18], "hill": [0, 10], "off the way": [2, 10]}
    need = np.clip(1.0 - rate, 0.1, 1.0)
    reads = np.array([2] * 80 + [3] * 80 + [1] * 80)
    worth = need[reads]
    assert coach.share(worth, list(range(0, 80)), 16) == 2 and coach.share(worth, list(range(80, 160)), 16) == 16 and coach.share(worth, list(range(160, 240)), 16) == 16
    assert coach.share(worth, [], 16) == 0 and coach.share(worth, list(range(240)), 0) == 0 and coach.share(worth, list(range(0, 240, 3)), 48) == 33
    finer = GOAL | {"know": GOAL["know"] | {"places": [{"name": n} for n in ("lawn", "ledge", "bridge", "hill", "top")]}}
    assert abs(coach.agreed(tmp_path, finer)[3] - 18 / 20) < 1e-9 and coach.agreed(tmp_path, finer)[2] == 0


def test_a_frontier_clip_is_rehearsed_on_the_teachers_place_as_before_but_only_a_place_it_is_sure_of_is_filed(tmp_path, monkeypatch):
    run, store = tmp_path / "leg1", tmp_path / "store"
    (run / "pool" / "front").mkdir(parents=True)
    (run / "learn").mkdir()
    (store / "pending").mkdir(parents=True)
    (store / "goal.json").write_text(json.dumps(GOAL))
    rows = []
    for name, at in (("a", 300), ("b", 320)):
        np.savez(run / "pool" / "front" / f"{name}.npz", tok=np.zeros((40, 15, 20, 64), np.int8), lit=np.ones(40, bool))
        rows.append({"kept_front": "A0-x", "body": 1, "at": at, "place": 3, "file": f"{name}.npz"})
    (run / "learn" / "learn.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setattr(coach, "archive", lambda actor: {})
    monkeypatch.setattr(coach, "frames", lambda shots, body, ticks: [np.zeros((240, 320, 3), np.uint8)] * len(ticks))
    monkeypatch.setattr(couch.agent.s2, "S2", teacher({"rows": [{"row": 1, "place": "hill", "at": 3, "sure": False}, {"row": 2, "place": "hill", "at": 3, "sure": True}]}))
    coach.confirm(args(store, run=str(run)))
    front = run / "pool" / "front"
    assert (front / "a.ok").exists() and (front / "b.ok").exists() and json.load(open(front / "a.ok"))["sure"] is False
    assert [f.name for f in store.glob("front-*.npz")] == ["front-leg1-b.npz"]


def test_shift_carries_every_per_place_count_a_checkpoint_keeps_as_the_learners_follow_does(tmp_path):
    from couch.agent.one import Net
    names, finer, was = ("lawn", "bridge", "hill", "top"), ("lawn", "bridge", "ledge", "hill", "top"), [0, 1, 2, 0, 3, 4]
    goal = GOAL | {"know": GOAL["know"] | {"places": [{"name": n, "looks": "", "do": ""} for n in finer]}, "was": was}
    (tmp_path / "goal.json").write_text(json.dumps(goal))
    net = Net("S", ctx=32)
    stepped, seen = np.arange(256), np.arange(PLACES, dtype=np.float64) * 10
    torch.save({"net": net.state_dict(), "cfg": net.cfg, "ladder": (GOAL["star"], names), "stepped": stepped, "seen": seen}, tmp_path / "in.pt")
    coach.shift(args(tmp_path, ckpt=str(tmp_path / "in.pt"), out=str(tmp_path / "out.pt"), on=""))
    s = torch.load(tmp_path / "out.pt", weights_only=False)
    a, b = stepped.copy(), seen.copy()
    follow(SimpleNamespace(where=SimpleNamespace(eye=[torch.nn.Linear(4, PLACES)])), a, (GOAL["star"], names), (GOAL["star"], finer), goal, b)
    assert list(s["stepped"]) == list(a) and list(s["seen"]) == list(b) and list(s["seen"][:6]) == [0, 10, 20, 0, 30, 40] and s["seen"].dtype == np.float64
    assert tuple(s["ladder"][1]) == finer


def test_a_film_row_is_filed_only_when_the_teacher_is_sure_and_its_last_frame_shows_play(tmp_path, monkeypatch):
    from couch.agent.one import Tape
    run, store = tmp_path / "leg1", tmp_path / "store"
    (run / "A0").mkdir(parents=True)
    store.mkdir()
    (store / "goal.json").write_text(json.dumps(GOAL))
    tp = Tape(run / "pool" / "A0-x", 2, 3000, create=True)
    T = 2000
    rung = np.zeros((T, 2), np.int8)
    rung[400:1600, 1] = np.repeat(np.arange(1, 5), 300)
    rng = np.random.default_rng(0)
    tp.tok[:T] = rng.integers(-100, 100, (T, 2, 15, 20, 64), dtype=np.int8)
    tp.rung[:T], tp.lid[:T], tp.cut[:T], tp.lit[:T] = rung, 0, False, True
    tp.head[:] = T
    monkeypatch.setattr(coach, "archive", lambda actor: {0: ("f", 2, 20, 100)})
    monkeypatch.setattr(coach, "shots_at", lambda shots, body, ticks: [np.zeros((240, 320, 3), np.uint8)] * len(ticks))
    said = lambda key, text, imgs: {"rows": [{"row": i + 1, "place": "x", "at": 2, "sure": i != 1, "play": i != 2} for i in range(4)], "ended": "went on.", "why": "", "missing": ""}
    asked = []
    monkeypatch.setattr(couch.agent.s2, "S2", teacher(said, asked=asked))
    coach.films(args(store, run=str(run), lives=1, mass=20, dry=0))
    filed = sorted(store.glob("film-*.npz"))
    row = json.loads(open(store / "rounds.jsonl").read().splitlines()[-1])
    assert len(filed) == 2 and row["placed"] == 2 and row["set_aside_unsure"] == 2 and "play" in asked[0]["text"] and asked[0]["images"] >= 1
    assert all(int(np.load(f)["at"]) == 2 and np.load(f)["tok"].shape == (10, 15, 20, 64) for f in filed)


def test_the_film_picker_watches_every_actor_that_keeps_a_tape_and_a_life_is_followed_while_it_stays_at_the_frontier(tmp_path, monkeypatch):
    from couch.agent.one import Tape
    run = tmp_path / "leg1"
    for d in ("A0", "C0", "C1"):
        (run / d).mkdir(parents=True)
    (run / "A0.log").write_text("")
    T = 1500
    for path, hold in ((run / "pool" / "A0-x", 1100), (run / "C0" / "tapes" / "C0-y", 1500)):
        tp = Tape(path, 1, 2000, create=True)
        rung = np.zeros((T, 1), np.int8)
        rung[300:900, 0] = np.repeat(np.arange(4, 10), 100)
        rung[900:hold, 0] = 9                         # the control's body stays at the top to the end of the tape, the learner's leaves it at 1100
        tp.rung[:T], tp.lid[:T], tp.cut[:T], tp.lit[:T] = rung, 0, False, True
        tp.head[:] = T
    monkeypatch.setattr(coach, "archive", lambda actor: {0: ("f", 1, 20, 75)})
    assert [a.name for a, _ in coach.players(run)] == ["A0", "C0"]  # C1 keeps no tape
    picked, top = coach.lives(run, 5, mass=20)
    by = {x["actor"].name: x for x in picked}
    assert top == 9 and set(by) == {"A0", "C0"} and by["A0"]["reach"] == by["C0"]["reach"] == 800
    assert by["A0"]["end"] == by["C0"]["end"] == 1100 and by["A0"]["on"] == 1100 and by["C0"]["on"] == 1498


def test_asked_first_where_each_film_ends_the_teacher_places_in_full_only_a_life_past_what_the_reader_reads_and_small_frames_teach_only_unread_places(tmp_path, monkeypatch):
    from couch.agent.one import Tape
    run, store = tmp_path / "leg1", tmp_path / "store"
    (run / "C0").mkdir(parents=True)
    store.mkdir()
    (store / "goal.json").write_text(json.dumps(GOAL))
    for k in (1, 2):
        for i in range(3):
            np.savez(store / f"old-{k}-{i}.npz", tok=np.zeros((1, 15, 20, 64), np.int8), at=np.int16(k), goal=GOAL["star"], ladder=coach.names_of(GOAL), place="", run="", actor="A0", body=0, t=0, kind="even")
    tp = Tape(run / "C0" / "tapes" / "C0-x", 2, 3000, create=True)
    T = 2000
    rung = np.zeros((T, 2), np.int8)
    rung[400:1000, 0], rung[1000:1300, 0] = 1, 2
    rung[400:1600, 1] = np.repeat(np.arange(1, 5), 300)
    tp.tok[:T] = np.random.default_rng(0).integers(-100, 100, (T, 2, 15, 20, 64), dtype=np.int8)
    tp.rung[:T], tp.lid[:T], tp.cut[:T], tp.lit[:T] = rung, 0, False, True
    tp.head[:] = T
    monkeypatch.setattr(coach, "archive", lambda actor: {0: ("f", 2, 10, 200)})
    monkeypatch.setattr(coach, "shots_at", lambda shots, body, ticks: [np.zeros((72, 96, 3), np.uint8)] * len(ticks))
    asked = []

    def said(key, text, imgs):
        if key.startswith("ends-"):
            return {"rows": [{"row": i + 1, "place": "x", "at": 4 if i == 0 else 2, "sure": i > 0} for i in range(8)]}
        return {"rows": [{"row": i + 1, "place": "x", "at": 2 if i < 3 else 4, "sure": True, "play": True} for i in range(12)], "ended": "went on.", "why": "", "missing": ""}

    monkeypatch.setattr(couch.agent.s2, "S2", teacher(said, asked=asked))
    coach.films(args(store, run=str(run), lives=1, mass=10, dry=0, past=1))
    keys = [x["key"] for x in asked]
    assert keys[0].startswith("ends-") and keys[1:] == ["film-leg1-C0-1-1300", "film-leg1-C0-1-1300-on"] and "small recording" in asked[0]["text"] and "small recording" in asked[1]["text"] and "1 second apart" in asked[1]["text"]
    assert "follows directly on an earlier stretch of the same life" in asked[2]["text"]  # the life is watched on while the teacher places its end at a place the reader hardly knows
    filed = sorted(store.glob("film-*.npz"))
    row = json.loads(open(store / "rounds.jsonl").read().splitlines()[-1])
    assert filed and all(int(np.load(f)["at"]) == 4 for f in filed) and row["placed"] == len(filed) and row["small_frames_at_places_already_read"] == 6
    assert row["ends"]["leg1-C0-1-1300"] == 4 and row["films"] == 2 and json.load(open(store / "films" / "leg1-C0-1-1300.json"))["small"] is True
    assert json.load(open(store / "films" / "ends.json")) == {"leg1-C0-1-1300": 4}  # the life that read within one place of the top; body 0 never came near it and is not asked about
    asked.clear()
    with pytest.raises(SystemExit):
        coach.films(args(store, run=str(run), lives=1, mass=10, dry=0, past=1))  # a life asked about before is not asked about again
    assert not asked
    (store / "films" / "ends.json").unlink()
    (store / "films" / "leg1-C0-1-1300.json").unlink()
    coach.films(args(store, run=str(run), lives=1, mass=10, dry=0, past=100))  # place 4 now has a few files: it is read, not known, and with a higher bar the life is watched in full again
    assert [x["key"] for x in asked][1:2] == ["film-leg1-C0-1-1300"]
