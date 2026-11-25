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
    return SimpleNamespace(**({"store": str(store), "game": "sm64", "model": "m", "effort": "low", "know": "medium", "max_weekly": 96, "n": 48, "kinds": "", "least": 0.0} | kw))


def test_at_the_cap_the_loop_asks_nothing_and_keeps_only_the_top_of_the_play_and_it_never_rewrites_the_ladder(tmp_path, monkeypatch):
    for meter, want in ((96, {"snap"}), (50, {"progress", "confirm", "snap", "ask"})):
        called = []
        monkeypatch.setattr(couch.agent.s2, "S2", teacher({}, meter=meter))
        for name in ("progress", "confirm", "snap", "ask", "refine", "stages"):
            monkeypatch.setattr(coach, name, lambda a, name=name: called.append((name, a.frontier)))
        monkeypatch.setattr(coach.time, "sleep", lambda s: None)
        run = tmp_path / f"run{meter}"
        run.mkdir()
        coach.loop(args(tmp_path, run=str(run), minutes=0.002, round=0.0, refine=1))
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
