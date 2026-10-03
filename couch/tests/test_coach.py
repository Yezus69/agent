import json
import sys
import tempfile
import time
from collections import deque
from concurrent.futures import Future
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from couch.agent.coach import Coach, decode

EVENT = {"id": "door", "text": "go through the door", "question": "Is the player visibly through the door?"}


class FakeS2:
    def __init__(self, answers=()):
        self.answers = deque(answers)
        self.calls = []
        self.threads = []
        self.timeout = 1

    def thread(self, instructions=None, model=None):
        self.threads.append((instructions, model))
        return f"t{len(self.threads)}"

    def ask(self, text, frames=(), thread=None, schema=None, effort=None, model=None, scale=2):
        self.calls.append({"text": text, "frames": frames, "thread": thread, "schema": schema, "model": model, "scale": scale, "effort": effort})
        answer = self.answers.popleft() if self.answers else None
        if isinstance(answer, Future):
            return answer
        future = Future()
        future.set_result(answer)
        return future

    def close(self):
        pass


class Cells:
    def __init__(self, size=0, d=6):
        self.size = size
        self.protos = torch.zeros(max(100, size), d, dtype=torch.half)
        self.count = torch.arange(max(100, size), dtype=torch.float)
        self.promise = torch.ones(max(100, size))
        self.uid = torch.arange(max(100, size), dtype=torch.long) + 1000
        self.jpg = {int(self.uid[i]): jpg(i) for i in range(size)}


def call(tool, **args):
    from couch.agent.coach import ARGS

    return {"tool": tool, "args": {k: args.get(k) for k in ARGS}}


def jpg(value):
    frame = np.full((12, 16, 3), value % 255, np.uint8)
    return cv2.imencode(".jpg", frame[..., ::-1])[1].tobytes()


def make(tmp_path, s2=None, n=1, shuffle=(), events=(EVENT,), cells=None):
    root = tmp_path / f"c{len(list(tmp_path.iterdir()))}"
    root.mkdir()
    (root / "events.json").write_text(json.dumps({"version": 0, "events": list(events), "sinks": ["water"]}))
    credits = []
    coach = Coach(
        s2 or FakeS2(),
        {"brief": "test game"},
        root,
        n,
        lambda *x: credits.append(x) or True,
        cells or Cells(),
        shuffle=shuffle,
    )
    coach.every = 10**9
    coach.promise_every = 10**9
    coach._start_director = lambda now: None
    return coach, credits


def offers(coach, start=0, episode=False, count=8):
    for j in range(count):
        tick = start + 10 * j
        frames = np.stack([np.full((12, 16, 3), tick + i, np.uint8) for i in range(coach.n)])
        clear = np.zeros(coach.n, bool)
        clear[0] = episode and j == 0
        coach.offer(frames, tick, clear)


def settle(coach, tick):
    frame = np.zeros((coach.n, 12, 16, 3), np.uint8)
    coach.offer(frame, tick, np.zeros(coach.n, bool))


def pump(coach, tick, ready):
    end = time.time() + 3
    while not ready() and time.time() < end:
        settle(coach, tick)
        time.sleep(0.005)


def test_strips_second_look_once_per_episode_and_boot(tmp_path):
    yes = {"events": [{"id": "door", "answer": "yes", "frame": 3}]}
    s2 = FakeS2([yes, {"answer": "yes"}, yes, {"answer": "yes"}])
    coach, credits = make(tmp_path, s2)
    offers(coach)
    assert [r[1] for r in coach.clerks[0]["rows"]] == list(range(0, 80, 10))
    pump(coach, 71, lambda: bool(credits))
    assert credits == [(0, 20, 0.05)]
    offers(coach, 100, count=8)
    assert len(s2.calls) == 2
    offers(coach, 200, episode=True)
    pump(coach, 271, lambda: len(credits) == 2)
    assert credits == [(0, 20, 0.05), (0, 220, 0.05)]
    assert json.loads((coach.dir / "confirmed.jsonl").read_text().splitlines()[-1])["episode"] == 1
    coach.close()


def test_event_removed_while_its_second_look_is_pending_is_not_paid(tmp_path):
    held = Future()
    s2 = FakeS2([{"events": [{"id": "door", "answer": "yes", "frame": 3}]}, held])
    coach, credits = make(tmp_path, s2)
    offers(coach)
    pump(coach, 71, lambda: len(coach.seconds) == 1 and coach.seconds[0].get("future") is not None)
    coach.config = {"version": 1, "events": [], "sinks": []}
    held.set_result({"answer": "yes"})
    pump(coach, 72, lambda: not coach.seconds)
    assert credits == [] and not coach.confirmed
    coach.close()


def test_rewording_inherits_confirmations_promise_labels_and_does_not_wake(tmp_path):
    yes = {"events": [{"id": "door", "answer": "yes", "frame": 3}]}
    coach, credits = make(tmp_path, FakeS2([yes, {"answer": "yes"}]))
    offers(coach)
    pump(coach, 71, lambda: len(credits) == 1)
    coach.promise_rows.append({"event": "door", "uid": 1000, "label": "toward"})
    coach.looked, coach.audited, coach.wake = True, {"door"}, False
    reworded = {"id": "door2", "text": "inside the hall behind the door", "question": "Is the player inside the hall?"}
    assert coach._tool("set_events", {"events": [reworded], "sinks": ["water"], "reason": "wording"})[0].startswith("saved")
    assert coach.root("door2") == "door" and coach._window(0, 0) == [] and (0, 0, "door") in coach.confirmed
    assert [r["uid"] for r in coach.promise_rows if r["event"] == coach.root("door2")] == [1000]
    coach.s2.answers.extend([{"events": [{"id": "door2", "answer": "yes", "frame": 2}]}, {"answer": "yes"}])
    offers(coach, 100, episode=True)
    pump(coach, 171, lambda: len(credits) == 2)
    assert len(credits) == 2 and not coach.wake
    coach.close()


def test_rejected_and_event_shuffle(tmp_path):
    yes = {"events": [{"id": "door", "answer": "yes", "frame": 1}]}
    reject, _ = make(tmp_path, FakeS2([yes, {"answer": "no"}]))
    offers(reject)
    pump(reject, 71, lambda: bool(reject.rejected))
    assert not reject.confirmations and len(reject._sheet_rows("rejected:door")) == 1
    reject.close()
    shuffled, credits = make(tmp_path, FakeS2([yes, {"answer": "yes"}]), n=2, shuffle={"events"})
    shuffled.confirmed.add((1, 0, "door"))
    offers(shuffled)
    pump(shuffled, 71, lambda: bool(credits))
    assert credits == [(1, 0, 0.05)]
    shuffled.close()


def test_waiting_is_newest_first_old_is_dropped_and_age_reported(tmp_path):
    held = Future()
    s2 = FakeS2([held, {"events": []}, {"events": []}])
    coach, _ = make(tmp_path, s2)
    coach.flight = 1
    offers(coach, count=24)
    assert len(coach.waiting) == 2
    oldest = coach.waiting[0]["rows"][0][1]
    coach.waiting[0]["wall"] -= 100
    coach.max_age = 1
    held.set_result({"events": []})
    pump(coach, 241, lambda: coach.strips_dropped == 1)
    assert coach.strips_dropped == 1 and coach.clerks[0]["rows"][0][1] != oldest
    coach.ages.extend([1.0, 9.0])
    stats = coach.stats()
    assert stats["label_age_p50"] == 5.0 and stats["label_age_p90"] == pytest.approx(8.2)
    assert stats["watched_share"] > 0
    coach.close()


def labelled_cells(size=90):
    cells = Cells(size, 6)
    for i in range(size):
        cells.protos[i, i % 3] = 5
    rows = [{"event": "door", "uid": int(cells.uid[i]), "label": ("sink", "neither", "toward")[i % 3]} for i in range(60)]
    return cells, rows


def wait_fit(coach):
    coach._start_fit()
    end = time.time() + 10
    while coach.fit_job is not None and not coach.fit_job.done() and time.time() < end:
        time.sleep(0.01)
    coach._poll(time.monotonic())


def test_promise_weights_gate_and_shuffle(tmp_path):
    cells, rows = labelled_cells()
    coach, _ = make(tmp_path, cells=cells)
    coach.promise_rows = rows
    wait_fit(coach)
    assert torch.equal(cells.promise[:6], torch.tensor([0.0, 1.0, 2.0, 0.0, 1.0, 2.0]))
    coach.close()
    flat = Cells(60, 6)
    gated, _ = make(tmp_path, cells=flat)
    gated.promise_rows = [{"event": "door", "uid": int(flat.uid[i]), "label": "toward"} for i in range(60)]
    wait_fit(gated)
    assert torch.equal(flat.promise[:60], torch.ones(60))
    gated.close()
    shuffled_cells, rows = labelled_cells()
    shuffled, _ = make(tmp_path, cells=shuffled_cells, shuffle={"promise"})
    shuffled.promise_rows = rows
    wait_fit(shuffled)
    assert not torch.equal(shuffled_cells.promise[:60], cells.promise[:60])
    shuffled.close()


def test_promise_clerk_uses_low_count_unlabelled_cells(tmp_path):
    cells = Cells(8)
    answer = {"frames": [{"frame": i + 1, "label": "toward"} for i in range(4)]}
    coach, _ = make(tmp_path, FakeS2([answer, answer]), cells=cells)
    coach._start_promise()
    assert coach.promise_sent == 2
    end = time.time() + 3
    while len(coach.promise_rows) < 8 and time.time() < end:
        coach._poll(time.monotonic())
        time.sleep(0.005)
    assert len(coach.promise_rows) == 8 and {r["uid"] for r in coach.promise_rows} == set(cells.uid[:8].tolist())
    coach.close()


def test_director_tools_versions_notes_limit_and_edit_guard(tmp_path):
    new = {"id": "field", "text": "enter the field", "question": "Is the player visibly in the field?"}
    answers = [
        call("sheet", **{"what": "recent"}),
        call("set_events", **{"events": [EVENT, new], "sinks": ["water"]}),
        call("note", **{"text": "looked at recent play"}),
        call("done", **{"summary": "done"}),
    ]
    coach, _ = make(tmp_path, FakeS2(answers))
    coach._direct()
    assert coach.director_calls == 4 and coach.config["version"] == 1
    assert all(c["effort"] == "high" and c["scale"] == 1 for c in coach.s2.calls)
    assert coach.s2.threads[0][1] == "gpt-6-astra" and "test game\nYou are the Director" in coach.s2.threads[0][0]
    assert (coach.dir / "events" / "v000.json").exists() and (coach.dir / "events" / "v001.json").exists()
    assert (coach.dir / "notes.md").read_text() == "looked at recent play"
    coach.confirmed.add((0, 0, "door"))
    args = {"events": [new], "sinks": [], "reason": "false positive"}
    result, _ = coach._tool("set_events", args)
    assert result.startswith("error:") and not coach.guarded
    coach._tool("sheet", {"what": "event:door"})
    result, _ = coach._tool("set_events", args)
    assert result.startswith("saved") and coach.guarded
    coach.close()


def test_director_stops_at_twelve_turns(tmp_path):
    coach, _ = make(tmp_path, FakeS2([call("stats", **{})] * 20))
    coach._direct()
    assert coach.director_calls == 12
    coach.close()


def test_coach_has_no_privileged_trace_dependency():
    source = (Path(__file__).parents[1] / "agent" / "coach.py").read_text()
    assert "eval_trace" not in source and "telemetry" not in source


def test_clerk_window_advances_after_confirmation_and_sheets_are_upscaled_once(tmp_path):
    events = [{"id": f"e{i}", "text": f"fact {i}", "question": f"Is fact {i} visible?"} for i in range(6)]
    first = {"events": [{"id": f"e{i}", "answer": "yes" if i == 1 else "no", "frame": 2 if i == 1 else None} for i in range(3)]}
    next_answer = {"events": [{"id": f"e{i}", "answer": "no", "frame": None} for i in (0, 2, 3, 4)]}
    s2 = FakeS2([first, {"answer": "yes"}, next_answer])
    coach, credits = make(tmp_path, s2, events=events)
    offers(coach)
    pump(coach, 71, lambda: bool(credits))
    prompt = s2.calls[0]["text"]
    assert all(f"e{i}:" in prompt for i in (0, 1, 2)) and all(f"e{i}:" not in prompt for i in (3, 4, 5))
    assert s2.calls[0]["schema"]["properties"]["events"]["items"]["properties"]["id"]["enum"] == ["e0", "e1", "e2"]
    offers(coach, 100)
    pump(coach, 171, lambda: len(s2.calls) == 3)
    prompt = s2.calls[2]["text"]
    assert all(f"e{i}:" in prompt for i in (0, 2, 3, 4)) and all(f"e{i}:" not in prompt for i in (1, 5))
    assert all(c["scale"] == 1 and c["effort"] == "low" for c in s2.calls)
    assert s2.calls[0]["frames"][0].shape == (4 * (24 + 24), 2 * 32, 3)
    assert s2.calls[1]["text"].startswith("test game\nEVENT (a visible fact")
    coach.close()


def test_promise_uses_permanent_uids_across_index_permutations(tmp_path):
    cells, rows = labelled_cells()
    coach, _ = make(tmp_path, cells=cells)
    coach.promise_rows = rows
    order = torch.arange(cells.size - 1, -1, -1)
    cells.uid[:cells.size], cells.protos[:cells.size] = cells.uid[order].clone(), cells.protos[order].clone()
    coach._start_fit()
    coach.fit_job.result(10)
    order = torch.roll(torch.arange(cells.size), 11)
    cells.uid[:cells.size], cells.protos[:cells.size] = cells.uid[order].clone(), cells.protos[order].clone()
    coach._poll(time.monotonic())
    expected = torch.tensor([(0.0, 1.0, 2.0)[int(uid - 1000) % 3] for uid in cells.uid[:cells.size]])
    assert torch.equal(cells.promise[:cells.size], expected)
    coach.close()


def test_director_must_look_each_wake_and_immutable_ids_can_be_restored(tmp_path):
    coach, _ = make(tmp_path)
    args = {"events": [EVENT], "sinks": []}
    text, _ = coach._tool("set_events", args)
    assert text.startswith("error:") and "sheet" in text
    coach._tool("sheet", {"what": "recent"})
    text, _ = coach._tool("set_events", args)
    assert text.startswith("saved")
    changed = dict(EVENT, text="different fact")
    text, _ = coach._tool("set_events", {"events": [changed], "sinks": []})
    assert "immutable" in text
    coach._tool("set_events", {"events": [], "sinks": []})
    text, _ = coach._tool("set_events", args)
    assert text.startswith("saved")
    coach.s2.answers.append(call("set_events", **args))
    coach.s2.answers.append(call("done", **{}))
    version = coach.config["version"]
    coach._direct()
    assert coach.config["version"] == version
    coach.close()


def test_sheet_memory_is_bounded_and_unsure_second_look_rejects(tmp_path):
    from couch.agent.coach import SECOND_SCHEMA

    coach, _ = make(tmp_path)
    for episode in range(110):
        future = Future()
        future.set_result({"answer": "yes" if episode < 55 else "unsure"})
        strip = {"env": 0, "episode": episode, "rows": [(episode, j * 10, jpg(j), 0) for j in range(8)], "sent": 0, "wall": 0}
        coach.seconds.append({"future": future, "schema": SECOND_SCHEMA, "strip": strip, "event": EVENT, "frame": 1, "sent": 0})
        coach._poll(1)
    assert len(coach.confirmations) == len(coach.rejected) == 48
    assert coach.stats()["events_confirmed"] == 55 and coach.reject_count["door"] == 55
    coach.ages.extend(range(2500))
    assert len(coach.ages) == 2000
    coach.close()


def test_pending_s2_calls_do_not_occupy_the_image_pool_and_bad_answers_fail(tmp_path):
    held = [Future() for _ in range(4)]
    coach, _ = make(tmp_path, FakeS2(held), n=4)
    offers(coach)
    pump(coach, 71, lambda: len(coach.s2.calls) == 4)
    assert len(coach.s2.calls) == 4
    offers(coach, 80, count=1)
    assert all(coach.frames[i][-1][2].result(1) for i in range(4))
    for future in held:
        future.set_result({"events": [{"id": "wrong", "answer": "yes", "frame": 9}]})
    coach._poll(time.monotonic())
    assert coach.strips_failed == 4 and not coach.confirmed
    coach.close()


def smoke():
    from couch.agent.s2 import S2
    from couch.configs import load

    class Budget:
        def __init__(self, base, limit=40):
            self.base, self.limit, self.used, self.timeout = base, limit, 0, base.timeout

        def thread(self, *args, **kwargs):
            return self.base.thread(*args, **kwargs)

        def ask(self, *args, **kwargs):
            if self.used >= self.limit:
                future = Future()
                future.set_result(None)
                return future
            self.used += 1
            return self.base.ask(*args, **kwargs)

        def close(self):
            self.base.close()

    source = Path(r"C:/Users/Asav/source/repos/agent/runs/e1/shufB/episodes")
    paths = sorted(source.glob("e00_*.npz"))[:3]
    episodes = []
    for path in paths:
        with np.load(path) as data:
            episodes.append(
                [decode(data["jpg"][a:b].tobytes()) for a, b in zip(data["off"][:-1], data["off"][1:], strict=True)]
            )
    try:
        base = S2(log=None, timeout=120.0)
    except Exception as error:
        print(json.dumps({"skipped": f"S2 startup failed: {type(error).__name__}: {error}"}, indent=2))
        return
    s2, credits = Budget(base), []
    with tempfile.TemporaryDirectory(prefix="coach_smoke_") as root:
        coach = Coach(s2, load("sm64"), root, 1, lambda *row: credits.append(row) or True, Cells())
        coach.promise_every = 10**9
        tick = 0
        for episode in episodes:
            for frame in episode[:20]:
                coach.offer(frame[None], tick, np.array([tick in (0, 200, 400)]))
                tick += 10
        coach.wake = True
        coach._start_director(time.monotonic())
        coach.direct_job.result(12 * 140)
        coach.direct_job = None
        coach._start_director = lambda now: None
        for frame in episodes[-1][20:]:
            if coach.strips_sent >= 20:
                break
            coach.offer(frame[None], tick, np.zeros(1, bool))
            tick += 10
        end = time.time() + 600
        while (coach.clerks or coach.seconds) and time.time() < end:
            coach._poll(time.monotonic())
            coach._dispatch(time.monotonic())
            time.sleep(0.05)
        result = {
            "events": coach.config["events"],
            "confirmations": [{k: v for k, v in row.items() if k != "frame"} for row in coach.confirmations],
            "calls": s2.used,
            "seconds": [round(x, 2) for x in base.secs],
            "stats": coach.stats(),
        }
        print(json.dumps(result, indent=2))
        coach.close()


if __name__ == "__main__" and "--smoke" in sys.argv:
    smoke()
