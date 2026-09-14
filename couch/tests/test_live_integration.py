import importlib
import io
import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from couch.configs import load
from couch.memory.replay import LEDGER_KIND, TABLES
from couch.runtime.actor import Actor
from scripts import m5

runtime = importlib.import_module("couch.runtime.main")


def mocked_main(monkeypatch, run, checkpoint):
    game = SimpleNamespace(closed=False, resets=0)
    game.close = lambda: setattr(game, "closed", True)
    game.reset = lambda: setattr(game, "resets", game.resets + 1)
    processes, checks = [], []

    class Process:
        def __init__(self, failed):
            self.returncode, self.failed = None, failed

        def poll(self):
            self.returncode = 7 if self.failed else None
            return self.returncode

        def wait(self, timeout):
            self.returncode = 0

    def spawn(root, name, args):
        log = (root / f"{name}.out").open("a")
        log.write(f"launch {len(processes)}\n")
        log.flush()
        proc = Process(not processes)
        processes.append(proc)
        return proc, log

    class Live:
        def __init__(self, cfg, adapter, *args):
            assert adapter is game
            self.t, self.restart_pending = 6000, False

        def run(self, n, pace, stop):
            for _ in range(2):
                checks.append((stop(), game.closed, game.resets))
            self.restart_pending = True
            checks.append((stop(), game.closed, game.resets))
            return {}

        def reset_event(self):
            self.restart_pending = False

        def close(self):
            pass

        def stats(self):
            return {}

    if checkpoint:
        (run / "checkpoints").mkdir(parents=True)
        (run / "checkpoints" / "snapshots.json").write_text("[]")
    student = SimpleNamespace()
    student.to, student.eval = lambda device: student, lambda: student
    for name, value in dict(
        recover_embedding=lambda run: None,
        Encoder=lambda dev: SimpleNamespace(P=12, R=3, C=4),
        Replay=lambda *args: [],
        Student=lambda *args: student,
        Assessor=lambda: None,
        Actor=Live,
        spawn=spawn,
    ).items():
        monkeypatch.setattr(runtime, name, value)
    monkeypatch.setattr(runtime.torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(runtime.torch, "set_num_threads", lambda threads: None)
    return game, processes, checks


def test_main_recovers_learner_without_resetting_or_replacing_game(tmp_path, monkeypatch):
    run = tmp_path / "run"
    game, processes, checks = mocked_main(monkeypatch, run, True)
    runtime.main(run, adapter=game, teacher=False)
    assert len(processes) == 2
    assert checks == [(False, False, 0), (False, False, 0), (False, False, 1)]
    assert (run / "learner.out").read_text() == "launch 0\nlaunch 1\n"
    event = json.loads((run / "runtime_restarts.jsonl").read_text())
    assert event == dict(t=6000, process="learner", code=7)


def test_main_fails_explicitly_when_learner_has_no_checkpoint(tmp_path, monkeypatch):
    run = tmp_path / "run"
    game, processes, _ = mocked_main(monkeypatch, run, False)
    with pytest.raises(RuntimeError, match="learner exited with code 7"):
        runtime.main(run, adapter=game, teacher=False)
    assert len(processes) == 1 and game.resets == 0 and game.closed


def test_spawn_appends_existing_run_logs(tmp_path, monkeypatch):
    path = tmp_path / "learner.out"
    path.write_text("original crash\n")

    def popen(args, cwd, stdout, stderr):
        stdout.write("recovered\n")
        return object()

    monkeypatch.setattr(runtime.subprocess, "Popen", popen)
    _, log = runtime.spawn(tmp_path, "learner", ["-m", "couch.runtime.learner", str(tmp_path)])
    log.close()
    assert path.read_text() == "original crash\nrecovered\n"


def test_live_entrypoints_preserve_existing_replay_before_initialization(tmp_path, monkeypatch):
    (tmp_path / "replay").mkdir()
    header = tmp_path / "replay" / "header.json"
    header.write_text('{"original": true}')
    monkeypatch.setattr(runtime.torch.cuda, "set_device", lambda dev: pytest.fail("GPU touched before preservation"))
    with pytest.raises(FileExistsError):
        runtime.main(tmp_path)
    with pytest.raises(FileExistsError):
        m5.start(tmp_path)
    assert header.read_text() == '{"original": true}'


@pytest.mark.parametrize("wall_time,expected", [(10800.0, True), (10800.001, False)])
def test_m5_requires_verified_course_transition_and_exact_wall_limit(tmp_path, monkeypatch, wall_time, expected):
    levels, walls = [16, 6, 6, 9, 9], np.array([0, 200, 201, wall_time, wall_time + 0.1])
    data = [m5.TELEM.pack(t, level, 1, 0, 0, 0, 0, 0, 0) for t, level in enumerate(levels)]
    (tmp_path / "telem.bin").write_bytes(b"".join(data))
    walls.tofile(tmp_path / "wall.bin")
    rows = np.zeros(2, TABLES["ledger"])
    rows["kind"], rows["t"] = LEDGER_KIND.index("crossing"), [1, 3]
    jpeg = cv2.imencode(".jpg", np.zeros((240, 320, 3), np.uint8))[1].tobytes()

    class Replay:
        def __len__(self):
            return len(levels)

        def jpeg(self, tick):
            return jpeg

    monkeypatch.setattr(m5.Replay, "open", lambda *args: Replay())
    monkeypatch.setattr(m5.Table, "open", lambda *args: SimpleNamespace(rows=rows))
    monkeypatch.setattr(
        m5.cv2, "VideoWriter", lambda *args: SimpleNamespace(write=lambda image: None, release=lambda: None)
    )
    result = m5.score(tmp_path)
    assert result["painting"]["verified_tick"] == 3 and result["painting"]["wall_s"] == wall_time
    assert result["verified_painting_within_3h"] is expected
    rows[1]["t"] = 2
    result = m5.score(tmp_path)
    assert result["painting"]["telemetry_tick"] == 3 and result["painting"]["verified_tick"] is None
    assert not result["verified_painting_within_3h"]


def test_scored_telemetry_matches_current_frame_after_previous_action_receives(monkeypatch):
    game = object.__new__(m5.Scored)
    game.raw, game.wall, game.started = io.BytesIO(), io.BytesIO(), 100.0
    game.proc = SimpleNamespace(telem=b"old")

    def set_pad(self, action, tap_frames):
        self.proc.telem = b"frame at replay tick"
        return 12

    monkeypatch.setattr(m5.Sm64, "set_pad", set_pad)
    monkeypatch.setattr(m5.time, "monotonic", lambda: 123.0)
    assert game.set_pad([12, 0]) == 12
    assert game.raw.getvalue() == b"frame at replay tick"
    assert np.frombuffer(game.wall.getvalue(), "<f8").tolist() == [23.0]


@pytest.mark.parametrize("level", [6, 9])
def test_m5_keeps_playing_after_painting_until_wall_limit(tmp_path, monkeypatch, level):
    now = [0.0]

    def game(run, seed):
        raw = (run / "telem.bin").open("wb", buffering=0)
        raw.write(b"".join(m5.TELEM.pack(t, level, 1, 0, 0, 0, 0, 0, 0) for t in range(21)))
        return SimpleNamespace(raw=raw, wall=io.BytesIO(), started=0, close=lambda: None)

    def main(run, seed, minutes, adapter, stop, **kwargs):
        assert kwargs["url"] == "http://127.0.0.1:8091"
        actor = SimpleNamespace(t=100, ledger=SimpleNamespace(last=lambda kind: 20))
        assert not stop(actor)
        actor.t = 249
        assert not stop(actor)
        actor.t = 250
        assert not stop(actor)
        now[0] = minutes * 60 - 0.001
        assert not stop(actor)
        now[0] = minutes * 60
        assert stop(actor)
        return {}

    monkeypatch.setattr(m5, "Scored", game)
    monkeypatch.setattr(m5, "main", main)
    monkeypatch.setattr(m5.time, "monotonic", lambda: now[0])
    m5.start(tmp_path, url="http://127.0.0.1:8091")


def test_root_confirmation_clears_pending_restart_and_updates_current_progress():
    actor = object.__new__(Actor)
    actor.long_t, actor.restart_pending = 0, True
    actor.map = SimpleNamespace(root_events_here=np.zeros(3, int))
    actor.verifier = SimpleNamespace(root_followups=lambda rows, source: [dict(kind="root_event", node=2)])
    actor.followups([], 90000, 2)
    assert actor.long_t == 90000 and not actor.restart_pending and actor.map.root_events_here[2] == 1


@pytest.mark.parametrize(
    "now,last_progress,last_restart,issued,expected",
    [
        (53999, 0, -100000, 0, False),
        (54000, 0, -100000, 0, True),
        (90000, 10000, -100000, 9999, False),
        (90000, 10000, 89999, 10000, False),
    ],
)
def test_strategy_restart_requires_full_stuck_interval_fresh_plan_and_cooldown(
    now, last_progress, last_restart, issued, expected
):
    actor = object.__new__(Actor)
    actor.cfg, actor.hz, actor.cal_t = load("sm64"), 10, 0
    actor.long_t, actor.restart_t, actor.restart_pending = last_progress, last_restart, False
    actor.forced, actor.result, actor.lf, actor.v_dis = False, None, np.zeros(16), 0.0
    actor.json_file = lambda name: dict(restart=True, t=issued) if name == "strategy.json" else None
    actor.verifier = SimpleNamespace(
        root_verify=lambda rows, node_at: [],
        damage_labels=lambda rows: [],
        claims=lambda *args: None,
        waiting=lambda t: False,
    )
    actor.manager = SimpleNamespace(
        active=None, kept=None, strategy=lambda *args: False, proposals=lambda *args: False, autonomy=lambda *args: None
    )
    actor.rd = {
        name: SimpleNamespace(new=lambda: [], rows=[])
        for name in ("verify_labels", "macros", "hud_labels", "contracts", "clip_labels")
    }
    actor.ingest(now, 0)
    assert actor.restart_pending is expected
