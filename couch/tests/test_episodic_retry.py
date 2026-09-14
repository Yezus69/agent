from types import SimpleNamespace

import numpy as np
import pytest

from couch.memory.replay import LEDGER_KIND
from couch.runtime.episodic_retry import EpisodicRetry


def row(kind, t, **kw):
    return dict(kind=LEDGER_KIND.index(kind), t=t, **kw)


def gate():
    return EpisodicRetry(dict(retry_after_lost_s=120), 10, 1500)


def test_disabled_default_and_postprobe_boundary():
    assert not EpisodicRetry({}, 10, 1500).step(1000000, False, [])
    retry = gate()
    assert not retry.step(1499, False, [])
    assert not retry.step(4499, False, [])
    assert retry.step(4500, False, [])


def test_visible_target_rearms_continuous_absence():
    retry = gate()
    assert not retry.step(4499, True, [])
    assert not retry.step(5698, False, [])
    assert retry.step(5699, False, [])


@pytest.mark.parametrize("kind", ["completion", "root_event", "crossing"])
def test_confirmed_progress_protects_for_full_interval(kind):
    retry = gate()
    rows = [row(kind, 4400, success=2, soft=0)]
    assert not retry.step(4500, False, rows)
    assert not retry.step(7399, False, rows)
    assert retry.step(7400, False, rows)


@pytest.mark.parametrize("success,soft", [(1, 0), (2, 1)])
def test_frontier_and_soft_completion_do_not_prevent_practice(success, soft):
    assert gate().step(4500, False, [row("completion", 4499, success=success, soft=soft)])


def test_reset_boundary_and_old_delayed_labels():
    retry = gate()
    rows = [row("reset", 4000), row("completion", 3900, success=2, soft=0)]
    assert not retry.step(4500, False, rows)
    assert retry.epoch == retry.progress_t == retry.visible_t == 4000
    assert not retry.step(6999, False, rows)
    assert retry.step(7000, False, rows)


def test_main_retry_preserves_student_encoder_replay_and_worker_lifetime(monkeypatch, tmp_path):
    import couch.runtime.main as main

    calls = dict(student=0, encoder=0, actor=0, replay=0, reset=0, worker=0)
    cfg = dict(
        runtime=dict(tick_hz=1, actor_device="cpu", reset_after_probe=True, retry_after_lost_s=120),
        student={},
        perception=dict(idm=dict(hidden=0)),
    )
    monkeypatch.setattr(main, "load", lambda *_: cfg)
    monkeypatch.setattr(main, "recover_embedding", lambda *_: None)
    monkeypatch.setattr(main.torch.cuda, "set_device", lambda *_: None)
    monkeypatch.setattr(main, "coldstart", lambda *_: np.zeros((150, 15), np.int16))

    class Student:
        def __init__(self, *_):
            calls["student"] += 1
            self.weights = object()

        def to(self, *_):
            return self

        def eval(self):
            return self

    class Encoder:
        P = R = C = 1

        def __init__(self, *_):
            calls["encoder"] += 1
            self.pca = object()

    class Replay:
        def __init__(self, *_):
            calls["replay"] += 1

        def __len__(self):
            return 751

    class Actor:
        def __init__(self, *args):
            calls["actor"] += 1
            self.student, self.encoder, self.replay = args[3], args[2], args[4]
            self.t, self.restart_pending = 0, False
            self.ledger = SimpleNamespace(rows=[])
            self.identities = (self.student.weights, self.encoder.pca, self.replay)

        def tracked_box(self):
            return None

        def reset_event(self):
            self.ledger.rows.append(row("reset", self.t))
            assert (self.student.weights, self.encoder.pca, self.replay) == self.identities

        def run(self, _n, _paced, stopped):
            for self.t in (149, 150, 449, 450, 749, 750):
                assert not stopped()
            return {}

        def close(self):
            pass

        def stats(self):
            return {}

    def reset():
        calls["reset"] += 1

    def spawn(run, name, _args):
        calls["worker"] += 1
        process = SimpleNamespace(returncode=None, poll=lambda: None)
        process.wait = lambda **_: setattr(process, "returncode", 0)
        return process, (run / (name + ".out")).open("a")

    monkeypatch.setattr(main, "Student", Student)
    monkeypatch.setattr(main, "Encoder", Encoder)
    monkeypatch.setattr(main, "Replay", Replay)
    monkeypatch.setattr(main, "Actor", Actor)
    monkeypatch.setattr(main, "spawn", spawn)
    monkeypatch.setattr(main, "Assessor", lambda: None)
    main.main(
        tmp_path, minutes=20, teacher=True, learner=True, adapter=SimpleNamespace(reset=reset, close=lambda: None)
    )
    assert calls == dict(student=1, encoder=1, actor=1, replay=1, reset=3, worker=2)
    assert [
        int(line.split('"t": ')[1].split(",")[0])
        for line in (tmp_path / "runtime_retries.jsonl").read_text().splitlines()
    ] == [450, 750]
