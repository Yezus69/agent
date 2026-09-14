import copy
from threading import Event

import numpy as np
import pytest
import torch

from couch.configs import load
from couch.learn.anchors import Approved
from couch.memory.ledger import row
from couch.memory.replay import GOAL, Replay
from couch.runtime.checkpoint import Checkpoints, Rollback, performance, read, write

CFG = load("sm64")


class Training:
    def __init__(self):
        self.student, self.assessor = torch.nn.Linear(2, 2), torch.nn.Linear(2, 1)
        self.opt = torch.optim.AdamW([*self.student.parameters(), *self.assessor.parameters()])
        (self.student(torch.ones(1, 2)).sum() + self.assessor(torch.ones(1, 2)).sum()).backward()
        self.opt.step()
        self.device, self.step, self.counters, self.batch = torch.device("cpu"), 20, {"full_updates": 20}, None
        self.approved = Approved()
        self.approved.accept(self, None)

    def state_dict(self):
        return dict(
            student=self.student.state_dict(),
            assessor=self.assessor.state_dict(),
            opt=self.opt.state_dict(),
            step=self.step,
        )

    def sidecar(self):
        return dict(step=self.step, w_im=0, lambda_prior=1, w_v=1)

    def load_state_dict(self, state):
        self.student.load_state_dict(state["student"])
        self.assessor.load_state_dict(state["assessor"])
        self.opt.load_state_dict(copy.deepcopy(state["opt"]))
        self.step = state["step"]


def finish(checkpoints):
    checkpoints.pending.result(timeout=10)
    checkpoints.pending = None


def test_checkpoint_saves_approved_state_without_blocking(tmp_path):
    trainer, cp = Training(), Checkpoints(tmp_path, CFG, now=0)
    started, release, save = Event(), Event(), cp.save

    def delayed(*args):
        started.set()
        assert release.wait(10)
        save(*args)

    cp.save = delayed
    expected = copy.deepcopy(trainer.approved.state)
    try:
        assert cp.update(trainer, 299, 2990) is None and cp.pending is None
        cp.update(trainer, 300, 3000)
        assert started.wait(5) and not cp.pending.done()
        with torch.no_grad():
            trainer.student.weight.add_(100)
        trainer.step = 40
        trainer.approved.accept(trainer, None)
        release.set()
        finish(cp)
        meta = read(cp.root / "snapshots.json")[0]
        stored = torch.load(cp.root / meta["file"], weights_only=False)
        assert meta["step"] == stored["sidecar"]["step"] == stored["state"]["step"] == 20
        assert torch.equal(stored["state"]["student"]["weight"], expected["student"]["weight"])
        assert not (cp.root / "checkpoint.json").exists()
    finally:
        release.set()
        cp.close()


def test_checkpoint_crash_restore_and_retention(tmp_path):
    trainer, cp = Training(), Checkpoints(tmp_path, CFG, now=0)
    try:
        for now in range(300, 2401, 300):
            cp.update(trainer, now, now * 10)
            finish(cp)
        snapshots, marker = read(cp.root / "snapshots.json"), read(cp.root / "checkpoint.json")
        assert [s["time"] for s in snapshots] == list(range(600, 2401, 300))
        assert marker["time"] == 2400 and len(list(cp.root.glob("*.pt"))) == 7
        original = torch.load(cp.root / marker["file"], weights_only=False)
        fresh = Training()
        fresh.batch = object()
        assert cp.restore(fresh) == marker and fresh.batch is None and not fresh.approved.blocked
        assert fresh.step == 20 and fresh.counters == trainer.counters
        for name in ("student", "assessor"):
            assert all(
                torch.equal(value, original["state"][name][key])
                for key, value in getattr(fresh, name).state_dict().items()
            )
        for key, state in fresh.opt.state_dict()["state"].items():
            assert all(
                torch.equal(value, original["state"]["opt"]["state"][key][name]) for name, value in state.items()
            )
        assert torch.equal(fresh.approved.blob, original["blob"])
    finally:
        cp.close()


def test_checkpoint_interrupted_marker_keeps_recoverable_snapshot(tmp_path, monkeypatch):
    from couch.runtime import checkpoint

    cp = Checkpoints(tmp_path, CFG, now=0)

    def interrupted(path, value):
        if path.name == "checkpoint.json":
            raise OSError("interrupted checkpoint marker")
        write(path, value)

    monkeypatch.setattr(checkpoint, "write", interrupted)
    try:
        cp.update(Training(), 600, 6000)
        with pytest.raises(OSError, match="interrupted checkpoint marker"):
            cp.pending.result(timeout=10)
        cp.pending = None
        assert read(cp.root / "snapshots.json")[0]["time"] == 600
        assert not (cp.root / "checkpoint.json").exists()
        assert cp.restore(Training())["time"] == 600
    finally:
        cp.close()


def test_rollback_selects_compatible_best_snapshot_and_freezes_publish(tmp_path):
    trainer, cp = Training(), Checkpoints(tmp_path, CFG, now=0)
    baseline = dict(rate=8, types=[0, 1], resets=0, w_im=0, complete=True)
    write(tmp_path / "actor_stats.json", dict(rollback=baseline))
    try:
        for now, rate, w_im in ((300, 100, 1), (600, 8, 0), (900, 4, 0)):
            trainer.approved.sidecar = dict(trainer.approved.sidecar, w_im=w_im)
            write(tmp_path / "actor_stats.json", dict(rollback=dict(baseline, rate=rate)))
            cp.update(trainer, now, now * 10)
            finish(cp)
        monitor = Rollback(tmp_path, CFG)
        assert monitor.observe(900, baseline) is None
        assert monitor.observe(1799, dict(baseline, rate=0)) is None
        request = monitor.observe(1800, dict(baseline, rate=0))
        assert request["time"] == 600 and request["rate"] == 8
        rollback = cp.update(trainer, 1801, 18010)
        assert rollback is not None and not cp.publish_allowed(2699) and cp.publish_allowed(2700)
        finish(cp)
        assert cp.update(trainer, 1802, 18020) is None
        resumed = Checkpoints(tmp_path, CFG, now=1803)
        try:
            assert not resumed.publish_allowed(1803)
            fresh = Training()
            assert resumed.restore(fresh)["time"] == 600
            assert resumed.update(fresh, 1803, 18030) is not None
            finish(resumed)
            assert resumed.update(fresh, 1804, 18040) is None
        finally:
            resumed.close()
    finally:
        cp.close()


@pytest.mark.parametrize("change", [dict(rate=2), dict(types=[0, 2]), dict(resets=1), dict(w_im=1)])
def test_rollback_rejects_rate_or_context_mismatch(tmp_path, change):
    monitor = Rollback(tmp_path, CFG)
    baseline = dict(rate=4, types=[0, 1], resets=0, w_im=0, complete=True)
    monitor.observe(900, baseline)
    candidate = dict(baseline, rate=0) | change
    (monitor.root / "candidate.pt").touch()
    write(monitor.root / "snapshots.json", [dict(candidate, file="candidate.pt", time=1200, rate=4, eligible=True)])
    assert monitor.observe(1800, candidate) is None
    assert not (monitor.root / "rollback.json").exists()


def test_rollback_rate_uses_evidence_and_time_spent_in_goal_types():
    replay = Replay.__new__(Replay)
    replay.goals = np.zeros(7, GOAL)
    replay.goals[1:]["valid"] = 1
    replay.goals["source"] = [0, 0, 1, 2, 0, 0, 0]
    replay.goals["family"][3] = 1
    replay.goals["type"] = [0, 0, 1, 6, 2, 2, 2]
    replay.m = dict(goal_instance_id=np.array([1] * 500 + [2] * 390 + [3, 4, 5, 6] * 2))
    ledger = [row("completion", t=100 + i, instance=i) for i in range(1, 4)]
    ledger += [row("completion", t=110, instance=1, soft=1), row("root_event", t=200), row("reset", t=50)]
    got = performance(replay, ledger, 0, 898, 900, 0)
    assert got == dict(rate=7, types=[0, 1], resets=1, w_im=0, complete=True)
    partial = performance(replay, ledger, 111, 201, 450, 0)
    assert partial["rate"] == 5 and not partial["complete"]


def test_rollback_requires_complete_window_and_actor_snapshot_imagination_match(tmp_path):
    trainer, cp, monitor = Training(), Checkpoints(tmp_path, CFG, now=0), Rollback(tmp_path, CFG)
    baseline = dict(rate=8, types=[0, 1], resets=0, w_im=0, complete=True)
    try:
        for now, extra in ((300, dict(complete=False)), (600, dict(w_im=1)), (900, {})):
            write(tmp_path / "actor_stats.json", dict(rollback=baseline | extra))
            cp.update(trainer, now, now * 10)
            finish(cp)
        assert [s["eligible"] for s in read(cp.root / "snapshots.json")] == [False, False, True]
        assert monitor.observe(300, baseline | dict(complete=False)) is None and monitor.previous is None
        monitor.observe(900, baseline)
        request = monitor.observe(1800, baseline | dict(rate=0))
        assert request["time"] == 900
    finally:
        cp.close()


def test_frozen_publish_snapshots_cannot_claim_the_actors_rate(tmp_path):
    trainer, cp = Training(), Checkpoints(tmp_path, CFG, now=0)
    cp.freeze_until = 900
    baseline = dict(rate=8, types=[0, 1], resets=0, w_im=0, complete=True)
    write(tmp_path / "actor_stats.json", dict(rollback=baseline))
    try:
        for now in (300, 600, 900):
            cp.update(trainer, now, now * 10)
            finish(cp)
        snapshots = read(cp.root / "snapshots.json")
        assert [s["eligible"] for s in snapshots] == [False, False, True]
    finally:
        cp.close()


def test_graceful_final_checkpoint_preserves_latest_optimizer_and_prior_approval(tmp_path):
    trainer, cp = Training(), Checkpoints(tmp_path, CFG, now=0)
    approved = copy.deepcopy(trainer.approved.state)
    trainer.opt.zero_grad()
    (trainer.student(torch.ones(1, 2)).sum() + trainer.assessor(torch.ones(1, 2)).sum()).backward()
    trainer.opt.step()
    trainer.step = 21
    trainer.counters["full_updates"] = 21
    expected = copy.deepcopy(trainer.state_dict())
    try:
        meta = cp.finalize(trainer, 301, 3010)
        assert meta["step"] == 21 and meta["approved_step"] == 20 and meta["final"]
        assert read(cp.root / "checkpoint.json") == read(cp.root / "final.json") == meta
        fresh = Training()
        assert cp.restore(fresh) == meta and fresh.step == 21
        assert fresh.counters["full_updates"] == 21
        assert torch.equal(fresh.student.weight, expected["student"]["weight"])
        assert torch.equal(fresh.approved.state["student"]["weight"], approved["student"]["weight"])
        assert fresh.approved.sidecar["step"] == 20
        for key, values in fresh.opt.state_dict()["state"].items():
            for name, value in values.items():
                assert torch.equal(value, expected["opt"]["state"][key][name])
    finally:
        cp.close()
