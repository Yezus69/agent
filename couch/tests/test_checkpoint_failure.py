import copy
import errno
from concurrent.futures import Future

import pytest
import torch

from couch.configs import load
from couch.runtime import checkpoint, learner, rehearsal
from couch.runtime.checkpoint import Checkpoints, read
from couch.tests.test_checkpoint import Training


def advanced():
    trainer = Training()
    trainer.opt.zero_grad()
    (trainer.student(torch.ones(1, 2)).sum() + trainer.assessor(torch.ones(1, 2)).sum()).backward()
    trainer.opt.step()
    trainer.step = 21
    trainer.counters["full_updates"] = 21
    return trainer


def config():
    cfg = load("sm64")
    cfg["runtime"]["checkpoint_reserve_bytes"] = 16384
    cfg["runtime"]["learner_device"] = "cpu"
    cfg["perception"]["idm"]["cold_start_until_s"] = 0
    return cfg


def test_reserve_is_written_then_released_before_full_error_checkpoint(tmp_path, monkeypatch):
    trainer, cfg = advanced(), config()
    cp = Checkpoints(tmp_path, cfg)
    reserve = cp.reserve
    assert reserve.stat().st_size == 16384 and len(set(reserve.read_bytes())) > 200
    original = cp.save

    def save(payload, meta, mark):
        assert not reserve.exists()
        return original(payload, meta, mark)

    monkeypatch.setattr(cp, "save", save)
    error = OSError(errno.ENOSPC, "publication disk full")
    try:
        meta = cp.finalize(trainer, 301, 3001, error=error)
        saved = torch.load(cp.root / meta["file"], weights_only=False)
        assert not meta["clean_exit"] and meta["error"]["errno"] == errno.ENOSPC
        assert meta["reserve_released_bytes"] == 16384
        assert saved["state"]["step"] == 21 and saved["approved"]["state"]["step"] == 20
        assert saved["finalization"] == meta
        fresh = Training()
        cp.restore(fresh)
        assert torch.equal(fresh.student.weight, trainer.student.weight)
        for key, values in trainer.opt.state_dict()["state"].items():
            for name, value in values.items():
                assert torch.equal(value, fresh.opt.state_dict()["state"][key][name])
        assert fresh.approved.sidecar["step"] == 20
    finally:
        cp.close()


@pytest.mark.parametrize("original_error", [False, True])
def test_pending_snapshot_failure_cannot_prevent_latest_save(tmp_path, original_error):
    trainer, cp = advanced(), Checkpoints(tmp_path, config())
    pending = OSError(errno.ENOSPC, "async snapshot failed")
    cp.pending = Future()
    cp.pending.set_exception(pending)
    original = ValueError("original loop failure") if original_error else None
    try:
        if original is None:
            with pytest.raises(OSError) as raised:
                cp.finalize(trainer, 301, 3001)
            assert raised.value is pending
        else:
            cp.finalize(trainer, 301, 3001, error=original)
        meta = read(cp.root / "final.json")
        saved = torch.load(cp.root / meta["file"], weights_only=False)
        assert meta["pending_error"]["message"] == str(pending)
        assert not meta["clean_exit"] and saved["state"]["step"] == 21
        assert cp.pending is None and saved["approved"]["state"]["step"] == 20
        assert (meta["error"] is not None) == original_error
    finally:
        cp.close()


def main_fixture(tmp_path, monkeypatch):
    cfg, trainer = config(), Training()
    trainer.cfg, trainer.lc, trainer.metrics, trainer.replay = cfg, cfg["learn"], {}, list(range(100))
    trainer.publish_blob = trainer.approved.publish
    calls = []
    original = OSError(errno.ENOSPC, "injected write_blob failure")
    (tmp_path / "replay").mkdir()
    (tmp_path / "replay/ledger_layout.json").touch()

    def update():
        trainer.opt.zero_grad()
        trainer.student(torch.ones(1, 2)).sum().backward()
        trainer.opt.step()
        trainer.step += 1
        trainer.counters["full_updates"] += 1
        return {}

    def publish(*args):
        calls.append(trainer.step)
        if len(calls) > 1:
            raise original
        return 1

    trainer.update = update
    monkeypatch.setattr(learner, "load", lambda *args: cfg)
    monkeypatch.setattr(learner.torch.cuda, "set_device", lambda dev: None)
    monkeypatch.setattr(learner.Replay, "open", lambda *args: trainer.replay)
    monkeypatch.setattr(learner, "Student", lambda *args: trainer.student)
    monkeypatch.setattr(learner, "Assessor", lambda: trainer.assessor)
    monkeypatch.setattr(learner, "Trainer", lambda *args: trainer)
    monkeypatch.setattr(learner, "providers", lambda *args: {})
    monkeypatch.setattr(learner.initial, "learner", lambda *args: True)
    monkeypatch.setattr(rehearsal, "install", lambda *args: None)
    monkeypatch.setattr(learner, "ready", lambda *args: True)
    monkeypatch.setattr(learner, "write_blob", publish)
    return trainer, original, calls


def test_main_publication_exception_saves_updated_optimizer_and_preserves_error(tmp_path, monkeypatch):
    trainer, original, calls = main_fixture(tmp_path, monkeypatch)
    expected_approved = copy.deepcopy(trainer.approved.state)
    with pytest.raises(OSError) as raised:
        learner.main(tmp_path)
    assert raised.value is original and calls == [20, 21]
    meta = read(tmp_path / "checkpoints/final.json")
    saved = torch.load(tmp_path / "checkpoints" / meta["file"], weights_only=False)
    assert meta["step"] == 21 and meta["approved_step"] == 20 and not meta["clean_exit"]
    assert meta["error"]["errno"] == errno.ENOSPC
    assert saved["state"]["step"] == 21 and saved["counters"]["full_updates"] == 21
    for key, values in trainer.opt.state_dict()["state"].items():
        for name, value in values.items():
            assert torch.equal(value, saved["state"]["opt"]["state"][key][name])
    assert torch.equal(saved["approved"]["state"]["student"]["weight"], expected_approved["student"]["weight"])
    assert not (tmp_path / "checkpoints/final.reserve").exists()


@pytest.mark.parametrize("secondary", ["save", "close", "both"])
def test_secondary_cleanup_failure_does_not_replace_publication_error(tmp_path, monkeypatch, capsys, secondary):
    trainer, original, calls = main_fixture(tmp_path, monkeypatch)
    closed = []
    close = Checkpoints.close

    def fail_save(*args, **kwargs):
        raise RuntimeError("secondary final save error")

    def finish(self):
        close(self)
        closed.append(True)
        if secondary in ("close", "both"):
            raise RuntimeError("secondary close error")

    if secondary in ("save", "both"):
        monkeypatch.setattr(Checkpoints, "finalize", fail_save)
    monkeypatch.setattr(Checkpoints, "close", finish)
    with pytest.raises(OSError) as raised:
        learner.main(tmp_path)
    assert raised.value is original and closed == [True]
    stderr = capsys.readouterr().err
    assert "secondary" in stderr


def test_failed_reserve_allocation_removes_only_its_new_file(tmp_path, monkeypatch):
    unrelated = tmp_path / "retained.pt"
    unrelated.write_bytes(b"retained learning")
    monkeypatch.setattr(
        checkpoint.os, "urandom", lambda n: (_ for _ in ()).throw(OSError(errno.ENOSPC, "reserve full"))
    )
    with pytest.raises(OSError, match="reserve full"):
        Checkpoints(tmp_path, config())
    assert not (tmp_path / "checkpoints/final.reserve").exists()
    assert unrelated.read_bytes() == b"retained learning"


def test_unexpected_existing_reserve_is_not_removed(tmp_path):
    root = tmp_path / "checkpoints"
    root.mkdir()
    reserve = root / "final.reserve"
    reserve.write_bytes(b"unexpected contents")
    with pytest.raises(ValueError, match="ownership"):
        Checkpoints(tmp_path, config())
    assert reserve.read_bytes() == b"unexpected contents"
