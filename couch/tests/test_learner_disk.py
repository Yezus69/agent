import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from couch.configs import load
from couch.runtime import learner
from couch.runtime.checkpoint import read
from couch.tests.test_checkpoint_failure import main_fixture


def test_low_disk_requests_stop_before_any_learning_or_publication(tmp_path, monkeypatch):
    cfg = load("sm64")
    cfg["runtime"]["minimum_free_bytes"] = 2048
    pub = tmp_path / "pub"
    pub.mkdir()
    trainer = SimpleNamespace(cfg=cfg, step=71)
    usage = []

    def disk(path):
        usage.append(Path(path))
        return SimpleNamespace(free=1024)

    monkeypatch.setattr(learner.shutil, "disk_usage", disk)
    monkeypatch.setattr(learner, "ready", lambda *args: pytest.fail("sampled before disk stop"))
    monkeypatch.setattr(learner, "write_blob", lambda *args: pytest.fail("published before disk stop"))
    assert learner.run(trainer, pub, t0=time.time() - 80) == 71
    assert usage == [tmp_path] and (pub / "STOP").exists() and (tmp_path / "STOP").exists()
    event = read(tmp_path / "resource_stop.json")
    assert event["free_bytes"] == 1024 and event["minimum_free_bytes"] == 2048
    assert event["training_step"] == 71 and event["reason"] == "minimum_free_bytes"
    assert not (tmp_path / "learner_stats.json").exists()


@pytest.mark.parametrize("free", [2048, 8192, None])
def test_sufficient_or_disabled_disk_gate_preserves_iteration(tmp_path, monkeypatch, free):
    cfg = load("sm64")
    cfg["runtime"]["minimum_free_bytes"] = 0 if free is None else 2048
    pub, stop = tmp_path / "pub", tmp_path / "custom_stop"
    pub.mkdir()
    calls = []
    trainer = SimpleNamespace(
        cfg=cfg,
        replay=[],
        lc=cfg["learn"],
        step=71,
        metrics={},
        counters=dict(full_updates=0, idm_only_updates=0),
        idm_steps=11,
        idm_armed=False,
        idm_count=np.array([1]),
        f_star=0,
        approved=SimpleNamespace(sidecar=dict(step=71), blocked=False, restores=0),
    )

    def update():
        calls.append("update")
        trainer.step += 1
        trainer.counters["full_updates"] += 1
        return {}

    def publish(*args):
        calls.append("publish")
        stop.touch()
        return 1

    def disk(path):
        assert free is not None
        calls.append("disk")
        return SimpleNamespace(free=free)

    trainer.update = update
    trainer.publish_blob = lambda: (None, dict(step=71))
    monkeypatch.setattr(learner, "ready", lambda *args: True)
    monkeypatch.setattr(learner, "write_blob", publish)
    monkeypatch.setattr(learner.shutil, "disk_usage", disk)
    assert learner.run(trainer, pub, t0=time.time(), stop_file=stop) == 72
    assert calls == (["disk"] if free is not None else []) + ["update", "publish"]
    assert not (tmp_path / "resource_stop.json").exists()
    assert read(tmp_path / "learner_stats.json")["training_step"] == 72


def test_low_disk_main_releases_reserve_and_finalizes_without_update(tmp_path, monkeypatch):
    trainer, _, calls = main_fixture(tmp_path, monkeypatch)
    trainer.cfg["runtime"]["minimum_free_bytes"] = 2048
    (tmp_path / "pub").mkdir()
    monkeypatch.setattr(learner.shutil, "disk_usage", lambda path: SimpleNamespace(free=1024))
    learner.main(tmp_path)
    meta = read(tmp_path / "checkpoints/final.json")
    assert calls == [20] and trainer.step == 20
    assert meta["step"] == 20 and meta["approved_step"] == 20 and meta["clean_exit"]
    assert meta["reserve_released_bytes"] == 16384
    assert (tmp_path / "pub/STOP").exists() and (tmp_path / "STOP").exists()
    assert not (tmp_path / "checkpoints/final.reserve").exists()
