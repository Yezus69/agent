import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from couch.configs import load
from couch.runtime import learner, publish


def test_learner_logging_retries_transient_reader_lock(tmp_path, monkeypatch):
    target, stop = tmp_path / "learner_stats.json", tmp_path / "STOP"
    target.write_text('{"old": true}')
    trainer = SimpleNamespace(
        cfg=load("sm64"),
        step=7,
        idm_steps=11,
        idm_armed=False,
        idm_count=np.array([200]),
        f_star=0,
        counters=dict(full_updates=7, idm_only_updates=11),
        metrics=dict(loss=0.25),
        approved=SimpleNamespace(sidecar=None, blocked=True, restores=0),
        publish_blob=lambda: None,
    )
    original, calls = publish.os.replace, []

    def transient(src, dst):
        assert Path(dst) == target and json.loads(target.read_text()) == {"old": True}
        assert json.loads(Path(src).read_text())["training_step"] == 7
        calls.append(dst)
        if len(calls) == 1:
            raise PermissionError("simulated Windows reader lock")
        original(src, dst)
        stop.touch()

    monkeypatch.setattr(publish.os, "replace", transient)
    assert learner.run(trainer, tmp_path / "pub", first_update_s=float("inf"), stop_file=stop, t0=time.time()) == 7
    result = json.loads(target.read_text())
    assert len(calls) == 2 and result["loss"] == 0.25 and result["idm_holdout_counts"] == [200]
    assert result["updates"] == 7 and result["idm_updates"] == 11 and "old" not in result
    assert not target.with_suffix(".tmp").exists()
