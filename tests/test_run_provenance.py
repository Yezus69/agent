"""A live learner must not inherit checkpoints made before the pixel-only boundary."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent.life import Life, LifeConfig, RUN_PROVENANCE  # noqa: E402
from agent.mock_env import MockFleet, MockMind  # noqa: E402
from agent.run import cmd_live  # noqa: E402


@pytest.mark.parametrize("artifact", ["pilot.pt", "state.json", "atlas/atlas.npz", "routes/routes.npz",
                                     "experiments.npz", "cortex/notebook.md", "visible/navigator.json"])
def test_unmarked_learning_state_is_refused_before_loading_without_modification(tmp_path, monkeypatch, artifact):
    path = tmp_path / artifact
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"legacy learning evidence")
    before = {str(p.relative_to(tmp_path)): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}

    def forbidden(*args, **kwargs):
        pytest.fail("legacy checkpoint was read by the learner")

    monkeypatch.setattr(torch, "load", forbidden)
    with pytest.raises(RuntimeError, match="fresh output directory"):
        Life(None, None, tmp_path, None)
    after = {str(p.relative_to(tmp_path)): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    assert before == after


def test_live_entry_checks_provenance_before_starting_game_or_model(tmp_path):
    (tmp_path / "pilot.pt").write_bytes(b"legacy")
    # Missing CLI fields are deliberate: the output check must happen first.
    with pytest.raises(RuntimeError, match="fresh output directory"):
        cmd_live(SimpleNamespace(out=tmp_path))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["pilot.pt"]


def test_unknown_provenance_is_not_overwritten(tmp_path):
    marker = tmp_path / "run_provenance.json"
    marker.write_text('{"version": 0}', encoding="utf-8")
    with pytest.raises(RuntimeError, match="fresh output directory"):
        Life.prepare_output(tmp_path)
    assert marker.read_text(encoding="utf-8") == '{"version": 0}'


def test_current_checkpoint_preserves_provenance_and_resumes_learning(tmp_path):
    fleet = MockFleet(1)
    eyes = SimpleNamespace(dim=12)
    cfg = LifeConfig(ring_steps=8, window_len=4, reservoir_windows=1, valued_windows=1)
    life = resumed = None
    try:
        life = Life(fleet, eyes, tmp_path, torch.device("cpu"), mind=MockMind(log=lambda m: None), cfg=cfg, log=lambda message: None)
        life.learner.updates = 37
        life.navigator.servo.n = 41
        life.navigator.arms["pilot"]["goals"] = 5
        with torch.no_grad():
            next(life.pilot.parameters()).fill_(0.125)
        life.checkpoint()
        assert json.loads((tmp_path / "run_provenance.json").read_text()) == RUN_PROVENANCE
        assert json.loads((tmp_path / "state.json").read_text())["run_provenance"] == RUN_PROVENANCE
        resumed = Life(fleet, eyes, tmp_path, torch.device("cpu"), mind=MockMind(log=lambda m: None), cfg=cfg, log=lambda message: None)
        assert resumed.learner.updates == 37
        assert resumed.navigator.servo.n == 41 and resumed.navigator.arms["pilot"]["goals"] == 5
        assert torch.all(next(resumed.pilot.parameters()) == 0.125)
    finally:
        for instance in (life, resumed):
            if instance is not None:
                instance.scoreboard.f.close()
                instance.navigator.pool.shutdown(wait=False)
        fleet.close()
