import json

import pytest

from couch.tests.test_live_integration import mocked_main, runtime


def test_failure_final_prevents_restart_and_preserves_partial_state(tmp_path, monkeypatch):
    run = tmp_path / "run"
    game, processes, checks = mocked_main(monkeypatch, run, True)
    saved = run / "checkpoints/final-partial.pt"
    saved.write_bytes(b"retained partial optimizer state for deliberate recovery")
    final = dict(file=saved.name, clean_exit=False, error=dict(type="OSError", message="optimizer failure"))
    (run / "checkpoints/final.json").write_text(json.dumps(final))
    with pytest.raises(RuntimeError, match="learner exited with code 7"):
        runtime.main(run, adapter=game, teacher=False)
    assert len(processes) == 1 and checks == [] and game.closed and game.resets == 0
    assert (run / "STOP").exists() and (run / "pub/STOP").exists()
    assert not (run / "runtime_restarts.jsonl").exists()
    assert saved.read_bytes() == b"retained partial optimizer state for deliberate recovery"
    assert json.loads((run / "checkpoints/final.json").read_text()) == final


@pytest.mark.parametrize("final", [dict(clean_exit=True), dict(step=20)])
def test_clean_or_legacy_final_preserves_existing_restart(tmp_path, monkeypatch, final):
    run = tmp_path / "run"
    game, processes, checks = mocked_main(monkeypatch, run, True)
    (run / "checkpoints/final.json").write_text(json.dumps(final))
    runtime.main(run, adapter=game, teacher=False)
    assert len(processes) == 2 and checks[0] == (False, False, 0)
    assert json.loads((run / "runtime_restarts.jsonl").read_text())["code"] == 7
