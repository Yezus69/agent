from pathlib import Path

import pytest
import yaml

from couch.adapter.sm64_process import Sm64BridgeError, Sm64Process

STRICT = frozenset({"ACTFRAME", "QUIT"})


def strict_process(tmp_path):
    return Sm64Process(
        tmp_path,
        executable=tmp_path / "strict.exe",
        allowed_commands=STRICT,
        strict_pixels=True,
        exclusive=False,
        environment_seed=7,
        telemetry=False,
        connect_timeout=1.0,
    )


def test_strict_process_refuses_state_commands_before_any_byte(tmp_path, monkeypatch):
    monkeypatch.setattr(Sm64Process, "start", lambda self: None)
    proc = strict_process(tmp_path)
    proc.start()
    for command in ("SAVEB", "LOADB 1", "OBS", "STEP 0 0 0 3", "RENDER 0", "WARP 9 1 1", "FRAME", "RTSTART"):
        with pytest.raises(Sm64BridgeError, match="capability policy"):
            proc._send(command)
    with pytest.raises(Sm64BridgeError, match="capability policy"):
        proc.load_blob(b"state")
    assert proc.command_counts == {}


def test_boot_record_is_controller_only():
    record = yaml.safe_load((Path(__file__).resolve().parents[1] / "adapter" / "sm64_boot.yaml").read_text())
    assert record["tick_hz"] == 30
    for step in record["steps"]:
        assert set(step) == {"phase", "action", "repeat"}
        assert set(step["action"]) == {"stick", "buttons", "chunk_len"}
        assert step["action"]["stick"] == [0.0, 0.0]
