"""Continuous-life adapter contract: controller-only commands and fatal disconnects."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from agent.actions import N_HEADS  # noqa: E402
from agent.sm64_env import DEFAULT_BOOT, Sm64Fleet, _Instance  # noqa: E402
from sm64rl.backend2 import Sm64BridgeError, Sm64Process  # noqa: E402


def test_native_instance_rejects_state_commands_before_transport(tmp_path, monkeypatch):
    monkeypatch.setattr(Sm64Process, "start", lambda self: None)
    fleet = SimpleNamespace(run_dir=tmp_path, executable=tmp_path / "strict.exe", show_window=False,
                            connect_timeout=1.0, seed=0)
    inst = _Instance(fleet, 0, (240, 90))
    inst.start()
    try:
        assert inst.proc.strict_pixels
        for command in ("SAVEB", "LOADB 1", "OBS", "STEP 0 0 0 3", "RENDER 0", "WARP 9 1 1"):
            with pytest.raises(Sm64BridgeError, match="capability policy"):
                inst.proc._send(command)
        with pytest.raises(Sm64BridgeError, match="capability policy"):
            inst.proc.load_blob(b"state")
        assert inst.proc.command_counts == {}
    finally:
        inst.close()


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("failure_phase", ["send", "recv"])
def test_disconnect_ends_the_fleet_without_restarting(asynchronous, failure_phase):
    class Connection:
        def __init__(self, failing):
            self.failing = failing
            self.closed = 0

        def send(self, *action):
            if self.failing and failure_phase == "send":
                raise OSError("controller connection lost")

        def recv(self):
            if self.failing and failure_phase == "recv":
                raise OSError("frame connection lost")

        def start(self):
            pytest.fail("a failed life must not be restarted")

        def close(self):
            self.closed += 1

    fleet = Sm64Fleet.__new__(Sm64Fleet)
    fleet.n, fleet.fpd, fleet.steps = 2, 3, 0
    fleet.inst = [Connection(False), Connection(True)]
    fleet._pool = ThreadPoolExecutor(max_workers=2)
    fleet._lease = SimpleNamespace(close=lambda: None)
    actions = np.zeros((2, N_HEADS), dtype=np.int64)
    with pytest.raises(RuntimeError, match="continuous life interrupted") as failure:
        if asynchronous:
            fleet.step_async(actions)
            fleet.step_wait()
        else:
            fleet.step(actions)
    assert isinstance(failure.value.__cause__, OSError)
    assert fleet.steps == 0
    assert [inst.closed for inst in fleet.inst] == [1, 1]


def test_boot_does_not_consult_telemetry():
    class Controller:
        calls = 0

        @property
        def last_measure(self):
            pytest.fail("boot must not branch on hidden state")

        def act(self, sx, sy, buttons, repeat):
            assert sx == sy == 0  # menu setup contains no gameplay route
            self.calls += 1

    fleet = Sm64Fleet.__new__(Sm64Fleet)
    fleet.boot_record = DEFAULT_BOOT
    controller = Controller()
    fleet._boot_one(controller)
    assert controller.calls > 0
