"""Shared fleet plumbing: babble, telemetry tap, pool boot, GPU pick.

Extracted from the retired stage1_goal_smoke.py so every live script has one
home for the measured-good pieces. Telemetry stays shadow-only: TelemetryTap
records, scorers read after the fact; nothing here feeds a decision.
"""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from sm64rl.env.actions import FactoredAction  # noqa: E402
from sm64rl.env.env_pool import ControllerState  # noqa: E402
from sm64rl.env.eval_process_factory import (  # noqa: E402
    EvalSavestateEnvironmentPool,
    EvalSavestateSm64ProcessFactory,
)
from sm64rl.env.process_factory import BootLineageLedger  # noqa: E402
from sm64rl.env.telemetry import parse_telem_v1  # noqa: E402

N_SLOTS = 8
CONNECT_TIMEOUT_SECONDS = 30.0
TRANSPORT_WATCHDOG_SECONDS = 10.0
NEUTRAL = ControllerState(0, 0, 0)


def log(tag: str, message: str) -> None:
    print(f"[{tag} {time.strftime('%H:%M:%S')}] {message}", flush=True)


class ArmBBabble:
    """Distribution replica of the arm-B babble draw (clears menus reliably;
    543/544 campaign lineages reached the grounds under it).

    Stick uniform 25-way; A/B/Z hold-sampled at 0.30/0.30/0.15 with 6..30
    native-frame holds consuming 3 per decision; Start 0.02; C 60% neutral
    else uniform.
    """

    def __init__(self, seed: int) -> None:
        self.rng = np.random.Generator(np.random.PCG64(seed))
        self.hold = {"a": 0, "b": 0, "z": 0}
        self.probability = {"a": 0.30, "b": 0.30, "z": 0.15}

    def _button(self, name: str) -> bool:
        if self.hold[name] > 0:
            self.hold[name] = max(0, self.hold[name] - 3)
            return True
        if self.rng.random() < self.probability[name]:
            self.hold[name] = int(self.rng.integers(6, 31)) - 3
            return True
        return False

    def draw(self) -> FactoredAction:
        stick = int(self.rng.integers(0, 25))
        a = self._button("a")
        b = self._button("b")
        z = self._button("z")
        start = bool(self.rng.random() < 0.02)
        c_uniform = self.rng.random()
        c_index = 0 if c_uniform < 0.6 else 1 + min(int((c_uniform - 0.6) / 0.1), 3)
        return FactoredAction(
            stick_index=stick, a=a, b=b, z=z, start=start, c_index=c_index
        )


class TelemetryTap:
    """Sealed-telemetry callback; shadow scoring only, never a decision input."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pending: list[tuple[int, str, object]] = []

    def __call__(self, instance_id: int, boot_lineage_id: object, payload: bytes) -> None:
        parsed = parse_telem_v1(payload)
        with self._lock:
            self._pending.append((instance_id, str(boot_lineage_id), parsed))

    def drain(self) -> dict[int, object]:
        with self._lock:
            pending = self._pending
            self._pending = []
        return {instance_id: parsed for instance_id, _, parsed in pending}


def telemetry_row(parsed: object) -> dict[str, object]:
    return {
        "frame_idx": parsed.native_frame_idx,
        "level": parsed.level_id,
        "area": parsed.area_id,
        "mario": [float(parsed.mario_x), float(parsed.mario_y), float(parsed.mario_z)],
        "paused": parsed.is_paused,
        "death": parsed.is_death_anim,
        "stars": parsed.star_count,
    }


def boot_pool(root: Path, tap: TelemetryTap) -> EvalSavestateEnvironmentPool:
    factory = EvalSavestateSm64ProcessFactory(
        REPO, connect_timeout_seconds=CONNECT_TIMEOUT_SECONDS
    )
    ledger = BootLineageLedger(root / "boot-lineages.jsonl")
    return EvalSavestateEnvironmentPool(
        root / "instances",
        process_factory=factory,
        lineage_factory=ledger.mint,
        receive_timeout_seconds=TRANSPORT_WATCHDOG_SECONDS,
        sealed_telemetry_callback=tap,
    )


def pick_4090(exclude_ordinal: int | None = None) -> str:
    """CUDA device string for a 4090 chosen by NAME (2080 Ti is monitor-only).

    Prefers the 4090 with the most free memory so the torch side lands away
    from whichever 4090 llama-server occupies.
    """
    import torch

    best: tuple[int, int] | None = None  # (free_bytes, ordinal)
    for ordinal in range(torch.cuda.device_count()):
        if ordinal == exclude_ordinal:
            continue
        if "4090" not in torch.cuda.get_device_name(ordinal):
            continue
        free, _total = torch.cuda.mem_get_info(ordinal)
        if best is None or free > best[0]:
            best = (free, ordinal)
    if best is None:
        raise RuntimeError("no RTX 4090 visible to torch")
    return f"cuda:{best[1]}"


def _kill_survivors() -> None:
    """WMI-terminate surviving native game processes (do-not-relearn
    kill discipline: TaskStop/kill does not kill bash trees). Moved
    here from lane.py at the 2026-08-08 Phase-1 cleanup."""
    if not sys.platform.startswith("win"):
        # POSIX children are terminated directly by Sm64Process.close(); WMI
        # exists only for the detached MSYS2 process trees on Windows.
        return

    import subprocess

    ps = ("Get-CimInstance Win32_Process | "
          "Where-Object { $_.Name -match 'sm64' -and "
          "$_.Name -notmatch 'python' } | "
          "ForEach-Object { $_ | Invoke-CimMethod -MethodName Terminate "
          "| Out-Null; $_.ProcessId }")
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps],
            capture_output=True, text=True, timeout=30)
        pids = [x for x in out.stdout.split() if x.strip()]
        if pids:
            log("harness", f"WMI-terminated survivors: {pids}")
    except Exception as err:
        log("harness", f"survivor sweep failed: {err}")
