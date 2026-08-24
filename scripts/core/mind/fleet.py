"""The Mind stack's only boundary to native SM64 environments.

It sends one action per instance, pairs frames with latched telemetry, exposes
savestate capture and restore, and surfaces restarts or transport failures.
MockFleet implements the same interface for emulator-free tests.
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rl import REPO
from rl.ring2 import Ring2Sample

from sm64rl.env.actions import FactoredAction
from sm64rl.env.env_pool import ControllerState
from sm64rl.env.eval_process_factory import (
    EvalSavestateEnvironmentPool,
    EvalSavestateSm64ProcessFactory,
)
from sm64rl.env.process_factory import BootLineageLedger
from sm64rl.env.telemetry import parse_telem_v1


@dataclass(frozen=True, slots=True)
class FleetStep:
    """One env's outcome for one decision."""

    frame: np.ndarray | None      # (240, 320, 3) uint8, read-only, or None
    sample: Ring2Sample           # .valid False when telemetry missed
    restarted: bool               # fresh console booted in this slot


class _Tap:
    """Per-instance telemetry latch (the ge stack's Tap, kept local)."""

    def __init__(self) -> None:
        self._pending: dict[int, object] = {}

    def __call__(self, instance_id: int, boot_lineage_id, payload: bytes) -> None:
        self._pending[instance_id] = parse_telem_v1(payload)

    def drain(self) -> dict[int, object]:
        pending, self._pending = self._pending, {}
        return pending


class Sm64Fleet:
    """N native SM64 instances behind the deployment contract's boundary."""

    def __init__(self, out: Path, size: int, connect_timeout_s: float = 60.0,
                 transport_watchdog_s: float = 20.0,
                 show_window: bool = False, log=print) -> None:
        if not isinstance(show_window, bool):
            raise TypeError("show_window must be a bool")
        root = Path(out) / "env" / time.strftime("%Y%m%d-%H%M%S")
        root.mkdir(parents=True, exist_ok=True)
        self.size = int(size)
        self._tap = _Tap()
        factory = EvalSavestateSm64ProcessFactory(
            REPO, connect_timeout_seconds=float(connect_timeout_s),
            visible_instance_id=0 if show_window else None)
        artifact = factory.artifact
        self.native_identity = {
            "platform": sys.platform,
            "artifact_sha256": artifact.sha256,
            "renderer": artifact.renderer,
            "rt_protocol": artifact.rt_protocol,
            "telemetry": artifact.telemetry,
        }
        if factory.launcher_sha256 is not None:
            self.native_identity["launcher_sha256"] = factory.launcher_sha256
        ledger = BootLineageLedger(root / "boot-lineages.jsonl")
        self._pool = EvalSavestateEnvironmentPool.for_size(
            root / "instances", size=self.size, process_factory=factory,
            lineage_factory=ledger.mint,
            receive_timeout_seconds=float(transport_watchdog_s),
            sealed_telemetry_callback=self._tap)
        watched = "; showing instance 0" if show_window else ""
        log(f"fleet: booting {self.size} instances under {root}{watched}")
        started = time.time()
        self._pool.start()
        log(f"fleet: up in {time.time() - started:.1f} s")

    def step(self, actions: list[FactoredAction]) -> list[FleetStep]:
        if len(actions) != self.size:
            raise ValueError(f"need {self.size} actions, got {len(actions)}")
        controls = [ControllerState.from_factored_action(a.as_dict())
                    for a in actions]
        results = self._pool.step(controls)
        telem = self._tap.drain()
        steps: list[FleetStep] = []
        for i, result in enumerate(results):
            parsed = telem.get(i)
            has_frame = result.loss_mask == 1.0 and result.pixels is not None
            steps.append(FleetStep(
                frame=result.pixels if has_frame else None,
                sample=(Ring2Sample.from_telem_v1(parsed)
                        if parsed is not None else Ring2Sample.missing()),
                restarted=bool(getattr(result, "restarted", False))))
        return steps

    # -- savestates (between steps only; failures halt the fleet) --------
    def capture(self, env: int) -> bytes:
        return self._pool.capture_slot(int(env))

    def restore(self, env: int, payload: bytes) -> None:
        self._pool.restore_slot(int(env), payload)

    def close(self) -> None:
        self._pool.close()


__all__ = ["FleetStep", "Sm64Fleet"]
