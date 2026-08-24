"""Construct the savestate-capable native processes used by the agent fleet."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, cast
from uuid import UUID

from sm64rl.artifacts import (
    TELEMETRY_WIRE_TELEMV1,
    TELEMV1_BYTES,
    NativeArtifact,
    NativeArtifacts,
)
from sm64rl.backend2 import NativeProcessBatchLease, Sm64Process
from sm64rl.env.env_pool import (
    MAX_ENVIRONMENTS,
    EnvironmentPool,
    EnvironmentPoolError,
)
from sm64rl.env.process_factory import derive_native_environment_seed

EVAL_SAVESTATE_ARTIFACT_TAG = "pix"
EVAL_SAVESTATE_ALLOWED_COMMANDS = frozenset(
    {"ACTFRAME", "SAVEB", "LOADB"}
)


class EvalSavestateError(EnvironmentPoolError):
    """The eval-only fleet cannot capture or restore an exact state."""


class EvalSavestateSm64ProcessFactory:
    """Construct hidden ``pix`` processes with only the ruled eval commands."""

    def __init__(
        self,
        repo_root: str | Path,
        *,
        connect_timeout_seconds: float,
        visible_instance_id: int | None = None,
    ) -> None:
        if (
            isinstance(connect_timeout_seconds, bool)
            or not isinstance(connect_timeout_seconds, (int, float))
            or connect_timeout_seconds <= 0
        ):
            raise ValueError("connect_timeout_seconds must be positive")
        if visible_instance_id is not None and (
            isinstance(visible_instance_id, bool)
            or not isinstance(visible_instance_id, int)
            or visible_instance_id < 0
        ):
            raise ValueError("visible_instance_id must be nonnegative or None")
        self.repo_root = Path(repo_root)
        self.visible_instance_id = visible_instance_id
        artifacts = NativeArtifacts.load(self.repo_root / "binaries")
        self.artifact: NativeArtifact = artifacts.require(
            EVAL_SAVESTATE_ARTIFACT_TAG,
            pixels=True,
            savestate=True,
            telemetry=TELEMETRY_WIRE_TELEMV1,
            telem_bytes=TELEMV1_BYTES,
            seed_handshake=True,
        )
        launcher = (
            artifacts.require_launcher("darwin")
            if sys.platform == "darwin"
            else None
        )
        self.launcher = launcher.path if launcher is not None else None
        self.launcher_sha256 = (
            launcher.sha256 if launcher is not None else None
        )
        self.connect_timeout_seconds = float(connect_timeout_seconds)

    def __call__(
        self,
        instance_id: int,
        generation: int,
        directory: Path,
        boot_lineage_id: UUID,
    ) -> Sm64Process:
        if isinstance(instance_id, bool) or not isinstance(instance_id, int):
            raise TypeError("instance_id must be an integer")
        if isinstance(generation, bool) or not isinstance(generation, int):
            raise TypeError("generation must be an integer")
        if instance_id < 0 or generation < 0:
            raise ValueError("instance_id and generation cannot be negative")
        environment_seed = derive_native_environment_seed(boot_lineage_id)
        visible = instance_id == self.visible_instance_id
        return Sm64Process(
            Path(directory),
            executable=self.artifact.path,
            launcher=self.launcher,
            headless=True,
            visible=visible,
            fast=True,
            connect_timeout=self.connect_timeout_seconds,
            keep_dir=True,
            allowed_commands=EVAL_SAVESTATE_ALLOWED_COMMANDS,
            strict_pixels=True,
            pixels=True,
            exclusive=False,
            environment_seed=environment_seed,
            telemetry=True,
        )


class EvalSavestateEnvironmentPool(EnvironmentPool):
    """EnvironmentPool extension isolated to the authorized eval module."""

    @classmethod
    def for_size(
        cls,
        root: str | Path,
        *,
        size: int,
        process_factory: Any,
        lineage_factory: Any,
        receive_timeout_seconds: float,
        lease_factory: Any = NativeProcessBatchLease,
        on_restart: Any = None,
        sealed_telemetry_callback: Any = None,
    ) -> "EvalSavestateEnvironmentPool":
        """Construct an explicitly sized eval fleet."""

        if isinstance(size, bool) or not isinstance(size, int):
            raise TypeError("size must be an integer")
        if not 1 <= size <= MAX_ENVIRONMENTS:
            raise ValueError(
                f"eval fleet size must be in [1, {MAX_ENVIRONMENTS}]")
        pool = cls(
            root,
            process_factory=process_factory,
            lineage_factory=lineage_factory,
            receive_timeout_seconds=receive_timeout_seconds,
            lease_factory=lease_factory,
            on_restart=on_restart,
            sealed_telemetry_callback=sealed_telemetry_callback,
        )
        pool._initial_size = size
        return pool

    def capture_slot(self, index: int) -> bytes:
        """Capture one slot's savestate through backend2 ``SAVEB``.

        Per-slot capture and restore exist because episodes end
        independently: a fleet-wide lockstep snapshot would force every
        instance to restart when any one of them did.
        """

        self._require_active()
        slot = self._slot_at(index)
        try:
            return cast(Any, slot.process).save_blob()
        except Exception as error:
            halt = EvalSavestateError(
                f"eval SAVEB capture failed on slot {index}; the fleet is halted"
            )
            self._halt_error = halt
            raise halt from error

    def restore_slot(self, index: int, payload: bytes) -> None:
        """Restore one slot from a ``SAVEB`` payload through ``LOADB``."""

        if not isinstance(payload, bytes) or not payload:
            raise ValueError("savestate payload must be nonempty bytes")
        self._require_active()
        slot = self._slot_at(index)
        try:
            reply = cast(Any, slot.process).load_blob(payload)
            if not isinstance(reply, dict) or reply.get("type") != "obs":
                raise EvalSavestateError(
                    "LOADB did not return its exact observation receipt"
                )
        except Exception as error:
            halt = EvalSavestateError(
                f"eval LOADB restore failed on slot {index}; the fleet is halted"
            )
            self._halt_error = halt
            raise halt from error
        # gGlobalTimer is part of game state and can move backward on
        # restore. The bridge action FIFO remains connection-scoped.
        slot.last_game_tick = None

    def _slot_at(self, index: int):
        if isinstance(index, bool) or not isinstance(index, int):
            raise TypeError("slot index must be an integer")
        if not 0 <= index < len(self._slots):
            raise EvalSavestateError(f"no live slot at index {index}")
        slot = self._slots[index]
        if slot.instance_id in self._pending_replacements:
            raise EvalSavestateError(
                f"slot {index} has a replacement boot pending")
        try:
            healthy = bool(slot.process.alive) and bool(slot.process.process_alive)
        except Exception as error:
            raise EvalSavestateError(
                f"slot {index} health probe failed") from error
        if not healthy:
            raise EvalSavestateError(f"slot {index} is not live")
        return slot

__all__ = [
    "EVAL_SAVESTATE_ALLOWED_COMMANDS",
    "EVAL_SAVESTATE_ARTIFACT_TAG",
    "EvalSavestateEnvironmentPool",
    "EvalSavestateError",
    "EvalSavestateSm64ProcessFactory",
]
