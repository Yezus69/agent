"""Privileged construction and reply handling for the native SM64 port."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from sm64rl.artifacts import NativeArtifacts as _NativeArtifacts
from sm64rl.backend2 import NativeFrameReply as _NativeFrameReply
from sm64rl.backend2 import NativeProcessBatchLease as _NativeProcessBatchLease
from sm64rl.backend2 import Sm64Process as _Sm64Process

__ci_privileged__ = True

_ALLOWED_COMMANDS = frozenset({"ACTFRAME", "SAVEB", "LOADB"})


class NativeProcess(Protocol):
    @property
    def alive(self) -> bool: ...

    @property
    def process_alive(self) -> bool: ...

    def start(self) -> object: ...

    def close(self) -> None: ...

    def act_frame(
        self, stick_x: int, stick_y: int, buttons: int, repeat: int = 1
    ) -> object: ...

    def save_blob(self) -> bytes: ...

    def load_blob(self, data: bytes) -> dict[str, Any]: ...


class NativeSm64ProcessFactory:
    """Create capability-limited hidden pixel processes from the manifest."""

    def __init__(
        self,
        repo_root: str | Path,
        *,
        connect_timeout_seconds: float,
        framebuffer_size: tuple[int, int] = (640, 360),
    ) -> None:
        self.repo_root = Path(repo_root)
        artifacts = _NativeArtifacts.load(self.repo_root / "binaries")
        self._artifact = artifacts.require(
            "pix",
            pixels=True,
            savestate=True,
            realtime=True,
        )
        launcher = (
            artifacts.require_launcher("darwin")
            if sys.platform == "darwin"
            else None
        )
        self._launcher = launcher.path if launcher is not None else None
        self.connect_timeout_seconds = float(connect_timeout_seconds)
        self.framebuffer_size = framebuffer_size

    @property
    def artifact_sha256(self) -> str:
        return self._artifact.sha256

    def __call__(
        self,
        instance_id: int,
        generation: int,
        directory: Path,
    ) -> NativeProcess:
        del instance_id, generation
        return _Sm64Process(
            Path(directory),
            executable=self._artifact.path,
            launcher=self._launcher,
            headless=True,
            visible=False,
            fast=True,
            connect_timeout=self.connect_timeout_seconds,
            keep_dir=True,
            allowed_commands=_ALLOWED_COMMANDS,
            strict_pixels=True,
            pixels=True,
            exclusive=False,
            telemetry=False,
            framebuffer_size=self.framebuffer_size,
        )


def new_batch_lease() -> Any:
    return _NativeProcessBatchLease()


def unpack_frame(reply: object) -> tuple[np.ndarray, int, int]:
    """Strip an internal reply to pixels plus synchronization counters."""

    if isinstance(reply, _NativeFrameReply):
        frame = reply.frame
        game_tick = reply.game_tick
        action_sequence = reply.action_sequence
    elif isinstance(reply, tuple) and len(reply) == 3:
        frame, game_tick, action_sequence = reply
    else:
        raise TypeError("native ACTFRAME reply has an invalid shape")
    if not isinstance(frame, np.ndarray):
        raise TypeError("native ACTFRAME frame is not a NumPy array")
    if type(game_tick) is not int or type(action_sequence) is not int:
        raise TypeError("native ACTFRAME counters must be exact integers")
    return frame, game_tick, action_sequence


__all__ = [
    "NativeProcess",
    "NativeSm64ProcessFactory",
    "new_batch_lease",
    "unpack_frame",
]
