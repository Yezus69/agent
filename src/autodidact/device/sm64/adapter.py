"""Contract-pure SM64 device and twelve-instance offscreen fleet."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import math
import os
from pathlib import Path
import stat
from threading import RLock
import time
from typing import Any, Iterator, Mapping
from uuid import uuid4

import numpy as np

from autodidact.contracts import Action, Observation
from autodidact.device.protocol import (
    DeviceNotStartedError,
    EpisodeAbortedError,
    InvalidSaveSlotError,
    ObservationDesyncError,
    ResetTier,
    UnsupportedResetError,
    immutable_manifest,
)

from . import _native

SM64_NATIVE_HZ = 30
SM64_MAX_INSTANCES = 12
SM64_FRAMEBUFFER_SHAPE = (360, 640, 3)
SM64_ACT_SHAPE = (90, 160, 3)
# A normal native state is under 8 MiB. Keep ample headroom while bounding
# untrusted durable artifacts before they can become a large allocation.
_MAX_ANCHOR_BYTES = 256 * 1024 * 1024
_NEUTRAL = Action(stick=(0.0, 0.0), buttons=0, chunk_len=1)
# An anchor minted inside a live episode must return through the same fixed
# four-tick action boundary used by P-ACT and replay.  Ordinary resets retain
# the one-tick observation render above because they occur between episodes.
_ANCHOR_CAPTURE_NEUTRAL = Action(stick=(0.0, 0.0), buttons=0, chunk_len=4)

_ProcessFactory = Callable[[int, int, Path], _native.NativeProcess]


def _validate_speed(speed_x: object) -> float:
    if (
        isinstance(speed_x, bool)
        or not isinstance(speed_x, (int, float))
        or not math.isfinite(float(speed_x))
        or float(speed_x) <= 0.0
    ):
        raise ValueError("speed_x must be a finite positive number")
    return float(speed_x)


def _native_axis(value: float) -> int:
    return int(round(max(-1.0, min(1.0, value)) * 127.0))


def _native_artifact_sha256(process_factory: _ProcessFactory) -> str | None:
    value = getattr(process_factory, "artifact_sha256", None)
    if value is None:
        return None
    if (
        type(value) is not str
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError("process_factory artifact_sha256 must be lowercase SHA-256")
    return value


def _owned_read_only(value: np.ndarray) -> np.ndarray:
    owned = np.ascontiguousarray(value, dtype=np.uint8).copy()
    owned.setflags(write=False)
    return owned


def _act_frame(frame_hi: np.ndarray) -> np.ndarray:
    # The dimensions are exact integer multiples. Area averaging avoids a
    # second image-library dependency and is deterministic across platforms.
    cells = frame_hi.reshape(90, 4, 160, 4, 3)
    downsampled = cells.astype(np.uint16).sum(axis=(1, 3)) // 16
    return _owned_read_only(downsampled.astype(np.uint8, copy=False))


def _anchor_path(value: str | os.PathLike[str]) -> Path:
    try:
        raw_path = os.fspath(value)
    except TypeError as error:
        raise TypeError("anchor path must be a string or path-like object") from error
    if not isinstance(raw_path, str):
        raise TypeError("anchor path must resolve to text, not bytes")
    if not raw_path:
        raise ValueError("anchor path cannot be empty")
    if "\x00" in raw_path:
        raise ValueError("anchor path cannot contain a null byte")
    path = Path(raw_path)
    if not path.name or path.name in {".", ".."}:
        raise ValueError("anchor path must name a file")
    return path


def _fsync_directory(path: Path) -> None:
    if os.name == "nt":
        return
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _validate_anchor_destination(path: Path) -> None:
    parent = path.parent
    if not parent.exists():
        raise FileNotFoundError(f"anchor parent directory does not exist: {parent}")
    if not parent.is_dir():
        raise NotADirectoryError(f"anchor parent is not a directory: {parent}")
    if os.path.lexists(path):
        raise FileExistsError(f"refusing to overwrite anchor state: {path}")


def _write_anchor(path: Path, payload: bytes) -> None:
    _validate_anchor_destination(path)
    parent = path.parent
    temporary = parent / f".{path.name}.{uuid4().hex}.partial"
    try:
        with temporary.open("xb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        # A hard-link publication is atomic and fails if another writer wins
        # the destination name. The temporary lives in the same directory, so
        # it cannot cross a filesystem boundary.
        os.link(temporary, path)
        _fsync_directory(parent)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
    _fsync_directory(parent)


def _read_anchor(path: Path) -> bytes:
    metadata = path.stat()
    if not stat.S_ISREG(metadata.st_mode):
        raise ValueError(f"anchor path is not a regular file: {path}")
    if metadata.st_size == 0:
        raise ValueError(f"anchor state is empty: {path}")
    if metadata.st_size > _MAX_ANCHOR_BYTES:
        raise ValueError(f"anchor state exceeds {_MAX_ANCHOR_BYTES} bytes: {path}")

    with path.open("rb") as stream:
        current = os.fstat(stream.fileno())
        if not stat.S_ISREG(current.st_mode):
            raise ValueError(f"anchor path is not a regular file: {path}")
        payload = stream.read(_MAX_ANCHOR_BYTES + 1)
    if not payload:
        raise ValueError(f"anchor state is empty: {path}")
    if len(payload) > _MAX_ANCHOR_BYTES:
        raise ValueError(f"anchor state exceeds {_MAX_ANCHOR_BYTES} bytes: {path}")
    return payload


class Sm64Device:
    """One hidden SM64 process exposing only the canonical Observation."""

    def __init__(
        self,
        instance_id: int,
        runtime_root: str | Path,
        *,
        process_factory: _ProcessFactory,
        speed_x: float = 4.0,
        keyframe_interval_ms: int = 1_000,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.perf_counter,
    ) -> None:
        if isinstance(instance_id, bool) or not isinstance(instance_id, int):
            raise TypeError("instance_id must be an integer")
        if not 0 <= instance_id < SM64_MAX_INSTANCES:
            raise ValueError("instance_id is outside the SM64 fleet range")
        if (
            isinstance(keyframe_interval_ms, bool)
            or not isinstance(keyframe_interval_ms, int)
            or keyframe_interval_ms <= 0
        ):
            raise ValueError("keyframe_interval_ms must be a positive integer")
        self.instance_id = instance_id
        self.runtime_root = Path(runtime_root)
        self._process_factory = process_factory
        self._native_artifact_sha256 = _native_artifact_sha256(process_factory)
        self._speed_x = _validate_speed(speed_x)
        self._keyframe_interval_ms = keyframe_interval_ms
        self._sleep = sleep
        self._monotonic = monotonic
        self._lock = RLock()
        self._process: _native.NativeProcess | None = None
        self._generation = 0
        self._observation: Observation | None = None
        self._last_tick: int | None = None
        self._last_action_sequence: int | None = None
        self._last_keyframe_ms: int | None = None
        self._baseline: bytes | None = None
        self._save_states: dict[str, bytes] = {}
        self._crashes = 0
        self._anchor_capture_depth = 0
        self._certified_boot_speed_x: float | None = None

    @property
    def active(self) -> bool:
        process = self._process
        return (
            process is not None and bool(process.alive) and bool(process.process_alive)
        )

    @property
    def generation(self) -> int:
        return self._generation

    @property
    def crash_count(self) -> int:
        return self._crashes

    @property
    def speed_x(self) -> float:
        return self._speed_x

    def start(self) -> "Sm64Device":
        with self._lock:
            if self._process is not None:
                raise RuntimeError("SM64 device is already started")
            self.runtime_root.mkdir(parents=True, exist_ok=True)
            self._start_generation()
            return self

    def _start_generation(self) -> None:
        directory = (
            self.runtime_root
            / f"instance-{self.instance_id:02d}"
            / f"generation-{self._generation:04d}"
        )
        directory.mkdir(parents=True, exist_ok=True)
        process = self._process_factory(
            self.instance_id,
            self._generation,
            directory,
        )
        # Take ownership before process.start(): a failed handshake can still
        # leave a live child that must remain reachable for an exact retry.
        self._process = process
        try:
            process.start()
            if not process.alive or not process.process_alive:
                raise RuntimeError("native process did not become healthy")
            self._last_tick = None
            self._last_action_sequence = None
            self._last_keyframe_ms = None
            self._advance(_NEUTRAL, force_keyframe=True, pace=False)
            baseline = process.save_blob()
            if not isinstance(baseline, bytes) or not baseline:
                raise RuntimeError("native SAVEB returned an empty payload")
            self._baseline = baseline
        except BaseException as startup_error:
            try:
                self.close()
            except BaseException as cleanup_error:
                raise RuntimeError(
                    "native generation startup failed and its process cleanup "
                    "also failed; exact ownership was retained for retry; "
                    f"startup={type(startup_error).__name__}: {startup_error}; "
                    f"cleanup={type(cleanup_error).__name__}: {cleanup_error}"
                ) from cleanup_error
            raise

    def close(self) -> None:
        with self._lock:
            process = self._process
            if process is not None:
                try:
                    process.close()
                    process_alive = bool(process.process_alive)
                except BaseException:
                    # The exact handle remains owned so a later close can
                    # target the same process rather than losing authority.
                    self._process = process
                    raise
                if process_alive:
                    self._process = process
                    raise RuntimeError(
                        "native SM64 process remained alive after close; "
                        "exact process ownership was retained for retry"
                    )
                self._process = None
            self._observation = None
            self._baseline = None
            self._last_tick = None
            self._last_action_sequence = None
            self._last_keyframe_ms = None

    def __enter__(self) -> "Sm64Device":
        return self.start()

    def __exit__(self, _type: object, _value: object, _traceback: object) -> None:
        self.close()

    def _require_process(self) -> _native.NativeProcess:
        process = self._process
        if process is None:
            raise DeviceNotStartedError("SM64 device is not started")
        return process

    @contextmanager
    def exclusive_anchor_capture(self) -> Iterator[None]:
        """Exclude every other device operation during one anchor capture."""

        with self._lock:
            self._require_process()
            self._anchor_capture_depth += 1
            try:
                yield
            finally:
                self._anchor_capture_depth -= 1

    def read(self) -> Observation:
        with self._lock:
            if self._observation is None:
                raise DeviceNotStartedError("SM64 device has no captured frame")
            cached = self._observation
            observation = Observation(
                frame_u8=cached.frame_u8,
                frame_hi_u8=cached.frame_hi_u8,
                audio_i16=cached.audio_i16,
                t_game_ms=cached.t_game_ms,
            )
            return observation

    def write(self, action: Action) -> None:
        if not isinstance(action, Action):
            raise TypeError("action must be the canonical Action contract")
        with self._lock:
            self._require_process()
            try:
                self._advance(action, force_keyframe=False, pace=True)
            except Exception as error:
                self._recover_and_abort(error)

    def _advance(
        self,
        action: Action,
        *,
        force_keyframe: bool,
        pace: bool,
    ) -> None:
        process = self._require_process()
        started = self._monotonic()
        reply = process.act_frame(
            _native_axis(action.stick[0]),
            _native_axis(action.stick[1]),
            action.buttons,
            action.chunk_len,
        )
        frame, game_tick, action_sequence = _native.unpack_frame(reply)
        if frame.dtype != np.uint8 or frame.shape != SM64_FRAMEBUFFER_SHAPE:
            raise ObservationDesyncError(
                "native framebuffer must be exact uint8[360,640,3], got "
                f"{frame.dtype}[{','.join(str(part) for part in frame.shape)}]"
            )
        if game_tick < 0 or action_sequence < 0:
            raise ObservationDesyncError("native frame counters cannot be negative")
        previous_tick = self._last_tick
        if previous_tick is not None and game_tick <= previous_tick:
            raise ObservationDesyncError("frame game tick did not advance")
        if (
            self._last_action_sequence is not None
            and action_sequence != self._last_action_sequence + 1
        ):
            raise ObservationDesyncError(
                "frame action sequence did not advance by exactly one"
            )

        t_game_ms = (game_tick * 1_000) // SM64_NATIVE_HZ
        frame_hi = _owned_read_only(frame)
        frame_u8 = _act_frame(frame_hi)
        emit_keyframe = (
            force_keyframe
            or self._last_keyframe_ms is None
            or t_game_ms < self._last_keyframe_ms
            or t_game_ms - self._last_keyframe_ms >= self._keyframe_interval_ms
        )
        observation = Observation(
            frame_u8=frame_u8,
            frame_hi_u8=frame_hi if emit_keyframe else None,
            audio_i16=None,
            t_game_ms=t_game_ms,
        )
        self._observation = observation
        self._last_tick = game_tick
        self._last_action_sequence = action_sequence
        if emit_keyframe:
            self._last_keyframe_ms = t_game_ms

        if pace:
            advanced_ticks = (
                action.chunk_len if previous_tick is None else game_tick - previous_tick
            )
            pacing_speed_x = (
                self._speed_x
                if self._certified_boot_speed_x is None
                else self._certified_boot_speed_x
            )
            target_seconds = advanced_ticks / (SM64_NATIVE_HZ * pacing_speed_x)
            remaining = target_seconds - (self._monotonic() - started)
            if remaining > 0.0:
                self._sleep(remaining)

    def _recover_and_abort(self, error: Exception) -> None:
        failed_generation = self._generation
        self._crashes += 1
        try:
            self.close()
        except BaseException as cleanup_error:
            raise RuntimeError(
                "native process could not be proven stopped after an episode "
                "failure; ownership was retained and replacement was refused; "
                f"operation={type(error).__name__}: {error}; "
                f"cleanup={type(cleanup_error).__name__}: {cleanup_error}"
            ) from cleanup_error
        self._generation += 1
        try:
            self._start_generation()
        except Exception as restart_error:
            raise RuntimeError(
                "native generation stopped after an episode failure, but its "
                "replacement could not start"
            ) from restart_error
        raise EpisodeAbortedError(
            self.instance_id,
            failed_generation,
            f"{type(error).__name__}: {error}",
        ) from error

    def reset(self, tier: ResetTier | str, slot: str | None = None) -> None:
        requested = tier.value if isinstance(tier, ResetTier) else tier
        if requested != ResetTier.A.value:
            raise UnsupportedResetError("SM64 supports Tier A resets only")
        if slot is not None and not isinstance(slot, str):
            raise TypeError("save-state slot must be a string or None")
        with self._lock:
            process = self._require_process()
            if slot is None:
                payload = self._baseline
            else:
                payload = self._save_states.get(slot)
                if payload is None:
                    raise InvalidSaveSlotError(f"unknown SM64 save-state slot {slot!r}")
            if payload is None:
                raise DeviceNotStartedError("SM64 reset baseline is unavailable")
            try:
                self._load_state(process, payload)
            except Exception as error:
                self._recover_and_abort(error)

    def set_speed(self, speed_x: float) -> None:
        with self._lock:
            self._speed_x = _validate_speed(speed_x)

    @contextmanager
    def certified_boot_pacing(self, speed_x: float) -> Iterator[None]:
        """Pace a certified boot without changing gameplay provenance speed."""

        selected = _validate_speed(speed_x)
        with self._lock:
            self._require_process()
            if self._certified_boot_speed_x is not None:
                raise RuntimeError("certified boot pacing is already active")
            self._certified_boot_speed_x = selected
            try:
                yield
            finally:
                self._certified_boot_speed_x = None

    def save_state(self) -> str:
        with self._lock:
            process = self._require_process()
            payload = self._capture_state(process)
            return self._cache_state(payload)

    def save_anchor(self, destination: str | os.PathLike[str]) -> str:
        """Persist the current native state without exposing its byte payload.

        Publication is an atomic, create-only operation. The returned opaque
        identifier is also immediately usable with ``reset(ResetTier.A, slot)``.
        """

        path = _anchor_path(destination)
        _validate_anchor_destination(path)
        with self._lock:
            process = self._require_process()
            payload = self._capture_state(process)
            if len(payload) > _MAX_ANCHOR_BYTES:
                raise ValueError(
                    f"native anchor state exceeds {_MAX_ANCHOR_BYTES} bytes"
                )
            _write_anchor(path, payload)
            return self._cache_state(payload)

    def restore_anchor(self, source: str | os.PathLike[str]) -> str:
        """Restore an opaque durable state and return its cached Tier-A slot."""

        path = _anchor_path(source)
        with self._lock:
            process = self._require_process()
            payload = _read_anchor(path)
            try:
                self._load_state(
                    process,
                    payload,
                    observation_action=(
                        _ANCHOR_CAPTURE_NEUTRAL
                        if self._anchor_capture_depth > 0
                        else _NEUTRAL
                    ),
                )
            except Exception as error:
                self._recover_and_abort(error)
            return self._cache_state(payload)

    def _capture_state(self, process: _native.NativeProcess) -> bytes:
        try:
            payload = process.save_blob()
        except Exception as error:
            self._recover_and_abort(error)
        if not isinstance(payload, bytes) or not payload:
            raise RuntimeError("native SAVEB returned an empty payload")
        return payload

    def _load_state(
        self,
        process: _native.NativeProcess,
        payload: bytes,
        *,
        observation_action: Action = _NEUTRAL,
    ) -> None:
        receipt = process.load_blob(payload)
        if not isinstance(receipt, dict) or receipt.get("type") != "obs":
            raise RuntimeError("native LOADB returned an invalid receipt")
        self._last_tick = None
        self._last_keyframe_ms = None
        self._advance(observation_action, force_keyframe=True, pace=False)

    def _cache_state(self, payload: bytes) -> str:
        slot = f"sm64-{self.instance_id:02d}-{uuid4().hex}"
        self._save_states[slot] = payload
        return slot

    def caps(self) -> Mapping[str, object]:
        values: dict[str, object] = dict(
            adapter="sm64",
            reset_tier=ResetTier.A.value,
            offscreen=True,
            max_instances=SM64_MAX_INSTANCES,
            frame_u8_shape=SM64_ACT_SHAPE,
            frame_hi_u8_shape=SM64_FRAMEBUFFER_SHAPE,
            audio=False,
            save_states=True,
            speed_control=True,
            keyframe_interval_ms=self._keyframe_interval_ms,
            observation_fields=(
                "frame_u8",
                "frame_hi_u8",
                "audio_i16",
                "t_game_ms",
            ),
        )
        if self._native_artifact_sha256 is not None:
            values["native_artifact_sha256"] = self._native_artifact_sha256
        return immutable_manifest(**values)


class Sm64Fleet:
    """Own and batch a single-host fleet of independent SM64 devices."""

    def __init__(
        self,
        runtime_root: str | Path,
        *,
        repo_root: str | Path | None = None,
        instances: int = SM64_MAX_INSTANCES,
        speed_x: float = 4.0,
        keyframe_interval_ms: int = 1_000,
        connect_timeout_seconds: float = 30.0,
        process_factory: _ProcessFactory | None = None,
        lease_factory: Callable[[], Any] = _native.new_batch_lease,
    ) -> None:
        if isinstance(instances, bool) or not isinstance(instances, int):
            raise TypeError("instances must be an integer")
        if not 1 <= instances <= SM64_MAX_INSTANCES:
            raise ValueError(f"instances must be in [1, {SM64_MAX_INSTANCES}]")
        if (
            isinstance(keyframe_interval_ms, bool)
            or not isinstance(keyframe_interval_ms, int)
            or keyframe_interval_ms <= 0
        ):
            raise ValueError("keyframe_interval_ms must be a positive integer")
        self.runtime_root = Path(runtime_root)
        self.repo_root = (
            Path(repo_root)
            if repo_root is not None
            else Path(__file__).resolve().parents[4]
        )
        self.instances = instances
        self._speed_x = _validate_speed(speed_x)
        self._keyframe_interval_ms = keyframe_interval_ms
        self._lease_factory = lease_factory
        self._lease: Any | None = None
        self._executor: ThreadPoolExecutor | None = None
        self._devices: tuple[Sm64Device, ...] = ()
        if process_factory is None:
            process_factory = _native.NativeSm64ProcessFactory(
                self.repo_root,
                connect_timeout_seconds=connect_timeout_seconds,
                framebuffer_size=(640, 360),
            )
        self._process_factory = process_factory

    @property
    def active(self) -> bool:
        return self._lease is not None

    @property
    def devices(self) -> tuple[Sm64Device, ...]:
        return self._devices

    @property
    def crash_count(self) -> int:
        return sum(device.crash_count for device in self._devices)

    def start(self) -> "Sm64Fleet":
        if self.active:
            raise RuntimeError("SM64 fleet is already started")
        self.runtime_root.mkdir(parents=True, exist_ok=True)
        lease = self._lease_factory()
        executor = ThreadPoolExecutor(
            max_workers=self.instances,
            thread_name_prefix="sm64-device",
        )
        try:
            lease.acquire()
            self._lease = lease
            self._executor = executor
            self._devices = tuple(
                Sm64Device(
                    instance_id,
                    self.runtime_root,
                    process_factory=self._process_factory,
                    speed_x=self._speed_x,
                    keyframe_interval_ms=self._keyframe_interval_ms,
                )
                for instance_id in range(self.instances)
            )
            futures = tuple(executor.submit(device.start) for device in self._devices)
            for future in futures:
                future.result()
        except Exception:
            self.close()
            raise
        return self

    def close(self) -> None:
        errors: list[Exception] = []
        failed_devices: list[Sm64Device] = []
        executor, self._executor = self._executor, None
        if executor is not None:
            futures = tuple(
                (device, executor.submit(device.close)) for device in self._devices
            )
            for device, future in futures:
                try:
                    future.result()
                except Exception as error:
                    errors.append(error)
                    failed_devices.append(device)
            executor.shutdown(wait=True, cancel_futures=True)
        else:
            for device in self._devices:
                try:
                    device.close()
                except Exception as error:
                    errors.append(error)
                    failed_devices.append(device)
        self._devices = tuple(failed_devices)
        if failed_devices:
            failure = RuntimeError(
                "SM64 fleet cleanup failed; exact device handles and batch "
                "lease were retained for retry; failures="
                + "; ".join(f"{type(error).__name__}: {error}" for error in errors)
            )
            raise failure from errors[0]

        lease = self._lease
        if lease is not None:
            try:
                lease.close()
            except Exception as error:
                errors.append(error)
            else:
                self._lease = None
        if errors:
            raise RuntimeError(
                "SM64 fleet lease cleanup failed; exact lease ownership was "
                "retained for retry"
            ) from errors[0]

    def __enter__(self) -> "Sm64Fleet":
        return self.start()

    def __exit__(self, _type: object, _value: object, _traceback: object) -> None:
        self.close()

    def _require_executor(self) -> ThreadPoolExecutor:
        executor = self._executor
        if executor is None or not self._devices:
            raise DeviceNotStartedError("SM64 fleet is not started")
        return executor

    def observations(self) -> tuple[Observation, ...]:
        self._require_executor()
        return tuple(device.read() for device in self._devices)

    def step(self, actions: Sequence[Action]) -> tuple[Observation, ...]:
        executor = self._require_executor()
        selected = tuple(actions)
        if len(selected) != len(self._devices):
            raise ValueError(
                f"expected {len(self._devices)} actions, got {len(selected)}"
            )
        if any(not isinstance(action, Action) for action in selected):
            raise TypeError("every fleet action must be the canonical Action")
        futures = tuple(
            executor.submit(device.write, action)
            for device, action in zip(self._devices, selected)
        )
        for future in futures:
            future.result()
        return self.observations()

    def set_speed(self, speed_x: float) -> None:
        selected = _validate_speed(speed_x)
        for device in self._devices:
            device.set_speed(selected)
        self._speed_x = selected

    def save_states(self) -> tuple[str, ...]:
        executor = self._require_executor()
        futures = tuple(executor.submit(device.save_state) for device in self._devices)
        return tuple(future.result() for future in futures)

    def restore_states(self, slots: Sequence[str]) -> tuple[Observation, ...]:
        executor = self._require_executor()
        selected = tuple(slots)
        if len(selected) != len(self._devices):
            raise ValueError(
                f"expected {len(self._devices)} save slots, got {len(selected)}"
            )
        futures = tuple(
            executor.submit(device.reset, ResetTier.A, slot)
            for device, slot in zip(self._devices, selected)
        )
        for future in futures:
            future.result()
        return self.observations()


__all__ = [
    "SM64_ACT_SHAPE",
    "SM64_FRAMEBUFFER_SHAPE",
    "SM64_MAX_INSTANCES",
    "SM64_NATIVE_HZ",
    "Sm64Device",
    "Sm64Fleet",
]
