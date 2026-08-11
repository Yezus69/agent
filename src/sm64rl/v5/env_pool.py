"""Persistent V5 environment fleet built on the native batch lease.

The learner-facing result contains process identity, actions, and pixels only.
Native counters and TELEMv1 bytes remain inside the pool: counters enforce the
per-process FIFO and telemetry is forwarded once through a sealed callback.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import dataclass
import math
from pathlib import Path
from threading import Lock
from time import perf_counter_ns
from typing import TYPE_CHECKING, Any, Protocol
from uuid import UUID

import numpy as np

from sm64rl.backend2 import NativeFrameReply, NativeProcessBatchLease
from sm64rl.v5.actions import (
    FactoredAction,
    NATIVE_FRAMES_PER_ACTION_DECISION as NATIVE_FRAMES_PER_DECISION,
    encode_native_controller,
)
from sm64rl.v5.process_factory import derive_native_environment_seed

if TYPE_CHECKING:
    from sm64rl.v5.actor_service import ActorService


PERSISTENT_ENVIRONMENTS = 8
MAX_ENVIRONMENTS = 12
MA_SMOKE_ENVIRONMENTS = 2


class EnvironmentPoolError(RuntimeError):
    """The managed native fleet cannot satisfy its pinned contract."""


class ManagedProcess(Protocol):
    """Pixels-only process surface required by :class:`EnvironmentPool`."""

    @property
    def alive(self) -> bool: ...

    @property
    def process_alive(self) -> bool: ...

    def start(self) -> object: ...

    def close(self) -> None: ...

    def abort_transport(self) -> None: ...

    def send_act_frame(
        self, stick_x: int, stick_y: int, buttons: int, repeat: int = 1
    ) -> None: ...

    def recv_frame(self) -> tuple[Any, int, int] | NativeFrameReply: ...


@dataclass(frozen=True, slots=True)
class ControllerState:
    """One raw controller state held across a V5 three-frame decision."""

    stick_x: int
    stick_y: int
    buttons: int

    @classmethod
    def from_factored_action(cls, value: object) -> ControllerState:
        """Convert a pinned factored action into the native pool input."""

        return cls(*encode_native_controller(value))

    def __post_init__(self) -> None:
        if isinstance(self.stick_x, bool) or not isinstance(self.stick_x, int):
            raise TypeError("stick_x must be an int")
        if isinstance(self.stick_y, bool) or not isinstance(self.stick_y, int):
            raise TypeError("stick_y must be an int")
        if isinstance(self.buttons, bool) or not isinstance(self.buttons, int):
            raise TypeError("buttons must be an int")
        if not -128 <= self.stick_x <= 127:
            raise ValueError("stick_x must be in [-128, 127]")
        if not -128 <= self.stick_y <= 127:
            raise ValueError("stick_y must be in [-128, 127]")
        if not 0 <= self.buttons <= 0xFFFF:
            raise ValueError("buttons must be in [0, 65535]")


@dataclass(frozen=True, slots=True)
class EnvironmentStep:
    """One environment result with an explicit learner loss mask."""

    instance_id: int
    environment_seed: int
    generation: int
    boot_lineage_id: UUID
    replacement_boot_lineage_id: UUID | None
    controller_state: ControllerState
    pixels: np.ndarray | None
    loss_mask: float
    restarted: bool
    error: str | None

    def __post_init__(self) -> None:
        expected_seed = derive_native_environment_seed(
            self.boot_lineage_id
        )
        if type(self.environment_seed) is not int:
            raise TypeError("environment_seed must be an integer")
        if self.environment_seed != expected_seed:
            raise ValueError(
                "environment seed must be derived from boot_lineage_id"
            )
        if self.generation < 0:
            raise ValueError("environment generation cannot be negative")
        if not isinstance(self.controller_state, ControllerState):
            raise TypeError("controller_state must be a ControllerState")
        if self.restarted and self.replacement_boot_lineage_id is None:
            raise ValueError("a restart must expose its replacement lineage")
        if not self.restarted and self.replacement_boot_lineage_id is not None:
            raise ValueError(
                "an un-restarted result cannot expose a replacement lineage"
            )
        if self.replacement_boot_lineage_id is not None:
            derive_native_environment_seed(
                self.replacement_boot_lineage_id
            )
            if self.replacement_boot_lineage_id == self.boot_lineage_id:
                raise ValueError(
                    "a replacement lineage must be newly minted"
                )
        if self.loss_mask not in (0.0, 1.0):
            raise ValueError("loss_mask must be exactly 0.0 or 1.0")
        if self.loss_mask == 1.0:
            if self.pixels is None:
                raise ValueError("an unmasked result must contain pixels")
            assert_capture(self.pixels)
        elif self.pixels is not None:
            raise ValueError("a masked result must not expose pixels")


@dataclass(frozen=True, slots=True)
class PowerOnReceipt:
    """One native process whose explicit power-on call returned successfully."""

    instance_id: int
    generation: int
    boot_lineage_id: UUID

    def __post_init__(self) -> None:
        if type(self.instance_id) is not int or self.instance_id < 0 \
                or type(self.generation) is not int or self.generation < 0 \
                or not isinstance(self.boot_lineage_id, UUID) \
                or self.boot_lineage_id.version != 4:
            raise ValueError("power-on receipt identity is invalid")


@dataclass(slots=True)
class _Slot:
    instance_id: int
    generation: int
    boot_lineage_id: UUID
    environment_seed: int
    process: ManagedProcess
    last_game_tick: int | None = None
    last_action_sequence: int | None = None


@dataclass(frozen=True, slots=True)
class _ActorControl:
    decision_index: int
    controller_state: ControllerState


class _SlotBootError(RuntimeError):
    """A prepared replacement failed to become a live native slot."""

    def __init__(
        self,
        slot: _Slot,
        start_error: Exception,
        cleanup_errors: tuple[Exception, ...],
        survived: bool,
    ) -> None:
        super().__init__(
            f"environment {slot.instance_id} replacement boot failed"
        )
        self.slot = slot
        self.start_error = start_error
        self.cleanup_errors = cleanup_errors
        self.survived = survived


ProcessFactory = Callable[[int, int, Path, UUID], ManagedProcess]
LineageFactory = Callable[[int, int], UUID]
SealedTelemetryCallback = Callable[[int, UUID, bytes], None]


def assert_capture(value: object) -> np.ndarray:
    """Assert the normative V5 capture boundary and return a read-only copy."""

    if not isinstance(value, np.ndarray):
        raise TypeError("capture must be a numpy.ndarray")
    frame = value
    if frame.dtype != np.uint8:
        raise TypeError(f"capture dtype must be uint8, got {frame.dtype}")
    if frame.shape != (240, 320, 3):
        raise ValueError(
            f"capture shape must be (240, 320, 3), got {frame.shape}"
        )
    owned = np.array(frame, dtype=np.uint8, copy=True, order="C")
    owned.setflags(write=False)
    return owned


class EnvironmentPool:
    """Own eight persistent environments and bounded temporary bursts.

    A failed instance is masked and its replacement boots asynchronously, so a
    native launch cannot delay healthy results. The caller receives no partial
    pixels from a failed transition. Each send and receive phase waits at most
    one explicit watchdog interval; therefore pool I/O waits at most twice
    ``receive_timeout_seconds`` per decision, exclusive of caller callbacks.
    UUIDv4 lineage minting and the watchdog duration are explicit policies.
    """

    def __init__(
        self,
        root: str | Path,
        *,
        process_factory: ProcessFactory,
        lineage_factory: LineageFactory,
        receive_timeout_seconds: float,
        lease_factory: Callable[[], Any] = NativeProcessBatchLease,
        on_restart: (
            Callable[[int, UUID, Exception], None] | None
        ) = None,
        sealed_telemetry_callback: SealedTelemetryCallback | None = None,
    ) -> None:
        if not callable(lineage_factory):
            raise TypeError("lineage_factory must be callable")
        if (
            isinstance(receive_timeout_seconds, bool)
            or not isinstance(receive_timeout_seconds, (int, float))
            or not math.isfinite(float(receive_timeout_seconds))
            or float(receive_timeout_seconds) <= 0
        ):
            raise ValueError(
                "receive_timeout_seconds must be a finite positive number"
            )
        self.root = Path(root)
        if not callable(process_factory):
            raise TypeError("process_factory must be callable")
        self.process_factory = process_factory
        self.lineage_factory = lineage_factory
        self.receive_timeout_seconds = float(receive_timeout_seconds)
        self.lease_factory = lease_factory
        self.on_restart = on_restart
        if (
            sealed_telemetry_callback is not None
            and not callable(sealed_telemetry_callback)
        ):
            raise TypeError("sealed_telemetry_callback must be callable")
        self.sealed_telemetry_callback = sealed_telemetry_callback
        self._lease: Any | None = None
        self._slots: list[_Slot] = []
        self._orphans: list[ManagedProcess] = []
        self._pending_replacements: dict[int, Future[None]] = {}
        self._next_generation: dict[int, int] = {}
        self._seen_lineages: set[UUID] = set()
        self._halt_error: EnvironmentPoolError | None = None
        self._send_executor: ThreadPoolExecutor | None = None
        self._receive_executor: ThreadPoolExecutor | None = None
        self._replacement_executor: ThreadPoolExecutor | None = None
        self._initial_size = PERSISTENT_ENVIRONMENTS
        self._actor_service: ActorService | None = None
        self._actor_controls: dict[tuple[int, UUID], _ActorControl] = {}
        self._last_actor_side_duration_ns: int | None = None
        self._raw_step_used = False
        self._power_on_lock = Lock()
        self._successful_power_on_receipts: list[PowerOnReceipt] = []

    @classmethod
    def for_ma_smoke(
        cls,
        root: str | Path,
        *,
        process_factory: ProcessFactory,
        lineage_factory: LineageFactory,
        receive_timeout_seconds: float,
        lease_factory: Callable[[], Any] = NativeProcessBatchLease,
        on_restart: (
            Callable[[int, UUID, Exception], None] | None
        ) = None,
        sealed_telemetry_callback: SealedTelemetryCallback | None = None,
    ) -> "EnvironmentPool":
        """Construct the formal M-A gate's exact two-instance fleet.

        This is the sole reduced startup path. The normal constructor remains
        pinned to eight persistent environments, and :meth:`burst` continues
        to accept only the production 8--12 range and approved purposes.
        """

        pool = cls(
            root,
            process_factory=process_factory,
            lineage_factory=lineage_factory,
            receive_timeout_seconds=receive_timeout_seconds,
            lease_factory=lease_factory,
            on_restart=on_restart,
            sealed_telemetry_callback=sealed_telemetry_callback,
        )
        pool._initial_size = MA_SMOKE_ENVIRONMENTS
        return pool

    @property
    def active(self) -> bool:
        return self._lease is not None

    @property
    def size(self) -> int:
        return len(self._slots)

    @property
    def instance_directories(self) -> tuple[Path, ...]:
        return tuple(
            self.root / f"instance-{slot.instance_id:02d}" for slot in self._slots
        )

    @property
    def last_actor_side_duration_ns(self) -> int | None:
        """Duration of the most recent successful actor-side step interval."""

        return self._last_actor_side_duration_ns

    @property
    def successful_power_on_receipts(self) -> tuple[PowerOnReceipt, ...]:
        """Retain every verified power-on even when aggregate startup rolls back."""

        with self._power_on_lock:
            return tuple(self._successful_power_on_receipts)

    def require_healthy(self) -> None:
        """Fail unless every current native slot is live and stable."""

        self._require_active()
        if self._pending_replacements or self._orphans:
            raise EnvironmentPoolError(
                "environment pool has replacement or orphan state"
            )
        for slot in self._slots:
            try:
                alive = bool(slot.process.alive)
                process_alive = bool(slot.process.process_alive)
            except Exception as error:
                raise EnvironmentPoolError(
                    f"environment {slot.instance_id} health probe failed"
                ) from error
            if not alive or not process_alive:
                raise EnvironmentPoolError(
                    f"environment {slot.instance_id} is not live"
                )

    def start(self) -> "EnvironmentPool":
        if self.active:
            raise EnvironmentPoolError("environment pool is already active")
        if self._halt_error is not None:
            raise self._halt_error
        self._last_actor_side_duration_ns = None
        self.root.mkdir(parents=True, exist_ok=True)
        lease = self.lease_factory()
        try:
            lease.acquire()
            self._lease = lease
            self._send_executor = ThreadPoolExecutor(
                max_workers=MAX_ENVIRONMENTS,
                thread_name_prefix="v5-env-send",
            )
            self._receive_executor = ThreadPoolExecutor(
                max_workers=MAX_ENVIRONMENTS,
                thread_name_prefix="v5-env-recv",
            )
            self._replacement_executor = ThreadPoolExecutor(
                max_workers=MAX_ENVIRONMENTS,
                thread_name_prefix="v5-env-boot",
            )
            self._add_slots(self._initial_size)
        except Exception as start_error:
            try:
                self.close()
            except Exception as cleanup_error:
                # Startup is the first causal fault.  Retain rollback failure
                # as structured secondary evidence without replacing it.
                try:
                    setattr(start_error, "startup_cleanup_error", cleanup_error)
                    start_error.add_note(
                        "environment-pool startup cleanup also failed: "
                        f"{type(cleanup_error).__name__}: {cleanup_error}")
                except BaseException:
                    pass
                raise start_error
            raise
        return self

    def close(self) -> None:
        errors: list[Exception] = []
        survivors: set[int] = set()
        for future in self._pending_replacements.values():
            future.cancel()
        processes = [
            *(slot.process for slot in reversed(self._slots)),
            *reversed(self._orphans),
        ]

        # First wake any persistent worker blocked in native I/O or startup.
        for process in processes:
            cleanup_errors, _survived = self._stop_process(process)
            errors.extend(cleanup_errors)

        self._shutdown_executors()

        # A startup worker can race the first stop. Finalize once more only
        # after every worker has exited, then decide whether the lease is safe.
        for process in processes:
            cleanup_errors, survived = self._stop_process(process)
            errors.extend(cleanup_errors)
            if survived:
                survivors.add(id(process))
        self._pending_replacements.clear()
        survivor_slots = [
            slot for slot in self._slots if id(slot.process) in survivors
        ]
        survivor_orphans = [
            process for process in self._orphans if id(process) in survivors
        ]
        if survivor_slots or survivor_orphans:
            self._slots = survivor_slots
            self._orphans = survivor_orphans
            halt = EnvironmentPoolError(
                "native processes survived close; batch lease remains held"
            )
            self._halt_error = halt
            raise halt
        self._discard_all_actor_lineages(errors)
        self._slots.clear()
        self._orphans.clear()
        lease, self._lease = self._lease, None
        if lease is not None:
            lease.close()
        if errors:
            raise EnvironmentPoolError(
                "one or more native processes failed during close"
            ) from errors[0]

    def _discard_all_actor_lineages(
        self,
        errors: list[Exception],
    ) -> None:
        service = self._actor_service
        if service is not None:
            keys = {
                *self._actor_controls,
                *(
                    (slot.instance_id, slot.boot_lineage_id)
                    for slot in self._slots
                ),
            }
            for instance_id, lineage in keys:
                try:
                    service.discard_lineage(
                        instance_id=instance_id,
                        boot_lineage_id=lineage,
                    )
                except Exception as error:
                    errors.append(error)
        self._actor_controls.clear()
        self._actor_service = None
        self._raw_step_used = False

    def _shutdown_executors(self) -> None:
        executors = (
            self._send_executor,
            self._receive_executor,
            self._replacement_executor,
        )
        self._send_executor = None
        self._receive_executor = None
        self._replacement_executor = None
        for executor in executors:
            if executor is not None:
                executor.shutdown(wait=True, cancel_futures=True)

    def __enter__(self) -> "EnvironmentPool":
        return self.start()

    def __exit__(
        self, _type: object, _value: object, _traceback: object
    ) -> None:
        self.close()

    def _require_active(self) -> None:
        if self._halt_error is not None:
            raise self._halt_error
        if not self.active:
            raise EnvironmentPoolError("environment pool is not active")

    @staticmethod
    def _stop_process(
        process: ManagedProcess,
    ) -> tuple[tuple[Exception, ...], bool]:
        """Wake transport I/O, terminate the process, and report survivors."""

        errors: list[Exception] = []
        try:
            process.abort_transport()
        except Exception as error:
            errors.append(error)
        try:
            process.close()
        except Exception as error:
            errors.append(error)
        try:
            survived = bool(process.process_alive)
        except Exception as error:
            errors.append(error)
            survived = True
        return tuple(errors), survived

    def _prepare_slot(self, instance_id: int) -> _Slot:
        generation = self._next_generation.get(instance_id, 0)
        self._next_generation[instance_id] = generation + 1
        directory = self.root / f"instance-{instance_id:02d}"
        directory.mkdir(parents=True, exist_ok=True)
        lineage = self.lineage_factory(instance_id, generation)
        try:
            environment_seed = derive_native_environment_seed(lineage)
        except (TypeError, ValueError) as error:
            raise EnvironmentPoolError(
                "lineage_factory must return a UUIDv4"
            ) from error
        if lineage in self._seen_lineages:
            halt = EnvironmentPoolError(
                "lineage_factory reused a boot lineage identifier"
            )
            self._halt_error = halt
            raise halt
        self._seen_lineages.add(lineage)
        process = self.process_factory(
            instance_id,
            generation,
            directory,
            lineage,
        )
        return _Slot(
            instance_id=instance_id,
            generation=generation,
            boot_lineage_id=lineage,
            environment_seed=environment_seed,
            process=process,
        )

    def _boot_slot(self, slot: _Slot) -> None:
        try:
            slot.process.start()
            receipt = PowerOnReceipt(
                instance_id=slot.instance_id,
                generation=slot.generation,
                boot_lineage_id=slot.boot_lineage_id)
            with self._power_on_lock:
                self._successful_power_on_receipts.append(receipt)
            if not slot.process.alive or not slot.process.process_alive:
                raise EnvironmentPoolError(
                    f"environment {slot.instance_id} did not expose a live "
                    "transport/process"
                )
        except Exception as start_error:
            cleanup_errors, survived = self._stop_process(slot.process)
            raise _SlotBootError(
                slot,
                start_error,
                cleanup_errors,
                survived,
            ) from start_error

    def _new_slot(self, instance_id: int) -> _Slot:
        slot = self._prepare_slot(instance_id)
        try:
            self._boot_slot(slot)
        except _SlotBootError as boot_error:
            if boot_error.survived:
                self._orphans.append(slot.process)
                halt = EnvironmentPoolError(
                    f"partially started environment {instance_id} survived"
                )
                self._halt_error = halt
                raise halt from boot_error.start_error
            if boot_error.cleanup_errors:
                halt = EnvironmentPoolError(
                    f"partially started environment {instance_id} "
                    "could not be cleanly finalized"
                )
                self._halt_error = halt
                raise halt from boot_error.cleanup_errors[0]
            raise boot_error.start_error
        return slot

    def _add_slots(self, target: int) -> None:
        if not 1 <= target <= MAX_ENVIRONMENTS:
            raise EnvironmentPoolError("internal fleet target is invalid")
        while len(self._slots) < target:
            used = {slot.instance_id for slot in self._slots}
            available = next(
                (
                    instance_id
                    for instance_id in range(MAX_ENVIRONMENTS)
                    if instance_id not in used
                ),
                None,
            )
            if available is None:
                raise EnvironmentPoolError(
                    "no unique environment instance identifier remains"
                )
            self._slots.append(self._new_slot(available))
            self._slots.sort(key=lambda slot: slot.instance_id)

    def _grow(self, target: int) -> None:
        if not PERSISTENT_ENVIRONMENTS <= target <= MAX_ENVIRONMENTS:
            raise ValueError(
                f"environment target must be in "
                f"[{PERSISTENT_ENVIRONMENTS}, {MAX_ENVIRONMENTS}]"
            )
        self._add_slots(target)

    def _shrink(self, target: int) -> None:
        cleanup_failures: list[tuple[int, Exception]] = []
        excess = tuple(self._slots[target:])

        # A replacement boot may still be racing for a burst-only slot. Close
        # its launch boundary before stopping any process, then join every
        # future that was already running.
        retiring_futures: list[Future[None]] = []
        for slot in excess:
            future = self._pending_replacements.pop(
                slot.instance_id,
                None,
            )
            if future is not None and not future.cancel():
                retiring_futures.append(future)

        for slot in reversed(excess):
            cleanup_errors, _survived = self._stop_process(slot.process)
            cleanup_failures.extend(
                (slot.instance_id, error) for error in cleanup_errors
            )
        if retiring_futures:
            wait(retiring_futures)

        survivors: list[ManagedProcess] = []
        for slot in reversed(excess):
            cleanup_errors, survived = self._stop_process(slot.process)
            cleanup_failures.extend(
                (slot.instance_id, error) for error in cleanup_errors
            )
            if survived:
                survivors.append(slot.process)
            service = self._actor_service
            if service is not None:
                key = (slot.instance_id, slot.boot_lineage_id)
                try:
                    service.discard_lineage(
                        instance_id=slot.instance_id,
                        boot_lineage_id=slot.boot_lineage_id,
                    )
                    self._actor_controls.pop(key, None)
                except Exception as error:
                    cleanup_failures.append((slot.instance_id, error))

        del self._slots[target:]
        self._orphans.extend(reversed(survivors))
        if survivors:
            halt = EnvironmentPoolError(
                "one or more environments survived burst shrink"
            )
            self._halt_error = halt
            cause = cleanup_failures[0][1] if cleanup_failures else None
            if cause is not None:
                raise halt from cause
            raise halt
        if cleanup_failures:
            instance_id, cause = cleanup_failures[0]
            raise EnvironmentPoolError(
                f"environment {instance_id} failed burst cleanup"
            ) from cause

    @contextmanager
    def burst(self, target: int, *, purpose: str) -> Iterator["EnvironmentPool"]:
        """Temporarily grow for the two V5-approved burst workloads."""

        self._require_active()
        if purpose not in {"prefix_materialization", "assay"}:
            raise ValueError(
                "burst purpose must be 'prefix_materialization' or 'assay'"
            )
        if not PERSISTENT_ENVIRONMENTS <= target <= MAX_ENVIRONMENTS:
            raise ValueError(
                f"burst target must be in "
                f"[{PERSISTENT_ENVIRONMENTS}, {MAX_ENVIRONMENTS}]"
            )
        original = self.size
        try:
            self._grow(target)
        except Exception:
            self._shrink(original)
            raise
        try:
            yield self
        finally:
            self._shrink(original)

    def _harvest_replacements(self) -> None:
        for instance_id, future in tuple(self._pending_replacements.items()):
            if not future.done():
                continue
            del self._pending_replacements[instance_id]
            try:
                future.result()
            except _SlotBootError as boot_error:
                halt = EnvironmentPoolError(
                    f"failed to restart environment {instance_id}"
                )
                self._halt_error = halt
                cause = (
                    boot_error.cleanup_errors[0]
                    if boot_error.cleanup_errors
                    else boot_error.start_error
                )
                raise halt from cause
            except Exception as boot_error:
                halt = EnvironmentPoolError(
                    f"failed to restart environment {instance_id}"
                )
                self._halt_error = halt
                raise halt from boot_error

    def _defer_restart(self, slot_index: int, error: Exception) -> _Slot:
        slot = self._slots[slot_index]
        cleanup_errors, survived = self._stop_process(slot.process)
        if survived:
            halt = EnvironmentPoolError(
                f"crashed environment {slot.instance_id} survived close"
            )
            self._halt_error = halt
            raise halt from (cleanup_errors[0] if cleanup_errors else error)
        if cleanup_errors:
            halt = EnvironmentPoolError(
                f"crashed environment {slot.instance_id} failed cleanup"
            )
            self._halt_error = halt
            raise halt from cleanup_errors[0]
        if self.on_restart is not None:
            try:
                self.on_restart(
                    slot.instance_id,
                    slot.boot_lineage_id,
                    error,
                )
            except Exception as callback_error:
                halt = EnvironmentPoolError(
                    f"restart callback failed for environment {slot.instance_id}"
                )
                self._halt_error = halt
                raise halt from callback_error
        try:
            replacement = self._prepare_slot(slot.instance_id)
            executor = self._replacement_executor
            if executor is None:
                raise EnvironmentPoolError(
                    "replacement executor is not active"
                )
            future = executor.submit(self._boot_slot, replacement)
        except Exception as restart_error:
            halt = self._halt_error or EnvironmentPoolError(
                f"failed to restart environment {slot.instance_id}"
            )
            self._halt_error = halt
            raise halt from restart_error
        self._slots[slot_index] = replacement
        self._pending_replacements[slot.instance_id] = future
        return replacement

    def _accept_frame_reply(
        self,
        slot: _Slot,
        reply: tuple[Any, int, int] | NativeFrameReply,
    ) -> np.ndarray:
        telemetry: bytes | None
        if isinstance(reply, NativeFrameReply):
            frame = reply.frame
            game_tick = reply.game_tick
            action_sequence = reply.action_sequence
            telemetry = reply.telemetry
            if self.sealed_telemetry_callback is None:
                raise EnvironmentPoolError(
                    "native telemetry has no sealed callback"
                )
        else:
            if not isinstance(reply, tuple) or len(reply) != 3:
                raise TypeError(
                    "native frame reply must be a three-item tuple or "
                    "NativeFrameReply"
                )
            frame, game_tick, action_sequence = reply
            telemetry = None
            if self.sealed_telemetry_callback is not None:
                raise EnvironmentPoolError(
                    "sealed callback requires a native telemetry reply"
                )

        if type(game_tick) is not int or type(action_sequence) is not int:
            raise TypeError(
                "native game tick and action sequence must be exact integers"
            )
        if game_tick < 0 or action_sequence < 0:
            raise ValueError(
                "native game tick and action sequence cannot be negative"
            )
        if (
            slot.last_game_tick is not None
            and game_tick <= slot.last_game_tick
        ):
            raise EnvironmentPoolError(
                "native game tick did not advance in FIFO order"
            )
        if (
            slot.last_action_sequence is not None
            and action_sequence != slot.last_action_sequence + 1
        ):
            raise EnvironmentPoolError(
                "native action sequence did not advance by one"
            )

        capture = assert_capture(frame)
        if telemetry is not None:
            assert self.sealed_telemetry_callback is not None
            self.sealed_telemetry_callback(
                slot.instance_id,
                slot.boot_lineage_id,
                telemetry,
            )
        slot.last_game_tick = game_tick
        slot.last_action_sequence = action_sequence
        return capture

    def step(
        self,
        actions: Sequence[ControllerState],
    ) -> tuple[EnvironmentStep, ...]:
        """Pipeline caller-owned actions across the live fleet."""

        if self._actor_service is not None:
            raise EnvironmentPoolError(
                "caller-owned steps cannot be mixed with actor-service "
                "lockstep"
            )
        self._require_active()
        self._raw_step_used = True
        return self._step_actions(actions)

    def _step_actions(
        self,
        actions: Sequence[ControllerState],
    ) -> tuple[EnvironmentStep, ...]:
        """Pipeline one three-native-frame decision across the live fleet."""

        self._require_active()
        self._harvest_replacements()
        validated_actions = tuple(actions)
        if len(validated_actions) != self.size:
            raise ValueError(
                f"expected {self.size} controller states, "
                f"got {len(validated_actions)}"
            )
        if any(
            not isinstance(action, ControllerState)
            for action in validated_actions
        ):
            raise TypeError(
                "every action must be a validated ControllerState"
            )

        send_executor = self._send_executor
        receive_executor = self._receive_executor
        if send_executor is None or receive_executor is None:
            raise EnvironmentPoolError("environment I/O executors are not active")

        pending_instances = set(self._pending_replacements)
        failures: dict[int, Exception] = {}
        send_future_to_index: dict[Future[None], int] = {}
        for index, (slot, action) in enumerate(
            zip(self._slots, validated_actions)
        ):
            if slot.instance_id in pending_instances:
                continue
            try:
                alive = slot.process.alive
            except Exception as error:
                failures[index] = error
                continue
            if not alive:
                failures[index] = EnvironmentPoolError(
                    "native process is not alive"
                )
                continue
            future = send_executor.submit(
                slot.process.send_act_frame,
                action.stick_x,
                action.stick_y,
                action.buttons,
                NATIVE_FRAMES_PER_DECISION,
            )
            send_future_to_index[future] = index
        sent, stalled_sends = wait(
            send_future_to_index,
            timeout=self.receive_timeout_seconds,
        )
        for future in stalled_sends:
            index = send_future_to_index[future]
            failures[index] = TimeoutError(
                "native frame send exceeded the explicit watchdog"
            )
            try:
                self._slots[index].process.abort_transport()
            except Exception:
                pass
        for future in sent:
            index = send_future_to_index[future]
            try:
                future.result()
            except Exception as error:
                failures[index] = error

        received: dict[int, np.ndarray] = {}
        future_to_index: dict[
            Future[tuple[Any, int, int] | NativeFrameReply], int
        ] = {}
        for index, slot in enumerate(self._slots):
            if (
                index not in failures
                and slot.instance_id not in pending_instances
            ):
                future = receive_executor.submit(slot.process.recv_frame)
                future_to_index[future] = index
        done, pending = wait(
            future_to_index,
            timeout=self.receive_timeout_seconds,
        )
        for future in pending:
            index = future_to_index[future]
            failures[index] = TimeoutError(
                "native frame receive exceeded the explicit watchdog"
            )
            try:
                self._slots[index].process.abort_transport()
            except Exception:
                pass
        for future in done:
            index = future_to_index[future]
            try:
                received[index] = self._accept_frame_reply(
                    self._slots[index],
                    future.result(),
                )
            except Exception as error:
                failures[index] = error

        results: list[EnvironmentStep] = []
        for index, slot in enumerate(tuple(self._slots)):
            if slot.instance_id in pending_instances:
                results.append(
                    EnvironmentStep(
                        instance_id=slot.instance_id,
                        environment_seed=slot.environment_seed,
                        generation=slot.generation,
                        boot_lineage_id=slot.boot_lineage_id,
                        replacement_boot_lineage_id=None,
                        controller_state=validated_actions[index],
                        pixels=None,
                        loss_mask=0.0,
                        restarted=False,
                        error="EnvironmentPoolError: replacement boot pending",
                    )
                )
                continue
            error = failures.get(index)
            if error is None:
                results.append(
                    EnvironmentStep(
                        instance_id=slot.instance_id,
                        environment_seed=slot.environment_seed,
                        generation=slot.generation,
                        boot_lineage_id=slot.boot_lineage_id,
                        replacement_boot_lineage_id=None,
                        controller_state=validated_actions[index],
                        pixels=received[index],
                        loss_mask=1.0,
                        restarted=False,
                        error=None,
                    )
                )
                continue
            replacement = self._defer_restart(index, error)
            results.append(
                EnvironmentStep(
                    instance_id=slot.instance_id,
                    environment_seed=slot.environment_seed,
                    generation=slot.generation,
                    boot_lineage_id=slot.boot_lineage_id,
                    replacement_boot_lineage_id=(
                        replacement.boot_lineage_id
                    ),
                    controller_state=validated_actions[index],
                    pixels=None,
                    loss_mask=0.0,
                    restarted=True,
                    error=f"{type(error).__name__}: {error}",
                )
            )
        return tuple(results)

    def bind_actor(self, actor_service: ActorService) -> None:
        """Irreversibly select actor-service lockstep for this lifecycle."""

        from sm64rl.v5.actor_service import ActorService

        self._require_active()
        if not isinstance(actor_service, ActorService):
            raise TypeError("actor_service must be an ActorService")
        if self._raw_step_used:
            raise EnvironmentPoolError(
                "actor-service lockstep cannot begin after caller-owned steps"
            )
        if self._actor_service is None:
            self._actor_service = actor_service
        elif self._actor_service is not actor_service:
            raise EnvironmentPoolError(
                "an active environment pool cannot switch actor services"
            )

    def step_with_actor(
        self,
        actor_service: ActorService,
    ) -> tuple[EnvironmentStep, ...]:
        """Run one lockstep pool tick and prepare the next actor actions.

        Every new lineage first receives neutral decision 0 without inference.
        The returned frame is then part of the synchronous live-slot batch that
        chooses decision 1. Masked or pending replacement slots remain neutral
        and never enter the actor batch.
        """

        from sm64rl.v5.actor_service import ActorInferenceRequest

        self.bind_actor(actor_service)

        self._harvest_replacements()
        neutral = ControllerState(0, 0, 0)
        action_rows: list[ControllerState] = []
        decision_rows: list[int] = []
        for slot in self._slots:
            control = self._actor_controls.get(
                (slot.instance_id, slot.boot_lineage_id)
            )
            if control is None:
                action_rows.append(neutral)
                decision_rows.append(0)
            else:
                action_rows.append(control.controller_state)
                decision_rows.append(control.decision_index)

        results = self._step_actions(action_rows)
        actor_side_started_ns = perf_counter_ns()
        requests: list[ActorInferenceRequest] = []
        for result, decision_index in zip(results, decision_rows):
            key = (result.instance_id, result.boot_lineage_id)
            if result.loss_mask == 1.0:
                assert result.pixels is not None
                requests.append(
                    ActorInferenceRequest(
                        instance_id=result.instance_id,
                        boot_lineage_id=result.boot_lineage_id,
                        decision_index=decision_index + 1,
                        pixels=result.pixels,
                    )
                )
                continue

            if result.restarted:
                actor_service.discard_lineage(
                    instance_id=result.instance_id,
                    boot_lineage_id=result.boot_lineage_id,
                )
                self._actor_controls.pop(key, None)
                assert result.replacement_boot_lineage_id is not None
                replacement_key = (
                    result.instance_id,
                    result.replacement_boot_lineage_id,
                )
                self._actor_controls[replacement_key] = _ActorControl(
                    decision_index=0,
                    controller_state=neutral,
                )
            else:
                self._actor_controls.setdefault(
                    key,
                    _ActorControl(
                        decision_index=0,
                        controller_state=neutral,
                    ),
                )

        if not requests:
            self._last_actor_side_duration_ns = (
                perf_counter_ns() - actor_side_started_ns
            )
            return results
        try:
            inferred = actor_service.infer(requests)
            if (
                not isinstance(inferred, tuple)
                or len(inferred) != len(requests)
                or any(
                    not isinstance(action, FactoredAction)
                    for action in inferred
                )
            ):
                raise EnvironmentPoolError(
                    "actor service returned invalid factored actions"
                )
            next_controls = tuple(
                ControllerState.from_factored_action(action.as_dict())
                for action in inferred
            )
        except Exception as error:
            halt = EnvironmentPoolError(
                "actor inference failed after the environment step"
            )
            self._halt_error = halt
            raise halt from error

        for request, controller_state in zip(requests, next_controls):
            self._actor_controls[request.state_key] = _ActorControl(
                decision_index=request.decision_index,
                controller_state=controller_state,
            )
        self._last_actor_side_duration_ns = (
            perf_counter_ns() - actor_side_started_ns
        )
        return results


__all__ = [
    "ControllerState",
    "EnvironmentPool",
    "EnvironmentPoolError",
    "EnvironmentStep",
    "LineageFactory",
    "MA_SMOKE_ENVIRONMENTS",
    "MAX_ENVIRONMENTS",
    "NATIVE_FRAMES_PER_DECISION",
    "PERSISTENT_ENVIRONMENTS",
    "assert_capture",
]
