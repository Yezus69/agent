"""Fail-closed replay assembly between P-ACT/device IO and P-LEARN.

Only complete 1,024-step buffers are flushed during a live episode (or the
configured ``ReplayStore.shard_steps`` in focused tests). Short shards are
honest episode/abort/process-stop tails. A shard is durable before it reaches
the feature stamper, and it is announced as learner-ready only after the DINO
stamp is atomically visible in the replay catalog.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping
from concurrent.futures import Future
from dataclasses import dataclass, field
from enum import Enum
import hashlib
import math
from queue import Empty, Full, Queue
from threading import Condition, Lock, Thread
import time
from types import MappingProxyType

import numpy as np
import torch
from torch import Tensor

from autodidact.actor.imitation import (
    SELF_IMITATION_ACTION_ARRAY,
    SELF_IMITATION_GOAL_ARRAY,
    SELF_IMITATION_GOAL_ID_ARRAY,
    SELF_IMITATION_LATENT_ARRAY,
    self_imitation_goal_identity,
)
from autodidact.actor.policy import (
    GOAL_TOKEN_DIM,
    PAD_ACTION_DIM,
    contracts_to_action_vectors,
)
from autodidact.actor.service import PActTrace
from autodidact.contracts import Action, EpisodeMeta, Observation
from autodidact.substrate.act import ACT_EMBEDDING_DIM, AUDIO_EMBEDDING_DIM
from autodidact.substrate.stamping import (
    DINO_FEATURE_ARRAY_NAME,
    ReplayFeatureStamper,
)
from autodidact.worldmodel.replay import ReplayStore, ShardInfo
from autodidact.worldmodel.sequences import (
    ACT_EMBEDDING_ARRAY,
    AUDIO_EMBEDDING_ARRAY,
    AUDIT_FRAME_ARRAY,
    CONTINUE_ARRAY,
    GAME_TIME_MS_ARRAY,
    IS_FIRST_ARRAY,
    PREVIOUS_ACTION_ARRAY,
)

DEFAULT_PENDING_SHARDS = 8
DEFAULT_ADMISSION_TIMEOUT_SECONDS = 30.0
_STOP = object()


class ReplayCollectorError(RuntimeError):
    """Base class for replay collector contract and lifecycle failures."""


class ReplayCollectorBackpressureError(ReplayCollectorError):
    """A bounded writer/stamper queue did not admit a shard in time."""


class ReplayCollectorFailedError(ReplayCollectorError):
    """The asynchronous collector service has permanently failed."""

    def __init__(self, cause: BaseException) -> None:
        super().__init__(f"replay collector failed: {cause}")
        self.cause = cause


class EpisodeEndReason(str, Enum):
    COMPLETED = "completed"
    ABORTED = "aborted"
    STOPPED = "stopped"


@dataclass(frozen=True, slots=True)
class ReplayCollectorSnapshot:
    active_episodes: int
    pending_shards: int
    recorded_steps: int
    durable_shards: int
    durable_steps: int
    stamped_shards: int
    stamped_steps: int
    accepting: bool
    stopped: bool
    failed: bool


@dataclass(slots=True)
class _EpisodeCompletion:
    episode_id: str
    goal_id: str
    pending_parts: int = 0
    ended: bool = False


@dataclass(frozen=True, slots=True)
class ReplayEpisodeReceipt:
    """Opaque proof target for one collector-owned terminal episode."""

    episode_id: str
    goal_id: str
    _owner: object = field(repr=False, compare=False)
    _completion: _EpisodeCompletion = field(repr=False, compare=False)


@dataclass(slots=True)
class _EpisodeBuffer:
    env_id: str
    episode_meta: EpisodeMeta
    goal_id: str
    completion: _EpisodeCompletion
    part_index: int = 0
    episode_steps: int = 0
    count: int = 0
    last_game_ms: int | None = None
    terminal_seen: bool = False
    arrays: dict[str, np.ndarray] | None = None


@dataclass(frozen=True, slots=True)
class _ShardJob:
    shard_id: str
    arrays: Mapping[str, np.ndarray]
    episode_meta: EpisodeMeta
    goal_id: str
    step_count: int
    completion: _EpisodeCompletion


def _positive_integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _positive_timeout(value: object, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or float(value) <= 0.0
    ):
        raise ValueError(f"{name} must be a finite positive number")
    return float(value)


def _nonblank(value: object, name: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or value.strip() != value
        or "\x00" in value
    ):
        raise ValueError(f"{name} must be a nonblank unpadded string")
    return value


def _frame_sha256(frame: np.ndarray) -> str:
    return hashlib.sha256(frame.tobytes(order="C")).hexdigest()


def _copy_trace_vector(
    value: object,
    *,
    name: str,
    width: int | None,
) -> np.ndarray:
    if not isinstance(value, Tensor):
        raise TypeError(f"PActTrace.{name} must be a torch.Tensor")
    if value.device.type != "cpu":
        raise ValueError(f"PActTrace.{name} must be an owned CPU tensor")
    if value.dtype != torch.float32 or value.ndim != 1:
        raise TypeError(f"PActTrace.{name} must be a float32 vector")
    if value.shape[0] <= 0 or (width is not None and value.shape[0] != width):
        wanted = "a non-empty vector" if width is None else f"width {width}"
        raise ValueError(f"PActTrace.{name} must have {wanted}")
    if not bool(torch.isfinite(value).all().item()):
        raise ValueError(f"PActTrace.{name} must contain only finite values")
    return np.array(value.detach().contiguous().numpy(), dtype=np.float32, copy=True)


def _new_arrays(capacity: int, *, latent_width: int) -> dict[str, np.ndarray]:
    return {
        AUDIT_FRAME_ARRAY: np.empty((capacity, 90, 160, 3), dtype=np.uint8),
        ACT_EMBEDDING_ARRAY: np.empty((capacity, ACT_EMBEDDING_DIM), dtype=np.float32),
        AUDIO_EMBEDDING_ARRAY: np.empty(
            (capacity, AUDIO_EMBEDDING_DIM), dtype=np.float32
        ),
        PREVIOUS_ACTION_ARRAY: np.empty((capacity, PAD_ACTION_DIM), dtype=np.float32),
        CONTINUE_ARRAY: np.empty((capacity,), dtype=np.float32),
        GAME_TIME_MS_ARRAY: np.empty((capacity,), dtype=np.int64),
        IS_FIRST_ARRAY: np.empty((capacity,), dtype=np.bool_),
        SELF_IMITATION_LATENT_ARRAY: np.empty(
            (capacity, latent_width), dtype=np.float32
        ),
        SELF_IMITATION_GOAL_ARRAY: np.empty(
            (capacity, GOAL_TOKEN_DIM), dtype=np.float32
        ),
        SELF_IMITATION_ACTION_ARRAY: np.empty(
            (capacity, PAD_ACTION_DIM), dtype=np.float32
        ),
        SELF_IMITATION_GOAL_ID_ARRAY: np.empty(
            (capacity, hashlib.sha256().digest_size), dtype=np.uint8
        ),
    }


class ReplayCollector:
    """Assemble exact per-environment traces into durable stamped shards."""

    def __init__(
        self,
        store: ReplayStore,
        stamper: ReplayFeatureStamper,
        *,
        pending_shards: int = DEFAULT_PENDING_SHARDS,
        admission_timeout_seconds: float = DEFAULT_ADMISSION_TIMEOUT_SECONDS,
        on_durable: Callable[[ShardInfo], None] | None = None,
        on_stamped: Callable[[ShardInfo], None] | None = None,
    ) -> None:
        if not isinstance(store, ReplayStore):
            raise TypeError("store must be a ReplayStore")
        if not isinstance(stamper, ReplayFeatureStamper):
            raise TypeError("stamper must be a ReplayFeatureStamper")
        for name, callback in (
            ("on_durable", on_durable),
            ("on_stamped", on_stamped),
        ):
            if callback is not None and not callable(callback):
                raise TypeError(f"{name} must be callable or None")
        self.store = store
        self.stamper = stamper
        self.shard_steps = store.shard_steps
        self.queue_capacity = _positive_integer(pending_shards, "pending_shards")
        self.admission_timeout_seconds = _positive_timeout(
            admission_timeout_seconds,
            "admission_timeout_seconds",
        )
        self._on_durable = on_durable
        self._on_stamped = on_stamped
        self._receipt_owner = object()
        # A producer registers under ``_state`` before waiting for this
        # serialization gate. Shutdown closes registration first, then waits on
        # the finite registered set without ever acquiring this lock.
        self._admission = Lock()
        self._stop_driver = Lock()
        self._state = Condition()
        self._queue: Queue[_ShardJob | object] = Queue(maxsize=self.queue_capacity)
        self._episodes: dict[str, _EpisodeBuffer] = {}
        self._stamp_futures: set[Future[ShardInfo]] = set()
        self._accepting = True
        self._stopping = False
        self._stopped = False
        self._admissions_in_flight = 0
        self._shutdown_tails: deque[_ShardJob] = deque()
        self._shutdown_tails_prepared = False
        self._stop_enqueued = False
        self._fatal_error: BaseException | None = None
        self._abort_writer_work = False
        self._pending_shards = 0
        self._recorded_steps = 0
        self._durable_shards = 0
        self._durable_steps = 0
        self._stamped_shards = 0
        self._stamped_steps = 0
        self._writer = Thread(
            target=self._writer_loop,
            name="replay-collector-writer",
            daemon=False,
        )
        self._writer.start()

    def __enter__(self) -> "ReplayCollector":
        return self

    def __exit__(self, _type: object, _value: object, _traceback: object) -> None:
        self.stop()

    @property
    def pending_shard_count(self) -> int:
        with self._state:
            return self._pending_shards

    @property
    def last_fatal_error(self) -> BaseException | None:
        with self._state:
            return self._fatal_error

    @property
    def stopped(self) -> bool:
        with self._state:
            return self._stopped

    def snapshot(self) -> ReplayCollectorSnapshot:
        with self._state:
            return ReplayCollectorSnapshot(
                active_episodes=len(self._episodes),
                pending_shards=self._pending_shards,
                recorded_steps=self._recorded_steps,
                durable_shards=self._durable_shards,
                durable_steps=self._durable_steps,
                stamped_shards=self._stamped_shards,
                stamped_steps=self._stamped_steps,
                accepting=self._accepting,
                stopped=self._stopped,
                failed=self._fatal_error is not None,
            )

    def begin_episode(
        self,
        env_id: str,
        episode_meta: EpisodeMeta,
        goal_id: str,
    ) -> None:
        selected_env = _nonblank(env_id, "env_id")
        selected_goal = _nonblank(goal_id, "goal_id")
        if type(episode_meta) is not EpisodeMeta:
            raise TypeError("episode_meta must be the canonical EpisodeMeta")
        self._begin_producer_admission()
        try:
            with self._admission:
                with self._state:
                    if selected_env in self._episodes:
                        raise ValueError(
                            f"environment {selected_env!r} already has an episode"
                        )
                    if any(
                        state.episode_meta.episode_id == episode_meta.episode_id
                        for state in self._episodes.values()
                    ):
                        raise ValueError(
                            "one active collector cannot duplicate an episode_id"
                        )
                    self._episodes[selected_env] = _EpisodeBuffer(
                        env_id=selected_env,
                        episode_meta=episode_meta,
                        goal_id=selected_goal,
                        completion=_EpisodeCompletion(
                            episode_id=episode_meta.episode_id,
                            goal_id=selected_goal,
                        ),
                    )
        finally:
            self._finish_producer_admission()

    def record_transition(
        self,
        env_id: str,
        observation: Observation,
        action: Action,
        trace: PActTrace,
        *,
        continue_target: bool,
    ) -> None:
        selected_env = _nonblank(env_id, "env_id")
        if type(observation) is not Observation:
            raise TypeError("observation must be the canonical Observation")
        if type(action) is not Action:
            raise TypeError("action must be the canonical Action")
        if type(trace) is not PActTrace:
            raise TypeError("trace must be the canonical PActTrace")
        if type(continue_target) is not bool:
            raise TypeError("continue_target must be a bool")
        if trace.env_id != selected_env:
            raise ValueError(
                "PActTrace env_id does not match the collector environment"
            )
        if (
            type(trace.newest_frame_sha256) is not str
            or len(trace.newest_frame_sha256) != 64
            or any(
                character not in "0123456789abcdef"
                for character in trace.newest_frame_sha256
            )
        ):
            raise ValueError("PActTrace newest_frame_sha256 is invalid")
        frame = observation.frame_u8
        if (
            type(frame) is not np.ndarray
            or frame.dtype != np.dtype(np.uint8)
            or frame.shape != (90, 160, 3)
        ):
            raise ValueError("observation.frame_u8 must be uint8[90,160,3]")
        owned_frame = np.array(frame, dtype=np.uint8, order="C", copy=True)
        if _frame_sha256(owned_frame) != trace.newest_frame_sha256:
            raise ValueError("Observation pixels do not match the exact P-ACT trace")

        act_embedding = _copy_trace_vector(
            trace.act_embedding,
            name="act_embedding",
            width=ACT_EMBEDDING_DIM,
        )
        audio_embedding = _copy_trace_vector(
            trace.audio_embedding,
            name="audio_embedding",
            width=AUDIO_EMBEDDING_DIM,
        )
        latent = _copy_trace_vector(trace.latent, name="latent", width=None)
        previous_action = _copy_trace_vector(
            trace.previous_action,
            name="previous_action",
            width=PAD_ACTION_DIM,
        )
        action_vector = _copy_trace_vector(
            trace.action_vector,
            name="action_vector",
            width=PAD_ACTION_DIM,
        )
        goal = _copy_trace_vector(trace.goal, name="goal", width=GOAL_TOKEN_DIM)
        expected_action = (
            contracts_to_action_vectors((action,))[0]
            .detach()
            .to(device="cpu", dtype=torch.float32)
            .numpy()
        )
        if not np.allclose(
            action_vector,
            expected_action,
            rtol=0.0,
            atol=1e-6,
        ):
            raise ValueError("written Action does not match the exact P-ACT trace")

        self._begin_producer_admission()
        try:
            job: _ShardJob | None = None
            with self._admission:
                with self._state:
                    try:
                        state = self._episodes[selected_env]
                    except KeyError:
                        raise KeyError(
                            f"environment {selected_env!r} has no active episode"
                        ) from None
                    if state.terminal_seen:
                        raise ValueError(
                            "cannot append after an episode terminal transition"
                        )
                    expected_first = state.episode_steps == 0
                    if (
                        type(trace.is_first) is not bool
                        or trace.is_first != expected_first
                    ):
                        raise ValueError(
                            "PActTrace is_first does not match episode position"
                        )
                    if (
                        state.last_game_ms is not None
                        and observation.t_game_ms <= state.last_game_ms
                    ):
                        raise ValueError(
                            "episode observation time must advance strictly"
                        )
                    if state.arrays is None:
                        state.arrays = _new_arrays(
                            self.shard_steps,
                            latent_width=latent.shape[0],
                        )
                    elif (
                        state.arrays[SELF_IMITATION_LATENT_ARRAY].shape[1]
                        != latent.shape[0]
                    ):
                        raise ValueError(
                            "PActTrace latent width changed within an episode"
                        )
                    row = state.count
                    arrays = state.arrays
                    arrays[AUDIT_FRAME_ARRAY][row] = owned_frame
                    arrays[ACT_EMBEDDING_ARRAY][row] = act_embedding
                    arrays[AUDIO_EMBEDDING_ARRAY][row] = audio_embedding
                    arrays[PREVIOUS_ACTION_ARRAY][row] = previous_action
                    arrays[CONTINUE_ARRAY][row] = float(continue_target)
                    arrays[GAME_TIME_MS_ARRAY][row] = observation.t_game_ms
                    arrays[IS_FIRST_ARRAY][row] = trace.is_first
                    arrays[SELF_IMITATION_LATENT_ARRAY][row] = latent
                    arrays[SELF_IMITATION_GOAL_ARRAY][row] = goal
                    arrays[SELF_IMITATION_ACTION_ARRAY][row] = action_vector
                    arrays[SELF_IMITATION_GOAL_ID_ARRAY][row] = (
                        self_imitation_goal_identity(state.goal_id, 1)[0]
                    )
                    state.count += 1
                    state.episode_steps += 1
                    state.last_game_ms = observation.t_game_ms
                    state.terminal_seen = not continue_target
                    self._recorded_steps += 1
                    if state.count == self.shard_steps:
                        job = self._detach_buffer_locked(state, short_tail=False)
                if job is not None:
                    self._admit_job(job)
        finally:
            self._finish_producer_admission()

    def end_episode(
        self,
        env_id: str,
        *,
        reason: EpisodeEndReason | str,
    ) -> ReplayEpisodeReceipt:
        selected_env = _nonblank(env_id, "env_id")
        try:
            selected_reason = EpisodeEndReason(reason)
        except ValueError as error:
            raise ValueError(f"unknown episode end reason: {reason!r}") from error
        self._begin_producer_admission()
        try:
            job: _ShardJob | None = None
            with self._admission:
                with self._state:
                    try:
                        state = self._episodes.pop(selected_env)
                    except KeyError:
                        raise KeyError(
                            f"environment {selected_env!r} has no active episode"
                        ) from None
                    if (
                        selected_reason is EpisodeEndReason.COMPLETED
                        and state.episode_steps > 0
                        and state.count == 0
                        and not state.terminal_seen
                    ):
                        # The final row was already durably queued as a complete
                        # shard; immutable continuation data cannot be repaired
                        # afterward.
                        self._episodes[selected_env] = state
                        raise ValueError(
                            "a completed episode ending on a shard boundary must "
                            "record its final transition with continue_target=False"
                        )
                    if state.count > 0:
                        if selected_reason in {
                            EpisodeEndReason.COMPLETED,
                            EpisodeEndReason.ABORTED,
                        }:
                            assert state.arrays is not None
                            state.arrays[CONTINUE_ARRAY][state.count - 1] = 0.0
                            state.terminal_seen = True
                        job = self._detach_buffer_locked(state, short_tail=True)
                    state.completion.ended = True
                    receipt = ReplayEpisodeReceipt(
                        episode_id=state.episode_meta.episode_id,
                        goal_id=state.goal_id,
                        _owner=self._receipt_owner,
                        _completion=state.completion,
                    )
                    self._state.notify_all()
                if job is not None:
                    self._admit_job(job)
        finally:
            self._finish_producer_admission()
        return receipt

    def wait_episode(
        self,
        receipt: ReplayEpisodeReceipt,
        timeout_seconds: float | None = None,
    ) -> bool:
        """Wait only for the stamped shards represented by one terminal receipt."""

        if type(receipt) is not ReplayEpisodeReceipt:
            raise TypeError("receipt must be a ReplayEpisodeReceipt")
        if receipt._owner is not self._receipt_owner:
            raise ValueError("receipt belongs to a different replay collector")
        completion = receipt._completion
        if (
            completion.episode_id != receipt.episode_id
            or completion.goal_id != receipt.goal_id
            or not completion.ended
        ):
            raise ValueError("receipt does not identify a terminal collector episode")
        timeout = self._validated_wait_timeout(timeout_seconds)
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._state:
            while completion.pending_parts > 0 and self._fatal_error is None:
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0.0:
                    return False
                self._state.wait(remaining)
            self._raise_if_failed_locked()
            return completion.pending_parts == 0

    def wait(self, timeout_seconds: float | None = None) -> bool:
        """Wait for currently admitted shards to stamp; raise on fatal failure."""

        timeout = self._validated_wait_timeout(timeout_seconds)
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._state:
            while self._pending_shards > 0 and self._fatal_error is None:
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0.0:
                    return False
                self._state.wait(remaining)
            self._raise_if_failed_locked()
            return self._pending_shards == 0

    def stop(self, timeout_seconds: float | None = None) -> None:
        """Stop admission, flush honest tails, and drain writer/stamp work."""

        timeout = self._validated_wait_timeout(timeout_seconds)
        deadline = None if timeout is None else time.monotonic() + timeout
        # Close the registration gate before contending with any producer or
        # another stop caller. Calls already registered are finite and remain
        # authorized to finish; later calls fail immediately.
        with self._state:
            if self._stopped:
                self._raise_if_failed_locked()
                return
            self._accepting = False
            self._stopping = True

        acquired = self._acquire_stop_driver(deadline)
        if not acquired:
            with self._state:
                if self._stopped:
                    self._raise_if_failed_locked()
                    return
                self._set_fatal_locked(
                    TimeoutError("replay collector shutdown driver did not quiesce"),
                    abort_writer_work=False,
                )
                self._raise_if_failed_locked()
        try:
            with self._state:
                if self._stopped:
                    self._raise_if_failed_locked()
                    return
            if not self._wait_admissions_for_stop(deadline):
                with self._state:
                    self._raise_if_failed_locked()

            with self._state:
                self._prepare_shutdown_tails_locked()
            if not self._admit_shutdown_tails(deadline):
                with self._state:
                    self._raise_if_failed_locked()
            if not self._enqueue_stop_for_shutdown(deadline):
                with self._state:
                    self._raise_if_failed_locked()

            self._writer.join(
                None if deadline is None else max(0.0, deadline - time.monotonic())
            )
            if self._writer.is_alive():
                with self._state:
                    self._set_fatal_locked(
                        TimeoutError("replay collector writer did not stop"),
                        abort_writer_work=False,
                    )
                    self._raise_if_failed_locked()
            if not self._wait_pending_for_stop(deadline):
                with self._state:
                    self._raise_if_failed_locked()
            with self._state:
                self._stopped = True
                self._state.notify_all()
                self._raise_if_failed_locked()
        finally:
            self._stop_driver.release()

    @staticmethod
    def _validated_wait_timeout(value: float | None) -> float | None:
        if value is None:
            return None
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or float(value) < 0.0
        ):
            raise ValueError("timeout_seconds must be finite and nonnegative")
        return float(value)

    def _remaining_or_default(self, deadline: float | None) -> float:
        if deadline is None:
            return self.admission_timeout_seconds
        return max(0.0, deadline - time.monotonic())

    def _acquire_stop_driver(self, deadline: float | None) -> bool:
        if deadline is None:
            self._stop_driver.acquire()
            return True
        return self._stop_driver.acquire(
            timeout=max(0.0, deadline - time.monotonic())
        )

    def _begin_producer_admission(self) -> None:
        with self._state:
            self._require_accepting_locked()
            self._admissions_in_flight += 1
            self._state.notify_all()

    def _finish_producer_admission(self) -> None:
        with self._state:
            self._finish_admission_locked()

    def _finish_admission_locked(self) -> None:
        if self._admissions_in_flight <= 0:
            self._set_fatal_locked(
                ReplayCollectorError("replay admission accounting underflow")
            )
            return
        self._admissions_in_flight -= 1
        self._state.notify_all()

    def _wait_admissions_for_stop(self, deadline: float | None) -> bool:
        with self._state:
            while self._admissions_in_flight > 0:
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0.0:
                    self._set_fatal_locked(
                        TimeoutError("replay collector admissions did not quiesce"),
                        abort_writer_work=False,
                    )
                    return False
                self._state.wait(remaining)
            return True

    def _prepare_shutdown_tails_locked(self) -> None:
        if self._shutdown_tails_prepared:
            return
        if not self._abort_writer_work:
            for state in self._episodes.values():
                if state.count > 0:
                    self._shutdown_tails.append(
                        self._detach_buffer_locked(state, short_tail=True)
                    )
                state.completion.ended = True
        else:
            for state in self._episodes.values():
                state.completion.ended = True
        self._episodes.clear()
        self._shutdown_tails_prepared = True
        self._state.notify_all()

    def _discard_shutdown_tails_locked(self) -> None:
        jobs = tuple(self._shutdown_tails)
        discarded = len(jobs)
        if discarded > self._pending_shards:
            self._set_fatal_locked(
                ReplayCollectorError("shutdown tail accounting underflow")
            )
            discarded = self._pending_shards
        self._pending_shards -= discarded
        for job in jobs:
            self._complete_episode_part_locked(job.completion)
        self._shutdown_tails.clear()
        self._state.notify_all()

    def _admit_shutdown_tails(self, deadline: float | None) -> bool:
        while True:
            with self._state:
                if self._abort_writer_work:
                    self._discard_shutdown_tails_locked()
                    return True
                if not self._shutdown_tails:
                    return True
                job = self._shutdown_tails[0]
                self._admissions_in_flight += 1
                self._state.notify_all()
            try:
                self._queue.put(
                    job,
                    timeout=self._remaining_or_default(deadline),
                )
            except Full:
                with self._state:
                    self._finish_admission_locked()
                    if self._abort_writer_work:
                        self._discard_shutdown_tails_locked()
                        return True
                    self._set_fatal_locked(
                        TimeoutError(
                            "replay collector shutdown tail admission did not drain"
                        ),
                        abort_writer_work=False,
                    )
                return False
            except BaseException:
                with self._state:
                    self._finish_admission_locked()
                raise
            with self._state:
                admitted = self._shutdown_tails.popleft()
                self._finish_admission_locked()
                if admitted is not job:
                    self._set_fatal_locked(
                        ReplayCollectorError("shutdown tail admission order changed")
                    )
                    return False

    def _enqueue_stop_for_shutdown(self, deadline: float | None) -> bool:
        with self._state:
            if self._stop_enqueued:
                return True
            if self._abort_writer_work and not self._writer.is_alive():
                self._stop_enqueued = True
                self._state.notify_all()
                return True
        try:
            self._queue.put(
                _STOP,
                timeout=self._remaining_or_default(deadline),
            )
        except Full:
            with self._state:
                self._set_fatal_locked(
                    TimeoutError("replay collector stop signal admission did not drain"),
                    abort_writer_work=False,
                )
            return False
        with self._state:
            self._stop_enqueued = True
            self._state.notify_all()
        return True

    def _require_accepting_locked(self) -> None:
        self._raise_if_failed_locked()
        if not self._accepting:
            raise RuntimeError("replay collector is stopping or stopped")

    def _raise_if_failed_locked(self) -> None:
        if self._fatal_error is not None:
            raise ReplayCollectorFailedError(self._fatal_error) from self._fatal_error

    def _detach_buffer_locked(
        self,
        state: _EpisodeBuffer,
        *,
        short_tail: bool,
    ) -> _ShardJob:
        arrays = state.arrays
        if arrays is None or state.count <= 0:
            raise AssertionError("cannot enqueue an empty replay buffer")
        if short_tail:
            selected = {
                name: np.array(value[: state.count], order="C", copy=True)
                for name, value in arrays.items()
            }
        else:
            if state.count != self.shard_steps:
                raise AssertionError("live episode flush must be a complete shard")
            selected = arrays
        for value in selected.values():
            value.setflags(write=False)
        job = _ShardJob(
            shard_id=(
                f"collector:{state.episode_meta.episode_id}:part:{state.part_index:08d}"
            ),
            arrays=MappingProxyType(selected),
            episode_meta=state.episode_meta,
            goal_id=state.goal_id,
            step_count=state.count,
            completion=state.completion,
        )
        state.part_index += 1
        state.count = 0
        state.arrays = None
        self._pending_shards += 1
        state.completion.pending_parts += 1
        self._state.notify_all()
        return job

    def _admit_job(self, job: _ShardJob) -> None:
        try:
            self._queue.put(job, timeout=self.admission_timeout_seconds)
        except Full as error:
            with self._state:
                self._pending_shards -= 1
                self._complete_episode_part_locked(job.completion)
                failure = ReplayCollectorBackpressureError(
                    "timed out admitting a replay shard to the bounded writer queue"
                )
                self._set_fatal_locked(failure)
            raise ReplayCollectorFailedError(failure) from error

    def _writer_loop(self) -> None:
        while True:
            try:
                item = self._queue.get(timeout=0.1)
            except Empty:
                with self._state:
                    if (
                        self._abort_writer_work
                        and self._admissions_in_flight == 0
                    ):
                        return
                continue
            try:
                if item is _STOP:
                    return
                assert isinstance(item, _ShardJob)
                with self._state:
                    failed = self._abort_writer_work
                if failed:
                    self._complete_pending_job(item.completion)
                    continue
                self._write_and_submit(item)
            except BaseException as error:
                self._set_fatal(error)
                if isinstance(item, _ShardJob):
                    self._complete_pending_job(item.completion)
            finally:
                self._queue.task_done()

    def _write_and_submit(self, job: _ShardJob) -> None:
        durable = self.store.write_shard(
            job.shard_id,
            job.arrays,
            job.episode_meta,
            goal_id=job.goal_id,
        )
        if durable.step_count != job.step_count:
            raise ReplayCollectorError("durable replay step count changed")
        with self._state:
            self._durable_shards += 1
            self._durable_steps += durable.step_count
        if self._on_durable is not None:
            self._on_durable(durable)
        try:
            future = self.stamper.submit(
                durable,
                timeout=self.admission_timeout_seconds,
            )
        except Full as error:
            raise ReplayCollectorBackpressureError(
                "timed out admitting a durable shard to feature stamping"
            ) from error
        with self._state:
            self._stamp_futures.add(future)
        future.add_done_callback(
            lambda completed, expected=durable, completion=job.completion: (
                self._stamp_done(completed, expected, completion)
            )
        )

    def _stamp_done(
        self,
        future: Future[ShardInfo],
        expected: ShardInfo,
        completion: _EpisodeCompletion,
    ) -> None:
        try:
            stamped = future.result()
            if not isinstance(stamped, ShardInfo):
                raise TypeError("feature stamper returned the wrong shard type")
            if (
                stamped.shard_id != expected.shard_id
                or stamped.generation_id != expected.generation_id
            ):
                raise ReplayCollectorError("feature stamp changed shard identity")
            if DINO_FEATURE_ARRAY_NAME not in stamped.array_names:
                raise ReplayCollectorError(
                    "feature stamper did not publish DINO targets"
                )
            with self._state:
                self._stamped_shards += 1
                self._stamped_steps += stamped.step_count
            if self._on_stamped is not None:
                self._on_stamped(stamped)
        except BaseException as error:
            self._set_fatal(error)
        finally:
            with self._state:
                self._stamp_futures.discard(future)
            self._complete_pending_job(completion)

    def _complete_pending_job(self, completion: _EpisodeCompletion) -> None:
        with self._state:
            if self._pending_shards <= 0:
                if self._fatal_error is None:
                    self._set_fatal_locked(
                        ReplayCollectorError("pending shard accounting underflow")
                    )
                return
            self._pending_shards -= 1
            self._complete_episode_part_locked(completion)
            self._state.notify_all()

    def _complete_episode_part_locked(self, completion: _EpisodeCompletion) -> None:
        if completion.pending_parts <= 0:
            if self._fatal_error is None:
                self._set_fatal_locked(
                    ReplayCollectorError("episode part accounting underflow")
                )
            return
        completion.pending_parts -= 1
        self._state.notify_all()

    def _set_fatal(self, error: BaseException) -> None:
        with self._state:
            self._set_fatal_locked(error)

    def _set_fatal_locked(
        self,
        error: BaseException,
        *,
        abort_writer_work: bool = True,
    ) -> None:
        if abort_writer_work:
            self._abort_writer_work = True
        if self._fatal_error is None:
            self._fatal_error = error
            self._accepting = False
        self._state.notify_all()

    def _wait_pending_for_stop(self, deadline: float | None) -> bool:
        with self._state:
            while self._pending_shards > 0:
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0.0:
                    self._set_fatal_locked(
                        TimeoutError("replay collector stamping did not drain"),
                        abort_writer_work=False,
                    )
                    return False
                self._state.wait(remaining)
            return True


__all__ = [
    "DEFAULT_ADMISSION_TIMEOUT_SECONDS",
    "DEFAULT_PENDING_SHARDS",
    "EpisodeEndReason",
    "ReplayCollector",
    "ReplayCollectorBackpressureError",
    "ReplayCollectorError",
    "ReplayCollectorFailedError",
    "ReplayCollectorSnapshot",
    "ReplayEpisodeReceipt",
]
