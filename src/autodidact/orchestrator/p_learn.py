"""Production P-LEARN worker over stamped replay and registered credit."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from enum import Enum
import math
from threading import Condition, Event, RLock, Thread, current_thread
import time
from types import MappingProxyType
from typing import Protocol, runtime_checkable

import torch
from torch import Tensor, nn

from autodidact.actor.imagination import (
    ImaginationTrainer,
    WorldModelImaginationDynamics,
)
from autodidact.actor.imitation import (
    SelfImitationReferenceCohort,
    SelfImitationReferenceEvidence,
    SelfImitationReplaySlice,
    VerifiedSelfImitationBatch,
    copy_verified_self_imitation_reference,
    self_imitation_reference_loss,
)
from autodidact.culture.intrinsic import (
    LearnableDisagreementIntrinsic,
    NoveltyBudgetScope,
)
from autodidact.culture.reward_registry import RegisteredReward, RewardRegistry
from autodidact.worldmodel.model import WorldModelBatch
from autodidact.worldmodel.rssm import RSSMState
from autodidact.worldmodel.sequences import (
    LoadedReplayBatch,
    ReplaySequenceLoader,
    ReplayWindow,
    StampedReplayUnavailableError,
)
from autodidact.worldmodel.trainer import WorldModelTrainer


def _explicit_device(value: torch.device | str) -> torch.device:
    selected = torch.device(value)
    if selected.type == "cuda" and selected.index is None:
        raise ValueError("P-LEARN CUDA device must include an explicit index")
    if selected.type not in {"cpu", "cuda"}:
        raise ValueError("P-LEARN device must be CPU or indexed CUDA")
    return selected


def _positive_seconds(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    selected = float(value)
    if not math.isfinite(selected) or selected <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return selected


def _positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


@dataclass(frozen=True, slots=True)
class PLearnBatchContext:
    """Director modulation and novelty identities for sampled replay rows."""

    goals: Tensor
    salience: Tensor
    novelty_scopes: tuple[NoveltyBudgetScope, ...]


@runtime_checkable
class PLearnContextProvider(Protocol):
    def __call__(self, loaded: LoadedReplayBatch) -> PLearnBatchContext: ...


@dataclass(frozen=True, slots=True)
class InferenceWeightSnapshot:
    """Detached CPU weights safe for asynchronous P-ACT publication."""

    update_count: int
    world_model: Mapping[str, Tensor]
    actor: Mapping[str, Tensor]


@dataclass(frozen=True, slots=True)
class PLearnIntrinsicEvidence:
    """Exact registered intrinsic credit and replay sampled for one update."""

    reward: RegisteredReward
    windows: tuple[ReplayWindow, ...]
    reward_step: int
    update_count: int

    def __post_init__(self) -> None:
        if type(self.reward) is not RegisteredReward:
            raise TypeError("reward must be the canonical RegisteredReward")
        if type(self.windows) is not tuple or not self.windows:
            raise ValueError("windows must be a non-empty ReplayWindow tuple")
        if any(type(window) is not ReplayWindow for window in self.windows):
            raise TypeError("windows must contain canonical ReplayWindow values")
        if (
            isinstance(self.reward_step, bool)
            or not isinstance(self.reward_step, int)
            or self.reward_step < 0
        ):
            raise ValueError("reward_step must be a nonnegative integer")
        if (
            isinstance(self.update_count, bool)
            or not isinstance(self.update_count, int)
            or self.update_count <= 0
        ):
            raise ValueError("update_count must be a positive integer")
        if self.update_count != self.reward_step + 1:
            raise ValueError("update_count must immediately follow reward_step")
        if self.reward.steps != (self.reward_step,):
            raise ValueError("reward provenance does not match reward_step")


@dataclass(frozen=True, slots=True)
class PLearnMetrics:
    update_count: int = 0
    waiting_for_stamped_replay: bool = True
    world_model_total: float | None = None
    world_model_gradient_norm: float | None = None
    actor_total: float | None = None
    actor_gradient_norm: float | None = None
    actor_entropy: float | None = None
    actor_mean_return: float | None = None
    actor_imitation: float | None = None
    actor_imitation_weight: float | None = None
    actor_self_imitation_reference_loss: float | None = None
    actor_reference_return: float | None = None
    self_imitation_reference: SelfImitationReferenceEvidence | None = None
    self_imitation_updates: int = 0
    intrinsic_ensemble_loss: float | None = None
    intrinsic_disagreement_mean: float | None = None
    intrinsic_issued_mean: float | None = None
    intrinsic_gradient_norm: float | None = None
    last_update_seconds: float | None = None
    last_publication_update: int = 0


class PLearnState(str, Enum):
    NEW = "new"
    RUNNING = "running"
    HALTING = "halting"
    HALTED = "halted"
    STOPPING = "stopping"
    STOPPED = "stopped"
    FAILED = "failed"


class PLearnError(RuntimeError):
    """Base class for P-LEARN lifecycle failures."""


class PLearnTerminalError(PLearnError):
    def __init__(self, cause: BaseException) -> None:
        super().__init__(f"P-LEARN worker failed: {type(cause).__name__}: {cause}")
        self.cause = cause


class PLearnShutdownError(PLearnError):
    """The worker did not finish its current optimizer boundary in time."""


class PLearnSelfImitationError(PLearnError):
    """Base class for synchronous self-imitation submission failures."""


class PLearnSelfImitationTimeoutError(PLearnSelfImitationError):
    """A self-imitation submission could not complete before its deadline."""


class PLearnSelfImitationUnavailableError(PLearnSelfImitationError):
    """P-LEARN stopped before a queued self-imitation batch was consumed."""


class PLearnSelfImitationDeferredError(PLearnSelfImitationError):
    """A verified batch remains durable because collapse halted training."""


class PLearnSelfImitationKeyConflictError(PLearnSelfImitationError):
    """One idempotency key was reused for different verified replay."""


class PLearnSelfImitationUpdateError(PLearnSelfImitationError):
    """P-LEARN failed before completing a self-imitation submission."""

    def __init__(self, cause: BaseException) -> None:
        super().__init__(
            "P-LEARN failed before completing self-imitation: "
            f"{type(cause).__name__}: {cause}"
        )
        self.cause = cause


@dataclass(slots=True, eq=False)
class _SelfImitationSubmission:
    batch: VerifiedSelfImitationBatch
    idempotency_key: str | None = None
    claimed: bool = False
    finished: bool = False
    error: BaseException | None = None


class PLearnService:
    """Continuously train ensemble, world model, and actor from live replay.

    The worker waits while no semantically stamped shard exists.  Once one is
    available, one update means all three real optimizer boundaries completed:
    ensemble prediction, world model, then actor/critic imagination.

    Keyed self-imitation deduplication has exactly the lifetime of these live
    actor weights.  There is no durable model checkpoint in this service, so a
    factory restart intentionally creates both fresh weights and a fresh key
    set; replaying the durable actor-success outbox then trains that fresh model.
    """

    def __init__(
        self,
        loader: ReplaySequenceLoader,
        world_model_trainer: WorldModelTrainer,
        imagination_trainer: ImaginationTrainer,
        intrinsic: LearnableDisagreementIntrinsic,
        registry: RewardRegistry,
        context_provider: PLearnContextProvider,
        *,
        device: torch.device | str,
        replay_poll_seconds: float = 0.25,
        publication_callback: Callable[[InferenceWeightSnapshot], object] | None = None,
        publication_interval_updates: int = 100,
        update_callback: Callable[[PLearnMetrics], object] | None = None,
        intrinsic_evidence_callback: (
            Callable[[PLearnIntrinsicEvidence], object] | None
        ) = None,
        self_imitation_queue_capacity: int = 64,
        thread_name: str = "p-learn",
    ) -> None:
        if not isinstance(loader, ReplaySequenceLoader):
            raise TypeError("loader must be ReplaySequenceLoader")
        if not isinstance(world_model_trainer, WorldModelTrainer):
            raise TypeError("world_model_trainer must be WorldModelTrainer")
        if not isinstance(imagination_trainer, ImaginationTrainer):
            raise TypeError("imagination_trainer must be ImaginationTrainer")
        if not isinstance(intrinsic, LearnableDisagreementIntrinsic):
            raise TypeError("intrinsic must be LearnableDisagreementIntrinsic")
        if not isinstance(registry, RewardRegistry):
            raise TypeError("registry must be RewardRegistry")
        if not isinstance(context_provider, PLearnContextProvider):
            raise TypeError("context_provider must be callable")
        if publication_callback is not None and not callable(publication_callback):
            raise TypeError("publication_callback must be callable or None")
        if update_callback is not None and not callable(update_callback):
            raise TypeError("update_callback must be callable or None")
        if intrinsic_evidence_callback is not None and not callable(
            intrinsic_evidence_callback
        ):
            raise TypeError("intrinsic_evidence_callback must be callable or None")
        if not isinstance(thread_name, str) or not thread_name.strip():
            raise ValueError("thread_name must be non-blank")
        selected_device = _explicit_device(device)
        if world_model_trainer.device != selected_device:
            raise ValueError("world-model trainer must use the explicit P-LEARN device")
        if intrinsic.device != selected_device:
            raise ValueError("intrinsic ensemble must use the explicit P-LEARN device")
        if loader.config != world_model_trainer.config:
            raise ValueError("replay loader and world-model trainer configs differ")
        if set(world_model_trainer.model.channel_names) != {intrinsic.channel}:
            raise ValueError(
                "P-LEARN currently requires the model's sole registered head to be "
                "the live intrinsic channel"
            )
        actor = imagination_trainer.actor
        critic = imagination_trainer.critic
        if actor.latent_dim != world_model_trainer.model.latent_dim:
            raise ValueError("actor latent dimension must match the world model")
        if actor.goal_dim != critic.goal_dim:
            raise ValueError("actor and critic goal dimensions must match")
        modules: tuple[tuple[str, nn.Module], ...] = (
            ("world_model", world_model_trainer.model),
            ("actor", actor),
            ("critic", critic),
            ("target_critic", imagination_trainer.target_critic),
            ("intrinsic", intrinsic),
        )
        for name, module in modules:
            devices = {parameter.device for parameter in module.parameters()}
            devices.update(buffer.device for buffer in module.buffers())
            if devices and devices != {selected_device}:
                raise ValueError(f"{name} must be entirely on {selected_device}")
        model_dtypes = {
            parameter.dtype for parameter in world_model_trainer.model.parameters()
        }
        actor_dtypes = {parameter.dtype for parameter in actor.parameters()}
        critic_dtypes = {parameter.dtype for parameter in critic.parameters()}
        if (
            len(model_dtypes) != 1
            or actor_dtypes != model_dtypes
            or critic_dtypes != model_dtypes
        ):
            raise ValueError(
                "world model, actor, and critic must share one training dtype"
            )

        self.loader = loader
        self.world_model_trainer = world_model_trainer
        self.imagination_trainer = imagination_trainer
        self.intrinsic = intrinsic
        self.registry = registry
        self.context_provider = context_provider
        self.device = selected_device
        self.replay_poll_seconds = _positive_seconds(
            replay_poll_seconds,
            "replay_poll_seconds",
        )
        self.publication_callback = publication_callback
        self.publication_interval_updates = _positive_int(
            publication_interval_updates,
            "publication_interval_updates",
        )
        self.update_callback = update_callback
        self.intrinsic_evidence_callback = intrinsic_evidence_callback
        self.self_imitation_queue_capacity = _positive_int(
            self_imitation_queue_capacity,
            "self_imitation_queue_capacity",
        )
        self.thread_name = thread_name.strip()
        self._lock = RLock()
        self._condition = Condition(self._lock)
        self._stop_event = Event()
        self._thread: Thread | None = None
        self._state = PLearnState.NEW
        self._failure: BaseException | None = None
        self._optimizer_boundary_active = False
        self._metrics = PLearnMetrics()
        self._self_imitation_queue: deque[_SelfImitationSubmission] = deque()
        self._active_self_imitation: _SelfImitationSubmission | None = None
        self._keyed_self_imitation: dict[str, _SelfImitationSubmission] = {}
        self._applied_self_imitation: dict[
            str,
            SelfImitationReplaySlice,
        ] = {}
        self._self_imitation_reference: SelfImitationReferenceCohort | None = None

    @property
    def state(self) -> PLearnState:
        with self._lock:
            return self._state

    @property
    def metrics(self) -> PLearnMetrics:
        with self._lock:
            return self._metrics

    @property
    def update_count(self) -> int:
        return self.metrics.update_count

    @property
    def entropy(self) -> float | None:
        return self.metrics.actor_entropy

    @property
    def terminal_failure(self) -> BaseException | None:
        with self._lock:
            return self._failure

    @property
    def pending_self_imitation(self) -> int:
        """Count accepted batches not yet resolved at an optimizer boundary."""

        with self._lock:
            return len(self._self_imitation_queue) + int(
                self._active_self_imitation is not None
            )

    @property
    def applied_self_imitation_keys(self) -> frozenset[str]:
        """Keys applied to this service instance's current actor weights."""

        with self._lock:
            return frozenset(self._applied_self_imitation)

    def start(self) -> "PLearnService":
        with self._condition:
            if self._state is not PLearnState.NEW:
                raise PLearnError(f"cannot start P-LEARN from {self._state.value}")
            self._state = PLearnState.RUNNING
            self._thread = Thread(
                target=self._run,
                name=self.thread_name,
                daemon=False,
            )
            self._thread.start()
            self._condition.notify_all()
        return self

    def halt_training(self, timeout: float | None = None) -> None:
        """Irreversibly halt gradients at an optimizer boundary.

        The worker remains alive so the runtime can keep collecting and retain
        ordinary health supervision.  A submission already claimed by the
        active actor boundary completes exactly once; every unclaimed or later
        submission is released with :class:`PLearnSelfImitationDeferredError`
        so its durable upstream outbox can keep the row pending.
        """

        if timeout is not None:
            timeout = _positive_seconds(timeout, "timeout")
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._condition:
            if current_thread() is self._thread:
                raise PLearnError(
                    "P-LEARN cannot synchronously halt from its optimizer worker"
                )
            if self._failure is not None:
                raise PLearnTerminalError(self._failure) from self._failure
            if self._state is PLearnState.NEW:
                raise PLearnError("P-LEARN has not been started")
            if self._state is PLearnState.HALTED:
                return
            if self._state in {
                PLearnState.STOPPING,
                PLearnState.STOPPED,
                PLearnState.FAILED,
            }:
                raise PLearnError(f"cannot halt P-LEARN from {self._state.value}")
            self._state = PLearnState.HALTING
            self._fail_queued_self_imitation_locked(
                PLearnSelfImitationDeferredError(
                    "P-LEARN collapse halt deferred self-imitation"
                )
            )
            self._condition.notify_all()
            while self._state is PLearnState.HALTING and self._failure is None:
                remaining = self._submission_remaining(deadline)
                if remaining == 0.0:
                    raise PLearnShutdownError(
                        "P-LEARN did not halt at an optimizer boundary before timeout"
                    )
                self._condition.wait(remaining)
            if self._failure is not None:
                raise PLearnTerminalError(self._failure) from self._failure
            if self._state is not PLearnState.HALTED:
                raise PLearnError(
                    f"P-LEARN halt ended in unexpected state {self._state.value}"
                )

    def stop(self, timeout: float | None = None) -> None:
        if timeout is not None:
            timeout = _positive_seconds(timeout, "timeout")
        with self._condition:
            if self._state is PLearnState.NEW:
                self._state = PLearnState.STOPPED
                self._fail_queued_self_imitation_locked(
                    PLearnSelfImitationUnavailableError(
                        "P-LEARN stopped before self-imitation consumption"
                    )
                )
                self._condition.notify_all()
                return
            if self._state is PLearnState.STOPPED:
                return
            if self._state in {
                PLearnState.RUNNING,
                PLearnState.HALTING,
                PLearnState.HALTED,
            }:
                self._state = PLearnState.STOPPING
            self._stop_event.set()
            self._fail_queued_self_imitation_locked(
                PLearnSelfImitationUnavailableError(
                    "P-LEARN stopped before self-imitation consumption"
                )
            )
            thread = self._thread
        if thread is not None and thread is not current_thread():
            thread.join(timeout)
            if thread.is_alive():
                raise PLearnShutdownError(
                    "P-LEARN did not stop at an optimizer boundary before timeout"
                )
        self.raise_if_failed()

    def wait(self, timeout: float | None = None) -> bool:
        if timeout is not None:
            timeout = _positive_seconds(timeout, "timeout")
        with self._lock:
            thread = self._thread
            if self._state is PLearnState.NEW:
                raise PLearnError("P-LEARN has not been started")
        if thread is not None:
            thread.join(timeout)
            if thread.is_alive():
                return False
        self.raise_if_failed()
        return True

    def raise_if_failed(self) -> None:
        failure = self.terminal_failure
        if failure is not None:
            raise PLearnTerminalError(failure) from failure

    def await_updates(self, minimum: int, timeout: float | None = None) -> bool:
        wanted = _positive_int(minimum, "minimum")
        if timeout is not None:
            timeout = _positive_seconds(timeout, "timeout")
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._condition:
            while self._metrics.update_count < wanted and self._failure is None:
                if self._state in {
                    PLearnState.HALTED,
                    PLearnState.STOPPED,
                    PLearnState.FAILED,
                }:
                    break
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0.0:
                    break
                self._condition.wait(remaining)
            failure = self._failure
            reached = self._metrics.update_count >= wanted
        if failure is not None:
            raise PLearnTerminalError(failure) from failure
        return reached

    def submit_self_imitation(
        self,
        batch: VerifiedSelfImitationBatch,
        *,
        idempotency_key: str | None = None,
        timeout: float | None = None,
    ) -> None:
        """Block until ``batch`` participates in a successful actor update.

        Accepted, unfinished submissions are FIFO and bounded by
        ``self_imitation_queue_capacity``.  A deadline can withdraw a batch
        while it is still queued.  Once the learner claims a batch for an
        optimizer boundary, this call waits for that boundary even if the
        deadline passes: returning a timeout for an update that may already
        have applied would let the durable actor-success outbox retry the same
        gradient side effect.  Supplying a nonblank ``idempotency_key`` makes
        concurrent and later same-key calls join or reuse one successful actor
        optimizer application.  The key is bound to the verified replay slice;
        reusing it for different replay fails closed.  A keyed timeout never
        withdraws the shared operation, so a retry can safely rejoin it.
        """

        verified = VerifiedSelfImitationBatch.require_issued(batch)
        if verified.latents.device != self.device:
            raise ValueError(
                "self-imitation batch must use the explicit P-LEARN device"
            )
        selected_key = self._self_imitation_idempotency_key(idempotency_key)
        if timeout is not None:
            if (
                isinstance(timeout, bool)
                or not isinstance(timeout, (int, float))
                or not math.isfinite(float(timeout))
                or float(timeout) < 0.0
            ):
                raise ValueError("timeout must be finite and nonnegative")
        deadline = None if timeout is None else time.monotonic() + float(timeout)
        with self._condition:
            if current_thread() is self._thread:
                raise RuntimeError(
                    "blocking self-imitation submission cannot run on the "
                    "P-LEARN worker"
                )
            if selected_key is not None:
                applied = self._applied_self_imitation.get(selected_key)
                if applied is not None:
                    self._require_matching_self_imitation_key(
                        selected_key,
                        applied,
                        verified.replay_slice,
                    )
                    return
            self._raise_self_imitation_unavailable_locked()
            submission = self._admit_self_imitation_locked(
                verified,
                idempotency_key=selected_key,
                deadline=deadline,
            )
            while not submission.finished:
                if submission.claimed:
                    self._condition.wait()
                    continue
                remaining = self._submission_remaining(deadline)
                if remaining == 0.0:
                    if selected_key is not None:
                        raise PLearnSelfImitationTimeoutError(
                            "timed out waiting for keyed P-LEARN self-imitation; "
                            "the shared operation remains admitted"
                        )
                    self._self_imitation_queue.remove(submission)
                    self._condition.notify_all()
                    raise PLearnSelfImitationTimeoutError(
                        "timed out before P-LEARN claimed the self-imitation batch"
                    )
                self._condition.wait(remaining)

            error = submission.error
        if error is None:
            return
        if isinstance(
            error,
            (
                PLearnSelfImitationDeferredError,
                PLearnSelfImitationUnavailableError,
            ),
        ):
            raise error
        raise PLearnSelfImitationUpdateError(error) from error

    @staticmethod
    def _self_imitation_idempotency_key(value: str | None) -> str | None:
        if value is None:
            return None
        if (
            not isinstance(value, str)
            or not value
            or value != value.strip()
            or "\x00" in value
        ):
            raise ValueError(
                "idempotency_key must be a nonblank trimmed string or None"
            )
        return value

    @staticmethod
    def _require_matching_self_imitation_key(
        key: str,
        expected: SelfImitationReplaySlice,
        actual: SelfImitationReplaySlice,
    ) -> None:
        if actual != expected:
            raise PLearnSelfImitationKeyConflictError(
                f"self-imitation idempotency key {key!r} names different replay"
            )

    def _admit_self_imitation_locked(
        self,
        batch: VerifiedSelfImitationBatch,
        *,
        idempotency_key: str | None,
        deadline: float | None,
    ) -> _SelfImitationSubmission:
        while True:
            if idempotency_key is not None:
                applied = self._applied_self_imitation.get(idempotency_key)
                if applied is not None:
                    self._require_matching_self_imitation_key(
                        idempotency_key,
                        applied,
                        batch.replay_slice,
                    )
                    completed = _SelfImitationSubmission(
                        batch,
                        idempotency_key=idempotency_key,
                        finished=True,
                    )
                    return completed
                existing = self._keyed_self_imitation.get(idempotency_key)
                if existing is not None:
                    self._require_matching_self_imitation_key(
                        idempotency_key,
                        existing.batch.replay_slice,
                        batch.replay_slice,
                    )
                    return existing
            if (
                self._self_imitation_outstanding_locked()
                < self.self_imitation_queue_capacity
            ):
                submission = _SelfImitationSubmission(
                    batch,
                    idempotency_key=idempotency_key,
                )
                self._self_imitation_queue.append(submission)
                if idempotency_key is not None:
                    self._keyed_self_imitation[idempotency_key] = submission
                self._condition.notify_all()
                return submission
            remaining = self._submission_remaining(deadline)
            if remaining == 0.0:
                raise PLearnSelfImitationTimeoutError(
                    "timed out waiting for P-LEARN self-imitation capacity"
                )
            self._condition.wait(remaining)
            if idempotency_key is not None:
                applied = self._applied_self_imitation.get(idempotency_key)
                if applied is not None:
                    self._require_matching_self_imitation_key(
                        idempotency_key,
                        applied,
                        batch.replay_slice,
                    )
                    return _SelfImitationSubmission(
                        batch,
                        idempotency_key=idempotency_key,
                        finished=True,
                    )
            self._raise_self_imitation_unavailable_locked()

    def _run(self) -> None:
        try:
            while not self._stop_event.is_set():
                with self._condition:
                    if self._state is PLearnState.HALTING:
                        self._state = PLearnState.HALTED
                        self._condition.notify_all()
                    while (
                        self._state is PLearnState.HALTED
                        and not self._stop_event.is_set()
                    ):
                        self._condition.wait()
                    if self._stop_event.is_set():
                        break
                try:
                    loaded = self.loader.sample_stamped()
                except StampedReplayUnavailableError:
                    self._set_waiting(True)
                    self._stop_event.wait(self.replay_poll_seconds)
                    continue
                # ``sample_stamped`` pins every exact replay generation until
                # this complete optimizer/evidence boundary returns.  The
                # context must therefore span the intrinsic evidence callback,
                # not merely tensor materialization in the loader.
                with loaded:
                    if not self._begin_optimizer_boundary():
                        continue
                    try:
                        self._set_waiting(False)
                        self._one_update(loaded)
                    finally:
                        self._finish_optimizer_boundary()
        except BaseException as error:
            with self._condition:
                self._failure = error
                self._state = PLearnState.FAILED
                self._stop_event.set()
                self._fail_all_self_imitation_locked(error)
                self._condition.notify_all()
            return
        with self._condition:
            self._state = PLearnState.STOPPED
            self._fail_all_self_imitation_locked(
                PLearnSelfImitationUnavailableError(
                    "P-LEARN stopped before self-imitation consumption"
                )
            )
            self._condition.notify_all()

    @staticmethod
    def _submission_remaining(deadline: float | None) -> float | None:
        if deadline is None:
            return None
        return max(0.0, deadline - time.monotonic())

    def _self_imitation_outstanding_locked(self) -> int:
        return len(self._self_imitation_queue) + int(
            self._active_self_imitation is not None
        )

    def _raise_self_imitation_unavailable_locked(self) -> None:
        if self._failure is not None:
            raise PLearnTerminalError(self._failure) from self._failure
        if self._state in {PLearnState.HALTING, PLearnState.HALTED}:
            raise PLearnSelfImitationDeferredError(
                "P-LEARN training is halted; durable admission must remain pending"
            )
        if self._state is not PLearnState.RUNNING:
            raise PLearnSelfImitationUnavailableError(
                f"cannot submit self-imitation while P-LEARN is {self._state.value}"
            )

    def _begin_optimizer_boundary(self) -> bool:
        with self._condition:
            if self._state is PLearnState.HALTING:
                self._state = PLearnState.HALTED
                self._condition.notify_all()
                return False
            if self._state is not PLearnState.RUNNING or self._stop_event.is_set():
                return False
            if self._optimizer_boundary_active:
                raise RuntimeError("P-LEARN has multiple optimizer boundaries")
            self._optimizer_boundary_active = True
            return True

    def _finish_optimizer_boundary(self) -> None:
        with self._condition:
            if not self._optimizer_boundary_active:
                raise RuntimeError("P-LEARN optimizer boundary ownership was lost")
            self._optimizer_boundary_active = False
            if self._state is PLearnState.HALTING:
                self._state = PLearnState.HALTED
            self._condition.notify_all()

    def _claim_self_imitation(self) -> _SelfImitationSubmission | None:
        with self._condition:
            if self._state is not PLearnState.RUNNING or not self._self_imitation_queue:
                return None
            if self._active_self_imitation is not None:
                raise RuntimeError("P-LEARN has multiple active actor boundaries")
            submission = self._self_imitation_queue.popleft()
            submission.claimed = True
            self._active_self_imitation = submission
            self._condition.notify_all()
            return submission

    def _complete_self_imitation_locked(
        self,
        submission: _SelfImitationSubmission,
        error: BaseException | None,
    ) -> None:
        if self._active_self_imitation is not submission:
            raise RuntimeError("self-imitation completion does not own the boundary")
        self._active_self_imitation = None
        key = submission.idempotency_key
        if key is not None:
            current = self._keyed_self_imitation.get(key)
            if current is not submission:
                raise RuntimeError("keyed self-imitation lost its active ownership")
            del self._keyed_self_imitation[key]
            if error is None:
                self._applied_self_imitation[key] = submission.batch.replay_slice
        submission.error = error
        submission.finished = True
        self._condition.notify_all()

    def _fail_queued_self_imitation_locked(self, error: BaseException) -> None:
        while self._self_imitation_queue:
            submission = self._self_imitation_queue.popleft()
            key = submission.idempotency_key
            if key is not None:
                current = self._keyed_self_imitation.get(key)
                if current is not submission:
                    raise RuntimeError("keyed self-imitation lost its queued ownership")
                del self._keyed_self_imitation[key]
            submission.error = error
            submission.finished = True
        self._condition.notify_all()

    def _fail_all_self_imitation_locked(self, error: BaseException) -> None:
        if self._active_self_imitation is not None:
            self._complete_self_imitation_locked(
                self._active_self_imitation,
                error,
            )
        self._fail_queued_self_imitation_locked(error)

    def _set_waiting(self, waiting: bool) -> None:
        with self._condition:
            if self._metrics.waiting_for_stamped_replay == waiting:
                return
            self._metrics = replace(
                self._metrics,
                waiting_for_stamped_replay=waiting,
            )
            self._condition.notify_all()

    def _one_update(self, loaded: LoadedReplayBatch) -> None:
        started = time.perf_counter()
        with self._lock:
            previous_metrics = self._metrics
            step = previous_metrics.update_count
        context = self.context_provider(loaded)
        goals, salience = self._validate_context(context, loaded)
        batch = loaded.batch.to(
            self.device,
            non_blocking=self.device.type == "cuda",
        )
        intrinsic_result = self.intrinsic.train_and_issue(
            batch.act_embeddings,
            batch.dino_targets,
            step=step,
            salience=salience,
            scopes=context.novelty_scopes,
            valid_mask=batch.loss_mask,
        )
        registered_targets: Mapping[str, RegisteredReward] = (
            {}
            if intrinsic_result.registered is None
            else {self.intrinsic.channel: intrinsic_result.registered}
        )
        world_step = self.world_model_trainer.step(batch, registered_targets)
        submission = self._claim_self_imitation()
        try:
            reference = self._self_imitation_reference
            if reference is None and submission is not None:
                reference = copy_verified_self_imitation_reference(submission.batch)
            actor_step = self._actor_step(
                batch,
                goals,
                salience,
                step,
                imitation=None if submission is None else submission.batch,
            )
            reference_loss, reference_return = self._reference_metrics(reference)
            elapsed = time.perf_counter() - started
            update = step + 1
            metrics = PLearnMetrics(
                update_count=update,
                waiting_for_stamped_replay=False,
                world_model_total=world_step.metrics["loss/total"],
                world_model_gradient_norm=world_step.gradient_norm,
                actor_total=actor_step.total,
                actor_gradient_norm=actor_step.gradient_norm,
                actor_entropy=actor_step.entropy,
                actor_mean_return=actor_step.mean_return,
                actor_imitation=(
                    actor_step.imitation if submission is not None else None
                ),
                actor_imitation_weight=(
                    actor_step.imitation_weight if submission is not None else None
                ),
                actor_self_imitation_reference_loss=reference_loss,
                actor_reference_return=reference_return,
                self_imitation_reference=(
                    None if reference is None else reference.evidence
                ),
                self_imitation_updates=(
                    previous_metrics.self_imitation_updates
                    + int(submission is not None)
                ),
                intrinsic_ensemble_loss=intrinsic_result.ensemble_loss,
                intrinsic_disagreement_mean=intrinsic_result.raw_disagreement_mean,
                intrinsic_issued_mean=intrinsic_result.issued_mean,
                intrinsic_gradient_norm=intrinsic_result.gradient_norm,
                last_update_seconds=elapsed,
                last_publication_update=previous_metrics.last_publication_update,
            )
            if (
                self.intrinsic_evidence_callback is not None
                and intrinsic_result.registered is not None
            ):
                self.intrinsic_evidence_callback(
                    PLearnIntrinsicEvidence(
                        reward=intrinsic_result.registered,
                        windows=loaded.windows,
                        reward_step=step,
                        update_count=update,
                    )
                )
        except BaseException as error:
            if submission is not None:
                with self._condition:
                    self._complete_self_imitation_locked(submission, error)
            raise
        with self._condition:
            if self._self_imitation_reference is None and reference is not None:
                self._self_imitation_reference = reference
            self._metrics = metrics
            if submission is not None:
                self._complete_self_imitation_locked(submission, None)
            self._condition.notify_all()
        if self.update_callback is not None:
            self.update_callback(metrics)
        if (
            self.publication_callback is not None
            and update % self.publication_interval_updates == 0
        ):
            snapshot = self._inference_snapshot(update)
            self.publication_callback(snapshot)
            with self._condition:
                self._metrics = replace(
                    self._metrics,
                    last_publication_update=update,
                )
                self._condition.notify_all()

    def _validate_context(
        self,
        context: PLearnBatchContext,
        loaded: LoadedReplayBatch,
    ) -> tuple[Tensor, Tensor]:
        if not isinstance(context, PLearnBatchContext):
            raise TypeError("context_provider must return PLearnBatchContext")
        batch_size, length = loaded.batch.shape
        goal_dim = self.imagination_trainer.actor.goal_dim
        if not isinstance(context.goals, Tensor) or tuple(context.goals.shape) != (
            batch_size,
            goal_dim,
        ):
            raise ValueError(f"goals must have shape {(batch_size, goal_dim)}")
        if not isinstance(context.salience, Tensor) or tuple(
            context.salience.shape
        ) != (batch_size, length):
            raise ValueError(f"salience must have shape {(batch_size, length)}")
        if len(context.novelty_scopes) != batch_size or not all(
            isinstance(scope, NoveltyBudgetScope) for scope in context.novelty_scopes
        ):
            raise ValueError(
                "novelty_scopes must contain one NoveltyBudgetScope per row"
            )
        if not torch.is_floating_point(context.goals) or not torch.is_floating_point(
            context.salience
        ):
            raise TypeError("goals and salience must be floating point")
        if not bool(torch.isfinite(context.goals).all().item()) or not bool(
            torch.isfinite(context.salience).all().item()
        ):
            raise ValueError("goals and salience must be finite")
        if not bool(
            ((context.salience >= 0.0) & (context.salience <= 1.0)).all().item()
        ):
            raise ValueError("salience must be in [0, 1]")
        dtype = next(self.imagination_trainer.actor.parameters()).dtype
        goals = context.goals.to(device=self.device, dtype=dtype)
        salience = context.salience.to(device=self.device, dtype=torch.float32)
        return goals, salience

    def _actor_step(
        self,
        batch: WorldModelBatch,
        goals: Tensor,
        salience: Tensor,
        step: int,
        *,
        imitation: VerifiedSelfImitationBatch | None = None,
    ):
        model = self.world_model_trainer.model
        model.eval()
        self.imagination_trainer.actor.train()
        self.imagination_trainer.critic.train()
        with torch.no_grad():
            observed = model.observe(batch, sample=False)
            start, last_indexes = _last_posterior_state(
                observed.states.posterior, batch
            )
        row_indexes = torch.arange(batch.shape[0], device=self.device)
        current_salience = salience[row_indexes, last_indexes]
        binder = self.intrinsic.binder(
            step=step,
            salience=current_salience,
        )
        dynamics = WorldModelImaginationDynamics(model, binder)
        with _temporarily_frozen(model):
            rollout = self.imagination_trainer.collect(start, goals, dynamics)
        losses = self.imagination_trainer.losses(
            rollout,
            goals,
            self.registry,
            imitation=imitation,
        )
        return self.imagination_trainer.train_losses(losses)

    def _reference_metrics(
        self,
        reference: SelfImitationReferenceCohort | None,
    ) -> tuple[float | None, float | None]:
        """Measure one immutable success cohort after the optimizer boundary."""

        if reference is None:
            return None, None
        actor = self.imagination_trainer.actor
        critic = self.imagination_trainer.critic
        actor_training = actor.training
        critic_training = critic.training
        actor.eval()
        critic.eval()
        try:
            with torch.inference_mode():
                imitation = self_imitation_reference_loss(
                    actor,
                    reference.latents,
                    reference.goals,
                    reference.actions,
                )
                actor_return = critic.value(
                    reference.latents,
                    reference.goals,
                ).mean()
            return float(imitation.item()), float(actor_return.item())
        finally:
            actor.train(actor_training)
            critic.train(critic_training)

    def _inference_snapshot(self, update: int) -> InferenceWeightSnapshot:
        return InferenceWeightSnapshot(
            update_count=update,
            world_model=_cpu_state_dict(self.world_model_trainer.model),
            actor=_cpu_state_dict(self.imagination_trainer.actor),
        )


def _last_posterior_state(
    sequence: RSSMState,
    batch: WorldModelBatch,
) -> tuple[RSSMState, Tensor]:
    if batch.loss_mask is None:
        indexes = torch.full(
            (batch.shape[0],),
            batch.shape[1] - 1,
            device=sequence.deter.device,
            dtype=torch.long,
        )
    else:
        indexes = batch.loss_mask.to(device=sequence.deter.device).long().sum(dim=1) - 1
        if bool((indexes < 0).any().item()):
            raise ValueError("every replay row must contain at least one valid step")
    rows = torch.arange(batch.shape[0], device=sequence.deter.device)
    return (
        RSSMState(
            deter=sequence.deter[rows, indexes].detach(),
            stoch=sequence.stoch[rows, indexes].detach(),
            logits=sequence.logits[rows, indexes].detach(),
        ),
        indexes,
    )


def _cpu_state_dict(module: nn.Module) -> Mapping[str, Tensor]:
    return MappingProxyType(
        {
            name: value.detach().to(device="cpu", copy=True).contiguous()
            for name, value in module.state_dict().items()
        }
    )


@contextmanager
def _temporarily_frozen(module: nn.Module):
    parameters = tuple(module.parameters())
    previous = tuple(parameter.requires_grad for parameter in parameters)
    try:
        for parameter in parameters:
            parameter.requires_grad_(False)
        yield
    finally:
        for parameter, enabled in zip(parameters, previous):
            parameter.requires_grad_(enabled)


__all__ = [
    "InferenceWeightSnapshot",
    "PLearnBatchContext",
    "PLearnContextProvider",
    "PLearnError",
    "PLearnIntrinsicEvidence",
    "PLearnMetrics",
    "PLearnSelfImitationDeferredError",
    "PLearnSelfImitationError",
    "PLearnSelfImitationKeyConflictError",
    "PLearnSelfImitationTimeoutError",
    "PLearnSelfImitationUnavailableError",
    "PLearnSelfImitationUpdateError",
    "PLearnService",
    "PLearnShutdownError",
    "PLearnState",
    "PLearnTerminalError",
]
