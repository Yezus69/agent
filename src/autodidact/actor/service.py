"""Batched P-ACT inference service and the complete online act pipeline."""

from __future__ import annotations

from concurrent.futures import Future
from dataclasses import dataclass
import hashlib
import math
from queue import Empty, Full, Queue
import threading
import time
from collections.abc import Callable, Mapping
from typing import Final, Protocol, Sequence, runtime_checkable

import torch
from torch import Tensor, nn

from autodidact.contracts import Action
from autodidact.substrate.act import (
    ACT_HEIGHT,
    ACT_WIDTH,
    AUDIO_EMBEDDING_DIM,
    FRAME_STACK_SIZE,
    RGB_CHANNELS,
)
from autodidact.worldmodel.model import WorldModel
from autodidact.worldmodel.rssm import RSSMState

from .policy import (
    ACTION_CHUNK_LEN,
    GOAL_TOKEN_DIM,
    PAD_ACTION_DIM,
    STICK_DIM,
    GoalConditionedActor,
    action_vectors_to_contracts,
    contracts_to_action_vectors,
)

MIN_BATCH_WINDOW_MS: Final = 12.0
MAX_BATCH_WINDOW_MS: Final = 25.0
DEFAULT_BATCH_SIZE: Final = 12


def select_cuda_device_by_name(
    name_fragment: str = "4090",
    *,
    preferred_match: int = 1,
) -> torch.device:
    """Select an explicit CUDA index by advertised GPU name.

    The second matching 4090 is preferred on the development box, leaving the
    first one available to the parallel world-model benchmark.  A sole match is
    still valid.  No ordinal is assumed and no bare ``cuda`` device is returned.
    """

    if not isinstance(name_fragment, str) or not name_fragment.strip():
        raise ValueError("name_fragment must be a non-blank string")
    if (
        isinstance(preferred_match, bool)
        or not isinstance(preferred_match, int)
        or preferred_match < 0
    ):
        raise ValueError("preferred_match must be a nonnegative integer")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    wanted = name_fragment.casefold()
    matches = tuple(
        index
        for index in range(torch.cuda.device_count())
        if wanted in torch.cuda.get_device_name(index).casefold()
    )
    if not matches:
        available = ", ".join(
            f"{index}:{torch.cuda.get_device_name(index)}"
            for index in range(torch.cuda.device_count())
        )
        raise RuntimeError(
            f"no CUDA device name contains {name_fragment!r}; available: {available}"
        )
    index = matches[min(preferred_match, len(matches) - 1)]
    return torch.device("cuda", index)


def _explicit_device(value: torch.device | str) -> torch.device:
    try:
        device = torch.device(value)
    except (TypeError, RuntimeError) as exc:
        raise ValueError("device must be a valid explicit torch device") from exc
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("P-ACT supports only cpu and cuda devices")
    if device.type == "cuda":
        if device.index is None:
            raise ValueError("CUDA device must include an explicit index")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available")
        if not 0 <= device.index < torch.cuda.device_count():
            raise ValueError("CUDA device index is out of range")
    return device


@dataclass(frozen=True, slots=True)
class PActRequest:
    """One environment's complete human-envelope act request."""

    env_id: str
    frames_u8: Tensor
    goal: Tensor
    audio_i16: Tensor | None = None
    is_first: bool = False
    deterministic: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.env_id, str) or not self.env_id.strip():
            raise ValueError("env_id must be a non-blank string")
        if self.env_id != self.env_id.strip():
            raise ValueError("env_id must be trimmed")
        if not isinstance(self.frames_u8, Tensor):
            raise TypeError("frames_u8 must be a torch.Tensor")
        if self.frames_u8.dtype != torch.uint8:
            raise TypeError("frames_u8 must have dtype torch.uint8")
        expected_frames = (
            FRAME_STACK_SIZE,
            ACT_HEIGHT,
            ACT_WIDTH,
            RGB_CHANNELS,
        )
        if tuple(self.frames_u8.shape) != expected_frames:
            raise ValueError(f"frames_u8 must have shape {expected_frames}")
        if (
            not isinstance(self.goal, Tensor)
            or self.goal.ndim != 1
            or self.goal.shape[0] != GOAL_TOKEN_DIM
        ):
            raise ValueError(f"goal must have shape [{GOAL_TOKEN_DIM}]")
        if not torch.is_floating_point(self.goal) or self.goal.is_complex():
            raise TypeError("goal must have a real floating-point dtype")
        if not bool(torch.isfinite(self.goal).all().item()):
            raise ValueError("goal must contain only finite values")
        if self.audio_i16 is not None:
            if not isinstance(self.audio_i16, Tensor):
                raise TypeError("audio_i16 must be a torch.Tensor or None")
            if self.audio_i16.dtype != torch.int16:
                raise TypeError("audio_i16 must have dtype torch.int16")
            if self.audio_i16.ndim != 1 or self.audio_i16.shape[0] <= 0:
                raise ValueError("audio_i16 must have shape [samples]")
        if type(self.is_first) is not bool or type(self.deterministic) is not bool:
            raise TypeError("is_first and deterministic must be bool values")


@dataclass(frozen=True, slots=True)
class PActResponse:
    env_id: str
    action: Action
    latency_ms: float


@dataclass(frozen=True, slots=True)
class PActTrace:
    """Owned learner inputs produced for the exact executed action transition.

    The service response intentionally remains the small public action ABI.  A
    collector that owns an environment may consume this one-shot trace after
    its response completes, binding replay to the encoder/RSSM state that
    actually selected the written action.  Direct internal teachers use
    :meth:`PActPipeline.trace_external_action` to bind the same perception and
    recurrent state to their exact executed action without mislabeling it as an
    actor decision.
    """

    env_id: str
    newest_frame_sha256: str
    act_embedding: Tensor
    audio_embedding: Tensor
    latent: Tensor
    previous_action: Tensor
    action_vector: Tensor
    goal: Tensor
    is_first: bool


def _newest_frame_sha256(frames_u8: Tensor) -> str:
    newest = frames_u8[-1].detach().to(device="cpu").contiguous().numpy()
    return hashlib.sha256(newest.tobytes(order="C")).hexdigest()


def _canonical_executed_vectors(vectors: Tensor) -> Tensor:
    """Match the canonical Action round-trip without copying back to CUDA."""

    # action_vectors_to_contracts canonicalizes from a float32 CPU view: stick
    # axes are clamped and button values are thresholded. Reproduce those exact
    # operations on the inference device so the recurrent prior and trace stay
    # bound to the Action sent to the device, without a CPU -> CUDA rebuild.
    canonical_f32 = vectors.detach().to(dtype=torch.float32)
    executed_f32 = torch.cat(
        (
            canonical_f32[:, :STICK_DIM].clamp(-1.0, 1.0),
            (canonical_f32[:, STICK_DIM:] >= 0.5).to(dtype=torch.float32),
        ),
        dim=-1,
    )
    return executed_f32.to(dtype=vectors.dtype)


def _materialize_trace_columns(*values: Tensor) -> tuple[Tensor, ...]:
    """Materialize several batched trace fields with one packed D2H copy."""

    if not values:
        raise ValueError("trace materialization requires at least one tensor")
    batch_size = values[0].shape[0]
    device = values[0].device
    if any(
        value.ndim != 2
        or value.shape[0] != batch_size
        or value.device != device
        for value in values
    ):
        raise ValueError("trace tensors must be rank-two batches on one device")
    widths = tuple(value.shape[1] for value in values)
    packed = torch.cat(
        tuple(value.detach().to(dtype=torch.float32) for value in values),
        dim=-1,
    ).to(device="cpu", dtype=torch.float32)
    return packed.split(widths, dim=-1)


@dataclass(frozen=True, slots=True)
class LatentBatch:
    """Result of one batched observation filter step."""

    latents: Tensor
    states: tuple[object, ...]


@runtime_checkable
class LatentStateStepper(Protocol):
    """Injectable online recurrent-state boundary used by P-ACT."""

    def step(
        self,
        embeddings: Tensor,
        previous_actions: Tensor,
        is_first: Tensor,
        states: Sequence[object | None],
    ) -> LatentBatch:
        """Filter one observation for every environment in the batch."""


class WorldModelActStepper:
    """Adapter from WP-08's one-step posterior API to P-ACT state ownership."""

    def __init__(self, world_model: WorldModel) -> None:
        if not isinstance(world_model, WorldModel):
            raise TypeError("world_model must be a WorldModel")
        self.world_model = world_model

    @staticmethod
    def _stack_states(
        states: Sequence[object | None],
        initial: RSSMState,
    ) -> RSSMState | None:
        if all(state is None for state in states):
            return None
        resolved: list[RSSMState] = []
        for index, state in enumerate(states):
            if state is None:
                resolved.append(
                    RSSMState(
                        deter=initial.deter[index : index + 1],
                        stoch=initial.stoch[index : index + 1],
                        logits=initial.logits[index : index + 1],
                    )
                )
            elif isinstance(state, RSSMState):
                if state.batch_size != 1:
                    raise ValueError(
                        "stored P-ACT RSSM states must have batch size one"
                    )
                resolved.append(state)
            else:
                raise TypeError("stored state must be RSSMState or None")
        return RSSMState(
            deter=torch.cat([state.deter for state in resolved], dim=0),
            stoch=torch.cat([state.stoch for state in resolved], dim=0),
            logits=torch.cat([state.logits for state in resolved], dim=0),
        )

    @staticmethod
    def _split_state(state: RSSMState) -> tuple[RSSMState, ...]:
        return tuple(
            RSSMState(
                deter=state.deter[index : index + 1].detach(),
                stoch=state.stoch[index : index + 1].detach(),
                logits=state.logits[index : index + 1].detach(),
            )
            for index in range(state.batch_size)
        )

    def step(
        self,
        embeddings: Tensor,
        previous_actions: Tensor,
        is_first: Tensor,
        states: Sequence[object | None],
    ) -> LatentBatch:
        batch_size = int(embeddings.shape[0])
        if len(states) != batch_size:
            raise ValueError("state count must match the embedding batch")
        initial = self.world_model.rssm.initial(
            batch_size,
            device=embeddings.device,
            dtype=embeddings.dtype,
        )
        previous_state = self._stack_states(states, initial)
        posterior = self.world_model.observe_step(
            embeddings,
            previous_actions,
            previous_state,
            is_first,
            sample=False,
        )
        return LatentBatch(
            latents=posterior.feature,
            states=self._split_state(posterior),
        )


class PActPipeline:
    """ActPathEncoder → audio → RSSM posterior → goal actor, batched by env."""

    def __init__(
        self,
        encoder: nn.Module,
        actor: GoalConditionedActor,
        state_stepper: LatentStateStepper,
        *,
        device: torch.device | str,
        audio_encoder: nn.Module | None = None,
    ) -> None:
        if not isinstance(encoder, nn.Module):
            raise TypeError("encoder must be a torch module")
        if not isinstance(actor, GoalConditionedActor):
            raise TypeError("actor must be a GoalConditionedActor")
        if not isinstance(state_stepper, LatentStateStepper):
            raise TypeError("state_stepper must implement LatentStateStepper")
        if audio_encoder is not None and not isinstance(audio_encoder, nn.Module):
            raise TypeError("audio_encoder must be a torch module or None")
        self.device = _explicit_device(device)
        self.encoder = encoder
        self.audio_encoder = audio_encoder
        self.actor = actor
        self.state_stepper = state_stepper
        self.encoder.to(self.device).eval()
        if self.audio_encoder is not None:
            self.audio_encoder.to(self.device).eval()
        self.actor.to(self.device).eval()
        if isinstance(self.state_stepper, WorldModelActStepper):
            self.state_stepper.world_model.to(self.device).eval()
        self._states: dict[str, object] = {}
        self._previous_actions: dict[str, Tensor] = {}
        self._traces: dict[str, PActTrace] = {}
        self._lock = threading.RLock()

    @staticmethod
    def _parameter_dtype(module: nn.Module) -> torch.dtype:
        try:
            return next(module.parameters()).dtype
        except StopIteration:
            return torch.float32

    def _audio_features(
        self, requests: Sequence[PActRequest], dtype: torch.dtype
    ) -> Tensor:
        batch_size = len(requests)
        output = torch.zeros(
            (batch_size, AUDIO_EMBEDDING_DIM),
            device=self.device,
            dtype=dtype,
        )
        present = [
            index for index, item in enumerate(requests) if item.audio_i16 is not None
        ]
        if not present:
            return output
        if self.audio_encoder is None:
            raise ValueError("audio was supplied but P-ACT has no audio encoder")
        maximum_samples = max(
            int(requests[index].audio_i16.shape[0]) for index in present
        )  # type: ignore[union-attr]
        audio_batch = torch.zeros(
            (len(present), maximum_samples),
            dtype=torch.int16,
            device="cpu",
        )
        for row, index in enumerate(present):
            audio = requests[index].audio_i16
            assert audio is not None
            audio_batch[row, : audio.shape[0]].copy_(audio.to(device="cpu"))
        encoded = self.audio_encoder(audio_batch).to(dtype=dtype)
        indices = torch.tensor(present, device=self.device, dtype=torch.long)
        return output.index_copy(0, indices, encoded)

    def reset(self, env_id: str) -> None:
        """Forget one environment's recurrent state and prior action."""

        if not isinstance(env_id, str) or not env_id:
            raise ValueError("env_id must be non-blank")
        with self._lock:
            self._states.pop(env_id, None)
            self._previous_actions.pop(env_id, None)
            self._traces.pop(env_id, None)

    def take_trace(self, env_id: str) -> PActTrace:
        """Consume the trace for the most recently completed decision."""

        if not isinstance(env_id, str) or not env_id:
            raise ValueError("env_id must be non-blank")
        with self._lock:
            try:
                return self._traces.pop(env_id)
            except KeyError:
                raise KeyError(f"no completed P-ACT trace for {env_id!r}") from None

    def take_trace_for_external_action(
        self,
        env_id: str,
        action: Action,
    ) -> PActTrace:
        """Consume one completed decision but bind it to the action executed.

        S2 chooses only after the actor candidate is available.  The posterior
        for that current observation is therefore already correct; rerunning it
        would advance recurrent state twice.  This boundary replaces only the
        candidate action and records that action as the next true prior.
        """

        if not isinstance(env_id, str) or not env_id:
            raise ValueError("env_id must be non-blank")
        if type(action) is not Action:
            raise TypeError("action must be the canonical Action contract")
        if action.chunk_len != ACTION_CHUNK_LEN:
            raise ValueError(
                f"external replay actions must have chunk_len={ACTION_CHUNK_LEN}"
            )
        with self._lock:
            try:
                candidate = self._traces.pop(env_id)
            except KeyError:
                raise KeyError(f"no completed P-ACT trace for {env_id!r}") from None
            return self._replace_trace_action(candidate, action)

    def trace_external_action(
        self,
        request: PActRequest,
        action: Action,
    ) -> PActTrace:
        """Filter one observation and bind it to an exact internal-teacher action.

        S1 and other I2-legal teachers act through the same device boundary but
        do not claim that their actions were sampled by the actor.  This method
        advances the online RSSM with the true previous executed action, then
        replaces only the candidate actor output with the supplied canonical
        four-tick action.  The returned trace is one-shot and is not left in the
        normal actor trace table.
        """

        if type(request) is not PActRequest:
            raise TypeError("request must be a PActRequest")
        if type(action) is not Action:
            raise TypeError("action must be the canonical Action contract")
        if action.chunk_len != ACTION_CHUNK_LEN:
            raise ValueError(
                f"external replay actions must have chunk_len={ACTION_CHUNK_LEN}"
            )
        with self._lock:
            # Actor evaluation is harmless here and keeps one rigorously shared
            # observation/RSSM implementation.  Its candidate action is never
            # exposed or credited as the teacher action.
            self.act_batch((request,))
            candidate = self._traces.pop(request.env_id)
            return self._replace_trace_action(candidate, action)

    def _replace_trace_action(self, candidate: PActTrace, action: Action) -> PActTrace:
        dtype = self._parameter_dtype(self.actor)
        executed = contracts_to_action_vectors(
            (action,),
            device=self.device,
            dtype=dtype,
        )[0]
        self._previous_actions[candidate.env_id] = executed.detach()
        return PActTrace(
            env_id=candidate.env_id,
            newest_frame_sha256=candidate.newest_frame_sha256,
            act_embedding=candidate.act_embedding,
            audio_embedding=candidate.audio_embedding,
            latent=candidate.latent,
            previous_action=candidate.previous_action,
            action_vector=executed.detach().to(
                device="cpu",
                dtype=torch.float32,
            ),
            goal=candidate.goal,
            is_first=candidate.is_first,
        )

    def synchronize_weights(
        self,
        *,
        world_model: Mapping[str, Tensor],
        actor: Mapping[str, Tensor],
    ) -> None:
        """Atomically publish one learner snapshot to the inference occupants."""

        if not isinstance(self.state_stepper, WorldModelActStepper):
            raise RuntimeError("weight publication requires WorldModelActStepper")
        with self._lock, torch.no_grad():
            self.state_stepper.world_model.load_state_dict(world_model, strict=True)
            self.actor.load_state_dict(actor, strict=True)
            self.state_stepper.world_model.eval()
            self.actor.eval()

    @torch.inference_mode()
    def act_batch(self, requests: Sequence[PActRequest]) -> tuple[Action, ...]:
        """Run the full online path for one non-empty unique-env batch."""

        items = tuple(requests)
        if not items or not all(isinstance(item, PActRequest) for item in items):
            raise ValueError("requests must be a non-empty PActRequest sequence")
        env_ids = [item.env_id for item in items]
        if len(env_ids) != len(set(env_ids)):
            raise ValueError("one P-ACT batch may contain each env_id only once")
        with self._lock:
            frames = torch.stack([item.frames_u8 for item in items], dim=0)
            visual = self.encoder(frames)
            model_dtype = visual.dtype
            if isinstance(self.state_stepper, WorldModelActStepper):
                model_dtype = self._parameter_dtype(self.state_stepper.world_model)
            visual = visual.to(device=self.device, dtype=model_dtype)
            audio = self._audio_features(items, model_dtype)
            embeddings = torch.cat((visual, audio), dim=-1)
            reset_flags = tuple(
                item.is_first or item.env_id not in self._states for item in items
            )
            resets = torch.tensor(
                reset_flags,
                device=self.device,
                dtype=torch.bool,
            )
            prior_actions = torch.stack(
                [
                    self._previous_actions.get(
                        item.env_id,
                        torch.zeros(
                            PAD_ACTION_DIM,
                            device=self.device,
                            dtype=model_dtype,
                        ),
                    ).to(device=self.device, dtype=model_dtype)
                    for item in items
                ],
                dim=0,
            )
            prior_actions = torch.where(
                resets[:, None],
                torch.zeros_like(prior_actions),
                prior_actions,
            )
            states = tuple(self._states.get(item.env_id) for item in items)
            latent_batch = self.state_stepper.step(
                embeddings,
                prior_actions,
                resets,
                states,
            )
            if not isinstance(latent_batch, LatentBatch):
                raise TypeError("state_stepper.step must return LatentBatch")
            if latent_batch.latents.shape != (len(items), self.actor.latent_dim):
                raise ValueError("state stepper returned an invalid latent batch")
            if len(latent_batch.states) != len(items):
                raise ValueError("state stepper returned the wrong state count")
            actor_dtype = self._parameter_dtype(self.actor)
            latent = latent_batch.latents.to(device=self.device, dtype=actor_dtype)
            request_goals = torch.stack([item.goal for item in items], dim=0)
            goals = request_goals.to(
                device=self.device,
                dtype=actor_dtype,
            )
            distribution = self.actor(latent, goals)
            if all(item.deterministic for item in items):
                vectors = distribution.mode
            elif not any(item.deterministic for item in items):
                vectors = distribution.sample(straight_through=False).action
            else:
                sampled = distribution.sample(straight_through=False).action
                deterministic = torch.tensor(
                    [item.deterministic for item in items],
                    device=self.device,
                    dtype=torch.bool,
                )
                vectors = torch.where(
                    deterministic[:, None], distribution.mode, sampled
                )
            actions = action_vectors_to_contracts(vectors)
            executed_vectors = _canonical_executed_vectors(vectors)
            (
                trace_visual,
                trace_audio,
                trace_latent,
                trace_previous_actions,
                trace_executed_actions,
            ) = _materialize_trace_columns(
                visual,
                audio,
                latent_batch.latents,
                prior_actions,
                executed_vectors,
            )
            trace_goals = request_goals.detach().to(
                device="cpu",
                dtype=torch.float32,
            )
            for index, item in enumerate(items):
                self._states[item.env_id] = latent_batch.states[index]
                self._previous_actions[item.env_id] = executed_vectors[index].detach()
                self._traces[item.env_id] = PActTrace(
                    env_id=item.env_id,
                    newest_frame_sha256=_newest_frame_sha256(item.frames_u8),
                    act_embedding=trace_visual[index],
                    audio_embedding=trace_audio[index],
                    latent=trace_latent[index],
                    previous_action=trace_previous_actions[index],
                    action_vector=trace_executed_actions[index],
                    goal=trace_goals[index],
                    is_first=reset_flags[index],
                )
            return actions


@runtime_checkable
class PActBatchHandler(Protocol):
    def act_batch(self, requests: Sequence[PActRequest]) -> tuple[Action, ...]:
        """Return one canonical action per request, preserving order."""


@dataclass(slots=True)
class _QueuedRequest:
    request: PActRequest
    future: Future[PActResponse]
    submitted_ns: int


_STOP = object()


class PActService:
    """Bounded Future-based microbatch service with a 12–25 ms window."""

    def __init__(
        self,
        handler: PActBatchHandler,
        *,
        batch_window_ms: float = MIN_BATCH_WINDOW_MS,
        max_batch_size: int = DEFAULT_BATCH_SIZE,
        max_queue_size: int = 4_096,
        clock_ns: Callable[[], int] = time.perf_counter_ns,
    ) -> None:
        if not isinstance(handler, PActBatchHandler):
            raise TypeError("handler must implement PActBatchHandler")
        window = float(batch_window_ms)
        if (
            not math.isfinite(window)
            or not MIN_BATCH_WINDOW_MS <= window <= MAX_BATCH_WINDOW_MS
        ):
            raise ValueError(
                f"batch_window_ms must be in [{MIN_BATCH_WINDOW_MS}, {MAX_BATCH_WINDOW_MS}]"
            )
        for name, value in (
            ("max_batch_size", max_batch_size),
            ("max_queue_size", max_queue_size),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not callable(clock_ns):
            raise TypeError("clock_ns must be callable")
        self.handler = handler
        self.batch_window_ms = window
        self.max_batch_size = max_batch_size
        self._clock_ns = clock_ns
        self._queue: Queue[_QueuedRequest | object] = Queue(maxsize=max_queue_size)
        self._lock = threading.RLock()
        self._thread: threading.Thread | None = None
        self._closed = False

    @property
    def running(self) -> bool:
        with self._lock:
            return self._thread is not None and self._thread.is_alive()

    def start(self) -> "PActService":
        with self._lock:
            if self._closed:
                raise RuntimeError("P-ACT service is closed")
            if self._thread is None:
                self._thread = threading.Thread(
                    target=self._worker,
                    name="autodidact-p-act",
                    daemon=True,
                )
                self._thread.start()
        return self

    def submit(self, request: PActRequest) -> Future[PActResponse]:
        if not isinstance(request, PActRequest):
            raise TypeError("request must be a PActRequest")
        self.start()
        future: Future[PActResponse] = Future()
        queued = _QueuedRequest(
            request=request,
            future=future,
            submitted_ns=self._clock_ns(),
        )
        try:
            self._queue.put_nowait(queued)
        except Full as exc:
            raise RuntimeError("P-ACT request queue is full") from exc
        return future

    def act(
        self, request: PActRequest, *, timeout: float | None = None
    ) -> PActResponse:
        return self.submit(request).result(timeout=timeout)

    def act_many(
        self,
        requests: Sequence[PActRequest],
        *,
        timeout: float | None = None,
    ) -> tuple[PActResponse, ...]:
        items = tuple(requests)
        if not items:
            raise ValueError("requests must be non-empty")
        futures = tuple(self.submit(item) for item in items)
        deadline = None if timeout is None else time.monotonic() + timeout
        results: list[PActResponse] = []
        for future in futures:
            remaining = (
                None if deadline is None else max(0.0, deadline - time.monotonic())
            )
            results.append(future.result(timeout=remaining))
        return tuple(results)

    def _worker(self) -> None:
        stopping = False
        while not stopping:
            first = self._queue.get()
            if first is _STOP:
                self._queue.task_done()
                break
            assert isinstance(first, _QueuedRequest)
            batch = [first]
            deadline_ns = first.submitted_ns + int(self.batch_window_ms * 1_000_000.0)
            while len(batch) < self.max_batch_size:
                remaining_seconds = (deadline_ns - self._clock_ns()) / 1_000_000_000.0
                if remaining_seconds <= 0.0:
                    break
                try:
                    item = self._queue.get(timeout=remaining_seconds)
                except Empty:
                    break
                if item is _STOP:
                    self._queue.task_done()
                    stopping = True
                    break
                assert isinstance(item, _QueuedRequest)
                batch.append(item)
            active = [
                item for item in batch if item.future.set_running_or_notify_cancel()
            ]
            if active:
                try:
                    actions = self.handler.act_batch([item.request for item in active])
                    if len(actions) != len(active):
                        raise RuntimeError(
                            "P-ACT handler returned the wrong action count"
                        )
                    completed_ns = self._clock_ns()
                    for item, action in zip(active, actions):
                        if type(action) is not Action:
                            raise TypeError(
                                "P-ACT handler must return canonical Action values"
                            )
                        item.future.set_result(
                            PActResponse(
                                env_id=item.request.env_id,
                                action=action,
                                latency_ms=(completed_ns - item.submitted_ns)
                                / 1_000_000.0,
                            )
                        )
                except BaseException as exc:
                    for item in active:
                        item.future.set_exception(exc)
            for _item in batch:
                self._queue.task_done()
        self._cancel_remaining()

    def _cancel_remaining(self) -> None:
        while True:
            try:
                item = self._queue.get_nowait()
            except Empty:
                return
            if isinstance(item, _QueuedRequest):
                item.future.cancel()
            self._queue.task_done()

    def close(self, *, wait: bool = True) -> None:
        with self._lock:
            if self._closed:
                thread = self._thread
            else:
                self._closed = True
                thread = self._thread
                if thread is not None:
                    self._queue.put(_STOP)
        if wait and thread is not None and thread is not threading.current_thread():
            thread.join()

    def __enter__(self) -> "PActService":
        return self.start()

    def __exit__(self, *_: object) -> None:
        self.close(wait=True)


def latency_percentile_ms(
    responses: Sequence[PActResponse],
    percentile: float = 0.99,
) -> float:
    """Nearest-rank latency percentile without a NumPy dependency."""

    if not responses:
        raise ValueError("responses must be non-empty")
    quantile = float(percentile)
    if not math.isfinite(quantile) or not 0.0 < quantile <= 1.0:
        raise ValueError("percentile must be in (0, 1]")
    ordered = sorted(float(item.latency_ms) for item in responses)
    index = max(0, math.ceil(quantile * len(ordered)) - 1)
    return ordered[index]


__all__ = [
    "DEFAULT_BATCH_SIZE",
    "LatentBatch",
    "LatentStateStepper",
    "MAX_BATCH_WINDOW_MS",
    "MIN_BATCH_WINDOW_MS",
    "PActBatchHandler",
    "PActPipeline",
    "PActRequest",
    "PActResponse",
    "PActService",
    "PActTrace",
    "WorldModelActStepper",
    "latency_percentile_ms",
    "select_cuda_device_by_name",
]
