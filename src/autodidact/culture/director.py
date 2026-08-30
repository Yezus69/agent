"""Nonblocking continuous Director modulation over owned pixel frames."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import hashlib
import math
import threading
import time
from typing import Annotated, Literal, Protocol, TypeVar
import unicodedata

import numpy as np
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, StringConstraints
import torch
from torch import Tensor

from autodidact.actor.policy import (
    EGOCENTRIC_PARAMS_DIM,
    GOAL_TOKEN_DIM,
    SKILL_EMBEDDING_DIM,
    STYLE_DIM,
    TEXT_EMBEDDING_DIM,
    GoalToken,
)

from .transport import CultureClient


DIRECTOR_MIN_REVISION_INTERVAL_SECONDS = 0.5
DIRECTOR_MAX_REVISION_INTERVAL_SECONDS = 2.0
DIRECTOR_WIRE_MAX_TOKENS = 48
DEFAULT_STANDING_GOAL = "Explore the visible scene and seek novel progress."


class DirectorError(RuntimeError):
    """Base error for continuous Director lifecycle failures."""


class DirectorAlreadyRunningError(DirectorError):
    pass


class DirectorStopTimeoutError(DirectorError):
    pass


def _tuple_from_json_array(value: object) -> object:
    return tuple(value) if isinstance(value, list) else value


FiniteUnitFloat = Annotated[
    float,
    Field(strict=True, ge=-1.0, le=1.0, allow_inf_nan=False),
]
Probability = Annotated[
    float,
    Field(strict=True, ge=0.0, le=1.0, allow_inf_nan=False),
]


class DirectorRevision(BaseModel):
    """Strict canonical output used for one standing-goal revision."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
        allow_inf_nan=False,
    )

    goal_text: Annotated[
        str,
        StringConstraints(
            strip_whitespace=False,
            min_length=1,
            max_length=512,
            pattern=r"^\S(?:.*\S)?$",
        ),
    ]
    egocentric_params: Annotated[
        tuple[FiniteUnitFloat, ...],
        Field(
            min_length=EGOCENTRIC_PARAMS_DIM,
            max_length=EGOCENTRIC_PARAMS_DIM,
        ),
        BeforeValidator(_tuple_from_json_array),
    ]
    style: Annotated[
        tuple[FiniteUnitFloat, ...],
        Field(min_length=STYLE_DIM, max_length=STYLE_DIM),
        BeforeValidator(_tuple_from_json_array),
    ]
    salience: Probability
    intrinsic_gate: bool


class _DirectorWireRevision(BaseModel):
    """Token-minimal, pixel-grounded judgment expanded by the goal engine.

    Raw dense vectors do not belong on the VLM wire.  They made one short
    judgment require roughly 120 generated tokens on the production model,
    which cannot complete inside the Director's 1.75 second transport budget
    under concurrent Culture load.  The VLM still authors the semantic goal,
    salience, and intrinsic gate.  Frozen, namespace-separated goal encoders
    deterministically expand that live goal into the canonical 16+8 vectors.

    The intentionally short field names are part of the latency contract.
    This private model is never a ledger, reward, or public actor contract.
    """

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
        allow_inf_nan=False,
    )

    g: Annotated[
        str,
        StringConstraints(
            strip_whitespace=False,
            min_length=1,
            max_length=96,
            pattern=r"^\S(?:.*\S)?$",
        ),
    ]
    a: Literal[0, 1, 2, 3, 4]
    i: bool = Field(strict=True)


@dataclass(frozen=True, slots=True)
class OwnedPixelFrame:
    """An immutable copy of the latest frame from one runtime-owned stream."""

    owner_id: str
    sequence: int
    frame_u8: np.ndarray

    def __post_init__(self) -> None:
        if (
            not isinstance(self.owner_id, str)
            or not self.owner_id.strip()
            or self.owner_id != self.owner_id.strip()
            or "\x00" in self.owner_id
        ):
            raise ValueError("owner_id must be a nonblank unpadded string")
        if (
            isinstance(self.sequence, bool)
            or not isinstance(self.sequence, int)
            or self.sequence < 0
        ):
            raise ValueError("frame sequence must be a nonnegative integer")
        frame = self.frame_u8
        if (
            not isinstance(frame, np.ndarray)
            or frame.dtype != np.dtype(np.uint8)
            or frame.ndim != 3
            or frame.shape[-1] != 3
            or frame.shape[0] <= 0
            or frame.shape[1] <= 0
        ):
            raise ValueError("frame_u8 must be a nonempty HxWx3 uint8 pixel array")
        owned = np.array(frame, dtype=np.uint8, order="C", copy=True)
        owned.setflags(write=False)
        object.__setattr__(self, "frame_u8", owned)


LatestOwnedFrameProvider = Callable[[], OwnedPixelFrame | None]


DirectorResponseT = TypeVar("DirectorResponseT", bound=BaseModel)


class StructuredDirectorClient(Protocol):
    def complete_model_with_budget(
        self,
        images: list[np.ndarray],
        prompt: str,
        response_model: type[DirectorResponseT],
        *,
        time_budget_seconds: float,
        max_tokens: int | None = None,
    ) -> DirectorResponseT: ...


@dataclass(frozen=True, slots=True)
class DirectorModulation:
    """One atomically published standing modulation snapshot."""

    revision: int
    goal_text: str
    goal_token: GoalToken
    salience: float
    intrinsic_gate: bool
    frame_sequence: int | None
    published_monotonic: float

    def __post_init__(self) -> None:
        if (
            isinstance(self.revision, bool)
            or not isinstance(self.revision, int)
            or self.revision < 0
        ):
            raise ValueError("revision must be a nonnegative integer")
        if not isinstance(self.goal_text, str) or not self.goal_text.strip():
            raise ValueError("goal_text must be nonblank")
        if not isinstance(self.goal_token, GoalToken):
            raise TypeError("goal_token must be a GoalToken")
        packed = self.goal_token.tensor()
        if packed.shape != (GOAL_TOKEN_DIM,) or packed.dtype != torch.float32:
            raise ValueError("goal_token must be one float32[344] token")
        if packed.device.type != "cpu" or not bool(torch.isfinite(packed).all().item()):
            raise ValueError("goal_token must be finite and CPU-resident")
        if (
            isinstance(self.salience, bool)
            or not isinstance(self.salience, (int, float))
            or not math.isfinite(float(self.salience))
            or not 0.0 <= float(self.salience) <= 1.0
        ):
            raise ValueError("salience must be a finite probability")
        if type(self.intrinsic_gate) is not bool:
            raise TypeError("intrinsic_gate must be a bool")
        if self.frame_sequence is not None and (
            isinstance(self.frame_sequence, bool)
            or not isinstance(self.frame_sequence, int)
            or self.frame_sequence < 0
        ):
            raise ValueError("frame_sequence must be nonnegative or None")
        if (
            isinstance(self.published_monotonic, bool)
            or not isinstance(self.published_monotonic, (int, float))
            or not math.isfinite(float(self.published_monotonic))
        ):
            raise ValueError("published_monotonic must be finite")

    @property
    def intrinsic_salience(self) -> float:
        return float(self.salience) if self.intrinsic_gate else 0.0


@dataclass(frozen=True, slots=True)
class DirectorStatus:
    running: bool
    successful_revisions: int
    failed_revisions: int
    last_error: str | None


class FrozenHashTextEncoder:
    """Frozen deterministic character n-gram encoder with no model downloads."""

    def __init__(self, dimension: int, *, namespace: str) -> None:
        if (
            isinstance(dimension, bool)
            or not isinstance(dimension, int)
            or dimension <= 0
        ):
            raise ValueError("text encoder dimension must be a positive integer")
        if (
            not isinstance(namespace, str)
            or not namespace.strip()
            or namespace != namespace.strip()
        ):
            raise ValueError("text encoder namespace must be nonblank and trimmed")
        self.dimension = dimension
        self._namespace = namespace.encode("utf-8")

    def encode(self, text: str) -> Tensor:
        if (
            not isinstance(text, str)
            or not text.strip()
            or text != text.strip()
            or "\x00" in text
        ):
            raise ValueError("text must be a nonblank unpadded string")
        normalized = "^" + unicodedata.normalize("NFKC", text).casefold() + "$"
        values = np.zeros(self.dimension, dtype=np.float32)
        for width in range(2, 6):
            for offset in range(max(0, len(normalized) - width + 1)):
                gram = normalized[offset : offset + width].encode("utf-8")
                digest = hashlib.blake2b(
                    self._namespace + b"\0" + gram,
                    digest_size=16,
                ).digest()
                index = int.from_bytes(digest[:8], "little") % self.dimension
                sign = 1.0 if digest[8] & 1 else -1.0
                values[index] += sign
        norm = float(np.linalg.norm(values))
        if norm == 0.0:
            # This is unreachable for nonblank text but remains deterministic.
            values[0] = 1.0
        else:
            values /= norm
        return torch.from_numpy(values)


class ContinuousDirector:
    """Asynchronous VLM cortex that never blocks P-ACT consumers."""

    def __init__(
        self,
        client: CultureClient | StructuredDirectorClient,
        frame_provider: LatestOwnedFrameProvider,
        *,
        frame_owner_id: str,
        initial_goal_text: str = DEFAULT_STANDING_GOAL,
        revision_interval_seconds: float = 1.0,
        request_budget_seconds: float = 1.75,
        max_tokens: int = DIRECTOR_WIRE_MAX_TOKENS,
        clock: Callable[[], float] = time.monotonic,
        waiter: Callable[[threading.Event, float], bool] | None = None,
    ) -> None:
        complete = getattr(client, "complete_model_with_budget", None)
        if not callable(complete):
            raise TypeError(
                "client must expose CultureClient.complete_model_with_budget"
            )
        if not callable(frame_provider):
            raise TypeError("frame_provider must be callable")
        if (
            not isinstance(frame_owner_id, str)
            or not frame_owner_id.strip()
            or frame_owner_id != frame_owner_id.strip()
        ):
            raise ValueError("frame_owner_id must be nonblank and trimmed")
        if (
            not isinstance(initial_goal_text, str)
            or not initial_goal_text.strip()
            or initial_goal_text != initial_goal_text.strip()
        ):
            raise ValueError("initial_goal_text must be nonblank and trimmed")
        interval = _finite_seconds(
            revision_interval_seconds,
            "revision_interval_seconds",
        )
        if not (
            DIRECTOR_MIN_REVISION_INTERVAL_SECONDS
            <= interval
            <= DIRECTOR_MAX_REVISION_INTERVAL_SECONDS
        ):
            raise ValueError(
                "revision_interval_seconds must be within the 0.5-2.0 cadence"
            )
        budget = _finite_seconds(request_budget_seconds, "request_budget_seconds")
        if budget > DIRECTOR_MAX_REVISION_INTERVAL_SECONDS:
            raise ValueError("request_budget_seconds cannot exceed 2.0 seconds")
        if (
            isinstance(max_tokens, bool)
            or not isinstance(max_tokens, int)
            or not 1 <= max_tokens <= DIRECTOR_WIRE_MAX_TOKENS
        ):
            raise ValueError(
                "max_tokens must be an integer in "
                f"[1, {DIRECTOR_WIRE_MAX_TOKENS}]"
            )
        if not callable(clock):
            raise TypeError("clock must be callable")
        if waiter is not None and not callable(waiter):
            raise TypeError("waiter must be callable")
        self._client = client
        self._provider = frame_provider
        self._frame_owner_id = frame_owner_id
        self._interval = interval
        self._request_budget = budget
        self._max_tokens = max_tokens
        self._clock = clock
        self._waiter = (
            (lambda event, timeout: event.wait(timeout)) if waiter is None else waiter
        )
        self._skill_encoder = FrozenHashTextEncoder(
            SKILL_EMBEDDING_DIM,
            namespace="autodidact-director-skill-v1",
        )
        self._text_encoder = FrozenHashTextEncoder(
            TEXT_EMBEDDING_DIM,
            namespace="autodidact-director-text-v1",
        )
        self._egocentric_encoder = FrozenHashTextEncoder(
            EGOCENTRIC_PARAMS_DIM,
            namespace="autodidact-director-egocentric-v1",
        )
        self._style_encoder = FrozenHashTextEncoder(
            STYLE_DIM,
            namespace="autodidact-director-style-v1",
        )
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._failures = 0
        self._last_error: str | None = None
        published = _clock_read(clock)
        self._modulation = DirectorModulation(
            revision=0,
            goal_text=initial_goal_text,
            goal_token=self._goal_token(
                initial_goal_text,
                egocentric_params=(0.0,) * EGOCENTRIC_PARAMS_DIM,
                style=(0.0,) * STYLE_DIM,
            ),
            salience=1.0,
            intrinsic_gate=True,
            frame_sequence=None,
            published_monotonic=published,
        )

    def start(self) -> None:
        with self._lock:
            if self._thread is not None:
                raise DirectorAlreadyRunningError("Director is already running")
            self._stop_event.clear()
            thread = threading.Thread(
                target=self._run,
                name="autodidact-continuous-director",
                daemon=True,
            )
            self._thread = thread
            thread.start()

    def stop(self, *, timeout_seconds: float = 3.0) -> None:
        timeout = _finite_seconds(timeout_seconds, "timeout_seconds")
        with self._lock:
            thread = self._thread
            if thread is None:
                return
            self._stop_event.set()
        thread.join(timeout)
        if thread.is_alive():
            raise DirectorStopTimeoutError(
                "Director request did not honor its bounded transport timeout"
            )
        with self._lock:
            if self._thread is thread:
                self._thread = None

    def latest(self) -> DirectorModulation:
        """Return a detached copy; callers cannot mutate standing modulation."""

        with self._lock:
            return _copy_modulation(self._modulation)

    def status(self) -> DirectorStatus:
        with self._lock:
            return DirectorStatus(
                running=self._thread is not None and self._thread.is_alive(),
                successful_revisions=self._modulation.revision,
                failed_revisions=self._failures,
                last_error=self._last_error,
            )

    def revise_once(self) -> bool:
        """Attempt one bounded revision while preserving standing state on failure."""

        try:
            owned_frame = self._provider()
            if owned_frame is None:
                return False
            if type(owned_frame) is not OwnedPixelFrame:
                raise TypeError("frame provider must return OwnedPixelFrame or None")
            if owned_frame.owner_id != self._frame_owner_id:
                raise ValueError("frame provider returned a foreign-owned pixel frame")
            standing = self.latest()
            prompt = _director_prompt(standing.goal_text)
            wire_revision = self._client.complete_model_with_budget(
                [owned_frame.frame_u8],
                prompt,
                _DirectorWireRevision,
                time_budget_seconds=self._request_budget,
                max_tokens=self._max_tokens,
            )
            if type(wire_revision) is not _DirectorWireRevision:
                raise TypeError("culture client did not return the Director wire model")
            revision = self._expand_wire_revision(wire_revision)
            published = _clock_read(self._clock)
            next_modulation = DirectorModulation(
                revision=standing.revision + 1,
                goal_text=revision.goal_text,
                goal_token=self._goal_token(
                    revision.goal_text,
                    egocentric_params=revision.egocentric_params,
                    style=revision.style,
                ),
                salience=revision.salience,
                intrinsic_gate=revision.intrinsic_gate,
                frame_sequence=owned_frame.sequence,
                published_monotonic=published,
            )
            with self._lock:
                # Another explicit event-driven call may have published while
                # this request was in flight. Never replace a newer revision.
                if self._modulation.revision != standing.revision:
                    return False
                self._modulation = next_modulation
                self._last_error = None
            return True
        except Exception as error:
            with self._lock:
                self._failures += 1
                self._last_error = f"{type(error).__name__}: {error}"
            return False

    def _run(self) -> None:
        while not self._stop_event.is_set():
            started = _clock_read(self._clock)
            self.revise_once()
            finished = _clock_read(self._clock)
            if finished < started:
                with self._lock:
                    self._failures += 1
                    self._last_error = "DirectorError: Director clock moved backwards"
                delay = self._interval
            else:
                delay = max(0.0, self._interval - (finished - started))
            if self._waiter(self._stop_event, delay):
                break

    def _goal_token(
        self,
        goal_text: str,
        *,
        egocentric_params: tuple[float, ...],
        style: tuple[float, ...],
    ) -> GoalToken:
        return GoalToken(
            skill_embedding=self._skill_encoder.encode(goal_text),
            egocentric_params=torch.tensor(
                egocentric_params,
                dtype=torch.float32,
            ),
            style=torch.tensor(style, dtype=torch.float32),
            text_embedding=self._text_encoder.encode(goal_text),
        )

    def _expand_wire_revision(
        self,
        value: _DirectorWireRevision,
    ) -> DirectorRevision:
        egocentric = self._egocentric_encoder.encode(value.g)
        style = self._style_encoder.encode(value.g)
        return DirectorRevision(
            goal_text=value.g,
            egocentric_params=tuple(float(item) for item in egocentric.tolist()),
            style=tuple(float(item) for item in style.tolist()),
            salience=value.a / 4.0,
            intrinsic_gate=value.i,
        )

    def __enter__(self) -> "ContinuousDirector":
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()


def _director_prompt(standing_goal: str) -> str:
    return (
        "You are the continuous game Director. Inspect only the supplied current "
        "pixel frame. Revise the standing objective for useful frontier progress. "
        "Return the shortest useful JSON judgment: g is one concise human-readable "
        "goal, a is its salience level from 0 (none) through 4 (highest), and i "
        "says whether bounded intrinsic "
        "exploration is currently relevant. The frozen goal engine derives dense "
        "control and style vectors from g. Never "
        "describe emulator memory, coordinates, routes, or hidden state. The "
        f"current standing goal is: {standing_goal}"
    )


def _copy_goal_token(value: GoalToken) -> GoalToken:
    return GoalToken(
        skill_embedding=value.skill_embedding.detach().clone(),
        egocentric_params=value.egocentric_params.detach().clone(),
        style=value.style.detach().clone(),
        text_embedding=value.text_embedding.detach().clone(),
    )


def _copy_modulation(value: DirectorModulation) -> DirectorModulation:
    return DirectorModulation(
        revision=value.revision,
        goal_text=value.goal_text,
        goal_token=_copy_goal_token(value.goal_token),
        salience=value.salience,
        intrinsic_gate=value.intrinsic_gate,
        frame_sequence=value.frame_sequence,
        published_monotonic=value.published_monotonic,
    )


def _clock_read(clock: Callable[[], float]) -> float:
    value = clock()
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DirectorError("Director clock must return a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise DirectorError("Director clock must return a finite number")
    return result


def _finite_seconds(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite positive number")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be a finite positive number")
    return result


__all__ = [
    "DEFAULT_STANDING_GOAL",
    "DIRECTOR_MAX_REVISION_INTERVAL_SECONDS",
    "DIRECTOR_MIN_REVISION_INTERVAL_SECONDS",
    "DIRECTOR_WIRE_MAX_TOKENS",
    "ContinuousDirector",
    "DirectorAlreadyRunningError",
    "DirectorError",
    "DirectorModulation",
    "DirectorRevision",
    "DirectorStatus",
    "DirectorStopTimeoutError",
    "FrozenHashTextEncoder",
    "LatestOwnedFrameProvider",
    "OwnedPixelFrame",
    "StructuredDirectorClient",
]
