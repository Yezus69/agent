"""Native SM64 fixed-seed evaluation for one frozen P-ACT policy.

The production runtime already owns every native SM64 slot.  This module does
not launch another fleet.  Instead it consumes an exclusive device lease from
the live actor collection: that lease seals the current actor episode before
yielding and starts a fresh actor episode after return.  The evaluator replays
the loader-certified boot record before every trial and once more in a
``finally`` block before returning the device.

Evaluation inference is isolated from online weight publication.  A complete
P-ACT snapshot copies the act encoder, optional audio encoder, world model and
actor while the live pipeline lock is held.  The copied modules are immutable,
run through a dedicated bounded P-ACT service, and are hash-checked before
release.
"""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
import copy
import ctypes
from dataclasses import dataclass, replace
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import time
from threading import RLock
from typing import Protocol
import uuid

import numpy as np
from safetensors import SafetensorError, safe_open
from safetensors.torch import save_file
import torch
from torch import Tensor, nn

from autodidact.actor import (
    ACTION_CHUNK_LEN,
    GOAL_TOKEN_DIM,
    GoalConditionedActor,
    PadActionDistribution,
    PActPipeline,
    PActRequest,
    PActService,
    PolicySample,
    WorldModelActStepper,
)
from autodidact.contracts import (
    Action,
    Alarm,
    Edge,
    GoalSpec,
    Observation,
    PlaceNode,
    Verdict,
    VerdictEvidence,
)
from autodidact.culture.checkers import CheckerSandbox
from autodidact.culture.hud_ocr import SM64_HUD_OCR_IDENTITY, Sm64HudOcr
from autodidact.culture.judges import (
    CheckerBinding,
    CheckerJudge,
    PixelClip,
    VLMClipJudge,
)
from autodidact.culture.transport import CultureClient
from autodidact.device.sm64 import SM64_NATIVE_HZ
from autodidact.evalx import EvaluationResult, EvaluationStore, GoalFamilyScore
from autodidact.memory import Ledger, PlaceGraph
from autodidact.worldmodel.device import select_cuda_device_by_name

from .boot import (
    BootRecord,
    BootRecordReplayer,
    BootReplayResult,
    boot_executable_sha256,
)
from .day_cycle_jobs import LiveDayCycleResult, RuntimeDayCycleIntegrityError
from .durable_day_cycle import DayCycleInvocation
from .lifecycle import CancellationToken


class NativeSm64EvaluationError(RuntimeError):
    """Base error for native frozen-policy evaluation."""


class NativeSm64EvaluationCleanupError(NativeSm64EvaluationError):
    """A cleanup boundary failed, retaining every contributing exception."""

    def __init__(
        self,
        message: str,
        *,
        primary_failure: BaseException | None = None,
        cleanup_failures: Sequence[BaseException] = (),
    ) -> None:
        self.primary_failure = primary_failure
        self.cleanup_failures = tuple(cleanup_failures)
        details: list[str] = []
        if primary_failure is not None:
            details.append(
                f"primary failure {type(primary_failure).__name__}: {primary_failure}"
            )
        details.extend(
            f"cleanup failure {index} {type(error).__name__}: {error}"
            for index, error in enumerate(self.cleanup_failures, start=1)
        )
        rendered = message if not details else f"{message} ({'; '.join(details)})"
        super().__init__(rendered)


class NativeSm64EvaluationCancelled(NativeSm64EvaluationError):
    """The shared runtime cancellation boundary stopped an evaluation."""


def _nonblank(value: object, name: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or value.strip() != value
        or "\x00" in value
    ):
        raise ValueError(f"{name} must be a nonblank unpadded string")
    return value


def _nonnegative(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _positive(value: object, name: str) -> int:
    selected = _nonnegative(value, name)
    if selected == 0:
        raise ValueError(f"{name} must be positive")
    return selected


def _positive_finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite positive number")
    selected = float(value)
    if not math.isfinite(selected) or selected <= 0.0:
        raise ValueError(f"{name} must be a finite positive number")
    return selected


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def _sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _lower_sha256(value: object, name: str) -> str:
    selected = _nonblank(value, name)
    if len(selected) != 64 or any(
        character not in "0123456789abcdef" for character in selected
    ):
        raise ValueError(f"{name} must be a lowercase SHA-256")
    return selected


@dataclass(frozen=True, slots=True)
class NativeSm64EvaluationBounds:
    """Hard per-seed limits and the immutable nightly seed set."""

    seeds: tuple[int, ...]
    max_actions: int
    max_play_simulated_ms: int
    max_wall_seconds: float
    action_timeout_seconds: float
    clip_max_frames: int = 64
    expected_initial_stars: int = 0
    target_stars: int = 1
    minimum_successful_seeds: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.seeds, tuple) or not self.seeds:
            raise ValueError("seeds must be a nonempty tuple")
        if any(
            isinstance(seed, bool)
            or not isinstance(seed, int)
            or not 0 <= seed <= (2**63 - 1)
            for seed in self.seeds
        ):
            raise ValueError("seeds must contain non-negative signed 64-bit integers")
        if len(self.seeds) != len(set(self.seeds)):
            raise ValueError("evaluation seeds must be unique")
        _positive(self.max_actions, "max_actions")
        minimum_chunk_ms = math.ceil(ACTION_CHUNK_LEN * 1_000 / SM64_NATIVE_HZ)
        if (
            _positive(
                self.max_play_simulated_ms,
                "max_play_simulated_ms",
            )
            < minimum_chunk_ms
        ):
            raise ValueError(
                "max_play_simulated_ms must allow one complete actor action chunk"
            )
        _positive_finite(self.max_wall_seconds, "max_wall_seconds")
        _positive_finite(self.action_timeout_seconds, "action_timeout_seconds")
        if _positive(self.clip_max_frames, "clip_max_frames") < 2:
            raise ValueError(
                "clip_max_frames must preserve baseline and outcome frames"
            )
        _nonnegative(self.expected_initial_stars, "expected_initial_stars")
        _positive(self.target_stars, "target_stars")
        minimum_successes = _positive(
            self.minimum_successful_seeds,
            "minimum_successful_seeds",
        )
        if minimum_successes > len(self.seeds):
            raise ValueError("minimum_successful_seeds cannot exceed seed count")

    @classmethod
    def from_m1_thresholds(
        cls,
        thresholds: object,
        *,
        max_wall_seconds: float,
        action_timeout_seconds: float,
        clip_max_frames: int = 64,
        expected_initial_stars: int = 0,
    ) -> "NativeSm64EvaluationBounds":
        """Bind the fixed suite directly to the accepted M1 configuration."""

        try:
            eval_runs = _positive(getattr(thresholds, "eval_runs"), "eval_runs")
            minimum_successes = _positive(
                getattr(thresholds, "min_successes"),
                "min_successes",
            )
            target_stars = _positive(
                getattr(thresholds, "target_stars"),
                "target_stars",
            )
            max_play_seconds = _positive(
                getattr(thresholds, "max_play_seconds"),
                "max_play_seconds",
            )
        except AttributeError as error:
            raise TypeError("thresholds must provide the accepted M1 fields") from error
        max_play_ms = max_play_seconds * 1_000
        max_actions = max(
            1,
            (max_play_ms * SM64_NATIVE_HZ) // (1_000 * ACTION_CHUNK_LEN),
        )
        return cls(
            seeds=tuple(range(eval_runs)),
            max_actions=max_actions,
            max_play_simulated_ms=max_play_ms,
            max_wall_seconds=max_wall_seconds,
            action_timeout_seconds=action_timeout_seconds,
            clip_max_frames=clip_max_frames,
            expected_initial_stars=expected_initial_stars,
            target_stars=target_stars,
            minimum_successful_seeds=minimum_successes,
        )


@dataclass(frozen=True, slots=True)
class NativeSm64EvaluationSuiteCompatibility:
    """One explicitly reconstructed compatible predecessor suite.

    Suite migration is intentionally narrower than arbitrary digest drift.  A
    caller may name only the predecessor goal authorities and per-seed wall
    bound; every other suite field, including the exact ordered seed set, is
    inherited from the replacement suite and must reproduce the pinned digest.
    """

    authority_id: str
    superseded_goal_authority_ids: tuple[str, ...]
    superseded_max_wall_seconds: float

    def __post_init__(self) -> None:
        _nonblank(self.authority_id, "authority_id")
        if (
            not isinstance(self.superseded_goal_authority_ids, tuple)
            or not self.superseded_goal_authority_ids
        ):
            raise ValueError("superseded_goal_authority_ids must be a nonempty tuple")
        for value in self.superseded_goal_authority_ids:
            _nonblank(value, "superseded_goal_authority_id")
        _positive_finite(
            self.superseded_max_wall_seconds,
            "superseded_max_wall_seconds",
        )


@dataclass(frozen=True, slots=True)
class CheckerVlmEvaluationOutcome:
    """One accepted checker/VLM pair over the exact same pixel clip."""

    checker: Verdict
    vlm: Verdict

    def __post_init__(self) -> None:
        if not isinstance(self.checker, Verdict) or self.checker.source != "checker":
            raise TypeError("checker must be a source='checker' Verdict")
        if not isinstance(self.vlm, Verdict) or self.vlm.source != "vlm":
            raise TypeError("vlm must be a source='vlm' Verdict")
        if (
            self.checker.goal_id != self.vlm.goal_id
            or self.checker.episode_id != self.vlm.episode_id
        ):
            raise ValueError("checker and VLM verdict identities must match")

    @property
    def achieved(self) -> bool:
        return self.checker.result == "achieved" and self.checker.flips == 0

    @property
    def agrees(self) -> bool:
        return self.checker.result == self.vlm.result


class EvaluationOutcomeJudge(Protocol):
    @property
    def authority_id(self) -> str: ...

    def evaluate(
        self,
        goal: GoalSpec,
        episode_id: str,
        clip: PixelClip,
        *,
        reward_step: int,
        timeout_seconds: float,
        cancellation: CancellationToken | None,
    ) -> CheckerVlmEvaluationOutcome: ...


@dataclass(frozen=True, slots=True)
class NativeSm64EvaluationGoal:
    """One fixed goal-family member and its accepted outcome authorities."""

    family: str
    goal: GoalSpec
    goal_token: np.ndarray | Tensor
    judge: EvaluationOutcomeJudge

    def __post_init__(self) -> None:
        family = _nonblank(self.family, "family")
        if not isinstance(self.goal, GoalSpec):
            raise TypeError("goal must be the canonical GoalSpec")
        value = self.goal_token
        if isinstance(value, Tensor):
            value = value.detach().to(device="cpu", dtype=torch.float32).numpy()
        if not isinstance(value, np.ndarray):
            raise TypeError("goal_token must be a NumPy array or torch Tensor")
        token = np.array(value, dtype=np.float32, order="C", copy=True)
        if token.shape != (GOAL_TOKEN_DIM,) or not np.isfinite(token).all():
            raise ValueError(f"goal_token must be finite float32[{GOAL_TOKEN_DIM}]")
        token.setflags(write=False)
        if not callable(getattr(self.judge, "evaluate", None)):
            raise TypeError("judge must provide evaluate()")
        _nonblank(getattr(self.judge, "authority_id", None), "judge.authority_id")
        object.__setattr__(self, "family", family)
        object.__setattr__(self, "goal_token", token)


class _CaptureOnlyVerdictLedger:
    def __init__(self) -> None:
        self.items: list[tuple[Verdict, str | None]] = []

    def reset(self) -> None:
        self.items.clear()

    def append_verdict(
        self,
        verdict: Verdict,
        *,
        event_id: str | None = None,
    ) -> PolicySample:
        if not isinstance(verdict, Verdict):
            raise TypeError("captured judge payload must be a Verdict")
        self.items.append((verdict, event_id))
        return verdict


class _BudgetedCultureClient(CultureClient):
    """Present CultureClient's accepted API with a hard per-call wall budget."""

    def __init__(self, delegate: CultureClient, budget_seconds: float) -> None:
        # Intentionally do not construct another transport.  VLMClipJudge has
        # an exact CultureClient type boundary, while this adapter delegates to
        # the already configured client and its bounded completion API.
        self._delegate = delegate
        self._budget_seconds = _positive_finite(
            budget_seconds,
            "budget_seconds",
        )

    @property
    def spec(self) -> object:
        return self._delegate.spec

    def complete_model(
        self,
        images: object,
        prompt: str,
        response_model: object,
        *,
        max_tokens: int | None = None,
    ) -> object:
        return self._delegate.complete_model_with_budget(
            images,
            prompt,
            response_model,
            time_budget_seconds=self._budget_seconds,
            max_tokens=max_tokens,
        )


class CheckerVlmEvaluationJudge:
    """Run accepted checker and VLM judges without publishing training verdicts."""

    def __init__(
        self,
        binding: CheckerBinding,
        sandbox: CheckerSandbox,
        client: CultureClient,
        *,
        max_vlm_wall_seconds: float = 5.0,
        vlm_max_tokens: int | None = None,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        if not isinstance(binding, CheckerBinding):
            raise TypeError("binding must be an accepted CheckerBinding")
        if not isinstance(sandbox, CheckerSandbox):
            raise TypeError("sandbox must be the accepted CheckerSandbox")
        if not isinstance(client, CultureClient):
            raise TypeError("client must be the configured CultureClient")
        if vlm_max_tokens is not None:
            _positive(vlm_max_tokens, "vlm_max_tokens")
        if not callable(monotonic):
            raise TypeError("monotonic must be callable")
        binding.verify()
        self._capture = _CaptureOnlyVerdictLedger()
        self._checker = CheckerJudge(binding, sandbox=sandbox, ledger=self._capture)
        self._client = client
        self._max_vlm_wall_seconds = _positive_finite(
            max_vlm_wall_seconds,
            "max_vlm_wall_seconds",
        )
        self._vlm_max_tokens = vlm_max_tokens
        self._monotonic = monotonic
        authority = {
            "checker_id": binding.checker_id,
            "checker_validation_digest": binding.validation_digest,
            "reward_channel": binding.channel.channel,
            "vlm_backend": client.spec.backend,
            "vlm_model_id": client.spec.model_id,
            "vlm_revision": client.spec.revision,
            "vlm_max_tokens": vlm_max_tokens,
            "vlm_wall_budget_seconds": self._max_vlm_wall_seconds,
            "version": 1,
        }
        self._authority_id = (
            f"checker-vlm-sha256:{_sha256(_canonical_bytes(authority))}"
        )
        self._lock = RLock()

    @property
    def authority_id(self) -> str:
        return self._authority_id

    def evaluate(
        self,
        goal: GoalSpec,
        episode_id: str,
        clip: PixelClip,
        *,
        reward_step: int,
        timeout_seconds: float,
        cancellation: CancellationToken | None,
    ) -> CheckerVlmEvaluationOutcome:
        timeout = _positive_finite(timeout_seconds, "timeout_seconds")
        if cancellation is not None and cancellation.cancelled:
            raise NativeSm64EvaluationCancelled(
                "native evaluation cancelled before checker judgment"
            )
        with self._lock:
            started = self._monotonic()
            self._capture.reset()
            checker = self._checker.evaluate(
                goal,
                episode_id,
                clip,
                reward_step=reward_step,
            )
            if cancellation is not None and cancellation.cancelled:
                raise NativeSm64EvaluationCancelled(
                    "native evaluation cancelled between checker and VLM judgment"
                )
            remaining = timeout - (self._monotonic() - started)
            if remaining <= 0.0:
                raise NativeSm64EvaluationError(
                    "checker exhausted the native evaluation judgment bound"
                )
            client = _BudgetedCultureClient(
                self._client,
                min(remaining, self._max_vlm_wall_seconds),
            )
            vlm = VLMClipJudge(
                client,
                ledger=self._capture,
                max_tokens=self._vlm_max_tokens,
            ).evaluate(goal, episode_id, clip)
            if self._monotonic() - started > timeout:
                raise NativeSm64EvaluationError(
                    "checker/VLM judgment exceeded its native evaluation bound"
                )
            if cancellation is not None and cancellation.cancelled:
                raise NativeSm64EvaluationCancelled(
                    "native evaluation cancelled during VLM judgment"
                )
            captured = tuple(item[0] for item in self._capture.items)
            if captured != (checker.verdict, vlm.verdict) or any(
                event_id is None for _verdict, event_id in self._capture.items
            ):
                raise RuntimeDayCycleIntegrityError(
                    "evaluation judges did not emit one exact checker/VLM pair"
                )
            return CheckerVlmEvaluationOutcome(checker.verdict, vlm.verdict)


SM64_HUD_STAR_DELTA_EVALUATION_CHECKER_ID = "sm64/eval_visible_hud_star_delta@v1"


class Sm64HudOcrVlmEvaluationJudge:
    """Pair the accepted deterministic HUD OCR with the accepted VLM judge.

    This judge is evaluation-only: its checker verdict is never issued through
    the reward registry and neither verdict is appended to the training ledger.
    The goal itself supplies the required visible star delta through one closed
    predicate parameter, so this adapter does not invent outcome labels.
    """

    def __init__(
        self,
        client: CultureClient,
        *,
        ocr: Sm64HudOcr | None = None,
        max_vlm_wall_seconds: float = 5.0,
        vlm_max_tokens: int | None = None,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        if not isinstance(client, CultureClient):
            raise TypeError("client must be the configured CultureClient")
        selected_ocr = Sm64HudOcr() if ocr is None else ocr
        if not isinstance(selected_ocr, Sm64HudOcr):
            raise TypeError("ocr must be the accepted Sm64HudOcr")
        if vlm_max_tokens is not None:
            _positive(vlm_max_tokens, "vlm_max_tokens")
        if not callable(monotonic):
            raise TypeError("monotonic must be callable")
        self._client = client
        self._ocr = selected_ocr
        self._capture = _CaptureOnlyVerdictLedger()
        self._max_vlm_wall_seconds = _positive_finite(
            max_vlm_wall_seconds,
            "max_vlm_wall_seconds",
        )
        self._vlm_max_tokens = vlm_max_tokens
        self._monotonic = monotonic
        self._lock = RLock()
        authority = {
            "checker_id": SM64_HUD_STAR_DELTA_EVALUATION_CHECKER_ID,
            "ocr_identity": SM64_HUD_OCR_IDENTITY,
            "predicate_schema": {"minimum_delta": "positive_integer"},
            "vlm_backend": client.spec.backend,
            "vlm_max_tokens": vlm_max_tokens,
            "vlm_model_id": client.spec.model_id,
            "vlm_revision": client.spec.revision,
            "vlm_wall_budget_seconds": self._max_vlm_wall_seconds,
            "version": 1,
        }
        self._authority_id = (
            f"sm64-hud-vlm-sha256:{_sha256(_canonical_bytes(authority))}"
        )

    @property
    def authority_id(self) -> str:
        return self._authority_id

    @staticmethod
    def _minimum_delta(goal: GoalSpec) -> int:
        if goal.predicate.checker_id != SM64_HUD_STAR_DELTA_EVALUATION_CHECKER_ID:
            raise NativeSm64EvaluationError(
                "HUD evaluation goal names a foreign checker identity"
            )
        if set(goal.predicate.params) != {"minimum_delta"}:
            raise NativeSm64EvaluationError(
                "HUD star-delta goal must contain only minimum_delta"
            )
        return _positive(
            goal.predicate.params["minimum_delta"],
            "goal minimum_delta",
        )

    def _checker_verdict(
        self,
        goal: GoalSpec,
        episode_id: str,
        clip: PixelClip,
    ) -> Verdict:
        minimum_delta = self._minimum_delta(goal)
        first = self._ocr.read_count(clip.frame_seq[0], "star_count")
        last = self._ocr.read_count(clip.frame_seq[-1], "star_count")
        if first is None or last is None:
            return Verdict(
                goal_id=goal.goal_id,
                episode_id=episode_id,
                result="undecided",
                confidence=0.0,
                source="checker",
                evidence=(
                    VerdictEvidence(
                        t_ms=clip.t_game_ms[-1],
                        note=(
                            "accepted SM64 HUD OCR could not resolve both endpoint "
                            "star counts"
                        ),
                    ),
                ),
                flips=0,
            )
        delta = last.count - first.count
        return Verdict(
            goal_id=goal.goal_id,
            episode_id=episode_id,
            result="achieved" if delta >= minimum_delta else "failed",
            confidence=min(first.confidence, last.confidence),
            source="checker",
            evidence=(
                VerdictEvidence(
                    t_ms=clip.t_game_ms[0],
                    note=f"accepted HUD OCR baseline star_count={first.count}",
                ),
                VerdictEvidence(
                    t_ms=clip.t_game_ms[-1],
                    note=(
                        f"accepted HUD OCR final star_count={last.count}; "
                        f"required_delta={minimum_delta}"
                    ),
                ),
            ),
            flips=0,
        )

    def evaluate(
        self,
        goal: GoalSpec,
        episode_id: str,
        clip: PixelClip,
        *,
        reward_step: int,
        timeout_seconds: float,
        cancellation: CancellationToken | None,
    ) -> CheckerVlmEvaluationOutcome:
        del reward_step
        timeout = _positive_finite(timeout_seconds, "timeout_seconds")
        episode_id = _nonblank(episode_id, "episode_id")
        if cancellation is not None and cancellation.cancelled:
            raise NativeSm64EvaluationCancelled(
                "native evaluation cancelled before HUD judgment"
            )
        with self._lock:
            started = self._monotonic()
            checker = self._checker_verdict(goal, episode_id, clip)
            if cancellation is not None and cancellation.cancelled:
                raise NativeSm64EvaluationCancelled(
                    "native evaluation cancelled between HUD and VLM judgment"
                )
            remaining = timeout - (self._monotonic() - started)
            if remaining <= 0.0:
                raise NativeSm64EvaluationError(
                    "HUD checker exhausted the native evaluation judgment bound"
                )
            self._capture.reset()
            client = _BudgetedCultureClient(
                self._client,
                min(remaining, self._max_vlm_wall_seconds),
            )
            vlm = VLMClipJudge(
                client,
                ledger=self._capture,
                max_tokens=self._vlm_max_tokens,
            ).evaluate(goal, episode_id, clip)
            captured = tuple(item[0] for item in self._capture.items)
            if captured != (vlm.verdict,) or any(
                event_id is None for _verdict, event_id in self._capture.items
            ):
                raise RuntimeDayCycleIntegrityError(
                    "evaluation VLM did not emit one exact capture-only verdict"
                )
            if self._monotonic() - started > timeout:
                raise NativeSm64EvaluationError(
                    "HUD/VLM judgment exceeded its native evaluation bound"
                )
            if cancellation is not None and cancellation.cancelled:
                raise NativeSm64EvaluationCancelled(
                    "native evaluation cancelled during VLM judgment"
                )
            return CheckerVlmEvaluationOutcome(checker, vlm.verdict)


@dataclass(frozen=True, slots=True)
class FrozenPActDecision:
    action: Action
    latency_ms: float
    entropy: float

    def __post_init__(self) -> None:
        if not isinstance(self.action, Action):
            raise TypeError("action must be the canonical Action")
        for value, name in (
            (self.latency_ms, "latency_ms"),
            (self.entropy, "entropy"),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be a finite non-negative number")
            if not math.isfinite(float(value)) or float(value) < 0.0:
                raise ValueError(f"{name} must be a finite non-negative number")


@dataclass(frozen=True, slots=True)
class _SeededActionDistribution:
    base: PadActionDistribution
    generator: torch.Generator

    @property
    def mode(self) -> Tensor:
        return self.base.mode

    def entropy_value(self) -> Tensor:
        return self.base.entropy_value()

    def sample(
        self,
        *,
        deterministic: bool = False,
        straight_through: bool = True,
        generator: torch.Generator | None = None,
    ) -> object:
        if generator is not None:
            raise RuntimeDayCycleIntegrityError(
                "frozen evaluation received a second action generator"
            )
        return self.base.sample(
            deterministic=deterministic,
            straight_through=straight_through,
            generator=self.generator,
        )


class _SeededEvaluationActor(GoalConditionedActor):
    """Frozen actor facade with isolated env-local torch generators."""

    def __init__(self, base: GoalConditionedActor) -> None:
        # Avoid constructing/reinitializing another actor, which would consume
        # the process-global RNG while P-LEARN remains live.  The deep-copied
        # base owns the exact frozen parameters.
        nn.Module.__init__(self)
        self.base = base
        self.latent_dim = base.latent_dim
        self.goal_dim = base.goal_dim
        self.hidden_dim = base.hidden_dim
        self.hidden_layers = base.hidden_layers
        self.chunk_len = base.chunk_len
        self.minimum_std = base.minimum_std
        self.maximum_std = base.maximum_std
        self._generators: dict[str, torch.Generator] = {}
        self._active_generator: torch.Generator | None = None

    def seed_env(self, env_id: str, seed: int) -> None:
        device = next(self.base.parameters()).device
        generator = torch.Generator(device=device)
        generator.manual_seed(seed)
        self._generators[_nonblank(env_id, "env_id")] = generator

    def activate(self, env_id: str) -> None:
        try:
            self._active_generator = self._generators[env_id]
        except KeyError:
            raise RuntimeDayCycleIntegrityError(
                "frozen P-ACT environment was not seeded before inference"
            ) from None

    def deactivate(self) -> None:
        self._active_generator = None

    def forget(self, env_id: str) -> None:
        self._generators.pop(env_id, None)

    def forward(
        self,
        latent: Tensor,
        goal: Tensor,
    ) -> PadActionDistribution | _SeededActionDistribution:
        distribution = self.base(latent, goal)
        generator = self._active_generator
        if generator is None:
            return distribution
        return _SeededActionDistribution(distribution, generator)


def _module_state_digest(modules: Mapping[str, nn.Module]) -> str:
    digest = hashlib.sha256()
    digest.update(b"autodidact.frozen-pact.v1\0")
    for module_name, module in sorted(modules.items()):
        for tensor_name, value in sorted(module.state_dict().items()):
            tensor = value.detach().to(device="cpu").contiguous()
            metadata = _canonical_bytes(
                {
                    "dtype": str(tensor.dtype),
                    "module": module_name,
                    "name": tensor_name,
                    "shape": list(tensor.shape),
                }
            )
            payload = tensor.reshape(-1).view(torch.uint8).numpy().tobytes(order="C")
            digest.update(len(metadata).to_bytes(8, "big"))
            digest.update(metadata)
            digest.update(len(payload).to_bytes(8, "big"))
            digest.update(payload)
    return digest.hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fsync_directory(path: Path) -> None:
    """Flush one directory entry update before publishing its digest elsewhere."""

    if os.name == "nt":
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
        kernel32.CreateFileW.argtypes = (
            ctypes.c_wchar_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
        )
        kernel32.CreateFileW.restype = ctypes.c_void_p
        kernel32.FlushFileBuffers.argtypes = (ctypes.c_void_p,)
        kernel32.FlushFileBuffers.restype = ctypes.c_int
        kernel32.CloseHandle.argtypes = (ctypes.c_void_p,)
        kernel32.CloseHandle.restype = ctypes.c_int
        # FILE_ADD_FILE is sufficient write access for FlushFileBuffers on a
        # directory opened with FILE_FLAG_BACKUP_SEMANTICS.
        handle = kernel32.CreateFileW(
            str(path),
            0x0002,
            0x0001 | 0x0002 | 0x0004,
            None,
            3,
            0x02000000 | 0x80000000,
            None,
        )
        invalid_handle = ctypes.c_void_p(-1).value
        if handle in (None, invalid_handle):
            error = ctypes.get_last_error()
            raise OSError(error, "failed to open observation artifact directory")
        try:
            if not kernel32.FlushFileBuffers(handle):
                error = ctypes.get_last_error()
                raise OSError(error, "failed to flush observation artifact directory")
        finally:
            kernel32.CloseHandle(handle)
        return
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    descriptor = os.open(path, flags)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


class FrozenPActPolicy(Protocol):
    @property
    def policy_id(self) -> str: ...

    def __enter__(self) -> "FrozenPActPolicy": ...

    def __exit__(self, *_: object) -> None: ...

    def reset(self, env_id: str, *, seed: int) -> None: ...

    def act(
        self,
        *,
        env_id: str,
        frames_u8: np.ndarray,
        goal_token: np.ndarray,
        audio_i16: np.ndarray | None,
        is_first: bool,
        timeout_seconds: float,
    ) -> FrozenPActDecision: ...

    def assert_frozen(self) -> None: ...


class FrozenPActSnapshot:
    """An isolated, hash-checked copy of the complete live inference path."""

    def __init__(
        self,
        pipeline: PActPipeline,
        *,
        update_count: int,
        batch_window_ms: float,
        max_batch_size: int,
    ) -> None:
        self.pipeline = pipeline
        self.update_count = _nonnegative(update_count, "update_count")
        self.batch_window_ms = _positive_finite(
            batch_window_ms,
            "batch_window_ms",
        )
        self.max_batch_size = _positive(max_batch_size, "max_batch_size")
        self._modules = self._pipeline_modules(pipeline)
        digest = _module_state_digest(self._modules)
        self.policy_id = f"pact-sha256:{digest}"
        self._initial_digest = digest
        self._service = PActService(
            pipeline,
            batch_window_ms=self.batch_window_ms,
            max_batch_size=self.max_batch_size,
        )
        self._env_ids: set[str] = set()
        self._act_lock = RLock()
        self._closed = False

    @staticmethod
    def _pipeline_modules(pipeline: PActPipeline) -> dict[str, nn.Module]:
        if not isinstance(pipeline.state_stepper, WorldModelActStepper):
            raise TypeError("frozen native evaluation requires WorldModelActStepper")
        modules = {
            "act_encoder": pipeline.encoder,
            "actor": pipeline.actor,
            "world_model": pipeline.state_stepper.world_model,
        }
        if pipeline.audio_encoder is not None:
            modules["audio_encoder"] = pipeline.audio_encoder
        return modules

    @classmethod
    def _copy_source_modules(cls, source: PActPipeline) -> dict[str, nn.Module]:
        if not isinstance(source, PActPipeline):
            raise TypeError("source must be the live PActPipeline")
        if not isinstance(source.state_stepper, WorldModelActStepper):
            raise TypeError("source P-ACT must own a WorldModelActStepper")
        source_lock = getattr(source, "_lock", None)
        if source_lock is None:
            raise TypeError("source P-ACT does not expose its publication lock")
        with source_lock:
            encoder = copy.deepcopy(source.encoder)
            actor = _SeededEvaluationActor(copy.deepcopy(source.actor))
            source_world_model = source.state_stepper.world_model
            registry = getattr(source_world_model, "_registry", None)
            memo = {} if registry is None else {id(registry): registry}
            # RewardRegistry carries an RLock and is the immutable authority for
            # the already-constructed channel heads.  Reuse only that authority;
            # every tensor-bearing module is still deep-copied under publication
            # lock without constructing a random replacement model.
            world_model = copy.deepcopy(source_world_model, memo)
            audio_encoder = (
                None
                if source.audio_encoder is None
                else copy.deepcopy(source.audio_encoder)
            )
        modules: dict[str, nn.Module] = {
            "act_encoder": encoder,
            "actor": actor,
            "world_model": world_model,
        }
        if audio_encoder is not None:
            modules["audio_encoder"] = audio_encoder
        return modules

    @classmethod
    def _from_modules(
        cls,
        modules: Mapping[str, nn.Module],
        *,
        selected_device: torch.device,
        update_count: int,
        batch_window_ms: float,
        max_batch_size: int,
    ) -> "FrozenPActSnapshot":
        required = {"act_encoder", "actor", "world_model"}
        if not required.issubset(modules):
            raise RuntimeDayCycleIntegrityError("frozen P-ACT module set is incomplete")
        encoder = modules["act_encoder"]
        actor = modules["actor"]
        world_model = modules["world_model"]
        audio_encoder = modules.get("audio_encoder")
        if not isinstance(actor, _SeededEvaluationActor):
            raise RuntimeDayCycleIntegrityError(
                "frozen P-ACT archive lost its seeded actor facade"
            )
        for module in modules.values():
            if module is None:
                continue
            module.to(selected_device).eval()
            module.requires_grad_(False)
        frozen_pipeline = PActPipeline(
            encoder,
            actor,
            WorldModelActStepper(world_model),
            device=selected_device,
            audio_encoder=audio_encoder,
        )
        return cls(
            frozen_pipeline,
            update_count=update_count,
            batch_window_ms=batch_window_ms,
            max_batch_size=max_batch_size,
        )

    @classmethod
    def capture(
        cls,
        source: PActPipeline,
        *,
        update_count: int,
        gpu_name: str,
        gpu_occurrence: int = 0,
        batch_window_ms: float = 12.0,
        max_batch_size: int = 1,
    ) -> "FrozenPActSnapshot":
        selected_device = select_cuda_device_by_name(
            _nonblank(gpu_name, "gpu_name"),
            occurrence=_nonnegative(gpu_occurrence, "gpu_occurrence"),
        )
        return cls._from_modules(
            cls._copy_source_modules(source),
            selected_device=selected_device,
            update_count=update_count,
            batch_window_ms=batch_window_ms,
            max_batch_size=max_batch_size,
        )

    def write_artifact(self, directory: str | Path) -> str:
        """Persist exact frozen weights as an integrity-addressed safe tensor file."""

        self.assert_frozen()
        target_dir = Path(directory).expanduser().resolve()
        target_dir.mkdir(parents=True, exist_ok=True)
        tensors: dict[str, Tensor] = {}
        entries: list[dict[str, object]] = []
        for module_name, module in sorted(self._modules.items()):
            for tensor_name, value in sorted(module.state_dict().items()):
                archive_key = f"tensor_{len(tensors):08d}"
                tensor = (
                    value.detach()
                    .to(device="cpu")
                    .contiguous()
                    .clone(memory_format=torch.contiguous_format)
                )
                tensors[archive_key] = tensor
                entries.append(
                    {
                        "archive_key": archive_key,
                        "dtype": str(tensor.dtype),
                        "module": module_name,
                        "name": tensor_name,
                        "shape": list(tensor.shape),
                    }
                )
        manifest = {
            "batch_window_ms": self.batch_window_ms,
            "entries": entries,
            "max_batch_size": self.max_batch_size,
            "policy_id": self.policy_id,
            "update_count": self.update_count,
            "version": 1,
        }
        encoded_manifest = _canonical_bytes(manifest).decode("utf-8")
        temporary = target_dir / f".native-eval-{uuid.uuid4().hex}.safetensors"
        try:
            save_file(
                tensors,
                str(temporary),
                metadata={"manifest_json": encoded_manifest},
            )
            with temporary.open("r+b") as handle:
                os.fsync(handle.fileno())
            digest = _file_sha256(temporary)
            final = target_dir / f"{digest}.safetensors"
            if final.exists():
                if _file_sha256(final) != digest:
                    raise RuntimeDayCycleIntegrityError(
                        "content-addressed frozen P-ACT artifact is corrupt"
                    )
            else:
                os.replace(temporary, final)
            if _file_sha256(final) != digest:
                raise RuntimeDayCycleIntegrityError(
                    "frozen P-ACT artifact changed during durable publication"
                )
            with final.open("r+b") as handle:
                os.fsync(handle.fileno())
            _fsync_directory(target_dir)
            return digest
        finally:
            temporary.unlink(missing_ok=True)

    @classmethod
    def restore(
        cls,
        source: PActPipeline,
        artifact_path: str | Path,
        *,
        artifact_sha256: str,
        expected_policy_id: str,
        gpu_name: str,
        gpu_occurrence: int = 0,
    ) -> "FrozenPActSnapshot":
        """Restore the originally pinned snapshot without reading live weights."""

        selected_sha = _lower_sha256(artifact_sha256, "artifact_sha256")
        selected_policy = _nonblank(expected_policy_id, "expected_policy_id")
        path = Path(artifact_path).expanduser().resolve()
        if not path.is_file() or _file_sha256(path) != selected_sha:
            raise RuntimeDayCycleIntegrityError(
                "durable frozen P-ACT artifact is missing or failed its digest"
            )
        try:
            with safe_open(str(path), framework="pt", device="cpu") as archive:
                metadata = archive.metadata()
                encoded_manifest = (
                    None if metadata is None else metadata.get("manifest_json")
                )
                if not isinstance(encoded_manifest, str):
                    raise RuntimeDayCycleIntegrityError(
                        "frozen P-ACT artifact has no canonical manifest"
                    )
                manifest = json.loads(encoded_manifest)
                if (
                    not isinstance(manifest, dict)
                    or _canonical_bytes(manifest).decode("utf-8") != encoded_manifest
                    or manifest.get("version") != 1
                    or manifest.get("policy_id") != selected_policy
                ):
                    raise RuntimeDayCycleIntegrityError(
                        "frozen P-ACT artifact manifest failed validation"
                    )
                entries = manifest.get("entries")
                if not isinstance(entries, list):
                    raise RuntimeDayCycleIntegrityError(
                        "frozen P-ACT artifact has invalid tensor entries"
                    )
                modules = cls._copy_source_modules(source)
                expected_entries = {
                    (module_name, tensor_name): value
                    for module_name, module in modules.items()
                    for tensor_name, value in module.state_dict().items()
                }
                restored: dict[str, dict[str, Tensor]] = defaultdict(dict)
                seen: set[tuple[str, str]] = set()
                archive_keys = set(archive.keys())
                for entry in entries:
                    if not isinstance(entry, dict):
                        raise RuntimeDayCycleIntegrityError(
                            "frozen P-ACT artifact tensor entry is malformed"
                        )
                    archive_key = entry.get("archive_key")
                    module_name = entry.get("module")
                    tensor_name = entry.get("name")
                    identity = (module_name, tensor_name)
                    if (
                        not isinstance(archive_key, str)
                        or not isinstance(module_name, str)
                        or not isinstance(tensor_name, str)
                        or identity in seen
                        or archive_key not in archive_keys
                        or identity not in expected_entries
                    ):
                        raise RuntimeDayCycleIntegrityError(
                            "frozen P-ACT artifact tensor identity is invalid"
                        )
                    tensor = archive.get_tensor(archive_key)
                    template = expected_entries[identity]
                    if (
                        entry.get("dtype") != str(tensor.dtype)
                        or entry.get("shape") != list(tensor.shape)
                        or tensor.dtype != template.dtype
                        or tensor.shape != template.shape
                    ):
                        raise RuntimeDayCycleIntegrityError(
                            "frozen P-ACT artifact tensor metadata changed"
                        )
                    restored[module_name][tensor_name] = tensor
                    seen.add(identity)
                if seen != set(expected_entries) or archive_keys != {
                    entry.get("archive_key") for entry in entries
                }:
                    raise RuntimeDayCycleIntegrityError(
                        "frozen P-ACT artifact tensor set is incomplete"
                    )
        except RuntimeDayCycleIntegrityError:
            raise
        except (OSError, SafetensorError, ValueError, TypeError) as error:
            raise RuntimeDayCycleIntegrityError(
                "frozen P-ACT artifact could not be decoded safely"
            ) from error
        for module_name, module in modules.items():
            try:
                module.load_state_dict(restored[module_name], strict=True)
            except (KeyError, RuntimeError, ValueError) as error:
                raise RuntimeDayCycleIntegrityError(
                    "frozen P-ACT artifact does not match the live architecture"
                ) from error
        if f"pact-sha256:{_module_state_digest(modules)}" != selected_policy:
            raise RuntimeDayCycleIntegrityError(
                "restored frozen P-ACT weights do not match the pinned policy"
            )
        selected_device = select_cuda_device_by_name(
            _nonblank(gpu_name, "gpu_name"),
            occurrence=_nonnegative(gpu_occurrence, "gpu_occurrence"),
        )
        snapshot = cls._from_modules(
            modules,
            selected_device=selected_device,
            update_count=_nonnegative(manifest.get("update_count"), "update_count"),
            batch_window_ms=_positive_finite(
                manifest.get("batch_window_ms"),
                "batch_window_ms",
            ),
            max_batch_size=_positive(
                manifest.get("max_batch_size"),
                "max_batch_size",
            ),
        )
        if snapshot.policy_id != selected_policy:
            raise RuntimeDayCycleIntegrityError(
                "restored frozen P-ACT policy identity changed on its target GPU"
            )
        return snapshot

    def __enter__(self) -> "FrozenPActSnapshot":
        if self._closed:
            raise RuntimeError("frozen P-ACT snapshot is closed")
        self._service.start()
        return self

    def reset(self, env_id: str, *, seed: int) -> None:
        if self._closed:
            raise RuntimeError("frozen P-ACT snapshot is closed")
        selected_env = _nonblank(env_id, "env_id")
        selected_seed = _nonnegative(seed, "seed")
        if selected_seed > 2**63 - 1:
            raise ValueError("seed must fit a signed 64-bit integer")
        actor = self.pipeline.actor
        if not isinstance(actor, _SeededEvaluationActor):
            raise RuntimeDayCycleIntegrityError(
                "frozen P-ACT snapshot lost its seeded actor facade"
            )
        self.pipeline.reset(selected_env)
        actor.seed_env(selected_env, selected_seed)
        self._env_ids.add(env_id)

    def act(
        self,
        *,
        env_id: str,
        frames_u8: np.ndarray,
        goal_token: np.ndarray,
        audio_i16: np.ndarray | None,
        is_first: bool,
        timeout_seconds: float,
    ) -> FrozenPActDecision:
        if self._closed:
            raise RuntimeError("frozen P-ACT snapshot is closed")
        if not isinstance(frames_u8, np.ndarray) or frames_u8.dtype != np.uint8:
            raise TypeError("frames_u8 must be a uint8 NumPy array")
        frame_tensor = torch.from_numpy(np.array(frames_u8, copy=True, order="C"))
        goal_tensor = torch.from_numpy(
            np.array(goal_token, dtype=np.float32, copy=True, order="C")
        )
        actor = self.pipeline.actor
        if not isinstance(actor, _SeededEvaluationActor):
            raise RuntimeDayCycleIntegrityError(
                "frozen P-ACT snapshot lost its seeded actor facade"
            )
        audio_tensor = (
            None
            if audio_i16 is None
            else torch.from_numpy(
                np.array(audio_i16, dtype=np.int16, copy=True, order="C")
            )
        )
        with self._act_lock:
            actor.activate(env_id)
            try:
                response = self._service.act(
                    PActRequest(
                        env_id=env_id,
                        frames_u8=frame_tensor,
                        goal=goal_tensor,
                        audio_i16=audio_tensor,
                        is_first=is_first,
                        # The facade routes this stochastic request through its
                        # env-local generator, never through torch's global RNG
                        # used by concurrent P-LEARN.
                        deterministic=False,
                    ),
                    timeout=_positive_finite(timeout_seconds, "timeout_seconds"),
                )
            finally:
                actor.deactivate()
            trace = self.pipeline.take_trace(env_id)
            try:
                actor_dtype = next(actor.parameters()).dtype
            except StopIteration:
                actor_dtype = torch.float32
            with torch.inference_mode():
                distribution = actor(
                    trace.latent.unsqueeze(0).to(
                        device=self.pipeline.device,
                        dtype=actor_dtype,
                    ),
                    trace.goal.unsqueeze(0).to(
                        device=self.pipeline.device,
                        dtype=actor_dtype,
                    ),
                )
                entropy = float(distribution.entropy_value().item())
        self._env_ids.add(env_id)
        return FrozenPActDecision(response.action, response.latency_ms, entropy)

    def assert_frozen(self) -> None:
        current = _module_state_digest(self._modules)
        if current != self._initial_digest:
            raise RuntimeDayCycleIntegrityError(
                "frozen P-ACT weights changed during native evaluation"
            )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        primary: BaseException | None = None
        secondary_errors: list[BaseException] = []
        try:
            self._service.close(wait=True)
        except BaseException as error:
            primary = error
        try:
            self.assert_frozen()
        except BaseException as error:
            if primary is None:
                primary = error
            else:
                secondary_errors.append(error)
        cleanup_errors: list[BaseException] = []
        actor = self.pipeline.actor
        for env_id in tuple(self._env_ids):
            try:
                self.pipeline.reset(env_id)
                if isinstance(actor, _SeededEvaluationActor):
                    actor.forget(env_id)
            except BaseException as error:
                cleanup_errors.append(error)
        for module in self._modules.values():
            try:
                module.to(device="cpu")
            except BaseException as error:
                cleanup_errors.append(error)
        if primary is not None:
            related_errors = (*secondary_errors, *cleanup_errors)
            if related_errors:
                raise NativeSm64EvaluationCleanupError(
                    "multiple failures while releasing frozen P-ACT resources",
                    primary_failure=primary,
                    cleanup_failures=related_errors,
                ) from primary
            raise primary
        if cleanup_errors:
            first = cleanup_errors[0]
            raise NativeSm64EvaluationCleanupError(
                "failed to release frozen P-ACT resources",
                cleanup_failures=cleanup_errors,
            ) from first

    def __exit__(self, *_: object) -> None:
        self.close()


class LivePActSnapshotProvider:
    """Capture a named-GPU frozen snapshot from the current live P-ACT path."""

    def __init__(
        self,
        pipeline: PActPipeline,
        update_count: Callable[[], int],
        *,
        gpu_name: str,
        gpu_occurrence: int = 0,
        batch_window_ms: float = 12.0,
        max_batch_size: int = 1,
    ) -> None:
        if not isinstance(pipeline, PActPipeline):
            raise TypeError("pipeline must be the live PActPipeline")
        if not callable(update_count):
            raise TypeError("update_count must be callable")
        self.pipeline = pipeline
        self.update_count = update_count
        self.gpu_name = _nonblank(gpu_name, "gpu_name")
        self.gpu_occurrence = _nonnegative(gpu_occurrence, "gpu_occurrence")
        self.batch_window_ms = _positive_finite(
            batch_window_ms,
            "batch_window_ms",
        )
        self.max_batch_size = _positive(max_batch_size, "max_batch_size")

    def __call__(self) -> FrozenPActSnapshot:
        source_lock = getattr(self.pipeline, "_lock", None)
        if source_lock is None:
            raise TypeError("source P-ACT does not expose its publication lock")
        with source_lock:
            update = _nonnegative(self.update_count(), "live update_count")
            modules = FrozenPActSnapshot._copy_source_modules(self.pipeline)
        selected_device = select_cuda_device_by_name(
            self.gpu_name,
            occurrence=self.gpu_occurrence,
        )
        return FrozenPActSnapshot._from_modules(
            modules,
            selected_device=selected_device,
            update_count=update,
            batch_window_ms=self.batch_window_ms,
            max_batch_size=self.max_batch_size,
        )

    def snapshot_for_evaluation(
        self,
        run_store: "NativeEvaluationRunStore",
        binding: "NativeEvaluationRunBinding | None",
    ) -> tuple[FrozenPActSnapshot, str]:
        """Capture once or restore the exact snapshot pinned by an invocation."""

        if not isinstance(run_store, NativeEvaluationRunStore):
            raise TypeError("run_store must be NativeEvaluationRunStore")
        if binding is None:
            snapshot = self()
            try:
                artifact_sha256 = run_store.persist_snapshot(snapshot)
            except BaseException:
                snapshot.close()
                raise
            return snapshot, artifact_sha256
        if not isinstance(binding, NativeEvaluationRunBinding):
            raise TypeError("binding must be NativeEvaluationRunBinding or None")
        if binding.snapshot_sha256 is None:
            raise RuntimeDayCycleIntegrityError(
                "pinned native evaluation predates durable snapshot retention"
            )
        return (
            FrozenPActSnapshot.restore(
                self.pipeline,
                run_store.snapshot_path(binding.snapshot_sha256),
                artifact_sha256=binding.snapshot_sha256,
                expected_policy_id=binding.policy_id,
                gpu_name=self.gpu_name,
                gpu_occurrence=self.gpu_occurrence,
            ),
            binding.snapshot_sha256,
        )


class Sm64HudStarReader:
    """Read the visible HUD star count using the accepted pixel OCR."""

    def __init__(self, ocr: Sm64HudOcr | None = None) -> None:
        self.ocr = Sm64HudOcr() if ocr is None else ocr
        if not isinstance(self.ocr, Sm64HudOcr):
            raise TypeError("ocr must be Sm64HudOcr")

    @property
    def authority_id(self) -> str:
        return SM64_HUD_OCR_IDENTITY

    def read_star_count(self, observation: Observation) -> int | None:
        if not isinstance(observation, Observation):
            raise TypeError("observation must be canonical")
        frame = (
            observation.frame_hi_u8
            if observation.frame_hi_u8 is not None
            else observation.frame_u8
        )
        count = self.ocr.read_count(frame, "star_count")
        return None if count is None else count.count


class EvaluationObservationTracker(Protocol):
    @property
    def authority_id(self) -> str: ...

    def observe(self, observation: Observation) -> int | None: ...

    def place_graph_coverage(self) -> float: ...

    def reset_trial(self) -> None: ...


@dataclass(frozen=True, slots=True)
class _NativeSm64ObservationSuite:
    """Immutable, serializable observation authority for one evaluation run."""

    nodes: tuple[PlaceNode, ...]
    node_courses: tuple[tuple[str, str], ...]
    edges: tuple[Edge, ...]
    traversal_count: int
    loop_closure_threshold: float
    continuity_threshold: float
    semantic_authority_id: str
    star_reader_authority_id: str

    @staticmethod
    def _frozen_node(node: PlaceNode) -> PlaceNode:
        embedding = np.array(node.embedding, dtype=np.float32, order="C", copy=True)
        embedding.setflags(write=False)
        return PlaceNode(
            node_id=node.node_id,
            embedding=embedding,
            thumb_ref=node.thumb_ref,
            name=node.name,
            visits=node.visits,
        )

    @classmethod
    def capture(
        cls,
        place_graph: PlaceGraph,
        *,
        semantic_authority_id: str,
        star_reader_authority_id: str,
    ) -> "_NativeSm64ObservationSuite":
        if not isinstance(place_graph, PlaceGraph):
            raise TypeError("place_graph must be PlaceGraph")
        source_lock = getattr(place_graph, "_lock", None)
        if source_lock is None:
            raise TypeError("place graph does not expose its snapshot lock")
        # The production projector and evaluator share this accepted PlaceGraph
        # object.  Holding its re-entrant lock makes nodes, courses, edges and
        # thresholds one coherent suite snapshot.
        with source_lock:
            verification = place_graph.verify_integrity()
            nodes = tuple(cls._frozen_node(node) for node in place_graph.nodes())
            courses = tuple(
                (node.node_id, place_graph.course_of(node.node_id)) for node in nodes
            )
            edges = place_graph.edges()
            loop_threshold = _positive_finite(
                getattr(place_graph, "_loop_closure_threshold", None),
                "place graph loop_closure_threshold",
            )
            continuity_threshold = _positive_finite(
                getattr(place_graph, "_continuity_threshold", None),
                "place graph continuity_threshold",
            )
        if not continuity_threshold <= loop_threshold <= 1.0:
            raise RuntimeDayCycleIntegrityError(
                "place graph matching thresholds are inconsistent"
            )
        if verification.node_count != len(nodes) or verification.edge_count != len(
            edges
        ):
            raise RuntimeDayCycleIntegrityError(
                "place graph changed while its evaluation suite was captured"
            )
        return cls(
            nodes=nodes,
            node_courses=courses,
            edges=edges,
            traversal_count=_nonnegative(
                verification.traversal_count,
                "place graph traversal_count",
            ),
            loop_closure_threshold=loop_threshold,
            continuity_threshold=continuity_threshold,
            semantic_authority_id=_nonblank(
                semantic_authority_id,
                "semantic_authority_id",
            ),
            star_reader_authority_id=_nonblank(
                star_reader_authority_id,
                "star_reader_authority_id",
            ),
        )

    def _graph_payload(self) -> dict[str, object]:
        courses = dict(self.node_courses)
        return {
            "continuity_threshold": self.continuity_threshold,
            "edges": [edge.model_dump(mode="json") for edge in self.edges],
            "loop_closure_threshold": self.loop_closure_threshold,
            "nodes": [
                {
                    "course_id": courses[node.node_id],
                    "embedding_sha256": _sha256(
                        np.asarray(node.embedding, dtype=np.dtype("<f4")).tobytes(
                            order="C"
                        )
                    ),
                    "name": node.name,
                    "node_id": node.node_id,
                    "thumb_ref": node.thumb_ref,
                    "visits": node.visits,
                }
                for node in self.nodes
            ],
            "verification": {
                "edge_count": len(self.edges),
                "node_count": len(self.nodes),
                "traversal_count": self.traversal_count,
            },
            "version": 2,
        }

    @property
    def authority_id(self) -> str:
        graph_authority = (
            f"place-graph-sha256:{_sha256(_canonical_bytes(self._graph_payload()))}"
        )
        payload = {
            "place_graph": graph_authority,
            "semantic": self.semantic_authority_id,
            "star_reader": self.star_reader_authority_id,
            "version": 2,
        }
        return f"sm64-observation-sha256:{_sha256(_canonical_bytes(payload))}"

    def to_payload(self) -> dict[str, object]:
        courses = dict(self.node_courses)
        return {
            "authority_id": self.authority_id,
            "continuity_threshold": self.continuity_threshold,
            "edges": [edge.model_dump(mode="json") for edge in self.edges],
            "loop_closure_threshold": self.loop_closure_threshold,
            "nodes": [
                {
                    "course_id": courses[node.node_id],
                    "embedding_f32le_hex": np.asarray(
                        node.embedding,
                        dtype=np.dtype("<f4"),
                    )
                    .tobytes(order="C")
                    .hex(),
                    "name": node.name,
                    "node_id": node.node_id,
                    "thumb_ref": node.thumb_ref,
                    "visits": node.visits,
                }
                for node in self.nodes
            ],
            "semantic_authority_id": self.semantic_authority_id,
            "star_reader_authority_id": self.star_reader_authority_id,
            "traversal_count": self.traversal_count,
            "version": 1,
        }

    @classmethod
    def from_payload(cls, payload: object) -> "_NativeSm64ObservationSuite":
        expected_keys = {
            "authority_id",
            "continuity_threshold",
            "edges",
            "loop_closure_threshold",
            "nodes",
            "semantic_authority_id",
            "star_reader_authority_id",
            "traversal_count",
            "version",
        }
        if (
            not isinstance(payload, dict)
            or set(payload) != expected_keys
            or payload.get("version") != 1
        ):
            raise RuntimeDayCycleIntegrityError(
                "native evaluation observation snapshot schema changed"
            )
        raw_nodes = payload.get("nodes")
        raw_edges = payload.get("edges")
        if not isinstance(raw_nodes, list) or not isinstance(raw_edges, list):
            raise RuntimeDayCycleIntegrityError(
                "native evaluation observation snapshot has invalid collections"
            )
        nodes: list[PlaceNode] = []
        courses: list[tuple[str, str]] = []
        try:
            for raw in raw_nodes:
                if not isinstance(raw, dict) or set(raw) != {
                    "course_id",
                    "embedding_f32le_hex",
                    "name",
                    "node_id",
                    "thumb_ref",
                    "visits",
                }:
                    raise ValueError("invalid node schema")
                encoded = raw["embedding_f32le_hex"]
                if not isinstance(encoded, str):
                    raise ValueError("invalid embedding encoding")
                embedding = np.frombuffer(bytes.fromhex(encoded), dtype="<f4")
                if embedding.shape != (384,):
                    raise ValueError("invalid embedding shape")
                node = PlaceNode(
                    node_id=raw["node_id"],
                    embedding=np.array(embedding, dtype=np.float32, copy=True),
                    thumb_ref=raw["thumb_ref"],
                    name=raw["name"],
                    visits=raw["visits"],
                )
                nodes.append(cls._frozen_node(node))
                courses.append((node.node_id, _nonblank(raw["course_id"], "course_id")))
            edges = tuple(Edge.model_validate(raw, strict=True) for raw in raw_edges)
            suite = cls(
                nodes=tuple(nodes),
                node_courses=tuple(courses),
                edges=edges,
                traversal_count=_nonnegative(
                    payload.get("traversal_count"),
                    "traversal_count",
                ),
                loop_closure_threshold=_positive_finite(
                    payload.get("loop_closure_threshold"),
                    "loop_closure_threshold",
                ),
                continuity_threshold=_positive_finite(
                    payload.get("continuity_threshold"),
                    "continuity_threshold",
                ),
                semantic_authority_id=_nonblank(
                    payload.get("semantic_authority_id"),
                    "semantic_authority_id",
                ),
                star_reader_authority_id=_nonblank(
                    payload.get("star_reader_authority_id"),
                    "star_reader_authority_id",
                ),
            )
        except (TypeError, ValueError) as error:
            raise RuntimeDayCycleIntegrityError(
                "native evaluation observation snapshot has invalid content"
            ) from error
        node_ids = tuple(node.node_id for node in suite.nodes)
        if (
            len(node_ids) != len(set(node_ids))
            or tuple(node_id for node_id, _course in suite.node_courses) != node_ids
            or len(suite.edges) != len({(edge.src, edge.dst) for edge in suite.edges})
            or any(
                edge.src not in node_ids or edge.dst not in node_ids
                for edge in suite.edges
            )
            or not suite.continuity_threshold <= suite.loop_closure_threshold <= 1.0
            or payload.get("authority_id") != suite.authority_id
        ):
            raise RuntimeDayCycleIntegrityError(
                "native evaluation observation snapshot failed provenance validation"
            )
        return suite


class NativeSm64ObservationTracker:
    """Track visible stars against one immutable known-place suite."""

    def __init__(
        self,
        semantic_encoder: object,
        place_graph: PlaceGraph,
        *,
        star_reader: object | None = None,
        semantic_authority_id: str,
    ) -> None:
        reader = Sm64HudStarReader() if star_reader is None else star_reader
        suite = _NativeSm64ObservationSuite.capture(
            place_graph,
            semantic_authority_id=semantic_authority_id,
            star_reader_authority_id=getattr(reader, "authority_id", None),
        )
        self._initialize(semantic_encoder, reader, suite)

    @classmethod
    def _from_suite(
        cls,
        semantic_encoder: object,
        star_reader: object,
        suite: _NativeSm64ObservationSuite,
    ) -> "NativeSm64ObservationTracker":
        tracker = cls.__new__(cls)
        tracker._initialize(semantic_encoder, star_reader, suite)
        return tracker

    def _initialize(
        self,
        semantic_encoder: object,
        star_reader: object,
        suite: _NativeSm64ObservationSuite,
    ) -> None:
        if not callable(getattr(semantic_encoder, "encode_places", None)):
            raise TypeError("semantic_encoder must provide encode_places()")
        if not callable(getattr(star_reader, "read_star_count", None)):
            raise TypeError("star_reader must provide read_star_count()")
        if not isinstance(suite, _NativeSm64ObservationSuite):
            raise TypeError("suite must be a native SM64 observation suite")
        if (
            _nonblank(
                getattr(star_reader, "authority_id", None),
                "star_reader.authority_id",
            )
            != suite.star_reader_authority_id
        ):
            raise RuntimeDayCycleIntegrityError(
                "native evaluation star reader changed from its pinned suite"
            )
        self._semantic = semantic_encoder
        self._star_reader = star_reader
        self._suite = suite
        self._nodes = {node.node_id: node for node in suite.nodes}
        self._course_by_node = dict(suite.node_courses)
        self._courses = tuple(sorted(set(self._course_by_node.values())))
        self._successful_adjacencies = {
            frozenset((edge.src, edge.dst))
            for edge in suite.edges
            if edge.n_success > 0
        }
        self._previous_by_course: dict[str, str] = {}
        self._visited: set[str] = set()

    @staticmethod
    def _cosine(left: np.ndarray, right: np.ndarray) -> float | None:
        left64 = left.astype(np.float64, copy=False)
        right64 = right.astype(np.float64, copy=False)
        denominator = float(np.linalg.norm(left64) * np.linalg.norm(right64))
        if denominator == 0.0:
            return None
        value = float(np.dot(left64, right64) / denominator)
        return max(-1.0, min(1.0, value))

    def _find_match(
        self,
        embedding: np.ndarray,
        *,
        course_id: str,
        previous_node_id: str | None,
    ) -> PlaceNode | None:
        best: tuple[PlaceNode, float] | None = None
        for node in self._suite.nodes:
            if self._course_by_node[node.node_id] != course_id:
                continue
            similarity = self._cosine(embedding, node.embedding)
            if similarity is None:
                continue
            temporal = previous_node_id is not None and (
                previous_node_id == node.node_id
                or frozenset((previous_node_id, node.node_id))
                in self._successful_adjacencies
            )
            threshold = (
                self._suite.continuity_threshold
                if temporal
                else self._suite.loop_closure_threshold
            )
            if similarity < threshold:
                continue
            if best is None or similarity > best[1]:
                best = (node, similarity)
        return None if best is None else best[0]

    @property
    def authority_id(self) -> str:
        return self._suite.authority_id

    def reset_trial(self) -> None:
        """Clear temporal continuity while retaining suite-level coverage."""

        self._previous_by_course.clear()

    def observe(self, observation: Observation) -> int | None:
        if not isinstance(observation, Observation):
            raise TypeError("observation must be canonical")
        star_count = self._star_reader.read_star_count(observation)
        if star_count is not None:
            _nonnegative(star_count, "visible star_count")
        frame = observation.frame_hi_u8
        if frame is None or not self._nodes:
            return star_count
        values = self._semantic.encode_places(np.expand_dims(frame, axis=0))
        embedding = np.asarray(values, dtype=np.float32)
        if embedding.shape != (1, 384) or not np.isfinite(embedding).all():
            raise RuntimeDayCycleIntegrityError(
                "place encoder returned an invalid evaluation embedding"
            )
        matches: list[tuple[str, PlaceNode]] = []
        for course in self._courses:
            match = self._find_match(
                embedding[0],
                course_id=course,
                previous_node_id=self._previous_by_course.get(course),
            )
            if match is not None:
                matches.append((course, match))
        # Without hidden course state, a frame that matches multiple isolated
        # course partitions is ambiguous and contributes no coverage.
        if len(matches) == 1:
            course, match = matches[0]
            self._visited.add(match.node_id)
            self._previous_by_course[course] = match.node_id
        return star_count

    def place_graph_coverage(self) -> float:
        if not self._nodes:
            return 0.0
        return len(self._visited) / len(self._nodes)


class NativeSm64ObservationTrackerFactory:
    """Produce trackers bound to one frozen semantic/OCR/graph authority."""

    def __init__(
        self,
        semantic_encoder: object,
        place_graph: PlaceGraph | Callable[[], PlaceGraph],
        *,
        star_reader: object | None = None,
        semantic_authority_id: str | None = None,
    ) -> None:
        if not callable(getattr(semantic_encoder, "encode_places", None)):
            raise TypeError("semantic_encoder must provide encode_places()")
        if not isinstance(place_graph, PlaceGraph) and not callable(place_graph):
            raise TypeError("place_graph must be PlaceGraph or a live provider")
        reader = Sm64HudStarReader() if star_reader is None else star_reader
        if not callable(getattr(reader, "read_star_count", None)):
            raise TypeError("star_reader must provide read_star_count()")
        _nonblank(getattr(reader, "authority_id", None), "star_reader.authority_id")
        authority = semantic_authority_id
        if authority is None:
            spec = getattr(semantic_encoder, "place_spec", None)
            if spec is None:
                raise TypeError(
                    "injected semantic encoders require semantic_authority_id"
                )
            identity = {
                name: getattr(spec, name)
                for name in (
                    "batch_size",
                    "dimension",
                    "local_files_only",
                    "model_id",
                    "precision",
                    "revision",
                )
            }
            authority = f"semantic-place-sha256:{_sha256(_canonical_bytes(identity))}"
        self._semantic = semantic_encoder
        self._graph_source = place_graph
        self._star_reader = reader
        self._semantic_authority = _nonblank(
            authority,
            "semantic_authority_id",
        )

    def __call__(self) -> NativeSm64ObservationTracker:
        graph = (
            self._graph_source() if callable(self._graph_source) else self._graph_source
        )
        if not isinstance(graph, PlaceGraph):
            raise TypeError("place_graph provider returned a foreign graph")
        return NativeSm64ObservationTracker(
            self._semantic,
            graph,
            star_reader=self._star_reader,
            semantic_authority_id=self._semantic_authority,
        )

    def snapshot_for_evaluation(
        self,
        run_store: "NativeEvaluationRunStore",
        binding: "NativeEvaluationRunBinding | None",
    ) -> tuple["_PinnedNativeSm64ObservationTrackerFactory", str]:
        """Capture once or restore the exact observation suite for a retry."""

        if not isinstance(run_store, NativeEvaluationRunStore):
            raise TypeError("run_store must be NativeEvaluationRunStore")
        if binding is None:
            graph = (
                self._graph_source()
                if callable(self._graph_source)
                else self._graph_source
            )
            suite = _NativeSm64ObservationSuite.capture(
                graph,
                semantic_authority_id=self._semantic_authority,
                star_reader_authority_id=getattr(
                    self._star_reader,
                    "authority_id",
                    None,
                ),
            )
            artifact_sha256 = run_store.persist_observation_snapshot(suite)
        else:
            if not isinstance(binding, NativeEvaluationRunBinding):
                raise TypeError("binding must be NativeEvaluationRunBinding or None")
            if binding.observation_snapshot_sha256 is None:
                raise RuntimeDayCycleIntegrityError(
                    "pinned native evaluation predates observation-suite retention"
                )
            artifact_sha256 = binding.observation_snapshot_sha256
            suite = run_store.restore_observation_snapshot(artifact_sha256)
        return (
            _PinnedNativeSm64ObservationTrackerFactory(
                self._semantic,
                self._star_reader,
                suite,
                semantic_authority_id=self._semantic_authority,
            ),
            artifact_sha256,
        )

    @property
    def authority_id(self) -> str:
        return self().authority_id


class _PinnedNativeSm64ObservationTrackerFactory:
    """Create fresh trackers from one immutable, content-addressed suite."""

    def __init__(
        self,
        semantic_encoder: object,
        star_reader: object,
        suite: _NativeSm64ObservationSuite,
        *,
        semantic_authority_id: str,
    ) -> None:
        if not isinstance(suite, _NativeSm64ObservationSuite):
            raise TypeError("suite must be a native SM64 observation suite")
        if _nonblank(semantic_authority_id, "semantic_authority_id") != (
            suite.semantic_authority_id
        ):
            raise RuntimeDayCycleIntegrityError(
                "native evaluation semantic encoder changed from its pinned suite"
            )
        self._semantic = semantic_encoder
        self._star_reader = star_reader
        self._suite = suite

    def __call__(self) -> NativeSm64ObservationTracker:
        return NativeSm64ObservationTracker._from_suite(
            self._semantic,
            self._star_reader,
            self._suite,
        )

    @property
    def authority_id(self) -> str:
        return self._suite.authority_id


class LedgerCriticalAlarmCounter:
    """Treat critical alarms as unresolved until a resolution schema exists."""

    def __init__(self, ledger: Ledger) -> None:
        if not isinstance(ledger, Ledger):
            raise TypeError("ledger must be Ledger")
        self.ledger = ledger

    def __call__(self) -> int:
        self.ledger.verify_integrity()
        return sum(
            isinstance(record.payload, Alarm)
            and record.payload.severity.casefold() == "critical"
            for record in self.ledger.records(kind="alarm")
        )


def _native_evaluation_id_for(
    *,
    invocation_key: str,
    policy_id: str,
    seed: int,
    suite_sha256: str,
) -> str:
    payload = {
        "invocation": _nonblank(invocation_key, "invocation_key"),
        "policy_id": _nonblank(policy_id, "policy_id"),
        "seed": seed,
        "suite_sha256": _lower_sha256(suite_sha256, "suite_sha256"),
        "version": 2,
    }
    return f"sm64-native-eval-{_sha256(_canonical_bytes(payload))}"


def _verified_native_suite_seeds(
    payload: object,
    *,
    suite_sha256: str,
) -> tuple[int, ...]:
    """Recover the exact seed set from content matching a pinned suite digest."""

    try:
        encoded = _canonical_bytes(payload)
    except (TypeError, ValueError) as error:
        raise RuntimeDayCycleIntegrityError(
            "native evaluation predecessor suite payload is not canonical"
        ) from error
    if not isinstance(payload, dict) or _sha256(encoded) != _lower_sha256(
        suite_sha256,
        "suite_sha256",
    ):
        raise RuntimeDayCycleIntegrityError(
            "native evaluation predecessor suite payload does not match its digest"
        )
    bounds = payload.get("bounds")
    raw_seeds = None if not isinstance(bounds, dict) else bounds.get("seeds")
    if not isinstance(raw_seeds, (list, tuple)) or not raw_seeds:
        raise RuntimeDayCycleIntegrityError(
            "native evaluation predecessor suite has no exact seed set"
        )
    seeds = tuple(raw_seeds)
    if any(
        isinstance(seed, bool)
        or not isinstance(seed, int)
        or not 0 <= seed <= (2**63 - 1)
        for seed in seeds
    ) or len(seeds) != len(set(seeds)):
        raise RuntimeDayCycleIntegrityError(
            "native evaluation predecessor suite seed set is invalid"
        )
    return seeds


@dataclass(frozen=True, slots=True)
class NativeEvaluationSuiteMigration:
    """One verified append-only zero-result suite-identity transition."""

    sequence: int
    manifest_sha256: str
    predecessor_manifest_sha256: str
    superseded_suite_sha256: str
    replacement_suite_sha256: str
    evaluation_absence_claim_id: str
    evaluation_absence_claim_sha256: str
    compatibility_authority_id: str
    superseded_seeds: tuple[int, ...]
    superseded_evaluation_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class NativeEvaluationRunBinding:
    """Verified immutable identity for one nightly evaluation invocation."""

    manifest_sha256: str
    original_manifest_sha256: str
    config_hash: str
    policy_id: str
    snapshot_sha256: str | None
    suite_sha256: str
    observation_snapshot_sha256: str | None
    evaluation_absence_claim_id: str | None
    evaluation_absence_claim_sha256: str | None
    legacy_evaluation_ids: tuple[str, ...]
    suite_migrations: tuple[NativeEvaluationSuiteMigration, ...]


class NativeEvaluationRunStore:
    """Durably pin one day-cycle invocation to one exact frozen policy."""

    _SCHEMA = """
        BEGIN IMMEDIATE;
        CREATE TABLE IF NOT EXISTS native_evaluation_runs (
            invocation_key TEXT PRIMARY KEY,
            manifest_json TEXT NOT NULL,
            manifest_sha256 TEXT NOT NULL
        ) STRICT;
        CREATE TABLE IF NOT EXISTS native_evaluation_run_repairs (
            invocation_key TEXT PRIMARY KEY,
            repair_json TEXT NOT NULL,
            repair_sha256 TEXT NOT NULL,
            FOREIGN KEY(invocation_key)
                REFERENCES native_evaluation_runs(invocation_key)
        ) STRICT;
        CREATE TABLE IF NOT EXISTS native_evaluation_suite_migrations (
            invocation_key TEXT NOT NULL,
            sequence INTEGER NOT NULL CHECK(sequence > 0),
            migration_json TEXT NOT NULL,
            migration_sha256 TEXT NOT NULL,
            PRIMARY KEY(invocation_key, sequence),
            UNIQUE(migration_sha256),
            FOREIGN KEY(invocation_key)
                REFERENCES native_evaluation_runs(invocation_key)
        ) STRICT;
        CREATE TRIGGER IF NOT EXISTS native_evaluation_runs_no_update
            BEFORE UPDATE ON native_evaluation_runs
            BEGIN SELECT RAISE(ABORT, 'native evaluation runs are immutable'); END;
        CREATE TRIGGER IF NOT EXISTS native_evaluation_runs_no_delete
            BEFORE DELETE ON native_evaluation_runs
            BEGIN SELECT RAISE(ABORT, 'native evaluation runs are immutable'); END;
        CREATE TRIGGER IF NOT EXISTS native_evaluation_run_repairs_no_update
            BEFORE UPDATE ON native_evaluation_run_repairs
            BEGIN SELECT RAISE(ABORT, 'native evaluation repairs are immutable'); END;
        CREATE TRIGGER IF NOT EXISTS native_evaluation_run_repairs_no_delete
            BEFORE DELETE ON native_evaluation_run_repairs
            BEGIN SELECT RAISE(ABORT, 'native evaluation repairs are immutable'); END;
        CREATE TRIGGER IF NOT EXISTS native_evaluation_suite_migrations_no_update
            BEFORE UPDATE ON native_evaluation_suite_migrations
            BEGIN SELECT RAISE(ABORT, 'native evaluation suite migrations are immutable'); END;
        CREATE TRIGGER IF NOT EXISTS native_evaluation_suite_migrations_no_delete
            BEFORE DELETE ON native_evaluation_suite_migrations
            BEGIN SELECT RAISE(ABORT, 'native evaluation suite migrations are immutable'); END;
        COMMIT;
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.snapshot_directory = self.path.with_name(f"{self.path.name}.snapshots")
        self.snapshot_directory.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.executescript(self._SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=30.0)
        try:
            connection.execute("PRAGMA busy_timeout=30000")
            connection.execute("PRAGMA foreign_keys=ON")
            mode = connection.execute("PRAGMA journal_mode=WAL").fetchone()
            if mode is None or str(mode[0]).casefold() != "wal":
                raise RuntimeError("SQLite did not enable WAL mode")
            connection.execute("PRAGMA synchronous=FULL")
            return connection
        except BaseException:
            connection.close()
            raise

    def bind(
        self,
        invocation: DayCycleInvocation,
        *,
        policy_id: str,
        suite_sha256: str,
        config_hash: str,
        snapshot_sha256: str | None = None,
        observation_snapshot_sha256: str | None = None,
    ) -> str:
        selected_snapshot = (
            None
            if snapshot_sha256 is None
            else _lower_sha256(snapshot_sha256, "snapshot_sha256")
        )
        selected_observation_snapshot = (
            None
            if observation_snapshot_sha256 is None
            else _lower_sha256(
                observation_snapshot_sha256,
                "observation_snapshot_sha256",
            )
        )
        if selected_observation_snapshot is not None and selected_snapshot is None:
            raise ValueError(
                "a durable observation suite requires a durable policy snapshot"
            )
        payload = {
            "callback": invocation.callback,
            "cadence": invocation.cadence,
            "config_hash": _nonblank(config_hash, "config_hash"),
            "invocation_key": invocation.idempotency_key,
            "policy_id": _nonblank(policy_id, "policy_id"),
            "suite_sha256": _lower_sha256(suite_sha256, "suite_sha256"),
            "version": (
                1
                if selected_snapshot is None
                else 2
                if selected_observation_snapshot is None
                else 3
            ),
        }
        if selected_snapshot is not None:
            payload["snapshot_format"] = "safetensors-content-addressed-v1"
            payload["snapshot_sha256"] = selected_snapshot
        if selected_observation_snapshot is not None:
            payload["observation_snapshot_format"] = "sm64-observation-suite-json-v1"
            payload["observation_snapshot_sha256"] = selected_observation_snapshot
        encoded = _canonical_bytes(payload).decode("utf-8")
        digest = _sha256(encoded.encode("utf-8"))
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                """
                SELECT manifest_json, manifest_sha256
                FROM native_evaluation_runs
                WHERE invocation_key = ?
                """,
                (invocation.idempotency_key,),
            ).fetchone()
            if row is None:
                connection.execute(
                    """
                    INSERT INTO native_evaluation_runs(
                        invocation_key, manifest_json, manifest_sha256
                    ) VALUES (?, ?, ?)
                    """,
                    (invocation.idempotency_key, encoded, digest),
                )
                connection.commit()
                return digest
            connection.rollback()
        if row != (encoded, digest):
            effective = self.binding(
                invocation,
                config_hash=str(payload["config_hash"]),
                suite_sha256=str(payload["suite_sha256"]),
            )
            if (
                effective is not None
                and effective.manifest_sha256 != effective.original_manifest_sha256
                and effective.policy_id == payload["policy_id"]
                and effective.snapshot_sha256 == selected_snapshot
                and effective.observation_snapshot_sha256
                == selected_observation_snapshot
            ):
                return effective.manifest_sha256
            raise RuntimeDayCycleIntegrityError(
                "nightly retry attempted to replace its pinned frozen policy or suite"
            )
        return digest

    def binding(
        self,
        invocation: DayCycleInvocation,
        *,
        config_hash: str,
        suite_sha256: str | None = None,
    ) -> NativeEvaluationRunBinding | None:
        """Return a verified binding only when its pinned config is expected."""

        return self._verified_binding(
            invocation,
            expected_config_hash=_nonblank(config_hash, "config_hash"),
            suite_sha256=suite_sha256,
        )

    def recovery_binding(
        self,
        invocation: DayCycleInvocation,
        *,
        suite_sha256: str | None = None,
    ) -> NativeEvaluationRunBinding | None:
        """Recover the config identity from a fully verified immutable manifest."""

        return self._verified_binding(
            invocation,
            expected_config_hash=None,
            suite_sha256=suite_sha256,
        )

    def _verified_binding(
        self,
        invocation: DayCycleInvocation,
        *,
        expected_config_hash: str | None,
        suite_sha256: str | None,
    ) -> NativeEvaluationRunBinding | None:
        """Verify an immutable manifest and its optional repair chain."""

        if not isinstance(invocation, DayCycleInvocation):
            raise TypeError("invocation must be DayCycleInvocation")
        selected_suite = (
            None
            if suite_sha256 is None
            else _lower_sha256(suite_sha256, "suite_sha256")
        )
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT manifest_json, manifest_sha256
                FROM native_evaluation_runs
                WHERE invocation_key = ?
                """,
                (invocation.idempotency_key,),
            ).fetchone()
            repair_row = connection.execute(
                """
                SELECT repair_json, repair_sha256
                FROM native_evaluation_run_repairs
                WHERE invocation_key = ?
                """,
                (invocation.idempotency_key,),
            ).fetchone()
            migration_rows = connection.execute(
                """
                SELECT sequence, migration_json, migration_sha256
                FROM native_evaluation_suite_migrations
                WHERE invocation_key = ?
                ORDER BY sequence
                """,
                (invocation.idempotency_key,),
            ).fetchall()
        if row is None:
            if repair_row is not None or migration_rows:
                raise RuntimeDayCycleIntegrityError(
                    "native evaluation recovery link has no immutable parent manifest"
                )
            return None
        encoded, digest = row
        if (
            not isinstance(encoded, str)
            or not isinstance(digest, str)
            or _sha256(encoded.encode("utf-8")) != digest
        ):
            raise RuntimeDayCycleIntegrityError(
                "native evaluation run manifest failed its durable digest"
            )
        try:
            payload = json.loads(encoded)
        except json.JSONDecodeError as error:
            raise RuntimeDayCycleIntegrityError(
                "native evaluation run manifest is not valid JSON"
            ) from error
        if (
            not isinstance(payload, dict)
            or _canonical_bytes(payload).decode("utf-8") != encoded
            or payload.get("callback") != invocation.callback
            or payload.get("cadence") != invocation.cadence
            or payload.get("invocation_key") != invocation.idempotency_key
            or payload.get("version") not in (1, 2, 3)
        ):
            raise RuntimeDayCycleIntegrityError(
                "native evaluation run manifest names foreign content"
            )
        try:
            manifest_config = _nonblank(
                payload.get("config_hash"),
                "config_hash",
            )
            manifest_suite = _lower_sha256(
                payload.get("suite_sha256"),
                "suite_sha256",
            )
        except (TypeError, ValueError) as error:
            raise RuntimeDayCycleIntegrityError(
                "native evaluation run config or suite identity is invalid"
            ) from error
        if expected_config_hash is not None and manifest_config != expected_config_hash:
            raise RuntimeDayCycleIntegrityError(
                "native evaluation run manifest names foreign content"
            )
        base_keys = {
            "callback",
            "cadence",
            "config_hash",
            "invocation_key",
            "policy_id",
            "suite_sha256",
            "version",
        }
        expected_keys = base_keys
        if payload["version"] >= 2:
            expected_keys = expected_keys | {"snapshot_format", "snapshot_sha256"}
        if payload["version"] >= 3:
            expected_keys = expected_keys | {
                "observation_snapshot_format",
                "observation_snapshot_sha256",
            }
        if set(payload) != expected_keys:
            raise RuntimeDayCycleIntegrityError(
                "native evaluation run manifest schema changed"
            )
        try:
            policy_id = _nonblank(payload.get("policy_id"), "policy_id")
        except (TypeError, ValueError) as error:
            raise RuntimeDayCycleIntegrityError(
                "native evaluation run policy identity is invalid"
            ) from error
        snapshot_sha256: str | None = None
        if payload["version"] >= 2:
            if payload.get("snapshot_format") != ("safetensors-content-addressed-v1"):
                raise RuntimeDayCycleIntegrityError(
                    "native evaluation snapshot format is not accepted"
                )
            try:
                snapshot_sha256 = _lower_sha256(
                    payload.get("snapshot_sha256"),
                    "snapshot_sha256",
                )
            except (TypeError, ValueError) as error:
                raise RuntimeDayCycleIntegrityError(
                    "native evaluation snapshot identity is invalid"
                ) from error
        observation_snapshot_sha256: str | None = None
        if payload["version"] >= 3:
            if payload.get("observation_snapshot_format") != (
                "sm64-observation-suite-json-v1"
            ):
                raise RuntimeDayCycleIntegrityError(
                    "native evaluation observation snapshot format is not accepted"
                )
            try:
                observation_snapshot_sha256 = _lower_sha256(
                    payload.get("observation_snapshot_sha256"),
                    "observation_snapshot_sha256",
                )
            except (TypeError, ValueError) as error:
                raise RuntimeDayCycleIntegrityError(
                    "native evaluation observation snapshot identity is invalid"
                ) from error
        base_binding = NativeEvaluationRunBinding(
            manifest_sha256=digest,
            original_manifest_sha256=digest,
            config_hash=manifest_config,
            policy_id=policy_id,
            snapshot_sha256=snapshot_sha256,
            suite_sha256=manifest_suite,
            observation_snapshot_sha256=observation_snapshot_sha256,
            evaluation_absence_claim_id=None,
            evaluation_absence_claim_sha256=None,
            legacy_evaluation_ids=(),
            suite_migrations=(),
        )
        if repair_row is None:
            return self._apply_suite_migrations(
                invocation,
                binding=base_binding,
                rows=migration_rows,
                selected_suite=selected_suite,
            )
        if snapshot_sha256 is None or observation_snapshot_sha256 is not None:
            raise RuntimeDayCycleIntegrityError(
                "native evaluation repair does not name a legacy v2 manifest"
            )
        repair_encoded, repair_digest = repair_row
        if (
            not isinstance(repair_encoded, str)
            or not isinstance(repair_digest, str)
            or _sha256(repair_encoded.encode("utf-8")) != repair_digest
        ):
            raise RuntimeDayCycleIntegrityError(
                "native evaluation repair failed its durable digest"
            )
        try:
            repair = json.loads(repair_encoded)
        except json.JSONDecodeError as error:
            raise RuntimeDayCycleIntegrityError(
                "native evaluation repair is not valid JSON"
            ) from error
        repair_keys = {
            "base_manifest_sha256",
            "callback",
            "cadence",
            "config_hash",
            "evaluation_absence_claim_id",
            "evaluation_absence_claim_sha256",
            "invocation_key",
            "legacy_evaluation_ids",
            "policy_id",
            "policy_snapshot_sha256",
            "reason",
            "replacement_observation_snapshot_format",
            "replacement_observation_snapshot_sha256",
            "replacement_suite_sha256",
            "superseded_suite_sha256",
            "version",
        }
        if (
            not isinstance(repair, dict)
            or set(repair) != repair_keys
            or _canonical_bytes(repair).decode("utf-8") != repair_encoded
            or repair.get("version") != 2
            or repair.get("base_manifest_sha256") != digest
            or repair.get("callback") != invocation.callback
            or repair.get("cadence") != invocation.cadence
            or repair.get("config_hash") != manifest_config
            or repair.get("invocation_key") != invocation.idempotency_key
            or repair.get("policy_id") != policy_id
            or repair.get("policy_snapshot_sha256") != snapshot_sha256
            or repair.get("reason") != "legacy-v2-zero-result-suite-rebind"
            or repair.get("replacement_observation_snapshot_format")
            != "sm64-observation-suite-json-v1"
            or repair.get("superseded_suite_sha256") != manifest_suite
        ):
            raise RuntimeDayCycleIntegrityError(
                "native evaluation repair names foreign content"
            )
        try:
            absence_claim_id = _nonblank(
                repair.get("evaluation_absence_claim_id"),
                "evaluation_absence_claim_id",
            )
            absence_claim_sha256 = _lower_sha256(
                repair.get("evaluation_absence_claim_sha256"),
                "evaluation_absence_claim_sha256",
            )
            replacement_suite = _lower_sha256(
                repair.get("replacement_suite_sha256"),
                "replacement_suite_sha256",
            )
            replacement_observation = _lower_sha256(
                repair.get("replacement_observation_snapshot_sha256"),
                "replacement_observation_snapshot_sha256",
            )
        except (TypeError, ValueError) as error:
            raise RuntimeDayCycleIntegrityError(
                "native evaluation repair identities are invalid"
            ) from error
        raw_legacy_ids = repair.get("legacy_evaluation_ids")
        if not isinstance(raw_legacy_ids, list) or not raw_legacy_ids:
            raise RuntimeDayCycleIntegrityError(
                "native evaluation repair has no exact legacy result identities"
            )
        try:
            legacy_evaluation_ids = tuple(
                _nonblank(value, "legacy_evaluation_id") for value in raw_legacy_ids
            )
        except (TypeError, ValueError) as error:
            raise RuntimeDayCycleIntegrityError(
                "native evaluation repair legacy identities are invalid"
            ) from error
        if tuple(sorted(legacy_evaluation_ids)) != legacy_evaluation_ids or len(
            set(legacy_evaluation_ids)
        ) != len(legacy_evaluation_ids):
            raise RuntimeDayCycleIntegrityError(
                "native evaluation repair legacy identities are noncanonical"
            )
        repaired_binding = NativeEvaluationRunBinding(
            manifest_sha256=repair_digest,
            original_manifest_sha256=digest,
            config_hash=manifest_config,
            policy_id=policy_id,
            snapshot_sha256=snapshot_sha256,
            suite_sha256=replacement_suite,
            observation_snapshot_sha256=replacement_observation,
            evaluation_absence_claim_id=absence_claim_id,
            evaluation_absence_claim_sha256=absence_claim_sha256,
            legacy_evaluation_ids=legacy_evaluation_ids,
            suite_migrations=(),
        )
        return self._apply_suite_migrations(
            invocation,
            binding=repaired_binding,
            rows=migration_rows,
            selected_suite=selected_suite,
        )

    def _apply_suite_migrations(
        self,
        invocation: DayCycleInvocation,
        *,
        binding: NativeEvaluationRunBinding,
        rows: Sequence[tuple[object, object, object]],
        selected_suite: str | None,
    ) -> NativeEvaluationRunBinding:
        current = binding
        if rows and (
            current.snapshot_sha256 is None
            or current.observation_snapshot_sha256 is None
        ):
            raise RuntimeDayCycleIntegrityError(
                "native evaluation suite migration lacks durable suite artifacts"
            )
        migrations: list[NativeEvaluationSuiteMigration] = []
        migration_keys = {
            "base_manifest_sha256",
            "callback",
            "cadence",
            "compatibility_authority_id",
            "config_hash",
            "evaluation_absence_claim_id",
            "evaluation_absence_claim_sha256",
            "invocation_key",
            "policy_id",
            "policy_snapshot_sha256",
            "observation_snapshot_sha256",
            "predecessor_manifest_sha256",
            "reason",
            "replacement_suite_sha256",
            "sequence",
            "superseded_evaluation_ids",
            "superseded_suite_payload",
            "superseded_suite_sha256",
            "version",
        }
        for expected_sequence, row in enumerate(rows, start=1):
            sequence, encoded, digest = row
            if sequence != expected_sequence:
                raise RuntimeDayCycleIntegrityError(
                    "native evaluation suite migration sequence is noncanonical"
                )
            if (
                not isinstance(encoded, str)
                or not isinstance(digest, str)
                or _sha256(encoded.encode("utf-8")) != digest
            ):
                raise RuntimeDayCycleIntegrityError(
                    "native evaluation suite migration failed its durable digest"
                )
            try:
                migration = json.loads(encoded)
            except json.JSONDecodeError as error:
                raise RuntimeDayCycleIntegrityError(
                    "native evaluation suite migration is not valid JSON"
                ) from error
            if (
                not isinstance(migration, dict)
                or set(migration) != migration_keys
                or _canonical_bytes(migration).decode("utf-8") != encoded
                or migration.get("version") != 2
                or migration.get("sequence") != expected_sequence
                or migration.get("base_manifest_sha256")
                != current.original_manifest_sha256
                or migration.get("predecessor_manifest_sha256")
                != current.manifest_sha256
                or migration.get("callback") != invocation.callback
                or migration.get("cadence") != invocation.cadence
                or migration.get("config_hash") != current.config_hash
                or migration.get("invocation_key") != invocation.idempotency_key
                or migration.get("policy_id") != current.policy_id
                or migration.get("policy_snapshot_sha256") != current.snapshot_sha256
                or migration.get("observation_snapshot_sha256")
                != current.observation_snapshot_sha256
                or migration.get("reason") != "zero-result-native-suite-migration"
                or migration.get("superseded_suite_sha256") != current.suite_sha256
            ):
                raise RuntimeDayCycleIntegrityError(
                    "native evaluation suite migration names foreign content"
                )
            try:
                replacement_suite = _lower_sha256(
                    migration.get("replacement_suite_sha256"),
                    "replacement_suite_sha256",
                )
                absence_claim_id = _nonblank(
                    migration.get("evaluation_absence_claim_id"),
                    "evaluation_absence_claim_id",
                )
                absence_claim_sha256 = _lower_sha256(
                    migration.get("evaluation_absence_claim_sha256"),
                    "evaluation_absence_claim_sha256",
                )
                compatibility_authority_id = _nonblank(
                    migration.get("compatibility_authority_id"),
                    "compatibility_authority_id",
                )
            except (TypeError, ValueError) as error:
                raise RuntimeDayCycleIntegrityError(
                    "native evaluation suite migration identities are invalid"
                ) from error
            raw_evaluation_ids = migration.get("superseded_evaluation_ids")
            if not isinstance(raw_evaluation_ids, list) or not raw_evaluation_ids:
                raise RuntimeDayCycleIntegrityError(
                    "native evaluation suite migration has no fenced result identities"
                )
            try:
                evaluation_ids = tuple(
                    _nonblank(value, "superseded_evaluation_id")
                    for value in raw_evaluation_ids
                )
            except (TypeError, ValueError) as error:
                raise RuntimeDayCycleIntegrityError(
                    "native evaluation suite migration result identities are invalid"
                ) from error
            superseded_seeds = _verified_native_suite_seeds(
                migration.get("superseded_suite_payload"),
                suite_sha256=current.suite_sha256,
            )
            expected_evaluation_ids = tuple(
                sorted(
                    _native_evaluation_id_for(
                        invocation_key=invocation.idempotency_key,
                        policy_id=current.policy_id,
                        seed=seed,
                        suite_sha256=current.suite_sha256,
                    )
                    for seed in superseded_seeds
                )
            )
            if (
                tuple(sorted(evaluation_ids)) != evaluation_ids
                or len(set(evaluation_ids)) != len(evaluation_ids)
                or evaluation_ids != expected_evaluation_ids
                or replacement_suite == current.suite_sha256
            ):
                raise RuntimeDayCycleIntegrityError(
                    "native evaluation suite migration is noncanonical"
                )
            verified = NativeEvaluationSuiteMigration(
                sequence=expected_sequence,
                manifest_sha256=digest,
                predecessor_manifest_sha256=current.manifest_sha256,
                superseded_suite_sha256=current.suite_sha256,
                replacement_suite_sha256=replacement_suite,
                evaluation_absence_claim_id=absence_claim_id,
                evaluation_absence_claim_sha256=absence_claim_sha256,
                compatibility_authority_id=compatibility_authority_id,
                superseded_seeds=superseded_seeds,
                superseded_evaluation_ids=evaluation_ids,
            )
            migrations.append(verified)
            current = replace(
                current,
                manifest_sha256=digest,
                suite_sha256=replacement_suite,
                suite_migrations=tuple(migrations),
            )
        if selected_suite is not None and current.suite_sha256 != selected_suite:
            raise RuntimeDayCycleIntegrityError(
                "native evaluation recovered manifest names foreign content"
            )
        return current

    def migrate_zero_result_suite_binding(
        self,
        invocation: DayCycleInvocation,
        *,
        binding: NativeEvaluationRunBinding,
        replacement_suite_sha256: str,
        config_hash: str,
        evaluation_absence_claim_id: str,
        evaluation_absence_claim_sha256: str,
        compatibility_authority_id: str,
        superseded_suite_payload: Mapping[str, object],
    ) -> NativeEvaluationRunBinding:
        """Append one exactly reconstructed transition without mutating ancestry."""

        if not isinstance(invocation, DayCycleInvocation):
            raise TypeError("invocation must be DayCycleInvocation")
        if not isinstance(binding, NativeEvaluationRunBinding):
            raise TypeError("binding must be NativeEvaluationRunBinding")
        selected_config = _nonblank(config_hash, "config_hash")
        replacement_suite = _lower_sha256(
            replacement_suite_sha256,
            "replacement_suite_sha256",
        )
        absence_claim_id = _nonblank(
            evaluation_absence_claim_id,
            "evaluation_absence_claim_id",
        )
        absence_claim_sha256 = _lower_sha256(
            evaluation_absence_claim_sha256,
            "evaluation_absence_claim_sha256",
        )
        selected_compatibility_authority = _nonblank(
            compatibility_authority_id,
            "compatibility_authority_id",
        )
        predecessor_payload = copy.deepcopy(dict(superseded_suite_payload))
        superseded_seeds = _verified_native_suite_seeds(
            predecessor_payload,
            suite_sha256=binding.suite_sha256,
        )
        selected_evaluation_ids = tuple(
            sorted(
                _native_evaluation_id_for(
                    invocation_key=invocation.idempotency_key,
                    policy_id=binding.policy_id,
                    seed=seed,
                    suite_sha256=binding.suite_sha256,
                )
                for seed in superseded_seeds
            )
        )
        current = self.binding(invocation, config_hash=selected_config)
        if current != binding:
            latest = (
                None
                if current is None or not current.suite_migrations
                else (current.suite_migrations[-1])
            )
            if (
                current is not None
                and latest is not None
                and current.original_manifest_sha256 == binding.original_manifest_sha256
                and current.policy_id == binding.policy_id
                and current.snapshot_sha256 == binding.snapshot_sha256
                and current.observation_snapshot_sha256
                == binding.observation_snapshot_sha256
                and latest.predecessor_manifest_sha256 == binding.manifest_sha256
                and latest.superseded_suite_sha256 == binding.suite_sha256
                and latest.replacement_suite_sha256 == replacement_suite
                and latest.evaluation_absence_claim_id == absence_claim_id
                and latest.evaluation_absence_claim_sha256 == absence_claim_sha256
                and latest.compatibility_authority_id
                == selected_compatibility_authority
                and latest.superseded_seeds == superseded_seeds
                and latest.superseded_evaluation_ids == selected_evaluation_ids
            ):
                return current
            raise RuntimeDayCycleIntegrityError(
                "native evaluation suite binding changed before migration"
            )
        if (
            binding.config_hash != selected_config
            or binding.snapshot_sha256 is None
            or binding.observation_snapshot_sha256 is None
            or replacement_suite == binding.suite_sha256
        ):
            raise RuntimeDayCycleIntegrityError(
                "native evaluation suite migration requires a changed durable suite"
            )
        sequence = len(binding.suite_migrations) + 1
        payload = {
            "base_manifest_sha256": binding.original_manifest_sha256,
            "callback": invocation.callback,
            "cadence": invocation.cadence,
            "compatibility_authority_id": selected_compatibility_authority,
            "config_hash": selected_config,
            "evaluation_absence_claim_id": absence_claim_id,
            "evaluation_absence_claim_sha256": absence_claim_sha256,
            "invocation_key": invocation.idempotency_key,
            "observation_snapshot_sha256": binding.observation_snapshot_sha256,
            "policy_id": binding.policy_id,
            "policy_snapshot_sha256": binding.snapshot_sha256,
            "predecessor_manifest_sha256": binding.manifest_sha256,
            "reason": "zero-result-native-suite-migration",
            "replacement_suite_sha256": replacement_suite,
            "sequence": sequence,
            "superseded_evaluation_ids": list(selected_evaluation_ids),
            "superseded_suite_payload": predecessor_payload,
            "superseded_suite_sha256": binding.suite_sha256,
            "version": 2,
        }
        encoded = _canonical_bytes(payload).decode("utf-8")
        digest = _sha256(encoded.encode("utf-8"))
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                """
                SELECT migration_json, migration_sha256
                FROM native_evaluation_suite_migrations
                WHERE invocation_key = ? AND sequence = ?
                """,
                (invocation.idempotency_key, sequence),
            ).fetchone()
            if row is None:
                connection.execute(
                    """
                    INSERT INTO native_evaluation_suite_migrations(
                        invocation_key, sequence, migration_json, migration_sha256
                    ) VALUES (?, ?, ?, ?)
                    """,
                    (invocation.idempotency_key, sequence, encoded, digest),
                )
                connection.commit()
            else:
                connection.rollback()
                if row != (encoded, digest):
                    raise RuntimeDayCycleIntegrityError(
                        "native evaluation suite migration already names other content"
                    )
        migrated = self.binding(
            invocation,
            config_hash=selected_config,
            suite_sha256=replacement_suite,
        )
        if migrated is None or migrated.manifest_sha256 != digest:
            raise RuntimeDayCycleIntegrityError(
                "native evaluation suite migration was not durably recoverable"
            )
        return migrated

    def repair_legacy_observation_binding(
        self,
        invocation: DayCycleInvocation,
        *,
        binding: NativeEvaluationRunBinding,
        replacement_suite_sha256: str,
        observation_snapshot_sha256: str,
        config_hash: str,
        evaluation_absence_claim_id: str,
        evaluation_absence_claim_sha256: str,
        legacy_evaluation_ids: Sequence[str],
    ) -> NativeEvaluationRunBinding:
        """Append one zero-result recovery link for a legacy v2 manifest."""

        if not isinstance(invocation, DayCycleInvocation):
            raise TypeError("invocation must be DayCycleInvocation")
        if not isinstance(binding, NativeEvaluationRunBinding):
            raise TypeError("binding must be NativeEvaluationRunBinding")
        selected_config = _nonblank(config_hash, "config_hash")
        replacement_suite = _lower_sha256(
            replacement_suite_sha256,
            "replacement_suite_sha256",
        )
        observation_snapshot = _lower_sha256(
            observation_snapshot_sha256,
            "observation_snapshot_sha256",
        )
        absence_claim_id = _nonblank(
            evaluation_absence_claim_id,
            "evaluation_absence_claim_id",
        )
        absence_claim_sha256 = _lower_sha256(
            evaluation_absence_claim_sha256,
            "evaluation_absence_claim_sha256",
        )
        selected_legacy_ids = tuple(
            sorted(
                _nonblank(value, "legacy_evaluation_id")
                for value in legacy_evaluation_ids
            )
        )
        if not selected_legacy_ids or len(selected_legacy_ids) != len(
            set(selected_legacy_ids)
        ):
            raise ValueError("legacy_evaluation_ids must be nonempty and unique")
        current = self.binding(invocation, config_hash=selected_config)
        if current != binding:
            if (
                current is not None
                and current.original_manifest_sha256 == binding.original_manifest_sha256
                and current.policy_id == binding.policy_id
                and current.snapshot_sha256 == binding.snapshot_sha256
                and current.suite_sha256 == replacement_suite
                and current.observation_snapshot_sha256 == observation_snapshot
                and current.evaluation_absence_claim_id == absence_claim_id
                and current.evaluation_absence_claim_sha256 == absence_claim_sha256
                and current.legacy_evaluation_ids == selected_legacy_ids
            ):
                return current
            raise RuntimeDayCycleIntegrityError(
                "legacy native evaluation binding changed before repair"
            )
        if (
            binding.manifest_sha256 != binding.original_manifest_sha256
            or binding.snapshot_sha256 is None
            or binding.observation_snapshot_sha256 is not None
        ):
            raise RuntimeDayCycleIntegrityError(
                "only an unrepaired legacy v2 native evaluation may be rebound"
            )
        payload = {
            "base_manifest_sha256": binding.original_manifest_sha256,
            "callback": invocation.callback,
            "cadence": invocation.cadence,
            "config_hash": selected_config,
            "evaluation_absence_claim_id": absence_claim_id,
            "evaluation_absence_claim_sha256": absence_claim_sha256,
            "invocation_key": invocation.idempotency_key,
            "legacy_evaluation_ids": list(selected_legacy_ids),
            "policy_id": binding.policy_id,
            "policy_snapshot_sha256": binding.snapshot_sha256,
            "reason": "legacy-v2-zero-result-suite-rebind",
            "replacement_observation_snapshot_format": (
                "sm64-observation-suite-json-v1"
            ),
            "replacement_observation_snapshot_sha256": observation_snapshot,
            "replacement_suite_sha256": replacement_suite,
            "superseded_suite_sha256": binding.suite_sha256,
            "version": 2,
        }
        encoded = _canonical_bytes(payload).decode("utf-8")
        digest = _sha256(encoded.encode("utf-8"))
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                """
                SELECT repair_json, repair_sha256
                FROM native_evaluation_run_repairs
                WHERE invocation_key = ?
                """,
                (invocation.idempotency_key,),
            ).fetchone()
            if row is None:
                connection.execute(
                    """
                    INSERT INTO native_evaluation_run_repairs(
                        invocation_key, repair_json, repair_sha256
                    ) VALUES (?, ?, ?)
                    """,
                    (invocation.idempotency_key, encoded, digest),
                )
                connection.commit()
            else:
                connection.rollback()
                if row != (encoded, digest):
                    raise RuntimeDayCycleIntegrityError(
                        "legacy native evaluation repair already names other content"
                    )
        repaired = self.binding(
            invocation,
            config_hash=selected_config,
            suite_sha256=replacement_suite,
        )
        if repaired is None or repaired.manifest_sha256 != digest:
            raise RuntimeDayCycleIntegrityError(
                "legacy native evaluation repair was not durably recoverable"
            )
        return repaired

    def persist_snapshot(self, snapshot: FrozenPActSnapshot) -> str:
        if not isinstance(snapshot, FrozenPActSnapshot):
            raise TypeError("snapshot must be FrozenPActSnapshot")
        return snapshot.write_artifact(self.snapshot_directory)

    def snapshot_path(self, snapshot_sha256: str) -> Path:
        selected = _lower_sha256(snapshot_sha256, "snapshot_sha256")
        path = (self.snapshot_directory / f"{selected}.safetensors").resolve()
        if path.parent != self.snapshot_directory:
            raise RuntimeDayCycleIntegrityError(
                "native evaluation snapshot escaped its artifact directory"
            )
        return path

    def persist_observation_snapshot(
        self,
        suite: _NativeSm64ObservationSuite,
    ) -> str:
        if not isinstance(suite, _NativeSm64ObservationSuite):
            raise TypeError("suite must be a native SM64 observation suite")
        encoded = _canonical_bytes(suite.to_payload())
        digest = _sha256(encoded)
        final = self.observation_snapshot_path(digest)
        temporary = self.snapshot_directory / (
            f".native-observation-{uuid.uuid4().hex}.json"
        )
        try:
            with temporary.open("xb") as handle:
                handle.write(encoded)
                handle.flush()
                os.fsync(handle.fileno())
            if final.exists():
                if _file_sha256(final) != digest:
                    raise RuntimeDayCycleIntegrityError(
                        "content-addressed observation suite artifact is corrupt"
                    )
            else:
                os.replace(temporary, final)
            if _file_sha256(final) != digest:
                raise RuntimeDayCycleIntegrityError(
                    "observation suite artifact changed during durable publication"
                )
            with final.open("r+b") as handle:
                os.fsync(handle.fileno())
            _fsync_directory(self.snapshot_directory)
            return digest
        finally:
            temporary.unlink(missing_ok=True)

    def restore_observation_snapshot(
        self,
        snapshot_sha256: str,
    ) -> _NativeSm64ObservationSuite:
        selected = _lower_sha256(
            snapshot_sha256,
            "observation_snapshot_sha256",
        )
        path = self.observation_snapshot_path(selected)
        if not path.is_file() or _file_sha256(path) != selected:
            raise RuntimeDayCycleIntegrityError(
                "durable observation suite artifact is missing or failed its digest"
            )
        try:
            encoded = path.read_bytes()
            payload = json.loads(encoded.decode("utf-8"))
            if _canonical_bytes(payload) != encoded:
                raise RuntimeDayCycleIntegrityError(
                    "durable observation suite artifact is not canonical"
                )
            return _NativeSm64ObservationSuite.from_payload(payload)
        except RuntimeDayCycleIntegrityError:
            raise
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise RuntimeDayCycleIntegrityError(
                "durable observation suite artifact could not be decoded safely"
            ) from error

    def observation_snapshot_path(self, snapshot_sha256: str) -> Path:
        selected = _lower_sha256(
            snapshot_sha256,
            "observation_snapshot_sha256",
        )
        path = (
            self.snapshot_directory / f"{selected}.observation-suite.json"
        ).resolve()
        if path.parent != self.snapshot_directory:
            raise RuntimeDayCycleIntegrityError(
                "native evaluation observation snapshot escaped its artifact directory"
            )
        return path


@dataclass(frozen=True, slots=True)
class _TrialResult:
    family: str
    achieved: bool
    agrees: bool
    undecided: bool
    duration_ms: int
    play_ms: int
    boot_to_star_ms: int | None
    stars_reached: int
    actions: int
    latencies_ms: tuple[float, ...]
    entropies: tuple[float, ...]


class NativeSm64FrozenPolicyEvaluator:
    """Run and durably record bounded native evaluations of one frozen policy."""

    def __init__(
        self,
        *,
        boot: BootRecordReplayer,
        device_lease: Callable[[], AbstractContextManager[object]],
        snapshot_provider: Callable[[], FrozenPActPolicy],
        observation_tracker: Callable[[], EvaluationObservationTracker],
        goals: Sequence[NativeSm64EvaluationGoal],
        bounds: NativeSm64EvaluationBounds,
        store: EvaluationStore,
        config_hash: str,
        unresolved_critical_alarms: Callable[[], int],
        run_store: NativeEvaluationRunStore | None = None,
        suite_migration_compatibility: (
            NativeSm64EvaluationSuiteCompatibility | None
        ) = None,
        cancellation: CancellationToken | None = None,
        monotonic: Callable[[], float] = time.monotonic,
        utc_ms: Callable[[], int] = lambda: int(time.time() * 1_000),
    ) -> None:
        if not isinstance(boot, BootRecordReplayer):
            raise TypeError("boot must be the accepted BootRecordReplayer")
        record = boot.record
        if (
            not isinstance(record, BootRecord)
            or record.certification.status != "certified"
        ):
            raise TypeError("boot must own a loader-certified BootRecord")
        executable_sha256 = boot_executable_sha256(record)
        if record.certification.executable_sha256 != executable_sha256:
            raise RuntimeDayCycleIntegrityError(
                "certified boot executable identity does not match its record"
            )
        verifier_identity = getattr(boot, "_verifier_identity", None)
        if not isinstance(verifier_identity, tuple) or len(verifier_identity) != 2:
            raise TypeError(
                "boot replayer lacks its accepted terminal verifier identity"
            )
        verifier_id = _nonblank(verifier_identity[0], "boot verifier_id")
        verifier_config_sha256 = _lower_sha256(
            verifier_identity[1],
            "boot verifier config_sha256",
        )
        boot_authority = {
            "certification": record.certification.model_dump(mode="json"),
            "executable_sha256": executable_sha256,
            "terminal_verifier_config_sha256": verifier_config_sha256,
            "terminal_verifier_id": verifier_id,
            "version": 1,
        }
        if not callable(device_lease):
            raise TypeError("device_lease must be callable")
        if not callable(snapshot_provider):
            raise TypeError("snapshot_provider must be callable")
        if not callable(observation_tracker):
            raise TypeError("observation_tracker must be callable")
        selected_goals = tuple(goals)
        if not selected_goals or not all(
            isinstance(goal, NativeSm64EvaluationGoal) for goal in selected_goals
        ):
            raise ValueError("goals must contain NativeSm64EvaluationGoal values")
        goal_ids = tuple(item.goal.goal_id for item in selected_goals)
        if len(goal_ids) != len(set(goal_ids)):
            raise ValueError("evaluation goal identities must be unique")
        if not isinstance(bounds, NativeSm64EvaluationBounds):
            raise TypeError("bounds must be NativeSm64EvaluationBounds")
        if not isinstance(store, EvaluationStore):
            raise TypeError("store must be EvaluationStore")
        if run_store is not None and not isinstance(
            run_store,
            NativeEvaluationRunStore,
        ):
            raise TypeError("run_store must be NativeEvaluationRunStore or None")
        if suite_migration_compatibility is not None and not isinstance(
            suite_migration_compatibility,
            NativeSm64EvaluationSuiteCompatibility,
        ):
            raise TypeError(
                "suite_migration_compatibility must be "
                "NativeSm64EvaluationSuiteCompatibility or None"
            )
        if not callable(unresolved_critical_alarms):
            raise TypeError("unresolved_critical_alarms must be callable")
        if cancellation is not None and not isinstance(cancellation, CancellationToken):
            raise TypeError("cancellation must be CancellationToken or None")
        if not callable(monotonic) or not callable(utc_ms):
            raise TypeError("evaluation clocks must be callable")
        minimum_chunk_ms = math.ceil(ACTION_CHUNK_LEN * 1_000 / SM64_NATIVE_HZ)
        if bounds.max_actions < len(selected_goals):
            raise ValueError("max_actions must allow every evaluation goal one action")
        if bounds.max_play_simulated_ms < minimum_chunk_ms * len(selected_goals):
            raise ValueError(
                "max_play_simulated_ms must allow every evaluation goal one chunk"
            )
        self.boot = boot
        self.boot_executable_sha256 = executable_sha256
        self.boot_authority_id = (
            f"certified-boot-sha256:{_sha256(_canonical_bytes(boot_authority))}"
        )
        self.device_lease = device_lease
        self.snapshot_provider = snapshot_provider
        self.observation_tracker = observation_tracker
        self.goals = selected_goals
        self.bounds = bounds
        self.store = store
        self.run_store = (
            NativeEvaluationRunStore(
                store.path.with_name(f"{store.path.name}.native-runs.sqlite")
            )
            if run_store is None
            else run_store
        )
        self.config_hash = _nonblank(config_hash, "config_hash")
        self.suite_migration_compatibility = suite_migration_compatibility
        self.unresolved_critical_alarms = unresolved_critical_alarms
        self.cancellation = cancellation
        self.monotonic = monotonic
        self.utc_ms = utc_ms

    def _suite_payload(
        self,
        observation_authority_id: str,
        *,
        goal_authority_ids: Sequence[str] | None = None,
        max_wall_seconds: float | None = None,
    ) -> dict[str, object]:
        selected_authorities = (
            tuple(item.judge.authority_id for item in self.goals)
            if goal_authority_ids is None
            else tuple(goal_authority_ids)
        )
        if len(selected_authorities) != len(self.goals):
            raise RuntimeDayCycleIntegrityError(
                "compatible predecessor must name every evaluation goal authority"
            )
        goals = []
        for item, authority_id in zip(
            self.goals,
            selected_authorities,
            strict=True,
        ):
            token = np.asarray(item.goal_token, dtype=np.float32)
            goals.append(
                {
                    "authority_id": _nonblank(
                        authority_id,
                        "goal_authority_id",
                    ),
                    "family": item.family,
                    "goal": item.goal.model_dump(mode="json"),
                    "goal_token_sha256": _sha256(token.tobytes(order="C")),
                }
            )
        return {
            "boot_authority_id": self.boot_authority_id,
            "boot_executable_sha256": self.boot_executable_sha256,
            "bounds": {
                "action_timeout_seconds": self.bounds.action_timeout_seconds,
                "clip_max_frames": self.bounds.clip_max_frames,
                "expected_initial_stars": self.bounds.expected_initial_stars,
                "max_actions": self.bounds.max_actions,
                "max_play_simulated_ms": self.bounds.max_play_simulated_ms,
                "max_wall_seconds": (
                    self.bounds.max_wall_seconds
                    if max_wall_seconds is None
                    else _positive_finite(max_wall_seconds, "max_wall_seconds")
                ),
                "minimum_successful_seeds": self.bounds.minimum_successful_seeds,
                "seeds": self.bounds.seeds,
                "target_stars": self.bounds.target_stars,
            },
            "goals": goals,
            "observation_authority_id": _nonblank(
                observation_authority_id,
                "observation_authority_id",
            ),
            "policy_sampling": "env-local-torch-generator-v1",
            "version": 2,
        }

    def _compute_suite_digest(self, observation_authority_id: str) -> str:
        payload = self._suite_payload(observation_authority_id)
        return _sha256(_canonical_bytes(payload))

    def _compatible_predecessor_suite_payload(
        self,
        observation_authority_id: str,
    ) -> dict[str, object]:
        compatibility = self.suite_migration_compatibility
        if compatibility is None:
            raise RuntimeDayCycleIntegrityError(
                "pinned native evaluation suite has no recognized compatible "
                "predecessor"
            )
        predecessor = self._suite_payload(
            observation_authority_id,
            goal_authority_ids=compatibility.superseded_goal_authority_ids,
            max_wall_seconds=compatibility.superseded_max_wall_seconds,
        )
        if predecessor == self._suite_payload(observation_authority_id):
            raise RuntimeDayCycleIntegrityError(
                "native evaluation suite compatibility does not describe a change"
            )
        return predecessor

    def _evaluation_id(
        self,
        invocation: DayCycleInvocation,
        policy_id: str,
        seed: int,
        suite_digest: str,
    ) -> str:
        return _native_evaluation_id_for(
            invocation_key=invocation.idempotency_key,
            policy_id=policy_id,
            seed=seed,
            suite_sha256=suite_digest,
        )

    def _stored_results(self) -> dict[str, EvaluationResult]:
        values = self.store.results()
        selected: dict[str, EvaluationResult] = {}
        for value in values:
            if value.evaluation_id in selected:
                raise RuntimeDayCycleIntegrityError(
                    "evaluation store returned a duplicate identity"
                )
            selected[value.evaluation_id] = value
        return selected

    def _require_existing(
        self,
        existing: EvaluationResult,
        *,
        evaluation_id: str,
        policy_id: str,
        config_hash: str,
        seed: int,
    ) -> EvaluationResult:
        if (
            existing.evaluation_id != evaluation_id
            or existing.policy_id != policy_id
            or existing.config_hash != config_hash
            or existing.seed != seed
        ):
            raise RuntimeDayCycleIntegrityError(
                "deterministic native evaluation identity names foreign content"
            )
        return existing

    def _append_idempotent(self, result: EvaluationResult) -> bool:
        try:
            self.store.append(result)
            return True
        except sqlite3.IntegrityError:
            existing = self._stored_results().get(result.evaluation_id)
            if existing != result:
                raise RuntimeDayCycleIntegrityError(
                    "evaluation identity collided with different durable content"
                )
            return False

    def _boot(
        self,
        device: object,
        *,
        cleanup: bool = False,
    ) -> BootReplayResult:
        result = self.boot.replay(
            device,
            cancellation=None if cleanup else self.cancellation,
        )
        if not isinstance(result, BootReplayResult):
            raise TypeError("certified boot replayer must return BootReplayResult")
        if not isinstance(result.terminal_observation, Observation):
            raise TypeError("certified boot result lacks a canonical observation")
        return result

    @staticmethod
    def _frame_stack(observations: deque[np.ndarray]) -> np.ndarray:
        frames = tuple(observations)
        if not frames:
            raise RuntimeDayCycleIntegrityError("evaluation frame stack is empty")
        while len(frames) < 4:
            frames = (frames[0], *frames)
        return np.stack(frames[-4:], axis=0).astype(np.uint8, copy=False)

    def _raise_if_cancelled(self, location: str) -> None:
        if self.cancellation is not None and self.cancellation.cancelled:
            raise NativeSm64EvaluationCancelled(
                f"native evaluation cancelled {location}"
            )

    def _remaining_wall(self, deadline: float, location: str) -> float:
        remaining = deadline - self.monotonic()
        if remaining <= 0.0:
            raise NativeSm64EvaluationError(
                f"native evaluation exceeded max_wall_seconds {location}"
            )
        return remaining

    def _run_trial(
        self,
        *,
        evaluation_id: str,
        seed: int,
        case: NativeSm64EvaluationGoal,
        device: object,
        policy: FrozenPActPolicy,
        tracker: EvaluationObservationTracker,
        reward_step: int,
        deadline: float,
        action_budget: int,
        play_budget_ms: int,
    ) -> _TrialResult:
        self._raise_if_cancelled("before certified boot")
        self._remaining_wall(deadline, "before certified boot")
        tracker.reset_trial()
        boot = self._boot(device)
        self._remaining_wall(deadline, "during certified boot")
        terminal = boot.terminal_observation
        initial_stars = tracker.observe(terminal)
        if initial_stars is None:
            raise NativeSm64EvaluationError(
                "boot terminal has no unambiguous visible HUD star count"
            )
        if initial_stars != self.bounds.expected_initial_stars:
            raise NativeSm64EvaluationError(
                "boot terminal star count does not match the fixed evaluation baseline"
            )
        env_id = f"native-eval:{evaluation_id}:{case.goal.goal_id}"
        policy.reset(env_id, seed=seed)
        frame_stack: deque[np.ndarray] = deque(maxlen=4)
        clip_frames: deque[np.ndarray] = deque(maxlen=self.bounds.clip_max_frames - 1)
        clip_times: deque[int] = deque(maxlen=self.bounds.clip_max_frames - 1)
        initial_frame = np.array(
            terminal.frame_u8, dtype=np.uint8, copy=True, order="C"
        )
        frame_stack.append(initial_frame)
        play_origin_ms = terminal.t_game_ms
        previous_ms = terminal.t_game_ms
        actions = 0
        latencies: list[float] = []
        entropies: list[float] = []
        stars_reached = initial_stars
        boot_to_star_ms: int | None = None
        first = True
        current = terminal
        minimum_chunk_ms = math.ceil(ACTION_CHUNK_LEN * 1_000 / SM64_NATIVE_HZ)
        while actions < action_budget:
            elapsed_play = previous_ms - play_origin_ms
            if elapsed_play + minimum_chunk_ms > play_budget_ms:
                break
            self._raise_if_cancelled("between native action chunks")
            remaining_wall = self._remaining_wall(
                deadline,
                "before P-ACT inference",
            )
            decision = policy.act(
                env_id=env_id,
                frames_u8=self._frame_stack(frame_stack),
                goal_token=np.asarray(case.goal_token),
                audio_i16=(
                    None
                    if current.audio_i16 is None
                    else np.array(current.audio_i16, copy=True, order="C")
                ),
                is_first=first,
                timeout_seconds=min(
                    self.bounds.action_timeout_seconds,
                    remaining_wall,
                ),
            )
            if not isinstance(decision, FrozenPActDecision):
                raise TypeError("frozen policy must return FrozenPActDecision")
            if decision.action.chunk_len != ACTION_CHUNK_LEN:
                raise RuntimeDayCycleIntegrityError(
                    "frozen P-ACT emitted a noncanonical action chunk"
                )
            writer = getattr(device, "write", None)
            reader = getattr(device, "read", None)
            if not callable(writer) or not callable(reader):
                raise TypeError("evaluation lease did not yield an SM64 device")
            self._raise_if_cancelled("before native device action")
            writer(decision.action)
            observation = reader()
            if not isinstance(observation, Observation):
                raise TypeError("SM64 evaluation device returned a foreign observation")
            if observation.t_game_ms <= previous_ms:
                raise RuntimeDayCycleIntegrityError(
                    "native evaluation game time did not advance strictly"
                )
            elapsed_play = observation.t_game_ms - play_origin_ms
            if elapsed_play > play_budget_ms:
                raise NativeSm64EvaluationError(
                    "native device exceeded the configured simulated-time bound"
                )
            self._remaining_wall(deadline, "during native device action")
            frame = np.array(
                observation.frame_u8,
                dtype=np.uint8,
                copy=True,
                order="C",
            )
            frame_stack.append(frame)
            clip_frames.append(frame)
            clip_times.append(observation.t_game_ms)
            visible_stars = tracker.observe(observation)
            if visible_stars is not None:
                stars_reached = max(stars_reached, visible_stars)
                if visible_stars > initial_stars and boot_to_star_ms is None:
                    boot_to_star_ms = boot.simulated_ms + elapsed_play
            latencies.append(float(decision.latency_ms))
            entropies.append(float(decision.entropy))
            actions += 1
            previous_ms = observation.t_game_ms
            current = observation
            first = False
        if actions == 0:
            raise NativeSm64EvaluationError(
                "native evaluation bounds allowed no policy action"
            )
        clip = PixelClip(
            frame_seq=np.stack((initial_frame, *tuple(clip_frames)), axis=0),
            t_game_ms=(terminal.t_game_ms, *tuple(clip_times)),
        )
        episode_id = f"{evaluation_id}:{case.goal.goal_id}:seed-{seed}"
        self._raise_if_cancelled("before checker/VLM judgment")
        judge_timeout = self._remaining_wall(
            deadline,
            "before checker/VLM judgment",
        )
        outcome = case.judge.evaluate(
            case.goal,
            episode_id,
            clip,
            reward_step=reward_step + actions,
            timeout_seconds=judge_timeout,
            cancellation=self.cancellation,
        )
        self._remaining_wall(deadline, "during checker/VLM judgment")
        self._raise_if_cancelled("after checker/VLM judgment")
        if not isinstance(outcome, CheckerVlmEvaluationOutcome):
            raise TypeError("evaluation judge returned a foreign outcome")
        return _TrialResult(
            family=case.family,
            achieved=outcome.achieved,
            agrees=outcome.agrees,
            undecided=(
                outcome.checker.result == "undecided"
                or outcome.vlm.result == "undecided"
            ),
            duration_ms=boot.simulated_ms + (previous_ms - play_origin_ms),
            play_ms=previous_ms - play_origin_ms,
            boot_to_star_ms=boot_to_star_ms,
            stars_reached=stars_reached,
            actions=actions,
            latencies_ms=tuple(latencies),
            entropies=tuple(entropies),
        )

    @staticmethod
    def _p99(values: Sequence[float]) -> float:
        if not values:
            raise NativeSm64EvaluationError("native evaluation has no P-ACT latency")
        selected = sorted(float(value) for value in values)
        return selected[max(0, math.ceil(0.99 * len(selected)) - 1)]

    def _run_seed(
        self,
        *,
        evaluation_id: str,
        policy: FrozenPActPolicy,
        seed: int,
        device: object,
        observation_tracker: Callable[[], EvaluationObservationTracker],
        observation_authority_id: str,
        config_hash: str,
    ) -> tuple[EvaluationResult, int, int]:
        self._raise_if_cancelled("before fixed-seed evaluation")
        tracker = observation_tracker()
        if (
            not callable(getattr(tracker, "observe", None))
            or not callable(getattr(tracker, "place_graph_coverage", None))
            or not callable(getattr(tracker, "reset_trial", None))
        ):
            raise TypeError("observation_tracker returned a foreign tracker")
        if (
            _nonblank(getattr(tracker, "authority_id", None), "tracker.authority_id")
            != observation_authority_id
        ):
            raise RuntimeDayCycleIntegrityError(
                "evaluation observation authority changed after suite binding"
            )
        started_at_ms = self.utc_ms()
        _nonnegative(started_at_ms, "evaluation started_at_ms")
        deadline = self.monotonic() + self.bounds.max_wall_seconds
        trials: list[_TrialResult] = []
        reward_step = 0
        remaining_actions = self.bounds.max_actions
        remaining_play_ms = self.bounds.max_play_simulated_ms
        for index, case in enumerate(self.goals):
            goals_left = len(self.goals) - index
            action_budget = remaining_actions // goals_left
            play_budget_ms = remaining_play_ms // goals_left
            trial = self._run_trial(
                evaluation_id=evaluation_id,
                seed=seed,
                case=case,
                device=device,
                policy=policy,
                tracker=tracker,
                reward_step=reward_step,
                deadline=deadline,
                action_budget=action_budget,
                play_budget_ms=play_budget_ms,
            )
            trials.append(trial)
            reward_step += trial.actions
            remaining_actions -= trial.actions
            remaining_play_ms -= trial.play_ms
        families: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        for trial in trials:
            families[trial.family][0] += int(trial.achieved)
            families[trial.family][1] += 1
        latencies = tuple(value for trial in trials for value in trial.latencies_ms)
        entropies = tuple(value for trial in trials for value in trial.entropies)
        if not entropies:
            raise NativeSm64EvaluationError("native evaluation has no actor entropy")
        entropy = sum(entropies) / len(entropies)
        if not math.isfinite(entropy) or entropy < 0.0:
            raise NativeSm64EvaluationError(
                "native evaluation produced invalid actor entropy"
            )
        critical = self.unresolved_critical_alarms()
        critical = _nonnegative(critical, "unresolved critical alarms")
        boot_to_star = tuple(
            trial.boot_to_star_ms
            for trial in trials
            if trial.boot_to_star_ms is not None
        )
        coverage = tracker.place_graph_coverage()
        self._remaining_wall(deadline, "while finalizing fixed-seed metrics")
        self._raise_if_cancelled("while finalizing fixed-seed metrics")
        result = EvaluationResult(
            evaluation_id=evaluation_id,
            policy_id=policy.policy_id,
            config_hash=config_hash,
            seed=seed,
            started_at_ms=started_at_ms,
            duration_ms=sum(trial.duration_ms for trial in trials),
            boot_to_star_ms=min(boot_to_star) if boot_to_star else None,
            stars_reached=max(trial.stars_reached for trial in trials),
            goal_families=tuple(
                GoalFamilyScore(
                    family=family,
                    successes=values[0],
                    attempts=values[1],
                )
                for family, values in sorted(families.items())
            ),
            place_graph_coverage=coverage,
            verdict_agreement=(sum(trial.agrees for trial in trials) / len(trials)),
            act_latency_p99_ms=self._p99(latencies),
            actor_entropy=entropy,
            unresolved_critical_alarms=critical,
        )
        return (
            result,
            sum(trial.actions for trial in trials),
            sum(trial.undecided for trial in trials),
        )

    def _run_missing(
        self,
        *,
        policy: FrozenPActPolicy,
        missing: Sequence[tuple[int, str]],
        observation_tracker: Callable[[], EvaluationObservationTracker],
        observation_authority_id: str,
        config_hash: str,
    ) -> tuple[dict[int, EvaluationResult], int, int, int]:
        produced: dict[int, EvaluationResult] = {}
        actions = 0
        undecided = 0
        appended = 0
        lease = self.device_lease()
        if not isinstance(lease, AbstractContextManager):
            raise TypeError("device_lease must return a context manager")
        with lease as device:
            primary: BaseException | None = None
            try:
                for seed, evaluation_id in missing:
                    self._raise_if_cancelled("between fixed seeds")
                    result, seed_actions, seed_undecided = self._run_seed(
                        evaluation_id=evaluation_id,
                        policy=policy,
                        seed=seed,
                        device=device,
                        observation_tracker=observation_tracker,
                        observation_authority_id=observation_authority_id,
                        config_hash=config_hash,
                    )
                    appended += int(self._append_idempotent(result))
                    produced[seed] = result
                    actions += seed_actions
                    undecided += seed_undecided
            except BaseException as error:
                primary = error
            try:
                # Return the borrowed device only at the exact certified boot
                # terminal.  The lease owner starts a fresh actor episode after
                # this context exits.
                self._boot(device, cleanup=True)
            except BaseException as cleanup_error:
                raise NativeSm64EvaluationCleanupError(
                    "failed to restore certified boot before releasing actor device",
                    primary_failure=primary,
                    cleanup_failures=(cleanup_error,),
                ) from cleanup_error
            if primary is not None:
                raise primary
        return produced, actions, undecided, appended

    @staticmethod
    def _store_high_water(results: Sequence[EvaluationResult]) -> str:
        payload = [result.to_payload() for result in results]
        return f"evaluation_store:{len(payload)}:sha256:{_sha256(_canonical_bytes(payload))}"

    def run_frozen_policy_evaluation(
        self,
        invocation: DayCycleInvocation,
    ) -> LiveDayCycleResult:
        if not isinstance(invocation, DayCycleInvocation):
            raise TypeError("invocation must be DayCycleInvocation")
        if invocation.cadence != "nightly" or invocation.callback != "run_evaluation":
            raise ValueError(
                "native evaluation requires the nightly run_evaluation job"
            )
        self._raise_if_cancelled("before snapshot capture")
        binding = self.run_store.recovery_binding(invocation)
        evaluation_config_hash = (
            self.config_hash if binding is None else binding.config_hash
        )
        if binding is not None and binding.evaluation_absence_claim_id is not None:
            assert binding.evaluation_absence_claim_sha256 is not None
            try:
                self.store.require_results_absence_claim(
                    claim_id=binding.evaluation_absence_claim_id,
                    evaluation_ids=binding.legacy_evaluation_ids,
                    reason="legacy-v2-zero-result-suite-rebind",
                    claim_sha256=binding.evaluation_absence_claim_sha256,
                )
            except ValueError as error:
                raise RuntimeDayCycleIntegrityError(
                    "native evaluation repair lost its durable zero-result fence"
                ) from error
        if binding is not None:
            for migration in binding.suite_migrations:
                try:
                    self.store.require_results_absence_claim(
                        claim_id=migration.evaluation_absence_claim_id,
                        evaluation_ids=migration.superseded_evaluation_ids,
                        reason="zero-result-native-suite-migration",
                        claim_sha256=migration.evaluation_absence_claim_sha256,
                    )
                except ValueError as error:
                    raise RuntimeDayCycleIntegrityError(
                        "native evaluation suite migration lost its durable "
                        "zero-result fence"
                    ) from error
        tracker_provider = self.observation_tracker
        observation_snapshot_sha256: str | None = None
        durable_observation = getattr(
            self.observation_tracker,
            "snapshot_for_evaluation",
            None,
        )
        legacy_rebind = False
        legacy_complete = False
        legacy_evaluation_ids: tuple[str, ...] = ()
        if callable(durable_observation):
            legacy_rebind = (
                binding is not None
                and binding.snapshot_sha256 is not None
                and binding.observation_snapshot_sha256 is None
            )
            if legacy_rebind:
                assert binding is not None
                legacy_evaluation_ids = tuple(
                    sorted(
                        self._evaluation_id(
                            invocation,
                            binding.policy_id,
                            seed,
                            binding.suite_sha256,
                        )
                        for seed in self.bounds.seeds
                    )
                )
                stored = self._stored_results()
                present = tuple(
                    evaluation_id
                    for evaluation_id in legacy_evaluation_ids
                    if evaluation_id in stored
                )
                if present and len(present) != len(legacy_evaluation_ids):
                    raise RuntimeDayCycleIntegrityError(
                        "legacy native evaluation suite cannot be rebound after "
                        "partial results exist"
                    )
                legacy_complete = len(present) == len(legacy_evaluation_ids)
            if not legacy_complete:
                selected_observation = durable_observation(
                    self.run_store,
                    None if legacy_rebind else binding,
                )
                if (
                    not isinstance(selected_observation, tuple)
                    or len(selected_observation) != 2
                    or not callable(selected_observation[0])
                    or not isinstance(selected_observation[1], str)
                ):
                    raise TypeError(
                        "durable observation provider returned a foreign result"
                    )
                tracker_provider = selected_observation[0]
                observation_snapshot_sha256 = selected_observation[1]
        if legacy_complete:
            assert binding is not None
            observation_authority_id = "legacy-v2:unretained-observation-authority"
            suite_digest = binding.suite_sha256
        else:
            observation_authority_id = _nonblank(
                getattr(tracker_provider, "authority_id", None),
                "observation_tracker.authority_id",
            )
            suite_digest = self._compute_suite_digest(observation_authority_id)
        if callable(durable_observation) and legacy_rebind and not legacy_complete:
            assert binding is not None
            assert observation_snapshot_sha256 is not None
            absence_claim_id = (
                f"native-sm64-legacy-v2-repair:{binding.original_manifest_sha256}"
            )
            try:
                absence_claim_sha256 = self.store.claim_results_absent(
                    claim_id=absence_claim_id,
                    evaluation_ids=legacy_evaluation_ids,
                    reason="legacy-v2-zero-result-suite-rebind",
                )
            except ValueError as error:
                raise RuntimeDayCycleIntegrityError(
                    "legacy native evaluation suite cannot be rebound after "
                    "results exist or its absence fence changed"
                ) from error
            binding = self.run_store.repair_legacy_observation_binding(
                invocation,
                binding=binding,
                replacement_suite_sha256=suite_digest,
                observation_snapshot_sha256=observation_snapshot_sha256,
                config_hash=evaluation_config_hash,
                evaluation_absence_claim_id=absence_claim_id,
                evaluation_absence_claim_sha256=absence_claim_sha256,
                legacy_evaluation_ids=legacy_evaluation_ids,
            )
        if binding is not None and binding.suite_sha256 != suite_digest:
            if (
                binding.snapshot_sha256 is None
                or binding.observation_snapshot_sha256 is None
            ):
                raise RuntimeDayCycleIntegrityError(
                    "pinned native evaluation suite artifact names foreign content"
                )
            superseded_suite_payload = self._compatible_predecessor_suite_payload(
                observation_authority_id,
            )
            compatibility = self.suite_migration_compatibility
            if compatibility is None:  # Guarded by predecessor reconstruction.
                raise RuntimeDayCycleIntegrityError(
                    "native evaluation suite compatibility disappeared"
                )
            superseded_seeds = _verified_native_suite_seeds(
                superseded_suite_payload,
                suite_sha256=binding.suite_sha256,
            )
            superseded_evaluation_ids = tuple(
                sorted(
                    self._evaluation_id(
                        invocation,
                        binding.policy_id,
                        seed,
                        binding.suite_sha256,
                    )
                    for seed in superseded_seeds
                )
            )
            absence_claim_id = f"native-sm64-suite-migration:{binding.manifest_sha256}"
            try:
                absence_claim_sha256 = self.store.claim_results_absent(
                    claim_id=absence_claim_id,
                    evaluation_ids=superseded_evaluation_ids,
                    reason="zero-result-native-suite-migration",
                )
            except ValueError as error:
                raise RuntimeDayCycleIntegrityError(
                    "pinned native evaluation suite cannot migrate after results "
                    "exist or its absence fence changed"
                ) from error
            binding = self.run_store.migrate_zero_result_suite_binding(
                invocation,
                binding=binding,
                replacement_suite_sha256=suite_digest,
                config_hash=evaluation_config_hash,
                evaluation_absence_claim_id=absence_claim_id,
                evaluation_absence_claim_sha256=absence_claim_sha256,
                compatibility_authority_id=compatibility.authority_id,
                superseded_suite_payload=superseded_suite_payload,
            )
        if binding is not None and binding.suite_sha256 != suite_digest:
            raise RuntimeDayCycleIntegrityError(
                "pinned native evaluation suite artifact names foreign content"
            )
        durable_snapshot = getattr(
            self.snapshot_provider,
            "snapshot_for_evaluation",
            None,
        )
        snapshot_sha256: str | None = None
        if callable(durable_snapshot):
            selected = durable_snapshot(self.run_store, binding)
            if (
                not isinstance(selected, tuple)
                or len(selected) != 2
                or not isinstance(selected[1], str)
            ):
                raise TypeError("durable snapshot provider returned a foreign result")
            policy, snapshot_sha256 = selected
        else:
            policy = self.snapshot_provider()
        if not callable(getattr(policy, "act", None)) or not callable(
            getattr(policy, "assert_frozen", None)
        ):
            raise TypeError("snapshot_provider returned a foreign frozen policy")
        policy_id = _nonblank(getattr(policy, "policy_id", None), "policy_id")
        with policy:
            run_manifest_sha256 = self.run_store.bind(
                invocation,
                policy_id=policy_id,
                suite_sha256=suite_digest,
                config_hash=evaluation_config_hash,
                snapshot_sha256=snapshot_sha256,
                observation_snapshot_sha256=observation_snapshot_sha256,
            )
            before = self._stored_results()
            selected: dict[int, EvaluationResult] = {}
            missing: list[tuple[int, str]] = []
            for seed in self.bounds.seeds:
                evaluation_id = self._evaluation_id(
                    invocation,
                    policy_id,
                    seed,
                    suite_digest,
                )
                existing = before.get(evaluation_id)
                if existing is None:
                    missing.append((seed, evaluation_id))
                else:
                    selected[seed] = self._require_existing(
                        existing,
                        evaluation_id=evaluation_id,
                        policy_id=policy_id,
                        config_hash=evaluation_config_hash,
                        seed=seed,
                    )
            actions = 0
            undecided = 0
            appended = 0
            if missing:
                produced, actions, undecided, appended = self._run_missing(
                    policy=policy,
                    missing=missing,
                    observation_tracker=tracker_provider,
                    observation_authority_id=observation_authority_id,
                    config_hash=evaluation_config_hash,
                )
                selected.update(produced)
            policy.assert_frozen()
        if set(selected) != set(self.bounds.seeds):
            raise RuntimeDayCycleIntegrityError(
                "native evaluation did not produce every fixed seed"
            )
        results = tuple(selected[seed] for seed in self.bounds.seeds)
        all_results = self.store.results()
        target_star_successes = sum(
            result.stars_reached >= self.bounds.target_stars for result in results
        )
        return LiveDayCycleResult(
            component="native_sm64_frozen_pact_evaluator",
            status="completed",
            counts={
                "actions_executed": actions,
                "eligible_inputs": len(self.bounds.seeds),
                "evaluations_appended": appended,
                "evaluations_reused": len(self.bounds.seeds) - appended,
                "fixed_seeds": len(self.bounds.seeds),
                "goal_attempts": sum(
                    score.attempts
                    for result in results
                    for score in result.goal_families
                ),
                "goal_successes": sum(
                    score.successes
                    for result in results
                    for score in result.goal_families
                ),
                "m1_target_star_successes": target_star_successes,
                "m1_threshold_met": int(
                    target_star_successes >= self.bounds.minimum_successful_seeds
                ),
                "new_undecided_judge_pairs": undecided,
            },
            high_water=self._store_high_water(all_results),
            details={
                "boot_executable_sha256": self.boot_executable_sha256,
                "boot_authority_id": self.boot_authority_id,
                "evaluation_ids": [result.evaluation_id for result in results],
                "m1_minimum_successful_seeds": self.bounds.minimum_successful_seeds,
                "m1_target_stars": self.bounds.target_stars,
                "observation_authority_id": observation_authority_id,
                "observation_snapshot_sha256": observation_snapshot_sha256,
                "policy_id": policy_id,
                "policy_sampling": "env-local-torch-generator-v1",
                "run_manifest_sha256": run_manifest_sha256,
                "seeds": list(self.bounds.seeds),
                "suite_sha256": suite_digest,
                "verdict_metric": "exact accepted checker/VLM result agreement",
            },
        )


__all__ = [
    "CheckerVlmEvaluationJudge",
    "CheckerVlmEvaluationOutcome",
    "EvaluationObservationTracker",
    "FrozenPActDecision",
    "FrozenPActPolicy",
    "FrozenPActSnapshot",
    "LedgerCriticalAlarmCounter",
    "LivePActSnapshotProvider",
    "NativeEvaluationRunBinding",
    "NativeEvaluationRunStore",
    "NativeEvaluationSuiteMigration",
    "NativeSm64EvaluationBounds",
    "NativeSm64EvaluationCancelled",
    "NativeSm64EvaluationCleanupError",
    "NativeSm64EvaluationError",
    "NativeSm64EvaluationGoal",
    "NativeSm64EvaluationSuiteCompatibility",
    "NativeSm64FrozenPolicyEvaluator",
    "NativeSm64ObservationTracker",
    "NativeSm64ObservationTrackerFactory",
    "SM64_HUD_STAR_DELTA_EVALUATION_CHECKER_ID",
    "Sm64HudOcrVlmEvaluationJudge",
    "Sm64HudStarReader",
]
