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
from dataclasses import dataclass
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
    GoalSpec,
    Observation,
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
            raise RuntimeDayCycleIntegrityError(
                "frozen P-ACT module set is incomplete"
            )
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


class NativeSm64ObservationTracker:
    """Track visible stars and conservative known-place coverage from pixels."""

    def __init__(
        self,
        semantic_encoder: object,
        place_graph: PlaceGraph,
        *,
        star_reader: object | None = None,
        semantic_authority_id: str,
    ) -> None:
        if not callable(getattr(semantic_encoder, "encode_places", None)):
            raise TypeError("semantic_encoder must provide encode_places()")
        if not isinstance(place_graph, PlaceGraph):
            raise TypeError("place_graph must be PlaceGraph")
        reader = Sm64HudStarReader() if star_reader is None else star_reader
        if not callable(getattr(reader, "read_star_count", None)):
            raise TypeError("star_reader must provide read_star_count()")
        star_authority = _nonblank(
            getattr(reader, "authority_id", None),
            "star_reader.authority_id",
        )
        semantic_authority = _nonblank(
            semantic_authority_id,
            "semantic_authority_id",
        )
        place_graph.verify_integrity()
        self._semantic = semantic_encoder
        self._graph = place_graph
        self._star_reader = reader
        self._nodes = {node.node_id: node for node in place_graph.nodes()}
        self._courses = tuple(
            sorted({place_graph.course_of(node_id) for node_id in self._nodes})
        )
        self._previous_by_course: dict[str, str] = {}
        self._visited: set[str] = set()
        self._graph_authority = self._place_graph_authority(place_graph)
        payload = {
            "place_graph": self._graph_authority,
            "semantic": semantic_authority,
            "star_reader": star_authority,
            "version": 1,
        }
        self._authority_id = (
            f"sm64-observation-sha256:{_sha256(_canonical_bytes(payload))}"
        )

    @staticmethod
    def _place_graph_authority(place_graph: PlaceGraph) -> str:
        verification = place_graph.verify_integrity()
        nodes = place_graph.nodes()
        edges = place_graph.edges()
        payload = {
            "edges": [edge.model_dump(mode="json") for edge in edges],
            "nodes": [
                {
                    "course_id": place_graph.course_of(node.node_id),
                    "embedding_sha256": _sha256(
                        np.asarray(node.embedding, dtype=np.float32).tobytes(order="C")
                    ),
                    "name": node.name,
                    "node_id": node.node_id,
                    "thumb_ref": node.thumb_ref,
                    "visits": node.visits,
                }
                for node in nodes
            ],
            "verification": {
                "edge_count": verification.edge_count,
                "node_count": verification.node_count,
                "traversal_count": verification.traversal_count,
            },
            "version": 1,
        }
        return f"place-graph-sha256:{_sha256(_canonical_bytes(payload))}"

    @property
    def authority_id(self) -> str:
        return self._authority_id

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
        matches = []
        for course in self._courses:
            previous = self._previous_by_course.get(course)
            match = self._graph.find_match(
                embedding[0],
                course_id=course,
                previous_node_id=previous,
            )
            if match is not None and match.node.node_id in self._nodes:
                matches.append((course, match))
        # Without hidden course state, a frame that matches multiple isolated
        # course partitions is ambiguous and contributes no coverage.
        if len(matches) == 1:
            course, match = matches[0]
            self._visited.add(match.node.node_id)
            self._previous_by_course[course] = match.node.node_id
        return star_count

    def place_graph_coverage(self) -> float:
        self._graph.verify_integrity()
        if self._place_graph_authority(self._graph) != self._graph_authority:
            raise RuntimeDayCycleIntegrityError(
                "place graph changed during native evaluation"
            )
        if any(self._graph.get_node(node_id) is None for node_id in self._nodes):
            raise RuntimeDayCycleIntegrityError(
                "place graph lost a node during native evaluation"
            )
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

    @property
    def authority_id(self) -> str:
        return self().authority_id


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


@dataclass(frozen=True, slots=True)
class NativeEvaluationRunBinding:
    """Verified immutable identity for one nightly evaluation invocation."""

    manifest_sha256: str
    policy_id: str
    snapshot_sha256: str | None
    suite_sha256: str


class NativeEvaluationRunStore:
    """Durably pin one day-cycle invocation to one exact frozen policy."""

    _SCHEMA = """
        BEGIN IMMEDIATE;
        CREATE TABLE IF NOT EXISTS native_evaluation_runs (
            invocation_key TEXT PRIMARY KEY,
            manifest_json TEXT NOT NULL,
            manifest_sha256 TEXT NOT NULL
        ) STRICT;
        CREATE TRIGGER IF NOT EXISTS native_evaluation_runs_no_update
            BEFORE UPDATE ON native_evaluation_runs
            BEGIN SELECT RAISE(ABORT, 'native evaluation runs are immutable'); END;
        CREATE TRIGGER IF NOT EXISTS native_evaluation_runs_no_delete
            BEFORE DELETE ON native_evaluation_runs
            BEGIN SELECT RAISE(ABORT, 'native evaluation runs are immutable'); END;
        COMMIT;
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.snapshot_directory = self.path.with_name(
            f"{self.path.name}.snapshots"
        )
        self.snapshot_directory.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.executescript(self._SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=30.0)
        try:
            connection.execute("PRAGMA busy_timeout=30000")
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
    ) -> str:
        selected_snapshot = (
            None
            if snapshot_sha256 is None
            else _lower_sha256(snapshot_sha256, "snapshot_sha256")
        )
        payload = {
            "callback": invocation.callback,
            "cadence": invocation.cadence,
            "config_hash": _nonblank(config_hash, "config_hash"),
            "invocation_key": invocation.idempotency_key,
            "policy_id": _nonblank(policy_id, "policy_id"),
            "suite_sha256": _lower_sha256(suite_sha256, "suite_sha256"),
            "version": 1 if selected_snapshot is None else 2,
        }
        if selected_snapshot is not None:
            payload["snapshot_format"] = "safetensors-content-addressed-v1"
            payload["snapshot_sha256"] = selected_snapshot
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
            raise RuntimeDayCycleIntegrityError(
                "nightly retry attempted to replace its pinned frozen policy or suite"
            )
        return digest

    def binding(
        self,
        invocation: DayCycleInvocation,
        *,
        suite_sha256: str,
        config_hash: str,
    ) -> NativeEvaluationRunBinding | None:
        """Return a fully verified existing invocation binding, if any."""

        if not isinstance(invocation, DayCycleInvocation):
            raise TypeError("invocation must be DayCycleInvocation")
        selected_suite = _lower_sha256(suite_sha256, "suite_sha256")
        selected_config = _nonblank(config_hash, "config_hash")
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT manifest_json, manifest_sha256
                FROM native_evaluation_runs
                WHERE invocation_key = ?
                """,
                (invocation.idempotency_key,),
            ).fetchone()
        if row is None:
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
            or payload.get("config_hash") != selected_config
            or payload.get("invocation_key") != invocation.idempotency_key
            or payload.get("suite_sha256") != selected_suite
            or payload.get("version") not in (1, 2)
        ):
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
        expected_keys = (
            base_keys
            if payload["version"] == 1
            else base_keys | {"snapshot_format", "snapshot_sha256"}
        )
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
        if payload["version"] == 2:
            if payload.get("snapshot_format") != (
                "safetensors-content-addressed-v1"
            ):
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
        return NativeEvaluationRunBinding(
            manifest_sha256=digest,
            policy_id=policy_id,
            snapshot_sha256=snapshot_sha256,
            suite_sha256=selected_suite,
        )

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
        self.unresolved_critical_alarms = unresolved_critical_alarms
        self.cancellation = cancellation
        self.monotonic = monotonic
        self.utc_ms = utc_ms

    def _compute_suite_digest(self, observation_authority_id: str) -> str:
        goals = []
        for item in self.goals:
            token = np.asarray(item.goal_token, dtype=np.float32)
            goals.append(
                {
                    "authority_id": item.judge.authority_id,
                    "family": item.family,
                    "goal": item.goal.model_dump(mode="json"),
                    "goal_token_sha256": _sha256(token.tobytes(order="C")),
                }
            )
        payload = {
            "boot_authority_id": self.boot_authority_id,
            "boot_executable_sha256": self.boot_executable_sha256,
            "bounds": {
                "action_timeout_seconds": self.bounds.action_timeout_seconds,
                "clip_max_frames": self.bounds.clip_max_frames,
                "expected_initial_stars": self.bounds.expected_initial_stars,
                "max_actions": self.bounds.max_actions,
                "max_play_simulated_ms": self.bounds.max_play_simulated_ms,
                "max_wall_seconds": self.bounds.max_wall_seconds,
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
        return _sha256(_canonical_bytes(payload))

    def _evaluation_id(
        self,
        invocation: DayCycleInvocation,
        policy_id: str,
        seed: int,
        suite_digest: str,
    ) -> str:
        payload = {
            "invocation": invocation.idempotency_key,
            "policy_id": policy_id,
            "seed": seed,
            "suite_sha256": _lower_sha256(suite_digest, "suite_digest"),
            "version": 2,
        }
        return f"sm64-native-eval-{_sha256(_canonical_bytes(payload))}"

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
        seed: int,
    ) -> EvaluationResult:
        if (
            existing.evaluation_id != evaluation_id
            or existing.policy_id != policy_id
            or existing.config_hash != self.config_hash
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
        observation_authority_id: str,
    ) -> tuple[EvaluationResult, int, int]:
        self._raise_if_cancelled("before fixed-seed evaluation")
        tracker = self.observation_tracker()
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
            config_hash=self.config_hash,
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
        observation_authority_id: str,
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
                        observation_authority_id=observation_authority_id,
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
        observation_authority_id = _nonblank(
            getattr(self.observation_tracker, "authority_id", None),
            "observation_tracker.authority_id",
        )
        suite_digest = self._compute_suite_digest(observation_authority_id)
        binding = self.run_store.binding(
            invocation,
            suite_sha256=suite_digest,
            config_hash=self.config_hash,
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
                raise TypeError(
                    "durable snapshot provider returned a foreign result"
                )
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
                config_hash=self.config_hash,
                snapshot_sha256=snapshot_sha256,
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
                        seed=seed,
                    )
            actions = 0
            undecided = 0
            appended = 0
            if missing:
                produced, actions, undecided, appended = self._run_missing(
                    policy=policy,
                    missing=missing,
                    observation_authority_id=observation_authority_id,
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
    "NativeSm64EvaluationBounds",
    "NativeSm64EvaluationCancelled",
    "NativeSm64EvaluationCleanupError",
    "NativeSm64EvaluationError",
    "NativeSm64EvaluationGoal",
    "NativeSm64FrozenPolicyEvaluator",
    "NativeSm64ObservationTracker",
    "NativeSm64ObservationTrackerFactory",
    "SM64_HUD_STAR_DELTA_EVALUATION_CHECKER_ID",
    "Sm64HudOcrVlmEvaluationJudge",
    "Sm64HudStarReader",
]
