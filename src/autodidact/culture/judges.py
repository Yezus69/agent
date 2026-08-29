"""Auditable checker and VLM judgment flows.

The checker path deliberately keeps validation, execution, credit, and audit
as separate capabilities.  A :class:`CheckerBinding` joins those capabilities
only when the catalog and reward registry describe the exact same validated
checker.  No raw checker return escapes as learner reward; the only rewarded
value returned by this module is issued by :class:`RewardRegistry`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
from threading import RLock
from collections.abc import Mapping
from typing import Protocol, cast

import numpy as np
import torch

from autodidact.contracts import (
    Alarm,
    GoalSpec,
    PredicateReturn,
    Verdict,
    VerdictEvidence,
)

from .checkers import (
    CheckerArtifactError,
    CheckerCatalog,
    CheckerCatalogError,
    CheckerSandbox,
    ValidatedChecker,
)
from .prompts import PromptName, render_prompt
from .reward_registry import (
    CheckerSource,
    RegisteredReward,
    RewardChannel,
    RewardIssuer,
    RewardRegistry,
)
from .transport import CultureClient


class JudgeError(RuntimeError):
    """Base class for judge-flow failures."""


class JudgeInputError(JudgeError, ValueError):
    """A clip or judgment request violates the judge boundary."""


class CheckerBindingError(JudgeError):
    """A checker catalog entry and reward channel do not match exactly."""


class VLMVerdictMismatchError(JudgeError):
    """A schema-valid VLM verdict does not describe the requested clip."""


class SpotCheckError(JudgeError):
    """Checker and VLM verdicts cannot form a valid spot-check pair."""


class _VerdictLedger(Protocol):
    def append_verdict(
        self, verdict: Verdict, *, event_id: str | None = None
    ) -> object: ...


class _AlarmLedger(Protocol):
    def append_alarm(self, alarm: Alarm, *, event_id: str | None = None) -> object: ...


def _require_verdict_ledger(ledger: object) -> _VerdictLedger:
    if not callable(getattr(ledger, "append_verdict", None)):
        raise TypeError("ledger must provide append_verdict")
    return cast(_VerdictLedger, ledger)


def _require_alarm_ledger(ledger: object) -> _AlarmLedger:
    if not callable(getattr(ledger, "append_alarm", None)):
        raise TypeError("ledger must provide append_alarm")
    return cast(_AlarmLedger, ledger)


def _require_identifier(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value or value.strip() != value:
        raise JudgeInputError(
            f"{field_name} must be a non-empty string without edge whitespace"
        )
    return value


def _require_reward_step(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise JudgeInputError("reward_step must be a nonnegative integer")
    return value


@dataclass(frozen=True, slots=True, eq=False)
class PixelClip:
    """An immutable RGB clip with an exact game-time mapping for every frame."""

    frame_seq: np.ndarray = field(repr=False, compare=False)
    t_game_ms: tuple[int, ...]
    digest: str = field(init=False)

    def __post_init__(self) -> None:
        frames = self.frame_seq
        if not isinstance(frames, np.ndarray):
            raise TypeError("frame_seq must be a NumPy array")
        if frames.dtype != np.uint8:
            raise JudgeInputError("frame_seq must have dtype uint8")
        if (
            frames.ndim != 4
            or frames.shape[0] < 1
            or frames.shape[1] < 1
            or frames.shape[2] < 1
            or frames.shape[3] != 3
        ):
            raise JudgeInputError(
                "frame_seq must have shape [T,H,W,3] with positive dimensions"
            )

        timestamps = self.t_game_ms
        if not isinstance(timestamps, tuple):
            if isinstance(timestamps, (str, bytes, bytearray)):
                raise TypeError("t_game_ms must be a sequence of integers")
            try:
                timestamps = tuple(timestamps)
            except TypeError as error:
                raise TypeError("t_game_ms must be a sequence of integers") from error
        if len(timestamps) != int(frames.shape[0]):
            raise JudgeInputError(
                "t_game_ms must contain exactly one timestamp per input frame"
            )
        if any(
            isinstance(timestamp, bool)
            or not isinstance(timestamp, int)
            or timestamp < 0
            for timestamp in timestamps
        ):
            raise JudgeInputError(
                "t_game_ms must contain only nonnegative integer timestamps"
            )
        if any(
            current < previous for previous, current in zip(timestamps, timestamps[1:])
        ):
            raise JudgeInputError("t_game_ms must be nondecreasing")

        # A clip is evidence.  Copying closes the caller-mutation race between
        # prompt/checker execution and the timestamped verdict we persist.
        immutable_bytes = np.ascontiguousarray(frames).tobytes(order="C")
        owned_frames = np.frombuffer(immutable_bytes, dtype=np.uint8).reshape(
            frames.shape
        )
        digest_metadata = {
            "dtype": owned_frames.dtype.str,
            "shape": list(owned_frames.shape),
            "t_game_ms": list(timestamps),
            "version": 1,
        }
        digest = hashlib.sha256()
        digest.update(b"autodidact.pixel-clip\0")
        digest.update(_canonical_json(digest_metadata).encode("utf-8"))
        digest.update(b"\0")
        digest.update(immutable_bytes)
        object.__setattr__(self, "frame_seq", owned_frames)
        object.__setattr__(self, "t_game_ms", timestamps)
        object.__setattr__(self, "digest", digest.hexdigest())


@dataclass(frozen=True, slots=True)
class CheckerBinding:
    """A catalog capability paired with its exact registry capability."""

    checker: ValidatedChecker
    channel: RewardChannel
    _catalog: CheckerCatalog = field(repr=False, compare=False)
    _registry: RewardRegistry = field(repr=False, compare=False)
    _issuer: RewardIssuer = field(repr=False, compare=False)

    @property
    def checker_id(self) -> str:
        return self.checker.artifact.checker_id

    @property
    def validation_digest(self) -> str:
        return self.checker.report.validation_digest

    def verify(self) -> None:
        """Recheck both authorities, including artifact immutability."""

        _verify_binding(
            catalog=self._catalog,
            registry=self._registry,
            channel=self.channel,
            expected_checker=self.checker,
        )
        if self._registry.issuer(self.channel) is not self._issuer:
            raise CheckerBindingError("reward issuer changed after binding")


def _verify_binding(
    *,
    catalog: CheckerCatalog,
    registry: RewardRegistry,
    channel: RewardChannel,
    expected_checker: ValidatedChecker | None = None,
) -> ValidatedChecker:
    if not isinstance(catalog, CheckerCatalog):
        raise TypeError("catalog must be a CheckerCatalog")
    if not isinstance(registry, RewardRegistry):
        raise TypeError("registry must be a RewardRegistry")
    if type(channel) is not RewardChannel:
        raise TypeError("channel must be a RewardChannel")
    try:
        registered = registry.registration(channel.channel)
    except (KeyError, TypeError, ValueError) as error:
        raise CheckerBindingError(
            "reward channel is not registered in the supplied registry"
        ) from error
    if registered is not channel:
        raise CheckerBindingError(
            "reward channel handle was not issued by the supplied registry"
        )
    if type(channel.source) is not CheckerSource:
        raise CheckerBindingError("reward channel source must be CheckerSource")

    source = channel.source
    try:
        checker = catalog.get(source.checker_id)
    except (CheckerArtifactError, CheckerCatalogError) as error:
        raise CheckerBindingError(
            f"checker {source.checker_id!r} is not catalog-validated"
        ) from error
    if expected_checker is not None and checker is not expected_checker:
        raise CheckerBindingError("catalog checker changed after binding")
    if checker.artifact.checker_id != source.checker_id:
        raise CheckerBindingError("checker_id differs between catalog and channel")
    report = checker.report
    if report.checker_id != source.checker_id:
        raise CheckerBindingError("validation report checker_id does not match channel")
    if report.source_digest != checker.artifact.source_digest:
        raise CheckerBindingError("validation report does not match checker artifact")
    if report.validation_digest != source.validation_digest:
        raise CheckerBindingError(
            "validation_digest differs between catalog and channel"
        )
    return checker


def bind_checker(
    *,
    catalog: CheckerCatalog,
    registry: RewardRegistry,
    channel: RewardChannel,
) -> CheckerBinding:
    """Bind only an exact catalog validation and registry declaration."""

    checker = _verify_binding(
        catalog=catalog,
        registry=registry,
        channel=channel,
    )
    return CheckerBinding(
        checker=checker,
        channel=channel,
        _catalog=catalog,
        _registry=registry,
        _issuer=registry.issuer(channel),
    )


@dataclass(frozen=True, slots=True)
class CheckerBindingIdentity:
    """Stable public identity of the checker authority used for a judgment."""

    checker_id: str
    validation_digest: str
    reward_channel: str


@dataclass(frozen=True, slots=True)
class CheckerJudgment:
    """The checker wire result, persisted verdict, and registered reward."""

    predicate_return: PredicateReturn
    verdict: Verdict
    reward: RegisteredReward
    clip_digest: str
    binding_identity: CheckerBindingIdentity


class CheckerJudge:
    """Evaluate a bound checker and turn its output into audited credit."""

    def __init__(
        self,
        binding: CheckerBinding,
        *,
        sandbox: CheckerSandbox,
        ledger: _VerdictLedger,
    ) -> None:
        if not isinstance(binding, CheckerBinding):
            raise TypeError("binding must be a CheckerBinding")
        if not isinstance(sandbox, CheckerSandbox):
            raise TypeError("sandbox must be a CheckerSandbox")
        self._binding = binding
        self._sandbox = sandbox
        self._ledger = _require_verdict_ledger(ledger)
        binding.verify()

    @property
    def binding(self) -> CheckerBinding:
        return self._binding

    def evaluate(
        self,
        goal: GoalSpec,
        episode_id: str,
        clip: PixelClip,
        *,
        reward_step: int,
    ) -> CheckerJudgment:
        """Run the checker, persist its verdict, then resolve its reward.

        The verdict is appended before credit resolution.  Consequently, a
        channel suspended concurrently with this call may leave an audited
        verdict but can never return reward after the suspension linearizes.
        """

        if not isinstance(goal, GoalSpec):
            raise TypeError("goal must be a GoalSpec")
        if not isinstance(clip, PixelClip):
            raise TypeError("clip must be a PixelClip")
        episode_id = _require_identifier(episode_id, "episode_id")
        reward_step = _require_reward_step(reward_step)
        self._binding.verify()
        if goal.predicate.checker_id != self._binding.checker_id:
            raise CheckerBindingError(
                "goal predicate checker_id does not match the bound checker"
            )

        returned = self._sandbox.run(
            self._binding.checker.artifact,
            clip.frame_seq,
            goal.predicate.params,
        )
        evidence = tuple(
            VerdictEvidence(
                t_ms=clip.t_game_ms[item.frame_index],
                note=item.note,
            )
            for item in returned.evidence
        )
        verdict = Verdict(
            goal_id=goal.goal_id,
            episode_id=episode_id,
            result=returned.result,
            confidence=returned.confidence,
            source="checker",
            evidence=evidence,
            flips=0,
        )
        binding_identity = CheckerBindingIdentity(
            checker_id=self._binding.checker_id,
            validation_digest=self._binding.validation_digest,
            reward_channel=self._binding.channel.channel,
        )
        self._ledger.append_verdict(
            verdict,
            event_id=_verdict_event_id(
                verdict,
                clip_digest=clip.digest,
                authority={
                    "checker_id": binding_identity.checker_id,
                    "validation_digest": binding_identity.validation_digest,
                    "reward_channel": binding_identity.reward_channel,
                },
            ),
        )
        raw_reward = torch.tensor(returned.step_returns, dtype=torch.float32)
        reward = self._binding._issuer.issue(raw_reward, step=reward_step)
        return CheckerJudgment(
            predicate_return=returned,
            verdict=verdict,
            reward=reward,
            clip_digest=clip.digest,
            binding_identity=binding_identity,
        )


@dataclass(frozen=True, slots=True)
class VLMJudgment:
    """A persisted VLM verdict bound to the exact clip it judged."""

    verdict: Verdict
    clip_digest: str


class VLMClipJudge:
    """Run the packaged CLIP_JUDGE prompt and persist a clip-bound verdict."""

    def __init__(
        self,
        client: CultureClient,
        *,
        ledger: _VerdictLedger,
        max_tokens: int | None = None,
    ) -> None:
        if not isinstance(client, CultureClient):
            raise TypeError("client must be a CultureClient")
        if max_tokens is not None and (
            isinstance(max_tokens, bool)
            or not isinstance(max_tokens, int)
            or max_tokens <= 0
        ):
            raise ValueError("max_tokens must be a positive integer or None")
        self._client = client
        self._ledger = _require_verdict_ledger(ledger)
        self._max_tokens = max_tokens

    def evaluate(
        self,
        goal: GoalSpec,
        episode_id: str,
        clip: PixelClip,
    ) -> VLMJudgment:
        if not isinstance(goal, GoalSpec):
            raise TypeError("goal must be a GoalSpec")
        if not isinstance(clip, PixelClip):
            raise TypeError("clip must be a PixelClip")
        episode_id = _require_identifier(episode_id, "episode_id")

        clip_context = {
            "frame_count": len(clip.t_game_ms),
            "frames": [
                {"frame_index": index, "t_game_ms": timestamp}
                for index, timestamp in enumerate(clip.t_game_ms)
            ],
            "required_verdict_identity": {
                "goal_id": goal.goal_id,
                "episode_id": episode_id,
                "source": "vlm",
            },
            "allowed_evidence_t_ms": sorted(set(clip.t_game_ms)),
        }
        prompt = render_prompt(
            PromptName.CLIP_JUDGE,
            goal_spec=_canonical_json(goal.model_dump(mode="json")),
            clip_context=_canonical_json(clip_context),
            verdict_schema=_canonical_json(Verdict.model_json_schema()),
        )
        verdict = self._client.complete_model(
            tuple(clip.frame_seq[index] for index in range(len(clip.t_game_ms))),
            prompt,
            Verdict,
            max_tokens=self._max_tokens,
        )
        self._validate_identity(verdict, goal=goal, episode_id=episode_id, clip=clip)
        self._ledger.append_verdict(
            verdict,
            event_id=_verdict_event_id(
                verdict,
                clip_digest=clip.digest,
                authority={
                    "backend": self._client.spec.backend,
                    "model_id": self._client.spec.model_id,
                    "revision": self._client.spec.revision,
                },
            ),
        )
        return VLMJudgment(verdict=verdict, clip_digest=clip.digest)

    @staticmethod
    def _validate_identity(
        verdict: Verdict,
        *,
        goal: GoalSpec,
        episode_id: str,
        clip: PixelClip,
    ) -> None:
        mismatches: list[str] = []
        if verdict.goal_id != goal.goal_id:
            mismatches.append("goal_id")
        if verdict.episode_id != episode_id:
            mismatches.append("episode_id")
        if verdict.source != "vlm":
            mismatches.append("source")
        allowed_timestamps = frozenset(clip.t_game_ms)
        if any(item.t_ms not in allowed_timestamps for item in verdict.evidence):
            mismatches.append("evidence.t_ms")
        if mismatches:
            raise VLMVerdictMismatchError(
                "VLM verdict does not match requested clip: " + ", ".join(mismatches)
            )


def _canonical_json(value: object) -> str:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def _verdict_event_id(
    verdict: Verdict,
    *,
    clip_digest: str,
    authority: Mapping[str, str],
) -> str:
    """Name a ledger verdict by its exact pixels, authority, and payload."""

    envelope = {
        "authority": dict(authority),
        "clip_digest": clip_digest,
        "verdict": verdict.model_dump(mode="json"),
        "version": 1,
    }
    payload_digest = hashlib.sha256(
        _canonical_json(envelope).encode("utf-8")
    ).hexdigest()
    return f"verdict:{verdict.source}:{clip_digest}:{payload_digest}"


@dataclass(frozen=True, slots=True)
class SpotCheckStats:
    total: int
    disagreements: int
    disagreement_ratio: float
    suspended: bool
    alarm_id: str | None


@dataclass(slots=True)
class _MutableSpotCheckStats:
    total: int = 0
    disagreements: int = 0
    alarm_id: str | None = None


class JudgeDriftTracker:
    """Thread-safe checker/VLM disagreement tripwire for one bound channel.

    The deterministic alarm is appended before suspension.  If that append
    fails, neither the proposed sample nor suspension is committed, so the
    caller can retry without losing the court record.  Once suspension
    succeeds, the registry makes it irreversible.
    """

    def __init__(
        self,
        binding: CheckerBinding,
        *,
        ledger: _AlarmLedger,
        max_disagreement: float,
    ) -> None:
        if not isinstance(binding, CheckerBinding):
            raise TypeError("binding must be a CheckerBinding")
        if isinstance(max_disagreement, bool) or not isinstance(
            max_disagreement, (int, float)
        ):
            raise TypeError("max_disagreement must be a probability")
        if not math.isfinite(max_disagreement) or not 0 <= max_disagreement <= 1:
            raise ValueError("max_disagreement must be between zero and one")
        binding.verify()
        self._binding = binding
        self._ledger = _require_alarm_ledger(ledger)
        self._max_disagreement = float(max_disagreement)
        self._lock = RLock()
        self._state = _MutableSpotCheckStats()

    @property
    def max_disagreement(self) -> float:
        return self._max_disagreement

    def record(
        self,
        checker: CheckerJudgment,
        vlm: VLMJudgment,
    ) -> SpotCheckStats:
        """Record one matching checker/VLM pair and enforce the tripwire."""

        self._validate_pair(checker, vlm)
        self._binding.verify()
        disagreement = checker.verdict.result != vlm.verdict.result

        with self._lock:
            proposed_total = self._state.total + 1
            proposed_disagreements = self._state.disagreements + int(disagreement)
            ratio = proposed_disagreements / proposed_total
            alarm_id = self._state.alarm_id
            if alarm_id is None and ratio > self._max_disagreement:
                alarm = self._drift_alarm(
                    total=proposed_total,
                    disagreements=proposed_disagreements,
                    triggering_clip_digest=checker.clip_digest,
                )
                # Audit first.  See the class docstring for retry semantics.
                self._ledger.append_alarm(alarm)
                self._binding._registry.suspend(self._binding.channel)
                alarm_id = alarm.alarm_id

            self._state.total = proposed_total
            self._state.disagreements = proposed_disagreements
            self._state.alarm_id = alarm_id
            return self._snapshot_locked()

    def snapshot(self) -> SpotCheckStats:
        with self._lock:
            return self._snapshot_locked()

    def _snapshot_locked(self) -> SpotCheckStats:
        ratio = (
            self._state.disagreements / self._state.total if self._state.total else 0.0
        )
        return SpotCheckStats(
            total=self._state.total,
            disagreements=self._state.disagreements,
            disagreement_ratio=ratio,
            suspended=self._binding._registry.is_suspended(self._binding.channel),
            alarm_id=self._state.alarm_id,
        )

    def _validate_pair(
        self,
        checker: CheckerJudgment,
        vlm: VLMJudgment,
    ) -> None:
        if not isinstance(checker, CheckerJudgment) or not isinstance(vlm, VLMJudgment):
            raise TypeError(
                "spot checks require CheckerJudgment and VLMJudgment values"
            )
        checker_verdict = checker.verdict
        vlm_verdict = vlm.verdict
        mismatches: list[str] = []
        if checker_verdict.source != "checker":
            mismatches.append("first source must be checker")
        if vlm_verdict.source != "vlm":
            mismatches.append("second source must be vlm")
        if checker_verdict.goal_id != vlm_verdict.goal_id:
            mismatches.append("goal_id")
        if checker_verdict.episode_id != vlm_verdict.episode_id:
            mismatches.append("episode_id")
        if checker.clip_digest != vlm.clip_digest:
            mismatches.append("clip_digest")
        identity = checker.binding_identity
        if identity.checker_id != self._binding.checker_id:
            mismatches.append("checker_id")
        if identity.validation_digest != self._binding.validation_digest:
            mismatches.append("validation_digest")
        if identity.reward_channel != self._binding.channel.channel:
            mismatches.append("reward_channel")
        if mismatches:
            raise SpotCheckError(
                "invalid checker/VLM spot-check pair: " + ", ".join(mismatches)
            )

    def _drift_alarm(
        self,
        *,
        total: int,
        disagreements: int,
        triggering_clip_digest: str,
    ) -> Alarm:
        identity = {
            "channel": self._binding.channel.channel,
            "checker_id": self._binding.checker_id,
            "validation_digest": self._binding.validation_digest,
            "total": total,
            "disagreements": disagreements,
            "max_disagreement": self._max_disagreement,
            "triggering_clip_digest": triggering_clip_digest,
        }
        digest = hashlib.sha256(_canonical_json(identity).encode("utf-8")).hexdigest()
        ratio = disagreements / total
        return Alarm(
            alarm_id=f"judge_drift:{digest}",
            tripwire="judge_drift",
            severity="critical",
            detail=(
                f"checker {self._binding.checker_id!r} disagreed with the VLM on "
                f"{disagreements} of {total} spot-checks ({ratio:.6f}); configured "
                f"maximum is {self._max_disagreement:.6f}; reward channel "
                f"{self._binding.channel.channel!r} suspended; triggering clip "
                f"sha256={triggering_clip_digest}"
            ),
            action_taken="pause_channel",
        )


__all__ = [
    "CheckerBinding",
    "CheckerBindingError",
    "CheckerBindingIdentity",
    "CheckerJudge",
    "CheckerJudgment",
    "JudgeDriftTracker",
    "JudgeError",
    "JudgeInputError",
    "PixelClip",
    "SpotCheckError",
    "SpotCheckStats",
    "VLMClipJudge",
    "VLMJudgment",
    "VLMVerdictMismatchError",
    "bind_checker",
]
