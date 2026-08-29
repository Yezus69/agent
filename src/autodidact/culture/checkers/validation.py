"""Auditor-labelled validation and immutable registration of checkers."""

from __future__ import annotations

import hashlib
import json
import math
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Literal

import numpy as np

from autodidact.contracts import EpisodeMeta, PredicateReturn

from .sandbox import (
    CHECKER_SOURCE_POLICY_VERSION,
    CheckerArtifact,
    CheckerSandbox,
)

DecisiveResult = Literal["achieved", "failed"]
_VALIDATION_POLICY_VERSION = "checker-validation-v2"
_PREDICATE_RETURN_SCHEMA_VERSION = "predicate-return-v1"


class CheckerValidationError(RuntimeError):
    """A validation fixture or validation operation is invalid."""


class CheckerRejectedError(CheckerValidationError):
    """A checker disagrees with too many Auditor-labelled clips."""

    def __init__(self, report: "CheckerValidationReport") -> None:
        self.report = report
        super().__init__(
            f"checker {report.checker_id} disagreement "
            f"{report.disagreement_rate:.3%} exceeds "
            f"{report.maximum_disagreement:.3%}"
        )


class CheckerCatalogError(RuntimeError):
    """A validated checker catalog operation conflicts or misses."""


def _canonical_json_mapping(value: Mapping[str, object]) -> str:
    if any(not isinstance(key, str) for key in value):
        raise ValueError("checker parameter keys must be strings")
    try:
        return json.dumps(
            dict(value),
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
    except (TypeError, ValueError) as error:
        raise ValueError("checker params must be JSON values") from error


def _freeze_json(value: object) -> object:
    if isinstance(value, dict):
        return MappingProxyType(
            {str(key): _freeze_json(item) for key, item in value.items()}
        )
    if isinstance(value, list):
        return tuple(_freeze_json(item) for item in value)
    return value


@dataclass(frozen=True, slots=True)
class CheckerValidationCase:
    """One self-generated clip with a decisive Auditor ensemble label."""

    clip_id: str
    episode_meta: EpisodeMeta
    frame_seq: np.ndarray = field(compare=False, repr=False)
    params: Mapping[str, object] = field(compare=False, repr=False)
    expected_result: DecisiveResult
    _params_json: str = field(init=False, compare=False, repr=False)

    def __post_init__(self) -> None:
        if (
            not isinstance(self.clip_id, str)
            or not self.clip_id
            or self.clip_id.strip() != self.clip_id
        ):
            raise ValueError("clip_id must be non-empty without edge whitespace")
        if not isinstance(self.frame_seq, np.ndarray):
            raise TypeError("frame_seq must be a NumPy array")
        if not isinstance(self.episode_meta, EpisodeMeta):
            raise TypeError("episode_meta must be a validated EpisodeMeta")
        if not isinstance(self.params, Mapping):
            raise TypeError("params must be a mapping")
        if self.expected_result not in {"achieved", "failed"}:
            raise ValueError("validation labels must be achieved or failed")
        normalized_frames = CheckerSandbox._validate_frames(self.frame_seq)
        immutable_bytes = normalized_frames.tobytes(order="C")
        frames = np.frombuffer(immutable_bytes, dtype=np.uint8).reshape(
            normalized_frames.shape
        )
        params_json = _canonical_json_mapping(self.params)
        params_value = json.loads(params_json)
        object.__setattr__(self, "frame_seq", frames)
        object.__setattr__(self, "params", _freeze_json(params_value))
        object.__setattr__(self, "_params_json", params_json)

    def params_payload(self) -> dict[str, object]:
        """Return a fresh JSON-compatible copy of the immutable parameters."""

        payload = json.loads(self._params_json)
        if not isinstance(payload, dict):  # constructor guarantees this invariant
            raise AssertionError("canonical checker parameters are not an object")
        return payload


@dataclass(frozen=True, slots=True)
class CheckerValidationReport:
    """Complete, deterministic evidence for one validation decision."""

    checker_id: str
    source_digest: str
    validation_digest: str
    policy_version: str
    minimum_clips: int
    clip_count: int
    agreement_count: int
    disagreement_rate: float
    maximum_disagreement: float
    disagreements: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ValidatedChecker:
    """Capability issued only by the validator that audited the artifact."""

    artifact: CheckerArtifact
    report: CheckerValidationReport
    _authority: object = field(repr=False, compare=False)


def _issued_fingerprint(checker: ValidatedChecker) -> tuple[object, ...]:
    """Snapshot every field that grants a validated checker authority."""

    artifact = checker.artifact
    report = checker.report
    return (
        artifact.checker_id,
        artifact.path,
        artifact.source_digest,
        report.checker_id,
        report.source_digest,
        report.validation_digest,
        report.policy_version,
        report.minimum_clips,
        report.clip_count,
        report.agreement_count,
        report.disagreement_rate,
        report.maximum_disagreement,
        report.disagreements,
    )


class CheckerValidator:
    """Compare one artifact against a nontrivial labelled clip set."""

    def __init__(
        self,
        sandbox: CheckerSandbox,
        *,
        minimum_clips: int,
        maximum_disagreement: float,
    ) -> None:
        if not isinstance(sandbox, CheckerSandbox):
            raise TypeError("sandbox must be a CheckerSandbox")
        if isinstance(minimum_clips, bool) or not isinstance(minimum_clips, int):
            raise TypeError("minimum_clips must be a positive integer")
        if minimum_clips < 1:
            raise ValueError("minimum_clips must be positive")
        if isinstance(maximum_disagreement, bool) or not isinstance(
            maximum_disagreement, (int, float)
        ):
            raise TypeError("maximum_disagreement must be a probability")
        if (
            not math.isfinite(maximum_disagreement)
            or not 0 <= maximum_disagreement <= 1
        ):
            raise ValueError("maximum_disagreement must be between zero and one")
        self._sandbox = sandbox
        self._minimum_clips = minimum_clips
        self._maximum_disagreement = float(maximum_disagreement)
        self._authority = object()
        self._issued_lock = threading.RLock()
        self._issued: dict[int, tuple[ValidatedChecker, tuple[object, ...]]] = {}

    @property
    def minimum_clips(self) -> int:
        return self._minimum_clips

    @property
    def maximum_disagreement(self) -> float:
        return self._maximum_disagreement

    def validate(
        self,
        artifact: CheckerArtifact,
        cases: Sequence[CheckerValidationCase],
    ) -> ValidatedChecker:
        if isinstance(cases, (str, bytes)) or not isinstance(cases, Sequence):
            raise TypeError("cases must be a sequence")
        if len(cases) < self._minimum_clips:
            raise CheckerValidationError(
                f"checker validation needs at least {self._minimum_clips} clips"
            )
        if any(not isinstance(case, CheckerValidationCase) for case in cases):
            raise TypeError("every validation case must be a CheckerValidationCase")
        clip_ids = [case.clip_id for case in cases]
        if len(set(clip_ids)) != len(clip_ids):
            raise CheckerValidationError("validation clip ids must be unique")
        labels = {case.expected_result for case in cases}
        if labels != {"achieved", "failed"}:
            raise CheckerValidationError(
                "validation clips must include achieved and failed outcomes"
            )

        ordered_cases = tuple(sorted(cases, key=lambda case: case.clip_id))
        results = self._sandbox.run_many(
            artifact,
            tuple((case.frame_seq, case.params_payload()) for case in ordered_cases),
        )
        disagreements = tuple(
            case.clip_id
            for case, result in zip(ordered_cases, results)
            if result.result != case.expected_result
        )
        agreement_count = len(ordered_cases) - len(disagreements)
        disagreement_rate = len(disagreements) / len(ordered_cases)
        validation_digest = self._validation_digest(
            artifact,
            ordered_cases,
            results,
            minimum_clips=self._minimum_clips,
            maximum_disagreement=self._maximum_disagreement,
        )
        report = CheckerValidationReport(
            checker_id=artifact.checker_id,
            source_digest=artifact.source_digest,
            validation_digest=validation_digest,
            policy_version=_VALIDATION_POLICY_VERSION,
            minimum_clips=self._minimum_clips,
            clip_count=len(ordered_cases),
            agreement_count=agreement_count,
            disagreement_rate=disagreement_rate,
            maximum_disagreement=self._maximum_disagreement,
            disagreements=disagreements,
        )
        if disagreement_rate > self._maximum_disagreement:
            raise CheckerRejectedError(report)
        checker = ValidatedChecker(artifact, report, self._authority)
        with self._issued_lock:
            self._issued[id(checker)] = (checker, _issued_fingerprint(checker))
        return checker

    def owns(self, checker: ValidatedChecker) -> bool:
        if not isinstance(checker, ValidatedChecker):
            return False
        try:
            current_fingerprint = _issued_fingerprint(checker)
        except (AttributeError, TypeError, ValueError):
            return False
        with self._issued_lock:
            issued = self._issued.get(id(checker))
            return (
                issued is not None
                and issued[0] is checker
                and checker._authority is self._authority
                and issued[1] == current_fingerprint
            )

    @staticmethod
    def _validation_digest(
        artifact: CheckerArtifact,
        cases: Sequence[CheckerValidationCase],
        results: Sequence[PredicateReturn],
        *,
        minimum_clips: int,
        maximum_disagreement: float,
    ) -> str:
        records: list[dict[str, object]] = []
        for case, result in zip(cases, results):
            frames = np.ascontiguousarray(case.frame_seq)
            records.append(
                {
                    "clip_id": case.clip_id,
                    "expected": case.expected_result,
                    "episode_meta": case.episode_meta.model_dump(mode="json"),
                    "frames_sha256": hashlib.sha256(
                        repr(frames.shape).encode("ascii")
                        + frames.dtype.str.encode("ascii")
                        + frames.tobytes()
                    ).hexdigest(),
                    "params": case.params_payload(),
                    "result": result.model_dump(mode="json"),
                }
            )
        envelope = json.dumps(
            {
                "checker_id": artifact.checker_id,
                "source_digest": artifact.source_digest,
                "policy": {
                    "validation": _VALIDATION_POLICY_VERSION,
                    "source": CHECKER_SOURCE_POLICY_VERSION,
                    "predicate_return_schema": _PREDICATE_RETURN_SCHEMA_VERSION,
                    "minimum_clips": minimum_clips,
                    "maximum_disagreement": maximum_disagreement,
                },
                "records": records,
            },
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(envelope).hexdigest()


class CheckerCatalog:
    """Thread-safe set of artifacts accepted by one configured validator."""

    def __init__(self, validator: CheckerValidator) -> None:
        if not isinstance(validator, CheckerValidator):
            raise TypeError("validator must be a CheckerValidator")
        self._validator = validator
        self._lock = threading.RLock()
        self._checkers: dict[str, ValidatedChecker] = {}

    def register(self, checker: ValidatedChecker) -> ValidatedChecker:
        self._verify_checker(checker)
        checker_id = checker.artifact.checker_id
        with self._lock:
            existing = self._checkers.get(checker_id)
            if existing is not None:
                self._verify_checker(existing)
                if existing == checker:
                    return existing
                raise CheckerCatalogError(
                    f"validated checker {checker_id} is already registered"
                )
            self._checkers[checker_id] = checker
            return checker

    def get(self, checker_id: str) -> ValidatedChecker:
        with self._lock:
            try:
                checker = self._checkers[checker_id]
            except KeyError as error:
                raise CheckerCatalogError(
                    f"checker {checker_id!r} is not validated and registered"
                ) from error
        self._verify_checker(checker)
        return checker

    def snapshot(self) -> Mapping[str, ValidatedChecker]:
        with self._lock:
            return MappingProxyType(dict(self._checkers))

    def _verify_checker(self, checker: ValidatedChecker) -> None:
        if not self._validator.owns(checker):
            raise CheckerCatalogError(
                "checker was not issued by this catalog's validator or changed "
                "after validation"
            )
        checker.artifact.verify()
        if checker.report.checker_id != checker.artifact.checker_id:
            raise CheckerCatalogError(
                "validation report checker_id does not match its artifact"
            )
        if checker.report.source_digest != checker.artifact.source_digest:
            raise CheckerCatalogError(
                "validation report source digest does not match its artifact"
            )


__all__ = [
    "CheckerCatalog",
    "CheckerCatalogError",
    "CheckerRejectedError",
    "CheckerValidationCase",
    "CheckerValidationError",
    "CheckerValidationReport",
    "CheckerValidator",
    "DecisiveResult",
    "ValidatedChecker",
]
