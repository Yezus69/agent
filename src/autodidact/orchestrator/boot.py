"""Closed, bounded declarative boot records.

Boot records may operate menus and non-interactive intro screens only.  Their
schema has no labels, targets, branches, scene names, or route vocabulary, so
it cannot grow into a disguised gameplay script.  A terminal verifier is code
injected by the caller and sees only the canonical final Observation.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path, PurePosixPath
import re
import time
from typing import Annotated, Literal, Protocol

import numpy as np
from PIL import Image, UnidentifiedImageError
from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

from autodidact.contracts import Action, Observation
from autodidact.device import ResetTier

from ._yaml import ControlYamlError, load_control_yaml
from .lifecycle import CancellationToken

BOOT_RECORD_SCHEMA_VERSION = 1
BOOT_EVIDENCE_SCHEMA_VERSION = 1
MAX_BOOT_ACTIONS = 128
MAX_BOOT_SIMULATED_MS = 300_000
MAX_BOOT_WALL_SECONDS = 300.0
MAX_BOOT_STEP_SECONDS = 10
MAX_BOOT_EVIDENCE_BYTES = 64 * 1024
MAX_BOOT_FRAME_PNG_BYTES = 1024 * 1024
MAX_DEVICE_MANIFEST_DEPTH = 16
MAX_DEVICE_MANIFEST_BYTES = 64 * 1024
_BOOT_LOAD_AUTHORITY = object()

NonBlank = Annotated[str, StringConstraints(min_length=1, pattern=r"\S")]
Sha256Hex = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
PositiveInt = Annotated[int, Field(strict=True, gt=0)]
PositiveFloat = Annotated[float, Field(gt=0.0, allow_inf_nan=False)]
BootPhase = Literal["menu", "intro"]
CertificationStatus = Literal["uncertified", "certified"]
VerifierId = Annotated[
    str,
    StringConstraints(
        min_length=1,
        max_length=128,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._:/-]*$",
    ),
]


def _tuple_from_list(value: object) -> object:
    return tuple(value) if isinstance(value, list) else value


def _relative_artifact_path(value: str, label: str) -> str:
    if "\\" in value or ":" in value:
        raise ValueError(f"{label} must use a portable relative path")
    selected = PurePosixPath(value)
    if (
        not selected.parts
        or selected.is_absolute()
        or any(part in {"", ".", ".."} for part in selected.parts)
        or selected.as_posix() != value
    ):
        raise ValueError(f"{label} must be a relative path without traversal")
    return value


class _ClosedModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
        validate_default=True,
    )


class BootEvidenceRef(_ClosedModel):
    """A terminal-pixel report located beneath the boot YAML directory."""

    path: NonBlank
    sha256: Sha256Hex

    @field_validator("path")
    @classmethod
    def relative_contained_path(cls, value: str) -> str:
        value = _relative_artifact_path(value, "boot certification evidence")
        if not value.lower().endswith(".json"):
            raise ValueError("boot certification evidence paths must end in .json")
        return value


class BootFrameArtifactRef(_ClosedModel):
    """One digest-pinned RGB PNG in the certified boot trajectory."""

    path: NonBlank
    sha256: Sha256Hex

    @field_validator("path")
    @classmethod
    def relative_contained_path(cls, value: str) -> str:
        value = _relative_artifact_path(value, "boot evidence frame")
        if not value.lower().endswith(".png"):
            raise ValueError("boot evidence frame paths must end in .png")
        return value


class BootTerminalVerifierSample(_ClosedModel):
    """One bounded, pixel-only semantic judgment in a certification quorum."""

    objective_satisfied: bool = Field(strict=True)
    visible_evidence: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1, max_length=512),
    ]


class BootTerminalVerificationReceipt(_ClosedModel):
    """Durable semantic evidence for the final trajectory frame."""

    frame_pixel_sha256: Sha256Hex
    accepted: bool = Field(strict=True)
    samples: Annotated[
        tuple[BootTerminalVerifierSample, ...],
        Field(min_length=1, max_length=8),
        BeforeValidator(_tuple_from_list),
    ]

    @model_validator(mode="after")
    def accepted_matches_unanimous_samples(self) -> "BootTerminalVerificationReceipt":
        unanimous = all(sample.objective_satisfied for sample in self.samples)
        if self.accepted != unanimous:
            raise ValueError("terminal acceptance must equal its unanimous sample vote")
        if not self.accepted:
            raise ValueError("certification cannot retain a rejected terminal receipt")
        return self


class BootTerminalEvidenceReport(_ClosedModel):
    """Strict audit report binding one boot program to one pixel trajectory."""

    schema_version: Literal[BOOT_EVIDENCE_SCHEMA_VERSION]
    game: NonBlank
    boot_executable_sha256: Sha256Hex
    device_manifest_sha256: Sha256Hex
    terminal_verifier_id: VerifierId
    terminal_verifier_config_sha256: Sha256Hex
    frames: Annotated[
        tuple[BootFrameArtifactRef, ...],
        Field(min_length=1, max_length=MAX_BOOT_ACTIONS + 1),
        BeforeValidator(_tuple_from_list),
    ]
    terminal_verification: BootTerminalVerificationReceipt | None = None


class BootCertification(_ClosedModel):
    """Pinned identities checked by :func:`load_boot_record` and replay."""

    status: CertificationStatus
    executable_sha256: Sha256Hex | None = None
    evidence: BootEvidenceRef | None = None
    device_manifest_sha256: Sha256Hex | None = None

    @model_validator(mode="after")
    def complete_only_when_certified(self) -> "BootCertification":
        certification_fields = (
            self.executable_sha256,
            self.evidence,
            self.device_manifest_sha256,
        )
        if self.status == "certified" and any(
            value is None for value in certification_fields
        ):
            raise ValueError(
                "certified boot records require executable, evidence, and device "
                "manifest identities"
            )
        if self.status == "uncertified" and any(
            value is not None for value in certification_fields
        ):
            raise ValueError(
                "uncertified boot records cannot carry certification identities"
            )
        return self


class BootStep(_ClosedModel):
    """One generic menu/intro action; deliberately no semantic label exists."""

    phase: BootPhase
    action: Action
    repeat: PositiveInt = 1


class BootRecord(_ClosedModel):
    """A finite, linear sequence that ends at a pixel-verified terminal."""

    schema_version: Literal[BOOT_RECORD_SCHEMA_VERSION]
    game: NonBlank
    tick_hz: PositiveInt
    certification: BootCertification
    max_actions: Annotated[int, Field(strict=True, gt=0, le=MAX_BOOT_ACTIONS)]
    max_simulated_ms: Annotated[
        int,
        Field(strict=True, gt=0, le=MAX_BOOT_SIMULATED_MS),
    ]
    max_wall_seconds: Annotated[
        float,
        Field(gt=0.0, le=MAX_BOOT_WALL_SECONDS, allow_inf_nan=False),
    ]
    steps: Annotated[tuple[BootStep, ...], BeforeValidator(_tuple_from_list)] = ()

    @model_validator(mode="after")
    def sequence_is_bounded_and_non_gameplay(self) -> "BootRecord":
        if self.certification.status == "certified" and not self.steps:
            raise ValueError("a certified boot record must contain at least one step")

        action_count = sum(step.repeat for step in self.steps)
        if action_count > self.max_actions:
            raise ValueError("boot steps exceed max_actions")

        phase_rank = {"menu": 0, "intro": 1}
        ranks = [phase_rank[step.phase] for step in self.steps]
        if any(after < before for before, after in zip(ranks, ranks[1:])):
            raise ValueError(
                "boot phases may advance from menu to intro, never reverse"
            )

        ticks = 0
        maximum_step_ticks = self.tick_hz * MAX_BOOT_STEP_SECONDS
        for step in self.steps:
            if step.action.chunk_len > maximum_step_ticks:
                raise ValueError(
                    f"one boot action exceeds {MAX_BOOT_STEP_SECONDS} simulated seconds"
                )
            if any(not -1.0 <= axis <= 1.0 for axis in step.action.stick):
                raise ValueError("boot stick axes must be in [-1, 1]")
            ticks += step.action.chunk_len * step.repeat
        configured_ms = math.ceil(ticks * 1_000 / self.tick_hz)
        if configured_ms > self.max_simulated_ms:
            raise ValueError("boot actions exceed max_simulated_ms")
        return self


class BootDevice(Protocol):
    def caps(self) -> Mapping[str, object]: ...

    def reset(self, tier: ResetTier | str, slot: str | None = None) -> None: ...

    def read(self) -> Observation: ...

    def write(self, action: Action) -> None: ...


class TerminalVerifier(Protocol):
    """Pixel-terminal predicate with a stable implementation/config identity.

    The identity binds evidence to an application-managed verifier registry; it
    is not cryptographic code attestation.  The caller must inject the trusted
    implementation associated with that identity.
    """

    verifier_id: str
    config_sha256: str

    def __call__(self, observation: Observation) -> bool: ...


class BootReplayError(RuntimeError):
    """A boot record could not complete without violating its boundary."""


class BootCertificationError(BootReplayError):
    """A claimed certification did not match its pinned artifacts."""


class BootCapabilityVerificationError(BootReplayError):
    """The live target did not match the certified device manifest."""


class BootVerifierVerificationError(BootReplayError):
    """The supplied terminal verifier did not match certified evidence."""


class BootFrameVerificationError(BootReplayError):
    """A live boot frame diverged from the certified pixel trajectory."""


class UncertifiedBootRecordError(BootReplayError):
    """An uncertified template was correctly refused before device mutation."""


class BootTerminalVerificationError(BootReplayError):
    """The final canonical pixels did not prove the boot terminal."""


class BootReplayCancelled(BootReplayError):
    """Cancellation stopped replay at an action boundary."""


def _canonical_json_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def frame_pixel_sha256(frame_u8: np.ndarray) -> str:
    """Hash canonical low-resolution RGB pixels independent of array strides."""

    if type(frame_u8) is not np.ndarray:
        raise TypeError("boot frame must be the canonical NumPy array")
    if frame_u8.dtype != np.uint8 or frame_u8.shape != (90, 160, 3):
        raise ValueError("boot frame must be RGB uint8 with shape (90, 160, 3)")
    return hashlib.sha256(frame_u8.tobytes(order="C")).hexdigest()


def _owned_observation(observation: Observation) -> Observation:
    def owned(value: np.ndarray | None) -> np.ndarray | None:
        if value is None:
            return None
        snapshot = np.array(value, copy=True, order="C")
        snapshot.setflags(write=False)
        return snapshot

    return Observation(
        frame_u8=owned(observation.frame_u8),
        frame_hi_u8=owned(observation.frame_hi_u8),
        audio_i16=owned(observation.audio_i16),
        t_game_ms=observation.t_game_ms,
    )


def boot_executable_sha256(record: BootRecord) -> str:
    """Hash every declarative field that can affect boot replay."""

    if type(record) is not BootRecord:
        raise TypeError("record must be the canonical BootRecord")
    payload = record.model_dump(mode="json", exclude={"certification"})
    return hashlib.sha256(_canonical_json_bytes(payload)).hexdigest()


def _canonical_capability_value(
    value: object,
    location: str,
    *,
    ancestors: set[int],
    depth: int,
) -> object:
    if depth > MAX_DEVICE_MANIFEST_DEPTH:
        raise ValueError(f"{location} exceeds the device capability nesting limit")
    if value is None or type(value) in {bool, int, str}:
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError(f"{location} must be a finite JSON number")
        return value
    if isinstance(value, Mapping):
        identity = id(value)
        if identity in ancestors:
            raise ValueError(f"{location} contains a cyclic capability value")
        ancestors.add(identity)
        try:
            normalized: dict[str, object] = {}
            for key, member in value.items():
                if type(key) is not str or not key:
                    raise ValueError(f"{location} keys must be non-empty strings")
                normalized[key] = _canonical_capability_value(
                    member,
                    f"{location}.{key}",
                    ancestors=ancestors,
                    depth=depth + 1,
                )
            return normalized
        finally:
            ancestors.remove(identity)
    if type(value) in {list, tuple}:
        identity = id(value)
        if identity in ancestors:
            raise ValueError(f"{location} contains a cyclic capability value")
        ancestors.add(identity)
        try:
            return [
                _canonical_capability_value(
                    member,
                    f"{location}[{index}]",
                    ancestors=ancestors,
                    depth=depth + 1,
                )
                for index, member in enumerate(value)
            ]
        finally:
            ancestors.remove(identity)
    raise ValueError(
        f"{location} contains non-canonical capability value {type(value).__name__}"
    )


def device_manifest_sha256(manifest: Mapping[str, object]) -> str:
    """Return the stable identity of a JSON-shaped device capability manifest."""

    if not isinstance(manifest, Mapping) or not manifest:
        raise ValueError("device capability manifest must be a non-empty mapping")
    normalized = _canonical_capability_value(
        manifest,
        "device capability manifest",
        ancestors=set(),
        depth=0,
    )
    encoded = _canonical_json_bytes(normalized)
    if len(encoded) > MAX_DEVICE_MANIFEST_BYTES:
        raise ValueError("device capability manifest exceeds the size limit")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True, slots=True)
class LoadedBootFrameEvidence:
    """One loader-verified PNG and the identity of its decoded RGB pixels."""

    index: int
    artifact_path: Path
    artifact_sha256: str
    pixel_sha256: str


@dataclass(frozen=True, slots=True)
class LoadedBootTerminalEvidence:
    """A parsed report whose bindings and every referenced PNG were verified."""

    report: BootTerminalEvidenceReport
    report_path: Path
    report_sha256: str
    frames: tuple[LoadedBootFrameEvidence, ...]


@dataclass(frozen=True, slots=True, init=False)
class LoadedBootRecord:
    """A boot document loaded from disk, optionally authorized for replay.

    Construction is intentionally unavailable.  Only :func:`load_boot_record`
    can attach the private replay authority after verifying the executable
    digest and evidence bytes.
    """

    record: BootRecord
    source_path: Path
    executable_sha256: str
    evidence_path: Path | None
    evidence_sha256: str | None
    terminal_evidence: LoadedBootTerminalEvidence | None
    _replay_authority: object | None = field(repr=False, compare=False)

    def __init__(self) -> None:
        raise TypeError("LoadedBootRecord instances are returned by load_boot_record")

    @classmethod
    def _from_loader(
        cls,
        *,
        record: BootRecord,
        source_path: Path,
        executable_sha256: str,
        evidence_path: Path | None,
        evidence_sha256: str | None,
        terminal_evidence: LoadedBootTerminalEvidence | None,
        certified: bool,
        authority: object,
    ) -> "LoadedBootRecord":
        if authority is not _BOOT_LOAD_AUTHORITY:
            raise TypeError("LoadedBootRecord requires loader authority")
        value = object.__new__(cls)
        object.__setattr__(value, "record", record)
        object.__setattr__(value, "source_path", source_path)
        object.__setattr__(value, "executable_sha256", executable_sha256)
        object.__setattr__(value, "evidence_path", evidence_path)
        object.__setattr__(value, "evidence_sha256", evidence_sha256)
        object.__setattr__(value, "terminal_evidence", terminal_evidence)
        object.__setattr__(
            value,
            "_replay_authority",
            _BOOT_LOAD_AUTHORITY if certified else None,
        )
        return value

    @property
    def certification(self) -> BootCertification:
        return self.record.certification

    @property
    def game(self) -> str:
        return self.record.game

    @property
    def steps(self) -> tuple[BootStep, ...]:
        return self.record.steps

    @property
    def is_certified(self) -> bool:
        return self._replay_authority is _BOOT_LOAD_AUTHORITY

    def _certified_for_replay(
        self,
    ) -> tuple[BootRecord, LoadedBootTerminalEvidence]:
        if not self.is_certified or self.terminal_evidence is None:
            raise UncertifiedBootRecordError(
                "boot record is an uncertified template; device was not mutated"
            )
        return self.record, self.terminal_evidence


@dataclass(frozen=True, slots=True)
class BootReplayResult:
    actions_executed: int
    simulated_ms: int
    wall_seconds: float
    terminal_observation: Observation


def terminal_verifier_identity(verifier: object) -> tuple[str, str]:
    """Validate and return an application-managed terminal verifier identity."""

    if not callable(verifier):
        raise BootVerifierVerificationError("terminal_verifier must be callable")
    try:
        verifier_id = getattr(verifier, "verifier_id")
        config_sha256 = getattr(verifier, "config_sha256")
    except Exception as error:
        raise BootVerifierVerificationError(
            "terminal_verifier must expose stable verifier_id and config_sha256"
        ) from error
    if (
        type(verifier_id) is not str
        or len(verifier_id) > 128
        or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:/-]*", verifier_id) is None
    ):
        raise BootVerifierVerificationError(
            "terminal_verifier has an invalid verifier_id"
        )
    if (
        type(config_sha256) is not str
        or re.fullmatch(r"[0-9a-f]{64}", config_sha256) is None
    ):
        raise BootVerifierVerificationError(
            "terminal_verifier has an invalid config_sha256"
        )
    return verifier_id, config_sha256


class BootRecordReplayer:
    """Execute a certified record once, with no branching or retry loop."""

    def __init__(
        self,
        record: LoadedBootRecord,
        terminal_verifier: TerminalVerifier,
        *,
        clock: Callable[[], float] = time.monotonic,
        pacing_speed_x: float | None = None,
    ) -> None:
        if type(record) is not LoadedBootRecord:
            raise TypeError("record must be returned by load_boot_record")
        if not callable(clock):
            raise TypeError("clock must be callable")
        if pacing_speed_x is not None and (
            isinstance(pacing_speed_x, bool)
            or not isinstance(pacing_speed_x, (int, float))
            or not math.isfinite(float(pacing_speed_x))
            or float(pacing_speed_x) <= 0.0
        ):
            raise ValueError("pacing_speed_x must be finite and positive")
        self._loaded_record = record
        self._terminal_verifier = terminal_verifier
        self._verifier_identity = terminal_verifier_identity(terminal_verifier)
        self._clock = clock
        self._pacing_speed_x = (
            None if pacing_speed_x is None else float(pacing_speed_x)
        )

    @property
    def record(self) -> BootRecord:
        return self._loaded_record.record

    @staticmethod
    def _verify_target_capabilities(
        record: BootRecord,
        device: BootDevice,
    ) -> None:
        caps = getattr(device, "caps", None)
        if not callable(caps):
            raise BootCapabilityVerificationError(
                "boot device does not expose a capability manifest"
            )
        try:
            manifest = caps()
        except Exception as error:
            raise BootCapabilityVerificationError(
                f"boot device capability query failed: {error}"
            ) from error
        if not isinstance(manifest, Mapping):
            raise BootCapabilityVerificationError(
                "boot device capability manifest must be a mapping"
            )
        if manifest.get("adapter") != record.game:
            raise BootCapabilityVerificationError(
                "boot device adapter does not match the certified game"
            )
        try:
            actual_sha256 = device_manifest_sha256(manifest)
        except (TypeError, ValueError) as error:
            raise BootCapabilityVerificationError(str(error)) from error
        expected_sha256 = record.certification.device_manifest_sha256
        if expected_sha256 is None or actual_sha256 != expected_sha256:
            raise BootCapabilityVerificationError(
                "boot device capability manifest does not match certification"
            )

    def _verify_terminal_verifier(
        self,
        evidence: LoadedBootTerminalEvidence,
    ) -> None:
        current_identity = terminal_verifier_identity(self._terminal_verifier)
        if current_identity != self._verifier_identity:
            raise BootVerifierVerificationError(
                "terminal_verifier identity changed after replayer construction"
            )
        expected_identity = (
            evidence.report.terminal_verifier_id,
            evidence.report.terminal_verifier_config_sha256,
        )
        if current_identity != expected_identity:
            raise BootVerifierVerificationError(
                "terminal_verifier identity does not match certified evidence"
            )

    @staticmethod
    def _verify_frame(
        observation: Observation,
        expected: LoadedBootFrameEvidence,
    ) -> None:
        actual_sha256 = frame_pixel_sha256(observation.frame_u8)
        if actual_sha256 != expected.pixel_sha256:
            raise BootFrameVerificationError(
                f"live boot frame {expected.index} does not match certified pixels"
            )

    def replay(
        self,
        device: BootDevice,
        *,
        cancellation: CancellationToken | None = None,
    ) -> BootReplayResult:
        record, evidence = self._loaded_record._certified_for_replay()
        self._verify_terminal_verifier(evidence)
        token = cancellation if cancellation is not None else CancellationToken()
        if token.cancelled:
            raise BootReplayCancelled(
                "boot replay was cancelled before its first action"
            )
        self._verify_target_capabilities(record, device)
        if token.cancelled:
            raise BootReplayCancelled("boot replay was cancelled before reset")

        pacing_speed_x = self._pacing_speed_x
        if pacing_speed_x is None:
            return self._replay_io(record, evidence, device, token)
        pacing = getattr(device, "certified_boot_pacing", None)
        if not callable(pacing):
            raise BootCapabilityVerificationError(
                "paced boot device must provide certified_boot_pacing(speed_x)"
            )
        boundary = pacing(pacing_speed_x)
        if not isinstance(boundary, AbstractContextManager):
            raise BootCapabilityVerificationError(
                "certified_boot_pacing must return a context manager"
            )
        with boundary:
            return self._replay_io(record, evidence, device, token)

    def _replay_io(
        self,
        record: BootRecord,
        evidence: LoadedBootTerminalEvidence,
        device: BootDevice,
        token: CancellationToken,
    ) -> BootReplayResult:
        device.reset(ResetTier.A, None)
        initial = device.read()
        if type(initial) is not Observation:
            raise TypeError("boot device must return the canonical Observation")
        initial = _owned_observation(initial)
        self._verify_frame(initial, evidence.frames[0])
        first_game_ms = initial.t_game_ms
        started = self._clock()
        previous_wall = started
        observation = initial
        executed = 0

        for step in record.steps:
            for _ in range(step.repeat):
                if token.cancelled:
                    raise BootReplayCancelled("boot replay was cancelled")
                wall_now = self._clock()
                if wall_now < previous_wall:
                    raise BootReplayError("boot replay monotonic clock moved backwards")
                previous_wall = wall_now
                if wall_now - started > record.max_wall_seconds:
                    raise BootReplayError("boot replay exceeded max_wall_seconds")

                device.write(step.action)
                executed += 1
                if executed > record.max_actions:
                    raise BootReplayError("boot replay exceeded max_actions")
                observation = device.read()
                if type(observation) is not Observation:
                    raise TypeError("boot device must return the canonical Observation")
                observation = _owned_observation(observation)
                self._verify_frame(observation, evidence.frames[executed])
                simulated_ms = observation.t_game_ms - first_game_ms
                if simulated_ms < 0:
                    raise BootReplayError("boot observation time moved backwards")
                if simulated_ms > record.max_simulated_ms:
                    raise BootReplayError("boot replay exceeded max_simulated_ms")

        finished = self._clock()
        if finished < previous_wall:
            raise BootReplayError("boot replay monotonic clock moved backwards")
        wall_seconds = finished - started
        if wall_seconds > record.max_wall_seconds:
            raise BootReplayError("boot replay exceeded max_wall_seconds")
        if token.cancelled:
            raise BootReplayCancelled("boot replay was cancelled before verification")
        self._verify_terminal_verifier(evidence)
        verified = self._terminal_verifier(observation)
        if type(verified) is not bool:
            raise TypeError("terminal_verifier must return a bool")
        if not verified:
            raise BootTerminalVerificationError(
                "boot terminal was not proven by canonical pixels"
            )
        return BootReplayResult(
            actions_executed=executed,
            simulated_ms=observation.t_game_ms - first_game_ms,
            wall_seconds=wall_seconds,
            terminal_observation=observation,
        )


def _read_relative_artifact(
    base: Path,
    relative_path: str,
    *,
    label: str,
    max_bytes: int,
) -> tuple[Path, bytes]:
    base = base.resolve()
    selected = base.joinpath(*PurePosixPath(relative_path).parts)
    try:
        resolved = selected.resolve(strict=True)
    except (OSError, RuntimeError, ValueError) as error:
        raise BootCertificationError(
            f"cannot load {label} {selected}: {error}"
        ) from error
    if not resolved.is_relative_to(base):
        raise BootCertificationError(f"{label} escapes its containing directory")
    if not resolved.is_file():
        raise BootCertificationError(f"{label} is not a file: {resolved}")
    try:
        size = resolved.stat().st_size
        if size <= 0:
            raise BootCertificationError(f"{label} cannot be empty")
        if size > max_bytes:
            raise BootCertificationError(f"{label} exceeds its size limit")
        payload = resolved.read_bytes()
    except OSError as error:
        raise BootCertificationError(
            f"cannot read {label} {resolved}: {error}"
        ) from error
    if not payload:
        raise BootCertificationError(f"{label} cannot be empty")
    if len(payload) > max_bytes:
        raise BootCertificationError(f"{label} exceeds its size limit")
    return resolved, payload


def _strict_json_object(payload: bytes, *, label: str) -> dict[str, object]:
    def unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key {key!r}")
            result[key] = value
        return result

    try:
        parsed = json.loads(payload.decode("utf-8"), object_pairs_hook=unique_object)
    except (UnicodeError, json.JSONDecodeError, ValueError) as error:
        raise BootCertificationError(f"invalid {label}: {error}") from error
    if not isinstance(parsed, dict):
        raise BootCertificationError(f"{label} must contain a JSON object")
    return parsed


def _load_frame_evidence(
    report_path: Path,
    index: int,
    reference: BootFrameArtifactRef,
) -> LoadedBootFrameEvidence:
    artifact_path, payload = _read_relative_artifact(
        report_path.parent,
        reference.path,
        label=f"boot evidence frame {index}",
        max_bytes=MAX_BOOT_FRAME_PNG_BYTES,
    )
    artifact_sha256 = hashlib.sha256(payload).hexdigest()
    if artifact_sha256 != reference.sha256:
        raise BootCertificationError(
            f"boot evidence frame {index} does not match its SHA-256"
        )
    try:
        with Image.open(BytesIO(payload)) as image:
            if image.format != "PNG":
                raise BootCertificationError(
                    f"boot evidence frame {index} is not a PNG"
                )
            if getattr(image, "n_frames", 1) != 1:
                raise BootCertificationError(
                    f"boot evidence frame {index} must contain exactly one image"
                )
            if image.mode != "RGB" or image.size != (160, 90):
                raise BootCertificationError(
                    f"boot evidence frame {index} must be RGB 160x90"
                )
            image.load()
            pixels = np.array(image, dtype=np.uint8, copy=True, order="C")
    except (
        Image.DecompressionBombError,
        OSError,
        UnidentifiedImageError,
        ValueError,
    ) as error:
        raise BootCertificationError(
            f"cannot decode boot evidence frame {index} as PNG: {error}"
        ) from error
    return LoadedBootFrameEvidence(
        index=index,
        artifact_path=artifact_path,
        artifact_sha256=artifact_sha256,
        pixel_sha256=frame_pixel_sha256(pixels),
    )


def _load_terminal_evidence(
    source: Path,
    record: BootRecord,
    executable_sha256: str,
    evidence: BootEvidenceRef,
) -> LoadedBootTerminalEvidence:
    report_path, report_payload = _read_relative_artifact(
        source.parent,
        evidence.path,
        label="boot terminal-pixel evidence report",
        max_bytes=MAX_BOOT_EVIDENCE_BYTES,
    )
    report_sha256 = hashlib.sha256(report_payload).hexdigest()
    if report_sha256 != evidence.sha256:
        raise BootCertificationError(
            "boot terminal-pixel evidence report does not match its SHA-256"
        )
    try:
        report = BootTerminalEvidenceReport.model_validate(
            _strict_json_object(
                report_payload,
                label="boot terminal-pixel evidence report",
            )
        )
    except (TypeError, ValueError) as error:
        raise BootCertificationError(
            f"invalid boot terminal-pixel evidence report: {error}"
        ) from error

    certification = record.certification
    if report.game != record.game:
        raise BootCertificationError("boot evidence game does not match boot record")
    if report.boot_executable_sha256 != executable_sha256:
        raise BootCertificationError(
            "boot evidence executable identity does not match boot record"
        )
    if report.device_manifest_sha256 != certification.device_manifest_sha256:
        raise BootCertificationError(
            "boot evidence device identity does not match certification"
        )
    expected_frame_count = 1 + sum(step.repeat for step in record.steps)
    if len(report.frames) != expected_frame_count:
        raise BootCertificationError(
            "boot evidence frame count must equal one baseline plus every action"
        )

    frames = tuple(
        _load_frame_evidence(report_path, index, reference)
        for index, reference in enumerate(report.frames)
    )
    receipt = report.terminal_verification
    if receipt is not None and receipt.frame_pixel_sha256 != frames[-1].pixel_sha256:
        raise BootCertificationError(
            "terminal verification receipt does not match the final boot frame"
        )
    artifact_paths = tuple(frame.artifact_path for frame in frames)
    if len(set(artifact_paths)) != len(artifact_paths):
        raise BootCertificationError("boot evidence frame paths must be unique")
    return LoadedBootTerminalEvidence(
        report=report,
        report_path=report_path,
        report_sha256=report_sha256,
        frames=frames,
    )


def load_boot_record(path: str | Path) -> LoadedBootRecord:
    """Load a strict boot document and issue replay authority only after proof."""

    source = Path(path).expanduser().resolve()
    try:
        payload = load_control_yaml(source, label="boot record")
    except ControlYamlError as error:
        raise BootReplayError(f"cannot load boot record {source}: {error}") from error
    if not isinstance(payload, dict):
        raise BootReplayError(f"boot record {source} must contain a mapping")
    try:
        record = BootRecord.model_validate(payload)
    except (TypeError, ValueError) as error:
        raise BootReplayError(f"invalid boot record {source}: {error}") from error

    executable_sha256 = boot_executable_sha256(record)
    certification = record.certification
    if certification.status == "uncertified":
        return LoadedBootRecord._from_loader(
            record=record,
            source_path=source,
            executable_sha256=executable_sha256,
            evidence_path=None,
            evidence_sha256=None,
            terminal_evidence=None,
            certified=False,
            authority=_BOOT_LOAD_AUTHORITY,
        )

    if certification.executable_sha256 != executable_sha256:
        raise BootCertificationError(
            "boot executable payload does not match certification"
        )
    evidence = certification.evidence
    if evidence is None:  # Defensive against construction bypassing validation.
        raise BootCertificationError("certified boot record has no evidence reference")
    terminal_evidence = _load_terminal_evidence(
        source,
        record,
        executable_sha256,
        evidence,
    )
    return LoadedBootRecord._from_loader(
        record=record,
        source_path=source,
        executable_sha256=executable_sha256,
        evidence_path=terminal_evidence.report_path,
        evidence_sha256=terminal_evidence.report_sha256,
        terminal_evidence=terminal_evidence,
        certified=True,
        authority=_BOOT_LOAD_AUTHORITY,
    )


__all__ = [
    "BOOT_EVIDENCE_SCHEMA_VERSION",
    "BOOT_RECORD_SCHEMA_VERSION",
    "BootCapabilityVerificationError",
    "BootCertification",
    "BootCertificationError",
    "BootEvidenceRef",
    "BootFrameArtifactRef",
    "BootFrameVerificationError",
    "BootPhase",
    "BootRecord",
    "BootRecordReplayer",
    "BootReplayCancelled",
    "BootReplayError",
    "BootReplayResult",
    "BootStep",
    "BootTerminalEvidenceReport",
    "BootTerminalVerificationReceipt",
    "BootTerminalVerifierSample",
    "BootTerminalVerificationError",
    "BootVerifierVerificationError",
    "LoadedBootFrameEvidence",
    "LoadedBootRecord",
    "LoadedBootTerminalEvidence",
    "MAX_BOOT_ACTIONS",
    "MAX_BOOT_EVIDENCE_BYTES",
    "MAX_BOOT_FRAME_PNG_BYTES",
    "MAX_BOOT_SIMULATED_MS",
    "MAX_BOOT_WALL_SECONDS",
    "TerminalVerifier",
    "UncertifiedBootRecordError",
    "boot_executable_sha256",
    "device_manifest_sha256",
    "frame_pixel_sha256",
    "load_boot_record",
    "terminal_verifier_identity",
]
