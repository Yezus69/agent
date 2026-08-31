"""Mint and restore runtime-earned, scene-gate-verified SM64 anchors."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
from contextlib import AbstractContextManager
from typing import Annotated, Literal, Protocol

from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from autodidact.contracts import Action, EpisodeMeta, Observation
from autodidact.device.sm64 import SM64_NATIVE_HZ

from .config import CultureModelSpec
from .pilot import StructuredCultureClient
from .scene_gate import (
    DEFAULT_SCENE_GATE_REQUIRED,
    DEFAULT_SCENE_GATE_SAMPLES,
    InCourseScene,
    SceneGateResult,
    owned_scene_frame,
    verify_in_course_scene,
)


ANCHOR_MANIFEST_NAME = "anchor.json"
ANCHOR_STATE_NAME = "state.bin"
ANCHOR_FRAME_NAME = "scene.png"
ANCHOR_SOURCE = "self_generated_runtime"
ANCHOR_SCHEMA_VERSION = 2
MAX_ANCHOR_MANIFEST_BYTES = 256 * 1024
MAX_ANCHOR_SCENE_PNG_BYTES = 8 * 1024 * 1024
MAX_ANCHOR_STATE_BYTES = 256 * 1024 * 1024
_HASH_CHUNK_BYTES = 1024 * 1024
_ANCHOR_ID_PREFIX = "anchor_"
_RUNTIME_EPISODE_SOURCES = frozenset({"actor", "director_seed", "hint_biased"})

OpaqueId = Annotated[
    str,
    StringConstraints(
        strict=True,
        min_length=1,
        pattern=r"^\S(?:.*\S)?$",
    ),
]
Sha256Hex = Annotated[
    str,
    StringConstraints(strict=True, pattern=r"^[0-9a-f]{64}$"),
]
AnchorId = Annotated[
    str,
    StringConstraints(strict=True, pattern=r"^anchor_[0-9a-f]{64}$"),
]


class SceneAnchorError(RuntimeError):
    """A candidate could not be published as a truthful earned anchor."""


class SceneAnchorCandidateRejected(SceneAnchorError):
    """A live candidate failed a scene gate before durable publication."""


def _canonical_json(value: object) -> bytes:
    try:
        text = json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    except (TypeError, ValueError) as error:
        raise SceneAnchorError(
            f"anchor metadata is not canonical JSON: {error}"
        ) from error
    return (text + "\n").encode("utf-8")


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _anchor_id(payload: Mapping[str, object]) -> str:
    return f"{_ANCHOR_ID_PREFIX}{_sha256_bytes(_canonical_json(payload))}"


class AnchorCultureClient(StructuredCultureClient, Protocol):
    @property
    def spec(self) -> CultureModelSpec: ...


class DurableAnchorDevice(Protocol):
    """Specialized opaque persistence offered by the SM64 adapter.

    ``save_anchor`` must return only after closing one complete file at the
    requested destination. The publication layer then flushes that file before
    it acknowledges the capture intent.
    """

    def read(self) -> Observation: ...

    def write(self, action: Action) -> None: ...

    def exclusive_anchor_capture(self) -> AbstractContextManager[None]: ...

    def save_anchor(self, destination: str | Path) -> str: ...

    def restore_anchor(self, source: str | Path) -> str: ...


class PowerOnAnchorOrigin(BaseModel):
    """The current episode descends directly from its normal power-on boot."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    kind: Literal["power_on"] = "power_on"


class EarnedAnchorOrigin(BaseModel):
    """The current episode was reset from one previously earned anchor."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    kind: Literal["earned_anchor"] = "earned_anchor"
    anchor_id: AnchorId
    manifest_sha256: Sha256Hex
    state_sha256: Sha256Hex


AnchorOrigin = Annotated[
    PowerOnAnchorOrigin | EarnedAnchorOrigin,
    Field(discriminator="kind"),
]


class AnchorRuntimeLineage(BaseModel):
    """Runtime evidence that the system reached the state being captured."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    run_id: OpaqueId
    lineage_id: OpaqueId
    place_node: OpaqueId
    episode_meta: EpisodeMeta
    origin: AnchorOrigin
    observed_t_game_ms: int = Field(ge=0, strict=True)

    @model_validator(mode="after")
    def earned_runtime_only(self) -> "AnchorRuntimeLineage":
        if self.episode_meta.adapter != "sm64":
            raise ValueError("SM64 anchor lineage requires episode adapter='sm64'")
        if self.episode_meta.source not in _RUNTIME_EPISODE_SOURCES:
            raise ValueError(
                "anchor episodes must come from actor, director_seed, or "
                "hint_biased runtime play"
            )
        save_origin = self.episode_meta.save_slot_origin
        if isinstance(self.origin, PowerOnAnchorOrigin):
            if save_origin is not None:
                raise ValueError(
                    "power-on anchor lineage cannot claim a save-slot origin"
                )
        elif save_origin != self.origin.anchor_id:
            raise ValueError(
                "earned-anchor lineage must match EpisodeMeta.save_slot_origin"
            )
        return self


class AnchorModelPin(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    model_id: str
    revision: str
    model_file: str
    projector_file: str

    @model_validator(mode="after")
    def nonblank_values(self) -> "AnchorModelPin":
        if any(not value.strip() for value in self.model_dump().values()):
            raise ValueError("anchor model pin values must be non-blank")
        return self


class AnchorGateEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    accepted: bool = Field(strict=True)
    samples: int = Field(gt=0, strict=True)
    required: int = Field(gt=0, strict=True)
    votes: tuple[InCourseScene, ...]
    invalid_samples: int = Field(ge=0, strict=True)

    @model_validator(mode="after")
    def recorded_quorum(self) -> "AnchorGateEvidence":
        if (
            self.samples != DEFAULT_SCENE_GATE_SAMPLES
            or self.required != DEFAULT_SCENE_GATE_REQUIRED
        ):
            raise ValueError("anchor gate evidence must be a 2-of-3 quorum")
        if len(self.votes) + self.invalid_samples != self.samples:
            raise ValueError("anchor gate must account for every sample")
        positives = sum(vote.in_course for vote in self.votes)
        if self.accepted != (positives >= self.required):
            raise ValueError("anchor gate accepted flag does not match its votes")
        return self


class SceneAnchorManifest(BaseModel):
    """Content-addressed metadata around one earned opaque Tier-A state."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    schema_version: Literal[2]
    anchor_id: AnchorId
    source: Literal["self_generated_runtime"]
    game: Literal["sm64"]
    context: Literal["in_course"]
    lineage: AnchorRuntimeLineage
    state: str
    state_sha256: Sha256Hex
    scene_image: str
    scene_image_sha256: Sha256Hex
    t_game_ms: int = Field(ge=0, strict=True)
    model: AnchorModelPin
    gates: tuple[AnchorGateEvidence, ...]

    @model_validator(mode="after")
    def closed_anchor(self) -> "SceneAnchorManifest":
        if self.t_game_ms < self.lineage.observed_t_game_ms:
            raise ValueError("anchor state predates its runtime observation")
        if len(self.gates) != 3 or any(not gate.accepted for gate in self.gates):
            raise ValueError(
                "anchor needs accepted pre-save, stable, and restored gates"
            )
        if (
            isinstance(self.lineage.origin, EarnedAnchorOrigin)
            and self.lineage.origin.anchor_id == self.anchor_id
        ):
            raise ValueError("an anchor cannot name itself as its parent")
        identity_payload = self.model_dump(mode="json", exclude={"anchor_id"})
        if self.anchor_id != _anchor_id(identity_payload):
            raise ValueError("anchor_id does not match the manifest contents")
        return self


@dataclass(frozen=True, slots=True)
class LoadedSceneAnchor:
    manifest_path: Path
    manifest_sha256: str
    manifest: SceneAnchorManifest
    state_path: Path
    scene_image_path: Path


def _bounded_size(path: Path, *, name: str, max_bytes: int) -> int:
    try:
        size = path.stat().st_size
    except OSError as error:
        raise SceneAnchorError(
            f"cannot inspect anchor {name} {path}: {error}"
        ) from error
    if size <= 0:
        raise SceneAnchorError(f"anchor {name} is empty")
    if size > max_bytes:
        raise SceneAnchorError(f"anchor {name} exceeds its size limit")
    return size


def _read_bounded(path: Path, *, name: str, max_bytes: int) -> bytes:
    _bounded_size(path, name=name, max_bytes=max_bytes)
    try:
        with path.open("rb") as source:
            payload = source.read(max_bytes + 1)
    except OSError as error:
        raise SceneAnchorError(f"cannot read anchor {name} {path}: {error}") from error
    if not payload:
        raise SceneAnchorError(f"anchor {name} is empty")
    if len(payload) > max_bytes:
        raise SceneAnchorError(f"anchor {name} exceeds its size limit")
    return payload


def _digest(path: Path, *, name: str, max_bytes: int) -> str:
    _bounded_size(path, name=name, max_bytes=max_bytes)
    digest = hashlib.sha256()
    observed = 0
    try:
        with path.open("rb") as source:
            while chunk := source.read(_HASH_CHUNK_BYTES):
                observed += len(chunk)
                if observed > max_bytes:
                    raise SceneAnchorError(f"anchor {name} exceeds its size limit")
                digest.update(chunk)
    except OSError as error:
        raise SceneAnchorError(f"cannot hash anchor {name} {path}: {error}") from error
    if observed == 0:
        raise SceneAnchorError(f"anchor {name} is empty")
    return digest.hexdigest()


def _flush_file(path: Path, *, name: str) -> None:
    """Force a closed artifact through the host's file durability boundary."""

    try:
        # Windows' CRT rejects fsync on a read-only descriptor. Opening the
        # already-closed artifact for update does not alter it and gives both
        # Windows and POSIX a descriptor that can cross the durability boundary.
        with path.open("r+b") as artifact:
            os.fsync(artifact.fileno())
    except OSError as error:
        raise SceneAnchorError(f"cannot flush anchor {name} {path}: {error}") from error


def _flush_directory(path: Path) -> None:
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    descriptor = os.open(path, flags)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _publish_directory(staging: Path, destination: Path) -> None:
    """Atomically publish a flushed directory with platform write-through."""

    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        move_file = ctypes.WinDLL("kernel32", use_last_error=True).MoveFileExW
        move_file.argtypes = (wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD)
        move_file.restype = wintypes.BOOL
        movefile_write_through = 0x00000008
        if not move_file(str(staging), str(destination), movefile_write_through):
            error = ctypes.WinError(ctypes.get_last_error())
            raise SceneAnchorError(
                f"cannot durably publish anchor directory {destination}: {error}"
            ) from error
        return

    try:
        _flush_directory(staging)
        staging.rename(destination)
        _flush_directory(destination.parent)
    except OSError as error:
        raise SceneAnchorError(
            f"cannot durably publish anchor directory {destination}: {error}"
        ) from error


def _validate_scene_png(path: Path) -> None:
    _bounded_size(
        path,
        name="scene image",
        max_bytes=MAX_ANCHOR_SCENE_PNG_BYTES,
    )
    try:
        with Image.open(path) as image:
            if image.format != "PNG" or getattr(image, "n_frames", 1) != 1:
                raise SceneAnchorError("anchor scene image must be a single-frame PNG")
            if image.mode != "RGB" or image.size not in {(160, 90), (640, 360)}:
                raise SceneAnchorError(
                    "anchor scene image must be canonical RGB pixels"
                )
            image.load()
    except (
        Image.DecompressionBombError,
        OSError,
        UnidentifiedImageError,
        ValueError,
    ) as error:
        raise SceneAnchorError(
            f"cannot decode anchor scene image {path}: {error}"
        ) from error


def _resolve_member(root: Path, relative: str, *, name: str) -> Path:
    if not isinstance(relative, str) or not relative.strip():
        raise SceneAnchorError(f"anchor {name} path is blank")
    candidate = (root / relative).resolve()
    if not candidate.is_relative_to(root) or not candidate.is_file():
        raise SceneAnchorError(f"anchor {name} escapes or is missing")
    return candidate


def load_scene_anchor(manifest_path: str | Path) -> LoadedSceneAnchor:
    """Load and content-check a published earned anchor."""

    path = Path(manifest_path).expanduser().resolve()
    try:
        manifest_bytes = _read_bounded(
            path,
            name="manifest",
            max_bytes=MAX_ANCHOR_MANIFEST_BYTES,
        )
        manifest = SceneAnchorManifest.model_validate_json(manifest_bytes)
    except Exception as error:
        raise SceneAnchorError(
            f"cannot load scene anchor manifest {path}: {error}"
        ) from error
    root = path.parent
    state = _resolve_member(root, manifest.state, name="state")
    scene = _resolve_member(root, manifest.scene_image, name="scene image")
    if (
        _digest(state, name="state", max_bytes=MAX_ANCHOR_STATE_BYTES)
        != manifest.state_sha256
    ):
        raise SceneAnchorError("anchor state digest does not match")
    if (
        _digest(
            scene,
            name="scene image",
            max_bytes=MAX_ANCHOR_SCENE_PNG_BYTES,
        )
        != manifest.scene_image_sha256
    ):
        raise SceneAnchorError("anchor scene image digest does not match")
    _validate_scene_png(scene)
    return LoadedSceneAnchor(
        path,
        _sha256_bytes(manifest_bytes),
        manifest,
        state,
        scene,
    )


def restore_scene_anchor(
    device: DurableAnchorDevice,
    manifest_path: str | Path,
) -> tuple[str, LoadedSceneAnchor]:
    """Restore a checked earned state through the device boundary."""

    loaded = load_scene_anchor(manifest_path)
    slot = device.restore_anchor(loaded.state_path)
    return slot, loaded


def _require_gate(
    client: StructuredCultureClient,
    observation: Observation,
    label: str,
) -> SceneGateResult:
    gate = verify_in_course_scene(client, observation)
    if not gate.accepted:
        raise SceneAnchorCandidateRejected(
            f"{label} did not pass the in-course scene gate"
        )
    return gate


def _model_record(spec: CultureModelSpec) -> AnchorModelPin:
    return AnchorModelPin(
        model_id=spec.model_id,
        revision=spec.revision,
        model_file=spec.model_file,
        projector_file=spec.projector_file,
    )


def _gate_record(gate: SceneGateResult) -> AnchorGateEvidence:
    return AnchorGateEvidence(
        accepted=gate.accepted,
        samples=gate.samples,
        required=gate.required,
        votes=gate.votes,
        invalid_samples=gate.invalid_samples,
    )


def mint_scene_anchor(
    client: AnchorCultureClient,
    device: DurableAnchorDevice,
    output_dir: str | Path,
    *,
    lineage: AnchorRuntimeLineage,
) -> Path:
    """Verify and persist the device's current runtime-earned state.

    The function has no source-state parameter and performs no pre-capture
    restore. It saves the exact trigger state, advances only for the temporal
    scene check, and then restores that saved state before publication. Runtime
    orchestration must supply lineage captured at the scene-gate observation
    that triggered this call.
    """

    if not isinstance(lineage, AnchorRuntimeLineage):
        raise TypeError("lineage must be an AnchorRuntimeLineage")

    destination = Path(output_dir).expanduser().resolve()
    if destination.exists():
        raise SceneAnchorError(f"output directory already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = destination.parent / f".{destination.name}.staging"
    staging.mkdir()
    try:
        first = device.read()
        if first.t_game_ms != lineage.observed_t_game_ms:
            raise SceneAnchorError(
                "runtime lineage observed time does not match the current device "
                "observation"
            )
        if first.frame_hi_u8 is None:
            raise SceneAnchorError(
                "runtime anchor candidate must carry a high-resolution frame"
            )
        gate_before = _require_gate(client, first, "candidate")

        state_path = staging / ANCHOR_STATE_NAME
        device.save_anchor(state_path)
        _bounded_size(
            state_path,
            name="state",
            max_bytes=MAX_ANCHOR_STATE_BYTES,
        )
        _flush_file(state_path, name="state")
        # Temporal evidence is rollback-only. Once the state is durable, every
        # exit from the probe restores it. In particular, a truthful negative
        # quorum must not leave the live episode one second past the candidate.
        # A restore failure supersedes a candidate rejection and remains fatal.
        try:
            device.write(
                Action(
                    stick=(0.0, 0.0),
                    buttons=0,
                    chunk_len=SM64_NATIVE_HZ,
                )
            )
            stable = device.read()
            gate_stable = _require_gate(client, stable, "temporal candidate")
        finally:
            device.restore_anchor(state_path)
        restored = device.read()
        gate_restored = _require_gate(client, restored, "restored candidate")

        frame = owned_scene_frame(restored)
        frame_path = staging / ANCHOR_FRAME_NAME
        with Image.fromarray(frame) as rendered:
            rendered.save(frame_path, format="PNG", optimize=False)
        _bounded_size(
            frame_path,
            name="scene image",
            max_bytes=MAX_ANCHOR_SCENE_PNG_BYTES,
        )
        _flush_file(frame_path, name="scene image")
        model = _model_record(client.spec)
        gates = (
            _gate_record(gate_before),
            _gate_record(gate_stable),
            _gate_record(gate_restored),
        )
        state_sha256 = _digest(
            state_path,
            name="state",
            max_bytes=MAX_ANCHOR_STATE_BYTES,
        )
        scene_image_sha256 = _digest(
            frame_path,
            name="scene image",
            max_bytes=MAX_ANCHOR_SCENE_PNG_BYTES,
        )
        identity_payload: dict[str, object] = {
            "schema_version": ANCHOR_SCHEMA_VERSION,
            "source": ANCHOR_SOURCE,
            "game": "sm64",
            "context": "in_course",
            "lineage": lineage.model_dump(mode="json"),
            "state": ANCHOR_STATE_NAME,
            "state_sha256": state_sha256,
            "scene_image": ANCHOR_FRAME_NAME,
            "scene_image_sha256": scene_image_sha256,
            "t_game_ms": restored.t_game_ms,
            "model": model.model_dump(mode="json"),
            "gates": [gate.model_dump(mode="json") for gate in gates],
        }
        manifest = SceneAnchorManifest(
            schema_version=ANCHOR_SCHEMA_VERSION,
            anchor_id=_anchor_id(identity_payload),
            source=ANCHOR_SOURCE,
            game="sm64",
            context="in_course",
            lineage=lineage,
            state=ANCHOR_STATE_NAME,
            state_sha256=state_sha256,
            scene_image=ANCHOR_FRAME_NAME,
            scene_image_sha256=scene_image_sha256,
            t_game_ms=restored.t_game_ms,
            model=model,
            gates=gates,
        )
        manifest_path = staging / ANCHOR_MANIFEST_NAME
        manifest_path.write_bytes(_canonical_json(manifest.model_dump(mode="json")))
        _flush_file(manifest_path, name="manifest")
        _publish_directory(staging, destination)
        return destination / ANCHOR_MANIFEST_NAME
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


if __name__ == "__main__":
    raise SystemExit(
        "manual scene-anchor minting is disabled; anchors are minted from the "
        "current device state by the runtime after an agent-reached scene gate"
    )


__all__ = [
    "ANCHOR_MANIFEST_NAME",
    "ANCHOR_SCHEMA_VERSION",
    "ANCHOR_SOURCE",
    "MAX_ANCHOR_MANIFEST_BYTES",
    "MAX_ANCHOR_SCENE_PNG_BYTES",
    "MAX_ANCHOR_STATE_BYTES",
    "AnchorCultureClient",
    "AnchorGateEvidence",
    "AnchorModelPin",
    "AnchorOrigin",
    "AnchorRuntimeLineage",
    "DurableAnchorDevice",
    "EarnedAnchorOrigin",
    "LoadedSceneAnchor",
    "PowerOnAnchorOrigin",
    "SceneAnchorCandidateRejected",
    "SceneAnchorError",
    "SceneAnchorManifest",
    "load_scene_anchor",
    "mint_scene_anchor",
    "restore_scene_anchor",
]
