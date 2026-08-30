"""Mint and restore durable, scene-gate-verified SM64 course anchors."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
from typing import Protocol
from uuid import uuid4

from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, model_validator

from autodidact.contracts import Action, Observation
from autodidact.device import DeviceError
from autodidact.device.sm64 import SM64_NATIVE_HZ, Sm64Fleet

from .config import CultureConfigurationError, CultureModelSpec
from .pilot import StructuredCultureClient
from .scene_gate import (
    DEFAULT_SCENE_GATE_REQUIRED,
    DEFAULT_SCENE_GATE_SAMPLES,
    InCourseScene,
    SceneGateResult,
    owned_scene_frame,
    verify_in_course_scene,
)
from .transport import CultureClient, CultureTransportError


ANCHOR_MANIFEST_NAME = "anchor.json"
ANCHOR_STATE_NAME = "state.bin"
ANCHOR_FRAME_NAME = "scene.png"
ANCHOR_SOURCE = "self_generated_runtime"
ANCHOR_SCHEMA_VERSION = 1
DEFAULT_ARTIFACT_ENV = "AUTODIDACT_CULTURE_ARTIFACT_DIR"
_SHA256_LENGTH = 64


class SceneAnchorError(RuntimeError):
    """A candidate could not be published as a truthful course anchor."""


class AnchorCultureClient(StructuredCultureClient, Protocol):
    @property
    def spec(self) -> CultureModelSpec: ...


class DurableAnchorDevice(Protocol):
    """Specialized opaque persistence offered by the SM64 adapter."""

    def read(self) -> Observation: ...

    def write(self, action: Action) -> None: ...

    def save_anchor(self, destination: str | Path) -> str: ...

    def restore_anchor(self, source: str | Path) -> str: ...


class AnchorKnownReadings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    star_count: int = Field(ge=0, le=120, strict=True)
    coin_count: int = Field(ge=0, le=999, strict=True)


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
    """Portable metadata around one opaque native Tier-A state."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    schema_version: int = Field(strict=True)
    source: str
    game: str
    context: str
    state: str
    state_sha256: str
    scene_image: str
    scene_image_sha256: str
    t_game_ms: int = Field(ge=0, strict=True)
    known_readings: AnchorKnownReadings | None
    model: AnchorModelPin
    gates: tuple[AnchorGateEvidence, ...]

    @model_validator(mode="after")
    def closed_anchor(self) -> "SceneAnchorManifest":
        if self.schema_version != ANCHOR_SCHEMA_VERSION:
            raise ValueError("unsupported anchor schema_version")
        if self.source != ANCHOR_SOURCE or self.game != "sm64":
            raise ValueError("anchor must be self-generated SM64 state")
        if self.context not in {"in_course", "fresh_course_entry"}:
            raise ValueError("anchor context is not recognized")
        if self.context == "fresh_course_entry" and self.known_readings != AnchorKnownReadings(
            star_count=0,
            coin_count=0,
        ):
            raise ValueError("fresh_course_entry must bind known zero HUD readings")
        for name, value in (
            ("state_sha256", self.state_sha256),
            ("scene_image_sha256", self.scene_image_sha256),
        ):
            if len(value) != _SHA256_LENGTH or any(c not in "0123456789abcdef" for c in value):
                raise ValueError(f"{name} must be a lowercase SHA-256")
        if len(self.gates) != 3 or any(not gate.accepted for gate in self.gates):
            raise ValueError("anchor needs accepted pre-save, stable, and restored gates")
        return self


@dataclass(frozen=True, slots=True)
class LoadedSceneAnchor:
    manifest_path: Path
    manifest: SceneAnchorManifest
    state_path: Path
    scene_image_path: Path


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
        raise SceneAnchorError(f"anchor metadata is not canonical JSON: {error}") from error
    return (text + "\n").encode("utf-8")


def _digest(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as error:
        raise SceneAnchorError(f"cannot hash anchor artifact {path}: {error}") from error


def _resolve_member(root: Path, relative: str, *, name: str) -> Path:
    if not isinstance(relative, str) or not relative.strip():
        raise SceneAnchorError(f"anchor {name} path is blank")
    candidate = (root / relative).resolve()
    if not candidate.is_relative_to(root) or not candidate.is_file():
        raise SceneAnchorError(f"anchor {name} escapes or is missing")
    return candidate


def load_scene_anchor(manifest_path: str | Path) -> LoadedSceneAnchor:
    """Load and digest-check a published scene anchor."""

    path = Path(manifest_path).expanduser().resolve()
    try:
        manifest = SceneAnchorManifest.model_validate_json(path.read_text(encoding="utf-8"))
    except Exception as error:
        raise SceneAnchorError(f"cannot load scene anchor manifest {path}: {error}") from error
    root = path.parent
    state = _resolve_member(root, manifest.state, name="state")
    scene = _resolve_member(root, manifest.scene_image, name="scene image")
    if _digest(state) != manifest.state_sha256:
        raise SceneAnchorError("anchor state digest does not match")
    if _digest(scene) != manifest.scene_image_sha256:
        raise SceneAnchorError("anchor scene image digest does not match")
    return LoadedSceneAnchor(path, manifest, state, scene)


def restore_scene_anchor(
    device: DurableAnchorDevice,
    manifest_path: str | Path,
) -> tuple[str, LoadedSceneAnchor]:
    """Restore a checked opaque state through the device boundary."""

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
        raise SceneAnchorError(f"{label} did not pass the in-course scene gate")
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
    source_state: str | Path | None = None,
    fresh_course_entry: bool = False,
) -> Path:
    """Verify the current state, persist it, restore it, and verify again.

    This function deliberately contains no navigation. A caller may present a
    state reached opportunistically, manually, by babble, or by seed play; that
    one-time acquisition is outside this required verification path.
    """

    destination = Path(output_dir).expanduser().resolve()
    if destination.exists():
        raise SceneAnchorError(f"output directory already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = destination.parent / f".{destination.name}.staging-{uuid4().hex}"
    staging.mkdir()
    try:
        if source_state is not None:
            device.restore_anchor(Path(source_state).expanduser().resolve())
        first = device.read()
        if first.frame_hi_u8 is None:
            device.write(Action(stick=(0.0, 0.0), buttons=0, chunk_len=SM64_NATIVE_HZ))
            first = device.read()
        gate_before = _require_gate(client, first, "candidate")

        device.write(Action(stick=(0.0, 0.0), buttons=0, chunk_len=SM64_NATIVE_HZ))
        stable = device.read()
        gate_stable = _require_gate(client, stable, "temporal candidate")

        state_path = staging / ANCHOR_STATE_NAME
        device.save_anchor(state_path)
        device.restore_anchor(state_path)
        restored = device.read()
        gate_restored = _require_gate(client, restored, "restored candidate")

        frame = owned_scene_frame(restored)
        frame_path = staging / ANCHOR_FRAME_NAME
        with Image.fromarray(frame) as rendered:
            rendered.save(frame_path, format="PNG", optimize=False)
        known = (
            AnchorKnownReadings(star_count=0, coin_count=0)
            if fresh_course_entry
            else None
        )
        manifest = SceneAnchorManifest(
            schema_version=ANCHOR_SCHEMA_VERSION,
            source=ANCHOR_SOURCE,
            game="sm64",
            context="fresh_course_entry" if fresh_course_entry else "in_course",
            state=ANCHOR_STATE_NAME,
            state_sha256=_digest(state_path),
            scene_image=ANCHOR_FRAME_NAME,
            scene_image_sha256=_digest(frame_path),
            t_game_ms=restored.t_game_ms,
            known_readings=known,
            model=_model_record(client.spec),
            gates=(
                _gate_record(gate_before),
                _gate_record(gate_stable),
                _gate_record(gate_restored),
            ),
        )
        manifest_path = staging / ANCHOR_MANIFEST_NAME
        manifest_path.write_bytes(_canonical_json(manifest.model_dump(mode="json")))
        staging.rename(destination)
        return destination / ANCHOR_MANIFEST_NAME
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def _default_output() -> Path:
    configured = os.environ.get(DEFAULT_ARTIFACT_ENV)
    if not configured:
        raise SceneAnchorError(
            f"--output-dir is required unless {DEFAULT_ARTIFACT_ENV} is set"
        )
    return Path(configured).expanduser() / f"scene-anchor-{uuid4().hex}"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m autodidact.culture.scene_anchor",
        description=(
            "Pixel-verify an existing in-course SM64 state and persist it as an "
            "opaque reusable anchor. This command performs no navigation."
        ),
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--source-state",
        type=Path,
        required=True,
        help="opaque native in-course state already reached by an in-scope process",
    )
    parser.add_argument(
        "--fresh-course-entry",
        action="store_true",
        help="bind the caller's assertion that this state is from a fresh 0/0 entry",
    )
    parser.add_argument("--speed-x", type=float, default=1.0)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if not math.isfinite(args.speed_x) or args.speed_x <= 0:
        parser.error("--speed-x must be finite and positive")
    try:
        output = args.output_dir if args.output_dir is not None else _default_output()
        runtime = Path(tempfile.mkdtemp(prefix="autodidact-anchor-"))
        try:
            with Sm64Fleet(runtime, instances=1, speed_x=args.speed_x, keyframe_interval_ms=1) as fleet:
                manifest = mint_scene_anchor(
                    CultureClient(),
                    fleet.devices[0],
                    output,
                    source_state=args.source_state,
                    fresh_course_entry=args.fresh_course_entry,
                )
        finally:
            shutil.rmtree(runtime, ignore_errors=True)
    except (
        DeviceError,
        CultureConfigurationError,
        OSError,
        SceneAnchorError,
        CultureTransportError,
        ValueError,
    ) as error:
        parser.exit(1, f"scene-anchor minting failed: {error}\n")
    print(manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "ANCHOR_MANIFEST_NAME",
    "ANCHOR_SOURCE",
    "AnchorCultureClient",
    "AnchorGateEvidence",
    "AnchorKnownReadings",
    "AnchorModelPin",
    "DurableAnchorDevice",
    "LoadedSceneAnchor",
    "SceneAnchorError",
    "SceneAnchorManifest",
    "load_scene_anchor",
    "mint_scene_anchor",
    "restore_scene_anchor",
]
