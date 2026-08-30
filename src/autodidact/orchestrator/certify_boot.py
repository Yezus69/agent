"""Produce a certified declarative boot record from fresh native pixel runs.

The YAML is the publication commit point.  Evidence is first written beneath a
new sibling directory, re-opened through the production loader, and only then
is the destination YAML atomically replaced.  A crash can therefore leave at
most an inert orphan evidence directory; it cannot publish a partial record.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
from io import BytesIO
import json
import math
import os
from pathlib import Path
import re
import shutil
import time
from typing import ContextManager, Protocol
from uuid import uuid4

import numpy as np
from PIL import Image
import yaml

from autodidact.contracts import Action, Observation
from autodidact.culture import CultureClient, Sm64BootTerminalVerifier
from autodidact.culture.config import load_culture_model_spec
from autodidact.device import ResetTier
from autodidact.device.sm64 import Sm64Fleet

from .boot import (
    BOOT_EVIDENCE_SCHEMA_VERSION,
    BootCertification,
    BootCertificationError,
    BootDevice,
    BootEvidenceRef,
    BootFrameArtifactRef,
    BootRecord,
    BootTerminalEvidenceReport,
    BootTerminalVerificationReceipt,
    BootTerminalVerifierSample,
    MAX_BOOT_EVIDENCE_BYTES,
    MAX_BOOT_FRAME_PNG_BYTES,
    TerminalVerifier,
    boot_executable_sha256,
    device_manifest_sha256,
    frame_pixel_sha256,
    load_boot_record,
    terminal_verifier_identity,
)

MIN_DETERMINISM_RUNS = 2
MAX_DETERMINISM_RUNS = 8
_EVIDENCE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\Z")


class BootCertificationCaptureError(BootCertificationError):
    """A candidate trajectory was not safe, semantic, or deterministic."""


class BootCertificationPublicationError(BootCertificationError):
    """A complete certification could not be published atomically."""


class DeviceSessionFactory(Protocol):
    """Create one independently owned fresh device lifetime per invocation."""

    def __call__(
        self,
        runtime_directory: Path,
        run_index: int,
    ) -> ContextManager[BootDevice]: ...


@dataclass(frozen=True, slots=True)
class CapturedBootTrajectory:
    """One owned, bounded baseline-plus-action pixel trajectory."""

    device_manifest_sha256: str
    frames: tuple[np.ndarray, ...]
    frame_pixel_sha256s: tuple[str, ...]
    simulated_ms: int
    wall_seconds: float
    terminal_observation: Observation


@dataclass(frozen=True, slots=True)
class BootCertificationResult:
    """Paths and identities of one loader-verified published record."""

    output_path: Path
    evidence_path: Path
    executable_sha256: str
    evidence_sha256: str
    device_manifest_sha256: str
    determinism_runs: int
    frame_count: int


def _finite_clock_read(clock: Callable[[], float]) -> float:
    try:
        value = clock()
    except Exception as error:
        raise BootCertificationCaptureError(
            f"boot certification clock failed: {error}"
        ) from error
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BootCertificationCaptureError("clock must return a finite number")
    reading = float(value)
    if not math.isfinite(reading):
        raise BootCertificationCaptureError("clock must return a finite number")
    return reading


def _owned_observation(value: object) -> Observation:
    if type(value) is not Observation:
        raise BootCertificationCaptureError(
            "boot device must return the canonical Observation"
        )

    def owned(array: np.ndarray | None) -> np.ndarray | None:
        if array is None:
            return None
        result = np.array(array, copy=True, order="C")
        result.setflags(write=False)
        return result

    return Observation(
        frame_u8=owned(value.frame_u8),
        frame_hi_u8=owned(value.frame_hi_u8),
        audio_i16=owned(value.audio_i16),
        t_game_ms=value.t_game_ms,
    )


def _expanded_actions(record: BootRecord) -> tuple[Action, ...]:
    return tuple(
        step.action for step in record.steps for _repeat_index in range(step.repeat)
    )


def _capture_trajectory(
    record: BootRecord,
    device: BootDevice,
    terminal_verifier: TerminalVerifier,
    *,
    clock: Callable[[], float],
) -> CapturedBootTrajectory:
    caps = getattr(device, "caps", None)
    if not callable(caps):
        raise BootCertificationCaptureError(
            "boot device does not expose a capability manifest"
        )
    try:
        manifest = caps()
    except Exception as error:
        raise BootCertificationCaptureError(
            f"boot device capability query failed: {error}"
        ) from error
    if not isinstance(manifest, Mapping):
        raise BootCertificationCaptureError(
            "boot device capability manifest must be a mapping"
        )
    if manifest.get("adapter") != record.game:
        raise BootCertificationCaptureError(
            "boot device adapter does not match the candidate game"
        )
    try:
        manifest_sha256 = device_manifest_sha256(manifest)
    except (TypeError, ValueError) as error:
        raise BootCertificationCaptureError(str(error)) from error

    try:
        device.reset(ResetTier.A, None)
        initial = _owned_observation(device.read())
    except Exception as error:
        if isinstance(error, BootCertificationCaptureError):
            raise
        raise BootCertificationCaptureError(
            f"fresh device reset/baseline capture failed: {error}"
        ) from error

    started = _finite_clock_read(clock)
    previous_wall = started
    first_game_ms = initial.t_game_ms
    previous_game_ms = first_game_ms
    observations = [initial]

    for action_index, action in enumerate(_expanded_actions(record), start=1):
        wall_now = _finite_clock_read(clock)
        if wall_now < previous_wall:
            raise BootCertificationCaptureError(
                "boot certification monotonic clock moved backwards"
            )
        previous_wall = wall_now
        if wall_now - started > record.max_wall_seconds:
            raise BootCertificationCaptureError(
                "candidate replay exceeded max_wall_seconds"
            )
        try:
            device.write(action)
            observation = _owned_observation(device.read())
        except Exception as error:
            if isinstance(error, BootCertificationCaptureError):
                raise
            raise BootCertificationCaptureError(
                f"candidate action {action_index} failed: {error}"
            ) from error
        if observation.t_game_ms < previous_game_ms:
            raise BootCertificationCaptureError(
                "candidate observation time moved backwards"
            )
        previous_game_ms = observation.t_game_ms
        if observation.t_game_ms - first_game_ms > record.max_simulated_ms:
            raise BootCertificationCaptureError(
                "candidate replay exceeded max_simulated_ms"
            )
        observations.append(observation)

    finished = _finite_clock_read(clock)
    if finished < previous_wall:
        raise BootCertificationCaptureError(
            "boot certification monotonic clock moved backwards"
        )
    wall_seconds = finished - started
    if wall_seconds > record.max_wall_seconds:
        raise BootCertificationCaptureError(
            "candidate replay exceeded max_wall_seconds"
        )
    terminal = observations[-1]
    try:
        accepted = terminal_verifier(terminal)
    except Exception as error:
        raise BootCertificationCaptureError(
            f"terminal verifier failed: {error}"
        ) from error
    if type(accepted) is not bool:
        raise BootCertificationCaptureError("terminal verifier must return a bool")
    if not accepted:
        raise BootCertificationCaptureError(
            "candidate final pixels did not pass semantic terminal verification"
        )

    frames = tuple(
        np.array(observation.frame_u8, dtype=np.uint8, copy=True, order="C")
        for observation in observations
    )
    for frame in frames:
        frame.setflags(write=False)
    return CapturedBootTrajectory(
        device_manifest_sha256=manifest_sha256,
        frames=frames,
        frame_pixel_sha256s=tuple(frame_pixel_sha256(frame) for frame in frames),
        simulated_ms=terminal.t_game_ms - first_game_ms,
        wall_seconds=wall_seconds,
        terminal_observation=terminal,
    )


def _semantic_receipt(
    terminal_verifier: TerminalVerifier,
    terminal: Observation,
) -> BootTerminalVerificationReceipt:
    receipt_for = getattr(terminal_verifier, "receipt_for", None)
    if not callable(receipt_for):
        raise BootCertificationCaptureError(
            "certification verifier must expose a durable receipt_for boundary"
        )
    try:
        receipt = receipt_for(terminal)
        samples = tuple(
            BootTerminalVerifierSample(
                objective_satisfied=sample.objective_satisfied,
                visible_evidence=sample.visible_evidence,
            )
            for sample in receipt.samples
        )
        result = BootTerminalVerificationReceipt(
            frame_pixel_sha256=receipt.frame_pixel_sha256,
            accepted=receipt.accepted,
            samples=samples,
        )
    except Exception as error:
        if isinstance(error, BootCertificationCaptureError):
            raise
        raise BootCertificationCaptureError(
            f"terminal verifier receipt is invalid: {error}"
        ) from error
    expected = frame_pixel_sha256(terminal.frame_u8)
    if result.frame_pixel_sha256 != expected:
        raise BootCertificationCaptureError(
            "terminal verifier receipt does not bind the final canonical pixels"
        )
    return result


def _assert_deterministic(
    reference: CapturedBootTrajectory,
    candidate: CapturedBootTrajectory,
    *,
    run_index: int,
) -> None:
    if candidate.device_manifest_sha256 != reference.device_manifest_sha256:
        raise BootCertificationCaptureError(
            f"fresh run {run_index} used a different device capability manifest"
        )
    if candidate.frame_pixel_sha256s != reference.frame_pixel_sha256s:
        common = min(
            len(candidate.frame_pixel_sha256s),
            len(reference.frame_pixel_sha256s),
        )
        mismatch = next(
            (
                index
                for index in range(common)
                if candidate.frame_pixel_sha256s[index]
                != reference.frame_pixel_sha256s[index]
            ),
            common,
        )
        raise BootCertificationCaptureError(
            f"fresh run {run_index} diverged at boot evidence frame {mismatch}"
        )
    if candidate.simulated_ms != reference.simulated_ms:
        raise BootCertificationCaptureError(
            f"fresh run {run_index} produced a different simulated duration"
        )


def _png_payload(frame: np.ndarray) -> bytes:
    destination = BytesIO()
    image = Image.fromarray(frame, mode="RGB")
    try:
        image.save(destination, format="PNG", optimize=False)
    finally:
        image.close()
    payload = destination.getvalue()
    if not payload or len(payload) > MAX_BOOT_FRAME_PNG_BYTES:
        raise BootCertificationPublicationError(
            "encoded boot evidence frame exceeds its size boundary"
        )
    return payload


def _canonical_json(value: object) -> bytes:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def _fsync_directory(path: Path) -> None:
    if os.name == "nt":
        return
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _write_bytes(path: Path, payload: bytes) -> None:
    with path.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())


def _validate_publication_paths(
    template_path: str | os.PathLike[str],
    output_path: str | os.PathLike[str],
    evidence_name: str,
) -> tuple[Path, Path, Path]:
    template = Path(template_path).expanduser().resolve(strict=True)
    if not template.is_file():
        raise BootCertificationPublicationError(
            f"candidate boot template is not a file: {template}"
        )
    output = Path(output_path).expanduser().resolve(strict=False)
    if output.suffix.lower() not in {".yaml", ".yml"} or not output.name:
        raise BootCertificationPublicationError(
            "certified boot output must name a YAML file"
        )
    if not output.parent.is_dir():
        raise BootCertificationPublicationError(
            f"certified boot output parent is not a directory: {output.parent}"
        )
    if output.is_symlink():
        raise BootCertificationPublicationError(
            "refusing to replace a symlinked boot output"
        )
    if _EVIDENCE_NAME.fullmatch(evidence_name) is None:
        raise BootCertificationPublicationError(
            "evidence_name must be one portable directory basename"
        )
    evidence = output.parent / evidence_name
    return template, output, evidence


def certify_boot_record(
    template_path: str | os.PathLike[str],
    output_path: str | os.PathLike[str],
    runtime_root: str | os.PathLike[str],
    terminal_verifier: TerminalVerifier,
    device_session_factory: DeviceSessionFactory,
    *,
    determinism_runs: int = MIN_DETERMINISM_RUNS,
    evidence_name: str | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> BootCertificationResult:
    """Capture, cross-run verify, and atomically publish one boot record."""

    if (
        isinstance(determinism_runs, bool)
        or not isinstance(determinism_runs, int)
        or not MIN_DETERMINISM_RUNS <= determinism_runs <= MAX_DETERMINISM_RUNS
    ):
        raise ValueError(
            f"determinism_runs must be in [{MIN_DETERMINISM_RUNS}, "
            f"{MAX_DETERMINISM_RUNS}]"
        )
    if not callable(device_session_factory):
        raise TypeError("device_session_factory must be callable")
    if not callable(clock):
        raise TypeError("clock must be callable")
    verifier_id, verifier_config_sha256 = terminal_verifier_identity(terminal_verifier)

    candidate_path = Path(template_path).expanduser().resolve(strict=True)
    loaded = load_boot_record(candidate_path)
    if loaded.is_certified or loaded.certification.status != "uncertified":
        raise BootCertificationCaptureError(
            "candidate boot record must be an uncertified template"
        )
    record = loaded.record
    if not record.steps:
        raise BootCertificationCaptureError(
            "candidate boot record must contain at least one declarative step"
        )
    executable_sha256 = boot_executable_sha256(record)
    selected_evidence_name = evidence_name or (
        f"{Path(output_path).stem}.evidence-{executable_sha256[:16]}"
    )
    template, output, evidence = _validate_publication_paths(
        template_path,
        output_path,
        selected_evidence_name,
    )
    if template != candidate_path:
        raise BootCertificationPublicationError(
            "candidate template identity changed during validation"
        )
    if os.path.lexists(evidence):
        raise BootCertificationPublicationError(
            f"refusing to overwrite existing boot evidence: {evidence}"
        )

    runtime = Path(runtime_root).expanduser().resolve(strict=False)
    runtime.mkdir(parents=True, exist_ok=True)
    session_root = runtime / f"boot-certification-{uuid4().hex}"
    session_root.mkdir()

    trajectories: list[CapturedBootTrajectory] = []
    for run_index in range(determinism_runs):
        run_directory = session_root / f"fresh-run-{run_index:03d}"
        try:
            session = device_session_factory(run_directory, run_index)
            with session as device:
                trajectory = _capture_trajectory(
                    record,
                    device,
                    terminal_verifier,
                    clock=clock,
                )
        except BootCertificationError:
            raise
        except Exception as error:
            raise BootCertificationCaptureError(
                f"fresh device run {run_index} failed: {error}"
            ) from error
        if trajectories:
            _assert_deterministic(
                trajectories[0],
                trajectory,
                run_index=run_index,
            )
        trajectories.append(trajectory)

    reference = trajectories[0]
    receipt = _semantic_receipt(terminal_verifier, reference.terminal_observation)
    frame_payloads = tuple(_png_payload(frame) for frame in reference.frames)
    frame_refs = tuple(
        BootFrameArtifactRef(
            path=f"frames/{index:03d}.png",
            sha256=hashlib.sha256(payload).hexdigest(),
        )
        for index, payload in enumerate(frame_payloads)
    )
    report = BootTerminalEvidenceReport(
        schema_version=BOOT_EVIDENCE_SCHEMA_VERSION,
        game=record.game,
        boot_executable_sha256=executable_sha256,
        device_manifest_sha256=reference.device_manifest_sha256,
        terminal_verifier_id=verifier_id,
        terminal_verifier_config_sha256=verifier_config_sha256,
        frames=frame_refs,
        terminal_verification=receipt,
    )
    report_payload = _canonical_json(report.model_dump(mode="json"))
    if not report_payload or len(report_payload) > MAX_BOOT_EVIDENCE_BYTES:
        raise BootCertificationPublicationError(
            "boot terminal evidence report exceeds its size boundary"
        )
    report_sha256 = hashlib.sha256(report_payload).hexdigest()
    certification = BootCertification(
        status="certified",
        executable_sha256=executable_sha256,
        evidence=BootEvidenceRef(
            path=f"{selected_evidence_name}/report.json",
            sha256=report_sha256,
        ),
        device_manifest_sha256=reference.device_manifest_sha256,
    )
    certified_payload = record.model_dump(mode="json")
    certified_payload["certification"] = certification.model_dump(mode="json")
    certified = BootRecord.model_validate(certified_payload)
    yaml_payload = yaml.safe_dump(
        certified.model_dump(mode="json"),
        allow_unicode=True,
        sort_keys=False,
    ).encode("utf-8")

    stage = output.parent / f".{selected_evidence_name}.{uuid4().hex}.partial"
    yaml_stage = output.parent / f".{output.name}.{uuid4().hex}.partial"
    published_evidence = False
    try:
        stage.mkdir()
        frames_directory = stage / "frames"
        frames_directory.mkdir()
        for reference_item, payload in zip(frame_refs, frame_payloads):
            _write_bytes(stage / reference_item.path, payload)
        _write_bytes(stage / "report.json", report_payload)
        _fsync_directory(frames_directory)
        _fsync_directory(stage)
        stage.rename(evidence)
        published_evidence = True
        _fsync_directory(output.parent)

        _write_bytes(yaml_stage, yaml_payload)
        # The temporary YAML has the same parent as the final YAML, so all
        # relative evidence references resolve exactly as they will post-rename.
        validated = load_boot_record(yaml_stage)
        if not validated.is_certified:
            raise BootCertificationPublicationError(
                "staged certified boot record did not gain replay authority"
            )
        os.replace(yaml_stage, output)
        _fsync_directory(output.parent)
    except Exception as error:
        if isinstance(error, BootCertificationError):
            raise
        raise BootCertificationPublicationError(
            f"cannot publish boot certification: {error}"
        ) from error
    finally:
        if not published_evidence:
            shutil.rmtree(stage, ignore_errors=True)
        try:
            yaml_stage.unlink()
        except FileNotFoundError:
            pass

    loaded_output = load_boot_record(output)
    if not loaded_output.is_certified or loaded_output.evidence_path is None:
        raise BootCertificationPublicationError(
            "published boot record failed final loader verification"
        )
    return BootCertificationResult(
        output_path=output,
        evidence_path=loaded_output.evidence_path,
        executable_sha256=executable_sha256,
        evidence_sha256=report_sha256,
        device_manifest_sha256=reference.device_manifest_sha256,
        determinism_runs=determinism_runs,
        frame_count=len(reference.frames),
    )


def _native_session_factory(
    *,
    repo_root: Path,
    speed_x: float,
    connect_timeout_seconds: float,
) -> DeviceSessionFactory:
    @contextmanager
    def session(
        runtime_directory: Path,
        _run_index: int,
    ):
        with Sm64Fleet(
            runtime_directory,
            repo_root=repo_root,
            instances=1,
            speed_x=speed_x,
            connect_timeout_seconds=connect_timeout_seconds,
        ) as fleet:
            yield fleet.devices[0]

    return session


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Certify an I6-limited declarative boot sequence from deterministic "
            "fresh native pixel runs and a real local VLM terminal quorum."
        )
    )
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--runtime-root", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--models-config", type=Path)
    parser.add_argument(
        "--determinism-runs",
        type=int,
        default=MIN_DETERMINISM_RUNS,
    )
    parser.add_argument("--evidence-name")
    parser.add_argument("--speed-x", type=float, default=4.0)
    parser.add_argument("--connect-timeout-seconds", type=float, default=30.0)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    output = args.output if args.output is not None else args.template
    spec = load_culture_model_spec(args.models_config)
    verifier = Sm64BootTerminalVerifier(CultureClient(spec))
    result = certify_boot_record(
        args.template,
        output,
        args.runtime_root,
        verifier,
        _native_session_factory(
            repo_root=args.repo_root.expanduser().resolve(),
            speed_x=args.speed_x,
            connect_timeout_seconds=args.connect_timeout_seconds,
        ),
        determinism_runs=args.determinism_runs,
        evidence_name=args.evidence_name,
    )
    print(
        json.dumps(
            {
                "output_path": str(result.output_path),
                "evidence_path": str(result.evidence_path),
                "boot_executable_sha256": result.executable_sha256,
                "evidence_sha256": result.evidence_sha256,
                "device_manifest_sha256": result.device_manifest_sha256,
                "determinism_runs": result.determinism_runs,
                "frame_count": result.frame_count,
            },
            allow_nan=False,
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "BootCertificationCaptureError",
    "BootCertificationPublicationError",
    "BootCertificationResult",
    "CapturedBootTrajectory",
    "DeviceSessionFactory",
    "MAX_DETERMINISM_RUNS",
    "MIN_DETERMINISM_RUNS",
    "certify_boot_record",
    "main",
]
