"""Fail-closed tests for boot evidence, replay, and live target binding."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import contextmanager
import hashlib
from io import BytesIO
import json
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image
import pytest
import yaml

from autodidact.contracts import Action, Observation
from autodidact.device import ResetTier
from autodidact.orchestrator.boot import (
    BootCapabilityVerificationError,
    BootCertification,
    BootCertificationError,
    BootEvidenceRef,
    BootFrameArtifactRef,
    BootFrameVerificationError,
    BootRecord,
    BootRecordReplayer,
    BootReplayCancelled,
    BootStep,
    BootTerminalVerificationError,
    BootVerifierVerificationError,
    LoadedBootRecord,
    UncertifiedBootRecordError,
    boot_executable_sha256,
    device_manifest_sha256,
    frame_pixel_sha256,
    load_boot_record,
)
from autodidact.orchestrator.lifecycle import CancellationToken
from autodidact.orchestrator.speed_transitions import ActorEpisodeSpeedCoordinator

CAPABILITIES: dict[str, object] = {
    "adapter": "fixture",
    "reset_tier": "A",
    "offscreen": True,
    "frame_u8_shape": (90, 160, 3),
    "observation_fields": ("frame_u8", "frame_hi_u8", "audio_i16", "t_game_ms"),
}
VERIFIER_ID = "fixture.menu-terminal/v1"
VERIFIER_CONFIG_SHA256 = hashlib.sha256(b'{"threshold":1}').hexdigest()


def _frame(value: int) -> np.ndarray:
    frame = np.full((90, 160, 3), value, dtype=np.uint8)
    frame[0, 0] = (value, (value + 1) % 256, (value + 2) % 256)
    return frame


def _observation(t_game_ms: int, frame: np.ndarray) -> Observation:
    return Observation(
        frame_u8=np.array(frame, copy=True, order="C"),
        frame_hi_u8=None,
        audio_i16=None,
        t_game_ms=t_game_ms,
    )


class FixtureVerifier:
    def __init__(
        self,
        *,
        verifier_id: str = VERIFIER_ID,
        config_sha256: str = VERIFIER_CONFIG_SHA256,
        result: object = True,
    ) -> None:
        self.verifier_id = verifier_id
        self.config_sha256 = config_sha256
        self.result = result
        self.calls: list[Observation] = []

    def __call__(self, observation: Observation) -> bool:
        self.calls.append(observation)
        return self.result  # type: ignore[return-value]


class RecordingDevice:
    def __init__(
        self,
        capabilities: object = CAPABILITIES,
        *,
        frames: tuple[np.ndarray, ...] = (_frame(10), _frame(20)),
    ) -> None:
        self.capabilities = capabilities
        self.frames = frames
        self.events: list[str] = []
        self.actions: list[Action] = []
        self.reset_calls: list[tuple[ResetTier | str, str | None]] = []
        self.t_game_ms = 0

    def caps(self):
        self.events.append("caps")
        return self.capabilities

    def read(self) -> Observation:
        self.events.append("read")
        index = min(len(self.actions), len(self.frames) - 1)
        return _observation(self.t_game_ms, self.frames[index])

    def write(self, action: Action) -> None:
        self.events.append("write")
        self.actions.append(action)
        self.t_game_ms += action.chunk_len * 1_000 // 30

    def reset(self, tier: ResetTier | str, slot: str | None = None) -> None:
        self.events.append("reset")
        self.reset_calls.append((tier, slot))
        self.actions.clear()
        self.t_game_ms = 0


class PacedRecordingDevice(RecordingDevice):
    def __init__(self, *args, speed_x: float = 1.0, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.speed_x = float(speed_x)
        self.pacing_speed_x: float | None = None
        self.io_pacing: list[tuple[str, float, float | None]] = []
        self.on_write: Callable[[], None] | None = None

    def set_speed(self, speed_x: float) -> None:
        self.speed_x = float(speed_x)

    @contextmanager
    def certified_boot_pacing(self, speed_x: float) -> Iterator[None]:
        assert self.pacing_speed_x is None
        self.events.append("pacing-enter")
        self.pacing_speed_x = float(speed_x)
        try:
            yield
        finally:
            self.pacing_speed_x = None
            self.events.append("pacing-exit")

    def read(self) -> Observation:
        self.io_pacing.append(("read", self.speed_x, self.pacing_speed_x))
        return super().read()

    def write(self, action: Action) -> None:
        self.io_pacing.append(("write", self.speed_x, self.pacing_speed_x))
        callback = self.on_write
        if callback is not None:
            self.on_write = None
            callback()
        super().write(action)

    def reset(self, tier: ResetTier | str, slot: str | None = None) -> None:
        self.io_pacing.append(("reset", self.speed_x, self.pacing_speed_x))
        super().reset(tier, slot)


def _template(*, repeat: int = 1, buttons: int = 1) -> BootRecord:
    return BootRecord(
        schema_version=1,
        game="fixture",
        tick_hz=30,
        certification=BootCertification(status="uncertified"),
        max_actions=repeat,
        max_simulated_ms=1_000,
        max_wall_seconds=1.0,
        steps=(
            BootStep(
                phase="menu",
                action=Action(
                    stick=(0.0, 0.0),
                    buttons=buttons,
                    chunk_len=3,
                ),
                repeat=repeat,
            ),
        ),
    )


def _png_bytes(frame: np.ndarray) -> bytes:
    destination = BytesIO()
    Image.fromarray(frame).save(destination, format="PNG")
    return destination.getvalue()


def _attach_certification(
    template: BootRecord,
    *,
    report_sha256: str,
    evidence_path: str = "evidence/report.json",
    executable_sha256: str | None = None,
    device_sha256: str | None = None,
) -> BootRecord:
    certification = BootCertification(
        status="certified",
        executable_sha256=executable_sha256 or boot_executable_sha256(template),
        evidence=BootEvidenceRef(path=evidence_path, sha256=report_sha256),
        device_manifest_sha256=device_sha256 or device_manifest_sha256(CAPABILITIES),
    )
    payload = template.model_dump(mode="json")
    payload["certification"] = certification.model_dump(mode="json")
    return BootRecord.model_validate(payload)


def _write_boot_yaml(directory: Path, record: BootRecord) -> Path:
    source = directory / "boot.yaml"
    source.write_text(
        yaml.safe_dump(record.model_dump(mode="json"), sort_keys=False),
        encoding="utf-8",
    )
    return source


def _write_certified(
    directory: Path,
    *,
    template: BootRecord | None = None,
    frames: tuple[np.ndarray, ...] = (_frame(10), _frame(20)),
    report_mutator: Callable[[dict[str, object]], None] | None = None,
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    selected_template = template or _template()
    report_dir = directory / "evidence"
    frames_dir = report_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    references: list[dict[str, str]] = []
    for index, frame in enumerate(frames):
        payload = _png_bytes(frame)
        relative_path = f"frames/{index:03d}.png"
        (report_dir / relative_path).write_bytes(payload)
        references.append(
            {"path": relative_path, "sha256": hashlib.sha256(payload).hexdigest()}
        )

    report: dict[str, object] = {
        "schema_version": 1,
        "game": selected_template.game,
        "boot_executable_sha256": boot_executable_sha256(selected_template),
        "device_manifest_sha256": device_manifest_sha256(CAPABILITIES),
        "terminal_verifier_id": VERIFIER_ID,
        "terminal_verifier_config_sha256": VERIFIER_CONFIG_SHA256,
        "frames": references,
    }
    if report_mutator is not None:
        report_mutator(report)
    report_payload = json.dumps(
        report,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    (report_dir / "report.json").write_bytes(report_payload)
    record = _attach_certification(
        selected_template,
        report_sha256=hashlib.sha256(report_payload).hexdigest(),
    )
    return _write_boot_yaml(directory, record)


def _load_certified(
    directory: Path,
    *,
    template: BootRecord | None = None,
    frames: tuple[np.ndarray, ...] = (_frame(10), _frame(20)),
) -> LoadedBootRecord:
    return load_boot_record(
        _write_certified(directory, template=template, frames=frames)
    )


def test_loader_binds_program_report_and_decoded_rgb_pixels(tmp_path: Path) -> None:
    source = _write_certified(tmp_path)
    loaded = load_boot_record(source)

    assert loaded.is_certified
    assert loaded.source_path == source.resolve()
    assert loaded.executable_sha256 == boot_executable_sha256(loaded.record)
    assert loaded.evidence_path == (tmp_path / "evidence" / "report.json").resolve()
    assert loaded.terminal_evidence is not None
    assert [frame.pixel_sha256 for frame in loaded.terminal_evidence.frames] == [
        frame_pixel_sha256(_frame(10)),
        frame_pixel_sha256(_frame(20)),
    ]

    payload = yaml.safe_load(source.read_text(encoding="utf-8"))
    payload["steps"][0]["action"]["buttons"] = 2
    source.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    with pytest.raises(BootCertificationError, match="executable payload"):
        load_boot_record(source)


@pytest.mark.parametrize(
    ("replacement", "message"),
    [(b"tampered", "does not match"), (b"", "cannot be empty"), (None, "cannot load")],
)
def test_loader_refuses_missing_empty_or_tampered_report(
    tmp_path: Path,
    replacement: bytes | None,
    message: str,
) -> None:
    source = _write_certified(tmp_path)
    report = tmp_path / "evidence" / "report.json"
    if replacement is None:
        report.unlink()
    else:
        report.write_bytes(replacement)
    with pytest.raises(BootCertificationError, match=message):
        load_boot_record(source)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda report: report.__setitem__("schema_version", 2),
        lambda report: report.__setitem__("unknown", True),
        lambda report: report.__setitem__("game", "other"),
        lambda report: report.__setitem__("boot_executable_sha256", "a" * 64),
        lambda report: report.__setitem__("device_manifest_sha256", "b" * 64),
    ],
)
def test_report_schema_and_cross_bindings_fail_closed(
    tmp_path: Path,
    mutate: Callable[[dict[str, object]], None],
) -> None:
    source = _write_certified(tmp_path, report_mutator=mutate)
    with pytest.raises(BootCertificationError):
        load_boot_record(source)


@pytest.mark.parametrize("frame_count", [1, 2, 4])
def test_report_requires_baseline_plus_each_expanded_action(
    tmp_path: Path,
    frame_count: int,
) -> None:
    source = _write_certified(
        tmp_path,
        template=_template(repeat=2),
        frames=tuple(_frame(10 + index) for index in range(frame_count)),
    )
    with pytest.raises(BootCertificationError, match="one baseline plus every action"):
        load_boot_record(source)


def test_frame_artifact_tamper_is_rejected(tmp_path: Path) -> None:
    source = _write_certified(tmp_path)
    (tmp_path / "evidence" / "frames" / "001.png").write_bytes(b"not the PNG")
    with pytest.raises(BootCertificationError, match="does not match"):
        load_boot_record(source)


def test_digest_matching_non_png_is_still_rejected(tmp_path: Path) -> None:
    source = _write_certified(tmp_path)
    frame = tmp_path / "evidence" / "frames" / "000.png"
    frame_payload = b"digest-matching but not an image"
    frame.write_bytes(frame_payload)

    report_path = tmp_path / "evidence" / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["frames"][0]["sha256"] = hashlib.sha256(frame_payload).hexdigest()
    report_payload = json.dumps(
        report,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    report_path.write_bytes(report_payload)
    boot = yaml.safe_load(source.read_text(encoding="utf-8"))
    boot["certification"]["evidence"]["sha256"] = hashlib.sha256(
        report_payload
    ).hexdigest()
    source.write_text(yaml.safe_dump(boot, sort_keys=False), encoding="utf-8")

    with pytest.raises(BootCertificationError, match="decode"):
        load_boot_record(source)


def test_report_and_frame_paths_reject_traversal_and_symlink_escape(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="without traversal"):
        BootEvidenceRef(path="../outside.json", sha256="a" * 64)
    with pytest.raises(ValueError, match="without traversal"):
        BootFrameArtifactRef(path="../outside.png", sha256="a" * 64)

    source = _write_certified(tmp_path / "record")
    report = tmp_path / "record" / "evidence" / "report.json"
    outside = tmp_path / "outside.json"
    outside.write_bytes(report.read_bytes())
    report.unlink()
    try:
        report.symlink_to(outside)
    except OSError:
        pytest.skip("file symlinks are unavailable on this Windows host")
    with pytest.raises(BootCertificationError, match="escapes"):
        load_boot_record(source)


def test_direct_models_never_confer_replay_authority(tmp_path: Path) -> None:
    record = _attach_certification(_template(), report_sha256="a" * 64)
    device = RecordingDevice()

    with pytest.raises(TypeError, match="returned by load_boot_record"):
        BootRecordReplayer(record, FixtureVerifier())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="returned by load_boot_record"):
        LoadedBootRecord()
    assert device.events == []

    result = BootRecordReplayer(
        _load_certified(tmp_path),
        FixtureVerifier(),
        clock=lambda: 0.0,
    ).replay(device)
    assert result.actions_executed == 1
    assert device.events == ["caps", "reset", "read", "write", "read"]
    assert device.reset_calls == [(ResetTier.A, None)]


def test_paced_replay_keeps_public_episode_speed_stable_during_io(
    tmp_path: Path,
) -> None:
    device = PacedRecordingDevice(speed_x=1.0)
    speeds = ActorEpisodeSpeedCoordinator((device,))
    device.on_write = lambda: speeds.request_speed(2.0)

    result = BootRecordReplayer(
        _load_certified(tmp_path),
        FixtureVerifier(),
        clock=lambda: 0.0,
        pacing_speed_x=4.0,
    ).replay(device)

    assert result.actions_executed == 1
    assert device.speed_x == 1.0
    assert device.pacing_speed_x is None
    assert device.io_pacing == [
        ("reset", 1.0, 4.0),
        ("read", 1.0, 4.0),
        ("write", 1.0, 4.0),
        ("read", 1.0, 4.0),
    ]
    assert device.events == [
        "caps",
        "pacing-enter",
        "reset",
        "read",
        "write",
        "read",
        "pacing-exit",
    ]
    snapshot = speeds.snapshot()
    assert snapshot.pending_devices == 1
    assert snapshot.failures == 0


def test_paced_replay_failure_releases_pacing_context(tmp_path: Path) -> None:
    device = PacedRecordingDevice(
        frames=(_frame(99), _frame(20)),
        speed_x=1.0,
    )

    with pytest.raises(BootFrameVerificationError, match="frame 0"):
        BootRecordReplayer(
            _load_certified(tmp_path),
            FixtureVerifier(),
            pacing_speed_x=4.0,
        ).replay(device)

    assert device.speed_x == 1.0
    assert device.pacing_speed_x is None
    assert device.events[-1] == "pacing-exit"


def test_uncertified_placeholder_is_refused_before_device_access(
    tmp_path: Path,
) -> None:
    tmp_path.mkdir(exist_ok=True)
    loaded = load_boot_record(_write_boot_yaml(tmp_path, _template()))
    device = RecordingDevice()

    assert not loaded.is_certified
    assert loaded.evidence_path is None
    with pytest.raises(UncertifiedBootRecordError, match="not mutated"):
        BootRecordReplayer(loaded, FixtureVerifier()).replay(device)
    assert device.events == []


@pytest.mark.parametrize(
    "verifier",
    [
        FixtureVerifier(verifier_id="fixture.other/v1"),
        FixtureVerifier(config_sha256="f" * 64),
    ],
)
def test_verifier_identity_mismatch_fails_before_device_access(
    tmp_path: Path,
    verifier: FixtureVerifier,
) -> None:
    device = RecordingDevice()
    with pytest.raises(BootVerifierVerificationError, match="does not match"):
        BootRecordReplayer(_load_certified(tmp_path), verifier).replay(device)
    assert device.events == []
    assert verifier.calls == []


def test_verifier_must_expose_canonical_stable_identity(tmp_path: Path) -> None:
    loaded = _load_certified(tmp_path)
    with pytest.raises(BootVerifierVerificationError, match="must expose"):
        BootRecordReplayer(loaded, lambda _observation: True)  # type: ignore[arg-type]

    verifier = FixtureVerifier()
    replayer = BootRecordReplayer(loaded, verifier)
    verifier.config_sha256 = "f" * 64
    device = RecordingDevice()
    with pytest.raises(BootVerifierVerificationError, match="changed"):
        replayer.replay(device)
    assert device.events == []


def test_precancelled_replay_is_refused_before_device_access(tmp_path: Path) -> None:
    token = CancellationToken()
    token.cancel()
    device = RecordingDevice()
    with pytest.raises(BootReplayCancelled, match="before its first action"):
        BootRecordReplayer(_load_certified(tmp_path), FixtureVerifier()).replay(
            device,
            cancellation=token,
        )
    assert device.events == []


@pytest.mark.parametrize(
    "capabilities",
    [
        {**CAPABILITIES, "offscreen": False},
        {**CAPABILITIES, "adapter": "other"},
        {**CAPABILITIES, "opaque": object()},
        ["not", "a", "mapping"],
    ],
)
def test_target_capabilities_fail_before_read_reset_or_write(
    tmp_path: Path,
    capabilities: object,
) -> None:
    device = RecordingDevice(capabilities)
    with pytest.raises(BootCapabilityVerificationError):
        BootRecordReplayer(_load_certified(tmp_path), FixtureVerifier()).replay(device)
    assert device.events == ["caps"]
    assert device.reset_calls == []
    assert device.actions == []


def test_cancellation_during_capability_check_prevents_reset_and_io(
    tmp_path: Path,
) -> None:
    token = CancellationToken()

    class CancellingDevice(RecordingDevice):
        def caps(self):
            manifest = super().caps()
            token.cancel()
            return manifest

    device = CancellingDevice()
    with pytest.raises(BootReplayCancelled, match="before reset"):
        BootRecordReplayer(_load_certified(tmp_path), FixtureVerifier()).replay(
            device,
            cancellation=token,
        )
    assert device.events == ["caps"]


def test_live_baseline_mismatch_stops_before_any_write_or_verifier(
    tmp_path: Path,
) -> None:
    device = RecordingDevice(frames=(_frame(99), _frame(20)))
    verifier = FixtureVerifier()
    with pytest.raises(BootFrameVerificationError, match="frame 0"):
        BootRecordReplayer(_load_certified(tmp_path), verifier).replay(device)
    assert device.events == ["caps", "reset", "read"]
    assert device.actions == []
    assert verifier.calls == []


def test_live_mid_sequence_mismatch_stops_before_later_actions(
    tmp_path: Path,
) -> None:
    loaded = _load_certified(
        tmp_path,
        template=_template(repeat=2),
        frames=(_frame(10), _frame(20), _frame(30)),
    )
    device = RecordingDevice(frames=(_frame(10), _frame(99), _frame(30)))
    verifier = FixtureVerifier()
    with pytest.raises(BootFrameVerificationError, match="frame 1"):
        BootRecordReplayer(loaded, verifier).replay(device)
    assert len(device.actions) == 1
    assert verifier.calls == []


@pytest.mark.parametrize(
    ("verifier_result", "error_type", "message"),
    [
        (False, BootTerminalVerificationError, "canonical pixels"),
        ("yes", TypeError, "must return a bool"),
    ],
)
def test_terminal_verifier_remains_the_final_semantic_boundary(
    tmp_path: Path,
    verifier_result: object,
    error_type: type[Exception],
    message: str,
) -> None:
    verifier = FixtureVerifier(result=verifier_result)
    with pytest.raises(error_type, match=message):
        BootRecordReplayer(
            _load_certified(tmp_path),
            verifier,
            clock=lambda: 0.0,
        ).replay(RecordingDevice())
    assert len(verifier.calls) == 1
    assert not verifier.calls[0].frame_u8.flags.writeable


def test_capability_manifest_hash_is_order_stable_and_rejects_non_json() -> None:
    reordered: Mapping[str, object] = {
        key: CAPABILITIES[key] for key in reversed(CAPABILITIES)
    }
    assert device_manifest_sha256(reordered) == device_manifest_sha256(CAPABILITIES)
    assert device_manifest_sha256(
        {**CAPABILITIES, "frame_u8_shape": [90, 160, 3]}
    ) == device_manifest_sha256(CAPABILITIES)

    with pytest.raises(ValueError, match="non-canonical"):
        device_manifest_sha256({"adapter": "fixture", "opaque": object()})
    cyclic: dict[str, object] = {"adapter": "fixture"}
    cyclic["cycle"] = cyclic
    with pytest.raises(ValueError, match="cyclic"):
        device_manifest_sha256(cyclic)
