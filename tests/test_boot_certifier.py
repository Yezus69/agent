"""Production boot-certification capture and stable-verifier tests."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from autodidact.contracts import Action, Observation
from autodidact.culture.boot_terminal import Sm64BootTerminalVerifier
from autodidact.culture.config import CultureModelSpec
from autodidact.device.sm64.adapter import Sm64Device
from autodidact.orchestrator.boot import (
    BootCertification,
    BootCertificationError,
    BootRecord,
    BootStep,
    frame_pixel_sha256,
    load_boot_record,
)
from autodidact.orchestrator.certify_boot import (
    BootCertificationCaptureError,
    certify_boot_record,
)


def _frame(value: int) -> np.ndarray:
    result = np.full((90, 160, 3), value, dtype=np.uint8)
    result[0, 0] = (value, (value + 1) % 256, (value + 2) % 256)
    return result


def _observation(value: int, t_game_ms: int = 0) -> Observation:
    return Observation(
        frame_u8=_frame(value),
        frame_hi_u8=None,
        audio_i16=None,
        t_game_ms=t_game_ms,
    )


def _model_spec(*, revision: str = "a" * 40) -> CultureModelSpec:
    return CultureModelSpec(
        backend="llama_cpp_openai_v1",
        model_id="fixture/vision-model",
        revision=revision,
        model_file="fixture.gguf",
        projector_file="mmproj-fixture.gguf",
        local_files_only=True,
        base_url="http://127.0.0.1:8090",
        request_timeout_seconds=5.0,
        max_attempts=3,
    )


class RecordingCultureClient:
    def __init__(
        self,
        *,
        accepted: bool = True,
        spec: CultureModelSpec | None = None,
    ) -> None:
        self.spec = spec or _model_spec()
        self.accepted = accepted
        self.calls: list[tuple[np.ndarray, str, int | None]] = []

    def complete_model(
        self,
        images,
        prompt,
        response_model,
        *,
        max_tokens=None,
    ):
        self.calls.append((np.array(images[0], copy=True), prompt, max_tokens))
        return response_model.model_validate(
            {
                "objective_satisfied": self.accepted,
                "visible_evidence": (
                    "Mario, HUD, and castle grounds are visibly present"
                    if self.accepted
                    else "A non-gameplay overlay is still visible"
                ),
            }
        )


def test_stable_vlm_verifier_binds_config_exact_pixels_and_cached_receipt() -> None:
    client = RecordingCultureClient()
    verifier = Sm64BootTerminalVerifier(client)
    observation = _observation(17)

    assert verifier(observation) is True
    assert verifier(observation) is True
    receipt = verifier.receipt_for(observation)

    assert len(client.calls) == 3
    assert receipt.accepted
    assert receipt.frame_pixel_sha256 == frame_pixel_sha256(observation.frame_u8)
    assert len(receipt.samples) == 3
    assert len(verifier.verifier_id) > 0
    assert hashlib.sha256(verifier.config_json).hexdigest() == verifier.config_sha256
    enlarged = client.calls[0][0]
    assert enlarged.shape == (360, 640, 3)
    assert np.array_equal(enlarged[:4, :4], np.tile(_frame(17)[0, 0], (4, 4, 1)))

    different = _observation(18)
    assert verifier(different) is True
    assert len(client.calls) == 6

    other_model = Sm64BootTerminalVerifier(
        RecordingCultureClient(spec=_model_spec(revision="b" * 40))
    )
    assert other_model.config_sha256 != verifier.config_sha256


def test_stable_vlm_verifier_retains_unanimous_rejection() -> None:
    client = RecordingCultureClient(accepted=False)
    verifier = Sm64BootTerminalVerifier(client)
    observation = _observation(4)

    assert verifier(observation) is False
    assert verifier(observation) is False
    receipt = verifier.receipt_for(observation)
    assert not receipt.accepted
    assert len(client.calls) == 3
    assert all(not sample.objective_satisfied for sample in receipt.samples)


def _candidate() -> BootRecord:
    return BootRecord(
        schema_version=1,
        game="fixture",
        tick_hz=30,
        certification=BootCertification(status="uncertified"),
        max_actions=2,
        max_simulated_ms=1_000,
        max_wall_seconds=5.0,
        steps=(
            BootStep(
                phase="menu",
                action=Action(stick=(0.0, 0.0), buttons=1, chunk_len=3),
            ),
            BootStep(
                phase="intro",
                action=Action(stick=(0.0, 0.0), buttons=0, chunk_len=6),
            ),
        ),
    )


def _write_candidate(path: Path) -> None:
    path.write_text(
        yaml.safe_dump(_candidate().model_dump(mode="json"), sort_keys=False),
        encoding="utf-8",
    )


CAPS = {
    "adapter": "fixture",
    "reset_tier": "A",
    "frame_u8_shape": (90, 160, 3),
    "native_artifact_sha256": "c" * 64,
}


class CaptureDevice:
    def __init__(self, frames: tuple[np.ndarray, ...]) -> None:
        self.frames = frames
        self.actions: list[Action] = []
        self.closed = False

    def caps(self):
        return CAPS

    def reset(self, _tier, _slot=None) -> None:
        self.actions.clear()

    def read(self) -> Observation:
        index = min(len(self.actions), len(self.frames) - 1)
        return Observation(
            frame_u8=np.array(self.frames[index], copy=True),
            frame_hi_u8=None,
            audio_i16=None,
            t_game_ms=(0, 100, 300)[index],
        )

    def write(self, action: Action) -> None:
        self.actions.append(action)


@dataclass(frozen=True)
class ReceiptSample:
    objective_satisfied: bool
    visible_evidence: str


class ReceiptVerifier:
    verifier_id = "fixture.menu-terminal-vlm/v1"
    config_sha256 = "d" * 64

    def __init__(self, *, accepted: bool = True) -> None:
        self.accepted = accepted
        self.calls = 0

    def __call__(self, _observation: Observation) -> bool:
        self.calls += 1
        return self.accepted

    def receipt_for(self, observation: Observation):
        return SimpleNamespace(
            frame_pixel_sha256=frame_pixel_sha256(observation.frame_u8),
            accepted=self.accepted,
            samples=(
                ReceiptSample(
                    objective_satisfied=self.accepted,
                    visible_evidence="terminal pixels satisfy the fixture boundary",
                ),
            ),
        )


class SessionFactory:
    def __init__(self, run_frames: tuple[tuple[np.ndarray, ...], ...]) -> None:
        self.run_frames = run_frames
        self.calls: list[tuple[Path, int]] = []
        self.devices: list[CaptureDevice] = []

    @contextmanager
    def __call__(self, runtime_directory: Path, run_index: int):
        self.calls.append((runtime_directory, run_index))
        device = CaptureDevice(self.run_frames[run_index])
        self.devices.append(device)
        try:
            yield device
        finally:
            device.closed = True


def test_certifier_publishes_only_after_two_fresh_deterministic_runs(
    tmp_path: Path,
) -> None:
    template = tmp_path / "template.yaml"
    output = tmp_path / "boot.yaml"
    _write_candidate(template)
    frames = (_frame(10), _frame(20), _frame(30))
    factory = SessionFactory((frames, frames))
    verifier = ReceiptVerifier()

    result = certify_boot_record(
        template,
        output,
        tmp_path / "runtime",
        verifier,
        factory,
        clock=lambda: 0.0,
    )

    assert result.determinism_runs == 2
    assert result.frame_count == 3
    assert [call[1] for call in factory.calls] == [0, 1]
    assert len({call[0] for call in factory.calls}) == 2
    assert all(device.closed for device in factory.devices)
    assert verifier.calls == 2
    loaded = load_boot_record(output)
    assert loaded.is_certified
    assert loaded.terminal_evidence is not None
    assert loaded.terminal_evidence.report.terminal_verification is not None
    assert (
        loaded.terminal_evidence.report.terminal_verification.frame_pixel_sha256
        == frame_pixel_sha256(frames[-1])
    )
    assert len(loaded.terminal_evidence.frames) == 3
    assert (
        loaded.record.certification.device_manifest_sha256
        == result.device_manifest_sha256
    )
    assert result.evidence_path.is_file()


def test_loader_rejects_semantic_receipt_for_different_final_pixels(
    tmp_path: Path,
) -> None:
    template = tmp_path / "template.yaml"
    output = tmp_path / "boot.yaml"
    _write_candidate(template)
    frames = (_frame(10), _frame(20), _frame(30))
    result = certify_boot_record(
        template,
        output,
        tmp_path / "runtime",
        ReceiptVerifier(),
        SessionFactory((frames, frames)),
        clock=lambda: 0.0,
    )

    report = json.loads(result.evidence_path.read_text(encoding="utf-8"))
    report["terminal_verification"]["frame_pixel_sha256"] = "f" * 64
    report_payload = json.dumps(
        report,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    result.evidence_path.write_bytes(report_payload)
    document = yaml.safe_load(output.read_text(encoding="utf-8"))
    document["certification"]["evidence"]["sha256"] = hashlib.sha256(
        report_payload
    ).hexdigest()
    output.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")

    with pytest.raises(BootCertificationError, match="final boot frame"):
        load_boot_record(output)


def test_certifier_refuses_cross_run_pixel_divergence_without_publication(
    tmp_path: Path,
) -> None:
    template = tmp_path / "template.yaml"
    output = tmp_path / "boot.yaml"
    _write_candidate(template)
    original = b"existing placeholder\n"
    output.write_bytes(original)
    factory = SessionFactory(
        (
            (_frame(10), _frame(20), _frame(30)),
            (_frame(10), _frame(99), _frame(30)),
        )
    )

    with pytest.raises(BootCertificationCaptureError, match="frame 1"):
        certify_boot_record(
            template,
            output,
            tmp_path / "runtime",
            ReceiptVerifier(),
            factory,
            clock=lambda: 0.0,
        )

    assert output.read_bytes() == original
    assert not tuple(tmp_path.glob("*.evidence-*"))
    assert all(device.closed for device in factory.devices)


def test_certifier_refuses_semantically_rejected_terminal_without_publication(
    tmp_path: Path,
) -> None:
    template = tmp_path / "template.yaml"
    output = tmp_path / "boot.yaml"
    _write_candidate(template)
    frames = (_frame(10), _frame(20), _frame(30))
    factory = SessionFactory((frames, frames))

    with pytest.raises(BootCertificationCaptureError, match="semantic terminal"):
        certify_boot_record(
            template,
            output,
            tmp_path / "runtime",
            ReceiptVerifier(accepted=False),
            factory,
            clock=lambda: 0.0,
        )
    assert not output.exists()


class ArtifactBoundFactory:
    artifact_sha256 = "e" * 64

    def __call__(self, _instance_id: int, _generation: int, _directory: Path):
        raise AssertionError("caps do not start a process")


def test_sm64_capability_manifest_binds_native_artifact_when_available(
    tmp_path: Path,
) -> None:
    device = Sm64Device(
        0,
        tmp_path,
        process_factory=ArtifactBoundFactory(),
    )
    assert device.caps()["native_artifact_sha256"] == "e" * 64
