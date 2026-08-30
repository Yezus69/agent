from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from autodidact.contracts import EpisodeMeta
from autodidact.culture.hud_fixture import DEFAULT_BOOT_RECORD
from autodidact.culture.scene_anchor import (
    AnchorRuntimeLineage,
    PowerOnAnchorOrigin,
)
from autodidact.memory import Ledger
from autodidact.orchestrator.boot import BootRecordReplayer, load_boot_record
from autodidact.orchestrator.hud_measurement import (
    HudMeasurementError,
    RuntimeHudMeasurementService,
)
from autodidact.selfplay import FrontierArchive, TierAAnchorReference


class _Verifier:
    def __init__(self, verifier_id: str, config_sha256: str) -> None:
        self.verifier_id = verifier_id
        self.config_sha256 = config_sha256

    def __call__(self, _observation: object) -> bool:
        return True


def _boot_replayer() -> BootRecordReplayer:
    loaded = load_boot_record(DEFAULT_BOOT_RECORD)
    assert loaded.terminal_evidence is not None
    report = loaded.terminal_evidence.report
    return BootRecordReplayer(
        loaded,
        _Verifier(
            report.terminal_verifier_id,
            report.terminal_verifier_config_sha256,
        ),
    )


def _reference(tmp_path: Path) -> TierAAnchorReference:
    anchor_id = "anchor_" + "a" * 64
    episode_meta = EpisodeMeta(
        episode_id="episode-wp04",
        source="actor",
        config_hash="sha256:" + "b" * 64,
        adapter="sm64",
        speed_x=1.0,
        save_slot_origin=None,
    )
    lineage = AnchorRuntimeLineage(
        run_id="run-wp04",
        lineage_id="lineage-wp04",
        place_node="sm64.first_course.test",
        episode_meta=episode_meta,
        origin=PowerOnAnchorOrigin(),
        observed_t_game_ms=12_000,
    )
    return TierAAnchorReference(
        anchor_id=anchor_id,
        manifest_ref=str(tmp_path / "earned-anchor" / "anchor.json"),
        manifest_sha256="c" * 64,
        state_sha256="d" * 64,
        runtime_lineage=lineage,
    )


def test_measurement_forwards_certified_boot_and_revalidates_success_receipt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    boot = _boot_replayer()
    reference = _reference(tmp_path)
    generated: dict[str, object] = {}

    def generator(destination: Path, **kwargs: object) -> Path:
        destination.mkdir(parents=True)
        manifest_path = destination / "manifest.json"
        manifest_path.write_bytes(b"fixture-manifest-v1")
        generated.update(kwargs)
        return manifest_path

    loader_calls: list[Path] = []

    def load_fixture(path: str | Path) -> object:
        resolved = Path(path).resolve()
        loader_calls.append(resolved)
        return SimpleNamespace(
            manifest_path=resolved,
            manifest=SimpleNamespace(anchor_id=reference.anchor_id),
        )

    monkeypatch.setattr(
        "autodidact.orchestrator.hud_measurement.load_hud_fixture",
        load_fixture,
    )
    with (
        FrontierArchive(tmp_path / "frontier.sqlite") as archive,
        Ledger(tmp_path / "ledger.sqlite") as ledger,
    ):
        service = RuntimeHudMeasurementService(
            archive,
            ledger,
            output_root=tmp_path / "wp04",
            eligible=lambda _entry: True,
            client=object(),
            boot_replayer=boot,
            speed_x=1.0,
            runtime_cancelled=lambda: False,
            generator=generator,
        )

        service._measure(reference)

        assert generated["boot_replayer"] is boot
        event_id = service._success_event_id(reference.anchor_id)
        receipt = ledger.get(event_id)
        assert receipt is not None
        service._validate_success(reference, receipt.payload)
        assert len(loader_calls) == 2

        manifest_path = tmp_path / "wp04" / reference.anchor_id / "manifest.json"
        manifest_path.write_bytes(b"fixture-manifest-tampered")
        with pytest.raises(HudMeasurementError, match="no longer matches"):
            service._validate_success(reference, receipt.payload)


def test_failure_evidence_refuses_content_address_corruption(tmp_path: Path) -> None:
    boot = _boot_replayer()
    reference = _reference(tmp_path)
    with (
        FrontierArchive(tmp_path / "frontier.sqlite") as archive,
        Ledger(tmp_path / "ledger.sqlite") as ledger,
    ):
        service = RuntimeHudMeasurementService(
            archive,
            ledger,
            output_root=tmp_path / "wp04",
            eligible=lambda _entry: True,
            client=object(),
            boot_replayer=boot,
            speed_x=1.0,
            runtime_cancelled=lambda: False,
        )
        error = RuntimeError("bounded fixture failure")

        service._record_failure(reference, error)

        evidence = tuple((tmp_path / "wp04" / "failures").glob("*.json"))
        assert len(evidence) == 1
        evidence[0].write_bytes(b"corrupt")
        with pytest.raises(HudMeasurementError, match="evidence is corrupt"):
            service._record_failure(reference, error)
