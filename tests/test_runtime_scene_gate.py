from __future__ import annotations

from pathlib import Path

import numpy as np

from autodidact.contracts import EpisodeMeta, Observation
from autodidact.culture.scene_gate import InCourseScene
from autodidact.orchestrator.lifecycle import CancellationToken
from autodidact.orchestrator.runtime_factory import (
    _FailureBus,
    _SceneGateService,
    _standing_goal,
)


class _CultureClient:
    def __init__(self, *, accepted: bool) -> None:
        self.accepted = accepted
        self.calls = 0

    def complete_model(self, _images, _prompt, response_model, **_kwargs):
        assert response_model is InCourseScene
        self.calls += 1
        return InCourseScene(
            mario_visible=self.accepted,
            gameplay_hud_visible=self.accepted,
            playable_course_world_visible=self.accepted,
            course_landmark_visible=self.accepted,
            blocking_overlay_visible=False,
            castle_or_menu_visible=not self.accepted,
            in_course=self.accepted,
            visible_evidence=(
                "Mario, HUD, course terrain, and a course landmark are visible."
                if self.accepted
                else "The castle or menu is still visible."
            ),
        )


class _Semantic:
    def encode_places(self, frames: np.ndarray) -> np.ndarray:
        assert frames.shape == (1, 360, 640, 3)
        value = np.full((1, 384), 1.0 / np.sqrt(384), dtype=np.float32)
        return value


class _Anchors:
    def __init__(self) -> None:
        self.captures: list[tuple[object, object, int]] = []

    def capture_first(self, place, device, *, observed_t_game_ms: int):
        self.captures.append((place, device, observed_t_game_ms))


class _Ledger:
    def __init__(self) -> None:
        self.verdicts: list[object] = []

    def append_verdict(self, verdict) -> None:
        self.verdicts.append(verdict)


class _Scheduler:
    def __init__(self) -> None:
        self.milestones: list[str] = []

    def mark_discovery_reached(self, milestone: str) -> None:
        self.milestones.append(milestone)


class _LedgerCounter:
    def __init__(self) -> None:
        self.synchronizations = 0

    def synchronize(self) -> None:
        self.synchronizations += 1


class _Archive:
    def entries(self) -> tuple[object, ...]:
        return ()


class _SeedDevice:
    def __init__(self, instance_id: int = 11) -> None:
        self.instance_id = instance_id


def _observation() -> Observation:
    low = np.zeros((90, 160, 3), dtype=np.uint8)
    high = np.zeros((360, 640, 3), dtype=np.uint8)
    high[40:320, 80:560] = (20, 140, 60)
    high[100:180, 250:330] = (220, 30, 20)
    return Observation(
        frame_u8=low,
        frame_hi_u8=high,
        audio_i16=None,
        t_game_ms=12_345,
    )


def _meta() -> EpisodeMeta:
    return EpisodeMeta.model_validate(
        {
            "episode_id": "seed-episode-1",
            "source": "director_seed",
            "config_hash": "sha256:scene-gate-test",
            "adapter": "sm64",
            "speed_x": 4.0,
            "save_slot_origin": None,
        }
    )


def _service(tmp_path: Path, *, accepted: bool):
    cancellation = CancellationToken()
    client = _CultureClient(accepted=accepted)
    anchors = _Anchors()
    ledger = _Ledger()
    scheduler = _Scheduler()
    counter = _LedgerCounter()
    service = _SceneGateService(
        client=client,  # type: ignore[arg-type]
        actors=object(),  # type: ignore[arg-type]
        semantic=_Semantic(),  # type: ignore[arg-type]
        anchors=anchors,  # type: ignore[arg-type]
        archive=_Archive(),  # type: ignore[arg-type]
        ledger=ledger,  # type: ignore[arg-type]
        goal=_standing_goal(),
        scheduler=scheduler,  # type: ignore[arg-type]
        evidence_root=tmp_path,
        ledger_counter=counter,  # type: ignore[arg-type]
        cancellation=cancellation,
        failure_bus=_FailureBus(cancellation),
    )
    return service, client, anchors, ledger, scheduler, counter, cancellation


def test_seed_scene_gate_mints_anchor_and_agent_verdict(tmp_path: Path) -> None:
    (
        service,
        client,
        anchors,
        ledger,
        scheduler,
        counter,
        cancellation,
    ) = _service(tmp_path, accepted=True)
    device = _SeedDevice()

    service.consider_seed(device, _observation(), _meta())  # type: ignore[arg-type]

    assert client.calls == 3
    assert len(anchors.captures) == 1
    place, captured_device, observed_ms = anchors.captures[0]
    assert captured_device is device
    assert observed_ms == 12_345
    assert place.name == "First agent-reached playable course"
    assert len(ledger.verdicts) == 1
    verdict = ledger.verdicts[0]
    assert verdict.episode_id == "seed-episode-1"
    assert verdict.source == "vlm"
    assert verdict.result == "achieved"
    assert scheduler.milestones == ["first_course"]
    assert counter.synchronizations == 1
    assert not cancellation.cancelled
    assert len(tuple(tmp_path.glob("*.rgb"))) == 1
    assert len(tuple(tmp_path.glob("*.scene-gate.json"))) == 1

    # A second real device observing the same semantic area is rejected before
    # another VLM quorum or state publication. The service remains live for a
    # future embedding-novel area.
    service.consider_seed(  # type: ignore[arg-type]
        _SeedDevice(10),
        _observation(),
        _meta(),
    )
    assert client.calls == 3
    assert len(anchors.captures) == 1
    assert len(ledger.verdicts) == 1


def test_seed_scene_gate_throttles_rejected_frame_rechecks(tmp_path: Path) -> None:
    service, client, anchors, ledger, scheduler, counter, cancellation = _service(
        tmp_path,
        accepted=False,
    )
    device = _SeedDevice()

    service.consider_seed(device, _observation(), _meta())  # type: ignore[arg-type]
    service.consider_seed(device, _observation(), _meta())  # type: ignore[arg-type]

    assert client.calls == 3
    assert anchors.captures == []
    assert ledger.verdicts == []
    assert scheduler.milestones == []
    assert counter.synchronizations == 0
    assert not cancellation.cancelled
