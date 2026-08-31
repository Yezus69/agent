from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from autodidact.contracts import (
    EpisodeMeta,
    Observation,
    PlaceNode,
    VerdictEvidence,
)
from autodidact.culture.scene_anchor import (
    AnchorRuntimeLineage,
    PowerOnAnchorOrigin,
)
from autodidact.culture.scene_gate import InCourseScene, verify_in_course_scene
from autodidact.orchestrator.lifecycle import CancellationToken
from autodidact.orchestrator.runtime_factory import (
    _FailureBus,
    _FIRST_COURSE_NAME,
    _FIRST_COURSE_NODE_PREFIX,
    _ActorSceneLease,
    _SceneGateService,
    _discovery_reach_event_prefix,
    _has_discovery_reach_record,
    _standing_goal,
)
from autodidact.selfplay import TierAAnchorReference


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
    def __init__(self, events: list[str] | None = None) -> None:
        self.verdicts: list[object] = []
        self.event_ids: list[str] = []
        self._events = events

    def append_verdict(self, verdict, *, event_id: str | None = None) -> None:
        if self._events is not None:
            self._events.append("ledger")
        self.verdicts.append(verdict)
        self.event_ids.append(event_id or "verdict:fixture")

    def records(self, *, kind: str) -> tuple[object, ...]:
        assert kind == "verdict"
        return tuple(
            SimpleNamespace(event_id=event_id, payload=verdict)
            for event_id, verdict in zip(self.event_ids, self.verdicts)
        )


class _Scheduler:
    def __init__(
        self,
        run_generation_id: str = "generation-current",
        *,
        reached: bool = False,
        fail_mark_once: bool = False,
        events: list[str] | None = None,
    ) -> None:
        self.run_generation_id = run_generation_id
        self.milestones: list[str] = []
        self.discovery_stall = SimpleNamespace(
            reached_at_utc="reached" if reached else None
        )
        self._fail_mark_once = fail_mark_once
        self._events = events

    def mark_discovery_reached(self, milestone: str) -> None:
        if self._events is not None:
            self._events.append("mark")
        if self._fail_mark_once:
            self._fail_mark_once = False
            raise RuntimeError("scheduler commit interrupted")
        self.milestones.append(milestone)
        self.discovery_stall.reached_at_utc = "reached"


class _Actors:
    def __init__(
        self,
        *,
        events: list[str] | None = None,
        fail_complete: bool = False,
    ) -> None:
        self._events = events
        self._fail_complete = fail_complete

    def complete_success(self, lease: _ActorSceneLease) -> EpisodeMeta:
        if self._events is not None:
            self._events.append("complete_success")
        if self._fail_complete:
            raise RuntimeError("actor reboot interrupted")
        return lease.episode_meta


class _LedgerCounter:
    def __init__(self) -> None:
        self.synchronizations = 0

    def synchronize(self) -> None:
        self.synchronizations += 1


class _Archive:
    def __init__(self, entries: tuple[object, ...] = ()) -> None:
        self._entries = entries

    def entries(self) -> tuple[object, ...]:
        return self._entries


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


def _service(
    tmp_path: Path,
    *,
    accepted: bool,
    archive_entries: tuple[object, ...] = (),
    actors: object | None = None,
    ledger: _Ledger | None = None,
    scheduler: _Scheduler | None = None,
):
    cancellation = CancellationToken()
    client = _CultureClient(accepted=accepted)
    anchors = _Anchors()
    ledger = ledger or _Ledger()
    scheduler = scheduler or _Scheduler()
    counter = _LedgerCounter()
    service = _SceneGateService(
        client=client,  # type: ignore[arg-type]
        actors=actors or object(),  # type: ignore[arg-type]
        semantic=_Semantic(),  # type: ignore[arg-type]
        anchors=anchors,  # type: ignore[arg-type]
        archive=_Archive(archive_entries),  # type: ignore[arg-type]
        ledger=ledger,  # type: ignore[arg-type]
        goal=_standing_goal(),
        scheduler=scheduler,  # type: ignore[arg-type]
        evidence_root=tmp_path,
        ledger_counter=counter,  # type: ignore[arg-type]
        cancellation=cancellation,
        failure_bus=_FailureBus(cancellation),
    )
    return service, client, anchors, ledger, scheduler, counter, cancellation


def _first_course_entry(run_generation_id: str, suffix: str) -> object:
    place = PlaceNode(
        node_id=f"{_FIRST_COURSE_NODE_PREFIX}{suffix * 24}",
        embedding=np.full((384,), 1.0 / np.sqrt(384), dtype=np.float32),
        thumb_ref=f"artifact:{suffix}",
        name=_FIRST_COURSE_NAME,
        visits=1,
    )
    meta = EpisodeMeta(
        episode_id=f"episode-{suffix}",
        source="actor",
        config_hash="sha256:scene-gate-test",
        adapter="sm64",
        speed_x=4.0,
        save_slot_origin=None,
    )
    reference = TierAAnchorReference(
        anchor_id=f"anchor_{suffix * 64}",
        manifest_ref=f"artifact:{suffix}:manifest",
        manifest_sha256=suffix * 64,
        state_sha256=("f" if suffix != "f" else "e") * 64,
        runtime_lineage=AnchorRuntimeLineage(
            run_id=run_generation_id,
            lineage_id=f"lineage-{suffix}",
            place_node=place.node_id,
            episode_meta=meta,
            origin=PowerOnAnchorOrigin(),
            observed_t_game_ms=1_000,
        ),
    )
    return SimpleNamespace(place_node=place, return_reference=reference)


def test_historical_anchor_is_novelty_memory_not_fresh_run_completion(
    tmp_path: Path,
) -> None:
    historical = _first_course_entry("generation-old", "a")
    current = _first_course_entry("generation-current", "b")

    (
        historical_only,
        historical_client,
        historical_anchors,
        historical_ledger,
        historical_scheduler,
        _counter,
        _cancellation,
    ) = _service(
        tmp_path / "historical",
        accepted=True,
        archive_entries=(historical,),
    )
    assert len(historical_only._area_embeddings) == 1
    assert not historical_only._has_first_course
    historical_only.consider_seed(  # type: ignore[arg-type]
        _SeedDevice(),
        _observation(),
        _meta(),
    )
    assert historical_client.calls == 3
    assert historical_anchors.captures == []
    assert len(historical_ledger.verdicts) == 1
    assert historical_scheduler.milestones == ["first_course"]
    assert historical_only._has_first_course
    assert _has_discovery_reach_record(
        historical_ledger,  # type: ignore[arg-type]
        "generation-current",
    )
    assert not _has_discovery_reach_record(
        historical_ledger,  # type: ignore[arg-type]
        "generation-old",
    )

    with_current = _service(
        tmp_path / "current",
        accepted=True,
        archive_entries=(historical, current),
    )[0]
    assert len(with_current._area_embeddings) == 2
    assert with_current._has_first_course


def test_seed_reach_receipt_reconciles_scheduler_commit_crash(
    tmp_path: Path,
) -> None:
    historical = _first_course_entry("generation-old", "a")
    ledger = _Ledger()
    interrupted = _Scheduler(fail_mark_once=True)
    service, *_rest, cancellation = _service(
        tmp_path / "interrupted",
        accepted=True,
        archive_entries=(historical,),
        ledger=ledger,
        scheduler=interrupted,
    )

    service.consider_seed(  # type: ignore[arg-type]
        _SeedDevice(),
        _observation(),
        _meta(),
    )

    assert cancellation.cancelled
    assert interrupted.milestones == []
    assert _has_discovery_reach_record(  # type: ignore[arg-type]
        ledger,
        "generation-current",
    )

    # Runtime startup performs this ledger-to-clock repair before constructing
    # the scene gate. The gate then consumes the reconciled scheduler receipt,
    # while the historical archive entry alone remains insufficient.
    restarted = _Scheduler()
    if _has_discovery_reach_record(  # type: ignore[arg-type]
        ledger,
        restarted.run_generation_id,
    ):
        restarted.mark_discovery_reached("first_course")
    reconciled = _service(
        tmp_path / "reconciled",
        accepted=True,
        archive_entries=(historical,),
        ledger=ledger,
        scheduler=restarted,
    )[0]
    assert reconciled._has_first_course


def test_actor_reach_receipt_precedes_episode_retirement_and_survives_failure(
    tmp_path: Path,
) -> None:
    events: list[str] = []
    actors = _Actors(events=events, fail_complete=True)
    ledger = _Ledger(events)
    scheduler = _Scheduler(events=events)
    historical = _first_course_entry("generation-old", "a")
    service, client, *_rest = _service(
        tmp_path,
        accepted=True,
        archive_entries=(historical,),
        actors=actors,
        ledger=ledger,
        scheduler=scheduler,
    )
    observation = _observation()
    result = verify_in_course_scene(client, observation)  # type: ignore[arg-type]
    lease = _ActorSceneLease(
        env_id="actor-01",
        device=object(),  # type: ignore[arg-type]
        observation=observation,
        episode_meta=_meta(),
        _owner=actors,
    )

    with pytest.raises(RuntimeError, match="actor reboot interrupted"):
        service._record_known_first_course_actor(lease, result)

    assert events == ["ledger", "mark", "complete_success"]
    assert scheduler.milestones == ["first_course"]
    assert _has_discovery_reach_record(  # type: ignore[arg-type]
        ledger,
        "generation-current",
    )


def test_discovery_reconciliation_rejects_forged_or_malformed_verdicts(
    tmp_path: Path,
) -> None:
    historical = _first_course_entry("generation-old", "a")
    valid_ledger = _Ledger()
    service = _service(
        tmp_path,
        accepted=True,
        archive_entries=(historical,),
        ledger=valid_ledger,
    )[0]
    service.consider_seed(  # type: ignore[arg-type]
        _SeedDevice(),
        _observation(),
        _meta(),
    )
    valid = valid_ledger.verdicts[0]
    valid_event_id = valid_ledger.event_ids[0]
    exact_prefix = _discovery_reach_event_prefix("generation-current")

    malformed_evidence = valid.model_copy(
        update={
            "evidence": (
                VerdictEvidence(
                    t_ms=12_345,
                    note=(
                        "scene-gate quorum 3/3; frame=sha256:"
                        f"{'a' * 64}; gate=sha256:{'b' * 64}; "
                        f"uri=file:///evidence/{'c' * 64}.scene-gate.json"
                    ),
                ),
            )
        }
    )
    cases = (
        (
            valid.model_copy(update={"goal_id": "unrelated.goal"}),
            valid_event_id,
        ),
        (valid, exact_prefix + ("0" * 64)),
        (malformed_evidence, valid_event_id),
    )
    for verdict, event_id in cases:
        candidate = _Ledger()
        candidate.verdicts.append(verdict)
        candidate.event_ids.append(event_id)
        assert not _has_discovery_reach_record(  # type: ignore[arg-type]
            candidate,
            "generation-current",
        )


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
