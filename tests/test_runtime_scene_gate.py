from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from autodidact.contracts import (
    EpisodeMeta,
    Observation,
    PlaceNode,
    VerdictEvidence,
)
from autodidact.culture.scene_anchor import (
    AnchorRuntimeLineage,
    LoadedSceneAnchor,
    PowerOnAnchorOrigin,
    SceneAnchorCandidateRejected,
    SceneAnchorError,
)
from autodidact.culture.scene_gate import InCourseScene, verify_in_course_scene
from autodidact.device.sm64.adapter import _act_frame as _sm64_act_frame
from autodidact.memory import EvidenceRef, Ledger, SeedSessionRecord
from autodidact.orchestrator.lifecycle import CancellationToken
from autodidact.orchestrator.runtime_factory import (
    _FailureBus,
    _AGENT_AREA_NAME,
    _AGENT_AREA_NODE_PREFIX,
    _FIRST_COURSE_GOAL_ID,
    _FIRST_COURSE_NAME,
    _FIRST_COURSE_NODE_PREFIX,
    _ActorSceneLease,
    _SceneGateService,
    RuntimeIntegrationError,
    _append_seed_scene_replay_audit,
    _append_anchor_backed_scene_verdict,
    _complete_terminal_replay_proof,
    _discovery_reach_event_prefix,
    _discovery_reach_records,
    _has_discovery_reach_record,
    _has_generic_scene_success_record,
    _has_seed_scene_replay_audit,
    _reconcile_current_generation_anchor_verdicts,
    _reconcile_discovery_clock_authority,
    _restored_neutral_ticks,
    _standing_goal,
)
from autodidact.selfplay import TierAAnchorReference
from autodidact.worldmodel.replay import ReplayStore
from autodidact.worldmodel.sequences import (
    AUDIT_FRAME_ARRAY,
    CONTINUE_ARRAY,
    GAME_TIME_MS_ARRAY,
    IS_FIRST_ARRAY,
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
    def __init__(self, root: Path) -> None:
        self.root = root
        self.captures: list[tuple[object, object, int]] = []
        self.loaded: dict[int, LoadedSceneAnchor] = {}

    def capture_first(self, place, device, *, observed_t_game_ms: int):
        self.captures.append((place, device, observed_t_game_ms))
        observation = device.read()
        assert observation.frame_hi_u8 is not None
        capture_root = self.root / f"fixture-anchor-{len(self.captures)}"
        capture_root.mkdir(parents=True, exist_ok=True)
        scene_path = capture_root / "scene.png"
        Image.fromarray(observation.frame_hi_u8, mode="RGB").save(
            scene_path,
            format="PNG",
        )
        state_path = capture_root / "state.bin"
        state_path.write_bytes(b"fixture state")
        manifest_path = capture_root / "anchor.json"
        manifest_path.write_bytes(b"fixture manifest")
        vote = InCourseScene(
            mario_visible=True,
            gameplay_hud_visible=True,
            playable_course_world_visible=True,
            course_landmark_visible=True,
            blocking_overlay_visible=False,
            castle_or_menu_visible=False,
            in_course=True,
            visible_evidence=(
                "Mario, HUD, course terrain, and a course landmark are visible."
            ),
        )
        gate = SimpleNamespace(
            accepted=True,
            samples=3,
            required=2,
            votes=(vote, vote, vote),
            invalid_samples=0,
        )
        entry = SimpleNamespace(fixture_id=len(self.captures))
        self.loaded[id(entry)] = LoadedSceneAnchor(
            manifest_path=manifest_path,
            manifest_sha256="a" * 64,
            manifest=SimpleNamespace(
                scene_image="scene.png",
                scene_image_sha256=hashlib.sha256(scene_path.read_bytes()).hexdigest(),
                t_game_ms=observation.t_game_ms,
                gates=(gate, gate, gate),
            ),  # type: ignore[arg-type]
            state_path=state_path,
            scene_image_path=scene_path,
        )
        return entry

    def load_earned(self, entry: object) -> LoadedSceneAnchor:
        return self.loaded[id(entry)]


class _RecoveryAnchors:
    def __init__(self, loaded: object) -> None:
        self.loaded = loaded
        self.calls: list[object] = []

    def load_earned(self, entry: object) -> object:
        self.calls.append(entry)
        return self.loaded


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
        self.rearmed_milestones: list[str] = []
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

    def rearm_discovery_stall(self, milestone: str) -> None:
        self.rearmed_milestones.append(milestone)
        self.discovery_stall.reached_at_utc = None


class _Actors:
    def __init__(
        self,
        *,
        events: list[str] | None = None,
        fail_retire: bool = False,
        fail_restart: bool = False,
    ) -> None:
        self._events = events
        self._fail_retire = fail_retire
        self._fail_restart = fail_restart

    def retire_success(self, lease: _ActorSceneLease) -> object:
        if self._events is not None:
            self._events.append("retire_success")
        if self._fail_retire:
            raise RuntimeError("actor retirement interrupted")
        return SimpleNamespace(episode_meta=lease.episode_meta)

    def reconcile_anchor_capture(
        self,
        lease: _ActorSceneLease,
        observation: Observation,
    ) -> _ActorSceneLease:
        return replace(lease, observation=observation)

    def restart_after_success(self, _retired: object) -> bool:
        if self._events is not None:
            self._events.append("restart_after_success")
        if self._fail_restart:
            raise RuntimeError("actor reboot interrupted")
        return True


class _SingleSceneActors(_Actors):
    def __init__(self, lease: _ActorSceneLease) -> None:
        super().__init__()
        self._lease = lease
        self._stop = lambda: None

    def bind_stop(self, stop) -> None:
        self._stop = stop

    def scene_candidates(self) -> tuple[object, ...]:
        # Let one already-selected candidate finish, then end the synchronous
        # service loop without relying on timing or a background thread.
        self._stop()
        return (object(),)

    @contextmanager
    def lease_scene(self, _candidate):
        yield self._lease

    def refresh_scene_keyframe(self, lease: _ActorSceneLease) -> _ActorSceneLease:
        return lease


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
    def __init__(
        self,
        instance_id: int = 11,
        observation: Observation | None = None,
    ) -> None:
        self.instance_id = instance_id
        self._observation = observation or _observation()

    def read(self) -> Observation:
        return self._observation

    def refresh_scene_keyframe(self) -> Observation:
        return self._observation

    def mark_scene_anchor_published(self) -> None:
        return None

    def prepare_scene_success(
        self,
        _observation: Observation,
        _episode_meta: EpisodeMeta,
        finalize,
    ) -> None:
        finalize()


def _observation() -> Observation:
    high = np.zeros((360, 640, 3), dtype=np.uint8)
    high[40:320, 80:560] = (20, 140, 60)
    high[100:180, 250:330] = (220, 30, 20)
    return Observation(
        frame_u8=_sm64_act_frame(high),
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
    anchors = _Anchors(tmp_path)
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


def _first_course_entry(
    run_generation_id: str,
    suffix: str,
    *,
    source: str = "actor",
) -> object:
    place = PlaceNode(
        node_id=f"{_FIRST_COURSE_NODE_PREFIX}{suffix * 24}",
        embedding=np.full((384,), 1.0 / np.sqrt(384), dtype=np.float32),
        thumb_ref=f"artifact:{suffix}",
        name=_FIRST_COURSE_NAME,
        visits=1,
    )
    meta = EpisodeMeta(
        episode_id=f"episode-{suffix}",
        source=source,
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


def _recovery_entry(
    root: Path,
    *,
    source: str = "actor",
    suffix: str = "b",
    agent_area: bool = False,
) -> object:
    entry = _first_course_entry("generation-current", suffix, source=source)
    reference = entry.return_reference
    assert isinstance(reference, TierAAnchorReference)
    observation = _observation()
    assert observation.frame_hi_u8 is not None
    payload = observation.frame_hi_u8.tobytes(order="C")
    digest = hashlib.sha256(payload).hexdigest()
    root.mkdir(parents=True, exist_ok=True)
    frame_path = root / f"{digest}.rgb"
    frame_path.write_bytes(payload)
    place = entry.place_node.model_copy(
        update={
            "node_id": (
                f"{_AGENT_AREA_NODE_PREFIX if agent_area else _FIRST_COURSE_NODE_PREFIX}"
                f"{digest[:24]}"
            ),
            "thumb_ref": frame_path.as_uri(),
            "name": _AGENT_AREA_NAME if agent_area else _FIRST_COURSE_NAME,
        }
    )
    lineage = reference.runtime_lineage.model_copy(
        update={
            "place_node": place.node_id,
            "observed_t_game_ms": observation.t_game_ms,
        }
    )
    return SimpleNamespace(
        place_node=place,
        return_reference=replace(
            reference,
            runtime_lineage=lineage,
        ),
    )


def _loaded_recovery_anchor(
    root: Path,
    entry: object,
    gate: object,
    *,
    directory_name: str = "checked-anchor",
) -> tuple[LoadedSceneAnchor, bytes, str]:
    reference = entry.return_reference
    assert isinstance(reference, TierAAnchorReference)
    anchor_root = root / directory_name
    anchor_root.mkdir(parents=True)
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    frame[30:330, 60:580] = (17, 113, 211)
    frame[100:220, 240:400] = (223, 47, 19)
    scene_path = anchor_root / "scene.png"
    Image.fromarray(frame, mode="RGB").save(scene_path, format="PNG")
    encoded_digest = hashlib.sha256(scene_path.read_bytes()).hexdigest()
    manifest_path = anchor_root / "anchor.json"
    manifest_path.write_bytes(b"checked by fixture\n")
    state_path = anchor_root / "state.bin"
    state_path.write_bytes(b"opaque checked state")
    loaded = LoadedSceneAnchor(
        manifest_path=manifest_path,
        manifest_sha256="e" * 64,
        manifest=SimpleNamespace(
            anchor_id=reference.anchor_id,
            lineage=reference.runtime_lineage,
            gates=(gate, gate, gate),
            scene_image="scene.png",
            scene_image_sha256=encoded_digest,
            t_game_ms=12_500,
        ),  # type: ignore[arg-type]
        state_path=state_path,
        scene_image_path=scene_path,
    )
    return loaded, frame.tobytes(order="C"), encoded_digest


def _anchor_episode_replay(
    root: Path,
    entry: object,
    *,
    terminal: bool,
    final_t_game_ms: int | None = None,
    final_audit_frame: np.ndarray | None = None,
    game_time_dtype: object = np.int64,
    goal_id: str = _FIRST_COURSE_GOAL_ID,
) -> ReplayStore:
    reference = entry.return_reference
    assert isinstance(reference, TierAAnchorReference)
    node_id = entry.place_node.node_id
    prefix = (
        _FIRST_COURSE_NODE_PREFIX
        if node_id.startswith(_FIRST_COURSE_NODE_PREFIX)
        else _AGENT_AREA_NODE_PREFIX
    )
    frame_digest = node_id.removeprefix(prefix)
    matches = tuple(root.glob(f"{frame_digest}*.rgb"))
    assert len(matches) == 1
    restored_scene = root / "checked-anchor" / "scene.png"
    if restored_scene.is_file():
        try:
            with Image.open(restored_scene) as image:
                expected_frame = np.asarray(image.convert("RGB"), dtype=np.uint8)
            default_time = 12_500
        except OSError:
            expected_frame = np.frombuffer(
                matches[0].read_bytes(),
                dtype=np.uint8,
            ).reshape(360, 640, 3)
            default_time = reference.runtime_lineage.observed_t_game_ms
    else:
        expected_frame = np.frombuffer(
            matches[0].read_bytes(),
            dtype=np.uint8,
        ).reshape(360, 640, 3)
        default_time = reference.runtime_lineage.observed_t_game_ms
    expected_audit = _sm64_act_frame(expected_frame)
    selected_audit = (
        expected_audit
        if final_audit_frame is None
        else np.asarray(final_audit_frame, dtype=np.uint8)
    )
    selected_time = default_time if final_t_game_ms is None else final_t_game_ms
    replay = ReplayStore(root / "replay", shard_steps=4)
    replay.write_shard(
        "anchored-episode-part-00000000",
        {
            AUDIT_FRAME_ARRAY: np.stack(
                (np.zeros_like(expected_audit), selected_audit),
            ),
            IS_FIRST_ARRAY: np.array([True, False], dtype=np.bool_),
            CONTINUE_ARRAY: np.array(
                [1.0, 0.0 if terminal else 1.0],
                dtype=np.float32,
            ),
            GAME_TIME_MS_ARRAY: np.array(
                [1_000, selected_time],
                dtype=game_time_dtype,
            ),
        },
        reference.runtime_lineage.episode_meta,
        goal_id=goal_id,
    )
    return replay


def test_anchor_restore_interval_is_one_canonical_actor_action() -> None:
    before = _observation()
    canonical = before.model_copy(update={"t_game_ms": before.t_game_ms + 133})
    one_tick = before.model_copy(update={"t_game_ms": before.t_game_ms + 33})

    assert _restored_neutral_ticks(before, canonical) == 4
    with pytest.raises(RuntimeIntegrationError, match="canonical actor action"):
        _restored_neutral_ticks(before, one_tick)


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
    assert with_current._has_first_course_anchor
    assert not with_current._has_first_course


def test_current_anchor_without_receipt_does_not_disarm_discovery_clock(
    tmp_path: Path,
) -> None:
    current = _first_course_entry("generation-current", "b")
    service, _client, _anchors, _ledger, scheduler, _counter, _cancellation = _service(
        tmp_path,
        accepted=True,
        archive_entries=(current,),
    )
    service._run = lambda: None  # type: ignore[method-assign]

    service.start()
    service.stop()

    assert service._has_first_course_anchor
    assert not service._has_first_course
    assert scheduler.milestones == []
    assert scheduler.discovery_stall.reached_at_utc is None


def test_pending_discovery_capture_retains_first_course_node_identity(
    tmp_path: Path,
) -> None:
    current = _first_course_entry("generation-current", "b")
    service, client, anchors, _ledger, _scheduler, _counter, _cancellation = _service(
        tmp_path,
        accepted=True,
        archive_entries=(current,),
    )
    observation = _observation()
    result = verify_in_course_scene(client, observation)  # type: ignore[arg-type]
    novel = np.zeros((384,), dtype=np.float32)
    novel[0] = 1.0

    published = service._publish_anchor(
        _SeedDevice(observation=observation),
        observation,
        result,
        novel,
    )

    assert published.first_course
    place = anchors.captures[0][0]
    assert place.node_id.startswith(_FIRST_COURSE_NODE_PREFIX)
    assert place.name == _FIRST_COURSE_NAME


def test_discovery_clock_rearms_when_reached_state_has_no_exact_authority(
    tmp_path: Path,
) -> None:
    scheduler = _Scheduler(reached=True)

    assert not _reconcile_discovery_clock_authority(
        _Ledger(),  # type: ignore[arg-type]
        scheduler,  # type: ignore[arg-type]
        evidence_root=tmp_path,
    )
    assert scheduler.rearmed_milestones == ["first_course"]
    assert scheduler.discovery_stall.reached_at_utc is None

    # Startup reconciliation can repeat after another crash without granting
    # a fresh deadline or inventing a completion.
    assert not _reconcile_discovery_clock_authority(
        _Ledger(),  # type: ignore[arg-type]
        scheduler,  # type: ignore[arg-type]
        evidence_root=tmp_path,
    )
    assert scheduler.rearmed_milestones == ["first_course"]


def test_discovery_clock_preserves_only_reach_with_intact_exact_evidence(
    tmp_path: Path,
) -> None:
    service, _client, _anchors, ledger, scheduler, _counter, _cancellation = _service(
        tmp_path, accepted=True
    )
    service.consider_seed(  # type: ignore[arg-type]
        _SeedDevice(),
        _observation(),
        _meta(),
    )
    assert scheduler.discovery_stall.reached_at_utc == "reached"

    assert _reconcile_discovery_clock_authority(
        ledger,  # type: ignore[arg-type]
        scheduler,  # type: ignore[arg-type]
        evidence_root=tmp_path,
    )
    assert scheduler.rearmed_milestones == []
    assert scheduler.discovery_stall.reached_at_utc == "reached"

    # A syntactically valid ledger row is insufficient after its exact
    # content-addressed frame disappears.
    next(tmp_path.glob("*.rgb")).unlink()
    assert not _reconcile_discovery_clock_authority(
        ledger,  # type: ignore[arg-type]
        scheduler,  # type: ignore[arg-type]
        evidence_root=tmp_path,
    )
    assert scheduler.rearmed_milestones == ["first_course"]
    assert scheduler.discovery_stall.reached_at_utc is None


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


def test_actor_reach_retirement_precedes_receipt_and_reboot_failure_is_durable(
    tmp_path: Path,
) -> None:
    events: list[str] = []
    actors = _Actors(events=events, fail_restart=True)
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
        device=_SeedDevice(observation=observation),  # type: ignore[arg-type]
        observation=observation,
        episode_meta=_meta(),
        _owner=actors,
    )

    with pytest.raises(RuntimeError, match="actor reboot interrupted"):
        service._record_known_first_course_actor(lease, result)

    assert events == [
        "retire_success",
        "ledger",
        "mark",
        "restart_after_success",
    ]
    assert scheduler.milestones == ["first_course"]
    assert _has_discovery_reach_record(  # type: ignore[arg-type]
        ledger,
        "generation-current",
    )


def test_novel_actor_anchor_and_retirement_precede_durable_receipt(
    tmp_path: Path,
) -> None:
    events: list[str] = []
    actors = _Actors(events=events, fail_restart=True)
    ledger = _Ledger(events)
    scheduler = _Scheduler(events=events)
    service, client, *_rest = _service(
        tmp_path,
        accepted=True,
        actors=actors,
        ledger=ledger,
        scheduler=scheduler,
    )

    capture = service._anchors.capture_first

    def capture_with_event(*args, **kwargs):
        events.append("anchor")
        return capture(*args, **kwargs)

    service._anchors.capture_first = capture_with_event  # type: ignore[method-assign]
    observation = _observation()
    result = verify_in_course_scene(client, observation)  # type: ignore[arg-type]
    lease = _ActorSceneLease(
        env_id="actor-01",
        device=_SeedDevice(observation=observation),  # type: ignore[arg-type]
        observation=observation,
        episode_meta=_meta(),
        _owner=actors,
    )
    embedding = np.full((384,), 1.0 / np.sqrt(384), dtype=np.float32)

    with pytest.raises(RuntimeError, match="actor reboot interrupted"):
        service._capture_actor(lease, result, embedding)

    assert events == [
        "anchor",
        "retire_success",
        "ledger",
        "mark",
        "restart_after_success",
    ]
    assert _has_discovery_reach_record(  # type: ignore[arg-type]
        ledger,
        "generation-current",
    )


def test_novel_actor_retirement_failure_never_publishes_a_verdict(
    tmp_path: Path,
) -> None:
    events: list[str] = []
    actors = _Actors(events=events, fail_retire=True)
    ledger = _Ledger(events)
    scheduler = _Scheduler(events=events)
    service, client, *_rest = _service(
        tmp_path,
        accepted=True,
        actors=actors,
        ledger=ledger,
        scheduler=scheduler,
    )

    capture = service._anchors.capture_first

    def capture_with_event(*args, **kwargs):
        events.append("anchor")
        return capture(*args, **kwargs)

    service._anchors.capture_first = capture_with_event  # type: ignore[method-assign]
    observation = _observation()
    result = verify_in_course_scene(client, observation)  # type: ignore[arg-type]
    lease = _ActorSceneLease(
        env_id="actor-01",
        device=_SeedDevice(observation=observation),  # type: ignore[arg-type]
        observation=observation,
        episode_meta=_meta(),
        _owner=actors,
    )
    embedding = np.full((384,), 1.0 / np.sqrt(384), dtype=np.float32)

    with pytest.raises(RuntimeError, match="actor retirement interrupted"):
        service._capture_actor(lease, result, embedding)

    assert events == ["anchor", "retire_success"]
    assert ledger.verdicts == []
    assert scheduler.milestones == []


def test_actor_verdict_failure_never_reboots_the_retired_episode(
    tmp_path: Path,
) -> None:
    events: list[str] = []
    actors = _Actors(events=events)

    class _FailingLedger(_Ledger):
        def append_verdict(self, verdict, *, event_id: str | None = None) -> None:
            events.append("ledger")
            raise RuntimeError("ledger commit interrupted")

    ledger = _FailingLedger()
    service, client, *_rest = _service(
        tmp_path,
        accepted=True,
        actors=actors,
        ledger=ledger,
    )
    observation = _observation()
    result = verify_in_course_scene(client, observation)  # type: ignore[arg-type]
    lease = _ActorSceneLease(
        env_id="actor-01",
        device=_SeedDevice(observation=observation),  # type: ignore[arg-type]
        observation=observation,
        episode_meta=_meta(),
        _owner=actors,
    )

    with pytest.raises(RuntimeError, match="ledger commit interrupted"):
        service._record_known_first_course_actor(lease, result)

    assert events == ["retire_success", "ledger"]
    assert ledger.verdicts == []


def test_post_verdict_reboot_cancellation_is_not_failure_latched(
    tmp_path: Path,
) -> None:
    events: list[str] = []
    ledger = _Ledger(events)
    scheduler = _Scheduler(events=events)
    cancellation = CancellationToken()

    class _CancellingActors(_Actors):
        def restart_after_success(self, retired: object) -> bool:
            events.append("restart_after_success")
            cancellation.cancel()
            return False

    actors = _CancellingActors(events=events)
    service, client, *_rest = _service(
        tmp_path,
        accepted=True,
        actors=actors,
        ledger=ledger,
        scheduler=scheduler,
    )
    # Exercise the exact cancellation token owned by this service/failure bus.
    cancellation = service._cancellation

    capture = service._anchors.capture_first

    def capture_with_event(*args, **kwargs):
        events.append("anchor")
        return capture(*args, **kwargs)

    service._anchors.capture_first = capture_with_event  # type: ignore[method-assign]
    observation = _observation()
    result = verify_in_course_scene(client, observation)  # type: ignore[arg-type]
    lease = _ActorSceneLease(
        env_id="actor-01",
        device=_SeedDevice(observation=observation),  # type: ignore[arg-type]
        observation=observation,
        episode_meta=_meta(),
        _owner=actors,
    )
    embedding = np.full((384,), 1.0 / np.sqrt(384), dtype=np.float32)

    service._capture_actor(lease, result, embedding)

    assert events == [
        "anchor",
        "retire_success",
        "ledger",
        "mark",
        "restart_after_success",
    ]
    assert cancellation.cancelled
    assert service._failure_bus.failure is None
    assert len(ledger.verdicts) == 1


def test_cancellation_during_replay_retirement_publishes_no_verdict(
    tmp_path: Path,
) -> None:
    events: list[str] = []
    ledger = _Ledger(events)

    class _CancelledRetirementActors(_Actors):
        def retire_success(self, _lease: _ActorSceneLease) -> None:
            events.append("retire_success")
            return None

        def restart_after_success(self, _retired: object) -> bool:
            raise AssertionError("cancelled retirement must not reboot")

    actors = _CancelledRetirementActors(events=events)
    service, client, *_rest = _service(
        tmp_path,
        accepted=True,
        actors=actors,
        ledger=ledger,
    )

    capture = service._anchors.capture_first

    def capture_with_event(*args, **kwargs):
        events.append("anchor")
        return capture(*args, **kwargs)

    service._anchors.capture_first = capture_with_event  # type: ignore[method-assign]
    observation = _observation()
    result = verify_in_course_scene(client, observation)  # type: ignore[arg-type]
    lease = _ActorSceneLease(
        env_id="actor-01",
        device=_SeedDevice(observation=observation),  # type: ignore[arg-type]
        observation=observation,
        episode_meta=_meta(),
        _owner=actors,
    )
    embedding = np.full((384,), 1.0 / np.sqrt(384), dtype=np.float32)

    service._capture_actor(lease, result, embedding)

    assert events == ["anchor", "retire_success"]
    assert ledger.verdicts == []
    assert service._failure_bus.failure is None


def test_checked_current_anchor_recovers_missing_discovery_verdict(
    tmp_path: Path,
) -> None:
    entry = _recovery_entry(tmp_path)
    reference = entry.return_reference
    assert isinstance(reference, TierAAnchorReference)
    client = _CultureClient(accepted=True)
    result = verify_in_course_scene(client, _observation())  # type: ignore[arg-type]
    gate = SimpleNamespace(
        accepted=result.accepted,
        samples=result.samples,
        required=result.required,
        votes=result.votes,
        invalid_samples=result.invalid_samples,
    )
    loaded, raw_frame, png_digest = _loaded_recovery_anchor(
        tmp_path,
        entry,
        gate,
    )
    anchors = _RecoveryAnchors(loaded)
    archive = _Archive((entry,))
    ledger = _Ledger()
    replay = _anchor_episode_replay(tmp_path, entry, terminal=True)

    recovered = _reconcile_current_generation_anchor_verdicts(
        anchors,  # type: ignore[arg-type]
        archive,  # type: ignore[arg-type]
        ledger,  # type: ignore[arg-type]
        replay,
        run_generation_id="generation-current",
        evidence_root=tmp_path,
    )

    assert recovered == 1
    assert anchors.calls == [entry]
    assert len(ledger.verdicts) == 1
    assert (
        ledger.verdicts[0].episode_id
        == reference.runtime_lineage.episode_meta.episode_id
    )
    raw_digest = hashlib.sha256(raw_frame).hexdigest()
    assert raw_digest != png_digest
    assert (tmp_path / f"{raw_digest}.rgb").read_bytes() == raw_frame
    assert f"frame=sha256:{raw_digest}" in ledger.verdicts[0].evidence[0].note
    assert f"frame=sha256:{png_digest}" not in ledger.verdicts[0].evidence[0].note
    assert _has_discovery_reach_record(  # type: ignore[arg-type]
        ledger,
        "generation-current",
        evidence_root=tmp_path,
    )
    assert len(tuple(tmp_path.glob("*.scene-gate.json"))) == 1
    assert len(tuple(tmp_path.glob("*.rgb"))) == 2
    assert not _reconcile_current_generation_anchor_verdicts(
        anchors,  # type: ignore[arg-type]
        archive,  # type: ignore[arg-type]
        ledger,  # type: ignore[arg-type]
        replay,
        run_generation_id="generation-current",
        evidence_root=tmp_path,
    )
    (tmp_path / f"{raw_digest}.rgb").unlink()
    assert not _has_discovery_reach_record(  # type: ignore[arg-type]
        ledger,
        "generation-current",
        evidence_root=tmp_path,
    )


@pytest.mark.parametrize("agent_area", [False, True])
def test_recovery_promotes_replay_authorized_candidate_after_unsealed_first_anchor(
    tmp_path: Path,
    agent_area: bool,
) -> None:
    root = tmp_path / "promotion"
    first = _recovery_entry(root, suffix="b")
    area = _recovery_entry(root, suffix="c", agent_area=agent_area)
    client = _CultureClient(accepted=True)
    result = verify_in_course_scene(client, _observation())  # type: ignore[arg-type]
    gate = SimpleNamespace(
        accepted=result.accepted,
        samples=result.samples,
        required=result.required,
        votes=result.votes,
        invalid_samples=result.invalid_samples,
    )
    loaded_first, _first_raw, _first_png = _loaded_recovery_anchor(
        root,
        first,
        gate,
        directory_name="checked-anchor-first",
    )
    loaded_area, area_raw, _area_png = _loaded_recovery_anchor(
        root,
        area,
        gate,
        directory_name="checked-anchor-area",
    )
    loaded = {id(first): loaded_first, id(area): loaded_area}

    class _MappedAnchors:
        def load_earned(self, entry: object) -> LoadedSceneAnchor:
            return loaded[id(entry)]

    area_reference = area.return_reference
    assert isinstance(area_reference, TierAAnchorReference)
    area_frame = np.frombuffer(area_raw, dtype=np.uint8).reshape(360, 640, 3)
    area_audit = _sm64_act_frame(area_frame)
    replay = ReplayStore(root / "replay", shard_steps=4)
    replay.write_shard(
        "area-episode-part-00000000",
        {
            AUDIT_FRAME_ARRAY: np.stack((np.zeros_like(area_audit), area_audit)),
            IS_FIRST_ARRAY: np.array([True, False], dtype=np.bool_),
            CONTINUE_ARRAY: np.array([1.0, 0.0], dtype=np.float32),
            GAME_TIME_MS_ARRAY: np.array([1_000, 12_500], dtype=np.int64),
        },
        area_reference.runtime_lineage.episode_meta,
        goal_id=_FIRST_COURSE_GOAL_ID,
    )
    ledger = Ledger(root / "ledger.sqlite")
    try:
        assert (
            _reconcile_current_generation_anchor_verdicts(
                _MappedAnchors(),  # type: ignore[arg-type]
                _Archive((first, area)),  # type: ignore[arg-type]
                ledger,
                replay,
                run_generation_id="generation-current",
                evidence_root=root,
            )
            == 1
        )
        reaches = _discovery_reach_records(ledger, "generation-current")
        assert len(reaches) == 1
        assert reaches[0].payload.episode_id == (
            area_reference.runtime_lineage.episode_meta.episode_id
        )
        assert _has_discovery_reach_record(
            ledger,
            "generation-current",
            evidence_root=root,
        )
    finally:
        ledger.close()


def test_director_seed_anchor_requires_exact_session_and_replay_audit(
    tmp_path: Path,
) -> None:
    entry = _recovery_entry(tmp_path, source="director_seed")
    reference = entry.return_reference
    assert isinstance(reference, TierAAnchorReference)
    client = _CultureClient(accepted=True)
    result = verify_in_course_scene(client, _observation())  # type: ignore[arg-type]
    gate = SimpleNamespace(
        accepted=result.accepted,
        samples=result.samples,
        required=result.required,
        votes=result.votes,
        invalid_samples=result.invalid_samples,
    )
    loaded, raw_frame, _png_digest = _loaded_recovery_anchor(
        tmp_path,
        entry,
        gate,
    )
    goal_id = f"{_FIRST_COURSE_GOAL_ID}.seed.dynamic"
    replay = _anchor_episode_replay(
        tmp_path,
        entry,
        terminal=True,
        goal_id=goal_id,
    )
    ledger = Ledger(tmp_path / "seed-authority.sqlite")
    try:
        goal = _standing_goal().model_copy(update={"goal_id": goal_id})
        ledger.append_goal(goal)
        evidence_path = tmp_path / "seed-session-evidence.bin"
        evidence_path.write_bytes(b"durable seed evidence")
        evidence_digest = hashlib.sha256(evidence_path.read_bytes()).hexdigest()
        evidence = (
            EvidenceRef(
                uri=evidence_path.as_uri(),
                sha256=f"sha256:{evidence_digest}",
                note="seed session fixture evidence",
            ),
        )
        session_id = "seed-session-dynamic"
        started = SeedSessionRecord(
            session_id=session_id,
            episode_ids=(reference.runtime_lineage.episode_meta.episode_id,),
            goal_ids=(goal_id,),
            summary="S1 started; outcome=pending",
            evidence=evidence,
        )
        ledger.append_seed_session(
            started,
            event_id=f"seed_session_start:{session_id}",
        )
        completed = started.model_copy(update={"summary": "S1 completed"})
        completion_receipt = ledger.append_seed_session(completed)

        anchors = _RecoveryAnchors(loaded)
        archive = _Archive((entry,))
        assert not _reconcile_current_generation_anchor_verdicts(
            anchors,  # type: ignore[arg-type]
            archive,  # type: ignore[arg-type]
            ledger,
            replay,
            run_generation_id="generation-current",
            evidence_root=tmp_path,
        )
        assert ledger.records(kind="verdict") == ()

        frame = np.frombuffer(raw_frame, dtype=np.uint8).reshape(360, 640, 3)
        proof = _complete_terminal_replay_proof(
            replay,
            reference.runtime_lineage.episode_meta,
            goal_id,
            expected_t_game_ms=loaded.manifest.t_game_ms,
            expected_audit_frame=_sm64_act_frame(frame),
        )
        assert proof is not None
        _append_seed_scene_replay_audit(
            ledger,
            proof,
            evidence_root=tmp_path,
            after_sequence=completion_receipt.sequence,
        )
        audit_record = ledger.records(kind="audit")[0]
        audit = audit_record.payload
        tampered_audits = (
            audit.model_copy(update={"finding": "forged replay finding"}),
            audit.model_copy(
                update={
                    "evidence": (
                        audit.evidence[0].model_copy(
                            update={"note": "forged replay evidence note"}
                        ),
                    )
                }
            ),
        )
        for tampered in tampered_audits:
            forged_record = replace(audit_record, payload=tampered)
            forged_ledger = SimpleNamespace(get=lambda _event_id: forged_record)
            assert not _has_seed_scene_replay_audit(
                forged_ledger,  # type: ignore[arg-type]
                proof,
                evidence_root=tmp_path,
                after_sequence=completion_receipt.sequence,
            )

        assert (
            _reconcile_current_generation_anchor_verdicts(
                anchors,  # type: ignore[arg-type]
                archive,  # type: ignore[arg-type]
                ledger,
                replay,
                run_generation_id="generation-current",
                evidence_root=tmp_path,
            )
            == 1
        )
        verdicts = ledger.records(kind="verdict")
        assert len(verdicts) == 1
        assert verdicts[0].payload.goal_id == _FIRST_COURSE_GOAL_ID
    finally:
        ledger.close()


def test_current_anchor_recovery_defers_until_terminal_replay(
    tmp_path: Path,
) -> None:
    entry = _recovery_entry(tmp_path)
    client = _CultureClient(accepted=True)
    result = verify_in_course_scene(client, _observation())  # type: ignore[arg-type]
    gate = SimpleNamespace(
        accepted=result.accepted,
        samples=result.samples,
        required=result.required,
        votes=result.votes,
        invalid_samples=result.invalid_samples,
    )
    loaded, _raw_frame, _png_digest = _loaded_recovery_anchor(
        tmp_path,
        entry,
        gate,
    )
    anchors = _RecoveryAnchors(loaded)
    ledger = _Ledger()
    replay = _anchor_episode_replay(tmp_path, entry, terminal=False)

    assert not _reconcile_current_generation_anchor_verdicts(
        anchors,  # type: ignore[arg-type]
        _Archive((entry,)),  # type: ignore[arg-type]
        ledger,  # type: ignore[arg-type]
        replay,
        run_generation_id="generation-current",
        evidence_root=tmp_path,
    )
    assert anchors.calls == [entry]
    assert ledger.verdicts == []
    assert len(tuple(tmp_path.glob("*.rgb"))) == 1
    assert not tuple(tmp_path.glob("*.scene-gate.json"))


def test_current_anchor_recovery_rejects_malformed_present_replay_arrays(
    tmp_path: Path,
) -> None:
    entry = _recovery_entry(tmp_path)
    client = _CultureClient(accepted=True)
    result = verify_in_course_scene(client, _observation())  # type: ignore[arg-type]
    gate = SimpleNamespace(
        accepted=result.accepted,
        samples=result.samples,
        required=result.required,
        votes=result.votes,
        invalid_samples=result.invalid_samples,
    )
    loaded, _raw_frame, _png_digest = _loaded_recovery_anchor(
        tmp_path,
        entry,
        gate,
    )
    replay = _anchor_episode_replay(
        tmp_path,
        entry,
        terminal=True,
        game_time_dtype=np.float32,
    )

    with pytest.raises(
        RuntimeIntegrationError,
        match="audit/time arrays have invalid dtype or shape",
    ):
        _reconcile_current_generation_anchor_verdicts(
            _RecoveryAnchors(loaded),  # type: ignore[arg-type]
            _Archive((entry,)),  # type: ignore[arg-type]
            _Ledger(),  # type: ignore[arg-type]
            replay,
            run_generation_id="generation-current",
            evidence_root=tmp_path,
        )


@pytest.mark.parametrize("agent_area", [False, True])
def test_invalid_existing_discovery_receipt_is_retracted_idempotently(
    tmp_path: Path,
    agent_area: bool,
) -> None:
    root = tmp_path / "authority-retraction"
    entry = _recovery_entry(root, agent_area=agent_area)
    client = _CultureClient(accepted=True)
    result = verify_in_course_scene(client, _observation())  # type: ignore[arg-type]
    gate = SimpleNamespace(
        accepted=result.accepted,
        samples=result.samples,
        required=result.required,
        votes=result.votes,
        invalid_samples=result.invalid_samples,
    )
    loaded, raw_frame, _png_digest = _loaded_recovery_anchor(root, entry, gate)
    anchors = _RecoveryAnchors(loaded)
    ledger = Ledger(root / "ledger.sqlite")
    replay = _anchor_episode_replay(root, entry, terminal=False)
    try:
        _append_anchor_backed_scene_verdict(
            entry,  # type: ignore[arg-type]
            loaded,
            ledger,
            run_generation_id="generation-current",
            evidence_root=root,
            first_course=True,
        )
        assert _has_discovery_reach_record(
            ledger,
            "generation-current",
            evidence_root=root,
        )
        original = ledger.records(kind="verdict")[0]
        frame_part = original.payload.evidence[0].note.split("; ")[1]
        frame_digest = frame_part.removeprefix("frame=sha256:")
        (root / f"{frame_digest}.rgb").unlink()

        assert not _reconcile_current_generation_anchor_verdicts(
            anchors,  # type: ignore[arg-type]
            _Archive((entry,)),  # type: ignore[arg-type]
            ledger,
            replay,
            run_generation_id="generation-current",
            evidence_root=root,
        )
        verdicts = ledger.records(kind="verdict")
        assert len(verdicts) == 2
        retraction = verdicts[-1].payload
        assert retraction.result == "undecided"
        assert retraction.source == "auditor"
        assert retraction.flips == 1
        assert not _has_discovery_reach_record(
            ledger,
            "generation-current",
            evidence_root=root,
        )
        artifacts = tuple(root.glob("*.discovery-retraction.json"))
        assert len(artifacts) == 1
        artifact = json.loads(artifacts[0].read_text(encoding="utf-8"))
        assert artifact["kind"] == "discovery_reach_authority_retraction"
        assert artifact["run_generation_id"] == "generation-current"
        assert artifact["original"]["event_id"] == verdicts[0].event_id
        assert artifact["original"]["record_hash"] == verdicts[0].record_hash
        assert artifact["reasons"] == [
            "anchor_replay_not_sealed_or_bound",
            "exact_scene_evidence_invalid",
        ]

        class _ConflictingRetractionLedger:
            def records(self, *, kind: str):
                assert kind == "verdict"
                return (
                    verdicts[0],
                    SimpleNamespace(
                        event_id=verdicts[1].event_id,
                        payload=verdicts[0].payload,
                    ),
                )

            def append_verdict(self, *_args, **_kwargs):
                raise AssertionError("conflicting identity must fail before append")

        with pytest.raises(
            RuntimeIntegrationError,
            match="retraction identity is already bound differently",
        ):
            _reconcile_current_generation_anchor_verdicts(
                anchors,  # type: ignore[arg-type]
                _Archive((entry,)),  # type: ignore[arg-type]
                _ConflictingRetractionLedger(),  # type: ignore[arg-type]
                replay,
                run_generation_id="generation-current",
                evidence_root=root,
            )

        # A restart sees the same poisoned identity and neither rewrites the
        # ledger nor grants authority from evidence files that still exist.
        assert not _reconcile_current_generation_anchor_verdicts(
            anchors,  # type: ignore[arg-type]
            _Archive((entry,)),  # type: ignore[arg-type]
            ledger,
            replay,
            run_generation_id="generation-current",
            evidence_root=root,
        )
        assert len(ledger.records(kind="verdict")) == 2
        assert tuple(root.glob("*.discovery-retraction.json")) == artifacts

        # Retraction quarantines only the poisoned episode identity. A later
        # agent episode with its own generation-bound exact receipt can still
        # satisfy discovery without rewriting the failed history.
        fresh_episode = "episode-new-agent-reach"
        fresh = verdicts[0].payload.model_copy(update={"episode_id": fresh_episode})
        (root / f"{frame_digest}.rgb").write_bytes(raw_frame)
        fresh_event_id = (
            _discovery_reach_event_prefix("generation-current")
            + hashlib.sha256(fresh_episode.encode("utf-8")).hexdigest()
        )
        ledger.append_verdict(fresh, event_id=fresh_event_id)
        assert _has_discovery_reach_record(
            ledger,
            "generation-current",
            evidence_root=root,
        )
    finally:
        ledger.close()


def test_discovery_history_never_reauthorizes_after_undecided(
    tmp_path: Path,
) -> None:
    service, _client, _anchors, ledger, _scheduler, _counter, _cancellation = _service(
        tmp_path, accepted=True
    )
    service.consider_seed(  # type: ignore[arg-type]
        _SeedDevice(),
        _observation(),
        _meta(),
    )
    achieved = ledger.verdicts[0]
    ledger.append_verdict(
        achieved.model_copy(
            update={"result": "undecided", "source": "auditor", "flips": 0}
        )
    )
    ledger.append_verdict(achieved)

    assert not _has_discovery_reach_record(
        ledger,  # type: ignore[arg-type]
        "generation-current",
        evidence_root=tmp_path,
    )


def test_generic_scene_success_requires_all_achieved_history(
    tmp_path: Path,
) -> None:
    service, _client, _anchors, fixture, _scheduler, _counter, _cancellation = _service(
        tmp_path, accepted=True
    )
    service.consider_seed(  # type: ignore[arg-type]
        _SeedDevice(),
        _observation(),
        _meta(),
    )
    achieved = fixture.verdicts[0]
    ledger = Ledger(tmp_path / "generic-ledger.sqlite")
    try:
        ledger.append_verdict(achieved)
        assert _has_generic_scene_success_record(
            ledger,
            achieved.episode_id,
            evidence_root=tmp_path,
        )
        ledger.append_verdict(
            achieved.model_copy(
                update={"result": "undecided", "source": "auditor", "flips": 0}
            )
        )
        ledger.append_verdict(achieved)
        assert not _has_generic_scene_success_record(
            ledger,
            achieved.episode_id,
            evidence_root=tmp_path,
        )
    finally:
        ledger.close()


def test_discovery_receipt_id_cannot_hide_mismatched_episode(
    tmp_path: Path,
) -> None:
    root = tmp_path / "receipt-identity"
    entry = _recovery_entry(root)
    client = _CultureClient(accepted=True)
    result = verify_in_course_scene(client, _observation())  # type: ignore[arg-type]
    gate = SimpleNamespace(
        accepted=result.accepted,
        samples=result.samples,
        required=result.required,
        votes=result.votes,
        invalid_samples=result.invalid_samples,
    )
    loaded, _raw_frame, _png_digest = _loaded_recovery_anchor(root, entry, gate)
    replay = _anchor_episode_replay(root, entry, terminal=True)
    source = Ledger(root / "source-ledger.sqlite")
    target = Ledger(root / "target-ledger.sqlite")
    try:
        _append_anchor_backed_scene_verdict(
            entry,  # type: ignore[arg-type]
            loaded,
            source,
            run_generation_id="generation-current",
            evidence_root=root,
            first_course=True,
        )
        achieved = source.records(kind="verdict")[0].payload
        episode_id = entry.return_reference.runtime_lineage.episode_meta.episode_id
        expected_event_id = (
            _discovery_reach_event_prefix("generation-current")
            + hashlib.sha256(episode_id.encode("utf-8")).hexdigest()
        )
        target.append_verdict(
            achieved.model_copy(update={"episode_id": "episode-mismatched"}),
            event_id=expected_event_id,
        )

        assert not _reconcile_current_generation_anchor_verdicts(
            _RecoveryAnchors(loaded),  # type: ignore[arg-type]
            _Archive((entry,)),  # type: ignore[arg-type]
            target,
            replay,
            run_generation_id="generation-current",
            evidence_root=root,
        )
        records = target.records(kind="verdict")
        assert len(records) == 2
        assert records[-1].payload.result == "undecided"
        artifacts = tuple(root.glob("*.discovery-retraction.json"))
        assert len(artifacts) == 1
        artifact = json.loads(artifacts[0].read_text(encoding="utf-8"))
        assert artifact["reasons"] == ["discovery_receipt_identity_mismatch"]
        assert not _has_discovery_reach_record(
            target,
            "generation-current",
            evidence_root=root,
        )
    finally:
        target.close()
        source.close()


def test_aborted_cleanup_terminal_row_cannot_recover_anchor_verdict(
    tmp_path: Path,
) -> None:
    entry = _recovery_entry(tmp_path)
    client = _CultureClient(accepted=True)
    result = verify_in_course_scene(client, _observation())  # type: ignore[arg-type]
    gate = SimpleNamespace(
        accepted=result.accepted,
        samples=result.samples,
        required=result.required,
        votes=result.votes,
        invalid_samples=result.invalid_samples,
    )
    loaded, _raw_frame, _png_digest = _loaded_recovery_anchor(
        tmp_path,
        entry,
        gate,
    )
    reference = entry.return_reference
    assert isinstance(reference, TierAAnchorReference)
    prior_audit_frame = np.zeros((90, 160, 3), dtype=np.uint8)
    replay = _anchor_episode_replay(
        tmp_path,
        entry,
        terminal=True,
        final_t_game_ms=reference.runtime_lineage.observed_t_game_ms - 1,
        final_audit_frame=prior_audit_frame,
    )
    anchors = _RecoveryAnchors(loaded)
    ledger = _Ledger()

    # ABORTED cleanup can flip this earlier row's continuation label to zero,
    # but it cannot make the row the trigger scene recorded by the anchor.
    assert not _reconcile_current_generation_anchor_verdicts(
        anchors,  # type: ignore[arg-type]
        _Archive((entry,)),  # type: ignore[arg-type]
        ledger,  # type: ignore[arg-type]
        replay,
        run_generation_id="generation-current",
        evidence_root=tmp_path,
    )
    assert anchors.calls == [entry]
    assert ledger.verdicts == []
    assert len(tuple(tmp_path.glob("*.rgb"))) == 1
    assert not tuple(tmp_path.glob("*.scene-gate.json"))


def test_current_anchor_recovery_rechecks_scene_image_digest(
    tmp_path: Path,
) -> None:
    entry = _recovery_entry(tmp_path)
    client = _CultureClient(accepted=True)
    result = verify_in_course_scene(client, _observation())  # type: ignore[arg-type]
    gate = SimpleNamespace(
        accepted=result.accepted,
        samples=result.samples,
        required=result.required,
        votes=result.votes,
        invalid_samples=result.invalid_samples,
    )
    loaded, _raw_frame, _png_digest = _loaded_recovery_anchor(
        tmp_path,
        entry,
        gate,
    )
    loaded.scene_image_path.write_bytes(b"changed after coordinator load")
    anchors = _RecoveryAnchors(loaded)
    ledger = _Ledger()
    replay = _anchor_episode_replay(tmp_path, entry, terminal=True)

    with pytest.raises(
        RuntimeIntegrationError,
        match="changed after manifest validation",
    ):
        _reconcile_current_generation_anchor_verdicts(
            anchors,  # type: ignore[arg-type]
            _Archive((entry,)),  # type: ignore[arg-type]
            ledger,  # type: ignore[arg-type]
            replay,
            run_generation_id="generation-current",
            evidence_root=tmp_path,
        )
    assert ledger.verdicts == []
    assert len(tuple(tmp_path.glob("*.rgb"))) == 1
    assert not tuple(tmp_path.glob("*.scene-gate.json"))


def test_historical_anchor_cannot_recover_current_discovery_verdict(
    tmp_path: Path,
) -> None:
    historical = _first_course_entry("generation-old", "a")
    anchors = _RecoveryAnchors(SimpleNamespace())
    ledger = _Ledger()

    assert not _reconcile_current_generation_anchor_verdicts(
        anchors,  # type: ignore[arg-type]
        _Archive((historical,)),  # type: ignore[arg-type]
        ledger,  # type: ignore[arg-type]
        ReplayStore(tmp_path / "replay"),
        run_generation_id="generation-current",
        evidence_root=tmp_path,
    )
    assert anchors.calls == []
    assert ledger.verdicts == []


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


def test_seed_scene_verdict_is_deferred_to_replay_finalizer(tmp_path: Path) -> None:
    service, client, anchors, ledger, scheduler, counter, cancellation = _service(
        tmp_path,
        accepted=True,
    )

    class _DeferredSeedDevice(_SeedDevice):
        def __init__(self) -> None:
            super().__init__()
            self.finalizer = None

        def prepare_scene_success(
            self,
            _observation: Observation,
            _episode_meta: EpisodeMeta,
            finalize,
        ) -> None:
            assert self.finalizer is None
            self.finalizer = finalize

    device = _DeferredSeedDevice()
    service.consider_seed(device, _observation(), _meta())  # type: ignore[arg-type]

    assert len(anchors.captures) == 1
    assert device.finalizer is not None
    assert ledger.verdicts == []
    assert scheduler.milestones == []
    assert counter.synchronizations == 0

    device.finalizer()

    assert len(ledger.verdicts) == 1
    assert scheduler.milestones == ["first_course"]
    assert counter.synchronizations == 1
    assert not cancellation.cancelled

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


def test_seed_anchor_capture_reentry_cannot_reserve_another_intent(
    tmp_path: Path,
) -> None:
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
    observation = _observation()
    meta = _meta()
    capture = anchors.capture_first

    def capture_with_stability_write(
        place: object,
        selected_device: object,
        *,
        observed_t_game_ms: int,
    ) -> object:
        entry = capture(
            place,
            selected_device,
            observed_t_game_ms=observed_t_game_ms,
        )
        # A real seed anchor's one-second stability action calls the installed
        # observer synchronously. Force the probe interval open to reproduce the
        # live recursion independent of model latency.
        service._last_seed_probe[device.instance_id] = float("-inf")
        service.consider_seed(device, observation, meta)  # type: ignore[arg-type]
        return entry

    anchors.capture_first = capture_with_stability_write  # type: ignore[method-assign]

    service.consider_seed(device, observation, meta)  # type: ignore[arg-type]

    assert client.calls == 3
    assert len(anchors.captures) == 1
    assert len(ledger.verdicts) == 1
    assert scheduler.milestones == ["first_course"]
    assert counter.synchronizations == 1
    assert not cancellation.cancelled


def test_seed_temporal_scene_rejection_is_retryable_after_positive_quorum(
    tmp_path: Path,
) -> None:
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
    observation = _observation()
    meta = _meta()
    capture = anchors.capture_first
    rejected = False

    def reject_once(
        place: object,
        selected_device: object,
        *,
        observed_t_game_ms: int,
    ) -> object:
        nonlocal rejected
        if not rejected:
            rejected = True
            raise SceneAnchorCandidateRejected(
                "temporal candidate did not pass the in-course scene gate"
            )
        return capture(
            place,
            selected_device,
            observed_t_game_ms=observed_t_game_ms,
        )

    anchors.capture_first = reject_once  # type: ignore[method-assign]

    service.consider_seed(device, observation, meta)  # type: ignore[arg-type]

    assert not cancellation.cancelled
    service._failure_bus.raise_if_failed()
    assert anchors.captures == []
    assert ledger.verdicts == []
    assert scheduler.milestones == []
    assert counter.synchronizations == 0

    service._last_seed_probe[device.instance_id] = float("-inf")
    service.consider_seed(device, observation, meta)  # type: ignore[arg-type]

    assert client.calls == 6
    assert len(anchors.captures) == 1
    assert len(ledger.verdicts) == 1
    assert scheduler.milestones == ["first_course"]
    assert counter.synchronizations == 1
    assert not cancellation.cancelled
    service._failure_bus.raise_if_failed()


def test_actor_temporal_scene_rejection_is_retryable_after_positive_quorum(
    tmp_path: Path,
) -> None:
    lease = _ActorSceneLease(
        env_id="actor-env-00",
        device=_SeedDevice(),  # type: ignore[arg-type]
        observation=_observation(),
        episode_meta=_meta(),
        _owner=object(),
    )
    actors = _SingleSceneActors(lease)
    service, client, anchors, ledger, scheduler, counter, cancellation = _service(
        tmp_path,
        accepted=True,
        actors=actors,
    )
    actors.bind_stop(service._stop.set)

    def reject(*_args, **_kwargs) -> None:
        raise SceneAnchorCandidateRejected(
            "temporal candidate did not pass the in-course scene gate"
        )

    anchors.capture_first = reject  # type: ignore[method-assign]
    service._run()

    assert client.calls == 3
    assert anchors.captures == []
    assert ledger.verdicts == []
    assert scheduler.milestones == []
    assert counter.synchronizations == 0
    assert not cancellation.cancelled
    service._failure_bus.raise_if_failed()


def test_actor_publication_error_after_positive_quorum_remains_terminal(
    tmp_path: Path,
) -> None:
    lease = _ActorSceneLease(
        env_id="actor-env-00",
        device=_SeedDevice(),  # type: ignore[arg-type]
        observation=_observation(),
        episode_meta=_meta(),
        _owner=object(),
    )
    actors = _SingleSceneActors(lease)
    service, _client, anchors, ledger, _scheduler, _counter, cancellation = _service(
        tmp_path, accepted=True, actors=actors
    )
    actors.bind_stop(service._stop.set)

    publication_error = SceneAnchorError("anchor state digest does not match")

    def fail(*_args, **_kwargs) -> None:
        raise publication_error

    anchors.capture_first = fail  # type: ignore[method-assign]
    service._run()

    assert cancellation.cancelled
    assert service._failure_bus.failure is publication_error
    assert anchors.captures == []
    assert ledger.verdicts == []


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
