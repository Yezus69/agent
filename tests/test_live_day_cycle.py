from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch

from autodidact.actor import GOAL_TOKEN_DIM, PAD_ACTION_DIM
from autodidact.actor.imitation import SELF_IMITATION_RETURN_ARRAY
from autodidact.actor.policy import GoalConditionedActor
from autodidact.contracts import (
    EpisodeMeta,
    GoalContext,
    GoalPredicate,
    GoalSpec,
    GoalVerification,
    PlaceNode,
    Verdict,
    VerdictEvidence,
)
from autodidact.culture.reward_registry import IntrinsicSource, RewardRegistry
from autodidact.culture.scene_anchor import (
    AnchorGateEvidence,
    AnchorModelPin,
    AnchorRuntimeLineage,
    EarnedAnchorOrigin,
    PowerOnAnchorOrigin,
    SceneAnchorManifest,
    _anchor_id,
)
from autodidact.culture.scene_gate import InCourseScene
from autodidact.culture.config import load_culture_model_spec
from autodidact.culture.transport import CultureClient, HttpRequest, HttpResponse
from autodidact.memory import (
    AnchorRecord,
    AuditRecord,
    EvidenceRef,
    Ledger,
    SeedSessionRecord,
)
from autodidact.orchestrator import day_cycle_jobs as production
from autodidact.orchestrator.day_cycle_jobs import (
    ProductionDayCycleJobs,
    RuntimeDayCycleIntegrityError,
)
from autodidact.orchestrator.durable_day_cycle import DayCycleInvocation
from autodidact.orchestrator.live_day_cycle import (
    DurableEvidenceAuditor,
    DurableOutcomeScanner,
    DurableRMLabelRefresher,
    DurableRMLabelStore,
    FrozenActorSnapshot,
    FrozenGoalEmbeddingProvider,
    FrozenReplayPolicyEvaluator,
    IntrinsicReplayReference,
    LiveCurriculumUpdater,
    ReplayVerdictDurationProvider,
    Sm64KnownCourseResolver,
    VLMReplayOutcomeRejudge,
)
from autodidact.selfplay import (
    FrontierArchive,
    TierAAnchorReference,
    TierACaptureIntent,
)
from autodidact.worldmodel.replay import ReplayStore
from autodidact.worldmodel.sequences import (
    AUDIT_FRAME_ARRAY,
    CONTINUE_ARRAY,
    GAME_TIME_MS_ARRAY,
    IS_FIRST_ARRAY,
)


LATENT_ARRAY = "self_imitation_latent"
GOAL_ARRAY = "self_imitation_goal"
ACTION_ARRAY = "self_imitation_action"


def _invocation(callback: str) -> DayCycleInvocation:
    return DayCycleInvocation(
        cadence="nightly",
        cycle_key="2026-08-30",
        due_at_utc=datetime(2026, 8, 30, tzinfo=timezone.utc),
        callback=callback,
        attempt=1,
    )


def _meta(
    episode_id: str = "ep_live",
    *,
    source: str = "actor",
    origin: str | None = None,
) -> EpisodeMeta:
    return EpisodeMeta(
        episode_id=episode_id,
        source=source,
        config_hash="sha256:runtime-config",
        adapter="sm64",
        speed_x=4.0,
        save_slot_origin=origin,
    )


def _goal(goal_id: str = "goal_live", place: str = "sm64.castle_grounds") -> GoalSpec:
    return GoalSpec(
        goal_id=goal_id,
        text="Enter the first playable course",
        predicate=GoalPredicate(checker_id="sm64/entered_course@v1", params={}),
        difficulty_est=0.5,
        proposer="director",
        context=GoalContext(place_node=place, save_slot=None),
        verify=GoalVerification(
            clip_pre_s=1.0,
            clip_post_s=1.0,
            vlm_spotcheck_p=0.1,
        ),
    )


def _verdict(
    goal: GoalSpec,
    meta: EpisodeMeta,
    *,
    result: str = "achieved",
    flips: int = 0,
) -> Verdict:
    return Verdict(
        goal_id=goal.goal_id,
        episode_id=meta.episode_id,
        result=result,
        confidence=0.95,
        source="checker",
        evidence=(VerdictEvidence(t_ms=300, note="registered visible outcome"),),
        flips=flips,
    )


def _arrays(*, include_time: bool = True) -> dict[str, np.ndarray]:
    arrays = {
        LATENT_ARRAY: np.arange(24, dtype=np.float32).reshape(3, 8) / 24.0,
        GOAL_ARRAY: np.full((3, GOAL_TOKEN_DIM), 0.25, dtype=np.float32),
        ACTION_ARRAY: np.zeros((3, PAD_ACTION_DIM), dtype=np.float32),
        IS_FIRST_ARRAY: np.array([True, False, False], dtype=np.bool_),
        CONTINUE_ARRAY: np.array([1.0, 1.0, 0.0], dtype=np.float32),
        AUDIT_FRAME_ARRAY: np.zeros((3, 90, 160, 3), dtype=np.uint8),
    }
    if include_time:
        arrays[GAME_TIME_MS_ARRAY] = np.array([100, 200, 300], dtype=np.int64)
    return arrays


def _live_actor_evidence(root: Path, *, include_time: bool = True):
    archive = FrontierArchive(root / "frontier.sqlite")
    ledger = Ledger(root / "ledger.sqlite")
    replay = ReplayStore(root / "replay", shard_steps=4)
    meta = _meta()
    goal = _goal()
    archive.begin_power_on_episode(meta, run_id="run-live")
    ledger.append_goal(goal)
    shard = replay.write_shard(
        "collector:ep_live:part:00000000",
        _arrays(include_time=include_time),
        meta,
        goal_id=goal.goal_id,
    )
    ledger.append_verdict(_verdict(goal, meta))
    return archive, ledger, replay, meta, goal, shard


def _auditor(scanner: DurableOutcomeScanner, ledger: Ledger) -> DurableEvidenceAuditor:
    def rejudge(evidence):
        verdict = evidence.verdict.model_copy(update={"source": "auditor"})
        ledger.append_verdict(verdict)
        return verdict

    return DurableEvidenceAuditor(scanner, rejudge)


class _VerdictHttp:
    def __init__(self, verdict: Verdict) -> None:
        self.verdict = verdict
        self.requests: list[HttpRequest] = []

    def __call__(self, request: HttpRequest) -> HttpResponse:
        self.requests.append(request)
        envelope = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": self.verdict.model_dump_json(),
                    }
                }
            ]
        }
        return HttpResponse(
            status_code=200,
            body=json.dumps(envelope).encode("utf-8"),
        )


def test_empty_live_components_report_exact_scanned_zero(tmp_path: Path) -> None:
    archive = FrontierArchive(tmp_path / "frontier.sqlite")
    ledger = Ledger(tmp_path / "ledger.sqlite")
    replay = ReplayStore(tmp_path / "replay", shard_steps=4)
    labels = DurableRMLabelStore(tmp_path / "rm.sqlite")
    try:
        scanner = DurableOutcomeScanner(ledger, archive, replay)
        audit = _auditor(scanner, ledger).run_auditor(_invocation("run_auditor"))
        refresh = DurableRMLabelRefresher(scanner, labels).refresh_rm_labels(
            _invocation("refresh_rm_labels")
        )
        curriculum = LiveCurriculumUpdater(archive, ledger).update_curriculum(
            _invocation("update_curriculum")
        )
        evaluation = FrozenReplayPolicyEvaluator(
            replay,
            lambda: None,
        ).run_frozen_policy_evaluation(_invocation("run_evaluation"))

        assert audit.status == "skipped_no_eligible_inputs"
        assert audit.counts["eligible_inputs"] == 0
        assert refresh.status == "skipped_no_eligible_inputs"
        assert refresh.counts["eligible_inputs"] == 0
        assert curriculum.status == "skipped_no_eligible_inputs"
        assert curriculum.counts == {
            "eligible_inputs": 0,
            "frontier_entries_scanned": 0,
            "ladders_published": 0,
            "starts_published": 0,
            "successful_trajectories_seen": 0,
            "tier_a_roots_scanned": 0,
        }
        assert evaluation.status == "skipped_no_eligible_inputs"
        assert evaluation.counts["catalog_shards_scanned"] == 0
    finally:
        labels.close()
        ledger.close()
        archive.close()


def test_auditor_rm_and_frozen_policy_use_live_durable_evidence(tmp_path: Path) -> None:
    archive, ledger, replay, _meta_value, goal, source = _live_actor_evidence(tmp_path)
    labels = DurableRMLabelStore(tmp_path / "rm.sqlite")
    try:
        scanner = DurableOutcomeScanner(ledger, archive, replay)
        result = _auditor(scanner, ledger).run_auditor(_invocation("run_auditor"))
        assert result.status == "completed"
        assert result.counts["audited_outcomes"] == 1
        assert result.counts["newly_protected_shards"] == 1
        assert result.counts["newly_verified_shards"] == 1
        annotated = replay.get_info(source.shard_id)
        assert annotated.retention.has_verdict
        assert annotated.training.verified

        registry = RewardRegistry()
        channel = registry.register(
            "intrinsic.disagreement",
            IntrinsicSource("world_model_ensemble_disagreement"),
            cap=1.0,
            decay=0.99,
        )
        reward = registry.issuer(channel).issue(
            torch.tensor([[0.1, 0.2, 0.3]], dtype=torch.float32),
            step=2,
        )
        reference = IntrinsicReplayReference(
            shard_id=source.shard_id,
            generation_id=source.generation_id,
            manifest_sha256=source.manifest_sha256,
            start=0,
            stop=3,
        )
        assert labels.record_intrinsic(
            "intrinsic-update-2",
            reward,
            registry=registry,
            replay=replay,
            references=(reference,),
        )
        assert not labels.record_intrinsic(
            "intrinsic-update-2",
            reward,
            registry=registry,
            replay=replay,
            references=(reference,),
        )

        refreshed = DurableRMLabelRefresher(scanner, labels).refresh_rm_labels(
            _invocation("refresh_rm_labels")
        )
        assert refreshed.status == "completed"
        assert refreshed.counts["new_verdict_labels"] == 1
        assert refreshed.counts["new_intrinsic_labels"] == 1
        assert refreshed.counts["total_rm_labels"] == 2

        actor = GoalConditionedActor(
            latent_dim=8,
            hidden_dim=16,
            hidden_layers=1,
        )
        frozen = FrozenActorSnapshot.capture(actor, update_count=23)
        evaluated = FrozenReplayPolicyEvaluator(
            replay,
            lambda: frozen,
            fixed_seed_shards=4,
            inference_batch_size=2,
        ).run_frozen_policy_evaluation(_invocation("run_evaluation"))
        assert evaluated.status == "completed"
        assert evaluated.counts["eligible_inputs"] == 1
        assert evaluated.counts["evaluated_steps"] == 3
        assert evaluated.counts["policy_update"] == 23
        assert float(evaluated.details["action_mse"]) >= 0.0
        assert math_is_finite(evaluated.details["actor_entropy_mean"])

        assert (
            ReplayVerdictDurationProvider(replay).duration_ms_for(
                goal,
                _verdict(goal, _meta()),
            )
            == 200
        )
    finally:
        labels.close()
        ledger.close()
        archive.close()


def test_vlm_rejudge_captures_vlm_write_and_persists_only_auditor(
    tmp_path: Path,
) -> None:
    archive, ledger, replay, meta, goal, _source = _live_actor_evidence(tmp_path)
    try:
        vlm_verdict = Verdict(
            goal_id=goal.goal_id,
            episode_id=meta.episode_id,
            result="achieved",
            confidence=0.91,
            source="vlm",
            evidence=(VerdictEvidence(t_ms=300, note="visible VLM outcome"),),
            flips=0,
        )
        http = _VerdictHttp(vlm_verdict)
        client = CultureClient(load_culture_model_spec(), http=http)
        scanner = DurableOutcomeScanner(ledger, archive, replay)
        auditor = DurableEvidenceAuditor(
            scanner,
            VLMReplayOutcomeRejudge(client, ledger, replay),
        )

        first = auditor.run_auditor(_invocation("run_auditor"))
        records = ledger.records(kind="verdict")
        assert first.status == "completed"
        assert [record.payload.source for record in records] == [
            "checker",
            "auditor",
        ]
        audited = records[-1].payload
        assert isinstance(audited, Verdict)
        assert tuple(item.t_ms for item in audited.evidence) == (300,)
        assert "clip_sha256" in audited.evidence[0].note
        assert '"model_id"' in audited.evidence[0].note

        second = auditor.run_auditor(_invocation("run_auditor"))
        assert second.status == "completed"
        assert len(ledger.records(kind="verdict")) == 2
        assert len(http.requests) == 2
    finally:
        ledger.close()
        archive.close()


def math_is_finite(value: object) -> bool:
    return isinstance(value, float) and np.isfinite(value)


def test_duration_and_rm_fail_closed_on_missing_authority(tmp_path: Path) -> None:
    archive, ledger, replay, meta, goal, _source = _live_actor_evidence(
        tmp_path,
        include_time=False,
    )
    labels = DurableRMLabelStore(tmp_path / "rm.sqlite")
    try:
        with pytest.raises(RuntimeDayCycleIntegrityError, match="t_game_ms"):
            ReplayVerdictDurationProvider(replay).duration_ms_for(
                goal,
                _verdict(goal, meta),
            )
        scanner = DurableOutcomeScanner(ledger, archive, replay)
        with pytest.raises(RuntimeDayCycleIntegrityError, match="Auditor"):
            DurableRMLabelRefresher(scanner, labels).refresh_rm_labels(
                _invocation("refresh_rm_labels")
            )
    finally:
        labels.close()
        ledger.close()
        archive.close()


@pytest.mark.parametrize(
    "scenario",
    ("accepted", "late_standing_goal", "raw_append_during_read"),
)
def test_hourly_consolidation_uses_exact_seed_replay_for_anchor_verdict(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
) -> None:
    """Exercise the live director-seed -> SI -> standing-verdict ledger shape."""

    archive = FrontierArchive(tmp_path / "frontier.sqlite")
    ledger = Ledger(tmp_path / "ledger.sqlite")
    replay = ReplayStore(tmp_path / "replay", shard_steps=4)
    meta = _meta("ep_seed_anchor", source="director_seed")
    standing_goal = _goal("goal_live").model_copy(
        update={
            "predicate": GoalPredicate(
                checker_id="sm64/in_course_scene_gate@v1",
                params={"required_votes": 2, "samples": 3},
            )
        }
    )
    seed_goal = standing_goal.model_copy(
        update={
            "goal_id": "goal_live.seed.dynamic",
            "text": "Run the accepted director seed to the visible course",
        }
    )
    jobs: ProductionDayCycleJobs | None = None
    try:
        archive.begin_power_on_episode(meta, run_id="run-live-seed")
        if scenario != "late_standing_goal":
            ledger.append_goal(standing_goal)
        seed_goal_receipt = ledger.append_goal(seed_goal)

        session_evidence_path = tmp_path / "seed-session.bin"
        session_evidence_path.write_bytes(b"durable live seed controls")
        session_evidence_digest = hashlib.sha256(
            session_evidence_path.read_bytes()
        ).hexdigest()
        session_evidence = (
            EvidenceRef(
                uri=session_evidence_path.as_uri(),
                sha256=f"sha256:{session_evidence_digest}",
                note="Exact seed action trace",
            ),
        )
        session_id = "seed-session-live-shape"
        started = SeedSessionRecord(
            session_id=session_id,
            episode_ids=(meta.episode_id,),
            goal_ids=(seed_goal.goal_id,),
            summary="S1 started; outcome=pending",
            evidence=session_evidence,
        )
        started_receipt = ledger.append_seed_session(
            started,
            event_id=f"seed_session_start:{session_id}",
        )
        completed_receipt = ledger.append_seed_session(
            started.model_copy(update={"summary": "S1 completed"})
        )
        assert seed_goal_receipt.sequence < started_receipt.sequence
        assert started_receipt.sequence < completed_receipt.sequence

        source_arrays = _arrays()
        source = replay.write_shard(
            "collector:ep_seed_anchor:part:00000000",
            source_arrays,
            meta,
            goal_id=seed_goal.goal_id,
        )
        ledger.append_verdict(_verdict(seed_goal, meta))

        # The generic actor-success service materializes a derived SI shard.
        # It must never become the duration source; only the immutable source
        # identity stamped into the terminal replay audit is authoritative.
        derived_arrays = _arrays()
        derived_arrays[SELF_IMITATION_RETURN_ARRAY] = np.ones(
            source.step_count,
            dtype=np.float32,
        )
        replay.write_shard(
            f"seed-si:v1:{'d' * 64}",
            derived_arrays,
            meta,
            goal_id=seed_goal.goal_id,
        )

        anchor_root = tmp_path / "anchors" / "live-seed-anchor"
        anchor_root.mkdir(parents=True)
        anchor_state_path = anchor_root / "state.bin"
        anchor_state_path.write_bytes(b"opaque seed state")
        anchor_state_digest = hashlib.sha256(anchor_state_path.read_bytes()).hexdigest()
        anchor_scene = np.zeros((360, 640, 3), dtype=np.uint8)
        anchor_scene_path = anchor_root / "scene.png"
        Image.fromarray(anchor_scene, mode="RGB").save(
            anchor_scene_path,
            format="PNG",
        )
        anchor_scene_digest = hashlib.sha256(anchor_scene_path.read_bytes()).hexdigest()
        anchor_lineage = AnchorRuntimeLineage(
            run_id="run-live-seed",
            lineage_id="lineage-live-seed",
            place_node="sm64.first_course.live_seed",
            episode_meta=meta,
            origin=PowerOnAnchorOrigin(),
            observed_t_game_ms=300,
        )
        anchor_vote = InCourseScene(
            mario_visible=True,
            gameplay_hud_visible=True,
            playable_course_world_visible=True,
            course_landmark_visible=True,
            blocking_overlay_visible=False,
            castle_or_menu_visible=False,
            in_course=True,
            visible_evidence="Mario, HUD, terrain, and a landmark are visible",
        )
        anchor_gate = AnchorGateEvidence(
            accepted=True,
            samples=3,
            required=2,
            votes=(anchor_vote, anchor_vote, anchor_vote),
            invalid_samples=0,
        )
        anchor_model = AnchorModelPin(
            model_id="test/scene-model",
            revision="revision",
            model_file="model.gguf",
            projector_file="projector.gguf",
        )
        anchor_identity = {
            "context": "in_course",
            "game": "sm64",
            "gates": tuple(
                gate.model_dump(mode="json")
                for gate in (anchor_gate, anchor_gate, anchor_gate)
            ),
            "lineage": anchor_lineage.model_dump(mode="json"),
            "model": anchor_model.model_dump(mode="json"),
            "scene_image": "scene.png",
            "scene_image_sha256": anchor_scene_digest,
            "schema_version": 2,
            "source": "self_generated_runtime",
            "state": "state.bin",
            "state_sha256": anchor_state_digest,
            "t_game_ms": 300,
        }
        anchor_manifest = SceneAnchorManifest(
            anchor_id=_anchor_id(anchor_identity),
            context="in_course",
            game="sm64",
            gates=(anchor_gate, anchor_gate, anchor_gate),
            lineage=anchor_lineage,
            model=anchor_model,
            scene_image="scene.png",
            scene_image_sha256=anchor_scene_digest,
            schema_version=2,
            source="self_generated_runtime",
            state="state.bin",
            state_sha256=anchor_state_digest,
            t_game_ms=300,
        )
        anchor_manifest_path = anchor_root / "anchor.json"
        anchor_manifest_path.write_text(
            anchor_manifest.model_dump_json(),
            encoding="utf-8",
        )
        anchor_manifest_digest = hashlib.sha256(
            anchor_manifest_path.read_bytes()
        ).hexdigest()
        anchor_receipt = ledger.append_anchor(
            AnchorRecord(
                anchor_id=anchor_manifest.anchor_id,
                lineage_id="lineage-live-seed",
                run_id="run-live-seed",
                place_node="sm64.first_course.live_seed",
                episode=meta,
                origin="power_on",
                observed_t_game_ms=300,
                manifest_ref=str(anchor_manifest_path.resolve()),
                manifest_sha256=anchor_manifest_digest,
                state_sha256=anchor_state_digest,
            )
        )

        terminal_audit_sha256 = hashlib.sha256(
            source_arrays[AUDIT_FRAME_ARRAY][-1].tobytes(order="C")
        ).hexdigest()
        replay_audit_payload = json.dumps(
            {
                "episode_id": meta.episode_id,
                "goal_id": seed_goal.goal_id,
                "schema_version": 1,
                "source_identity": [
                    [
                        source.shard_id,
                        source.generation_id,
                        source.manifest_sha256,
                    ]
                ],
                "terminal_audit_sha256": terminal_audit_sha256,
                "terminal_t_game_ms": 300,
            },
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        replay_audit_digest = hashlib.sha256(replay_audit_payload).hexdigest()
        replay_audit_path = tmp_path / f"{replay_audit_digest}.seed-scene-replay.json"
        replay_audit_path.write_bytes(replay_audit_payload)
        replay_audit_receipt = ledger.append_audit(
            AuditRecord(
                audit_id=f"seed_scene_replay_{replay_audit_digest}",
                subject_id=meta.episode_id,
                auditor="autodidact.seed_scene_replay.v1",
                finding=(
                    "Completed and stamped exact terminal seed replay before "
                    "scene success."
                ),
                evidence=(
                    EvidenceRef(
                        uri=replay_audit_path.as_uri(),
                        sha256=f"sha256:{replay_audit_digest}",
                        note=(
                            "Exact terminal seed replay catalog identity and "
                            "audit frame"
                        ),
                        t_ms=300,
                    ),
                ),
            ),
            event_id=(
                "audit:seed-scene-replay:"
                + hashlib.sha256(meta.episode_id.encode("utf-8")).hexdigest()
            ),
        )
        assert completed_receipt.sequence < anchor_receipt.sequence
        assert anchor_receipt.sequence < replay_audit_receipt.sequence

        if scenario == "late_standing_goal":
            late_standing_goal_receipt = ledger.append_goal(standing_goal)
            assert replay_audit_receipt.sequence < late_standing_goal_receipt.sequence

        frame_bytes = np.zeros((360, 640, 3), dtype=np.uint8).tobytes(order="C")
        frame_digest = hashlib.sha256(frame_bytes).hexdigest()
        frame_path = tmp_path / f"{frame_digest}.rgb"
        frame_path.write_bytes(frame_bytes)
        vote = {
            "blocking_overlay_visible": False,
            "castle_or_menu_visible": False,
            "course_landmark_visible": True,
            "gameplay_hud_visible": True,
            "in_course": True,
            "mario_visible": True,
            "playable_course_world_visible": True,
            "visible_evidence": "Mario, HUD, terrain, and a landmark are visible",
        }
        gate_payload = json.dumps(
            {
                "accepted": True,
                "invalid_samples": 0,
                "required": 2,
                "samples": 3,
                "votes": [vote, vote, vote],
            },
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        gate_digest = hashlib.sha256(gate_payload).hexdigest()
        gate_path = tmp_path / f"{gate_digest}.scene-gate.json"
        gate_path.write_bytes(gate_payload)
        standing_verdict = Verdict(
            goal_id=standing_goal.goal_id,
            episode_id=meta.episode_id,
            result="achieved",
            confidence=1.0,
            source="vlm",
            evidence=(
                VerdictEvidence(
                    t_ms=300,
                    note=(
                        "scene-gate quorum 3/3; "
                        f"frame=sha256:{frame_digest}; "
                        f"gate=sha256:{gate_digest}; uri={gate_path.as_uri()}"
                    ),
                ),
            ),
            flips=0,
        )
        ledger.append_verdict(standing_verdict)

        durations = ReplayVerdictDurationProvider(replay)
        with pytest.raises(
            RuntimeDayCycleIntegrityError,
            match="no exact durable source replay",
        ):
            durations.duration_ms_for(standing_goal, standing_verdict)

        jobs = ProductionDayCycleJobs(
            root=tmp_path / "production-day-cycle",
            ledger=ledger,
            archive=archive,
            goal_embeddings=FrozenGoalEmbeddingProvider(),
            verdict_durations=durations,
            place_courses=None,
        )
        invocation = DayCycleInvocation(
            cadence="hourly",
            cycle_key="2026-08-30T12:00:00Z",
            due_at_utc=datetime(2026, 8, 30, 12, tzinfo=timezone.utc),
            callback="consolidate_skill_stats",
            attempt=1,
        )
        monkeypatch.setattr(
            production,
            "current_day_cycle_invocation",
            lambda: invocation,
        )

        # The source audit is content-addressed authority, not a label hint.
        # A changed artifact fails before a skill projection is admitted.
        replay_audit_path.write_bytes(replay_audit_payload + b"\n")
        with pytest.raises(RuntimeDayCycleIntegrityError, match="content identity"):
            jobs.consolidate_skill_stats()
        assert jobs.skill_library.skills() == ()
        replay_audit_path.write_bytes(replay_audit_payload)

        if scenario == "late_standing_goal":
            with pytest.raises(
                RuntimeDayCycleIntegrityError,
                match="standing scene goal did not predate",
            ):
                jobs.consolidate_skill_stats()
            assert jobs.skill_library.skills() == ()
            assert jobs.skill_library.attempts() == ()
            return

        if scenario == "raw_append_during_read":
            original_open_sample = replay.open_sample
            appended = False

            @contextmanager
            def append_raw_shard_during_read(info):
                nonlocal appended
                with original_open_sample(info) as opened:
                    yield opened
                if not appended:
                    appended = True
                    appended_arrays = _arrays()
                    appended_arrays[GAME_TIME_MS_ARRAY] = np.array(
                        [400, 500, 600],
                        dtype=np.int64,
                    )
                    appended_arrays[IS_FIRST_ARRAY] = np.zeros(3, dtype=np.bool_)
                    replay.write_shard(
                        "collector:ep_seed_anchor:part:00000001",
                        appended_arrays,
                        meta,
                        goal_id=seed_goal.goal_id,
                    )

            monkeypatch.setattr(replay, "open_sample", append_raw_shard_during_read)
            with pytest.raises(
                RuntimeDayCycleIntegrityError,
                match="source catalog changed while arrays were read",
            ):
                jobs.consolidate_skill_stats()
            assert appended
            assert jobs.skill_library.skills() == ()
            assert jobs.skill_library.attempts() == ()
            return

        jobs.consolidate_skill_stats()
        skills = jobs.skill_library.skills()
        attempts = jobs.skill_library.attempts()
        assert len(skills) == 2
        assert len(attempts) == 2
        assert {(skill.n, skill.n_success, skill.dur_ms_p50) for skill in skills} == {
            (1, 1, 200)
        }
        assert {attempt.duration_ms for attempt in attempts} == {200}
        assert jobs._state.ledger_high_water() == len(ledger.records()) - 1
    finally:
        if jobs is not None:
            jobs.close()
        ledger.close()
        archive.close()


def test_unstable_verdict_history_is_not_auditor_or_rm_input(tmp_path: Path) -> None:
    archive, ledger, replay, meta, goal, source = _live_actor_evidence(tmp_path)
    labels = DurableRMLabelStore(tmp_path / "rm.sqlite")
    try:
        ledger.append_verdict(_verdict(goal, meta, result="failed", flips=1))
        scanner = DurableOutcomeScanner(ledger, archive, replay)
        audit = _auditor(scanner, ledger).run_auditor(_invocation("run_auditor"))
        assert audit.status == "skipped_no_eligible_inputs"
        assert audit.counts["unstable_histories"] == 1
        assert not replay.get_info(source.shard_id).training.verified
        refresh = DurableRMLabelRefresher(scanner, labels).refresh_rm_labels(
            _invocation("refresh_rm_labels")
        )
        assert refresh.status == "skipped_no_eligible_inputs"
        assert refresh.counts["total_rm_labels"] == 0
    finally:
        labels.close()
        ledger.close()
        archive.close()


def test_seed_outcome_requires_paired_session_receipts(tmp_path: Path) -> None:
    archive = FrontierArchive(tmp_path / "frontier.sqlite")
    ledger = Ledger(tmp_path / "ledger.sqlite")
    replay = ReplayStore(tmp_path / "replay", shard_steps=4)
    try:
        meta = _meta("ep_seed", source="director_seed")
        goal = _goal("goal_seed")
        archive.begin_power_on_episode(meta, run_id="run-seed")
        ledger.append_goal(goal)
        replay.write_shard(
            "collector:ep_seed:part:00000000",
            _arrays(),
            meta,
            goal_id=goal.goal_id,
        )
        evidence = (
            EvidenceRef(
                uri="replay://ep_seed/outcome",
                sha256=f"sha256:{'a' * 64}",
                note="internally generated seed evidence",
            ),
        )
        started = SeedSessionRecord(
            session_id="seed-session",
            episode_ids=(meta.episode_id,),
            goal_ids=(goal.goal_id,),
            summary="S1 started; outcome=pending",
            evidence=evidence,
        )
        ledger.append_seed_session(
            started,
            event_id="seed_session_start:seed-session",
        )
        ledger.append_verdict(
            _verdict(goal, meta),
            event_id="verdict-before-completed-seed-session",
        )
        incomplete = DurableOutcomeScanner(ledger, archive, replay).scan()
        assert incomplete.eligible == ()
        assert incomplete.missing_provenance_receipt == 1
        completed = started.model_copy(update={"summary": "S1 completed"})
        ledger.append_seed_session(completed)
        scan = DurableOutcomeScanner(ledger, archive, replay).scan()
        assert len(scan.eligible) == 1
        assert scan.eligible[0].episode_meta.source == "director_seed"
    finally:
        ledger.close()
        archive.close()


def test_hourly_goal_embedding_and_known_course_mapping(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    goal = _goal()
    provider = FrozenGoalEmbeddingProvider()
    first = provider.embed_goal(goal)
    second = provider.embed_goal(goal)
    assert first.dtype == np.float32
    assert first.shape == (256,)
    assert not first.flags.writeable
    assert np.array_equal(first, second)

    monkeypatch.setattr(FrontierArchive, "_verify_capture_artifact", lambda *_: None)
    archive = FrontierArchive(tmp_path / "frontier.sqlite")
    try:
        meta = _meta("ep_course")
        lineage = archive.begin_power_on_episode(meta, run_id="run-course")
        node = PlaceNode(
            node_id=f"sm64.first_course.{'a' * 24}",
            embedding=np.ones(384, dtype=np.float32) / np.sqrt(384.0),
            thumb_ref="file:///runtime/course.rgb",
            name="First agent-reached playable course",
            visits=1,
        )
        reference = TierAAnchorReference(
            anchor_id=f"anchor_{'b' * 64}",
            manifest_ref=str((tmp_path / "anchor.json").resolve()),
            manifest_sha256="c" * 64,
            state_sha256="d" * 64,
            runtime_lineage=AnchorRuntimeLineage(
                run_id=lineage.run_id,
                lineage_id=lineage.lineage_id,
                place_node=node.node_id,
                episode_meta=meta,
                origin=PowerOnAnchorOrigin(),
                observed_t_game_ms=1_000,
            ),
        )
        device = object()
        active = archive.activate_lineage(lineage, device=device)
        try:
            intent = archive.reserve_tier_a_capture(
                active,
                node,
                device=device,
                observed_at_ms=1_000,
                intent_id="intent-course",
                manifest_ref=reference.manifest_ref,
            )
            assert isinstance(intent, TierACaptureIntent)
            entry = archive.complete_tier_a_capture(intent, reference)
        finally:
            archive.deactivate_lineage(active, device=device)
        resolver = Sm64KnownCourseResolver()
        assert resolver.course_id_for(entry) == node.node_id

        area_meta = _meta(
            "ep_agent_area",
            origin=reference.anchor_id,
        )
        area_lineage = archive.begin_from_earned_state(
            area_meta,
            entry,
            run_id="run-course",
        )
        area_node = node.model_copy(
            update={
                "node_id": f"sm64.agent_area.{'e' * 24}",
                "name": "Agent-reached playable area",
            }
        )
        area_reference = TierAAnchorReference(
            anchor_id=f"anchor_{'2' * 64}",
            manifest_ref=str((tmp_path / "area-anchor.json").resolve()),
            manifest_sha256="3" * 64,
            state_sha256="4" * 64,
            runtime_lineage=AnchorRuntimeLineage(
                run_id=area_lineage.run_id,
                lineage_id=area_lineage.lineage_id,
                place_node=area_node.node_id,
                episode_meta=area_meta,
                origin=EarnedAnchorOrigin(
                    anchor_id=reference.anchor_id,
                    manifest_sha256=reference.manifest_sha256,
                    state_sha256=reference.state_sha256,
                ),
                observed_t_game_ms=2_000,
            ),
        )
        area_device = object()
        active_area = archive.activate_lineage(area_lineage, device=area_device)
        try:
            area_intent = archive.reserve_tier_a_capture(
                active_area,
                area_node,
                device=area_device,
                observed_at_ms=2_000,
                intent_id="intent-agent-area",
                manifest_ref=area_reference.manifest_ref,
            )
            area = archive.complete_tier_a_capture(area_intent, area_reference)
        finally:
            archive.deactivate_lineage(active_area, device=area_device)
        assert resolver.course_id_for(area) == area_node.node_id
        assert resolver.course_id_for(area) != resolver.course_id_for(entry)

        ledger = Ledger(tmp_path / "place-ledger.sqlite")
        jobs = ProductionDayCycleJobs(
            root=tmp_path / "production-place-cycle",
            ledger=ledger,
            archive=archive,
            goal_embeddings=None,
            verdict_durations=None,
            place_courses=resolver,
        )
        invocation = DayCycleInvocation(
            cadence="hourly",
            cycle_key="2026-08-30T12:00:00Z",
            due_at_utc=datetime(2026, 8, 30, 12, tzinfo=timezone.utc),
            callback="consolidate_place_graph",
            attempt=1,
        )
        monkeypatch.setattr(
            production,
            "current_day_cycle_invocation",
            lambda: invocation,
        )
        try:
            jobs.consolidate_place_graph()
            assert jobs.place_graph.course_of(node.node_id) == node.node_id
            assert jobs.place_graph.course_of(area_node.node_id) == area_node.node_id
            jobs.consolidate_place_graph()
            assert len(ledger.records(kind="audit")) == 1
        finally:
            jobs.close()
            ledger.close()

        unknown_node = node.model_copy(
            update={"node_id": "sm64.unknown", "name": "Unknown"}
        )
        unknown_lineage = archive.begin_power_on_episode(
            _meta("ep_unknown"),
            run_id="run-unknown",
        )
        unknown_device = object()
        unknown_reference = TierAAnchorReference(
            anchor_id=f"anchor_{'e' * 64}",
            manifest_ref=str((tmp_path / "unknown-anchor.json").resolve()),
            manifest_sha256="f" * 64,
            state_sha256="1" * 64,
            runtime_lineage=AnchorRuntimeLineage(
                run_id=unknown_lineage.run_id,
                lineage_id=unknown_lineage.lineage_id,
                place_node=unknown_node.node_id,
                episode_meta=unknown_lineage.episode_meta,
                origin=PowerOnAnchorOrigin(),
                observed_t_game_ms=1_000,
            ),
        )
        active_unknown = archive.activate_lineage(
            unknown_lineage,
            device=unknown_device,
        )
        try:
            unknown_intent = archive.reserve_tier_a_capture(
                active_unknown,
                unknown_node,
                device=unknown_device,
                observed_at_ms=1_000,
                intent_id="intent-unknown",
                manifest_ref=unknown_reference.manifest_ref,
            )
            assert isinstance(unknown_intent, TierACaptureIntent)
            unknown = archive.complete_tier_a_capture(
                unknown_intent,
                unknown_reference,
            )
        finally:
            archive.deactivate_lineage(active_unknown, device=unknown_device)
        with pytest.raises(RuntimeDayCycleIntegrityError, match="unknown SM64"):
            resolver.course_id_for(unknown)
    finally:
        archive.close()
