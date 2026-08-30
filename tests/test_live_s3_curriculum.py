from __future__ import annotations

from datetime import datetime, timezone
from itertools import count
from pathlib import Path

import numpy as np
import pytest

from autodidact.contracts import (
    Action,
    EpisodeMeta,
    GoalContext,
    GoalPredicate,
    GoalSpec,
    GoalVerification,
    Observation,
    PlaceNode,
    Verdict,
    VerdictEvidence,
)
from autodidact.culture.judges import PixelClip, VLMJudgment
from autodidact.culture.pilot import PilotRunResult, PilotRunStatus
from autodidact.culture.scene_anchor import (
    AnchorRuntimeLineage,
    PowerOnAnchorOrigin,
)
from autodidact.memory import EvidenceRef, Ledger
from autodidact.orchestrator.durable_day_cycle import DayCycleInvocation
from autodidact.orchestrator.live_s3 import LiveS3CurriculumCoordinator
from autodidact.orchestrator.seeding import RuntimeSeedLineageScope
from autodidact.selfplay import (
    FrontierArchive,
    S1SeedRunner,
    TierAAnchorReference,
    TierACaptureIntent,
)


@pytest.fixture(autouse=True)
def _use_synthetic_anchor_receipts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(FrontierArchive, "_verify_capture_artifact", lambda *_: None)


def _meta(
    episode_id: str,
    *,
    source: str = "actor",
    origin: str | None = None,
) -> EpisodeMeta:
    return EpisodeMeta(
        episode_id=episode_id,
        source=source,
        config_hash="sha256:test-runtime",
        adapter="sm64",
        speed_x=4.0,
        save_slot_origin=origin,
    )


def _place() -> PlaceNode:
    embedding = np.linspace(1.0, 2.0, 384, dtype=np.float32)
    embedding /= np.linalg.norm(embedding)
    return PlaceNode(
        node_id="sm64.agent_earned_course",
        embedding=embedding,
        thumb_ref="sha256:agent-earned-course",
        name="Agent-earned course",
        visits=1,
    )


def _mint_agent_root(archive: FrontierArchive, tmp_path: Path):
    meta = _meta("root-episode")
    lineage = archive.begin_power_on_episode(meta, run_id="run-live-s3")
    place = _place()
    device = object()
    active = archive.activate_lineage(lineage, device=device)
    try:
        manifest_ref = str((tmp_path / "agent-anchor" / "anchor.json").resolve())
        reference = TierAAnchorReference(
            anchor_id=f"anchor_{'a' * 64}",
            manifest_ref=manifest_ref,
            manifest_sha256="b" * 64,
            state_sha256="c" * 64,
            runtime_lineage=AnchorRuntimeLineage(
                run_id=lineage.run_id,
                lineage_id=lineage.lineage_id,
                place_node=place.node_id,
                episode_meta=meta,
                origin=PowerOnAnchorOrigin(),
                observed_t_game_ms=1_000,
            ),
        )
        intent = archive.reserve_tier_a_capture(
            lineage,
            place,
            device=device,
            observed_at_ms=1_000,
            intent_id="intent-live-s3-root",
            manifest_ref=manifest_ref,
        )
        assert isinstance(intent, TierACaptureIntent)
        return archive.complete_tier_a_capture(intent, reference)
    finally:
        archive.deactivate_lineage(active, device=device)


def _goal(root) -> GoalSpec:
    return GoalSpec(
        goal_id="goal-live-s3",
        text="Reach the visible objective from this earned course anchor",
        predicate=GoalPredicate(checker_id="sm64/visible_goal@v1", params={}),
        difficulty_est=0.5,
        proposer="director",
        context=GoalContext(
            place_node=root.place_node.node_id,
            save_slot=root.anchor_ref,
        ),
        verify=GoalVerification(
            clip_pre_s=1.0,
            clip_post_s=1.0,
            vlm_spotcheck_p=0.1,
        ),
    )


class _LiveDevice:
    def __init__(self) -> None:
        self.generation = 0
        self.t_game_ms = 1_000
        self._save_counter = count(1)
        self._saved_times: dict[str, int] = {}
        self.resets: list[tuple[str, str]] = []

    def read(self) -> Observation:
        frame = np.full(
            (90, 160, 3),
            min(255, self.t_game_ms // 100),
            dtype=np.uint8,
        )
        return Observation(frame_u8=frame, t_game_ms=self.t_game_ms)

    def write(self, action: Action) -> None:
        assert type(action) is Action
        self.t_game_ms += 1_000

    def save_state(self) -> str:
        reference = f"checkpoint:{next(self._save_counter)}"
        self._saved_times[reference] = self.t_game_ms
        return reference

    def reset(self, port: str, state_ref: str) -> None:
        self.resets.append((port, state_ref))
        self.t_game_ms = self._saved_times[state_ref]

    def restore_anchor(self, manifest_ref: str) -> str:
        self.resets.append(("anchor_manifest", manifest_ref))
        self.t_game_ms = 1_000
        return "slot:A"


class _StartController:
    def start_from_boot(self, device: _LiveDevice) -> None:
        device.t_game_ms = 0

    def start_from_earned(self, device: _LiveDevice, _anchor: object) -> None:
        device.t_game_ms = 1_000


class _Pilot:
    def run(
        self,
        device: _LiveDevice,
        *,
        max_simulated_ms: int,
        max_decisions: int,
    ) -> PilotRunResult:
        assert max_simulated_ms >= 1_000
        assert max_decisions >= 1
        device.write(Action(stick=(0.0, 1.0), buttons=0, chunk_len=4))
        return PilotRunResult(
            status=PilotRunStatus.MODEL_DECLARED_DONE,
            decisions=1,
            simulated_ms=1_000,
            last_target="visible objective",
        )


class _Evidence:
    def capture(self, _request: object, _device: object) -> tuple[EvidenceRef, ...]:
        return (
            EvidenceRef(
                uri="memory:live-s3-final-frame",
                sha256=f"sha256:{'d' * 64}",
                note="pixel evidence captured by the live seed session",
            ),
        )


class _AchievedVLMJudge:
    def __init__(self, ledger: Ledger) -> None:
        self.ledger = ledger
        self.clips: list[PixelClip] = []

    def evaluate(
        self,
        goal: GoalSpec,
        episode_id: str,
        clip: PixelClip,
    ) -> VLMJudgment:
        self.clips.append(clip)
        verdict = Verdict(
            goal_id=goal.goal_id,
            episode_id=episode_id,
            result="achieved",
            confidence=0.98,
            source="vlm",
            evidence=(
                VerdictEvidence(
                    t_ms=clip.t_game_ms[-1],
                    note="visible objective is achieved in the final pixel frame",
                ),
            ),
            flips=0,
        )
        self.ledger.append_verdict(verdict)
        return VLMJudgment(verdict=verdict, clip_digest=clip.digest)


class _FailingPilot:
    def run(
        self,
        _device: object,
        *,
        max_simulated_ms: int,
        max_decisions: int,
    ) -> PilotRunResult:
        del max_simulated_ms, max_decisions
        raise ValueError("primary seed failure")


class _FailingAbortObserver:
    def session_started(self, **_kwargs: object) -> None:
        return None

    def session_completed(self, _result: object, _device: object) -> None:
        raise AssertionError("a failed pilot cannot complete")

    def session_aborted(self, **_kwargs: object) -> None:
        raise RuntimeError("observer cleanup failure")


def _invocation() -> DayCycleInvocation:
    return DayCycleInvocation(
        cadence="nightly",
        cycle_key="2026-08-30",
        due_at_utc=datetime(2026, 8, 30, tzinfo=timezone.utc),
        callback="update_curriculum",
        attempt=1,
    )


def test_live_s3_records_publishes_and_consumes_owner_bound_starts(
    tmp_path: Path,
) -> None:
    with (
        FrontierArchive(tmp_path / "frontier.sqlite") as archive,
        Ledger(tmp_path / "ledger.sqlite") as ledger,
    ):
        root = _mint_agent_root(archive, tmp_path)
        goal = _goal(root)
        ledger.append_goal(goal, event_id=f"goal:{goal.goal_id}")
        lineage_scope = RuntimeSeedLineageScope(archive)
        judge = _AchievedVLMJudge(ledger)
        s3 = LiveS3CurriculumCoordinator(
            archive,
            lineage_scope,
            ledger,
            judge,
        )
        identifiers = count(1)
        runner = S1SeedRunner(
            archive,
            _StartController(),
            lineage_scope,
            _Evidence(),
            ledger,
            run_id="run-live-s3",
            config_hash="sha256:test-runtime",
            adapter="sm64",
            speed_x=4.0,
            max_simulated_ms=10_000,
            max_decisions=10,
            id_factory=lambda prefix: f"{prefix}-{next(identifiers)}",
            active_session_observer=s3,
        )
        device = _LiveDevice()

        first = runner.run(_Pilot(), device, goal, start=root)
        first_outcome = s3.outcome_for(first.episode_meta.episode_id)
        assert first_outcome is not None
        assert first_outcome.trajectory is not None
        assert first_outcome.verdict_receipt.sequence > first.session_receipt.sequence
        assert s3.snapshot().completed_trajectories == 1
        final_checkpoint = first_outcome.trajectory.checkpoints[-1]
        assert all(
            timestamp > final_checkpoint.t_game_ms
            for timestamp in judge.clips[0].t_game_ms
        )

        updated = s3.updater().update_curriculum(_invocation())
        assert updated.status == "completed"
        assert updated.counts["eligible_inputs"] == 1
        assert updated.counts["ladders_published"] == 1
        assert updated.counts["starts_published"] == 2
        assert tuple(
            start.distance_to_success_ms for start in s3.pending_starts(device)
        ) == (2_000, 3_000)
        preferred = s3.preferred_root(device)
        assert preferred is not None
        assert preferred.entry_id == root.entry_id

        second = runner.run(_Pilot(), device, goal, start=preferred)
        assert device.resets == [("A", "checkpoint:1")]
        assert s3.snapshot().restored_starts == 1
        assert len(s3.pending_starts(device)) == 1
        assert s3.outcome_for(second.episode_meta.episode_id) is not None


def test_live_s3_does_not_create_trajectory_from_power_on_seed(
    tmp_path: Path,
) -> None:
    with (
        FrontierArchive(tmp_path / "frontier.sqlite") as archive,
        Ledger(tmp_path / "ledger.sqlite") as ledger,
    ):
        goal = GoalSpec(
            goal_id="goal-boot-seed",
            text="Explore from certified boot",
            predicate=GoalPredicate(checker_id="sm64/explore@v1", params={}),
            difficulty_est=0.5,
            proposer="director",
            context=GoalContext(place_node="sm64.castle", save_slot=None),
            verify=GoalVerification(
                clip_pre_s=1.0,
                clip_post_s=1.0,
                vlm_spotcheck_p=0.1,
            ),
        )
        ledger.append_goal(goal, event_id=f"goal:{goal.goal_id}")
        lineage_scope = RuntimeSeedLineageScope(archive)
        s3 = LiveS3CurriculumCoordinator(
            archive,
            lineage_scope,
            ledger,
            _AchievedVLMJudge(ledger),
        )
        runner = S1SeedRunner(
            archive,
            _StartController(),
            lineage_scope,
            _Evidence(),
            ledger,
            run_id="run-live-s3",
            config_hash="sha256:test-runtime",
            adapter="sm64",
            speed_x=4.0,
            max_simulated_ms=10_000,
            max_decisions=10,
            active_session_observer=s3,
        )

        result = runner.run(_Pilot(), _LiveDevice(), goal)

        assert s3.outcome_for(result.episode_meta.episode_id) is None
        assert s3.trajectories() == ()
        assert s3.snapshot().active_recorders == 0


def test_s1_observer_abort_chains_cleanup_failure_on_python_310(
    tmp_path: Path,
) -> None:
    with (
        FrontierArchive(tmp_path / "frontier.sqlite") as archive,
        Ledger(tmp_path / "ledger.sqlite") as ledger,
    ):
        goal = GoalSpec(
            goal_id="goal-observer-abort",
            text="Exercise observer abort cleanup",
            predicate=GoalPredicate(checker_id="sm64/test@v1", params={}),
            difficulty_est=0.5,
            proposer="director",
            context=GoalContext(place_node="sm64.castle", save_slot=None),
            verify=GoalVerification(
                clip_pre_s=1.0,
                clip_post_s=1.0,
                vlm_spotcheck_p=0.1,
            ),
        )
        ledger.append_goal(goal, event_id=f"goal:{goal.goal_id}")
        runner = S1SeedRunner(
            archive,
            _StartController(),
            RuntimeSeedLineageScope(archive),
            _Evidence(),
            ledger,
            run_id="run-observer-abort",
            config_hash="sha256:test-runtime",
            adapter="sm64",
            speed_x=4.0,
            max_simulated_ms=10_000,
            max_decisions=10,
            active_session_observer=_FailingAbortObserver(),
        )

        with pytest.raises(ValueError, match="primary seed failure") as raised:
            runner.run(_FailingPilot(), _LiveDevice(), goal)

        assert isinstance(raised.value.__cause__, RuntimeError)
        assert str(raised.value.__cause__) == "observer cleanup failure"
