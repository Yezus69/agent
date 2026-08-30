from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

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
from autodidact.memory import Ledger
from autodidact.orchestrator.durable_day_cycle import DiscoveryStallClock
from autodidact.orchestrator.p_learn import PLearnMetrics
from autodidact.orchestrator.tripwire_telemetry import (
    RollingTripwireTelemetry,
    TripwireTelemetryError,
    TripwireTelemetryPolicy,
)
from autodidact.selfplay import FrontierArchive


@dataclass
class _Clock:
    current: datetime

    def __call__(self) -> datetime:
        return self.current

    def advance(self, seconds: float) -> None:
        self.current += timedelta(seconds=seconds)


@dataclass
class _Sources:
    learner: PLearnMetrics
    discovery_clock: DiscoveryStallClock
    latency_ms: float | None = None

    def learner_metrics(self) -> PLearnMetrics:
        return self.learner

    def discovery(self) -> DiscoveryStallClock:
        return self.discovery_clock

    def latency(self) -> float | None:
        return self.latency_ms


def _goal(goal_id: str = "goal-1", *, place: str = "sm64.castle") -> GoalSpec:
    return GoalSpec(
        goal_id=goal_id,
        text="Reach the visible course",
        predicate=GoalPredicate(checker_id="sm64/course-entry@v1", params={}),
        difficulty_est=0.4,
        proposer="director",
        context=GoalContext(place_node=place, save_slot=None),
        verify=GoalVerification(
            clip_pre_s=1.0,
            clip_post_s=1.0,
            vlm_spotcheck_p=1.0,
        ),
    )


def _verdict(
    goal_id: str,
    episode_id: str,
    *,
    source: str,
    result: str,
) -> Verdict:
    return Verdict(
        goal_id=goal_id,
        episode_id=episode_id,
        result=result,
        confidence=0.9,
        source=source,
        evidence=(VerdictEvidence(t_ms=100, note="visible evidence"),),
        flips=0,
    )


def _telemetry(
    tmp_path: Path,
    clock: _Clock,
    sources: _Sources,
    *,
    policy: TripwireTelemetryPolicy | None = None,
    goal_family=None,
) -> tuple[RollingTripwireTelemetry, Ledger, FrontierArchive]:
    ledger = Ledger(tmp_path / "ledger.sqlite", clock=clock)
    archive = FrontierArchive(tmp_path / "frontier.sqlite")
    telemetry = RollingTripwireTelemetry(
        ledger=ledger,
        archive=archive,
        learner_metrics=sources.learner_metrics,
        discovery=sources.discovery,
        act_latency_p99_ms=sources.latency,
        intrinsic_reward_channel="intrinsic/disagreement@v1",
        initial_stall_region="sm64.power-on",
        run_started_at=clock.current,
        goal_family=goal_family,
        policy=policy,
        clock=clock,
    )
    return telemetry, ledger, archive


def test_snapshot_preserves_unknowns_and_uses_durable_discovery_clock(
    tmp_path: Path,
) -> None:
    started = datetime(2030, 1, 1, tzinfo=timezone.utc)
    clock = _Clock(started)
    sources = _Sources(
        PLearnMetrics(),
        DiscoveryStallClock("sm64.first-course", started, True, None),
    )
    telemetry, ledger, archive = _telemetry(tmp_path, clock, sources)

    clock.advance(30.0)
    snapshot = telemetry.snapshot()

    assert snapshot.inputs.judge_channels == {}
    assert snapshot.inputs.audit_goal_families == {}
    assert snapshot.inputs.reward_channels == {}
    assert snapshot.inputs.act_latency_p99_ms is None
    assert snapshot.inputs.actor_entropy is None
    assert snapshot.inputs.self_imitation_loss_increasing is False
    assert snapshot.inputs.rl_return_flat is False
    assert snapshot.inputs.seconds_without_frontier == 30.0
    assert snapshot.inputs.stall_region == "sm64.power-on"
    assert snapshot.inputs.discovery_target == "sm64.first-course"
    assert snapshot.inputs.discovery_elapsed_seconds == 30.0
    assert snapshot.inputs.discovery_reached is False
    assert snapshot.metrics.collapse_trend_ready is False
    assert snapshot.metrics.available_signals == frozenset(
        {"frontier", "discovery_stall"}
    )

    sources.discovery_clock = DiscoveryStallClock(
        "sm64.first-course",
        None,
        False,
        clock.current,
    )
    reached = telemetry.snapshot()
    assert reached.inputs.discovery_target is None
    assert reached.inputs.discovery_elapsed_seconds is None
    assert reached.inputs.discovery_reached is True

    ledger.close()
    archive.close()


def test_learner_window_derives_reward_spike_and_collapse_without_defaults(
    tmp_path: Path,
) -> None:
    started = datetime(2030, 1, 1, tzinfo=timezone.utc)
    clock = _Clock(started)
    sources = _Sources(PLearnMetrics(), DiscoveryStallClock(None, None, False, None))
    policy = TripwireTelemetryPolicy(
        max_history_samples=5,
        reward_min_baseline_samples=2,
        collapse_window_samples=4,
        collapse_min_samples=4,
    )
    telemetry, ledger, archive = _telemetry(
        tmp_path,
        clock,
        sources,
        policy=policy,
    )

    losses = (1.0, 1.1, 2.0, 2.2)
    returns = (10.0, 10.02, 10.01, 10.02)
    rewards = (1.0, 1.0, 1.0, 6.0)
    for update, (loss, actor_return, reward) in enumerate(
        zip(losses, returns, rewards),
        start=1,
    ):
        clock.advance(1.0)
        sources.learner = PLearnMetrics(
            update_count=update,
            actor_entropy=0.4,
            actor_mean_return=actor_return,
            actor_imitation=loss,
            intrinsic_issued_mean=reward,
        )
        assert telemetry.observe_learner(sources.learner) is True

    sources.latency_ms = 37.5
    snapshot = telemetry.snapshot()
    reward = snapshot.inputs.reward_channels["intrinsic/disagreement@v1"]
    assert reward.current == 6.0
    assert reward.median_24h == 1.0
    assert snapshot.inputs.actor_entropy == 0.4
    assert snapshot.inputs.act_latency_p99_ms == 37.5
    assert snapshot.inputs.self_imitation_loss_increasing is True
    assert snapshot.inputs.rl_return_flat is True
    assert snapshot.metrics.collapse_trend_ready is True
    assert snapshot.metrics.collapse_pair_samples == 4

    for update in (5, 6, 7):
        clock.advance(1.0)
        sources.learner = PLearnMetrics(
            update_count=update,
            actor_entropy=0.3,
            actor_mean_return=10.0,
            actor_imitation=2.2,
            intrinsic_issued_mean=1.0,
        )
        telemetry.observe_learner(sources.learner)
    bounded = telemetry.snapshot()
    assert bounded.metrics.learner_history_samples == policy.max_history_samples
    assert bounded.metrics.reward_history_samples == policy.max_history_samples

    with pytest.raises(TripwireTelemetryError, match="update_count regressed"):
        telemetry.observe_learner(PLearnMetrics(update_count=6))

    ledger.close()
    archive.close()


def test_verified_ledger_pairs_drive_bounded_disagreement_windows(
    tmp_path: Path,
) -> None:
    started = datetime(2030, 1, 1, tzinfo=timezone.utc)
    clock = _Clock(started)
    sources = _Sources(PLearnMetrics(), DiscoveryStallClock(None, None, False, None))
    policy = TripwireTelemetryPolicy(
        comparison_window_seconds=10.0,
        max_history_samples=5,
        reward_min_baseline_samples=2,
        collapse_window_samples=4,
        collapse_min_samples=4,
    )
    telemetry, ledger, archive = _telemetry(
        tmp_path,
        clock,
        sources,
        policy=policy,
        goal_family=lambda goal: f"{goal.proposer}:{goal.context.place_node}",
    )
    goal = _goal()
    ledger.append_goal(goal)

    for source, result in (
        ("checker", "achieved"),
        ("vlm", "failed"),
        ("auditor", "failed"),
    ):
        clock.advance(1.0)
        ledger.append_verdict(
            _verdict(goal.goal_id, "episode-1", source=source, result=result)
        )
    for source, result in (
        ("checker", "achieved"),
        ("vlm", "achieved"),
        ("auditor", "failed"),
    ):
        clock.advance(1.0)
        ledger.append_verdict(
            _verdict(goal.goal_id, "episode-2", source=source, result=result)
        )

    snapshot = telemetry.snapshot()
    assert snapshot.inputs.judge_channels[goal.predicate.checker_id].total == 2
    assert snapshot.inputs.judge_channels[goal.predicate.checker_id].disagreements == 1
    family = "director:sm64.castle"
    assert snapshot.inputs.audit_goal_families[family].total == 2
    assert snapshot.inputs.audit_goal_families[family].disagreements == 1
    assert snapshot.metrics.pending_verdict_attempts == 0
    assert snapshot.metrics.checker_channels == frozenset({goal.predicate.checker_id})
    assert snapshot.metrics.goal_families == frozenset({family})

    clock.advance(11.0)
    expired = telemetry.snapshot()
    assert expired.inputs.judge_channels == {}
    assert expired.inputs.audit_goal_families == {}
    assert "judge_drift" not in expired.metrics.available_signals
    assert "audit_drift" not in expired.metrics.available_signals

    ledger.close()
    archive.close()


def test_frontier_elapsed_and_action_region_come_from_durable_archive(
    tmp_path: Path,
) -> None:
    actual = datetime.now(timezone.utc)
    clock = _Clock(actual)
    sources = _Sources(PLearnMetrics(), DiscoveryStallClock(None, None, False, None))
    ledger = Ledger(tmp_path / "ledger.sqlite", clock=clock)
    archive = FrontierArchive(tmp_path / "frontier.sqlite")
    telemetry = RollingTripwireTelemetry(
        ledger=ledger,
        archive=archive,
        learner_metrics=sources.learner_metrics,
        discovery=sources.discovery,
        act_latency_p99_ms=sources.latency,
        intrinsic_reward_channel="intrinsic/disagreement@v1",
        initial_stall_region="sm64.power-on",
        run_started_at=actual - timedelta(seconds=120.0),
        clock=clock,
    )
    assert telemetry.snapshot().inputs.seconds_without_frontier == 120.0

    meta = EpisodeMeta(
        episode_id="episode-frontier",
        source="actor",
        config_hash="sha256:" + "a" * 64,
        adapter="sm64",
        speed_x=4.0,
        save_slot_origin=None,
    )
    lineage = archive.begin_power_on_episode(meta, run_id="run-frontier")
    device = object()
    archive.activate_lineage(lineage, device=device)
    embedding = np.zeros(384, dtype=np.float32)
    embedding[0] = 1.0
    place = PlaceNode(
        node_id="sm64.castle-lobby",
        embedding=embedding,
        thumb_ref="evidence:castle-lobby",
        name="Castle lobby",
        visits=1,
    )
    goal = _goal("return-castle", place=place.node_id)
    archive.record_navigation_return(
        lineage,
        place,
        device=device,
        tier="B",
        navigation_goal=goal,
        observed_at_ms=1_000,
    )
    archive.deactivate_lineage(lineage, device=device)

    clock.current = datetime.now(timezone.utc) + timedelta(seconds=2.0)
    snapshot = telemetry.snapshot()
    assert snapshot.metrics.frontier_entries == 1
    assert snapshot.metrics.latest_frontier_at_utc is not None
    assert snapshot.inputs.stall_region == place.node_id
    assert snapshot.inputs.seconds_without_frontier is not None
    assert snapshot.inputs.seconds_without_frontier == pytest.approx(2.0, abs=1.0)

    ledger.close()
    archive.close()


def test_pending_verdict_attempts_are_bounded_and_evictions_are_visible(
    tmp_path: Path,
) -> None:
    started = datetime(2030, 1, 1, tzinfo=timezone.utc)
    clock = _Clock(started)
    sources = _Sources(PLearnMetrics(), DiscoveryStallClock(None, None, False, None))
    policy = TripwireTelemetryPolicy(
        max_history_samples=5,
        max_pending_verdict_attempts=2,
        max_goal_records=2,
        reward_min_baseline_samples=2,
        collapse_window_samples=4,
        collapse_min_samples=4,
    )
    telemetry, ledger, archive = _telemetry(
        tmp_path,
        clock,
        sources,
        policy=policy,
    )
    for index in range(3):
        goal = _goal(f"goal-{index}")
        ledger.append_goal(goal)
        ledger.append_verdict(
            _verdict(
                goal.goal_id,
                f"episode-{index}",
                source="checker",
                result="achieved",
            )
        )

    snapshot = telemetry.snapshot()
    assert snapshot.metrics.pending_verdict_attempts == 2
    assert snapshot.metrics.evicted_unpaired_attempts == 1
    assert snapshot.inputs.judge_channels == {}

    ledger.close()
    archive.close()
