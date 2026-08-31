from __future__ import annotations

from datetime import datetime, timezone
import json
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
from autodidact.memory import AuditRecord, Ledger
from autodidact.orchestrator import day_cycle_jobs as production
from autodidact.orchestrator.day_cycle_jobs import (
    LiveDayCycleResult,
    ProductionDayCycleJobs,
    RuntimeDayCycleCapabilityError,
    RuntimeDayCycleIntegrityError,
)
from autodidact.orchestrator.durable_day_cycle import DayCycleInvocation
from autodidact.selfplay import FrontierArchive


UTC = timezone.utc


def _goal(node_id: str) -> GoalSpec:
    return GoalSpec(
        goal_id="goal_reach_course",
        text="Reach the visible course",
        predicate=GoalPredicate(checker_id="sm64/reach@v1", params={}),
        difficulty_est=0.5,
        proposer="director",
        context=GoalContext(place_node=node_id, save_slot=None),
        verify=GoalVerification(
            clip_pre_s=1.0,
            clip_post_s=1.0,
            vlm_spotcheck_p=0.25,
        ),
    )


def _place() -> PlaceNode:
    embedding = np.arange(1, 385, dtype=np.float32)
    embedding /= np.linalg.norm(embedding)
    return PlaceNode(
        node_id="sm64.course.one",
        embedding=embedding,
        thumb_ref="artifact:course-one",
        name="First course",
        visits=1,
    )


def _entry(archive: FrontierArchive) -> tuple[object, GoalSpec]:
    place = _place()
    goal = _goal(place.node_id)
    meta = EpisodeMeta(
        episode_id="episode_actor_one",
        source="actor",
        config_hash="config-fixture",
        adapter="sm64",
        speed_x=4.0,
        save_slot_origin=None,
    )
    lineage = archive.begin_power_on_episode(meta, run_id="run-fixture")
    device = object()
    active = archive.activate_lineage(lineage, device=device)
    try:
        entry = archive.record_navigation_return(
            active,
            place,
            device=device,
            tier="B",
            navigation_goal=goal,
            observed_at_ms=2_500,
        )
    finally:
        archive.deactivate_lineage(active, device=device)
    return entry, goal


def _verdict(
    goal: GoalSpec,
    episode_id: str,
    result: str = "achieved",
    *,
    source: str = "vlm",
    flips: int = 0,
) -> Verdict:
    return Verdict(
        goal_id=goal.goal_id,
        episode_id=episode_id,
        result=result,
        confidence=0.98,
        source=source,
        evidence=(VerdictEvidence(t_ms=2_500, note="visible course scene"),),
        flips=flips,
    )


class _GoalEmbeddings:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def embed_goal(self, goal: GoalSpec) -> np.ndarray:
        self.calls.append(goal.goal_id)
        return np.linspace(-1.0, 1.0, 256, dtype=np.float32)


class _Courses:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def course_id_for(self, entry: object) -> str:
        entry_id = str(getattr(entry, "entry_id"))
        self.calls.append(entry_id)
        return "sm64.course.1"


class _ChangedCourses:
    def course_id_for(self, _entry: object) -> str:
        return "sm64.course.changed"


class _Durations:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def duration_ms_for(self, goal: GoalSpec, verdict: Verdict) -> int:
        assert goal.goal_id == verdict.goal_id
        self.calls.append(verdict.episode_id)
        return 2_500 if verdict.result == "achieved" else 3_000


class _RejectingDurations:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def duration_ms_for(self, goal: GoalSpec, verdict: Verdict) -> int:
        assert goal.goal_id == verdict.goal_id
        self.calls.append(verdict.episode_id)
        raise RuntimeDayCycleIntegrityError("fixture replay is not sealed")


def _invocation(callback: str, cycle_key: str) -> DayCycleInvocation:
    return DayCycleInvocation(
        cadence="hourly" if callback.startswith("consolidate_") else "nightly",
        cycle_key=cycle_key,
        due_at_utc=datetime(2026, 8, 30, 12, tzinfo=UTC),
        callback=callback,
        attempt=1,
    )


def _select_invocation(
    monkeypatch: pytest.MonkeyPatch,
    invocation: DayCycleInvocation,
) -> None:
    monkeypatch.setattr(
        production,
        "current_day_cycle_invocation",
        lambda: invocation,
    )


def _evidence_payload(audit: AuditRecord) -> dict[str, object]:
    digest = audit.evidence[0].sha256.removeprefix("sha256:")
    candidates = tuple(
        Path(audit.evidence[0].uri.removeprefix("file:///")).parent.glob(
            f"sha256-{digest}.json"
        )
    )
    if not candidates:
        # Windows file URIs percent-encode only characters that are not used by
        # these temporary paths; the fallback keeps the assertion platform-safe.
        candidates = tuple(Path.cwd().rglob(f"sha256-{digest}.json"))
    assert len(candidates) == 1
    return json.loads(candidates[0].read_text(encoding="utf-8"))


def test_hourly_jobs_incrementally_ingest_real_sources_and_restart(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    archive = FrontierArchive(tmp_path / "frontier.sqlite")
    entry, goal = _entry(archive)
    ledger = Ledger(tmp_path / "ledger.sqlite")
    ledger.append_goal(goal)
    ledger.append_verdict(_verdict(goal, "episode_actor_one"))
    embeddings = _GoalEmbeddings()
    durations = _Durations()
    courses = _Courses()
    root = tmp_path / "production-day-cycle"

    jobs = ProductionDayCycleJobs(
        root=root,
        ledger=ledger,
        archive=archive,
        goal_embeddings=embeddings,
        verdict_durations=durations,
        place_courses=courses,
    )
    bindings = jobs.bindings()
    skill_invocation = _invocation(
        "consolidate_skill_stats",
        "2026-08-30T12:00:00Z",
    )
    _select_invocation(monkeypatch, skill_invocation)
    bindings.consolidate_skill_stats()
    place_invocation = _invocation(
        "consolidate_place_graph",
        "2026-08-30T12:00:00Z",
    )
    _select_invocation(monkeypatch, place_invocation)
    bindings.consolidate_place_graph()

    skill = jobs.skill_library.skills()[0]
    assert (skill.n, skill.n_success, skill.dur_ms_p50) == (1, 1, 2_500)
    assert skill.context_sig == getattr(entry, "archive_key")
    graph_node = jobs.place_graph.get_node("sm64.course.one")
    assert graph_node is not None
    assert graph_node.model_dump(exclude={"embedding"}) == getattr(
        entry, "place_node"
    ).model_dump(exclude={"embedding"})
    assert np.array_equal(graph_node.embedding, getattr(entry, "place_node").embedding)
    assert jobs.place_graph.course_of("sm64.course.one") == "sm64.course.1"
    assert embeddings.calls == [goal.goal_id]
    assert durations.calls == ["episode_actor_one"]
    assert courses.calls == [getattr(entry, "entry_id")]

    # The exact durable invocation is an outbox key. Repeating it does not
    # rerun either projection or append another ledger event.
    _select_invocation(monkeypatch, skill_invocation)
    bindings.consolidate_skill_stats()
    _select_invocation(monkeypatch, place_invocation)
    bindings.consolidate_place_graph()
    assert embeddings.calls == [goal.goal_id]
    assert durations.calls == ["episode_actor_one"]
    assert courses.calls == [getattr(entry, "entry_id")]
    assert len(ledger.records(kind="audit")) == 2
    jobs.close()

    # A reopened projector resumes after its ledger high-water and applies one
    # newly appended failed attempt without replaying the achieved attempt.
    ledger.append_verdict(_verdict(goal, "episode_actor_two", result="failed"))
    reopened = ProductionDayCycleJobs(
        root=root,
        ledger=ledger,
        archive=archive,
        goal_embeddings=embeddings,
        verdict_durations=durations,
        place_courses=courses,
    )
    second = _invocation(
        "consolidate_skill_stats",
        "2026-08-30T13:00:00Z",
    )
    _select_invocation(monkeypatch, second)
    reopened.bindings().consolidate_skill_stats()
    restored = reopened.skill_library.skills()[0]
    assert (restored.n, restored.n_success, restored.dur_ms_p50) == (2, 1, 2_500)
    attempts = reopened.skill_library.attempts()
    assert len({attempt.attempt_id for attempt in attempts}) == 2
    assert durations.calls == ["episode_actor_one", "episode_actor_two"]

    receipt = ledger.get(f"audit:{second.idempotency_key}")
    assert receipt is not None
    assert isinstance(receipt.payload, AuditRecord)
    evidence = _evidence_payload(receipt.payload)
    assert evidence["high_water"].startswith("ledger_sequence:")
    assert evidence["counts"]["new_attempts"] == 1
    assert len(evidence["details"]["ledger_head_sha256"]) == 64
    assert receipt.payload.evidence[0].sha256.endswith(
        Path(receipt.payload.evidence[0].uri).stem.removeprefix("sha256-")
    )
    reopened.close()
    ledger.close()
    archive.close()


def test_place_projection_revalidates_prior_course_assignment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    archive = FrontierArchive(tmp_path / "frontier.sqlite")
    entry, _goal_spec = _entry(archive)
    ledger = Ledger(tmp_path / "ledger.sqlite")
    root = tmp_path / "production-day-cycle"
    first = ProductionDayCycleJobs(
        root=root,
        ledger=ledger,
        archive=archive,
        goal_embeddings=None,
        verdict_durations=None,
        place_courses=_Courses(),
    )
    first_invocation = _invocation(
        "consolidate_place_graph",
        "2026-08-30T12:00:00Z",
    )
    _select_invocation(monkeypatch, first_invocation)
    first.consolidate_place_graph()
    assert first.place_graph.course_of(entry.place_node.node_id) == "sm64.course.1"
    first.close()

    reopened = ProductionDayCycleJobs(
        root=root,
        ledger=ledger,
        archive=archive,
        goal_embeddings=None,
        verdict_durations=None,
        place_courses=_ChangedCourses(),
    )
    second_invocation = _invocation(
        "consolidate_place_graph",
        "2026-08-30T13:00:00Z",
    )
    _select_invocation(monkeypatch, second_invocation)
    try:
        with pytest.raises(
            RuntimeDayCycleIntegrityError,
            match="place-course projection changed",
        ) as caught:
            reopened.consolidate_place_graph()
        assert caught.value.__cause__ is not None
    finally:
        reopened.close()
        ledger.close()
        archive.close()


def test_skill_consolidation_excludes_unstable_and_undecided_histories(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    archive = FrontierArchive(tmp_path / "frontier.sqlite")
    ledger = Ledger(tmp_path / "ledger.sqlite")
    goal = _goal("sm64.course.one")
    ledger.append_goal(goal)
    ledger.append_verdict(
        _verdict(
            goal,
            "episode_disagreement",
            source="checker",
        )
    )
    ledger.append_verdict(
        _verdict(
            goal,
            "episode_disagreement",
            result="failed",
            source="auditor",
        )
    )
    ledger.append_verdict(
        _verdict(
            goal,
            "episode_flip",
            source="checker",
            flips=1,
        )
    )
    ledger.append_verdict(
        _verdict(
            goal,
            "episode_undecided",
            result="undecided",
            source="checker",
        )
    )
    embeddings = _GoalEmbeddings()
    durations = _Durations()
    jobs = ProductionDayCycleJobs(
        root=tmp_path / "production-day-cycle",
        ledger=ledger,
        archive=archive,
        goal_embeddings=embeddings,
        verdict_durations=durations,
        place_courses=_Courses(),
    )
    try:
        invocation = _invocation(
            "consolidate_skill_stats",
            "2026-08-30T12:00:00Z",
        )
        _select_invocation(monkeypatch, invocation)
        jobs.bindings().consolidate_skill_stats()

        assert jobs.skill_library.skills() == ()
        assert jobs.skill_library.attempts() == ()
        assert embeddings.calls == []
        assert durations.calls == []
        receipt = ledger.get(f"audit:{invocation.idempotency_key}")
        assert receipt is not None
        assert isinstance(receipt.payload, AuditRecord)
        counts = _evidence_payload(receipt.payload)["counts"]
        assert counts == {
            "cross_source_decisive_disagreements": 1,
            "eligible_verdicts": 0,
            "histories_with_flips": 1,
            "ignored_undecided_verdicts": 1,
            "ignored_unstable_verdicts": 2,
            "ledger_records_scanned": 5,
            "new_attempts": 0,
            "new_skills": 0,
            "total_attempts": 0,
            "total_skills": 0,
            "verdict_histories_seen": 3,
            "verdicts_seen": 4,
        }
    finally:
        jobs.close()
        ledger.close()
        archive.close()


def test_skill_consolidation_validates_replay_before_any_derived_write(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    archive = FrontierArchive(tmp_path / "frontier.sqlite")
    _entry(archive)
    ledger = Ledger(tmp_path / "ledger.sqlite")
    goal = _goal("sm64.course.one")
    ledger.append_goal(goal)
    ledger.append_verdict(_verdict(goal, "episode_actor_one"))
    embeddings = _GoalEmbeddings()
    durations = _RejectingDurations()
    jobs = ProductionDayCycleJobs(
        root=tmp_path / "production-day-cycle",
        ledger=ledger,
        archive=archive,
        goal_embeddings=embeddings,
        verdict_durations=durations,
        place_courses=_Courses(),
    )
    try:
        invocation = _invocation(
            "consolidate_skill_stats",
            "2026-08-30T12:00:00Z",
        )
        _select_invocation(monkeypatch, invocation)
        with pytest.raises(RuntimeDayCycleIntegrityError, match="not sealed"):
            jobs.bindings().consolidate_skill_stats()

        assert durations.calls == ["episode_actor_one"]
        assert embeddings.calls == []
        assert jobs.skill_library.skills() == ()
        assert jobs.skill_library.attempts() == ()
        assert jobs._state.ledger_high_water() == 0
        assert (
            jobs._state._execute(
                "SELECT COUNT(*) FROM day_cycle_skill_contexts"
            ).fetchone()[0]
            == 0
        )
        assert ledger.get(f"audit:{invocation.idempotency_key}") is None
    finally:
        jobs.close()
        ledger.close()
        archive.close()


def test_skill_consolidation_quarantines_auditor_retracted_history(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    archive = FrontierArchive(tmp_path / "frontier.sqlite")
    _entry(archive)
    ledger = Ledger(tmp_path / "ledger.sqlite")
    goal = _goal("sm64.course.one")
    ledger.append_goal(goal)
    ledger.append_verdict(_verdict(goal, "episode_actor_one"))
    ledger.append_verdict(
        _verdict(
            goal,
            "episode_actor_one",
            result="undecided",
            source="auditor",
            flips=1,
        )
    )
    embeddings = _GoalEmbeddings()
    durations = _Durations()
    jobs = ProductionDayCycleJobs(
        root=tmp_path / "production-day-cycle",
        ledger=ledger,
        archive=archive,
        goal_embeddings=embeddings,
        verdict_durations=durations,
        place_courses=_Courses(),
    )
    try:
        invocation = _invocation(
            "consolidate_skill_stats",
            "2026-08-30T12:00:00Z",
        )
        _select_invocation(monkeypatch, invocation)
        jobs.bindings().consolidate_skill_stats()

        assert embeddings.calls == []
        assert durations.calls == []
        assert jobs.skill_library.skills() == ()
        assert jobs.skill_library.attempts() == ()
        assert jobs._state.ledger_high_water() == 3
        receipt = ledger.get(f"audit:{invocation.idempotency_key}")
        assert receipt is not None
        assert isinstance(receipt.payload, AuditRecord)
        counts = _evidence_payload(receipt.payload)["counts"]
        assert counts["histories_with_flips"] == 1
        assert counts["ignored_unstable_verdicts"] == 1
        assert counts["eligible_verdicts"] == 0
    finally:
        jobs.close()
        ledger.close()
        archive.close()


def test_later_auditor_disagreement_does_not_rewrite_projected_attempt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    archive = FrontierArchive(tmp_path / "frontier.sqlite")
    ledger = Ledger(tmp_path / "ledger.sqlite")
    goal = _goal("sm64.course.one")
    ledger.append_goal(goal)
    ledger.append_verdict(_verdict(goal, "episode_later_drift", source="checker"))
    embeddings = _GoalEmbeddings()
    durations = _Durations()
    jobs = ProductionDayCycleJobs(
        root=tmp_path / "production-day-cycle",
        ledger=ledger,
        archive=archive,
        goal_embeddings=embeddings,
        verdict_durations=durations,
        place_courses=_Courses(),
    )
    try:
        first = _invocation(
            "consolidate_skill_stats",
            "2026-08-30T12:00:00Z",
        )
        _select_invocation(monkeypatch, first)
        jobs.bindings().consolidate_skill_stats()
        assert len(jobs.skill_library.attempts()) == 1
        assert durations.calls == ["episode_later_drift"]

        ledger.append_verdict(
            _verdict(
                goal,
                "episode_later_drift",
                result="failed",
                source="auditor",
            )
        )
        second = _invocation(
            "consolidate_skill_stats",
            "2026-08-30T13:00:00Z",
        )
        _select_invocation(monkeypatch, second)
        jobs.bindings().consolidate_skill_stats()

        attempts = jobs.skill_library.attempts()
        assert len(attempts) == 1
        assert attempts[0].success
        assert durations.calls == ["episode_later_drift"]
        receipt = ledger.get(f"audit:{second.idempotency_key}")
        assert receipt is not None
        assert isinstance(receipt.payload, AuditRecord)
        counts = _evidence_payload(receipt.payload)["counts"]
        assert counts["cross_source_decisive_disagreements"] == 1
        assert counts["ignored_unstable_verdicts"] == 1
        assert counts["eligible_verdicts"] == 0
        assert counts["new_attempts"] == 0
    finally:
        jobs.close()
        ledger.close()
        archive.close()


class _Auditor:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def run_auditor(self, invocation: DayCycleInvocation) -> LiveDayCycleResult:
        self.calls.append(invocation.idempotency_key)
        return LiveDayCycleResult(
            component="vlm_clip_auditor",
            status="skipped_no_eligible_inputs",
            counts={"eligible_inputs": 0, "clips_checked": 0},
            high_water="ledger_sequence:0",
            details={"verdict_query_sha256": "0" * 64},
        )


def test_missing_nightly_capability_is_red_but_live_empty_result_is_audited(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    archive = FrontierArchive(tmp_path / "frontier.sqlite")
    ledger = Ledger(tmp_path / "ledger.sqlite")
    embeddings = _GoalEmbeddings()
    durations = _Durations()
    courses = _Courses()
    root = tmp_path / "production-day-cycle"
    invocation = _invocation("run_auditor", "2026-08-30")
    _select_invocation(monkeypatch, invocation)

    missing = ProductionDayCycleJobs(
        root=root,
        ledger=ledger,
        archive=archive,
        goal_embeddings=embeddings,
        verdict_durations=durations,
        place_courses=courses,
    )
    with pytest.raises(RuntimeDayCycleCapabilityError, match="live Auditor"):
        missing.bindings().run_auditor()
    assert ledger.records(kind="audit") == ()
    missing.close()

    auditor = _Auditor()
    live = ProductionDayCycleJobs(
        root=root,
        ledger=ledger,
        archive=archive,
        goal_embeddings=embeddings,
        verdict_durations=durations,
        place_courses=courses,
        auditor=auditor,
    )
    live.bindings().run_auditor()
    live.bindings().run_auditor()
    assert auditor.calls == [invocation.idempotency_key]
    records = ledger.records(kind="audit")
    assert len(records) == 1
    assert isinstance(records[0].payload, AuditRecord)
    assert "skipped_no_eligible_inputs" in records[0].payload.finding
    assert "eligible_inputs=0" in records[0].payload.finding
    evidence = _evidence_payload(records[0].payload)
    assert evidence["component"] == "vlm_clip_auditor"
    assert evidence["status"] == "skipped_no_eligible_inputs"

    live.close()
    ledger.close()
    archive.close()


def test_empty_result_requires_exact_live_eligibility_count() -> None:
    with pytest.raises(ValueError, match="eligible_inputs=0"):
        LiveDayCycleResult(
            component="auditor",
            status="skipped_no_eligible_inputs",
            counts={"clips_checked": 0},
            high_water="ledger_sequence:0",
        )
