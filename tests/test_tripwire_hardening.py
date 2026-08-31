from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from autodidact.memory import Ledger
from autodidact.orchestrator.tripwires import (
    DisagreementRate,
    LatencySpeedPolicy,
    Tripwire,
    TripwireAction,
    TripwireCheckpoint,
    TripwireController,
    TripwireEvaluation,
    TripwireInputs,
    TripwireState,
    TripwireThresholds,
    evaluate_tripwires,
)
from autodidact.orchestrator.tripwire_store import (
    SQLiteTripwireStateStore,
    TripwireStateStoreBusyError,
    TripwireStateStoreConflictError,
    TripwireStateStoreIntegrityError,
)


def _thresholds() -> TripwireThresholds:
    return TripwireThresholds(
        judge_drift_max_disagreement=0.05,
        audit_drift_max_disagreement=0.10,
        reward_spike_max_median_multiple=5.0,
        stuck_max_seconds_without_frontier=60.0,
        discovery_stall_max_seconds=60.0,
        latency_p99_max_ms=35.0,
        latency_persistence_samples=3,
        collapse_actor_entropy_floor=3.0,
        collapse_min_learner_updates=5000,
        audit_drift_pause_seconds=3600.0,
    )


def _multiple_breaches() -> TripwireInputs:
    return TripwireInputs(
        judge_channels={},
        audit_goal_families={
            "navigation": DisagreementRate(total=10, disagreements=2),
        },
        reward_channels={},
        actor_entropy=1.0,
        learner_updates=5000,
    )


def test_tripwire_rejects_state_below_configured_speed_floor() -> None:
    with pytest.raises(ValueError, match="below the configured minimum_speed_x"):
        evaluate_tripwires(
            TripwireState.initial(0.5),
            TripwireInputs(
                judge_channels={},
                audit_goal_families={},
                reward_channels={},
                act_latency_p99_ms=100.0,
            ),
            _thresholds(),
            LatencySpeedPolicy(minimum_speed_x=1.0, reduction_factor=0.5),
            incident_namespace="test_run:invalid_speed_floor",
        )


def test_collapse_alarm_persists_canonical_fixed_reference_evidence() -> None:
    evidence = '{"reference_id":"' + ("a" * 64) + '","schema_version":1}'
    evaluation = evaluate_tripwires(
        TripwireState.initial(8.0),
        TripwireInputs(
            judge_channels={},
            audit_goal_families={},
            reward_channels={},
            actor_entropy=1.0,
            learner_updates=5000,
            self_imitation_loss_increasing=True,
            rl_return_flat=True,
            collapse_evidence_json=evidence,
        ),
        _thresholds(),
        LatencySpeedPolicy(1.0, 0.5),
        incident_namespace="test_run:collapse_evidence",
    )

    assert len(evaluation.decisions) == 1
    decision = evaluation.decisions[0]
    assert decision.tripwire is Tripwire.COLLAPSE
    assert decision.alarm is not None
    assert f"fixed_reference_evidence={evidence}" in decision.alarm.detail


def test_pending_collapse_replay_preserves_exact_reference_evidence(
    tmp_path: Path,
) -> None:
    evidence = '{"reference_id":"' + ("b" * 64) + '","schema_version":1}'
    inputs = TripwireInputs(
        judge_channels={},
        audit_goal_families={},
        reward_channels={},
        actor_entropy=1.0,
        learner_updates=5000,
        self_imitation_loss_increasing=True,
        rl_return_flat=True,
        collapse_evidence_json=evidence,
    )
    ledger_path = tmp_path / "ledger.sqlite"
    store_path = tmp_path / "tripwire.sqlite"

    def unavailable(_decision) -> None:
        raise RuntimeError("halt unavailable")

    with (
        Ledger(ledger_path) as ledger,
        SQLiteTripwireStateStore(store_path) as state_store,
    ):
        controller = TripwireController(
            state=TripwireState.initial(8.0),
            thresholds=_thresholds(),
            speed_policy=LatencySpeedPolicy(1.0, 0.5),
            incident_namespace="test_run:collapse_replay",
            state_store=state_store,
            ledger=ledger,
            action_sink=unavailable,
        )
        with pytest.raises(RuntimeError, match="halt unavailable"):
            controller.observe(inputs)
        pending = state_store.verify_integrity().pending
        assert pending is not None
        pending_detail = pending.decisions[0].alarm
        assert pending_detail is not None
        assert f"fixed_reference_evidence={evidence}" in pending_detail.detail

    replayed = []
    with (
        Ledger(ledger_path) as ledger,
        SQLiteTripwireStateStore(store_path) as state_store,
    ):
        TripwireController(
            state=TripwireState.initial(8.0),
            thresholds=_thresholds(),
            speed_policy=LatencySpeedPolicy(1.0, 0.5),
            incident_namespace="test_run:collapse_replay",
            state_store=state_store,
            ledger=ledger,
            action_sink=replayed.append,
        )
        assert state_store.verify_integrity().pending is None

    assert len(replayed) == 1
    assert replayed[0].alarm is not None
    assert replayed[0].alarm.detail == pending_detail.detail


def test_tripwire_store_requires_exact_staged_generation(tmp_path: Path) -> None:
    initial = TripwireState.initial(8.0)
    evaluation = TripwireEvaluation(initial, ())
    with SQLiteTripwireStateStore(tmp_path / "tripwire.sqlite") as state_store:
        checkpoint = state_store.load_or_initialize(
            incident_namespace="test_run:cas",
            configuration_sha256="0" * 64,
            initial_state=initial,
        )
        assert checkpoint.generation == 0

        with pytest.raises(
            TripwireStateStoreConflictError,
            match="pending tripwire evaluation does not match",
        ):
            state_store.commit(evaluation, expected_generation=0)
        with pytest.raises(TripwireStateStoreConflictError, match="before staging"):
            state_store.stage(evaluation, expected_generation=999)

        staged = state_store.stage(evaluation, expected_generation=0)
        assert staged.generation == 1
        with pytest.raises(TripwireStateStoreConflictError, match="before staging"):
            state_store.stage(evaluation, expected_generation=0)
        with pytest.raises(TripwireStateStoreConflictError, match="before commit"):
            state_store.commit(evaluation, expected_generation=0)

        committed = state_store.commit(evaluation, expected_generation=1)
        assert committed.generation == 2
        assert committed.pending is None


def test_tripwire_store_enforces_one_live_controller(tmp_path: Path) -> None:
    path = tmp_path / "tripwire.sqlite"
    first = SQLiteTripwireStateStore(path)
    try:
        with pytest.raises(
            TripwireStateStoreBusyError, match="another live controller"
        ):
            SQLiteTripwireStateStore(path)
    finally:
        first.close()

    with SQLiteTripwireStateStore(path):
        pass


def test_tripwire_store_rejects_an_impossible_transition_phase(
    tmp_path: Path,
) -> None:
    path = tmp_path / "tripwire.sqlite"
    initial = TripwireState.initial(8.0)
    with SQLiteTripwireStateStore(path) as state_store:
        state_store.load_or_initialize(
            incident_namespace="test_run:phase",
            configuration_sha256="0" * 64,
            initial_state=initial,
        )

    with sqlite3.connect(path) as connection:
        connection.execute(
            "UPDATE tripwire_checkpoint SET generation = 1 WHERE singleton = 1"
        )

    with SQLiteTripwireStateStore(path) as state_store:
        with pytest.raises(
            TripwireStateStoreIntegrityError,
            match="invalid transition phase",
        ):
            state_store.load_or_initialize(
                incident_namespace="test_run:phase",
                configuration_sha256="0" * 64,
                initial_state=initial,
            )


def test_tripwire_store_rejects_mutated_pending_content(tmp_path: Path) -> None:
    path = tmp_path / "tripwire.sqlite"
    initial = TripwireState.initial(8.0)
    evaluation = TripwireEvaluation(initial, ())
    with SQLiteTripwireStateStore(path) as state_store:
        state_store.load_or_initialize(
            incident_namespace="test_run:digest",
            configuration_sha256="0" * 64,
            initial_state=initial,
        )
        state_store.stage(evaluation, expected_generation=0)

    with sqlite3.connect(path) as connection:
        connection.execute(
            "UPDATE tripwire_checkpoint SET pending_json = '{}' WHERE singleton = 1"
        )

    with SQLiteTripwireStateStore(path) as state_store:
        with pytest.raises(
            TripwireStateStoreIntegrityError,
            match="content digest does not match",
        ):
            state_store.load_or_initialize(
                incident_namespace="test_run:digest",
                configuration_sha256="0" * 64,
                initial_state=initial,
            )


def test_controller_rejects_unsafe_state_loaded_by_custom_store() -> None:
    unsafe = TripwireCheckpoint(
        generation=0,
        state=TripwireState.initial(0.5),
        pending=None,
    )

    class UnsafeStore:
        def load_or_initialize(self, **_kwargs):
            return unsafe

        def stage(self, *_args, **_kwargs):
            raise AssertionError("unsafe state reached staging")

        def commit(self, *_args, **_kwargs):
            raise AssertionError("unsafe state reached commit")

    class UnusedLedger:
        def append_alarm(self, *_args, **_kwargs):
            raise AssertionError("unsafe state reached ledger")

    with pytest.raises(ValueError, match="durable tripwire state speed_x"):
        TripwireController(
            state=TripwireState.initial(8.0),
            thresholds=_thresholds(),
            speed_policy=LatencySpeedPolicy(1.0, 0.5),
            incident_namespace="test_run:unsafe_store",
            state_store=UnsafeStore(),
            ledger=UnusedLedger(),
            action_sink=lambda _decision: None,
        )


def test_failing_tripwire_action_does_not_starve_later_safeguards(
    tmp_path: Path,
) -> None:
    initial = TripwireState.initial(8.0)
    actions = []
    fail_once = True

    def action_sink(decision) -> None:
        nonlocal fail_once
        actions.append(decision)
        if fail_once:
            fail_once = False
            raise RuntimeError("first safeguard unavailable")

    with (
        Ledger(tmp_path / "ledger.sqlite") as ledger,
        SQLiteTripwireStateStore(tmp_path / "tripwire.sqlite") as state_store,
    ):
        controller = TripwireController(
            state=initial,
            thresholds=_thresholds(),
            speed_policy=LatencySpeedPolicy(1.0, 0.5),
            incident_namespace="test_run:independent_actions",
            state_store=state_store,
            ledger=ledger,
            action_sink=action_sink,
        )

        with pytest.raises(RuntimeError, match="first safeguard unavailable"):
            controller.observe(_multiple_breaches())

        assert controller.state == initial
        assert [decision.tripwire for decision in actions] == [
            Tripwire.AUDIT_DRIFT,
            Tripwire.COLLAPSE,
        ]
        assert actions[-1].action is TripwireAction.HALT_TRAINING

        replayed = controller.observe(
            TripwireInputs(
                judge_channels={},
                audit_goal_families={},
                reward_channels={},
            )
        )

        assert tuple(actions[-2:]) == replayed
        assert len(ledger.records(kind="alarm")) == 2
        assert not controller.state.active_keys


def test_pending_recovery_does_not_discard_the_current_safety_observation(
    tmp_path: Path,
) -> None:
    fail_once = True
    actions = []

    def action_sink(decision) -> None:
        nonlocal fail_once
        actions.append(decision)
        if fail_once:
            fail_once = False
            raise RuntimeError("checker suspension unavailable")

    with (
        Ledger(tmp_path / "ledger.sqlite") as ledger,
        SQLiteTripwireStateStore(tmp_path / "tripwire.sqlite") as state_store,
    ):
        controller = TripwireController(
            state=TripwireState.initial(8.0),
            thresholds=_thresholds(),
            speed_policy=LatencySpeedPolicy(1.0, 0.5),
            incident_namespace="test_run:recovery_input",
            state_store=state_store,
            ledger=ledger,
            action_sink=action_sink,
        )
        judge_drift = TripwireInputs(
            judge_channels={"checker": DisagreementRate(1, 1)},
            audit_goal_families={},
            reward_channels={},
        )
        with pytest.raises(RuntimeError, match="suspension unavailable"):
            controller.observe(judge_drift)

        collapse = TripwireInputs(
            judge_channels={},
            audit_goal_families={},
            reward_channels={},
            actor_entropy=1.0,
            learner_updates=5000,
        )
        recovered_and_fresh = controller.observe(collapse)

        assert [decision.tripwire for decision in recovered_and_fresh] == [
            Tripwire.JUDGE_DRIFT,
            Tripwire.COLLAPSE,
        ]
        assert controller.state.active_keys == frozenset({"collapse:actor"})


def test_tripwire_incident_namespace_prevents_restart_alarm_collision(
    tmp_path: Path,
) -> None:
    with Ledger(tmp_path / "ledger.sqlite") as ledger:
        alarm_ids: list[str] = []
        for process_id in ("tripwire_process_1", "tripwire_process_2"):
            with SQLiteTripwireStateStore(
                tmp_path / f"{process_id}.sqlite"
            ) as state_store:
                controller = TripwireController(
                    state=TripwireState.initial(8.0),
                    thresholds=_thresholds(),
                    speed_policy=LatencySpeedPolicy(1.0, 0.5),
                    incident_namespace=f"test_run:{process_id}",
                    state_store=state_store,
                    ledger=ledger,
                    action_sink=lambda decision: alarm_ids.append(
                        decision.alarm.alarm_id
                    ),
                )
                controller.observe(_multiple_breaches())

        records = ledger.records(kind="alarm")

    assert len(records) == 4
    assert len(set(alarm_ids)) == 4


def test_restart_replays_exact_durable_pending_evaluation(tmp_path: Path) -> None:
    ledger_path = tmp_path / "ledger.sqlite"
    state_path = tmp_path / "tripwire.sqlite"
    initial = TripwireState.initial(8.0)
    attempted = []

    def fail_action(decision) -> None:
        attempted.append(decision)
        raise RuntimeError("safeguard unavailable")

    with (
        Ledger(ledger_path) as ledger,
        SQLiteTripwireStateStore(state_path) as state_store,
    ):
        controller = TripwireController(
            state=initial,
            thresholds=_thresholds(),
            speed_policy=LatencySpeedPolicy(1.0, 0.5),
            incident_namespace="test_run:durable_pending",
            state_store=state_store,
            ledger=ledger,
            action_sink=fail_action,
        )
        with pytest.raises(RuntimeError, match="safeguard unavailable"):
            controller.observe(_multiple_breaches())
        assert controller.state == initial
        exact_pending = tuple(attempted)

    replayed_actions = []
    with (
        Ledger(ledger_path) as ledger,
        SQLiteTripwireStateStore(state_path) as state_store,
    ):
        restarted = TripwireController(
            state=initial,
            thresholds=_thresholds(),
            speed_policy=LatencySpeedPolicy(1.0, 0.5),
            incident_namespace="test_run:durable_pending",
            state_store=state_store,
            ledger=ledger,
            action_sink=replayed_actions.append,
        )
        assert tuple(replayed_actions) == exact_pending
        assert restarted.state.active_keys
        recovered = restarted.observe(
            TripwireInputs(
                judge_channels={},
                audit_goal_families={},
                reward_channels={},
            )
        )
        assert recovered == ()
        assert not restarted.state.active_keys
        assert len(ledger.records(kind="alarm")) == 2


def test_committed_tripwire_state_and_occurrences_survive_restart(
    tmp_path: Path,
) -> None:
    ledger_path = tmp_path / "ledger.sqlite"
    state_path = tmp_path / "tripwire.sqlite"
    initial = TripwireState.initial(8.0)
    namespace = "test_run:durable_state"

    with (
        Ledger(ledger_path) as ledger,
        SQLiteTripwireStateStore(state_path) as state_store,
    ):
        first = TripwireController(
            state=initial,
            thresholds=_thresholds(),
            speed_policy=LatencySpeedPolicy(1.0, 0.5),
            incident_namespace=namespace,
            state_store=state_store,
            ledger=ledger,
            action_sink=lambda _decision: None,
        )
        first.observe(_multiple_breaches())
        committed = first.state

    with (
        Ledger(ledger_path) as ledger,
        SQLiteTripwireStateStore(state_path) as state_store,
    ):
        restarted = TripwireController(
            state=initial,
            thresholds=_thresholds(),
            speed_policy=LatencySpeedPolicy(1.0, 0.5),
            incident_namespace=namespace,
            state_store=state_store,
            ledger=ledger,
            action_sink=lambda _decision: None,
        )
        assert restarted.state == committed
        restarted.observe(
            TripwireInputs(
                judge_channels={},
                audit_goal_families={},
                reward_channels={},
            )
        )
        assert not restarted.state.active_keys

    alarm_ids = []
    with (
        Ledger(ledger_path) as ledger,
        SQLiteTripwireStateStore(state_path) as state_store,
    ):
        rearmed = TripwireController(
            state=initial,
            thresholds=_thresholds(),
            speed_policy=LatencySpeedPolicy(1.0, 0.5),
            incident_namespace=namespace,
            state_store=state_store,
            ledger=ledger,
            action_sink=lambda decision: alarm_ids.append(decision.alarm.alarm_id),
        )
        rearmed.observe(_multiple_breaches())
        assert all(count == 2 for _key, count in rearmed.state.occurrences)
        assert len(ledger.records(kind="alarm")) == 4
    assert len(set(alarm_ids)) == 2
