"""Acceptance tests for WP-07 evaluation history, reporting, and smoke."""

from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from autodidact.contracts import Alarm
from autodidact.evalx.history import (
    EvaluationResult,
    EvaluationStore,
    GoalFamilyScore,
)
from autodidact.evalx.report import (
    LedgerDigestEntry,
    SpeedTransitionStatus,
    render_dashboard,
    write_dashboard,
)
from autodidact.evalx.smoke import (
    REQUIRED_FLOW_COUNTERS,
    SmokeFailure,
    run_smoke,
)


def evaluation(
    evaluation_id: str = "eval_1",
    *,
    policy_id: str = "policy_1",
    started_at_ms: int = 1_700_000_000_000,
    seed: int = 7,
    stars_reached: int = 1,
) -> EvaluationResult:
    return EvaluationResult(
        evaluation_id=evaluation_id,
        policy_id=policy_id,
        config_hash="sha256:config",
        seed=seed,
        started_at_ms=started_at_ms,
        duration_ms=600_000,
        boot_to_star_ms=480_000 if stars_reached else None,
        stars_reached=stars_reached,
        goal_families=(
            GoalFamilyScore(family="navigation", successes=3, attempts=5),
            GoalFamilyScore(family="star", successes=1, attempts=2),
        ),
        place_graph_coverage=0.42,
        verdict_agreement=0.96,
        act_latency_p99_ms=21.5,
        actor_entropy=1.25,
    )


def test_evaluation_result_rejects_incoherent_or_ambiguous_metrics() -> None:
    with pytest.raises(ValueError, match="successes cannot exceed attempts"):
        GoalFamilyScore(family="navigation", successes=2, attempts=1)
    with pytest.raises(ValueError, match="integer"):
        GoalFamilyScore(family="navigation", successes=True, attempts=1)

    payload = evaluation().to_payload()
    payload["boot_to_star_ms"] = 700_000
    with pytest.raises(ValueError, match="cannot exceed duration"):
        EvaluationResult.from_payload(payload)

    payload = evaluation().to_payload()
    payload["verdict_agreement"] = 1.01
    with pytest.raises(ValueError, match="between 0 and 1"):
        EvaluationResult.from_payload(payload)

    payload = evaluation().to_payload()
    payload["seed"] = True
    with pytest.raises(ValueError, match="integer"):
        EvaluationResult.from_payload(payload)

    score = GoalFamilyScore(family="same", successes=1, attempts=1)
    with pytest.raises(ValueError, match="unique"):
        EvaluationResult(
            **{
                **evaluation().to_payload(),
                "goal_families": (score, score),
            }
        )


def test_evaluation_store_round_trips_filters_and_orders_results(
    tmp_path: Path,
) -> None:
    path = tmp_path / "history" / "eval.sqlite"
    store = EvaluationStore(path)
    later = evaluation("eval_later", started_at_ms=2000, policy_id="policy_b")
    earlier = evaluation("eval_earlier", started_at_ms=1000, policy_id="policy_a")
    store.append(later)
    store.append(earlier)

    assert store.results() == (earlier, later)
    assert store.results(policy_id="policy_b") == (later,)
    assert store.latest() == later
    assert EvaluationStore(tmp_path / "empty.sqlite").latest() is None

    with sqlite3.connect(path) as connection:
        assert connection.execute("PRAGMA journal_mode").fetchone() == ("wal",)


def test_evaluation_history_is_append_only_even_through_raw_sql(tmp_path: Path) -> None:
    path = tmp_path / "eval.sqlite"
    store = EvaluationStore(path)
    store.append(evaluation())

    with pytest.raises(sqlite3.IntegrityError):
        store.append(evaluation())
    with sqlite3.connect(path) as connection:
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            connection.execute("UPDATE evaluation_results SET policy_id = 'changed'")
    with sqlite3.connect(path) as connection:
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            connection.execute("DELETE FROM evaluation_results")
    with sqlite3.connect(path) as connection:
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            connection.execute(
                """
                INSERT OR REPLACE INTO evaluation_results(
                    evaluation_id, policy_id, started_at_ms, payload_json
                )
                SELECT evaluation_id, 'forged', started_at_ms, payload_json
                FROM evaluation_results WHERE evaluation_id = 'eval_1'
                """
            )

    assert store.results() == (evaluation(),)


def test_evaluation_store_bootstraps_concurrently_and_keeps_absolute_paths(
    tmp_path: Path,
) -> None:
    path = tmp_path / "concurrent.sqlite"
    with ThreadPoolExecutor(max_workers=8) as pool:
        stores = list(pool.map(lambda _index: EvaluationStore(path), range(16)))

    assert {store.path for store in stores} == {path.resolve()}


def test_dashboard_is_readable_self_contained_and_escapes_ledger_text(
    tmp_path: Path,
) -> None:
    result = evaluation(evaluation_id="eval_<one>", policy_id="policy_&")
    alarm = Alarm(
        alarm_id="alarm_1",
        tripwire="judge_drift",
        severity="critical",
        detail="checker < judge & needs review",
        action_taken="pause_channel",
    )
    digest = LedgerDigestEntry(
        at_ms=result.started_at_ms,
        kind="verdict",
        summary="goal <star> achieved & audited",
    )
    speed_transitions = (
        SpeedTransitionStatus(
            role="Actor <fleet>&",
            device_count=10,
            active_boundaries=9,
            pending_devices=1,
            transitioning_devices=0,
            requests=1,
            applications=9,
            certified_reboots=9,
            failures=0,
            latest_target_speed_x=2.0,
            pending_age_seconds=12.5,
        ),
        SpeedTransitionStatus(
            role="Seed fleet",
            device_count=2,
            active_boundaries=2,
            pending_devices=0,
            transitioning_devices=0,
            requests=0,
            applications=0,
            certified_reboots=0,
            failures=2,
            latest_target_speed_x=None,
            pending_age_seconds=None,
        ),
    )
    dashboard = render_dashboard(
        [result],
        alarms=[alarm],
        ledger_digest=[digest],
        speed_transitions=speed_transitions,
        title="Run <M1>",
    )

    assert dashboard.startswith("<!doctype html>")
    assert "Stars reached" in dashboard
    assert "Actor entropy" in dashboard
    assert "Goal families" in dashboard
    assert "Emulator speed transitions" in dashboard
    assert "Alarm feed" in dashboard
    assert "Ledger digest" in dashboard
    assert "checker &lt; judge &amp; needs review" in dashboard
    assert "goal &lt;star&gt; achieved &amp; audited" in dashboard
    assert "Run &lt;M1&gt;" in dashboard
    assert "Actor &lt;fleet&gt;&amp;" in dashboard
    assert "2x" in dashboard and "9/10" in dashboard
    assert "12.5 s" in dashboard
    assert "UNHEALTHY &mdash; 2 transition failures" in dashboard
    assert 'class="speed-unhealthy"' in dashboard
    assert "<script" not in dashboard
    assert "http://" not in dashboard and "https://" not in dashboard

    destination = tmp_path / "reports" / "dashboard.html"
    write_dashboard(destination, dashboard)
    assert destination.read_text(encoding="utf-8") == dashboard
    assert not list(destination.parent.glob("*.tmp"))


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def wait(self, seconds: float) -> None:
        self.now += seconds


class AdvancingProbe:
    def __init__(self) -> None:
        self.value = 0
        self.started = False
        self.stopped = False

    def start(self) -> None:
        self.started = True

    def snapshot(self) -> dict[str, int]:
        current = self.value
        self.value += 1
        return {name: current for name in REQUIRED_FLOW_COUNTERS}

    def stop(self) -> None:
        self.stopped = True


def test_smoke_requires_bounded_monotonic_end_to_end_progress() -> None:
    clock = FakeClock()
    probe = AdvancingProbe()
    report = run_smoke(
        probe,
        duration_seconds=3.0,
        sample_interval_seconds=1.0,
        clock=clock,
        wait=clock.wait,
    )

    assert probe.started and probe.stopped
    assert report.elapsed_seconds == 3.0
    assert report.samples == 4
    assert report.delta_by_counter == {name: 3 for name in REQUIRED_FLOW_COUNTERS}


def test_smoke_duration_starts_after_probe_startup() -> None:
    clock = FakeClock()

    class SlowStartingProbe(AdvancingProbe):
        def start(self) -> None:
            clock.wait(7.0)
            super().start()

    report = run_smoke(
        SlowStartingProbe(),
        duration_seconds=3.0,
        sample_interval_seconds=1.0,
        clock=clock,
        wait=clock.wait,
    )

    assert report.elapsed_seconds == 3.0
    assert report.samples == 4


@pytest.mark.parametrize("failure", ["missing", "stalled", "regressed"])
def test_smoke_fails_closed_and_always_stops(failure: str) -> None:
    clock = FakeClock()

    class BrokenProbe(AdvancingProbe):
        def snapshot(self) -> dict[str, int]:
            if failure == "missing":
                return {}
            if failure == "stalled":
                return {name: 0 for name in REQUIRED_FLOW_COUNTERS}
            self.value += 1
            value = 2 if self.value == 1 else 1
            return {name: value for name in REQUIRED_FLOW_COUNTERS}

    probe = BrokenProbe()
    with pytest.raises(SmokeFailure):
        run_smoke(
            probe,
            duration_seconds=1.0,
            sample_interval_seconds=1.0,
            clock=clock,
            wait=clock.wait,
        )
    assert probe.stopped


def test_smoke_rejects_a_nonadvancing_clock_without_looping() -> None:
    probe = AdvancingProbe()
    with pytest.raises(SmokeFailure, match="did not advance"):
        run_smoke(
            probe,
            duration_seconds=1.0,
            sample_interval_seconds=0.25,
            clock=lambda: 0.0,
            wait=lambda _seconds: None,
        )
    assert probe.stopped
