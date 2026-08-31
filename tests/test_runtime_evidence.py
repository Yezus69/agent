from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
import threading

import pytest

from autodidact.contracts import EpisodeMeta
from autodidact.memory import (
    AnchorRecord,
    Ledger,
    LedgerRecord,
    LedgerVerification,
)
from autodidact.orchestrator.config import M05Thresholds
from autodidact.orchestrator.lifecycle import FLOW_COUNTER_NAMES
from autodidact.orchestrator import runtime_evidence
from autodidact.orchestrator.runtime_evidence import M05Evidence, RuntimeEvidenceStore


STARTED_AT = datetime(2026, 8, 30, 12, 0, tzinfo=timezone.utc)
SESSION_ID = "session_m0_5"


def _counters(
    value: int = 0,
    *,
    observations: int | None = None,
    actions: int | None = None,
    replay_steps: int | None = None,
    learner_updates: int | None = None,
    ledger_events: int | None = None,
) -> dict[str, int]:
    return {
        "observations": value if observations is None else observations,
        "actions": value if actions is None else actions,
        "replay_steps": value if replay_steps is None else replay_steps,
        "learner_updates": value if learner_updates is None else learner_updates,
        "ledger_events": value if ledger_events is None else ledger_events,
    }


def _start_store(path: Path) -> RuntimeEvidenceStore:
    store = RuntimeEvidenceStore(path)
    store.start_session(
        session_id=SESSION_ID,
        run_id="sm64_m1",
        started_at=STARTED_AT,
        config_sha256="a" * 64,
        boot_executable_sha256="b" * 64,
    )
    return store


def _append(
    store: RuntimeEvidenceStore,
    *,
    seconds: float,
    counters: dict[str, int],
    wall_seconds: float | None = None,
    crashes: int = 0,
) -> None:
    store.append_sample(
        session_id=SESSION_ID,
        recorded_at=STARTED_AT
        + timedelta(seconds=seconds if wall_seconds is None else wall_seconds),
        elapsed_seconds=seconds,
        counters=counters,
        device_crashes=crashes,
        pact_latency_p99_ms=2.5,
        actor_entropy=4.0,
    )


def _thresholds(
    *,
    soak_seconds: int = 21_600,
    max_replay_progress_gap_seconds: int = 300,
    max_learner_progress_gap_seconds: int = 300,
) -> M05Thresholds:
    return M05Thresholds(
        soak_seconds=soak_seconds,
        min_collection_steps=10,
        min_gradient_steps=2,
        max_replay_progress_gap_seconds=max_replay_progress_gap_seconds,
        max_learner_progress_gap_seconds=max_learner_progress_gap_seconds,
        max_non_agent_anchors=0,
        max_device_crashes=0,
    )


@pytest.mark.parametrize(
    ("field_name", "value", "error_type"),
    (
        ("max_replay_progress_gap_seconds", 0, ValueError),
        ("max_learner_progress_gap_seconds", True, TypeError),
        ("max_learner_progress_gap_seconds", 1.5, TypeError),
        ("max_device_crashes", -1, ValueError),
    ),
)
def test_m0_5_thresholds_reject_invalid_direct_construction(
    field_name: str,
    value: object,
    error_type: type[Exception],
) -> None:
    values: dict[str, object] = {
        "soak_seconds": 100,
        "min_collection_steps": 1,
        "min_gradient_steps": 1,
        "max_replay_progress_gap_seconds": 30,
        "max_learner_progress_gap_seconds": 30,
        "max_non_agent_anchors": 0,
        "max_device_crashes": 0,
    }
    values[field_name] = value
    with pytest.raises(error_type):
        M05Thresholds(**values)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "field_name",
    ("max_replay_progress_gap_seconds", "max_learner_progress_gap_seconds"),
)
def test_m0_5_progress_gap_must_be_strictly_shorter_than_soak(
    field_name: str,
) -> None:
    values: dict[str, int] = {
        "soak_seconds": 300,
        "min_collection_steps": 1,
        "min_gradient_steps": 1,
        "max_replay_progress_gap_seconds": 30,
        "max_learner_progress_gap_seconds": 30,
        "max_non_agent_anchors": 0,
        "max_device_crashes": 0,
    }
    values[field_name] = 300
    with pytest.raises(ValueError, match="must be shorter than soak_seconds"):
        M05Thresholds(**values)


def _anchor(index: int, *, source: str = "actor") -> AnchorRecord:
    digest = hashlib.sha256(f"anchor-{index}".encode()).hexdigest()
    return AnchorRecord(
        anchor_id=f"anchor_{digest}",
        lineage_id=f"lineage_{index}",
        run_id="sm64_m1",
        place_node=f"place_{index}",
        episode=EpisodeMeta(
            episode_id=f"episode_{index}",
            source=source,
            config_hash="sha256:config",
            adapter="sm64",
            speed_x=4.0,
            save_slot_origin=None,
        ),
        origin="power_on",
        observed_t_game_ms=index * 1_000,
        manifest_ref=f"anchors/{index}/anchor.json",
        manifest_sha256=digest,
        state_sha256=hashlib.sha256(f"state-{index}".encode()).hexdigest(),
    )


def test_wal_samples_are_durable_monotonic_and_reopen_with_next_sequence(
    tmp_path: Path,
) -> None:
    database = tmp_path / "runtime-evidence.sqlite"
    store = _start_store(database)
    _append(store, seconds=0, counters=_counters())
    _append(store, seconds=10, counters=_counters(5), crashes=1)

    assert [sample.sequence for sample in store.samples(SESSION_ID)] == [1, 2]
    with pytest.raises(ValueError, match="wall-clock time regressed"):
        _append(store, seconds=11, wall_seconds=9, counters=_counters(5), crashes=1)
    with pytest.raises(ValueError, match="elapsed time regressed"):
        _append(store, seconds=9, wall_seconds=11, counters=_counters(5), crashes=1)
    with pytest.raises(ValueError, match="observations.*regressed"):
        _append(
            store,
            seconds=11,
            counters=_counters(5, observations=4),
            crashes=1,
        )
    with pytest.raises(ValueError, match="device crash count regressed"):
        _append(store, seconds=11, counters=_counters(5), crashes=0)
    assert [sample.sequence for sample in store.samples(SESSION_ID)] == [1, 2]
    store.close()

    with RuntimeEvidenceStore(database) as reopened:
        _append(reopened, seconds=20, counters=_counters(8), crashes=1)
        assert [sample.sequence for sample in reopened.samples(SESSION_ID)] == [
            1,
            2,
            3,
        ]

    with sqlite3.connect(database) as raw:
        assert raw.execute("PRAGMA journal_mode").fetchone() == ("wal",)
        with pytest.raises(sqlite3.IntegrityError, match="immutable"):
            raw.execute(
                "UPDATE runtime_flow_samples SET actions=99 "
                "WHERE session_id=? AND sequence=1",
                (SESSION_ID,),
            )
        with pytest.raises(sqlite3.IntegrityError, match="immutable"):
            raw.execute(
                "DELETE FROM runtime_flow_samples WHERE session_id=? AND sequence=1",
                (SESSION_ID,),
            )


def test_independent_wal_writers_atomically_allocate_sample_sequences(
    tmp_path: Path,
) -> None:
    database = tmp_path / "runtime-evidence.sqlite"
    first = _start_store(database)
    second = RuntimeEvidenceStore(database)
    barrier = threading.Barrier(2)

    def append(owner: RuntimeEvidenceStore) -> int:
        barrier.wait()
        sample = owner.append_sample(
            session_id=SESSION_ID,
            recorded_at=STARTED_AT + timedelta(seconds=1),
            elapsed_seconds=1,
            counters=_counters(1),
            device_crashes=0,
            pact_latency_p99_ms=None,
            actor_entropy=None,
        )
        return sample.sequence

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            sequences = list(pool.map(append, (first, second)))
        assert sorted(sequences) == [1, 2]
        assert [sample.sequence for sample in first.samples(SESSION_ID)] == [1, 2]
    finally:
        second.close()
        first.close()


def test_m0_5_accepts_six_wall_clock_hours_with_overlap_and_agent_anchors(
    tmp_path: Path,
) -> None:
    with _start_store(tmp_path / "runtime-evidence.sqlite") as store:
        _append(store, seconds=0, counters=_counters())
        # The first full-flow sample establishes the power-on training span.
        # Subsequent samples prove the entire six hours at the configured
        # learner-progress boundary rather than hiding the span in aggregates.
        for index, seconds in enumerate(range(10, 21_611, 300), start=1):
            _append(
                store,
                seconds=seconds,
                counters=_counters(
                    observations=index,
                    actions=index,
                    replay_steps=index,
                    learner_updates=index,
                    ledger_events=min(index, 2),
                ),
            )
        with Ledger(tmp_path / "ledger.sqlite") as ledger:
            ledger.append_anchor(_anchor(1, source="actor"))
            ledger.append_anchor(_anchor(2, source="director_seed"))
            evidence = store.evaluate_m0_5(SESSION_ID, _thresholds(), ledger)

        assert evidence.accepted
        assert evidence.reasons == ()
        assert evidence.elapsed_seconds == 21_610
        assert evidence.collection_steps == 73
        assert evidence.gradient_steps == 73
        assert evidence.ledger_event_delta == 2
        assert evidence.overlap_intervals == 73
        assert evidence.observed_max_replay_progress_gap_seconds == 300
        assert evidence.final_replay_progress_gap_seconds == 0
        assert evidence.observed_max_learner_progress_gap_seconds == 300
        assert evidence.final_learner_progress_gap_seconds == 0
        assert (evidence.anchor_count, evidence.non_agent_anchor_count) == (2, 0)


@pytest.mark.parametrize(
    ("learner_gap_seconds", "accepted"),
    ((20, True), (30, True), (31, False)),
)
def test_m0_5_bounds_in_flight_learner_progress_at_threshold_edges(
    tmp_path: Path,
    learner_gap_seconds: int,
    accepted: bool,
) -> None:
    with _start_store(tmp_path / f"gap-{learner_gap_seconds}.sqlite") as store:
        _append(store, seconds=0, counters=_counters())
        _append(store, seconds=10, counters=_counters(1))
        counter = 1
        for seconds in range(20, 10 + learner_gap_seconds, 10):
            counter += 10
            _append(
                store,
                seconds=seconds,
                counters=_counters(
                    observations=counter,
                    actions=counter,
                    replay_steps=counter,
                    learner_updates=1,
                    ledger_events=1,
                ),
            )
        counter += 10
        _append(
            store,
            seconds=10 + learner_gap_seconds,
            counters=_counters(
                observations=counter,
                actions=counter,
                replay_steps=counter,
                learner_updates=3,
                ledger_events=1,
            ),
        )
        counter += 10
        _append(
            store,
            seconds=50,
            counters=_counters(
                observations=counter,
                actions=counter,
                replay_steps=counter,
                learner_updates=4,
                ledger_events=1,
            ),
        )
        with Ledger(tmp_path / f"gap-{learner_gap_seconds}-ledger.sqlite") as ledger:
            evidence = store.evaluate_m0_5(
                SESSION_ID,
                _thresholds(
                    soak_seconds=35,
                    max_replay_progress_gap_seconds=30,
                    max_learner_progress_gap_seconds=30,
                ),
                ledger,
            )

    assert evidence.accepted is accepted
    assert evidence.observed_max_learner_progress_gap_seconds == learner_gap_seconds
    assert evidence.final_learner_progress_gap_seconds == 0
    if accepted:
        assert evidence.reasons == ()
    else:
        assert any(
            "learner progress gap 31.000s" in reason for reason in evidence.reasons
        )


@pytest.mark.parametrize(
    ("elapsed_seconds", "wall_seconds"),
    ((41, 30), (30, 41)),
)
def test_m0_5_maximum_learner_gap_fails_closed_on_either_clock(
    tmp_path: Path,
    elapsed_seconds: int,
    wall_seconds: int,
) -> None:
    with _start_store(
        tmp_path / f"clock-{elapsed_seconds}-{wall_seconds}.sqlite"
    ) as store:
        _append(store, seconds=0, counters=_counters())
        _append(store, seconds=10, counters=_counters(1))
        _append(
            store,
            seconds=elapsed_seconds,
            wall_seconds=wall_seconds,
            counters=_counters(11, learner_updates=3),
        )
        with Ledger(
            tmp_path / f"clock-{elapsed_seconds}-{wall_seconds}-ledger.sqlite"
        ) as ledger:
            evidence = store.evaluate_m0_5(
                SESSION_ID,
                _thresholds(
                    soak_seconds=31,
                    max_replay_progress_gap_seconds=30,
                    max_learner_progress_gap_seconds=30,
                ),
                ledger,
            )

    assert not evidence.accepted
    assert evidence.observed_max_learner_progress_gap_seconds == 31
    assert any("learner progress gap 31.000s" in reason for reason in evidence.reasons)


def test_m0_5_rejects_a_halted_learner_at_the_final_sample(tmp_path: Path) -> None:
    with _start_store(tmp_path / "halted-learner.sqlite") as store:
        _append(store, seconds=0, counters=_counters())
        _append(store, seconds=10, counters=_counters(1))
        _append(store, seconds=40, counters=_counters(11, learner_updates=3))
        _append(store, seconds=200, counters=_counters(15, learner_updates=3))
        _append(store, seconds=341, counters=_counters(21, learner_updates=3))
        with Ledger(tmp_path / "halted-learner-ledger.sqlite") as ledger:
            evidence = store.evaluate_m0_5(
                SESSION_ID,
                _thresholds(
                    soak_seconds=301,
                    max_learner_progress_gap_seconds=300,
                ),
                ledger,
            )

    assert not evidence.accepted
    assert evidence.observed_max_learner_progress_gap_seconds == 301
    assert evidence.final_learner_progress_gap_seconds == 301
    assert any("learner progress gap 301.000s" in reason for reason in evidence.reasons)
    assert evidence.observed_max_replay_progress_gap_seconds == 160


def test_m0_5_accepts_batched_replay_without_a_lucky_final_interval(
    tmp_path: Path,
) -> None:
    with _start_store(tmp_path / "batched-replay.sqlite") as store:
        _append(store, seconds=0, counters=_counters())
        _append(store, seconds=10, counters=_counters(1))
        _append(
            store,
            seconds=100,
            counters=_counters(11, replay_steps=1, learner_updates=2),
        )
        _append(
            store,
            seconds=200,
            counters=_counters(21, replay_steps=1, learner_updates=3),
        )
        _append(
            store,
            seconds=310,
            counters=_counters(31, replay_steps=11, learner_updates=4),
        )
        # The exact final interval advances collection only.  Both batched
        # planes are nevertheless fresh under their independent hard bounds.
        _append(
            store,
            seconds=320,
            counters=_counters(41, replay_steps=11, learner_updates=4),
        )
        with Ledger(tmp_path / "batched-replay-ledger.sqlite") as ledger:
            evidence = store.evaluate_m0_5(
                SESSION_ID,
                _thresholds(soak_seconds=301),
                ledger,
            )

    assert evidence.accepted
    assert evidence.observed_max_replay_progress_gap_seconds == 300
    assert evidence.final_replay_progress_gap_seconds == 10
    assert evidence.observed_max_learner_progress_gap_seconds == 110
    assert evidence.final_learner_progress_gap_seconds == 10


def test_m0_5_rejects_replay_halt_despite_later_catch_up(tmp_path: Path) -> None:
    with _start_store(tmp_path / "halted-replay.sqlite") as store:
        _append(store, seconds=0, counters=_counters())
        _append(store, seconds=10, counters=_counters(1))
        _append(
            store,
            seconds=100,
            counters=_counters(11, replay_steps=1, learner_updates=2),
        )
        _append(
            store,
            seconds=200,
            counters=_counters(21, replay_steps=1, learner_updates=3),
        )
        _append(
            store,
            seconds=311,
            counters=_counters(31, replay_steps=11, learner_updates=4),
        )
        _append(
            store,
            seconds=350,
            counters=_counters(41, replay_steps=21, learner_updates=5),
        )
        with Ledger(tmp_path / "halted-replay-ledger.sqlite") as ledger:
            evidence = store.evaluate_m0_5(
                SESSION_ID,
                _thresholds(soak_seconds=301),
                ledger,
            )

    assert not evidence.accepted
    assert evidence.observed_max_replay_progress_gap_seconds == 301
    assert evidence.final_replay_progress_gap_seconds == 0
    assert any("replay progress gap 301.000s" in reason for reason in evidence.reasons)


def test_m0_5_refuses_short_wall_time_and_nonoverlapping_progress(
    tmp_path: Path,
) -> None:
    with Ledger(tmp_path / "ledger.sqlite") as ledger:
        short = _start_store(tmp_path / "short.sqlite")
        with short:
            _append(short, seconds=0, counters=_counters())
            _append(
                short,
                seconds=21_600,
                wall_seconds=3_600,
                counters=_counters(20),
            )
            short_evidence = short.evaluate_m0_5(SESSION_ID, _thresholds(), ledger)
        assert not short_evidence.accepted
        assert short_evidence.elapsed_seconds == 3_600
        assert any("below required" in reason for reason in short_evidence.reasons)

        disjoint = _start_store(tmp_path / "disjoint.sqlite")
        with disjoint:
            _append(disjoint, seconds=0, counters=_counters())
            _append(
                disjoint,
                seconds=10_800,
                counters=_counters(
                    observations=10,
                    actions=10,
                    replay_steps=10,
                    learner_updates=0,
                    ledger_events=0,
                ),
            )
            _append(
                disjoint,
                seconds=21_600,
                counters=_counters(
                    observations=10,
                    actions=10,
                    replay_steps=10,
                    learner_updates=2,
                    ledger_events=0,
                ),
            )
            disjoint_evidence = disjoint.evaluate_m0_5(
                SESSION_ID, _thresholds(), ledger
            )
        assert not disjoint_evidence.accepted
        assert disjoint_evidence.collection_steps == 10
        assert disjoint_evidence.gradient_steps == 2
        assert disjoint_evidence.overlap_intervals == 0
        assert any("concurrent" in reason for reason in disjoint_evidence.reasons)


def test_m0_5_refuses_stale_flow_and_any_device_crash(
    tmp_path: Path,
) -> None:
    with Ledger(tmp_path / "ledger.sqlite") as ledger:
        stale = _start_store(tmp_path / "stale.sqlite")
        with stale:
            _append(stale, seconds=0, counters=_counters())
            _append(stale, seconds=10, counters=_counters(20))
            _append(stale, seconds=21_610, counters=_counters(20))
            stale_evidence = stale.evaluate_m0_5(
                SESSION_ID,
                _thresholds(),
                ledger,
            )

        assert not stale_evidence.accepted
        assert stale_evidence.overlap_intervals == 1
        assert any(
            "observation and action progress did not continue" in reason
            for reason in stale_evidence.reasons
        )
        assert stale_evidence.final_replay_progress_gap_seconds == 21_600
        assert stale_evidence.final_learner_progress_gap_seconds == 21_600

        interrupted = _start_store(tmp_path / "interrupted.sqlite")
        with interrupted:
            _append(interrupted, seconds=0, counters=_counters())
            _append(interrupted, seconds=10, counters=_counters(10))
            _append(interrupted, seconds=100, counters=_counters(10))
            _append(interrupted, seconds=21_610, counters=_counters(30))
            interrupted_evidence = interrupted.evaluate_m0_5(
                SESSION_ID,
                _thresholds(),
                ledger,
            )

        assert not interrupted_evidence.accepted
        assert interrupted_evidence.overlap_intervals == 2
        assert any(
            "did not continue through every durable interval" in reason
            for reason in interrupted_evidence.reasons
        )

        crashed = _start_store(tmp_path / "crashed.sqlite")
        with crashed:
            _append(crashed, seconds=0, counters=_counters())
            _append(crashed, seconds=10, counters=_counters(10))
            _append(
                crashed,
                seconds=21_610,
                counters=_counters(30),
                crashes=1,
            )
            crashed_evidence = crashed.evaluate_m0_5(
                SESSION_ID,
                _thresholds(),
                ledger,
            )

        assert not crashed_evidence.accepted
        assert crashed_evidence.max_device_crashes == 1
        assert any(
            "device crashes 1 exceed allowed 0" in reason
            for reason in crashed_evidence.reasons
        )


def test_non_agent_anchor_cannot_pass_m0_5_admission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(ValueError, match="runtime training episodes"):
        _anchor(1, source="eval")

    # Also defend the evaluator if it is handed an already-materialized typed
    # object from an older or bypassed contract boundary.
    invalid_episode = EpisodeMeta(
        episode_id="episode_eval",
        source="eval",
        config_hash="sha256:config",
        adapter="sm64",
        speed_x=4.0,
        save_slot_origin=None,
    )
    bypassed_anchor = AnchorRecord.model_construct(
        anchor_id=f"anchor_{'c' * 64}",
        lineage_id="lineage_eval",
        run_id="sm64_m1",
        place_node="place_eval",
        episode=invalid_episode,
        origin="power_on",
        parent_anchor_id=None,
        parent_manifest_sha256=None,
        parent_state_sha256=None,
        observed_t_game_ms=1,
        manifest_ref="anchors/eval/anchor.json",
        manifest_sha256="d" * 64,
        state_sha256="e" * 64,
    )
    bypassed_record = LedgerRecord(
        sequence=1,
        event_id="anchor:bypassed",
        kind="anchor",
        recorded_at="2026-08-30T12:00:00.000000Z",
        payload=bypassed_anchor,
        previous_hash="0" * 64,
        record_hash="f" * 64,
    )
    with _start_store(tmp_path / "runtime-evidence.sqlite") as store:
        _append(store, seconds=0, counters=_counters())
        _append(store, seconds=10, counters=_counters(10))
        _append(store, seconds=21_610, counters=_counters(20))
        with Ledger(tmp_path / "ledger.sqlite") as ledger:
            monkeypatch.setattr(
                ledger,
                "verify_integrity",
                lambda: LedgerVerification(record_count=1, head_hash="f" * 64),
            )
            monkeypatch.setattr(
                ledger,
                "records",
                lambda **_kwargs: (bypassed_record,),
            )
            evidence = store.evaluate_m0_5(SESSION_ID, _thresholds(), ledger)

    assert not evidence.accepted
    assert evidence.non_agent_anchor_count == 1
    assert any("non-agent anchors" in reason for reason in evidence.reasons)


def test_m0_5_receipt_is_canonical_atomic_and_refuses_failed_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with _start_store(tmp_path / "runtime-evidence.sqlite") as store:
        _append(store, seconds=0, counters=_counters())
        for index, seconds in enumerate(range(10, 111, 20), start=1):
            _append(store, seconds=seconds, counters=_counters(index * 10))
        with Ledger(tmp_path / "ledger.sqlite") as ledger:
            receipt_thresholds = _thresholds(
                soak_seconds=100,
                max_replay_progress_gap_seconds=30,
                max_learner_progress_gap_seconds=30,
            )
            evidence = store.evaluate_m0_5(
                SESSION_ID,
                receipt_thresholds,
                ledger,
            )
            assert evidence.accepted

            receipt = tmp_path / "m0.5.json"
            digest = store.write_m0_5_receipt(
                receipt,
                session_id=SESSION_ID,
                thresholds=receipt_thresholds,
                ledger=ledger,
            )
            payload = receipt.read_bytes()
            assert hashlib.sha256(payload).hexdigest() == digest
            assert (
                payload
                == json.dumps(
                    json.loads(payload),
                    allow_nan=False,
                    ensure_ascii=False,
                    separators=(",", ":"),
                    sort_keys=True,
                ).encode()
            )
            assert json.loads(payload)["milestone"] == "M0.5"

            def fail_replace(_source: object, _destination: object) -> None:
                raise OSError("injected replace failure")

            monkeypatch.setattr(runtime_evidence.os, "replace", fail_replace)
            with pytest.raises(OSError, match="injected replace failure"):
                store.write_m0_5_receipt(
                    receipt,
                    session_id=SESSION_ID,
                    thresholds=receipt_thresholds,
                    ledger=ledger,
                )
            assert receipt.read_bytes() == payload
            assert not list(tmp_path.glob(".m0.5.json.*.partial"))


def test_m0_5_receipt_cannot_publish_caller_fabricated_acceptance(
    tmp_path: Path,
) -> None:
    fabricated = M05Evidence(
        session_id=SESSION_ID,
        elapsed_seconds=21_600,
        collection_steps=10,
        gradient_steps=2,
        ledger_event_delta=0,
        overlap_intervals=1,
        observed_max_replay_progress_gap_seconds=0.0,
        final_replay_progress_gap_seconds=0.0,
        observed_max_learner_progress_gap_seconds=0.0,
        final_learner_progress_gap_seconds=0.0,
        anchor_count=0,
        non_agent_anchor_count=0,
        max_device_crashes=0,
        accepted=True,
        reasons=(),
    )
    with _start_store(tmp_path / "runtime-evidence.sqlite") as store:
        _append(store, seconds=0, counters=_counters())
        _append(store, seconds=1, counters=_counters(20))
        with Ledger(tmp_path / "ledger.sqlite") as ledger:
            receipt = tmp_path / "m0.5.json"
            with pytest.raises(TypeError, match="unexpected keyword argument"):
                store.write_m0_5_receipt(  # type: ignore[call-arg]
                    receipt,
                    evidence=fabricated,
                )
            with pytest.raises(ValueError, match="failed M0.5"):
                store.write_m0_5_receipt(
                    receipt,
                    session_id=SESSION_ID,
                    thresholds=_thresholds(),
                    ledger=ledger,
                )
    assert not receipt.exists()


def test_runtime_sample_requires_exact_flow_counters(tmp_path: Path) -> None:
    with _start_store(tmp_path / "runtime-evidence.sqlite") as store:
        assert set(_counters()) == set(FLOW_COUNTER_NAMES)
        incomplete = _counters()
        incomplete.pop("ledger_events")
        with pytest.raises(ValueError, match="exactly the flow counters"):
            _append(store, seconds=0, counters=incomplete)
