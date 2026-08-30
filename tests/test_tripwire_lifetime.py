from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from autodidact.orchestrator.runtime_factory import _TripwireService
from autodidact.orchestrator.tripwire_lifetime import (
    DurableTripwireLifetime,
    TripwireLifetimeBusyError,
)
from autodidact.orchestrator.tripwire_store import SQLiteTripwireStateStore
from autodidact.orchestrator.tripwires import TripwireEvaluation, TripwireState


def _loaded_store(lifetime: DurableTripwireLifetime) -> SQLiteTripwireStateStore:
    store = SQLiteTripwireStateStore(lifetime.state_store_path)
    store.load_or_initialize(
        incident_namespace=lifetime.incident_namespace,
        configuration_sha256="0" * 64,
        initial_state=TripwireState.initial(8.0),
    )
    return store


def _service(
    lifetime: DurableTripwireLifetime,
    store: SQLiteTripwireStateStore,
) -> _TripwireService:
    inert: Any = object()
    return _TripwireService(
        controller=inert,
        state_store=store,
        lifetime=lifetime,
        telemetry=inert,
        cancellation=inert,
        failure_bus=inert,
        ledger_counter=inert,
    )


def test_unclean_lifetime_is_reused_and_clean_lifetime_rotates(
    tmp_path: Path,
) -> None:
    allocation_path = tmp_path / "tripwire-lifetimes.sqlite"
    first = DurableTripwireLifetime(
        allocation_path,
        proposed_incident_namespace="run:first:tripwires:v1",
    )
    first_path = first.state_store_path
    first.close()  # Simulate process death: no clean-closure record is written.

    recovered = DurableTripwireLifetime(
        allocation_path,
        proposed_incident_namespace="run:replacement:tripwires:v1",
    )
    assert recovered.recovered_unclean
    assert recovered.generation == 1
    assert recovered.incident_namespace == "run:first:tripwires:v1"
    assert recovered.state_store_path == first_path
    recovered.mark_clean()
    recovered.close()

    fresh = DurableTripwireLifetime(
        allocation_path,
        proposed_incident_namespace="run:replacement:tripwires:v1",
    )
    assert not fresh.recovered_unclean
    assert fresh.generation == 2
    assert fresh.incident_namespace == "run:replacement:tripwires:v1"
    assert fresh.state_store_path != first_path
    fresh.mark_clean()
    fresh.close()

    next_fresh = DurableTripwireLifetime(
        allocation_path,
        proposed_incident_namespace="run:third:tripwires:v1",
    )
    assert next_fresh.generation == 3
    assert next_fresh.incident_namespace not in {
        "run:first:tripwires:v1",
        "run:replacement:tripwires:v1",
    }
    next_fresh.close()


def test_lifetime_allocator_enforces_one_live_runtime(tmp_path: Path) -> None:
    allocation_path = tmp_path / "tripwire-lifetimes.sqlite"
    first = DurableTripwireLifetime(
        allocation_path,
        proposed_incident_namespace="run:first:tripwires:v1",
    )
    try:
        with pytest.raises(
            TripwireLifetimeBusyError,
            match="another live runtime owns",
        ):
            DurableTripwireLifetime(
                allocation_path,
                proposed_incident_namespace="run:second:tripwires:v1",
            )
    finally:
        first.close()

    recovered = DurableTripwireLifetime(
        allocation_path,
        proposed_incident_namespace="run:second:tripwires:v1",
    )
    assert recovered.recovered_unclean
    assert recovered.incident_namespace == "run:first:tripwires:v1"
    recovered.close()


def test_service_preserves_pending_checkpoint_for_restart_and_then_rotates(
    tmp_path: Path,
) -> None:
    allocation_path = tmp_path / "tripwire-lifetimes.sqlite"
    first = DurableTripwireLifetime(
        allocation_path,
        proposed_incident_namespace="run:first:tripwires:v1",
    )
    first_store = _loaded_store(first)
    pending = TripwireEvaluation(TripwireState.initial(8.0), ())
    first_store.stage(pending, expected_generation=0)

    _service(first, first_store).stop()
    assert not first.marked_clean

    recovered = DurableTripwireLifetime(
        allocation_path,
        proposed_incident_namespace="run:replacement:tripwires:v1",
    )
    assert recovered.recovered_unclean
    assert recovered.incident_namespace == "run:first:tripwires:v1"
    recovered_store = _loaded_store(recovered)
    checkpoint = recovered_store.verify_integrity()
    assert checkpoint.pending == pending
    recovered_store.commit(pending, expected_generation=checkpoint.generation)

    _service(recovered, recovered_store).stop()
    assert recovered.marked_clean

    fresh = DurableTripwireLifetime(
        allocation_path,
        proposed_incident_namespace="run:replacement:tripwires:v1",
    )
    assert not fresh.recovered_unclean
    assert fresh.generation == 2
    assert fresh.incident_namespace == "run:replacement:tripwires:v1"
    clean_store = _loaded_store(fresh)
    _service(fresh, clean_store).stop()
    assert fresh.marked_clean
