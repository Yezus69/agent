from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from queue import Queue
from threading import Event, RLock, Thread, current_thread
from typing import Literal

import numpy as np
import pytest

from autodidact.contracts import (
    EpisodeMeta,
    GoalContext,
    GoalPredicate,
    GoalSpec,
    GoalVerification,
    PlaceNode,
)
from autodidact.selfplay import (
    EarnedState,
    ForeignArchiveHandleError,
    FrontierArchive,
    FrontierArchiveError,
    ReachabilityLineage,
    TierACaptureIntent,
    TierAAnchorReference,
)
from autodidact.culture.scene_anchor import (
    AnchorRuntimeLineage,
    PowerOnAnchorOrigin,
)

_THREAD_TIMEOUT_S = 5.0
_Publication = Literal["capture", "navigation"]


class _ObservedRLock:
    """Delegate lock that exposes an exact thread's acquisition attempt."""

    def __init__(self, delegate: RLock) -> None:
        self._delegate = delegate
        self._observed: dict[str, Event] = {}

    def observe(self, thread_name: str) -> Event:
        event = Event()
        self._observed[thread_name] = event
        return event

    def __enter__(self) -> _ObservedRLock:
        event = self._observed.get(current_thread().name)
        if event is not None:
            event.set()
        self._delegate.acquire()
        return self

    def __exit__(self, *_: object) -> None:
        self._delegate.release()


def _meta() -> EpisodeMeta:
    return EpisodeMeta(
        episode_id="ep_concurrency",
        source="actor",
        config_hash="config-fixture",
        adapter="sm64",
        speed_x=4.0,
        save_slot_origin=None,
    )


def _place() -> PlaceNode:
    embedding = np.zeros(384, dtype=np.float32)
    embedding[0] = 1.0
    return PlaceNode(
        node_id="node_concurrency",
        embedding=embedding,
        thumb_ref="thumb:node_concurrency",
        name="Concurrency fixture",
        visits=1,
    )


def _goal(place: PlaceNode) -> GoalSpec:
    return GoalSpec(
        goal_id="g_return_concurrency",
        text="Return to the concurrency fixture",
        predicate=GoalPredicate(checker_id="sm64/reach@v1", params={}),
        difficulty_est=0.5,
        proposer="director",
        context=GoalContext(place_node=place.node_id, save_slot=None),
        verify=GoalVerification(
            clip_pre_s=1.0,
            clip_post_s=1.0,
            vlm_spotcheck_p=0.1,
        ),
    )


def _reference(
    lineage: ReachabilityLineage,
    place: PlaceNode,
    manifest: Path,
) -> TierAAnchorReference:
    return TierAAnchorReference(
        anchor_id=f"anchor_{'a' * 64}",
        manifest_ref=str(manifest.resolve()),
        manifest_sha256="b" * 64,
        state_sha256="c" * 64,
        runtime_lineage=AnchorRuntimeLineage(
            lineage_id=lineage.lineage_id,
            run_id=lineage.run_id,
            place_node=place.node_id,
            episode_meta=lineage.episode_meta,
            origin=PowerOnAnchorOrigin(),
            observed_t_game_ms=1_000,
        ),
    )


def _publish(
    archive: FrontierArchive,
    lineage: ReachabilityLineage,
    device: object,
    place: PlaceNode,
    publication: _Publication,
    manifest_ref: Path,
) -> TierACaptureIntent | EarnedState:
    if publication == "capture":
        return archive.reserve_tier_a_capture(
            lineage,
            place,
            device=device,
            observed_at_ms=1_000,
            intent_id="intent_concurrency",
            manifest_ref=str(manifest_ref.resolve()),
        )
    return archive.record_navigation_return(
        lineage,
        place,
        device=device,
        tier="B",
        navigation_goal=_goal(place),
        observed_at_ms=1_000,
    )


def _start(
    name: str,
    operation: Callable[[], object],
) -> tuple[Thread, Queue[tuple[object | None, BaseException | None]]]:
    outcome: Queue[tuple[object | None, BaseException | None]] = Queue(maxsize=1)

    def run() -> None:
        try:
            outcome.put((operation(), None))
        except BaseException as error:
            outcome.put((None, error))

    thread = Thread(target=run, name=name)
    thread.start()
    return thread, outcome


def _join(
    thread: Thread,
    outcome: Queue[tuple[object | None, BaseException | None]],
) -> tuple[object | None, BaseException | None]:
    thread.join(_THREAD_TIMEOUT_S)
    assert not thread.is_alive(), f"thread {thread.name!r} did not finish"
    return outcome.get_nowait()


def test_active_lineage_lease_blocks_deactivation_until_release(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    archive = FrontierArchive(tmp_path / "frontier.sqlite")
    lineage = archive.begin_power_on_episode(_meta(), run_id="run_concurrency")
    device = object()
    archive.activate_lineage(lineage, device=device)

    observed_lock = _ObservedRLock(archive._lock)
    monkeypatch.setattr(archive, "_lock", observed_lock)
    lease_entered = Event()
    release_lease = Event()

    def hold_lease() -> ReachabilityLineage:
        with archive.active_lineage_lease(lineage, device=device) as active:
            lease_entered.set()
            assert release_lease.wait(_THREAD_TIMEOUT_S)
            return active

    holder, held = _start("lease-holder", hold_lease)
    assert lease_entered.wait(_THREAD_TIMEOUT_S)

    deactivation_attempted = observed_lock.observe("deactivate")
    deactivator, deactivated = _start(
        "deactivate",
        lambda: archive.deactivate_lineage(lineage, device=device),
    )
    assert deactivation_attempted.wait(_THREAD_TIMEOUT_S)
    assert deactivated.empty()

    release_lease.set()
    held_value, lease_error = _join(holder, held)
    _, deactivation_error = _join(deactivator, deactivated)

    assert held_value == lineage
    assert lease_error is None
    assert deactivation_error is None
    with pytest.raises(ForeignArchiveHandleError, match="not active"):
        archive.require_active_lineage(lineage, device=device)
    archive.close()


@pytest.mark.parametrize("publication", ["capture", "navigation"])
def test_publish_wins_deactivation_race_atomically(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    publication: _Publication,
) -> None:
    archive = FrontierArchive(tmp_path / "frontier.sqlite")
    lineage = archive.begin_power_on_episode(_meta(), run_id="run_concurrency")
    device = object()
    archive.activate_lineage(lineage, device=device)
    place = _place()

    observed_lock = _ObservedRLock(archive._lock)
    monkeypatch.setattr(archive, "_lock", observed_lock)
    checked_active = Event()
    release_publish = Event()
    original_require_active = archive._require_active_lineage

    def hold_after_active_check(
        candidate: ReachabilityLineage,
        *,
        device: object,
    ) -> ReachabilityLineage:
        active = original_require_active(candidate, device=device)
        if current_thread().name == "publisher":
            checked_active.set()
            assert release_publish.wait(_THREAD_TIMEOUT_S)
        return active

    monkeypatch.setattr(archive, "_require_active_lineage", hold_after_active_check)
    publisher, published = _start(
        "publisher",
        lambda: _publish(
            archive,
            lineage,
            device,
            place,
            publication,
            tmp_path / "anchor.json",
        ),
    )
    assert checked_active.wait(_THREAD_TIMEOUT_S)

    deactivate_attempted = observed_lock.observe("deactivate")
    deactivator, deactivated = _start(
        "deactivate",
        lambda: archive.deactivate_lineage(lineage, device=device),
    )
    assert deactivate_attempted.wait(_THREAD_TIMEOUT_S)

    release_publish.set()
    published_value, publish_error = _join(publisher, published)
    _, deactivate_error = _join(deactivator, deactivated)

    assert publish_error is None
    assert deactivate_error is None
    if publication == "capture":
        assert isinstance(published_value, TierACaptureIntent)
        assert archive.get_capture_intent(published_value.intent_id) is not None
    else:
        assert isinstance(published_value, EarnedState)
        assert archive.get(published_value.entry_id) is not None
    archive.close()


@pytest.mark.parametrize("publication", ["capture", "navigation"])
def test_deactivation_wins_publish_race_without_partial_write(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    publication: _Publication,
) -> None:
    archive = FrontierArchive(tmp_path / "frontier.sqlite")
    lineage = archive.begin_power_on_episode(_meta(), run_id="run_concurrency")
    device = object()
    archive.activate_lineage(lineage, device=device)
    place = _place()

    observed_lock = _ObservedRLock(archive._lock)
    monkeypatch.setattr(archive, "_lock", observed_lock)
    checked_owned = Event()
    release_deactivation = Event()
    original_require_owned = archive._require_owned_lineage

    def hold_deactivation(
        candidate: ReachabilityLineage,
    ) -> ReachabilityLineage:
        owned = original_require_owned(candidate)
        if current_thread().name == "deactivate":
            checked_owned.set()
            assert release_deactivation.wait(_THREAD_TIMEOUT_S)
        return owned

    monkeypatch.setattr(archive, "_require_owned_lineage", hold_deactivation)
    deactivator, deactivated = _start(
        "deactivate",
        lambda: archive.deactivate_lineage(lineage, device=device),
    )
    assert checked_owned.wait(_THREAD_TIMEOUT_S)

    publish_attempted = observed_lock.observe("publisher")
    publisher, published = _start(
        "publisher",
        lambda: _publish(
            archive,
            lineage,
            device,
            place,
            publication,
            tmp_path / "anchor.json",
        ),
    )
    assert publish_attempted.wait(_THREAD_TIMEOUT_S)

    release_deactivation.set()
    _, deactivate_error = _join(deactivator, deactivated)
    published_value, publish_error = _join(publisher, published)

    assert deactivate_error is None
    assert published_value is None
    assert isinstance(publish_error, ForeignArchiveHandleError)
    assert archive.pending_tier_a_captures() == ()
    assert archive.entries() == ()
    archive.close()


def test_close_waits_for_capture_reservation_and_refuses_active_lineage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    archive = FrontierArchive(tmp_path / "frontier.sqlite")
    lineage = archive.begin_power_on_episode(_meta(), run_id="run_concurrency")
    device = object()
    archive.activate_lineage(lineage, device=device)

    observed_lock = _ObservedRLock(archive._lock)
    monkeypatch.setattr(archive, "_lock", observed_lock)
    checked_active = Event()
    release_reservation = Event()
    original_require_active = archive._require_active_lineage

    def hold_after_active_check(
        candidate: ReachabilityLineage,
        *,
        device: object,
    ) -> ReachabilityLineage:
        active = original_require_active(candidate, device=device)
        if current_thread().name == "publisher":
            checked_active.set()
            assert release_reservation.wait(_THREAD_TIMEOUT_S)
        return active

    monkeypatch.setattr(archive, "_require_active_lineage", hold_after_active_check)
    publisher, published = _start(
        "publisher",
        lambda: _publish(
            archive,
            lineage,
            device,
            _place(),
            "capture",
            tmp_path / "anchor.json",
        ),
    )
    assert checked_active.wait(_THREAD_TIMEOUT_S)

    close_attempted = observed_lock.observe("closer")
    closer, closed = _start("closer", archive.close)
    assert close_attempted.wait(_THREAD_TIMEOUT_S)

    release_reservation.set()
    published_value, publish_error = _join(publisher, published)
    _, close_error = _join(closer, closed)

    assert publish_error is None
    assert isinstance(published_value, TierACaptureIntent)
    assert isinstance(close_error, FrontierArchiveError)
    assert "active episode lineages" in str(close_error)
    assert archive.get_capture_intent(published_value.intent_id) is not None

    archive.deactivate_lineage(lineage, device=device)
    archive.close()


def test_active_lineage_rejects_every_other_device_without_consuming_grants(
    tmp_path: Path,
) -> None:
    archive = FrontierArchive(tmp_path / "frontier.sqlite")
    lineage = archive.begin_power_on_episode(_meta(), run_id="run_concurrency")
    second = archive.begin_power_on_episode(
        _meta().model_copy(update={"episode_id": "ep_second"}),
        run_id="run_second",
    )
    device = object()
    other_device = object()
    archive.activate_lineage(lineage, device=device)

    with pytest.raises(ForeignArchiveHandleError, match="exact device"):
        archive.require_active_lineage(lineage, device=other_device)
    with pytest.raises(ForeignArchiveHandleError, match="exact device"):
        archive.reserve_tier_a_capture(
            lineage,
            _place(),
            device=other_device,
            observed_at_ms=1_000,
            intent_id="intent_wrong_device",
            manifest_ref=str((tmp_path / "wrong" / "anchor.json").resolve()),
        )
    with pytest.raises(ForeignArchiveHandleError, match="exact device"):
        archive.record_navigation_return(
            lineage,
            _place(),
            device=other_device,
            tier="B",
            navigation_goal=_goal(_place()),
            observed_at_ms=1_000,
        )
    with pytest.raises(ForeignArchiveHandleError, match="exact device"):
        archive.deactivate_lineage(lineage, device=other_device)
    with pytest.raises(ForeignArchiveHandleError, match="already has"):
        archive.activate_lineage(second, device=device)

    # The rejected device collision must not consume the second lineage's
    # one-use grant.
    archive.activate_lineage(second, device=other_device)
    assert archive.pending_tier_a_captures() == ()
    assert archive.entries() == ()
    archive.deactivate_lineage(second, device=other_device)
    archive.deactivate_lineage(lineage, device=device)
    archive.close()


def test_tier_a_completion_rejects_a_reference_without_checked_artifact(
    tmp_path: Path,
) -> None:
    archive = FrontierArchive(tmp_path / "frontier.sqlite")
    lineage = archive.begin_power_on_episode(_meta(), run_id="run_concurrency")
    device = object()
    place = _place()
    archive.activate_lineage(lineage, device=device)
    manifest = (tmp_path / "missing-anchor" / "anchor.json").resolve()
    reserved = archive.reserve_tier_a_capture(
        lineage,
        place,
        device=device,
        observed_at_ms=1_000,
        intent_id="intent_missing_artifact",
        manifest_ref=str(manifest),
    )
    assert isinstance(reserved, TierACaptureIntent)
    fabricated = _reference(lineage, place, manifest)

    with pytest.raises(FrontierArchiveError, match="content-checked"):
        archive.complete_tier_a_capture(reserved, fabricated)

    assert archive.entries() == ()
    pending = archive.get_capture_intent(reserved.intent_id)
    assert pending is not None
    assert pending.intent_id == reserved.intent_id
    archive.deactivate_lineage(lineage, device=device)
    archive.close()


def test_close_waits_for_capture_completion_to_return_its_durable_handle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database = tmp_path / "frontier.sqlite"
    archive = FrontierArchive(database)
    lineage = archive.begin_power_on_episode(_meta(), run_id="run_concurrency")
    device = object()
    place = _place()
    manifest = (tmp_path / "synthetic-anchor" / "anchor.json").resolve()
    archive.activate_lineage(lineage, device=device)
    reserved = archive.reserve_tier_a_capture(
        lineage,
        place,
        device=device,
        observed_at_ms=1_000,
        intent_id="intent_completion_close_race",
        manifest_ref=str(manifest),
    )
    assert isinstance(reserved, TierACaptureIntent)
    archive.deactivate_lineage(lineage, device=device)

    observed_lock = _ObservedRLock(archive._lock)
    monkeypatch.setattr(archive, "_lock", observed_lock)
    checking_artifact = Event()
    release_completion = Event()

    # Artifact validity is orthogonal to this lock-order regression and is
    # exercised fail-closed above plus end-to-end by the anchor coordinator.
    def hold_artifact_check(
        _intent: TierACaptureIntent,
        _reference: TierAAnchorReference,
    ) -> None:
        checking_artifact.set()
        assert release_completion.wait(_THREAD_TIMEOUT_S)

    monkeypatch.setattr(archive, "_verify_capture_artifact", hold_artifact_check)
    completer, completed = _start(
        "completer",
        lambda: archive.complete_tier_a_capture(
            reserved,
            _reference(lineage, place, manifest),
        ),
    )
    assert checking_artifact.wait(_THREAD_TIMEOUT_S)

    close_attempted = observed_lock.observe("closer")
    closer, closed = _start("closer", archive.close)
    assert close_attempted.wait(_THREAD_TIMEOUT_S)

    release_completion.set()
    completed_value, completion_error = _join(completer, completed)
    _, close_error = _join(closer, closed)

    assert completion_error is None
    assert isinstance(completed_value, EarnedState)
    assert close_error is None

    reopened = FrontierArchive(database)
    restored = reopened.get(completed_value.entry_id)
    assert restored is not None
    assert restored.entry_id == completed_value.entry_id
    reopened.close()
