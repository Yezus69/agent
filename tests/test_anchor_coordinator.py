from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from queue import Queue
from threading import Event, RLock, Thread, current_thread
from typing import Any, Iterator

import numpy as np
import pytest

from autodidact.contracts import Action, EpisodeMeta, Observation, PlaceNode
from autodidact.culture.config import CultureModelSpec
from autodidact.culture.scene_gate import InCourseScene
from autodidact.culture.scene_anchor import (
    AnchorRuntimeLineage,
    MAX_ANCHOR_STATE_BYTES,
    PowerOnAnchorOrigin,
    SceneAnchorCandidateRejected,
    SceneAnchorError,
    load_scene_anchor,
    mint_scene_anchor,
)
from autodidact.memory import AnchorRecord, Ledger
from autodidact.orchestrator.anchors import (
    AnchorPublicationError,
    RuntimeAnchorCoordinator,
)
from autodidact.orchestrator.seeding import RuntimeSeedLineageScope
from autodidact.selfplay import (
    EarnedState,
    ForeignArchiveHandleError,
    FrontierArchive,
    FrontierArchiveConflictError,
    TierAAnchorReference,
)

_THREAD_TIMEOUT_S = 5.0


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


class _CultureClient:
    spec = CultureModelSpec(
        backend="llama_cpp_server",
        model_id="test/model",
        revision="revision",
        model_file="model.gguf",
        projector_file="projector.gguf",
        local_files_only=True,
        base_url="http://127.0.0.1:8080",
        request_timeout_seconds=1.0,
        max_attempts=1,
    )

    def complete_model(
        self,
        images: tuple[np.ndarray, ...],
        prompt: str,
        response_model: type[Any],
        *,
        max_tokens: int,
    ) -> InCourseScene:
        assert len(images) == 1
        assert prompt and max_tokens > 0
        assert response_model is InCourseScene
        return InCourseScene(
            mario_visible=True,
            gameplay_hud_visible=True,
            playable_course_world_visible=True,
            course_landmark_visible=True,
            blocking_overlay_visible=False,
            castle_or_menu_visible=False,
            in_course=True,
            visible_evidence="Mario, HUD, and a course landmark are visible",
        )


class _RejectTemporalCandidateOnceClient(_CultureClient):
    def __init__(self) -> None:
        self.calls = 0

    def complete_model(
        self,
        images: tuple[np.ndarray, ...],
        prompt: str,
        response_model: type[Any],
        *,
        max_tokens: int,
    ) -> InCourseScene:
        self.calls += 1
        accepted = not 4 <= self.calls <= 6
        if accepted:
            return super().complete_model(
                images,
                prompt,
                response_model,
                max_tokens=max_tokens,
            )
        assert len(images) == 1
        assert prompt and max_tokens > 0
        assert response_model is InCourseScene
        return InCourseScene(
            mario_visible=False,
            gameplay_hud_visible=False,
            playable_course_world_visible=False,
            course_landmark_visible=False,
            blocking_overlay_visible=False,
            castle_or_menu_visible=True,
            in_course=False,
            visible_evidence="The temporal frame is no longer a playable course.",
        )


class _AnchorDevice:
    def __init__(self, initial_t_game_ms: int) -> None:
        self.t_game_ms = initial_t_game_ms
        self.restored: list[Path] = []
        self.write_attempted: Event | None = None
        self.write_finished: Event | None = None
        self._lock = RLock()

    @contextmanager
    def exclusive_anchor_capture(self) -> Iterator[None]:
        with self._lock:
            yield

    def read(self) -> Observation:
        with self._lock:
            frame = np.zeros((90, 160, 3), dtype=np.uint8)
            frame[0, 0] = 255
            frame_hi = np.zeros((360, 640, 3), dtype=np.uint8)
            frame_hi[0, 0] = 255
            return Observation(
                frame_u8=frame,
                frame_hi_u8=frame_hi,
                audio_i16=None,
                t_game_ms=self.t_game_ms,
            )

    def write(self, action: Action) -> None:
        if self.write_attempted is not None:
            self.write_attempted.set()
        with self._lock:
            self.t_game_ms += action.chunk_len * 1_000 // 30
        if self.write_finished is not None:
            self.write_finished.set()

    def save_anchor(self, destination: str | Path) -> str:
        with self._lock:
            Path(destination).write_bytes(b"opaque device state")
            return "local-save-slot"

    def restore_anchor(self, source: str | Path) -> str:
        with self._lock:
            path = Path(source)
            assert path.read_bytes() == b"opaque device state"
            self.restored.append(path)
            return f"local-restore-{len(self.restored)}"


def _runtime_coordinator(
    archive: FrontierArchive,
    ledger: Ledger,
    artifact_root: Path,
    *,
    client: _CultureClient | None = None,
) -> tuple[RuntimeAnchorCoordinator, RuntimeSeedLineageScope]:
    scope = RuntimeSeedLineageScope(archive)
    coordinator = RuntimeAnchorCoordinator(
        archive,
        ledger,
        client or _CultureClient(),  # type: ignore[arg-type]
        artifact_root,
        lineage_scope=scope,
    )
    return coordinator, scope


def test_scene_rejection_closes_intent_and_keeps_coordinator_ready(
    tmp_path: Path,
) -> None:
    archive = FrontierArchive(tmp_path / "frontier.sqlite")
    ledger = Ledger(tmp_path / "ledger.sqlite")
    client = _RejectTemporalCandidateOnceClient()
    coordinator, scope = _runtime_coordinator(
        archive,
        ledger,
        tmp_path / "anchors",
        client=client,
    )
    assert coordinator.reconcile() == ()
    lineage = archive.begin_power_on_episode(
        _episode("ep_scene_rejection"),
        run_id="run_test",
    )
    device = _AnchorDevice(100)

    with scope.activate(lineage, device):
        with pytest.raises(
            SceneAnchorCandidateRejected,
            match="temporal candidate did not pass",
        ):
            coordinator.capture_first(
                _place("place_rejected", 30),
                device,
                observed_t_game_ms=100,
            )

        assert archive.pending_tier_a_captures() == ()
        assert archive.entries() == ()
        assert ledger.records(kind="anchor") == ()
        assert tuple((tmp_path / "anchors").rglob("*.staging")) == ()

        # No reconcile/restart is needed after a truthful non-admission. The
        # next live candidate can complete through all durable stores.
        accepted = coordinator.capture_first(
            _place("place_accepted", 31),
            device,
            observed_t_game_ms=device.t_game_ms,
        )

    assert (
        archive.require_completed_tier_a_capture(accepted).entry_id
        == accepted.entry_id
    )
    assert len(ledger.records(kind="anchor")) == 1
    assert client.calls == 15
    ledger.close()
    archive.close()


def _episode(
    episode_id: str,
    *,
    save_slot_origin: str | None = None,
) -> EpisodeMeta:
    return EpisodeMeta(
        episode_id=episode_id,
        source="actor",
        config_hash="sha256:test-config",
        adapter="sm64",
        speed_x=4.0,
        save_slot_origin=save_slot_origin,
    )


def _place(node_id: str, index: int) -> PlaceNode:
    embedding = np.zeros(384, dtype=np.float32)
    embedding[index] = 1.0
    return PlaceNode(
        node_id=node_id,
        embedding=embedding,
        thumb_ref=f"thumb:{node_id}",
        name=node_id,
        visits=1,
    )


def test_capture_holds_lineage_and_device_until_archive_publication(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    archive = FrontierArchive(tmp_path / "frontier.sqlite")
    ledger = Ledger(tmp_path / "ledger.sqlite")
    coordinator, scope = _runtime_coordinator(
        archive,
        ledger,
        tmp_path / "anchors",
    )
    assert coordinator.reconcile() == ()
    lineage = archive.begin_power_on_episode(
        _episode("ep_capture_lease"),
        run_id="run_test",
    )
    device = _AnchorDevice(100)

    observed_scope_lock = _ObservedRLock(scope._lock)
    monkeypatch.setattr(scope, "_lock", observed_scope_lock)
    activation = scope.activate(lineage, device)
    activation.__enter__()

    completion_entered = Event()
    allow_completion = Event()
    publication_completed = Event()
    original_completion = archive.complete_tier_a_capture

    def hold_completion(*args: Any, **kwargs: Any) -> EarnedState:
        completion_entered.set()
        assert allow_completion.wait(_THREAD_TIMEOUT_S)
        entry = original_completion(*args, **kwargs)
        publication_completed.set()
        return entry

    monkeypatch.setattr(archive, "complete_tier_a_capture", hold_completion)

    capture_outcome: Queue[EarnedState | BaseException] = Queue(maxsize=1)

    def capture() -> None:
        try:
            capture_outcome.put(
                coordinator.capture_first(
                    _place("place_capture_lease", 8),
                    device,
                    observed_t_game_ms=100,
                )
            )
        except BaseException as error:
            capture_outcome.put(error)

    capture_thread = Thread(target=capture, name="capture")
    capture_thread.start()
    assert completion_entered.wait(_THREAD_TIMEOUT_S)

    write_after_publication: Queue[bool | BaseException] = Queue(maxsize=1)
    device.write_attempted = Event()
    device.write_finished = Event()

    def write() -> None:
        try:
            device.write(Action(stick=(0.0, 0.0), buttons=0, chunk_len=1))
            write_after_publication.put(publication_completed.is_set())
        except BaseException as error:
            write_after_publication.put(error)

    writer = Thread(target=write, name="writer")
    writer.start()
    assert device.write_attempted.wait(_THREAD_TIMEOUT_S)

    deactivation_after_publication: Queue[bool | BaseException] = Queue(maxsize=1)
    deactivation_attempted = observed_scope_lock.observe("deactivator")

    def deactivate() -> None:
        try:
            activation.__exit__(None, None, None)
            deactivation_after_publication.put(publication_completed.is_set())
        except BaseException as error:
            deactivation_after_publication.put(error)

    deactivator = Thread(target=deactivate, name="deactivator")
    deactivator.start()
    assert deactivation_attempted.wait(_THREAD_TIMEOUT_S)

    assert not publication_completed.is_set()
    assert not device.write_finished.is_set()
    assert deactivation_after_publication.empty()

    allow_completion.set()
    for thread in (capture_thread, writer, deactivator):
        thread.join(_THREAD_TIMEOUT_S)
        assert not thread.is_alive(), f"thread {thread.name!r} did not finish"

    captured = capture_outcome.get_nowait()
    assert isinstance(captured, EarnedState)
    assert publication_completed.is_set()
    assert write_after_publication.get_nowait() is True
    assert deactivation_after_publication.get_nowait() is True
    assert archive.require_owned(captured).entry_id == captured.entry_id

    ledger.close()
    archive.close()


def test_capture_requires_an_exclusive_device_capability(tmp_path: Path) -> None:
    archive = FrontierArchive(tmp_path / "frontier.sqlite")
    ledger = Ledger(tmp_path / "ledger.sqlite")
    coordinator, scope = _runtime_coordinator(
        archive,
        ledger,
        tmp_path / "anchors",
    )
    assert coordinator.reconcile() == ()
    lineage = archive.begin_power_on_episode(
        _episode("ep_missing_exclusive_capture"),
        run_id="run_test",
    )
    device = object()

    with (
        scope.activate(lineage, device),
        pytest.raises(TypeError, match="exclusive_anchor_capture"),
    ):
        coordinator.capture_first(
            _place("place_missing_exclusive_capture", 9),
            device,  # type: ignore[arg-type]
            observed_t_game_ms=100,
        )

    assert archive.pending_tier_a_captures() == ()
    assert archive.entries() == ()
    ledger.close()
    archive.close()


def test_runtime_anchor_coordinator_recovers_archive_first_commit_and_parent_chain(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    archive = FrontierArchive(tmp_path / "frontier.sqlite")
    ledger = Ledger(tmp_path / "ledger.sqlite")
    coordinator, scope = _runtime_coordinator(
        archive,
        ledger,
        tmp_path / "anchors",
    )
    root_lineage = archive.begin_power_on_episode(
        _episode("ep_root"),
        run_id="run_test",
    )
    root_place = _place("place_root", 0)
    device = _AnchorDevice(100)
    assert coordinator.reconcile() == ()

    append_anchor = ledger.append_anchor

    def interrupted_append(
        _record: AnchorRecord,
        *,
        event_id: str | None = None,
    ) -> object:
        del event_id
        raise RuntimeError("simulated interruption after archive commit")

    monkeypatch.setattr(ledger, "append_anchor", interrupted_append)
    with (
        scope.activate(root_lineage, device),
        pytest.raises(RuntimeError, match="simulated interruption"),
    ):
        coordinator.capture_first(
            root_place,
            device,
            observed_t_game_ms=100,
        )
    assert archive.verify_integrity().entry_count == 1
    assert ledger.records(kind="anchor") == ()
    with pytest.raises(AnchorPublicationError, match="not reconciled"):
        coordinator.restore_earned(_AnchorDevice(0), archive.entries()[0])

    monkeypatch.setattr(ledger, "append_anchor", append_anchor)
    reconciled = coordinator.reconcile()
    assert len(reconciled) == 1
    root = archive.entries()[0]
    reference = root.return_reference
    assert isinstance(reference, TierAAnchorReference)
    assert reconciled[0].lineage_id == root_lineage.lineage_id
    assert reconciled[0].origin == "power_on"
    assert ledger.records(kind="anchor")[0].payload == reconciled[0]
    loaded = coordinator.load_earned(root)
    assert loaded.manifest.anchor_id == reference.anchor_id
    assert loaded.manifest.lineage == reference.runtime_lineage

    # A durable manifest resolves into a new device-local slot; no stale slot
    # identity is persisted in the frontier archive.
    replacement = _AnchorDevice(0)
    assert coordinator.restore_earned(replacement, root) == "local-restore-1"
    assert len(replacement.restored) == 1

    child_lineage = archive.begin_from_earned_state(
        _episode("ep_child", save_slot_origin=reference.anchor_id),
        root,
        run_id="run_test",
    )
    child_device = _AnchorDevice(200)
    with scope.activate(child_lineage, child_device):
        child = coordinator.capture_first(
            _place("place_child", 1),
            child_device,
            observed_t_game_ms=200,
        )
    assert child.root_entry_id == root.entry_id

    records = tuple(record.payload for record in ledger.records(kind="anchor"))
    assert len(records) == 2
    child_record = records[1]
    assert isinstance(child_record, AnchorRecord)
    assert child_record.lineage_id == child_lineage.lineage_id
    assert child_record.parent_anchor_id == reference.anchor_id
    assert child_record.parent_manifest_sha256 == reference.manifest_sha256
    assert child_record.parent_state_sha256 == reference.state_sha256
    assert coordinator.reconcile() == records
    assert ledger.verify_integrity().record_count == 2

    ledger.close()
    archive.close()


def test_reconcile_recovers_artifact_minted_after_durable_intent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    archive_path = tmp_path / "frontier.sqlite"
    ledger_path = tmp_path / "ledger.sqlite"
    artifact_root = tmp_path / "anchors"
    archive = FrontierArchive(archive_path)
    ledger = Ledger(ledger_path)
    coordinator, scope = _runtime_coordinator(archive, ledger, artifact_root)
    assert coordinator.reconcile() == ()
    lineage = archive.begin_power_on_episode(
        _episode("ep_artifact_crash"),
        run_id="run_test",
    )

    def interrupted_completion(*_args, **_kwargs):
        raise RuntimeError("simulated interruption after artifact mint")

    monkeypatch.setattr(
        archive,
        "complete_tier_a_capture",
        interrupted_completion,
    )
    device = _AnchorDevice(600)
    with (
        scope.activate(lineage, device),
        pytest.raises(RuntimeError, match="after artifact mint"),
    ):
        coordinator.capture_first(
            _place("place_artifact_crash", 4),
            device,
            observed_t_game_ms=600,
        )

    assert archive.entries() == ()
    pending = archive.pending_tier_a_captures()
    assert len(pending) == 1
    assert Path(pending[0].manifest_ref).is_file()
    archive.close()
    ledger.close()

    reopened_archive = FrontierArchive(archive_path)
    reopened_ledger = Ledger(ledger_path)
    restarted, _restarted_scope = _runtime_coordinator(
        reopened_archive,
        reopened_ledger,
        artifact_root,
    )
    records = restarted.reconcile()

    assert len(records) == 1
    assert reopened_archive.pending_tier_a_captures() == ()
    assert len(reopened_archive.entries()) == 1
    assert reopened_ledger.records(kind="anchor")[0].payload == records[0]
    reopened_ledger.close()
    reopened_archive.close()


def test_reconcile_refuses_tampered_intent_artifact(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    archive = FrontierArchive(tmp_path / "frontier.sqlite")
    ledger = Ledger(tmp_path / "ledger.sqlite")
    coordinator, scope = _runtime_coordinator(
        archive,
        ledger,
        tmp_path / "anchors",
    )
    assert coordinator.reconcile() == ()
    lineage = archive.begin_power_on_episode(
        _episode("ep_tampered"),
        run_id="run_test",
    )
    original_completion = archive.complete_tier_a_capture

    def crash_before_archive(*_args, **_kwargs):
        raise RuntimeError("crash")

    monkeypatch.setattr(
        archive,
        "complete_tier_a_capture",
        crash_before_archive,
    )
    device = _AnchorDevice(700)
    with (
        scope.activate(lineage, device),
        pytest.raises(RuntimeError, match="crash"),
    ):
        coordinator.capture_first(
            _place("place_tampered", 5),
            device,
            observed_t_game_ms=700,
        )
    monkeypatch.setattr(
        archive,
        "complete_tier_a_capture",
        original_completion,
    )

    intent = archive.pending_tier_a_captures()[0]
    loaded = load_scene_anchor(intent.manifest_ref)
    with loaded.state_path.open("wb") as oversized:
        oversized.truncate(MAX_ANCHOR_STATE_BYTES + 1)
    with pytest.raises(SceneAnchorError, match="state exceeds its size limit"):
        load_scene_anchor(intent.manifest_ref)
    with pytest.raises(AnchorPublicationError, match="invalid or mismatched"):
        coordinator.reconcile()

    assert archive.entries() == ()
    assert archive.pending_tier_a_captures() == ()
    assert ledger.records(kind="anchor") == ()
    assert archive.verify_integrity().entry_count == 0
    ledger.close()
    archive.close()


def test_mismatched_intent_is_abandoned_and_later_live_capture_succeeds(
    tmp_path: Path,
) -> None:
    archive = FrontierArchive(tmp_path / "frontier.sqlite")
    ledger = Ledger(tmp_path / "ledger.sqlite")
    artifact_root = tmp_path / "anchors"
    coordinator, scope = _runtime_coordinator(archive, ledger, artifact_root)
    intended = archive.begin_power_on_episode(
        _episode("ep_intended"),
        run_id="run_test",
    )
    place = _place("place_mismatched", 6)
    mismatched_destination = artifact_root / "mismatched"
    intended_device = object()
    with scope.activate(intended, intended_device):
        archive.reserve_tier_a_capture(
            intended,
            place,
            device=intended_device,
            observed_at_ms=800,
            intent_id="anchor_intent_mismatched",
            manifest_ref=str(mismatched_destination / "anchor.json"),
        )
    other = archive.begin_power_on_episode(
        _episode("ep_other"),
        run_id="run_other",
    )
    mint_scene_anchor(
        _CultureClient(),  # type: ignore[arg-type]
        _AnchorDevice(800),
        mismatched_destination,
        lineage=AnchorRuntimeLineage(
            lineage_id=other.lineage_id,
            run_id=other.run_id,
            place_node=place.node_id,
            episode_meta=other.episode_meta,
            origin=PowerOnAnchorOrigin(),
            observed_t_game_ms=800,
        ),
    )

    with pytest.raises(AnchorPublicationError, match="managed destination"):
        coordinator.reconcile()
    assert archive.entries() == ()
    assert archive.pending_tier_a_captures() == ()

    reuse = archive.begin_power_on_episode(
        _episode("ep_reuse"),
        run_id="run_test",
    )
    reuse_device = object()
    with (
        scope.activate(reuse, reuse_device),
        pytest.raises(FrontierArchiveConflictError),
    ):
        archive.reserve_tier_a_capture(
            reuse,
            place,
            device=reuse_device,
            observed_at_ms=800,
            intent_id="anchor_intent_mismatched",
            manifest_ref=str(artifact_root / "reused" / "anchor.json"),
        )
    assert archive.verify_integrity().entry_count == 0

    assert coordinator.reconcile() == ()
    later = archive.begin_power_on_episode(
        _episode("ep_later"),
        run_id="run_test",
    )
    later_device = _AnchorDevice(900)
    with scope.activate(later, later_device):
        entry = coordinator.capture_first(
            place,
            later_device,
            observed_t_game_ms=900,
        )
    assert entry.manifest_ref != str(mismatched_destination / "anchor.json")
    assert len(archive.entries()) == 1
    ledger.close()
    archive.close()


def test_missing_intent_artifact_does_not_block_later_live_capture(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    archive = FrontierArchive(tmp_path / "frontier.sqlite")
    ledger = Ledger(tmp_path / "ledger.sqlite")
    artifact_root = tmp_path / "anchors"
    coordinator, scope = _runtime_coordinator(archive, ledger, artifact_root)
    assert coordinator.reconcile() == ()
    missing_lineage = archive.begin_power_on_episode(
        _episode("ep_missing_artifact"),
        run_id="run_test",
    )
    place = _place("place_missing_artifact", 7)

    def fail_before_artifact(*_args, **_kwargs):
        raise RuntimeError("capture failed before artifact publication")

    missing_device = _AnchorDevice(1_000)
    with monkeypatch.context() as scoped_patch:
        scoped_patch.setattr(
            "autodidact.orchestrator.anchors.mint_scene_anchor",
            fail_before_artifact,
        )
        with (
            scope.activate(missing_lineage, missing_device),
            pytest.raises(RuntimeError, match="before artifact publication"),
        ):
            coordinator.capture_first(
                place,
                missing_device,
                observed_t_game_ms=1_000,
            )

    missing_manifest = Path(archive.pending_tier_a_captures()[0].manifest_ref)
    abandoned_staging = (
        missing_manifest.parent.parent / f".{missing_manifest.parent.name}.staging"
    )
    abandoned_staging.mkdir(parents=True)
    (abandoned_staging / "partial.state").write_bytes(b"partial")

    assert coordinator.reconcile() == ()
    assert not abandoned_staging.exists()
    assert archive.pending_tier_a_captures() == ()
    assert archive.entries() == ()

    later = archive.begin_power_on_episode(
        _episode("ep_after_missing"),
        run_id="run_test",
    )
    later_device = _AnchorDevice(1_100)
    with scope.activate(later, later_device):
        entry = coordinator.capture_first(
            place,
            later_device,
            observed_t_game_ms=1_100,
        )
    assert entry.manifest_ref != str(missing_manifest)
    assert len(archive.entries()) == 1
    ledger.close()
    archive.close()


def test_coordinator_refuses_preplanted_artifacts_and_ledger_only_claims(
    tmp_path: Path,
) -> None:
    archive = FrontierArchive(tmp_path / "frontier.sqlite")
    ledger = Ledger(tmp_path / "ledger.sqlite")
    artifact_root = tmp_path / "anchors"
    coordinator, scope = _runtime_coordinator(archive, ledger, artifact_root)
    assert coordinator.reconcile() == ()
    lineage = archive.begin_power_on_episode(
        _episode("ep_preplanted"),
        run_id="run_test",
    )
    place = _place("place_preplanted", 2)
    planted = artifact_root / "capture_preplanted_without_intent"
    planted.mkdir(parents=True)
    (planted / "anchor.json").write_text("{}", encoding="utf-8")

    device = _AnchorDevice(300)
    with scope.activate(lineage, device):
        entry = coordinator.capture_first(
            place,
            device,
            observed_t_game_ms=300,
        )
    assert entry.manifest_ref != str(planted / "anchor.json")
    assert (planted / "anchor.json").read_text(encoding="utf-8") == "{}"
    assert len(archive.entries()) == 1

    ledger.append_anchor(
        AnchorRecord(
            anchor_id=f"anchor_{'a' * 64}",
            lineage_id="lineage_unearned",
            run_id="run_test",
            place_node="place_unearned",
            episode=_episode("ep_unearned"),
            origin="power_on",
            observed_t_game_ms=400,
            manifest_ref="anchors/unearned/anchor.json",
            manifest_sha256="b" * 64,
            state_sha256="c" * 64,
        )
    )
    with pytest.raises(AnchorPublicationError, match="has no frontier entry"):
        coordinator.reconcile()

    ledger.close()
    archive.close()


def test_historical_lineage_cannot_be_reactivated_or_publish(
    tmp_path: Path,
) -> None:
    database = tmp_path / "frontier.sqlite"
    archive = FrontierArchive(database)
    scope = RuntimeSeedLineageScope(archive)
    lineage = archive.begin_power_on_episode(
        _episode("ep_historical"),
        run_id="run_test",
    )
    device = _AnchorDevice(500)
    with scope.activate(lineage, device):
        assert scope.require_active(device) == lineage

    with pytest.raises(ForeignArchiveHandleError, match="fresh activation"):
        with scope.activate(lineage, device):
            pass
    with pytest.raises(ForeignArchiveHandleError, match="not active"):
        archive.reserve_tier_a_capture(
            lineage,
            _place("place_historical", 3),
            device=device,
            observed_at_ms=500,
            intent_id="historical_intent",
            manifest_ref=str(tmp_path / "historical" / "anchor.json"),
        )
    archive.close()

    reopened = FrontierArchive(database)
    historical = reopened.lineages()[0]
    reopened_scope = RuntimeSeedLineageScope(reopened)
    with pytest.raises(ForeignArchiveHandleError, match="fresh activation"):
        with reopened_scope.activate(historical, _AnchorDevice(0)):
            pass
    reopened.close()
