from __future__ import annotations

from pathlib import Path
from queue import Empty
from threading import Event

import numpy as np
import pytest

from autodidact.actor import (
    GOAL_TOKEN_DIM,
    PAD_ACTION_DIM,
    SELF_IMITATION_ACTION_ARRAY,
    SELF_IMITATION_GOAL_ARRAY,
    SELF_IMITATION_GOAL_ID_ARRAY,
    SELF_IMITATION_LATENT_ARRAY,
    SELF_IMITATION_RETURN_ARRAY,
    VerifiedSelfImitationBatch,
    self_imitation_goal_identity,
)
from autodidact.contracts import (
    EpisodeMeta,
    GoalContext,
    GoalPredicate,
    GoalSpec,
    GoalVerification,
    Verdict,
)
from autodidact.memory import EvidenceRef, Ledger, SeedSessionRecord
from autodidact.orchestrator.actor_success import (
    ACTOR_SI_DERIVED_PREFIX,
    ACTOR_SI_SOURCE_MANIFEST_ARRAY,
    ACTOR_SI_VERDICT_HASH_ARRAY,
    ACTOR_SI_VERDICT_SEQUENCE_ARRAY,
    ActorSuccessAdmissionFailed,
    ActorSuccessAdmissionService,
    SEED_SI_DERIVED_PREFIX,
    SelfImitationDelivery,
    actor_success_batch_idempotency_key,
)
from autodidact.selfplay import FrontierArchive, VerifiedSuccessHandoff
from autodidact.worldmodel.replay import ReplayStore
from autodidact.worldmodel.sequences import CONTINUE_ARRAY, IS_FIRST_ARRAY


def _meta(episode_id: str, *, source: str = "actor") -> EpisodeMeta:
    return EpisodeMeta.model_validate(
        {
            "episode_id": episode_id,
            "source": source,
            "config_hash": "sha256:runtime-actor-success-test",
            "adapter": "sm64",
            "speed_x": 4.0,
            "save_slot_origin": None,
        }
    )


def _goal(goal_id: str) -> GoalSpec:
    return GoalSpec(
        goal_id=goal_id,
        text="Reach the visible objective",
        predicate=GoalPredicate(checker_id="sm64/reach@v1", params={}),
        difficulty_est=0.5,
        proposer="director",
        context=GoalContext(place_node="castle_grounds", save_slot=None),
        verify=GoalVerification(
            clip_pre_s=1.0,
            clip_post_s=1.0,
            vlm_spotcheck_p=0.1,
        ),
    )


def _verdict(
    goal: GoalSpec,
    episode_id: str,
    *,
    result: str = "achieved",
    flips: int = 0,
    confidence: float = 0.91,
) -> Verdict:
    return Verdict.model_validate(
        {
            "goal_id": goal.goal_id,
            "episode_id": episode_id,
            "result": result,
            "confidence": confidence,
            "source": "checker",
            "evidence": [{"t_ms": 1_500, "note": "visible success"}],
            "flips": flips,
        }
    )


def _source_arrays(
    goal_id: str,
    *,
    steps: int = 3,
    fabricated_return: bool = False,
    is_first: bool = True,
    terminal: bool = True,
) -> dict[str, np.ndarray]:
    actions = np.zeros((steps, PAD_ACTION_DIM), dtype=np.float32)
    actions[:, 0] = np.linspace(-0.5, 0.5, steps, dtype=np.float32)
    actions[:, 2] = 1.0
    arrays = {
        SELF_IMITATION_LATENT_ARRAY: np.arange(
            steps * 8,
            dtype=np.float32,
        ).reshape(steps, 8),
        SELF_IMITATION_GOAL_ARRAY: np.full(
            (steps, GOAL_TOKEN_DIM),
            0.25,
            dtype=np.float32,
        ),
        SELF_IMITATION_ACTION_ARRAY: actions,
        SELF_IMITATION_GOAL_ID_ARRAY: self_imitation_goal_identity(
            goal_id,
            steps,
        ),
        IS_FIRST_ARRAY: np.array(
            [is_first, *([False] * (steps - 1))],
            dtype=np.bool_,
        ),
        CONTINUE_ARRAY: np.array(
            [1.0] * (steps - 1) + [0.0 if terminal else 1.0],
            dtype=np.float32,
        ),
    }
    if fabricated_return:
        arrays[SELF_IMITATION_RETURN_ARRAY] = np.full(
            steps,
            99.0,
            dtype=np.float32,
        )
    return arrays


def _durable_success(
    root: Path,
    *,
    episode_id: str = "ep_actor_success",
    source: str = "actor",
    result: str = "achieved",
    flips: int = 0,
    fabricated_return: bool = False,
    terminal: bool = True,
):
    meta = _meta(episode_id, source=source)
    goal = _goal(f"goal_{episode_id}")
    archive = FrontierArchive(root / "frontier.sqlite")
    ledger = Ledger(root / "ledger.sqlite")
    replay = ReplayStore(root / "replay", shard_steps=4)
    if source != "eval":
        archive.begin_power_on_episode(meta, run_id="runtime-test")
    goal_receipt = ledger.append_goal(goal)
    source_info = replay.write_shard(
        f"collector:{episode_id}:part:00000000",
        _source_arrays(
            goal.goal_id,
            fabricated_return=fabricated_return,
            terminal=terminal,
        ),
        meta,
        goal_id=goal.goal_id,
    )
    verdict_receipt = ledger.append_verdict(
        _verdict(goal, episode_id, result=result, flips=flips)
    )
    return (
        archive,
        ledger,
        replay,
        goal,
        source_info,
        goal_receipt,
        verdict_receipt,
    )


def _durable_seed_success(
    root: Path,
    *,
    completion_event_id: str | None = None,
):
    episode_id = "ep_seed_success"
    meta = _meta(episode_id, source="director_seed")
    goal = _goal(f"goal_{episode_id}")
    archive = FrontierArchive(root / "frontier.sqlite")
    ledger = Ledger(root / "ledger.sqlite")
    replay = ReplayStore(root / "replay", shard_steps=4)
    archive.begin_power_on_episode(meta, run_id="runtime-seed-test")
    goal_receipt = ledger.append_goal(goal)
    evidence = (
        EvidenceRef(
            uri=f"ledger:{goal_receipt.event_id}",
            sha256=f"sha256:{goal_receipt.record_hash}",
            note="durable seed authorization",
        ),
    )
    session_id = "session_seed_success"
    started = SeedSessionRecord(
        session_id=session_id,
        episode_ids=(episode_id,),
        goal_ids=(goal.goal_id,),
        summary="S1 started; start=boot; outcome=pending",
        evidence=evidence,
    )
    start_receipt = ledger.append_seed_session(
        started,
        event_id=f"seed_session_start:{session_id}",
    )
    source_info = replay.write_shard(
        f"collector:{episode_id}:part:00000000",
        _source_arrays(goal.goal_id),
        meta,
        goal_id=goal.goal_id,
    )
    completed = SeedSessionRecord(
        session_id=session_id,
        episode_ids=(episode_id,),
        goal_ids=(goal.goal_id,),
        summary="S1 completed; decisions=3; simulated_ms=1000; start=boot",
        evidence=evidence,
    )
    completion_receipt = ledger.append_seed_session(
        completed,
        event_id=completion_event_id,
    )
    verdict_receipt = ledger.append_verdict(_verdict(goal, episode_id))
    return (
        archive,
        ledger,
        replay,
        source_info,
        goal_receipt,
        start_receipt,
        completion_receipt,
        verdict_receipt,
    )
@pytest.mark.parametrize("source", ["actor", "hint_biased"])
def test_service_derives_verdict_grounded_immutable_batch_once(
    tmp_path: Path,
    source: str,
) -> None:
    (
        archive,
        ledger,
        replay,
        _goal_value,
        source_info,
        _goal_receipt,
        verdict_receipt,
    ) = _durable_success(tmp_path, source=source)
    published: list[VerifiedSelfImitationBatch] = []
    try:
        service = ActorSuccessAdmissionService(
            ledger,
            archive,
            replay,
            state_path=tmp_path / "actor-si.sqlite",
            publish=published.append,
        )
        first = service.scan_once()
        second = service.scan_once()

        assert first.scanned_verdicts == 1
        assert first.eligible_verdicts == 1
        assert first.derived_shards_created == 1
        assert first.callback_publications == 1
        assert first.pending_admissions == 0
        assert first.acknowledged_admissions == 1
        assert second.derived_shards_created == 0
        assert second.callback_publications == 0
        assert len(published) == 1

        batch = VerifiedSelfImitationBatch.require_issued(published[0])
        assert batch.episode_meta.source == source
        assert batch.verdict == verdict_receipt.payload
        assert batch.si_returns.tolist() == [1.0, 1.0, 1.0]
        assert actor_success_batch_idempotency_key(batch).startswith(
            "actor-si-batch:v1:"
        )

        shards = replay.list_shards()
        assert len(shards) == 2
        derived = next(
            info for info in shards if info.shard_id.startswith(ACTOR_SI_DERIVED_PREFIX)
        )
        assert SELF_IMITATION_RETURN_ARRAY in derived.immutable_array_names
        assert ACTOR_SI_VERDICT_HASH_ARRAY in derived.immutable_array_names
        assert ACTOR_SI_SOURCE_MANIFEST_ARRAY in derived.immutable_array_names
        assert ACTOR_SI_VERDICT_SEQUENCE_ARRAY in derived.immutable_array_names
        assert SELF_IMITATION_RETURN_ARRAY not in source_info.array_names
        with replay.open_sample(derived) as opened:
            assert opened[SELF_IMITATION_RETURN_ARRAY].tolist() == [1.0, 1.0, 1.0]
            expected_verdict_hash = np.frombuffer(
                bytes.fromhex(verdict_receipt.record_hash),
                dtype=np.uint8,
            )
            expected_source_hash = np.frombuffer(
                bytes.fromhex(source_info.manifest_sha256),
                dtype=np.uint8,
            )
            assert np.array_equal(
                opened[ACTOR_SI_VERDICT_HASH_ARRAY],
                np.broadcast_to(expected_verdict_hash, (3, 32)),
            )
            assert np.array_equal(
                opened[ACTOR_SI_SOURCE_MANIFEST_ARRAY],
                np.broadcast_to(expected_source_hash, (3, 32)),
            )
            assert (
                opened[ACTOR_SI_VERDICT_SEQUENCE_ARRAY].tolist()
                == [verdict_receipt.sequence] * 3
            )
        service.close()

        after_restart: list[VerifiedSelfImitationBatch] = []
        restarted = ActorSuccessAdmissionService(
            ledger,
            archive,
            replay,
            state_path=tmp_path / "actor-si.sqlite",
            publish=after_restart.append,
        )
        result = restarted.scan_once()
        assert result.callback_publications == 0
        assert result.acknowledged_admissions == 1
        assert after_restart == []
        assert len(replay.list_shards()) == 2
        restarted.close()
    finally:
        ledger.close()
        archive.close()


def test_queue_delivery_replays_same_batch_until_explicit_ack(
    tmp_path: Path,
) -> None:
    archive, ledger, replay, *_ = _durable_success(tmp_path)
    state_path = tmp_path / "actor-si.sqlite"
    try:
        first_service = ActorSuccessAdmissionService(
            ledger,
            archive,
            replay,
            state_path=state_path,
        )
        first_result = first_service.scan_once()
        assert first_result.queue_publications == 1
        first_batch = first_service.get(0)
        first_key = actor_success_batch_idempotency_key(first_batch)
        first_slice = first_batch.replay_slice
        first_service.close()

        restarted = ActorSuccessAdmissionService(
            ledger,
            archive,
            replay,
            state_path=state_path,
        )
        retry_result = restarted.scan_once()
        assert retry_result.derived_shards_created == 0
        assert retry_result.queue_publications == 1
        retried_batch = restarted.get(0)
        assert retried_batch.replay_slice == first_slice
        assert actor_success_batch_idempotency_key(retried_batch) == first_key
        assert restarted.acknowledge(retried_batch)
        assert not restarted.acknowledge(retried_batch)
        restarted.close()

        acknowledged = ActorSuccessAdmissionService(
            ledger,
            archive,
            replay,
            state_path=state_path,
        )
        final_result = acknowledged.scan_once()
        assert final_result.queue_publications == 0
        with pytest.raises(Empty):
            acknowledged.get(0)
        acknowledged.close()
    finally:
        ledger.close()
        archive.close()


def test_seed_success_stays_pending_across_halt_and_replays_after_restart(
    tmp_path: Path,
) -> None:
    (
        archive,
        ledger,
        replay,
        source_info,
        *_receipts,
    ) = _durable_seed_success(tmp_path)
    state_path = tmp_path / "self-imitation.sqlite"
    ready = {"value": False}
    delivery = {"value": SelfImitationDelivery.DEFERRED}
    published: list[VerifiedSelfImitationBatch] = []

    def publish(batch: VerifiedSelfImitationBatch) -> SelfImitationDelivery:
        published.append(batch)
        return delivery["value"]

    try:
        halted = ActorSuccessAdmissionService(
            ledger,
            archive,
            replay,
            state_path=state_path,
            publish=publish,
            consumer_ready=lambda: ready["value"],
        )
        discovered = halted.scan_once()
        assert discovered.derived_shards_created == 1
        assert discovered.callback_publications == 0
        assert discovered.pending_admissions == 1
        assert discovered.acknowledged_admissions == 0
        assert published == []
        assert replay.get_info(source_info.shard_id).retention.has_verdict

        derived = next(
            info
            for info in replay.list_shards()
            if info.shard_id.startswith(SEED_SI_DERIVED_PREFIX)
        )
        with replay.open_sample(derived) as opened:
            assert opened[SELF_IMITATION_RETURN_ARRAY].tolist() == [1.0, 1.0, 1.0]
            assert ACTOR_SI_VERDICT_HASH_ARRAY in opened.arrays
            assert ACTOR_SI_SOURCE_MANIFEST_ARRAY in opened.arrays
        halted.close()

        # A process restart reconstructs the sealed seed handoff from the
        # ordered durable receipt chain and exact derived replay generation.
        ready["value"] = True
        restarted = ActorSuccessAdmissionService(
            ledger,
            archive,
            replay,
            state_path=state_path,
            publish=publish,
            consumer_ready=lambda: ready["value"],
        )
        deferred = restarted.scan_once()
        assert deferred.callback_publications == 1
        assert deferred.deferred_publications == 1
        assert deferred.pending_admissions == 1
        assert deferred.acknowledged_admissions == 0
        assert restarted.last_fatal_error is None
        assert published[-1].episode_meta.source == "director_seed"
        assert published[-1].replay_slice.shard_id == derived.shard_id

        delivery["value"] = SelfImitationDelivery.APPLIED
        applied = restarted.scan_once()
        assert applied.callback_publications == 1
        assert applied.deferred_publications == 0
        assert applied.pending_admissions == 0
        assert applied.acknowledged_admissions == 1
        restarted.close()
    finally:
        ledger.close()
        archive.close()


def test_seed_handoff_recovery_rejects_noncanonical_completion_event(
    tmp_path: Path,
) -> None:
    (
        archive,
        ledger,
        replay,
        _source,
        goal_receipt,
        start_receipt,
        completion_receipt,
        verdict_receipt,
    ) = _durable_seed_success(
        tmp_path,
        completion_event_id="seed_completion:foreign",
    )
    try:
        with pytest.raises(ValueError, match="canonical completion"):
            VerifiedSuccessHandoff.admit_from_durable_receipts(
                goal_receipt,
                start_receipt,
                completion_receipt,
                verdict_receipt,
                ledger=ledger,
                archive=archive,
                replay=replay,
            )
        assert len(replay.list_shards()) == 1
    finally:
        ledger.close()
        archive.close()


def test_service_derives_all_episode_parts_before_minting_batches(
    tmp_path: Path,
) -> None:
    archive, ledger, replay, goal, first_source, *_ = _durable_success(
        tmp_path,
        terminal=False,
    )
    replay.write_shard(
        f"collector:{first_source.episode_meta.episode_id}:part:00000001",
        _source_arrays(goal.goal_id, steps=2, is_first=False),
        first_source.episode_meta,
        goal_id=goal.goal_id,
    )
    published: list[VerifiedSelfImitationBatch] = []
    try:
        service = ActorSuccessAdmissionService(
            ledger,
            archive,
            replay,
            state_path=tmp_path / "actor-si.sqlite",
            publish=published.append,
        )
        first = service.scan_once()
        second = service.scan_once()

        assert first.derived_shards_created == 2
        assert first.callback_publications == 2
        assert sorted(batch.si_returns.shape[0] for batch in published) == [2, 3]
        assert len(replay.list_shards()) == 4
        assert second.derived_shards_created == 0
        assert second.callback_publications == 0
        service.close()
    finally:
        ledger.close()
        archive.close()


def test_growing_episode_is_deferred_until_terminal_without_partial_ack(
    tmp_path: Path,
) -> None:
    archive, ledger, replay, goal, first_source, *_ = _durable_success(
        tmp_path,
        terminal=False,
    )
    published: list[VerifiedSelfImitationBatch] = []
    scan_results = []
    first_scan = Event()
    published_all = Event()
    service: ActorSuccessAdmissionService | None = None

    def publish(batch: VerifiedSelfImitationBatch) -> None:
        published.append(batch)
        if len(published) == 2:
            published_all.set()

    try:
        service = ActorSuccessAdmissionService(
            ledger,
            archive,
            replay,
            state_path=tmp_path / "actor-si.sqlite",
            publish=publish,
            poll_interval_seconds=0.01,
        )
        original_scan = service.scan_once

        def observed_scan():
            result = original_scan()
            scan_results.append(result)
            first_scan.set()
            return result

        service.scan_once = observed_scan  # type: ignore[method-assign]
        service.start()
        assert first_scan.wait(5.0)
        assert published == []
        assert scan_results[0].deferred_episode_snapshots == 1
        assert service.snapshot().pending_admissions == 0
        assert service.last_fatal_error is None
        assert len(replay.list_shards()) == 1

        replay.write_shard(
            f"collector:{first_source.episode_meta.episode_id}:part:00000001",
            _source_arrays(goal.goal_id, steps=2, is_first=False),
            first_source.episode_meta,
            goal_id=goal.goal_id,
        )
        assert published_all.wait(5.0)
        service.close(timeout_seconds=5.0)

        assert sorted(batch.si_returns.shape[0] for batch in published) == [2, 3]
        assert service.last_fatal_error is None
        assert len(replay.list_shards()) == 4
    finally:
        if service is not None:
            service.close(timeout_seconds=5.0)
        ledger.close()
        archive.close()


def test_close_keeps_live_timeout_retryable_and_does_not_close_outbox(
    tmp_path: Path,
) -> None:
    archive, ledger, replay, *_ = _durable_success(tmp_path)
    entered = Event()
    release = Event()
    service: ActorSuccessAdmissionService | None = None

    def blocking_publish(_batch: VerifiedSelfImitationBatch) -> None:
        entered.set()
        assert release.wait(5.0)

    try:
        service = ActorSuccessAdmissionService(
            ledger,
            archive,
            replay,
            state_path=tmp_path / "actor-si.sqlite",
            publish=blocking_publish,
            poll_interval_seconds=0.01,
        )
        service.start()
        assert entered.wait(5.0)

        with pytest.raises(TimeoutError, match="did not stop"):
            service.close(timeout_seconds=0.0)
        timed_out = service.snapshot()
        assert timed_out.running
        assert not timed_out.stopped

        release.set()
        service.close(timeout_seconds=5.0)
        service.close(timeout_seconds=0.0)
    finally:
        release.set()
        if service is not None:
            service.close(timeout_seconds=5.0)
        ledger.close()
        archive.close()


def test_stop_finishes_current_delivery_without_starting_the_next(
    tmp_path: Path,
) -> None:
    archive, ledger, replay, goal, first_source, *_ = _durable_success(
        tmp_path,
        terminal=False,
    )
    replay.write_shard(
        f"collector:{first_source.episode_meta.episode_id}:part:00000001",
        _source_arrays(goal.goal_id, steps=2, is_first=False),
        first_source.episode_meta,
        goal_id=goal.goal_id,
    )
    entered = Event()
    release = Event()
    published: list[VerifiedSelfImitationBatch] = []
    service: ActorSuccessAdmissionService | None = None

    def blocking_publish(batch: VerifiedSelfImitationBatch) -> None:
        published.append(batch)
        entered.set()
        assert release.wait(5.0)

    try:
        service = ActorSuccessAdmissionService(
            ledger,
            archive,
            replay,
            state_path=tmp_path / "actor-si.sqlite",
            publish=blocking_publish,
            poll_interval_seconds=0.01,
        )
        service.start()
        assert entered.wait(5.0)

        with pytest.raises(TimeoutError, match="did not stop"):
            service.stop(timeout_seconds=0.0)
        release.set()
        service.stop(timeout_seconds=5.0)

        snapshot = service.snapshot()
        assert len(published) == 1
        assert snapshot.acknowledged_admissions == 1
        assert snapshot.pending_admissions == 1
        service.close(timeout_seconds=0.0)
    finally:
        release.set()
        if service is not None:
            service.close(timeout_seconds=5.0)
        ledger.close()
        archive.close()


def test_close_reaps_joined_terminal_worker_and_surfaces_failure_once(
    tmp_path: Path,
) -> None:
    archive, ledger, replay, *_ = _durable_success(tmp_path)
    entered = Event()
    original = RuntimeError("learner callback unavailable")
    service: ActorSuccessAdmissionService | None = None

    def failing_publish(_batch: VerifiedSelfImitationBatch) -> None:
        entered.set()
        raise original

    try:
        service = ActorSuccessAdmissionService(
            ledger,
            archive,
            replay,
            state_path=tmp_path / "actor-si.sqlite",
            publish=failing_publish,
            poll_interval_seconds=0.01,
        )
        service.start()
        assert entered.wait(5.0)

        with pytest.raises(ActorSuccessAdmissionFailed) as failure:
            service.close(timeout_seconds=5.0)
        assert failure.value.cause is original
        service.close(timeout_seconds=0.0)
    finally:
        if service is not None:
            service.close(timeout_seconds=5.0)
        ledger.close()
        archive.close()


def test_callback_failure_leaves_stable_outbox_for_restart_retry(
    tmp_path: Path,
) -> None:
    archive, ledger, replay, *_ = _durable_success(tmp_path)
    state_path = tmp_path / "actor-si.sqlite"
    attempted_keys: list[str] = []

    def fail_after_observing(batch: VerifiedSelfImitationBatch) -> None:
        attempted_keys.append(actor_success_batch_idempotency_key(batch))
        raise RuntimeError("learner callback unavailable")

    try:
        failing = ActorSuccessAdmissionService(
            ledger,
            archive,
            replay,
            state_path=state_path,
            publish=fail_after_observing,
        )
        with pytest.raises(RuntimeError, match="learner callback unavailable"):
            failing.scan_once()
        assert failing.snapshot().pending_admissions == 1
        failing.close()

        retried: list[VerifiedSelfImitationBatch] = []
        recovered = ActorSuccessAdmissionService(
            ledger,
            archive,
            replay,
            state_path=state_path,
            publish=retried.append,
        )
        result = recovered.scan_once()
        assert result.derived_shards_created == 0
        assert result.callback_publications == 1
        assert actor_success_batch_idempotency_key(retried[0]) == attempted_keys[0]
        recovered.close()
    finally:
        ledger.close()
        archive.close()


@pytest.mark.parametrize(
    ("source", "result", "flips"),
    [
        ("director_seed", "achieved", 0),
        ("eval", "achieved", 0),
        ("actor", "failed", 0),
        ("actor", "achieved", 1),
    ],
)
def test_service_ignores_every_ineligible_provenance_or_verdict(
    tmp_path: Path,
    source: str,
    result: str,
    flips: int,
) -> None:
    archive, ledger, replay, *_ = _durable_success(
        tmp_path,
        source=source,
        result=result,
        flips=flips,
    )
    published: list[VerifiedSelfImitationBatch] = []
    try:
        service = ActorSuccessAdmissionService(
            ledger,
            archive,
            replay,
            state_path=tmp_path / "actor-si.sqlite",
            publish=published.append,
        )
        result_value = service.scan_once()
        assert result_value.derived_shards_created == 0
        assert result_value.callback_publications == 0
        assert published == []
        assert len(replay.list_shards()) == 1
        service.close()
    finally:
        ledger.close()
        archive.close()


def test_service_rejects_unstable_history_and_prelabelled_source_returns(
    tmp_path: Path,
) -> None:
    unstable_root = tmp_path / "unstable"
    archive, ledger, replay, goal, source, *_ = _durable_success(unstable_root)
    ledger.append_verdict(
        _verdict(
            goal,
            source.episode_meta.episode_id,
            result="failed",
            flips=1,
        )
    )
    try:
        service = ActorSuccessAdmissionService(
            ledger,
            archive,
            replay,
            state_path=unstable_root / "actor-si.sqlite",
        )
        result = service.scan_once()
        assert result.eligible_verdicts == 0
        assert result.queue_publications == 0
        assert len(replay.list_shards()) == 1
        service.close()
    finally:
        ledger.close()
        archive.close()

    labelled_root = tmp_path / "prelabelled"
    labelled_archive, labelled_ledger, labelled_replay, *_ = _durable_success(
        labelled_root,
        fabricated_return=True,
    )
    try:
        service = ActorSuccessAdmissionService(
            labelled_ledger,
            labelled_archive,
            labelled_replay,
            state_path=labelled_root / "actor-si.sqlite",
        )
        result = service.scan_once()
        assert result.queue_publications == 0
        assert result.derived_shards_created == 0
        assert len(labelled_replay.list_shards()) == 1
        service.close()
    finally:
        labelled_ledger.close()
        labelled_archive.close()
