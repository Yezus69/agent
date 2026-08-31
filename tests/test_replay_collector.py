"""End-to-end replay collector assembly, stamping, and failure tests."""

from __future__ import annotations

import hashlib
from pathlib import Path
from queue import Empty
from threading import Event, Thread
import time

import numpy as np
import pytest
import torch

from autodidact.actor.imitation import (
    SELF_IMITATION_ACTION_ARRAY,
    SELF_IMITATION_GOAL_ARRAY,
    SELF_IMITATION_GOAL_ID_ARRAY,
    SELF_IMITATION_LATENT_ARRAY,
    SELF_IMITATION_RETURN_ARRAY,
    self_imitation_goal_identity,
)
from autodidact.actor.policy import (
    GOAL_TOKEN_DIM,
    PAD_ACTION_DIM,
    contracts_to_action_vectors,
)
from autodidact.actor.service import PActTrace
from autodidact.contracts import Action, EpisodeMeta, Observation
from autodidact.orchestrator.replay_collector import (
    EpisodeEndReason,
    ReplayCollector,
    ReplayCollectorBackpressureError,
    ReplayCollectorFailedError,
)
from autodidact.substrate.stamping import (
    DINO_FEATURE_ARRAY_NAME,
    ReplayFeatureStamper,
)
from autodidact.worldmodel.config import WorldModelConfig
from autodidact.worldmodel.replay import ReplayStore
from autodidact.worldmodel.sequences import (
    GAME_TIME_MS_ARRAY,
    StampedReplayUnavailableError,
    ReplaySequenceLoader,
)


def _meta(episode_id: str, *, source: str = "actor") -> EpisodeMeta:
    return EpisodeMeta.model_validate(
        {
            "episode_id": episode_id,
            "source": source,
            "config_hash": "sha256:collector-test",
            "adapter": "sm64",
            "speed_x": 4.0,
            "save_slot_origin": None,
        }
    )


def _observation(step: int) -> Observation:
    frame = np.full((90, 160, 3), step + 10, dtype=np.uint8)
    frame[0, 0] = (step, step + 1, step + 2)
    return Observation(
        frame_u8=frame,
        frame_hi_u8=None,
        audio_i16=None,
        t_game_ms=(step + 1) * 100,
    )


def _action(step: int) -> Action:
    return Action(
        stick=(float(step) / 20.0, -float(step) / 30.0),
        buttons=1 << (step % 4),
        chunk_len=4,
    )


def _trace(
    env_id: str,
    observation: Observation,
    action: Action,
    *,
    step: int,
    previous_action: torch.Tensor,
) -> PActTrace:
    action_vector = contracts_to_action_vectors((action,))[0]
    return PActTrace(
        env_id=env_id,
        newest_frame_sha256=hashlib.sha256(
            observation.frame_u8.tobytes(order="C")
        ).hexdigest(),
        act_embedding=torch.full((512,), float(step), dtype=torch.float32),
        audio_embedding=torch.full((64,), float(step) / 10.0, dtype=torch.float32),
        latent=torch.full((8,), float(step) + 0.5, dtype=torch.float32),
        previous_action=previous_action.clone(),
        action_vector=action_vector,
        goal=torch.full((GOAL_TOKEN_DIM,), float(step) / 100.0),
        is_first=step == 0,
    )


class DeterministicSemanticEncoder:
    def encode_replay(self, frames: np.ndarray) -> np.ndarray:
        means = frames.mean(axis=(1, 2, 3), dtype=np.float32)
        return np.repeat(means[:, None], 768, axis=1).astype(np.float32)


class FailingSemanticEncoder:
    def encode_replay(self, _frames: np.ndarray) -> np.ndarray:
        raise RuntimeError("semantic encoder failed deliberately")


class GatedSemanticEncoder(DeterministicSemanticEncoder):
    def __init__(self) -> None:
        self.entered = Event()
        self.release = Event()

    def encode_replay(self, frames: np.ndarray) -> np.ndarray:
        self.entered.set()
        if not self.release.wait(timeout=10):
            raise TimeoutError("test did not release semantic encoder")
        return super().encode_replay(frames)


class SecondCallGatedSemanticEncoder(DeterministicSemanticEncoder):
    def __init__(self) -> None:
        self.calls = 0
        self.second_entered = Event()
        self.release_second = Event()

    def encode_replay(self, frames: np.ndarray) -> np.ndarray:
        self.calls += 1
        if self.calls == 2:
            self.second_entered.set()
            if not self.release_second.wait(timeout=10):
                raise TimeoutError("test did not release second semantic encoding")
        return super().encode_replay(frames)


def _record_steps(
    collector: ReplayCollector,
    env_id: str,
    count: int,
    *,
    start: int = 0,
) -> None:
    previous = torch.zeros(PAD_ACTION_DIM, dtype=torch.float32)
    if start > 0:
        previous = contracts_to_action_vectors((_action(start - 1),))[0]
    for step in range(start, start + count):
        observation = _observation(step)
        action = _action(step)
        trace = _trace(
            env_id,
            observation,
            action,
            step=step,
            previous_action=previous,
        )
        collector.record_transition(
            env_id,
            observation,
            action,
            trace,
            continue_target=True,
        )
        previous = trace.action_vector


def test_collector_writes_full_shards_and_only_honest_completed_tail(
    tmp_path: Path,
) -> None:
    store = ReplayStore(tmp_path / "replay", shard_steps=4)
    events: list[tuple[str, str]] = []
    with ReplayFeatureStamper(
        store,
        DeterministicSemanticEncoder(),
        max_batch_frames=2,
    ) as stamper:
        collector = ReplayCollector(
            store,
            stamper,
            pending_shards=2,
            on_durable=lambda info: events.append(("durable", info.shard_id)),
            on_stamped=lambda info: events.append(("stamped", info.shard_id)),
        )
        collector.begin_episode("env-0", _meta("ep-full-tail"), "goal-exact")
        _record_steps(collector, "env-0", 5)
        collector.end_episode("env-0", reason=EpisodeEndReason.COMPLETED)
        assert collector.wait(10)
        collector.stop(10)
        snapshot = collector.snapshot()

    assert snapshot.recorded_steps == 5
    assert snapshot.durable_shards == snapshot.stamped_shards == 2
    assert snapshot.durable_steps == snapshot.stamped_steps == 5
    assert snapshot.pending_shards == 0
    shards = store.list_shards()
    assert [item.step_count for item in shards] == [4, 1]
    assert all(item.goal_id == "goal-exact" for item in shards)
    assert all(item.episode_meta == _meta("ep-full-tail") for item in shards)
    for shard in shards:
        assert events.index(("durable", shard.shard_id)) < events.index(
            ("stamped", shard.shard_id)
        )
        assert "dino_features" in shard.array_names
        with store.open_sample(shard) as opened:
            arrays = opened.arrays
            assert arrays["frame_u8"].shape == (
                shard.step_count,
                90,
                160,
                3,
            )
            assert arrays["act_embedding"].shape == (shard.step_count, 512)
            assert arrays["audio_embedding"].shape == (shard.step_count, 64)
            assert arrays["previous_action"].shape == (
                shard.step_count,
                PAD_ACTION_DIM,
            )
            assert arrays[GAME_TIME_MS_ARRAY].shape == (shard.step_count,)
            assert arrays[GAME_TIME_MS_ARRAY].dtype == np.dtype(np.int64)
            assert arrays[SELF_IMITATION_LATENT_ARRAY].shape == (
                shard.step_count,
                8,
            )
            assert arrays[SELF_IMITATION_GOAL_ARRAY].shape == (
                shard.step_count,
                GOAL_TOKEN_DIM,
            )
            assert arrays[SELF_IMITATION_ACTION_ARRAY].shape == (
                shard.step_count,
                PAD_ACTION_DIM,
            )
            assert np.array_equal(
                arrays[SELF_IMITATION_GOAL_ID_ARRAY],
                self_imitation_goal_identity("goal-exact", shard.step_count),
            )
            assert SELF_IMITATION_RETURN_ARRAY not in arrays
    with store.open_sample(shards[0]) as first:
        assert first["continue"].tolist() == [1.0, 1.0, 1.0, 1.0]
        assert first["is_first"].tolist() == [True, False, False, False]
        assert first[GAME_TIME_MS_ARRAY].tolist() == [100, 200, 300, 400]
    with store.open_sample(shards[1]) as tail:
        assert tail["continue"].tolist() == [0.0]
        assert tail["is_first"].tolist() == [False]
        assert tail[GAME_TIME_MS_ARRAY].tolist() == [500]


def test_episode_receipt_ignores_unrelated_blocked_stamp(tmp_path: Path) -> None:
    store = ReplayStore(tmp_path / "replay", shard_steps=4)
    encoder = SecondCallGatedSemanticEncoder()
    stamper = ReplayFeatureStamper(store, encoder)
    collector = ReplayCollector(store, stamper)
    collector.begin_episode("env-target", _meta("ep-target"), "goal-target")
    collector.begin_episode("env-other", _meta("ep-other"), "goal-other")
    _record_steps(collector, "env-target", 1)
    target = collector.end_episode(
        "env-target",
        reason=EpisodeEndReason.COMPLETED,
    )
    _record_steps(collector, "env-other", 1)
    other = collector.end_episode(
        "env-other",
        reason=EpisodeEndReason.STOPPED,
    )

    try:
        assert encoder.second_entered.wait(timeout=5.0)
        assert collector.wait_episode(target, timeout_seconds=0.05)
        assert not collector.wait_episode(other, timeout_seconds=0.05)
        assert not collector.wait(timeout_seconds=0.05)
        assert target.episode_id == "ep-target"
        assert target.goal_id == "goal-target"

        encoder.release_second.set()
        assert collector.wait_episode(other, timeout_seconds=10.0)
        assert collector.wait(timeout_seconds=10.0)
        collector.stop(timeout_seconds=10.0)
    finally:
        encoder.release_second.set()
        if collector._writer.is_alive() or not collector.stopped:
            try:
                collector.stop(timeout_seconds=10.0)
            except ReplayCollectorFailedError:
                pass
        stamper.close()


def test_zero_step_receipt_is_immediate_and_rejects_foreign_collector(
    tmp_path: Path,
) -> None:
    first_store = ReplayStore(tmp_path / "first", shard_steps=4)
    second_store = ReplayStore(tmp_path / "second", shard_steps=4)
    first_stamper = ReplayFeatureStamper(first_store, DeterministicSemanticEncoder())
    second_stamper = ReplayFeatureStamper(second_store, DeterministicSemanticEncoder())
    first = ReplayCollector(first_store, first_stamper)
    second = ReplayCollector(second_store, second_stamper)
    first.begin_episode("env-zero", _meta("ep-zero"), "goal-zero")
    receipt = first.end_episode("env-zero", reason=EpisodeEndReason.STOPPED)
    try:
        assert first.wait_episode(receipt, timeout_seconds=0.0)
        with pytest.raises(ValueError, match="different replay collector"):
            second.wait_episode(receipt, timeout_seconds=0.0)
        with pytest.raises(TypeError, match="ReplayEpisodeReceipt"):
            first.wait_episode(object(), timeout_seconds=0.0)  # type: ignore[arg-type]
        first.stop(timeout_seconds=10.0)
        second.stop(timeout_seconds=10.0)
    finally:
        for collector in (first, second):
            if collector._writer.is_alive() or not collector.stopped:
                try:
                    collector.stop(timeout_seconds=10.0)
                except ReplayCollectorFailedError:
                    pass
        first_stamper.close()
        second_stamper.close()


def test_seed_episode_short_tail_is_not_flushed_until_stop(tmp_path: Path) -> None:
    store = ReplayStore(tmp_path / "replay", shard_steps=4)
    stamper = ReplayFeatureStamper(store, DeterministicSemanticEncoder())
    collector = ReplayCollector(store, stamper)
    collector.begin_episode(
        "seed-0",
        _meta("ep-seed", source="director_seed"),
        "seed-goal",
    )
    _record_steps(collector, "seed-0", 3)

    assert store.list_shards() == ()
    assert collector.pending_shard_count == 0
    collector.stop(10)
    stamper.close()

    (shard,) = store.list_shards()
    assert shard.step_count == 3
    assert shard.episode_meta.source == "director_seed"
    with store.open_sample(shard) as opened:
        # Process stop is not a false gameplay terminal.
        assert opened["continue"].tolist() == [1.0, 1.0, 1.0]
        assert opened[GAME_TIME_MS_ARRAY].tolist() == [100, 200, 300]


def test_stop_drains_tail_when_writer_empty_poll_overlaps_stop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = ReplayStore(tmp_path / "replay", shard_steps=4)
    stamper = ReplayFeatureStamper(store, DeterministicSemanticEncoder())
    collector = ReplayCollector(store, stamper)
    collector.begin_episode("env-race", _meta("ep-stop-race"), "goal-race")
    _record_steps(collector, "env-race", 1)

    empty_poll_entered = Event()
    release_empty_poll = Event()
    original_get = collector._queue.get

    def controlled_get(
        block: bool = True,
        timeout: float | None = None,
    ) -> object:
        if not empty_poll_entered.is_set():
            empty_poll_entered.set()
            if not release_empty_poll.wait(timeout=5.0):
                raise TimeoutError("test did not release the writer empty poll")
            raise Empty
        return original_get(block=block, timeout=timeout)

    monkeypatch.setattr(collector._queue, "get", controlled_get)
    assert empty_poll_entered.wait(timeout=5.0)

    failures: list[BaseException] = []

    def stop_collector() -> None:
        try:
            collector.stop(timeout_seconds=5.0)
        except BaseException as error:
            failures.append(error)

    stopper = Thread(target=stop_collector, name="test-replay-stop-race")
    stopper.start()
    deadline = time.monotonic() + 5.0
    while collector.snapshot().accepting and time.monotonic() < deadline:
        Event().wait(0.01)
    assert not collector.snapshot().accepting
    release_empty_poll.set()
    stopper.join(timeout=10.0)

    assert not stopper.is_alive()
    assert failures == []
    assert collector.snapshot().stopped
    stamper.close()

    (shard,) = store.list_shards()
    assert shard.step_count == 1
    assert DINO_FEATURE_ARRAY_NAME in shard.array_names


def test_stop_drains_more_tails_than_queue_capacity_without_lock_inversion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = ReplayStore(tmp_path / "replay", shard_steps=4)
    stamper = ReplayFeatureStamper(store, DeterministicSemanticEncoder())
    collector = ReplayCollector(
        store,
        stamper,
        pending_shards=1,
        admission_timeout_seconds=0.5,
    )
    for index in range(3):
        env_id = f"env-tail-{index}"
        collector.begin_episode(env_id, _meta(f"ep-tail-{index}"), "goal-tail")
        _record_steps(collector, env_id, 1)

    writer_polling = Event()
    first_job_dequeued = Event()
    release_first_job = Event()
    original_get = collector._queue.get

    def controlled_get(
        block: bool = True,
        timeout: float | None = None,
    ) -> object:
        writer_polling.set()
        item = original_get(block=block, timeout=timeout)
        if not first_job_dequeued.is_set():
            first_job_dequeued.set()
            if not release_first_job.wait(timeout=5.0):
                raise TimeoutError("test did not release the dequeued replay job")
        return item

    monkeypatch.setattr(collector._queue, "get", controlled_get)
    assert writer_polling.wait(timeout=5.0)

    failures: list[BaseException] = []

    def stop_collector() -> None:
        try:
            collector.stop(timeout_seconds=10.0)
        except BaseException as error:
            failures.append(error)

    stopper = Thread(target=stop_collector, name="test-replay-tail-admission")
    stopper.start()
    try:
        assert first_job_dequeued.wait(timeout=5.0)
        deadline = time.monotonic() + 5.0
        while not collector._queue.full() and time.monotonic() < deadline:
            Event().wait(0.01)
        assert collector._queue.full()
        release_first_job.set()
        stopper.join(timeout=15.0)

        assert not stopper.is_alive()
        assert failures == []
        snapshot = collector.snapshot()
        assert snapshot.stopped
        assert snapshot.pending_shards == 0
    finally:
        release_first_job.set()
        stopper.join(timeout=15.0)
        if collector._writer.is_alive() or not collector.stopped:
            try:
                collector.stop(timeout_seconds=10.0)
            except ReplayCollectorFailedError:
                pass
        stamper.close()

    shards = store.list_shards()
    assert len(shards) == 3
    assert sum(shard.step_count for shard in shards) == 3
    assert all(DINO_FEATURE_ARRAY_NAME in shard.array_names for shard in shards)


def test_stop_tail_admission_deadline_is_bounded_and_retryable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = ReplayStore(tmp_path / "replay", shard_steps=4)
    stamper = ReplayFeatureStamper(store, DeterministicSemanticEncoder())
    collector = ReplayCollector(
        store,
        stamper,
        pending_shards=1,
        admission_timeout_seconds=5.0,
    )
    for index in range(3):
        env_id = f"env-deadline-{index}"
        collector.begin_episode(env_id, _meta(f"ep-deadline-{index}"), "goal-tail")
        _record_steps(collector, env_id, 1)

    writer_polling = Event()
    release_writer = Event()
    original_get = collector._queue.get

    def controlled_get(
        block: bool = True,
        timeout: float | None = None,
    ) -> object:
        writer_polling.set()
        if not release_writer.wait(timeout=5.0):
            raise TimeoutError("test did not release the replay writer")
        return original_get(block=block, timeout=timeout)

    monkeypatch.setattr(collector._queue, "get", controlled_get)
    assert writer_polling.wait(timeout=5.0)

    try:
        started = time.monotonic()
        with pytest.raises(
            ReplayCollectorFailedError,
            match="shutdown tail admission did not drain",
        ):
            collector.stop(timeout_seconds=0.05)
        elapsed = time.monotonic() - started

        timed_out = collector.snapshot()
        assert elapsed < 0.5
        assert not timed_out.accepting
        assert not timed_out.stopped
        assert timed_out.pending_shards == 3
        assert len(collector._shutdown_tails) == 2
        first_failure = collector.last_fatal_error
        assert isinstance(first_failure, TimeoutError)

        release_writer.set()
        with pytest.raises(
            ReplayCollectorFailedError,
            match="shutdown tail admission did not drain",
        ):
            collector.stop(timeout_seconds=10.0)
        assert collector.stopped
        assert collector.last_fatal_error is first_failure
    finally:
        release_writer.set()
        if collector._writer.is_alive() or not collector.stopped:
            try:
                collector.stop(timeout_seconds=10.0)
            except ReplayCollectorFailedError:
                pass
        stamper.close()

    shards = store.list_shards()
    assert len(shards) == 3
    assert sum(shard.step_count for shard in shards) == 3
    assert all(DINO_FEATURE_ARRAY_NAME in shard.array_names for shard in shards)


def test_live_full_shard_admission_does_not_block_writer_collector_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = ReplayStore(tmp_path / "replay", shard_steps=1)
    stamper = ReplayFeatureStamper(store, DeterministicSemanticEncoder())
    collector = ReplayCollector(
        store,
        stamper,
        pending_shards=1,
        admission_timeout_seconds=0.5,
    )
    collector.begin_episode("env-live", _meta("ep-live-pressure"), "goal-live")

    writer_polling = Event()
    first_job_dequeued = Event()
    release_first_job = Event()
    third_put_entered = Event()
    original_get = collector._queue.get
    original_put = collector._queue.put
    put_count = 0

    def controlled_get(
        block: bool = True,
        timeout: float | None = None,
    ) -> object:
        writer_polling.set()
        item = original_get(block=block, timeout=timeout)
        if not first_job_dequeued.is_set():
            first_job_dequeued.set()
            if not release_first_job.wait(timeout=5.0):
                raise TimeoutError("test did not release the dequeued replay job")
        return item

    def controlled_put(
        item: object,
        block: bool = True,
        timeout: float | None = None,
    ) -> None:
        nonlocal put_count
        put_count += 1
        if put_count == 3:
            third_put_entered.set()
        original_put(item, block=block, timeout=timeout)

    monkeypatch.setattr(collector._queue, "get", controlled_get)
    monkeypatch.setattr(collector._queue, "put", controlled_put)
    assert writer_polling.wait(timeout=5.0)

    failures: list[BaseException] = []
    producer: Thread | None = None
    try:
        _record_steps(collector, "env-live", 1)
        assert first_job_dequeued.wait(timeout=5.0)
        _record_steps(collector, "env-live", 1, start=1)

        def record_third_shard() -> None:
            try:
                _record_steps(collector, "env-live", 1, start=2)
            except BaseException as error:
                failures.append(error)

        producer = Thread(target=record_third_shard, name="test-live-replay-producer")
        producer.start()
        assert third_put_entered.wait(timeout=5.0)
        assert producer.is_alive()
        release_first_job.set()
        producer.join(timeout=10.0)

        assert not producer.is_alive()
        assert failures == []
        collector.end_episode("env-live", reason=EpisodeEndReason.STOPPED)
        collector.stop(timeout_seconds=10.0)
    finally:
        release_first_job.set()
        if producer is not None:
            producer.join(timeout=10.0)
        if collector._writer.is_alive() or not collector.stopped:
            try:
                collector.stop(timeout_seconds=10.0)
            except ReplayCollectorFailedError:
                pass
        stamper.close()

    shards = store.list_shards()
    assert len(shards) == 3
    assert all(DINO_FEATURE_ARRAY_NAME in shard.array_names for shard in shards)


def test_fatal_writer_waits_for_registered_producer_before_empty_exit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = ReplayStore(tmp_path / "replay", shard_steps=1)
    stamper = ReplayFeatureStamper(store, DeterministicSemanticEncoder())
    collector = ReplayCollector(store, stamper, pending_shards=1)
    collector.begin_episode("env-fatal-race", _meta("ep-fatal-race"), "goal-race")

    writer_polling = Event()
    fatal_empty_polled = Event()
    producer_entered_admit = Event()
    release_producer = Event()
    original_get = collector._queue.get
    original_admit = collector._admit_job

    def controlled_get(
        block: bool = True,
        timeout: float | None = None,
    ) -> object:
        writer_polling.set()
        try:
            return original_get(block=block, timeout=timeout)
        except Empty:
            if collector.last_fatal_error is not None:
                fatal_empty_polled.set()
            raise

    def controlled_admit(job: object) -> None:
        producer_entered_admit.set()
        if not release_producer.wait(timeout=5.0):
            raise TimeoutError("test did not release the replay producer")
        original_admit(job)

    monkeypatch.setattr(collector._queue, "get", controlled_get)
    monkeypatch.setattr(collector, "_admit_job", controlled_admit)
    assert writer_polling.wait(timeout=5.0)

    failures: list[BaseException] = []

    def record_registered_shard() -> None:
        try:
            _record_steps(collector, "env-fatal-race", 1)
        except BaseException as error:
            failures.append(error)

    producer = Thread(target=record_registered_shard, name="test-fatal-race-producer")
    producer.start()
    try:
        assert producer_entered_admit.wait(timeout=5.0)
        failure = RuntimeError("deliberate fatal writer race")
        collector._set_fatal(failure)
        assert fatal_empty_polled.wait(timeout=5.0)
        assert collector._writer.is_alive()

        release_producer.set()
        producer.join(timeout=10.0)
        assert not producer.is_alive()
        assert failures == []

        deadline = time.monotonic() + 5.0
        while collector.pending_shard_count > 0 and time.monotonic() < deadline:
            Event().wait(0.01)
        assert collector.pending_shard_count == 0
        with pytest.raises(
            ReplayCollectorFailedError,
            match="deliberate fatal writer race",
        ):
            collector.stop(timeout_seconds=10.0)
        assert collector.stopped
        assert collector.last_fatal_error is failure
    finally:
        release_producer.set()
        producer.join(timeout=10.0)
        if collector._writer.is_alive() or not collector.stopped:
            try:
                collector.stop(timeout_seconds=10.0)
            except ReplayCollectorFailedError:
                pass
        stamper.close()

    assert store.list_shards() == ()


def test_fatal_writer_waits_for_shutdown_tail_publication_before_empty_exit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = ReplayStore(tmp_path / "replay", shard_steps=4)
    stamper = ReplayFeatureStamper(store, DeterministicSemanticEncoder())
    collector = ReplayCollector(store, stamper, pending_shards=1)
    collector.begin_episode(
        "env-shutdown-fatal",
        _meta("ep-shutdown-fatal"),
        "goal-race",
    )
    _record_steps(collector, "env-shutdown-fatal", 1)

    writer_polling = Event()
    fatal_empty_polled = Event()
    tail_put_entered = Event()
    release_tail_put = Event()
    original_get = collector._queue.get
    original_put = collector._queue.put

    def controlled_get(
        block: bool = True,
        timeout: float | None = None,
    ) -> object:
        writer_polling.set()
        try:
            return original_get(block=block, timeout=timeout)
        except Empty:
            if collector.last_fatal_error is not None:
                fatal_empty_polled.set()
            raise

    def controlled_put(
        item: object,
        block: bool = True,
        timeout: float | None = None,
    ) -> None:
        if not tail_put_entered.is_set():
            tail_put_entered.set()
            if not release_tail_put.wait(timeout=5.0):
                raise TimeoutError("test did not release the shutdown tail put")
        original_put(item, block=block, timeout=timeout)

    monkeypatch.setattr(collector._queue, "get", controlled_get)
    monkeypatch.setattr(collector._queue, "put", controlled_put)
    assert writer_polling.wait(timeout=5.0)

    stop_failures: list[BaseException] = []

    def stop_collector() -> None:
        try:
            collector.stop(timeout_seconds=10.0)
        except BaseException as error:
            stop_failures.append(error)

    stopper = Thread(target=stop_collector, name="test-shutdown-tail-fatal-race")
    stopper.start()
    try:
        assert tail_put_entered.wait(timeout=5.0)
        failure = RuntimeError("deliberate shutdown tail fatal race")
        collector._set_fatal(failure)
        assert fatal_empty_polled.wait(timeout=5.0)
        assert collector._writer.is_alive()

        release_tail_put.set()
        stopper.join(timeout=10.0)
        assert not stopper.is_alive()
        assert len(stop_failures) == 1
        assert isinstance(stop_failures[0], ReplayCollectorFailedError)
        assert collector.stopped
        assert collector.pending_shard_count == 0
        assert collector.last_fatal_error is failure
    finally:
        release_tail_put.set()
        stopper.join(timeout=10.0)
        if collector._writer.is_alive() or not collector.stopped:
            try:
                collector.stop(timeout_seconds=10.0)
            except ReplayCollectorFailedError:
                pass
        stamper.close()

    assert store.list_shards() == ()


def test_stop_deadline_closes_admission_before_waiting_for_live_producer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = ReplayStore(tmp_path / "replay", shard_steps=1)
    stamper = ReplayFeatureStamper(store, DeterministicSemanticEncoder())
    collector = ReplayCollector(
        store,
        stamper,
        pending_shards=1,
        admission_timeout_seconds=5.0,
    )
    collector.begin_episode(
        "env-contention",
        _meta("ep-stop-contention"),
        "goal-contention",
    )

    writer_polling = Event()
    release_writer = Event()
    second_put_entered = Event()
    original_get = collector._queue.get
    original_put = collector._queue.put
    put_count = 0

    def controlled_get(
        block: bool = True,
        timeout: float | None = None,
    ) -> object:
        writer_polling.set()
        if not release_writer.wait(timeout=5.0):
            raise TimeoutError("test did not release the replay writer")
        return original_get(block=block, timeout=timeout)

    def controlled_put(
        item: object,
        block: bool = True,
        timeout: float | None = None,
    ) -> None:
        nonlocal put_count
        put_count += 1
        if put_count == 2:
            second_put_entered.set()
        original_put(item, block=block, timeout=timeout)

    monkeypatch.setattr(collector._queue, "get", controlled_get)
    monkeypatch.setattr(collector._queue, "put", controlled_put)
    assert writer_polling.wait(timeout=5.0)
    _record_steps(collector, "env-contention", 1)

    failures: list[BaseException] = []

    def record_second_shard() -> None:
        try:
            _record_steps(collector, "env-contention", 1, start=1)
        except BaseException as error:
            failures.append(error)

    producer = Thread(target=record_second_shard, name="test-blocked-replay-producer")
    producer.start()
    try:
        assert second_put_entered.wait(timeout=5.0)
        assert producer.is_alive()
        started = time.monotonic()
        with pytest.raises(
            ReplayCollectorFailedError,
            match="admissions did not quiesce",
        ):
            collector.stop(timeout_seconds=0.05)
        elapsed = time.monotonic() - started

        timed_out = collector.snapshot()
        assert elapsed < 0.5
        assert not timed_out.accepting
        assert not timed_out.stopped
        assert producer.is_alive()

        release_writer.set()
        producer.join(timeout=10.0)
        assert not producer.is_alive()
        assert failures == []
        first_failure = collector.last_fatal_error
        assert isinstance(first_failure, TimeoutError)

        with pytest.raises(
            ReplayCollectorFailedError,
            match="admissions did not quiesce",
        ):
            collector.stop(timeout_seconds=10.0)
        assert collector.stopped
        assert collector.last_fatal_error is first_failure
    finally:
        release_writer.set()
        producer.join(timeout=10.0)
        if collector._writer.is_alive() or not collector.stopped:
            try:
                collector.stop(timeout_seconds=10.0)
            except ReplayCollectorFailedError:
                pass
        stamper.close()

    shards = store.list_shards()
    assert len(shards) == 2
    assert all(DINO_FEATURE_ARRAY_NAME in shard.array_names for shard in shards)


def test_stop_timeout_remains_retryable_until_writer_and_tail_are_reaped(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = ReplayStore(tmp_path / "replay", shard_steps=4)
    stamper = ReplayFeatureStamper(store, DeterministicSemanticEncoder())
    collector = ReplayCollector(store, stamper)
    collector.begin_episode("env-timeout", _meta("ep-stop-timeout"), "goal-timeout")
    _record_steps(collector, "env-timeout", 1)

    empty_poll_entered = Event()
    release_empty_poll = Event()
    original_get = collector._queue.get

    def controlled_get(
        block: bool = True,
        timeout: float | None = None,
    ) -> object:
        if not empty_poll_entered.is_set():
            empty_poll_entered.set()
            if not release_empty_poll.wait(timeout=5.0):
                raise TimeoutError("test did not release the writer empty poll")
            raise Empty
        return original_get(block=block, timeout=timeout)

    monkeypatch.setattr(collector._queue, "get", controlled_get)
    assert empty_poll_entered.wait(timeout=5.0)

    try:
        with pytest.raises(
            ReplayCollectorFailedError,
            match="writer did not stop",
        ):
            collector.stop(timeout_seconds=0.01)

        timed_out = collector.snapshot()
        assert not timed_out.accepting
        assert not timed_out.stopped
        assert timed_out.pending_shards == 1
        assert collector._writer.is_alive()
        first_failure = collector.last_fatal_error
        assert isinstance(first_failure, TimeoutError)

        release_empty_poll.set()
        with pytest.raises(
            ReplayCollectorFailedError,
            match="writer did not stop",
        ):
            collector.stop(timeout_seconds=10.0)

        reaped = collector.snapshot()
        assert reaped.stopped
        assert reaped.pending_shards == 0
        assert not collector._writer.is_alive()
        assert collector.last_fatal_error is first_failure
    finally:
        release_empty_poll.set()
        if collector._writer.is_alive() or not collector.stopped:
            try:
                collector.stop(timeout_seconds=10.0)
            except ReplayCollectorFailedError:
                pass
        stamper.close()

    (shard,) = store.list_shards()
    assert shard.step_count == 1
    assert DINO_FEATURE_ARRAY_NAME in shard.array_names


def test_aborted_episode_tail_marks_real_discontinuity(tmp_path: Path) -> None:
    store = ReplayStore(tmp_path / "replay", shard_steps=4)
    with ReplayFeatureStamper(store, DeterministicSemanticEncoder()) as stamper:
        collector = ReplayCollector(store, stamper)
        collector.begin_episode("env-abort", _meta("ep-abort"), "goal-abort")
        _record_steps(collector, "env-abort", 2)
        collector.end_episode("env-abort", reason=EpisodeEndReason.ABORTED)
        collector.stop(10)

    (shard,) = store.list_shards()
    with store.open_sample(shard) as opened:
        assert opened["continue"].tolist() == [1.0, 0.0]


def test_collector_rejects_frame_or_written_action_mismatch_before_buffering(
    tmp_path: Path,
) -> None:
    store = ReplayStore(tmp_path / "replay", shard_steps=4)
    with ReplayFeatureStamper(store, DeterministicSemanticEncoder()) as stamper:
        collector = ReplayCollector(store, stamper)
        collector.begin_episode("env-bind", _meta("ep-bind"), "goal-bind")
        observation = _observation(0)
        action = _action(0)
        trace = _trace(
            "env-bind",
            observation,
            action,
            step=0,
            previous_action=torch.zeros(PAD_ACTION_DIM),
        )
        wrong_pixels = _observation(1)
        with pytest.raises(ValueError, match="exact P-ACT trace"):
            collector.record_transition(
                "env-bind",
                wrong_pixels,
                action,
                trace,
                continue_target=True,
            )
        with pytest.raises(ValueError, match="written Action"):
            collector.record_transition(
                "env-bind",
                observation,
                _action(1),
                trace,
                continue_target=True,
            )
        assert collector.snapshot().recorded_steps == 0
        collector.stop(10)
    assert store.list_shards() == ()


def test_async_stamp_failure_fails_service_and_never_becomes_learner_ready(
    tmp_path: Path,
) -> None:
    store = ReplayStore(tmp_path / "replay", shard_steps=2)
    stamper = ReplayFeatureStamper(store, FailingSemanticEncoder())
    collector = ReplayCollector(store, stamper)
    collector.begin_episode("env-fail", _meta("ep-fail"), "goal-fail")
    _record_steps(collector, "env-fail", 2)

    with pytest.raises(ReplayCollectorFailedError, match="semantic encoder"):
        collector.wait(10)
    assert isinstance(collector.last_fatal_error, RuntimeError)
    assert len(store.list_shards()) == 1
    loader = ReplaySequenceLoader(store, WorldModelConfig())
    with pytest.raises(StampedReplayUnavailableError):
        loader.sample_stamped(batch_size=1, sequence_length=1)
    with pytest.raises(ReplayCollectorFailedError):
        collector.stop(10)
    stamper.close()


def test_stamper_backpressure_is_bounded_and_fails_collector(tmp_path: Path) -> None:
    store = ReplayStore(tmp_path / "replay", shard_steps=1)
    encoder = GatedSemanticEncoder()
    stamper = ReplayFeatureStamper(store, encoder, queue_capacity=1)
    collector = ReplayCollector(
        store,
        stamper,
        pending_shards=1,
        admission_timeout_seconds=0.05,
    )
    collector.begin_episode("env-pressure", _meta("ep-pressure"), "goal-pressure")
    _record_steps(collector, "env-pressure", 1)
    assert encoder.entered.wait(timeout=5)
    _record_steps(collector, "env-pressure", 1, start=1)

    deadline = time.monotonic() + 5.0
    while collector.last_fatal_error is None and time.monotonic() < deadline:
        Event().wait(0.01)
    assert isinstance(
        collector.last_fatal_error,
        ReplayCollectorBackpressureError,
    )
    assert collector.pending_shard_count <= 2
    encoder.release.set()
    with pytest.raises(ReplayCollectorFailedError):
        collector.stop(10)
    stamper.close()
