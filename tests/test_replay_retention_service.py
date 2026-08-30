"""Live retention service acceptance tests against the filesystem replay."""

from __future__ import annotations

from pathlib import Path
from threading import Event

import numpy as np
from pydantic import ValidationError
import pytest

import autodidact.worldmodel.replay as replay_module
from autodidact.contracts import EpisodeMeta
from autodidact.orchestrator.config import (
    ReplayRuntimeSpec,
    load_runtime_config,
)
from autodidact.orchestrator.lifecycle import CancellationToken
from autodidact.orchestrator.replay_retention import (
    ReplayRetentionService,
    ReplayRetentionState,
    ReplayRetentionTerminalError,
)
from autodidact.worldmodel.replay import (
    CorruptShardError,
    ReplayStore,
    RetentionFlags,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RUN_CONFIG = REPO_ROOT / "configs" / "runs" / "sm64_m1.yaml"
CAPACITY_128_GIB = 128 * 1024**3


def _meta(episode_id: str, *, source: str = "actor") -> EpisodeMeta:
    return EpisodeMeta.model_validate(
        {
            "episode_id": episode_id,
            "source": source,
            "config_hash": "sha256:retention-service-test",
            "adapter": "sm64",
            "speed_x": 4.0,
            "save_slot_origin": None,
        }
    )


def _payload(value: int) -> dict[str, np.ndarray]:
    return {
        "frame_u8": np.full((1, 3, 2, 3), value, dtype=np.uint8),
        "action_f32": np.full((1, 2), value, dtype=np.float32),
    }


def _service(
    store: ReplayStore,
    *,
    capacity_bytes: int,
    cadence_seconds: float = 0.05,
    failures: list[BaseException] | None = None,
    cancellation: CancellationToken | None = None,
) -> ReplayRetentionService:
    sink = failures if failures is not None else []
    return ReplayRetentionService(
        replay=store,
        capacity_bytes=capacity_bytes,
        cadence_seconds=cadence_seconds,
        on_failure=sink.append,
        cancellation=cancellation,
        thread_name="test-replay-retention",
    )


def test_checked_run_config_declares_closed_128_gib_replay_capacity() -> None:
    config = load_runtime_config(RUN_CONFIG)

    assert config.replay.capacity_bytes == CAPACITY_128_GIB
    assert config.replay.retention_interval_seconds == 60.0
    with pytest.raises(ValidationError, match="extra_forbidden"):
        ReplayRuntimeSpec.model_validate(
            {
                "capacity_bytes": CAPACITY_128_GIB,
                "retention_interval_seconds": 60.0,
                "runtime_only_capacity_override": 1,
            }
        )


def test_service_evicts_ordinary_shards_and_preserves_protected_data(
    tmp_path: Path,
) -> None:
    store = ReplayStore(tmp_path / "replay", shard_steps=1)
    store.write_shard("ordinary-old", _payload(1), _meta("ep-old"), created_ns=1)
    store.write_shard("ordinary-new", _payload(2), _meta("ep-new"), created_ns=2)
    protected = store.write_shard(
        "ledger-evidence",
        _payload(3),
        _meta("ep-evidence"),
        retention=RetentionFlags(evidence_cited=True),
        created_ns=3,
    )
    failures: list[BaseException] = []
    service = _service(store, capacity_bytes=0, failures=failures)

    service.start()
    try:
        snapshot = service.last_snapshot
        assert snapshot is not None
        assert set(snapshot.evicted_shards) == {"ordinary-old", "ordinary-new"}
        assert snapshot.catalog_bytes_before > snapshot.catalog_bytes_after
        assert snapshot.catalog_bytes_after == protected.size_bytes
        assert snapshot.protected_bytes_after == protected.size_bytes
        assert snapshot.ordinary_bytes_after == 0
        assert snapshot.capacity_excess_bytes == protected.size_bytes
        assert snapshot.ordinary_excess_bytes == 0
        assert not snapshot.within_capacity
        assert snapshot.ordinary_within_budget
        assert snapshot.cleanup_complete
        assert {shard.shard_id for shard in store.list_shards()} == {"ledger-evidence"}
        assert service.worker_alive
        assert service._thread is not None
        assert not service._thread.daemon
        assert failures == []
    finally:
        service.stop()

    assert service.state is ReplayRetentionState.STOPPED
    assert not service.worker_alive


def test_service_retries_real_tombstone_cleanup_on_the_next_cadence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = ReplayStore(tmp_path / "replay", shard_steps=1)
    written = store.write_shard(
        "mapped-ordinary", _payload(9), _meta("ep-mapped"), created_ns=1
    )
    opened = store.open_sample(written)
    original_rename = replay_module.os.rename

    def deny_live_shard_rename(source: Path, target: Path) -> None:
        if Path(source).parent == store.root / "shards":
            raise PermissionError("simulated live mmap sharing violation")
        original_rename(source, target)

    monkeypatch.setattr(replay_module.os, "rename", deny_live_shard_rename)
    service = _service(store, capacity_bytes=0)
    service.start()
    try:
        first = service.last_snapshot
        assert first is not None
        assert first.evicted_shards == ("mapped-ordinary",)
        assert first.cleanup_pending == (written.path.resolve(),)
        assert first.cleanup_pending_bytes > 0
        assert not first.cleanup_complete
        assert store.list_shards() == ()

        opened.close()
        monkeypatch.setattr(replay_module.os, "rename", original_rename)
        assert service.await_sequence(first.sequence + 1, timeout=5.0)
        second = service.last_snapshot
        assert second is not None
        assert second.cleanup_pending == ()
        assert second.cleanup_pending_bytes == 0
        assert second.cleanup_complete
        assert not written.path.exists()
    finally:
        if not opened.closed:
            opened.close()
        monkeypatch.setattr(replay_module.os, "rename", original_rename)
        service.stop()


def test_stop_wakes_a_long_cadence_non_daemon_worker(tmp_path: Path) -> None:
    store = ReplayStore(tmp_path / "replay", shard_steps=1)
    service = _service(store, capacity_bytes=1, cadence_seconds=3_600.0)

    service.start()
    assert service.worker_alive
    service.stop(timeout=2.0)

    assert service.state is ReplayRetentionState.STOPPED
    assert not service.worker_alive


def test_async_storage_failure_is_terminal_forwarded_and_cancels_runtime(
    tmp_path: Path,
) -> None:
    store = ReplayStore(tmp_path / "replay", shard_steps=1)
    written = store.write_shard(
        "will-corrupt", _payload(7), _meta("ep-corrupt"), created_ns=1
    )
    cancellation = CancellationToken()
    callback_called = Event()
    failures: list[BaseException] = []

    def record_failure(error: BaseException) -> None:
        failures.append(error)
        callback_called.set()

    service = ReplayRetentionService(
        replay=store,
        capacity_bytes=CAPACITY_128_GIB,
        cadence_seconds=0.02,
        on_failure=record_failure,
        cancellation=cancellation,
        thread_name="test-failing-replay-retention",
    )
    service.start()
    manifest = written.path / "manifest.json"
    manifest.write_bytes(manifest.read_bytes() + b" ")

    assert callback_called.wait(timeout=5.0)
    assert cancellation.cancelled
    assert service.state is ReplayRetentionState.FAILED
    assert len(failures) == 1
    assert isinstance(failures[0], CorruptShardError)
    with pytest.raises(ReplayRetentionTerminalError) as raised:
        service.raise_if_failed()
    assert raised.value.cause is failures[0]
    with pytest.raises(ReplayRetentionTerminalError):
        service.stop(timeout=2.0)
    assert not service.worker_alive
