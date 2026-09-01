"""Acceptance tests for WP-03 replay storage, retention, and sampling."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil

import numpy as np
import pytest

from autodidact.contracts import EpisodeMeta
from autodidact.worldmodel.replay import (
    CorruptShardError,
    InvalidShardError,
    ProtectionReason,
    ProvenanceError,
    ReplayStore,
    ReplayError,
    RetentionFlags,
    RetentionPolicy,
    SamplingWeights,
    ShardInfo,
    ShardNotFoundError,
    StaleShardError,
    TrainingSignals,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def episode_meta(episode_id: str = "ep_1", source: str = "actor") -> EpisodeMeta:
    return EpisodeMeta.model_validate(
        {
            "episode_id": episode_id,
            "source": source,
            "config_hash": "sha256:test-config",
            "adapter": "sm64",
            "speed_x": 4.0,
            "save_slot_origin": None,
        }
    )


def payload(steps: int = 4, value: int = 0) -> dict[str, np.ndarray]:
    return {
        "frame_u8": np.full((steps, 3, 2, 3), value, dtype=np.uint8),
        "action_f32": np.full((steps, 2), value, dtype=np.float32),
    }


def test_shards_round_trip_as_read_only_mmaps_and_stamps_publish_atomically(
    tmp_path: Path,
) -> None:
    store = ReplayStore(tmp_path / "replay")
    written = store.write_shard(
        "shard/episode-one:0",
        payload(value=7),
        episode_meta(),
        retention=RetentionFlags(has_verdict=True),
        training=TrainingSignals(verified=True, td_error=2.5),
        created_ns=123,
    )

    assert written.step_count == 4
    assert len(written.generation_id) == 32
    assert written.episode_meta.episode_id == "ep_1"
    assert written.protection_reasons == {ProtectionReason.VERDICT}
    assert written.path.is_dir()
    assert (written.path / "COMMITTED").is_file()
    assert not any((store.root / ".staging").iterdir())

    opened = store.open_shard(written.shard_id)
    assert opened.info == written
    assert set(opened.arrays) == {"frame_u8", "action_f32"}
    assert all(isinstance(array, np.memmap) for array in opened.arrays.values())
    assert all(not array.flags.writeable for array in opened.arrays.values())
    assert np.array_equal(opened["frame_u8"], payload(value=7)["frame_u8"])
    with pytest.raises(ValueError, match="read-only"):
        opened["frame_u8"][0, 0, 0, 0] = 1
    opened.close()

    features = np.arange(12, dtype=np.float32).reshape(4, 3)
    stamped = store.stamp_array(written, "dino_features", features)
    assert stamped.state_revision == written.state_revision + 1
    stamped_open = store.open_shard(written.shard_id)
    assert isinstance(stamped_open["dino_features"], np.memmap)
    assert np.array_equal(stamped_open["dino_features"], features)
    stamped_open.close()
    with pytest.raises(InvalidShardError, match="already exists"):
        store.stamp_array(written, "dino_features", features)


def _kill_interrupted_writer(root: Path, phase: str) -> None:
    ready = root.parent / f"ready-{phase}"
    script = textwrap.dedent(
        f"""
        import time
        from pathlib import Path
        import numpy as np
        import autodidact.worldmodel.replay as replay
        from autodidact.contracts import EpisodeMeta

        root = Path({str(root)!r})
        ready = Path({str(ready)!r})
        phase = {phase!r}

        if phase == "array":
            original = replay._write_array
            def stop_after_array(path, final_name, array):
                result = original(path, final_name, array)
                ready.write_text("array durable", encoding="utf-8")
                while True:
                    time.sleep(1)
            replay._write_array = stop_after_array
        else:
            original = replay._fsync_directory
            def stop_before_publish(path):
                original(path)
                if str(path).endswith(".partial"):
                    ready.write_text("staging durable", encoding="utf-8")
                    while True:
                        time.sleep(1)
            replay._fsync_directory = stop_before_publish

        meta = EpisodeMeta.model_validate({{
            "episode_id": "ep_crash",
            "source": "actor",
            "config_hash": "sha256:test",
            "adapter": "sm64",
            "speed_x": 1.0,
            "save_slot_origin": None,
        }})
        store = replay.ReplayStore(root)
        store.write_shard(
            "interrupted",
            {{"frames": np.zeros((8, 64), dtype=np.uint8)}},
            meta,
        )
        """
    )
    environment = os.environ.copy()
    source_path = str(REPO_ROOT / "src")
    environment["PYTHONPATH"] = os.pathsep.join(
        [source_path, environment.get("PYTHONPATH", "")]
    ).rstrip(os.pathsep)
    process = subprocess.Popen(
        [sys.executable, "-c", script],
        cwd=REPO_ROOT,
        env=environment,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    deadline = time.monotonic() + 15
    try:
        while time.monotonic() < deadline and not ready.exists():
            if process.poll() is not None:
                stderr = process.stderr.read() if process.stderr is not None else ""
                pytest.fail(f"writer exited before failure injection: {stderr}")
            time.sleep(0.01)
        assert ready.exists(), "writer did not reach the requested crash boundary"
        process.kill()  # SIGKILL on POSIX; TerminateProcess on Windows.
        process.wait(timeout=10)
        assert process.returncode != 0
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=10)


@pytest.mark.parametrize("phase", ["array", "publish"])
def test_killed_writers_never_publish_incomplete_shards(
    tmp_path: Path, phase: str
) -> None:
    root = tmp_path / f"replay-{phase}"
    _kill_interrupted_writer(root, phase)

    store = ReplayStore(root)
    assert store.list_shards() == ()
    assert not any((root / "shards").iterdir())
    assert any((root / ".staging").iterdir())

    # Stale staging does not poison recovery or a later publication.
    recovered = store.write_shard("healthy", payload(2), episode_meta("ep_healthy"))
    assert [shard.shard_id for shard in store.list_shards()] == [recovered.shard_id]
    assert np.array_equal(
        store.open_shard("healthy")["frame_u8"], payload(2)["frame_u8"]
    )


@pytest.mark.parametrize(
    "bad_meta",
    [
        None,
        {
            "episode_id": "ep_bad",
            "config_hash": "sha256:test",
            "adapter": "sm64",
            "speed_x": 1.0,
            "save_slot_origin": None,
        },
        {
            "episode_id": "ep_bad",
            "source": "youtube",
            "config_hash": "sha256:test",
            "adapter": "sm64",
            "speed_x": 1.0,
            "save_slot_origin": None,
        },
    ],
)
def test_ingest_rejects_missing_or_external_provenance_before_writing(
    tmp_path: Path, bad_meta: object
) -> None:
    store = ReplayStore(tmp_path / "replay")
    with pytest.raises(ProvenanceError, match="requires valid EpisodeMeta"):
        store.write_shard("bad", payload(), bad_meta)  # type: ignore[arg-type]

    assert store.list_shards() == ()
    assert not any((store.root / ".staging").iterdir())
    assert not any((store.root / "shards").iterdir())


def test_invalid_arrays_are_rejected_before_a_shard_can_become_visible(
    tmp_path: Path,
) -> None:
    store = ReplayStore(tmp_path / "replay", shard_steps=4)
    invalid_payloads = [
        {},
        {"frame": np.zeros((0, 2), dtype=np.uint8)},
        {"frame": np.zeros((5, 2), dtype=np.uint8)},
        {
            "frame": np.zeros((3, 2), dtype=np.uint8),
            "action": np.zeros((2, 2), dtype=np.float32),
        },
        {"objects": np.asarray([[object()]], dtype=object)},
    ]
    for index, arrays in enumerate(invalid_payloads):
        with pytest.raises(InvalidShardError):
            store.write_shard(f"bad-{index}", arrays, episode_meta())
    assert store.list_shards() == ()


def test_committed_corruption_is_detected_instead_of_sampled(
    tmp_path: Path,
) -> None:
    store = ReplayStore(tmp_path / "replay")
    written = store.write_shard("will-corrupt", payload(), episode_meta())
    array_path = next(written.path.glob("array-*.npy"))
    with array_path.open("r+b") as file:
        file.truncate(16)

    with pytest.raises(CorruptShardError, match="size mismatch"):
        store.list_shards()
    with pytest.raises(CorruptShardError, match="size mismatch"):
        store.open_shard(written.shard_id)


def test_same_size_array_mutation_fails_content_verification(tmp_path: Path) -> None:
    store = ReplayStore(tmp_path / "replay")
    written = store.write_shard("same-size-corruption", payload(), episode_meta())
    array_path = next(written.path.glob("array-*.npy"))
    original_size = array_path.stat().st_size
    with array_path.open("r+b") as file:
        file.seek(-1, 2)
        original = file.read(1)
        file.seek(-1, 2)
        file.write(bytes((original[0] ^ 1,)))
    assert array_path.stat().st_size == original_size

    with pytest.raises(CorruptShardError, match="digest mismatch"):
        store.open_sample(written)


@pytest.mark.parametrize("operation", ["list", "get", "open"])
def test_public_reads_are_coherent_with_concurrent_retention(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operation: str
) -> None:
    store = ReplayStore(tmp_path / "replay")
    store.write_shard("racing", payload(1), episode_meta(), created_ns=1)
    retention_store = ReplayStore(store.root)
    read_paused = threading.Event()
    release_read = threading.Event()
    retention_started = threading.Event()
    retention_finished = threading.Event()
    pause_lock = threading.Lock()
    pause_next_read = True
    original_read = store._read_components

    def paused_read(path: Path, **kwargs: object):
        nonlocal pause_next_read
        with pause_lock:
            should_pause = pause_next_read
            pause_next_read = False
        if should_pause:
            read_paused.set()
            assert release_read.wait(timeout=5)
        return original_read(path, **kwargs)

    monkeypatch.setattr(store, "_read_components", paused_read)

    def read() -> str:
        if operation == "list":
            return store.list_shards()[0].shard_id
        if operation == "get":
            return store.get_info("racing").shard_id
        shard = store.open_shard("racing")
        value = int(shard["frame_u8"][0, 0, 0, 0])
        shard.close()
        return f"{shard.info.shard_id}:{value}"

    def retain():
        retention_started.set()
        try:
            return retention_store.enforce_retention(RetentionPolicy(capacity_bytes=0))
        finally:
            retention_finished.set()

    with ThreadPoolExecutor(max_workers=2) as executor:
        read_future = executor.submit(read)
        assert read_paused.wait(timeout=5)
        retention_future = executor.submit(retain)
        assert retention_started.wait(timeout=5)
        assert not retention_finished.wait(timeout=0.1)
        release_read.set()
        read_result = read_future.result(timeout=5)
        retention_result = retention_future.result(timeout=5)

    assert read_result.startswith("racing")
    assert retention_result.evicted == ("racing",)
    assert store.list_shards() == ()


def test_generation_pin_defers_only_the_sampled_shard_during_retention(
    tmp_path: Path,
) -> None:
    store = ReplayStore(tmp_path / "replay")
    pinned = store.write_shard(
        "learner-sample",
        payload(1),
        episode_meta("learner-episode"),
        created_ns=1,
    )
    store.write_shard(
        "ordinary",
        payload(1),
        episode_meta("ordinary-episode"),
        created_ns=2,
    )

    with store.pin_samples((pinned,)) as admitted:
        with ThreadPoolExecutor(max_workers=1) as executor:
            result = executor.submit(
                store.enforce_retention,
                RetentionPolicy(capacity_bytes=0),
            ).result(timeout=5)

        assert admitted == (pinned,)
        assert result.evicted == ("ordinary",)
        assert result.skipped == ("learner-sample",)
        assert store.get_info("learner-sample").generation_id == pinned.generation_id
        with pytest.raises(ShardNotFoundError):
            store.get_info("ordinary")

    released = store.enforce_retention(RetentionPolicy(capacity_bytes=0))
    assert released.evicted == ("learner-sample",)
    assert released.skipped == ()
    assert store.list_shards() == ()


def test_long_stamp_stages_outside_shard_and_revalidates_after_retention(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import autodidact.worldmodel.replay as replay_module

    store = ReplayStore(tmp_path / "replay")
    old_generation = store.write_shard(
        "stamp-race", payload(4), episode_meta(), created_ns=1
    )
    stamp_paused = threading.Event()
    release_stamp = threading.Event()
    pending_paths: list[Path] = []
    original_write = replay_module._write_array

    def paused_write(path: Path, final_name: str, array: np.ndarray):
        descriptor = original_write(path, final_name, array)
        if path.parent == store.root / ".staging":
            pending_paths.append(path)
            stamp_paused.set()
            assert release_stamp.wait(timeout=5)
        return descriptor

    monkeypatch.setattr(replay_module, "_write_array", paused_write)
    features = np.zeros((4, 8), dtype=np.float32)
    with ThreadPoolExecutor(max_workers=1) as executor:
        stamp_future = executor.submit(
            store.stamp_array, old_generation, "dino_features", features
        )
        assert stamp_paused.wait(timeout=5)
        assert len(pending_paths) == 1
        assert pending_paths[0].parent == store.root / ".staging"

        retained = store.enforce_retention(RetentionPolicy(capacity_bytes=0))
        assert retained.evicted == ("stamp-race",)
        assert store.retry_deferred_cleanup() == ()
        new_generation = store.write_shard(
            "stamp-race", payload(4), episode_meta(), created_ns=1
        )
        assert new_generation.generation_id != old_generation.generation_id
        with pytest.raises(StaleShardError):
            store.open_sample(old_generation)
        release_stamp.set()
        with pytest.raises(StaleShardError):
            stamp_future.result(timeout=5)

    with store.open_sample(new_generation) as opened:
        assert opened.info.generation_id == new_generation.generation_id
    assert not any((store.root / ".staging").iterdir())


def test_every_delayed_mutation_rejects_a_stale_generation(tmp_path: Path) -> None:
    store = ReplayStore(tmp_path / "replay")
    stale = store.write_shard("mutable", payload(4), episode_meta(), created_ns=1)
    retained = store.enforce_retention(RetentionPolicy(capacity_bytes=0))
    assert retained.evicted == ("mutable",)
    assert store.retry_deferred_cleanup() == ()
    current = store.write_shard(
        "mutable", payload(4, value=2), episode_meta(), created_ns=1
    )
    assert current.generation_id != stale.generation_id

    with pytest.raises(StaleShardError):
        store.stamp_array(stale, "dino_features", np.zeros((4, 8), dtype=np.float32))
    with pytest.raises(StaleShardError):
        store.protect(stale, ProtectionReason.VERDICT)
    with pytest.raises(StaleShardError):
        store.update_training_signals(stale, verified=True, td_error=3.0)

    unchanged = store.get_info("mutable")
    assert unchanged.generation_id == current.generation_id
    assert not unchanged.is_protected
    assert unchanged.training == TrainingSignals()
    assert "dino_features" not in unchanged.array_names


def test_mutations_require_a_shard_reference_not_a_bare_id(tmp_path: Path) -> None:
    store = ReplayStore(tmp_path / "replay")
    store.write_shard("mutable", payload(2), episode_meta())
    with pytest.raises(TypeError, match="must be ShardInfo"):
        store.stamp_array(  # type: ignore[arg-type]
            "mutable", "dino_features", np.zeros((2, 8), dtype=np.float32)
        )
    with pytest.raises(TypeError, match="must be ShardInfo"):
        store.protect("mutable", ProtectionReason.VERDICT)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="must be ShardInfo"):
        store.update_training_signals("mutable", verified=True)  # type: ignore[arg-type]


def test_open_mmaps_are_owned_and_tombstones_hide_deferred_windows_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import autodidact.worldmodel.replay as replay_module

    store = ReplayStore(tmp_path / "replay")
    written = store.write_shard("mapped", payload(2, value=9), episode_meta())
    opened = store.open_sample(written)
    original_rename = replay_module.os.rename

    def deny_live_shard_rename(source: Path, target: Path) -> None:
        if Path(source).parent == store.root / "shards":
            raise PermissionError("simulated Windows mmap sharing violation")
        original_rename(source, target)

    monkeypatch.setattr(replay_module.os, "rename", deny_live_shard_rename)

    result = store.enforce_retention(RetentionPolicy(capacity_bytes=0))
    assert result.evicted == ("mapped",)
    assert result.cleanup_pending == (written.path,)
    assert written.path.exists()
    assert store.list_shards() == ()
    with pytest.raises(ShardNotFoundError):
        store.get_info("mapped")
    with pytest.raises(ShardNotFoundError):
        store.open_shard("mapped")
    assert int(opened["frame_u8"][0, 0, 0, 0]) == 9

    opened.close()
    opened.close()
    assert opened.closed
    with pytest.raises(ReplayError, match="closed"):
        _ = opened["frame_u8"]
    monkeypatch.setattr(replay_module.os, "rename", original_rename)
    assert store.retry_deferred_cleanup() == ()
    assert not written.path.exists()


def test_context_manager_closes_every_owned_memory_map(tmp_path: Path) -> None:
    store = ReplayStore(tmp_path / "replay")
    store.write_shard("context", payload(2), episode_meta())
    with store.open_shard("context") as opened:
        memory_maps = [array._mmap for array in opened.arrays.values()]
        assert all(not memory_map.closed for memory_map in memory_maps)
    assert opened.closed
    assert all(memory_map.closed for memory_map in memory_maps)


def test_relative_replay_roots_are_resolved_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    store = ReplayStore(Path("relative") / "replay")
    assert store.root == (tmp_path / "relative" / "replay").resolve()


def test_retention_preserves_every_required_class_and_whole_verdict_episodes(
    tmp_path: Path,
) -> None:
    store = ReplayStore(tmp_path / "replay")
    written: dict[str, ShardInfo] = {}

    def write(
        shard_id: str,
        episode_id: str,
        *,
        source: str = "actor",
        created_ns: int,
    ) -> None:
        written[shard_id] = store.write_shard(
            shard_id,
            payload(1),
            episode_meta(episode_id, source),
            created_ns=created_ns,
        )

    write("ordinary", "ep_ordinary", created_ns=1)
    write("verdict-a", "ep_verdict", created_ns=2)
    write("verdict-b", "ep_verdict", created_ns=3)
    write("seed", "ep_seed", source="director_seed", created_ns=4)
    write("frontier", "ep_frontier", created_ns=5)
    write("eval", "ep_eval", source="eval", created_ns=6)
    write("evidence", "ep_evidence", created_ns=7)
    write("same-evidence-episode", "ep_evidence", created_ns=8)

    store.protect(written["verdict-a"], ProtectionReason.VERDICT)
    store.protect(written["frontier"], ProtectionReason.FRONTIER_ARCHIVE)
    store.protect(written["evidence"], ProtectionReason.EVIDENCE_CITATION)

    policy = RetentionPolicy(capacity_bytes=0)
    plan = policy.plan(store.list_shards())
    kept = {shard.shard_id for shard in plan.keep}
    deleted = {shard.shard_id for shard in plan.delete}
    assert kept == {
        "verdict-a",
        "verdict-b",
        "seed",
        "frontier",
        "eval",
        "evidence",
    }
    assert deleted == {"ordinary", "same-evidence-episode"}
    assert plan.reasons_for("verdict-b") == {ProtectionReason.VERDICT}
    assert plan.reasons_for("seed") == {ProtectionReason.SEED_SESSION}
    assert plan.reasons_for("frontier") == {ProtectionReason.FRONTIER_ARCHIVE}
    assert plan.reasons_for("eval") == {ProtectionReason.EVAL}
    assert plan.reasons_for("evidence") == {ProtectionReason.EVIDENCE_CITATION}
    assert plan.bytes_after > plan.capacity_bytes

    result = store.enforce_retention(policy)
    assert set(result.evicted) == deleted
    assert result.skipped == ()
    assert result.cleanup_pending == ()
    assert {shard.shard_id for shard in store.list_shards()} == kept


def test_ordinary_retention_adapts_k_and_keeps_one_in_k_newest_first(
    tmp_path: Path,
) -> None:
    store = ReplayStore(tmp_path / "replay")
    for index in range(1, 7):
        store.write_shard(
            f"ordinary-{index}",
            payload(1),
            episode_meta(f"ep_{index}"),
            created_ns=index,
        )
    catalog = store.list_shards()
    assert len({shard.size_bytes for shard in catalog}) == 1
    shard_bytes = catalog[0].size_bytes

    plan = RetentionPolicy(capacity_bytes=3 * shard_bytes).plan(catalog)
    assert plan.downsample_every == 2
    assert {shard.shard_id for shard in plan.keep} == {
        "ordinary-2",
        "ordinary-4",
        "ordinary-6",
    }
    assert plan.bytes_after <= plan.capacity_bytes


def test_sampling_is_the_documented_uniform_recent_verified_high_td_mixture(
    tmp_path: Path,
) -> None:
    store = ReplayStore(tmp_path / "replay")
    now_ns = 20_000_000_000
    store.write_shard("ordinary-old", payload(1), episode_meta("ep_1"), created_ns=0)
    store.write_shard("recent", payload(1), episode_meta("ep_2"), created_ns=now_ns)
    verified_shard = store.write_shard(
        "verified", payload(1), episode_meta("ep_3"), created_ns=0
    )
    high_td_shard = store.write_shard(
        "high-td", payload(1), episode_meta("ep_4"), created_ns=0
    )
    store.update_training_signals(verified_shard, verified=True)
    store.update_training_signals(high_td_shard, td_error=8.0)

    uniform = store.training_distribution(
        SamplingWeights(uniform=1, recent=0, verified=0, high_td=0),
        now_ns=now_ns,
    )
    assert uniform.probabilities == pytest.approx([0.25] * 4)

    recent = store.training_distribution(
        SamplingWeights(
            uniform=1,
            recent=1,
            verified=0,
            high_td=0,
            recent_half_life_seconds=1,
        ),
        now_ns=now_ns,
    )
    assert recent.probability_for("recent") > recent.probability_for("ordinary-old")

    priorities = store.training_distribution(
        SamplingWeights(uniform=1, recent=0, verified=1, high_td=1),
        now_ns=now_ns,
    )
    assert priorities.probability_for("verified") == pytest.approx(5 / 12)
    assert priorities.probability_for("high-td") == pytest.approx(5 / 12)
    assert priorities.probability_for("ordinary-old") == pytest.approx(1 / 12)
    assert priorities.probability_for("recent") == pytest.approx(1 / 12)
    assert sum(priorities.probabilities) == pytest.approx(1.0)
    assert all(probability > 0.0 for probability in priorities.probabilities)

    first = priorities.draw(20, rng=np.random.default_rng(42))
    second = priorities.draw(20, rng=np.random.default_rng(42))
    assert [shard.shard_id for shard in first] == [shard.shard_id for shard in second]


def test_sampling_normalization_stays_finite_at_float_and_timestamp_extremes(
    tmp_path: Path,
) -> None:
    store = ReplayStore(tmp_path / "replay")
    maximum = float(np.finfo(np.float64).max)
    for index in range(3):
        store.write_shard(
            f"extreme-{index}",
            payload(1),
            episode_meta(f"ep_extreme_{index}"),
            created_ns=index,
            training=TrainingSignals(
                verified=index == 0,
                td_error=maximum if index < 2 else 1.0,
            ),
        )

    distribution = store.training_distribution(
        SamplingWeights(
            uniform=maximum,
            recent=maximum,
            verified=maximum,
            high_td=maximum,
            recent_half_life_seconds=np.nextafter(0.0, 1.0),
        ),
        now_ns=10**400,
    )
    probabilities = np.asarray(distribution.probabilities)
    assert np.isfinite(probabilities).all()
    assert (probabilities > 0.0).all()
    assert probabilities.sum() == pytest.approx(1.0)


@pytest.mark.skipif(os.name != "nt", reason="Windows byte-lock behavior")
def test_windows_lock_retries_past_msvcrt_ten_attempt_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import errno
    import msvcrt

    import autodidact.worldmodel.replay as replay_module

    attempts = 0
    sleeps: list[float] = []

    def delayed_lock(_descriptor: int, mode: int, _length: int) -> None:
        nonlocal attempts
        assert mode == msvcrt.LK_NBLCK
        attempts += 1
        if attempts <= 12:
            raise OSError(errno.EACCES, "lock held")

    monkeypatch.setattr(msvcrt, "locking", delayed_lock)
    monkeypatch.setattr(replay_module.time, "sleep", sleeps.append)
    lock_path = tmp_path / "lock"
    lock_path.write_bytes(b"\0")
    with lock_path.open("r+b", buffering=0) as lock_file:
        replay_module._acquire_windows_file_lock(lock_file)

    assert attempts == 13
    assert sleeps == [replay_module._WINDOWS_LOCK_RETRY_SECONDS] * 12


def test_write_refuses_cleanly_below_the_disk_floor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from autodidact.worldmodel import replay as replay_module

    store = ReplayStore(tmp_path / "replay", shard_steps=4)
    usage = shutil.disk_usage(tmp_path)
    monkeypatch.setattr(
        replay_module.shutil,
        "disk_usage",
        lambda _root: usage._replace(free=1024),
    )
    with pytest.raises(replay_module.ReplayDiskFullError, match="replay floor"):
        store.write_shard(
            "shard-disk-floor",
            payload(),
            episode_meta(),
        )
    assert store.list_shards() == ()
