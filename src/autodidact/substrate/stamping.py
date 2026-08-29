"""Asynchronous replay feature stamping over the durable replay API."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import math
from queue import Full
from threading import Condition, Event, RLock, Thread, current_thread
import time
from typing import Protocol, runtime_checkable

import numpy as np

from autodidact.worldmodel.replay import ReplayStore, ShardInfo

DINO_FEATURE_ARRAY_NAME = "dino_features"
REPLAY_FRAME_ARRAY_NAME = "frame_u8"
REPLAY_FRAME_SHAPE = (90, 160, 3)
SEMANTIC_FEATURE_DIM = 768
# Replay shards contain at most 1,024 steps. Copying one owned shard request
# amortizes validation/pinning while SemanticEncoder retains its independent
# config-bound GPU microbatch size (128 by default).
DEFAULT_STAMP_BATCH_FRAMES = 1_024
DEFAULT_PENDING_SHARDS = 8


class ReplayStampError(ValueError):
    """Replay pixels or semantic features violate the stamping boundary."""


class ReplayStampQueueFullError(Full):
    """The bounded replay-stamping admission queue has no free slot."""


@runtime_checkable
class ReplaySemanticEncoder(Protocol):
    """Synchronous semantic input accepted by :class:`ReplayFeatureStamper`."""

    def encode_replay(self, frames: np.ndarray) -> np.ndarray: ...


@runtime_checkable
class AsyncReplaySemanticEncoder(Protocol):
    """Optional low-priority, bounded asynchronous semantic worker."""

    def submit(self, frames: np.ndarray, **kwargs: object) -> Future[np.ndarray]: ...


def _validate_positive_integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _validate_submit_options(block: object, timeout: object) -> float | None:
    if type(block) is not bool:
        raise TypeError("block must be a bool")
    if timeout is None:
        return None
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(float(timeout))
        or float(timeout) < 0.0
    ):
        raise ValueError("timeout must be a finite non-negative number")
    if not block:
        raise ValueError("timeout cannot be used with block=False")
    return float(timeout)


def _validate_replay_frames(frames: np.ndarray, expected_steps: int) -> None:
    if not isinstance(frames, np.ndarray):
        raise ReplayStampError("replay frame_u8 must be a NumPy array")
    if frames.dtype != np.dtype(np.uint8):
        raise ReplayStampError(
            f"replay frame_u8 dtype must be uint8, got {frames.dtype.name}"
        )
    expected_shape = (expected_steps, *REPLAY_FRAME_SHAPE)
    if frames.shape != expected_shape:
        raise ReplayStampError(
            f"replay frame_u8 shape must be {expected_shape}, got {frames.shape}"
        )


def _validate_features(
    features: np.ndarray,
    *,
    expected_steps: int,
    batch_index: int,
) -> np.ndarray:
    if not isinstance(features, np.ndarray):
        raise ReplayStampError(
            f"semantic batch {batch_index} must return a NumPy array"
        )
    if features.dtype != np.dtype(np.float32):
        raise ReplayStampError(
            "semantic features must have dtype float32, got "
            f"{features.dtype.name} in batch {batch_index}"
        )
    expected_shape = (expected_steps, SEMANTIC_FEATURE_DIM)
    if features.shape != expected_shape:
        raise ReplayStampError(
            f"semantic batch {batch_index} shape must be {expected_shape}, "
            f"got {features.shape}"
        )
    if not np.isfinite(features).all():
        raise ReplayStampError(
            f"semantic batch {batch_index} contains non-finite features"
        )
    return np.ascontiguousarray(features)


def _cancel_and_drain(futures: list[Future[np.ndarray]]) -> None:
    for future in futures:
        future.cancel()
    for future in futures:
        if future.cancelled():
            continue
        try:
            future.result()
        except BaseException:
            pass


class ReplayFeatureStamper:
    """Attach one immutable DINO feature array to a replay shard.

    Accepted, unfinished shards are bounded by ``queue_capacity``. ``submit``
    blocks for admission by default, supports finite timeouts, and can reject
    immediately with ``block=False``. The injected semantic worker may itself
    expose ``submit`` (for example, a bounded low-priority CUDA worker);
    otherwise its synchronous ``encode_replay`` method runs on this stamper's
    single background thread. Every mmap slice is copied before the shard is
    closed, all outputs are validated in chronological order, and
    :meth:`ReplayStore.stamp_array` is called exactly once after success.
    """

    def __init__(
        self,
        store: ReplayStore,
        encoder: ReplaySemanticEncoder | AsyncReplaySemanticEncoder,
        *,
        max_batch_frames: int | None = None,
        queue_capacity: int = DEFAULT_PENDING_SHARDS,
        close_encoder: bool = False,
    ) -> None:
        if not isinstance(store, ReplayStore):
            raise TypeError("store must be a ReplayStore")
        encode = getattr(encoder, "encode_replay", None)
        submit = getattr(encoder, "submit", None)
        if not callable(encode) and not callable(submit):
            raise TypeError(
                "encoder must expose encode_replay(frames) or submit(frames)"
            )
        if type(close_encoder) is not bool:
            raise TypeError("close_encoder must be a bool")
        if close_encoder and not callable(getattr(encoder, "close", None)):
            raise TypeError("close_encoder=True requires encoder.close()")

        self._store = store
        self._encoder = encoder
        selected_batch_frames = (
            getattr(encoder, "max_batch_frames", DEFAULT_STAMP_BATCH_FRAMES)
            if max_batch_frames is None
            else max_batch_frames
        )
        self._max_batch_frames = _validate_positive_integer(
            selected_batch_frames, "max_batch_frames"
        )
        self._queue_capacity = _validate_positive_integer(
            queue_capacity, "queue_capacity"
        )
        self._close_encoder = close_encoder
        self._state = Condition(RLock())
        self._closed = False
        self._admitted = 0
        self._executor_thread: Thread | None = None
        self._finalizer_thread: Thread | None = None
        self._close_done = Event()
        self._close_error: BaseException | None = None
        self._executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="replay-feature-stamper",
        )

    @property
    def closed(self) -> bool:
        with self._state:
            return self._closed

    @property
    def max_batch_frames(self) -> int:
        return self._max_batch_frames

    @property
    def queue_capacity(self) -> int:
        return self._queue_capacity

    @property
    def pending(self) -> int:
        """Number of shard jobs currently consuming admission capacity."""

        with self._state:
            return self._admitted

    def __enter__(self) -> "ReplayFeatureStamper":
        return self

    def __exit__(self, _type: object, _value: object, _traceback: object) -> None:
        self.close()

    def submit(
        self,
        shard: ShardInfo,
        *,
        block: bool = True,
        timeout: float | None = None,
    ) -> Future[ShardInfo]:
        """Queue one generation-pinned shard for background stamping.

        The timeout applies to admission, not semantic inference. A full
        non-blocking or expired submission raises
        :class:`ReplayStampQueueFullError`.
        """

        if not isinstance(shard, ShardInfo):
            raise TypeError("shard must be a ShardInfo")
        effective_timeout = _validate_submit_options(block, timeout)
        deadline = (
            None if effective_timeout is None else time.monotonic() + effective_timeout
        )
        with self._state:
            if block and current_thread() is self._executor_thread:
                raise RuntimeError(
                    "blocking submit cannot be called from the replay feature "
                    "stamper worker"
                )
            while self._admitted >= self._queue_capacity:
                if self._closed:
                    raise RuntimeError("replay feature stamper is closed")
                if not block:
                    raise ReplayStampQueueFullError(
                        "replay feature stamping queue is full "
                        f"(capacity={self._queue_capacity})"
                    )
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0.0:
                    raise ReplayStampQueueFullError(
                        "timed out waiting for replay feature stamping "
                        f"capacity={self._queue_capacity}"
                    )
                self._state.wait(remaining)
            if self._closed:
                raise RuntimeError("replay feature stamper is closed")

            self._admitted += 1
            future: Future[ShardInfo] = Future()
            try:
                self._executor.submit(self._run_stamp, shard, future)
            except BaseException:
                self._admitted -= 1
                self._state.notify_all()
                raise
            return future

    def stamp(self, shard: ShardInfo) -> ShardInfo:
        """Stamp one shard and wait for its atomic publication."""

        return self.submit(shard).result()

    def stamp_shard(self, shard: ShardInfo) -> ShardInfo:
        """Explicit alias for :meth:`stamp`."""

        return self.stamp(shard)

    def close(self) -> None:
        """Stop accepting work and drain every queued shard and encoder job."""

        with self._state:
            if not self._closed:
                self._closed = True
                self._state.notify_all()
            if self._finalizer_thread is None:
                finalizer = Thread(
                    target=self._finalize_close,
                    name="replay-feature-stamper-finalizer",
                    daemon=False,
                )
                self._finalizer_thread = finalizer
                finalizer.start()
            caller = current_thread()
            cannot_wait = caller in {
                self._executor_thread,
                self._finalizer_thread,
            }

        # A Future callback runs inline on the executor worker. Waiting there
        # would make the off-worker finalizer wait for the callback itself.
        if cannot_wait:
            return
        self._close_done.wait()
        if self._close_error is not None:
            raise self._close_error

    def _run_stamp(self, shard: ShardInfo, future: Future[ShardInfo]) -> None:
        with self._state:
            self._executor_thread = current_thread()
        if not future.set_running_or_notify_cancel():
            self._release_admission()
            return
        try:
            result = self._stamp(shard)
        except BaseException as error:
            self._release_admission()
            future.set_exception(error)
        else:
            self._release_admission()
            future.set_result(result)

    def _release_admission(self) -> None:
        # Release before completing the public Future, so caller callbacks can
        # submit more work or close without occupying the retiring job's slot.
        with self._state:
            self._admitted -= 1
            self._state.notify_all()

    def _finalize_close(self) -> None:
        error: BaseException | None = None
        try:
            self._executor.shutdown(wait=True, cancel_futures=False)
        except BaseException as caught:
            error = caught
        try:
            if self._close_encoder:
                close = getattr(self._encoder, "close", None)
                assert callable(close)
                close(wait=True)
        except BaseException as caught:
            if error is None:
                error = caught
        finally:
            with self._state:
                self._close_error = error
                self._close_done.set()
                self._state.notify_all()

    def _copy_batches(self, shard: ShardInfo) -> list[np.ndarray]:
        batches: list[np.ndarray] = []
        with self._store.open_sample(shard) as opened:
            try:
                frames = opened[REPLAY_FRAME_ARRAY_NAME]
            except KeyError as error:
                raise ReplayStampError(
                    f"replay shard {shard.shard_id!r} has no frame_u8 array"
                ) from error
            _validate_replay_frames(frames, shard.step_count)
            for start in range(0, shard.step_count, self._max_batch_frames):
                stop = min(shard.step_count, start + self._max_batch_frames)
                batches.append(
                    np.array(frames[start:stop], dtype=np.uint8, order="C", copy=True)
                )
        return batches

    def _stamp(self, shard: ShardInfo) -> ShardInfo:
        batches = self._copy_batches(shard)
        submit = getattr(self._encoder, "submit", None)
        if callable(submit):
            outputs = self._encode_async(batches, submit)
        else:
            encode = getattr(self._encoder, "encode_replay")
            outputs = [encode(batch) for batch in batches]

        features = np.empty((shard.step_count, SEMANTIC_FEATURE_DIM), dtype=np.float32)
        offset = 0
        for batch_index, (batch, output) in enumerate(zip(batches, outputs)):
            validated = _validate_features(
                output,
                expected_steps=batch.shape[0],
                batch_index=batch_index,
            )
            stop = offset + validated.shape[0]
            features[offset:stop] = validated
            offset = stop
        if offset != shard.step_count:
            raise ReplayStampError(
                f"semantic encoder produced {offset} steps; expected {shard.step_count}"
            )

        return self._store.stamp_array(
            shard,
            DINO_FEATURE_ARRAY_NAME,
            features,
        )

    @staticmethod
    def _encode_async(batches: list[np.ndarray], submit: object) -> list[np.ndarray]:
        submit_batch = submit
        assert callable(submit_batch)
        futures: list[Future[np.ndarray]] = []
        try:
            for batch in batches:
                future = submit_batch(batch)
                if not isinstance(future, Future):
                    raise TypeError("encoder.submit(frames) must return a Future")
                futures.append(future)
            return [future.result() for future in futures]
        except BaseException:
            _cancel_and_drain(futures)
            raise


__all__ = [
    "DEFAULT_PENDING_SHARDS",
    "DEFAULT_STAMP_BATCH_FRAMES",
    "DINO_FEATURE_ARRAY_NAME",
    "REPLAY_FRAME_ARRAY_NAME",
    "REPLAY_FRAME_SHAPE",
    "SEMANTIC_FEATURE_DIM",
    "AsyncReplaySemanticEncoder",
    "ReplayFeatureStamper",
    "ReplaySemanticEncoder",
    "ReplayStampError",
    "ReplayStampQueueFullError",
]
