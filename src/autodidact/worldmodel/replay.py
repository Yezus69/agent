"""Crash-safe, mmap-backed replay shards and their retention policy.

The store deliberately uses one directory per shard.  Array files and an
immutable manifest are built under ``.staging`` and the complete directory is
then atomically renamed into ``shards``.  Readers only inspect committed shard
directories, so a collector killed at any point before that rename cannot
publish a partial shard.

Training samples shards from a documented probability mixture.  If ``u``,
``r``, ``v``, and ``t`` are the configured component weights, the probability
vector is::

    p = (u * uniform + r * recent + v * verified + t * high_td) / active_mass

``recent`` is an exponentially decaying distribution, ``verified`` is uniform
over verified shards, and ``high_td`` is proportional to the latest nonnegative
TD error.  Empty optional components are omitted from ``active_mass``.  A
strictly positive uniform component keeps every retained shard sampleable.

Committed manifests are hashed and payload sizes/NumPy headers are checked on
open.  Full payload digests and background media scrubbing are deliberately
deferred: hashing every mmap open would turn the training read path into an
NVMe scan.  A future offline scrubber can add content verification without
changing publication semantics.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import re
import errno
import shutil
import tempfile
import threading
import time
import uuid
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
from pydantic import ValidationError

from autodidact.contracts import EpisodeMeta

SHARD_STEPS = 1_024
DEFAULT_CAPACITY_BYTES = 200 * 1024**3
_MANIFEST_VERSION = 2
_STATE_VERSION = 2
_ARRAY_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]{0,127}$")
_SHARD_DIRECTORY = re.compile(r"^[0-9a-f]{64}\.shard$")
_TRASH_DIRECTORY = re.compile(r"^([0-9a-f]{64})\.shard-[0-9a-f]{32}$")
_GENERATION_ID = re.compile(r"^[0-9a-f]{32}$")
_WINDOWS_LOCK_RETRY_SECONDS = 0.05


class ReplayError(Exception):
    """Base class for replay storage failures."""


class ProvenanceError(ReplayError, ValueError):
    """Raised when mandatory ``EpisodeMeta`` provenance is absent or invalid."""


class InvalidShardError(ReplayError, ValueError):
    """Raised before an invalid shard can be written."""


class CorruptShardError(ReplayError):
    """Raised when a committed shard fails its integrity checks."""


class ShardNotFoundError(ReplayError, KeyError):
    """Raised when no committed shard has the requested identifier."""


class StaleShardError(ReplayError):
    """Raised when a catalog record names an older shard generation."""


class ReplayDiskFullError(ReplayError):
    """Raised before staging when free disk space is under the safety floor.

    Refusing early converts an out-of-space incident into one precise,
    orderly runtime stop instead of a torn mid-write failure; the second
    M0.5 soak died at 0 bytes written with 3.6 GB free on the volume.
    """


REPLAY_DISK_FLOOR_BYTES = 8 * 1024**3

_RENAME_RETRY_SECONDS = 10.0


def _rename_with_windows_retry(source: Path, target: Path) -> None:
    """Atomic publish rename, retrying transient Windows handle collisions.

    On Windows a directory rename fails with WinError 5/32 while an external
    handle (antivirus scan, indexer) briefly touches a file inside; the sixth
    soak died on exactly that. The collision clears in milliseconds, so a
    bounded retry preserves atomicity without masking real permission errors.
    """

    deadline = time.monotonic() + _RENAME_RETRY_SECONDS
    while True:
        try:
            os.rename(source, target)
            return
        except PermissionError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.05)


class ProtectionReason(str, Enum):
    """Reasons that exempt replay material from capacity downsampling."""

    VERDICT = "verdict"
    SEED_SESSION = "seed_session"
    FRONTIER_ARCHIVE = "frontier_archive"
    EVAL = "eval"
    EVIDENCE_CITATION = "evidence_citation"


@dataclass(frozen=True)
class RetentionFlags:
    """Mutable-by-replacement retention facts attached to a shard."""

    has_verdict: bool = False
    frontier_archive: bool = False
    evidence_cited: bool = False

    def __post_init__(self) -> None:
        for name in ("has_verdict", "frontier_archive", "evidence_cited"):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"{name} must be a bool")


@dataclass(frozen=True)
class TrainingSignals:
    """Sampling facts updated by verification and learner feedback."""

    verified: bool = False
    td_error: float = 0.0

    def __post_init__(self) -> None:
        if type(self.verified) is not bool:
            raise TypeError("verified must be a bool")
        if isinstance(self.td_error, (bool, np.bool_)):
            raise TypeError("td_error must be a finite nonnegative number")
        try:
            value = float(self.td_error)
        except (TypeError, ValueError) as exc:
            raise TypeError("td_error must be a finite nonnegative number") from exc
        if not math.isfinite(value) or value < 0.0:
            raise ValueError("td_error must be a finite nonnegative number")
        object.__setattr__(self, "td_error", value)


@dataclass(frozen=True)
class SamplingWeights:
    """Mixture masses for uniform, recent, verified, and high-TD sampling."""

    uniform: float = 1.0
    recent: float = 1.0
    verified: float = 1.0
    high_td: float = 1.0
    recent_half_life_seconds: float = 24 * 60 * 60

    def __post_init__(self) -> None:
        values = {
            "uniform": self.uniform,
            "recent": self.recent,
            "verified": self.verified,
            "high_td": self.high_td,
            "recent_half_life_seconds": self.recent_half_life_seconds,
        }
        for name, raw in values.items():
            if isinstance(raw, (bool, np.bool_)):
                raise TypeError(f"{name} must be a finite number")
            try:
                value = float(raw)
            except (TypeError, ValueError) as exc:
                raise TypeError(f"{name} must be a finite number") from exc
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
            if name == "uniform" and value <= 0.0:
                raise ValueError("uniform must be positive")
            if name != "uniform" and value < 0.0:
                raise ValueError(f"{name} must be nonnegative")
            if name == "recent_half_life_seconds" and value <= 0.0:
                raise ValueError("recent_half_life_seconds must be positive")
            object.__setattr__(self, name, value)


@dataclass(frozen=True)
class ShardInfo:
    """Small immutable catalog record; array payloads are opened separately."""

    shard_id: str
    generation_id: str
    path: Path
    created_ns: int
    step_count: int
    episode_meta: EpisodeMeta
    goal_id: str | None
    manifest_sha256: str
    retention: RetentionFlags
    training: TrainingSignals
    array_names: tuple[str, ...]
    immutable_array_names: tuple[str, ...]
    size_bytes: int
    state_revision: int
    tombstoned: bool = False

    @property
    def protection_reasons(self) -> frozenset[ProtectionReason]:
        reasons: set[ProtectionReason] = set()
        if self.retention.has_verdict:
            reasons.add(ProtectionReason.VERDICT)
        if self.episode_meta.source == "director_seed":
            reasons.add(ProtectionReason.SEED_SESSION)
        if self.retention.frontier_archive:
            reasons.add(ProtectionReason.FRONTIER_ARCHIVE)
        if self.episode_meta.source == "eval":
            reasons.add(ProtectionReason.EVAL)
        if self.retention.evidence_cited:
            reasons.add(ProtectionReason.EVIDENCE_CITATION)
        return frozenset(reasons)

    @property
    def is_protected(self) -> bool:
        return bool(self.protection_reasons)


class ReplayShard:
    """Owner of a shard's read-only memory maps.

    Use this object as a context manager, or call :meth:`close` deterministically.
    Arrays obtained from it are borrowed views and must not outlive their owner.
    """

    def __init__(self, info: ShardInfo, arrays: Mapping[str, np.ndarray]) -> None:
        self.info = info
        self._arrays: Mapping[str, np.ndarray] = MappingProxyType(dict(arrays))
        self._closed = False

    @property
    def arrays(self) -> Mapping[str, np.ndarray]:
        self._ensure_open()
        return self._arrays

    @property
    def closed(self) -> bool:
        return self._closed

    def __getitem__(self, name: str) -> np.ndarray:
        self._ensure_open()
        return self._arrays[name]

    def close(self) -> None:
        if self._closed:
            return
        remaining: dict[str, np.ndarray] = {}
        first_error: BaseException | None = None
        for name, array in self._arrays.items():
            memory_map = getattr(array, "_mmap", None)
            if memory_map is None:
                continue
            try:
                memory_map.close()
            except (BufferError, OSError) as exc:
                first_error = first_error or exc
            if not memory_map.closed:
                remaining[name] = array
        self._arrays = MappingProxyType(remaining)
        self._closed = not remaining
        if first_error is not None:
            raise ReplayError(
                "cannot close replay shard while borrowed array buffers are alive"
            ) from first_error

    def __enter__(self) -> "ReplayShard":
        self._ensure_open()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _ensure_open(self) -> None:
        if self._closed:
            raise ReplayError("replay shard is closed")


@dataclass(frozen=True)
class RetentionPlan:
    """Auditable result of applying a capacity policy to a catalog snapshot."""

    keep: tuple[ShardInfo, ...]
    delete: tuple[ShardInfo, ...]
    protected: tuple[tuple[str, frozenset[ProtectionReason]], ...]
    downsample_every: int
    bytes_before: int
    bytes_after: int
    capacity_bytes: int

    def reasons_for(self, shard_id: str) -> frozenset[ProtectionReason]:
        for candidate, reasons in self.protected:
            if candidate == shard_id:
                return reasons
        return frozenset()


@dataclass(frozen=True)
class RetentionResult:
    """Filesystem result of an explicit retention enforcement call."""

    plan: RetentionPlan
    evicted: tuple[str, ...]
    skipped: tuple[str, ...]
    cleanup_pending: tuple[Path, ...]


@dataclass(frozen=True)
class TrainingDistribution:
    """A normalized shard distribution suitable for reproducible sampling."""

    shards: tuple[ShardInfo, ...]
    probabilities: tuple[float, ...]

    def probability_for(self, shard_id: str) -> float:
        for shard, probability in zip(self.shards, self.probabilities):
            if shard.shard_id == shard_id:
                return probability
        raise KeyError(shard_id)

    def draw(
        self,
        count: int,
        *,
        rng: np.random.Generator | None = None,
        replace: bool = True,
    ) -> tuple[ShardInfo, ...]:
        if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
            raise ValueError("count must be a positive integer")
        if not self.shards:
            raise ValueError("cannot sample an empty replay")
        if not replace and count > len(self.shards):
            raise ValueError("count exceeds the replay size without replacement")
        generator = rng if rng is not None else np.random.default_rng()
        indices = generator.choice(
            len(self.shards),
            size=count,
            replace=replace,
            p=np.asarray(self.probabilities, dtype=np.float64),
        )
        return tuple(self.shards[int(index)] for index in np.atleast_1d(indices))


@dataclass(frozen=True)
class RetentionPolicy:
    """Protect important episodes, then keep roughly one in K ordinary shards.

    ``K`` grows with pressure on ``capacity_bytes``.  Selection is newest-first
    and deterministic, so the most recent ordinary shard is retained whenever
    one ordinary shard fits.  Protected data may exceed the capacity: safety
    takes precedence over the rolling storage target.
    """

    capacity_bytes: int = DEFAULT_CAPACITY_BYTES

    def __post_init__(self) -> None:
        if (
            isinstance(self.capacity_bytes, bool)
            or not isinstance(self.capacity_bytes, int)
            or self.capacity_bytes < 0
        ):
            raise ValueError("capacity_bytes must be a nonnegative integer")

    def plan(self, shards: Sequence[ShardInfo]) -> RetentionPlan:
        by_id: dict[str, ShardInfo] = {}
        for shard in shards:
            if shard.shard_id in by_id:
                raise ValueError(f"duplicate shard_id in catalog: {shard.shard_id!r}")
            by_id[shard.shard_id] = shard

        episode_reasons: defaultdict[str, set[ProtectionReason]] = defaultdict(set)
        for shard in by_id.values():
            episode_reasons[shard.episode_meta.episode_id].update(
                shard.protection_reasons - {ProtectionReason.EVIDENCE_CITATION}
            )

        protected: dict[str, frozenset[ProtectionReason]] = {}
        ordinary: list[ShardInfo] = []
        for shard in by_id.values():
            reasons = set(episode_reasons[shard.episode_meta.episode_id])
            if ProtectionReason.EVIDENCE_CITATION in shard.protection_reasons:
                reasons.add(ProtectionReason.EVIDENCE_CITATION)
            if reasons:
                protected[shard.shard_id] = frozenset(reasons)
            else:
                ordinary.append(shard)

        protected_shards = [by_id[shard_id] for shard_id in protected]
        protected_bytes = sum(shard.size_bytes for shard in protected_shards)
        ordinary_budget = max(0, self.capacity_bytes - protected_bytes)
        ordinary_newest_first = sorted(
            ordinary,
            key=lambda shard: (shard.created_ns, shard.shard_id),
            reverse=True,
        )
        ordinary_bytes = sum(shard.size_bytes for shard in ordinary_newest_first)

        if ordinary_bytes <= ordinary_budget:
            downsample_every = 1
            sampled = ordinary_newest_first
        elif ordinary_budget == 0 or not ordinary_newest_first:
            downsample_every = max(2, len(ordinary_newest_first) + 1)
            sampled = []
        else:
            downsample_every = max(2, math.ceil(ordinary_bytes / ordinary_budget))
            while True:
                sampled = ordinary_newest_first[::downsample_every]
                sampled_bytes = sum(shard.size_bytes for shard in sampled)
                if sampled_bytes <= ordinary_budget:
                    break
                downsample_every += 1
                if downsample_every > len(ordinary_newest_first):
                    sampled = (
                        [ordinary_newest_first[0]]
                        if ordinary_newest_first[0].size_bytes <= ordinary_budget
                        else []
                    )
                    break

        sampled_ids = {shard.shard_id for shard in sampled}
        delete = [
            shard
            for shard in ordinary_newest_first
            if shard.shard_id not in sampled_ids
        ]
        keep = protected_shards + sampled

        def stable_key(shard: ShardInfo) -> tuple[int, str]:
            return shard.created_ns, shard.shard_id

        keep.sort(key=stable_key)
        delete.sort(key=stable_key)
        protected_items = tuple(sorted(protected.items(), key=lambda item: item[0]))
        return RetentionPlan(
            keep=tuple(keep),
            delete=tuple(delete),
            protected=protected_items,
            downsample_every=downsample_every,
            bytes_before=sum(shard.size_bytes for shard in by_id.values()),
            bytes_after=sum(shard.size_bytes for shard in keep),
            capacity_bytes=self.capacity_bytes,
        )


@dataclass(frozen=True)
class _ArrayDescriptor:
    file: str
    dtype: str
    shape: tuple[int, ...]
    nbytes: int
    file_size: int
    sha256: str

    def to_json(self) -> dict[str, object]:
        return {
            "file": self.file,
            "dtype": self.dtype,
            "shape": list(self.shape),
            "nbytes": self.nbytes,
            "file_size": self.file_size,
            "sha256": self.sha256,
        }


@dataclass(frozen=True)
class _Manifest:
    shard_id: str
    generation_id: str
    created_ns: int
    step_count: int
    episode_meta: EpisodeMeta
    goal_id: str | None
    manifest_sha256: str
    arrays: Mapping[str, _ArrayDescriptor]


@dataclass(frozen=True)
class _State:
    revision: int
    tombstoned: bool
    retention: RetentionFlags
    training: TrainingSignals
    stamps: Mapping[str, _ArrayDescriptor]

    def to_json(self) -> dict[str, object]:
        return {
            "schema_version": _STATE_VERSION,
            "revision": self.revision,
            "tombstoned": self.tombstoned,
            "retention": {
                "has_verdict": self.retention.has_verdict,
                "frontier_archive": self.retention.frontier_archive,
                "evidence_cited": self.retention.evidence_cited,
            },
            "training": {
                "verified": self.training.verified,
                "td_error": self.training.td_error,
            },
            "stamps": {
                name: descriptor.to_json()
                for name, descriptor in sorted(self.stamps.items())
            },
        }


class ReplayStore:
    """Filesystem replay store with atomic publication and mmap reads."""

    def __init__(self, root: str | os.PathLike[str], *, shard_steps: int = SHARD_STEPS):
        if isinstance(shard_steps, bool) or not isinstance(shard_steps, int):
            raise TypeError("shard_steps must be a positive integer")
        if shard_steps <= 0:
            raise ValueError("shard_steps must be a positive integer")
        self.root = Path(root).expanduser().resolve()
        self.shard_steps = shard_steps
        self._shards = self.root / "shards"
        self._staging = self.root / ".staging"
        self._trash = self.root / ".trash"
        for directory in (self.root, self._shards, self._staging, self._trash):
            directory.mkdir(parents=True, exist_ok=True)
        self._lock_path = self.root / ".replay.lock"
        self._thread_lock = threading.RLock()
        # Ephemeral generation pins bridge a learner sample to downstream
        # evidence publication.  They are intentionally process-local: every
        # live replay producer, learner, and retention worker owned by the
        # concrete runtime shares this ReplayStore instance.  The replay file
        # lock still serializes durable mutations, while this count prevents a
        # retention pass in the same owner from tombstoning a generation whose
        # copied tensors are still being attributed.
        self._generation_pins: dict[tuple[str, str], int] = {}
        # Payload digests are verified once per unchanged file, not per open:
        # live profiling showed per-open SHA-256 under the exclusive lock
        # throttling the learner, stamper, and collectors to a crawl. The cache
        # entry is bound to the file's (size, mtime_ns); any replacement -
        # publication and stamping are atomic renames, tampering rewrites the
        # file - invalidates it and forces a fresh hash.
        self._verified_payloads: dict[tuple[str, str, str], tuple[int, int]] = {}
        # Parsed manifest/state are reused while their files' (size, mtime_ns)
        # are unchanged. Every list_shards() call was re-reading and re-parsing
        # every shard's JSON from disk; boot-time anchor reconciliation calls
        # list_shards per anchor, which ground a restart into ~120k parses, and
        # the same reparse under the exclusive lock throttled the learner.
        self._component_cache: dict[
            str,
            tuple[tuple[int, int], _Manifest, tuple[int, int], _State],
        ] = {}
        self._listing_cache: tuple[ShardInfo, ...] | None = None
        self._listing_cache_key: bytes | None = None
        self._listing_generation_path = self.root / ".listing-generation"
        with self._lock_path.open("a+b") as lock_file:
            lock_file.seek(0, os.SEEK_END)
            if lock_file.tell() == 0:
                lock_file.write(b"\0")
                lock_file.flush()
                os.fsync(lock_file.fileno())

    def _bump_listing_generation(self) -> None:
        self._listing_cache = None
        self._listing_cache_key = None
        try:
            self._listing_generation_path.write_bytes(uuid.uuid4().hex.encode())
        except OSError:
            pass

    def _listing_generation(self) -> bytes | None:
        try:
            return self._listing_generation_path.read_bytes()
        except OSError:
            return None

    def write_shard(
        self,
        shard_id: str,
        arrays: Mapping[str, np.ndarray],
        episode_meta: EpisodeMeta | Mapping[str, object],
        *,
        goal_id: str | None = None,
        retention: RetentionFlags | None = None,
        training: TrainingSignals | None = None,
        created_ns: int | None = None,
    ) -> ShardInfo:
        """Validate, durably write, and atomically publish one shard.

        Short shards are accepted for episode tails and aborted collection, but
        no shard may exceed ``shard_steps``.  Every array must have the same
        nonzero leading dimension and a non-object numeric dtype.
        """

        logical_id = _validate_shard_id(shard_id)
        meta = _validate_provenance(episode_meta)
        bound_goal_id = _validate_optional_goal_id(goal_id)
        validated_arrays, step_count = _validate_arrays(arrays, self.shard_steps)
        free_bytes = shutil.disk_usage(self.root).free
        if free_bytes < REPLAY_DISK_FLOOR_BYTES:
            raise ReplayDiskFullError(
                f"free space {free_bytes} is below the "
                f"{REPLAY_DISK_FLOOR_BYTES} byte replay floor"
            )
        retention = retention if retention is not None else RetentionFlags()
        training = training if training is not None else TrainingSignals()
        if not isinstance(retention, RetentionFlags):
            raise TypeError("retention must be RetentionFlags")
        if not isinstance(training, TrainingSignals):
            raise TypeError("training must be TrainingSignals")
        timestamp = (
            time.time_ns() if created_ns is None else _validate_created_ns(created_ns)
        )
        generation_id = uuid.uuid4().hex
        target = self._path_for(logical_id)
        if target.exists():
            raise FileExistsError(f"replay shard already exists: {logical_id!r}")

        staging = Path(
            tempfile.mkdtemp(
                prefix=f"{_shard_digest(logical_id)}-",
                suffix=".partial",
                dir=self._staging,
            )
        )
        published = False
        try:
            descriptors: dict[str, _ArrayDescriptor] = {}
            for name, array in sorted(validated_arrays.items()):
                filename = (
                    f"array-{hashlib.sha256(name.encode('utf-8')).hexdigest()}.npy"
                )
                descriptors[name] = _write_array(staging / filename, filename, array)

            manifest_payload = {
                "schema_version": _MANIFEST_VERSION,
                "shard_id": logical_id,
                "generation_id": generation_id,
                "created_ns": timestamp,
                "step_count": step_count,
                "episode_meta": meta.model_dump(mode="json"),
                "goal_id": bound_goal_id,
                "arrays": {
                    name: descriptor.to_json()
                    for name, descriptor in sorted(descriptors.items())
                },
            }
            manifest_bytes = _json_bytes(manifest_payload)
            _write_new_file(staging / "manifest.json", manifest_bytes)
            initial_state = _State(
                revision=0,
                tombstoned=False,
                retention=retention,
                training=training,
                stamps=MappingProxyType({}),
            )
            _write_new_file(
                staging / "state.json", _json_bytes(initial_state.to_json())
            )
            commit_digest = (
                hashlib.sha256(manifest_bytes).hexdigest().encode("ascii") + b"\n"
            )
            _write_new_file(staging / "COMMITTED", commit_digest)
            _fsync_directory(staging)

            with self._exclusive_lock():
                if target.exists():
                    raise FileExistsError(
                        f"replay shard already exists: {logical_id!r}"
                    )
                _rename_with_windows_retry(staging, target)
                self._bump_listing_generation()
                published = True
                _fsync_directory(self._shards)
                return self._read_info(target, expected_id=logical_id)
        finally:
            if not published:
                shutil.rmtree(staging, ignore_errors=True)

    def list_shards(self) -> tuple[ShardInfo, ...]:
        """Return committed shards; staging and trash are never visible."""

        with self._exclusive_lock():
            return self._list_shards_unlocked()

    def _list_shards_unlocked(self) -> tuple[ShardInfo, ...]:
        # The file lock guarantees one live controller, and every durable
        # mutation goes through this instance's methods, each of which drops
        # the cache. Boot reconciliation calling list_shards per anchor was
        # O(anchors x shards) in stat syscalls - twenty minutes and growing.
        generation = self._listing_generation()
        if (
            self._listing_cache is not None
            and generation is not None
            and generation == self._listing_cache_key
        ):
            return self._listing_cache
        shards: list[ShardInfo] = []
        for path in self._shards.iterdir():
            if not path.is_dir() or not _SHARD_DIRECTORY.fullmatch(path.name):
                continue
            if not (path / "COMMITTED").is_file():
                continue
            manifest, state = self._read_components(path, allow_tombstoned=True)
            if state.tombstoned:
                continue
            shards.append(_info_from_components(path, manifest, state))
        shards.sort(key=lambda shard: (shard.created_ns, shard.shard_id))
        self._listing_cache = tuple(shards)
        self._listing_cache_key = generation
        return self._listing_cache

    def get_info(self, shard_id: str) -> ShardInfo:
        logical_id = _validate_shard_id(shard_id)
        with self._exclusive_lock():
            return self._get_info_unlocked(logical_id)

    def _get_info_unlocked(self, shard_id: str) -> ShardInfo:
        path = self._path_for(shard_id)
        if not path.is_dir() or not (path / "COMMITTED").is_file():
            raise ShardNotFoundError(shard_id)
        return self._read_info(path, expected_id=shard_id)

    def open_shard(
        self, shard_id: str, *, expected_generation_id: str | None = None
    ) -> ReplayShard:
        """Open every payload as a read-only NumPy memory map.

        Pass ``expected_generation_id`` when consuming a prior catalog record;
        deletion and recreation of the logical shard id then fails closed.
        """

        logical_id = _validate_shard_id(shard_id)
        expected = (
            None
            if expected_generation_id is None
            else _validate_generation_id(expected_generation_id)
        )
        with self._exclusive_lock():
            return self._open_shard_unlocked(
                logical_id, expected_generation_id=expected
            )

    def open_sample(self, sample: ShardInfo) -> ReplayShard:
        """Generation-validated consumption path for ``sample_shards`` output."""

        if not isinstance(sample, ShardInfo):
            raise TypeError("sample must be ShardInfo")
        return self.open_shard(
            sample.shard_id, expected_generation_id=sample.generation_id
        )

    @contextmanager
    def pin_samples(
        self,
        samples: Sequence[ShardInfo],
    ) -> Iterator[tuple[ShardInfo, ...]]:
        """Keep exact sampled generations visible through one evidence boundary.

        Pin admission and retention both run under the replay mutation lock, so
        either every requested generation is pinned or admission fails before
        the caller consumes it.  Pins do not protect data permanently and do
        not alter retention metadata; the next retention pass may evict a
        generation immediately after the context exits.
        """

        requested = tuple(samples)
        if not requested:
            raise ValueError("samples must contain at least one ShardInfo")
        current: list[ShardInfo] = []
        keys: set[tuple[str, str]] = set()
        with self._exclusive_lock():
            for sample in requested:
                path, manifest, state = self._resolve_reference_unlocked(sample)
                info = _info_from_components(path, manifest, state)
                if info.manifest_sha256 != sample.manifest_sha256:
                    raise StaleShardError(
                        f"shard {sample.shard_id!r} manifest changed while pinning"
                    )
                current.append(info)
                keys.add((info.shard_id, info.generation_id))
            for key in keys:
                self._generation_pins[key] = self._generation_pins.get(key, 0) + 1
        try:
            yield tuple(current)
        finally:
            # Retention holds this same re-entrant thread lock for its complete
            # tombstone transaction.  Releasing before it acquires the lock is
            # safe; releasing afterward waits until that pass has observed the
            # pin and skipped the generation.
            with self._thread_lock:
                for key in keys:
                    count = self._generation_pins.get(key)
                    if count is None or count <= 0:
                        raise ReplayError(
                            "replay generation pin ownership was lost before release"
                        )
                    if count == 1:
                        del self._generation_pins[key]
                    else:
                        self._generation_pins[key] = count - 1

    def _open_shard_unlocked(
        self, shard_id: str, *, expected_generation_id: str | None = None
    ) -> ReplayShard:
        path = self._path_for(shard_id)
        manifest, state = self._read_components(path, expected_id=shard_id)
        if (
            expected_generation_id is not None
            and manifest.generation_id != expected_generation_id
        ):
            raise StaleShardError(
                f"shard {shard_id!r} generation changed from "
                f"{expected_generation_id!r} to {manifest.generation_id!r}"
            )
        descriptors = dict(manifest.arrays)
        overlap = descriptors.keys() & state.stamps.keys()
        if overlap:
            raise CorruptShardError(
                f"stamped arrays shadow immutable arrays in {shard_id!r}: {sorted(overlap)!r}"
            )
        descriptors.update(state.stamps)
        arrays: dict[str, np.ndarray] = {}
        verified_now: list[tuple[tuple[str, str, str], tuple[int, int]]] = []
        try:
            for name, descriptor in descriptors.items():
                array_path = path / descriptor.file
                _check_file_size(array_path, descriptor, shard_id, name)
                try:
                    stat = array_path.stat()
                except OSError as exc:
                    raise CorruptShardError(
                        f"cannot stat array {name!r} in shard {shard_id!r}"
                    ) from exc
                cache_key = (shard_id, name, descriptor.sha256)
                identity = (stat.st_size, stat.st_mtime_ns)
                if self._verified_payloads.get(cache_key) != identity:
                    _check_file_digest(array_path, descriptor, shard_id, name)
                    verified_now.append((cache_key, identity))
                array = np.load(array_path, mmap_mode="r", allow_pickle=False)
                if (
                    array.dtype.str != descriptor.dtype
                    or array.shape != descriptor.shape
                ):
                    raise CorruptShardError(
                        f"array header mismatch for {name!r} in shard {shard_id!r}"
                    )
                arrays[name] = array
        except BaseException as exc:
            for opened_array in arrays.values():
                memory_map = getattr(opened_array, "_mmap", None)
                if memory_map is not None:
                    memory_map.close()
            if isinstance(exc, CorruptShardError):
                raise
            if not isinstance(exc, (OSError, ValueError, EOFError)):
                raise
            raise CorruptShardError(
                f"cannot mmap array {name!r} in shard {shard_id!r}"
            ) from exc
        self._verified_payloads.update(verified_now)
        return ReplayShard(
            info=_info_from_components(path, manifest, state),
            arrays=MappingProxyType(arrays),
        )

    def stamp_array(self, shard: ShardInfo, name: str, values: np.ndarray) -> ShardInfo:
        """Atomically attach one learner-produced feature array.

        Stamps are additive and immutable.  Publishing the sidecar state makes
        the already-durable array visible in one atomic metadata replacement.
        A killed stamper can leave an unreferenced file but cannot damage the
        shard or replace an existing stamp.
        """

        array_name = _validate_array_name(name)
        with self._exclusive_lock():
            path, expected_manifest, _ = self._resolve_reference_unlocked(shard)
        array = _validate_one_array(values, expected_steps=expected_manifest.step_count)
        pending = self._staging / f"stamp-{uuid.uuid4().hex}.partial"
        final_name = f"stamp-{uuid.uuid4().hex}.npy"
        final_path = path / final_name
        try:
            descriptor = _write_array(pending, final_name, array)
            _fsync_directory(self._staging)
            with self._exclusive_lock():
                path, manifest, state = self._resolve_reference_unlocked(shard)
                if array_name in manifest.arrays or array_name in state.stamps:
                    raise InvalidShardError(f"array already exists: {array_name!r}")
                os.replace(pending, final_path)
                _fsync_directory(path)
                _fsync_directory(self._staging)
                stamps = dict(state.stamps)
                stamps[array_name] = descriptor
                new_state = _State(
                    revision=state.revision + 1,
                    tombstoned=state.tombstoned,
                    retention=state.retention,
                    training=state.training,
                    stamps=MappingProxyType(stamps),
                )
                self._replace_state(path, new_state)
                return _info_from_components(path, manifest, new_state)
        finally:
            if pending.exists():
                pending.unlink()
            # A file published before a failed state update is intentionally
            # left as an unreferenced recovery artifact, never visible payload.

    def protect(self, shard: ShardInfo, reason: ProtectionReason | str) -> ShardInfo:
        """Monotonically add a retention reason to a shard.

        Seed and eval protection come from immutable provenance.  Verdict,
        frontier, and evidence facts can only move from false to true; an
        append-only ledger citation therefore cannot later be unprotected.
        """

        try:
            parsed_reason = ProtectionReason(reason)
        except ValueError as exc:
            raise ValueError(f"unknown protection reason: {reason!r}") from exc
        with self._exclusive_lock():
            path, manifest, state = self._resolve_reference_unlocked(shard)
            if parsed_reason == ProtectionReason.SEED_SESSION:
                if manifest.episode_meta.source != "director_seed":
                    raise ValueError(
                        "seed protection requires director_seed provenance"
                    )
                return _info_from_components(path, manifest, state)
            if parsed_reason == ProtectionReason.EVAL:
                if manifest.episode_meta.source != "eval":
                    raise ValueError("eval protection requires eval provenance")
                return _info_from_components(path, manifest, state)
            retention = RetentionFlags(
                has_verdict=state.retention.has_verdict
                or parsed_reason == ProtectionReason.VERDICT,
                frontier_archive=state.retention.frontier_archive
                or parsed_reason == ProtectionReason.FRONTIER_ARCHIVE,
                evidence_cited=state.retention.evidence_cited
                or parsed_reason == ProtectionReason.EVIDENCE_CITATION,
            )
            if retention == state.retention:
                return _info_from_components(path, manifest, state)
            new_state = _State(
                revision=state.revision + 1,
                tombstoned=state.tombstoned,
                retention=retention,
                training=state.training,
                stamps=state.stamps,
            )
            self._replace_state(path, new_state)
            return _info_from_components(path, manifest, new_state)

    def update_training_signals(
        self,
        shard: ShardInfo,
        *,
        verified: bool | None = None,
        td_error: float | None = None,
    ) -> ShardInfo:
        """Atomically replace learner sampling signals for one shard."""

        with self._exclusive_lock():
            path, manifest, state = self._resolve_reference_unlocked(shard)
            new_signals = TrainingSignals(
                verified=state.training.verified if verified is None else verified,
                td_error=state.training.td_error if td_error is None else td_error,
            )
            if new_signals == state.training:
                return _info_from_components(path, manifest, state)
            new_state = _State(
                revision=state.revision + 1,
                tombstoned=state.tombstoned,
                retention=state.retention,
                training=new_signals,
                stamps=state.stamps,
            )
            self._replace_state(path, new_state)
            return _info_from_components(path, manifest, new_state)

    def training_distribution(
        self,
        weights: SamplingWeights | None = None,
        *,
        now_ns: int | None = None,
    ) -> TrainingDistribution:
        return make_training_distribution(
            self.list_shards(),
            weights if weights is not None else SamplingWeights(),
            now_ns=now_ns,
        )

    def sample_shards(
        self,
        count: int,
        weights: SamplingWeights | None = None,
        *,
        rng: np.random.Generator | None = None,
        replace: bool = True,
        now_ns: int | None = None,
    ) -> tuple[ShardInfo, ...]:
        """Sample catalog records; consume them with :meth:`open_sample`."""

        return self.training_distribution(weights, now_ns=now_ns).draw(
            count, rng=rng, replace=replace
        )

    def enforce_retention(self, policy: RetentionPolicy) -> RetentionResult:
        """Logically evict policy-selected shards, then remove their files.

        The tombstone is durable before physical cleanup.  An open Windows mmap
        may delay rename or deletion, but the shard is immediately absent from
        catalogs, sampling, and new opens.  Call :meth:`retry_deferred_cleanup`
        after readers close to reclaim any remaining files.
        """

        if not isinstance(policy, RetentionPolicy):
            raise TypeError("policy must be RetentionPolicy")
        evicted: list[str] = []
        trash_paths: list[Path] = []
        pending_paths: list[Path] = []
        skipped: list[str] = []
        with self._exclusive_lock():
            # Retention is the storage auditor: its scan must re-read real
            # components, never a cached listing, or on-disk corruption goes
            # unnoticed until sampling.
            self._listing_cache = None
            self._listing_cache_key = None
            plan = policy.plan(self._list_shards_unlocked())
            for shard in plan.delete:
                if self._generation_pins.get(
                    (shard.shard_id, shard.generation_id), 0
                ):
                    skipped.append(shard.shard_id)
                    continue
                manifest, state = self._read_components(
                    shard.path, expected_id=shard.shard_id
                )
                if manifest.generation_id != shard.generation_id:
                    skipped.append(shard.shard_id)
                    continue
                tombstoned = _State(
                    revision=state.revision + 1,
                    tombstoned=True,
                    retention=state.retention,
                    training=state.training,
                    stamps=state.stamps,
                )
                self._replace_state(shard.path, tombstoned)
                evicted.append(shard.shard_id)
                target = self._trash / f"{shard.path.name}-{uuid.uuid4().hex}"
                try:
                    os.rename(shard.path, target)
                    self._bump_listing_generation()
                except OSError:
                    pending_paths.append(shard.path)
                else:
                    trash_paths.append(target)
            _fsync_directory(self._shards)
            _fsync_directory(self._trash)

        pending_paths.extend(_remove_directories(trash_paths))
        return RetentionResult(
            plan=plan,
            evicted=tuple(evicted),
            skipped=tuple(skipped),
            cleanup_pending=tuple(sorted(set(pending_paths))),
        )

    def retry_deferred_cleanup(self) -> tuple[Path, ...]:
        """Retry cleanup only for valid, durably tombstoned shard directories.

        This intentionally does not reap ``.staging``: without a collector
        lease, a slow live write and a crashed write are indistinguishable.
        """

        trash_paths: list[Path] = []
        pending_paths: list[Path] = []
        with self._exclusive_lock():
            for path in self._shards.iterdir():
                if not path.is_dir() or not _SHARD_DIRECTORY.fullmatch(path.name):
                    continue
                if not (path / "COMMITTED").is_file():
                    continue
                try:
                    manifest, state = self._read_components(path, allow_tombstoned=True)
                except ReplayError:
                    continue
                if not state.tombstoned:
                    continue
                target = self._trash / f"{path.name}-{uuid.uuid4().hex}"
                try:
                    os.rename(path, target)
                    self._bump_listing_generation()
                except OSError:
                    pending_paths.append(path)
                else:
                    trash_paths.append(target)

            for path in self._trash.iterdir():
                match = _TRASH_DIRECTORY.fullmatch(path.name)
                if not path.is_dir() or match is None:
                    continue
                try:
                    manifest, state = self._read_components(
                        path,
                        allow_tombstoned=True,
                        validate_location=False,
                    )
                except ReplayError:
                    continue
                if not state.tombstoned or _shard_digest(
                    manifest.shard_id
                ) != match.group(1):
                    continue
                trash_paths.append(path)
            _fsync_directory(self._shards)
            _fsync_directory(self._trash)

        pending_paths.extend(_remove_directories(set(trash_paths)))
        return tuple(sorted(set(pending_paths)))

    def _path_for(self, shard_id: str) -> Path:
        return self._shards / f"{_shard_digest(shard_id)}.shard"

    def _resolve_reference_unlocked(
        self, shard: ShardInfo
    ) -> tuple[Path, _Manifest, _State]:
        if not isinstance(shard, ShardInfo):
            raise TypeError("shard must be ShardInfo")
        shard_id = _validate_shard_id(shard.shard_id)
        generation_id = _validate_generation_id(shard.generation_id)
        path = self._path_for(shard_id)
        manifest, state = self._read_components(path, expected_id=shard_id)
        if manifest.generation_id != generation_id:
            raise StaleShardError(
                f"shard {shard_id!r} generation changed from "
                f"{generation_id!r} to {manifest.generation_id!r}"
            )
        return path, manifest, state

    def _read_info(self, path: Path, *, expected_id: str | None = None) -> ShardInfo:
        manifest, state = self._read_components(path, expected_id=expected_id)
        return _info_from_components(path, manifest, state)

    def _read_components(
        self,
        path: Path,
        *,
        expected_id: str | None = None,
        allow_tombstoned: bool = False,
        validate_location: bool = True,
    ) -> tuple[_Manifest, _State]:
        if not path.is_dir() or not (path / "COMMITTED").is_file():
            raise ShardNotFoundError(expected_id or path.name)
        try:
            manifest_stat = (path / "manifest.json").stat()
            state_stat = (path / "state.json").stat()
        except OSError as exc:
            raise CorruptShardError(f"cannot stat components in {path}") from exc
        manifest_identity = (manifest_stat.st_size, manifest_stat.st_mtime_ns)
        state_identity = (state_stat.st_size, state_stat.st_mtime_ns)
        cached = self._component_cache.get(path.name)
        if cached is not None and cached[0] == manifest_identity:
            manifest = cached[1]
            state = (
                cached[3]
                if cached[2] == state_identity
                else _read_state(path / "state.json", manifest.step_count)
            )
        else:
            manifest = _read_manifest(path)
            state = _read_state(path / "state.json", manifest.step_count)
        self._component_cache[path.name] = (
            manifest_identity,
            manifest,
            state_identity,
            state,
        )
        if expected_id is not None and manifest.shard_id != expected_id:
            raise CorruptShardError(
                f"shard id mismatch: expected {expected_id!r}, got {manifest.shard_id!r}"
            )
        expected_directory = f"{_shard_digest(manifest.shard_id)}.shard"
        if validate_location and path.name != expected_directory:
            raise CorruptShardError(
                f"shard is stored under the wrong directory: {path.name!r}"
            )
        if state.tombstoned and not allow_tombstoned:
            raise ShardNotFoundError(expected_id or manifest.shard_id)
        overlap = manifest.arrays.keys() & state.stamps.keys()
        if overlap:
            raise CorruptShardError(
                f"stamp names shadow immutable arrays: {sorted(overlap)!r}"
            )
        for name, descriptor in {**manifest.arrays, **state.stamps}.items():
            _check_file_size(
                path / descriptor.file, descriptor, manifest.shard_id, name
            )
        return manifest, state

    def _replace_state(self, path: Path, state: _State) -> None:
        temporary = path / f".state-{uuid.uuid4().hex}.tmp"
        try:
            _write_new_file(temporary, _json_bytes(state.to_json()))
            os.replace(temporary, path / "state.json")
            self._bump_listing_generation()
            _fsync_directory(path)
        finally:
            if temporary.exists():
                temporary.unlink()

    @contextmanager
    def _exclusive_lock(self) -> Iterator[None]:
        with self._thread_lock:
            with self._lock_path.open("r+b", buffering=0) as lock_file:
                if os.name == "nt":
                    import msvcrt

                    _acquire_windows_file_lock(lock_file)
                    try:
                        yield
                    finally:
                        lock_file.seek(0)
                        msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
                    try:
                        yield
                    finally:
                        fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def make_training_distribution(
    shards: Sequence[ShardInfo],
    weights: SamplingWeights | None = None,
    *,
    now_ns: int | None = None,
) -> TrainingDistribution:
    """Build the normalized four-component distribution documented above."""

    configured = weights if weights is not None else SamplingWeights()
    if not isinstance(configured, SamplingWeights):
        raise TypeError("weights must be SamplingWeights")
    ordered = tuple(
        sorted(shards, key=lambda shard: (shard.created_ns, shard.shard_id))
    )
    if not ordered:
        raise ValueError("cannot build a distribution for an empty replay")
    ids = [shard.shard_id for shard in ordered]
    if len(ids) != len(set(ids)):
        raise ValueError("distribution contains duplicate shard identifiers")
    if any(shard.tombstoned for shard in ordered):
        raise ValueError("tombstoned shards cannot enter a training distribution")
    timestamp = time.time_ns() if now_ns is None else _validate_created_ns(now_ns)
    count = len(ordered)
    components: list[tuple[float, np.ndarray]] = [
        (configured.uniform, np.full(count, 1.0 / count, dtype=np.float64))
    ]

    if configured.recent > 0.0:
        components.append(
            (
                configured.recent,
                _recent_component(
                    ordered, timestamp, configured.recent_half_life_seconds
                ),
            )
        )

    verified_count = sum(shard.training.verified for shard in ordered)
    if configured.verified > 0.0 and verified_count:
        verified = np.asarray(
            [
                1.0 / verified_count if shard.training.verified else 0.0
                for shard in ordered
            ],
            dtype=np.float64,
        )
        components.append((configured.verified, verified))

    maximum_td = max(shard.training.td_error for shard in ordered)
    if configured.high_td > 0.0 and maximum_td > 0.0:
        scaled_td = np.asarray(
            [shard.training.td_error / maximum_td for shard in ordered],
            dtype=np.float64,
        )
        scaled_td /= math.fsum(float(value) for value in scaled_td)
        components.append((configured.high_td, scaled_td))

    weight_scale = max(weight for weight, _ in components)
    scaled_weights = [weight / weight_scale for weight, _ in components]
    if any(
        weight > 0.0 and scaled_weight == 0.0
        for scaled_weight, (weight, _) in zip(scaled_weights, components)
    ):
        raise ReplayError("sampling mixture weights exceed float64 dynamic range")
    active_mass = math.fsum(scaled_weights)
    probability = np.zeros(count, dtype=np.float64)
    for scaled_weight, (_, component) in zip(scaled_weights, components):
        probability += scaled_weight * component
    probability /= active_mass
    final_mass = math.fsum(float(value) for value in probability)
    if (
        not math.isfinite(final_mass)
        or final_mass <= 0.0
        or not np.isfinite(probability).all()
        or np.any(probability <= 0.0)
    ):
        raise ReplayError("training probabilities must be finite and positive")
    probability /= final_mass
    if not np.isfinite(probability).all():
        raise ReplayError(
            "normalizing training probabilities produced nonfinite values"
        )
    return TrainingDistribution(
        shards=ordered,
        probabilities=tuple(float(value) for value in probability),
    )


def _recent_component(
    shards: Sequence[ShardInfo], now_ns: int, half_life_seconds: float
) -> np.ndarray:
    ages = [max(0, now_ns - shard.created_ns) for shard in shards]
    youngest = min(ages)
    log_scale = (
        math.log(math.log(2.0))
        - math.log(1_000_000_000.0)
        - math.log(half_life_seconds)
    )
    log_exponent_cap = math.log(745.0)
    scores: list[float] = []
    for age in ages:
        relative_age = age - youngest
        if relative_age == 0:
            scores.append(1.0)
            continue
        log_exponent = math.log(relative_age) + log_scale
        if log_exponent >= log_exponent_cap:
            exponent = 745.0
        elif log_exponent <= -745.0:
            exponent = 0.0
        else:
            exponent = math.exp(log_exponent)
        scores.append(math.exp(-exponent))
    component = np.asarray(scores, dtype=np.float64)
    component /= math.fsum(scores)
    return component


def _validate_provenance(
    value: EpisodeMeta | Mapping[str, object],
) -> EpisodeMeta:
    try:
        return EpisodeMeta.model_validate(value)
    except (ValidationError, TypeError, ValueError) as exc:
        raise ProvenanceError(
            "replay ingest requires valid EpisodeMeta with internal provenance"
        ) from exc


def _validate_shard_id(value: str) -> str:
    if not isinstance(value, str):
        raise TypeError("shard_id must be a string")
    if not value or value.strip() != value or "\x00" in value:
        raise InvalidShardError("shard_id must be nonblank and unpadded")
    return value


def _validate_optional_goal_id(value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError("goal_id must be a string or None")
    if not value or value.strip() != value or "\x00" in value:
        raise InvalidShardError("goal_id must be nonblank and unpadded")
    return value


def _validate_created_ns(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("created_ns must be a nonnegative integer")
    return value


def _validate_generation_id(value: str) -> str:
    if not isinstance(value, str) or not _GENERATION_ID.fullmatch(value):
        raise ValueError("generation_id must be 32 lowercase hexadecimal characters")
    return value


def _validate_array_name(value: str) -> str:
    if not isinstance(value, str) or not _ARRAY_NAME.fullmatch(value):
        raise InvalidShardError(
            "array names must start with a letter and contain only letters, digits, '.', '-', '_'"
        )
    return value


def _validate_one_array(
    value: np.ndarray, *, expected_steps: int | None = None
) -> np.ndarray:
    if not isinstance(value, np.ndarray):
        raise InvalidShardError("replay values must be NumPy arrays")
    if value.ndim < 1:
        raise InvalidShardError("replay arrays must have a leading step dimension")
    if expected_steps is not None and value.shape[0] != expected_steps:
        raise InvalidShardError(
            f"array has {value.shape[0]} steps; expected {expected_steps}"
        )
    if value.dtype.hasobject or value.dtype.kind not in "biuf":
        raise InvalidShardError(
            "replay arrays must have non-object real numeric dtypes"
        )
    return value


def _validate_arrays(
    arrays: Mapping[str, np.ndarray], maximum_steps: int
) -> tuple[dict[str, np.ndarray], int]:
    if not isinstance(arrays, Mapping) or not arrays:
        raise InvalidShardError("arrays must be a nonempty mapping")
    validated: dict[str, np.ndarray] = {}
    step_count: int | None = None
    for raw_name, raw_array in arrays.items():
        name = _validate_array_name(raw_name)
        array = _validate_one_array(raw_array)
        if step_count is None:
            step_count = int(array.shape[0])
            if step_count <= 0:
                raise InvalidShardError("shards must contain at least one step")
            if step_count > maximum_steps:
                raise InvalidShardError(
                    f"shard has {step_count} steps; maximum is {maximum_steps}"
                )
        elif array.shape[0] != step_count:
            raise InvalidShardError("all replay arrays must have equal step counts")
        validated[name] = array
    assert step_count is not None
    return validated, step_count


def _shard_digest(shard_id: str) -> str:
    return hashlib.sha256(shard_id.encode("utf-8")).hexdigest()


def _json_bytes(value: object) -> bytes:
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        + "\n"
    ).encode("utf-8")


def _write_new_file(path: Path, payload: bytes) -> None:
    with path.open("xb") as file:
        file.write(payload)
        file.flush()
        os.fsync(file.fileno())


def _write_array(path: Path, final_name: str, array: np.ndarray) -> _ArrayDescriptor:
    contiguous = np.ascontiguousarray(array)
    with path.open("xb") as file:
        np.lib.format.write_array(file, contiguous, allow_pickle=False)
        file.flush()
        os.fsync(file.fileno())
    return _ArrayDescriptor(
        file=final_name,
        dtype=contiguous.dtype.str,
        shape=tuple(int(size) for size in contiguous.shape),
        nbytes=int(contiguous.nbytes),
        file_size=path.stat().st_size,
        sha256=_sha256_file(path),
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fsync_directory(path: Path) -> None:
    if os.name == "nt":
        return
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _acquire_windows_file_lock(lock_file: Any) -> None:
    """Acquire the Windows byte lock, retrying until it is actually available."""

    import msvcrt

    retryable = {errno.EACCES, errno.EAGAIN, errno.EDEADLK, errno.EPERM}
    while True:
        lock_file.seek(0)
        try:
            msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
            return
        except OSError as exc:
            if exc.errno not in retryable:
                raise
            time.sleep(_WINDOWS_LOCK_RETRY_SECONDS)


def _remove_directories(paths: Sequence[Path] | set[Path]) -> list[Path]:
    pending: list[Path] = []
    for path in paths:
        try:
            shutil.rmtree(path)
        except FileNotFoundError:
            continue
        except OSError:
            pending.append(path)
    return pending


def _read_manifest(path: Path) -> _Manifest:
    try:
        manifest_bytes = (path / "manifest.json").read_bytes()
        expected_digest = (path / "COMMITTED").read_text(encoding="ascii").strip()
    except (OSError, UnicodeError) as exc:
        raise CorruptShardError(f"cannot read committed manifest in {path}") from exc
    actual_digest = hashlib.sha256(manifest_bytes).hexdigest()
    if not expected_digest or not hmac.compare_digest(actual_digest, expected_digest):
        raise CorruptShardError(f"manifest integrity check failed in {path}")
    payload = _decode_json_object(manifest_bytes, "manifest", path)
    _require_exact_keys(
        payload,
        {
            "schema_version",
            "shard_id",
            "generation_id",
            "created_ns",
            "step_count",
            "episode_meta",
            "goal_id",
            "arrays",
        },
        "manifest",
        path,
    )
    if payload["schema_version"] != _MANIFEST_VERSION:
        raise CorruptShardError(f"unsupported manifest version in {path}")
    try:
        shard_id = _validate_shard_id(payload["shard_id"])
        generation_id = _validate_generation_id(payload["generation_id"])
        created_ns = _validate_created_ns(payload["created_ns"])
    except (TypeError, ValueError) as exc:
        raise CorruptShardError(f"invalid manifest identity in {path}") from exc
    step_count = payload["step_count"]
    if (
        isinstance(step_count, bool)
        or not isinstance(step_count, int)
        or step_count <= 0
    ):
        raise CorruptShardError(f"invalid step count in {path}")
    try:
        episode_meta = EpisodeMeta.model_validate(payload["episode_meta"])
    except (ValidationError, TypeError, ValueError) as exc:
        raise CorruptShardError(f"invalid EpisodeMeta provenance in {path}") from exc
    try:
        goal_id = _validate_optional_goal_id(payload["goal_id"])
    except (TypeError, ValueError) as exc:
        raise CorruptShardError(f"invalid goal_id provenance in {path}") from exc
    raw_arrays = payload["arrays"]
    if not isinstance(raw_arrays, dict) or not raw_arrays:
        raise CorruptShardError(f"manifest arrays must be a nonempty object in {path}")
    arrays = {
        _parse_array_name(name, path): _parse_descriptor(value, step_count, path)
        for name, value in raw_arrays.items()
    }
    return _Manifest(
        shard_id=shard_id,
        generation_id=generation_id,
        created_ns=created_ns,
        step_count=step_count,
        episode_meta=episode_meta,
        goal_id=goal_id,
        manifest_sha256=actual_digest,
        arrays=MappingProxyType(arrays),
    )


def _read_state(path: Path, step_count: int) -> _State:
    try:
        payload_bytes = path.read_bytes()
    except OSError as exc:
        raise CorruptShardError(f"cannot read shard state in {path.parent}") from exc
    payload = _decode_json_object(payload_bytes, "state", path.parent)
    _require_exact_keys(
        payload,
        {
            "schema_version",
            "revision",
            "tombstoned",
            "retention",
            "training",
            "stamps",
        },
        "state",
        path.parent,
    )
    if payload["schema_version"] != _STATE_VERSION:
        raise CorruptShardError(f"unsupported state version in {path.parent}")
    revision = payload["revision"]
    if isinstance(revision, bool) or not isinstance(revision, int) or revision < 0:
        raise CorruptShardError(f"invalid state revision in {path.parent}")
    tombstoned = payload["tombstoned"]
    if type(tombstoned) is not bool:
        raise CorruptShardError(f"invalid tombstone state in {path.parent}")
    retention_payload = payload["retention"]
    training_payload = payload["training"]
    if not isinstance(retention_payload, dict) or not isinstance(
        training_payload, dict
    ):
        raise CorruptShardError(f"invalid shard annotations in {path.parent}")
    _require_exact_keys(
        retention_payload,
        {"has_verdict", "frontier_archive", "evidence_cited"},
        "retention state",
        path.parent,
    )
    _require_exact_keys(
        training_payload,
        {"verified", "td_error"},
        "training state",
        path.parent,
    )
    try:
        retention = RetentionFlags(**retention_payload)
        training = TrainingSignals(**training_payload)
    except (TypeError, ValueError) as exc:
        raise CorruptShardError(f"invalid shard annotations in {path.parent}") from exc
    raw_stamps = payload["stamps"]
    if not isinstance(raw_stamps, dict):
        raise CorruptShardError(f"stamps must be an object in {path.parent}")
    stamps = {
        _parse_array_name(name, path.parent): _parse_descriptor(
            value, step_count, path.parent
        )
        for name, value in raw_stamps.items()
    }
    return _State(
        revision=revision,
        tombstoned=tombstoned,
        retention=retention,
        training=training,
        stamps=MappingProxyType(stamps),
    )


def _parse_array_name(value: object, path: Path) -> str:
    try:
        return _validate_array_name(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise CorruptShardError(f"invalid array name in {path}") from exc


def _parse_descriptor(value: object, step_count: int, path: Path) -> _ArrayDescriptor:
    if not isinstance(value, dict):
        raise CorruptShardError(f"array descriptor must be an object in {path}")
    _require_exact_keys(
        value,
        {"file", "dtype", "shape", "nbytes", "file_size", "sha256"},
        "array descriptor",
        path,
    )
    filename = value["file"]
    dtype_text = value["dtype"]
    raw_shape = value["shape"]
    nbytes = value["nbytes"]
    file_size = value["file_size"]
    sha256 = value["sha256"]
    if (
        not isinstance(filename, str)
        or Path(filename).name != filename
        or not filename.endswith(".npy")
    ):
        raise CorruptShardError(f"unsafe array filename in {path}")
    if not isinstance(dtype_text, str):
        raise CorruptShardError(f"invalid array dtype in {path}")
    try:
        dtype = np.dtype(dtype_text)
    except TypeError as exc:
        raise CorruptShardError(f"invalid array dtype in {path}") from exc
    if dtype.hasobject or dtype.kind not in "biuf" or dtype.str != dtype_text:
        raise CorruptShardError(f"unsupported array dtype in {path}")
    if (
        not isinstance(raw_shape, list)
        or not raw_shape
        or any(
            isinstance(size, bool) or not isinstance(size, int) or size < 0
            for size in raw_shape
        )
        or raw_shape[0] != step_count
    ):
        raise CorruptShardError(f"invalid array shape in {path}")
    shape = tuple(raw_shape)
    expected_nbytes = int(math.prod(shape) * dtype.itemsize)
    if (
        isinstance(nbytes, bool)
        or not isinstance(nbytes, int)
        or nbytes != expected_nbytes
        or isinstance(file_size, bool)
        or not isinstance(file_size, int)
        or file_size < nbytes
        or not isinstance(sha256, str)
        or re.fullmatch(r"[0-9a-f]{64}", sha256) is None
    ):
        raise CorruptShardError(f"invalid array sizes in {path}")
    return _ArrayDescriptor(
        file=filename,
        dtype=dtype_text,
        shape=shape,
        nbytes=nbytes,
        file_size=file_size,
        sha256=sha256,
    )


def _decode_json_object(payload: bytes, kind: str, path: Path) -> dict[str, Any]:
    try:
        value = json.loads(payload)
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise CorruptShardError(f"invalid {kind} JSON in {path}") from exc
    if not isinstance(value, dict):
        raise CorruptShardError(f"{kind} must be an object in {path}")
    return value


def _require_exact_keys(
    value: Mapping[str, object], expected: set[str], kind: str, path: Path
) -> None:
    if set(value) != expected:
        raise CorruptShardError(f"unexpected {kind} fields in {path}")


def _check_file_size(
    path: Path, descriptor: _ArrayDescriptor, shard_id: str, name: str
) -> None:
    try:
        actual = path.stat().st_size
    except OSError as exc:
        raise CorruptShardError(
            f"missing array {name!r} in shard {shard_id!r}"
        ) from exc
    if actual != descriptor.file_size:
        raise CorruptShardError(
            f"array size mismatch for {name!r} in shard {shard_id!r}"
        )


def _check_file_digest(
    path: Path, descriptor: _ArrayDescriptor, shard_id: str, name: str
) -> None:
    try:
        actual = _sha256_file(path)
    except OSError as exc:
        raise CorruptShardError(
            f"cannot hash array {name!r} in shard {shard_id!r}"
        ) from exc
    if not hmac.compare_digest(actual, descriptor.sha256):
        raise CorruptShardError(
            f"array digest mismatch for {name!r} in shard {shard_id!r}"
        )


def _info_from_components(path: Path, manifest: _Manifest, state: _State) -> ShardInfo:
    descriptors = {**manifest.arrays, **state.stamps}
    return ShardInfo(
        shard_id=manifest.shard_id,
        generation_id=manifest.generation_id,
        path=path,
        created_ns=manifest.created_ns,
        step_count=manifest.step_count,
        episode_meta=manifest.episode_meta,
        goal_id=manifest.goal_id,
        manifest_sha256=manifest.manifest_sha256,
        retention=state.retention,
        training=state.training,
        array_names=tuple(sorted(descriptors)),
        immutable_array_names=tuple(sorted(manifest.arrays)),
        size_bytes=sum(descriptor.file_size for descriptor in descriptors.values()),
        state_revision=state.revision,
        tombstoned=state.tombstoned,
    )


__all__ = [
    "CorruptShardError",
    "DEFAULT_CAPACITY_BYTES",
    "InvalidShardError",
    "ProtectionReason",
    "ProvenanceError",
    "ReplayError",
    "ReplayShard",
    "ReplayStore",
    "RetentionFlags",
    "RetentionPlan",
    "RetentionPolicy",
    "RetentionResult",
    "SHARD_STEPS",
    "SamplingWeights",
    "ShardInfo",
    "ShardNotFoundError",
    "StaleShardError",
    "TrainingDistribution",
    "TrainingSignals",
    "make_training_distribution",
]
