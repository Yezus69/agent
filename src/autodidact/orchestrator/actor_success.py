"""Runtime admission of durable actor and S1/S3 successes to self-imitation.

The collector intentionally cannot decide whether an episode succeeded, so its
immutable shards omit ``self_imitation_return``.  This service joins those
shards to a durable zero-flip achieved verdict, derives a second immutable
replay shard, and only then asks :class:`VerifiedActorSuccessHandoff` to mint a
learner-facing batch.

Publication is an outbox.  Callback delivery is at-least-once and carries a
stable replay-slice idempotency key; queue delivery remains pending until the
consumer calls :meth:`ActorSuccessAdmissionService.acknowledge`.  A restart
therefore recreates the same sealed batch from the same deterministic derived
shard without inventing a second replay generation.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
import hashlib
import json
import math
from pathlib import Path
from queue import Full, Queue
import sqlite3
from threading import Event, RLock, Thread
from typing import Iterator

import numpy as np
import torch

from autodidact.actor.imitation import (
    SELF_IMITATION_ACTION_ARRAY,
    SELF_IMITATION_GOAL_ARRAY,
    SELF_IMITATION_GOAL_ID_ARRAY,
    SELF_IMITATION_LATENT_ARRAY,
    SELF_IMITATION_RETURN_ARRAY,
    VerifiedSelfImitationBatch,
)
from autodidact.contracts import GoalSpec, Verdict
from autodidact.memory import Ledger, LedgerRecord, SeedSessionRecord
from autodidact.selfplay import (
    ActorSuccessReplayDeferred,
    FrontierArchive,
    VerifiedActorSuccessHandoff,
    VerifiedSuccessHandoff,
)
from autodidact.selfplay._ledger_receipts import require_receipt_source
from autodidact.worldmodel.replay import (
    ReplayStore,
    ProtectionReason,
    RetentionFlags,
    ShardInfo,
)
from autodidact.worldmodel.sequences import CONTINUE_ARRAY, IS_FIRST_ARRAY

ACTOR_SI_DERIVED_PREFIX = "actor-si:v1:"
SEED_SI_DERIVED_PREFIX = "seed-si:v1:"
ACTOR_SI_VERDICT_HASH_ARRAY = "actor_si_verdict_record_sha256"
ACTOR_SI_SOURCE_MANIFEST_ARRAY = "actor_si_source_manifest_sha256"
ACTOR_SI_VERDICT_SEQUENCE_ARRAY = "actor_si_verdict_sequence"
_ACTOR_SOURCES = frozenset({"actor", "hint_biased"})
_ELIGIBLE_SOURCES = _ACTOR_SOURCES | {"director_seed"}
_SOURCE_SI_ARRAYS = frozenset(
    {
        SELF_IMITATION_LATENT_ARRAY,
        SELF_IMITATION_GOAL_ARRAY,
        SELF_IMITATION_ACTION_ARRAY,
        SELF_IMITATION_GOAL_ID_ARRAY,
    }
)
_DERIVED_PROVENANCE_ARRAYS = frozenset(
    {
        ACTOR_SI_VERDICT_HASH_ARRAY,
        ACTOR_SI_SOURCE_MANIFEST_ARRAY,
        ACTOR_SI_VERDICT_SEQUENCE_ARRAY,
    }
)
_STATE_SCHEMA_VERSION = 1


class ActorSuccessAdmissionError(RuntimeError):
    """Durable actor-success material could not be admitted safely."""


class ActorSuccessAdmissionFailed(ActorSuccessAdmissionError):
    """The background admission loop terminated on a fail-closed error."""

    def __init__(self, cause: BaseException) -> None:
        super().__init__(f"actor-success admission failed: {cause}")
        self.cause = cause


class SelfImitationDelivery(str, Enum):
    """Explicit acknowledgement decision returned by an outbox consumer."""

    APPLIED = "applied"
    DEFERRED = "deferred"


@dataclass(frozen=True, slots=True)
class ActorSuccessScanResult:
    scanned_verdicts: int
    eligible_verdicts: int
    derived_shards_created: int
    callback_publications: int
    queue_publications: int
    pending_admissions: int
    acknowledged_admissions: int
    deferred_publications: int = 0
    deferred_episode_snapshots: int = 0


@dataclass(frozen=True, slots=True)
class ActorSuccessAdmissionSnapshot:
    pending_admissions: int
    acknowledged_admissions: int
    queued_admissions: int
    running: bool
    stopped: bool
    failed: bool


@dataclass(frozen=True, slots=True)
class _AdmissionIdentity:
    admission_id: str
    verdict_record_hash: str
    source_shard_id: str
    source_generation_id: str
    source_manifest_sha256: str
    derived_shard_id: str
    derived_generation_id: str
    derived_manifest_sha256: str


class _AdmissionState:
    """Small FULL/WAL durable outbox keyed by immutable replay identities."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser().resolve(strict=False)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = RLock()
        self._connection = sqlite3.connect(
            self.path,
            timeout=30.0,
            isolation_level=None,
            check_same_thread=False,
        )
        self._connection.row_factory = sqlite3.Row
        try:
            self._connection.execute("PRAGMA journal_mode = WAL")
            self._connection.execute("PRAGMA synchronous = FULL")
            self._connection.execute("PRAGMA busy_timeout = 30000")
            self._initialize()
        except BaseException:
            self._connection.close()
            raise

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._connection.execute("BEGIN IMMEDIATE")
            try:
                yield self._connection
            except BaseException:
                if self._connection.in_transaction:
                    self._connection.execute("ROLLBACK")
                raise
            else:
                self._connection.execute("COMMIT")

    def _initialize(self) -> None:
        with self._transaction() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS actor_success_metadata(
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                ) WITHOUT ROWID
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS actor_success_admissions(
                    admission_id TEXT PRIMARY KEY,
                    verdict_record_hash TEXT NOT NULL,
                    source_shard_id TEXT NOT NULL,
                    source_generation_id TEXT NOT NULL,
                    source_manifest_sha256 TEXT NOT NULL,
                    derived_shard_id TEXT NOT NULL UNIQUE,
                    derived_generation_id TEXT NOT NULL,
                    derived_manifest_sha256 TEXT NOT NULL,
                    status TEXT NOT NULL CHECK(status IN ('pending', 'acknowledged'))
                ) WITHOUT ROWID
                """
            )
            row = connection.execute(
                "SELECT value FROM actor_success_metadata WHERE key = 'schema_version'"
            ).fetchone()
            if row is None:
                connection.execute(
                    "INSERT INTO actor_success_metadata(key, value) VALUES (?, ?)",
                    ("schema_version", str(_STATE_SCHEMA_VERSION)),
                )
            elif row["value"] != str(_STATE_SCHEMA_VERSION):
                raise ActorSuccessAdmissionError(
                    "unsupported actor-success admission state schema"
                )

    def ensure_pending(self, identity: _AdmissionIdentity) -> str:
        values = (
            identity.admission_id,
            identity.verdict_record_hash,
            identity.source_shard_id,
            identity.source_generation_id,
            identity.source_manifest_sha256,
            identity.derived_shard_id,
            identity.derived_generation_id,
            identity.derived_manifest_sha256,
        )
        with self._transaction() as connection:
            connection.execute(
                """
                INSERT OR IGNORE INTO actor_success_admissions(
                    admission_id, verdict_record_hash, source_shard_id,
                    source_generation_id, source_manifest_sha256,
                    derived_shard_id, derived_generation_id,
                    derived_manifest_sha256, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'pending')
                """,
                values,
            )
            row = connection.execute(
                "SELECT * FROM actor_success_admissions WHERE admission_id = ?",
                (identity.admission_id,),
            ).fetchone()
            assert row is not None
            stored = tuple(
                str(row[name])
                for name in (
                    "admission_id",
                    "verdict_record_hash",
                    "source_shard_id",
                    "source_generation_id",
                    "source_manifest_sha256",
                    "derived_shard_id",
                    "derived_generation_id",
                    "derived_manifest_sha256",
                )
            )
            if stored != values:
                raise ActorSuccessAdmissionError(
                    "durable admission identity conflicts with replay evidence"
                )
            return str(row["status"])

    def status_for_derived(self, info: ShardInfo) -> tuple[str, str]:
        with self._lock:
            row = self._connection.execute(
                """
                SELECT admission_id, derived_generation_id,
                       derived_manifest_sha256, status
                FROM actor_success_admissions
                WHERE derived_shard_id = ?
                """,
                (info.shard_id,),
            ).fetchone()
        if row is None:
            raise ActorSuccessAdmissionError(
                "self-imitation batch has no durable admission outbox row"
            )
        if (
            row["derived_generation_id"] != info.generation_id
            or row["derived_manifest_sha256"] != info.manifest_sha256
        ):
            raise ActorSuccessAdmissionError(
                "self-imitation batch replay identity changed after admission"
            )
        return str(row["admission_id"]), str(row["status"])

    def acknowledge(self, admission_id: str) -> bool:
        with self._transaction() as connection:
            row = connection.execute(
                "SELECT status FROM actor_success_admissions WHERE admission_id = ?",
                (admission_id,),
            ).fetchone()
            if row is None:
                raise ActorSuccessAdmissionError("unknown actor-success admission")
            if row["status"] == "acknowledged":
                return False
            connection.execute(
                """
                UPDATE actor_success_admissions
                SET status = 'acknowledged'
                WHERE admission_id = ? AND status = 'pending'
                """,
                (admission_id,),
            )
            return True

    def counts(self) -> tuple[int, int]:
        with self._lock:
            rows = self._connection.execute(
                """
                SELECT status, COUNT(*) AS count
                FROM actor_success_admissions
                GROUP BY status
                """
            ).fetchall()
        counts = {str(row["status"]): int(row["count"]) for row in rows}
        return counts.get("pending", 0), counts.get("acknowledged", 0)

    def integrity_check(self) -> None:
        with self._lock:
            result = self._connection.execute("PRAGMA integrity_check").fetchone()[0]
        if result != "ok":
            raise ActorSuccessAdmissionError(
                f"actor-success state integrity check failed: {result}"
            )

    def close(self) -> None:
        with self._lock:
            self._connection.close()


class ActorSuccessAdmissionService:
    """Continuously turn verified actor/S1/S3 replay into sealed SI batches.

    When ``publish`` is supplied, ``None`` or
    :attr:`SelfImitationDelivery.APPLIED` acknowledges the durable outbox row;
    :attr:`SelfImitationDelivery.DEFERRED` keeps it pending without failing the
    service.  ``consumer_ready`` can suppress batch materialization while a
    collapse latch is active.  Callbacks must use
    :func:`actor_success_batch_idempotency_key` because a process crash after
    their side effect but before the acknowledgement can cause a safe retry.

    With no callback, use :meth:`get` and :meth:`acknowledge`.  An unacknowledged
    queue item is reconstructed after restart from the same derived replay
    generation and manifest.
    """

    def __init__(
        self,
        ledger: object,
        archive: FrontierArchive,
        replay: ReplayStore,
        *,
        state_path: str | Path,
        publish: Callable[[VerifiedSelfImitationBatch], object] | None = None,
        consumer_ready: Callable[[], bool] | None = None,
        queue_capacity: int = 64,
        device: torch.device | str | None = None,
        poll_interval_seconds: float = 1.0,
    ) -> None:
        source = require_receipt_source(ledger)
        if type(archive) is not FrontierArchive:
            raise TypeError("archive must be the configured FrontierArchive")
        if type(replay) is not ReplayStore:
            raise TypeError("replay must be the configured ReplayStore")
        if publish is not None and not callable(publish):
            raise TypeError("publish must be callable or None")
        if consumer_ready is not None and not callable(consumer_ready):
            raise TypeError("consumer_ready must be callable or None")
        if publish is None and consumer_ready is not None:
            raise ValueError("consumer_ready requires a publish callback")
        if (
            isinstance(queue_capacity, bool)
            or not isinstance(queue_capacity, int)
            or queue_capacity <= 0
        ):
            raise ValueError("queue_capacity must be a positive integer")
        if (
            isinstance(poll_interval_seconds, bool)
            or not isinstance(poll_interval_seconds, (int, float))
            or not math.isfinite(float(poll_interval_seconds))
            or float(poll_interval_seconds) <= 0.0
        ):
            raise ValueError("poll_interval_seconds must be finite and positive")
        self.ledger_path = source.database_path.resolve(strict=True)
        self.archive_path = archive.database_path.resolve(strict=True)
        self.replay = replay
        self.state_path = Path(state_path).expanduser().resolve(strict=False)
        self._state_store = _AdmissionState(self.state_path)
        self._publish = publish
        self._consumer_ready = consumer_ready
        self._queue: Queue[VerifiedSelfImitationBatch] = Queue(maxsize=queue_capacity)
        self._device = device
        self._poll_interval_seconds = float(poll_interval_seconds)
        self._scan_lock = RLock()
        self._lifecycle_lock = RLock()
        self._queued_admission_ids: set[str] = set()
        self._stop = Event()
        self._thread: Thread | None = None
        self._fatal_error: BaseException | None = None
        self._stopped = False
        self._closed = False

    def __enter__(self) -> "ActorSuccessAdmissionService":
        return self

    def __exit__(self, _type: object, _value: object, _traceback: object) -> None:
        self.close()

    @property
    def last_fatal_error(self) -> BaseException | None:
        with self._lifecycle_lock:
            return self._fatal_error

    def snapshot(self) -> ActorSuccessAdmissionSnapshot:
        pending, acknowledged = self._state_store.counts()
        with self._lifecycle_lock:
            running = self._thread is not None and self._thread.is_alive()
            return ActorSuccessAdmissionSnapshot(
                pending_admissions=pending,
                acknowledged_admissions=acknowledged,
                queued_admissions=len(self._queued_admission_ids),
                running=running,
                stopped=self._stopped,
                failed=self._fatal_error is not None,
            )

    def start(self) -> None:
        with self._lifecycle_lock:
            self._require_open_locked()
            if self._thread is not None and self._thread.is_alive():
                return
            if self._fatal_error is not None:
                raise ActorSuccessAdmissionFailed(self._fatal_error)
            self._stop.clear()
            self._stopped = False
            self._thread = Thread(
                target=self._run,
                name="actor-success-admission",
                daemon=False,
            )
            self._thread.start()

    def stop(self, timeout_seconds: float = 30.0) -> None:
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or not math.isfinite(float(timeout_seconds))
            or float(timeout_seconds) < 0.0
        ):
            raise ValueError("timeout_seconds must be finite and nonnegative")
        with self._lifecycle_lock:
            thread = self._thread
            self._stop.set()
        if thread is not None:
            thread.join(float(timeout_seconds))
            if thread.is_alive():
                raise TimeoutError("actor-success admission thread did not stop")
        with self._lifecycle_lock:
            self._stopped = True
            error = self._fatal_error
        if error is not None:
            raise ActorSuccessAdmissionFailed(error)

    def close(self, timeout_seconds: float = 30.0) -> None:
        with self._lifecycle_lock:
            if self._closed:
                return
        stop_error: BaseException | None = None
        try:
            self.stop(timeout_seconds)
        except TimeoutError:
            # The worker can still be inside replay/ledger I/O or a consumer
            # callback.  Its SQLite outbox must remain open until a later call
            # actually joins it.
            raise
        except BaseException as error:
            stop_error = error
        with self._lifecycle_lock:
            if not self._closed:
                self._state_store.close()
                self._closed = True
        if stop_error is not None:
            raise stop_error

    def scan_once(self) -> ActorSuccessScanResult:
        """Audit durable inputs, derive missing shards, and drain the outbox."""

        with self._scan_lock:
            with self._lifecycle_lock:
                self._require_open_locked()
                if self._fatal_error is not None:
                    raise ActorSuccessAdmissionFailed(self._fatal_error)
            self._state_store.integrity_check()
            with Ledger(self.ledger_path) as ledger:
                ledger.verify_integrity()
                goal_records = ledger.records(kind="goal")
                seed_session_records = ledger.records(kind="seed_session")
                verdict_records = ledger.records(kind="verdict")
                candidates = _eligible_latest_verdicts(verdict_records)
                with FrontierArchive(self.archive_path) as archive:
                    archive.verify_integrity()
                    return self._admit_candidates(
                        ledger,
                        archive,
                        goal_records,
                        seed_session_records,
                        verdict_records,
                        candidates,
                    )

    def get(self, timeout_seconds: float | None = None) -> VerifiedSelfImitationBatch:
        """Get one queue-mode batch; it remains durable until acknowledged."""

        if self._publish is not None:
            raise RuntimeError(
                "get is unavailable when a publish callback is configured"
            )
        if timeout_seconds is not None and (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or not math.isfinite(float(timeout_seconds))
            or float(timeout_seconds) < 0.0
        ):
            raise ValueError("timeout_seconds must be finite and nonnegative")
        if timeout_seconds == 0:
            return self._queue.get_nowait()
        return self._queue.get(
            timeout=None if timeout_seconds is None else float(timeout_seconds)
        )

    def acknowledge(self, batch: VerifiedSelfImitationBatch) -> bool:
        """Durably acknowledge one callback/queue batch, idempotently."""

        verified = VerifiedSelfImitationBatch.require_issued(batch)
        info = self.replay.get_info(verified.replay_slice.shard_id)
        if (
            info.generation_id != verified.replay_slice.generation_id
            or info.manifest_sha256 != verified.replay_slice.manifest_sha256
        ):
            raise ActorSuccessAdmissionError(
                "batch replay identity no longer matches the durable shard"
            )
        admission_id, _status = self._state_store.status_for_derived(info)
        changed = self._state_store.acknowledge(admission_id)
        with self._lifecycle_lock:
            queued = (
                self._publish is None and admission_id in self._queued_admission_ids
            )
            if queued:
                self._queued_admission_ids.remove(admission_id)
        if queued:
            self._queue.task_done()
        return changed

    def _require_open_locked(self) -> None:
        if self._closed:
            raise RuntimeError("actor-success admission service is closed")

    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                try:
                    self.scan_once()
                except ActorSuccessAdmissionError:
                    # Backstop: a candidate-level admission defect defers to
                    # the next scan rather than latching the service fatal.
                    pass
                self._stop.wait(self._poll_interval_seconds)
        except BaseException as error:
            with self._lifecycle_lock:
                if self._fatal_error is None:
                    self._fatal_error = error
            self._stop.set()

    def _admit_candidates(
        self,
        ledger: Ledger,
        archive: FrontierArchive,
        goal_records: tuple[LedgerRecord, ...],
        seed_session_records: tuple[LedgerRecord, ...],
        verdict_records: tuple[LedgerRecord, ...],
        candidates: tuple[LedgerRecord, ...],
    ) -> ActorSuccessScanResult:
        all_shards = self.replay.list_shards()
        source_groups: dict[tuple[str, str], list[ShardInfo]] = defaultdict(list)
        for info in all_shards:
            if info.episode_meta.source not in _ELIGIBLE_SOURCES:
                continue
            if _is_derived_shard(info):
                continue
            if info.goal_id is None:
                continue
            if SELF_IMITATION_RETURN_ARRAY in info.array_names:
                # A collector shard never owns a return.  Ignoring it prevents
                # arbitrary pre-labelled material from becoming an authority.
                continue
            source_groups[(info.episode_meta.episode_id, info.goal_id)].append(info)

        created = 0
        callback_publications = 0
        deferred_publications = 0
        deferred_episode_snapshots = 0
        queue_publications = 0
        eligible_count = 0
        for verdict_receipt in candidates:
            if self._stop.is_set():
                break
            verdict = verdict_receipt.payload
            assert isinstance(verdict, Verdict)
            sources = tuple(
                sorted(
                    source_groups.get((verdict.episode_id, verdict.goal_id), ()),
                    key=lambda item: (item.created_ns, item.shard_id),
                )
            )
            if not sources:
                continue
            eligible_count += 1
            goal_receipt = _goal_receipt_before(
                goal_records,
                goal_id=verdict.goal_id,
                before_sequence=verdict_receipt.sequence,
            )
            if goal_receipt is None:
                continue

            meta = sources[0].episode_meta
            if any(source.episode_meta != meta for source in sources):
                # Conflicting or malformed candidates are declined data - an
                # episode spanning a restart boundary legitimately fails these
                # shape checks - never grounds to kill the admission service.
                continue
            try:
                complete = _is_complete_stable_episode_snapshot(
                    self.replay, sources
                )
            except ActorSuccessAdmissionError:
                continue
            if not complete:
                # A verdict can become durable just before ReplayCollector
                # commits its terminal tail.  That is normal concurrent
                # growth, not a terminal admission-worker failure.  Nothing
                # is derived or acknowledged until a later full snapshot.
                deferred_episode_snapshots += 1
                continue
            seed_receipts: tuple[LedgerRecord, LedgerRecord] | None = None
            if meta.source == "director_seed":
                seed_receipts = _seed_receipts_before(
                    seed_session_records,
                    episode_id=verdict.episode_id,
                    goal_id=verdict.goal_id,
                    after_sequence=goal_receipt.sequence,
                    before_sequence=verdict_receipt.sequence,
                )
                if seed_receipts is None:
                    # A source label alone is not seed authority.  A legitimate
                    # S1/S3 completion is admitted only after the whole ordered
                    # session chain is durably visible.
                    continue
                seed_start_receipt, seed_session_receipt = seed_receipts
                try:
                    VerifiedSuccessHandoff.admit_from_durable_receipts(
                        goal_receipt,
                        seed_start_receipt,
                        seed_session_receipt,
                        verdict_receipt,
                        ledger=ledger,
                        archive=archive,
                        replay=self.replay,
                    )
                except ValueError:
                    # A candidate whose durable chain no longer validates
                    # (auditor disagreement, flip-instability) is declined,
                    # not a reason to kill the admission service.
                    continue
            else:
                try:
                    VerifiedActorSuccessHandoff.admit(
                        meta,
                        goal_receipt,
                        verdict_receipt,
                        ledger=ledger,
                        archive=archive,
                        replay=self.replay,
                    )
                except ActorSuccessReplayDeferred:
                    deferred_episode_snapshots += 1
                    continue
                except ValueError:
                    continue

            derived: list[tuple[_AdmissionIdentity, ShardInfo]] = []
            for source in sources:
                if self._stop.is_set():
                    break
                info, was_created = self._derive_shard(source, verdict_receipt)
                created += int(was_created)
                identity = _admission_identity(source, info, verdict_receipt)
                status = self._state_store.ensure_pending(identity)
                if status == "pending":
                    derived.append((identity, info))
            if self._stop.is_set():
                break
            if not derived:
                continue

            if (
                self._publish is not None
                and self._consumer_ready is not None
                and not self._consumer_ready()
            ):
                # Discovery and derivation remain live while a collapse latch
                # keeps P-LEARN halted.  Avoid materializing GPU batches; the
                # FULL/WAL rows remain pending for a fresh runtime.
                continue

            if meta.source in _ACTOR_SOURCES:
                try:
                    handoff = VerifiedActorSuccessHandoff.admit(
                        meta,
                        goal_receipt,
                        verdict_receipt,
                        ledger=ledger,
                        archive=archive,
                        replay=self.replay,
                    )
                except ActorSuccessReplayDeferred:
                    deferred_episode_snapshots += 1
                    continue
            else:
                assert seed_receipts is not None
                seed_start_receipt, seed_session_receipt = seed_receipts
                handoff = VerifiedSuccessHandoff.admit_from_durable_receipts(
                    goal_receipt,
                    seed_start_receipt,
                    seed_session_receipt,
                    verdict_receipt,
                    ledger=ledger,
                    archive=archive,
                    replay=self.replay,
                )
            for identity, info in derived:
                if self._stop.is_set():
                    break
                if identity.admission_id in self._queued_admission_ids:
                    continue
                batch = handoff.to_self_imitation_batch(
                    shard_id=info.shard_id,
                    device=self._device,
                )
                if self._publish is not None:
                    delivery = self._publish(batch)
                    callback_publications += 1
                    if delivery is None or delivery is SelfImitationDelivery.APPLIED:
                        self.acknowledge(batch)
                    elif delivery is SelfImitationDelivery.DEFERRED:
                        deferred_publications += 1
                    else:
                        raise ActorSuccessAdmissionError(
                            "publish callback must return APPLIED, DEFERRED, or None"
                        )
                else:
                    try:
                        self._queue.put_nowait(batch)
                    except Full:
                        break
                    self._queued_admission_ids.add(identity.admission_id)
                    queue_publications += 1
            if self._stop.is_set():
                break

        pending, acknowledged = self._state_store.counts()
        return ActorSuccessScanResult(
            scanned_verdicts=sum(
                record.kind == "verdict" for record in verdict_records
            ),
            eligible_verdicts=eligible_count,
            derived_shards_created=created,
            callback_publications=callback_publications,
            queue_publications=queue_publications,
            pending_admissions=pending,
            acknowledged_admissions=acknowledged,
            deferred_publications=deferred_publications,
            deferred_episode_snapshots=deferred_episode_snapshots,
        )

    def _derive_shard(
        self,
        source: ShardInfo,
        verdict_receipt: LedgerRecord,
    ) -> tuple[ShardInfo, bool]:
        source = self.replay.protect(source, ProtectionReason.VERDICT)
        verdict = verdict_receipt.payload
        if not isinstance(verdict, Verdict):
            raise TypeError("verdict_receipt must contain a Verdict")
        if verdict.result != "achieved" or verdict.flips != 0:
            raise ActorSuccessAdmissionError(
                "SI derivation requires an achieved zero-flip verdict"
            )
        if not _SOURCE_SI_ARRAYS.issubset(source.immutable_array_names):
            missing = sorted(_SOURCE_SI_ARRAYS - set(source.immutable_array_names))
            raise ActorSuccessAdmissionError(
                f"actor source shard lacks immutable SI traces: {missing!r}"
            )
        with self.replay.open_sample(source) as opened:
            arrays = {
                name: np.array(opened.arrays[name], order="C", copy=True)
                for name in sorted(_SOURCE_SI_ARRAYS)
            }
        step_count = source.step_count
        arrays[SELF_IMITATION_RETURN_ARRAY] = _verdict_success_returns(
            verdict,
            step_count,
        )
        arrays[ACTOR_SI_VERDICT_HASH_ARRAY] = _repeat_sha256(
            verdict_receipt.record_hash,
            step_count,
        )
        arrays[ACTOR_SI_SOURCE_MANIFEST_ARRAY] = _repeat_sha256(
            source.manifest_sha256,
            step_count,
        )
        arrays[ACTOR_SI_VERDICT_SEQUENCE_ARRAY] = np.full(
            step_count,
            verdict_receipt.sequence,
            dtype=np.int64,
        )
        for value in arrays.values():
            value.setflags(write=False)
        derived_id = _derived_shard_id(source, verdict_receipt)
        try:
            derived = self.replay.write_shard(
                derived_id,
                arrays,
                source.episode_meta,
                goal_id=source.goal_id,
                retention=RetentionFlags(
                    has_verdict=True,
                    frontier_archive=source.retention.frontier_archive,
                    evidence_cited=source.retention.evidence_cited,
                ),
            )
            created = True
        except FileExistsError:
            derived = self.replay.get_info(derived_id)
            created = False
        _verify_derived_shard(
            self.replay,
            derived,
            source=source,
            expected_arrays=arrays,
        )
        return derived, created


def _is_complete_stable_episode_snapshot(
    replay: ReplayStore,
    sources: tuple[ShardInfo, ...],
) -> bool:
    """Prove that ``sources`` is one immutable reset-to-terminal episode.

    A missing final terminal is retryable: ReplayCollector publishes full
    non-terminal parts before the final short tail.  Malformed or split
    boundaries are permanent because committed shard manifests are immutable,
    so those fail closed.
    """

    if not sources:
        return False
    resets: list[np.ndarray] = []
    continuations: list[np.ndarray] = []
    for source in sources:
        required = {CONTINUE_ARRAY, IS_FIRST_ARRAY}
        if not required <= set(source.immutable_array_names):
            raise ActorSuccessAdmissionError(
                "success replay lacks immutable continue/is_first episode boundaries"
            )
        with replay.open_sample(source) as opened:
            reset = np.array(opened[IS_FIRST_ARRAY], copy=True)
            continuation = np.array(opened[CONTINUE_ARRAY], copy=True)
        if reset.shape != (source.step_count,) or continuation.shape != (
            source.step_count,
        ):
            raise ActorSuccessAdmissionError(
                "success replay episode boundary arrays are malformed"
            )
        if not np.isin(reset, (False, True, 0, 1)).all():
            raise ActorSuccessAdmissionError("success replay reset flags are invalid")
        if not np.isin(continuation, (0.0, 1.0)).all():
            raise ActorSuccessAdmissionError(
                "success replay continuation labels are invalid"
            )
        resets.append(reset.astype(np.bool_, copy=False))
        continuations.append(continuation.astype(np.float32, copy=False))

    reset_all = np.concatenate(resets)
    continue_all = np.concatenate(continuations)
    if not bool(reset_all[0]) or int(np.count_nonzero(reset_all)) != 1:
        raise ActorSuccessAdmissionError(
            "success replay is not one complete reset-bounded episode"
        )
    if bool(np.any(continue_all[:-1] != 1.0)):
        raise ActorSuccessAdmissionError(
            "success replay contains a terminal before its final row"
        )
    if continue_all[-1] != 0.0:
        return False

    expected = _source_snapshot_identity(sources)
    episode_meta = sources[0].episode_meta
    goal_id = sources[0].goal_id
    current = tuple(
        sorted(
            (
                info
                for info in replay.list_shards()
                if info.episode_meta == episode_meta
                and info.goal_id == goal_id
                and info.episode_meta.source in _ELIGIBLE_SOURCES
                and not _is_derived_shard(info)
                and SELF_IMITATION_RETURN_ARRAY not in info.array_names
            ),
            key=lambda item: (item.created_ns, item.shard_id),
        )
    )
    return _source_snapshot_identity(current) == expected


def _source_snapshot_identity(
    sources: tuple[ShardInfo, ...],
) -> tuple[tuple[str, str, str], ...]:
    return tuple(
        (source.shard_id, source.generation_id, source.manifest_sha256)
        for source in sources
    )


def _eligible_latest_verdicts(
    records: tuple[LedgerRecord, ...],
) -> tuple[LedgerRecord, ...]:
    histories: dict[tuple[str, str], list[LedgerRecord]] = defaultdict(list)
    for record in records:
        if record.kind != "verdict" or not isinstance(record.payload, Verdict):
            raise ActorSuccessAdmissionError(
                "ledger verdict scan returned wrong payload"
            )
        histories[(record.payload.episode_id, record.payload.goal_id)].append(record)
    eligible: list[LedgerRecord] = []
    for history in histories.values():
        if all(
            isinstance(record.payload, Verdict)
            and record.payload.result == "achieved"
            and record.payload.flips == 0
            for record in history
        ):
            eligible.append(history[-1])
    return tuple(sorted(eligible, key=lambda record: record.sequence))


def _goal_receipt_before(
    records: tuple[LedgerRecord, ...],
    *,
    goal_id: str,
    before_sequence: int,
) -> LedgerRecord | None:
    matches = tuple(
        record
        for record in records
        if record.kind == "goal"
        and isinstance(record.payload, GoalSpec)
        and record.payload.goal_id == goal_id
        and record.sequence < before_sequence
    )
    return matches[-1] if matches else None


def _seed_receipts_before(
    records: tuple[LedgerRecord, ...],
    *,
    episode_id: str,
    goal_id: str,
    after_sequence: int,
    before_sequence: int,
) -> tuple[LedgerRecord, LedgerRecord] | None:
    grouped: dict[str, list[LedgerRecord]] = defaultdict(list)
    for record in records:
        payload = record.payload
        if (
            record.kind != "seed_session"
            or not isinstance(payload, SeedSessionRecord)
            or payload.episode_ids != (episode_id,)
            or payload.goal_ids != (goal_id,)
            or not (after_sequence < record.sequence < before_sequence)
        ):
            continue
        grouped[payload.session_id].append(record)
    pairs: list[tuple[LedgerRecord, LedgerRecord]] = []
    for session_id, session_records in grouped.items():
        starts = tuple(
            record
            for record in session_records
            if record.event_id == f"seed_session_start:{session_id}"
        )
        completions = tuple(
            record
            for record in session_records
            if record.event_id == f"seed_session:{session_id}"
        )
        if (
            len(starts) == 1
            and len(completions) == 1
            and starts[0].sequence < completions[0].sequence
        ):
            pairs.append((starts[0], completions[0]))
    return pairs[0] if len(pairs) == 1 else None


def _is_derived_shard(info: ShardInfo) -> bool:
    return (
        info.shard_id.startswith(ACTOR_SI_DERIVED_PREFIX)
        or info.shard_id.startswith(SEED_SI_DERIVED_PREFIX)
        or bool(_DERIVED_PROVENANCE_ARRAYS & set(info.array_names))
    )


def _verdict_success_returns(verdict: Verdict, step_count: int) -> np.ndarray:
    """Map the categorical durable success fact to its exact binary return."""

    if verdict.result != "achieved" or verdict.flips != 0:
        raise ActorSuccessAdmissionError(
            "self-imitation returns require achieved=true and flips=0"
        )
    return np.ones(step_count, dtype=np.float32)


def _repeat_sha256(value: str, step_count: int) -> np.ndarray:
    try:
        digest = np.frombuffer(bytes.fromhex(value), dtype=np.uint8)
    except ValueError as error:
        raise ActorSuccessAdmissionError(
            "durable SHA-256 identity is invalid"
        ) from error
    if digest.shape != (32,) or value != value.lower():
        raise ActorSuccessAdmissionError("durable SHA-256 identity is invalid")
    return np.broadcast_to(digest, (step_count, digest.size)).copy()


def _derivation_digest(source: ShardInfo, verdict_receipt: LedgerRecord) -> str:
    payload = json.dumps(
        {
            "schema_version": 1,
            "source_generation_id": source.generation_id,
            "source_manifest_sha256": source.manifest_sha256,
            "source_shard_id": source.shard_id,
            "verdict_record_hash": verdict_receipt.record_hash,
        },
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _derived_shard_id(source: ShardInfo, verdict_receipt: LedgerRecord) -> str:
    prefix = (
        SEED_SI_DERIVED_PREFIX
        if source.episode_meta.source == "director_seed"
        else ACTOR_SI_DERIVED_PREFIX
    )
    return prefix + _derivation_digest(source, verdict_receipt)


def _admission_identity(
    source: ShardInfo,
    derived: ShardInfo,
    verdict_receipt: LedgerRecord,
) -> _AdmissionIdentity:
    digest = _derivation_digest(source, verdict_receipt)
    return _AdmissionIdentity(
        admission_id=f"actor-si-admission:v1:{digest}",
        verdict_record_hash=verdict_receipt.record_hash,
        source_shard_id=source.shard_id,
        source_generation_id=source.generation_id,
        source_manifest_sha256=source.manifest_sha256,
        derived_shard_id=derived.shard_id,
        derived_generation_id=derived.generation_id,
        derived_manifest_sha256=derived.manifest_sha256,
    )


def _verify_derived_shard(
    replay: ReplayStore,
    derived: ShardInfo,
    *,
    source: ShardInfo,
    expected_arrays: Mapping[str, np.ndarray],
) -> None:
    if (
        derived.episode_meta != source.episode_meta
        or derived.goal_id != source.goal_id
        or derived.step_count != source.step_count
    ):
        raise ActorSuccessAdmissionError(
            "existing derived shard has conflicting episode provenance"
        )
    if not set(expected_arrays).issubset(derived.immutable_array_names):
        raise ActorSuccessAdmissionError(
            "derived SI arrays are not immutable replay manifest entries"
        )
    with replay.open_sample(derived) as opened:
        for name, expected in expected_arrays.items():
            if not np.array_equal(opened.arrays[name], expected):
                raise ActorSuccessAdmissionError(
                    f"derived SI array {name!r} conflicts with durable evidence"
                )


def actor_success_batch_idempotency_key(
    batch: VerifiedSelfImitationBatch,
) -> str:
    """Return the stable consumer key for callback retry deduplication."""

    verified = VerifiedSelfImitationBatch.require_issued(batch)
    replay_slice = verified.replay_slice
    payload = json.dumps(
        {
            "generation_id": replay_slice.generation_id,
            "manifest_sha256": replay_slice.manifest_sha256,
            "replay_root": replay_slice.replay_root,
            "shard_id": replay_slice.shard_id,
            "start": replay_slice.start,
            "stop": replay_slice.stop,
        },
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return "actor-si-batch:v1:" + hashlib.sha256(payload).hexdigest()


__all__ = [
    "ACTOR_SI_DERIVED_PREFIX",
    "ACTOR_SI_SOURCE_MANIFEST_ARRAY",
    "ACTOR_SI_VERDICT_HASH_ARRAY",
    "ACTOR_SI_VERDICT_SEQUENCE_ARRAY",
    "SEED_SI_DERIVED_PREFIX",
    "ActorSuccessAdmissionError",
    "ActorSuccessAdmissionFailed",
    "ActorSuccessAdmissionService",
    "ActorSuccessAdmissionSnapshot",
    "ActorSuccessScanResult",
    "SelfImitationDelivery",
    "actor_success_batch_idempotency_key",
]
