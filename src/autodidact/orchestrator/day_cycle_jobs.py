"""Production day-cycle jobs backed by live durable stores.

The wall-clock scheduler in :mod:`autodidact.orchestrator.durable_day_cycle`
provides callback ordering and retry identity.  This module supplies the work
behind those callbacks.  Hourly jobs incrementally project immutable ledger
verdicts into :class:`~autodidact.memory.SkillLibrary` and append-only frontier
entries into :class:`~autodidact.memory.PlaceGraph`.  Nightly jobs can only run
through injected live components; an absent capability is an explicit error,
never a successful snapshot-only placeholder.

External writes cannot share a transaction with the ingest journal or ledger.
Every write therefore has a deterministic identity and is safe to repeat.  A
stable outcome is journaled before its content-addressed evidence and
``AuditRecord`` are published, so a scheduler retry cannot manufacture a
different receipt after a process death at a callback boundary.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
from typing import Literal, Protocol, cast
from urllib.parse import unquote, urlsplit
from urllib.request import url2pathname

import numpy as np

from autodidact.contracts import EpisodeMeta, GoalSpec, SkillRecord, Verdict
from autodidact.culture.scene_anchor import (
    EarnedAnchorOrigin,
    PowerOnAnchorOrigin,
    SceneAnchorError,
    load_scene_anchor,
)
from autodidact.culture.scene_gate import InCourseScene, SceneGateResult
from autodidact.memory import (
    AnchorRecord,
    AuditRecord,
    EvidenceRef,
    Ledger,
    LedgerRecord,
    PlaceGraph,
    PlaceGraphConflictError,
    SkillLibrary,
)
from autodidact.memory._sqlite import SQLiteStore
from autodidact.selfplay import (
    EarnedState,
    FrontierArchive,
    FrontierArchiveVerification,
    NavigationReference,
)

from .day_cycle import DayCycleJobs
from .durable_day_cycle import DayCycleInvocation, current_day_cycle_invocation
from .actor_success import _goal_receipt_before, _seed_receipts_before
from .runtime_evidence import atomic_write_bytes


_SCHEMA_VERSION = "2"
_AUDITOR_ID = "autodidact.production_day_cycle.v1"
_SEED_SCENE_REPLAY_AUDITOR = "autodidact.seed_scene_replay.v1"
_SEED_SCENE_REPLAY_FINDING = (
    "Completed and stamped exact terminal seed replay before scene success."
)
_SEED_SCENE_REPLAY_NOTE = "Exact terminal seed replay catalog identity and audit frame"
_SEED_SCENE_REPLAY_SUFFIX = ".seed-scene-replay.json"
_SCENE_GATE_SUFFIX = ".scene-gate.json"
_SCENE_FRAME_SUFFIX = ".rgb"
_SHA256_HEX = frozenset("0123456789abcdef")
_JOB_NAMES = frozenset(
    {
        "consolidate_skill_stats",
        "consolidate_place_graph",
        "run_auditor",
        "refresh_rm_labels",
        "update_curriculum",
        "run_evaluation",
        "render_dashboard",
    }
)
JobStatus = Literal["completed", "skipped_no_eligible_inputs"]


class RuntimeDayCycleError(RuntimeError):
    """Base class for production day-cycle job failures."""


class RuntimeDayCycleCapabilityError(RuntimeDayCycleError):
    """A required live component was not bound to a scheduled job."""


class RuntimeDayCycleIntegrityError(RuntimeDayCycleError):
    """Durable job state or evidence disagrees with its source stores."""


def _opaque(value: object, name: str) -> str:
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ValueError(f"{name} must be a non-empty string without edge whitespace")
    return value


def _count(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _canonical_bytes(value: object) -> bytes:
    try:
        text = json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
    except (TypeError, ValueError) as error:
        raise ValueError("day-cycle result must contain canonical JSON data") from error
    return text.encode("utf-8")


def _canonical_text(value: object) -> str:
    return _canonical_bytes(value).decode("utf-8")


def _sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_hex(value: object, name: str) -> str:
    selected = _opaque(value, name)
    if len(selected) != 64 or any(
        character not in _SHA256_HEX for character in selected
    ):
        raise ValueError(f"{name} must be lowercase SHA-256 hex")
    return selected


@dataclass(frozen=True, slots=True)
class AnchorBackedReplayAuthority:
    """Exact source replay identity authorizing a cross-goal anchor verdict.

    Director seeding runs under a dynamically generated seed goal.  When that
    same sealed episode reaches a scene anchor, the standing scene goal earns
    its own verdict without relabelling the immutable replay.  This object is
    created only from the anchor ledger receipt and the content-addressed
    terminal replay audit; the replay provider reopens and matches every shard
    identity before it uses the standing verdict's timestamp.
    """

    episode_meta: EpisodeMeta
    source_goal_id: str
    terminal_t_game_ms: int
    terminal_audit_sha256: str
    source_identity: tuple[tuple[str, str, str], ...]

    def __post_init__(self) -> None:
        if not isinstance(self.episode_meta, EpisodeMeta):
            raise TypeError("episode_meta must be the canonical EpisodeMeta")
        if self.episode_meta.source != "director_seed":
            raise ValueError("anchor-backed replay aliases require director_seed")
        source_goal_id = _opaque(self.source_goal_id, "source_goal_id")
        terminal_t_game_ms = _count(
            self.terminal_t_game_ms,
            "terminal_t_game_ms",
        )
        terminal_audit_sha256 = _sha256_hex(
            self.terminal_audit_sha256,
            "terminal_audit_sha256",
        )
        if not isinstance(self.source_identity, tuple) or not self.source_identity:
            raise ValueError("source_identity must name at least one replay shard")
        selected: list[tuple[str, str, str]] = []
        for index, identity in enumerate(self.source_identity):
            if not isinstance(identity, tuple) or len(identity) != 3:
                raise TypeError(
                    f"source_identity[{index}] must be a three-string tuple"
                )
            shard_id = _opaque(identity[0], f"source_identity[{index}].shard_id")
            generation_id = _opaque(
                identity[1],
                f"source_identity[{index}].generation_id",
            )
            manifest_sha256 = _sha256_hex(
                identity[2],
                f"source_identity[{index}].manifest_sha256",
            )
            selected.append((shard_id, generation_id, manifest_sha256))
        if len(set(selected)) != len(selected):
            raise ValueError("source_identity contains a duplicate replay shard")
        object.__setattr__(self, "source_goal_id", source_goal_id)
        object.__setattr__(self, "terminal_t_game_ms", terminal_t_game_ms)
        object.__setattr__(
            self,
            "terminal_audit_sha256",
            terminal_audit_sha256,
        )
        object.__setattr__(self, "source_identity", tuple(selected))


def _validated_counts(value: Mapping[str, int]) -> dict[str, int]:
    if not isinstance(value, Mapping):
        raise TypeError("counts must be a mapping")
    selected: dict[str, int] = {}
    for raw_name, raw_count in value.items():
        name = _opaque(raw_name, "count name")
        if name in selected:
            raise ValueError(f"duplicate count name {name!r}")
        selected[name] = _count(raw_count, f"counts[{name!r}]")
    return dict(sorted(selected.items()))


@dataclass(frozen=True, slots=True)
class LiveDayCycleResult:
    """Structured output from one genuinely executed nightly component.

    A component may return ``skipped_no_eligible_inputs`` only with an exact
    ``eligible_inputs=0`` count.  This distinguishes a live component that
    inspected its durable inputs from a capability that was never present.
    """

    component: str
    status: JobStatus
    counts: Mapping[str, int]
    high_water: str
    details: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        component = _opaque(self.component, "component")
        if self.status not in {"completed", "skipped_no_eligible_inputs"}:
            raise ValueError(f"unsupported day-cycle result status {self.status!r}")
        counts = _validated_counts(self.counts)
        if (
            self.status == "skipped_no_eligible_inputs"
            and counts.get("eligible_inputs") != 0
        ):
            raise ValueError(
                "skipped_no_eligible_inputs requires the exact count eligible_inputs=0"
            )
        high_water = _opaque(self.high_water, "high_water")
        if not isinstance(self.details, Mapping):
            raise TypeError("details must be a mapping")
        details = dict(self.details)
        _canonical_bytes(details)
        object.__setattr__(self, "component", component)
        object.__setattr__(self, "counts", counts)
        object.__setattr__(self, "high_water", high_water)
        object.__setattr__(self, "details", details)


class GoalEmbeddingProvider(Protocol):
    """Live goal representation used to create immutable skill identities."""

    def embed_goal(self, goal: GoalSpec) -> np.ndarray: ...


class VerdictDurationProvider(Protocol):
    """Resolve an exact episode-relative duration for one durable verdict."""

    def duration_ms_for(self, goal: GoalSpec, verdict: Verdict) -> int: ...

    def duration_ms_for_anchor(
        self,
        goal: GoalSpec,
        verdict: Verdict,
        authority: AnchorBackedReplayAuthority,
    ) -> int: ...


class PlaceCourseResolver(Protocol):
    """Resolve the actual game/course partition for one reached place."""

    def course_id_for(self, entry: EarnedState) -> str: ...


class AuditorCycleComponent(Protocol):
    def run_auditor(self, invocation: DayCycleInvocation) -> LiveDayCycleResult: ...


class RMLabelRefreshComponent(Protocol):
    def refresh_rm_labels(
        self, invocation: DayCycleInvocation
    ) -> LiveDayCycleResult: ...


class CurriculumCycleComponent(Protocol):
    def update_curriculum(
        self, invocation: DayCycleInvocation
    ) -> LiveDayCycleResult: ...


class FrozenPolicyEvaluationComponent(Protocol):
    def run_frozen_policy_evaluation(
        self, invocation: DayCycleInvocation
    ) -> LiveDayCycleResult: ...


class _JobState(SQLiteStore):
    """FULL-synchronous high-water cursors and callback outbox."""

    def __init__(self, database_path: str | Path) -> None:
        super().__init__(database_path)
        try:
            self._initialize()
        except BaseException:
            self.close()
            raise

    def _initialize(self) -> None:
        statements = (
            """
            CREATE TABLE IF NOT EXISTS day_cycle_job_metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            ) WITHOUT ROWID
            """,
            """
            CREATE TABLE IF NOT EXISTS day_cycle_job_streams (
                stream TEXT PRIMARY KEY,
                high_water INTEGER NOT NULL CHECK(high_water >= 0)
            ) WITHOUT ROWID
            """,
            """
            CREATE TABLE IF NOT EXISTS day_cycle_archive_entries (
                entry_id TEXT PRIMARY KEY,
                content_sha256 TEXT NOT NULL CHECK(length(content_sha256) = 64)
            ) WITHOUT ROWID
            """,
            """
            CREATE TABLE IF NOT EXISTS day_cycle_skill_contexts (
                goal_id TEXT PRIMARY KEY,
                goal_sha256 TEXT NOT NULL CHECK(length(goal_sha256) = 64),
                context_sig TEXT NOT NULL
            ) WITHOUT ROWID
            """,
            """
            CREATE TABLE IF NOT EXISTS day_cycle_job_outcomes (
                invocation_key TEXT PRIMARY KEY,
                job TEXT NOT NULL,
                payload_json TEXT NOT NULL
            ) WITHOUT ROWID
            """,
            """
            CREATE TRIGGER IF NOT EXISTS day_cycle_job_outcomes_no_update
            BEFORE UPDATE ON day_cycle_job_outcomes
            BEGIN SELECT RAISE(ABORT, 'day-cycle outcomes are immutable'); END
            """,
            """
            CREATE TRIGGER IF NOT EXISTS day_cycle_job_outcomes_no_delete
            BEFORE DELETE ON day_cycle_job_outcomes
            BEGIN SELECT RAISE(ABORT, 'day-cycle outcomes are immutable'); END
            """,
            """
            CREATE TRIGGER IF NOT EXISTS day_cycle_archive_entries_no_update
            BEFORE UPDATE ON day_cycle_archive_entries
            BEGIN SELECT RAISE(ABORT, 'archive ingest identities are immutable'); END
            """,
            """
            CREATE TRIGGER IF NOT EXISTS day_cycle_archive_entries_no_delete
            BEFORE DELETE ON day_cycle_archive_entries
            BEGIN SELECT RAISE(ABORT, 'archive ingest identities are immutable'); END
            """,
            """
            CREATE TRIGGER IF NOT EXISTS day_cycle_skill_contexts_no_update
            BEFORE UPDATE ON day_cycle_skill_contexts
            BEGIN SELECT RAISE(ABORT, 'skill contexts are immutable'); END
            """,
            """
            CREATE TRIGGER IF NOT EXISTS day_cycle_skill_contexts_no_delete
            BEFORE DELETE ON day_cycle_skill_contexts
            BEGIN SELECT RAISE(ABORT, 'skill contexts are immutable'); END
            """,
        )
        with self._transaction() as connection:
            for statement in statements:
                connection.execute(statement)
            row = connection.execute(
                "SELECT value FROM day_cycle_job_metadata WHERE key='schema_version'"
            ).fetchone()
            if row is None:
                connection.execute(
                    "INSERT INTO day_cycle_job_metadata(key,value) VALUES(?,?)",
                    ("schema_version", _SCHEMA_VERSION),
                )
            elif str(row[0]) != _SCHEMA_VERSION:
                raise RuntimeDayCycleIntegrityError(
                    f"unsupported day-cycle job schema version {row[0]!r}"
                )
            connection.execute(
                """
                INSERT OR IGNORE INTO day_cycle_job_streams(stream, high_water)
                VALUES('ledger', 0)
                """
            )
            self._check_sqlite_integrity(connection)

    def outcome(self, invocation_key: str, job: str) -> dict[str, object] | None:
        with self._lock:
            row = self._execute(
                """
                SELECT job,payload_json FROM day_cycle_job_outcomes
                WHERE invocation_key=?
                """,
                (invocation_key,),
            ).fetchone()
        if row is None:
            return None
        if str(row["job"]) != job:
            raise RuntimeDayCycleIntegrityError(
                "durable invocation key was reused for a different job"
            )
        try:
            payload = json.loads(str(row["payload_json"]))
        except json.JSONDecodeError as error:
            raise RuntimeDayCycleIntegrityError(
                "stored day-cycle outcome is not valid JSON"
            ) from error
        if (
            not isinstance(payload, dict)
            or _canonical_text(payload) != row["payload_json"]
        ):
            raise RuntimeDayCycleIntegrityError(
                "stored day-cycle outcome is not canonical"
            )
        return cast(dict[str, object], payload)

    def store_outcome(
        self,
        invocation_key: str,
        job: str,
        payload: Mapping[str, object],
    ) -> None:
        payload_json = _canonical_text(dict(payload))
        with self._transaction() as connection:
            existing = connection.execute(
                """
                SELECT job,payload_json FROM day_cycle_job_outcomes
                WHERE invocation_key=?
                """,
                (invocation_key,),
            ).fetchone()
            if existing is not None:
                if existing["job"] != job or existing["payload_json"] != payload_json:
                    raise RuntimeDayCycleIntegrityError(
                        "day-cycle retry produced a different durable outcome"
                    )
                return
            connection.execute(
                """
                INSERT INTO day_cycle_job_outcomes(invocation_key,job,payload_json)
                VALUES(?,?,?)
                """,
                (invocation_key, job, payload_json),
            )

    def ledger_high_water(self) -> int:
        with self._lock:
            row = self._execute(
                "SELECT high_water FROM day_cycle_job_streams WHERE stream='ledger'"
            ).fetchone()
        if row is None:
            raise RuntimeDayCycleIntegrityError("ledger high-water cursor is missing")
        return _count(int(row[0]), "ledger high water")

    def skill_context(self, goal: GoalSpec, proposed_context: str) -> str:
        """Reserve one immutable context identity for a durable goal."""

        proposed = _opaque(proposed_context, "proposed_context")
        goal_digest = _sha256(_canonical_bytes(goal.model_dump(mode="json")))
        with self._transaction() as connection:
            row = connection.execute(
                """
                SELECT goal_sha256,context_sig FROM day_cycle_skill_contexts
                WHERE goal_id=?
                """,
                (goal.goal_id,),
            ).fetchone()
            if row is not None:
                if str(row["goal_sha256"]) != goal_digest:
                    raise RuntimeDayCycleIntegrityError(
                        f"goal id {goal.goal_id!r} changed after skill projection"
                    )
                return str(row["context_sig"])
            connection.execute(
                """
                INSERT INTO day_cycle_skill_contexts(
                    goal_id,goal_sha256,context_sig
                ) VALUES(?,?,?)
                """,
                (goal.goal_id, goal_digest, proposed),
            )
        return proposed

    def commit_ledger_outcome(
        self,
        *,
        invocation_key: str,
        job: str,
        previous_high_water: int,
        high_water: int,
        payload: Mapping[str, object],
    ) -> None:
        if high_water < previous_high_water:
            raise RuntimeDayCycleIntegrityError("ledger high-water cursor regressed")
        payload_json = _canonical_text(dict(payload))
        with self._transaction() as connection:
            row = connection.execute(
                "SELECT high_water FROM day_cycle_job_streams WHERE stream='ledger'"
            ).fetchone()
            if row is None or int(row[0]) != previous_high_water:
                raise RuntimeDayCycleIntegrityError(
                    "ledger high-water changed during consolidation"
                )
            connection.execute(
                """
                UPDATE day_cycle_job_streams SET high_water=? WHERE stream='ledger'
                """,
                (high_water,),
            )
            self._insert_outcome(connection, invocation_key, job, payload_json)

    def archive_entries(self) -> dict[str, str]:
        with self._lock:
            rows = self._execute(
                """
                SELECT entry_id,content_sha256 FROM day_cycle_archive_entries
                ORDER BY entry_id
                """
            ).fetchall()
        return {str(row["entry_id"]): str(row["content_sha256"]) for row in rows}

    def commit_archive_outcome(
        self,
        *,
        invocation_key: str,
        job: str,
        previous_entries: Mapping[str, str],
        new_entries: Mapping[str, str],
        payload: Mapping[str, object],
    ) -> None:
        payload_json = _canonical_text(dict(payload))
        with self._transaction() as connection:
            actual = {
                str(row["entry_id"]): str(row["content_sha256"])
                for row in connection.execute(
                    """
                    SELECT entry_id,content_sha256 FROM day_cycle_archive_entries
                    ORDER BY entry_id
                    """
                ).fetchall()
            }
            if actual != dict(previous_entries):
                raise RuntimeDayCycleIntegrityError(
                    "archive high-water changed during consolidation"
                )
            for entry_id, digest in sorted(new_entries.items()):
                connection.execute(
                    """
                    INSERT INTO day_cycle_archive_entries(entry_id,content_sha256)
                    VALUES(?,?)
                    """,
                    (entry_id, digest),
                )
            self._insert_outcome(connection, invocation_key, job, payload_json)

    @staticmethod
    def _insert_outcome(
        connection: object,
        invocation_key: str,
        job: str,
        payload_json: str,
    ) -> None:
        connection.execute(  # type: ignore[attr-defined]
            """
            INSERT INTO day_cycle_job_outcomes(invocation_key,job,payload_json)
            VALUES(?,?,?)
            """,
            (invocation_key, job, payload_json),
        )


def _outcome_payload(
    *,
    job: str,
    component: str,
    status: JobStatus,
    counts: Mapping[str, int],
    high_water: str,
    details: Mapping[str, object],
) -> dict[str, object]:
    if job not in _JOB_NAMES:
        raise ValueError(f"unknown day-cycle job {job!r}")
    result = LiveDayCycleResult(
        component=component,
        status=status,
        counts=counts,
        high_water=high_water,
        details=details,
    )
    return {
        "component": result.component,
        "counts": dict(result.counts),
        "details": dict(result.details),
        "high_water": result.high_water,
        "job": job,
        "status": result.status,
    }


def _require_outcome(payload: Mapping[str, object], job: str) -> dict[str, object]:
    if set(payload) != {
        "component",
        "counts",
        "details",
        "high_water",
        "job",
        "status",
    }:
        raise RuntimeDayCycleIntegrityError("stored day-cycle outcome shape is invalid")
    if payload.get("job") != job:
        raise RuntimeDayCycleIntegrityError("stored day-cycle outcome names wrong job")
    status = payload.get("status")
    if status not in {"completed", "skipped_no_eligible_inputs"}:
        raise RuntimeDayCycleIntegrityError("stored day-cycle status is invalid")
    try:
        return _outcome_payload(
            job=job,
            component=cast(str, payload["component"]),
            status=cast(JobStatus, status),
            counts=cast(Mapping[str, int], payload["counts"]),
            high_water=cast(str, payload["high_water"]),
            details=cast(Mapping[str, object], payload["details"]),
        )
    except (TypeError, ValueError) as error:
        raise RuntimeDayCycleIntegrityError(
            "stored day-cycle outcome content is invalid"
        ) from error


def _goal_context_signature(
    goal: GoalSpec,
    entries: tuple[EarnedState, ...],
) -> str:
    matches = {
        entry.archive_key
        for entry in entries
        if entry.place_node.node_id == goal.context.place_node
        and entry.goal_save_slot == goal.context.save_slot
    }
    if len(matches) > 1:
        raise RuntimeDayCycleIntegrityError(
            f"goal {goal.goal_id!r} ambiguously matches multiple frontier places"
        )
    if matches:
        return matches.pop()
    digest = _sha256(
        _canonical_bytes(
            {
                "place_node": goal.context.place_node,
                "save_slot": goal.context.save_slot,
            }
        )
    )
    return f"goal_context_{digest}"


def _skill_id(goal: GoalSpec, context_sig: str) -> str:
    identity = hashlib.sha256(
        f"{goal.goal_id}\0{context_sig}".encode("utf-8")
    ).hexdigest()
    return f"skill_{identity[:32]}"


def _attempt_id(verdict: Verdict, context_sig: str) -> str:
    digest = hashlib.sha256(
        f"{verdict.episode_id}\0{verdict.goal_id}\0{context_sig}".encode("utf-8")
    ).hexdigest()
    return f"attempt_{digest}"


def _validated_goal_embedding(value: object) -> np.ndarray:
    if not isinstance(value, np.ndarray):
        raise TypeError("goal embedding provider must return a NumPy array")
    if value.dtype != np.dtype(np.float32) or value.shape != (256,):
        raise ValueError("goal embedding provider must return float32[256]")
    if not np.isfinite(value).all():
        raise ValueError("goal embedding provider returned non-finite values")
    return np.array(value, dtype=np.float32, order="C", copy=True)


def _entry_payload(entry: EarnedState) -> dict[str, object]:
    reference = entry.return_reference
    returned: dict[str, object]
    if isinstance(reference, NavigationReference):
        returned = {
            "tier": reference.tier,
            "goal": reference.goal.model_dump(mode="json"),
        }
    else:
        returned = {
            "tier": "A",
            "anchor_id": reference.anchor_id,
            "manifest_ref": reference.manifest_ref,
            "manifest_sha256": reference.manifest_sha256,
            "state_sha256": reference.state_sha256,
            "runtime_lineage": reference.runtime_lineage.model_dump(mode="json"),
        }
    return {
        "archive_key": entry.archive_key,
        "entry_id": entry.entry_id,
        "lineage_id": entry.lineage_id,
        "observed_at_ms": entry.observed_at_ms,
        "place_node": entry.place_node.model_dump(mode="json"),
        "return_reference": returned,
        "root_entry_id": entry.root_entry_id,
    }


def _archive_high_water(entries: Mapping[str, str]) -> str:
    digest = _sha256(
        _canonical_bytes(
            [
                {"content_sha256": content, "entry_id": entry_id}
                for entry_id, content in sorted(entries.items())
            ]
        )
    )
    return f"archive_entries:{len(entries)}:sha256:{digest}"


def _verified_ledger_snapshot(
    ledger: Ledger,
) -> tuple[tuple[LedgerRecord, ...], str]:
    """Acquire records whose count and head match one integrity verification."""

    for _attempt in range(32):
        verification = ledger.verify_integrity()
        records = ledger.records()
        observed_head = records[-1].record_hash if records else verification.head_hash
        if (
            len(records) == verification.record_count
            and observed_head == verification.head_hash
        ):
            return records, verification.head_hash
    raise RuntimeDayCycleIntegrityError(
        "could not acquire a coherent ledger snapshot during concurrent appends"
    )


def _verified_archive_snapshot(
    archive: FrontierArchive,
) -> tuple[tuple[EarnedState, ...], FrontierArchiveVerification]:
    """Acquire an entry snapshot matching one archive integrity verification."""

    for _attempt in range(32):
        verification = archive.verify_integrity()
        entries = archive.entries()
        if len(entries) == verification.entry_count:
            return entries, verification
    raise RuntimeDayCycleIntegrityError(
        "could not acquire a coherent frontier snapshot during concurrent appends"
    )


def _seed_scene_replay_event_id(episode_id: str) -> str:
    digest = _sha256(_opaque(episode_id, "episode_id").encode("utf-8"))
    return f"audit:seed-scene-replay:{digest}"


def _content_addressed_path(
    uri: str,
    digest: str,
    suffix: str,
    *,
    name: str,
) -> Path:
    """Resolve one canonical local artifact URI without trusting path text."""

    selected_digest = _sha256_hex(digest, f"{name} digest")
    selected_uri = _opaque(uri, f"{name} URI")
    parsed = urlsplit(selected_uri)
    if (
        parsed.scheme != "file"
        or parsed.netloc
        or parsed.query
        or parsed.fragment
        or not parsed.path
    ):
        raise RuntimeDayCycleIntegrityError(
            f"{name} must use a canonical local file URI"
        )
    raw_path = url2pathname(unquote(parsed.path))
    if (
        len(raw_path) >= 3
        and raw_path[0] in {"/", "\\"}
        and raw_path[1].isalpha()
        and raw_path[2] == ":"
    ):
        raw_path = raw_path[1:]
    path = Path(raw_path).expanduser().resolve(strict=False)
    if path.name != f"{selected_digest}{suffix}" or path.as_uri() != selected_uri:
        raise RuntimeDayCycleIntegrityError(
            f"{name} URI does not match its content identity"
        )
    return path


def _read_content_addressed(
    uri: str,
    digest: str,
    suffix: str,
    *,
    name: str,
) -> tuple[Path, bytes]:
    path = _content_addressed_path(uri, digest, suffix, name=name)
    try:
        payload = path.read_bytes()
    except OSError as error:
        raise RuntimeDayCycleIntegrityError(f"{name} cannot be read") from error
    if not payload or _sha256(payload) != digest:
        raise RuntimeDayCycleIntegrityError(
            f"{name} bytes do not match their content identity"
        )
    return path, payload


def _canonical_json_artifact(payload: bytes, *, name: str) -> dict[str, object]:
    try:
        decoded = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RuntimeDayCycleIntegrityError(f"{name} is not canonical JSON") from error
    if not isinstance(decoded, dict) or _canonical_bytes(decoded) != payload:
        raise RuntimeDayCycleIntegrityError(f"{name} is not canonical JSON")
    return cast(dict[str, object], decoded)


def _scene_gate_terminal_time(goal: GoalSpec, verdict: Verdict) -> int:
    """Validate the exact scene-gate evidence shape used by live admission."""

    if (
        goal.predicate.checker_id != "sm64/in_course_scene_gate@v1"
        or dict(goal.predicate.params) != {"required_votes": 2, "samples": 3}
        or verdict.result != "achieved"
        or verdict.source != "vlm"
        or verdict.flips != 0
        or len(verdict.evidence) != 1
    ):
        raise RuntimeDayCycleIntegrityError(
            "anchor-backed replay alias lacks a canonical scene-gate verdict"
        )
    evidence = verdict.evidence[0]
    parts = evidence.note.split("; ")
    if (
        len(parts) != 4
        or not parts[0].startswith("scene-gate quorum ")
        or not parts[1].startswith("frame=sha256:")
        or not parts[2].startswith("gate=sha256:")
        or not parts[3].startswith("uri=")
    ):
        raise RuntimeDayCycleIntegrityError(
            "anchor-backed verdict has malformed scene-gate evidence"
        )
    quorum = parts[0].removeprefix("scene-gate quorum ").split("/")
    if len(quorum) != 2 or not all(value.isdigit() for value in quorum):
        raise RuntimeDayCycleIntegrityError(
            "anchor-backed verdict has malformed scene-gate quorum"
        )
    positives, samples = (int(value) for value in quorum)
    if (
        samples != 3
        or positives not in {2, 3}
        or not math.isclose(
            verdict.confidence,
            positives / samples,
            rel_tol=0.0,
            abs_tol=1e-12,
        )
    ):
        raise RuntimeDayCycleIntegrityError(
            "anchor-backed verdict scene-gate quorum is inconsistent"
        )
    try:
        frame_digest = _sha256_hex(
            parts[1].removeprefix("frame=sha256:"),
            "scene frame digest",
        )
        gate_digest = _sha256_hex(
            parts[2].removeprefix("gate=sha256:"),
            "scene gate digest",
        )
    except ValueError as error:
        raise RuntimeDayCycleIntegrityError(
            "anchor-backed verdict has invalid scene evidence identities"
        ) from error
    gate_path, gate_bytes = _read_content_addressed(
        parts[3].removeprefix("uri="),
        gate_digest,
        _SCENE_GATE_SUFFIX,
        name="scene-gate evidence",
    )
    frame_path = gate_path.parent / f"{frame_digest}{_SCENE_FRAME_SUFFIX}"
    try:
        frame_bytes = frame_path.read_bytes()
    except OSError as error:
        raise RuntimeDayCycleIntegrityError(
            "scene-gate frame evidence cannot be read"
        ) from error
    if len(frame_bytes) != 640 * 360 * 3 or _sha256(frame_bytes) != frame_digest:
        raise RuntimeDayCycleIntegrityError(
            "scene-gate frame evidence does not match its content identity"
        )
    gate_payload = _canonical_json_artifact(
        gate_bytes,
        name="scene-gate evidence",
    )
    try:
        if set(gate_payload) != {
            "accepted",
            "invalid_samples",
            "required",
            "samples",
            "votes",
        }:
            raise ValueError("unexpected scene-gate fields")
        raw_votes = gate_payload["votes"]
        if not isinstance(raw_votes, list):
            raise TypeError("scene-gate votes must be a list")
        gate = SceneGateResult(
            accepted=gate_payload["accepted"],
            samples=gate_payload["samples"],
            required=gate_payload["required"],
            votes=tuple(InCourseScene.model_validate(item) for item in raw_votes),
            invalid_samples=gate_payload["invalid_samples"],
        )
    except (TypeError, ValueError) as error:
        raise RuntimeDayCycleIntegrityError(
            "scene-gate evidence payload is invalid"
        ) from error
    if (
        not gate.accepted
        or gate.samples != 3
        or gate.required != 2
        or sum(vote.in_course for vote in gate.votes) != positives
        or _canonical_bytes(gate.as_json()) != gate_bytes
    ):
        raise RuntimeDayCycleIntegrityError(
            "scene-gate evidence payload disagrees with the verdict"
        )
    return evidence.t_ms


def _checked_anchor_terminal_time(anchor: AnchorRecord) -> int:
    """Reopen the exact anchor artifact bound by one ledger receipt."""

    try:
        loaded = load_scene_anchor(anchor.manifest_ref)
    except SceneAnchorError as error:
        raise RuntimeDayCycleIntegrityError(
            "director-seed anchor artifact cannot be content-checked"
        ) from error
    manifest = loaded.manifest
    lineage = manifest.lineage
    origin_matches = (
        anchor.origin == "power_on"
        and isinstance(lineage.origin, PowerOnAnchorOrigin)
        and anchor.parent_anchor_id is None
        and anchor.parent_manifest_sha256 is None
        and anchor.parent_state_sha256 is None
    ) or (
        anchor.origin == "earned_anchor"
        and isinstance(lineage.origin, EarnedAnchorOrigin)
        and lineage.origin.anchor_id == anchor.parent_anchor_id
        and lineage.origin.manifest_sha256 == anchor.parent_manifest_sha256
        and lineage.origin.state_sha256 == anchor.parent_state_sha256
    )
    if (
        str(loaded.manifest_path)
        != str(Path(anchor.manifest_ref).expanduser().resolve(strict=False))
        or loaded.manifest_sha256 != anchor.manifest_sha256
        or manifest.anchor_id != anchor.anchor_id
        or manifest.state_sha256 != anchor.state_sha256
        or lineage.lineage_id != anchor.lineage_id
        or lineage.run_id != anchor.run_id
        or lineage.place_node != anchor.place_node
        or lineage.episode_meta != anchor.episode
        or lineage.observed_t_game_ms != anchor.observed_t_game_ms
        or not origin_matches
    ):
        raise RuntimeDayCycleIntegrityError(
            "director-seed anchor artifact disagrees with its ledger lineage"
        )
    return manifest.t_game_ms


def _anchor_backed_replay_authority(
    records: tuple[LedgerRecord, ...],
    record: LedgerRecord,
    goal_receipt: LedgerRecord,
    goal: GoalSpec,
    verdict: Verdict,
) -> AnchorBackedReplayAuthority | None:
    """Resolve only the durable director-seed alias minted by scene admission."""

    if goal.predicate.checker_id != "sm64/in_course_scene_gate@v1":
        return None
    standing_goal_records = tuple(
        candidate
        for candidate in records
        if candidate.kind == "goal"
        and isinstance(candidate.payload, GoalSpec)
        and candidate.payload.goal_id == goal.goal_id
    )
    if (
        len(standing_goal_records) != 1
        or standing_goal_records[0] != goal_receipt
        or goal_receipt.payload != goal
        or goal_receipt.event_id != f"goal:{goal.goal_id}"
        or goal_receipt.sequence >= record.sequence
    ):
        raise RuntimeDayCycleIntegrityError(
            "anchor-backed verdict lacks one canonical prior standing scene goal"
        )
    episode_anchors = tuple(
        candidate
        for candidate in records
        if candidate.kind == "anchor"
        and isinstance(candidate.payload, AnchorRecord)
        and candidate.payload.episode.episode_id == verdict.episode_id
        and candidate.payload.episode.source == "director_seed"
        and candidate.sequence < record.sequence
    )
    if not episode_anchors:
        return None
    event_id = _seed_scene_replay_event_id(verdict.episode_id)
    audit_records = tuple(
        candidate for candidate in records if candidate.event_id == event_id
    )
    if len(audit_records) != 1:
        raise RuntimeDayCycleIntegrityError(
            "director-seed anchor verdict lacks one durable replay audit"
        )
    audit_record = audit_records[0]
    audit = audit_record.payload
    if (
        audit_record.kind != "audit"
        or not isinstance(audit, AuditRecord)
        or audit_record.sequence >= record.sequence
        or audit.subject_id != verdict.episode_id
        or audit.auditor != _SEED_SCENE_REPLAY_AUDITOR
        or audit.finding != _SEED_SCENE_REPLAY_FINDING
        or len(audit.evidence) != 1
    ):
        raise RuntimeDayCycleIntegrityError(
            "director-seed replay audit is not the canonical runtime receipt"
        )
    reference = audit.evidence[0]
    digest = reference.sha256.removeprefix("sha256:")
    if (
        audit.audit_id != f"seed_scene_replay_{digest}"
        or reference.note != _SEED_SCENE_REPLAY_NOTE
    ):
        raise RuntimeDayCycleIntegrityError(
            "director-seed replay audit evidence identity is incompatible"
        )
    _path, audit_bytes = _read_content_addressed(
        reference.uri,
        digest,
        _SEED_SCENE_REPLAY_SUFFIX,
        name="director-seed replay audit",
    )
    payload = _canonical_json_artifact(
        audit_bytes,
        name="director-seed replay audit",
    )
    if set(payload) != {
        "episode_id",
        "goal_id",
        "schema_version",
        "source_identity",
        "terminal_audit_sha256",
        "terminal_t_game_ms",
    }:
        raise RuntimeDayCycleIntegrityError(
            "director-seed replay audit has unexpected fields"
        )
    try:
        if type(payload["schema_version"]) is not int or payload["schema_version"] != 1:
            raise ValueError("unsupported replay audit schema")
        if payload["episode_id"] != verdict.episode_id:
            raise ValueError("replay audit episode mismatch")
        source_goal_id = _opaque(payload["goal_id"], "replay audit goal_id")
        terminal_t_game_ms = _count(
            payload["terminal_t_game_ms"],
            "replay audit terminal_t_game_ms",
        )
        terminal_audit_sha256 = _sha256_hex(
            payload["terminal_audit_sha256"],
            "replay audit terminal_audit_sha256",
        )
        raw_identity = payload["source_identity"]
        if not isinstance(raw_identity, list):
            raise TypeError("replay audit source_identity must be a list")
        source_identity = tuple(
            tuple(item) if isinstance(item, list) else item for item in raw_identity
        )
    except (TypeError, ValueError) as error:
        raise RuntimeDayCycleIntegrityError(
            "director-seed replay audit payload is invalid"
        ) from error
    if source_goal_id == verdict.goal_id:
        return None
    matching_anchors: list[LedgerRecord] = []
    for candidate in episode_anchors:
        anchor = candidate.payload
        assert isinstance(anchor, AnchorRecord)
        if (
            candidate.sequence < audit_record.sequence
            and _checked_anchor_terminal_time(anchor) == terminal_t_game_ms
        ):
            matching_anchors.append(candidate)
    if len(matching_anchors) != 1:
        raise RuntimeDayCycleIntegrityError(
            "director-seed replay audit does not bind one prior anchor lineage"
        )
    anchor_record = matching_anchors[0]
    anchor = anchor_record.payload
    assert isinstance(anchor, AnchorRecord)
    if anchor_record.event_id != f"anchor:{anchor.anchor_id}":
        raise RuntimeDayCycleIntegrityError(
            "director-seed anchor uses a noncanonical ledger identity"
        )
    try:
        authority = AnchorBackedReplayAuthority(
            episode_meta=anchor.episode,
            source_goal_id=source_goal_id,
            terminal_t_game_ms=terminal_t_game_ms,
            terminal_audit_sha256=terminal_audit_sha256,
            source_identity=source_identity,
        )
    except (TypeError, ValueError) as error:
        raise RuntimeDayCycleIntegrityError(
            "director-seed replay audit payload is invalid"
        ) from error
    terminal_t_game_ms = _scene_gate_terminal_time(goal, verdict)
    if (
        terminal_t_game_ms != authority.terminal_t_game_ms
        or reference.t_ms != authority.terminal_t_game_ms
    ):
        raise RuntimeDayCycleIntegrityError(
            "anchor, replay audit, and standing verdict terminal times disagree"
        )
    goal_records = tuple(
        candidate
        for candidate in records
        if candidate.kind == "goal"
        and isinstance(candidate.payload, GoalSpec)
        and candidate.payload.goal_id == authority.source_goal_id
        and candidate.event_id == f"goal:{authority.source_goal_id}"
        and candidate.sequence < audit_record.sequence
    )
    source_goal_receipt = _goal_receipt_before(
        records,
        goal_id=authority.source_goal_id,
        before_sequence=audit_record.sequence,
    )
    if len(goal_records) != 1 or source_goal_receipt != goal_records[0]:
        raise RuntimeDayCycleIntegrityError(
            "director-seed replay audit has no exact prior source goal"
        )
    seed_receipts = _seed_receipts_before(
        records,
        episode_id=verdict.episode_id,
        goal_id=authority.source_goal_id,
        after_sequence=source_goal_receipt.sequence,
        before_sequence=audit_record.sequence,
    )
    if seed_receipts is None or seed_receipts[1].sequence >= anchor_record.sequence:
        raise RuntimeDayCycleIntegrityError(
            "director-seed replay audit lacks its prior completed seed session"
        )
    if not (
        goal_receipt.sequence < seed_receipts[0].sequence
        and goal_receipt.sequence < anchor_record.sequence
        and goal_receipt.sequence < audit_record.sequence
    ):
        raise RuntimeDayCycleIntegrityError(
            "standing scene goal did not predate its source seed episode, "
            "anchor, and replay audit"
        )
    return authority


class ProductionDayCycleJobs:
    """Bind real hourly projections and injected live nightly components."""

    def __init__(
        self,
        *,
        root: str | Path,
        ledger: Ledger,
        archive: FrontierArchive,
        goal_embeddings: GoalEmbeddingProvider | None,
        verdict_durations: VerdictDurationProvider | None,
        place_courses: PlaceCourseResolver | None,
        auditor: AuditorCycleComponent | None = None,
        rm_labels: RMLabelRefreshComponent | None = None,
        curriculum: CurriculumCycleComponent | None = None,
        evaluator: FrozenPolicyEvaluationComponent | None = None,
        dashboard_callback: Callable[[], object] | None = None,
        ledger_event_sync: Callable[[], object] | None = None,
    ) -> None:
        if not isinstance(ledger, Ledger):
            raise TypeError("ledger must be the configured Ledger")
        if not isinstance(archive, FrontierArchive):
            raise TypeError("archive must be the configured FrontierArchive")
        for value, method, name in (
            (goal_embeddings, "embed_goal", "goal_embeddings"),
            (verdict_durations, "duration_ms_for", "verdict_durations"),
            (place_courses, "course_id_for", "place_courses"),
        ):
            if value is not None and not callable(getattr(value, method, None)):
                raise TypeError(f"{name} must provide {method}()")
        if dashboard_callback is not None and not callable(dashboard_callback):
            raise TypeError("dashboard_callback must be callable")
        if ledger_event_sync is not None and not callable(ledger_event_sync):
            raise TypeError("ledger_event_sync must be callable")
        selected_root = Path(root).expanduser().resolve(strict=False)
        selected_root.mkdir(parents=True, exist_ok=True)
        self.root = selected_root
        self.ledger = ledger
        self.archive = archive
        self.skill_library = SkillLibrary(selected_root / "skills.sqlite")
        try:
            # v2 uses conservative singleton partitions for scene-gated SM64
            # nodes. Keep the v1 files as immutable migration evidence and
            # reconstruct this projection from the verified source archive.
            self.place_graph = PlaceGraph(selected_root / "places-v2.sqlite")
            try:
                self._state = _JobState(selected_root / "job_state-v2.sqlite")
            except BaseException:
                self.place_graph.close()
                raise
        except BaseException:
            self.skill_library.close()
            raise
        self._goal_embeddings = goal_embeddings
        self._verdict_durations = verdict_durations
        self._place_courses = place_courses
        self._auditor = auditor
        self._rm_labels = rm_labels
        self._curriculum = curriculum
        self._evaluator = evaluator
        self._dashboard_callback = dashboard_callback
        self._ledger_event_sync = ledger_event_sync
        self._closed = False

    def bindings(self) -> DayCycleJobs:
        """Return the exact callback set consumed by either day-cycle scheduler."""

        if self._closed:
            raise RuntimeError("production day-cycle jobs are closed")
        return DayCycleJobs(
            consolidate_skill_stats=self.consolidate_skill_stats,
            consolidate_place_graph=self.consolidate_place_graph,
            run_auditor=self.run_auditor,
            refresh_rm_labels=self.refresh_rm_labels,
            update_curriculum=self.update_curriculum,
            run_evaluation=self.run_evaluation,
            render_dashboard=self.render_dashboard,
        )

    def close(self) -> None:
        if self._closed:
            return
        self._state.close()
        self.place_graph.close()
        self.skill_library.close()
        self._closed = True

    def __enter__(self) -> "ProductionDayCycleJobs":
        if self._closed:
            raise RuntimeError("production day-cycle jobs are closed")
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    @staticmethod
    def _invocation(job: str) -> DayCycleInvocation:
        invocation = current_day_cycle_invocation()
        if invocation is None:
            raise RuntimeDayCycleIntegrityError(
                f"{job} lacks a durable day-cycle invocation"
            )
        if invocation.callback != job:
            raise RuntimeDayCycleIntegrityError(
                f"durable callback {invocation.callback!r} invoked job {job!r}"
            )
        return invocation

    def _existing_audit(self, invocation: DayCycleInvocation) -> bool:
        event_id = f"audit:{invocation.idempotency_key}"
        existing = self.ledger.get(event_id)
        if existing is None:
            return False
        if (
            existing.kind != "audit"
            or not isinstance(existing.payload, AuditRecord)
            or existing.payload.auditor != _AUDITOR_ID
            or existing.payload.subject_id != invocation.idempotency_key
        ):
            raise RuntimeDayCycleIntegrityError(
                "durable day-cycle audit identity belongs to incompatible evidence"
            )
        if len(existing.payload.evidence) != 1:
            raise RuntimeDayCycleIntegrityError(
                "durable day-cycle audit must name exactly one evidence artifact"
            )
        reference = existing.payload.evidence[0]
        digest = reference.sha256.removeprefix("sha256:")
        expected = self.root / "evidence" / f"sha256-{digest}.json"
        if reference.uri != expected.as_uri() or not expected.is_file():
            raise RuntimeDayCycleIntegrityError(
                "durable day-cycle audit evidence is missing or has a foreign URI"
            )
        if _sha256(expected.read_bytes()) != digest:
            raise RuntimeDayCycleIntegrityError(
                "durable day-cycle audit evidence digest does not match"
            )
        # A process can die after the immutable ledger append commits but
        # before an in-memory/runtime counter observes the new head.  Retry
        # that synchronization even though the durable job itself is complete.
        if self._ledger_event_sync is not None:
            self._ledger_event_sync()
        return True

    def _stored_or_none(
        self,
        invocation: DayCycleInvocation,
        job: str,
    ) -> dict[str, object] | None:
        if self._existing_audit(invocation):
            return {}
        stored = self._state.outcome(invocation.idempotency_key, job)
        return None if stored is None else _require_outcome(stored, job)

    def consolidate_skill_stats(self) -> None:
        job = "consolidate_skill_stats"
        invocation = self._invocation(job)
        stored = self._stored_or_none(invocation, job)
        if stored == {}:
            return
        if stored is not None:
            self._publish(invocation, stored)
            return
        provider = self._goal_embeddings
        if provider is None:
            raise RuntimeDayCycleCapabilityError(
                "consolidate_skill_stats requires a live goal embedding provider"
            )
        durations = self._verdict_durations
        if durations is None:
            raise RuntimeDayCycleCapabilityError(
                "consolidate_skill_stats requires a live verdict duration provider"
            )

        all_records, source_hash = _verified_ledger_snapshot(self.ledger)
        previous = self._state.ledger_high_water()
        if previous > len(all_records):
            raise RuntimeDayCycleIntegrityError(
                "skill ingest high-water is ahead of the verified ledger"
            )
        records = tuple(record for record in all_records if record.sequence > previous)
        goals: dict[str, tuple[LedgerRecord, GoalSpec]] = {}
        histories: dict[tuple[str, str], list[LedgerRecord]] = {}
        changed_histories: set[tuple[str, str]] = set()
        for record in all_records:
            if record.kind == "goal":
                if not isinstance(record.payload, GoalSpec):
                    raise RuntimeDayCycleIntegrityError(
                        "ledger goal row has the wrong payload type"
                    )
                prior = goals.get(record.payload.goal_id)
                if prior is not None and prior[1] != record.payload:
                    raise RuntimeDayCycleIntegrityError(
                        f"durable goal identity {record.payload.goal_id!r} is ambiguous"
                    )
                if prior is None:
                    goals[record.payload.goal_id] = (record, record.payload)
            if record.kind != "verdict":
                continue
            if not isinstance(record.payload, Verdict):
                raise RuntimeDayCycleIntegrityError(
                    "ledger verdict row has the wrong payload type"
                )
            identity = (record.payload.episode_id, record.payload.goal_id)
            histories.setdefault(identity, []).append(record)
            if record.sequence > previous:
                changed_histories.add(identity)
        entries = self.archive.entries()
        prior_skill_ids = {skill.skill_id for skill in self.skill_library.skills()}
        prior_attempt_ids = {
            attempt.attempt_id for attempt in self.skill_library.attempts()
        }
        verdicts_seen = 0
        eligible = 0
        ignored_undecided = 0
        ignored_unstable = 0
        cross_source_disagreements = 0
        histories_with_flips = 0
        materialized_attempts: set[str] = set()
        materialized_skills: set[str] = set()
        for identity in sorted(changed_histories):
            history = histories[identity]
            verdicts_seen += sum(record.sequence > previous for record in history)
            verdicts = tuple(record.payload for record in history)
            if any(not isinstance(verdict, Verdict) for verdict in verdicts):
                raise AssertionError("verdict history payload type changed")
            decisive = tuple(
                verdict for verdict in verdicts if verdict.result != "undecided"
            )
            has_flip = any(verdict.flips != 0 for verdict in verdicts)
            has_disagreement = len({verdict.result for verdict in decisive}) > 1
            cross_source_disagreement = any(
                left.source != right.source and left.result != right.result
                for index, left in enumerate(decisive)
                for right in decisive[index + 1 :]
            )
            histories_with_flips += int(has_flip)
            cross_source_disagreements += int(cross_source_disagreement)
            if has_flip or has_disagreement:
                ignored_unstable += 1
                continue
            record = history[-1]
            verdict = record.payload
            assert isinstance(verdict, Verdict)
            if verdict.result == "undecided":
                ignored_undecided += 1
                continue
            if not decisive:
                raise AssertionError(
                    "decisive verdict history unexpectedly became empty"
                )
            goal_row = goals.get(verdict.goal_id)
            if goal_row is None or goal_row[0].sequence >= history[0].sequence:
                raise RuntimeDayCycleIntegrityError(
                    f"verdict history at sequence {record.sequence} has no prior goal"
                )
            goal_receipt = goal_row[0]
            goal = goal_row[1]
            # Resolve every replay-backed value before mutating the derived
            # skill stores.  A missing terminal row or malformed timeline is
            # an integrity failure, not permission to leave a zero-attempt
            # skill definition behind before the durable invocation retries.
            exact_source = getattr(durations, "has_exact_source", None)
            needs_anchor_authority = callable(exact_source) and not exact_source(
                goal,
                verdict,
            )
            replay_authority = (
                _anchor_backed_replay_authority(
                    all_records,
                    record,
                    goal_receipt,
                    goal,
                    verdict,
                )
                if needs_anchor_authority
                else None
            )
            if replay_authority is None:
                raw_duration = durations.duration_ms_for(goal, verdict)
            else:
                anchored_duration = getattr(
                    durations,
                    "duration_ms_for_anchor",
                    None,
                )
                if not callable(anchored_duration):
                    raise RuntimeDayCycleCapabilityError(
                        "consolidate_skill_stats requires anchor-backed replay "
                        "duration support"
                    )
                raw_duration = anchored_duration(
                    goal,
                    verdict,
                    replay_authority,
                )
            duration_ms = _count(
                raw_duration,
                "verdict duration",
            )
            context_sig = self._state.skill_context(
                goal,
                _goal_context_signature(goal, entries),
            )
            skill_id = _skill_id(goal, context_sig)
            embedding = _validated_goal_embedding(provider.embed_goal(goal))
            self.skill_library.register(
                SkillRecord(
                    skill_id=skill_id,
                    name=goal.text,
                    goal_embedding=embedding,
                    context_sig=context_sig,
                    n=0,
                    n_success=0,
                    dur_ms_p50=0,
                )
            )
            attempt_id = _attempt_id(verdict, context_sig)
            self.skill_library.record_attempt(
                skill_id,
                success=verdict.result == "achieved",
                duration_ms=duration_ms,
                attempt_id=attempt_id,
            )
            eligible += 1
            materialized_skills.add(skill_id)
            materialized_attempts.add(attempt_id)

        skill_verification = self.skill_library.verify_integrity()
        high_water = all_records[-1].sequence if all_records else 0
        payload = _outcome_payload(
            job=job,
            component="skill_library_ledger_projector",
            status="completed",
            counts={
                "eligible_verdicts": eligible,
                "cross_source_decisive_disagreements": cross_source_disagreements,
                "histories_with_flips": histories_with_flips,
                "ignored_undecided_verdicts": ignored_undecided,
                "ignored_unstable_verdicts": ignored_unstable,
                "ledger_records_scanned": len(records),
                "new_attempts": len(materialized_attempts - prior_attempt_ids),
                "new_skills": len(materialized_skills - prior_skill_ids),
                "total_attempts": skill_verification.attempt_count,
                "total_skills": skill_verification.skill_count,
                "verdict_histories_seen": len(changed_histories),
                "verdicts_seen": verdicts_seen,
            },
            high_water=f"ledger_sequence:{high_water}",
            details={
                "ledger_head_sha256": source_hash,
                "previous_ledger_sequence": previous,
            },
        )
        self._state.commit_ledger_outcome(
            invocation_key=invocation.idempotency_key,
            job=job,
            previous_high_water=previous,
            high_water=high_water,
            payload=payload,
        )
        self._publish(invocation, payload)

    def consolidate_place_graph(self) -> None:
        job = "consolidate_place_graph"
        invocation = self._invocation(job)
        stored = self._stored_or_none(invocation, job)
        if stored == {}:
            return
        if stored is not None:
            self._publish(invocation, stored)
            return
        resolver = self._place_courses
        if resolver is None:
            raise RuntimeDayCycleCapabilityError(
                "consolidate_place_graph requires a live place-course resolver"
            )
        entries, archive_verification = _verified_archive_snapshot(self.archive)
        previous = self._state.archive_entries()
        current_digests: dict[str, str] = {}
        new_digests: dict[str, str] = {}
        new_nodes = 0
        for entry in entries:
            digest = _sha256(_canonical_bytes(_entry_payload(entry)))
            current_digests[entry.entry_id] = digest
            course_id = _opaque(resolver.course_id_for(entry), "course_id")
            prior_digest = previous.get(entry.entry_id)
            if prior_digest is not None:
                if prior_digest != digest:
                    raise RuntimeDayCycleIntegrityError(
                        f"frontier entry {entry.entry_id!r} changed after ingest"
                    )
                try:
                    self.place_graph.add_node(entry.place_node, course_id=course_id)
                except PlaceGraphConflictError as error:
                    raise RuntimeDayCycleIntegrityError(
                        f"place-course projection changed for {entry.entry_id!r}"
                    ) from error
                continue
            if self.place_graph.get_node(entry.place_node.node_id) is None:
                new_nodes += 1
            try:
                self.place_graph.add_node(entry.place_node, course_id=course_id)
            except PlaceGraphConflictError as error:
                raise RuntimeDayCycleIntegrityError(
                    f"place-course projection conflicts for {entry.entry_id!r}"
                ) from error
            new_digests[entry.entry_id] = digest
        missing = set(previous) - set(current_digests)
        if missing:
            raise RuntimeDayCycleIntegrityError(
                f"frontier archive lost previously ingested entries: {sorted(missing)!r}"
            )
        combined = {**previous, **new_digests}
        graph_verification = self.place_graph.verify_integrity()
        payload = _outcome_payload(
            job=job,
            component="frontier_place_graph_projector",
            status="completed",
            counts={
                "archive_entries_seen": len(entries),
                "new_archive_entries": len(new_digests),
                "new_place_nodes": new_nodes,
                "total_place_edges": graph_verification.edge_count,
                "total_place_nodes": graph_verification.node_count,
                "total_traversals": graph_verification.traversal_count,
            },
            high_water=_archive_high_water(combined),
            details={
                "archive_entry_count": archive_verification.entry_count,
                "archive_lineage_count": archive_verification.lineage_count,
            },
        )
        self._state.commit_archive_outcome(
            invocation_key=invocation.idempotency_key,
            job=job,
            previous_entries=previous,
            new_entries=new_digests,
            payload=payload,
        )
        self._publish(invocation, payload)

    def run_auditor(self) -> None:
        self._run_component(
            "run_auditor",
            self._auditor,
            "run_auditor",
            "live Auditor",
        )

    def refresh_rm_labels(self) -> None:
        self._run_component(
            "refresh_rm_labels",
            self._rm_labels,
            "refresh_rm_labels",
            "live reward-model label refresher",
        )

    def update_curriculum(self) -> None:
        self._run_component(
            "update_curriculum",
            self._curriculum,
            "update_curriculum",
            "live curriculum updater",
        )

    def run_evaluation(self) -> None:
        self._run_component(
            "run_evaluation",
            self._evaluator,
            "run_frozen_policy_evaluation",
            "live frozen-policy evaluator",
        )

    def _run_component(
        self,
        job: str,
        component: object | None,
        method_name: str,
        capability_name: str,
    ) -> None:
        invocation = self._invocation(job)
        stored = self._stored_or_none(invocation, job)
        if stored == {}:
            return
        if stored is not None:
            self._publish(invocation, stored)
            return
        method = None if component is None else getattr(component, method_name, None)
        if not callable(method):
            raise RuntimeDayCycleCapabilityError(
                f"{job} requires a bound {capability_name}"
            )
        result = method(invocation)
        if not isinstance(result, LiveDayCycleResult):
            raise TypeError(
                f"{capability_name} must return LiveDayCycleResult, "
                f"got {type(result).__name__}"
            )
        payload = _outcome_payload(
            job=job,
            component=result.component,
            status=result.status,
            counts=result.counts,
            high_water=result.high_water,
            details=result.details,
        )
        self._state.store_outcome(invocation.idempotency_key, job, payload)
        self._publish(invocation, payload)

    def render_dashboard(self) -> None:
        job = "render_dashboard"
        invocation = self._invocation(job)
        stored = self._stored_or_none(invocation, job)
        if stored == {}:
            return
        if stored is not None:
            self._publish(invocation, stored)
            return
        callback = self._dashboard_callback
        if callback is None:
            raise RuntimeDayCycleCapabilityError(
                "render_dashboard requires a bound live dashboard renderer"
            )
        callback()
        payload = _outcome_payload(
            job=job,
            component="runtime_dashboard_renderer",
            status="completed",
            counts={"dashboards_rendered": 1},
            high_water=invocation.cycle_key,
            details={},
        )
        self._state.store_outcome(invocation.idempotency_key, job, payload)
        self._publish(invocation, payload)

    def _publish(
        self,
        invocation: DayCycleInvocation,
        outcome: Mapping[str, object],
    ) -> None:
        job = invocation.callback
        selected = _require_outcome(outcome, job)
        evidence_payload = {
            "cadence": invocation.cadence,
            "component": selected["component"],
            "counts": selected["counts"],
            "cycle_key": invocation.cycle_key,
            "details": selected["details"],
            "due_at_utc": invocation.due_at_utc.isoformat(),
            "high_water": selected["high_water"],
            "idempotency_key": invocation.idempotency_key,
            "job": job,
            "schema_version": 1,
            "status": selected["status"],
        }
        content = _canonical_bytes(evidence_payload)
        digest = _sha256(content)
        evidence = self.root / "evidence" / f"sha256-{digest}.json"
        evidence.parent.mkdir(parents=True, exist_ok=True)
        if evidence.exists():
            if evidence.read_bytes() != content:
                raise RuntimeDayCycleIntegrityError(
                    f"content-addressed day-cycle evidence is corrupt: {evidence}"
                )
        else:
            atomic_write_bytes(evidence, content)
            if evidence.read_bytes() != content:
                raise RuntimeDayCycleIntegrityError(
                    "content-addressed day-cycle evidence verification failed"
                )

        counts = cast(Mapping[str, int], selected["counts"])
        count_text = (
            ", ".join(f"{name}={value}" for name, value in sorted(counts.items()))
            or "no_counts=0"
        )
        audit_digest = _sha256(invocation.idempotency_key.encode("utf-8"))
        audit = AuditRecord(
            audit_id=f"day_cycle_{audit_digest[:32]}",
            subject_id=invocation.idempotency_key,
            auditor=_AUDITOR_ID,
            finding=(
                f"{job} {selected['status']}; {count_text}; "
                f"high_water={selected['high_water']}; evidence_sha256={digest}."
            ),
            evidence=(
                EvidenceRef(
                    uri=evidence.as_uri(),
                    sha256=f"sha256:{digest}",
                    note=(
                        "Canonical production day-cycle result with exact counts, "
                        "source high-water, and component identity"
                    ),
                ),
            ),
        )
        self.ledger.append_audit(
            audit,
            event_id=f"audit:{invocation.idempotency_key}",
        )
        if self._ledger_event_sync is not None:
            self._ledger_event_sync()


__all__ = [
    "AnchorBackedReplayAuthority",
    "AuditorCycleComponent",
    "CurriculumCycleComponent",
    "FrozenPolicyEvaluationComponent",
    "GoalEmbeddingProvider",
    "LiveDayCycleResult",
    "PlaceCourseResolver",
    "ProductionDayCycleJobs",
    "RMLabelRefreshComponent",
    "RuntimeDayCycleCapabilityError",
    "RuntimeDayCycleError",
    "RuntimeDayCycleIntegrityError",
    "VerdictDurationProvider",
]
