"""Persistent frontier states with archive-owned reachability capabilities.

The archive never accepts an ``agent_reached`` flag.  A state can be published
only through a lineage minted by this archive and activated for one exact live
device.  Tier-A completion also loads and content-checks the journaled artifact
before admitting its reference.  Consumers receive handles owned by the open
archive; stale or foreign handles fail closed.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
from threading import RLock
from typing import Iterator, Literal
from uuid import uuid4

import numpy as np

from autodidact.contracts import EpisodeMeta, GoalSpec, PlaceNode
from autodidact.culture.scene_anchor import (
    AnchorRuntimeLineage,
    EarnedAnchorOrigin,
    PowerOnAnchorOrigin,
    load_scene_anchor,
)


ArchiveTier = Literal["A", "B", "C"]
_SCHEMA_VERSION = "2"


class FrontierArchiveError(RuntimeError):
    """Base class for frontier-archive failures."""


class ForeignArchiveHandleError(FrontierArchiveError, ValueError):
    """A capability was not issued by this open archive instance."""


class FrontierArchiveConflictError(FrontierArchiveError):
    """An immutable archive identity was reused inconsistently."""


def _require_opaque(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ValueError(
            f"{field_name} must be a non-empty string without edge whitespace"
        )
    return value


def _require_nonnegative_int(value: object, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field_name} must be a non-negative integer")
    return value


def _require_sha256(value: object, field_name: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{field_name} must be 64 lowercase SHA-256 hex characters")
    return value


def _require_anchor_id(value: object) -> str:
    if not isinstance(value, str) or not value.startswith("anchor_"):
        raise ValueError("anchor_id must be a content-addressed anchor identifier")
    _require_sha256(value[len("anchor_") :], "anchor_id digest")
    return value


def _require_manifest_path(value: object) -> str:
    manifest_ref = _require_opaque(value, "manifest_ref")
    selected = Path(manifest_ref).expanduser()
    if not selected.is_absolute():
        raise ValueError("capture-intent manifest_ref must be an absolute path")
    return os.path.abspath(selected)


def _canonical_json(value: object) -> str:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def _copy_place(node: PlaceNode) -> PlaceNode:
    if type(node) is not PlaceNode:
        raise TypeError("place_node must be the canonical PlaceNode contract")
    return PlaceNode.model_validate(node.model_dump(mode="json"))


def _archive_key(node: PlaceNode) -> str:
    embedding = node.embedding
    if (
        not isinstance(embedding, np.ndarray)
        or embedding.dtype != np.dtype(np.float32)
        or embedding.shape != (384,)
        or not np.isfinite(embedding).all()
    ):
        raise ValueError("place embedding must be finite float32[384]")
    digest = hashlib.sha256()
    digest.update(b"autodidact.frontier-place\0")
    digest.update(node.node_id.encode("utf-8"))
    digest.update(b"\0")
    digest.update(np.ascontiguousarray(embedding).tobytes(order="C"))
    return digest.hexdigest()


def _same_entry(left: "EarnedState", right: "EarnedState") -> bool:
    left_place = left.place_node
    right_place = right.place_node
    return (
        left.entry_id == right.entry_id
        and left.archive_key == right.archive_key
        and left.lineage_id == right.lineage_id
        and left.root_entry_id == right.root_entry_id
        and left.observed_at_ms == right.observed_at_ms
        and left.return_reference == right.return_reference
        and left_place.node_id == right_place.node_id
        and left_place.thumb_ref == right_place.thumb_ref
        and left_place.name == right_place.name
        and left_place.visits == right_place.visits
        and np.array_equal(left_place.embedding, right_place.embedding)
    )


@dataclass(frozen=True, slots=True, init=False)
class ReachabilityLineage:
    """Immutable provenance plus a one-process, one-use activation grant."""

    lineage_id: str
    run_id: str
    episode_meta: EpisodeMeta
    root_entry_id: str | None
    _owner_token: object = field(repr=False, compare=False)
    _activation_token: object | None = field(repr=False, compare=False)

    @classmethod
    def _create(
        cls,
        *,
        lineage_id: str,
        run_id: str,
        episode_meta: EpisodeMeta,
        root_entry_id: str | None,
        owner_token: object,
        activation_token: object | None = None,
    ) -> "ReachabilityLineage":
        value = object.__new__(cls)
        object.__setattr__(value, "lineage_id", lineage_id)
        object.__setattr__(value, "run_id", run_id)
        object.__setattr__(value, "episode_meta", episode_meta)
        object.__setattr__(value, "root_entry_id", root_entry_id)
        object.__setattr__(value, "_owner_token", owner_token)
        object.__setattr__(value, "_activation_token", activation_token)
        return value


@dataclass(frozen=True, slots=True, init=False)
class TierACaptureIntent:
    """Durable authorization for one runtime Tier-A artifact publication.

    The intent is written before the device is asked to persist state.  It
    deliberately contains the complete immutable reachability context and the
    exact manifest destination, so restart recovery never needs to discover or
    trust files by scanning an artifact directory.
    """

    intent_id: str
    lineage_id: str
    run_id: str
    episode_meta: EpisodeMeta
    root_entry_id: str | None
    archive_key: str
    place_node: PlaceNode
    observed_at_ms: int
    manifest_ref: str
    _owner_token: object = field(repr=False, compare=False)

    @classmethod
    def _create(
        cls,
        *,
        intent_id: str,
        lineage_id: str,
        run_id: str,
        episode_meta: EpisodeMeta,
        root_entry_id: str | None,
        archive_key: str,
        place_node: PlaceNode,
        observed_at_ms: int,
        manifest_ref: str,
        owner_token: object,
    ) -> "TierACaptureIntent":
        value = object.__new__(cls)
        object.__setattr__(value, "intent_id", intent_id)
        object.__setattr__(value, "lineage_id", lineage_id)
        object.__setattr__(value, "run_id", run_id)
        object.__setattr__(value, "episode_meta", episode_meta)
        object.__setattr__(value, "root_entry_id", root_entry_id)
        object.__setattr__(value, "archive_key", archive_key)
        object.__setattr__(value, "place_node", _copy_place(place_node))
        object.__setattr__(value, "observed_at_ms", observed_at_ms)
        object.__setattr__(value, "manifest_ref", manifest_ref)
        object.__setattr__(value, "_owner_token", owner_token)
        return value


def _same_capture_intent(
    left: TierACaptureIntent,
    right: TierACaptureIntent,
) -> bool:
    left_place = left.place_node
    right_place = right.place_node
    return (
        left.intent_id == right.intent_id
        and left.lineage_id == right.lineage_id
        and left.run_id == right.run_id
        and left.episode_meta == right.episode_meta
        and left.root_entry_id == right.root_entry_id
        and left.archive_key == right.archive_key
        and left.observed_at_ms == right.observed_at_ms
        and left.manifest_ref == right.manifest_ref
        and left_place.node_id == right_place.node_id
        and left_place.thumb_ref == right_place.thumb_ref
        and left_place.name == right_place.name
        and left_place.visits == right_place.visits
        and np.array_equal(left_place.embedding, right_place.embedding)
    )


@dataclass(frozen=True, slots=True)
class TierAAnchorReference:
    """Typed receipt from runtime anchor publication.

    ``anchor_id`` is the durable provenance identity and ``manifest_ref`` is
    the durable resolver input. Device-local restore slots are deliberately
    absent: a target device must resolve the checked manifest for each start.
    """

    anchor_id: str
    manifest_ref: str
    manifest_sha256: str
    state_sha256: str
    runtime_lineage: AnchorRuntimeLineage

    def __post_init__(self) -> None:
        object.__setattr__(self, "anchor_id", _require_anchor_id(self.anchor_id))
        object.__setattr__(
            self, "manifest_ref", _require_opaque(self.manifest_ref, "manifest_ref")
        )
        object.__setattr__(
            self,
            "manifest_sha256",
            _require_sha256(self.manifest_sha256, "manifest_sha256"),
        )
        object.__setattr__(
            self,
            "state_sha256",
            _require_sha256(self.state_sha256, "state_sha256"),
        )
        if not isinstance(self.runtime_lineage, AnchorRuntimeLineage):
            raise TypeError("runtime_lineage must be an AnchorRuntimeLineage")


@dataclass(frozen=True, slots=True)
class NavigationReference:
    """Tier-B/C return plan expressed as a normal legible goal."""

    tier: Literal["B", "C"]
    goal: GoalSpec

    def __post_init__(self) -> None:
        if self.tier not in {"B", "C"}:
            raise ValueError("navigation tier must be B or C")
        if type(self.goal) is not GoalSpec:
            raise TypeError("navigation goal must be the canonical GoalSpec")
        if self.goal.context.save_slot is not None:
            raise ValueError("navigation goals cannot carry a Tier-A save slot")


ReturnReference = TierAAnchorReference | NavigationReference


@dataclass(frozen=True, slots=True, init=False)
class EarnedState:
    """An immutable reached-state handle owned by one open archive."""

    entry_id: str
    archive_key: str
    lineage_id: str
    root_entry_id: str | None
    place_node: PlaceNode
    observed_at_ms: int
    return_reference: ReturnReference
    _owner_token: object = field(repr=False, compare=False)

    @classmethod
    def _create(
        cls,
        *,
        entry_id: str,
        archive_key: str,
        lineage_id: str,
        root_entry_id: str | None,
        place_node: PlaceNode,
        observed_at_ms: int,
        return_reference: ReturnReference,
        owner_token: object,
    ) -> "EarnedState":
        value = object.__new__(cls)
        object.__setattr__(value, "entry_id", entry_id)
        object.__setattr__(value, "archive_key", archive_key)
        object.__setattr__(value, "lineage_id", lineage_id)
        object.__setattr__(value, "root_entry_id", root_entry_id)
        object.__setattr__(value, "place_node", _copy_place(place_node))
        object.__setattr__(value, "observed_at_ms", observed_at_ms)
        object.__setattr__(value, "return_reference", return_reference)
        object.__setattr__(value, "_owner_token", owner_token)
        return value

    @property
    def tier(self) -> ArchiveTier:
        reference = self.return_reference
        return "A" if isinstance(reference, TierAAnchorReference) else reference.tier

    @property
    def anchor_ref(self) -> str | None:
        reference = self.return_reference
        return (
            reference.anchor_id if isinstance(reference, TierAAnchorReference) else None
        )

    @property
    def manifest_ref(self) -> str | None:
        reference = self.return_reference
        return (
            reference.manifest_ref
            if isinstance(reference, TierAAnchorReference)
            else None
        )

    @property
    def navigation_goal(self) -> GoalSpec | None:
        reference = self.return_reference
        return reference.goal if isinstance(reference, NavigationReference) else None

    @property
    def goal_save_slot(self) -> str | None:
        """Save-slot value a GoalSpec must use for this context."""

        return self.anchor_ref


@dataclass(frozen=True, slots=True)
class FrontierArchiveVerification:
    lineage_count: int
    entry_count: int


class FrontierArchive:
    """Append-only SQLite index of states reached during live internal play."""

    def __init__(self, database_path: str | Path, *, timeout_s: float = 30.0) -> None:
        if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)):
            raise TypeError("timeout_s must be a positive number")
        if not math.isfinite(float(timeout_s)) or float(timeout_s) <= 0.0:
            raise ValueError("timeout_s must be finite and positive")
        self.database_path = Path(database_path).expanduser().resolve()
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = RLock()
        self._owner_token = object()
        self._pending_lineage_activations: dict[str, object] = {}
        self._active_lineages: dict[str, tuple[object, object]] = {}
        self._closed = False
        self._connection = sqlite3.connect(
            self.database_path,
            timeout=float(timeout_s),
            isolation_level=None,
            check_same_thread=False,
        )
        self._connection.row_factory = sqlite3.Row
        try:
            self._connection.execute("PRAGMA foreign_keys = ON")
            self._connection.execute("PRAGMA journal_mode = WAL")
            self._connection.execute("PRAGMA synchronous = FULL")
            self._initialize_schema()
        except BaseException:
            self._connection.close()
            self._closed = True
            raise

    def _initialize_schema(self) -> None:
        statements = (
            """
            CREATE TABLE IF NOT EXISTS frontier_metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            ) WITHOUT ROWID
            """,
            """
            CREATE TABLE IF NOT EXISTS reachability_lineages (
                lineage_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                episode_meta_json TEXT NOT NULL,
                root_entry_id TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY(root_entry_id) REFERENCES frontier_entries(entry_id)
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS frontier_entries (
                entry_id TEXT PRIMARY KEY,
                archive_key TEXT NOT NULL UNIQUE,
                anchor_id TEXT UNIQUE,
                lineage_id TEXT NOT NULL,
                root_entry_id TEXT,
                place_node_json TEXT NOT NULL,
                observed_at_ms INTEGER NOT NULL CHECK(observed_at_ms >= 0),
                tier TEXT NOT NULL CHECK(tier IN ('A', 'B', 'C')),
                return_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                CHECK (
                    (tier = 'A' AND anchor_id IS NOT NULL)
                    OR (tier IN ('B', 'C') AND anchor_id IS NULL)
                ),
                FOREIGN KEY(lineage_id) REFERENCES reachability_lineages(lineage_id),
                FOREIGN KEY(root_entry_id) REFERENCES frontier_entries(entry_id)
            )
            """,
            """
            CREATE INDEX IF NOT EXISTS frontier_entries_place
            ON frontier_entries(archive_key)
            """,
            """
            CREATE TABLE IF NOT EXISTS tier_a_capture_intents (
                intent_id TEXT PRIMARY KEY,
                lineage_id TEXT NOT NULL,
                run_id TEXT NOT NULL,
                episode_meta_json TEXT NOT NULL,
                root_entry_id TEXT,
                archive_key TEXT NOT NULL,
                place_node_json TEXT NOT NULL,
                observed_at_ms INTEGER NOT NULL CHECK(observed_at_ms >= 0),
                manifest_ref TEXT NOT NULL UNIQUE,
                created_at TEXT NOT NULL,
                FOREIGN KEY(lineage_id)
                    REFERENCES reachability_lineages(lineage_id),
                FOREIGN KEY(root_entry_id) REFERENCES frontier_entries(entry_id)
            )
            """,
            """
            CREATE INDEX IF NOT EXISTS tier_a_capture_intents_place
            ON tier_a_capture_intents(archive_key)
            """,
            """
            CREATE TABLE IF NOT EXISTS tier_a_capture_resolutions (
                intent_id TEXT PRIMARY KEY,
                outcome TEXT NOT NULL CHECK(outcome IN ('completed', 'abandoned')),
                entry_id TEXT UNIQUE,
                reason TEXT,
                resolved_at TEXT NOT NULL,
                CHECK (
                    (outcome = 'completed' AND entry_id IS NOT NULL AND reason IS NULL)
                    OR
                    (outcome = 'abandoned' AND entry_id IS NULL AND reason IS NOT NULL)
                ),
                FOREIGN KEY(intent_id) REFERENCES tier_a_capture_intents(intent_id),
                FOREIGN KEY(entry_id) REFERENCES frontier_entries(entry_id)
            )
            """,
            """
            CREATE TRIGGER IF NOT EXISTS frontier_entries_no_update
            BEFORE UPDATE ON frontier_entries BEGIN
                SELECT RAISE(ABORT, 'frontier entries are immutable');
            END
            """,
            """
            CREATE TRIGGER IF NOT EXISTS frontier_entries_no_delete
            BEFORE DELETE ON frontier_entries BEGIN
                SELECT RAISE(ABORT, 'frontier entries are append-only');
            END
            """,
            """
            CREATE TRIGGER IF NOT EXISTS reachability_lineages_no_update
            BEFORE UPDATE ON reachability_lineages BEGIN
                SELECT RAISE(ABORT, 'reachability lineages are immutable');
            END
            """,
            """
            CREATE TRIGGER IF NOT EXISTS reachability_lineages_no_delete
            BEFORE DELETE ON reachability_lineages BEGIN
                SELECT RAISE(ABORT, 'reachability lineages are append-only');
            END
            """,
            """
            CREATE TRIGGER IF NOT EXISTS tier_a_capture_intents_no_update
            BEFORE UPDATE ON tier_a_capture_intents BEGIN
                SELECT RAISE(ABORT, 'capture intents are immutable');
            END
            """,
            """
            CREATE TRIGGER IF NOT EXISTS tier_a_capture_intents_no_delete
            BEFORE DELETE ON tier_a_capture_intents BEGIN
                SELECT RAISE(ABORT, 'capture intents are append-only');
            END
            """,
            """
            CREATE TRIGGER IF NOT EXISTS tier_a_capture_resolutions_no_update
            BEFORE UPDATE ON tier_a_capture_resolutions BEGIN
                SELECT RAISE(ABORT, 'capture resolutions are immutable');
            END
            """,
            """
            CREATE TRIGGER IF NOT EXISTS tier_a_capture_resolutions_no_delete
            BEFORE DELETE ON tier_a_capture_resolutions BEGIN
                SELECT RAISE(ABORT, 'capture resolutions are append-only');
            END
            """,
            """
            CREATE TRIGGER IF NOT EXISTS frontier_metadata_no_update
            BEFORE UPDATE ON frontier_metadata BEGIN
                SELECT RAISE(ABORT, 'frontier metadata is immutable');
            END
            """,
            """
            CREATE TRIGGER IF NOT EXISTS frontier_metadata_no_delete
            BEFORE DELETE ON frontier_metadata BEGIN
                SELECT RAISE(ABORT, 'frontier metadata is immutable');
            END
            """,
        )
        legacy_statements = (
            *statements[:4],
            *statements[7:11],
        )
        migration_statements = (
            *statements[4:7],
            *statements[11:15],
        )
        metadata_guard_statements = statements[15:]
        with self._transaction() as connection:
            existing_names = {
                str(row[0])
                for row in connection.execute(
                    """
                    SELECT name
                    FROM sqlite_master
                    WHERE name NOT LIKE 'sqlite_%'
                    """
                ).fetchall()
            }
            if not existing_names:
                # SQLite permits creating a child table before its referenced
                # table as long as both exist before foreign-key use.
                for statement in statements:
                    connection.execute(statement)
                connection.execute(
                    "INSERT INTO frontier_metadata(key, value) VALUES (?, ?)",
                    ("schema_version", _SCHEMA_VERSION),
                )
                self._assert_schema(connection, statements)
                return

            if "frontier_metadata" not in existing_names:
                raise FrontierArchiveError(
                    "partial frontier schema is missing frontier_metadata"
                )
            self._assert_schema_object(connection, statements[0])
            row = connection.execute(
                "SELECT value FROM frontier_metadata WHERE key = 'schema_version'"
            ).fetchone()
            if row is None:
                raise FrontierArchiveError(
                    "existing frontier metadata is missing schema_version"
                )
            if row["value"] == "1":
                self._assert_schema(connection, legacy_statements)
                entry_count = int(
                    connection.execute(
                        "SELECT COUNT(*) FROM frontier_entries"
                    ).fetchone()[0]
                )
                if entry_count:
                    raise FrontierArchiveError(
                        "frontier schema v1 contains earned states without "
                        "pre-capture intents; rebuild them from live play"
                    )
                self._validate_legacy_lineages(connection)
                for statement in migration_statements:
                    connection.execute(statement)
                connection.execute(
                    "UPDATE frontier_metadata SET value = ? WHERE key = ?",
                    (_SCHEMA_VERSION, "schema_version"),
                )
                for statement in metadata_guard_statements:
                    connection.execute(statement)
                self._assert_schema(connection, statements)
            elif row["value"] == _SCHEMA_VERSION:
                self._assert_schema(connection, statements)
            else:
                raise FrontierArchiveError(
                    f"unsupported frontier archive schema {row['value']!r}"
                )

    @classmethod
    def _assert_schema(
        cls,
        connection: sqlite3.Connection,
        statements: tuple[str, ...],
    ) -> None:
        expected_names = {
            cls._schema_statement_identity(statement)[1] for statement in statements
        }
        for statement in statements:
            cls._assert_schema_object(connection, statement)
        actual_names = {
            str(row[0])
            for row in connection.execute(
                """
                SELECT name
                FROM sqlite_master
                WHERE name NOT LIKE 'sqlite_%'
                """
            ).fetchall()
        }
        if actual_names != expected_names:
            missing = sorted(expected_names - actual_names)
            unexpected = sorted(actual_names - expected_names)
            raise FrontierArchiveError(
                "frontier schema object set is invalid: "
                f"missing={missing!r}, unexpected={unexpected!r}"
            )

    @classmethod
    def _assert_schema_object(
        cls,
        connection: sqlite3.Connection,
        statement: str,
    ) -> None:
        expected_type, name = cls._schema_statement_identity(statement)
        row = connection.execute(
            "SELECT type, sql FROM sqlite_master WHERE name = ?",
            (name,),
        ).fetchone()
        if row is None:
            raise FrontierArchiveError(
                f"frontier schema is missing required {expected_type} {name!r}"
            )
        if str(row["type"]) != expected_type:
            raise FrontierArchiveError(
                f"frontier schema object {name!r} has the wrong type"
            )
        actual_sql = row["sql"]
        if not isinstance(actual_sql, str) or cls._normalized_schema_sql(
            actual_sql
        ) != cls._normalized_schema_sql(statement):
            raise FrontierArchiveError(
                f"frontier schema object {name!r} has an unexpected definition"
            )

    @staticmethod
    def _schema_statement_identity(statement: str) -> tuple[str, str]:
        words = statement.split()
        object_type = words[1].lower()
        name_index = 5 if words[2:5] == ["IF", "NOT", "EXISTS"] else 2
        if object_type not in {"table", "index", "trigger"}:
            raise AssertionError(f"unexpected schema object type {object_type!r}")
        return object_type, words[name_index]

    @staticmethod
    def _normalized_schema_sql(statement: str) -> str:
        normalized = " ".join(statement.split()).casefold()
        return normalized.replace(" if not exists ", " ")

    def _validate_legacy_lineages(self, connection: sqlite3.Connection) -> None:
        integrity = connection.execute("PRAGMA integrity_check").fetchone()[0]
        foreign_keys = connection.execute("PRAGMA foreign_key_check").fetchall()
        if integrity != "ok" or foreign_keys:
            raise FrontierArchiveError("frontier v1 integrity check failed")
        for row in connection.execute(
            "SELECT * FROM reachability_lineages ORDER BY lineage_id"
        ).fetchall():
            lineage = self._lineage_from_row(row)
            if (
                lineage.episode_meta.source == "eval"
                or lineage.root_entry_id is not None
                or lineage.episode_meta.save_slot_origin is not None
            ):
                raise FrontierArchiveError(
                    "frontier v1 contains invalid reachability lineage data"
                )

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._require_open()
            self._connection.execute("BEGIN IMMEDIATE")
            try:
                yield self._connection
            except BaseException:
                self._connection.rollback()
                raise
            else:
                self._connection.commit()

    def _require_open(self) -> None:
        if self._closed:
            raise FrontierArchiveError("frontier archive is closed")

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                if self._active_lineages:
                    raise FrontierArchiveError(
                        "cannot close frontier archive with active episode lineages"
                    )
                self._pending_lineage_activations.clear()
                self._connection.close()
                self._closed = True

    def __enter__(self) -> "FrontierArchive":
        self._require_open()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def begin_power_on_episode(
        self,
        episode_meta: EpisodeMeta,
        *,
        run_id: str,
    ) -> ReachabilityLineage:
        """Mint a lineage whose only prior state is the declarative boot flow."""

        if type(episode_meta) is not EpisodeMeta:
            raise TypeError("episode_meta must be the canonical EpisodeMeta")
        if episode_meta.source == "eval":
            raise ValueError("evaluation episodes cannot expand the training frontier")
        if episode_meta.save_slot_origin is not None:
            raise ValueError("a power-on lineage cannot claim a save-slot origin")
        return self._insert_lineage(
            episode_meta,
            run_id=_require_opaque(run_id, "run_id"),
            root_entry_id=None,
        )

    def begin_from_earned_state(
        self,
        episode_meta: EpisodeMeta,
        root: EarnedState,
        *,
        run_id: str,
    ) -> ReachabilityLineage:
        """Mint a child lineage only from a handle owned by this archive."""

        root = self._require_owned_entry(root)
        if not isinstance(root.return_reference, TierAAnchorReference):
            raise ValueError("an earned-state start requires a Tier-A anchor root")
        self.require_completed_tier_a_capture(root)
        if type(episode_meta) is not EpisodeMeta:
            raise TypeError("episode_meta must be the canonical EpisodeMeta")
        if episode_meta.source == "eval":
            raise ValueError("evaluation episodes cannot expand the training frontier")
        if episode_meta.save_slot_origin != root.anchor_ref:
            raise ValueError(
                "episode save_slot_origin must equal the durable earned anchor_id"
            )
        return self._insert_lineage(
            episode_meta,
            run_id=_require_opaque(run_id, "run_id"),
            root_entry_id=root.entry_id,
        )

    def _insert_lineage(
        self,
        episode_meta: EpisodeMeta,
        *,
        run_id: str,
        root_entry_id: str | None,
    ) -> ReachabilityLineage:
        lineage_id = f"lineage_{uuid4().hex}"
        activation_token = object()
        with self._lock:
            with self._transaction() as connection:
                connection.execute(
                    """
                    INSERT INTO reachability_lineages(
                        lineage_id, run_id, episode_meta_json, root_entry_id, created_at
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        lineage_id,
                        run_id,
                        _canonical_json(episode_meta.model_dump(mode="json")),
                        root_entry_id,
                        datetime.now(timezone.utc).isoformat(),
                    ),
                )
            self._pending_lineage_activations[lineage_id] = activation_token
        return ReachabilityLineage._create(
            lineage_id=lineage_id,
            run_id=run_id,
            episode_meta=episode_meta,
            root_entry_id=root_entry_id,
            owner_token=self._owner_token,
            activation_token=activation_token,
        )

    def activate_lineage(
        self,
        lineage: ReachabilityLineage,
        *,
        device: object,
    ) -> ReachabilityLineage:
        """Bind a fresh lineage's one-use grant to one exact live device."""

        if device is None:
            raise TypeError("device must be a live runtime object")
        with self._lock:
            lineage = self._require_owned_lineage(lineage)
            token = self._pending_lineage_activations.get(lineage.lineage_id)
            if token is None or lineage._activation_token is not token:
                raise ForeignArchiveHandleError(
                    "reachability lineage has no fresh activation grant"
                )
            if lineage.lineage_id in self._active_lineages:
                raise ForeignArchiveHandleError(
                    "reachability lineage is already active"
                )
            if any(
                bound_device is device
                for _, bound_device in self._active_lineages.values()
            ):
                raise ForeignArchiveHandleError(
                    "device already has an active reachability lineage"
                )
            del self._pending_lineage_activations[lineage.lineage_id]
            self._active_lineages[lineage.lineage_id] = (token, device)
        return lineage

    def deactivate_lineage(
        self,
        lineage: ReachabilityLineage,
        *,
        device: object,
    ) -> None:
        """Expire the active grant when its live episode scope exits."""

        with self._lock:
            lineage = self._require_owned_lineage(lineage)
            binding = self._active_lineages.get(lineage.lineage_id)
            if (
                binding is None
                or lineage._activation_token is not binding[0]
                or device is not binding[1]
            ):
                raise ForeignArchiveHandleError(
                    "reachability lineage is not active for this exact device"
                )
            del self._active_lineages[lineage.lineage_id]

    def reserve_tier_a_capture(
        self,
        lineage: ReachabilityLineage,
        place_node: PlaceNode,
        *,
        device: object,
        observed_at_ms: int,
        intent_id: str,
        manifest_ref: str,
    ) -> TierACaptureIntent | EarnedState:
        """Atomically authorize capture while the live lineage stays active."""

        with self._lock:
            return self._reserve_tier_a_capture(
                lineage,
                place_node,
                device=device,
                observed_at_ms=observed_at_ms,
                intent_id=intent_id,
                manifest_ref=manifest_ref,
            )

    def _reserve_tier_a_capture(
        self,
        lineage: ReachabilityLineage,
        place_node: PlaceNode,
        *,
        device: object,
        observed_at_ms: int,
        intent_id: str,
        manifest_ref: str,
    ) -> TierACaptureIntent | EarnedState:
        """Durably authorize one exact artifact destination before capture.

        AUTODIDACT has one P-ORCH writer.  Under that ownership model an
        unresolved intent is the only reservation needed; leases and timeout
        takeover would add ambiguity to earned-state provenance.
        """

        lineage = self._require_active_lineage(lineage, device=device)
        place = _copy_place(place_node)
        observed = _require_nonnegative_int(observed_at_ms, "observed_at_ms")
        selected_intent_id = _require_opaque(intent_id, "intent_id")
        selected_manifest_ref = _require_manifest_path(manifest_ref)
        key = _archive_key(place)

        try:
            with self._transaction() as connection:
                existing_row = connection.execute(
                    "SELECT * FROM frontier_entries WHERE archive_key = ?",
                    (key,),
                ).fetchone()
                if existing_row is not None:
                    existing = self._entry_from_row(existing_row)
                    if isinstance(existing.return_reference, TierAAnchorReference):
                        return existing
                    raise FrontierArchiveConflictError(
                        "place is already archived with a navigation return"
                    )

                pending_rows = connection.execute(
                    """
                    SELECT intent.*
                    FROM tier_a_capture_intents AS intent
                    LEFT JOIN tier_a_capture_resolutions AS resolution
                      ON resolution.intent_id = intent.intent_id
                    WHERE intent.archive_key = ? AND resolution.intent_id IS NULL
                    ORDER BY intent.created_at, intent.intent_id
                    """,
                    (key,),
                ).fetchall()
                if len(pending_rows) > 1:
                    raise FrontierArchiveError(
                        "frontier place has multiple unresolved capture intents"
                    )
                if pending_rows:
                    pending = self._intent_from_row(pending_rows[0])
                    if not self._intent_matches_request(
                        pending,
                        lineage=lineage,
                        place=place,
                        observed_at_ms=observed,
                    ):
                        raise FrontierArchiveConflictError(
                            "frontier place has an incompatible unresolved capture intent"
                        )
                    return pending

                connection.execute(
                    """
                    INSERT INTO tier_a_capture_intents(
                        intent_id, lineage_id, run_id, episode_meta_json,
                        root_entry_id, archive_key, place_node_json,
                        observed_at_ms, manifest_ref, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        selected_intent_id,
                        lineage.lineage_id,
                        lineage.run_id,
                        _canonical_json(lineage.episode_meta.model_dump(mode="json")),
                        lineage.root_entry_id,
                        key,
                        _canonical_json(place.model_dump(mode="json")),
                        observed,
                        selected_manifest_ref,
                        datetime.now(timezone.utc).isoformat(),
                    ),
                )
        except sqlite3.IntegrityError as error:
            raise FrontierArchiveConflictError(str(error)) from error

        intent = self.get_capture_intent(selected_intent_id)
        assert intent is not None
        return intent

    def get_capture_intent(self, intent_id: str) -> TierACaptureIntent | None:
        """Return one unresolved intent as a capability owned by this archive."""

        selected = _require_opaque(intent_id, "intent_id")
        self._require_open()
        with self._lock:
            row = self._connection.execute(
                """
                SELECT intent.*
                FROM tier_a_capture_intents AS intent
                LEFT JOIN tier_a_capture_resolutions AS resolution
                  ON resolution.intent_id = intent.intent_id
                WHERE intent.intent_id = ? AND resolution.intent_id IS NULL
                """,
                (selected,),
            ).fetchone()
        return None if row is None else self._intent_from_row(row)

    def pending_tier_a_captures(self) -> tuple[TierACaptureIntent, ...]:
        """List unresolved durable intents without inspecting artifact storage."""

        self._require_open()
        with self._lock:
            rows = self._connection.execute(
                """
                SELECT intent.*
                FROM tier_a_capture_intents AS intent
                LEFT JOIN tier_a_capture_resolutions AS resolution
                  ON resolution.intent_id = intent.intent_id
                WHERE resolution.intent_id IS NULL
                ORDER BY intent.created_at, intent.intent_id
                """
            ).fetchall()
        return tuple(self._intent_from_row(row) for row in rows)

    def complete_tier_a_capture(
        self,
        intent: TierACaptureIntent,
        reference: TierAAnchorReference,
    ) -> EarnedState:
        """Atomically close an exact intent into the frontier archive."""

        with self._lock:
            return self._complete_tier_a_capture(intent, reference)

    def _complete_tier_a_capture(
        self,
        intent: TierACaptureIntent,
        reference: TierAAnchorReference,
    ) -> EarnedState:
        intent = self._require_owned_intent(intent)
        if type(reference) is not TierAAnchorReference:
            raise TypeError("reference must be a TierAAnchorReference")
        if _require_manifest_path(reference.manifest_ref) != intent.manifest_ref:
            raise ValueError("captured anchor manifest does not match its intent")
        lineage = self._lineage_for_intent(intent)
        self._validate_capture_lineage(
            lineage=lineage,
            place=intent.place_node,
            observed_at_ms=intent.observed_at_ms,
            reference=reference,
        )
        self._verify_capture_artifact(intent, reference)
        entry_id = f"frontier_{uuid4().hex}"

        try:
            with self._transaction() as connection:
                resolution = connection.execute(
                    "SELECT * FROM tier_a_capture_resolutions WHERE intent_id = ?",
                    (intent.intent_id,),
                ).fetchone()
                if resolution is not None:
                    raise ForeignArchiveHandleError(
                        "capture intent is already resolved"
                    )
                existing_row = connection.execute(
                    "SELECT * FROM frontier_entries WHERE archive_key = ?",
                    (intent.archive_key,),
                ).fetchone()
                if existing_row is not None:
                    existing = self._entry_from_row(existing_row)
                    if existing.return_reference != reference:
                        raise FrontierArchiveConflictError(
                            "place is already archived with different content"
                        )
                    entry_id = existing.entry_id
                else:
                    self._insert_entry_row(
                        connection,
                        entry_id=entry_id,
                        lineage=lineage,
                        place=intent.place_node,
                        observed_at_ms=intent.observed_at_ms,
                        reference=reference,
                    )
                connection.execute(
                    """
                    INSERT INTO tier_a_capture_resolutions(
                        intent_id, outcome, entry_id, reason, resolved_at
                    ) VALUES (?, 'completed', ?, NULL, ?)
                    """,
                    (
                        intent.intent_id,
                        entry_id,
                        datetime.now(timezone.utc).isoformat(),
                    ),
                )
        except sqlite3.IntegrityError as error:
            raise FrontierArchiveConflictError(str(error)) from error

        stored = self.get(entry_id)
        assert stored is not None
        return stored

    @staticmethod
    def _verify_capture_artifact(
        intent: TierACaptureIntent,
        reference: TierAAnchorReference,
    ) -> None:
        """Independently bind an archive row to checked durable bytes."""

        try:
            loaded = load_scene_anchor(intent.manifest_ref)
        except Exception as error:
            raise FrontierArchiveError(
                "capture artifact cannot be loaded and content-checked"
            ) from error
        mismatches: list[str] = []
        if str(loaded.manifest_path) != intent.manifest_ref:
            mismatches.append("manifest_ref")
        if loaded.manifest.anchor_id != reference.anchor_id:
            mismatches.append("anchor_id")
        if loaded.manifest_sha256 != reference.manifest_sha256:
            mismatches.append("manifest_sha256")
        if loaded.manifest.state_sha256 != reference.state_sha256:
            mismatches.append("state_sha256")
        if loaded.manifest.lineage != reference.runtime_lineage:
            mismatches.append("runtime_lineage")
        if mismatches:
            raise FrontierArchiveError(
                "capture artifact does not match its durable reference: "
                + ", ".join(mismatches)
            )

    def abandon_tier_a_capture(
        self,
        intent: TierACaptureIntent,
        *,
        reason: str,
    ) -> None:
        """Close an unrecoverable intent without deleting its audit record."""

        with self._lock:
            self._abandon_tier_a_capture(intent, reason=reason)

    def _abandon_tier_a_capture(
        self,
        intent: TierACaptureIntent,
        *,
        reason: str,
    ) -> None:
        intent = self._require_owned_intent(intent)
        selected_reason = _require_opaque(reason, "reason")
        try:
            with self._transaction() as connection:
                connection.execute(
                    """
                    INSERT INTO tier_a_capture_resolutions(
                        intent_id, outcome, entry_id, reason, resolved_at
                    ) VALUES (?, 'abandoned', NULL, ?, ?)
                    """,
                    (
                        intent.intent_id,
                        selected_reason,
                        datetime.now(timezone.utc).isoformat(),
                    ),
                )
        except sqlite3.IntegrityError as error:
            raise FrontierArchiveConflictError(str(error)) from error

    def _validate_capture_lineage(
        self,
        *,
        lineage: ReachabilityLineage,
        place: PlaceNode,
        observed_at_ms: int,
        reference: TierAAnchorReference,
    ) -> None:
        runtime = reference.runtime_lineage
        mismatches: list[str] = []
        if runtime.run_id != lineage.run_id:
            mismatches.append("run_id")
        if runtime.lineage_id != lineage.lineage_id:
            mismatches.append("lineage_id")
        if runtime.place_node != place.node_id:
            mismatches.append("place_node")
        if runtime.episode_meta != lineage.episode_meta:
            mismatches.append("episode_meta")
        if runtime.observed_t_game_ms != observed_at_ms:
            mismatches.append("observed_t_game_ms")
        if lineage.root_entry_id is None:
            if not isinstance(runtime.origin, PowerOnAnchorOrigin):
                mismatches.append("power_on_origin")
        else:
            root = self.get(lineage.root_entry_id)
            if root is None or not isinstance(
                root.return_reference, TierAAnchorReference
            ):
                mismatches.append("tier_a_parent")
            elif not isinstance(runtime.origin, EarnedAnchorOrigin):
                mismatches.append("earned_anchor_origin")
            elif (
                runtime.origin.anchor_id != root.return_reference.anchor_id
                or runtime.origin.manifest_sha256
                != root.return_reference.manifest_sha256
                or runtime.origin.state_sha256 != root.return_reference.state_sha256
            ):
                mismatches.append("earned_anchor_parent")
        if mismatches:
            raise ValueError(
                "captured anchor runtime lineage does not match archive lineage: "
                + ", ".join(mismatches)
            )

    def record_navigation_return(
        self,
        lineage: ReachabilityLineage,
        place_node: PlaceNode,
        *,
        device: object,
        tier: Literal["B", "C"],
        navigation_goal: GoalSpec,
        observed_at_ms: int,
    ) -> EarnedState:
        """Atomically publish a navigation return from an active lineage."""

        with self._lock:
            return self._record_navigation_return(
                lineage,
                place_node,
                device=device,
                tier=tier,
                navigation_goal=navigation_goal,
                observed_at_ms=observed_at_ms,
            )

    def _record_navigation_return(
        self,
        lineage: ReachabilityLineage,
        place_node: PlaceNode,
        *,
        device: object,
        tier: Literal["B", "C"],
        navigation_goal: GoalSpec,
        observed_at_ms: int,
    ) -> EarnedState:
        """Publish a reached Tier-B/C place whose return path is a goal."""

        lineage = self._require_active_lineage(lineage, device=device)
        place = _copy_place(place_node)
        observed = _require_nonnegative_int(observed_at_ms, "observed_at_ms")
        reference = NavigationReference(tier=tier, goal=navigation_goal)
        if navigation_goal.context.place_node != place.node_id:
            raise ValueError("navigation goal context must name the reached place")
        key = _archive_key(place)
        existing = self._entry_by_key(key)
        if existing is not None:
            if existing.return_reference == reference:
                return existing
            raise FrontierArchiveConflictError(
                "place is already archived with an incompatible return"
            )
        return self._insert_entry(
            lineage=lineage,
            place=place,
            observed_at_ms=observed,
            reference=reference,
        )

    def _insert_entry(
        self,
        *,
        lineage: ReachabilityLineage,
        place: PlaceNode,
        observed_at_ms: int,
        reference: ReturnReference,
    ) -> EarnedState:
        entry_id = f"frontier_{uuid4().hex}"
        key = _archive_key(place)
        try:
            with self._transaction() as connection:
                self._insert_entry_row(
                    connection,
                    entry_id=entry_id,
                    lineage=lineage,
                    place=place,
                    observed_at_ms=observed_at_ms,
                    reference=reference,
                )
        except sqlite3.IntegrityError as error:
            # A concurrent observer may have won the same place key. An exact
            # retry is safe, but silently discarding a different freshly
            # captured durable anchor would orphan evidence.
            existing = self._entry_by_key(key)
            if existing is not None and existing.return_reference == reference:
                return existing
            raise FrontierArchiveConflictError(str(error)) from error
        stored = self.get(entry_id)
        assert stored is not None
        return stored

    @staticmethod
    def _insert_entry_row(
        connection: sqlite3.Connection,
        *,
        entry_id: str,
        lineage: ReachabilityLineage,
        place: PlaceNode,
        observed_at_ms: int,
        reference: ReturnReference,
    ) -> None:
        key = _archive_key(place)
        if isinstance(reference, TierAAnchorReference):
            tier: ArchiveTier = "A"
            anchor_id: str | None = reference.anchor_id
            returned = {
                "anchor_id": reference.anchor_id,
                "manifest_ref": reference.manifest_ref,
                "manifest_sha256": reference.manifest_sha256,
                "state_sha256": reference.state_sha256,
                "runtime_lineage": reference.runtime_lineage.model_dump(mode="json"),
            }
        else:
            tier = reference.tier
            anchor_id = None
            returned = {"goal": reference.goal.model_dump(mode="json")}
        connection.execute(
            """
            INSERT INTO frontier_entries(
                entry_id, archive_key, anchor_id, lineage_id, root_entry_id,
                place_node_json, observed_at_ms, tier, return_json,
                created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                entry_id,
                key,
                anchor_id,
                lineage.lineage_id,
                lineage.root_entry_id,
                _canonical_json(place.model_dump(mode="json")),
                observed_at_ms,
                tier,
                _canonical_json(returned),
                datetime.now(timezone.utc).isoformat(),
            ),
        )

    def _entry_by_key(self, archive_key: str) -> EarnedState | None:
        self._require_open()
        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM frontier_entries WHERE archive_key = ?",
                (archive_key,),
            ).fetchone()
        return None if row is None else self._entry_from_row(row)

    def get(self, entry_id: str) -> EarnedState | None:
        entry_id = _require_opaque(entry_id, "entry_id")
        self._require_open()
        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM frontier_entries WHERE entry_id = ?", (entry_id,)
            ).fetchone()
        return None if row is None else self._entry_from_row(row)

    def get_by_anchor_id(self, anchor_id: str) -> EarnedState | None:
        """Resolve a durable provenance identity to its archive-owned handle."""

        anchor_id = _require_anchor_id(anchor_id)
        self._require_open()
        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM frontier_entries WHERE anchor_id = ?", (anchor_id,)
            ).fetchone()
        return None if row is None else self._entry_from_row(row)

    def entries(self) -> tuple[EarnedState, ...]:
        self._require_open()
        with self._lock:
            rows = self._connection.execute(
                "SELECT * FROM frontier_entries ORDER BY created_at, entry_id"
            ).fetchall()
        return tuple(self._entry_from_row(row) for row in rows)

    def lineages(self) -> tuple[ReachabilityLineage, ...]:
        self._require_open()
        with self._lock:
            rows = self._connection.execute(
                "SELECT * FROM reachability_lineages ORDER BY created_at, lineage_id"
            ).fetchall()
        return tuple(self._lineage_from_row(row) for row in rows)

    def require_owned(self, entry: EarnedState) -> EarnedState:
        """Return the canonical entry or reject a stale/foreign capability."""

        return self._require_owned_entry(entry)

    def require_active_lineage(
        self,
        lineage: ReachabilityLineage,
        *,
        device: object,
    ) -> ReachabilityLineage:
        """Require the exact fresh lineage currently authorizing live capture."""

        return self._require_active_lineage(lineage, device=device)

    @contextmanager
    def active_lineage_lease(
        self,
        lineage: ReachabilityLineage,
        *,
        device: object,
    ) -> Iterator[ReachabilityLineage]:
        """Keep an exact device-lineage activation stable for one operation."""

        with self._lock:
            yield self._require_active_lineage(lineage, device=device)

    def require_completed_tier_a_capture(self, entry: EarnedState) -> EarnedState:
        """Require the unique pre-capture intent that authorized a Tier-A row."""

        self.completed_capture_intent(entry)
        return self._require_owned_entry(entry)

    def completed_capture_intent(
        self,
        entry: EarnedState,
    ) -> TierACaptureIntent:
        """Return the immutable intent that uniquely authorized a Tier-A row."""

        entry = self._require_owned_entry(entry)
        if not isinstance(entry.return_reference, TierAAnchorReference):
            raise ValueError("entry is not a Tier-A anchor")
        with self._lock:
            rows = self._connection.execute(
                """
                SELECT intent.*
                FROM tier_a_capture_intents AS intent
                JOIN tier_a_capture_resolutions AS resolution
                  ON resolution.intent_id = intent.intent_id
                WHERE resolution.outcome = 'completed'
                  AND resolution.entry_id = ?
                """,
                (entry.entry_id,),
            ).fetchall()
        if len(rows) != 1:
            raise ForeignArchiveHandleError(
                "Tier-A entry has no unique completed capture intent"
            )
        return self._intent_from_row(rows[0])

    def _require_owned_entry(self, entry: EarnedState) -> EarnedState:
        if (
            type(entry) is not EarnedState
            or entry._owner_token is not self._owner_token
        ):
            raise ForeignArchiveHandleError(
                "earned-state handle was not issued by this open archive"
            )
        canonical = self.get(entry.entry_id)
        if canonical is None or not _same_entry(canonical, entry):
            raise ForeignArchiveHandleError("earned-state handle is not archived")
        return canonical

    def _require_owned_intent(
        self,
        intent: TierACaptureIntent,
    ) -> TierACaptureIntent:
        if (
            type(intent) is not TierACaptureIntent
            or intent._owner_token is not self._owner_token
        ):
            raise ForeignArchiveHandleError(
                "capture intent was not issued by this open archive"
            )
        canonical = self.get_capture_intent(intent.intent_id)
        if canonical is None or not _same_capture_intent(canonical, intent):
            raise ForeignArchiveHandleError("capture intent is not unresolved")
        return canonical

    @staticmethod
    def _intent_matches_request(
        intent: TierACaptureIntent,
        *,
        lineage: ReachabilityLineage,
        place: PlaceNode,
        observed_at_ms: int,
    ) -> bool:
        intent_place = intent.place_node
        return (
            intent.lineage_id == lineage.lineage_id
            and intent.run_id == lineage.run_id
            and intent.episode_meta == lineage.episode_meta
            and intent.root_entry_id == lineage.root_entry_id
            and intent.archive_key == _archive_key(place)
            and intent.observed_at_ms == observed_at_ms
            and intent_place.node_id == place.node_id
            and intent_place.thumb_ref == place.thumb_ref
            and intent_place.name == place.name
            and intent_place.visits == place.visits
            and np.array_equal(intent_place.embedding, place.embedding)
        )

    def _lineage_for_intent(
        self,
        intent: TierACaptureIntent,
    ) -> ReachabilityLineage:
        self._require_open()
        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM reachability_lineages WHERE lineage_id = ?",
                (intent.lineage_id,),
            ).fetchone()
        if row is None:
            raise FrontierArchiveError("capture intent lineage is missing")
        lineage = self._lineage_from_row(row)
        if (
            lineage.run_id != intent.run_id
            or lineage.episode_meta != intent.episode_meta
            or lineage.root_entry_id != intent.root_entry_id
        ):
            raise FrontierArchiveError(
                "capture intent does not match its immutable reachability lineage"
            )
        return lineage

    def _require_owned_lineage(
        self, lineage: ReachabilityLineage
    ) -> ReachabilityLineage:
        if (
            type(lineage) is not ReachabilityLineage
            or lineage._owner_token is not self._owner_token
        ):
            raise ForeignArchiveHandleError(
                "reachability lineage was not issued by this open archive"
            )
        self._require_open()
        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM reachability_lineages WHERE lineage_id = ?",
                (lineage.lineage_id,),
            ).fetchone()
        if row is None or self._lineage_from_row(row) != lineage:
            raise ForeignArchiveHandleError("reachability lineage is not archived")
        return lineage

    def _require_active_lineage(
        self,
        lineage: ReachabilityLineage,
        *,
        device: object,
    ) -> ReachabilityLineage:
        with self._lock:
            lineage = self._require_owned_lineage(lineage)
            binding = self._active_lineages.get(lineage.lineage_id)
            if (
                binding is None
                or lineage._activation_token is not binding[0]
                or device is not binding[1]
            ):
                raise ForeignArchiveHandleError(
                    "reachability lineage is not active for this exact device"
                )
            return lineage

    def _lineage_from_row(self, row: sqlite3.Row) -> ReachabilityLineage:
        try:
            meta = EpisodeMeta.model_validate_json(row["episode_meta_json"])
        except ValueError as error:
            raise FrontierArchiveError(
                "stored lineage provenance is invalid"
            ) from error
        return ReachabilityLineage._create(
            lineage_id=str(row["lineage_id"]),
            run_id=str(row["run_id"]),
            episode_meta=meta,
            root_entry_id=(
                None if row["root_entry_id"] is None else str(row["root_entry_id"])
            ),
            owner_token=self._owner_token,
        )

    def _intent_from_row(self, row: sqlite3.Row) -> TierACaptureIntent:
        try:
            intent_id = _require_opaque(row["intent_id"], "intent_id")
            lineage_id = _require_opaque(row["lineage_id"], "lineage_id")
            run_id = _require_opaque(row["run_id"], "run_id")
            episode_meta = EpisodeMeta.model_validate_json(row["episode_meta_json"])
            place = PlaceNode.model_validate_json(row["place_node_json"])
            observed_at_ms = _require_nonnegative_int(
                row["observed_at_ms"],
                "observed_at_ms",
            )
            manifest_ref = _require_manifest_path(row["manifest_ref"])
            if manifest_ref != row["manifest_ref"]:
                raise ValueError("capture intent manifest_ref is not canonical")
            root_entry_id = (
                None
                if row["root_entry_id"] is None
                else _require_opaque(row["root_entry_id"], "root_entry_id")
            )
        except (TypeError, ValueError) as error:
            raise FrontierArchiveError("stored capture intent is invalid") from error
        if _archive_key(place) != row["archive_key"]:
            raise FrontierArchiveError("stored capture intent place digest is invalid")
        intent = TierACaptureIntent._create(
            intent_id=intent_id,
            lineage_id=lineage_id,
            run_id=run_id,
            episode_meta=episode_meta,
            root_entry_id=root_entry_id,
            archive_key=str(row["archive_key"]),
            place_node=place,
            observed_at_ms=observed_at_ms,
            manifest_ref=manifest_ref,
            owner_token=self._owner_token,
        )
        self._lineage_for_intent(intent)
        return intent

    def _entry_from_row(self, row: sqlite3.Row) -> EarnedState:
        try:
            place = PlaceNode.model_validate_json(row["place_node_json"])
            payload = json.loads(row["return_json"])
            tier = str(row["tier"])
            if tier == "A":
                if set(payload) != {
                    "anchor_id",
                    "manifest_ref",
                    "manifest_sha256",
                    "state_sha256",
                    "runtime_lineage",
                }:
                    raise ValueError("invalid Tier-A return payload")
                reference: ReturnReference = TierAAnchorReference(
                    anchor_id=payload["anchor_id"],
                    manifest_ref=payload["manifest_ref"],
                    manifest_sha256=payload["manifest_sha256"],
                    state_sha256=payload["state_sha256"],
                    runtime_lineage=AnchorRuntimeLineage.model_validate(
                        payload["runtime_lineage"]
                    ),
                )
                if row["anchor_id"] != reference.anchor_id:
                    raise ValueError("Tier-A anchor_id column does not match receipt")
            elif tier in {"B", "C"}:
                if row["anchor_id"] is not None:
                    raise ValueError("navigation entries cannot have anchor_id")
                if set(payload) != {"goal"}:
                    raise ValueError("invalid navigation return payload")
                reference = NavigationReference(
                    tier=tier,  # type: ignore[arg-type]
                    goal=GoalSpec.model_validate(payload["goal"]),
                )
            else:
                raise ValueError("invalid archive tier")
        except (TypeError, ValueError, json.JSONDecodeError) as error:
            raise FrontierArchiveError("stored frontier entry is invalid") from error
        if _archive_key(place) != row["archive_key"]:
            raise FrontierArchiveError("stored frontier place digest is invalid")
        return EarnedState._create(
            entry_id=str(row["entry_id"]),
            archive_key=str(row["archive_key"]),
            lineage_id=str(row["lineage_id"]),
            root_entry_id=(
                None if row["root_entry_id"] is None else str(row["root_entry_id"])
            ),
            place_node=place,
            observed_at_ms=int(row["observed_at_ms"]),
            return_reference=reference,
            owner_token=self._owner_token,
        )

    def verify_integrity(self) -> FrontierArchiveVerification:
        self._require_open()
        with self._lock:
            result = self._connection.execute("PRAGMA integrity_check").fetchone()[0]
            foreign_keys = self._connection.execute(
                "PRAGMA foreign_key_check"
            ).fetchall()
            lineage_rows = self._connection.execute(
                "SELECT * FROM reachability_lineages ORDER BY lineage_id"
            ).fetchall()
            entry_rows = self._connection.execute(
                "SELECT * FROM frontier_entries ORDER BY entry_id"
            ).fetchall()
            intent_rows = self._connection.execute(
                "SELECT * FROM tier_a_capture_intents ORDER BY intent_id"
            ).fetchall()
            resolution_rows = self._connection.execute(
                "SELECT * FROM tier_a_capture_resolutions ORDER BY intent_id"
            ).fetchall()
        if result != "ok" or foreign_keys:
            raise FrontierArchiveError("frontier archive integrity check failed")
        lineages: dict[str, ReachabilityLineage] = {}
        for row in lineage_rows:
            lineage = self._lineage_from_row(row)
            lineages[lineage.lineage_id] = lineage
            if lineage.episode_meta.source == "eval":
                raise FrontierArchiveError(
                    "evaluation lineage cannot expand the training frontier"
                )
            if lineage.root_entry_id is None:
                if lineage.episode_meta.save_slot_origin is not None:
                    raise FrontierArchiveError(
                        "power-on lineage has a stored save-slot origin"
                    )
            else:
                root_row = next(
                    (
                        item
                        for item in entry_rows
                        if item["entry_id"] == lineage.root_entry_id
                    ),
                    None,
                )
                if root_row is None:
                    raise FrontierArchiveError("lineage root entry is missing")
                root = self._entry_from_row(root_row)
                if not isinstance(root.return_reference, TierAAnchorReference):
                    raise FrontierArchiveError(
                        "stored lineage root is not a Tier-A anchor"
                    )
                if lineage.episode_meta.save_slot_origin != root.anchor_ref:
                    raise FrontierArchiveError(
                        "stored lineage does not match its durable root anchor"
                    )
        entries: dict[str, EarnedState] = {}
        for row in entry_rows:
            entry = self._entry_from_row(row)
            entries[entry.entry_id] = entry
            lineage = lineages.get(entry.lineage_id)
            if lineage is None or entry.root_entry_id != lineage.root_entry_id:
                raise FrontierArchiveError(
                    "stored frontier entry does not match its reachability lineage"
                )
            if isinstance(entry.return_reference, TierAAnchorReference):
                try:
                    self._validate_capture_lineage(
                        lineage=lineage,
                        place=entry.place_node,
                        observed_at_ms=entry.observed_at_ms,
                        reference=entry.return_reference,
                    )
                except ValueError as error:
                    raise FrontierArchiveError(
                        "stored Tier-A receipt does not match its archive lineage"
                    ) from error

        intents: dict[str, TierACaptureIntent] = {}
        for row in intent_rows:
            intent = self._intent_from_row(row)
            if intent.intent_id in intents:
                raise FrontierArchiveError("duplicate capture intent identity")
            lineage = lineages.get(intent.lineage_id)
            if lineage is None or not self._intent_matches_request(
                intent,
                lineage=lineage,
                place=intent.place_node,
                observed_at_ms=intent.observed_at_ms,
            ):
                raise FrontierArchiveError(
                    "stored capture intent does not match its reachability context"
                )
            intents[intent.intent_id] = intent

        resolved_ids: set[str] = set()
        completed_entry_ids: set[str] = set()
        for row in resolution_rows:
            intent_id = str(row["intent_id"])
            intent = intents.get(intent_id)
            if intent is None or intent_id in resolved_ids:
                raise FrontierArchiveError("capture resolution has no unique intent")
            resolved_ids.add(intent_id)
            outcome = row["outcome"]
            if outcome == "completed":
                if row["reason"] is not None or row["entry_id"] is None:
                    raise FrontierArchiveError(
                        "completed capture resolution is invalid"
                    )
                entry_id = str(row["entry_id"])
                entry = entries.get(entry_id)
                if entry is None or entry_id in completed_entry_ids:
                    raise FrontierArchiveError(
                        "completed capture resolution has no unique frontier entry"
                    )
                completed_entry_ids.add(entry_id)
                reference = entry.return_reference
                if (
                    not isinstance(reference, TierAAnchorReference)
                    or entry.lineage_id != intent.lineage_id
                    or entry.root_entry_id != intent.root_entry_id
                    or entry.archive_key != intent.archive_key
                    or entry.observed_at_ms != intent.observed_at_ms
                    or not np.array_equal(
                        entry.place_node.embedding,
                        intent.place_node.embedding,
                    )
                    or entry.place_node.node_id != intent.place_node.node_id
                    or entry.place_node.thumb_ref != intent.place_node.thumb_ref
                    or entry.place_node.name != intent.place_node.name
                    or entry.place_node.visits != intent.place_node.visits
                    or _require_manifest_path(reference.manifest_ref)
                    != intent.manifest_ref
                ):
                    raise FrontierArchiveError(
                        "completed capture resolution conflicts with its intent"
                    )
            elif outcome == "abandoned":
                if row["entry_id"] is not None:
                    raise FrontierArchiveError("abandoned capture names an entry")
                try:
                    _require_opaque(row["reason"], "capture abandonment reason")
                except ValueError as error:
                    raise FrontierArchiveError(
                        "abandoned capture resolution has no reason"
                    ) from error
            else:
                raise FrontierArchiveError("stored capture resolution is invalid")

        tier_a_entry_ids = {
            entry_id
            for entry_id, entry in entries.items()
            if isinstance(entry.return_reference, TierAAnchorReference)
        }
        if completed_entry_ids != tier_a_entry_ids:
            raise FrontierArchiveError(
                "every Tier-A entry must have one completed capture intent"
            )

        pending_keys: set[str] = set()
        for intent_id, intent in intents.items():
            if intent_id not in resolved_ids:
                if intent.archive_key in pending_keys:
                    raise FrontierArchiveError(
                        "frontier place has multiple unresolved capture intents"
                    )
                pending_keys.add(intent.archive_key)
        return FrontierArchiveVerification(len(lineage_rows), len(entry_rows))


__all__ = [
    "ArchiveTier",
    "EarnedState",
    "ForeignArchiveHandleError",
    "FrontierArchive",
    "FrontierArchiveConflictError",
    "FrontierArchiveError",
    "FrontierArchiveVerification",
    "NavigationReference",
    "ReachabilityLineage",
    "TierAAnchorReference",
    "TierACaptureIntent",
]
