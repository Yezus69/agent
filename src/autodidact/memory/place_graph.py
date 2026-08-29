"""Conservative visual place graph with empirical navigation costs."""

from __future__ import annotations

import hashlib
import heapq
import io
import math
import os
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np

from autodidact.contracts import Edge, PlaceNode

from ._sqlite import SQLiteStore

SCHEMA_VERSION = "1"
SIDECAR_NAMESPACE_KEY = "sidecar_namespace"


@dataclass(frozen=True)
class PlaceMatch:
    """The best course-isolated match for one DINO place embedding."""

    node: PlaceNode
    cosine_similarity: float
    used_temporal_continuity: bool


@dataclass(frozen=True)
class PlaceObservation:
    """Result of clustering an observed keyframe into the graph."""

    node: PlaceNode
    created: bool
    cosine_similarity: float | None
    used_temporal_continuity: bool


@dataclass(frozen=True)
class NavigationRoute:
    """A directed shortest path under reliability-adjusted empirical costs."""

    node_ids: tuple[str, ...]
    edges: tuple[Edge, ...]
    edge_costs_ms: tuple[float, ...]
    total_cost_ms: float

    @property
    def waypoint_node_ids(self) -> tuple[str, ...]:
        """Nodes to emit as waypoint goals, excluding the current place."""

        return self.node_ids[1:]


@dataclass(frozen=True)
class PlaceGraphVerification:
    node_count: int
    edge_count: int
    traversal_count: int


class PlaceGraphError(RuntimeError):
    """Base class for graph-specific failures."""


class PlaceGraphConflictError(PlaceGraphError):
    """An immutable node or traversal id was reused inconsistently."""


class PlaceGraphIntegrityError(PlaceGraphError):
    """SQLite aggregates or an external embedding file is corrupt."""


class NoRouteError(PlaceGraphError):
    """No empirically successful path connects the requested places."""


def _random_node_id() -> str:
    return f"n_{uuid.uuid4().hex}"


def _require_opaque(value: str, field: str) -> str:
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ValueError(f"{field} must be a non-empty string without edge whitespace")
    return value


def _is_lower_hex(value: str, length: int) -> bool:
    return len(value) == length and all(
        character in "0123456789abcdef" for character in value
    )


def _require_sidecar_namespace(value: object) -> str:
    if not isinstance(value, str) or not _is_lower_hex(value, 32):
        raise PlaceGraphIntegrityError(
            "place graph sidecar namespace must be 32 lowercase hex characters"
        )
    return value


def _is_legacy_embedding_filename(filename: str) -> bool:
    return filename.endswith(".npy") and _is_lower_hex(filename[:-4], 64)


def _require_embedding(value: np.ndarray) -> np.ndarray:
    if not isinstance(value, np.ndarray):
        raise TypeError("embedding must be a NumPy array")
    if value.dtype != np.dtype(np.float32):
        raise ValueError(f"embedding dtype must be float32, got {value.dtype.name}")
    if value.shape != (384,):
        raise ValueError(f"embedding shape must be (384,), got {value.shape}")
    if not np.isfinite(value).all():
        raise ValueError("embedding values must be finite")
    if float(np.linalg.norm(value.astype(np.float64, copy=False))) == 0.0:
        raise ValueError("embedding must have non-zero norm")
    return value


def _format_timestamp(value: datetime) -> str:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("place graph clock must return a timezone-aware datetime")
    return (
        value.astimezone(timezone.utc)
        .isoformat(timespec="microseconds")
        .replace("+00:00", "Z")
    )


def _serialized_embedding(embedding: np.ndarray) -> tuple[bytes, str]:
    output = io.BytesIO()
    np.save(output, np.ascontiguousarray(embedding), allow_pickle=False)
    content = output.getvalue()
    return content, hashlib.sha256(content).hexdigest()


def _fsync_directory(directory: Path) -> None:
    """Persist directory-entry changes on platforms that allow directory fsync."""

    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    try:
        descriptor = os.open(directory, flags)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    except OSError:
        # Windows and some filesystems do not support fsync on directories.
        pass
    finally:
        os.close(descriptor)


def _integer_median(sorted_values: list[int]) -> int:
    if not sorted_values:
        return 0
    middle = len(sorted_values) // 2
    if len(sorted_values) % 2:
        return sorted_values[middle]
    return (sorted_values[middle - 1] + sorted_values[middle]) // 2


def navigation_cost(edge: Edge) -> float:
    """Return p50 successful duration penalized by empirical failure rate."""

    if edge.n_success == 0:
        return math.inf
    success_rate = edge.n_success / edge.n
    return float(edge.dur_ms_p50) / success_rate


class PlaceGraph(SQLiteStore):
    """Persist visual places, conservative loop closures, and traversals.

    Matching is always scoped to an explicit course id.  Temporal continuity
    may lower the threshold only for the previous node or one of its proven
    neighbors; it can never bridge the course boundary.
    """

    def __init__(
        self,
        database_path: str | Path,
        *,
        embedding_directory: str | Path | None = None,
        loop_closure_threshold: float = 0.94,
        continuity_threshold: float = 0.90,
        node_id_factory: Callable[[], str] | None = None,
        clock: Callable[[], datetime] | None = None,
        timeout_s: float = 30.0,
    ) -> None:
        if (
            isinstance(loop_closure_threshold, bool)
            or not math.isfinite(loop_closure_threshold)
            or not 0.0 < loop_closure_threshold <= 1.0
        ):
            raise ValueError("loop_closure_threshold must be in (0, 1]")
        if (
            isinstance(continuity_threshold, bool)
            or not math.isfinite(continuity_threshold)
            or not 0.0 < continuity_threshold <= loop_closure_threshold
        ):
            raise ValueError(
                "continuity_threshold must be in (0, loop_closure_threshold]"
            )

        database = Path(database_path)
        if str(database) == ":memory:":
            raise ValueError("memory stores require an on-disk database path")
        database = database.resolve(strict=False)
        self._embedding_directory = (
            Path(embedding_directory).resolve(strict=False)
            if embedding_directory is not None
            else Path(f"{database}.embeddings")
        )
        self._embedding_directory.mkdir(parents=True, exist_ok=True)
        self._loop_closure_threshold = float(loop_closure_threshold)
        self._continuity_threshold = float(continuity_threshold)
        self._node_id_factory = node_id_factory or _random_node_id
        self._clock = clock if clock is not None else lambda: datetime.now(timezone.utc)
        super().__init__(database, timeout_s=timeout_s)
        try:
            self._sidecar_namespace = self._initialize_schema()
            self._reconcile_embedding_files()
        except BaseException:
            self.close()
            raise

    @property
    def embedding_directory(self) -> Path:
        return self._embedding_directory

    def _initialize_schema(self) -> str:
        statements = (
            """
            CREATE TABLE IF NOT EXISTS place_graph_metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            ) WITHOUT ROWID
            """,
            """
            CREATE TABLE IF NOT EXISTS place_nodes (
                node_id TEXT PRIMARY KEY,
                course_id TEXT NOT NULL,
                thumb_ref TEXT NOT NULL,
                name TEXT NOT NULL,
                visits INTEGER NOT NULL CHECK (visits >= 0),
                embedding_file TEXT NOT NULL UNIQUE,
                embedding_sha256 TEXT NOT NULL CHECK(length(embedding_sha256) = 64),
                created_at TEXT NOT NULL,
                CHECK(typeof(visits) = 'integer')
            ) WITHOUT ROWID
            """,
            """
            CREATE INDEX IF NOT EXISTS place_nodes_course
            ON place_nodes(course_id, node_id)
            """,
            """
            CREATE TABLE IF NOT EXISTS place_edges (
                src TEXT NOT NULL REFERENCES place_nodes(node_id),
                dst TEXT NOT NULL REFERENCES place_nodes(node_id),
                n INTEGER NOT NULL CHECK(n >= 0),
                n_success INTEGER NOT NULL CHECK(n_success >= 0 AND n_success <= n),
                dur_ms_p50 INTEGER NOT NULL CHECK(dur_ms_p50 >= 0),
                PRIMARY KEY(src, dst),
                CHECK(src <> dst)
            ) WITHOUT ROWID
            """,
            """
            CREATE TABLE IF NOT EXISTS place_traversals (
                traversal_id TEXT PRIMARY KEY,
                src TEXT NOT NULL,
                dst TEXT NOT NULL,
                duration_ms INTEGER NOT NULL CHECK(duration_ms >= 0),
                success INTEGER NOT NULL CHECK(success IN (0, 1)),
                recorded_at TEXT NOT NULL,
                FOREIGN KEY(src, dst) REFERENCES place_edges(src, dst)
            ) WITHOUT ROWID
            """,
            """
            CREATE INDEX IF NOT EXISTS place_traversals_edge
            ON place_traversals(src, dst, success, duration_ms)
            """,
            """
            CREATE TRIGGER IF NOT EXISTS place_nodes_identity_immutable
            BEFORE UPDATE OF node_id, course_id, thumb_ref, name,
                             embedding_file, embedding_sha256, created_at
            ON place_nodes
            BEGIN
                SELECT RAISE(ABORT, 'place node identity is immutable');
            END
            """,
            """
            CREATE TRIGGER IF NOT EXISTS place_nodes_identity_guard
            BEFORE INSERT ON place_nodes
            WHEN EXISTS (SELECT 1 FROM place_nodes WHERE node_id = NEW.node_id)
            BEGIN
                SELECT RAISE(ABORT, 'place node identity already exists');
            END
            """,
            """
            CREATE TRIGGER IF NOT EXISTS place_traversals_no_update
            BEFORE UPDATE ON place_traversals
            BEGIN
                SELECT RAISE(ABORT, 'place traversals are append-only');
            END
            """,
            """
            CREATE TRIGGER IF NOT EXISTS place_traversals_no_delete
            BEFORE DELETE ON place_traversals
            BEGIN
                SELECT RAISE(ABORT, 'place traversals are append-only');
            END
            """,
            """
            CREATE TRIGGER IF NOT EXISTS place_traversals_identity_guard
            BEFORE INSERT ON place_traversals
            WHEN EXISTS (
                SELECT 1 FROM place_traversals
                WHERE traversal_id = NEW.traversal_id
            )
            BEGIN
                SELECT RAISE(ABORT, 'place traversal identity already exists');
            END
            """,
        )
        with self._transaction() as connection:
            for statement in statements:
                connection.execute(statement)
            version_row = connection.execute(
                "SELECT value FROM place_graph_metadata WHERE key = ?",
                ("schema_version",),
            ).fetchone()
            if version_row is None:
                connection.execute(
                    "INSERT INTO place_graph_metadata(key, value) VALUES (?, ?)",
                    ("schema_version", SCHEMA_VERSION),
                )
                actual = SCHEMA_VERSION
            else:
                actual = version_row[0]
            if actual != SCHEMA_VERSION:
                raise PlaceGraphIntegrityError(
                    f"unsupported place graph schema version {actual!r}"
                )

            namespace_row = connection.execute(
                "SELECT value FROM place_graph_metadata WHERE key = ?",
                (SIDECAR_NAMESPACE_KEY,),
            ).fetchone()
            if namespace_row is None:
                namespace = uuid.uuid4().hex
                connection.execute(
                    "INSERT INTO place_graph_metadata(key, value) VALUES (?, ?)",
                    (SIDECAR_NAMESPACE_KEY, namespace),
                )
            else:
                namespace = _require_sidecar_namespace(namespace_row[0])
        return namespace

    def _embedding_filename(self, node_id: str) -> str:
        digest = hashlib.sha256(node_id.encode("utf-8")).hexdigest()
        return f"{self._sidecar_namespace}-{digest}.npy"

    def _is_owned_embedding_filename(self, filename: str) -> bool:
        prefix = f"{self._sidecar_namespace}-"
        return (
            filename.startswith(prefix)
            and filename.endswith(".npy")
            and _is_lower_hex(filename[len(prefix) : -4], 64)
        )

    def _is_owned_temporary_filename(self, filename: str) -> bool:
        prefix = f".{self._sidecar_namespace}-"
        if not filename.startswith(prefix) or not filename.endswith(".tmp"):
            return False
        node_digest, separator, temporary_id = filename[len(prefix) : -4].partition(
            ".npy."
        )
        return (
            bool(separator)
            and _is_lower_hex(node_digest, 64)
            and _is_lower_hex(temporary_id, 32)
        )

    def _reconcile_embedding_files(self) -> None:
        """Remove sidecar files that no committed node references."""

        with self._transaction() as connection:
            referenced = {
                str(row[0])
                for row in connection.execute(
                    "SELECT embedding_file FROM place_nodes"
                ).fetchall()
            }
            removed = False
            for path in self._embedding_directory.iterdir():
                if self._is_owned_embedding_filename(path.name):
                    if path.name in referenced:
                        continue
                elif not self._is_owned_temporary_filename(path.name):
                    # Files outside this database's namespace may belong to a
                    # caller or another graph sharing the directory.
                    continue
                if path.is_file() or path.is_symlink():
                    path.unlink(missing_ok=True)
                    removed = True
            if removed:
                _fsync_directory(self._embedding_directory)

    def _recover_after_failed_node_write(self) -> None:
        # The failed DB transaction has already rolled back before this runs.
        # A new write lock makes orphan removal race-free with other graph
        # connections that might be committing the same sidecar directory.
        self._reconcile_embedding_files()

    def _persist_embedding(
        self, node_id: str, embedding: np.ndarray
    ) -> tuple[str, str]:
        content, digest = _serialized_embedding(embedding)
        filename = self._embedding_filename(node_id)
        destination = self._embedding_directory / filename
        if destination.exists():
            if hashlib.sha256(destination.read_bytes()).hexdigest() != digest:
                raise PlaceGraphIntegrityError(
                    f"embedding file collision for node {node_id!r}"
                )
            return filename, digest

        temporary = self._embedding_directory / f".{filename}.{uuid.uuid4().hex}.tmp"
        try:
            with temporary.open("xb") as output:
                output.write(content)
                output.flush()
                os.fsync(output.fileno())
            os.replace(temporary, destination)
            _fsync_directory(self._embedding_directory)
        finally:
            if temporary.exists():
                temporary.unlink()
                _fsync_directory(self._embedding_directory)
        return filename, digest

    def _load_embedding(self, row: object) -> np.ndarray:
        filename = str(row["embedding_file"])  # type: ignore[index]
        if Path(filename).name != filename:
            raise PlaceGraphIntegrityError(f"unsafe embedding path {filename!r}")
        if not (
            self._is_owned_embedding_filename(filename)
            or _is_legacy_embedding_filename(filename)
        ):
            raise PlaceGraphIntegrityError(
                f"embedding file is not owned by this graph: {filename!r}"
            )
        path = self._embedding_directory / filename
        try:
            content = path.read_bytes()
        except OSError as exc:
            raise PlaceGraphIntegrityError(f"missing embedding file {path}") from exc
        actual_digest = hashlib.sha256(content).hexdigest()
        if actual_digest != row["embedding_sha256"]:  # type: ignore[index]
            raise PlaceGraphIntegrityError(
                f"embedding digest mismatch for node {row['node_id']!r}"  # type: ignore[index]
            )
        try:
            embedding = np.load(io.BytesIO(content), allow_pickle=False)
            _require_embedding(embedding)
        except (OSError, ValueError, TypeError) as exc:
            raise PlaceGraphIntegrityError(
                f"invalid embedding for node {row['node_id']!r}"  # type: ignore[index]
            ) from exc
        return embedding

    def _node_from_row(self, row: object) -> PlaceNode:
        return PlaceNode(
            node_id=str(row["node_id"]),  # type: ignore[index]
            embedding=self._load_embedding(row),
            thumb_ref=str(row["thumb_ref"]),  # type: ignore[index]
            name=str(row["name"]),  # type: ignore[index]
            visits=int(row["visits"]),  # type: ignore[index]
        )

    def _same_stored_node(self, row: object, node: PlaceNode, course_id: str) -> bool:
        return (
            row["course_id"] == course_id  # type: ignore[index]
            and row["thumb_ref"] == node.thumb_ref  # type: ignore[index]
            and row["name"] == node.name  # type: ignore[index]
            and np.array_equal(self._load_embedding(row), node.embedding)
        )

    def _insert_node_unlocked(
        self, connection: object, node: PlaceNode, course_id: str
    ) -> None:
        filename, digest = self._persist_embedding(node.node_id, node.embedding)
        connection.execute(  # type: ignore[attr-defined]
            """
            INSERT INTO place_nodes(
                node_id, course_id, thumb_ref, name, visits,
                embedding_file, embedding_sha256, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                node.node_id,
                course_id,
                node.thumb_ref,
                node.name,
                node.visits,
                filename,
                digest,
                _format_timestamp(self._clock()),
            ),
        )

    def add_node(self, node: PlaceNode, *, course_id: str) -> PlaceNode:
        if not isinstance(node, PlaceNode):
            raise TypeError("node must be a PlaceNode contract")
        course_id = _require_opaque(course_id, "course_id")
        _require_embedding(node.embedding)
        try:
            with self._transaction() as connection:
                existing = connection.execute(
                    "SELECT * FROM place_nodes WHERE node_id = ?", (node.node_id,)
                ).fetchone()
                if existing is not None:
                    if self._same_stored_node(existing, node, course_id):
                        return self._node_from_row(existing)
                    raise PlaceGraphConflictError(
                        f"node id {node.node_id!r} already names a different place"
                    )
                self._insert_node_unlocked(connection, node, course_id)
                row = connection.execute(
                    "SELECT * FROM place_nodes WHERE node_id = ?", (node.node_id,)
                ).fetchone()
                assert row is not None
                return self._node_from_row(row)
        except BaseException:
            self._recover_after_failed_node_write()
            raise

    @staticmethod
    def _cosine(left: np.ndarray, right: np.ndarray) -> float | None:
        left64 = left.astype(np.float64, copy=False)
        right64 = right.astype(np.float64, copy=False)
        denominator = float(np.linalg.norm(left64) * np.linalg.norm(right64))
        if denominator == 0.0:
            return None
        value = float(np.dot(left64, right64) / denominator)
        return max(-1.0, min(1.0, value))

    @staticmethod
    def _is_temporally_adjacent(
        connection: object, previous_node_id: str, candidate_node_id: str
    ) -> bool:
        if previous_node_id == candidate_node_id:
            return True
        row = connection.execute(  # type: ignore[attr-defined]
            """
            SELECT 1
            FROM place_edges
            WHERE n_success > 0
              AND ((src = ? AND dst = ?) OR (src = ? AND dst = ?))
            LIMIT 1
            """,
            (
                previous_node_id,
                candidate_node_id,
                candidate_node_id,
                previous_node_id,
            ),
        ).fetchone()
        return row is not None

    def _find_match_unlocked(
        self,
        connection: object,
        embedding: np.ndarray,
        course_id: str,
        previous_node_id: str | None,
    ) -> tuple[object, float, bool] | None:
        rows = connection.execute(  # type: ignore[attr-defined]
            "SELECT * FROM place_nodes WHERE course_id = ? ORDER BY node_id",
            (course_id,),
        ).fetchall()
        best: tuple[object, float, bool] | None = None
        for row in rows:
            similarity = self._cosine(embedding, self._load_embedding(row))
            if similarity is None:
                continue
            temporal = previous_node_id is not None and self._is_temporally_adjacent(
                connection, previous_node_id, str(row["node_id"])
            )
            threshold = (
                self._continuity_threshold if temporal else self._loop_closure_threshold
            )
            if similarity < threshold:
                continue
            if best is None or similarity > best[1]:
                best = (row, similarity, temporal)
        return best

    def find_match(
        self,
        embedding: np.ndarray,
        *,
        course_id: str,
        previous_node_id: str | None = None,
    ) -> PlaceMatch | None:
        embedding = _require_embedding(embedding)
        course_id = _require_opaque(course_id, "course_id")
        if previous_node_id is not None:
            previous_node_id = _require_opaque(previous_node_id, "previous_node_id")
        with self._lock:
            if previous_node_id is not None:
                exists = self._execute(
                    "SELECT 1 FROM place_nodes WHERE node_id = ?", (previous_node_id,)
                ).fetchone()
                if exists is None:
                    raise KeyError(previous_node_id)
            match = self._find_match_unlocked(
                self._connection, embedding, course_id, previous_node_id
            )
        if match is None:
            return None
        row, similarity, temporal = match
        return PlaceMatch(self._node_from_row(row), similarity, temporal)

    def observe(
        self,
        *,
        course_id: str,
        embedding: np.ndarray,
        thumb_ref: str,
        name: str,
        previous_node_id: str | None = None,
        node_id: str | None = None,
    ) -> PlaceObservation:
        course_id = _require_opaque(course_id, "course_id")
        embedding = _require_embedding(embedding)
        candidate_id = node_id if node_id is not None else self._node_id_factory()
        candidate_id = _require_opaque(candidate_id, "node_id")
        candidate = PlaceNode(
            node_id=candidate_id,
            embedding=embedding,
            thumb_ref=thumb_ref,
            name=name,
            visits=1,
        )
        if previous_node_id is not None:
            previous_node_id = _require_opaque(previous_node_id, "previous_node_id")

        try:
            with self._transaction() as connection:
                if previous_node_id is not None:
                    previous = connection.execute(
                        "SELECT 1 FROM place_nodes WHERE node_id = ?",
                        (previous_node_id,),
                    ).fetchone()
                    if previous is None:
                        raise KeyError(previous_node_id)
                match = self._find_match_unlocked(
                    connection, embedding, course_id, previous_node_id
                )
                if match is not None:
                    row, similarity, temporal = match
                    connection.execute(
                        "UPDATE place_nodes SET visits = visits + 1 WHERE node_id = ?",
                        (row["node_id"],),
                    )
                    updated = connection.execute(
                        "SELECT * FROM place_nodes WHERE node_id = ?", (row["node_id"],)
                    ).fetchone()
                    assert updated is not None
                    return PlaceObservation(
                        node=self._node_from_row(updated),
                        created=False,
                        cosine_similarity=similarity,
                        used_temporal_continuity=temporal,
                    )

                collision = connection.execute(
                    "SELECT 1 FROM place_nodes WHERE node_id = ?", (candidate.node_id,)
                ).fetchone()
                if collision is not None:
                    raise PlaceGraphConflictError(
                        f"new node id factory returned existing id {candidate.node_id!r}"
                    )
                self._insert_node_unlocked(connection, candidate, course_id)
                stored = connection.execute(
                    "SELECT * FROM place_nodes WHERE node_id = ?", (candidate.node_id,)
                ).fetchone()
                assert stored is not None
                return PlaceObservation(
                    node=self._node_from_row(stored),
                    created=True,
                    cosine_similarity=None,
                    used_temporal_continuity=False,
                )
        except BaseException:
            self._recover_after_failed_node_write()
            raise

    def get_node(self, node_id: str) -> PlaceNode | None:
        node_id = _require_opaque(node_id, "node_id")
        with self._lock:
            row = self._execute(
                "SELECT * FROM place_nodes WHERE node_id = ?", (node_id,)
            ).fetchone()
        return None if row is None else self._node_from_row(row)

    def nodes(self, *, course_id: str | None = None) -> tuple[PlaceNode, ...]:
        if course_id is None:
            statement = "SELECT * FROM place_nodes ORDER BY node_id"
            parameters: tuple[object, ...] = ()
        else:
            course_id = _require_opaque(course_id, "course_id")
            statement = "SELECT * FROM place_nodes WHERE course_id = ? ORDER BY node_id"
            parameters = (course_id,)
        with self._lock:
            rows = self._execute(statement, parameters).fetchall()
        return tuple(self._node_from_row(row) for row in rows)

    def course_of(self, node_id: str) -> str:
        node_id = _require_opaque(node_id, "node_id")
        with self._lock:
            row = self._execute(
                "SELECT course_id FROM place_nodes WHERE node_id = ?", (node_id,)
            ).fetchone()
        if row is None:
            raise KeyError(node_id)
        return str(row["course_id"])

    @staticmethod
    def _edge_from_row(row: object) -> Edge:
        return Edge(
            src=str(row["src"]),  # type: ignore[index]
            dst=str(row["dst"]),  # type: ignore[index]
            n=int(row["n"]),  # type: ignore[index]
            n_success=int(row["n_success"]),  # type: ignore[index]
            dur_ms_p50=int(row["dur_ms_p50"]),  # type: ignore[index]
        )

    def record_traversal(
        self,
        *,
        src: str,
        dst: str,
        duration_ms: int,
        success: bool,
        traversal_id: str,
    ) -> Edge:
        src = _require_opaque(src, "src")
        dst = _require_opaque(dst, "dst")
        if src == dst:
            raise ValueError("a traversal must connect two different nodes")
        if (
            isinstance(duration_ms, bool)
            or not isinstance(duration_ms, int)
            or duration_ms < 0
        ):
            raise ValueError("duration_ms must be a non-negative integer")
        if type(success) is not bool:
            raise TypeError("success must be a bool")
        traversal_id = _require_opaque(traversal_id, "traversal_id")

        with self._transaction() as connection:
            node_count = connection.execute(
                "SELECT count(*) FROM place_nodes WHERE node_id IN (?, ?)", (src, dst)
            ).fetchone()[0]
            if node_count != 2:
                missing = src if self.get_node(src) is None else dst
                raise KeyError(missing)

            existing = connection.execute(
                "SELECT * FROM place_traversals WHERE traversal_id = ?",
                (traversal_id,),
            ).fetchone()
            if existing is not None:
                if (
                    existing["src"] == src
                    and existing["dst"] == dst
                    and int(existing["duration_ms"]) == duration_ms
                    and bool(existing["success"]) is success
                ):
                    row = connection.execute(
                        "SELECT * FROM place_edges WHERE src = ? AND dst = ?",
                        (src, dst),
                    ).fetchone()
                    assert row is not None
                    return self._edge_from_row(row)
                raise PlaceGraphConflictError(
                    f"traversal id {traversal_id!r} already has different content"
                )

            connection.execute(
                """
                INSERT OR IGNORE INTO place_edges(src, dst, n, n_success, dur_ms_p50)
                VALUES (?, ?, 0, 0, 0)
                """,
                (src, dst),
            )
            connection.execute(
                """
                INSERT INTO place_traversals(
                    traversal_id, src, dst, duration_ms, success, recorded_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    traversal_id,
                    src,
                    dst,
                    duration_ms,
                    int(success),
                    _format_timestamp(self._clock()),
                ),
            )
            counts = connection.execute(
                """
                SELECT count(*) AS n, coalesce(sum(success), 0) AS n_success
                FROM place_traversals WHERE src = ? AND dst = ?
                """,
                (src, dst),
            ).fetchone()
            successful_durations = [
                int(row[0])
                for row in connection.execute(
                    """
                    SELECT duration_ms FROM place_traversals
                    WHERE src = ? AND dst = ? AND success = 1
                    ORDER BY duration_ms
                    """,
                    (src, dst),
                ).fetchall()
            ]
            connection.execute(
                """
                UPDATE place_edges
                SET n = ?, n_success = ?, dur_ms_p50 = ?
                WHERE src = ? AND dst = ?
                """,
                (
                    int(counts["n"]),
                    int(counts["n_success"]),
                    _integer_median(successful_durations),
                    src,
                    dst,
                ),
            )
            row = connection.execute(
                "SELECT * FROM place_edges WHERE src = ? AND dst = ?", (src, dst)
            ).fetchone()
            assert row is not None
            return self._edge_from_row(row)

    def get_edge(self, src: str, dst: str) -> Edge | None:
        src = _require_opaque(src, "src")
        dst = _require_opaque(dst, "dst")
        with self._lock:
            row = self._execute(
                "SELECT * FROM place_edges WHERE src = ? AND dst = ?", (src, dst)
            ).fetchone()
        return None if row is None else self._edge_from_row(row)

    def edges(self) -> tuple[Edge, ...]:
        with self._lock:
            rows = self._execute(
                "SELECT * FROM place_edges ORDER BY src, dst"
            ).fetchall()
        return tuple(self._edge_from_row(row) for row in rows)

    def route(self, src: str, dst: str) -> NavigationRoute:
        src = _require_opaque(src, "src")
        dst = _require_opaque(dst, "dst")
        with self._lock:
            known = {
                str(row[0])
                for row in self._execute("SELECT node_id FROM place_nodes").fetchall()
            }
            edge_rows = self._execute(
                "SELECT * FROM place_edges ORDER BY src, dst"
            ).fetchall()
        if src not in known:
            raise KeyError(src)
        if dst not in known:
            raise KeyError(dst)
        if src == dst:
            return NavigationRoute((src,), (), (), 0.0)

        adjacency: dict[str, list[tuple[str, Edge, float]]] = {}
        for row in edge_rows:
            edge = self._edge_from_row(row)
            cost = navigation_cost(edge)
            if math.isfinite(cost):
                adjacency.setdefault(edge.src, []).append((edge.dst, edge, cost))

        distances = {src: 0.0}
        previous: dict[str, tuple[str, Edge, float]] = {}
        queue: list[tuple[float, str]] = [(0.0, src)]
        while queue:
            distance, node_id = heapq.heappop(queue)
            if distance != distances.get(node_id):
                continue
            if node_id == dst:
                break
            for neighbor, edge, cost in adjacency.get(node_id, ()):
                candidate = distance + cost
                if candidate < distances.get(neighbor, math.inf):
                    distances[neighbor] = candidate
                    previous[neighbor] = (node_id, edge, cost)
                    heapq.heappush(queue, (candidate, neighbor))

        if dst not in distances:
            raise NoRouteError(f"no successful traversal path from {src!r} to {dst!r}")

        reversed_nodes = [dst]
        reversed_edges: list[Edge] = []
        reversed_costs: list[float] = []
        cursor = dst
        while cursor != src:
            parent, edge, cost = previous[cursor]
            reversed_nodes.append(parent)
            reversed_edges.append(edge)
            reversed_costs.append(cost)
            cursor = parent
        return NavigationRoute(
            node_ids=tuple(reversed(reversed_nodes)),
            edges=tuple(reversed(reversed_edges)),
            edge_costs_ms=tuple(reversed(reversed_costs)),
            total_cost_ms=distances[dst],
        )

    def verify_integrity(self) -> PlaceGraphVerification:
        try:
            # BEGIN IMMEDIATE is a coherent read snapshot and also excludes a
            # concurrent graph writer while sidecar files are inspected.
            with self._transaction() as connection:
                self._check_sqlite_integrity(connection)
                foreign_key_errors = connection.execute(
                    "PRAGMA foreign_key_check"
                ).fetchall()
                node_rows = connection.execute(
                    "SELECT * FROM place_nodes ORDER BY node_id"
                ).fetchall()
                edge_rows = connection.execute(
                    "SELECT * FROM place_edges ORDER BY src, dst"
                ).fetchall()
                traversal_count = int(
                    connection.execute(
                        "SELECT count(*) FROM place_traversals"
                    ).fetchone()[0]
                )
                if foreign_key_errors:
                    raise PlaceGraphIntegrityError(
                        "place graph foreign-key check failed"
                    )

                referenced = {str(row["embedding_file"]) for row in node_rows}
                final_files = {
                    path.name
                    for path in self._embedding_directory.iterdir()
                    if self._is_owned_embedding_filename(path.name)
                }
                temporary_files = {
                    path.name
                    for path in self._embedding_directory.iterdir()
                    if self._is_owned_temporary_filename(path.name)
                }
                orphaned = final_files - referenced
                if orphaned or temporary_files:
                    unexpected = sorted(orphaned | temporary_files)
                    raise PlaceGraphIntegrityError(
                        f"unreferenced embedding files: {unexpected!r}"
                    )

                for row in node_rows:
                    self._node_from_row(row)
                for row in edge_rows:
                    edge = self._edge_from_row(row)
                    attempts = connection.execute(
                        """
                        SELECT duration_ms, success FROM place_traversals
                        WHERE src = ? AND dst = ? ORDER BY duration_ms
                        """,
                        (edge.src, edge.dst),
                    ).fetchall()
                    durations = [
                        int(item["duration_ms"]) for item in attempts if item["success"]
                    ]
                    if (
                        edge.n != len(attempts)
                        or edge.n_success != len(durations)
                        or edge.dur_ms_p50 != _integer_median(durations)
                    ):
                        raise PlaceGraphIntegrityError(
                            f"edge aggregate mismatch for {edge.src!r} -> {edge.dst!r}"
                        )
        except RuntimeError as exc:
            if isinstance(exc, PlaceGraphIntegrityError):
                raise
            raise PlaceGraphIntegrityError(str(exc)) from exc
        return PlaceGraphVerification(len(node_rows), len(edge_rows), traversal_count)


__all__ = [
    "NavigationRoute",
    "NoRouteError",
    "PlaceGraph",
    "PlaceGraphConflictError",
    "PlaceGraphError",
    "PlaceGraphIntegrityError",
    "PlaceGraphVerification",
    "PlaceMatch",
    "PlaceObservation",
    "navigation_cost",
]
