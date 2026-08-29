"""Small SQLite primitives shared by the memory stores.

The stores deliberately own their connections.  There is no process-global
connection or mutable registry: callers can open independent instances and
SQLite provides the inter-process serialization.
"""

from __future__ import annotations

import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


class ClosedStoreError(RuntimeError):
    """Raised when a memory store is used after it has been closed."""


class SQLiteStore:
    """Own a durable WAL connection and serialize its local use.

    ``isolation_level=None`` keeps sqlite3 from opening implicit transactions.
    Every mutation in the public stores therefore has an explicit transaction
    boundary, including schema creation.
    """

    def __init__(self, database_path: str | Path, *, timeout_s: float = 30.0) -> None:
        if timeout_s <= 0:
            raise ValueError("timeout_s must be positive")

        path = Path(database_path)
        if str(path) == ":memory:":
            raise ValueError("memory stores require an on-disk database path")
        path = path.resolve(strict=False)
        path.parent.mkdir(parents=True, exist_ok=True)

        self._database_path = path
        self._lock = threading.RLock()
        self._closed = False
        self._connection = sqlite3.connect(
            path,
            timeout=timeout_s,
            isolation_level=None,
            check_same_thread=False,
        )
        self._connection.row_factory = sqlite3.Row
        try:
            self._connection.execute("PRAGMA foreign_keys = ON")
            self._connection.execute(f"PRAGMA busy_timeout = {int(timeout_s * 1000)}")
            self._connection.execute("PRAGMA recursive_triggers = ON")
            if self._connection.execute("PRAGMA recursive_triggers").fetchone()[0] != 1:
                raise RuntimeError("SQLite did not enable recursive triggers")
            journal_mode = self._enable_wal(timeout_s)
            if str(journal_mode).lower() != "wal":
                raise RuntimeError(
                    f"SQLite did not enable WAL mode for {path}: {journal_mode!r}"
                )
            # FULL is intentional: ledger evidence and empirical observations
            # must survive an operating-system crash after commit returns.
            self._connection.execute("PRAGMA synchronous = FULL")
            self._connection.execute("PRAGMA foreign_keys = ON")
        except BaseException:
            self._connection.close()
            self._closed = True
            raise

    def _enable_wal(self, timeout_s: float) -> object:
        """Retry WAL bootstrap while another first opener owns the schema lock."""

        deadline = time.monotonic() + timeout_s
        delay_s = 0.005
        while True:
            try:
                return self._connection.execute("PRAGMA journal_mode = WAL").fetchone()[
                    0
                ]
            except sqlite3.OperationalError as exc:
                code = getattr(exc, "sqlite_errorcode", None)
                base_code = code & 0xFF if isinstance(code, int) else None
                message = str(exc).lower()
                # SQLite's stable primary result codes are 5 (BUSY) and 6
                # (LOCKED). Python 3.10 does not expose their symbolic names.
                retryable = base_code in {5, 6} or any(
                    word in message for word in ("busy", "locked")
                )
                remaining_s = deadline - time.monotonic()
                if not retryable or remaining_s <= 0:
                    raise
                time.sleep(min(delay_s, remaining_s))
                delay_s = min(delay_s * 2.0, 0.1)

    @property
    def database_path(self) -> Path:
        return self._database_path

    @property
    def journal_mode(self) -> str:
        with self._lock:
            return str(self._execute("PRAGMA journal_mode").fetchone()[0]).lower()

    @property
    def synchronous(self) -> int:
        with self._lock:
            return int(self._execute("PRAGMA synchronous").fetchone()[0])

    def _ensure_open(self) -> None:
        if self._closed:
            raise ClosedStoreError(f"store for {self._database_path} is closed")

    def _execute(
        self, statement: str, parameters: tuple[object, ...] = ()
    ) -> sqlite3.Cursor:
        self._ensure_open()
        return self._connection.execute(statement, parameters)

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        """Run one immediate transaction under this instance's reentrant lock."""

        with self._lock:
            self._ensure_open()
            self._connection.execute("BEGIN IMMEDIATE")
            try:
                yield self._connection
            except BaseException:
                if self._connection.in_transaction:
                    self._connection.execute("ROLLBACK")
                raise
            else:
                try:
                    self._connection.execute("COMMIT")
                except BaseException:
                    if self._connection.in_transaction:
                        self._connection.execute("ROLLBACK")
                    raise

    @contextmanager
    def _read_transaction(self) -> Iterator[sqlite3.Connection]:
        """Hold one coherent WAL read snapshot across a multi-query audit."""

        with self._lock:
            self._ensure_open()
            self._connection.execute("BEGIN")
            try:
                yield self._connection
            except BaseException:
                if self._connection.in_transaction:
                    self._connection.execute("ROLLBACK")
                raise
            else:
                try:
                    self._connection.execute("COMMIT")
                except BaseException:
                    if self._connection.in_transaction:
                        self._connection.execute("ROLLBACK")
                    raise

    @staticmethod
    def _check_sqlite_integrity(connection: sqlite3.Connection) -> None:
        result = connection.execute("PRAGMA integrity_check").fetchone()[0]
        if result != "ok":
            raise RuntimeError(f"SQLite integrity check failed: {result}")

    def _sqlite_integrity_check(self) -> None:
        with self._read_transaction() as connection:
            self._check_sqlite_integrity(connection)

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._connection.close()
                self._closed = True

    def __enter__(self) -> "SQLiteStore":
        self._ensure_open()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


__all__ = ["ClosedStoreError", "SQLiteStore"]
