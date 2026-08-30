from __future__ import annotations

from pathlib import Path
import sqlite3

import pytest

from autodidact.memory import Ledger, LedgerIntegrityError


def _schema_objects(database: Path) -> set[str]:
    with sqlite3.connect(database) as connection:
        return {
            str(row[0])
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'"
            ).fetchall()
        }


def test_ledger_refuses_to_initialize_inside_an_unrelated_database(
    tmp_path: Path,
) -> None:
    database = tmp_path / "unrelated.sqlite"
    with sqlite3.connect(database) as connection:
        connection.execute("CREATE TABLE unrelated(value TEXT NOT NULL)")

    with pytest.raises(LedgerIntegrityError, match="missing ledger_metadata"):
        Ledger(database)

    assert _schema_objects(database) == {"unrelated"}


def test_ledger_rejects_unexpected_objects_added_to_its_schema(
    tmp_path: Path,
) -> None:
    database = tmp_path / "ledger.sqlite"
    Ledger(database).close()
    with sqlite3.connect(database) as connection:
        connection.execute("CREATE TABLE unrelated(value TEXT NOT NULL)")

    with pytest.raises(LedgerIntegrityError, match="schema object set is invalid"):
        Ledger(database)
