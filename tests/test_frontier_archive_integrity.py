from __future__ import annotations

from pathlib import Path
import sqlite3

import numpy as np
import pytest

from autodidact.contracts import EpisodeMeta, PlaceNode
from autodidact.culture.scene_anchor import (
    AnchorRuntimeLineage,
    PowerOnAnchorOrigin,
)
from autodidact.selfplay import (
    FrontierArchive,
    FrontierArchiveError,
    TierAAnchorReference,
    TierACaptureIntent,
)


_V2_ONLY_TRIGGERS = (
    "tier_a_capture_intents_no_update",
    "tier_a_capture_intents_no_delete",
    "tier_a_capture_resolutions_no_update",
    "tier_a_capture_resolutions_no_delete",
    "frontier_metadata_no_update",
    "frontier_metadata_no_delete",
)


def _episode(episode_id: str) -> EpisodeMeta:
    return EpisodeMeta(
        episode_id=episode_id,
        source="actor",
        config_hash="config:test",
        adapter="sm64",
        speed_x=1.0,
        save_slot_origin=None,
    )


def _place() -> PlaceNode:
    embedding = np.zeros(384, dtype=np.float32)
    embedding[0] = 1.0
    return PlaceNode(
        node_id="place_integrity",
        embedding=embedding,
        thumb_ref="thumb:integrity",
        name="Integrity",
        visits=1,
    )


def _downgrade_to_v1(database: Path) -> None:
    with sqlite3.connect(database) as connection:
        for trigger in _V2_ONLY_TRIGGERS:
            connection.execute(f"DROP TRIGGER {trigger}")
        connection.execute("DROP TABLE tier_a_capture_resolutions")
        connection.execute("DROP TABLE tier_a_capture_intents")
        connection.execute(
            "UPDATE frontier_metadata SET value = '1' WHERE key = 'schema_version'"
        )


def _publish_one_tier_a(archive: FrontierArchive, directory: Path) -> None:
    lineage = archive.begin_power_on_episode(
        _episode("episode_v1_state"),
        run_id="run_integrity",
    )
    place = _place()
    observed_at_ms = 10
    reference = TierAAnchorReference(
        anchor_id=f"anchor_{'a' * 64}",
        manifest_ref=str((directory / "anchor.json").resolve()),
        manifest_sha256="b" * 64,
        state_sha256="c" * 64,
        runtime_lineage=AnchorRuntimeLineage(
            lineage_id=lineage.lineage_id,
            run_id=lineage.run_id,
            place_node=place.node_id,
            episode_meta=lineage.episode_meta,
            origin=PowerOnAnchorOrigin(),
            observed_t_game_ms=observed_at_ms,
        ),
    )
    device = object()
    archive.activate_lineage(lineage, device=device)
    try:
        intent = archive.reserve_tier_a_capture(
            lineage,
            place,
            device=device,
            observed_at_ms=observed_at_ms,
            intent_id="intent_v1_state",
            manifest_ref=reference.manifest_ref,
        )
        assert isinstance(intent, TierACaptureIntent)
        archive.complete_tier_a_capture(intent, reference)
    finally:
        archive.deactivate_lineage(lineage, device=device)


def test_archive_reopens_only_with_complete_v2_schema(tmp_path: Path) -> None:
    missing_table = tmp_path / "missing-table.sqlite"
    FrontierArchive(missing_table).close()
    with sqlite3.connect(missing_table) as connection:
        connection.execute("DROP TABLE frontier_entries")
    with pytest.raises(FrontierArchiveError, match="schema"):
        FrontierArchive(missing_table)

    missing_trigger = tmp_path / "missing-trigger.sqlite"
    FrontierArchive(missing_trigger).close()
    with sqlite3.connect(missing_trigger) as connection:
        connection.execute("DROP TRIGGER frontier_entries_no_update")
    with pytest.raises(FrontierArchiveError, match="schema"):
        FrontierArchive(missing_trigger)


def test_empty_v1_migrates_atomically(tmp_path: Path) -> None:
    database = tmp_path / "empty-v1.sqlite"
    FrontierArchive(database).close()
    _downgrade_to_v1(database)

    migrated = FrontierArchive(database)
    assert migrated.verify_integrity().entry_count == 0
    migrated.close()
    with sqlite3.connect(database) as connection:
        version = connection.execute(
            "SELECT value FROM frontier_metadata WHERE key = 'schema_version'"
        ).fetchone()[0]
    assert version == "2"


def test_v1_with_earned_state_is_rejected_without_inventing_intents(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database = tmp_path / "earned-v1.sqlite"
    archive = FrontierArchive(database)
    # This test constructs an intentionally impossible legacy schema fixture;
    # artifact verification is covered at the live completion boundary.
    monkeypatch.setattr(archive, "_verify_capture_artifact", lambda *_: None)
    _publish_one_tier_a(archive, tmp_path / "artifact")
    archive.close()
    _downgrade_to_v1(database)

    with pytest.raises(FrontierArchiveError, match="without pre-capture intents"):
        FrontierArchive(database)

    with sqlite3.connect(database) as connection:
        version = connection.execute(
            "SELECT value FROM frontier_metadata WHERE key = 'schema_version'"
        ).fetchone()[0]
        intent_table = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE name = 'tier_a_capture_intents'"
        ).fetchone()
    assert version == "1"
    assert intent_table is None
