"""Acceptance tests for WP-05's durable memory stores."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest
import yaml

from autodidact.contracts import (
    Alarm,
    EpisodeMeta,
    GoalContext,
    GoalPredicate,
    GoalSpec,
    GoalVerification,
    PlaceNode,
    SkillRecord,
    Verdict,
    VerdictEvidence,
)
from autodidact.memory import (
    AnchorRecord,
    AuditRecord,
    ConfigHashRecord,
    EvidenceRef,
    Ledger,
    LedgerAnchorLineageError,
    LedgerConflictError,
    LedgerIntegrityError,
    NoRouteError,
    PlaceGraph,
    PlaceGraphIntegrityError,
    SeedSessionRecord,
    SkillConflictError,
    SkillLibrary,
    SkillLibraryIntegrityError,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MEMORY_ACCEPTANCE = yaml.safe_load(
    (REPO_ROOT / "configs" / "acceptance.yaml").read_text(encoding="utf-8")
)["memory"]
FIXED_TIME = datetime(2026, 8, 29, 12, 0, tzinfo=timezone.utc)


def _goal(goal_id: str = "g_mountain") -> GoalSpec:
    return GoalSpec(
        goal_id=goal_id,
        text="Reach the mountain summit",
        predicate=GoalPredicate(
            checker_id="sm64/star_count_delta@v3", params={"delta": 1}
        ),
        difficulty_est=0.5,
        proposer="director",
        context=GoalContext(place_node="n_foyer", save_slot=None),
        verify=GoalVerification(clip_pre_s=3.0, clip_post_s=5.0, vlm_spotcheck_p=0.1),
    )


def _verdict() -> Verdict:
    return Verdict(
        goal_id="g_mountain",
        episode_id="ep_1",
        result="achieved",
        confidence=0.98,
        source="checker",
        evidence=(VerdictEvidence(t_ms=4200, note="star count increased"),),
        flips=0,
    )


def _evidence(label: str) -> EvidenceRef:
    digest = hashlib.sha256(label.encode("utf-8")).hexdigest()
    return EvidenceRef(
        uri=f"replay://ep_1/{label}",
        sha256=f"sha256:{digest}",
        note=f"content-addressed {label} clip",
        t_ms=4200,
    )


def _unit(vector: np.ndarray) -> np.ndarray:
    return (vector / np.linalg.norm(vector)).astype(np.float32)


def _place(node_id: str, embedding: np.ndarray, visits: int = 1) -> PlaceNode:
    return PlaceNode(
        node_id=node_id,
        embedding=embedding,
        thumb_ref=f"replay://tour/{node_id}",
        name=f"place {node_id}",
        visits=visits,
    )


def _create_v1_ledger_schema(connection: sqlite3.Connection) -> None:
    connection.executescript(
        f"""
        CREATE TABLE ledger_metadata (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        ) WITHOUT ROWID;
        INSERT INTO ledger_metadata(key, value)
        VALUES ('schema_version', '1');
        CREATE TABLE ledger_records (
            sequence INTEGER PRIMARY KEY,
            event_id TEXT NOT NULL UNIQUE,
            kind TEXT NOT NULL CHECK (
                kind IN (
                    'goal', 'verdict', 'alarm', 'audit',
                    'seed_session', 'config_hash'
                )
            ),
            recorded_at TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            previous_hash TEXT NOT NULL CHECK (length(previous_hash) = 64),
            record_hash TEXT NOT NULL UNIQUE CHECK (length(record_hash) = 64),
            CHECK (sequence > 0),
            CHECK (typeof(sequence) = 'integer')
        );
        CREATE INDEX ledger_records_kind_sequence
        ON ledger_records(kind, sequence);
        CREATE TRIGGER ledger_records_no_update
        BEFORE UPDATE ON ledger_records
        BEGIN
            SELECT RAISE(ABORT, 'ledger_records is append-only');
        END;
        CREATE TRIGGER ledger_records_no_delete
        BEFORE DELETE ON ledger_records
        BEGIN
            SELECT RAISE(ABORT, 'ledger_records is append-only');
        END;
        CREATE TRIGGER ledger_records_identity_guard
        BEFORE INSERT ON ledger_records
        WHEN EXISTS (
            SELECT 1 FROM ledger_records
            WHERE sequence = NEW.sequence
               OR event_id = NEW.event_id
               OR record_hash = NEW.record_hash
        )
        BEGIN
            SELECT RAISE(ABORT, 'ledger record identity already exists');
        END;
        CREATE TRIGGER ledger_records_chain_guard
        BEFORE INSERT ON ledger_records
        WHEN NEW.sequence != coalesce(
                (SELECT sequence + 1 FROM ledger_records
                 ORDER BY sequence DESC LIMIT 1),
                1
             )
          OR NEW.previous_hash != coalesce(
                (SELECT record_hash FROM ledger_records
                 ORDER BY sequence DESC LIMIT 1),
                '{"0" * 64}'
             )
        BEGIN
            SELECT RAISE(ABORT, 'ledger insert does not extend the current head');
        END;
        CREATE TRIGGER ledger_metadata_no_update
        BEFORE UPDATE ON ledger_metadata
        BEGIN
            SELECT RAISE(ABORT, 'ledger metadata is immutable');
        END;
        CREATE TRIGGER ledger_metadata_no_delete
        BEFORE DELETE ON ledger_metadata
        BEGIN
            SELECT RAISE(ABORT, 'ledger metadata is immutable');
        END;
        """
    )


def test_ledger_persists_every_required_record_as_a_verified_hash_chain(
    tmp_path: Path,
) -> None:
    database = tmp_path / "ledger.sqlite"

    def clock() -> datetime:
        return FIXED_TIME

    with Ledger(database, clock=clock) as ledger:
        goal = ledger.append_goal(_goal())
        verdict = ledger.append_verdict(_verdict())
        alarm = ledger.append_alarm(
            Alarm(
                alarm_id="alarm_1",
                tripwire="judge_drift",
                severity="critical",
                detail="checker disagreement exceeded five percent",
                action_taken="pause_channel",
            )
        )
        audit = ledger.append_audit(
            AuditRecord(
                audit_id="audit_1",
                subject_id=verdict.event_id,
                auditor="night_teacher",
                finding="confirmed from an independently sampled outcome clip",
                evidence=(_evidence("audit"),),
            )
        )
        seed = ledger.append_seed_session(
            SeedSessionRecord(
                session_id="seed_1",
                episode_ids=("ep_1",),
                goal_ids=("g_mountain",),
                summary="seed player reached the mountain base",
                evidence=(_evidence("seed"),),
            )
        )
        config = ledger.append_config_hash(
            ConfigHashRecord(
                config_id="run_1",
                config_ref="runs/sm64_m1.yaml",
                config_hash="sha256:" + hashlib.sha256(b"config").hexdigest(),
            )
        )
        anchor = ledger.append_anchor(
            AnchorRecord(
                anchor_id=f"anchor_{'a' * 64}",
                lineage_id="lineage_1",
                run_id="run_1",
                place_node="n_castle_grounds",
                episode=EpisodeMeta(
                    episode_id="ep_reached_from_boot",
                    source="actor",
                    config_hash="sha256:config",
                    adapter="sm64",
                    speed_x=4.0,
                    save_slot_origin=None,
                ),
                origin="power_on",
                parent_anchor_id=None,
                observed_t_game_ms=42_000,
                manifest_ref="anchors/castle-grounds/anchor.json",
                manifest_sha256=hashlib.sha256(b"anchor-manifest").hexdigest(),
                state_sha256=hashlib.sha256(b"anchor-state").hexdigest(),
            )
        )

        assert ledger.journal_mode == "wal"
        assert ledger.synchronous == 2  # SQLite FULL
        assert ledger.database_path.is_absolute()
        assert [goal.sequence, verdict.sequence, alarm.sequence] == [1, 2, 3]
        assert [audit.kind, seed.kind, config.kind, anchor.kind] == [
            "audit",
            "seed_session",
            "config_hash",
            "anchor",
        ]
        assert ledger.append_goal(_goal()).sequence == goal.sequence
        verification = ledger.verify_integrity()
        assert verification.record_count == 7
        assert verification.head_hash == anchor.record_hash

    with Ledger(database, clock=clock) as reopened:
        assert [record.kind for record in reopened.records()] == [
            "goal",
            "verdict",
            "alarm",
            "audit",
            "seed_session",
            "config_hash",
            "anchor",
        ]
        assert reopened.records(kind="verdict")[0].payload == _verdict()
        assert reopened.records(kind="anchor")[0].payload == anchor.payload
        assert reopened.verify_integrity().record_count == 7


def test_anchor_record_rejects_unearned_or_incoherent_lineage() -> None:
    base = {
        "anchor_id": f"anchor_{'a' * 64}",
        "lineage_id": "lineage_1",
        "run_id": "run_1",
        "place_node": "n_1",
        "episode": EpisodeMeta(
            episode_id="ep_1",
            source="actor",
            config_hash="sha256:config",
            adapter="sm64",
            speed_x=4.0,
            save_slot_origin=None,
        ),
        "origin": "power_on",
        "parent_anchor_id": None,
        "observed_t_game_ms": 100,
        "manifest_ref": "anchors/anchor_1/anchor.json",
        "manifest_sha256": hashlib.sha256(b"manifest").hexdigest(),
        "state_sha256": hashlib.sha256(b"state").hexdigest(),
    }

    AnchorRecord(**base)
    with pytest.raises(ValueError, match="runtime training episodes"):
        AnchorRecord(
            **{
                **base,
                "episode": EpisodeMeta(
                    episode_id="ep_eval",
                    source="eval",
                    config_hash="sha256:config",
                    adapter="sm64",
                    speed_x=1.0,
                    save_slot_origin=None,
                ),
            }
        )
    with pytest.raises(ValueError, match="SM64 adapter"):
        AnchorRecord(
            **{
                **base,
                "episode": EpisodeMeta(
                    episode_id="ep_wrong_adapter",
                    source="actor",
                    config_hash="sha256:config",
                    adapter="other",
                    speed_x=1.0,
                    save_slot_origin=None,
                ),
            }
        )
    with pytest.raises(ValueError, match="complete parent"):
        AnchorRecord(**{**base, "origin": "earned_anchor"})

    parent_id = f"anchor_{'b' * 64}"
    earned = {
        **base,
        "origin": "earned_anchor",
        "parent_anchor_id": parent_id,
        "parent_manifest_sha256": "c" * 64,
        "parent_state_sha256": "d" * 64,
        "episode": EpisodeMeta(
            episode_id="ep_earned",
            source="hint_biased",
            config_hash="sha256:config",
            adapter="sm64",
            speed_x=4.0,
            save_slot_origin=parent_id,
        ),
    }
    AnchorRecord(**earned)
    with pytest.raises(ValueError, match="must match EpisodeMeta"):
        AnchorRecord(
            **{
                **earned,
                "episode": EpisodeMeta(
                    episode_id="ep_wrong_parent",
                    source="actor",
                    config_hash="sha256:config",
                    adapter="sm64",
                    speed_x=4.0,
                    save_slot_origin=f"anchor_{'e' * 64}",
                ),
            }
        )


def test_ledger_requires_recorded_matching_parent_anchor_evidence(
    tmp_path: Path,
) -> None:
    parent_id = f"anchor_{'a' * 64}"
    parent_manifest = "b" * 64
    parent_state = "c" * 64
    root = AnchorRecord(
        anchor_id=parent_id,
        lineage_id="lineage_root",
        run_id="run_1",
        place_node="place_root",
        episode=EpisodeMeta(
            episode_id="ep_root",
            source="actor",
            config_hash="sha256:config",
            adapter="sm64",
            speed_x=4.0,
            save_slot_origin=None,
        ),
        origin="power_on",
        observed_t_game_ms=100,
        manifest_ref="anchors/root/anchor.json",
        manifest_sha256=parent_manifest,
        state_sha256=parent_state,
    )
    child = AnchorRecord(
        anchor_id=f"anchor_{'d' * 64}",
        lineage_id="lineage_child",
        run_id="run_1",
        place_node="place_child",
        episode=EpisodeMeta(
            episode_id="ep_child",
            source="hint_biased",
            config_hash="sha256:config",
            adapter="sm64",
            speed_x=4.0,
            save_slot_origin=parent_id,
        ),
        origin="earned_anchor",
        parent_anchor_id=parent_id,
        parent_manifest_sha256=parent_manifest,
        parent_state_sha256=parent_state,
        observed_t_game_ms=200,
        manifest_ref="anchors/child/anchor.json",
        manifest_sha256="e" * 64,
        state_sha256="f" * 64,
    )

    with Ledger(tmp_path / "ledger.sqlite", clock=lambda: FIXED_TIME) as ledger:
        with pytest.raises(LedgerAnchorLineageError, match="not recorded"):
            ledger.append_anchor(child)
        ledger.append_anchor(root)
        with pytest.raises(LedgerAnchorLineageError, match="does not match"):
            ledger.append_anchor(
                AnchorRecord.model_validate(
                    {
                        **child.model_dump(mode="json"),
                        "parent_manifest_sha256": "0" * 64,
                    }
                )
            )
        assert ledger.append_anchor(child).sequence == 2
        with pytest.raises(LedgerConflictError, match="anchor identity"):
            ledger.append_anchor(root, event_id="alias:root-anchor")
        assert ledger.verify_integrity().record_count == 2


def test_ledger_migrates_nonempty_v1_chain_before_accepting_anchors(
    tmp_path: Path,
) -> None:
    database = tmp_path / "legacy-ledger.sqlite"
    legacy_payload = ConfigHashRecord(
        config_id="legacy",
        config_ref="configs/legacy.yaml",
        config_hash="sha256:" + hashlib.sha256(b"legacy-config").hexdigest(),
    )
    legacy_payload_json = json.dumps(
        legacy_payload.model_dump(mode="json"),
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )
    recorded_at = FIXED_TIME.isoformat(timespec="microseconds").replace("+00:00", "Z")
    legacy_envelope = json.dumps(
        {
            "event_id": "config_hash:legacy",
            "kind": "config_hash",
            "payload_json": legacy_payload_json,
            "previous_hash": "0" * 64,
            "recorded_at": recorded_at,
            "sequence": 1,
        },
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )
    legacy_hash = hashlib.sha256(legacy_envelope.encode("utf-8")).hexdigest()
    with sqlite3.connect(database) as raw:
        _create_v1_ledger_schema(raw)
        raw.execute(
            """
            INSERT INTO ledger_records(
                sequence, event_id, kind, recorded_at, payload_json,
                previous_hash, record_hash
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                1,
                "config_hash:legacy",
                "config_hash",
                recorded_at,
                legacy_payload_json,
                "0" * 64,
                legacy_hash,
            ),
        )

    with Ledger(database, clock=lambda: FIXED_TIME) as ledger:
        original = ledger.append_config_hash(
            legacy_payload,
            event_id="config_hash:legacy",
        )
        assert (original.sequence, original.record_hash) == (1, legacy_hash)
        record = ledger.append_anchor(
            AnchorRecord(
                anchor_id=f"anchor_{'f' * 64}",
                lineage_id="lineage_migrated",
                run_id="run_1",
                place_node="n_1",
                episode=EpisodeMeta(
                    episode_id="ep_1",
                    source="director_seed",
                    config_hash="sha256:config",
                    adapter="sm64",
                    speed_x=4.0,
                    save_slot_origin=None,
                ),
                origin="power_on",
                parent_anchor_id=None,
                observed_t_game_ms=1_000,
                manifest_ref="anchors/anchor_migrated/anchor.json",
                manifest_sha256=hashlib.sha256(b"migrated").hexdigest(),
                state_sha256=hashlib.sha256(b"migrated-state").hexdigest(),
            )
        )
        assert record.kind == "anchor"
        assert record.sequence == 2
        assert record.previous_hash == legacy_hash
        assert ledger.records(kind="config_hash")[0].payload == legacy_payload
        assert ledger.verify_integrity().record_count == 2

    with sqlite3.connect(database) as raw:
        assert raw.execute(
            "SELECT value FROM ledger_metadata WHERE key = 'schema_version'"
        ).fetchone() == ("2",)
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            raw.execute(
                "UPDATE ledger_records SET event_id = 'forged' WHERE sequence = 1"
            )
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            raw.execute("DELETE FROM ledger_records WHERE sequence = 1")


def test_ledger_refuses_corrupt_v1_chain_without_relabelling_it(
    tmp_path: Path,
) -> None:
    database = tmp_path / "corrupt-legacy-ledger.sqlite"
    with sqlite3.connect(database) as raw:
        _create_v1_ledger_schema(raw)
        raw.execute(
            "INSERT INTO ledger_records VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                1,
                "config_hash:corrupt",
                "config_hash",
                "2026-08-29T12:00:00.000000Z",
                "{}",
                "0" * 64,
                "f" * 64,
            ),
        )

    with pytest.raises(LedgerIntegrityError):
        Ledger(database)

    with sqlite3.connect(database) as raw:
        version = raw.execute(
            "SELECT value FROM ledger_metadata WHERE key = 'schema_version'"
        ).fetchone()
        table_sql = raw.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' "
            "AND name = 'ledger_records'"
        ).fetchone()[0]
        record_count = raw.execute("SELECT count(*) FROM ledger_records").fetchone()
    assert version == ("1",)
    assert "'anchor'" not in table_sql
    assert record_count == (1,)


def test_ledger_reopen_refuses_missing_records_table_without_recreating_it(
    tmp_path: Path,
) -> None:
    database = tmp_path / "missing-records.sqlite"
    with Ledger(database, clock=lambda: FIXED_TIME) as ledger:
        ledger.append_goal(_goal())

    with sqlite3.connect(database) as raw:
        raw.execute("DROP TABLE ledger_records")

    with pytest.raises(
        LedgerIntegrityError,
        match="missing required table 'ledger_records'",
    ):
        Ledger(database, clock=lambda: FIXED_TIME)

    with sqlite3.connect(database) as raw:
        assert raw.execute(
            "SELECT value FROM ledger_metadata WHERE key = 'schema_version'"
        ).fetchone() == ("2",)
        assert (
            raw.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' "
                "AND name = 'ledger_records'"
            ).fetchone()
            is None
        )


def test_ledger_v1_migration_refuses_missing_source_guard_atomically(
    tmp_path: Path,
) -> None:
    database = tmp_path / "missing-v1-guard.sqlite"
    with sqlite3.connect(database) as raw:
        _create_v1_ledger_schema(raw)
        raw.execute("DROP TRIGGER ledger_records_no_delete")

    with pytest.raises(
        LedgerIntegrityError,
        match="missing required trigger 'ledger_records_no_delete'",
    ):
        Ledger(database, clock=lambda: FIXED_TIME)

    with sqlite3.connect(database) as raw:
        assert raw.execute(
            "SELECT value FROM ledger_metadata WHERE key = 'schema_version'"
        ).fetchone() == ("1",)
        table_sql = raw.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' "
            "AND name = 'ledger_records'"
        ).fetchone()[0]
        assert "'anchor'" not in table_sql
        assert (
            raw.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'trigger' "
                "AND name = 'ledger_records_no_delete'"
            ).fetchone()
            is None
        )


def test_ledger_rejects_mutation_conflicts_and_missing_immutability_guard(
    tmp_path: Path,
) -> None:
    database = tmp_path / "ledger.sqlite"
    ledger = Ledger(database, clock=lambda: FIXED_TIME)
    ledger.append_goal(_goal())
    with pytest.raises(LedgerConflictError):
        ledger.append_goal(_goal("g_other"), event_id="goal:g_mountain")
    ledger.close()

    with sqlite3.connect(database) as raw:
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            raw.execute(
                "UPDATE ledger_records SET payload_json = '{}' WHERE sequence = 1"
            )
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            raw.execute("DELETE FROM ledger_records WHERE sequence = 1")

        # Simulate out-of-band corruption which does not also rewrite the
        # unkeyed chain. A malicious file owner could recompute the whole chain;
        # the ledger deliberately makes no cryptographic-authenticity claim.
        raw.execute("DROP TRIGGER ledger_records_no_update")
        raw.execute("UPDATE ledger_records SET payload_json = '{}' WHERE sequence = 1")
        raw.commit()

    with pytest.raises(
        LedgerIntegrityError,
        match="missing required trigger 'ledger_records_no_update'",
    ):
        Ledger(database, clock=lambda: FIXED_TIME)

    with sqlite3.connect(database) as raw:
        assert (
            raw.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'trigger' "
                "AND name = 'ledger_records_no_update'"
            ).fetchone()
            is None
        )


def test_insert_guards_defeat_replace_and_reject_non_head_ledger_rows(
    tmp_path: Path,
) -> None:
    database = tmp_path / "ledger.sqlite"
    with Ledger(database, clock=lambda: FIXED_TIME) as ledger:
        ledger.append_goal(_goal())

    with sqlite3.connect(database) as raw:
        with pytest.raises(
            sqlite3.IntegrityError, match="identity already exists|current head"
        ):
            raw.execute(
                """
                INSERT OR REPLACE INTO ledger_records
                SELECT * FROM ledger_records WHERE sequence = 1
                """
            )
        with pytest.raises(sqlite3.IntegrityError, match="current head"):
            raw.execute(
                """
                INSERT INTO ledger_records(
                    sequence, event_id, kind, recorded_at, payload_json,
                    previous_hash, record_hash
                ) VALUES (3, 'bad-gap', 'alarm', ?, '{}', ?, ?)
                """,
                (
                    FIXED_TIME.isoformat(),
                    "0" * 64,
                    "1" * 64,
                ),
            )

    with Ledger(database) as ledger:
        assert ledger.verify_integrity().record_count == 1


def test_parallel_first_open_bootstraps_wal_without_busy_failures(
    tmp_path: Path,
) -> None:
    database = tmp_path / "parallel.sqlite"
    workers = 8
    barrier = threading.Barrier(workers)

    def open_once(_: int) -> str:
        barrier.wait()
        with Ledger(database, timeout_s=5.0) as ledger:
            return ledger.journal_mode

    with ThreadPoolExecutor(max_workers=workers) as pool:
        modes = list(pool.map(open_once, range(workers)))

    assert modes == ["wal"] * workers
    with Ledger(database) as ledger:
        assert ledger.verify_integrity().record_count == 0


def test_independent_ledger_connections_serialize_concurrent_appends(
    tmp_path: Path,
) -> None:
    database = tmp_path / "ledger.sqlite"
    first = Ledger(database)
    second = Ledger(database)

    def append(index: int) -> int:
        owner = first if index % 2 else second
        record = owner.append_alarm(
            Alarm(
                alarm_id=f"a_{index}",
                tripwire="latency",
                severity="warning",
                detail=f"latency sample {index} exceeded its budget",
                action_taken="notify",
            )
        )
        return record.sequence

    with ThreadPoolExecutor(max_workers=4) as pool:
        sequences = list(pool.map(append, range(24)))

    assert sorted(sequences) == list(range(1, 25))
    assert first.verify_integrity().record_count == 24
    first.close()
    second.close()


def test_place_graph_recovers_scripted_revisits_without_cross_course_merges(
    tmp_path: Path,
) -> None:
    rng = np.random.default_rng(7)
    bases = [_unit(rng.normal(size=384).astype(np.float32)) for _ in range(12)]
    node_ids = iter(f"n_{index}" for index in range(100))
    graph = PlaceGraph(
        tmp_path / "places.sqlite",
        loop_closure_threshold=0.94,
        continuity_threshold=0.90,
        node_id_factory=lambda: next(node_ids),
    )
    assert graph.database_path.is_absolute()
    assert graph.embedding_directory.is_absolute()

    for base in bases:
        assert graph.observe(
            course_id="castle_grounds",
            embedding=base,
            thumb_ref="replay://tour/first-pass",
            name="castle grounds",
        ).created

    recovered = 0
    for base in bases:
        noisy = _unit(base + rng.normal(0.0, 0.005, 384).astype(np.float32))
        observation = graph.observe(
            course_id="castle_grounds",
            embedding=noisy,
            thumb_ref="replay://tour/revisit",
            name="castle grounds revisit",
        )
        recovered += int(not observation.created)

    recall = recovered / len(bases)
    assert recall >= MEMORY_ACCEPTANCE["min_loop_closure_recall"]

    # Even a byte-identical visual vector cannot merge across courses.
    other_course = graph.observe(
        course_id="bob_omb_battlefield",
        embedding=bases[0],
        thumb_ref="replay://tour/course-entry",
        name="battlefield entrance",
    )
    false_course_merges = int(not other_course.created)
    assert false_course_merges <= MEMORY_ACCEPTANCE["max_false_course_merges"]
    assert len(graph.nodes(course_id="castle_grounds")) == len(bases)
    assert len(graph.nodes(course_id="bob_omb_battlefield")) == 1
    assert len(list(graph.embedding_directory.glob("*.npy"))) == len(bases) + 1
    assert graph.verify_integrity().node_count == len(bases) + 1
    graph.close()


def test_temporal_matching_edges_and_dijkstra_use_empirical_costs(
    tmp_path: Path,
) -> None:
    graph = PlaceGraph(
        tmp_path / "places.sqlite",
        loop_closure_threshold=0.95,
        continuity_threshold=0.90,
    )
    basis = np.eye(4, 384, dtype=np.float32)
    for node_id, embedding in zip(("a", "b", "c"), basis[:3]):
        graph.add_node(_place(node_id, embedding), course_id="castle")

    first_ab = graph.record_traversal(
        src="a", dst="b", duration_ms=100, success=True, traversal_id="ab_1"
    )
    graph.record_traversal(
        src="a", dst="b", duration_ms=400, success=False, traversal_id="ab_2"
    )
    graph.record_traversal(
        src="b", dst="c", duration_ms=100, success=True, traversal_id="bc_1"
    )
    graph.record_traversal(
        src="a", dst="c", duration_ms=350, success=True, traversal_id="ac_1"
    )
    graph.record_traversal(
        src="c", dst="a", duration_ms=50, success=False, traversal_id="ca_1"
    )
    assert first_ab.n == 1
    assert (
        graph.record_traversal(
            src="a", dst="b", duration_ms=100, success=True, traversal_id="ab_1"
        ).n
        == 2
    )

    edge_ab = graph.get_edge("a", "b")
    assert edge_ab is not None
    assert (edge_ab.n, edge_ab.n_success, edge_ab.dur_ms_p50) == (2, 1, 100)
    route = graph.route("a", "c")
    assert route.node_ids == ("a", "b", "c")
    assert route.waypoint_node_ids == ("b", "c")
    assert route.edge_costs_ms == (200.0, 100.0)
    assert route.total_cost_ms == 300.0
    with pytest.raises(NoRouteError):
        graph.route("c", "a")

    # b is below the ordinary loop threshold but is a proven temporal neighbor
    # of a, so continuity admits it without weakening unrelated loop closures.
    query = _unit(0.92 * basis[1] + np.sqrt(1.0 - 0.92**2) * basis[3])
    match = graph.find_match(query, course_id="castle", previous_node_id="a")
    assert match is not None
    assert match.node.node_id == "b"
    assert match.used_temporal_continuity

    verification = graph.verify_integrity()
    assert (verification.edge_count, verification.traversal_count) == (4, 5)
    graph.close()

    with sqlite3.connect(tmp_path / "places.sqlite") as raw:
        with pytest.raises(sqlite3.IntegrityError, match="identity already exists"):
            raw.execute(
                """
                INSERT OR REPLACE INTO place_traversals
                SELECT * FROM place_traversals WHERE traversal_id = 'ab_1'
                """
            )

    with PlaceGraph(tmp_path / "places.sqlite") as reopened:
        assert reopened.verify_integrity().traversal_count == 5


def test_place_embedding_sidecars_recover_rollbacks_and_reconcile_orphans(
    tmp_path: Path,
) -> None:
    moments = iter((datetime(2026, 1, 1), FIXED_TIME))
    database = tmp_path / "places.sqlite"
    graph = PlaceGraph(database, clock=lambda: next(moments))
    node = _place("rollback_node", np.eye(1, 384, dtype=np.float32)[0])

    # The first write persists its sidecar and then fails timestamp validation.
    # Rollback recovery must remove that file so the same identity is reusable.
    with pytest.raises(ValueError, match="timezone-aware"):
        graph.add_node(node, course_id="castle")
    assert not list(graph.embedding_directory.glob("*.npy"))
    assert graph.add_node(node, course_id="castle").node_id == node.node_id
    sidecar_directory = graph.embedding_directory
    sidecar = next(sidecar_directory.glob("*.npy"))
    namespace = sidecar.name.split("-", maxsplit=1)[0]

    owned_orphan = sidecar_directory / f"{namespace}-{'f' * 64}.npy"
    owned_temporary = sidecar_directory / f".{namespace}-{'e' * 64}.npy.{'d' * 32}.tmp"
    owned_orphan.write_bytes(b"not a referenced embedding")
    owned_temporary.write_bytes(b"partial")

    # These names are outside this database's namespace and may belong to a
    # caller. Reconciliation must never remove them.
    unrelated_npy = sidecar_directory / "unrelated.npy"
    unrelated_temporary = sidecar_directory / ".unrelated.tmp"
    unrelated_npy.write_bytes(b"caller-owned")
    unrelated_temporary.write_bytes(b"caller-owned")
    graph.close()

    with PlaceGraph(database) as reopened:
        assert not owned_orphan.exists()
        assert not owned_temporary.exists()
        assert unrelated_npy.read_bytes() == b"caller-owned"
        assert unrelated_temporary.read_bytes() == b"caller-owned"
        assert reopened.verify_integrity().node_count == 1

        late_owned_orphan = sidecar_directory / f"{namespace}-{'a' * 64}.npy"
        late_owned_orphan.write_bytes(b"unexpected")
        with pytest.raises(PlaceGraphIntegrityError, match="unreferenced"):
            reopened.verify_integrity()


def test_place_graphs_safely_share_a_sidecar_directory(tmp_path: Path) -> None:
    shared_directory = tmp_path / "shared-sidecars"
    shared_directory.mkdir()
    unrelated = shared_directory / "keep.npy"
    unrelated.write_bytes(b"not managed by either graph")
    basis = np.eye(2, 384, dtype=np.float32)

    with PlaceGraph(
        tmp_path / "first.sqlite", embedding_directory=shared_directory
    ) as first:
        first.add_node(_place("same_node", basis[0]), course_id="castle")
        with PlaceGraph(
            tmp_path / "second.sqlite", embedding_directory=shared_directory
        ) as second:
            second.add_node(_place("same_node", basis[1]), course_id="castle")
            assert first.verify_integrity().node_count == 1
            assert second.verify_integrity().node_count == 1

    managed = sorted(shared_directory.glob("*-*.npy"))
    assert len(managed) == 2
    assert (
        managed[0].name.split("-", maxsplit=1)[0]
        != managed[1].name.split("-", maxsplit=1)[0]
    )
    assert unrelated.read_bytes() == b"not managed by either graph"

    with PlaceGraph(
        tmp_path / "first.sqlite", embedding_directory=shared_directory
    ) as reopened:
        assert reopened.get_node("same_node") is not None
        assert len(managed) == sum(path.exists() for path in managed)
        assert unrelated.exists()


def test_skill_library_tracks_idempotent_attempts_and_success_estimates(
    tmp_path: Path,
) -> None:
    database = tmp_path / "skills.sqlite"
    skill = SkillRecord(
        skill_id="skill_bridge",
        name="reach the bridge",
        goal_embedding=np.linspace(-1, 1, 256, dtype=np.float32),
        context_sig="course:castle",
        n=0,
        n_success=0,
        dur_ms_p50=0,
    )
    with SkillLibrary(database, clock=lambda: FIXED_TIME) as library:
        assert library.database_path.is_absolute()
        stored = library.register(skill)
        assert np.array_equal(stored.goal_embedding, skill.goal_embedding)
        imported = SkillRecord(
            skill_id="skill_imported",
            name="imported summary",
            goal_embedding=np.zeros(256, dtype=np.float32),
            context_sig="course:grounds",
            n=4,
            n_success=2,
            dur_ms_p50=500,
        )
        with pytest.raises(ValueError, match="only fresh zero-stat"):
            library.register(imported)
        library.record_attempt(
            skill.skill_id, success=True, duration_ms=100, attempt_id="try_1"
        )
        library.record_attempt(
            skill.skill_id, success=False, duration_ms=300, attempt_id="try_2"
        )
        updated = library.record_attempt(
            skill.skill_id, success=True, duration_ms=200, attempt_id="try_3"
        )
        assert (updated.n, updated.n_success, updated.dur_ms_p50) == (3, 2, 150)
        assert library.success_probability(skill.skill_id) == pytest.approx(0.6)
        assert [
            item.skill_id for item in library.skills(context_sig="course:castle")
        ] == [skill.skill_id]

        # Delivery retries do not double-count, while conflicting reuse fails.
        retried = library.record_attempt(
            skill.skill_id, success=True, duration_ms=100, attempt_id="try_1"
        )
        assert retried.n == 3
        with pytest.raises(SkillConflictError):
            library.record_attempt(
                skill.skill_id, success=False, duration_ms=100, attempt_id="try_1"
            )
        assert library.verify_integrity().attempt_count == 3

    with sqlite3.connect(database) as raw:
        with pytest.raises(sqlite3.IntegrityError, match="identity already exists"):
            raw.execute(
                "INSERT OR REPLACE INTO skills SELECT * FROM skills "
                "WHERE skill_id = 'skill_bridge'"
            )
        with pytest.raises(sqlite3.IntegrityError, match="identity already exists"):
            raw.execute(
                "INSERT OR REPLACE INTO skill_attempts SELECT * FROM skill_attempts "
                "WHERE attempt_id = 'try_1'"
            )

    with SkillLibrary(database) as reopened:
        restored = reopened.get(skill.skill_id)
        assert restored is not None
        assert (restored.n, restored.n_success, restored.dur_ms_p50) == (3, 2, 150)
        assert len(reopened.attempts(skill_id=skill.skill_id)) == 3


def test_skill_library_rejects_legacy_aggregate_schema_during_open(
    tmp_path: Path,
) -> None:
    database = tmp_path / "legacy-skills.sqlite"
    with sqlite3.connect(database) as raw:
        raw.execute(
            """
            CREATE TABLE skill_library_metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            ) WITHOUT ROWID
            """
        )
        raw.execute(
            "INSERT INTO skill_library_metadata(key, value) VALUES (?, ?)",
            ("schema_version", "1"),
        )
        raw.execute(
            """
            CREATE TABLE skills (
                skill_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                goal_embedding BLOB NOT NULL,
                embedding_sha256 TEXT NOT NULL,
                context_sig TEXT NOT NULL,
                baseline_n INTEGER NOT NULL,
                baseline_successes INTEGER NOT NULL,
                baseline_p50_ms INTEGER NOT NULL,
                created_at TEXT NOT NULL
            ) WITHOUT ROWID
            """
        )
        raw.execute(
            """
            INSERT INTO skills VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "legacy",
                "legacy imported summary",
                sqlite3.Binary(b"legacy aggregate has no exact attempt history"),
                "0" * 64,
                "course:legacy",
                4,
                2,
                500,
                FIXED_TIME.isoformat(),
            ),
        )

    with pytest.raises(
        SkillLibraryIntegrityError,
        match="legacy skill schema v1.*cannot be migrated exactly",
    ):
        SkillLibrary(database)

    # Construction failure is early and transactional: it does not relabel or
    # discard the legacy data.
    with sqlite3.connect(database) as raw:
        version = raw.execute(
            "SELECT value FROM skill_library_metadata WHERE key = ?",
            ("schema_version",),
        ).fetchone()[0]
        skill_count = raw.execute("SELECT count(*) FROM skills").fetchone()[0]
    assert (version, skill_count) == ("1", 1)


def test_memory_stores_fail_closed_on_invalid_contract_dimensions(
    tmp_path: Path,
) -> None:
    graph = PlaceGraph(tmp_path / "places.sqlite")
    with pytest.raises(ValueError, match="shape"):
        graph.find_match(np.zeros(383, dtype=np.float32), course_id="castle_grounds")
    with pytest.raises(ValueError, match="dtype"):
        graph.find_match(np.zeros(384, dtype=np.float64), course_id="castle_grounds")
    with pytest.raises(ValueError, match="non-zero norm"):
        graph.find_match(np.zeros(384, dtype=np.float32), course_id="castle_grounds")
    with pytest.raises(TypeError, match="traversal_id"):
        graph.record_traversal(
            src="a",
            dst="b",
            success=True,
            duration_ms=1,  # type: ignore[call-arg]
        )
    with pytest.raises(ValueError, match="traversal_id"):
        graph.record_traversal(
            src="a", dst="b", success=True, duration_ms=1, traversal_id=""
        )
    graph.close()

    library = SkillLibrary(tmp_path / "skills.sqlite")
    with pytest.raises(TypeError, match="attempt_id"):
        library.record_attempt(
            "unknown",
            success=True,
            duration_ms=1,  # type: ignore[call-arg]
        )
    with pytest.raises(KeyError):
        library.record_attempt(
            "unknown", success=True, duration_ms=1, attempt_id="missing"
        )
    with pytest.raises(ValueError, match="attempt_id"):
        library.record_attempt("unknown", success=True, duration_ms=1, attempt_id="")
    library.close()
