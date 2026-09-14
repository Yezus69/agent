import json
from types import SimpleNamespace

import numpy as np

from couch.configs import load
from couch.memory.ledger import Ledger
from couch.memory.replay import TABLES, Table
from couch.memory.schemas import SchemaTable


def test_schema_outcomes_recompute_delayed_credit_and_corrections(tmp_path):
    schemas = SchemaTable(load("sm64")["schemas"])
    sid = schemas.assign(np.eye(1, 256, dtype=np.float32)[0], "enter a doorway", 0, 2)
    attempts = np.zeros(5, np.dtype(TABLES["attempts"]))
    attempts["schema_id"] = sid
    attempts["t_start"] = [100, 300, 600, 700, 9000]
    attempts["t_end"] = [200, 500, -1, 800, 9100]
    attempts["outcome"] = [0, 1, -1, 2, 0]
    attempts["schema_id"][3] = 999
    assert schemas.observe(attempts, [], 10, 500)
    row = schemas.row(sid)
    assert (row["attempts"], row["successes"], row["mean_duration"], row["mean_r_root"]) == (2, 1, 15, 0)
    assert not schemas.observe(attempts, [501], 10, 500)
    assert schemas.observe(attempts, [99, 150, 400, 3200, 3501], 10, 3501)
    assert schemas.row(sid)["mean_r_root"] == 2.5
    assert not schemas.observe(attempts, [99, 150, 400, 3200, 3501], 10, 3501)
    attempts["outcome"][0], attempts["t_end"][0] = 2, 180
    assert schemas.observe(attempts, [99, 150, 400, 3200, 3501], 10, 3501)
    assert schemas.row(sid)["successes"] == 0
    assert schemas.row(sid)["mean_duration"] == 14
    assert schemas.row(sid)["mean_r_root"] == 2
    schemas.save(tmp_path / "schemas")
    (tmp_path / "schemas.json").write_text(json.dumps(dict(text={}, args={})))
    restored = SchemaTable(load("sm64")["schemas"]).load(tmp_path / "schemas")
    assert restored.row(sid) == schemas.row(sid)


def test_narrative_events_are_idempotent_and_survive_ledger_reload(tmp_path):
    table = Table.open(tmp_path, "ledger", "w")
    ledger = Ledger(table, 10)
    topomap = SimpleNamespace(next_id=3, names={}, flags=np.zeros(3, np.uint8))
    narrative = dict(
        places=[dict(node=1, name="lobby"), dict(node=7, name="unknown")],
        hazards=[dict(node=2, text="water"), dict(node=None, text="avoid falling")],
    )
    ledger.narrative(100, narrative, topomap)
    ledger.narrative(101, narrative, topomap)
    assert len(ledger.rows) == 3 and topomap.names == {1: "lobby"}
    assert topomap.flags.tolist() == [0, 0, 4]
    reloaded = Ledger(table, 10)
    reloaded.sync()
    reloaded.narrative(102, narrative, topomap)
    assert len(reloaded.rows) == 3
    narrative["places"][0]["name"] = "hall"
    reloaded.narrative(103, narrative, topomap)
    assert [event["text"] for event in reloaded.events("place_name")] == ["lobby", "hall"]
    assert reloaded.rows[-1]["t"] == 103 and topomap.names == {1: "hall"}
    assert not reloaded.events("completion") and not reloaded.events("root_event")
