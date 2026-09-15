from types import SimpleNamespace

import numpy as np
import pytest

from couch.memory.replay import TABLES
from couch.runtime.actor import SOURCE
from couch.tests.test_pending_macro import feed, ingestion
from couch.tests.test_sync_lag import setup


def prepared(tmp_path, monkeypatch, path):
    actor, _ = setup(tmp_path, monkeypatch)
    ingestion(actor)
    actor.pending_macro = None
    g = actor.manager.active
    g.stale, g.source, g.t_start, g.row = True, SOURCE.index("teacher"), 5, 0
    g.age_ticks = 27
    actor.manager.reset_t = 0
    rows = np.zeros(1, TABLES["attempts"])
    rows["instance"], rows["stale"], rows["t_start"], rows["ttl_s"] = 1, 1, 5, 60
    actor.manager.table = SimpleNamespace(rows=rows)
    feed(actor, path, issued=10)
    record = actor.rd["macros" if path == "raw" else "contracts"].tab.rows
    record["sent_frame_t"] = 6
    if path == "keep":
        record["tag_instance"] = 1
    return actor, record


@pytest.mark.parametrize("path", ["raw", "keep"])
def test_fresh_same_goal_command_reauthorizes_without_new_attempt_or_lifetime(tmp_path, monkeypatch, path):
    actor, _ = prepared(tmp_path, monkeypatch, path)
    goal, table = actor.manager.active, actor.manager.table.rows
    before = (goal.instance_id, goal.t_start, goal.age_ticks, goal.ttl_s)
    actor.ingest(10, -1)
    assert actor.manager.active is goal and not goal.stale and table["stale"].tolist() == [0]
    assert (goal.instance_id, goal.t_start, goal.age_ticks, goal.ttl_s) == before
    assert table["t_start"].tolist() == [5] and table["ttl_s"].tolist() == [60]
    assert len(actor.macro) == 2 and actor.pending_macro is None


@pytest.mark.parametrize("path", ["raw", "keep"])
@pytest.mark.parametrize(
    "fault",
    [
        "old_frame",
        "reset",
        "wrong_instance",
        "future_frame",
        "future_reply",
        "expiry",
        "ttl",
        "forced",
        "verification",
        "self_source",
    ],
)
def test_unbound_or_blocked_command_cannot_reauthorize(tmp_path, monkeypatch, path, fault):
    actor, record = prepared(tmp_path, monkeypatch, path)
    if fault == "old_frame":
        record["sent_frame_t"] = 4
    elif fault == "reset":
        actor.manager.reset_t = 7
    elif fault == "wrong_instance":
        record["instance" if path == "raw" else "tag_instance"] = 2
    elif fault == "future_frame":
        record["sent_frame_t"] = 11
    elif fault == "future_reply":
        record["t" if path == "raw" else "issued_t"] = 20
    elif fault == "ttl":
        actor.manager.active.age_ticks = actor.manager.active.ttl_s * actor.hz
    elif fault == "forced":
        actor.forced = True
    elif fault == "verification":
        actor.verifier.waiting = lambda _: True
    elif fault == "self_source":
        actor.manager.active.source = SOURCE.index("self")
    actor.ingest(60 if fault == "expiry" else 10, -1)
    assert actor.manager.active.stale and actor.manager.table.rows["stale"].tolist() == [1]
    assert actor.pending_macro is None and len(actor.macro) == 0


def test_reauthorization_waits_for_policy_boundary_before_changing_stale(tmp_path, monkeypatch):
    actor, _ = prepared(tmp_path, monkeypatch, "raw")
    actor.policy_trial_until = 20
    actor.ingest(10, -1)
    assert actor.manager.active.stale and actor.pending_macro is not None
    assert not actor.policy_trial(20, actor.manager.active)
    actor.ingest(30, -1)
    assert not actor.manager.active.stale and len(actor.macro) == 2
