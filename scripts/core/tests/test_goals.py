"""Golden tests — goals.py schemas + I7 conversion validation.

Run: .venv/Scripts/python.exe scripts/core/tests/test_goals.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from buckets import Atom, Predicate  # noqa: E402
from goals import (  # noqa: E402
    Event, Goal, GoalOutcome, GoalValidationError, MapDelta,
    migrate_v1_row, validate_goal,
)

RUNS_C1 = Path(__file__).resolve().parents[3] / "runs" / "phase1" / "c1"


class StubAtlas:
    def __init__(self, nodes, components, sig_hit=None):
        self.nodes = nodes
        self.components = components
        self.sig_hit = sig_hit

    def has_node(self, node_id):
        return node_id in self.nodes

    def connected(self, a, b):
        return any(a in c and b in c for c in self.components)

    def nearest_by_sig(self, sig):
        return self.sig_hit


def test_roundtrip() -> None:
    g = Goal(goal_id="b1-0-100-0", kind="NODE", mode="GOTO",
             node_id="n00003", deadline_ticks=120.0,
             source="scheduler_trial", boot_id="b1", slot=0,
             issued_tick=100, input_node_id="n00007", trial_id="t01")
    g2 = Goal.from_row(g.to_row())
    assert g2 == g
    o = GoalOutcome(goal_id=g.goal_id, outcome="reached",
                    realized_ticks=88.0, end_tick=188)
    assert GoalOutcome.from_row(o.to_row()) == o
    e = Event(tick=42, type="TRANSITION", payload={"gap": 0.7},
              boot_id="b1", slot=3)
    assert Event.from_row(e.to_row()) == e
    d = MapDelta(batch=2, merges=[["n00001", "n00009"]])
    assert d.to_row()["merges"] == [["n00001", "n00009"]]


def test_schema_rejections() -> None:
    for bad in (
        dict(goal_id="x", kind="NODE", mode="GOTO"),           # no node_id
        dict(goal_id="x", kind="REGION", mode="GOTO"),         # no box/sig
        dict(goal_id="x", kind="NODE", mode="GOTO", node_id="n",
             verb="GRAB"),                                     # verb sans INTERACT
        dict(goal_id="x", kind="BAD", mode="GOTO", node_id="n"),
        dict(goal_id="x", kind="NODE", mode="GOTO", node_id="n",
             source="hand_written_route"),                     # I13-adjacent
    ):
        try:
            Goal(**bad)
        except GoalValidationError:
            continue
        raise AssertionError(f"accepted bad goal {bad}")
    try:
        GoalOutcome(goal_id="x", outcome="won", realized_ticks=1,
                    end_tick=1)
        raise AssertionError("accepted bad outcome")
    except GoalValidationError:
        pass


def test_node_validation() -> None:
    atlas = StubAtlas({"a", "b", "c"}, [{"a", "b"}, {"c"}])
    ok = Goal(goal_id="1", kind="NODE", mode="GOTO", node_id="b")
    assert validate_goal(ok, atlas, agent_node="a") is ok
    for node, err in (("zz", "unknown"), ("c", "connected")):
        g = Goal(goal_id="1", kind="NODE", mode="GOTO", node_id=node)
        try:
            validate_goal(g, atlas, agent_node="a")
            raise AssertionError(f"accepted {node}")
        except GoalValidationError as e:
            assert err in str(e)


def test_region_conversion_i7() -> None:
    sig = [0.1] * 384
    atlas = StubAtlas({"a", "b"}, [{"a", "b"}], sig_hit=("b", 0.99))
    region = Goal(goal_id="1", kind="REGION", mode="GOTO",
                  box=[0.1, 0.1, 0.4, 0.4], patch_sig=sig)
    # confident + small d-hat => CONVERTED to the NODE goal (I7)
    got = validate_goal(region, atlas, agent_node="a",
                        dhat=lambda s, g: (12.0, 0.2),
                        node_sig=lambda n: sig)
    assert got.kind == "NODE" and got.node_id == "b"
    # uncertain d-hat => stays REGION (beyond-map presumption)
    got = validate_goal(region, atlas, agent_node="a",
                        dhat=lambda s, g: (12.0, 2.0),
                        node_sig=lambda n: sig)
    assert got.kind == "REGION"
    # weak embedding match => stays REGION
    atlas.sig_hit = ("b", 0.80)
    got = validate_goal(region, atlas, agent_node="a",
                        dhat=lambda s, g: (5.0, 0.1),
                        node_sig=lambda n: sig)
    assert got.kind == "REGION"


def _task_condition() -> Predicate:
    return Predicate(atoms=[
        Atom(name="star_count", comparator=">=", literal=1)])


def test_task_dialect() -> None:
    g = Goal(goal_id="t1", kind="TASK", mode="EXPLORE",
             terminal_class="LIVE", condition=_task_condition(),
             source="scheduler_trial", boot_id="b9", slot=2,
             issued_tick=50)
    assert g.schema_version == 2
    # lossless through real jsonl encoding (nested Predicate row)
    g2 = Goal.from_row(json.loads(json.dumps(g.to_row())))
    assert g2 == g and isinstance(g2.condition, Predicate)
    assert validate_goal(g, atlas=None, agent_node=None) is g  # passthrough
    for bad in (
        dict(goal_id="t", kind="TASK", mode="EXPLORE",
             terminal_class="LIVE"),                    # no condition
        dict(goal_id="t", kind="TASK", mode="EXPLORE",
             terminal_class="LIVE", condition=Predicate()),  # empty conj
        dict(goal_id="t", kind="TASK", mode="EXPLORE",
             terminal_class="RING2", condition=_task_condition()),
        dict(goal_id="t", kind="TASK", mode="EXPLORE",
             condition=_task_condition()),              # no terminal_class
        dict(goal_id="t", kind="TASK", mode="EXPLORE",
             terminal_class="LIVE",
             condition={"atoms": []}),                  # dict, not Predicate
        dict(goal_id="t", kind="TASK", mode="EXPLORE",
             terminal_class="LIVE", condition=_task_condition(),
             node_id="n00003"),                         # TASK carries no node
        dict(goal_id="t", kind="NODE", mode="GOTO", node_id="n",
             terminal_class="LIVE"),                    # TASK-only field
        dict(goal_id="t", kind="NODE", mode="GOTO", node_id="n",
             condition=_task_condition()),              # TASK-only field
    ):
        try:
            Goal(**bad)
        except GoalValidationError:
            continue
        raise AssertionError(f"accepted bad TASK-dialect goal {bad}")


# real v1 rows, verbatim from runs/phase1/c1/goals-b*.jsonl (2026-08-07
# campaign; extra harness keys type/from_node are part of the fixture)
V1_ISSUE = json.loads(
    '{"goal_id": "b02-s1-t611-1", "kind": "NODE", "mode": "GOTO",'
    ' "node_id": "n00003", "verb": "NONE",'
    ' "deadline_ticks": 673.7322387695312, "source": "route_next_hop",'
    ' "boot_id": "p1b02s1g0", "slot": 1, "issued_tick": 611,'
    ' "policy": "pilot", "schema_version": 1, "type": "issue",'
    ' "from_node": "n00009"}')
V1_ISSUE_SCRAMBLED = json.loads(
    '{"goal_id": "b05-s6-t619-3", "kind": "NODE", "mode": "GOTO",'
    ' "node_id": "n00028", "verb": "NONE",'
    ' "deadline_ticks": 192.20106506347656, "source": "scheduler_trial",'
    ' "boot_id": "p1b05s6g0", "slot": 6, "issued_tick": 619,'
    ' "input_node_id": "n00046", "trial_id": "p05-0001-scrambled",'
    ' "policy": "pilot", "schema_version": 1, "type": "issue",'
    ' "from_node": "n00009"}')
V1_OUTCOME = json.loads(
    '{"type": "outcome", "goal_id": "b02-s5-t755-8",'
    ' "outcome": "superseded", "realized_ticks": 10.0, "end_tick": 765,'
    ' "reached_input": false, "schema_version": 1}')


def test_v1_migration() -> None:
    g = Goal.from_row(V1_ISSUE)
    assert g.schema_version == 2 and g.kind == "NODE"
    assert g.node_id == "n00003" and g.goal_id == "b02-s1-t611-1"
    assert g.deadline_ticks == 673.7322387695312
    assert g.terminal_class is None and g.condition is None
    g2 = Goal.from_row(V1_ISSUE_SCRAMBLED)
    assert g2.input_node_id == "n00046" and g2.trial_id.endswith("scrambled")
    o = GoalOutcome.from_row(V1_OUTCOME)     # schema unchanged, as stored
    assert o.outcome == "superseded" and o.schema_version == 1
    # migrate_v1_row: pure (source row untouched), idempotent on v2 rows
    assert V1_ISSUE["schema_version"] == 1
    row2 = migrate_v1_row(V1_ISSUE)
    assert row2["schema_version"] == 2 and V1_ISSUE["schema_version"] == 1
    assert migrate_v1_row(row2) == row2
    # a v1 row claiming TASK is corrupt, not migratable
    try:
        migrate_v1_row({"kind": "TASK", "schema_version": 1})
        raise AssertionError("migrated a v1 TASK row")
    except GoalValidationError:
        pass


def test_v1_corpus_sweep() -> None:
    """Every REAL v1 row on disk must load through v2 (skips cleanly on
    a fresh clone — the embedded fixtures above always run)."""

    files = sorted(RUNS_C1.glob("goals-b*.jsonl")) if RUNS_C1.exists() \
        else []
    if not files:
        print("  (corpus sweep skipped: no local runs/phase1/c1 rows)")
        return
    n_goal = n_out = 0
    for path in files:
        with open(path, encoding="ascii") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("type") == "outcome":
                    GoalOutcome.from_row(row)
                    n_out += 1
                else:
                    g = Goal.from_row(row)
                    assert g.schema_version == 2
                    assert g.kind in ("NODE", "REGION")
                    n_goal += 1
    assert n_goal > 0 and n_out > 0
    print(f"  (corpus sweep: {n_goal} goal + {n_out} outcome v1 rows "
          "migrated clean)")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok {name}")
    print("all goals tests pass")
