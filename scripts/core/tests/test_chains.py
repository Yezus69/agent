"""Golden tests — chains.py: schemas, compile rule, executor replay.

The replay fixture mirrors the PROVEN Phase-2 entry chain (immutable
record docs/phase2-report-2026-08-08.md) structurally: menu escape ->
referent-servo approach -> terminal commit, with death re-entry to the
approach stage — expressed in generic ids only (I-F: agent-side tests
carry no game names).

Run: .venv/Scripts/python.exe scripts/core/tests/test_chains.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from buckets import Atom, FieldView, Predicate, field_key  # noqa: E402
from chains import (  # noqa: E402
    Chain, ChainExecutor, ChainValidationError, Stage, compile_chain,
)
from goals import Goal  # noqa: E402
from registries import EntityClassEntry, EntityRegistry  # noqa: E402

ELIC = {"source": "elicitation", "session_id": "s-001",
        "template_hash": "th-abc123", "frame_refs": ["b1/t000100.jpg"]}
V, H = "VERIFIED", "HYPOTHESIS"


def _fields(screen=("WORLD", V), entered=None):
    out = {field_key("screen"): FieldView(value=screen[0],
                                          tier=screen[1])}
    if entered is not None:
        out[field_key("p0001")] = FieldView(value=entered[0],
                                            tier=entered[1])
    return out


def _registry(linked=True):
    reg = EntityRegistry()
    reg.register_class(EntityClassEntry(
        class_id="c0001", provenance=dict(ELIC),
        elicited_aliases=[{"name": "tall stone structure",
                           "source": "s-001", "status": "accepted"}],
        perception_link={"detector_class": "det-cls-0"} if linked
        else None))
    return reg


def _stages():
    return [
        Stage(goal=Goal(goal_id="g-menu", kind="TASK", mode="EXPLORE",
                        terminal_class="LIVE",
                        condition=Predicate(atoms=[Atom(
                            name="screen", comparator="==",
                            literal="WORLD")]),
                        source="route_next_hop"),
              budget_ticks=900, max_retries=1, option_hint="menu_escape"),
        Stage(goal=Goal(goal_id="g-approach", kind="NODE", mode="GOTO",
                        node_id="n00030", source="route_next_hop"),
              budget_ticks=6000, max_retries=2,
              precondition=Predicate(atoms=[Atom(
                  name="screen", comparator="==", literal="WORLD")]),
              option_hint="servo_approach",
              bind={"referent_class": "c0001"}),
        Stage(goal=Goal(goal_id="g-commit", kind="TASK", mode="EXPLORE",
                        terminal_class="LIVE",
                        condition=Predicate(atoms=[Atom(
                            name="p0001", comparator="is_true")]),
                        source="route_next_hop"),
              budget_ticks=2000, max_retries=1,
              option_hint="doorpush_commit"),
    ]


def _chain():
    result = compile_chain(
        "entrychain-p2", "objective-0001", _stages(), 20000,
        _registry())
    assert result["gaps"] == [] and result["chain"] is not None
    return result["chain"]


def test_schema_validation() -> None:
    goal = Goal(goal_id="g", kind="NODE", mode="GOTO", node_id="n1")
    for bad in (
        dict(goal="not-a-goal", budget_ticks=10, max_retries=0),
        dict(goal=goal, budget_ticks=0, max_retries=0),
        dict(goal=goal, budget_ticks=10, max_retries=-1),
        dict(goal=goal, budget_ticks=10, max_retries=0,
             precondition={"atoms": []}),
    ):
        try:
            Stage(**bad)
            raise AssertionError(f"accepted bad stage {bad}")
        except ChainValidationError:
            pass
    ok = _chain()
    for bad in (
        dict(chain_id="bad id"), dict(objective_ref=""),
        dict(chain_budget_ticks=0), dict(stages=[]),
        dict(provenance="dreamed"), dict(on_death=3),
    ):
        args = dict(chain_id="c1", objective_ref="obj",
                    chain_budget_ticks=100, stages=ok.stages,
                    provenance="compiled")
        args.update(bad)
        try:
            Chain(**args)
            raise AssertionError(f"accepted bad chain {bad}")
        except ChainValidationError:
            pass
    # THE §7 LAW: a GOTO stage without a visible-referent bind can
    # never exist, even hand-built
    try:
        Chain(chain_id="c1", objective_ref="obj",
              chain_budget_ticks=100, provenance="compiled",
              stages=[Stage(goal=goal, budget_ticks=10, max_retries=0)])
        raise AssertionError("accepted a raw NODE pursuit")
    except ChainValidationError:
        pass


def test_roundtrip() -> None:
    c = _chain()
    c2 = Chain.from_row(json.loads(json.dumps(c.to_row())))
    assert c2 == c
    assert isinstance(c2.stages[1].precondition, Predicate)
    assert c2.stages[1].bind["perception_link"] == {
        "detector_class": "det-cls-0"}


def test_compile_rule_named_class_gaps() -> None:
    # unlinked referent class -> gap; reject policy -> no chain
    res = compile_chain("entrychain-p2", "objective-0001", _stages(),
                        20000, _registry(linked=False))
    assert res["chain"] is None and len(res["gaps"]) == 1
    gap = res["gaps"][0]
    assert gap["gap_id"] == "gap.entrychain-p2.s1"
    assert gap["stage_index"] == 1
    assert gap["wanted_class"] == "c0001"
    assert "unregistered-or-unlinked" in gap["reason"]
    # no referent named at all -> gap with its own reason
    stages = _stages()
    stages[1].bind = None
    res2 = compile_chain("entrychain-p2", "objective-0001", stages,
                         20000, _registry())
    assert res2["chain"] is None
    assert res2["gaps"][0]["reason"] == "no referent named"
    # explore policy: gapped stage downgrades, chain still compiles,
    # gap STILL recorded (selection-provenance trigger, §13.9c)
    res3 = compile_chain("entrychain-p2", "objective-0001", _stages(),
                         20000, _registry(linked=False),
                         gap_policy="explore")
    assert res3["chain"] is not None and len(res3["gaps"]) == 1
    s = res3["chain"].stages[1]
    assert s.goal.mode == "EXPLORE" and s.bind is None
    assert s.option_hint is None


def test_executor_happy_path_replay() -> None:
    """The Phase-2 entry chain, replayed event-by-event offline."""

    ex = ChainExecutor(_chain())
    fields = _fields(screen=("TITLE", V))
    d = ex.start(fields)                        # menu stage first
    assert d.stage_index == 0 and d.option_hint == "menu_escape"
    assert not d.as_experiment
    fields = _fields(screen=("WORLD", V))
    d = ex.report("success", 700, fields)       # in world -> approach
    assert d.stage_index == 1 and d.option_hint == "servo_approach"
    d = ex.report("fail", 3000, fields)         # lost referent: retry
    assert d.stage_index == 1 and ex.retries_used[1] == 1
    d = ex.report("success", 2500, fields)      # at the door -> commit
    assert d.stage_index == 2 and d.option_hint == "doorpush_commit"
    assert ex.report("success", 900,
                     _fields(entered=(True, V))) is None
    assert ex.status == "SUCCEEDED" and ex.ticks_used == 7100


def test_executor_death_reentry() -> None:
    # death during commit; menu termination still holds (screen WORLD
    # VERIFIED) -> re-enter at the APPROACH stage (§7 default rule)
    ex = ChainExecutor(_chain())
    ex.start(_fields(screen=("TITLE", V)))
    fields = _fields(screen=("WORLD", V))
    ex.report("success", 700, fields)
    ex.report("success", 2500, fields)
    d = ex.on_death(400, fields)
    assert d.stage_index == 1
    # death with screen belief no longer VERIFIED-WORLD -> stage-0
    # termination UNKNOWN -> counts as NOT holding -> re-enter menu
    ex2 = ChainExecutor(_chain())
    ex2.start(_fields(screen=("TITLE", V)))
    ex2.report("success", 700, _fields(screen=("WORLD", V)))
    d2 = ex2.on_death(300, _fields(screen=("WORLD", H)))
    assert d2.stage_index == 0
    # named on_death overrides the dynamic rule
    named = Chain.from_row(_chain().to_row())
    named = Chain(chain_id=named.chain_id,
                  objective_ref=named.objective_ref,
                  chain_budget_ticks=named.chain_budget_ticks,
                  stages=named.stages, provenance=named.provenance,
                  on_death=0)
    ex3 = ChainExecutor(named)
    ex3.start(_fields(screen=("TITLE", V)))
    ex3.report("success", 700, _fields(screen=("WORLD", V)))
    assert ex3.on_death(100,
                        _fields(screen=("WORLD", V))).stage_index == 0


def test_executor_failure_modes() -> None:
    # retries exhausted
    ex = ChainExecutor(_chain())
    ex.start(_fields(screen=("TITLE", V)))
    fields = _fields(screen=("WORLD", V))
    ex.report("success", 700, fields)
    for _ in range(2):
        assert ex.report("fail", 1000, fields) is not None
    assert ex.report("fail", 1000, fields) is None
    assert ex.status == "FAILED"
    assert ex.failure_reason == "stage-retries-exhausted"
    assert ex.failed_stage == 1
    # VERIFIED-false precondition blocks (§7)
    ex2 = ChainExecutor(_chain())
    ex2.start(_fields(screen=("TITLE", V)))
    assert ex2.report("success", 700,
                      _fields(screen=("TITLE", V))) is None
    assert ex2.status == "FAILED"
    assert ex2.failure_reason == "precondition-blocked"
    # UNKNOWN precondition runs AS EXPERIMENT (§7 advisory)
    ex3 = ChainExecutor(_chain())
    ex3.start(_fields(screen=("TITLE", V)))
    d = ex3.report("success", 700, _fields(screen=("WORLD", H)))
    assert d.stage_index == 1 and d.as_experiment
    # chain budget exhausts on entry attempt, not mid-report
    ex4 = ChainExecutor(_chain())
    ex4.start(_fields(screen=("TITLE", V)))
    fields = _fields(screen=("WORLD", V))
    assert ex4.report("fail", 20001, fields) is None
    assert ex4.status == "FAILED"
    assert ex4.failure_reason == "budget-exhausted"
    # abort records harness-level censoring (supersession §6.7)
    ex5 = ChainExecutor(_chain())
    ex5.start(_fields(screen=("TITLE", V)))
    ex5.abort("superseded")
    assert ex5.status == "ABORTED" and ex5.failure_reason == \
        "superseded"
    try:
        ex5.report("success", 1, _fields())
        raise AssertionError("reported into an aborted chain")
    except ChainValidationError:
        pass


def test_executor_advances_on_fields() -> None:
    """S18 golden (audit r1 finding 2): the EXECUTOR evaluates the
    TASK terminal itself over a produced fieldview and advances —
    the wrong neighbour is the S18-r1 shape where a bespoke replay
    helper evaluated Stage.termination_holds OUTSIDE the executor
    and report() merely trusted the caller. UNKNOWN never
    advances; a FALSE field never advances; non-TASK stages are
    untouched."""
    world = Predicate(atoms=[Atom(name="screen", comparator="==",
                                  literal="WORLD")])
    stages = [
        Stage(goal=Goal(goal_id="g.a.0", kind="TASK",
                        mode="EXPLORE", terminal_class="LIVE",
                        condition=world, source="route_next_hop"),
              budget_ticks=10, max_retries=0),
        Stage(goal=Goal(goal_id="g.a.1", kind="NODE",
                        mode="EXPLORE", node_id="n1",
                        source="route_next_hop"),
              budget_ticks=10, max_retries=0),
    ]
    chain = Chain(chain_id="advfix", objective_ref="d0",
                  chain_budget_ticks=100, stages=stages,
                  provenance="compiled")
    ex = ChainExecutor(chain)
    ex.start({})
    # empty fieldview: UNKNOWN — no advance, state untouched
    adv, d = ex.advance_on_fields({})
    assert adv is False and d is None and ex.stage_index == 0
    # VERIFIED wrong value: FALSE — no advance
    wrong = {field_key("screen"): FieldView(value="TITLE",
                                            tier="VERIFIED")}
    adv, d = ex.advance_on_fields(wrong)
    assert adv is False and ex.stage_index == 0
    # VERIFIED satisfying value: the EXECUTOR advances itself
    good = {field_key("screen"): FieldView(value="WORLD",
                                           tier="VERIFIED")}
    adv, d = ex.advance_on_fields(good)
    assert adv is True and d is not None and ex.stage_index == 1
    # non-TASK stage: never advanced by fields
    adv, d = ex.advance_on_fields(good)
    assert adv is False and ex.stage_index == 1


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok {name}")
    print("all chains tests pass")
