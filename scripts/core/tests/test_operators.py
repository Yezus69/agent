"""Golden tests — operators.py outcome modes + miner + elicited ingest.

Run: .venv/Scripts/python.exe scripts/core/tests/test_operators.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from buckets import Atom  # noqa: E402
from operators import (  # noqa: E402
    BaseRateTest, DeltaObservation, ExecutionTrace, Hypothesis,
    ModeObservation, Operator, OperatorValidationError, OutcomeMode,
    Precondition, effect_sig, ingest_elicited_operator, mine_operators,
)
from registries import (  # noqa: E402
    EntityClassEntry, EntityRegistry, PredicateEntry, PredicateRegistry,
    RegistryViolationError,
)

ELIC = {"source": "elicitation", "session_id": "s-001",
        "template_hash": "th-abc123", "frame_refs": ["b1/t000100.jpg"]}
LAGS = {"e3v3": 5, "eyepred": 3}
LEGAL = {"star_count", "p0001", "p0002"}
STAR_SIG = effect_sig({"field": "star_count", "delta": 1})
P1_SIG = effect_sig({"field": "p0001", "value": True})


def _delta(field="star_count", pre=0, post=1, event=150,
           tiers=("VERIFIED", "VERIFIED"), inst="e3v3"):
    return DeltaObservation(field=field, pre_value=pre, post_value=post,
                            pre_tier=tiers[0], post_tier=tiers[1],
                            event_tick=event, instrument=inst)


def _trace(ref, outcome="success", code=None, censor=None, deltas=(),
           started=100, ended=200, leaf=True, ctx="ctx.a", **kw):
    return ExecutionTrace(
        execution_ref=ref, option_id="poke", option_version="1.0",
        context_class=ctx, is_leaf=leaf, ring="claim",
        started_tick=started, ended_tick=ended, outcome=outcome,
        code=code, censor_reason=censor, deltas=list(deltas), **kw)


def _mode(mode_id="success|x", effects=(), q=(1.0, 2.0, 3.0)):
    return OutcomeMode(mode_id=mode_id, joint_effects=list(effects),
                       duration_q=list(q) if q else None)


def _operator(**kw):
    args = dict(operator_id="poke.1.0.ctx.a.-", option_id="poke",
                option_version="1.0", context_class="ctx.a",
                outcome_modes=[_mode()], mode_counts=[3],
                evidence_grades=["mined"],
                provenance={"source": "miner"})
    args.update(kw)
    return Operator(**args)


def test_schema_validation() -> None:
    e1 = {"field": "p0001", "value": True}
    e2 = {"field": "star_count", "delta": 1}
    for bad in (
        dict(effects=[e1, {"field": "p0001", "delta": 1}]),  # dup field
        dict(effects=[{"field": "x", "delta": 1, "value": 2}]),
        dict(effects=[{"field": "x"}]),
        dict(effects=sorted([e1, e2],
                            key=effect_sig)[::-1]),   # not canonical order
        dict(q=(3.0, 2.0, 1.0)),
        dict(q=(1.0, 2.0)),
    ):
        try:
            _mode(**bad)
            raise AssertionError(f"accepted bad mode {bad}")
        except OperatorValidationError:
            pass
    for bad in (
        dict(mode_counts=[1, 2]),                     # misaligned
        dict(evidence_grades=["mined", "mined"]),
        dict(outcome_modes=[_mode(), _mode()]),       # dup mode ids
        dict(evidence_grades=["vibes"]),
        dict(mode_counts=[-1]),
        dict(mode_counts=[True]),
        dict(lift_level="galaxy"),
        dict(provenance={}),
        dict(operator_id="bad id"),
        dict(preconditions=[{"atom": {}, "grade": "elicited"}]),
    ):
        try:
            _operator(**bad)
            raise AssertionError(f"accepted bad operator {bad}")
        except OperatorValidationError:
            pass
    for bad in (
        dict(mode_id="m1", partial=True),             # two kinds
        dict(),                                       # zero kinds
        dict(mode_id="m1", ring="ring3"),
    ):
        try:
            ModeObservation(execution_ref="x", operator_id="op.1",
                            ring=bad.pop("ring", "claim"), **bad)
            raise AssertionError(f"accepted bad observation {bad}")
        except OperatorValidationError:
            pass
    for bad in (
        dict(referent={}),
        dict(referent={"entity": "c0001", "node": "n1"}),
        dict(referent={"galaxy": "far"}),
        dict(prior_confidence=1.5),
        dict(lifecycle="brewing"),
        dict(persistence="ETERNAL"),
        dict(evidence_grade="anecdotal"),
        dict(action=""),
    ):
        args = dict(hyp_id="h0001", referent={"entity": "c0001"},
                    action="press", expected_observable="door opens",
                    where_to_look="ahead", prior_confidence=0.4)
        args.update(bad)
        try:
            Hypothesis(**args)
            raise AssertionError(f"accepted bad hypothesis {bad}")
        except OperatorValidationError:
            pass


def test_roundtrips() -> None:
    op = _operator(
        target_class="c0001", lift_level="class+context",
        outcome_modes=[_mode(effects=sorted(
            [{"field": "p0001", "value": True},
             {"field": "star_count", "delta": 1}], key=effect_sig))],
        preconditions=[Precondition(
            atom=Atom(name="p0001", comparator="is_true"),
            grade="elicited")])
    op2 = Operator.from_row(json.loads(json.dumps(op.to_row())))
    assert op2 == op and isinstance(op2.preconditions[0].atom, Atom)
    for ob in (
        ModeObservation(execution_ref="e1", operator_id="op.1",
                        ring="claim", mode_id="success|x",
                        context={"place": "n00007"}),
        ModeObservation(execution_ref="e2", operator_id="op.1",
                        ring="practice", partial=True),
        ModeObservation(execution_ref="e3", operator_id="op.1",
                        ring="claim", censor_reason="boot_end"),
    ):
        assert ModeObservation.from_row(
            json.loads(json.dumps(ob.to_row()))) == ob
    h = Hypothesis(hyp_id="h0001", referent={"node": "n00012"},
                   action="ground_pound", expected_observable="hud delta",
                   where_to_look="below", prior_confidence=0.3,
                   lifecycle="testable",
                   linked_experiments=["exp-001"])
    assert Hypothesis.from_row(json.loads(json.dumps(h.to_row()))) == h
    # elicited-mode rows drop the None duration_q and restore it
    m = OutcomeMode(mode_id="success|", joint_effects=[], duration_q=None)
    assert OutcomeMode.from_row(json.loads(json.dumps(m.to_row()))) == m


def test_attribution_contract() -> None:
    traces = [
        _trace("e1", deltas=[_delta(event=150)]),
        _trace("e2", deltas=[_delta(event=205)]),      # ended+lag: in
        _trace("e3", deltas=[_delta(event=206)]),      # past lag: OUT
        _trace("e4", deltas=[_delta(
            event=150, tiers=("VERIFIED", "HYPOTHESIS"))]),   # partial
        _trace("e5", outcome="censored", censor="boot_end"),
        _trace("e6", leaf=False, deltas=[_delta(event=150)]),  # skipped
    ]
    ops, obs, report = mine_operators(
        traces, LAGS, {("ctx.a", STAR_SIG): 0.0},
        BaseRateTest(min_ratio=2.0, min_count=2), LEGAL, n_min=2)
    assert report["n_nonleaf_skipped"] == 1
    assert report["n_censored"] == 1 and report["n_partial"] == 1
    assert report["n_assigned"] == 3                   # e1 e2 e3
    assert len(ops) == 1
    op = ops[0]
    by_id = dict(zip((m.mode_id for m in op.outcome_modes),
                     op.mode_counts))
    star_mode = f"success|{STAR_SIG}"
    assert by_id == {star_mode: 2, "success|": 1}      # e3: out-of-window
    assert op.provenance["planner_eligible_modes"] == [star_mode]
    assert op.evidence_grades == ["mined", "mined"]
    assert op.lift_level == "option" and op.target_class is None
    m = {m.mode_id: m for m in op.outcome_modes}[star_mode]
    assert m.joint_effects == [{"field": "star_count", "delta": 1}]
    assert m.duration_q == [100.0, 100.0, 100.0]
    kinds = {(o.execution_ref, o.mode_id, o.partial, o.censor_reason)
             for o in obs}
    assert ("e4", None, True, None) in kinds
    assert ("e5", None, False, "boot_end") in kinds
    assert not any(o.execution_ref == "e6" for o in obs)   # never mined
    # contract-1 configuration errors are loud
    for bad in ([_delta(inst="ghost")],
                [_delta(field="unregistered_thing")]):
        try:
            mine_operators([_trace("e9", deltas=bad)], LAGS, {},
                           BaseRateTest(min_ratio=2.0, min_count=2),
                           LEGAL, n_min=2)
            raise AssertionError(f"accepted {bad}")
        except OperatorValidationError:
            pass


def test_base_rate_pruning_and_mode_identity() -> None:
    p1 = _delta(field="p0001", pre=False, post=True, event=150,
                inst="eyepred")
    traces = [
        _trace("e1", deltas=[p1, _delta(event=150)]),
        _trace("e2", deltas=[p1, _delta(event=150)]),
        _trace("e3", deltas=[p1]),
        _trace("e4", outcome="fail", code="timeout_far", deltas=[p1]),
        _trace("e5", outcome="fail", code="timeout_far",
               deltas=[p1, _delta(field="p0002", pre=False, post=True,
                                  event=150, inst="eyepred")]),
    ]
    base = {("ctx.a", P1_SIG): 0.0,
            ("ctx.a", STAR_SIG): 0.006}    # star: 2/500=.004 < 2x arm
    ops, obs, report = mine_operators(
        traces, LAGS, base, BaseRateTest(min_ratio=2.0, min_count=2),
        LEGAL, n_min=2)
    op = ops[0]
    by_id = dict(zip((m.mode_id for m in op.outcome_modes),
                     op.mode_counts))
    # star pruned (below-min-ratio), p0002 pruned (no arm) -> identity
    # is (code, {p0001}) only; executions REASSIGNED under the pruned set
    assert by_id == {f"success|{P1_SIG}": 3,
                     f"timeout_far|{P1_SIG}": 2}
    assert sorted(report["pruned_sigs"]) == sorted(
        [STAR_SIG, effect_sig({"field": "p0002", "value": True})])
    results = {t["sig"]: t["reason"]
               for t in op.provenance["base_rate_tests"]}
    assert results[P1_SIG] == "ok"
    assert results[STAR_SIG] == "below-min-ratio"
    assert results[effect_sig({"field": "p0002", "value": True})] == \
        "no-base-rate-arm"
    assert set(op.provenance["planner_eligible_modes"]) == set(by_id)
    # grouping by target_class mints separate lifted operators
    t7 = _trace("e7", deltas=[p1], target_class="c0001")
    ops2, _, _ = mine_operators(
        [traces[0], t7], LAGS, base,
        BaseRateTest(min_ratio=2.0, min_count=1), LEGAL, n_min=1)
    assert {(o.target_class, o.lift_level) for o in ops2} == {
        (None, "option"), ("c0001", "class+context")}


def test_elicited_ingestion() -> None:
    preg = PredicateRegistry()
    preg.register(PredicateEntry(
        predicate_id="p0001", name="door open", arg_signature=[],
        scope="BOOT", provenance=dict(ELIC)))
    preg.register(PredicateEntry(
        predicate_id="p0002", name="door passable", arg_signature=[],
        scope="BOOT", provenance=dict(ELIC)))
    ereg = EntityRegistry()
    ereg.register_class(EntityClassEntry(
        class_id="c0001", provenance=dict(ELIC),
        elicited_aliases=[{"name": "tall stone structure",
                           "source": "s-001", "status": "accepted"}]))
    op = ingest_elicited_operator(
        preg, ereg, option_id="doorpush", option_version="1.0",
        context_class="ctx.a",
        proposed_modes=[{"code": "success",
                         "effects": [("door passable", ("value", True)),
                                     ("star_count", 1)]}],
        prior_confidence=0.6,
        preconditions=[("door open", "is_true", [], None)],
        provenance=dict(ELIC),
        target_class_name="tall stone structure",
        extra_fields={"star_count"})
    assert op.target_class == "c0001"
    assert op.preconditions[0].atom.name == "p0001"
    assert op.preconditions[0].grade == "elicited"
    fields = {e["field"] for m in op.outcome_modes
              for e in m.joint_effects}
    assert fields == {"p0002", "star_count"}
    assert op.mode_counts == [0]                   # D11: no fake counts
    assert op.evidence_grades == ["elicited"]
    assert op.outcome_modes[0].duration_q is None  # unmeasured, honest
    assert op.provenance["prior_confidence"] == 0.6
    assert Operator.from_row(json.loads(json.dumps(op.to_row()))) == op
    # unregistered strings are schema violations, end to end
    for bad in (
        dict(target_class_name="small moving creature"),
        dict(preconditions=[("gate ajar", "is_true", [], None)]),
        dict(proposed_modes=[{"code": "success",
                              "effects": [("warp field", 1)]}]),
    ):
        args = dict(option_id="doorpush", option_version="1.0",
                    context_class="ctx.a",
                    proposed_modes=[{"code": "success", "effects": []}],
                    prior_confidence=0.5, preconditions=[],
                    provenance=dict(ELIC), extra_fields={"star_count"})
        args.update(bad)
        try:
            ingest_elicited_operator(preg, ereg, **args)
            raise AssertionError(f"accepted {bad}")
        except RegistryViolationError:
            pass
    # elicited operators REQUIRE an elicitation chain (I-F)
    try:
        ingest_elicited_operator(
            preg, ereg, option_id="doorpush", option_version="1.0",
            context_class="ctx.a", proposed_modes=[], prior_confidence=.5,
            preconditions=[], provenance={"source": "builder",
                                          "waiver_ref": "w1"})
        raise AssertionError("accepted builder-sourced elicited operator")
    except OperatorValidationError:
        pass


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok {name}")
    print("all operators tests pass")
