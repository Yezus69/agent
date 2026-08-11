"""Golden tests — planner.py v0 search + scenario-sampled scoring.

Synthetic operator fixtures only (§6.7: golden-tested, no emulator).

Run: .venv/Scripts/python.exe scripts/core/tests/test_planner.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from buckets import Atom, Predicate  # noqa: E402
from chains import Chain  # noqa: E402
from operators import (  # noqa: E402
    Operator, OutcomeMode, Precondition,
)
from planner import PlannerConfig, PlannerError, plan  # noqa: E402

GOAL = Predicate(atoms=[Atom(name="p0003", comparator="is_true")])
K = ("p0003", ())


def _op(operator_id, effects_by_mode, counts, grades, precond=(),
        prior=None, option_id=None):
    modes = []
    for i, effects in enumerate(effects_by_mode):
        effects = sorted(effects, key=lambda e: e["field"])
        modes.append(OutcomeMode(
            mode_id=f"m{i}|" + "&".join(e["field"] for e in effects),
            joint_effects=effects, duration_q=[50.0, 100.0, 150.0]))
    prov = {"source": "test"}
    if prior is not None:
        prov["prior_confidence"] = prior
    return Operator(
        operator_id=operator_id, option_id=option_id or operator_id,
        option_version="1.0", context_class="ctx.a",
        outcome_modes=modes, mode_counts=counts,
        evidence_grades=grades,
        preconditions=[Precondition(
            atom=Atom(name=n, comparator="is_true"), grade="learned")
            for n in precond],
        provenance=prov)


def _cfg(**kw):
    args = dict(n_scenarios=8, lambda_dispersion=0.0, max_depth=4,
                n_min=3, seed=7, default_stage_budget=500,
                grade_discounts={"mined": 1.0, "elicited": 0.5,
                                 "confirmed-direct": 1.0,
                                 "confirmed-contrastive": 1.0})
    args.update(kw)
    return PlannerConfig(**args)


# open(p0001) then push(p0001 -> p0003): the two-step compose
OPEN = _op("open1", [[{"field": "p0001", "value": True}],
                     []],
           counts=[8, 2], grades=["mined", "mined"])
PUSH = _op("push1", [[{"field": "p0003", "value": True}]],
           counts=[6], grades=["mined"], precond=("p0001",))


def test_composes_two_step_chain() -> None:
    res = plan([OPEN, PUSH], GOAL, "LIVE", "objective-0001",
               verified_fields={("p0001", ()): False}, belief_fields={},
               cfg=_cfg(), chain_id="plan0001",
               chain_budget_ticks=10000)
    assert res is not None
    c = res.chain
    assert isinstance(c, Chain) and c.provenance == "composed"
    assert [s.option_hint for s in c.stages] == ["open1", "push1"]
    # EV = P(open success mode) * P(push mode) = 0.8 * 1.0
    assert abs(res.mean_ev - 0.8) < 1e-9
    assert res.dispersion < 1e-12 and abs(res.score - 0.8) < 1e-9
    assert res.experiment_fields == []
    assert res.launch_verified == [str(("p0001", ()))]
    # stage goals: TASK dialect, planner_composed, OFFLINE mid-chain,
    # caller's terminal class on the last stage
    assert [s.goal.terminal_class for s in c.stages] == ["OFFLINE",
                                                         "LIVE"]
    assert all(s.goal.source == "planner_composed" for s in c.stages)
    assert c.stages[0].goal.condition.atoms[0].name == "p0001"
    # stage budget from duration_q p75; preconditions carried
    assert c.stages[0].budget_ticks == 150
    assert c.stages[1].precondition.atoms[0].name == "p0001"
    # the chain row is wire-clean
    assert Chain.from_row(json.loads(json.dumps(c.to_row()))) == c
    # no plan when the goal is unreachable at depth
    assert plan([OPEN], GOAL, "LIVE", "objective-0001",
                {("p0001", ()): False}, {}, _cfg(), "plan0002",
                1000) is None


def test_evidence_rules() -> None:
    # ineligible mined mode (count < n_min) is unusable
    weak = _op("weak1", [[{"field": "p0003", "value": True}]],
               counts=[2], grades=["mined"])
    assert plan([weak], GOAL, "LIVE", "obj", {}, {}, _cfg(),
                "plan0003", 1000) is None
    # diagnosed-r3 modes are fenced out entirely (I-R)
    r3 = _op("rthree", [[{"field": "p0003", "value": True}]],
             counts=[50], grades=["diagnosed-r3"])
    assert plan([r3], GOAL, "LIVE", "obj", {}, {}, _cfg(),
                "plan0004", 1000) is None
    # r3 counts do not dilute sibling probabilities (fence on the
    # denominator too)
    mixed = _op("mixed1", [[{"field": "p0003", "value": True}],
                           [{"field": "p0004", "value": True}]],
                counts=[6, 94], grades=["mined", "diagnosed-r3"])
    res = plan([mixed], GOAL, "LIVE", "obj", {}, {}, _cfg(),
               "plan0005", 1000)
    assert res is not None and abs(res.mean_ev - 1.0) < 1e-9
    # elicited: usable only via prior_confidence, discounted
    eli = _op("elic1", [[{"field": "p0003", "value": True}]],
              counts=[0], grades=["elicited"], prior=0.6)
    res2 = plan([eli], GOAL, "LIVE", "obj", {}, {}, _cfg(),
                "plan0006", 1000)
    assert res2 is not None
    assert abs(res2.mean_ev - 0.3) < 1e-9      # 0.6 * discount 0.5
    # elicited WITHOUT prior_confidence is unusable
    eli2 = _op("elic2", [[{"field": "p0003", "value": True}]],
               counts=[0], grades=["elicited"])
    assert plan([eli2], GOAL, "LIVE", "obj", {}, {}, _cfg(),
                "plan0007", 1000) is None
    # missing discount for an encountered grade fails loudly
    try:
        plan([OPEN, PUSH], GOAL, "LIVE", "obj", {}, {},
             _cfg(grade_discounts={"elicited": 0.5}), "plan0008", 1000)
        raise AssertionError("accepted missing grade discount")
    except PlannerError:
        pass


def test_scenario_sampling_and_dispersion() -> None:
    # belief: p0001 already-true in 40% of scenarios; a plan through
    # PUSH alone fails when p0001 is false -> EVs vary by scenario
    belief_40 = {("p0001", ()): [(True, 0.4), (False, 0.6)]}
    res = plan([PUSH], GOAL, "LIVE", "obj",
               verified_fields={}, belief_fields=belief_40,
               cfg=_cfg(n_scenarios=50, seed=11), chain_id="plan0009",
               chain_budget_ticks=1000)
    assert res is not None
    evs = set(res.per_scenario_ev)
    assert evs == {0.0, 1.0}                   # scenario-dependent
    assert 0.0 < res.mean_ev < 1.0
    assert res.dispersion > 0.0
    assert res.score == res.mean_ev            # lambda 0
    # lambda penalizes dispersion: same plan, lower score
    res2 = plan([PUSH], GOAL, "LIVE", "obj", {}, belief_40,
                _cfg(n_scenarios=50, seed=11, lambda_dispersion=1.0),
                "plan0010", 1000)
    assert res2.score < res2.mean_ev
    # determinism: same seed -> identical result
    res3 = plan([PUSH], GOAL, "LIVE", "obj", {}, belief_40,
                _cfg(n_scenarios=50, seed=11), "plan0009", 1000)
    assert res3.per_scenario_ev == res.per_scenario_ev
    # UNKNOWN precondition field -> runs as experiment, recorded (§7)
    res4 = plan([PUSH], GOAL, "LIVE", "obj", {}, {},
                _cfg(), "plan0011", 1000)
    assert res4 is not None
    assert res4.experiment_fields == ["p0001"]
    # lambda flips the ranking: [PUSH] alone rides the 90%-likely
    # p0001 belief (high mean, high dispersion); OPEN->PUSH is the
    # certain two-step plan (mean 0.8, dispersion 0)
    belief_90 = {("p0001", ()): [(True, 0.9), (False, 0.1)]}
    greedy = plan([OPEN, PUSH], GOAL, "LIVE", "obj", {}, belief_90,
                  _cfg(n_scenarios=60, seed=3), "plan0012", 1000)
    cautious = plan([OPEN, PUSH], GOAL, "LIVE", "obj", {}, belief_90,
                    _cfg(n_scenarios=60, seed=3,
                         lambda_dispersion=2.0), "plan0013", 1000)
    assert [s.option_hint for s in greedy.chain.stages] == ["push1"]
    assert [s.option_hint for s in cautious.chain.stages] == \
        ["open1", "push1"]


def test_config_validation() -> None:
    for bad in (dict(n_scenarios=0), dict(max_depth=0), dict(n_min=0),
                dict(lambda_dispersion=-0.1),
                dict(default_stage_budget=0),
                dict(grade_discounts={"mined": 1.5})):
        try:
            _cfg(**bad)
            raise AssertionError(f"accepted bad config {bad}")
        except PlannerError:
            pass
    try:
        plan([OPEN], Predicate(), "LIVE", "obj", {}, {}, _cfg(),
             "plan0014", 1000)
        raise AssertionError("accepted empty goal condition")
    except PlannerError:
        pass


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok {name}")
    print("all planner tests pass")
