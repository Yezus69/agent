"""Golden tests — taskstate.py belief fields, wrappers, buckets seam.

Run: .venv/Scripts/python.exe scripts/core/tests/test_taskstate.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from buckets import (  # noqa: E402
    FALSE, TRUE, UNKNOWN, Atom, Predicate, evaluate_predicate, field_key,
)
from taskstate import (  # noqa: E402
    SCREENS, BeliefField, EvidenceRegistry, EvidenceSource, Field,
    SaveLineage, TaskState, TaskStateValidationError, TierPolicy,
)

POLICY = TierPolicy(tau=0.85, margin=0.5, h_stale=0.5)


def _2state_source(**kw):
    """Gated instrument: strongly separable 2-state confusion table."""

    args = dict(source_id="inst1", kind="instrument", scope_tags=["door"],
                obs_domain=["hit", "miss"],
                table={"A": {"hit": 9, "miss": 1},
                       "B": {"hit": 1, "miss": 9}},
                pseudo_count=1.0, gated=True)
    args.update(kw)
    return EvidenceSource(**args)


def test_validation_rejections() -> None:
    for bad in (
        dict(tau=0.0, margin=0.1, h_stale=0.5),
        dict(tau=1.5, margin=0.1, h_stale=0.5),
        dict(tau=0.9, margin=-0.1, h_stale=0.5),
        dict(tau=0.9, margin=0.1, h_stale=-1.0),
    ):
        try:
            TierPolicy(**bad)
            raise AssertionError(f"accepted {bad}")
        except TaskStateValidationError:
            pass
    for bad in (
        dict(support=[], probs=[], scope="BOOT"),
        dict(support=["A", "A"], probs=[0.5, 0.5], scope="BOOT"),
        dict(support=["A", "B"], probs=[0.5], scope="BOOT"),
        dict(support=["A", "B"], probs=[0.7, 0.7], scope="BOOT"),
        dict(support=["A", "B"], probs=[-0.1, 1.1], scope="BOOT"),
        dict(support=["A", "B"], probs=[0.5, 0.5], scope="GLOBAL"),
        dict(support=[["x"]], probs=[1.0], scope="BOOT"),
    ):
        try:
            BeliefField(**bad)
            raise AssertionError(f"accepted {bad}")
        except TaskStateValidationError:
            pass
    for bad in (
        dict(value=1, scope="BOOT", tier="GOLD", provenance="e3",
             confidence=0.9, updated_tick=1),
        dict(value=1, scope="NOPE", tier="VERIFIED", provenance="e3",
             confidence=0.9, updated_tick=1),
        dict(value=1, scope="BOOT", tier="VERIFIED", provenance="e3",
             confidence=1.5, updated_tick=1),
        dict(value=[1], scope="BOOT", tier="VERIFIED", provenance="e3",
             confidence=0.9, updated_tick=1),
    ):
        try:
            Field(**bad)
            raise AssertionError(f"accepted {bad}")
        except TaskStateValidationError:
            pass
    # source validation: vlm never gated; gated needs table+pc
    for bad in (
        dict(source_id="v", kind="vlm", scope_tags=["x"], gated=True,
             obs_domain=["h"], table={"A": {"h": 1}}, pseudo_count=1.0),
        dict(source_id="i", kind="instrument", scope_tags=["x"],
             gated=True),
        dict(source_id="i", kind="instrument", scope_tags=["x"],
             gated=True, obs_domain=["h"], table={"A": {"h": 1}},
             pseudo_count=0.0),
        dict(source_id="i", kind="instrument", scope_tags=["x"],
             gated=True, obs_domain=["h"], table={"A": {"zz": 1}},
             pseudo_count=1.0),
        dict(source_id="i", kind="bad_kind", scope_tags=["x"]),
    ):
        try:
            EvidenceSource(**bad)
            raise AssertionError(f"accepted {bad}")
        except TaskStateValidationError:
            pass


def test_bayes_observe_golden() -> None:
    bf = BeliefField.uniform(["A", "B"], "BOOT")
    src = _2state_source()
    # L(hit|A) = (9+1)/(10+2) = 10/12; L(hit|B) = (1+1)/(10+2) = 2/12
    # uniform prior -> posterior A = (10/12)/(10/12 + 2/12) = 5/6
    bf.observe(src, "hit", "door", tick=100)
    assert abs(bf.probs[0] - 5.0 / 6.0) < 1e-12, bf.probs
    assert bf.provenance == "inst1" and bf.updated_tick == 100
    # pseudo-counts: a zero-count cell stays finite — one detection
    # from a one-sided table never snaps the belief to certainty
    bf2 = BeliefField.uniform(["A", "B"], "BOOT")
    src2 = _2state_source(table={"A": {"hit": 999}, "B": {"miss": 999}})
    bf2.observe(src2, "hit", "door", tick=1)
    assert bf2.probs[0] < 1.0 and bf2.probs[1] > 0.0
    # scope law: an observation outside the measured scope class raises
    try:
        bf.observe(src, "hit", "painting", tick=101)
        raise AssertionError("accepted out-of-scope observation")
    except TaskStateValidationError:
        pass
    # vlm sources cannot Bayes-update; ungated sources cannot either
    for src_bad in (
        EvidenceSource(source_id="v", kind="vlm", scope_tags=["door"]),
        EvidenceSource(source_id="u", kind="instrument",
                       scope_tags=["door"]),
    ):
        try:
            bf.observe(src_bad, "hit", "door", tick=102)
            raise AssertionError(f"accepted {src_bad.source_id}")
        except TaskStateValidationError:
            pass


def test_echo_golden() -> None:
    bf = BeliefField.uniform([1, 2, 3], "COURSE_VISIT")
    # r=0.8, k=3: L = (0.1, 0.8, 0.1) on uniform -> posterior equals L
    bf.echo(claimed=2, rate=0.8, tick=7, source_id="menu_policy_v4")
    assert abs(bf.probs[1] - 0.8) < 1e-12 and abs(bf.probs[0] - 0.1) < 1e-12
    assert bf.provenance == "menu_policy_v4"
    # §4.2(ii): VERIFIED only when the IMPLIED POSTERIOR clears tau —
    # one echo at 0.8 < tau=0.85 is not enough (and H=.639 > h_stale=.5
    # under this policy, so the sub-VERIFIED tier reads STALE here)
    assert bf.tier(POLICY) == "STALE"
    # ...a second consistent echo is: 0.64/(0.64+0.02) ~ .9697
    bf.echo(claimed=2, rate=0.8, tick=8)
    assert bf.p_max() > 0.85 and bf.tier(POLICY) == "VERIFIED"
    for bad_rate in (0.0, 1.0, -0.2):
        try:
            bf.echo(claimed=2, rate=bad_rate, tick=9)
            raise AssertionError(f"accepted rate {bad_rate}")
        except TaskStateValidationError:
            pass


def test_inject_hypothesis_flag() -> None:
    bf = BeliefField.uniform(["A", "B"], "BOOT")
    bf.inject("A", weight=0.95, source_id="vlm_read_1", tick=5)
    # confident mass, but VLM-injected: tier capped below VERIFIED (D5)
    assert bf.p_max() > 0.9
    assert bf.measured_since_injection is False
    assert bf.tier(POLICY) == "HYPOTHESIS"
    # one gated measured observation washes the flag; thresholds decide
    bf.observe(_2state_source(), "hit", "door", tick=6)
    assert bf.measured_since_injection is True
    assert bf.tier(POLICY) == "VERIFIED"


def test_diffusion_golden() -> None:
    # BOOT_LOCAL: relaxes toward the empirical base-rate prior (never
    # uniform), entropy rises past h_stale -> STALE
    bf = BeliefField(support=["A", "B"], probs=[0.99, 0.01], scope="BOOT")
    bf.diffuse(dt=1000, rate=0.01, stale_prior={"A": 0.3, "B": 0.7})
    assert abs(bf.probs[0] - 0.3) < 1e-4 and abs(bf.probs[1] - 0.7) < 1e-4
    assert bf.tier(POLICY) == "STALE"
    # absorbing support holds its mass EXACTLY (IRREVERSIBLE/consumed)
    bf2 = BeliefField(support=["normal", "consumed"], probs=[0.2, 0.8],
                      scope="SAVE_FILE")
    bf2.diffuse(dt=1000, rate=0.01, stale_prior={"normal": 1.0},
                absorbing={"consumed"})
    assert bf2.probs[1] == 0.8
    assert abs(sum(bf2.probs) - 1.0) < 1e-9
    # dt=0 is a no-op
    bf3 = BeliefField(support=["A", "B"], probs=[0.9, 0.1], scope="BOOT")
    bf3.diffuse(dt=0, rate=0.5, stale_prior={"A": 0.5, "B": 0.5})
    assert bf3.probs == [0.9, 0.1]
    try:
        bf3.diffuse(dt=1, rate=0.5, stale_prior={"A": 1.0},
                    absorbing={"A"})     # no prior mass on free support
        raise AssertionError("accepted empty free prior")
    except TaskStateValidationError:
        pass


def test_tier_precedence() -> None:
    # confident + measured -> VERIFIED
    bf = BeliefField(support=["A", "B"], probs=[0.95, 0.05], scope="BOOT")
    assert bf.tier(POLICY) == "VERIFIED"
    # margin gate: tau met but margin not -> not VERIFIED
    p3 = TierPolicy(tau=0.5, margin=0.6, h_stale=10.0)
    bf2 = BeliefField(support=["A", "B"], probs=[0.55, 0.45], scope="BOOT")
    assert bf2.tier(p3) == "HYPOTHESIS"
    # high entropy -> STALE; low entropy + low confidence -> HYPOTHESIS
    bf3 = BeliefField(support=["A", "B"], probs=[0.5, 0.5], scope="BOOT")
    assert bf3.tier(POLICY) == "STALE"       # H = ln 2 ~ .693 > .5
    # argmax tie-break is deterministic: lowest support index
    assert bf3.argmax() == "A"


def test_taskstate_bridge_to_buckets() -> None:
    ts = TaskState.blank_boot("boot-001")
    reg = EvidenceRegistry()
    table = {s: {"hit": 1, "miss": 99} for s in SCREENS}
    table["WORLD"] = {"hit": 99, "miss": 1}
    reg.register("screen", EvidenceSource(
        source_id="screen_cls", kind="instrument", scope_tags=["frame"],
        obs_domain=["hit", "miss"], table=table, pseudo_count=1.0,
        gated=True))
    pred = Predicate(atoms=[
        Atom(name="screen", comparator="==", literal="WORLD")])
    # blank boot: uniform screen -> not VERIFIED -> UNKNOWN downstream
    assert evaluate_predicate(pred, ts.as_fieldviews(POLICY)) == UNKNOWN
    ts.observe("screen", reg, "screen_cls", "hit", "frame", tick=10)
    ts.observe("screen", reg, "screen_cls", "hit", "frame", tick=11)
    fields = ts.as_fieldviews(POLICY)
    assert fields[field_key("screen")].tier == "VERIFIED"
    assert evaluate_predicate(pred, fields) == TRUE
    # counters cross the same seam
    ts.set_counter("star_count", 0, tier="VERIFIED", provenance="e3v3",
                   confidence=0.99, tick=12)
    f2 = ts.as_fieldviews(POLICY)
    assert evaluate_predicate(Predicate(atoms=[
        Atom(name="star_count", comparator=">=", literal=1)]), f2) == FALSE
    assert evaluate_predicate(Predicate(atoms=[
        Atom(name="star_count", comparator="==", literal=0)]), f2) == TRUE
    # a VLM injection on screen drops it back out of VERIFIED
    ts.beliefs["screen"].inject("WORLD", weight=0.5,
                                source_id="vlm_read", tick=13)
    assert evaluate_predicate(pred, ts.as_fieldviews(POLICY)) == UNKNOWN
    # unregistered source / absent field raise
    try:
        ts.observe("screen", reg, "nope", "hit", "frame", tick=14)
        raise AssertionError("accepted unregistered source")
    except TaskStateValidationError:
        pass
    try:
        ts.observe("course", reg, "screen_cls", "hit", "frame", tick=15)
        raise AssertionError("accepted absent field")
    except TaskStateValidationError:
        pass


def test_blank_boot_inherits_nothing() -> None:
    ts = TaskState.blank_boot("boot-002")
    assert set(ts.beliefs) == {"screen"}
    assert ts.counters == {} and ts.save_slot is None
    assert ts.save_lineage.origin == "blank"
    assert ts.save_lineage.custody[0]["event"] == "blank_boot"
    # star_count unknown until an instrument writes it
    assert evaluate_predicate(Predicate(atoms=[
        Atom(name="star_count", comparator=">=", literal=1)]),
        ts.as_fieldviews(POLICY)) == UNKNOWN


def test_none_argmax_not_exported() -> None:
    ts = TaskState.blank_boot("boot-003")
    bf = ts.ensure_belief("course", [None, 1, 2], "BOOT")
    bf.probs = [0.9, 0.05, 0.05]            # verified-not-in-course
    # D4 ruling: no null literal in the grammar -> field not exported
    assert bf.read(POLICY) is None
    assert field_key("course") not in ts.as_fieldviews(POLICY)


def test_roundtrip() -> None:
    ts = TaskState.blank_boot("boot-004")
    ts.ensure_belief("act", [1, 2, 3], "COURSE_VISIT")
    ts.beliefs["act"].echo(claimed=2, rate=0.9, tick=20,
                           source_id="menu_policy_v4")
    ts.set_counter("star_count", 3, tier="VERIFIED", provenance="e3v3",
                   confidence=0.99, tick=21)
    ts.save_slot = 1
    ts.save_lineage.append("boot-004", 22, "file_select")
    row = json.loads(json.dumps(ts.to_row(POLICY)))
    ts2 = TaskState.from_row(row)
    assert ts2 == ts
    # derived value/confidence/tier present on the wire, ignored on read
    assert row["beliefs"]["act"]["value"] == 2
    assert row["beliefs"]["act"]["tier"] in ("VERIFIED", "HYPOTHESIS",
                                             "STALE")
    bf = BeliefField(support=["A", None], probs=[0.4, 0.6], scope="BOOT",
                     provenance="x", updated_tick=5,
                     measured_since_injection=False)
    assert BeliefField.from_row(json.loads(json.dumps(bf.to_row()))) == bf
    for bad in (
        dict(lineage_id="l1", origin="stolen"),
        dict(lineage_id="l1", origin="blank", custody=[{"boot_id": "b"}]),
    ):
        try:
            SaveLineage(**bad)
            raise AssertionError(f"accepted {bad}")
        except TaskStateValidationError:
            pass
    for bad_ts in (
        dict(boot_id="b", beliefs={"stars": BeliefField.uniform(
            ["A"], "BOOT")}),
        dict(boot_id="b", counters={"score": Field(
            value=1, scope="BOOT", tier="VERIFIED", provenance="x",
            confidence=1.0, updated_tick=0)}),
    ):
        try:
            TaskState(**bad_ts)
            raise AssertionError(f"accepted {bad_ts}")
        except TaskStateValidationError:
            pass


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok {name}")
    print("all taskstate tests pass")
