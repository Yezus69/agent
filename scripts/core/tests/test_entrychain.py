"""Golden tests — entrychain.py: option wrap, registry mint, the first
compiled Chain, and ChainDriver replay parity.

The replay fixtures script the MEASURED Phase-2 boot event sequences
(menu escape at the deterministic in-world tick, pursuit-cycle fails,
near-field commit, entry; death / world-loss / censoring branches) and
assert the executor path, the durable ledger rows, and the returned
modes — the offline half of the M2 bar (the live half is the smoke).
Generic ids only (I-F).

Run: .venv/Scripts/python.exe scripts/core/tests/test_entrychain.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from buckets import parse_bucket_key  # noqa: E402
from entrychain import (  # noqa: E402
    APPROACH_RETRIES, COMMIT_TICKS, ENTITY_CLASS, ChainDriver,
    ChainDriverError, build_options, build_registries,
    compile_entry_chain, detector_link, mint_into,
)
from registries import EntityRegistry, PredicateRegistry  # noqa: E402

DECISION = {"decision_id": "d000000000ab", "pick_node": "n00030",
            "servo_class": 0}


def _regs():
    ent, pred = EntityRegistry(), PredicateRegistry()
    mint_into(ent, pred)
    return ent, pred


def _chain(budget=9000):
    ent, pred = _regs()
    return compile_entry_chain("t0", DECISION, budget, ent, pred)


def _driver(chain=None, menu_budget=900):
    opt_rows, chain_rows = [], []
    d = ChainDriver(chain or _chain(), build_options(9000), "b0001", 0,
                    menu_budget, append_option_row=opt_rows.append,
                    append_chain_row=chain_rows.append)
    return d, opt_rows, chain_rows


def test_options_catalog() -> None:
    opts = build_options(9000)
    assert set(opts) == {"menuescape", "servoapproach", "terminalcommit"}
    assert opts["terminalcommit"].timeout_ticks == COMMIT_TICKS == 120
    codes = {fc.code for fc in opts["servoapproach"].failure_taxonomy}
    assert codes == {"no-referent", "referent-timeout", "referent-lost",
                     "death", "world-lost"}
    for o in opts.values():                    # lossless wire round-trip
        assert type(o).from_row(o.to_row()) == o


def test_registry_mint_and_compile() -> None:
    with tempfile.TemporaryDirectory() as td:
        ent, pred = build_registries(td)
        try:
            assert ent.entry(ENTITY_CLASS).perception_link == {
                "detector_class": detector_link(0)}
            for pid in ("commit-ready", "interior-entered"):
                assert pred.resolve(pid) == pid
        finally:
            ent.close()
            pred.close()
        # idempotent: reopening replays the journal, mints nothing new
        ent2, pred2 = build_registries(td)
        try:
            assert ent2.entry(ENTITY_CLASS).perception_link == {
                "detector_class": detector_link(0)}
        finally:
            ent2.close()
            pred2.close()
    chain = _chain()
    assert chain.chain_id == "entrychain.t0"
    assert chain.provenance == "compiled" and chain.on_death == 1
    assert [s.option_hint for s in chain.stages] == [
        "menuescape", "servoapproach", "terminalcommit"]
    assert chain.stages[1].bind["referent_class"] == ENTITY_CLASS
    assert chain.stages[1].bind["perception_link"] == {
        "detector_class": detector_link(0)}
    assert chain.stages[1].max_retries == APPROACH_RETRIES
    assert chain.stages[2].budget_ticks == COMMIT_TICKS
    # an UNLINKED registry can never compile (named class gap, §7)
    bare = EntityRegistry()
    _, pred_only = _regs()
    try:
        compile_entry_chain("t1", DECISION, 9000, bare, pred_only)
        raise AssertionError("compiled through a named class gap")
    except Exception:
        pass
    # a decision on an unwired class is refused (perception-link law)
    ent3, pred3 = _regs()
    try:
        compile_entry_chain("t2", dict(DECISION, servo_class=1), 9000,
                            ent3, pred3)
        raise AssertionError("bound a decision to the wrong channel")
    except ChainDriverError:
        pass


def test_driver_happy_path_replay() -> None:
    """A Phase-2 entry boot, event by event: menu -> cycle fail ->
    commit -> failed commit -> re-approach -> commit -> ENTRY."""

    d, opt_rows, chain_rows = _driver()
    assert d.begin(0) == ("MENU", 900)
    d.stage0_success(612)               # the measured in-world tick
    assert d.stage == 1
    assert d.cycle_fail(1200, "no-referent", 120) == ("WANDER", 120)
    assert d.commit_ready(2500) == ("DOORPUSH", COMMIT_TICKS)
    assert d.commit_fail(2620) == ("WANDER", 30)    # re-approach
    assert d.n_execs == 2               # commit max_retries 0: relaunch
    assert d.commit_ready(4000) == ("DOORPUSH", COMMIT_TICKS)
    d.entered(4080)
    assert d.ex.status == "SUCCEEDED" and d.stage is None
    d.close(9000, "boot-end")           # idempotent after success
    got = [(r["option_id"], r["outcome"], r.get("code"),
            r["started_tick"], r["ended_tick"]) for r in opt_rows]
    assert got == [
        ("menuescape", "success", None, 0, 612),
        ("servoapproach", "fail", "no-referent", 612, 1200),
        ("servoapproach", "success", None, 1200, 2500),
        ("terminalcommit", "fail", "no-entry", 2500, 2620),
        ("servoapproach", "success", None, 2620, 4000),
        ("terminalcommit", "success", None, 4000, 4080),
    ]
    for r in opt_rows:                  # keys parse and agree (D9b)
        p = parse_bucket_key(r["bucket_key"])
        assert p["option_id"] == r["option_id"]
        assert p["screen"] == r["context"]["screen"]
        assert r["pre_gate"] is True and r["ring"] == "claim"
    assert opt_rows[0]["context"]["screen"] == "TITLE"
    assert opt_rows[1]["context"]["screen"] == "WORLD"
    assert [(c["exec_index"], c["status"], c["failed_stage"])
            for c in chain_rows] == [(1, "FAILED", 2),
                                     (2, "SUCCEEDED", None)]
    # §7 advisory honesty: stage-1 entries ran as_experiment (the
    # screen precondition is UNKNOWN until M3 gates an instrument)
    assert ["enter", 1, True] in chain_rows[0]["history"]
    assert d.boot_fields() == {
        "chain_id": "entrychain.t0", "n_chain_execs": 2,
        "chain_status": "SUCCEEDED", "n_option_rows": 6}


def test_driver_entry_during_approach_subsumes_commit() -> None:
    d, opt_rows, chain_rows = _driver()
    d.begin(0)
    d.stage0_success(612)
    d.entered(1900)                     # door opened by servo A-press
    assert d.ex.status == "SUCCEEDED"
    assert [r["option_id"] for r in opt_rows] == [
        "menuescape", "servoapproach"]  # no commit row: 0-tick stage
    assert chain_rows[-1]["status"] == "SUCCEEDED"


def test_driver_death_and_world_loss() -> None:
    d, opt_rows, chain_rows = _driver()
    d.begin(0)
    d.stage0_success(612)
    assert d.death(1000) == ("WANDER", 150)     # named on_death = 1
    assert d.stage == 1
    assert opt_rows[-1]["code"] == "death"
    assert d.death(1300) == ("WANDER", 150)     # moat re-approach cycle
    assert d.commit_ready(2600) == ("DOORPUSH", COMMIT_TICKS)
    assert d.death(2650) == ("WANDER", 150)     # death mid-commit
    assert d.stage == 1                          # -> re-approach
    # game-over: the guard fires mid-approach -> abort + menu relaunch
    assert d.world_lost(5700) == ("MENU", 900)
    assert d.stage == 0 and d.n_execs == 2
    assert chain_rows[-1]["status"] == "ABORTED"
    assert chain_rows[-1]["failure_reason"] == "world-lost"
    assert opt_rows[-1]["code"] == "world-lost"
    assert d._exec["hint"] == "menuescape"   # recovery exec is open
    d.stage0_success(7200)              # recovery re-entered the world
    assert d.stage == 1
    d.entered(8500)
    assert d.ex.status == "SUCCEEDED"
    # stage-0 deaths are not chain events (Phase-2 parity)
    d2, _, _ = _driver()
    d2.begin(0)
    assert d2.death(100) is None


def test_driver_retries_exhaust_and_relaunch() -> None:
    d, opt_rows, chain_rows = _driver()
    d.begin(0)
    d.stage0_success(612)
    t = 700
    for _ in range(APPROACH_RETRIES + 1):       # exhaust stage 1
        assert d.cycle_fail(t, "referent-timeout", 30) == ("WANDER", 30)
        t += 100
    assert d.n_execs == 2               # FAILED -> fresh execution
    assert chain_rows[0]["status"] == "FAILED"
    assert chain_rows[0]["failure_reason"] == "stage-retries-exhausted"
    assert chain_rows[0]["failed_stage"] == 1
    assert d.stage == 1                 # cycles continue seamlessly


def test_driver_censoring_and_drill() -> None:
    # boot budget censors the open execution (§3: boot ended first)
    d, opt_rows, chain_rows = _driver()
    d.begin(0)
    d.stage0_success(612)
    d.close(1500, "boot-end")
    assert opt_rows[-1]["outcome"] == "censored"
    assert opt_rows[-1]["censor_reason"] == "boot-end"
    assert chain_rows[-1]["status"] == "ABORTED"
    d.close(1500, "boot-end")           # idempotent
    assert len(chain_rows) == 1
    # s2-drill AWAY pauses the chain; resume is a fresh execution
    d2, opt2, chain2 = _driver()
    d2.begin(0)
    d2.stage0_success(612)
    d2.drill_pause(900, "drill-away")
    assert d2.paused and opt2[-1]["censor_reason"] == "drill-away"
    d2.relaunch(1200, in_world=True)
    assert d2.stage == 1 and not d2.paused
    d2.entered(2000)
    assert d2.ex.status == "SUCCEEDED"
    # events outside any execution raise or no-op, never fabricate
    d3, _, _ = _driver()
    d3.begin(0)
    try:
        d3.commit_ready(100)
        raise AssertionError("commit_ready outside approach accepted")
    except ChainDriverError:
        pass
    assert d3.cycle_fail(100, "no-referent", 120) is None
    assert d3.commit_fail(100) is None


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok {name}")
    print("all entrychain tests pass")
