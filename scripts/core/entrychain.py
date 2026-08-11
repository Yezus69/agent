"""CONTRACT — entrychain.py: the Phase-2 entry chain as the FIRST
compiled Chain, the proven behaviors wrapped as Options, and the
ChainDriver adapter the live harness drives (spec §18.2 "attempt2.py
refactored into the Chain executor", §18.3 "existing behaviors wrap as
Options without internal rewrites; the castle chain compiles as the
first (fixture) Chain"; build step 2a, milestone M2).

Inputs:  an admitted chain-pick decision row (pick_node, servo_class,
         decision_id — I8: only admitted picks reach this module),
         Entity/Predicate registries (journal-backed in production,
         in-memory in tests), and per-boot event calls from the
         harness at its measured transition points.
Outputs: the option catalog (build_options), idempotent registry mint
         (mint_into / build_registries), compile_entry_chain() -> a
         validated 3-stage Chain (menu escape -> referent-servo
         approach -> terminal commit, mirroring the 1g golden
         fixture), and ChainDriver — the stage-grain adapter that owns
         executor lifecycle, OptionExecution rows, and chain-execution
         rows, writing both through injected DURABLE append callables.
Invariants touched:
  I10 — no torch, no emulator, no file I/O of its own (journal
        appends are injected callables; §18.1 fail-loudly propagates).
  I-F — generic ids only: entity class c0000, predicates commit-ready
        / interior-entered, option ids menuescape / servoapproach /
        terminalcommit. Registry mints carry builder-waiver provenance
        (the detector channel + entry instrument predate elicitation;
        waiver recorded in the phase-3 ledger, D14).
  I-T — no belief field is faked: executor calls evaluate over an
        EMPTY fieldview snapshot until M3 gates instruments, so every
        precondition is UNKNOWN and every stage-1 entry is honestly
        tagged as_experiment (§7 advisory semantics, recorded in
        chain-execution history).
BEHAVIOR-PRESERVATION LAW (the M2 bar): the harness's per-tick state
machine is Phase-2 v1.2 VERBATIM; this module never chooses actions.
Stage transitions pass THROUGH the ChainExecutor — each harness event
reports an outcome, and the returned §7 Directive is asserted against
the expected option and mapped to the same state Phase-2 would enter
(a divergent directive RAISES; the executor is the arbiter, the
harness supplies the intra-option dwell constants it always owned).
Stage map (D14 rulings, phase-3 ledger):
  stage 0 menuescape   = MENU/PROLOGUE machinery INCLUDING the
                         reprologue guard and any pre-fix wander/
                         acquire/servo ticks (option body; no option
                         rows for pre-fix pursuit sub-cycles);
                         succeeds at the measured 2-tick detector fix
                         (the Phase-2 S1 construct) or, on recovery
                         relaunches, at the PROLOGUE->WANDER re-entry.
  stage 1 servoapproach = one pursuit cycle (wander dwell -> acquire
                         scans -> servo law); fail codes no-referent |
                         referent-timeout | referent-lost | death |
                         world-lost; executor retries = further
                         cycles; retries exhausted -> chain execution
                         FAILED -> the driver relaunches (the trivial
                         outer loop; §6.7 replanning is NOT built).
  stage 2 terminalcommit = the v1.1 DOORPUSH construct, 120-tick
                         budget, max_retries 0: a failed commit can
                         only re-approach (Phase-2 measured), never
                         re-commit in place.
  Entry (E2v2 TRANSITION) during stage 1 counts as approach success
  THROUGH the door; the commit stage's terminal is then already
  satisfied and reports success in 0 ticks with no option row
  (subsumption declared, the scheduler.py S2 pattern).
  on_death = 1 (NAMED): the dynamic §7 rule needs a VERIFIED screen
  belief no instrument can yet supply; the named index encodes the
  measured Phase-2 semantics (death -> resume approach).
Offline test: .venv/Scripts/python.exe scripts/core/tests/test_entrychain.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for entry in (REPO / "scripts" / "core",):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from buckets import Atom, Predicate, bucket_of  # noqa: E402
from chains import ChainExecutor, Stage, compile_chain  # noqa: E402
from goals import Goal  # noqa: E402
from options import FailureCode, Option, OptionExecution  # noqa: E402
from registries import (EntityClassEntry, EntityRegistry,  # noqa: E402
                        PredicateEntry, PredicateRegistry,
                        RegistryViolationError)

SCHEMA_VERSION = 1

ENTITY_CLASS = "c0000"
PRED_COMMIT_READY = "commit-ready"
PRED_ENTERED = "interior-entered"
COMMIT_TICKS = 120              # the v1.1 DOORPUSH budget (measured)
APPROACH_RETRIES = 8            # ledger grain only: behavior-neutral
                                # (exhaustion relaunches, cycles go on)
WAIVER = {"source": "builder", "waiver_ref": "phase3-ledger-D14"}


class ChainDriverError(RuntimeError):
    """A directive diverged from the Phase-2 stage map — fail loudly."""


def detector_link(servo_class: int) -> str:
    return f"det-v3-c{int(servo_class)}"


def mint_into(ent_reg: EntityRegistry,
              pred_reg: PredicateRegistry) -> None:
    """Idempotent mint of the 2a ontology (builder-waiver provenance)."""

    try:
        ent_reg.resolve(ENTITY_CLASS)
    except RegistryViolationError:
        ent_reg.register_class(EntityClassEntry(
            class_id=ENTITY_CLASS, provenance=dict(WAIVER),
            perception_link={"detector_class": detector_link(0)}))
    for pid in (PRED_COMMIT_READY, PRED_ENTERED):
        try:
            pred_reg.resolve(pid)
        except RegistryViolationError:
            pred_reg.register(PredicateEntry(
                predicate_id=pid, name=pid, arg_signature=[],
                scope="BOOT", provenance=dict(WAIVER)))


def build_registries(dir_path) -> tuple:
    """Journal-backed registries under dir_path, minted. Callers own
    close() (each holds a DurableJournal)."""

    d = Path(dir_path)
    ent_reg = EntityRegistry.open(d / "entities.jsonl")
    pred_reg = PredicateRegistry.open(d / "predicates.jsonl")
    mint_into(ent_reg, pred_reg)
    return ent_reg, pred_reg


def build_options(boot_budget_ticks: int,
                  entered_predicate_id: str = PRED_ENTERED, *,
                  strict_failure_taxonomy: bool = False) -> dict:
    """The three wrapped Phase-2 behaviors, keyed by option_hint.
    Policies are references to the measured machinery (§5: code never
    lives on rows); timeouts that never bound behavior in Phase 2 are
    set at the boot budget, the commit keeps its measured 120."""

    world = Predicate(atoms=[Atom(name="screen", comparator="==",
                                  literal="WORLD")])
    if not isinstance(strict_failure_taxonomy, bool):
        raise ChainDriverError("strict_failure_taxonomy must be bool")
    option_version = 2 if strict_failure_taxonomy else 1
    death_features = (["ticks_since_death", "event_offset"]
                      if strict_failure_taxonomy
                      else ["ticks_since_death"])
    terminal_features = (["commit_ticks", "transition_seen"]
                         if strict_failure_taxonomy else ["doorpushes"])
    return {
        "menuescape": Option(
            option_id="menuescape", version=1, kind="UI",
            initiation=Predicate(atoms=[]),
            policy="menupolicy-v4-prologue-babble-reprologue-guard",
            termination=world, timeout_ticks=boot_budget_ticks,
            failure_taxonomy=[], provenance="scripted",
            gates=["runs/phase2/eye-gates.json"]),
        "servoapproach": Option(
            option_id="servoapproach", version=option_version, kind="SERVO",
            initiation=world,
            policy="det-heading-servo-v1.2-wander-acquire",
            termination=Predicate(atoms=[Atom(
                name=PRED_COMMIT_READY, comparator="is_true")]),
            timeout_ticks=boot_budget_ticks,
            failure_taxonomy=[
                FailureCode(code="no-referent",
                            telemetry_features=["scans", "skip_streak"]),
                FailureCode(code="referent-timeout",
                            telemetry_features=["vis_ticks"]),
                FailureCode(code="referent-lost",
                            telemetry_features=["vis_ticks", "stale"]),
                FailureCode(code="death",
                            telemetry_features=list(death_features)),
                FailureCode(code="world-lost",
                            telemetry_features=["ticks_since_fix"])],
            provenance="scripted",
            gates=["runs/phase1c/distill/class-gates.json"]),
        "terminalcommit": Option(
            option_id="terminalcommit", version=option_version,
            kind="SCRIPTED",
            initiation=Predicate(atoms=[Atom(
                name=PRED_COMMIT_READY, comparator="is_true")]),
            policy="doorpush-v1.1-walk-jump-a",
            termination=Predicate(atoms=[Atom(
                name=entered_predicate_id, comparator="is_true")]),
            timeout_ticks=COMMIT_TICKS,
            failure_taxonomy=[
                FailureCode(code="no-entry",
                            telemetry_features=list(terminal_features)),
                FailureCode(code="death",
                            telemetry_features=list(death_features)),
                FailureCode(code="world-lost",
                            telemetry_features=["ticks_since_fix"])],
            provenance="scripted",
            gates=["runs/phase2/eye-gates.json"]),
    }


def compile_entry_chain(tag: str, decision: dict,
                        chain_budget_ticks: int,
                        ent_reg: EntityRegistry,
                        pred_reg: PredicateRegistry, *,
                        entered_predicate_id: str = PRED_ENTERED,
                        require_live_producer: bool = False):
    """The first compiled Chain (§18.3): 3 stages mirroring the 1g
    golden fixture, bound to the admitted decision. Raises on any
    named class gap — 2a's referent channel must be wired."""

    if not isinstance(require_live_producer, bool):
        raise ChainDriverError("require_live_producer must be bool")
    try:
        terminal_entry = pred_reg.entry(entered_predicate_id)
        entered_atom = pred_reg.canonical_atom(
            entered_predicate_id, "is_true")
    except RegistryViolationError as exc:
        raise ChainDriverError(
            f"unregistered terminal predicate {entered_predicate_id!r}") \
            from exc
    if require_live_producer and terminal_entry.producer is None:
        raise ChainDriverError(
            f"terminal predicate {terminal_entry.predicate_id!r} "
            "has no registered LIVE producer")

    entry = ent_reg.entry(ENTITY_CLASS)
    want = detector_link(decision["servo_class"])
    if (entry.perception_link or {}).get("detector_class") != want:
        raise ChainDriverError(
            f"decision servo_class {decision['servo_class']} does not "
            f"match {ENTITY_CLASS} perception_link "
            f"{entry.perception_link!r}")
    world = Predicate(atoms=[Atom(name="screen", comparator="==",
                                  literal="WORLD")])
    stages = [
        Stage(goal=Goal(goal_id=f"g.{tag}.menu", kind="TASK",
                         mode="EXPLORE", terminal_class="LIVE",
                         condition=Predicate(atoms=[Atom(
                             name="screen", comparator="==",
                             literal="WORLD")]),
                         source="route_next_hop"),
               budget_ticks=chain_budget_ticks, max_retries=0,
               option_hint="menuescape"),
        Stage(goal=Goal(goal_id=f"g.{tag}.approach", kind="NODE",
                         mode="GOTO", node_id=decision["pick_node"],
                         source="director_retrieval"),
               budget_ticks=chain_budget_ticks,
               max_retries=APPROACH_RETRIES, precondition=world,
               option_hint="servoapproach",
               bind={"referent_class": ENTITY_CLASS}),
        Stage(goal=Goal(goal_id=f"g.{tag}.commit", kind="TASK",
                         mode="EXPLORE", terminal_class="LIVE",
                         condition=Predicate(atoms=[entered_atom]),
                         source="route_next_hop"),
               budget_ticks=COMMIT_TICKS, max_retries=0,
               option_hint="terminalcommit"),
    ]
    res = compile_chain(
        chain_id=f"entrychain.{tag}",
        objective_ref=decision["decision_id"], stages=stages,
        chain_budget_ticks=chain_budget_ticks, entity_registry=ent_reg,
        provenance="compiled", on_death=1, gap_policy="reject")
    if res["chain"] is None:
        raise ChainDriverError(f"named class gaps: {res['gaps']}")
    return res["chain"]


class ChainDriver:
    """Per-boot adapter: harness events in, §7 directives arbitrated,
    durable rows out. See the module contract's stage map."""

    def __init__(self, chain, options: dict, boot_id: str, slot: int,
                 menu_budget: int, append_option_row,
                 append_chain_row, ring: str = "claim",
                 pre_gate: bool = True) -> None:
        self.chain = chain
        self.options = options
        self.boot_id, self.slot = boot_id, slot
        self.menu_budget = menu_budget
        self._append_option = append_option_row
        self._append_chain = append_chain_row
        self.ring, self.pre_gate = ring, pre_gate
        self.ex = None
        self.stage: int | None = None
        self.n_execs = 0
        self.n_option_rows = 0
        self.paused = False
        self.closed = False
        self._exec: dict | None = None
        self._rowed = False

    # -- internals -----------------------------------------------------
    def _directive(self, d, expect: str):
        if d is None or d.option_hint != expect:
            raise ChainDriverError(
                f"{self.boot_id}: expected directive {expect!r}, "
                f"got {d!r} (executor {self.ex.status})")
        return d

    def _open(self, hint: str, tick: int, screen: str,
              as_experiment: bool) -> None:
        self._exec = {"hint": hint, "started": tick, "screen": screen,
                      "as_experiment": as_experiment}

    def _close(self, tick: int, outcome: str, code: str | None = None,
               censor: str | None = None) -> int:
        e, self._exec = self._exec, None
        opt = self.options[e["hint"]]
        row = OptionExecution(
            ts=time.time(), boot_id=self.boot_id, slot=self.slot,
            option_id=opt.option_id, option_version=opt.version,
            ring=self.ring, context={"screen": e["screen"]},
            bucket_key=bucket_of(opt.option_id, opt.version,
                                 e["screen"], None, None,
                                 opt.initiation, {}),
            started_tick=e["started"], ended_tick=tick,
            outcome=outcome, code=code, censor_reason=censor,
            pre_gate=self.pre_gate)
        self._append_option(row.to_row())
        self.n_option_rows += 1
        return tick - e["started"]

    def _chain_row(self, tick: int) -> None:
        self._append_chain({
            "kind": "chain_exec", "boot_id": self.boot_id,
            "slot": self.slot, "chain_id": self.chain.chain_id,
            "exec_index": self.n_execs, "status": self.ex.status,
            "failure_reason": self.ex.failure_reason,
            "failed_stage": self.ex.failed_stage,
            "ticks_used": self.ex.ticks_used, "ended_tick": tick,
            "history": [list(h) for h in self.ex.history],
            "schema_version": SCHEMA_VERSION})
        self._rowed = True

    def _launch(self, tick: int, in_world: bool) -> None:
        self.n_execs += 1
        self._rowed = False
        self.ex = ChainExecutor(self.chain)
        d = self._directive(self.ex.start({}), "menuescape")
        if in_world:
            d = self._directive(self.ex.report("success", 0, {}),
                                "servoapproach")
            self.stage = 1
            self._open("servoapproach", tick, "WORLD", d.as_experiment)
        else:
            self.stage = 0
            self._open("menuescape", tick, "TITLE", d.as_experiment)

    # -- harness events ------------------------------------------------
    def begin(self, tick: int) -> tuple:
        if self.ex is not None:
            raise ChainDriverError("begin() is once, at boot start")
        self._launch(tick, in_world=False)
        return ("MENU", self.menu_budget)

    def stage0_success(self, tick: int) -> None:
        """First 2-tick detector fix (the S1 construct), or the
        PROLOGUE->WANDER re-entry on recovery relaunches."""

        if self.stage != 0 or self._exec is None:
            return
        ticks = self._close(tick, "success")
        d = self._directive(self.ex.report("success", ticks, {}),
                            "servoapproach")
        self.stage = 1
        self._open("servoapproach", tick, "WORLD", d.as_experiment)

    def cycle_fail(self, tick: int, code: str, dwell: int):
        if self.stage != 1 or self._exec is None:
            return None
        ticks = self._close(tick, "fail", code=code)
        d = self.ex.report("fail", ticks, {})
        if d is None:                    # retries exhausted: relaunch
            self._chain_row(tick)
            self._launch(tick, in_world=True)
        else:
            self._directive(d, "servoapproach")
            self._open("servoapproach", tick, "WORLD", d.as_experiment)
        return ("WANDER", dwell)

    def commit_ready(self, tick: int) -> tuple:
        if self.stage != 1 or self._exec is None:
            raise ChainDriverError(
                f"{self.boot_id}: commit_ready outside an approach "
                f"execution (stage {self.stage})")
        ticks = self._close(tick, "success")
        d = self._directive(self.ex.report("success", ticks, {}),
                            "terminalcommit")
        self.stage = 2
        self._open("terminalcommit", tick, "WORLD", d.as_experiment)
        return ("DOORPUSH", COMMIT_TICKS)

    def commit_fail(self, tick: int):
        if self.stage != 2 or self._exec is None:
            return None
        ticks = self._close(tick, "fail", code="no-entry")
        d = self.ex.report("fail", ticks, {})
        if d is None:                    # max_retries 0: re-approach
            self._chain_row(tick)
            self._launch(tick, in_world=True)
        else:
            self._directive(d, "terminalcommit")
            self._open("terminalcommit", tick, "WORLD", d.as_experiment)
        return ("WANDER", 30)

    def entered(self, tick: int) -> None:
        if self.stage not in (1, 2) or self._exec is None:
            raise ChainDriverError(
                f"{self.boot_id}: entry outside the chain "
                f"(stage {self.stage})")
        ticks = self._close(tick, "success")
        d = self.ex.report("success", ticks, {})
        if self.stage == 1:
            # entry during approach: commit terminal already satisfied
            # (subsumption, module contract) — 0 ticks, no option row
            self._directive(d, "terminalcommit")
            d = self.ex.report("success", 0, {})
        if d is not None or self.ex.status != "SUCCEEDED":
            raise ChainDriverError(
                f"{self.boot_id}: chain did not terminate at entry")
        self.stage = None
        self._chain_row(tick)

    def death(self, tick: int):
        if self.stage not in (1, 2) or self._exec is None:
            return None                  # Phase-2: only pursuit deaths
        ticks = self._close(tick, "fail", code="death")
        d = self.ex.on_death(ticks, {})
        if d is None:                    # budget wall at re-entry
            self._chain_row(tick)
            self._launch(tick, in_world=True)
        else:
            self._directive(d, "servoapproach")   # named on_death = 1
            self.stage = 1
            self._open("servoapproach", tick, "WORLD", d.as_experiment)
        return ("WANDER", 150)

    def world_lost(self, tick: int):
        """The measured reprologue-guard construct fired mid-stage."""

        if self.stage not in (1, 2) or self._exec is None:
            return None                  # stage-0 guard is option body
        self._close(tick, "fail", code="world-lost")
        self.ex.abort("world-lost")
        self._chain_row(tick)
        self._launch(tick, in_world=False)
        return ("MENU", self.menu_budget)

    def drill_pause(self, tick: int, reason: str) -> None:
        """Drill machinery interrupts the chain (s2 AWAY leg)."""

        if self._exec is not None:
            self._close(tick, "censored", censor=reason)
        if self.ex is not None and self.ex.status == "RUNNING":
            self.ex.abort(reason)
        if self.ex is not None and not self._rowed:
            self._chain_row(tick)
        self.stage = None
        self.paused = True

    def relaunch(self, tick: int, in_world: bool) -> None:
        """Drill resume (post-AWAY / post-exit): a fresh execution."""

        if self.ex is not None and self.ex.status == "RUNNING":
            raise ChainDriverError("relaunch over a RUNNING chain")
        self.paused = False
        self._launch(tick, in_world=in_world)

    def close(self, tick: int, reason: str) -> None:
        if self.closed:
            return
        if self._exec is not None:
            self._close(tick, "censored", censor=reason)
        if self.ex is not None and self.ex.status == "RUNNING":
            self.ex.abort(reason)
        if self.ex is not None and not self._rowed:
            self._chain_row(tick)
        self.stage = None
        self.closed = True

    def boot_fields(self) -> dict:
        return {"chain_id": self.chain.chain_id,
                "n_chain_execs": self.n_execs,
                "chain_status": self.ex.status if self.ex else None,
                "n_option_rows": self.n_option_rows}
