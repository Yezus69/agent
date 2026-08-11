"""CONTRACT — scheduler.py v1 (build-plan Phase 2 module 3): boot
accounts, the milestone-chain product, and the campaign plan.

Inputs:  boot ledger rows (dicts; the live harness appends them to
         runs/phase2/boots.jsonl).
Outputs: pure functions — account assignment (quota deficit rule),
         chain stage extraction, chain product + argmin naming.
         No I/O, no torch, no VLM (I10-clean pure logic).
Invariants: quotas are the v0 fixed 50/30/20 (spec §4.8 — the bandit
         is retired at v0); stage definitions are DECLARED here
         before the campaign and never reinterpreted mid-run.
Offline test: .venv/Scripts/python.exe scripts/core/tests/test_scheduler.py

CHAIN STAGES (pre-registered; live marks are pixels-only signals):
  S1 IN-WORLD  first castle-class detector fix (2 consecutive ticks
               >= the pre-registered operating point) — menu escaped
               and the world visible. Instrument: the measured
               reprologue-guard construct.
  S2 APPROACH  live filtered-localizer arrival on the Director's
               pick_node (belief >= 0.8 at 2 consecutive strides, the
               g1use arrival machinery) OR S3 (entry implies the door
               was physically approached; the localizer is the
               imperfect instrument — subsumption DECLARED here; raw
               arrival-mark rate reported beside).
  S3 ENTRY     Eye TRANSITION (E2v2 black-cut) with no DEATH event
               in the prior 60 ticks (game-over fades excluded), at
               least 60 ticks after S1.
Chain product = P(S1) * P(S2|S1) * P(S3|S2); argmin = the smallest
conditional factor. The GATE (G1-ENTRY) is scored on ring-2 truth
(16->6 level flip, offline audit); live-mark agreement is reported —
mid-campaign argmin naming uses LIVE marks only (I1: no telemetry in
any live decision path, including drill selection).
"""

from __future__ import annotations

from dataclasses import dataclass, field

ACCOUNTS = ("ATTEMPT", "CONSOLIDATE", "EXPAND")
QUOTAS = {"ATTEMPT": 0.20, "CONSOLIDATE": 0.30, "EXPAND": 0.50}


@dataclass(frozen=True)
class Plan:
    # harness v1.2 (recorded 2026-08-08, block-A evidence): chain
    # budgets 5000 -> 9000. Block-A entry times (1251/3717/4646 of
    # 5000) + moat-death re-approach cycles put time-to-entry past
    # the budget; the gate registers no per-boot time limit — budget
    # is a builder hyperparameter (build-plan preamble). Decoys stay
    # budget-matched (null integrity). waves 54 -> 57 so the final-20
    # ATTEMPT window is homogeneous at v1.2.
    waves: int = 57
    boots_per_wave: int = 2
    block_a_waves: int = 8            # measure block; then argmin drill
    gate_window: int = 20             # final N ATTEMPT boots
    budget_attempt: int = 9000
    budget_consolidate: int = 9000
    budget_s1_drill: int = 2500       # if argmin == s1: short boots
    budget_expand_cov: int = 3000
    budget_expand_decoy: int = 9000   # movement-matched null: identical
    menu_budget: int = 900            # then prologue-babble fallback
    pursuit_ticks: int = 300          # servo pursuit before re-acquire
    smoke: bool = False


SMOKE_PLAN = Plan(waves=2, block_a_waves=1, gate_window=2,
                  budget_attempt=1500, budget_consolidate=1500,
                  budget_s1_drill=1200, budget_expand_cov=1200,
                  budget_expand_decoy=1500, menu_budget=600,
                  smoke=True)


def assign_accounts(counts: dict, k: int) -> list[str]:
    """Deficit rule: repeatedly give the next boot to the account
    with the largest quota shortfall. Deterministic, auditable."""
    c = {a: counts.get(a, 0) for a in ACCOUNTS}
    out = []
    for _ in range(k):
        total_after = sum(c.values()) + 1
        deficit = {a: QUOTAS[a] * total_after - c[a] for a in ACCOUNTS}
        pick = max(ACCOUNTS, key=lambda a: deficit[a])
        out.append(pick)
        c[pick] += 1
    return out


def expand_flavor(n_expand_so_far: int) -> str:
    """Alternate coverage and decoy-chain (the movement-matched null
    subset, servo2 DECOY construct) within the Expand quota."""
    return "E_decoy" if n_expand_so_far % 2 == 1 else "E_cov"


def boot_budget(plan: Plan, account: str, flavor: str | None,
                drill_stage: str | None) -> int:
    if account == "ATTEMPT":
        return plan.budget_attempt
    if account == "CONSOLIDATE":
        return plan.budget_s1_drill if drill_stage == "s1" \
            else plan.budget_consolidate
    return plan.budget_expand_decoy if flavor == "E_decoy" \
        else plan.budget_expand_cov


def stages_live(row: dict) -> tuple[bool, bool, bool]:
    """(s1, s2, s3) from a boot ledger row's live marks; S2
    subsumption per the declared rule."""
    s1 = row.get("s1_tick") is not None
    s3 = s1 and row.get("s3_tick") is not None
    s2 = s1 and (row.get("s2_tick") is not None or s3)
    return s1, s2, s3


def chain_product(rows: list[dict]) -> dict:
    """Product of conditional stage reliabilities over chain-running
    boots (ATTEMPT + CONSOLIDATE + E_decoy run the chain machinery;
    E_cov does not and is excluded)."""
    chain_rows = [r for r in rows
                  if r.get("account") in ("ATTEMPT", "CONSOLIDATE")
                  or r.get("flavor") == "E_decoy"]
    n = len(chain_rows)
    if not n:
        return {"n": 0, "product": None, "argmin": None}
    s = [stages_live(r) for r in chain_rows]
    n1 = sum(1 for a, _, _ in s if a)
    n2 = sum(1 for _, b, _ in s if b)
    n3 = sum(1 for _, _, c in s if c)
    p1 = n1 / n
    p2 = n2 / n1 if n1 else 0.0
    p3 = n3 / n2 if n2 else 0.0
    raw_arrival = sum(1 for r in chain_rows
                      if r.get("s2_tick") is not None)
    factors = {"s1": p1, "s2": p2, "s3": p3}
    return {"n": n, "n_s1": n1, "n_s2": n2, "n_s3": n3,
            "p_s1": round(p1, 3), "p_s2_given_s1": round(p2, 3),
            "p_s3_given_s2": round(p3, 3),
            "raw_arrival_marks": raw_arrival,
            "product": round(p1 * p2 * p3, 3),
            "argmin": min(factors, key=factors.get)}


def attempt_rows(rows: list[dict]) -> list[dict]:
    return [r for r in rows if r.get("account") == "ATTEMPT"]


def gate_window_rows(rows: list[dict], window: int) -> list[dict]:
    """The FINAL `window` ATTEMPT boots, by (wave, slot) order."""
    at = sorted(attempt_rows(rows),
                key=lambda r: (r.get("wave", 0), r.get("slot", 0)))
    return at[-window:]
