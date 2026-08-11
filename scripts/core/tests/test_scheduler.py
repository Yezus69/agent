"""Golden tests for scheduler.py v1 (pure logic, no emulator)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scheduler import (assign_accounts, boot_budget, chain_product,  # noqa: E402
                       expand_flavor, gate_window_rows, Plan,
                       stages_live)


def test_quota_convergence():
    counts = {"ATTEMPT": 0, "CONSOLIDATE": 0, "EXPAND": 0}
    for _ in range(54):
        for a in assign_accounts(counts, 2):
            counts[a] += 1
    total = sum(counts.values())
    assert total == 108
    assert abs(counts["ATTEMPT"] / total - 0.20) < 0.03, counts
    assert abs(counts["CONSOLIDATE"] / total - 0.30) < 0.03, counts
    assert abs(counts["EXPAND"] / total - 0.50) < 0.03, counts


def test_assignment_deterministic():
    a = assign_accounts({"ATTEMPT": 2, "CONSOLIDATE": 3, "EXPAND": 5}, 2)
    b = assign_accounts({"ATTEMPT": 2, "CONSOLIDATE": 3, "EXPAND": 5}, 2)
    assert a == b


def test_expand_flavor_alternates():
    assert [expand_flavor(i) for i in range(4)] == \
        ["E_cov", "E_decoy", "E_cov", "E_decoy"]


def test_budgets():
    p = Plan()
    assert boot_budget(p, "ATTEMPT", None, None) == 9000
    assert boot_budget(p, "CONSOLIDATE", None, "s1") == 2500
    assert boot_budget(p, "CONSOLIDATE", None, "s3") == 9000
    assert boot_budget(p, "EXPAND", "E_decoy", None) == 9000
    assert boot_budget(p, "EXPAND", "E_cov", None) == 3000


def test_stages_subsumption():
    # entry without a raw arrival mark still counts s2 (declared rule)
    assert stages_live({"s1_tick": 100, "s3_tick": 900}) == \
        (True, True, True)
    assert stages_live({"s1_tick": 100, "s2_tick": 500}) == \
        (True, True, False)
    assert stages_live({}) == (False, False, False)
    # s3 without s1 (spurious event pre-world) does not count
    assert stages_live({"s3_tick": 50}) == (False, False, False)


def test_chain_product_and_argmin():
    rows = []
    # 10 chain boots: 10 in-world, 8 arrive, 2 enter -> argmin s3
    for i in range(10):
        r = {"account": "ATTEMPT", "wave": i, "slot": 0,
             "s1_tick": 100}
        if i < 8:
            r["s2_tick"] = 500
        if i < 2:
            r["s3_tick"] = 900
        rows.append(r)
    # E_cov boots excluded from the chain product
    rows.append({"account": "EXPAND", "flavor": "E_cov", "wave": 99,
                 "slot": 0, "s1_tick": 1})
    cp = chain_product(rows)
    assert cp["n"] == 10
    assert cp["p_s1"] == 1.0
    assert cp["p_s2_given_s1"] == 0.8
    assert cp["p_s3_given_s2"] == 0.25
    assert cp["argmin"] == "s3"
    assert abs(cp["product"] - 0.2) < 1e-9


def test_gate_window():
    rows = [{"account": "ATTEMPT", "wave": w, "slot": s}
            for w in range(15) for s in (0, 1)]
    win = gate_window_rows(rows, 20)
    assert len(win) == 20
    assert win[0]["wave"] == 5 and win[-1]["wave"] == 14


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok {name}")
    print("scheduler golden tests PASS")
