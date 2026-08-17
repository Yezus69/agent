"""The proof instrument: does the trend point at the objective?

Reads a drill run and answers, with numbers: is the validated
frontier moving and at what rate; do attempts at the same anchor
improve; is the driver following its route plans; did the lateral
gate hold the line against novelty diffusion. Output is the evidence
for or against 'longer training reaches the goal' -- including zeros.

Usage: python scripts/core/ge/drill_trend.py --out runs/ge/<run>
"""

from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import numpy as np


def main(argv: list[str]) -> int:
    def arg(name: str, default=None):
        return argv[argv.index(name) + 1] if name in argv else default

    out = Path(arg("--out"))
    rows = [json.loads(l) for l in open(out / "metrics.jsonl",
                                        encoding="utf-8")]
    rows = [r for r in rows if "drill_stand" in r]
    if not rows:
        print("no drill metrics")
        return 1

    # 1. frontier slope: validated stand over wall time
    t = np.array([r["wall_s"] for r in rows]) / 3600.0
    s = np.array([r.get("drill_stand") or 0.0 for r in rows])
    live = s > 0
    slope = (np.polyfit(t[live], s[live], 1)[0]
             if live.sum() >= 4 else float("nan"))
    print("== frontier ==")
    print(f"  stand first->last: {s[live][0]:.0f} -> {s[live][-1]:.0f} "
          f"({s[live][-1] - s[live][0]:+.0f}) over "
          f"{t[-1]*60:.0f} min; slope {slope:.0f} units/hour")

    evs = [json.loads(l) for l in open(out / "intents.jsonl",
                                       encoding="utf-8")]
    dr = [e for e in evs if e.get("event") == "drill"]

    # 2. ratchet ladder + gate verdicts
    lad = [(e["t"], e.get("axis")) for e in dr if e["kind"] == "ratchet"]
    gates = [(e.get("anchor"), e.get("ok")) for e in dr
             if e["kind"] == "lateral-gate"]
    g_yes = sum(1 for _, ok in gates if ok)
    print(f"  ratchets: {len(lad)}; lateral gate: {g_yes} passed / "
          f"{len(gates) - g_yes} refused")

    # 3. per-anchor within-run learning (>=4 attempts)
    att = [e for e in dr if e["kind"] == "attempt"
           and e.get("anchor", -1) >= 0 and e.get("dur", 0) >= 30]
    by_a = collections.defaultdict(list)
    for e in att:
        by_a[e["anchor"]].append(e)
    ups = downs = 0
    print("== within-anchor learning (score by attempt) ==")
    for aid, es in sorted(by_a.items()):
        if len(es) < 4:
            continue
        es.sort(key=lambda e: e["t"])
        sc = [e.get("score", 0) for e in es]
        h = len(sc) // 2
        a, b = float(np.mean(sc[:h])), float(np.mean(sc[h:]))
        ups += int(b >= a)
        downs += int(b < a)
        print(f"  a{aid}: {len(sc)} attempts, score {a:.0f} -> {b:.0f} "
              f"({b-a:+.0f})")
    print(f"  improving-or-holding {ups} vs declining {downs}")

    # 4. plan-following engagement
    drv = [e for e in evs if e.get("event") == "drive"]
    steps = [e for e in att if e.get("step", 0) > 0]
    print("== plan following ==")
    print(f"  attempts with STEP reports: {len(steps)}/{len(att)}")
    if steps:
        first = steps[: max(1, len(steps)//2)]
        last = steps[max(1, len(steps)//2):]
        print(f"  max step reached, early vs late: "
              f"{np.mean([e['step'] for e in first]):.1f} -> "
              f"{np.mean([e['step'] for e in last]):.1f}")

    # 5. health
    r = rows[-1]
    print("== health at end ==")
    print(f"  ent {r.get('ent')} comp {r.get('compliance')} "
          f"deaths {r.get('deaths')} giveups {r.get('giveups')} "
          f"banked {r.get('banked')} routes {r.get('routes')} "
          f"comp_upd {r.get('comp_updates')} succ_upd {r.get('updates')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
