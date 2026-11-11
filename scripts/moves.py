import json
import sys
from pathlib import Path

import numpy as np

# the moves a body found for itself, against what the game says they did (telemetry, evaluation only): height in Mario heights (160 units)
for d in sys.argv[1:]:
    log = [json.loads(l) for l in open(Path(d) / "log.jsonl")]
    te = np.load(Path(d) / "telem.npy")
    rows = [r for r in log if "move" in r]
    if not rows:
        continue
    print(d, "trials", len(rows), "lost", sum("lost" in r for r in rows), "| ticks spent", rows[-1]["t"] - rows[0]["t0"], "| ends wet", bool(te[rows[-1]["t"], 4] < -100))
    base = {}
    for r in rows:
        a, b = r["t0"], min(r["t"], len(te) - 1)
        y, x, z = te[a:b + 1, 4], te[a:b + 1, 3], te[a:b + 1, 5]
        r["true_rise"], r["true_travel"] = float(y.max() - y[0]) / 160.0, float(np.hypot(np.diff(x), np.diff(z)).sum()) / 160.0
        if r["move"] == "none":
            base[r["posture"]] = r
    print(f"{'posture':6} {'program':8} | own: rise  arc travel | game: rise travel | against doing nothing in that posture")
    for r in rows:
        if "lost" in r:
            print(f"{r['posture']:6} {r['move']:8} | not measured (body out of sight) | game: {r['true_rise']:5.2f} {r['true_travel']:6.1f}")
            continue
        b0 = base.get(r["posture"])
        mark = ""
        if b0 is not None and "lost" not in b0 and r["move"] != "none":
            mark = ("higher " if r["rise"] > b0["rise"] + 0.4 else "") + ("farther " if r["travel"] > 1.3 * b0["travel"] + 0.5 else "") + ("shorter " if r["travel"] < 0.6 * b0["travel"] - 0.3 else "") + ("lower " if r["rise"] < b0["rise"] - 0.4 else "")
        print(f"{r['posture']:6} {r['move']:8} | {r['rise']:9.2f} {r.get('arc', r['air']):4d} {r['travel']:6.1f} | {r['true_rise']:10.2f} {r['true_travel']:6.1f} | {mark}")
    own, true = np.array([r["rise"] for r in rows if "lost" not in r]), np.array([r["true_rise"] for r in rows if "lost" not in r])
    ot, tt = np.array([r["travel"] for r in rows if "lost" not in r]), np.array([r["true_travel"] for r in rows if "lost" not in r])
    if len(own) > 5:
        arc = np.array([r.get("arc", r["air"]) for r in rows if "lost" not in r], float)
        print("own measure against the game's: rise correlation", round(float(np.corrcoef(own, true)[0, 1]), 2), "| time in the air squared against true rise", round(float(np.corrcoef(arc ** 2, true)[0, 1]), 2),
              "| travel correlation", round(float(np.corrcoef(ot, tt)[0, 1]), 2))
        best = sorted([r for r in rows if "lost" not in r], key=lambda r: -r["true_rise"])[:4]
        print("highest by the game:", [(r["posture"], r["move"], round(r["true_rise"], 2)) for r in best], "| longest:", [(r["posture"], r["move"], round(r["true_travel"], 1)) for r in sorted(rows, key=lambda r: -r["true_travel"])[:3]])
