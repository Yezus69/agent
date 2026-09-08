"""The owner's curve: what a life did over time, from <run>/life.jsonl (status every 30 s).

Usage: python scripts/curve.py <run_dir> [--every N]
Columns: minutes, decisions/s, destinations/arrived, the pilot's arrived/goals and its share of walks, learner
updates, held-out moving-stick accuracy on true vs distance-matched shuffled goals, valued windows, progress and
setback judgements, and the sealed scoreboard's scenes and stars.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--every", type=int, default=2)
    args = ap.parse_args()
    rows = [json.loads(line) for line in open(Path(args.run) / "life.jsonl", encoding="utf-8") if line.strip()]
    print("  min  dec/s  goals/arr   pilot  share    upd stick/shuf effect skill/cos valued  prog/setb  stars scenes")
    for r in rows[::args.every]:
        nv, ln, ev = r["navigator"], r["learner"], r["events"]
        p = nv["arms"]["pilot"]
        sb = r.get("scoreboard", {})
        scenes = ",".join(v["name"][:8] for v in sb.get("levels", {}).values())
        print(f"{r['minutes']:5} {r['dec_per_s']:6} {nv['goals']:5}/{nv['arrived']:<5} {p['arrived']:3}/{p['goals']:<4} "
              f"{nv.get('pilot_share', 0):5.2f} {ln.get('updates', 0):6}  {ln.get('eval_acc_move', 0):.2f}/{ln.get('eval_acc_move_shuffled_goal', 0):.2f} "
              f"  {ln.get('eval_effect_skill', 0):.2f}/{ln.get('eval_effect_cos', 0):.2f}  "
              f"{r['replay']['valued_windows']:6}  {ev.get('progress', 0):4}/{ev.get('setbacks', 0):<4} {sb.get('stars', 0):5} {scenes}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
