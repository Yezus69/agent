"""The owner's curve: what a life did over time, from <run>/life.jsonl (status every 30 s).

Usage: python scripts/curve.py <run_dir> [--every N]
Columns: minutes, decisions/s, atlas nodes, legs started/arrived/failed, hops, learner updates, stick accuracy,
stick accuracy with shuffled goals (the gap is goal use), inverse-dynamics accuracy, forward-model cosine vs the
stay baseline, valued windows, deaths seen by the events, and the sealed scoreboard's scenes.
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
    print("  min  dec/s  nodes   legs(start/arr/fail)  hops   upd stick  shuf   idm  dcos/fwd/stay  valued deaths  scenes")
    for r in rows[::args.every]:
        a, ln, at = r["arbiter"], r["learner"], r["atlas"]
        sb = r.get("scoreboard", {})
        scenes = ",".join(v["name"][:8] for v in sb.get("levels", {}).values())
        print(f"{r['minutes']:5} {r['dec_per_s']:6} {at['nodes']:6}  {a['legs']['started']:5}/{a['legs']['arrived']:<4}/{a['legs']['failed']:<5} "
              f"{a.get('leg_hops', 0):5} {ln.get('updates', 0):5}  {ln.get('acc_stick', 0):.2f}  {ln.get('acc_stick_shuffled_goal', 0):.2f}  "
              f"{ln.get('acc_idm', 0):.2f}  {ln.get('fwd_dcos', 0):.3f}/{ln.get('fwd_cos', 0):.3f}/{ln.get('fwd_cos_stay', 0):.3f}  {r['replay']['valued_windows']:5} "
              f"{r['events']['deaths']:5}  {scenes}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
