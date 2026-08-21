"""IS IT GETTING BETTER? — a run's own timeline, bucket by bucket.

The owner's question, made answerable without watching an hour of film:
does the agent go DEEPER into the game as it accumulates experience, or
does it just accumulate experience? Numbers can lie one at a time, so
this prints the ones that would have to lie together:

  scenes      scene entries in the bucket, and the deepest scene reached
  stars       counter gains (the mission's own currency)
  deaths/1k   hazard avoidance per 1,000 decisions
  hz          the effective planning horizon, gamma * cont (L-61) -- the
              number that read 14.4 decisions at run4-final while the
              config advertised 333
  nov         normalized RND novelty (L-66); it should FALL on covered
              ground and spike when the agent reaches somewhere new
  entropy     per-head, so a collapsed button head is visible (L-67)
  milestones  grounded, corroborated plan steps (L-64)

Usage:
  .venv/Scripts/python.exe scripts/core/mind/progress_report.py \\
      --out runs/mind/<run> [--buckets 8]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _rows(path: Path) -> list:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="ascii",
                               errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue                      # a torn tail line is not a bug
    return out


def _scene_key(scene) -> str:
    return "-".join(str(int(v)) for v in (scene or []))


def report(out: Path, buckets: int) -> dict:
    metrics = [r for r in _rows(out / "metrics.jsonl")
               if r.get("decisions", 0) > 0]
    events = _rows(out / "events.jsonl")
    if not metrics:
        raise SystemExit(f"no metrics rows under {out}")

    span = max(1.0, float(metrics[-1]["t"]))
    width = span / max(1, int(buckets))
    t0 = float(events[0]["t"]) if events else 0.0

    lines = []
    header = (f"{'min':>6} {'vec':>8} {'scenes':>7} {'stars':>6} "
              f"{'deaths/1k':>10} {'hz(dec)':>8} {'nov':>6} "
              f"{'goals':>6} {'prot':>5}  scenes seen")
    lines.append(header)
    lines.append("-" * len(header))

    prev = None
    seen_scenes: list[str] = []
    summary = []
    for b in range(int(buckets)):
        lo, hi = b * width, (b + 1) * width
        inside = [r for r in metrics if lo < float(r["t"]) <= hi]
        if not inside:
            continue
        last = inside[-1]
        base = prev if prev is not None else {
            "decisions": 0, "deaths": 0, "scene_entries": 0, "stars": 0}
        decisions = last["decisions"] - base["decisions"]
        deaths = last["deaths"] - base["deaths"]
        scenes = last["scene_entries"] - base["scene_entries"]
        stars = last["stars"] - base["stars"]
        hz = [float(r["ac_horizon_decisions"]) for r in inside
              if "ac_horizon_decisions" in r]
        nov = [float(r["ac_novelty_mean"]) for r in inside
               if "ac_novelty_mean" in r]
        for event in events:
            when = float(event["t"]) - t0
            if not lo < when <= hi or event.get("kind") != "scene":
                continue
            key = _scene_key(event.get("scene"))
            if key and key not in seen_scenes:
                seen_scenes.append(key)
        row = {
            "minute": round(hi / 60.0, 1),
            "vec_steps": last["vec_steps"],
            "decisions": decisions,
            "scene_entries": scenes,
            "stars": stars,
            "deaths_per_1k": round(1000.0 * deaths / max(1, decisions), 2),
            "horizon_decisions": round(sum(hz) / len(hz), 1) if hz else None,
            "novelty": round(sum(nov) / len(nov), 4) if nov else None,
            "goals": last.get("goals"),
            "protected": last.get("protected"),
            "scenes_seen": list(seen_scenes),
        }
        summary.append(row)
        lines.append(
            f"{row['minute']:>6.1f} {row['vec_steps']:>8} "
            f"{row['scene_entries']:>7} {row['stars']:>6} "
            f"{row['deaths_per_1k']:>10.2f} "
            f"{(row['horizon_decisions'] if row['horizon_decisions'] else 0):>8.1f} "
            f"{(row['novelty'] if row['novelty'] else 0):>6.3f} "
            f"{str(row['goals']):>6} {str(row['protected']):>5}  "
            f"{','.join(seen_scenes)}")
        prev = last

    kinds: dict = {}
    for event in events:
        kinds[event.get("kind", "?")] = kinds.get(event.get("kind", "?"), 0) + 1
    milestones = [e for e in events
                  if e.get("kind") == "grounded" and e.get("milestone")]
    entropies = {k[len("ac_entropy_"):]: round(float(v), 3)
                 for k, v in metrics[-1].items()
                 if k.startswith("ac_entropy_")}

    lines.append("")
    lines.append(f"events: {json.dumps(kinds, sort_keys=True)}")
    lines.append(f"final per-head entropy: {json.dumps(entropies, sort_keys=True)}")
    if milestones:
        lines.append("milestones (corroborated, L-64):")
        for m in milestones:
            lines.append(f"  step {m.get('step')} '{m.get('name')}' "
                         f"x{m.get('confirmations')} at scene "
                         f"{_scene_key(m.get('scene'))}")
    for key in ("mission", "teacher", "follow_p", "hindsight"):
        if key in metrics[-1]:
            lines.append(f"{key}: {json.dumps(metrics[-1][key], sort_keys=True)}")

    print("\n".join(lines))
    return {"buckets": summary, "events": kinds,
            "entropy": entropies, "milestones": len(milestones)}


def main(argv: list) -> int:
    parser = argparse.ArgumentParser(description="a run's progression")
    parser.add_argument("--out", required=True)
    parser.add_argument("--buckets", type=int, default=8)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    result = report(Path(args.out), args.buckets)
    if args.json:
        print(json.dumps(result, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
