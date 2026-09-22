import argparse
import json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("run", type=Path)
p.add_argument("--pads", action="store_true")
p.add_argument("--from-episode", type=int, default=0)
p.add_argument("--effect")
args = p.parse_args()
run = args.run
rows = [json.loads(l) for l in open(run / "log.jsonl")] if (run / "log.jsonl").exists() else []
for r in (r for r in rows if "tps" in r):
    print(f"ticks {r['ticks']:>8} tps {r['tps']:>6} updates {r['updates']:>5} goal {r['goal_frac']:.2f} depth {r['depth']:.2f} reached {r['reached']} attempts/success {r['skills']}")
    if "deadlines" in r:
        print({"frame_to_send_ms": r["latency_ms"], "deadlines": r["deadlines"]})
for r in [r for r in rows if "pg" in r or "a_loss" in r or "actor" in r or "actor_loss" in r][-3:]:
    print({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})
if (run / "eval_milestones.jsonl").exists():
    for l in open(run / "eval_milestones.jsonl"):
        r = json.loads(l)
        w = r["window"]
        castle = f"{w['castle']:>3} ({w['castle'] / max(w['episodes'], 1):.0%})" if w['castle'] is not None else "unavailable"
        print(f"min {r['minutes']:>6} episodes {w['episodes']:>3} castle {castle} course {w['course']} star {w['star']} | total {r['total']}")
print(json.dumps({k: {a: (round(b, 1) if isinstance(b, float) else b) for a, b in v.items() if a in ("attempts", "success", "timeout", "failure", "censored", "mean_ticks")} for k, v in json.loads((run / "mind" / "ledger.json").read_text()).items()}) if (run / "mind" / "ledger.json").exists() else "")
if args.effect:
    report = json.loads((run / "report.json").read_text())
    if "effects" not in report:
        raise SystemExit("This evaluation has no all-environment effect records")
    attempts = [r for r in report["effects"] if r["name"] == args.effect]
    successes = sum(r["certified"] for r in attempts)
    costs = [min(r["active_ticks"], r["timeout"]) if r["certified"] else r["timeout"] for r in attempts]
    print(json.dumps({"effect": args.effect, "opportunities": len(attempts), "successes": successes,
                      "success_fraction": successes / len(attempts) if attempts else None,
                      "mean_restricted_cost_ticks": sum(costs) / len(costs) if costs else None, "attempts": attempts}))
if args.pads:
    import numpy as np

    meta = json.loads((run / "meta.json").read_text()) if (run / "meta.json").exists() else {}
    goals = {}
    for path in sorted((run / "episodes").glob("*.npz")):
        if ".tmp" in path.name or int(path.name.split("_")[1]) < args.from_episode:
            continue
        with np.load(path) as z:
            pad, goal = z["pad"], z["goal"]
        for name in np.unique(goal):
            a = pad[goal == name]
            counts, pressed = goals.setdefault(str(name), (np.zeros(25, np.int64), np.zeros(pad.shape[1] - 1, np.int64)))
            counts += np.bincount(a[:, 0], minlength=25)
            pressed += a[:, 1:].sum(0)
    for name, (counts, pressed) in sorted(goals.items()):
        n = int(counts.sum())
        probabilities = counts[counts > 0] / n
        buttons = meta.get("buttons", [str(i) for i in range(len(pressed))])
        print(json.dumps({"goal": name, "from_episode": args.from_episode, "ticks": n, "stick_entropy": round(float(-(probabilities * np.log(probabilities)).sum()), 4), "max_cell": int(counts.argmax()), "max_fraction": round(float(counts.max() / n), 4), "stick_counts": counts.tolist(), "buttons": dict(zip(buttons, (pressed / n).round(4).tolist()))}))
