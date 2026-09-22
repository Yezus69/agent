import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch.agent.guide import ledger

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--climb", type=float, default=800)
    a = p.parse_args()
    run = Path(a.run)
    rows = [json.loads(l) for l in (run / "eval_episodes.jsonl").read_text().splitlines()] if (run / "eval_episodes.jsonl").exists() else []
    ys = [r["course_y_max"] for r in rows if r.get("course_y_max") is not None]
    out = {"episodes": len(rows), "castle": sum(r["castle"] >= 0 for r in rows), "course": sum(r["course"] >= 0 for r in rows), "star": sum(r["star"] for r in rows),
           "course_ground_y_max": {"median": float(np.median(ys)), "max": float(max(ys)), f"above_{a.climb:g}": int(sum(y > a.climb for y in ys))} if ys else None}
    plan = json.loads((run / "mind" / "body" / "plan.json").read_text())
    out["ledger"] = ledger(run, plan, 10000)
    out["plan"] = {s["name"]: s.get("nouns", []) for s in plan["scenes"]}
    rt = run / "runtime.json"
    if rt.exists():
        out["runtime"] = json.loads(rt.read_text())
    guide = run / "mind" / "guide.jsonl"
    if guide.exists():
        out["guide"] = [{"scene": g.get("scene"), "phrase": g.get("decision", {}).get("phrase"), "use": g.get("decision", {}).get("use"), "result": g.get("result"), "error": g.get("error")} for g in map(json.loads, guide.read_text().splitlines())]
    print(json.dumps(out, indent=1))
