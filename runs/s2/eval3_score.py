import json, sys
from pathlib import Path
sys.path.insert(0, "runs/s2")
from eval_score import fisher_greater


def rt(name):
    d = Path(f"runs/s2/eval3/{name}") if "/" not in name else Path(name)
    eps = [json.loads(l) for l in open(d / "eval_episodes.jsonl")] if (d / "eval_episodes.jsonl").exists() else []
    r = json.loads((d / "runtime.json").read_text()) if (d / "runtime.json").exists() else {}
    dl = r.get("deadlines", {})
    return {"episodes": len(eps), "course": sum(e["course"] >= 0 for e in eps), "stars": sum(e["star"] for e in eps), "deaths": sum(e["deaths"] for e in eps),
            "late_frac": round(dl["late_decisions"] / max(dl["controller_intervals"], 1), 4) if dl else None, "held_frac": round(dl["held_intervals"] / max(dl["controller_intervals"], 1), 4) if dl else None,
            "frame_to_pad_ms": r.get("frame_to_pad_ms")}


R = {k: rt(k) for k in ("rt_full_a", "rt_full_b", "rt_s2off", "rt_shuffled")}
R["rt1_v2"] = rt("runs/s2/rt1")
full = {k: R["rt_full_a"][k] + R["rt_full_b"][k] for k in ("episodes", "course", "stars", "deaths")}
out = {"full": full, "arms": R}
for other in ("rt_shuffled", "rt1_v2", "rt_s2off"):
    out[f"stars full>{other} p"] = round(fisher_greater(full["stars"], full["episodes"], R[other]["stars"], R[other]["episodes"]), 6)
out["stars full_a vs s2off (same seed) p"] = round(fisher_greater(R["rt_full_a"]["stars"], R["rt_full_a"]["episodes"], R["rt_s2off"]["stars"], R["rt_s2off"]["episodes"]), 6)
print(json.dumps(out, indent=1))
