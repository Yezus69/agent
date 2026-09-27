import json, sys
from pathlib import Path
sys.path.insert(0, "runs/s2")
from eval_score import fisher_greater


def rt(name):
    d = Path(f"runs/s2/eval5/{name}") if "/" not in name else Path(name)
    eps = [json.loads(l) for l in open(d / "eval_episodes.jsonl")] if (d / "eval_episodes.jsonl").exists() else []
    r = json.loads((d / "runtime.json").read_text()) if (d / "runtime.json").exists() else {}
    dl = r.get("deadlines", {})
    return {"episodes": len(eps), "course": sum(e["course"] >= 0 for e in eps), "stars": sum(e["star"] for e in eps), "deaths": sum(e["deaths"] for e in eps),
            "late_frac": round(dl["late_decisions"] / max(dl["controller_intervals"], 1), 4) if dl else None, "held_frac": round(dl["held_intervals"] / max(dl["controller_intervals"], 1), 4) if dl else None,
            "frame_to_pad_ms": r.get("frame_to_pad_ms")}


R = {k: rt(k) for k in ("rt_full_a", "rt_full_b", "rt_full_c", "rt_shuffled")}
V3 = {k: rt(f"runs/s2/eval3/{k}") for k in ("rt_full_a", "rt_full_b")}
V4 = {k: rt(f"runs/s2/eval4/{k}") for k in ("rt_full_a", "rt_full_b", "rt_full_c")}
v4 = {k: V4["rt_full_a"][k] + V4["rt_full_b"][k] + V4["rt_full_c"][k] for k in ("episodes", "stars")}
full = {k: R["rt_full_a"][k] + R["rt_full_b"][k] + R["rt_full_c"][k] for k in ("episodes", "course", "stars", "deaths")}
ab = {k: R["rt_full_a"][k] + R["rt_full_b"][k] for k in ("episodes", "stars")}
v3 = {k: V3["rt_full_a"][k] + V3["rt_full_b"][k] for k in ("episodes", "stars")}
out = {"full": full, "arms": R, "v3_same_seeds": v3, "v5_on_v3_seeds": ab, "v4_same_seeds": v4}
out["stars full>shuffled p"] = round(fisher_greater(full["stars"], full["episodes"], R["rt_shuffled"]["stars"], R["rt_shuffled"]["episodes"]), 6)
out["stars v5>v3 same seeds p"] = round(fisher_greater(ab["stars"], ab["episodes"], v3["stars"], v3["episodes"]), 6)
out["stars v5>v4 same seeds p"] = round(fisher_greater(full["stars"], full["episodes"], v4["stars"], v4["episodes"]), 6)
print(json.dumps(out, indent=1))
