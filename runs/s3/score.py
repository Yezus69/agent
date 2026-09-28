import collections, glob, json, sys
import numpy as np
sys.path.insert(0, "runs/s2")
from score_post import episode, POST


def goals(run):
    rows = [json.loads(l) for l in open(f"{run}/drill.jsonl")] if glob.glob(f"{run}/drill.jsonl") else []
    by = collections.defaultdict(list)
    for r in rows:
        f = f"{run}/eval_trace/e{r['env']:02d}_{r['ep']:05d}.npz"
        try:
            t = np.load(f)
        except OSError:
            continue
        k = r["tick"]
        if k >= len(t["x"]):
            continue
        d = float(np.hypot(t["x"][k] - POST[0], t["z"][k] - POST[2]))
        by[r["src"]].append((r["how"], d, float(t["y"][k]), int(t["level"][k])))
    out = {}
    for k, v in by.items():
        out[k] = {"n": len(v), "hit": sum(x[0] == "hit" for x in v), "near_post": sum(x[1] < 1500 and x[2] > 600 for x in v), "pit": sum(x[2] < 500 and x[3] == 9 for x in v), "not_course": sum(x[3] != 9 for x in v)}
    return out


def main(runs):
    for run in runs:
        R = [episode(f) for f in sorted(glob.glob(f"{run}/eval_trace/*.npz"))]
        c = [r for r in R if r["course"]]
        E = [json.loads(l) for l in open(f"{run}/eval_episodes.jsonl")]
        ys = np.array([e["course_y_max"] for e in E if e.get("course_y_max") is not None])
        s = {"run": run, "episodes": len(E), "course": len(c), "plateau": sum(r["plateau"] for r in c), "within300": sum(r["t300"] > 0 for r in c), "ontop_eps": sum(r["ontop"] > 0 for r in c),
             "gp_near": sum(r["gp_near"] for r in c), "pounds_on_post": sum(r["pounds_on_post"] for r in c), "released": sum(r["released"] for r in c), "deaths": sum(r["deaths"] for r in c),
             "stars_gained": sum(e.get("stars_gained", int(e.get("star", 0))) for e in E), "star_events": [ev for e in E for ev in e.get("star_events", [])],
             "y_max": {"med": float(np.median(ys)) if len(ys) else None, "p90": float(np.percentile(ys, 90)) if len(ys) else None, "gt1500": int((ys > 1500).sum()), "gt2500": int((ys > 2500).sum()), "max": float(ys.max()) if len(ys) else None},
             "goals": goals(run)}
        d = [json.loads(l) for l in open(f"{run}/director.jsonl")] if glob.glob(f"{run}/director.jsonl") else []
        a = [x for x in d if "answer" in x]
        if a:
            s["luna"] = {"answers": len(a), "points": sum(bool((x["answer"] or {}).get("point")) for x in a), "p50": float(np.median([x["secs"] for x in a])), "p90": float(np.percentile([x["secs"] for x in a], 90))}
        print(json.dumps(s))


if __name__ == "__main__":
    main(sys.argv[1:])
