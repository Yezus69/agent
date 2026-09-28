import collections
import glob
import json
import sys

import numpy as np

EVAL_COURSE, EVAL_POST, EVAL_STAR = 9, np.array([260, 768, 1920.0]), np.array([1550, 300.0])
EVAL_POUND_LAND, EVAL_LEDGE_GRAB, EVAL_NPC_DIALOG = 0x0080023C, 0x0800034B, 0x20001306


def rows(path):
    return [json.loads(line) for line in open(path)] if glob.glob(path) else []


def episode(f):
    t = np.load(f)
    c = t["level"] == EVAL_COURSE
    if c.sum() < 50:
        return {"course": False}
    d, y, a = np.hypot(t["x"] - EVAL_POST[0], t["z"] - EVAL_POST[2]), t["y"] - EVAL_POST[1], t["action"]
    land = np.flatnonzero(np.diff((a == EVAL_POUND_LAND).astype(int)) == 1) + 1
    on = [k for k in land if d[k] < 90 and y[k] > 100]
    return {"course": True, "plateau": bool(((y > -60) & (d < 1500) & c).any()), "t300": int((c & (d < 300) & (y > -60)).sum()),
            "ledge": int(((np.diff((a == EVAL_LEDGE_GRAB).astype(int)) == 1) & (d[1:] < 150)).sum()), "ontop": int((c & (d < 80) & (y > 150)).sum()),
            "pounds_on_post": len(on), "sink": sorted(set(int(round((205 - y[k]) / 65)) for k in on)), "released": bool(((a == EVAL_NPC_DIALOG) & (d < 250)).any()),
            "star_d": float(np.hypot(t["x"] - EVAL_STAR[0], t["z"] - EVAL_STAR[1])[c].min()), "gp_near": int(sum(d[k] < 300 for k in land)),
            "deaths": int((np.diff(((t["flags"] & 2) != 0).astype(int)) == 1).sum()), "star": bool(t["stars"].max() > t["stars"][0])}


def goals(run):
    by = collections.defaultdict(list)
    for r in rows(f"{run}/drill.jsonl"):
        try:
            t = np.load(f"{run}/eval_trace/e{r['env']:02d}_{r['ep']:05d}.npz")
        except OSError:
            continue
        k = r["tick"]
        if k < len(t["x"]):
            by[r["src"]].append((r["how"], float(np.hypot(t["x"][k] - EVAL_POST[0], t["z"][k] - EVAL_POST[2])), float(t["y"][k]), int(t["level"][k])))
    return {k: {"n": len(v), "hit": sum(x[0] == "hit" for x in v), "near_post": sum(x[1] < 1500 and x[2] > 600 for x in v), "pit": sum(x[2] < 500 and x[3] == EVAL_COURSE for x in v),
                "not_course": sum(x[3] != EVAL_COURSE for x in v)} for k, v in by.items()}


def score(run):
    c = [r for r in map(episode, sorted(glob.glob(f"{run}/eval_trace/*.npz"))) if r["course"]]
    E = rows(f"{run}/eval_episodes.jsonl")
    ys = np.array([e["course_y_max"] for e in E if e.get("course_y_max") is not None])
    s = {"run": run, "episodes": len(E), "course": len(c), "plateau": sum(r["plateau"] for r in c), "within300": sum(r["t300"] > 0 for r in c), "ledge_grabs": sum(r["ledge"] for r in c),
         "ontop_eps": sum(r["ontop"] > 0 for r in c), "gp_near": sum(r["gp_near"] for r in c), "pounds_on_post": sum(r["pounds_on_post"] for r in c), "eps_with_pound": sum(r["pounds_on_post"] > 0 for r in c),
         "max_sink": max([max(r["sink"]) + 1 for r in c if r["sink"]] or [0]), "released": sum(r["released"] for r in c), "star_within300": sum(r["star_d"] < 300 for r in c),
         "deaths": sum(r["deaths"] for r in c), "course_stars": sum(r["star"] for r in c), "stars_gained": sum(e.get("stars_gained", int(e.get("star", 0))) for e in E),
         "star_events": [ev for e in E for ev in e.get("star_events", [])],
         "y_max": {"med": float(np.median(ys)) if len(ys) else None, "p90": float(np.percentile(ys, 90)) if len(ys) else None, "gt1500": int((ys > 1500).sum()), "gt2500": int((ys > 2500).sum()), "max": float(ys.max()) if len(ys) else None},
         "goals": goals(run)}
    a = [x for x in rows(f"{run}/director.jsonl") if "answer" in x]
    if a:
        s["luna"] = {"answers": len(a), "points": sum(bool((x["answer"] or {}).get("point")) for x in a), "p50": float(np.median([x["secs"] for x in a])), "p90": float(np.percentile([x["secs"] for x in a], 90))}
    return s


if __name__ == "__main__":
    for run in sys.argv[1:]:
        print(json.dumps(score(run)))
