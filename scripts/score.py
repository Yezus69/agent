import collections
import glob
import json
import sys
from pathlib import Path

import numpy as np

EVAL_COURSE, EVAL_POST, EVAL_STAR = 9, np.array([260, 768, 1920.0]), np.array([1550, 300.0])
EVAL_POUND_LAND, EVAL_LEDGE_GRAB, EVAL_NPC_DIALOG = 0x0080023C, 0x0800034B, 0x20001306


def rows(path):
    return [json.loads(line) for line in open(path)] if glob.glob(path) else []


def episode(f):
    t = np.load(f)
    c = t["level"] == EVAL_COURSE
    if c.sum() < 50 or ("censored" in t.files and bool(t["censored"])):
        return {"course": False}
    d, y, a = np.hypot(t["x"] - EVAL_POST[0], t["z"] - EVAL_POST[2]), t["y"] - EVAL_POST[1], t["action"]
    land = np.flatnonzero(np.diff((a == EVAL_POUND_LAND).astype(int)) == 1) + 1
    on = [k for k in land if d[k] < 90 and y[k] > 100]
    top = tops(t, c)
    return {"course": True, "course_ticks": int(c.sum()), "tops": top, "plateau": bool(((y > -60) & (d < 1500) & c).any()), "t300": int((c & (d < 300) & (y > -60)).sum()),
            "ledge": int(((np.diff((a == EVAL_LEDGE_GRAB).astype(int)) == 1) & (d[1:] < 150)).sum()), "ontop": int((c & (d < 80) & (y > 150)).sum()),
            "pounds_on_post": len(on), "post_ticks": [int(k) for k in on], "sink": sorted(set(int(round((205 - y[k]) / 65)) for k in on)), "released": bool(((a == EVAL_NPC_DIALOG) & (d < 250)).any()),
            "star_d": float(np.hypot(t["x"] - EVAL_STAR[0], t["z"] - EVAL_STAR[1])[c].min()), "gp_near": int(sum(d[k] < 300 for k in land)),
            "deaths": int((np.diff(((t["flags"] & 2) != 0).astype(int)) == 1).sum()), "star": bool(t["stars"].max() > t["stars"][0]),
            "windows": windows(c & (d < 45) & (y > 205) & ((a & 0x800) > 0)), "stand_top": int((c[1:] & (d[1:] < 60) & (y[1:] > 130) & (y[1:] < 230) & ((a[1:] & 0x800) == 0) & ~(c[:-1] & (d[:-1] < 60) & (y[:-1] > 130) & (y[:-1] < 230) & ((a[:-1] & 0x800) == 0))).sum()),
            "to_post": to_post(c, (d < 300) & (y > -60))}


def windows(m):
    return int((m[1:] & ~m[:-1]).sum() + m[0])


def to_post(c, near):
    out = []
    for e in np.flatnonzero(c[1:] & ~c[:-1]) + 1:
        w = np.flatnonzero(near[e:])
        if len(w) and c[e:e + w[0]].all():
            out.append(int(w[0]))
    return out


def tops(t, c):
    air = (t["action"] & 0x800) > 0
    up, down = np.flatnonzero(~air[:-1] & air[1:]) + 1, np.flatnonzero(air[:-1] & ~air[1:]) + 1
    out, group = [], t["action"] & 0x1C0
    for l in down:
        k = up[up < l]
        if not len(k) or l + 3 >= len(air) or not c[l] or air[l + 3] or t["health"][l + 3] < t["health"][k[-1]] or abs(t["y"][l + 3] - t["y"][l]) >= 10 or group[l] > 0x40 or group[l + 3] > 0x40:
            continue
        dy, dh = t["y"][l] - t["y"][k[-1] - 1], np.hypot(t["x"][l] - t["x"][k[-1] - 1], t["z"][l] - t["z"][k[-1] - 1])
        if dy >= 80 and dy / max(dh, 1.0) >= 0.5:
            out.append(int(l))
    return out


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


def top_hits(run, eps, srcs=("s2", "mem")):
    by, goals = collections.defaultdict(list), collections.Counter()
    for r in rows(f"{run}/drill.jsonl"):
        if r["verb"] in ("jump", "pound") and r["src"] in srcs:
            goals[(r["env"], r["ep"])] += 1
            if r["how"] == "hit":
                by[(r["env"], r["ep"])].append((r["tick"], r["tick"] + r["ticks"] + 3))
    per = [(sum(any(a <= l <= b for a, b in by[(e["env"], e["ep"])]) for l in e["tops"]), goals[(e["env"], e["ep"])], e["course_ticks"]) for e in eps]
    return {"hits": sum(p[0] for p in per), "goals": sum(p[1] for p in per), "per_episode": per}


def score(run):
    files = sorted(glob.glob(f"{run}/eval_trace/*.npz"))
    c = [r | {"env": int(Path(f).stem[1:3]), "ep": int(Path(f).stem[4:])} for r, f in zip(map(episode, files), files) if r["course"]]
    E = rows(f"{run}/eval_episodes.jsonl")
    ys = np.array([e["course_y_max"] for e in E if e.get("course_y_max") is not None])
    s = {"run": run, "episodes": len(E), "course": len(c), "plateau": sum(r["plateau"] for r in c), "within300": sum(r["t300"] > 0 for r in c), "ledge_grabs": sum(r["ledge"] for r in c),
         "ontop_eps": sum(r["ontop"] > 0 for r in c), "gp_near": sum(r["gp_near"] for r in c), "pounds_on_post": sum(r["pounds_on_post"] for r in c), "eps_with_pound": sum(r["pounds_on_post"] > 0 for r in c),
         "max_sink": max([max(r["sink"]) + 1 for r in c if r["sink"]] or [0]), "released": sum(r["released"] for r in c), "star_within300": sum(r["star_d"] < 300 for r in c),
         "course_hours": round(sum(r["course_ticks"] for r in c) / 36000, 3), "tops": sum(len(r["tops"]) for r in c), "top_hits": top_hits(run, c), "top_hits_all": top_hits(run, c, ("s2", "mem", "self", "sight"))["hits"],
         "deaths": sum(r["deaths"] for r in c), "windows": sum(r["windows"] for r in c), "stand_top": sum(r["stand_top"] for r in c),
         "near_ticks_per_course_ep": round(sum(r["t300"] for r in c) / max(len(c), 1), 1), "to_post_med": float(np.median([x for r in c for x in r["to_post"]])) if any(r["to_post"] for r in c) else None, "course_stars": sum(r["star"] for r in c), "stars_gained": sum(e.get("stars_gained", int(e.get("star", 0))) for e in E),
         "star_events": [ev for e in E for ev in e.get("star_events", [])],
         "y_max": {"med": float(np.median(ys)) if len(ys) else None, "p90": float(np.percentile(ys, 90)) if len(ys) else None, "gt1500": int((ys > 1500).sum()), "gt2500": int((ys > 2500).sum()), "max": float(ys.max()) if len(ys) else None},
         "goals": goals(run)}
    a = [x for x in rows(f"{run}/director.jsonl") if "answer" in x]
    if a:
        s["luna"] = {"answers": len(a), "points": sum(bool((x["answer"] or {}).get("point")) for x in a), "p50": float(np.median([x["secs"] for x in a])), "p90": float(np.percentile([x["secs"] for x in a], 90))}
    return s


def look(run, out=None, k=8, seed=0):
    import cv2
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from couch.agent.film import jpegs
    files = sorted(glob.glob(f"{run}/eval_trace/*.npz"))
    eps = [r | {"env": int(Path(f).stem[1:3]), "ep": int(Path(f).stem[4:])} for r, f in zip(map(episode, files), files) if r["course"]]
    goals = collections.defaultdict(list)
    for r in rows(f"{run}/drill.jsonl"):
        if r["verb"] in ("jump", "pound") and r["src"] in ("s2", "mem", "sight"):
            goals[(r["env"], r["ep"])].append(r)
    ev = []
    for e in eps:
        g = goals[(e["env"], e["ep"])]
        ev += [("top hit", e["env"], e["ep"], l) for l in e["tops"] if any(r["how"] == "hit" and r["tick"] <= l <= r["tick"] + r["ticks"] + 3 for r in g if r["src"] != "sight")]
        ev += [("post pound", e["env"], e["ep"], t) for t in e["post_ticks"]]
    acts = [("act " + r["src"] + " " + r["how"], r["env"], r["ep"], r["tick"] + r["ticks"]) for e in eps for r in goals[(e["env"], e["ep"])]]
    rng = np.random.default_rng(seed)
    ev += [acts[j] for j in rng.permutation(len(acts))[:k]]
    tiles = []
    for name, env, ep, t in ev:
        f = Path(run) / "episodes" / f"e{env:02d}_{ep:05d}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        ticks = z["film_tick"]
        idx = [int(np.searchsorted(ticks, t + d)) for d in (-15, -5, 0, 5)]
        if not len(ticks) or max(idx) >= len(ticks):
            continue
        fr = [np.ascontiguousarray(x) for x in jpegs(z, idx)]
        for x in fr:
            cv2.putText(x, f"{name} e{env} ep{ep} t{t}", (2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
        tiles.append(np.concatenate(fr, 1))
    if tiles:
        cv2.imwrite(str(out or Path(run) / "look.png"), np.concatenate(tiles, 0)[..., ::-1])
    return {"events": len(ev), "shown": len(tiles)}


def compare(a, b, n=2000, seed=0):
    from scipy.stats import fisher_exact
    A, B = score(a), score(b)
    pa, pb = np.array(A["top_hits"]["per_episode"] or np.zeros((0, 3))), np.array(B["top_hits"]["per_episode"] or np.zeros((0, 3)))
    rate = lambda x: x[:, 0].sum() / max(x[:, 1].sum(), 1)
    rng, ratios, diffs = np.random.default_rng(seed), [], []
    for _ in range(n):
        x, y = pa[rng.integers(len(pa), size=len(pa))], pb[rng.integers(len(pb), size=len(pb))]
        diffs.append(rate(x) - rate(y))
        if rate(y) > 0:
            ratios.append(rate(x) / rate(y))
    ci = lambda v: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)] if v else None
    table = [[A["eps_with_pound"], A["course"] - A["eps_with_pound"]], [B["eps_with_pound"], B["course"] - B["eps_with_pound"]]]
    return {"a": a, "b": b, "top_rate": [round(rate(pa), 4), round(rate(pb), 4)], "top_hits": [A["top_hits"]["hits"], B["top_hits"]["hits"]], "s2_act_goals": [A["top_hits"]["goals"], B["top_hits"]["goals"]],
            "ratio_ci": ci(ratios), "diff_ci": ci(diffs), "pound_eps": [A["eps_with_pound"], B["eps_with_pound"]], "course_eps": [A["course"], B["course"]],
            "fisher_greater_p": round(float(fisher_exact(table, alternative="greater")[1]), 4), "stars": [A["stars_gained"], B["stars_gained"]]}


if __name__ == "__main__":
    if sys.argv[1] == "--compare":
        print(json.dumps(compare(sys.argv[2], sys.argv[3])))
    elif sys.argv[1] == "--look":
        print(json.dumps({run: look(run) for run in sys.argv[2:]}))
    else:
        for run in sys.argv[1:]:
            print(json.dumps(score(run)))
