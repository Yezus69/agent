import glob, json, sys
import numpy as np
sys.path.insert(0, "runs/s2")
from score_post import episode
from eval_score import fisher_greater
P = np.array([260., 1920.]); GP = 0x008008A9; GPL = 0x0080023C


def leaps(run):
    n = h = 0
    for l in open(run + "/skill.jsonl"):
        e = json.loads(l)
        if e["event"] != "mount": continue
        f = f"{run}/eval_trace/e{e['env']:02d}_{e['ep']:05d}.npz"
        try: t = np.load(f)
        except OSError: continue
        k = e["tick"] - (1 if e["ep"] == 0 else 0); a = t["action"]
        if k + 20 >= len(a) or k < 1: continue
        gp = next((q for q in range(k + 1, k + 9) if a[q] == GP), None)
        n += 1; h += int(gp is not None and any(a[q] == GPL and a[q - 1] != GPL and np.hypot(t["x"][q] - P[0], t["z"][q] - P[1]) < 90 and t["y"][q] - 768 > 30 for q in range(gp, gp + 14)))
    return n, h


out = {}
for arm in ("base", "gate"):
    tot = dict(episodes=0, course=0, eps_pound=0, released=0, stars=0, leaps=0, leap_hits=0, runs=0)
    for run in sorted(glob.glob(f"runs/s2/ab/{arm}_*")):
        R = [episode(f) for f in sorted(glob.glob(run + "/eval_trace/*.npz")) if not bool(np.load(f)["censored"])]
        c = [r for r in R if r["course"]]
        tot["runs"] += 1; tot["episodes"] += len(R); tot["course"] += len(c)
        tot["eps_pound"] += sum(r["pounds_on_post"] > 0 for r in c); tot["released"] += sum(r["released"] for r in c); tot["stars"] += sum(r["star"] for r in c)
        n, h = leaps(run); tot["leaps"] += n; tot["leap_hits"] += h
    out[arm] = tot
b, g = out["base"], out["gate"]
for k in ("stars", "released", "eps_pound"):
    out[f"{k} gate>base p"] = round(fisher_greater(g[k], g["episodes"], b[k], b["episodes"]), 4)
    out[f"{k} base>gate p"] = round(fisher_greater(b[k], b["episodes"], g[k], g["episodes"]), 4)
out["leap hit gate>base p"] = round(fisher_greater(g["leap_hits"], g["leaps"], b["leap_hits"], b["leaps"]), 4)
print(json.dumps(out, indent=1))
