import glob, json, sys, numpy as np
from collections import Counter, defaultdict
sys.path.insert(0, "runs/s2")
from score_post import episode, POST, GPL
rows = []
for run in sys.argv[1:]:
    ev = defaultdict(list)
    for l in open(run + "/skill.jsonl"):
        e = json.loads(l); ev[(e["env"], e["ep"])].append(e)
    for f in sorted(glob.glob(run + "/eval_trace/*.npz")):
        name = f.replace(chr(92), "/").split("/")[-1]; env, ep = int(name[1:3]), int(name[4:9])
        t = np.load(f)
        if t["censored"]: continue
        r = episode(f)
        if not r["course"]: rows.append({"stage": "no course"}); continue
        c = t["level"] == 9; d = np.hypot(t["x"] - POST[0], t["z"] - POST[2]); y = t["y"] - POST[1]
        near = np.flatnonzero(c & (d < 300) & (y > -60))
        es = ev[(env, ep - (1 if ep > 0 else 0))] + ev[(env, ep)]
        cnt = Counter(e["event"] for e in es if e["event"] != "track")
        a = t["action"]; rel = np.flatnonzero((a == 0x20001306) & (d < 250))
        dead = np.flatnonzero(np.diff(((t["flags"] & 2) != 0).astype(int)) == 1)
        row = {"run": run[-6:], "ep": name, "t300": int(near[0]) if len(near) else None, "left300": 6000 - int(near[0]) if len(near) else None,
               "events": dict(cnt), "pounds": r["pounds_on_post"], "rel": int(rel[0]) if len(rel) else None, "star": r["star"], "deaths": len(dead),
               "deaths_after300": int((dead > near[0]).sum()) if len(near) else None, "gp_near": r["gp_near"]}
        row["stage"] = "star" if r["star"] else "released" if len(rel) else "pounded" if r["pounds_on_post"] else "near" if len(near) else "plateau" if r["plateau"] else "course"
        rows.append(row)
print(Counter(r["stage"] for r in rows))
nr = [r for r in rows if r["stage"] == "near"]
print("near-no-pound:", len(nr), "mount events", Counter(min(r["events"].get("mount", 0), 5) for r in nr), "approach", Counter(min(r["events"].get("approach", 0), 5) for r in nr))
print(" left after first within300 (ticks):", sorted(r["left300"] for r in nr))
print(" deaths after within300:", Counter(min(r["deaths_after300"], 5) for r in nr), " gp_near:", Counter(min(r["gp_near"], 5) for r in nr))
pr = [r for r in rows if r["stage"] == "pounded"]
print("pounded-no-release:", len(pr), [(r["pounds"], r["events"].get("mount", 0), r["left300"]) for r in pr])
rr = [r for r in rows if r["stage"] == "released"]
print("released-no-star:", len(rr), [(r["rel"], {k: v for k, v in r["events"].items() if k.startswith("star")}) for r in rr])
json.dump(rows, open("runs/s2/funnel_rows.json", "w"))
