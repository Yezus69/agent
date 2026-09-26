import glob, sys, json, numpy as np
for run in sys.argv[1:]:
    ev = [json.loads(l) for l in open(f"{run}/skill.jsonl")]
    for f in sorted(glob.glob(f"{run}/eval_trace/*.npz")):
        t = np.load(f); a = t["action"]; d = np.hypot(t["x"] - 260, t["z"] - 1920)
        rel = np.flatnonzero((a == 0x20001306) & (d < 250))
        if not len(rel): continue
        name = f.replace("\\", "/").split("/")[-1]; env, ep = int(name[1:3]), int(name[4:9])
        es = [(e["tick"], e["event"], e.get("v", e.get("box", ""))) for e in ev if e["env"] == env and e["ep"] == ep and e["tick"] >= rel[0] - 50]
        ds = np.hypot(t["x"] - 1550, t["z"] - 300)
        print(run.split("/")[-1], name, "release at", rel[0], "len", len(t["x"]), "min d_star after", round(float(ds[rel[0]:].min())), "stars", int(t["stars"].max()), es[:14])
