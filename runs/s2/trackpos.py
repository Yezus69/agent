import json, sys, numpy as np
run, env, ep = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
t = np.load(f"{run}/eval_trace/e{env:02d}_{ep:05d}.npz"); off = 1 if ep == 0 else 0
for l in open(f"{run}/skill.jsonl"):
    e = json.loads(l)
    if e["env"] != env or e["ep"] != ep or e["event"] not in ("track", "star_jump", "pointed", "star"): continue
    k = min(e["tick"] - off, len(t["x"]) - 1)
    x, y, z = t["x"][k], t["y"][k] - 768, t["z"][k]
    extra = {kk: v for kk, v in e.items() if kk in ("seen", "v", "du", "stick", "a", "box")}
    print(e["tick"], e["event"][:5], extra, f"pos ({x:.0f},{z:.0f}) y{y:.0f} d{np.hypot(x - 1550, z - 300):.0f} f{t['fvel'][k]:.0f}")
