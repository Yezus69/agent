import json, sys, numpy as np
sys.path.insert(0, ".")
from scripts.spot import project
from couch.agent.skill import plane, ground, FPX
from couch.agent.explore import wrap
S = np.array([1550., 1225., 300.])
E = {"screen": [], "plane": []}
for run in ["k11", "k11b", "k12", "k12b", "k14", "k15", "k15b", "k16", "k16b", "k17", "k17b", "k9", "k9b", "k7", "k7b"]:
    import glob
    for f in glob.glob(f"runs/s2/{run}/eval_trace/*.npz"):
        t = np.load(f); a = t["action"]; d = np.hypot(t["x"] - 260, t["z"] - 1920)
        rel = np.flatnonzero((a == 0x20001306) & (d < 250))
        if not len(rel): continue
        for k in range(rel[-1] + 30, min(rel[-1] + 900, len(a)), 3):
            if t["level"][k] != 9 or abs(t["y"][k] - 768) > 20: continue
            cam, foc = t["cam"][k].astype(float), t["focus"][k].astype(float); M = np.array([t["x"][k], t["y"][k], t["z"][k]], float)
            u, v, z = project(cam, foc, S); um, vm, _ = project(cam, foc, M)
            if z <= 0 or not (0 <= u < 320 and 32 <= v < 240): continue
            dist = np.hypot(M[0] - S[0], M[2] - S[2])
            if dist < 150 or dist > 1500: continue
            fw = foc - cam; fw[1] = 0; fw /= np.linalg.norm(fw); r = np.cross(fw, [0, 1, 0])
            dv = S - M; true = np.arctan2(dv @ r, dv @ fw)
            du = u - um; scr = np.arctan2(du, 150.0)
            g, ok = plane(np.array([u, v]), np.radians(7.7), 264.0 - 457.0)
            if ok:
                vec = g - ground(np.array([um, 156.4]), np.radians(7.7), 264.0); pl = np.arctan2(vec[0], vec[1])
                E["plane"].append((np.degrees(abs(wrap(pl - true))), dist))
            E["screen"].append((np.degrees(abs(wrap(scr - true))), dist))
for k, x in E.items():
    x = np.array(x)
    print(k, "n", len(x), "median |err| deg", np.median(x[:, 0]).round(1), "p90", np.percentile(x[:, 0], 90).round(1), "| near(<500):", np.median(x[x[:, 1] < 500, 0]).round(1) if (x[:, 1] < 500).any() else None)
