import json, sys, numpy as np
from pathlib import Path
P = np.array([260., 1920.]); GP = 0x008008A9; GPL = 0x0080023C
R = []
for run in sys.argv[1:]:
    for l in open(f"{run}/skill.jsonl"):
        e = json.loads(l)
        if e["event"] != "mount": continue
        f = Path(f"{run}/eval_trace/e{e['env']:02d}_{e['ep']:05d}.npz")
        if not f.exists(): continue
        t = np.load(f); k = e["tick"] - (1 if e["ep"] == 0 else 0)
        if k + 20 >= len(t["x"]) or k < 3: continue
        d0 = np.hypot(t["x"][k] - P[0], t["z"][k] - P[1])
        if abs(t["y"][k] - 768) > 40: continue
        a = t["action"]
        gp = next((j for j in range(k + 1, k + 8) if a[j] == GP), None)
        hit = gp is not None and any(a[j] == GPL and a[j - 1] != GPL and np.hypot(t["x"][j] - P[0], t["z"][j] - P[1]) < 90 and t["y"][j] - 768 > 30 for j in range(gp, gp + 12))
        v = np.array([t["x"][k] - t["x"][k - 1], t["z"][k] - t["z"][k - 1]]); sp = float(np.linalg.norm(v))
        to = P - np.array([t["x"][k], t["z"][k]])
        herr = float(np.degrees(np.arctan2(v[0] * to[1] - v[1] * to[0], v @ to))) if sp > 3 else np.nan
        fy = t["face_yaw"][k] / 65536 * 2 * np.pi
        ferr = float(np.degrees(np.arctan2(np.sin(fy) * to[1] - np.cos(fy) * to[0], np.sin(fy) * to[0] + np.cos(fy) * to[1])))
        R.append(dict(hit=hit, gp=gp is not None, d0=d0, est=e["dist"], sp_est=e["speed"], sp=sp, blocked=e["blocked"], herr=herr, ferr=ferr))
print("mounts", len(R), "with GP", sum(r["gp"] for r in R), "hits", sum(r["hit"] for r in R))
def show(name, key, bins):
    x = np.array([r[key] for r in R]); h = np.array([r["hit"] for r in R])
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (x >= lo) & (x < hi)
        if m.sum(): print(f"  {name} [{lo},{hi}): n={m.sum():4d} hit={h[m].mean():.2f}")
show("true dist", "d0", [0, 80, 120, 160, 200, 250, 300, 400, 3000])
show("true speed/tick", "sp", [0, 5, 20, 40, 60, 80, 100, 200])
show("|face err| deg", "ferr", [-180, -30, -15, -7, 0, 7, 15, 30, 181])
b = np.array([r["blocked"] for r in R]); h = np.array([r["hit"] for r in R]); print("  blocked", b.sum(), h[b].mean() if b.sum() else 0, "not", (~b).sum(), h[~b].mean())
est = np.array([r["est"] for r in R]); d0 = np.array([r["d0"] for r in R]); print("  est-true dist pct", np.percentile(est - d0, [10, 25, 50, 75, 90]).round(0))
fe = np.abs(np.array([r["ferr"] for r in R])); print("  |face err| pct", np.percentile(fe, [25, 50, 75, 90]).round(1))
sp = np.array([r["sp"] for r in R]); fe = np.array([r["ferr"] for r in R])
for c, m in [("sp>=80", sp >= 80), ("sp>=80 & |fe|<15", (sp >= 80) & (np.abs(fe) < 15)), ("sp>=60 & |fe|<15", (sp >= 60) & (np.abs(fe) < 15)), ("d 200-300", (d0 >= 200) & (d0 < 300)),
             ("d 200-300 & sp>=80", (d0 >= 200) & (d0 < 300) & (sp >= 80)), ("d 200-300 & |fe|<15", (d0 >= 200) & (d0 < 300) & (np.abs(fe) < 15)), ("d<200 & |fe|<15", (d0 < 200) & (np.abs(fe) < 15)), ("d<200 & sp<40", (d0 < 200) & (sp < 40))]:
    print(f"  {c}: n={m.sum()} hit={h[m].mean():.2f}")
m = (d0 >= 200) & (d0 < 300)
print("  d 200-300 speeds", np.percentile(sp[m], [10, 50, 90]).round(0), "face err", np.percentile(np.abs(fe[m]), [25, 50, 75]).round(0))
m = (d0 < 200)
print("  d<200 speeds", np.percentile(sp[m], [10, 50, 90]).round(0), "face err", np.percentile(np.abs(fe[m]), [25, 50, 75]).round(0))
