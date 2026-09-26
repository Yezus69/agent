import json, sys, numpy as np
from pathlib import Path
POST = np.array([260, 768, 1920.0]); GPL, LEDGE = 0x0080023C, 0x0800034B
run = sys.argv[1]; verbose = len(sys.argv) > 2
ev = [json.loads(l) for l in open(f"{run}/skill.jsonl")]
S = {"mounts": 0, "traced": 0, "true_d_at_mount": [], "ledge": 0, "ontop": 0, "pounds_on_post": 0, "gp_ground": 0}
for e in ev:
    if e["event"] != "mount": continue
    S["mounts"] += 1
    f = Path(f"{run}/eval_trace/e{e['env']:02d}_{e['ep']:05d}.npz")
    if not f.exists(): continue
    t = np.load(f); k = e["tick"]
    if k + 70 >= len(t["x"]): continue
    S["traced"] += 1
    d = np.hypot(t["x"] - POST[0], t["z"] - POST[2]); y = t["y"] - POST[1]; a = t["action"]
    S["true_d_at_mount"].append(float(d[k]))
    w = slice(k, k + 70)
    led = (a[w] == LEDGE).any(); top = ((d[w] < 85) & (y[w] > 150)).any()
    gl = [j for j in range(k, k + 70) if a[j] == GPL and a[j - 1] != GPL]
    on = [j for j in gl if d[j] < 90 and y[j] > 100]
    S["ledge"] += int(led); S["ontop"] += int(top); S["pounds_on_post"] += len(on); S["gp_ground"] += len(gl) - len(on)
    if verbose:
        print(f"env{e['env']} ep{e['ep']} t{k} est{e['dist']} true{d[k]:.0f} led{int(led)} top{int(top)} pounds{len(on)}/{len(gl)} | " + " ".join(f"{a[j] & 0x1FF:03x}:{d[j]:.0f}/{y[j]:.0f}" for j in range(k, k + 24)))
S["true_d_at_mount"] = np.percentile(S["true_d_at_mount"], [10, 50, 90]).round(0).tolist() if S["true_d_at_mount"] else None
print(json.dumps(S))
