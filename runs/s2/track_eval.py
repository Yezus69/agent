import json, sys, numpy as np, torch
sys.path.insert(0, ".")
from couch.agent.film import jpegs
from couch.agent.signals import Eyes
from couch.agent.skill import Pointer, prototype, centred
from scripts.spot import project
S = np.array([1550., 1225., 300.])
dev = torch.device("cuda"); eyes = Eyes(dev, (240, 320), batch_size=64); ptr = Pointer(workers=1)
hud = torch.zeros(15, 20, dtype=torch.bool); hud[:2] = True; hud[13:, 16:] = True
res = {tau: {"correct": 0, "wrong": 0, "miss": 0, "false": 0, "absent_ok": 0} for tau in (0.5, 0.6, 0.7, 0.8)}
for ep, rel, n in json.load(open("runs/s2/release_films.json")):
    z = np.load(ep); ft = z["film_tick"]; t = np.load(ep.replace("/episodes/", "/eval_trace/"))
    box = None
    for start in range(rel + 150, min(rel + 900, n - 200), 40):
        k0 = int(np.argmin(np.abs(ft - start))); f0 = jpegs(z, [k0])[0]
        box = ptr.one(f0)
        if box is not None and box[3] > 40: break
        box = None
    if box is None: print(ep, "no box"); continue
    idx = list(range(k0, min(k0 + 600, len(ft)), 2))
    F = jpegs(z, idx)
    tok = torch.cat([eyes(np.ascontiguousarray(F[s:s + 64]))[0] for s in range(0, len(F), 64)])
    proto = prototype(tok[0], box)
    for j, i in enumerate(idx):
        tk = min(int(ft[i]), len(t["x"]) - 1)
        u, v, zc = project(t["cam"][tk].astype(float), t["focus"][tk].astype(float), S)
        vis = zc > 0 and 0 <= u < 320 and 32 <= v < 240
        s = (centred(tok[j]) @ proto).view(15, 20).masked_fill(hud.to(dev), -1.0)
        best, med = float(s.max()), float(s.median()); k = int(s.argmax())
        pu, pv = (k % 20 + 0.5) * 16, (k // 20 + 0.5) * 16
        for tau, r in res.items():
            hit = best >= tau and best - med >= 0.3
            if vis:
                if not hit: r["miss"] += 1
                elif np.hypot(pu - u, pv - v) < 24: r["correct"] += 1
                else: r["wrong"] += 1
            else:
                if hit: r["false"] += 1
                else: r["absent_ok"] += 1
    print(ep, "box", [round(x) for x in box], "frames", len(idx), json.dumps(res[0.7]), flush=True)
print(json.dumps(res, indent=0))
