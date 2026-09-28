import json, sys, time
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, "C:/Users/Asav/source/repos/agent"); sys.path.insert(0, "C:/Users/Asav/source/repos/agent/runs/d1")
from couch.agent.s2 import S2
from couch.agent.director import CHECK, YES, crop
from postpoint import proj, segdist, POST, ROOT
TASK = Path("runs/d1/task_chomp.txt").read_text().strip()
rows = [("far", r) for r in json.load(open("runs/d1/dirnull_strict.json"))] + [("near", r) for r in json.load(open("runs/d1/postpoint.json"))]
s2 = S2(log="runs/d1/verifytest.s2.jsonl")
jobs = []
for kind, r in rows:
    a = r["answer"]
    if not (a and a.get("point")):
        continue
    e = np.load(ROOT / "episodes" / r["ep"]); k = int(np.argmin(np.abs(e["tick"] - r["t"])))
    img = cv2.imdecode(np.frombuffer(bytes(e["jpg"][e["off"][k]:e["off"][k + 1]]), np.uint8), 1)[..., ::-1]
    pt = np.array(a["point"], float) / 2
    tr = np.load(ROOT / "eval_trace" / r["ep"]); t = r["t"]
    cam, foc = tr["cam"][t].astype(float), tr["focus"][t].astype(float)
    b, zb = proj(POST, cam, foc); c, _ = proj(POST + [0, 120, 0], cam, foc)
    real = bool(zb > 0 and 0 < b[0] < 320 and 0 < b[1] < 240 and segdist(pt, b, c) < 20)
    while sum(not j[2].done() for j in jobs) >= 10: time.sleep(0.2)
    jobs.append((kind, real, s2.ask(CHECK.format(target=a.get("target"), task=TASK), [crop(img, pt)], schema=YES, scale=1)))
res = {}
for kind, real, f in jobs:
    a = f.result(300); ok = bool(a and a.get("yes"))
    res.setdefault((kind, real), []).append(ok)
for k, v in sorted(res.items()):
    print(k, "n", len(v), "accepted", sum(v))
print(s2.stats()); s2.close()
