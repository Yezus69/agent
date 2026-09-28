import json, sys, time
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, "C:/Users/Asav/source/repos/agent"); sys.path.insert(0, "C:/Users/Asav/source/repos/agent/runs/d1")
from couch.agent.s2 import S2
from couch.agent.director import ASK, SCHEMA
from navaudit import ROOT, ground_dir, yaw, ang
from collections import Counter
TASK = Path("C:/Users/Asav/source/repos/agent/runs/d1/task_chomp.txt").read_text().strip()
base = json.loads(Path("C:/Users/Asav/source/repos/agent/runs/d1/navaudit_chomp.json").read_text())
rng = np.random.default_rng(5)
pick = [base[i] for i in rng.choice(len(base), 60, replace=False)]
s2 = S2(log="C:/Users/Asav/source/repos/agent/runs/d1/dirnull.s2.jsonl")
futs = []
for r in pick:
    e = np.load(ROOT / "episodes" / r["ep"]); k = int(np.argmin(np.abs(e["tick"] - r["t"])))
    img = cv2.imdecode(np.frombuffer(bytes(e["jpg"][e["off"][k]:e["off"][k + 1]]), np.uint8), 1)[..., ::-1]
    while sum(not f.done() for f in futs) >= 10: time.sleep(0.2)
    futs.append(s2.ask(ASK.format(task=TASK, notes="", w=640, h=480), [img], schema=SCHEMA))
rows, errs = [], []
for r, f in zip(pick, futs):
    a = f.result(300); rows.append({"ep": r["ep"], "t": r["t"], "answer": a})
    if a and a.get("point"):
        tr = np.load(ROOT / "eval_trace" / r["ep"]); t = r["t"]
        P = np.array([tr["x"][t], tr["y"][t], tr["z"][t]], float)
        q = ground_dir(np.array(a["point"], float) / 2, tr["cam"][t].astype(float), tr["focus"][t].astype(float), P[1])
        errs.append(ang(yaw(q - P), r["ref"]))
Path("C:/Users/Asav/source/repos/agent/runs/d1/dirnull.json").write_text(json.dumps(rows))
pts = [x for x in rows if x["answer"] and x["answer"].get("point")]
print("frames 800+ units from the post:", len(rows), "answered a point:", len(pts), "null:", len(rows) - len(pts))
print("targets:", Counter(str(x["answer"].get("target"))[:28] for x in pts).most_common(10))
e = np.array(errs); print("pointed direction within 45 deg of own route:", round(float((e < np.pi / 4).mean()), 3) if len(e) else None, "n", len(e))
print(s2.stats()); s2.close()
