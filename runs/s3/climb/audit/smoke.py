import json
import sys
import numpy as np
import torch
sys.path.insert(0, ".")
from couch.agent.drill import VERBS, Sight
R = [json.loads(l) for l in open("runs/s3/climb/labels.jsonl")]
z = np.load("runs/s3/climb/audit/feat.npz")
X = z["X"]
pos = [j for j, r in enumerate(R) if r["bridge_verified"]][:2]
neg = [j for j, r in enumerate(R) if r["bridge"] is None][:2]
idx = pos + neg
s = Sight("runs/s3/climb/sight_climb.json", len(idx), VERBS)
P = torch.as_tensor(X[idx], device="cuda")
d = np.zeros(len(idx), bool)
for t in range(3):
    out = s(P, d)
print([(None if o is None else (round(o[0], 3), o[1].round(1).tolist(), VERBS[o[2]], o[3])) for o in out], [R[j]["bridge"] for j in idx])
