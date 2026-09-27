import json, sys, zlib
import numpy as np, torch
sys.path.insert(0, "scripts"); sys.path.insert(0, ".")
from spot import rows, load, encode, evaluate
from couch.agent.signals import Eyes
from couch.agent.spot import Spot
KEY = "codex:the yellow Power Star (a big five-pointed star with eyes; not a coin, not the star icon of the counter at the top of the screen)|"
by = {}
for lab in ("runs/s2/spot/star_labels2.json",):
    for ep, rs in rows(lab, KEY if KEY in json.load(open(lab)) else None, "star").items():
        by.setdefault(ep, []).extend(rs)
F, B, E, I = load(by)
held = np.flatnonzero([zlib.crc32(e.encode()) % 5 == 0 for e in E])
dev = torch.device("cuda"); X = encode(Eyes(dev, (240, 320), batch_size=64), F[held])
for name in sys.argv[1:]:
    r = evaluate(Spot(name, dev), X, [B[i] for i in held], [E[i] for i in held], [I[i] for i in held], dev, "star")
    print(name, json.dumps({k: r[k] for k in ("frames", "positives", "ap", "f1", "thr", "err_vs_luna_px")}))
