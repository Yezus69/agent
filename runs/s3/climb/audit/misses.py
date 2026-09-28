import json
import sys
import zlib
import cv2
import numpy as np
import torch
sys.path.insert(0, ".")
from couch.agent.signals import Eyes
from couch.agent.spot import Spot
from scripts.film import sheet
D = "runs/s3/climb/"
R = [json.loads(l) for l in open(D + "labels.jsonl")]
heldf = lambda s: zlib.crc32(s.encode()) % 5 == 0 or (s.startswith("runs/d1/e4/off") and int(s.split("/")[-1][1:3]) < 8)
dev = torch.device("cuda")
eyes = Eyes(dev, (240, 320), batch_size=32)
heads = [("bridge", D + "bridge.pt"), ("fenced_track", D + "fenced_track.pt"), ("iron_ball", D + "iron_ball.pt")] + ([("bridge_v3", D + "audit/bridge_v3.pt")] if len(sys.argv) > 1 else [])
tiles, caps, rows = [], [], []
for tag, path in heads:
    m = tag.split("_v3")[0]
    h = Spot(path, dev)
    sel = [r for r in R if r[m + "_verified"] and heldf(r["src"])]
    F = np.stack([cv2.imread(D + "frames/" + r["name"])[..., ::-1] for r in sel])
    p, base, hg = (x.float().cpu().numpy() for x in h(eyes(np.ascontiguousarray(F))[0]))
    for r, f, pp, b, hh in zip(sel, F, p, base, hg):
        g = f.copy()
        x1, y1, x2, y2 = [int(round(v)) for v in r[m]]
        cv2.rectangle(g, (x1, y1), (x2, y2), (0, 255, 0), 1)
        cv2.circle(g, ((x1 + x2) // 2, y2), 4, (0, 255, 0), 2)
        cv2.circle(g, (int(b[0]), int(b[1])), 7, (255, 0, 255), 2)
        tiles.append(g)
        caps.append(f"{tag} p{pp:.2f} {'HIT' if pp >= h.thr else 'MISS'} thr{h.thr}")
        rows.append({"head": tag, "name": r["name"], "p": round(float(pp), 3), "thr": h.thr, "hit": bool(pp >= h.thr), "label_base": [(x1 + x2) / 2, y2], "pred_base": np.round(b, 1).tolist()})
sheet(tiles, caps, D + "audit/held_pos_" + ("v3" if len(sys.argv) > 1 else "v2") + ".png", cols=6)
json.dump(rows, open(D + "audit/held_pos_" + ("v3" if len(sys.argv) > 1 else "v2") + ".json", "w"), indent=0)
print(json.dumps([(r["head"], r["p"], r["hit"]) for r in rows]))
