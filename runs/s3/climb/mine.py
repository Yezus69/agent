import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, ".")
from couch.agent.film import jpegs
from couch.agent.hud import Reader
from couch.agent.signals import Eyes
from couch.agent.spot import Spot

D = Path("runs/s3/climb")
M = ("bridge", "fenced_track", "iron_ball")
RUNS = ["runs/s3/dev1", "runs/s3/dev2", "runs/s3/dev3", "runs/s3/dev4", "runs/b2/p1", "runs/d1/e4/off"]

if __name__ == "__main__":
    cap, every = 600, 3
    dev = torch.device("cuda")
    eyes, reader = Eyes(dev, (240, 320), batch_size=32), Reader("runs/t1/hud/reader.pt")
    heads = {m: Spot(D / f"{m}.pt", dev) for m in M}
    found = {m: [] for m in M}
    for r in RUNS:
        for ep in sorted(Path(r).glob("episodes/*.npz")):
            if r.endswith("off") and int(ep.stem[1:3]) < 8:
                continue
            z = np.load(ep)
            idx = list(range(0, len(z["tick"]), every))
            if not idx:
                continue
            F = jpegs(z, idx, film=False)
            net = ~np.asarray(reader(F)["course"], bool)
            for b in range(0, len(F), 32):
                pt = eyes(np.ascontiguousarray(F[b:b + 32]))[0]
                for m, h in heads.items():
                    p = h(pt)[0].float().cpu().numpy()
                    found[m] += [(ep.as_posix(), idx[b + j], float(p[j])) for j in range(len(p)) if net[b + j] and p[j] >= h.thr / 2]
        print(json.dumps({"run": r, **{m: len(v) for m, v in found.items()}}), flush=True)
    rng = np.random.default_rng(0)
    out = {}
    (D / "hard").mkdir(exist_ok=True)
    for m, v in found.items():
        pick = [v[i] for i in rng.permutation(len(v))[:cap]]
        out[m] = []
        for k, (ep, i, p) in enumerate(pick):
            f = jpegs(np.load(ep), [i], film=False)[0]
            n = (D / "hard" / f"{m}_{k:04d}.jpg").as_posix()
            cv2.imwrite(n, f[..., ::-1])
            out[m].append(n)
    json.dump(out, open(D / "hard.json", "w"))
    json.dump({m: [[e, i, round(p, 3)] for e, i, p in v] for m, v in found.items()}, open(D / "hard_found.json", "w"))
