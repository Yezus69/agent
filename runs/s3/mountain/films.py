import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, ".")
from couch.agent.film import jpegs
from couch.agent.signals import Eyes
from couch.agent.spot import Spot

D = Path("runs/s3/mountain")
HEADS = ("mountain", "shuffled")

if __name__ == "__main__":
    ref = np.load("runs/s3/climb/films_d1e4off.npz")
    dev = torch.device("cuda")
    eyes = Eyes(dev, (240, 320), batch_size=32)
    heads = {m: Spot(D / f"{m}.pt", dev) for m in HEADS}
    out = {f"{m}_{s}": [] for m in HEADS for s in ("p", "u", "v", "h")}
    t0, eps = time.time(), []
    for ep in dict.fromkeys(ref["ep"].tolist()):
        z = np.load(ep)
        idx = ref["i"][ref["ep"] == ep].tolist()
        for s in range(0, len(idx), 512):
            F = jpegs(z, idx[s:s + 512])
            for b in range(0, len(F), 32):
                pt = eyes(np.ascontiguousarray(F[b:b + 32]))[0]
                for m, h in heads.items():
                    p, base, hg = (x.float().cpu().numpy() for x in h(pt))
                    out[f"{m}_p"] += p.tolist()
                    out[f"{m}_u"] += base[:, 0].tolist()
                    out[f"{m}_v"] += base[:, 1].tolist()
                    out[f"{m}_h"] += hg.tolist()
        print(json.dumps({"ep": ep, "frames": len(out["mountain_p"]), "s": round(time.time() - t0)}), flush=True)
    assert len(out["mountain_p"]) == len(ref["i"])
    np.savez(D / "films_d1e4off.npz", ep=ref["ep"], i=ref["i"], tick=ref["tick"], course=ref["course"], **{k: np.array(v, np.float32) for k, v in out.items()})
