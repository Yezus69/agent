import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, ".")
from couch.agent.film import jpegs
from couch.agent.hud import Reader
from couch.agent.signals import Eyes
from couch.agent.spot import Spot

D = Path("runs/s3/climb")
M = ("bridge", "fenced_track", "iron_ball")

if __name__ == "__main__":
    run = sys.argv[1] if len(sys.argv) > 1 else "runs/d1/e4/off"
    dev = torch.device("cuda")
    eyes, reader = Eyes(dev, (240, 320), batch_size=32), Reader("runs/t1/hud/reader.pt")
    heads = {m: Spot(D / f"{m}.pt", dev) for m in M}
    out = {k: [] for k in ["ep", "i", "tick", "course"] + [f"{m}_{s}" for m in M for s in ("p", "u", "v", "h")]}
    t0 = time.time()
    for ep in sorted(Path(run).glob("episodes/e0[0-7]_*.npz")):
        z = np.load(ep)
        ft = z["film_tick"]
        for s in range(0, len(ft), 512):
            idx = list(range(s, min(s + 512, len(ft))))
            F = jpegs(z, idx)
            course = np.asarray(reader(F)["course"], bool)
            for b in range(0, len(F), 32):
                pt = eyes(np.ascontiguousarray(F[b:b + 32]))[0]
                for m, h in heads.items():
                    p, base, hg = (x.float().cpu().numpy() for x in h(pt))
                    out[f"{m}_p"] += p.tolist()
                    out[f"{m}_u"] += base[:, 0].tolist()
                    out[f"{m}_v"] += base[:, 1].tolist()
                    out[f"{m}_h"] += hg.tolist()
            out["ep"] += [ep.as_posix()] * len(idx)
            out["i"] += idx
            out["tick"] += ft[idx].tolist()
            out["course"] += course.tolist()
        print(json.dumps({"ep": ep.as_posix(), "frames": len(out["i"]), "s": round(time.time() - t0)}), flush=True)
    np.savez(D / "films_d1e4off.npz", **{k: np.array(v) for k, v in out.items()})
