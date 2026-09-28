import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, ".")
from couch.agent.film import jpegs
from couch.agent.hud import Reader
from couch.agent.signals import Eyes
from couch.agent.spot import Spot

if __name__ == "__main__":
    head_path, out = sys.argv[1], sys.argv[2]
    m = "bridge"
    dev = torch.device("cuda")
    eyes, reader, h = Eyes(dev, (240, 320), batch_size=32), Reader("runs/t1/hud/reader.pt"), Spot(head_path, dev)
    o = {k: [] for k in ["ep", "i", "tick", "course", f"{m}_p", f"{m}_u", f"{m}_v", f"{m}_h"]}
    for ep in sorted(Path("runs/d1/e4/off").glob("episodes/e0[0-7]_*.npz")):
        z = np.load(ep)
        ft = z["film_tick"]
        for s in range(0, len(ft), 512):
            idx = list(range(s, min(s + 512, len(ft))))
            F = jpegs(z, idx)
            o["course"] += np.asarray(reader(F)["course"], bool).tolist()
            for b in range(0, len(F), 32):
                p, base, hg = (x.float().cpu().numpy() for x in h(eyes(np.ascontiguousarray(F[b:b + 32]))[0]))
                o[f"{m}_p"] += p.tolist()
                o[f"{m}_u"] += base[:, 0].tolist()
                o[f"{m}_v"] += base[:, 1].tolist()
                o[f"{m}_h"] += hg.tolist()
            o["ep"] += [ep.as_posix()] * len(idx)
            o["i"] += idx
            o["tick"] += ft[idx].tolist()
    np.savez(out, **{k: np.array(v) for k, v in o.items()})
    p, c = np.array(o[f"{m}_p"]), np.array(o["course"])
    print(json.dumps({"frames": len(p), "thr": h.thr, "per_1000_course": round(1000 * float((p[c] >= h.thr).mean()), 1), "per_1000_not_course": round(1000 * float((p[~c] >= h.thr).mean()), 1)}))
