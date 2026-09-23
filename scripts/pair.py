import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from film import decode, sheet

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("episode")
    p.add_argument("routes")
    p.add_argument("--out", required=True)
    p.add_argument("--frames", type=int, default=24)
    p.add_argument("--start", type=float, default=0)
    a = p.parse_args()
    R = torch.load(a.routes, weights_only=False)
    z = np.load(a.episode)
    on = [i for i in np.flatnonzero(z["route"] >= 0) if z["tick"][i] >= a.start * 10][:a.frames]
    frames, labels, cache = [], [], {}
    for i in on:
        k, ptr = int(z["route"][i]), int(z["ptr"][i])
        v, d = R["nodes"][k][ptr]
        src = R["src"][v]
        if src not in cache:
            cache[src] = np.load(src)
        y = cache[src]
        frames += [decode(z["jpg"], z["off"], i), decode(y["jpg"], y["off"], int(d))]
        labels += [f"{z['tick'][i] / 10:.0f}s r{k}:{ptr} {z['sim'][i]:.2f} w{z['why'][i]} p{z['pick'][i]}", f"ref {Path(src).stem}:{d} p{y['pick'][d]}"]
    sheet(frames, labels, a.out, cols=8)
