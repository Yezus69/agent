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
    p.add_argument("graph")
    p.add_argument("--out", required=True)
    p.add_argument("--frames", type=int, default=24)
    p.add_argument("--start", type=float, default=0)
    a = p.parse_args()
    g = torch.load(a.graph, weights_only=False, map_location="cpu")
    ks, pt = g["keysrc"], g["keys"]["pt"]
    z = np.load(a.episode)
    ft, note = z["film_tick"], z["film_note"]
    on = np.flatnonzero((note[:, 0] >= 0) & (ft >= a.start * 10))
    on = on[np.linspace(0, len(on) - 1, min(a.frames, len(on))).astype(int)] if len(on) else on
    frames, labels, dots, cache = [], [], [], {}
    for i in on:
        k, t = int(note[i, 0]), int(note[i, 1])
        src = ks["names"][ks["src"][k]]
        if src not in cache:
            cache[src] = np.load(src)
        y = cache[src]
        fi = int(np.searchsorted(y["film_tick"], ks["tick"][k]))
        frames += [decode(z["film_jpg"], z["film_off"], i), decode(y["film_jpg"], y["film_off"], fi)]
        labels += [f"{ft[i] / 10:.0f}s k{k} {'ctrl' if t <= -2 else 'real'}", f"ref {Path(src).stem}:{ks['tick'][k] / 10:.0f}s"]
        dots += [tuple(note[i, 2:4]), tuple(np.nan_to_num(pt[k], nan=-1))]
    sheet(frames, labels, a.out, cols=8, dots=dots)
