import argparse
import glob
import json
import os

p = argparse.ArgumentParser()
p.add_argument("out")
p.add_argument("--map", required=True)
p.add_argument("--runs", nargs="+", required=True)
p.add_argument("--frames", type=int, default=800)
p.add_argument("--gpu", default="2")
a = p.parse_args()
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu

import numpy as np

from couch.agent import mapper

cand = []
for r in a.runs:
    for e in sorted(glob.glob(f"{r}/episodes/*.npz")):
        z = np.load(e)
        if not len(z["film_tick"]) or "scene" not in z.files:
            continue
        c = z["scene"] == "course"
        if c.sum() < 20:
            continue
        h = np.array([float(t[1:]) if t.startswith("h") else np.nan for t in z["target"]])
        blind = float((c & np.isnan(h)).mean() / c.mean())
        top = float(np.nanmax(h[c])) if np.isfinite(h[c]).any() else -np.inf
        cand.append((e, blind, top))
by_top = sorted(cand, key=lambda x: -x[2])
by_blind = sorted(cand, key=lambda x: -x[1])
keys, used = [], []
for e, _, _ in [x for pair in zip(by_top, by_blind) for x in pair]:
    if e in used:
        continue
    k = mapper.course(e)
    if not k:
        continue
    keys += k
    used.append(e)
    if len(keys) >= a.frames:
        break
mapper.log("episodes", len(used), "frames", len(keys))
m, info = mapper.extend(mapper.load(a.map), keys)
mapper.save(m, a.out)
json.dump(info | {"episodes": used}, open(a.out + ".json", "w"), indent=1)
