import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--seeds", default="1,2,3,4")
ap.add_argument("--minutes", type=float, default=5.0)
ap.add_argument("--stop-level", type=int, default=-1)
ap.add_argument("--film", type=int, default=1)
ap.add_argument("--extra", default="")
ap.add_argument("--gpus", type=int, default=3)
a = ap.parse_args()
out, here = Path(a.out), Path(__file__).resolve().parent
seeds = [int(s) for s in a.seeds.split(",")]
procs = []
for i, s in enumerate(seeds):
    d = out / f"s{s}"
    d.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(here / "play.py"), "--out", str(d), "--minutes", str(a.minutes), "--seed", str(s), "--device", f"cuda:{i % a.gpus}", "--gpu", "2", "--stop-level", str(a.stop_level)] + ([] if a.film else ["--no-film"]) + a.extra.split()
    procs.append(subprocess.Popen(cmd, stdout=open(d / "out.txt", "w"), stderr=subprocess.STDOUT))
for p in procs:
    p.wait()
rows = []
for s in seeds:
    d = out / f"s{s}"
    if not (d / "telem.npy").exists():
        print("seed", s, "failed; see", d / "out.txt")
        continue
    te = np.load(d / "telem.npy")
    log = [json.loads(l) for l in open(d / "log.jsonl")]
    opts = [r for r in log if "option" in r]
    lv = {int(k): v for k, v in json.load(open(d / "summary.json"))["first_tick_in_level"].items()}
    g = te[te[:, 1] == 16]
    cells = len(set(zip((g[:, 3] // 400).astype(int).tolist(), (g[:, 5] // 400).astype(int).tolist())))
    rows.append({"seed": s, "ticks": len(te), "castle_tick": lv.get(6), "water_ticks": int((g[:, 4] < -100).sum()), "options": len(opts), "arrived": sum(r["option"] in ("arrived", "under", "bump") for r in opts), "cells400": cells,
                 "hurt": sum(r.get("event") == "hurt" for r in log), "deaths": sum(r.get("event") == "life" for r in log), "levels": sorted(lv)})
    print(json.dumps(rows[-1]))
json.dump(rows, open(out / "batch.json", "w"), indent=1)
