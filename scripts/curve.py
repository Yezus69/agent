import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare import episode

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--block", type=int, default=64)
    p.add_argument("--min-ticks", type=int, default=3000)
    a = p.parse_args()
    paths = sorted((Path(a.run) / "eval_trace").glob("e*_*.npz"), key=lambda q: q.stat().st_mtime)
    rows = [r for r in (episode(q) for q in paths if len(np.load(q)["x"]) >= a.min_ticks)]
    for s in range(0, len(rows), a.block):
        b = rows[s:s + a.block]
        c = [r for r in b if r["course"]]
        print(json.dumps({"episodes": f"{s}-{s + len(b)}", "course": len(c), "depth_max_median": round(float(np.median([r["depth_max"] for r in c])), 1) if c else None,
                          "king_min_median": round(float(np.median([r["king_min"] for r in c])), 0) if c else None, "king_below_4000": sum(r["king_min"] < 4000 for r in c), "route_min_median": round(float(np.median([min(r["route_min"], 40000) for r in c])), 0) if c else None, "route_best": round(min([r["route_min"] for r in c], default=40000), 0),
                          "y_max": round(max([r["course_y_max"] for r in c], default=0), 0), "above1100": sum(r["course_y_max"] > 1100 for r in c), "deaths": int(sum(r["deaths"] for r in b))}))
