import argparse
import json
import os
from pathlib import Path

import numpy as np


def reviews(dirs):
    seen, out = set(), []
    for d in dirs:
        for p in sorted(Path(d).glob("c*.npz")):
            if p.stat().st_ino in seen:
                continue
            side = p.with_name("r" + p.name[1:])
            with np.load(p) as z:
                if "xs" not in z.files:
                    continue
                part = {k: z[k] for k in ("ts", "rs") if k in z.files}
            if "rs" not in part and side.exists():
                with np.load(side) as z:
                    part = {k: z[k] for k in ("ts", "rs")}
            if "rs" in part:
                seen.add(p.stat().st_ino)
                rs = part["rs"][np.argsort(part["ts"], kind="stable")].astype(np.float64)
                out.append({"path": str(p), "side": str(side) if side.exists() else None, "rise": float(rs.max() - rs[0]), "top": float(rs.max()), "dir": str(d)})
    return out


def main():
    ap = argparse.ArgumentParser(description="a sense boot pool: the parent's newest review chunks plus the reviews whose thinker ratings rise most inside the life (Judged.frontier's rule); no network")
    ap.add_argument("--pools", required=True, help="comma-separated judged directories; the first is the parent's own (its newest chunks are kept)")
    ap.add_argument("--newest", type=int, default=200)
    ap.add_argument("--front", type=int, default=32)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pools = a.pools.split(",")
    revs = reviews(pools)
    own = [i for i, r in enumerate(revs) if r["dir"] == pools[0]]
    newest = own[-a.newest:]
    front = sorted(range(len(revs)), key=lambda i: -revs[i]["rise"])[:a.front]
    keep = [i for i in front if i not in set(newest)] + newest
    for k, i in enumerate(keep):
        os.link(revs[i]["path"], out / f"c{k:04d}.npz")
        if revs[i]["side"]:
            os.link(revs[i]["side"], out / f"r{k:04d}.npz")
    info = {"pools": pools, "reviews": len(revs), "kept": len(keep), "front_outside_newest": len([i for i in front if i not in set(newest)]),
            "front": [[revs[i]["path"], round(revs[i]["rise"], 1), round(revs[i]["top"], 1)] for i in front], "newest_from": [revs[newest[0]]["path"], revs[newest[-1]]["path"]] if newest else None,
            "rise_median": round(float(np.median([r["rise"] for r in revs])), 1)}
    json.dump(info, open(out / "selection.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in info.items() if k != "front"}))
    print(json.dumps(info["front"][:16]))


if __name__ == "__main__":
    main()
