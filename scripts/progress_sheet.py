import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from frames import Shots, join, label
from ladder import ZONES


def values(run):
    ps = sorted((Path(run) / "progress").glob("p*.npz"))
    out = {}
    for f in ps:
        with np.load(f) as z:
            for k, p in zip(z["tick"], z["p"]):
                out[int(k)] = p
    return out


def main():
    ap = argparse.ArgumentParser(description="evaluation only: the newest captured frames ranked by the agent's progress sense, labelled with the evaluator's zone; lives' paid progress against how far each life got")
    ap.add_argument("run")
    ap.add_argument("--out", required=True)
    ap.add_argument("--minutes", type=float, default=3.0, help="newest game-minutes of frames per body to rank")
    ap.add_argument("--n", type=int, default=20)
    a = ap.parse_args()
    shots, P = Shots(a.run), values(a.run)
    info = join(a.run, shots)
    t, b = shots.idx[:, 0], shots.idx[:, 1]
    p = np.array([P[int(k)][int(i)] if int(k) in P else np.nan for k, i in zip(t, b)])
    new = (t >= t.max() - a.minutes * 600) & np.isfinite(p) & (info["zone"] >= 0)
    J = np.flatnonzero(new)
    J = J[np.argsort(p[J])]
    pick = J[np.linspace(0, len(J) - 1, min(a.n, len(J))).round().astype(int)] if len(J) else J
    tiles = []
    for j in pick:
        im = np.ascontiguousarray(shots.image(j)[..., ::-1])
        strip = np.zeros((44, im.shape[1], 3), np.uint8)
        for k, s in enumerate([f"sense {p[j]:+.3f}"] + label(shots, info, j)[1:]):
            cv2.putText(strip, s, (4, 13 + 14 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(np.concatenate([im, strip], 0))
    if tiles:
        tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 5)
        cv2.imwrite(a.out, np.concatenate([np.concatenate(tiles[i:i + 5], 1) for i in range(0, len(tiles), 5)], 0))
    z = info["zone"][new]
    rank = np.select([z == 0, z == 1, z == 2, z == 3, z >= 4], [0, 1, 2, 3, 4], -1)
    by_zone = {ZONES[k]: round(float(np.median(p[new][z == k])), 3) for k in np.unique(z)}
    rho = float(np.corrcoef(np.argsort(np.argsort(p[new])), np.argsort(np.argsort(rank)))[0, 1]) if new.sum() > 2 else None
    lives = [json.loads(x) for x in open(Path(a.run) / "lives.jsonl")] if (Path(a.run) / "lives.jsonl").exists() else []
    Z = info["zone"]
    deep = {}
    for L in lives:
        k = (b == L["body"]) & (t >= L["start"]) & (t <= L["end"])
        if k.any():
            deep.setdefault(ZONES[int(Z[k].max())] if Z[k].max() >= 0 else "none", []).append(L["paid"])
    print(json.dumps({"frames_ranked": int(new.sum()), "median_sense_by_zone": by_zone, "spearman_sense_vs_zone": round(rho, 3) if rho is not None else None,
                      "lives": len(lives), "paid_by_deepest_zone": {k: {"lives": len(v), "paid_median": round(float(np.median(v)), 3), "paid_max": round(float(np.max(v)), 3)} for k, v in deep.items()},
                      "sheet": [f"{p[j]:+.3f} {ZONES[int(info['zone'][j])]}" for j in pick]}, indent=1))


if __name__ == "__main__":
    main()
