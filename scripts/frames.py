import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ladder import ZONES, zone
from landings import telemetry


class Shots:
    def __init__(self, run):
        self.run, self.files, rows = Path(run), sorted((Path(run) / "frames").glob("f*.npz")), []
        for k, f in enumerate(self.files):
            with np.load(f) as z:
                n = len(z["tick"])
                rows.append(np.stack([z["tick"], z["body"], np.full(n, k), np.arange(n)], 1))
        self.idx, self.cache = (np.concatenate(rows) if rows else np.zeros((0, 4), np.int64)), {}

    def image(self, j):
        t, b, k, i = self.idx[j]
        if k not in self.cache:
            with np.load(self.files[k]) as z:
                self.cache = {k: (z["jpg"], z["off"])}
        jpg, off = self.cache[k]
        return cv2.imdecode(jpg[off[i]:off[i + 1]], cv2.IMREAD_COLOR)[..., ::-1]


def join(run, shots):
    D = telemetry(run)
    t0 = int(sorted((Path(run) / "telem").glob("t*.npz"))[0].stem[1:])
    r, b = shots.idx[:, 0] - t0, shots.idx[:, 1]
    ok = (r >= 0) & (r < len(D["level"]))
    r = np.clip(r, 0, len(D["level"]) - 1)
    lvl, pos, act, hp = D["level"][r, b], D["pos"][r, b], D["action"][r, b], D["health"][r, b]
    return {"level": lvl, "pos": pos, "action": act, "health": hp, "zone": np.where(ok, zone(lvl, pos, act), -2), "ok": ok}


def label(shots, info, j):
    t, b = shots.idx[j, :2]
    z, (x, y, w) = int(info["zone"][j]), info["pos"][j]
    return [f"body {b} tick {t} level {int(info['level'][j])}", f"{ZONES[z] if z >= 0 else 'no zone'} hp {int(info['health'][j]) >> 8}", f"x {x:.0f} y {y:.0f} z {w:.0f}"]


def sheet(shots, info, J, path, cols=5):
    tiles = []
    for j in J:
        im = np.ascontiguousarray(shots.image(j)[..., ::-1])
        strip = np.zeros((44, im.shape[1], 3), np.uint8)
        for k, s in enumerate(label(shots, info, j)):
            cv2.putText(strip, s, (4, 13 + 14 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(np.concatenate([im, strip], 0))
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % cols)
    cv2.imwrite(str(path), np.concatenate([np.concatenate(tiles[i:i + cols], 1) for i in range(0, len(tiles), cols)], 0))


def main():
    ap = argparse.ArgumentParser(description="evaluation only: captured frames joined to the evaluator's telemetry by tick, and a labelled sheet of a sample")
    ap.add_argument("run")
    ap.add_argument("--sheet", type=int, default=20)
    ap.add_argument("--out", default="")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    shots = Shots(a.run)
    info = join(a.run, shots)
    rng, Z = np.random.default_rng(a.seed), info["zone"]
    per = max(1, a.sheet // max(1, len(np.unique(Z[Z >= -1]))))
    J = [int(j) for z in np.unique(Z[Z >= -1]) for j in rng.permutation(np.flatnonzero(Z == z))[:per]]
    J += [int(j) for j in rng.permutation(np.setdiff1d(np.flatnonzero(info["ok"]), J))[:a.sheet - len(J)]]
    J = sorted(J[:a.sheet], key=lambda j: (Z[j], shots.idx[j, 0]))
    if a.out and J:
        sheet(shots, info, J, a.out)
    print(json.dumps({"frames": len(shots.idx), "files": len(shots.files), "joined": int(info["ok"].sum()), "bodies": int(len(np.unique(shots.idx[:, 1]))) if len(shots.idx) else 0,
                      "ticks": [int(shots.idx[:, 0].min()), int(shots.idx[:, 0].max())] if len(shots.idx) else None,
                      "zones": {(ZONES[z] if z >= 0 else str(z)): int((Z == z).sum()) for z in np.unique(Z)}, "sheet": [" | ".join(label(shots, info, j)) for j in J]}, indent=1))


if __name__ == "__main__":
    main()
