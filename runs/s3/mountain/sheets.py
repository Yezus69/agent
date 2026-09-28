import json
import sys
from pathlib import Path

import cv2
import numpy as np

D, SRC = Path("runs/s3/mountain"), Path("runs/s3/climb")

if __name__ == "__main__":
    R = [json.loads(l) for l in open(D / "labels.jsonl")]
    rng = np.random.default_rng(0)
    for tag, states in (("kept", ("pos",)), ("rejected", ("rejected",)), ("nofoot", ("mountain_no_foot",))):
        S = [r for r in R if r["state"] in states]
        S = [S[i] for i in sorted(rng.choice(len(S), min(24, len(S)), replace=False))] if S else []
        tiles, meta = [], []
        for r in S:
            f = cv2.imread(str(SRC / "frames" / r["name"]))
            m, ft = r["mountain"], r["foot"]
            cv2.rectangle(f, (int(m[0]), int(m[1])), (int(m[2]), int(m[3])), (255, 0, 255), 1)
            if ft:
                cv2.rectangle(f, (int(ft[0]), int(ft[1])), (int(ft[2]), int(ft[3])), (0, 255, 255), 1)
                cv2.circle(f, (int((ft[0] + ft[2]) / 2), int(ft[3])), 4, (0, 0, 255), -1)
            cv2.putText(f, str(len(tiles)), (3, 234), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            tiles.append(f)
            meta.append({"i": len(meta), "name": r["name"], "mountain": m, "foot": ft, "evidence": r["evidence"], "check": r["check"]})
        while len(tiles) % 6:
            tiles.append(np.zeros((240, 320, 3), np.uint8))
        if tiles:
            cv2.imwrite(str(D / f"sheet_{tag}.png"), np.concatenate([np.concatenate(tiles[k:k + 6], 1) for k in range(0, len(tiles), 6)], 0))
        json.dump(meta, open(D / f"sheet_{tag}.json", "w"), indent=0)
        print(tag, len(S))
