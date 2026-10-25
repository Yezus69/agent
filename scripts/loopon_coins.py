import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch.agent.play import frame_at

OUT = Path("/home/yezus/agent/runs/s5/loopon/v1")


def main():
    audit = json.load(open(OUT / sys.argv[1]))
    key = sys.argv[2]
    raw = json.load(open(OUT / f"events_{key}.json"))
    ups = [e for e in raw if e[4] > e[3]]
    rng = np.random.default_rng(int(sys.argv[3]) if len(sys.argv) > 3 else 0)
    pick = [ups[i] for i in sorted(rng.choice(len(ups), min(40, len(ups)), replace=False))]
    rows = []
    for run, b, t, o, v, r in pick:
        cells = []
        for dt in (-12, -4, 4, 12):
            img, tt = frame_at(run, b, t + dt, slack=4)
            img = np.zeros((240, 320, 3), np.uint8) if img is None else cv2.resize(img, (320, 240))
            hud = cv2.resize(img[4:26, 100:230], (390, 66), interpolation=cv2.INTER_NEAREST)
            cell = np.concatenate([hud, np.zeros((14, 390, 3), np.uint8)], 0)
            cv2.putText(cell, f"{Path(run).parent.name} b{b} t{tt} ({dt:+d})", (2, 77), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
            cells.append(cell)
        lab = np.zeros((80, 120, 3), np.uint8)
        cv2.putText(lab, f"{o}->{v}", (5, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        rows.append(np.concatenate([lab] + cells, 1))
    half = (len(rows) + 1) // 2
    a, c = np.concatenate(rows[:half], 0), np.concatenate(rows[half:], 0)
    c = np.pad(c, ((0, a.shape[0] - c.shape[0]), (0, 0), (0, 0)))
    cv2.imwrite(str(OUT / f"coin_hud_{key}.jpg"), cv2.cvtColor(np.concatenate([a, np.full((a.shape[0], 10, 3), 255, np.uint8), c], 1), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == "__main__":
    main()
