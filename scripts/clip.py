import sys

import cv2
import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from sheet import save, sheet


def frames(path, idx):
    cap, out = cv2.VideoCapture(path), []
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, f = cap.read()
        if not ok:
            break
        out.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    return out


if __name__ == "__main__":
    lo, hi, step = int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    idx = list(range(lo, hi, step))
    fr = frames(sys.argv[1], idx)
    save(sys.argv[2], sheet(fr, None, cols=int(sys.argv[6]) if len(sys.argv) > 6 else 4, scale=float(sys.argv[7]) if len(sys.argv) > 7 else 0.5))
