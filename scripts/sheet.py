import sys
from pathlib import Path

import cv2
import numpy as np


def sheet(frames, labels=None, cols=4, scale=1.0):
    n = len(frames)
    h, w = frames[0].shape[:2]
    h2, w2 = int(h * scale), int(w * scale)
    rows = (n + cols - 1) // cols
    out = np.zeros((rows * h2, cols * w2, 3), np.uint8)
    for i, f in enumerate(frames):
        f = cv2.resize(f, (w2, h2), interpolation=cv2.INTER_NEAREST) if scale != 1.0 else f.copy()
        if labels is not None:
            cv2.putText(f, str(labels[i]), (4, h2 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 3)
            cv2.putText(f, str(labels[i]), (4, h2 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
        r, c = divmod(i, cols)
        out[r * h2:(r + 1) * h2, c * w2:(c + 1) * w2] = f
    return out


def save(path, rgb):
    cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


if __name__ == "__main__":
    d = np.load(sys.argv[1])
    lo, hi, step = int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    idx = list(range(lo, min(hi, len(d["frames"])), step))
    save(sys.argv[2], sheet([d["frames"][i] for i in idx], idx, cols=int(sys.argv[6]) if len(sys.argv) > 6 else 4))
