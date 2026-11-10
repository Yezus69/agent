import sys
from pathlib import Path

import cv2
import numpy as np

d = Path(sys.argv[1])
files = sorted((d / "choices").glob("*.png"))
lo, hi = int(sys.argv[3]), int(sys.argv[4])
files = [f for f in files if lo <= int(f.stem) < hi][:int(sys.argv[5]) if len(sys.argv) > 5 else 24]
cols = 2
ims = [cv2.resize(cv2.imread(str(f)), (960, 360)) for f in files]
rows = (len(ims) + cols - 1) // cols
out = np.zeros((rows * 360, cols * 960, 3), np.uint8)
for i, im in enumerate(ims):
    out[(i // cols) * 360:(i // cols + 1) * 360, (i % cols) * 960:(i % cols + 1) * 960] = im
cv2.imwrite(sys.argv[2], out)
