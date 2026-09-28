import sys

import numpy as np
from PIL import Image

sys.path.insert(0, ".")
sys.path.insert(0, "runs/s3/s2prec")
from sheets import draw
from scripts.film import sheet

z = np.load(sys.argv[1])
a = {k: z[k] for k in z.files if k != "frames"}
ids = [int(x) for x in sys.argv[3].split(",")]
tiles, labs = [], []
for i in ids:
    r = {k: a[k][i] for k in a}
    f = z["frames"][i]
    cx = r["point"][0] if np.isfinite(r["point"][0]) and len(sys.argv) < 5 else r["pu"]
    cy = r["point"][1] if np.isfinite(r["point"][1]) and len(sys.argv) < 5 else r["pv"]
    x0, y0 = int(np.clip(cx - 53, 0, 320 - 107)), int(np.clip(cy - 40, 0, 240 - 80))
    for img, tag in ((f, "raw"), (draw(f, r), "ovl")):
        c = np.asarray(Image.fromarray(img[y0:y0 + 80, x0:x0 + 107]).resize((321, 240), Image.NEAREST))
        tiles.append(c)
        labs.append(f"#{i} {tag}")
sheet(tiles, labs, sys.argv[2], cols=4)
