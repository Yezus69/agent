import glob
import io
import json
import sys

import numpy as np
from PIL import Image, ImageDraw

run = sys.argv[1]
out = sys.argv[2]
tel = {}
for f in sorted(glob.glob(run + "/telem/t*.npz")):
    k = int(f.split("/t")[-1][:-4])
    z = np.load(f)
    tel[k] = (z["level"], z["pos"], z["action"])
ks = sorted(tel)
lv = np.concatenate([tel[k][0] for k in ks])
pos = np.concatenate([tel[k][1] for k in ks])
act = np.concatenate([tel[k][2] for k in ks]).astype(np.int64)
dp = np.hypot(pos[..., 0] - 260, pos[..., 2] - 1920)
top = (lv == 9) & (dp < 60) & (pos[..., 1] > 950)
eps = []
for t, b in zip(*np.nonzero(top)):
    if not eps or eps[-1][1] != b or t - eps[-1][0] > 50:
        eps.append((int(t), int(b)))
print(len(eps), "episodes", eps[:10])
frames = {}
for f in sorted(glob.glob(run + "/frames/f*.npz")):
    z = np.load(f)
    for j, (t, b) in enumerate(zip(z["tick"], z["body"])):
        frames[(int(t), int(b))] = (f, j)
rows = []
for t0, b in eps[:6]:
    tiles = []
    for t in range(t0 - 30, t0 + 50):
        if (t, b) in frames:
            f, j = frames[(t, b)]
            z = np.load(f)
            o = z["off"]
            im = Image.open(io.BytesIO(z["jpg"][o[j]:o[j + 1]].tobytes())).convert("RGB").resize((200, 150))
            d = ImageDraw.Draw(im)
            d.text((3, 3), f"b{b} {t - t0:+d} d{dp[t, b]:.0f} y{pos[t, b, 1]:.0f} {hex(act[t, b])}", fill=(255, 255, 0))
            tiles.append(im)
    if tiles:
        row = Image.new("RGB", (200 * len(tiles), 150))
        for k, im in enumerate(tiles):
            row.paste(im, (200 * k, 0))
        rows.append(row)
    seq = [(t - t0, round(float(dp[t, b])), round(float(pos[t, b, 1])), hex(int(act[t, b]))) for t in range(t0 - 8, min(t0 + 30, len(lv))) if t < len(lv)]
    print(json.dumps({"ep": [t0, b], "seq": seq}))
if rows:
    W = max(r.size[0] for r in rows)
    sheet = Image.new("RGB", (W, 150 * len(rows)))
    for k, r in enumerate(rows):
        sheet.paste(r, (0, 150 * k))
    sheet.save(out, quality=85)
    print(out, sheet.size)
