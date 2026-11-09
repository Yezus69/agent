import io
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from climb_read import SUMMIT, telemetry


def frame(run, t, b):
    for f in sorted(Path(run).glob("archive/a*.npz")):
        t0 = int(f.stem[1:])
        with np.load(f) as z:
            n, k = int(z["n"]), len(z["act"])
            if t0 <= t < t0 + k:
                off, i = z["off"], (t - t0) * n + b
                return np.asarray(Image.open(io.BytesIO(z["jpg"][off[i]:off[i + 1]].tobytes())).convert("RGB"))
    return None


def main(run, out, k=24, gap=300):
    D = telemetry(run)
    lv, pos = D["level"], D["pos"]
    y = np.where((lv == 9) & (np.abs(pos[..., 0]) + np.abs(pos[..., 2]) > 0), pos[..., 1], -1e9)
    T, B = y.shape
    picks = []
    for b in range(B):
        order = np.argsort(-y[:, b])
        for t in order[:2000]:
            if y[t, b] < -1e8:
                break
            if all(abs(int(t) - u) > gap for u, c in picks if c == b):
                picks.append((int(t), b))
            if sum(1 for _, c in picks if c == b) >= 3:
                break
    picks = sorted(picks, key=lambda p: -y[p])[:k]
    imgs = [(frame(run, t, b), f"b{b} t{t} y{int(y[t, b])} d{int(np.linalg.norm(pos[t, b] - SUMMIT))}") for t, b in picks]
    imgs = [(f, s) for f, s in imgs if f is not None]
    if not imgs:
        print("no frames")
        return
    h, w = imgs[0][0].shape[:2]
    s = 2 if w < 200 else 1
    cols = 6
    sheet = Image.new("RGB", (cols * w * s, ((len(imgs) + cols - 1) // cols) * (h * s + 14)))
    d = ImageDraw.Draw(sheet)
    for i, (f, lab) in enumerate(imgs):
        x0, y0 = (i % cols) * w * s, (i // cols) * (h * s + 14)
        sheet.paste(Image.fromarray(f).resize((w * s, h * s)), (x0, y0 + 14))
        d.text((x0 + 2, y0 + 1), lab, fill=(255, 255, 0))
    sheet.save(out)
    print(out, len(imgs))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
