import argparse
import glob
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def decode(jpg, off, i):
    return np.asarray(Image.open(io.BytesIO(jpg[off[i]:off[i + 1]].tobytes())).convert("RGB"))


def frames(run, body, lo, hi):
    out = []
    for f in sorted(glob.glob(str(Path(run) / "archive" / "a*.npz"))):
        t0 = int(Path(f).stem[1:])
        with np.load(f) as z:
            n, stride = int(z["n"]), int(z["stride"])
            rows = len(z["act"])
            if t0 + rows * stride < lo or t0 > hi:
                continue
            jpg, off = z["jpg"], z["off"]
            for r in range(rows):
                t = t0 + r * stride
                if lo <= t <= hi:
                    out.append((t, decode(jpg, off, r * n + body)))
    return out


def sheet(shots, path, cols=8):
    h, w = shots[0][1].shape[:2]
    img = Image.new("RGB", (cols * w, ((len(shots) + cols - 1) // cols) * (h + 14)))
    draw = ImageDraw.Draw(img)
    for i, (t, f) in enumerate(shots):
        x, y = (i % cols) * w, (i // cols) * (h + 14)
        draw.text((x + 2, y + 1), f"{t / 10:.0f}s", fill=(255, 255, 0))
        img.paste(Image.fromarray(f), (x, y + 14))
    img.save(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="contact sheet (.png/.jpg) or animation (.gif) of one body's archived frames")
    p.add_argument("run")
    p.add_argument("--body", type=int, required=True)
    p.add_argument("--from", dest="lo", type=int, default=0, help="first tick")
    p.add_argument("--to", dest="hi", type=int, default=10 ** 12, help="last tick")
    p.add_argument("--frames", type=int, default=64)
    p.add_argument("--scale", type=int, default=2)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    shots = frames(a.run, a.body, a.lo, a.hi)
    if not shots:
        p.error("no archived frames in the requested interval")
    if a.out.endswith(".gif"):
        ims = [Image.fromarray(f).resize((f.shape[1] * a.scale, f.shape[0] * a.scale), Image.NEAREST) for _, f in shots]
        durations = [100 * (right[0] - left[0]) for left, right in zip(shots, shots[1:])]
        ims[0].save(a.out, save_all=True, append_images=ims[1:], duration=durations + [durations[-1] if durations else 100], loop=0)
    else:
        idx = np.linspace(0, len(shots) - 1, min(a.frames, len(shots))).astype(int)
        sheet([shots[i] for i in idx], a.out)
    print(json.dumps({"run": a.run, "body": a.body, "frames": len(shots), "out": a.out}))
