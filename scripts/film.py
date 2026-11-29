import argparse
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def decode(jpg, off, i):
    return np.asarray(Image.open(io.BytesIO(jpg[off[i]:off[i + 1]].tobytes())).convert("RGB"))


def frames(run, body, lo, hi, limit=None):
    sources = {}
    folder = Path(run) / "archive"
    for f in sorted(folder.glob("a*.npz")) + sorted(folder.glob("f*.npz")):
        t0 = int(f.stem[1:])
        if t0 > hi:
            continue
        with np.load(f) as z:
            n, stride, rows = int(z["n"]), int(z["stride"]), len(z["act"])
            if t0 + (rows - 1) * stride < lo:
                continue
            if "body" in z:
                indices = np.flatnonzero(z["body"] == body)
                slots = indices
            elif 0 <= body < n:
                indices = np.arange(rows)
                slots = indices * n + body
            else:
                continue
            for row, slot in zip(indices, slots, strict=True):
                t = t0 + row * stride
                if lo <= t <= hi:
                    sources[t] = (f, slot)
    times = sorted(sources)
    if limit and len(times) > limit:
        times = [times[i] for i in np.linspace(0, len(times) - 1, limit).astype(int)]
    groups = {}
    for t in times:
        f, slot = sources[t]
        groups.setdefault(f, []).append((t, slot))
    out = []
    for f, rows in groups.items():
        with np.load(f) as z:
            jpg, off = z["jpg"], z["off"]
            out.extend((t, decode(jpg, off, slot)) for t, slot in rows)
    return sorted(out, key=lambda item: item[0])


def sheet(shots, path, cols=8):
    h, w = max((f.shape[:2] for _, f in shots), key=lambda size: size[1])
    img = Image.new("RGB", (cols * w, ((len(shots) + cols - 1) // cols) * (h + 14)))
    draw = ImageDraw.Draw(img)
    for i, (t, f) in enumerate(shots):
        x, y = (i % cols) * w, (i // cols) * (h + 14)
        draw.text((x + 2, y + 1), f"{t / 10:.1f}s", fill=(255, 255, 0))
        img.paste(Image.fromarray(f).resize((w, h)), (x, y + 14))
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
    shots = frames(a.run, a.body, a.lo, a.hi, limit=None if a.out.endswith(".gif") else a.frames)
    if not shots:
        p.error("no archived frames in the requested interval")
    if a.out.endswith(".gif"):
        h, w = max((f.shape[:2] for _, f in shots), key=lambda size: size[1])
        ims = [Image.fromarray(f).resize((w * a.scale, h * a.scale), Image.NEAREST) for _, f in shots]
        durations = [100 * (right[0] - left[0]) for left, right in zip(shots, shots[1:])]
        ims[0].save(a.out, save_all=True, append_images=ims[1:], duration=durations + [durations[-1] if durations else 100], loop=0)
    else:
        sheet(shots, a.out)
    print(json.dumps({"run": a.run, "body": a.body, "frames": len(shots), "out": a.out}))
