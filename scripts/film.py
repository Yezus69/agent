import argparse
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def sheet(frames, labels, path, cols=8, dots=None):
    h, w = frames[0].shape[:2]
    rows = (len(frames) + cols - 1) // cols
    img = Image.new("RGB", (cols * w, rows * (h + 14)))
    draw = ImageDraw.Draw(img)
    for i, (f, label) in enumerate(zip(frames, labels)):
        x, y = (i % cols) * w, (i // cols) * (h + 14)
        draw.text((x + 2, y + 1), str(label), fill=(255, 255, 0))
        img.paste(Image.fromarray(f), (x, y + 14))
        if dots is not None and dots[i][0] >= 0:
            u, v = dots[i]
            draw.ellipse([x + u - 4, y + 14 + v - 4, x + u + 4, y + 14 + v + 4], outline=(255, 0, 255), width=2)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def decode(jpg, off, i):
    return np.asarray(Image.open(io.BytesIO(jpg[off[i]:off[i + 1]].tobytes())).convert("RGB"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("episode")
    p.add_argument("--out")
    p.add_argument("--frames", type=int, default=64)
    p.add_argument("--start", type=float, default=0)
    p.add_argument("--decisions", action="store_true")
    a = p.parse_args()
    z = np.load(a.episode)
    if a.decisions or not len(z["film_tick"]):
        ticks, jpg, off = z["tick"], z["jpg"], z["off"]
        extra = [f"{s[:3]} {t[:6]}" for s, t in zip(z["scene"], z["target"])]
        if "route" in z.files:
            extra = [f"{e} r{r}:{q} {m:.2f} w{w}" if r >= 0 else f"{e} w{w}" for e, r, q, m, w in zip(extra, z["route"], z["ptr"], z["sim"], z["why"])]
    else:
        ticks, jpg, off = z["film_tick"], z["film_jpg"], z["film_off"]
        scene = {int(t): f"{s[:3]} {g[:6]}" for t, s, g in zip(z["tick"], z["scene"], z["target"])}
        keys = np.array(sorted(scene))
        extra = [scene[int(keys[max(0, np.searchsorted(keys, t, "right") - 1)])] if len(keys) else "" for t in ticks]
    idx = [i for i in range(len(ticks)) if ticks[i] >= a.start * 10]
    idx = [idx[int(k)] for k in np.linspace(0, len(idx) - 1, min(a.frames, len(idx)))] if idx else []
    dots = None
    if not a.decisions and "film_note" in z.files:
        nt = z["film_note"]
        extra = [f"{e} n{int(n[0])} t{int(n[1])}" if n[0] >= 0 else e for e, n in zip(extra, nt)]
        dots = [tuple(nt[i, 2:4]) for i in idx]
    sheet([decode(jpg, off, i) for i in idx], [f"{ticks[i] / 10:.0f}s {extra[i]}" for i in idx], a.out or str(Path(a.episode).with_suffix(".png")), dots=dots)
    print(json.dumps({"episode": a.episode, "frames": len(idx), "outcome": json.loads(str(z["outcome"]))}))
