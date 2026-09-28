import argparse
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def sheet(frames, labels, path, cols=8):
    h, w = frames[0].shape[:2]
    rows = (len(frames) + cols - 1) // cols
    img = Image.new("RGB", (cols * w, rows * (h + 14)))
    draw = ImageDraw.Draw(img)
    for i, (f, label) in enumerate(zip(frames, labels)):
        x, y = (i % cols) * w, (i // cols) * (h + 14)
        draw.text((x + 2, y + 1), str(label), fill=(255, 255, 0))
        img.paste(Image.fromarray(f), (x, y + 14))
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
    p.add_argument("--goals", action="store_true", help="draw the drill goal (red) and the feet (green) from film_goal")
    a = p.parse_args()
    z = np.load(a.episode)
    lab = [f"{s[:3]} {t[:6]}" for s, t in zip(z["scene"], z["target"])]
    if "x_mode" in z.files:
        lab = [("ORACLE " if z["oracle"] else "") + f"{b} {m}" + ("" if np.isnan(d) else f" {d:.1f}st") for b, m, d in zip(lab, z["x_mode"], z["x_dist"])]
    if a.decisions or not len(z["film_tick"]):
        ticks, jpg, off = z["tick"], z["jpg"], z["off"]
        extra = lab
    else:
        ticks, jpg, off = z["film_tick"], z["film_jpg"], z["film_off"]
        scene = dict(zip(map(int, z["tick"]), lab))
        keys = np.array(sorted(scene))
        extra = [scene[int(keys[max(0, np.searchsorted(keys, t, "right") - 1)])] if len(keys) else "" for t in ticks]
    idx = [i for i in range(len(ticks)) if ticks[i] >= a.start * 10]
    idx = [idx[int(k)] for k in np.linspace(0, len(idx) - 1, min(a.frames, len(idx)))] if idx else []
    fr = [decode(jpg, off, i) for i in idx]
    if a.goals and "film_goal" in z.files and not a.decisions:
        g = z["film_goal"]
        for k, i in enumerate(idx):
            im = Image.fromarray(fr[k])
            d = ImageDraw.Draw(im)
            if g[i, 0] >= 0:
                d.ellipse([g[i, 0] - 5, g[i, 1] - 5, g[i, 0] + 5, g[i, 1] + 5], outline=(255, 0, 0), width=2)
                extra[i] = f"{['go', 'jump', 'pound'][int(g[i, 2])]} {np.hypot(g[i, 0] - g[i, 3], 2 * (g[i, 1] - g[i, 4])):.0f}" if g[i, 3] >= 0 else extra[i]
            if g[i, 3] >= 0:
                d.ellipse([g[i, 3] - 3, g[i, 4] - 3, g[i, 3] + 3, g[i, 4] + 3], fill=(0, 255, 0))
            fr[k] = np.asarray(im)
    sheet(fr, [f"{ticks[i] / 10:.1f}s {extra[i]}" for i in idx], a.out or str(Path(a.episode).with_suffix(".png")))
    print(json.dumps({"episode": a.episode, "frames": len(idx), "outcome": json.loads(str(z["outcome"]))}))
