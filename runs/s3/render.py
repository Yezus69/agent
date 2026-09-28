import json
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, ".")
from scripts.film import decode

font = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 22)
rows = json.load(open("runs/s3/reach_sheet.json"))


def render(rs, path, cols):
    w, h, top = 320, 240, 28
    img = Image.new("RGB", (cols * w, ((len(rs) + cols - 1) // cols) * (h + top)), (20, 20, 20))
    d = ImageDraw.Draw(img)
    for n, r in enumerate(rs):
        z = np.load(r["episode"])
        x, y = (n % cols) * w, (n // cols) * (h + top)
        img.paste(Image.fromarray(decode(z["jpg"], z["off"], r["index"])), (x, y + top))
        d.text((x + 4, y + 2), f"#{r['k']}  {100 * r['share']:.1f}% of time", fill=(255, 255, 0), font=font)
    img.quantize(256, dither=Image.Dither.NONE).save(path, optimize=True) if cols == 8 else img.save(path)


render(rows, "runs/s3/reach_sheet.png", 8)
render(rows[:24], "runs/s3/reach_a.png", 6)
render(rows[24:], "runs/s3/reach_b.png", 6)
