import io, sys, numpy as np
from PIL import Image, ImageDraw
out, specs = sys.argv[1], sys.argv[2:]
tiles = []
for sp in specs:
    path, ticks = sp.split("@"); z = np.load(path); tk = z["film_tick"]
    for w in map(int, ticks.split(",")):
        j = int(np.argmin(np.abs(tk - w)))
        im = Image.open(io.BytesIO(z["film_jpg"][z["film_off"][j]:z["film_off"][j + 1]].tobytes())).convert("RGB")
        tiles.append((im, f"{path.split('/')[-1][:9]} t{tk[j]}"))
W = 6; img = Image.new("RGB", (W * 320, ((len(tiles) + W - 1) // W) * 254)); dr = ImageDraw.Draw(img)
for n, (im, lab) in enumerate(tiles):
    x, y = (n % W) * 320, (n // W) * 254; img.paste(im.resize((320, 240)), (x, y + 14)); dr.text((x + 2, y + 1), lab, fill=(255, 255, 0))
img.save(out); print(len(tiles))
