import glob, io, sys, numpy as np
from PIL import Image, ImageDraw
run, out = sys.argv[1], sys.argv[2]
tiles = []
for f in sorted(glob.glob(f"{run}/eval_trace/*.npz")):
    t = np.load(f)
    if t["stars"].max() <= 0: continue
    s = int(np.argmax(t["stars"] > 0)); ep = f.replace("\\", "/").replace("/eval_trace/", "/episodes/")
    z = np.load(ep); tk = z["tick"]
    for w in (s - 400, s - 200, s - 60, s - 20, s, s + 30):
        j = int(np.argmin(np.abs(tk - w)))
        im = Image.open(io.BytesIO(z["jpg"][z["off"][j]:z["off"][j + 1]].tobytes())).convert("RGB")
        tiles.append((im, f"{ep.split('/')[-1][:9]} t{tk[j]}"))
if not tiles: print("no stars"); sys.exit(0)
img = Image.new("RGB", (6 * 320, ((len(tiles) + 5) // 6) * 254)); dr = ImageDraw.Draw(img)
for n, (im, lab) in enumerate(tiles):
    x, y = (n % 6) * 320, (n // 6) * 254; img.paste(im, (x, y + 14)); dr.text((x + 2, y + 1), lab, fill=(255, 255, 0))
img.save(out); print(len(tiles) // 6, "star episodes")
