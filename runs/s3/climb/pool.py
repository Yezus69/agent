import glob
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, ".")
from couch.agent.hud import Reader

D = Path("runs/s3/climb")
SRC = [("d1e4off", "runs/d1/e4/off", 0), ("dev1", "runs/s3/dev1", 0), ("dev2", "runs/s3/dev2", 0), ("dev3", "runs/s3/dev3", 0), ("dev4", "runs/s3/dev4", 0), ("b2p1", "runs/b2/p1", 5)]
reader = Reader("runs/t1/hud/reader.pt")
ex = ThreadPoolExecutor(8)


def dec(b):
    return cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)[..., ::-1]


def cues(fr):
    f = fr.astype(np.int16)
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    sky = ((b > 170) & (b > r + 40) & (g > r)).mean((1, 2))
    grass = ((g > 120) & (g > r + 40) & (g > b + 40)).mean((1, 2))
    return sky, grass


rows = []
for run, d, film in SRC:
    for f in sorted(glob.glob(d + "/episodes/*.npz")):
        z = np.load(f)
        kinds = [("d", z["jpg"], z["off"], z["tick"], np.arange(len(z["tick"])))]
        if film and len(z["film_tick"]):
            kinds.append(("f", z["film_jpg"], z["film_off"], z["film_tick"], np.arange(2, len(z["film_tick"]), film)))
        for kind, jp, off, tk, ix in kinds:
            fr = np.stack(list(ex.map(lambda k: dec(bytes(jp[off[k]:off[k + 1]])), ix)))
            course = np.concatenate([np.asarray(reader(fr[s:s + 256])["course"], bool) for s in range(0, len(fr), 256)])
            sky, grass = cues(fr)
            for j, k in enumerate(ix):
                if course[j]:
                    rows.append((run, f.replace("\\", "/"), kind, int(k), int(tk[k]), float(sky[j]), float(grass[j])))
        print(run, f, len(rows), flush=True)
json.dump(rows, open(D / "pool.json", "w"))
