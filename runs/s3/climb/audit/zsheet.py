import json
import sys
import cv2
import numpy as np
sys.path.insert(0, ".")
from couch.agent.film import jpegs
m, mz, gz, n, seed = sys.argv[1], sys.argv[2].split(","), sys.argv[3].split(","), int(sys.argv[4]), int(sys.argv[5])
R = [r for r in json.load(open(f"runs/s3/climb/audit/fires_all_{m}.json")) if r["run"] >= 2 and r["mario_zone"] in mz and r["goal_zone"] in gz]
rng = np.random.default_rng(seed)
pick = [R[i] for i in sorted(rng.choice(len(R), min(n, len(R)), replace=False))]
tiles = []
for k, r in enumerate(pick):
    f = np.ascontiguousarray(jpegs(np.load(r["ep"]), [r["film_i"]])[0][..., ::-1]).copy()
    u, v = int(r["base"][0]), int(r["base"][1])
    cv2.line(f, (u, v), (u, int(v - r["h"])), (0, 255, 255), 1)
    cv2.circle(f, (u, v), 6, (255, 0, 255), 2)
    cv2.putText(f, f"{k} p{r['p']:.2f} M{r['mario'][1]} G{r['goal_xyz'][1] if r['goal_xyz'] else '-'}", (3, 234), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    tiles.append(f)
while len(tiles) % 4:
    tiles.append(np.zeros((240, 320, 3), np.uint8))
out = f"runs/s3/climb/audit/z_{m}_{'-'.join(mz)}_{'-'.join(gz)}.png"
cv2.imwrite(out, np.concatenate([np.concatenate(tiles[i:i + 4], 1) for i in range(0, len(tiles), 4)], 0))
json.dump([dict(r, k=k) for k, r in enumerate(pick)], open(out.replace(".png", ".json"), "w"), indent=0)
print(len(R), out)
