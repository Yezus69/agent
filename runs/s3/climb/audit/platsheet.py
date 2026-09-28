import json
import sys
import cv2
import numpy as np
sys.path.insert(0, ".")
from couch.agent.film import jpegs
R = [r for r in json.load(open("runs/s3/climb/audit/fires_all_bridge_v3.json")) if r["run"] >= 2 and r["level"] == 9 and r["mario"][1] >= 650]
rng = np.random.default_rng(21)
pick = [R[i] for i in sorted(rng.choice(len(R), 16, replace=False))]
tiles = []
for k, r in enumerate(pick):
    f = np.ascontiguousarray(jpegs(np.load(r["ep"]), [r["film_i"]])[0][..., ::-1]).copy()
    u, v = int(r["base"][0]), int(r["base"][1])
    cv2.circle(f, (u, v), 7, (255, 0, 255), 2)
    cv2.line(f, (u, v), (u, int(v - r["h"])), (0, 255, 255), 1)
    cv2.putText(f, f"{k} p{r['p']:.2f} M({r['mario'][0]},{r['mario'][1]},{r['mario'][2]})", (3, 234), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    tiles.append(f)
cv2.imwrite("runs/s3/climb/audit/v3_plateau_fires.png", np.concatenate([np.concatenate(tiles[i:i + 4], 1) for i in range(0, 16, 4)], 0))
json.dump([dict(r, k=k) for k, r in enumerate(pick)], open("runs/s3/climb/audit/v3_plateau_fires.json", "w"), indent=0)
print(len(R))
