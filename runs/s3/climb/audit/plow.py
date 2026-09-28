import json
import sys
import cv2
import numpy as np
sys.path.insert(0, ".")
from couch.agent.film import jpegs
R = [r for r in json.load(open("runs/s3/climb/audit/fires_all_bridge_v3.json")) if r["run"] >= 2 and r["mario"][1] >= 650 and r["goal_zone"] in ("low", "none")]
print(len(R), [(r["mario"], r["goal_xyz"], r["p"]) for r in R])
tiles = []
for r in R[:8]:
    f = np.ascontiguousarray(jpegs(np.load(r["ep"]), [r["film_i"]])[0][..., ::-1]).copy()
    cv2.circle(f, (int(r["base"][0]), int(r["base"][1])), 7, (255, 0, 255), 2)
    tiles.append(f)
while len(tiles) % 4:
    tiles.append(np.zeros((240, 320, 3), np.uint8))
cv2.imwrite("runs/s3/climb/audit/v3_plateau_goal_low.png", np.concatenate([np.concatenate(tiles[i:i + 4], 1) for i in range(0, len(tiles), 4)], 0))
