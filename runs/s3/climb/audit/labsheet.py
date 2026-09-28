import json
import sys
import zlib
import cv2
import numpy as np
sys.path.insert(0, ".")
from scripts.film import sheet
D = "runs/s3/climb/"
R = [json.loads(l) for l in open(D + "labels.jsonl")]
by = {r["name"]: r for r in R}
held = lambda r: zlib.crc32(r["src"].encode()) % 5 == 0 or (r["run"] == "d1e4off" and int(r["src"].split("/")[-1][1:3]) < 8)


def draw(r, m, col):
    f = cv2.imread(D + "frames/" + r["name"])[..., ::-1].copy()
    if r[m]:
        x1, y1, x2, y2 = [int(round(v)) for v in r[m]]
        cv2.rectangle(f, (x1, y1), (x2, y2), col, 1)
        cv2.circle(f, ((x1 + x2) // 2, y2), 5, (255, 0, 255), 2)
    return f


rng = np.random.default_rng(11)
for m, want, n in (("bridge", True, 26), ("bridge", False, 24), ("fenced_track", True, 24), ("iron_ball", True, 19)):
    shown = {x["name"] for x in json.load(open(D + f"sheet_{m}_{'kept' if want else 'rejected'}.json"))}
    sel = [r for r in R if r[m] is not None and r[m + "_verified"] == want]
    fresh = [r for r in sel if r["name"] not in shown]
    pool = sel if m == "bridge" and want or m == "iron_ball" else fresh
    pick = [pool[i] for i in sorted(rng.choice(len(pool), min(n, len(pool)), replace=False))]
    tag = f"{m}_{'kept' if want else 'rejected'}"
    sheet([draw(r, m, (0, 255, 0) if want else (255, 0, 0)) for r in pick], [f"{i} {'S' if r['name'] in shown else 'n'} {'H' if held(r) else 'T'} {r['run']}" for i, r in enumerate(pick)], D + f"audit/lab_{tag}.png", cols=6)
    json.dump([{"i": i, "name": r["name"], "held": held(r), "shown_before": r["name"] in shown, "box": r[m], "evidence": r[m + "_evidence"], "why": r[m + "_why"]} for i, r in enumerate(pick)], open(D + f"audit/lab_{tag}.json", "w"), indent=0)
    print(tag, len(sel), "fresh", len(fresh), "picked", len(pick))
rep = json.load(open(D + "train_report.json"))
for m in ("bridge",):
    top = rep[m]["held"]["thr"], rep[m]["held_top_neg"]
    names = [x[0] for x in rep[m]["held_top_neg"]]
    sheet([draw(by[n], m, (255, 255, 0)) for n in names], [f"{i} p{x[1]} pit{int(x[2])}" for i, x in enumerate(rep[m]["held_top_neg"])], D + f"audit/lab_{m}_held_topneg.png", cols=6)
