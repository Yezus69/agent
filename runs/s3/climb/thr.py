import json
import numpy as np
z = np.load("runs/s3/climb/films_d1e4off.npz")
r = json.load(open("runs/s3/climb/train_report.json"))
c = z["course"].astype(bool)
out = {}
for m in ("bridge", "fenced_track", "iron_ball"):
    pp = np.array(r[m]["held"]["p_pos"])
    tn = np.array([x[1] for x in r[m]["held_top_neg"]])
    out[m] = {str(t): {"held_recall": f"{int((pp >= t).sum())}/{len(pp)}", "held_neg_fires": f"{int((tn >= t).sum())}/{r[m]['held']['negatives']}", "film_course_per_1000": round(1000 * float((z[m + "_p"][c] >= t).mean()), 1)} for t in (0.15, 0.25, 0.3, 0.35, 0.45)}
print(json.dumps(out, indent=1))
json.dump(out, open("runs/s3/climb/thr.json", "w"), indent=1)
