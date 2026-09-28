import glob, sys
import numpy as np
run = sys.argv[1]
for f in sorted(glob.glob(run + "/episodes/e0[0-7]_*.npz")):
    z = np.load(f)
    if "film_goal" not in z.files:
        continue
    g, pad = z["film_goal"], z["film_pad"]
    on = (g[:, 0] >= 0) & (g[:, 3] >= 0)
    if on.sum() < 50:
        continue
    cell = pad[on, 0]
    sx, sy = cell % 5 - 2, cell // 5 - 2
    mag = np.hypot(sx, sy)
    du, dv = g[on, 0] - g[on, 3], g[on, 1] - g[on, 4]
    gm = np.hypot(du, dv)
    ok = (mag > 0) & (gm > 5)
    cos = (sx[ok] * du[ok] + sy[ok] * (-dv[ok])) / (mag[ok] * gm[ok])
    A = pad[on, 1] > 0
    print(f.split("/")[-1][-16:], "goal ticks", int(on.sum()), "stick toward goal (cos>0.7)", round(float((cos > 0.7).mean()), 3), "mean cos", round(float(cos.mean()), 3), "neutral", round(float((mag == 0).mean()), 3), "A", round(float(A.mean()), 3))
