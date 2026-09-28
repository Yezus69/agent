import glob
import sys

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "runs/s3/s2prec")
from build import POST, label
from scripts.film import decode, sheet

ARMS = ("on", "on2", "on_decoy", "on_decoy2", "off")


def main(out, per_ep=2, gap=80, seed=0):
    rng = np.random.default_rng(seed)
    rows, frames = [], []
    for arm in ARMS:
        for p in sorted(glob.glob(f"runs/d1/e4/{arm}/episodes/e0[0-7]_*.npz")):
            z = np.load(p)
            ft = z["film_tick"]
            tr = {q: v for q, v in np.load(p.replace("episodes", "eval_trace")).items()}
            n = len(tr["x"])
            ft = ft[ft < n]
            d = np.hypot(tr["x"][ft] - POST[0], tr["z"][ft] - POST[2])
            cand = [t for t, dd in zip(ft, d) if dd < 1500 and tr["level"][t] == 9]
            if not cand:
                continue
            jp, off = z["film_jpg"], z["film_off"]
            pos = {int(t): i for i, t in enumerate(z["film_tick"])}
            good = []
            for t in cand[::2]:
                f = decode(jp, off, pos[int(t)])
                lab = label(f, tr, int(t), np.array([np.nan, np.nan]))
                if lab["post_visible"]:
                    good.append((int(t), f, lab))
            rng.shuffle(good)
            took = []
            for t, f, lab in good:
                if len(took) < per_ep and all(abs(t - u) >= gap for u in took):
                    took.append(t)
                    e = int(p[-12:-10])
                    rows.append({"arm": arm, "env": e, "ep": int(p[-9:-4]), "tick": t, "x": tr["x"][t], "y": tr["y"][t], "z": tr["z"][t],
                                 "dist": float(np.hypot(tr["x"][t] - POST[0], tr["z"][t] - POST[2]))} | lab)
                    frames.append(f)
            print(p, len(cand), len(good), len(took), flush=True)
    arr = {q: np.array([r[q] for r in rows]) for q in rows[0]}
    arr["frames"] = np.stack(frames).astype(np.uint8)
    np.savez_compressed(out, **arr)
    for s in range(0, len(frames), 16):
        sheet(frames[s:s + 16], [f"x{s + i} {r['arm']} e{r['env']}/{r['ep']} t{r['tick']} d{r['dist']:.0f} w{r['wood']:.2f}" for i, r in enumerate(rows[s:s + 16])], f"runs/s3/s2prec/sheets/ext_{s // 16}.png", cols=4)
    print(len(frames))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "runs/s3/s2prec/ext.npz")
