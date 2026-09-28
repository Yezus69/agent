import json
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, ".")
from scripts.film import sheet


def draw(f, r):
    im = Image.fromarray(f)
    d = ImageDraw.Draw(im)
    if r["zc"] > 50:
        d.line([r["pu"], r["pv"], r["pu"], r["tv205"]], fill=(0, 255, 0), width=1)
        d.ellipse([r["pu"] - 3, r["pv"] - 3, r["pu"] + 3, r["pv"] + 3], outline=(0, 255, 0))
        q = r["pv"] - r["tv205"]
        d.rectangle([r["pu"] - max(8, 0.35 * q), r["tv205"] - max(10, 0.5 * q), r["pu"] + max(8, 0.35 * q), r["pv"] + max(6, 0.2 * q)], outline=(0, 200, 255))
    if np.isfinite(r["point"][0]):
        x, y = r["point"]
        d.ellipse([x - 6, y - 6, x + 6, y + 6], outline=(255, 0, 0), width=2)
        d.line([x - 10, y, x + 10, y], fill=(255, 0, 0))
        d.line([x, y - 10, x, y + 10], fill=(255, 0, 0))
    return np.asarray(im)


def main(npz, out, seed=0):
    z = np.load(npz)
    a = {k: z[k] for k in z.files if k != "frames"}
    fr = z["frames"]
    hp = np.isfinite(a["point"][:, 0])
    rng = np.random.default_rng(seed)
    sets = {"true": np.flatnonzero(a["true"]), "false": np.flatnonzero(hp & ~a["true"]),
            "visnull": np.flatnonzero(a["geo_visible"] & ~hp), "occluded": np.flatnonzero(a["vis_orig"] & ~a["geo_visible"])}
    for name, idx in sets.items():
        idx = np.sort(rng.choice(idx, min(24, len(idx)), replace=False))
        for s in range(0, len(idx), 12):
            part = idx[s:s + 12]
            rows = [{k: a[k][i] for k in a} for i in part]
            lab = [f"#{i} {r['arm'][:8]} e{r['env']}/{r['ep']} t{r['tick']} d{r['dist']:.0f} y{r['y']:.0f} {'o' if r['vis_orig'] else ''}{'G' if r['geo_visible'] else ''}{'V' if r['post_visible'] else ''}{'T' if r['true'] else ''} w{r['wood']:.2f}" for i, r in zip(part, rows)]
            sheet([draw(fr[i], r) for i, r in zip(part, rows)], lab, f"{out}/v2_{name}_{s // 12}.png", cols=4)
            for i, r in zip(part, rows):
                ans = json.loads(str(r["answer"])) or {}
                print(name, s // 12, i, r["arm"], r["env"], r["ep"], r["tick"], "d=%.0f y=%.0f" % (r["dist"], r["y"]), "pu=%.0f pv=%.0f tv=%.0f zc=%.0f" % (r["pu"], r["pv"], r["tv"], r["zc"]),
                      "pt", None if not np.isfinite(r["point"][0]) else r["point"].round(0).tolist(), "|", ans.get("target"), "|", (ans.get("evidence") or "")[:150])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
