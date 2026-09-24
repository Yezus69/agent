import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

KING, SPAWN, CANYON = (1636, 4242, -5567), (-6558, 0, 6464), (-2050, 0, -3069)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("graph")
    p.add_argument("--out")
    p.add_argument("--evalpos")
    a = p.parse_args()
    g = torch.load(a.graph, weights_only=False)
    ev = Path(a.evalpos) if a.evalpos else Path(a.graph).parent.parent / "eval_graph"
    pos = np.load(next(ev.glob(f"evalpos_{g['id']}.npy")) if "id" in g else Path(a.graph).with_name(Path(a.graph).stem + "_evalpos.npy"))
    s, v = np.asarray(g["score"]), np.asarray(g["visits"])
    ok = np.isfinite(pos[:, 0])
    fig, ax = plt.subplots(1, 2, figsize=(20, 9))
    for k, (val, name) in enumerate(((s, "frontier score"), (pos[:, 1], "height y (eval)"))):
        sc = ax[k].scatter(pos[ok, 0], pos[ok, 2], c=val[ok], s=4 + 40 * np.sqrt(v[ok] / v.max()), cmap="viridis", alpha=0.8)
        plt.colorbar(sc, ax=ax[k], label=name)
        for (x, y, z), c, m in ((KING, "red", "*"), (SPAWN, "blue", "*"), (CANYON, "orange", "X")):
            ax[k].scatter([x], [z], c=c, marker=m, s=300)
        ax[k].set_xlim(-8000, 8000)
        ax[k].set_ylim(8000, -8000)
        ax[k].set_title(f"{name}: {len(s)} nodes, {int(v.sum())} keyframes")
    top = np.argsort(-s)[:20]
    for k in top:
        if ok[k]:
            ax[0].annotate(str(k), (pos[k, 0], pos[k, 2]), color="red", fontsize=8)
    out = a.out or str(Path(a.graph).with_suffix(".png"))
    fig.savefig(out, dpi=80, bbox_inches="tight")
    d = np.linalg.norm(pos[top] - np.array(KING), axis=1)
    print(json.dumps({"nodes": len(s), "top20_y_median": float(np.nanmedian(pos[top, 1])), "top20_king_dist_median": float(np.nanmedian(d)),
                      "top20_in_canyon": int(np.sum((pos[top, 0] < -1300) & (pos[top, 2] < -1500) & (pos[top, 1] < 700))), "max_node_y": float(np.nanmax(pos[:, 1])), "out": out}))
