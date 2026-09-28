import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, ".")
from couch.agent.film import jpegs
from couch.agent.hud import SCENES, Reader

D = Path("runs/s3/climb")
A = D / "audit"
W = 5

if __name__ == "__main__":
    m = sys.argv[1] if len(sys.argv) > 1 else "bridge"
    found = json.load(open(D / "hard_found.json"))[m]
    reader = Reader("runs/t1/hud/reader.pt")
    eps = sorted({e for e, i, p in found})
    ctx = {}
    for e in eps:
        z = np.load(e)
        F = jpegs(z, None, film=False)
        c, s = [], []
        for a in range(0, len(F), 256):
            o = reader(F[a:a + 256])
            c.append(np.asarray(o["course"], bool))
            s.append(np.asarray(o["scene"]))
        ctx[e] = (np.concatenate(c), np.concatenate(s))
    keep, why = [], Counter()
    for e, i, p in found:
        c, s = ctx[e]
        lo, hi = max(i - W, 0), min(i + W + 1, len(c))
        if c[lo:hi].any():
            why["course_within_5_decisions"] += 1
        elif s[i] == SCENES.index("course"):
            why["scene_course"] += 1
        else:
            keep.append((e, i, p))
    print(m, "found", len(found), "kept", len(keep), dict(why), flush=True)
    rng = np.random.default_rng(0)
    pick = [keep[j] for j in rng.permutation(len(keep))[:600]]
    out = A / "hard_v3"
    out.mkdir(exist_ok=True)
    names, lv = [], Counter()
    for k, (e, i, p) in enumerate(pick):
        f = jpegs(np.load(e), [i], film=False)[0]
        n = (out / f"{m}_{k:04d}.jpg").as_posix()
        cv2.imwrite(n, f[..., ::-1])
        names.append(n)
        t = np.load(e.replace("/episodes/", "/eval_trace/"))
        lv[int(t["level"][min(int(np.load(e)["tick"][i]), len(t["level"]) - 1)])] += 1
    json.dump({m: names}, open(A / "hard_v3.json", "w"))
    json.dump({m: [[e, i, p] for e, i, p in pick]}, open(A / "hard_v3_src.json", "w"))
    print("picked", len(pick), "telemetry level (evaluation only)", dict(lv))
