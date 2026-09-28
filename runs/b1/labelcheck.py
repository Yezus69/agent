import json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "C:/Users/Asav/source/repos/agent")
from couch.agent.hindsight import Episodes

W, H = 320, 240
FY = (H / 2) / np.tan(np.radians(22.5))
ROOTS = {"c1": "runs/b1/c1", "c2": "runs/b1/c2", "d1b": "runs/d1/d1b", "d1c": "runs/d1/d1c", "r5a": "runs/s1/ev/r5a"}


def project(P, cam, foc):
    f = foc - cam
    f = f / np.linalg.norm(f, axis=-1, keepdims=True)
    r = np.cross(f, [0.0, 1.0, 0.0])
    r = r / np.linalg.norm(r, axis=-1, keepdims=True)
    u = np.cross(r, f)
    d = P - cam
    z = (d * f).sum(-1)
    return np.stack([W / 2 + FY * (d * r).sum(-1) / z, H / 2 - FY * (d * u).sum(-1) / z], -1)


def main(cache, n=40):
    files = sorted(Path(cache).glob("*.npz"))
    rng = np.random.default_rng(0)
    errs, byk, t1err = [], {}, []
    for f in rng.permutation(files)[:30]:
        run, stem = f.stem.split("_", 1)
        tp = Path("C:/Users/Asav/source/repos/agent") / ROOTS[run] / "eval_trace" / f"{stem}.npz"
        if not tp.exists():
            continue
        tr = np.load(tp)
        ep = Episodes([f])
        if not ep.ends:
            continue
        e = ep.e[0]
        for _ in range(n):
            j, t1 = ep.ends[rng.integers(len(ep.ends))]
            k = int(rng.integers(5, 41))
            t0 = t1 - k
            if t0 < 20 or t1 >= len(tr["x"]) or tr["level"][t1] != 9:
                continue
            track = ep.carry(e, t1, t0)
            if track is None:
                continue
            P = np.array([tr["x"][t1], tr["y"][t1], tr["z"][t1]], float)
            ts = np.arange(t0, t1 + 1)
            uv = project(np.repeat(P[None], len(ts), 0), tr["cam"][ts].astype(float), tr["focus"][ts].astype(float))
            got = np.array([track[t] for t in ts])
            err = np.linalg.norm(got - uv, axis=1)
            errs.append(err[0])
            t1err.append(err[-1])
            byk.setdefault(k // 10 * 10, []).append(err[0])
    out = {"n": len(errs), "at_t0_median": round(float(np.median(errs)), 1), "p75": round(float(np.percentile(errs, 75)), 1), "p90": round(float(np.percentile(errs, 90)), 1),
           "feet_vs_projection_at_t1_median": round(float(np.median(t1err)), 1), "by_k": {k: round(float(np.median(v)), 1) for k, v in sorted(byk.items())}}
    print(json.dumps(out))


if __name__ == "__main__":
    main(sys.argv[1])
