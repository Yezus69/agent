import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import r6_field as F6

OUT = ROOT / "runs/r6"
GOAL = np.array([-.5, 1, -.5, 0, 1, -1, 0], np.float32)


def coords(side, dist, names):
    return {n: np.c_[np.load(side / f"{n}.npz")["logp"], np.load(dist / f"{n}.npz")["logp"]].astype(np.float32) for n in names}


def X(z, u):
    return np.concatenate([np.ones((len(z), 1), np.float32), z, u, (z[:, :, None] * u[:, None, :]).reshape(len(z), -1)], 1)


def main(nulls="50", lam="100"):
    nulls, lam = int(nulls), float(lam)
    L = F6.logs()
    sub = sorted(p.stem for p in (OUT / "nouns/z_side_door").glob("*.npz"))
    allc = sorted(p.stem for p in (OUT / "z_side").glob("*.npz"))
    split = lambda ns, ids: [n for n in ns if F6.identity(n)[1] in ids]
    Y = {"castle": coords(OUT / "z_side", OUT / "z_dist", allc)}
    for k in ("door", "bridge", "tree"):
        Y[k] = coords(OUT / f"nouns/z_side_{k}", OUT / f"nouns/z_dist_{k}", sub)
    F = {n: F6.feats(L[n][0]) for n in allc}
    um = np.concatenate([F[n] for n in split(allc, (0, 1))])
    um, us = um.mean(0), um.std(0) + 1e-6
    UD = np.stack([(F6.held(i, j) - um) / us for i, j in F6.DIRS8])
    elig = {n: [w for w in range(18) if F6.identity(n)[1] != 2 or not np.any(L[n][1]["level"][10 * w:10 * w + 21] != 16)] for n in allc}
    rng = np.random.default_rng(0)

    def rows(noun, clips, st, packet=None):
        z, u, y = [], [], []
        for n in clips:
            e = elig[n]
            if e:
                q = (Y[noun][n if packet is None else packet[n]] - st[0]) / st[1]
                z.append(q[e]); y.append(q[[w + 1 for w in e]] - q[e]); u.append((F[n][e] - um) / us)
        return np.concatenate(z), np.concatenate(u), np.concatenate(y)

    def stats(noun, clips):
        a = np.concatenate([Y[noun][n] for n in clips])
        return a.mean(0), a.std(0) + 1e-6

    def fit(noun, clips, st, packet=None):
        z, u, y = rows(noun, clips, st, packet)
        return F6.solve(X(z, u), y, lam)

    ctrain = split(allc, (0, 1))
    cst = stats("castle", ctrain)
    B = fit("castle", ctrain, cst)
    packets = []
    policy = {n: F6.identity(n)[0] for n in ctrain}
    for _ in range(nulls):
        perm = {}
        for p in set(policy.values()):
            g = [n for n in ctrain if policy[n] == p and len(elig[n]) == 18]
            perm.update(dict(zip(g, rng.permutation(g))))
        packets.append(fit("castle", [n for n in ctrain if n in perm], cst, perm))
    np.savez(OUT / "r7_b7.npz", b=B @ GOAL, bs=packets[0] @ GOAL, um=um, us=us)
    test = split(sub, (2,))
    pairs = [(n, w) for n in test for w in elig[n]]
    trel = np.array([F6.geometry(L[n][1], 10 * w + 10)[0] for n, w in pairs])
    clip = np.array([n for n, w in pairs])
    const = max(float(np.cos(t - trel).mean()) for t in F6.THETA)
    print(f"test windows {len(pairs)} in {len(test)} clips | best constant stick {const:+.3f} | optimum {np.max(np.cos(F6.THETA[None] - trel[:, None]), 1).mean():+.3f}")
    res = {}
    for noun in Y:
        st = stats(noun, split(sub, (0, 1)))
        tz, tu, ty = rows(noun, test, st)
        TD = [X(tz, np.repeat(UD[d:d + 1], len(tz), 0)) for d in range(8)]
        choose = lambda M: np.cos(F6.THETA[np.stack([TD[d] @ (M @ GOAL) for d in range(8)], 1).argmax(1)] - trel)
        mse = lambda M: float((((X(tz, tu) @ M - ty) @ GOAL) ** 2).mean())
        Bn = fit(noun, split(sub, (0, 1)), st)
        c0, cn = choose(B), choose(Bn)
        boot = [np.concatenate([np.flatnonzero(clip == q) for q in rng.choice(test, len(test))]) for _ in range(1000)]
        pk = np.array([choose(P).mean() for P in packets])
        mz, mn, ms = mse(B), mse(Bn), float(np.mean([mse(P) for P in packets]))
        res[noun] = {"zero_shot_cos": float(c0.mean()), "ci": [float(np.percentile([c0[i].mean() for i in boot], q)) for q in (2.5, 97.5)], "within_noun_cos": float(cn.mean()), "packet_shuffle_cos_mean": float(pk.mean()), "packet_shuffle_cos_max": float(pk.max()), "mse_zero": mz, "mse_nounfit": mn, "mse_shuffle": ms, "T": (ms - mz) / (ms - mn) if ms != mn else float("nan")}
        print(noun, json.dumps(res[noun]), flush=True)
    (OUT / "r7_noun.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:])
