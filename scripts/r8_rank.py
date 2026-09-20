import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import r4_coach as r4
from scripts import r7_cert as C7
from scripts import r7_plan as P7

OUT = ROOT / "runs/r6"
FILES = [f"r3_l1_inside-stairs.bobptrue_{s}" for s in (90, 91, 92)] + [f"r3_l1_inside-stairs.bobp+course-spath{a}_{s}" for a in ("true", "xtrue") for s in (95, 96, 97)]
KING = np.array([1636.0, 4242.0, -5567.0])
LIFT = (1742.0, 4355.0)
UNINIT = [c for c, n in r4.NAMES.items() if n == "ACT_UNINITIALIZED"][0]
STEP = "reach King Bob-omb at the top of the mountain"


def places(k="48"):
    from sklearn.cluster import KMeans
    F, M = [], []
    for fi, name in enumerate(FILES):
        z = np.load(OUT / f"roll_ev_{name}.npz")
        T, G = z["pick"].shape
        tel = z["tel"][:-1:10][:T]
        ok = (tel["level"] == 9) & (tel["area"] == 1) & (tel["action"] != UNINIT)
        for g in range(G):
            for a, b in r4.runs(ok[:, g]):
                ok[a:a + 6, g] = False
        t, g = np.nonzero(ok)
        F.append(z["f"][:, :, :768][t, g].astype(np.float32))
        M.append(np.stack([np.full(len(t), fi), g, t, tel["x"][t, g], tel["y"][t, g], tel["z"][t, g]], 1))
        print(name, len(t), flush=True)
    F, M = np.concatenate(F), np.concatenate(M)
    Z = (F - F.mean(0)) / (F.std(0) + 1e-6)
    P = Z @ torch.linalg.svd(torch.as_tensor(Z), full_matrices=False)[2][:32].numpy().T
    km = KMeans(int(k), n_init=4, random_state=0).fit(P)
    lab, d = km.labels_, np.linalg.norm(P - km.cluster_centers_[km.labels_], axis=1)
    ex = []
    for c in range(int(k)):
        seen, pick = set(), []
        for i in np.flatnonzero(lab == c)[np.argsort(d[lab == c])]:
            if (M[i, 0], M[i, 1]) not in seen and len(pick) < 3:
                seen.add((M[i, 0], M[i, 1])); pick.append(int(i))
        ex.append((pick * 3)[:3])
    np.savez(OUT / "r8_places.npz", lab=lab, M=M, ex=np.array(ex))
    print("frames", len(lab), "smallest place", np.bincount(lab).min())


def auc(s, y):
    r = np.argsort(np.argsort(s)) + 1
    return (r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum())


def closure(win="60", need="50"):
    d = np.load(OUT / "r8_places.npz")
    lab, M = d["lab"], d["M"]
    D = np.full(len(lab), np.nan)
    for fi, g in {(a, b) for a, b in M[:, :2]}:
        ix = np.flatnonzero((M[:, 0] == fi) & (M[:, 1] == g))
        t = M[ix, 2]
        for i, ti in zip(ix, t):
            w = ix[(t > ti) & (t <= ti + int(win))]
            if len(w) >= int(need):
                D[i] = len(set(lab[w]))
    ok = ~np.isnan(D)
    sink = (np.hypot(M[:, 3] - LIFT[0], M[:, 5] - LIFT[1]) < 400) & (M[:, 4] < 100)
    print("frames with a full window", int(ok.sum()), "sink frames", int(sink[ok].sum()), "AUC of -D for the lift foot", round(auc(-D[ok], sink[ok]), 3))
    print("median D: sink", np.median(D[ok & sink]), "elsewhere", np.median(D[ok & ~sink]))
    pm = np.array([np.nanmean(D[lab == c]) for c in range(lab.max() + 1)])
    for c in np.argsort(pm)[:8]:
        m = lab == c
        print("place", c, "mean D", round(pm[c], 1), "share", round(m.mean(), 3), "xz", int(np.median(M[m, 3])), int(np.median(M[m, 5])), "y", int(np.median(M[m, 4])), "sink share", round(sink[m].mean(), 2))
    np.save(OUT / "r8_closure.npy", D)


def ask(rounds="16", url="http://127.0.0.1:8091", workers="4"):
    from concurrent.futures import ThreadPoolExecutor
    d = np.load(OUT / "r8_places.npz")
    M, ex = d["M"], d["ex"]
    rng = np.random.default_rng(0)
    Z = {}
    for fi in np.unique(M[ex.ravel(), 0]).astype(int):
        z = np.load(OUT / f"roll_ev_{FILES[fi]}.npz")
        Z[fi] = ({"jpg": z["jpg"], "off": z["off"]}, z["pick"].shape[1])
    calls = [(r, [int(c) for c in grp]) for r in range(int(rounds)) for grp in rng.permutation(len(ex)).reshape(-1, 8)]
    item = {"type": "object", "properties": {"frame": {"type": "integer"}, "place": {"type": "string"}, "progress": {"type": "integer"}}, "required": ["frame", "place", "progress"]}
    schema = {"type": "object", "properties": {"frames": {"type": "array", "items": item}}, "required": ["frames"]}

    def one(call):
        r, grp = call
        msg = [{"type": "text", "text": f'A student is learning to play Super Mario 64 from the screen and the controller only. Overall objective: {r4.BRIEF} It is inside the course Bob-omb Battlefield and its current plan step is "{STEP}". Below are 8 frames from its own play, each from a different moment of a different game, in random order.'}]
        for i, c in enumerate(grp):
            m = M[ex[c][r % 3]]
            zz, G = Z[int(m[0])]
            msg += [{"type": "text", "text": f"Frame {i}:"}, P7.image(zz, int(m[2]), int(m[1]), G)]
        msg.append({"type": "text", "text": 'Answer with JSON: "frames": one entry per frame, each {"frame": its number, "place": where in the course Mario is, a few words, "progress": an integer from 0 to 100, how far along the way to completing this plan step Mario is in that frame (0 = as far from completing it as one can be in this course, 100 = step complete)}.'})
        try:
            out = C7.chat(url, msg, schema)["frames"]
        except Exception as e:
            out = []
            print("failed", r, e, flush=True)
        return {"round": r, "places": grp, "out": out}

    with ThreadPoolExecutor(int(workers)) as ex_:
        res = []
        for k, o in enumerate(ex_.map(one, calls)):
            res.append(o)
            print(k, o["out"][:2], flush=True)
            (OUT / "r8_rank.json").write_text(json.dumps(res), encoding="utf-8")


def spearman(a, b):
    r = lambda v: np.argsort(np.argsort(v)).astype(float)
    return float(np.corrcoef(r(a), r(b))[0, 1])


def score():
    d = np.load(OUT / "r8_places.npz")
    lab, M = d["lab"], d["M"]
    K = lab.max() + 1
    S, names = [[] for _ in range(K)], [Counter() for _ in range(K)]
    bad = 0
    for call in json.loads((OUT / "r8_rank.json").read_text(encoding="utf-8")):
        v = {o["frame"]: o for o in call["out"] if 0 <= o["frame"] < 8}
        if len(v) < 8 or np.std([v[i]["progress"] for i in range(8)]) == 0:
            bad += 1
            continue
        p = np.array([v[i]["progress"] for i in range(8)], float)
        for i, c in enumerate(call["places"]):
            S[c].append((p[i] - p.mean()) / p.std()); names[c][v[i]["place"].lower()] += 1
    s = np.array([np.mean(v) if v else np.nan for v in S])
    dist = np.array([np.linalg.norm(M[lab == c][:, 3:6] - KING, axis=1).mean() for c in range(K)])
    y = np.array([M[lab == c, 4].mean() for c in range(K)])
    ok = ~np.isnan(s)
    rng = np.random.default_rng(0)
    for name, t in (("minus distance to King Bob-omb", -dist), ("y", y)):
        rho = spearman(s[ok], t[ok])
        null = np.array([spearman(rng.permutation(s[ok]), t[ok]) for _ in range(10000)])
        print(f"Spearman(coach place score, {name}) = {rho:+.3f}, permutation p = {(null >= rho).mean():.4f}, places {int(ok.sum())}, unusable calls {bad}")
    D = np.load(OUT / "r8_closure.npy") if (OUT / "r8_closure.npy").exists() else np.full(len(lab), np.nan)
    for c in np.argsort(-np.where(ok, s, -9)):
        m = lab == c
        print(f"place {c:2d} coach {s[c]:+.2f} dist {dist[c]:6.0f} y {y[c]:5.0f} xz {int(np.median(M[m, 3])):6d} {int(np.median(M[m, 5])):6d} share {m.mean():.3f} D {np.nanmean(D[m]):4.1f} | {names[c].most_common(1)[0][0] if names[c] else ''}")


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
