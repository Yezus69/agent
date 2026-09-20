import json
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import r4_coach as r4

OUT = ROOT / "runs/r6"
DIRS8 = [(0, 2), (2, 2), (2, 0), (2, -2), (0, -2), (-2, -2), (-2, 0), (-2, 2)]
THETA = np.array([np.arctan2(i, j) for i, j in DIRS8])


def identity(name):
    m = re.match(r"^([A-Za-z]+)(\d)_", name)
    return m.group(1), int(m.group(2))


def logs():
    dirs = [r4.CLIPS] + sorted(OUT.glob("p*/clips"))
    path = OUT / ("logs.pkl" if len(dirs) == 1 else f"logs_{len(dirs)}.pkl")
    if path.exists():
        return pickle.load(open(path, "rb"))
    out = {}
    for p in sorted(q for d in dirs for q in d.glob("*.npz")):
        z = np.load(p)
        out[p.stem] = (z["act"].astype(int), z["tel"])
    OUT.mkdir(parents=True, exist_ok=True)
    pickle.dump(out, open(path, "wb"))
    return out


def feats(a, shift=0):
    a = np.roll(a, shift, 0)
    on = np.zeros((200, 3), bool)
    on[1:] = (a[1:, 1:] > 0) & (a[:-1, 1:] == 0)
    out = []
    for w in range(19):
        s, o = a[10 * w + 10:10 * w + 20], on[10 * w + 10:10 * w + 20]
        b = []
        for j in range(3):
            b += [(s[:, j + 1] > 0).mean(), o[:, j].sum()]
        out.append(np.r_[np.bincount(s[:, 0], minlength=25) / 10, (s[:, 0] % 5 - 2).mean(), (s[:, 0] // 5 - 2).mean(), b])
    return np.array(out, np.float32)


def held(i, j):
    h = np.zeros(25)
    h[(j + 2) * 5 + i + 2] = 1
    return np.r_[h, i, j, np.zeros(6)].astype(np.float32)


def geometry(tel, t):
    dx, dz = r4.DOOR[0] - tel["x"][t].astype(float), r4.DOOR[1] - tel["z"][t].astype(float)
    rel = (np.arctan2(-dx, dz) - (-tel["cam_yaw"][t].astype(float) * np.pi / 32768 + np.pi) + np.pi) % (2 * np.pi) - np.pi
    return rel, np.hypot(dx, dz)


def frustum(tel, t):
    view = np.array([tel["focus"][t][0] - tel["cam"][t][0], tel["focus"][t][2] - tel["cam"][t][2]], float)
    target = np.array([r4.DOOR[0] - tel["cam"][t][0], r4.DOOR[1] - tel["cam"][t][2]], float)
    den = np.linalg.norm(view) * np.linalg.norm(target) + 1e-9
    return bool(np.arccos(np.clip(view @ target / den, -1, 1)) < np.pi / 6)


def solve(X, y, lam):
    reg = lam * np.eye(X.shape[1], dtype=np.float64)
    reg[0, 0] = 0
    return np.linalg.solve(X.T.astype(np.float64) @ X + reg, X.T.astype(np.float64) @ y)


def setup(zdirs, goals, dim, k):
    from safetensors import safe_open
    from transformers import AutoTokenizer
    snap = next(p for p in (Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots").iterdir() if p.is_dir())
    idx = json.load(open(snap / "model.safetensors.index.json"))["weight_map"]
    with safe_open(str(snap / idx["lm_head.weight"]), "pt") as f:
        U = f.get_tensor("lm_head.weight").float().numpy()
    tok = AutoTokenizer.from_pretrained(snap, local_files_only=True)
    vocab = np.array([bool(re.fullmatch(r" [a-z]{3,}", tok.decode([i]))) for i in range(U.shape[0])])
    centre = U[vocab].mean(0)

    def row(word):
        ids = [tok.encode(" " + v, add_special_tokens=False) for v in (word, word.capitalize())]
        ids = [i[0] for i in ids if len(i) == 1]
        assert ids, word
        return np.mean([U[i] - centre for i in ids], 0)

    parts, names = [], None
    for zd in zdirs.split("+"):
        raw = {p.stem: np.load(p)["h"].astype(np.float32) for sub in zd.split(",") for p in sorted((ROOT / sub).glob("*.npz"))}
        names = sorted(raw) if names is None else sorted(set(names) & set(raw))
        parts.append(raw)
    train = [n for n in names if identity(n)[1] in (0, 1)]
    test = [n for n in names if identity(n)[1] == 2]
    Z, comps, inter = {n: [] for n in names}, [], []
    for pi, raw in enumerate(parts):
        pca = PCA(dim, svd_solver="randomized", random_state=0).fit(np.concatenate([raw[n] for n in train]))
        sd = pca.transform(np.concatenate([raw[n] for n in train])).std(0)
        comps.append(pca.components_ / sd[:, None])
        inter += list(range(pi * dim, pi * dim + k))
        for n in names:
            Z[n].append(pca.transform(raw[n]) / sd)
    Z = {n: np.concatenate(v, 1).astype(np.float32) for n, v in Z.items()}
    del parts
    W = {}
    for g in goals.split(";"):
        pi, spec = g.split(":")
        plus, _, minus = spec.partition("-")
        v = np.mean([row(w) for w in plus.split(",")], 0) - (np.mean([row(w) for w in minus.split(",")], 0) if minus else 0)
        w = np.zeros(dim * len(comps), np.float32)
        w[int(pi) * dim:(int(pi) + 1) * dim] = np.linalg.pinv(comps[int(pi)]).T @ v
        W[g] = w
    return names, train, test, Z, W, inter, lambda pi, v: np.r_[np.zeros(int(pi) * dim), np.linalg.pinv(comps[int(pi)]).T @ v, np.zeros((len(comps) - int(pi) - 1) * dim)].astype(np.float32), row


def main(zdirs="runs/r5/tangent/z", tag="verb", goals="0:approaching,entering", dim="64", k="32", nulls="200", filter_train="0", hs="1,3,5", train_policies="babble,phases,nitrogen", alts=""):
    dim, k, nulls = int(dim), int(k), int(nulls)
    L = logs()
    names, train, test, Z, W, inter, pull, row = setup(zdirs, goals, dim, k)
    train = [n for n in train if identity(n)[0] in train_policies.split(",")]
    names = train + test
    F = {n: feats(L[n][0]) for n in names}
    um = np.concatenate([F[n] for n in train])
    um, us = um.mean(0), um.std(0) + 1e-6
    UD = np.stack([(held(i, j) - um) / us for i, j in DIRS8])
    policy = {n: identity(n)[0] for n in names}
    rng = np.random.default_rng(0)
    out = []

    def X(z, u, bil):
        cols = [np.ones((len(z), 1), np.float32), z, u]
        if bil:
            cols.append((z[:, inter, None] * u[:, None, :]).reshape(len(z), -1))
        return np.concatenate(cols, 1)

    for H in map(int, hs.split(",")):
        elig = {}
        for n in names:
            tel = L[n][1]
            elig[n] = [w for w in range(19 - H) if (filter_train == "0" and identity(n)[1] != 2) or not np.any(tel["level"][10 * w:min(199, 10 * (w + H) + 10) + 1] != 16)]

        def rows(clips, shift=None, packet=None):
            z, u, y = [], [], []
            for n in clips:
                e = elig[n]
                if not e:
                    continue
                q = Z[n if packet is None else packet[n]]
                f = F[n] if shift is None else feats(L[n][0], shift[n])
                z.append(q[e]); y.append(q[[w + H for w in e]] - q[e]); u.append((f[e] - um) / us)
            return np.concatenate(z), np.concatenate(u), np.concatenate(y)

        z, u, y = rows(train)
        tz, tu, ty = rows(test)
        tmeta = np.concatenate([[n] * len(elig[n]) for n in test])
        pairs = [(n, w) for n in test for w in elig[n]]
        trel = np.array([geometry(L[n][1], 10 * w + 10)[0] for n, w in pairs])
        tprog = np.array([geometry(L[n][1], 10 * w + 10)[1] - geometry(L[n][1], min(199, 10 * (w + H) + 10))[1] for n, w in pairs])
        tfr = np.array([frustum(L[n][1], 10 * w + 10) for n, w in pairs])
        gtr = np.array([geometry(L[n][1], 10 * w + 10)[1] for n in train for w in elig[n]])
        goal = dict(W)
        if len(W) > 1:
            goal["SUM"] = np.sum([w / (y @ w).std() for w in W.values()], 0)
        goal["ORACLE"] = solve(np.c_[np.ones(len(z)), z], -gtr[:, None] / gtr.std(), 10.0)[1:, 0]
        fold = np.concatenate([[train.index(n) % 3] * len(elig[n]) for n in train])
        lam = {}
        for bil in (False, True):
            A, sc = X(z, u, bil), {}
            for l in (10.0, 100.0, 1000.0, 10000.0):
                sc[l] = np.mean([1 - np.mean((y[fold == f] - A[fold == f] @ solve(A[fold != f], y[fold != f], l)) ** 2) / np.mean((y[fold == f] - y[fold != f].mean(0)) ** 2) for f in range(3)])
            lam[bil] = max(sc, key=sc.get)
        TD = [X(tz, np.repeat(UD[d:d + 1], len(tz), 0), True) for d in range(8)]
        nglobal = 1 + z.shape[1] + u.shape[1]

        def choose(B, w, bil=True):
            q = np.stack([(TD[d] if bil else TD[d][:, :nglobal]) @ (B @ w) for d in range(8)], 1)
            return np.cos(THETA[q.argmax(1)] - trel)

        opt = np.max(np.cos(THETA[None] - trel[:, None]), 1)
        subsets = {"all": np.ones(len(trel), bool), "in_view": tfr, "out_of_view": ~tfr}
        const = {s: max(float(np.cos(t - trel[m]).mean()) for t in THETA) for s, m in subsets.items()}
        Bg = solve(X(z, u, False), y, lam[False])
        B = solve(X(z, u, True), y, lam[True])
        Bz = solve(np.c_[np.ones(len(z)), z], y, 100.0)
        r2 = lambda P: float(np.mean(1 - ((ty - P) ** 2).mean(0) / ((ty - y.mean(0)) ** 2).mean(0)))
        fit = {"r2_state_only": r2(np.c_[np.ones(len(tz)), tz] @ Bz), "r2_global": r2(X(tz, tu, False) @ Bg), "r2_bilinear": r2(X(tz, tu, True) @ B)}
        shifted = []
        for _ in range(nulls):
            zs, us_, ys = rows(train, shift={n: int(rng.integers(30, 171)) for n in train})
            shifted.append(solve(X(zs, us_, True), ys, lam[True]))
        packets = []
        for _ in range(min(nulls, 50)):
            perm = {}
            for p in set(policy.values()):
                groups = {}
                for n in train:
                    if policy[n] == p and elig[n]:
                        groups.setdefault(len(elig[n]), []).append(n)
                for g in groups.values():
                    perm.update(dict(zip(g, rng.permutation(g))))
            zs, us_, ys = rows([n for n in train if n in perm], packet=perm)
            packets.append(solve(X(zs, us_, True), ys, lam[True]))
        uniq = np.unique(tmeta)
        ix = {c: np.flatnonzero(tmeta == c) for c in uniq}
        rw = rng.normal(size=(200, z.shape[1]))
        adv = X(tz, tu, True) @ B - np.c_[np.ones(len(tz)), tz] @ Bz
        for g, w in goal.items():
            c = choose(B, w)
            boot = np.array([np.concatenate([c[ix[q]] for q in rng.choice(uniq, len(uniq))]).mean() for _ in range(1000)])
            ns = np.array([choose(Bs, w).mean() for Bs in shifted])
            npk = np.array([choose(Bs, w).mean() for Bs in packets])
            nr = np.array([choose(B, x).mean() for x in rw])
            head = opt.mean() - const["all"]
            r = {"tag": tag, "H": H, "goal": g, "n": int(len(c)), "n_in_view": int(tfr.sum()), "lam": lam[True], **fit, "cos": float(c.mean()), "ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))], "global_cos": float(choose(Bg, w, False).mean()), "const": const["all"], "opt": float(opt.mean()), "recovery": float((c.mean() - const["all"]) / head), "recovery_lo": float((np.percentile(boot, 2.5) - const["all"]) / head), "shift_mean": float(ns.mean()), "shift_p99": float(np.percentile(ns, 99)), "shift_p": float((1 + np.sum(ns >= c.mean())) / (1 + len(ns))), "packet_max": float(npk.max()), "random_w_p99": float(np.percentile(nr, 99)), "auc_progress": float(roc_auc_score(tprog > 0, adv @ w))}
            for s, m in subsets.items():
                r[f"cos_{s}"] = float(c[m].mean()); r[f"const_{s}"] = const[s]
            out.append(r)
            print(json.dumps(r), flush=True)
        if alts:
            from itertools import combinations, product
            per = []
            for g, a in zip(goals.split(";"), alts.split(";")):
                pi, spec = g.split(":")
                plus, _, minus = spec.partition("-")
                words = a.split(",")
                opts = []
                for P in combinations(words, len(plus.split(","))):
                    for M in combinations([x for x in words if x not in P], len(minus.split(","))):
                        v = pull(pi, np.mean([row(x) for x in P], 0) - np.mean([row(x) for x in M], 0))
                        opts.append(("+".join(P) + "-" + "+".join(M), v / (y @ v).std()))
                per.append(opts)
            perms = sorted(((float(choose(B, np.sum([v for _, v in combo], 0)).mean()), " | ".join(nm for nm, _ in combo)) for combo in product(*per)), reverse=True)
            true = " | ".join(g.split(":")[1].replace(",", "+") for g in goals.split(";"))
            r = {"tag": tag, "H": H, "wordperm_n": len(perms), "true": true, "true_rank": 1 + [nm for _, nm in perms].index(true), "top5": perms[:5], "median": perms[len(perms) // 2][0], "bottom3": perms[-3:]}
            out.append(r)
            print(json.dumps(r), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"field_{tag}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


def quality():
    L = logs()
    S, D, ang, dist = [], [], [], []
    for p in sorted((OUT / "z_side").glob("*.npz")):
        ls, ld, tel = np.load(p)["logp"].astype(float), np.load(OUT / "z_dist" / p.name)["logp"].astype(float), L[p.stem][1]
        for w in range(20):
            t = min(199, 10 * w + 10)
            if tel["level"][t] != 16:
                continue
            view = np.array([tel["focus"][t][0] - tel["cam"][t][0], tel["focus"][t][2] - tel["cam"][t][2]], float)
            tg = np.array([r4.DOOR[0] - tel["cam"][t][0], r4.DOOR[1] - tel["cam"][t][2]], float)
            S.append(ls[w]); D.append(ld[w]); ang.append(np.arctan2(view[0] * tg[1] - view[1] * tg[0], view @ tg)); dist.append(geometry(tel, t)[1])
    S, D, ang, dist = map(np.asarray, (S, D, ang, dist))
    fr = np.abs(ang) < np.pi / 6
    print("frames", len(S), "in view", round(float(fr.mean()), 3))
    print("not in view, AUC of logp(none)", round(roc_auc_score(~fr, S[:, 3]), 3))
    print("in view, corr(logp right - left, signed angle)", round(float(np.corrcoef(S[fr, 2] - S[fr, 0], ang[fr])[0, 1]), 3))
    print("corr(logp near - far, -distance)", round(float(np.corrcoef(D[:, 0] - D[:, 1], -dist)[0, 1]), 3))


if __name__ == "__main__":
    quality() if sys.argv[1:] == ["quality"] else main(*sys.argv[1:])


