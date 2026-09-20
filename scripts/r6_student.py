import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from couch.perception.encoder import Encoder, prep
from scripts import r4_coach as r4
from scripts import r6_field as F6

OUT = ROOT / "runs/r6"
ZD = "runs/r6/z_side+runs/r6/z_dist"
GOALS = "0:middle-left,right;1:near-far"
CELLS = np.array([(j + 2) * 5 + i + 2 for i, j in F6.DIRS8])


def pooled(enc, rgb):
    patches, cls = enc(prep(rgb, enc.device))
    g = patches.float().view(len(rgb), enc.R, enc.C, -1).permute(0, 3, 1, 2)
    return torch.cat([cls.float(), torch.nn.functional.adaptive_avg_pool2d(g, (3, 4)).flatten(1)], 1)


def dino(names):
    have = {}
    for p in sorted(OUT.glob("dino*.npz")):
        z = np.load(p)
        have.update(zip(z["names"].tolist(), z["f"]))
    todo = [n for n in names if n not in have]
    if todo:
        enc = Encoder("cuda")
        dirs = [r4.CLIPS] + sorted(OUT.glob("p*/clips"))
        new = []
        for i, n in enumerate(todo):
            z = np.load(next(d / f"{n}.npz" for d in dirs if (d / f"{n}.npz").exists()))
            clip = (z["jpg"], z["off"])
            rgb = np.stack([r4.frame(clip, min(199, 10 * w + 10))[..., ::-1] for w in range(20)])
            new.append(pooled(enc, rgb).cpu().numpy().astype(np.float16))
            if i % 100 == 0:
                print("dino", i, flush=True)
        np.savez(OUT / f"dino_{len(list(OUT.glob('dino*.npz')))}.npz", f=np.stack(new), names=np.array(todo))
        have.update(zip(todo, new))
    return np.stack([have[n] for n in names])


def clips(sub, *rolls):
    dst = OUT / sub / "clips"
    dst.mkdir(parents=True, exist_ok=True)
    for r in rolls:
        z = np.load(OUT / f"roll_{r}.npz")
        tel, act, jpg, off = z["tel"], z["act"], z["jpg"].ravel(), z["off"]
        games, seed = act.shape[1], int(r.split("_")[-1])
        for g in range(games):
            for c in range(act.shape[0] // 200):
                parts = [np.zeros(0, np.uint8)] * 200
                for w in range(20):
                    k = min(act.shape[0] // 10 - 1, 20 * c + w + 1) * games + g
                    parts[min(199, 10 * w + 10)] = jpg[off[k]:off[k + 1]]
                np.savez(dst / f"prac{seed % 2}_{r.replace('_', '')}x{g}_{c:03d}.npz", jpg=np.concatenate(parts), off=np.cumsum([0] + [len(x) for x in parts]), act=act[200 * c:200 * c + 200, g].astype(np.int8), tel=tel[200 * c:200 * c + 200, g])
    print(len(list(dst.glob("*.npz"))), "practice clips")


def ridge(A, Y, lam):
    A, Y = torch.as_tensor(A, dtype=torch.float64, device="cuda"), torch.as_tensor(Y, dtype=torch.float64, device="cuda")
    return torch.linalg.solve(A.T @ A + lam * torch.eye(A.shape[1], dtype=torch.float64, device="cuda"), A.T @ Y).float().cpu().numpy()


def fit(tag="s1", H="1", lam_b="1000", buttons="0", extra=""):
    H = int(H)
    cands = [(d, b) for b in ([0] + [int(x) for x in buttons.split(",") if int(x)]) for d in range(8)]
    zd = ZD if not extra else "+".join(f"{d},runs/r6/{extra}/{Path(d).name}" for d in ZD.split("+"))
    names, train, test, Z, W, inter, _, _ = F6.setup(zd, GOALS, 32, 16)
    L = F6.logs()
    f = dict(zip(names, dino(names).astype(np.float32)))
    ftr = np.concatenate([f[n] for n in train])
    fm, fs = ftr.mean(0), ftr.std(0) + 1e-6
    ztr = np.concatenate([Z[n] for n in train])
    fold = np.concatenate([[i % 3] * 20 for i in range(len(train))])
    A = (ftr - fm) / fs
    cv = {}
    for lam in (1e3, 1e4, 1e5):
        r = []
        for k in range(3):
            P = A[fold == k] @ ridge(A[fold != k], ztr[fold != k], lam)
            r.append(1 - ((ztr[fold == k] - P) ** 2).mean() / ztr[fold == k].var(0).mean())
        cv[lam] = float(np.mean(r))
    lam = max(cv, key=cv.get)
    head = ridge(A, ztr, lam)
    Zh = {n: ((f[n] - fm) / fs) @ head for n in names}
    zte, zhte = np.concatenate([Z[n] for n in test]), np.concatenate([Zh[n] for n in test])
    Fa = {n: F6.feats(L[n][0]) for n in names}
    um = np.concatenate([Fa[n] for n in train])
    um, us = um.mean(0), um.std(0) + 1e-6
    def cand(d, b):
        v = F6.held(*F6.DIRS8[d])
        if b:
            v[25 + 2 * b] = .3
            v[26 + 2 * b] = 1
        return (v - um) / us

    UD = np.stack([cand(d, b) for d, b in cands])

    def X(z, u):
        return np.concatenate([np.ones((len(z), 1), np.float32), z, u, (z[:, inter, None] * u[:, None, :]).reshape(len(z), -1)], 1)

    def rows(state, target, clips, packet=None):
        z, u, y = [], [], []
        for n in clips:
            m = n if packet is None else packet[n]
            e = list(range(19 - H))
            z.append(state[m][e]); y.append(target[m][[w + H for w in e]] - target[m][e]); u.append((Fa[n][e] - um) / us)
        return np.concatenate(z), np.concatenate(u), np.concatenate(y)

    rng = np.random.default_rng(0)
    perm = {}
    for p in sorted({F6.identity(n)[0] for n in train}):
        c = [n for n in train if F6.identity(n)[0] == p]
        perm.update(dict(zip(c, rng.permutation(c))))
    z, u, y = rows(Z, Z, train)
    w = np.sum([v / (y @ v).std() for v in W.values()], 0)
    B = {"true": F6.solve(X(z, u), y, float(lam_b)) @ w}
    zs, us_, ys = rows(Z, Z, train, perm)
    B["shuffle"] = F6.solve(X(zs, us_, ), ys, float(lam_b)) @ w
    if extra:
        zs, us_, ys = rows(Z, Z, train, {n: perm[n] if n.startswith("prac") else n for n in train})
        B["pracshuffle"] = F6.solve(X(zs, us_), ys, float(lam_b)) @ w
    report_n = {"train_clips": len(train), "practice_clips": sum(n.startswith("prac") for n in train)}
    pairs = [(n, k) for n in test for k in range(19 - H) if not np.any(L[n][1]["level"][10 * k:min(199, 10 * (k + H) + 10) + 1] != 16)]
    rel = np.array([F6.geometry(L[n][1], 10 * k + 10)[0] for n, k in pairs])
    report = {"tag": tag, "H": H, **report_n, "head_lam": lam, "head_cv_r2": cv, "head_test_r2": float(1 - ((zte - zhte) ** 2).mean() / zte.var(0).mean()), "goal_corr_test": float(np.corrcoef(zte @ w, zhte @ w)[0, 1])}
    for state, S in (("coach_state", Z), ("student_state", Zh)):
        s = np.stack([S[n][k] for n, k in pairs]).astype(np.float32)
        for arm, b in B.items():
            q = np.stack([X(s, np.repeat(UD[d:d + 1], len(s), 0)) @ b for d in range(len(cands))], 1)
            report[f"cos_{state}_{arm}"] = float(np.cos(F6.THETA[q[:, :8].argmax(1)] - rel).mean())
            if state == "student_state":
                report[f"button_pick_rate_{arm}"] = float((q.argmax(1) >= 8).mean())
                st = np.concatenate([Zh[n][:19 - H] for n in train]).astype(np.float32)
                qt = np.stack([X(st, np.repeat(UD[d:d + 1], len(st), 0)) @ b for d in range(len(cands))], 1)
                report[f"spread_{arm}"] = float(np.median(qt.max(1) - qt.mean(1)))
    print(json.dumps(report, indent=1))
    (OUT / f"student_{tag}.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    torch.save({"fm": fm, "fs": fs, "head": head, "B": B, "UD": UD, "inter": inter, "cands": cands, "spread": {k: report[f"spread_{k}"] for k in B}}, OUT / f"student_{tag}.pt")


def roll(tag="s1", arm="true", games="32", ticks="1200", seed="0", adapter="0", eps="0.1", temp="0"):
    from couch.adapter.fleet import make
    games, ticks, seed, eps = int(games), int(ticks), int(seed), float(eps)
    a = torch.load(OUT / f"student_{tag}.pt", weights_only=False)
    enc = Encoder("cuda")
    dev = enc.device
    fm, fs, head = (torch.as_tensor(a[k], device=dev) for k in ("fm", "fs", "head"))
    UD = torch.as_tensor(a["UD"], device=dev)
    sign, key = (-1, "true") if arm == "away" else (1, arm)
    b = None if arm == "random" else sign * torch.as_tensor(a["B"][key], dtype=torch.float32, device=dev)
    inter, cands = a["inter"], np.array(a.get("cands", [(d, 0) for d in range(8)]))
    tau = float(temp) * a["spread"][key] if float(temp) and arm != "random" else 0
    import cv2
    rng = np.random.default_rng([seed, 7])
    torch.manual_seed(seed)
    env = make(games, OUT / "sims" / f"{tag}_{arm}_{seed}", seed, shards=2, adapters=(int(adapter),), buttons=r4.BUTTONS, episode_ticks=ticks + 10, stagger=False, exe=r4.EXE)
    tel, acts, jpg, qs = [], [], [], []
    try:
        view = env.frames.copy()
        stick = np.full(games, 12)
        for t in range(ticks):
            if t % 10 == 0:
                pick = rng.integers(0, len(cands), games)
                jpg.append([cv2.imencode(".jpg", f[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])[1] for f in view])
                if b is not None:
                    z = ((pooled(enc, view) - fm) / fs) @ head
                    q = []
                    for d in range(len(cands)):
                        u = UD[d:d + 1].expand(games, -1)
                        x = torch.cat([torch.ones(games, 1, device=dev), z, u, (z[:, inter, None] * u[:, None, :]).flatten(1)], 1)
                        q.append(x @ b)
                    q = torch.stack(q, 1)
                    qs.append(q.cpu().numpy())
                    greedy = (torch.multinomial(torch.softmax((q - q.max(1, keepdim=True).values) / tau, 1), 1)[:, 0] if tau else q.argmax(1)).cpu().numpy()
                    pick = np.where(rng.random(games) < eps, pick, greedy)
                stick, button = CELLS[cands[pick, 0]], cands[pick, 1]
            act = np.zeros((games, 4), int)
            act[:, 0] = stick
            if t % 10 < 3:
                act[np.flatnonzero(button), button[button > 0]] = 1
            tel.append(env.telem()); acts.append(act)
            view = env.step(act).copy()
        tel.append(env.telem())
    finally:
        env.close()
    tel = np.asarray(tel)
    d = np.where(tel["level"] == 16, np.hypot(tel["x"] - r4.DOOR[0], tel["z"] - r4.DOOR[1]), np.inf)
    out = {"tag": tag, "arm": arm, "seed": seed, "games": games, "ticks": ticks, "eps": eps, "temp": float(temp), "closest": np.sort(d.min(0)).round(0).tolist(), "median_closest": float(np.median(d.min(0))), "entries": int(np.any(tel["level"] == 6, 0).sum()), "levels": sorted(set(tel["level"].ravel().astype(int).tolist()))}
    out["dialog_ticks_frac"] = float(np.isin(tel["action"], [k for k, v in r4.NAMES.items() if "DIALOG" in v]).mean())
    out["button_frac"] = float((np.asarray(acts)[:, :, 1:] > 0).any(2).mean())
    flat = np.concatenate([np.concatenate(row) for row in jpg])
    np.savez(OUT / f"roll_{tag}_{arm}_{seed}.npz", tel=tel, act=np.asarray(acts), q=np.asarray(qs), jpg=flat, off=np.cumsum([0] + [len(x) for row in jpg for x in row]))
    print(json.dumps(out))
    with open(OUT / "rolls.jsonl", "a") as fh:
        fh.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
