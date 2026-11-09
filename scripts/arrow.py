import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ladder import POST
from one import load_net

GP_LAND = 0x0080023C
KS = (30, 150, 600)


def telemetry(run):
    zs, nxt = [], None
    for f in sorted(Path(run).glob("telem/t*.npz")):
        k = int(f.stem[1:])
        if nxt is not None and k != nxt:
            break
        with np.load(f) as z:
            zs.append({c: z[c] for c in ("level", "pos", "health", "action", "stars")})
        nxt = k + len(zs[-1]["level"])
    return {c: np.concatenate([z[c] for z in zs]) for c in zs[0]} if zs else None


def feats(net, h, dev):
    with torch.no_grad():
        return net.fast_x(torch.as_tensor(h, device=dev).float()).double()


def pair_stats(x, lid, lit, ks=KS, stride=3):
    D = x.shape[1]
    mu, C, n = torch.zeros(D, dtype=x.dtype, device=x.device), torch.zeros(D, D, dtype=x.dtype, device=x.device), 0
    lid, lit = torch.as_tensor(lid, device=x.device), torch.as_tensor(lit, device=x.device)
    for k in ks:
        t = torch.arange(k, len(x), stride, device=x.device)
        t = t[(lid[t] == lid[t - k]) & lit[t] & lit[t - k]]
        d = x[t] - x[t - k]
        mu += d.sum(0)
        C += d.T @ d
        n += len(d)
    return mu, C, n


def solve(mu, C, n, lam):
    C, mu = C / n, mu / n
    return torch.linalg.solve(C + lam * C.diagonal().mean() * torch.eye(len(C), dtype=C.dtype, device=C.device), mu)


def jumps(h, lid, lit, s=20):
    d = np.full(len(h), np.nan)
    ok = (lid[s:] == lid[:-s]) & lit[s:] & lit[:-s]
    d[s:][ok] = h[s:][ok] - h[:-s][ok]
    return d


def events(z, thr, gap=300):
    out, last = [], -10 ** 9
    for t in np.flatnonzero(np.nan_to_num(z, nan=-1) > thr):
        if t - last > gap:
            out.append(t)
            last = t
        elif z[t] > z[out[-1]]:
            out[-1] = t
    return np.asarray(out, np.int64)


def truth(D, body, ticks, lid):
    i0, i1 = int(ticks[0]), int(ticks[-1]) + 1
    if D is None or i1 > len(D["level"]):
        return None
    lv, pos, act, hp, st = (D[k][i0:i1, body] for k in ("level", "pos", "action", "health", "stars"))
    course = lv == 9
    dp = np.hypot(pos[:, 0] - POST[0], pos[:, 2] - POST[1])
    land = (act == GP_LAND) & ~np.r_[False, act[:-1] == GP_LAND] & course
    post = land & (dp < 60) & (pos[:, 1] > 800)
    rel, per = [], defaultdict(list)
    for t in np.flatnonzero(post):
        per[int(lid[t])].append(t)
    for v in per.values():
        if len(v) >= 3:
            rel.append(v[2])
    hurt = np.flatnonzero(course[1:] & ((hp[1:] >> 8) < (hp[:-1] >> 8))) + 1
    star = np.flatnonzero(st[1:] > st[:-1]) + 1
    return {"post": np.flatnonzero(post), "other": np.flatnonzero(land & ~post), "release": np.asarray(rel, np.int64), "hurt": hurt, "star": star, "course": course}


def peak(z, t, lo, hi):
    w = z[max(0, t + lo):t + hi]
    w = w[np.isfinite(w)]
    return float(w.max()) if len(w) else np.nan


def auc(pos, neg):
    pos, neg = np.asarray(pos)[np.isfinite(pos)], np.asarray(neg)[np.isfinite(neg)]
    if not len(pos) or not len(neg):
        return None
    r = np.argsort(np.argsort(np.r_[pos, neg]))
    return round(float((r[:len(pos)].sum() - len(pos) * (len(pos) - 1) / 2) / (len(pos) * len(neg))), 4)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("out")
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--lams", default="0.001,0.01,0.1")
    ap.add_argument("--thr", type=float, default=4.0)
    ap.add_argument("--dev", default="cuda:0")
    a = ap.parse_args()
    dev = torch.device(a.dev)
    net, _ = load_net(a.ckpt, dev)
    files = sorted(p for d in a.dirs for p in Path(d).glob("**/star_windows/*.npz"))
    tele, data = {}, []
    for f in files:
        run = f.parent.parent
        if run not in tele:
            tele[run] = telemetry(run)
        z = np.load(f)
        h, lid, lit, ticks, bodies = z["h"], z["lid"], z["lit"], z["ticks"], z["bodies"]
        cols = []
        for j in range(h.shape[1]):
            x = feats(net, h[:, j], dev)
            cols.append({"st": pair_stats(x, lid[:, j], lit[:, j]), "h": h[:, j], "lid": lid[:, j], "lit": lit[:, j],
                         "tr": truth(tele[run], int(bodies[j]), ticks, lid[:, j]), "body": int(bodies[j]), "at": int(z["at"]) - int(ticks[0]) if j == 0 else None})
        data.append({"run": str(run), "file": f.name, "cols": cols})
        print(json.dumps({"loaded": f.name, "run": run.name}), flush=True)
    runs = sorted({d["run"] for d in data})
    summary = {"windows": len(files), "runs": len(runs), "ks": KS, "thr": a.thr, "by_lam": {}}
    for lam in [float(v) for v in a.lams.split(",")]:
        R = defaultdict(list)
        n_ev, n_hours, near = 0, 0.0, defaultdict(int)
        for r in runs:
            tr_cols = [c for d in data if d["run"] != r for c in d["cols"]]
            mu = sum(c["st"][0] for c in tr_cols)
            C = sum(c["st"][1] for c in tr_cols)
            n = sum(c["st"][2] for c in tr_cols)
            w = solve(mu, C, n, lam)
            dj = np.concatenate([jumps((feats(net, c["h"], dev) @ w).cpu().numpy(), c["lid"], c["lit"]) for c in tr_cols[::3]])
            sd = float(np.nanstd(dj))
            for d in [d for d in data if d["run"] == r]:
                for c in d["cols"]:
                    hh = (feats(net, c["h"], dev) @ w).cpu().numpy()
                    z = jumps(hh, c["lid"], c["lit"]) / sd
                    ev = events(z, a.thr)
                    T = c["tr"]
                    if T is None:
                        continue
                    n_ev += len(ev)
                    n_hours += float(T["course"].sum()) / 36000
                    for t in ev:
                        tags = [k for k, lo, hi in (("release", -20, 150), ("star", -50, 150), ("post", -10, 50), ("hurt", -10, 30)) if any(lo <= t - u <= hi for u in T[k])]
                        near[tags[0] if tags else ("course" if T["course"][t] else "outside")] += 1
                    for k, lo, hi in (("release", 0, 150), ("star", -50, 150), ("post", 0, 50), ("other", 0, 50), ("hurt", 0, 30)):
                        R[k] += [peak(z, int(u), lo, hi) for u in T[k] if not (k == "post" and u in set(T["release"].tolist()))]
                    rng = np.random.default_rng(len(R["rand"]))
                    ok = np.flatnonzero(T["course"][:len(z) - 60])
                    R["rand"] += [peak(z, int(u), 0, 50) for u in rng.choice(ok, size=min(200, len(ok)), replace=False)] if len(ok) else []
                    R["found"] += [float(any(0 <= e - u <= 150 for e in ev)) for u in T["release"]]
        summary["by_lam"][lam] = {
            "releases": len(R["found"]), "releases_found": int(sum(R["found"])),
            "events_per_course_bh": round(n_ev / max(n_hours, 1e-9), 2), "course_bh": round(n_hours, 2), "events_near": dict(near),
            "median_peak_z": {k: (round(float(np.nanmedian(R[k])), 2) if len(R[k]) else None) for k in ("release", "star", "post", "other", "hurt", "rand")},
            "n": {k: len(R[k]) for k in ("release", "star", "post", "other", "hurt", "rand")},
            "auc_release_vs_rand": auc(R["release"], R["rand"]), "auc_post_vs_other_pound": auc(R["post"], R["other"]),
            "auc_post_vs_rand": auc(R["post"], R["rand"]), "auc_star_vs_rand": auc(R["star"], R["rand"]), "auc_hurt_vs_rand": auc(R["hurt"], R["rand"])}
        print(json.dumps({"lam": lam} | summary["by_lam"][lam]), flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "arrow.json").write_text(json.dumps(summary, indent=1))
    allc = [c for d in data for c in d["cols"]]
    mu, C, n = sum(c["st"][0] for c in allc), sum(c["st"][1] for c in allc), sum(c["st"][2] for c in allc)
    torch.save({"mu": mu.cpu(), "C": C.cpu(), "n": n, "ks": KS, "ckpt": a.ckpt, "files": [str(f) for f in files]}, out / "arrow_stats.pt")
