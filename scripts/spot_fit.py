import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from climb_read import SUMMIT, telemetry
from couch.agent import far
from couch.agent.far import Place, Still, pooled
from couch.agent.one import GRID, K, STILL, tok, where


class Spot(nn.Module):
    def __init__(self, k=128):
        super().__init__()
        self.enc = nn.Sequential(nn.Conv2d(K, 128, 3, 1, 1), nn.GELU(), nn.Conv2d(128, 256, 3, 2, 1), nn.GELU(), nn.Conv2d(256, 256, 3, 2, 1), nn.GELU(), nn.Flatten(), nn.Linear(256 * 4 * 5, 512), nn.GELU(),
                                 nn.Linear(512, k))

    def forward(self, x):
        return F.normalize(self.enc(tok(x.reshape(-1, *GRID, K)).permute(0, 3, 1, 2)), dim=-1)


def fit_still(still, arms, rng, n=40000, extra=None):
    A, P, N = [], [], []
    for _ in range(n // 2000):
        a_, p_, n_ = batch(arms, 2000, 1, rng)
        A.append(pooled(a_, still.mu, still.sd))
        P.append(pooled(p_, still.mu, still.sd))
        N.append(pooled(n_[:, 0], still.mu, still.sd))
    return still.fit(torch.cat(A), torch.cat(P), torch.cat(N), extra=extra)


@torch.no_grad()
def enclosed(arms, still, same=0.95, other=0.7, ahead=50, most=4000, seed=0):
    rng = np.random.default_rng(seed)
    A, P, n_pairs, n_spans = [], [], 0, 0
    for D, _, _, _, _ in arms:
        ticks = np.flatnonzero(D["at"] >= 0)
        n = D["lid"].shape[1]
        E = torch.stack([still(D["tok"][D["at"][t]]).float() for t in ticks])
        lid, lit = torch.as_tensor(D["lid"][ticks], device=E.device), torch.as_tensor(D["lit"][ticks], device=E.device)
        K = len(ticks)
        ta, tp, ba = [], [], []
        back = torch.zeros(K, n, dtype=torch.long, device=E.device)
        for j in range(2, ahead + 1):
            ok = ((E[:-j] * E[j:]).sum(-1) >= same) & (lid[:-j] == lid[j:]) & lit[:-j] & lit[j:]
            back[:-j] = torch.where(ok, torch.full_like(back[:-j], j), back[:-j])
        for j in range(1, ahead):
            far_ = ((E[:-j] * E[j:]).sum(-1) <= other) & lit[j:] & (back[:-j] > j)
            k, bb = torch.nonzero(far_, as_tuple=True)
            ta.append(k.cpu().numpy())
            tp.append((k + j).cpu().numpy())
            ba.append(bb.cpu().numpy())
        ta, tp, ba = np.concatenate(ta), np.concatenate(tp), np.concatenate(ba)
        n_spans += int((back > 0).sum())
        if len(ta):
            sel = rng.choice(len(ta), min(most, len(ta)), replace=False)
            A.append(pooled(frames(D, ticks[ta[sel]], ba[sel]), still.mu, still.sd))
            P.append(pooled(frames(D, ticks[tp[sel]], ba[sel]), still.mu, still.sd))
            n_pairs += len(ta)
    return (torch.cat(A), torch.cat(P)) if A else None, {"pairs": n_pairs, "frames_with_a_return": n_spans}


@torch.no_grad()
def anchors(D, sense, same=0.95, other=0.7, ahead=50):
    ticks = np.flatnonzero(D["at"] >= 0)
    n, K = D["lid"].shape[1], len(ticks)
    E = torch.stack([sense(D["tok"][D["at"][t]]).float() for t in ticks])
    lid, lit = torch.as_tensor(D["lid"][ticks], device=E.device), torch.as_tensor(D["lit"][ticks], device=E.device)
    back = torch.zeros(K, n, dtype=torch.long, device=E.device)
    for j in range(2, ahead + 1):
        ok = ((E[:-j] * E[j:]).sum(-1) >= same) & (lid[:-j] == lid[j:]) & lit[:-j] & lit[j:]
        back[:-j] = torch.where(ok, torch.full_like(back[:-j], j), back[:-j])
    own = torch.arange(K, device=E.device)[:, None].expand(K, n).clone()
    anc = own.clone()
    for j in range(ahead - 1, 0, -1):
        far_ = ((E[:-j] * E[j:]).sum(-1) <= other) & lit[j:] & (back[:-j] > j) & (anc[j:] == own[j:])
        anc[j:] = torch.where(far_, own[:-j], anc[j:])
    return ticks, anc.cpu().numpy()


def some(arms, n, rng):
    D = arms[int(rng.integers(len(arms)))][0]
    ticks = np.flatnonzero(D["at"] >= 0)
    return frames(D, rng.choice(ticks, n), rng.integers(0, D["lid"].shape[1], n))


def runs_of(ok):
    d = np.diff(np.concatenate([[0], ok.astype(np.int8), [0]]))
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def mine(D, settle=5, lo=1, hi=20):
    T, n = D["lid"].shape
    still = (D["pad"][..., 0] == STILL) & D["lit"]
    cam = np.cumsum((D["pad"][..., 4:8] > 0).any(-1), 0)
    runs, pos, pool = [], [], {}
    for b in range(n):
        s, e = runs_of(still[:, b])
        for a_, z_ in zip(s, e):
            ts = np.arange(a_ + settle, z_)
            ts = ts[D["at"][ts] >= 0] if len(ts) else ts
            if len(ts) < lo + 1 or D["lid"][a_, b] != D["lid"][z_ - 1, b]:
                continue
            pool.setdefault((b, int(D["lid"][a_, b])), []).append(ts)
            pos += [(b, len(runs), i, int(cam[ts[min(len(ts) - 1, i + hi)], b] > cam[ts[i], b])) for i in range(len(ts) - lo)]
            runs.append(ts)
    return np.asarray(pos, np.int64).reshape(-1, 4), runs, {k: np.concatenate(v) for k, v in pool.items()}, (lo, hi)


def load(run, dev):
    D = far.read(run, keys=("pad", "lid", "lit"))
    toks, ticks = [], []
    for f in far.chunks(run):
        with np.load(f) as z:
            toks.append(torch.as_tensor(z["tok"], device=dev))
            ticks.append(int(f.stem[1:]) + int(z["stride"]) * np.arange(len(toks[-1])))
    D["tok"] = torch.cat(toks)
    D["at"] = np.full(len(D["lid"]), -1, np.int64)
    D["at"][np.concatenate(ticks) - D["t0"]] = np.arange(len(D["tok"]))
    return D


def frames(D, t, b):
    dev = D["tok"].device
    return D["tok"][torch.as_tensor(D["at"][np.asarray(t)], device=dev), torch.as_tensor(np.asarray(b), device=dev)]


def batch(arms, B, K_neg, rng, far_s=300, press=0.5):
    D, pos, runs, pool, (lo, hi) = arms[int(rng.integers(len(arms)))]
    cam = np.flatnonzero(pos[:, 3] > 0)
    T, U, V, Bd = [], [], [], []
    while len(T) < B:
        b, q, i, _ = pos[cam[rng.integers(len(cam))] if len(cam) and rng.random() < press else rng.integers(len(pos))]
        ts = runs[q]
        t = ts[i]
        cand = pool[(int(b), int(D["lid"][t, b]))]
        cand = cand[np.abs(cand - t) >= far_s]
        if len(cand) < 1:
            continue
        T.append(t)
        U.append(ts[int(rng.integers(i + lo, min(len(ts), i + hi + 1)))])
        V.append(rng.choice(cand, K_neg))
        Bd.append(b)
    Bd = np.asarray(Bd)
    return frames(D, T, Bd), frames(D, U, Bd), frames(D, np.concatenate(V), np.repeat(Bd, K_neg)).view(B, K_neg, *GRID, K)


def truth(run, T):
    from arrow import telemetry as full
    D = full(run)
    lv, pos = D["level"][:T], D["pos"][:T]
    c = (lv == 9) & (np.abs(pos[..., 0]) + np.abs(pos[..., 2]) > 0)
    return {"pos": pos, "course": c, "lv": lv, "fp": D["action"][:T] == 0x0C000227}


@torch.no_grad()
def embed(f, x, bs=2048):
    return torch.cat([f(x[i:i + bs]).float() for i in range(0, len(x), bs)])


def auc(pos, neg):
    r = np.argsort(np.argsort(np.r_[pos, neg]))
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) - 1) / 2) / max(len(pos) * len(neg), 1))


@torch.no_grad()
def evaluate(fs, test, rng, n=6000):
    out = {}
    Z = {k: [] for k in fs}
    P, L = [], []
    for j, (D, tr) in enumerate(test):
        T = min(len(D["at"]), len(tr["pos"]))
        ti, bi = np.nonzero(tr["course"][:T] & D["lit"][:T] & (D["at"][:T] >= 0)[:, None])
        sel = rng.choice(len(ti), min(4000, len(ti)), replace=False)
        x = frames(D, ti[sel], bi[sel])
        for k, f in fs.items():
            Z[k].append(embed(f, x).cpu().numpy())
        P.append(tr["pos"][ti[sel], bi[sel]])
        L.append(D["lid"][ti[sel], bi[sel]].astype(np.int64) * 1000 + bi[sel] + 10000000 * j)
    P, L = np.concatenate(P), np.concatenate(L)
    i, j = rng.integers(0, len(P), n * 40), rng.integers(0, len(P), n * 40)
    d = np.linalg.norm(P[i] - P[j], axis=1)
    near, farm = (L[i] != L[j]) & (d < 300), (L[i] != L[j]) & (d > 1500)
    for k in fs:
        z = np.concatenate(Z[k])
        s = (z[i] * z[j]).sum(1)
        out[k] = {"near_far_auc": round(auc(s[near][:n], s[farm][:n]), 4), "pairs": [int(near.sum()), int(farm.sum())]}
    cam, mov, fpv = {k: [] for k in fs}, {k: [] for k in fs}, {k: [] for k in fs}
    for D, tr in test:
        T = min(len(D["at"]), len(tr["pos"])) - 40
        ok_t = (D["at"][:T] >= 0)[:, None] & D["lit"][:T] & tr["course"][:T]
        ft, fb = np.nonzero(ok_t & tr["fp"][:T])
        if len(ft) > 50:
            sel = rng.choice(len(ft), min(3000, len(ft)), replace=False)
            ft, fb = ft[sel], fb[sel]
            ut = np.full(len(ft), -1)
            for q, (t0, b0) in enumerate(zip(ft, fb)):
                lo_, hi_ = max(0, t0 - 100), min(T, t0 + 100)
                cand = np.flatnonzero(ok_t[lo_:hi_, b0] & ~tr["fp"][lo_:hi_, b0] & (D["lid"][lo_:hi_, b0] == D["lid"][t0, b0]) & (np.linalg.norm(tr["pos"][lo_:hi_, b0] - tr["pos"][t0, b0], axis=1) < 50))
                if len(cand):
                    ut[q] = lo_ + cand[rng.integers(len(cand))]
            okf = ut >= 0
            for k, f in fs.items():
                if okf.sum() > 10:
                    fpv[k].append((embed(f, frames(D, ft[okf], fb[okf])) * embed(f, frames(D, ut[okf], fb[okf]))).sum(1).cpu().numpy())
        pos, runs, _, _ = mine(D)
        pick = pos[rng.choice(len(pos), min(6000, len(pos)), replace=False)] if len(pos) else pos
        t = np.array([runs[q][i] for _, q, i, _ in pick], np.int64)
        u = np.array([runs[q][min(len(runs[q]) - 1, i + 10)] for _, q, i, _ in pick], np.int64)
        b = pick[:, 0] if len(pick) else np.zeros(0, np.int64)
        ok = (u < T) & (t < T)
        t, u, b = t[ok], u[ok], b[ok]
        pressed = np.array([(D["pad"][a_:z_ + 1, q, 4:8] > 0).any() for a_, z_, q in zip(t, u, b)], bool)
        okc = pressed & (np.linalg.norm(tr["pos"][u, b] - tr["pos"][t, b], axis=1) < 50) & tr["course"][t, b] if len(t) else np.zeros(0, bool)
        valid = np.flatnonzero((D["at"][:T] >= 0) & (D["at"][30:T + 30] >= 0))
        tm, bm = rng.choice(valid, 6000), rng.integers(0, D["lid"].shape[1], 6000)
        okm = (np.linalg.norm(tr["pos"][tm + 30, bm] - tr["pos"][tm, bm], axis=1) > 300) & (D["lid"][tm, bm] == D["lid"][tm + 30, bm]) & D["lit"][tm, bm] & D["lit"][tm + 30, bm] & tr["course"][tm, bm]
        for k, f in fs.items():
            if okc.sum() > 10:
                cam[k].append((embed(f, frames(D, t[okc], b[okc])) * embed(f, frames(D, u[okc], b[okc]))).sum(1).cpu().numpy())
            if okm.sum() > 10:
                mov[k].append((embed(f, frames(D, tm[okm], bm[okm])) * embed(f, frames(D, tm[okm] + 30, bm[okm]))).sum(1).cpu().numpy())
    for k in fs:
        if cam[k] and mov[k]:
            c_, m_ = np.concatenate(cam[k]), np.concatenate(mov[k])
            out[k] |= {"same_spot_camera_pressed_cos": round(float(np.median(c_)), 4), "moved_300u_in_3s_cos": round(float(np.median(m_)), 4), "camera_vs_move_auc": round(auc(c_, m_), 4), "n": [len(c_), len(m_)]}
            if fpv[k]:
                f_ = np.concatenate(fpv[k])
                out[k] |= {"same_spot_first_person_cos": round(float(np.median(f_)), 4), "first_person_vs_move_auc": round(auc(f_, m_), 4), "n_first_person": len(f_)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--test", nargs="+", required=True)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--again", type=int, default=0, help="at this step the fitted sense itself looks for returns to the same place and the frames between them join its pairs")
    ap.add_argument("--same2", type=float, default=0.98)
    ap.add_argument("--other2", type=float, default=0.9)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--negs", type=int, default=8)
    ap.add_argument("--temp", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--where", default="/home/yezus/agent/runs/core/senses/token_stats.pt")
    ap.add_argument("--device", default="cuda:2")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev, rng = torch.device(a.device), np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    arms = []
    for r in a.train:
        D = load(r, dev)
        pos, runs, pool, span = mine(D)
        arms.append((D, pos, runs, pool, span))
        print(json.dumps({"arm": r, "frames": int(D["tok"].shape[0] * D["tok"].shape[1]), "still_pairs": len(pos), "across_a_camera_press": int(pos[:, 3].sum()), "still_runs": len(runs), "lives_with_still": len(pool)}), flush=True)
    test = []
    for r in a.test:
        D = load(r, dev)
        test.append((D, truth(r, len(D["lid"]))))
    tstat = [v.to(dev) for v in torch.load(a.where, map_location="cpu", weights_only=False).values()]
    still = Still(*tstat).to(dev)
    print(json.dumps({"still": fit_still(still, arms, np.random.default_rng(a.seed + 1))}), flush=True)
    extra, n_enc = enclosed(arms, still, most=20000)
    still2 = Still(*tstat).to(dev)
    print(json.dumps({"enclosed": n_enc, "still2": fit_still(still2, arms, np.random.default_rng(a.seed + 1), extra=extra)}), flush=True)
    net = Place(*tstat).to(dev)
    with torch.no_grad():
        R = torch.cat([pooled(some(arms, 2000, rng), *tstat) for _ in range(6)])
        net.m.copy_(R.mean(0))
        net.s.copy_(R.std(0).clamp(min=1e-3))
    teach = lambda q: F.normalize((q - still2.m) @ still2.W, dim=-1)
    spans = []
    for D, _, _, _, _ in arms:
        tk, anc = anchors(D, still)
        spans.append((D, tk, anc, np.nonzero(anc != np.arange(len(tk))[:, None])))
    cover = []
    for D, tr in test:
        tk, anc = anchors(D, still)
        T = min(len(tr["fp"]), len(D["lid"]))
        ok = tk < T
        fp = tr["fp"][tk[ok]] & D["lit"][tk[ok]]
        cover.append((int((fp & (anc[ok] != np.arange(len(tk))[ok, None])).sum()), int(fp.sum()), int((~fp & (anc[ok] != np.arange(len(tk))[ok, None])).sum()), int((~fp).sum())))
    print(json.dumps({"looks_tied_to_their_return": {"train_frames": [int(len(sp[3][0])) for sp in spans], "held_out_first_person_frames_tied": [c[0] for c in cover], "of": [c[1] for c in cover], "other_frames_tied": [c[2] for c in cover], "of_other": [c[3] for c in cover]}}), flush=True)
    fs = {"place": net, "still": still, "still2": still2, "where": lambda x: where(x, *tstat)}
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    log, t0 = [], time.time()
    for step in range(a.steps + 1):
        if step % 1000 == 0:
            net.eval()
            row = {"step": step, "minutes": round((time.time() - t0) / 60, 2)} | evaluate(fs, test, np.random.default_rng(1))
            net.train()
            log.append(row)
            print(json.dumps(row), flush=True)
        D, tk, anc, moved = spans[int(rng.integers(len(spans)))]
        i = rng.integers(0, len(moved[0]), 384)
        k = np.concatenate([rng.integers(0, len(tk), 384), moved[0][i]])
        b = np.concatenate([rng.integers(0, anc.shape[1], 384), moved[1][i]])
        with torch.no_grad():
            want = teach(pooled(frames(D, tk[anc[k, b]], b), *tstat))
        keep = (1.0 - (net(frames(D, tk[k], b)) * want).sum(-1))
        same = keep[384:].mean()
        loss = keep.mean()
        keep = keep[:384].mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0))
        opt.step()
        if step % 250 == 0:
            print(json.dumps({"step": step, "loss": round(float(loss.detach()), 4), "keep": round(float(keep.detach()), 4), "same": round(float(same.detach()), 4), "grad": round(gn, 4)}), flush=True)
    torch.save({"place": net.state_dict(), "still": still.state_dict(), "still2": still2.state_dict(), "log": log, "train": a.train}, out / "spot.pt")
    json.dump({"args": vars(a), "log": log}, open(out / "fit.json", "w"), indent=1)


if __name__ == "__main__":
    main()
