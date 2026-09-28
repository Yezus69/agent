import json
import re
import sys
import zlib
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score

sys.path.insert(0, ".")
from couch.agent.signals import Eyes
from couch.agent.spot import Head, Spot, target

D, SRC = Path("runs/s3/mountain"), Path("runs/s3/climb")
PIT = re.compile(r"pit|elevator|brown wall|walled|enclos|trench|ditch interior", re.I)
TEXT = "the foot of the big mountain"


def half(b):
    if not (isinstance(b, list) and len(b) == 4 and all(isinstance(v, (int, float)) for v in b)):
        return None
    x1, y1, x2, y2 = min(max(b[0], 0), 640) / 2, min(max(b[1], 0), 480) / 2, min(max(b[2], 0), 640) / 2, min(max(b[3], 0), 480) / 2
    return [x1, y1, x2, y2] if x2 > x1 + 0.5 and y2 > y1 + 0.5 else None


def labels():
    A = {r["name"]: r["answer"] for r in map(json.loads, open(D / "asks.jsonl"))}
    C = {r["name"]: r["answer"] for r in map(json.loads, open(D / "checks.jsonl"))} if (D / "checks.jsonl").exists() else {}
    out = []
    for r in map(json.loads, open(SRC / "labels.jsonl")):
        a, c = A.get(r["name"]), C.get(r["name"])
        o = {k: r[k] for k in ("name", "run", "src", "kind", "index", "tick", "stratum")}
        o["pit"] = bool(PIT.search(" | ".join(str(r[m + "_evidence"]) for m in ("bridge", "fenced_track", "iron_ball"))))
        m, f = (half(a.get("mountain")), half(a.get("foot"))) if isinstance(a, dict) else (None, None)
        o |= {"mountain": m, "foot": f, "evidence": a.get("evidence") if isinstance(a, dict) else None, "check": c}
        if not isinstance(a, dict):
            o["state"] = "fail"
        elif m is None:
            o["state"] = "neg"
        elif not isinstance(c, dict):
            o["state"] = "unchecked"
        elif not c.get("mountain"):
            o["state"] = "rejected"
        elif f is not None and c.get("foot"):
            o["state"] = "pos"
        else:
            o["state"] = "mountain_no_foot"
        out.append(o)
    return out


def film_ep(r):
    return r["run"] == "d1e4off" and int(r["src"].split("/")[-1][1:3]) < 8


def encode(eyes, fr, flip=False):
    out = []
    for s in range(0, len(fr), 32):
        x = fr[s:s + 32][:, :, ::-1] if flip else fr[s:s + 32]
        out.append(eyes(np.ascontiguousarray(x))[0].cpu())
    return torch.cat(out)


def fit(X, boxes, steps=3000, batch=64, lr=1e-3, device="cuda", seed=0):
    torch.manual_seed(seed)
    T = [target(b) for b in boxes]
    H = torch.as_tensor(np.stack([t[0] for t in T]), device=device)
    O = torch.as_tensor(np.stack([t[1] for t in T]), device=device)
    K = torch.as_tensor([t[2] for t in T], device=device)
    P = torch.as_tensor([t[3] for t in T], device=device)
    s1, s2, n = torch.zeros(X.shape[-1], dtype=torch.float64), torch.zeros(X.shape[-1], dtype=torch.float64), 0
    for c in range(0, len(X), 256):
        x = X[c:c + 256].double().reshape(-1, X.shape[-1])
        s1, s2, n = s1 + x.sum(0), s2 + (x * x).sum(0), n + len(x)
    mu = (s1 / n).float()
    sd = ((s2 / n - (s1 / n) ** 2).clamp(min=0).sqrt() + 1e-6).float()
    mud, sdd = mu.to(device), sd.to(device)
    head = Head(X.shape[-1]).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr, weight_decay=1e-2)
    g = torch.Generator().manual_seed(seed)
    for s in range(steps):
        ic = torch.randint(len(X), (batch,), generator=g)
        i = ic.to(device)
        out = head((X[ic].to(device).float() - mud) / sdd)
        w = 1 + 30 * H[i]
        heat = (F.binary_cross_entropy_with_logits(out[:, 0], H[i], reduction="none") * w).mean()
        o = out.flatten(2)[torch.arange(batch, device=device), 1:, K[i]]
        reg = (F.smooth_l1_loss(o, O[i], reduction="none").sum(1) * P[i]).sum() / P[i].sum().clamp(min=1)
        loss = heat + reg
        opt.zero_grad()
        loss.backward()
        opt.step()
        for q in opt.param_groups:
            q["lr"] = lr * 0.5 * (1 + np.cos(np.pi * (s + 1) / steps))
    return {"head": head.state_dict(), "mu": mu.cpu(), "sd": sd.cpu(), "d": X.shape[-1]}


def scores(spot, X, dev):
    ps, bs = [], []
    for c in range(0, len(X), 256):
        p, b, _ = spot(X[c:c + 256].to(dev))
        ps.append(p.cpu().numpy())
        bs.append(b.cpu().numpy())
    return np.concatenate(ps), np.concatenate(bs)


def report(p, base, B, pit, thr=None):
    y = np.array([b is not None for b in B])
    out = {"frames": len(B), "positives": int(y.sum()), "negatives": int((~y).sum()), "ap": float(average_precision_score(y, p)) if 0 < y.sum() < len(y) else None, "base_rate": float(y.mean())}
    if thr is None:
        grid = np.round(np.linspace(0.05, 0.95, 19), 2)
        f1 = [2 * ((p >= t) & y).sum() / max((p >= t).sum() + y.sum(), 1) for t in grid]
        thr = float(grid[int(np.argmax(f1))])
    fire = p >= thr
    out |= {"thr": thr, "recall": [int((fire & y).sum()), int(y.sum())], "precision": [int((fire & y).sum()), int(fire.sum())],
            "fire_neg_pit": [int((fire & ~y & pit).sum()), int((~y & pit).sum())], "fire_neg_other": [int((fire & ~y & ~pit).sum()), int((~y & ~pit).sum())]}
    lb = np.array([((b[0] + b[2]) / 2, b[3]) if b else (np.nan, np.nan) for b in B])
    e_all, e_hit = np.linalg.norm(base[y] - lb[y], axis=1), np.linalg.norm(base[fire & y] - lb[fire & y], axis=1)
    out["base_err_px_all_pos_50_90"] = np.round(np.percentile(e_all, [50, 90]), 1).tolist() if len(e_all) else None
    out["base_err_px_fired_pos_50_90"] = np.round(np.percentile(e_hit, [50, 90]), 1).tolist() if len(e_hit) else None
    out["p_pos"] = np.round(p[y], 3).tolist()
    out["pos_fire_neg_fire_at"] = {str(t): [int(((p >= t) & y).sum()), int(((p >= t) & ~y).sum())] for t in (0.1, 0.15, 0.25, 0.35, 0.5, 0.65)}
    return out


if __name__ == "__main__":
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
    mode = sys.argv[2] if len(sys.argv) > 2 else "foot"
    rejneg = len(sys.argv) > 3 and sys.argv[3] == "1"
    R = labels()
    with open(D / "labels.jsonl", "w") as fh:
        for r in R:
            fh.write(json.dumps(r) + "\n")
    st = {s: sum(r["state"] == s for r in R) for s in ("pos", "neg", "rejected", "mountain_no_foot", "unchecked", "fail")}
    held = np.array([zlib.crc32(r["src"].encode()) % 5 == 0 or film_ep(r) for r in R])
    pit = np.array([r["pit"] for r in R])
    posst = ("pos",) if mode == "foot" else ("pos", "mountain_no_foot")
    B = [tuple(r[mode]) if r["state"] in posst else None for r in R]
    use = np.array([r["state"] in posst + ("neg",) + (("rejected",) if rejneg else ()) for r in R])
    tr, hi = np.flatnonzero(use & ~held), np.flatnonzero(use & held)
    dev = torch.device("cuda")
    eyes = Eyes(dev, (240, 320), batch_size=32)
    Fr = np.stack([cv2.imread(str(SRC / "frames" / r["name"]))[..., ::-1] for r in R])
    X, Xf = encode(eyes, Fr), encode(eyes, Fr, flip=True)
    hard = [n for v in json.load(open(SRC / "hard.json")).values() for n in v]
    Hf = np.stack([cv2.imread(n)[..., ::-1] for n in hard])
    HX = torch.cat([encode(eyes, Hf), encode(eyes, Hf, flip=True)])
    del eyes
    torch.cuda.empty_cache()
    Bf = [None if b is None else (320 - b[2], b[1], 320 - b[0], b[3]) for b in B]
    Xt = torch.cat([X[tr], Xf[tr], HX])
    Bt = [B[i] for i in tr] + [Bf[i] for i in tr] + [None] * len(HX)
    rep = {"states": st, "split": {"held_frames": int(held.sum()), "held_episodes": len({r["src"] for r, h in zip(R, held) if h}), "episodes": len({r["src"] for r in R})},
           "train_pos": sum(B[i] is not None for i in tr), "train_neg": sum(B[i] is None for i in tr), "hard_neg": len(hard), "steps": steps, "target": mode, "rejected_as_negatives": rejneg}
    print(json.dumps(rep), flush=True)
    v = fit(Xt, Bt, steps=steps, device=dev)
    torch.save(v | {"text": TEXT}, D / "mountain.pt")
    spot = Spot(D / "mountain.pt", dev)
    p, base = scores(spot, X, dev)
    rh = report(p[hi], base[hi], [B[i] for i in hi], pit[hi])
    rt = report(p[tr], base[tr], [B[i] for i in tr], pit[tr], rh["thr"])
    ex = {}
    for s in ("rejected", "mountain_no_foot", "pos"):
        j = np.array([i for i, r in enumerate(R) if r["state"] == s and held[i]], int)
        ex[s] = [int((p[j] >= rh["thr"]).sum()), int(len(j))]
    ph, bh = scores(spot, HX[:len(hard)], dev)
    rep |= {"held": rh, "train": {k: rt[k] for k in ("ap", "recall", "precision", "fire_neg_pit", "fire_neg_other", "base_err_px_all_pos_50_90")}, "held_fires_on_excluded": ex,
            "hard_train_fire": [int((ph >= rh["thr"]).sum()), len(hard)],
            "held_top_neg": [[R[hi[j]]["name"], round(float(p[hi[j]]), 3), bool(pit[hi[j]])] for j in np.argsort(-p[hi]) if B[hi[j]] is None][:12]}
    perm = np.random.default_rng(0).permutation(len(tr))
    Bs = [B[tr[j]] for j in perm]
    Bsf = [None if b is None else (320 - b[2], b[1], 320 - b[0], b[3]) for b in Bs]
    vs = fit(Xt, Bs + Bsf + [None] * len(HX), steps=steps, device=dev)
    torch.save(vs | {"text": "shuffled control"}, D / "shuffled.pt")
    ps, bs = scores(Spot(D / "shuffled.pt", dev), X, dev)
    rep["shuffled_control_held"] = {k: w for k, w in report(ps[hi], bs[hi], [B[i] for i in hi], pit[hi]).items() if k != "p_pos"}
    torch.save(v | {"text": TEXT, "thr": rh["thr"], "report": rep}, D / "mountain.pt")
    np.savez(D / "train_scores.npz", p=p, base=base, held=held, use=use, ps=ps)
    json.dump(rep, open(D / "train_report.json", "w"), indent=1)
    print(json.dumps({k: w for k, w in rep.items() if k != "held_top_neg"}), flush=True)
