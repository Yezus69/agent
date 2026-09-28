import json
import sys
import zlib
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, ".")
sys.path.insert(0, "runs/s3/climb")
from couch.agent.film import jpegs
from couch.agent.signals import Eyes
from couch.agent.spot import Head, Spot, target
from train import PIT, film_ep, load_frames

D = Path("runs/s3/climb")
A = D / "audit"
GRIDF = np.round(np.linspace(0.05, 0.95, 19), 2)


def fit(X, boxes, steps=3000, batch=64, lr=1e-3, device="cuda", seed=0):
    torch.manual_seed(seed)
    X = torch.as_tensor(X, device=device)
    T = [target(b) for b in boxes]
    H = torch.as_tensor(np.stack([t[0] for t in T]), device=device)
    O = torch.as_tensor(np.stack([t[1] for t in T]), device=device)
    K = torch.as_tensor([t[2] for t in T], device=device)
    P = torch.as_tensor([t[3] for t in T], device=device)
    s1 = torch.zeros(X.shape[-1], dtype=torch.float64, device=device)
    s2 = torch.zeros_like(s1)
    cnt = 0
    for a in range(0, len(X), 256):
        f = X[a:a + 256].double().reshape(-1, X.shape[-1])
        s1 += f.sum(0)
        s2 += (f * f).sum(0)
        cnt += len(f)
    mu = (s1 / cnt).float()
    sd = ((s2 / cnt - (s1 / cnt) ** 2).clamp(min=0) * cnt / (cnt - 1)).sqrt().float() + 1e-6
    head = Head(X.shape[-1]).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr, weight_decay=1e-2)
    for s in range(steps):
        i = torch.randint(len(X), (batch,), device=device)
        out = head((X[i].float() - mu) / sd)
        w = 1 + 30 * H[i]
        heat = (F.binary_cross_entropy_with_logits(out[:, 0], H[i], reduction="none") * w).mean()
        o = out.flatten(2)[torch.arange(batch, device=device), 1:, K[i]]
        reg = (F.smooth_l1_loss(o, O[i], reduction="none").sum(1) * P[i]).sum() / P[i].sum().clamp(min=1)
        loss = heat + reg
        opt.zero_grad()
        loss.backward()
        opt.step()
        for g in opt.param_groups:
            g["lr"] = lr * 0.5 * (1 + np.cos(np.pi * (s + 1) / steps))
    return {"head": head.state_dict(), "mu": mu.cpu(), "sd": sd.cpu(), "d": X.shape[-1]}


def predict(v, X, dev):
    head = Head(v["d"]).to(dev).eval()
    head.load_state_dict(v["head"])
    mu, sd = v["mu"].to(dev), v["sd"].to(dev)
    out = []
    with torch.no_grad():
        for a in range(0, len(X), 128):
            o = head((torch.as_tensor(X[a:a + 128], device=dev).float() - mu) / sd)
            out.append(o[:, 0].flatten(1).sigmoid().max(1).values.cpu().numpy())
    return np.concatenate(out)


def f1best(p, y):
    f1 = [2 * ((p >= t) & y).sum() / max((p >= t).sum() + y.sum(), 1) for t in GRIDF]
    return float(GRIDF[int(np.argmax(f1))]), [round(float(x), 3) for x in f1]


def encode(eyes, F_, flip=False):
    out = []
    for s in range(0, len(F_), 32):
        x = F_[s:s + 32][:, :, ::-1] if flip else F_[s:s + 32]
        out.append(eyes(np.ascontiguousarray(x))[0].cpu().numpy())
    return np.concatenate(out)


if __name__ == "__main__":
    m = sys.argv[1] if len(sys.argv) > 1 else "bridge"
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
    dev = torch.device("cuda")
    R = [json.loads(l) for l in open(D / "labels.jsonl")]
    heldf = lambda s: zlib.crc32(s.encode()) % 5 == 0 or (s.startswith("runs/d1/e4/off") and int(s.split("/")[-1][1:3]) < 8)
    held = np.array([heldf(r["src"]) for r in R])
    found = json.load(open(D / "hard_found.json"))
    rng = np.random.default_rng(0)
    hard_src = {}
    for mm, v in found.items():
        hard_src[mm] = [v[i][:2] for i in rng.permutation(len(v))[:600]]
    hard_files = json.load(open(D / "hard.json"))
    e0, i0 = hard_src[m][0]
    chk = jpegs(np.load(e0), [int(i0)], film=False)[0].astype(int)
    img0 = cv2.imread(hard_files[m][0])[..., ::-1].astype(int)
    print("hard map check mean abs diff", float(np.abs(chk - img0).mean()), flush=True)
    feat = A / "feat.npz"
    if feat.exists():
        z = np.load(feat)
        X, Xf, HX, HXf = z["X"], z["Xf"], z["HX"], z["HXf"]
    else:
        eyes = Eyes(dev, (240, 320), batch_size=32)
        Fr = load_frames(R)
        X, Xf = encode(eyes, Fr), encode(eyes, Fr, flip=True)
        Hf = np.stack([cv2.imread(n)[..., ::-1] for n in hard_files[m]])
        HX, HXf = encode(eyes, Hf), encode(eyes, Hf, flip=True)
        np.savez(feat, X=X, Xf=Xf, HX=HX, HXf=HXf)
        del eyes
        torch.cuda.empty_cache()
    print("features", X.shape, X.dtype, "hard", HX.shape, flush=True)
    B = [tuple(r[m]) if r[m + "_verified"] else None for r in R]
    Bf = [None if b is None else (320 - b[2], b[1], 320 - b[0], b[3]) for b in B]
    use = np.array([bool(r[m + "_verified"]) or r[m] is None for r in R])
    y = np.array([b is not None for b in B])
    srcs = sorted({r["src"] for r, h in zip(R, held) if not h})
    perm = np.random.default_rng(5).permutation(len(srcs))
    fold_of = {srcs[j]: k % 5 for k, j in enumerate(perm)}
    hard_ep = [e for e, i in hard_src[m]]
    oof = np.full(len(R), np.nan)
    for k in range(5):
        tr = np.flatnonzero(use & ~held & np.array([fold_of.get(r["src"], -1) != k for r in R]))
        va = np.flatnonzero(use & ~held & np.array([fold_of.get(r["src"], -1) == k for r in R]))
        hk = np.array([not heldf(e) and fold_of.get(e, -9) != k for e in hard_ep]) if False else np.array([fold_of.get(e, -9) != k for e in hard_ep])
        Xt = np.concatenate([X[tr], Xf[tr], HX[hk], HXf[hk]])
        Bt = [B[i] for i in tr] + [Bf[i] for i in tr] + [None] * (2 * int(hk.sum()))
        v = fit(Xt, Bt, steps=steps, device=dev)
        del Xt
        oof[va] = predict(v, X[va], dev)
        torch.cuda.empty_cache()
        print("fold", k, "train", len(tr), "pos", int(y[tr].sum()), "val", len(va), "pos", int(y[va].sum()), "hard", int(hk.sum()), "maxmem GB", round(torch.cuda.max_memory_allocated() / 2**30, 2), flush=True)
    tv = use & ~held
    thr_cv, f1s = f1best(oof[tv], y[tv])
    final = torch.load(D / f"{m}.pt", weights_only=False)
    ph = predict(final, X, dev)
    hi = use & held
    thr_held, _ = f1best(ph[hi], y[hi])
    pit = np.array([bool(PIT.search(" | ".join(str(r[q + "_evidence"]) for q in ("bridge", "fenced_track", "iron_ball")))) for r in R])

    def at(t, sel, p):
        f = p >= t
        return {"thr": t, "recall": f"{int((f & y & sel).sum())}/{int((y & sel).sum())}", "precision": round(float((f & y & sel).sum() / max((f & sel).sum(), 1)), 3), "false_fires_pit": f"{int((f & ~y & sel & pit).sum())}/{int((~y & sel & pit).sum())}", "false_fires_other": f"{int((f & ~y & sel & ~pit).sum())}/{int((~y & sel & ~pit).sum())}"}

    from sklearn.metrics import average_precision_score
    rep = {"marker": m, "folds": 5, "train_episodes": len(srcs), "oof_ap": round(float(average_precision_score(y[tv], oof[tv])), 3), "oof_f1_grid": dict(zip([str(t) for t in GRIDF], f1s)), "thr_cv": thr_cv, "thr_tuned_on_held": thr_held,
           "held_at_thr_cv": at(thr_cv, hi, ph), "held_at_0.15": at(0.15, hi, ph), "held_at_0.25": at(0.25, hi, ph), "oof_at_thr_cv": at(thr_cv, tv, oof), "oof_at_0.15": at(0.15, tv, oof), "oof_at_0.25": at(0.25, tv, oof),
           "held_ap_final": round(float(average_precision_score(y[hi], ph[hi])), 3)}
    print(json.dumps(rep, indent=1), flush=True)
    json.dump(rep, open(A / f"cv_{m}.json", "w"), indent=1)
    np.savez(A / f"cv_{m}_p.npz", oof=oof, held_p=ph, held=held, use=use, y=y)
