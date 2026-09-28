import json
import sys
import zlib
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.metrics import average_precision_score

sys.path.insert(0, ".")
sys.path.insert(0, "runs/s3/climb")
sys.path.insert(0, "runs/s3/climb/audit")
from couch.agent.signals import Eyes
from cv import GRIDF, encode, f1best, fit, predict
from train import PIT, TEXT

D = Path("runs/s3/climb")
A = D / "audit"

if __name__ == "__main__":
    m = "bridge"
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
    dev = torch.device("cuda")
    R = [json.loads(l) for l in open(D / "labels.jsonl")]
    heldf = lambda s: zlib.crc32(s.encode()) % 5 == 0 or (s.startswith("runs/d1/e4/off") and int(s.split("/")[-1][1:3]) < 8)
    held = np.array([heldf(r["src"]) for r in R])
    z = np.load(A / "feat.npz")
    X, Xf = z["X"], z["Xf"]
    hard = json.load(open(A / "hard_v3.json"))[m]
    hsrc = [e for e, i, p in json.load(open(A / "hard_v3_src.json"))[m]]
    fv = A / "feat_v3.npz"
    if fv.exists():
        q = np.load(fv)
        HX, HXf = q["HX"], q["HXf"]
    else:
        eyes = Eyes(dev, (240, 320), batch_size=32)
        Hf = np.stack([cv2.imread(n)[..., ::-1] for n in hard])
        HX, HXf = encode(eyes, Hf), encode(eyes, Hf, flip=True)
        np.savez(fv, HX=HX, HXf=HXf)
        del eyes
        torch.cuda.empty_cache()
    B = [tuple(r[m]) if r[m + "_verified"] else None for r in R]
    Bf = [None if b is None else (320 - b[2], b[1], 320 - b[0], b[3]) for b in B]
    use = np.array([bool(r[m + "_verified"]) or r[m] is None for r in R])
    y = np.array([b is not None for b in B])
    pit = np.array([bool(PIT.search(" | ".join(str(r[q + "_evidence"]) for q in ("bridge", "fenced_track", "iron_ball")))) for r in R])
    srcs = sorted({r["src"] for r, h in zip(R, held) if not h})
    perm = np.random.default_rng(5).permutation(len(srcs))
    fold_of = {srcs[j]: k % 5 for k, j in enumerate(perm)}
    hno = np.array([not heldf(e) for e in hsrc])
    oof = np.full(len(R), np.nan)
    for k in range(5):
        tr = np.flatnonzero(use & ~held & np.array([fold_of.get(r["src"], -1) != k for r in R]))
        va = np.flatnonzero(use & ~held & np.array([fold_of.get(r["src"], -1) == k for r in R]))
        hk = hno & np.array([fold_of.get(e, -9) != k for e in hsrc])
        v = fit(np.concatenate([X[tr], Xf[tr], HX[hk], HXf[hk]]), [B[i] for i in tr] + [Bf[i] for i in tr] + [None] * (2 * int(hk.sum())), steps=steps, device=dev)
        oof[va] = predict(v, X[va], dev)
        torch.cuda.empty_cache()
        print("fold", k, len(tr), int(y[tr].sum()), len(va), int(y[va].sum()), int(hk.sum()), flush=True)
    tv = use & ~held
    thr, f1s = f1best(oof[tv], y[tv])
    tr = np.flatnonzero(use & ~held)
    v = fit(np.concatenate([X[tr], Xf[tr], HX[hno], HXf[hno]]), [B[i] for i in tr] + [Bf[i] for i in tr] + [None] * (2 * int(hno.sum())), steps=steps, device=dev)
    ph = predict(v, X, dev)
    hi = use & held

    def at(t, sel, p):
        f = p >= t
        return {"thr": t, "recall": f"{int((f & y & sel).sum())}/{int((y & sel).sum())}", "precision": round(float((f & y & sel).sum() / max((f & sel).sum(), 1)), 3), "false_fires_pit": f"{int((f & ~y & sel & pit).sum())}/{int((~y & sel & pit).sum())}", "false_fires_other": f"{int((f & ~y & sel & ~pit).sum())}/{int((~y & sel & ~pit).sum())}"}

    rep = {"marker": m, "hard_neg": int(hno.sum()), "hard_neg_rule": "reader non-course at the frame and at every decision frame within +-5, reader scene not course, episode not in the held split", "oof_ap": round(float(average_precision_score(y[tv], oof[tv])), 3),
           "oof_f1_grid": dict(zip([str(t) for t in GRIDF], f1s)), "thr_cv": thr, "held_ap": round(float(average_precision_score(y[hi], ph[hi])), 3), "held_at_thr_cv": at(thr, hi, ph), "held_at_0.15": at(0.15, hi, ph), "held_at_0.25": at(0.25, hi, ph),
           "oof_at_thr_cv": at(thr, tv, oof), "held_p_pos": np.round(ph[hi & y], 3).tolist()}
    torch.save(v | {"text": TEXT[m], "thr": thr, "report": rep}, A / "bridge_v3.pt")
    json.dump(rep, open(A / "train_v3.json", "w"), indent=1)
    np.savez(A / "v3_p.npz", oof=oof, held_p=ph)
    print(json.dumps(rep, indent=1), flush=True)
