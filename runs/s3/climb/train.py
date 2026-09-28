import json
import re
import sys
import zlib
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.metrics import average_precision_score

sys.path.insert(0, ".")
from couch.agent.signals import Eyes
from couch.agent.spot import Spot, fit

D = Path("runs/s3/climb")
M = ("bridge", "fenced_track", "iron_ball")
PIT = re.compile(r"pit|elevator|brown wall|walled|enclos|trench|ditch interior", re.I)
TEXT = {"bridge": "the narrow wooden plank bridge", "fenced_track": "the raised dirt track with short wooden rail fences", "iron_ball": "a large dark iron ball rolling down the track"}


def film_ep(r):
    return r["run"] == "d1e4off" and int(r["src"].split("/")[-1][1:3]) < 8


def encode(eyes, F, flip=False):
    out = []
    for s in range(0, len(F), 32):
        x = F[s:s + 32][:, :, ::-1] if flip else F[s:s + 32]
        out.append(eyes(np.ascontiguousarray(x))[0].cpu())
    return torch.cat(out).numpy()


def report(spot, X, B, pit, dev, thr=None):
    p, base, h = (v.cpu().numpy() for v in spot(torch.as_tensor(X, device=dev)))
    y = np.array([b is not None for b in B])
    out = {"frames": len(B), "positives": int(y.sum()), "negatives": int((~y).sum()), "ap": float(average_precision_score(y, p)) if 0 < y.sum() < len(y) else None}
    if thr is None:
        grid = np.round(np.linspace(0.05, 0.95, 19), 2)
        f1 = [2 * ((p >= t) & y).sum() / max((p >= t).sum() + y.sum(), 1) for t in grid]
        thr = float(grid[int(np.argmax(f1))])
    out["thr"] = thr
    fire = p >= thr
    out["recall"] = float((fire & y).sum() / max(y.sum(), 1))
    out["precision"] = float((fire & y).sum() / max(fire.sum(), 1))
    neg = ~y
    out["fire_neg"] = float(fire[neg].mean())
    out["fire_neg_pit"] = [int((fire & neg & pit).sum()), int((neg & pit).sum())]
    out["fire_neg_other"] = [int((fire & neg & ~pit).sum()), int((neg & ~pit).sum())]
    lb = np.array([((b[0] + b[2]) / 2, b[3]) if b else (np.nan, np.nan) for b in B])
    e_all = np.linalg.norm(base[y] - lb[y], axis=1)
    e_hit = np.linalg.norm(base[fire & y] - lb[fire & y], axis=1)
    out["base_err_px_argmax_all_pos"] = np.round(np.percentile(e_all, [50, 90]), 1).tolist() if len(e_all) else None
    out["base_err_px_fired_pos"] = np.round(np.percentile(e_hit, [50, 90]), 1).tolist() if len(e_hit) else None
    out["base_err_px_each_pos"] = np.round(e_all, 1).tolist()
    out["p_pos"] = np.round(p[y], 3).tolist()
    return out, p


def load_frames(R):
    return np.stack([cv2.imread(str(D / "frames" / r["name"]))[..., ::-1] for r in R])


if __name__ == "__main__":
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
    hard = json.loads(Path(sys.argv[2]).read_text()) if len(sys.argv) > 2 else {}
    R = [json.loads(l) for l in open(D / "labels.jsonl")]
    held = np.array([zlib.crc32(r["src"].encode()) % 5 == 0 or film_ep(r) for r in R])
    pit = np.array([bool(PIT.search(" | ".join(str(r[m + "_evidence"]) for m in M))) for r in R])
    dev = torch.device("cuda")
    eyes = Eyes(dev, (240, 320), batch_size=32)
    F = load_frames(R)
    X, Xf = encode(eyes, F), encode(eyes, F, flip=True)
    HX = {}
    for m, rows in hard.items():
        HX[m] = np.concatenate([encode(eyes, np.stack([cv2.imread(n)[..., ::-1] for n in rows])), encode(eyes, np.stack([cv2.imread(n)[..., ::-1] for n in rows]), flip=True)]) if rows else None
    print(json.dumps({"frames": len(R), "held": int(held.sum()), "pit": int(pit.sum()), "hard": {m: len(v) for m, v in hard.items()}}), flush=True)
    rep = {"split": {"frames": len(R), "held_frames": int(held.sum()), "held_episodes": len({r["src"] for r, h in zip(R, held) if h}), "episodes": len({r["src"] for r in R}), "pit_looking_frames": int(pit.sum())}}
    for m in M:
        B = [tuple(r[m]) if r[m + "_verified"] else None for r in R]
        use = np.array([r[m + "_verified"] or r[m] is None for r in R])
        tr, hi = np.flatnonzero(use & ~held), np.flatnonzero(use & held)
        Bf = [None if b is None else (320 - b[2], b[1], 320 - b[0], b[3]) for b in B]
        Xt = np.concatenate([X[tr], Xf[tr]] + ([HX[m]] if HX.get(m) is not None else []))
        Bt = [B[i] for i in tr] + [Bf[i] for i in tr] + ([None] * len(HX[m]) if HX.get(m) is not None else [])
        v = fit(Xt, Bt, steps=steps, device=dev)
        path = D / f"{m}.pt"
        torch.save(v | {"text": TEXT[m]}, path)
        spot = Spot(path, dev)
        rh, ph = report(spot, X[hi], [B[i] for i in hi], pit[hi], dev)
        rt, _ = report(spot, X[tr], [B[i] for i in tr], pit[tr], dev, rh["thr"])
        rep[m] = {"train_pos": sum(B[i] is not None for i in tr), "train_neg": sum(B[i] is None for i in tr), "excluded_rejected": int((~use).sum()), "hard_neg": 0 if HX.get(m) is None else len(HX[m]) // 2, "held": rh, "train": rt,
                  "held_top_neg": [[R[hi[j]]["name"], round(float(ph[j]), 3), bool(pit[hi[j]])] for j in np.argsort(-ph) if B[hi[j]] is None][:12]}
        torch.save(v | {"text": TEXT[m], "thr": rh["thr"], "report": rep[m]}, path)
        print(m, json.dumps({k: v for k, v in rh.items() if k not in ("p_pos", "base_err_px_each_pos")}), flush=True)
    json.dump(rep, open(D / "train_report.json", "w"), indent=1)
