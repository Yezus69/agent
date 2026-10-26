import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch.agent import climb


def auc(s, y):
    s, y = np.asarray(s, float), np.asarray(y, bool)
    if y.all() or not y.any():
        return None
    r = s.argsort().argsort() + 1.0
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def arm(run, mark, held=4):
    sd = torch.load(Path(run) / "climb" / f"ckpt_{mark}h.pt", map_location="cpu", weights_only=False)
    z = np.load(Path(run) / "climb" / "replay.npz")
    q = climb.qhead().eval()
    q.load_state_dict(sd["q"])
    j = np.flatnonzero((z["body"] % held == held - 1) & z["settled"] & ~z["trunc"] & (z["prop"] < 0.5) & (z["t"] <= sd["t"]))
    raw = open(Path(run) / "climb" / "tokens.bin", "rb")
    rank = []
    with torch.no_grad():
        for s in range(0, len(j), 256):
            idx = j[s:s + 256]
            tok = []
            for k in idx:
                raw.seek(int(k) * climb.REC)
                tok.append(np.frombuffer(raw.read(climb.REC), np.int8).reshape(3, 15, 20, 64))
            v = q(torch.as_tensor(np.stack(tok)))[0]
            g = torch.as_tensor(z["g"][idx])
            mine = v.gather(1, g[:, None])
            rank += ((v < mine).float().mean(1) + 0.5 * ((v == mine).float().sum(1) - 1) / v.shape[1]).tolist()
    y = z["A0"][j] > 0 if "A0" in z.files else z["A"][j] > 0
    return {"run": str(run), "mark_h": mark, "decisions": int(len(j)), "positives": int(y.sum()), "auc": None if auc(rank, y) is None else round(auc(rank, y), 4)}


def main():
    ap = argparse.ArgumentParser(description="Q2 C1 at 75 h: on held-out bodies' exploratory decisions, Q's within-state rank of the drawn goal against the decision's own arrival pay (AUC with its positive count), learn vs the twin")
    ap.add_argument("learn")
    ap.add_argument("control")
    ap.add_argument("--mark", type=int, default=75)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = {k: arm(r, a.mark) for k, r in (("learn", a.learn), ("control", a.control))}
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
