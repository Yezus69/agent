import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from crl_gate import RUNS, Run
from opp_gate import predict, rows, targets
from pointer_gate import Film, extract
from couch.agent.crl import CRL, OK, OTHR


def paint(img, cells, color, alpha):
    img = cv2.resize(img, (320, 240)).copy()
    over = img.copy()
    for c in np.flatnonzero(cells > 0):
        y, x = divmod(int(c), 20)
        cv2.rectangle(over, (x * 16, y * 16), (x * 16 + 15, y * 16 + 15), color, -1)
    return cv2.addWeighted(over, alpha, img, 1 - alpha, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--run", default="s4/n1")
    ap.add_argument("--kind", default="zone")
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    run, net, ki = Run(a.run), CRL.load(a.model), OK.index(a.k)
    bt = rows(run, a.kind, 30, 1000, 0)
    films = {}
    keep = []
    for b, t in bt:
        f = films.setdefault((a.run, int(b)), Film(RUNS / a.run, int(b)))
        if f.where(int(run.tk[t])) and f.where(int(run.tk[t + a.k])):
            keep.append((b, t))
    keep = np.array(keep[:: max(1, len(keep) // a.n)][:a.n])
    b, t = keep[:, 0], keep[:, 1]
    p = predict(net, run, b, t, "cpu")[:, ki]
    d, _, kp = targets(run, b, t)
    mv = ((d[:, ki].norm(dim=-1) > OTHR[ki]) & kp[:, ki]).numpy()
    prob = torch.sigmoid(p[..., 0]).numpy() * kp[:, ki].numpy()
    ims = extract([(a.run, int(x), int(run.tk[y])) for x, y in zip(b, t)] + [(a.run, int(x), int(run.tk[y + a.k])) for x, y in zip(b, t)], films)
    out = []
    for i in range(len(b)):
        top = np.zeros(300)
        top[np.argsort(-prob[i])[:int(mv[i].sum())]] = 1
        row = [cv2.resize(ims[i], (320, 240)), paint(ims[i], top, (0, 255, 0), 0.45), paint(ims[len(b) + i], mv[i], (255, 0, 0), 0.45)]
        cv2.putText(row[0], f"{a.run} b{b[i]} r{t[i]}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
        cv2.putText(row[1], f"predicted moving at +{a.k / 10:g}s", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
        cv2.putText(row[2], f"actual moving +{a.k / 10:g}s", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
        out.append(np.concatenate(row, 1))
    cv2.imwrite(a.out, cv2.cvtColor(np.concatenate(out, 0), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])


if __name__ == "__main__":
    main()
