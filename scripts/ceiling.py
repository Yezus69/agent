import glob
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import one as drv
from frozen_read import load
from ladder import POST
from couch.agent.one import fetch

L = 256


def feats(net, ring, rows, bodies, dev):
    out = []
    for i in range(0, len(rows), 32):
        bt = fetch(ring, rows[i:i + 32] - (L - 1), bodies[i:i + 32], L - 1, dev)
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            out.append(net(bt["x"], bt["a"], bt["sc"], bt["f"])[:, -1].float().cpu().numpy())
    return np.concatenate(out)


def tokens(ring, rows, bodies):
    return np.stack([ring.x[r % ring.c, b].reshape(-1).astype(np.float32) for r, b in zip(rows, bodies)])


def auc(s, y):
    pos, neg = s[y == 1], s[y == 0]
    return float((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean())


def probe(X, y, test, dev, l2, rng):
    X = torch.as_tensor(X, device=dev)
    tr = torch.as_tensor(~test, device=dev)
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-3
    X = (X - mu) / sd
    out = {}
    for name, lab in (("labels", y), ("shuffled", rng.permutation(y))):
        yt = torch.as_tensor(lab, device=dev, dtype=torch.float32)
        w = torch.zeros(X.shape[1], device=dev, requires_grad=True)
        b = torch.zeros((), device=dev, requires_grad=True)
        opt = torch.optim.Adam([w, b], lr=1e-2)
        for _ in range(600):
            loss = torch.nn.functional.binary_cross_entropy_with_logits(X[tr] @ w + b, yt[tr]) + l2 * w.pow(2).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            z = (X @ w + b).cpu().numpy()
        out[name] = round(auc(z[test], lab[test]), 3)
    return out


def main():
    run, dev, out_path = Path(sys.argv[1]), torch.device(sys.argv[3]), sys.argv[4]
    nets = dict(x.split("=", 1) for x in sys.argv[2].split(","))
    ring = drv.Frozen(str(run / "learner_replay.npz"))
    D = load(run)
    k0 = int(Path(sorted(glob.glob(str(run / "telem" / "t*.npz")))[0]).stem[1:])
    lv, pos, act = D["level"], D["pos"], D["action"].astype(np.int64)
    rows = k0 + np.arange(lv.shape[0])
    okr = (rows - (L - 1) >= ring.t - ring.c + 2) & (rows < ring.t - 1)
    dp = np.where(lv == 9, np.hypot(pos[..., 0] - POST[0], pos[..., 2] - POST[1]), np.inf)
    top = (dp < 60) & ((act & 0x800) == 0) & okr[:, None]
    rng = np.random.default_rng(0)
    tasks = {}
    ts, bs = np.nonzero(top & (pos[..., 1] > 820) & (pos[..., 1] < 935))
    tu, bu = np.nonzero(top & (pos[..., 1] > 950))
    pick = rng.choice(len(tu), min(len(tu), 2 * len(ts)), replace=False)
    tasks["post_sunk_vs_unsunk"] = (np.r_[rows[ts], rows[tu[pick]]], np.r_[bs, bu[pick]], np.r_[np.ones(len(ts)), np.zeros(len(pick))])
    on = [(r, b) for b in range(ring.n) for r in range(ring.t - ring.c + 300, ring.t - 200) if ring.ev[r % ring.c, b] >= 1.5 > ring.ev[(r - 1) % ring.c, b]]
    pr, pb, py = [], [], []
    for r, b in on:
        life = ring.lid[r % ring.c, b]
        for _ in range(4):
            for d, lab in ((-int(rng.integers(20, 100)), 0), (int(rng.integers(20, 100)), 1)):
                if ring.lid[(r + d) % ring.c, b] == life and ring.lit[(r + d) % ring.c, b]:
                    pr.append(r + d)
                    pb.append(b)
                    py.append(lab)
    tasks["before_vs_after_verified_step"] = (np.array(pr), np.array(pb), np.array(py, float))
    res = {"replay": str(run), "steps": len(on)}
    for task, (rr, bb, yy) in tasks.items():
        test = bb >= 24
        r0 = {"n": int(len(yy)), "positives": int(yy.sum()), "test": int(test.sum())}
        r0["tokens"] = probe(tokens(ring, rr, bb), yy, test, dev, 1e-2, rng)
        for tag, path in nets.items():
            net, _ = drv.load_net(path, dev)
            r0[tag] = probe(feats(net, ring, rr, bb, dev), yy, test, dev, 1e-3, rng)
            del net
            torch.cuda.empty_cache()
        res[task] = r0
        print(task, json.dumps(r0), flush=True)
    json.dump(res, open(out_path, "w"), indent=1)


if __name__ == "__main__":
    main()
