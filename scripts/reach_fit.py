import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from couch.agent import far
from couch.agent.one import STILL
from spot_fit import auc, frames, load, truth


def still_runs(D):
    T, n = D["lid"].shape
    still, out = (D["pad"][..., 0] == STILL) & D["lit"], []
    for b in range(n):
        d = np.diff(np.concatenate([[0], still[:, b].astype(np.int8), [0]]))
        for s, e in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
            ts = np.arange(s + 5, e)
            ts = ts[D["at"][ts] >= 0] if len(ts) else ts
            if len(ts) >= 2 and D["lid"][s, b] == D["lid"][e - 1, b]:
                out.append((b, ts))
    return out


def pairs(D, I, B, rng, near=7, gap=150, pushed=0.6, still=0.25):
    T, n = D["lid"].shape
    ta, tb, bb, y = [], [], [], []
    ok = lambda t, u, b: D["lit"][t, b] and D["lit"][u, b] and D["lid"][t, b] == D["lid"][u, b]
    while len(ta) < B:
        pos = len(ta) % 2 == 0
        if pos and I["still"] and rng.random() < still:
            b, ts = I["still"][int(rng.integers(len(I["still"])))]
            t, u = (int(v) for v in rng.choice(ts, 2, replace=False))
        else:
            i, b = int(rng.integers(len(I["ticks"]))), int(rng.integers(n))
            j = i + int(rng.integers(1, near + 1)) if pos else int(rng.integers(len(I["ticks"])))
            if j >= len(I["ticks"]):
                continue
            t, u = int(I["ticks"][i]), int(I["ticks"][j])
            if pos and u - t > 3 * near + 3:
                continue
            if not pos:
                lo, hi = min(t, u), max(t, u)
                if hi - lo < gap or I["push"][hi, b] - I["push"][lo, b] < pushed * (hi - lo):
                    continue
        if not ok(t, u, b):
            continue
        ta.append(t), tb.append(u), bb.append(b), y.append(float(pos))
    return frames(D, ta, bb), frames(D, tb, bb), torch.as_tensor(y, device=D["tok"].device)


@torch.no_grad()
def logit(net, D, t, u, bt, bu, bs=1024):
    out = []
    for i in range(0, len(t), bs):
        za, wa = net.enc(frames(D, t[i:i + bs], bt[i:i + bs]))
        zb, wb = net.enc(frames(D, u[i:i + bs], bu[i:i + bs]))
        out.append(net.pair(za, wa, zb, wb).float().cpu())
    return torch.cat(out).numpy() if out else np.zeros(0)


def evaluate(net, D, rng, n=20000):
    T, B = D["lid"].shape
    tr = truth(D["run"], T)
    T = min(T, len(tr["pos"]))
    ticks = np.flatnonzero(D["at"][:T] >= 0)
    pos, course, fp, lit, lid, pad = tr["pos"], tr["course"], tr["fp"], D["lit"], D["lid"], D["pad"]
    cam = np.cumsum((pad[..., 4:8] > 0).any(-1), 0)
    out = {}
    t, u = rng.choice(ticks, n), rng.choice(ticks, n)
    bt, bu = rng.integers(0, B, n), rng.integers(0, B, n)
    m = course[t, bt] & course[u, bu] & lit[t, bt] & lit[u, bu] & ((bt != bu) | (np.abs(t - u) > 300))
    t, u, bt, bu = t[m], u[m], bt[m], bu[m]
    d = np.linalg.norm(pos[t, bt] - pos[u, bu], axis=-1)
    z = logit(net, D, t, u, bt, bu)
    out["across_lives_by_true_distance"] = {f"{a}-{b}": {"n": int(((d >= a) & (d < b)).sum()), "called_same": round(float((z[(d >= a) & (d < b)] > 0).mean()), 4) if ((d >= a) & (d < b)).any() else None}
                                            for a, b in ((0, 150), (150, 300), (300, 600), (600, 1000), (1000, 2000), (2000, 100000))}
    out["near_far_auc"] = round(auc(z[d < 250], z[d > 1500]), 4) if (d < 250).sum() > 5 and (d > 1500).sum() > 5 else None
    i = rng.integers(0, len(ticks) - 8, 4 * n)
    k = rng.integers(1, 8, 4 * n)
    b = rng.integers(0, B, 4 * n)
    t, u = ticks[i], ticks[i + k]
    m = course[t, b] & course[u, b] & lit[t, b] & lit[u, b] & (lid[t, b] == lid[u, b]) & (u - t <= 24)
    t, u, b = t[m], u[m], b[m]
    d = np.linalg.norm(pos[t, b] - pos[u, b], axis=-1)
    z = logit(net, D, t, u, b, b)
    pressed = cam[u, b] > cam[t, b]
    was_fp, is_fp = fp[t, b], fp[u, b]
    sets = {"stood_camera_pressed": (d < 50) & pressed & ~was_fp & ~is_fp, "stood_no_camera": (d < 50) & ~pressed & ~was_fp & ~is_fp, "into_first_person": (d < 50) & ~was_fp & is_fp, "within_first_person": (d < 50) & was_fp & is_fp,
            "walked_100_300_camera": (d >= 100) & (d < 300) & pressed, "walked_100_300_no_camera": (d >= 100) & (d < 300) & ~pressed, "walked_300_700": (d >= 300) & (d < 700)}
    out["within_2s"] = {k_: {"n": int(v.sum()), "called_same": round(float((z[v] > 0).mean()), 4) if v.any() else None} for k_, v in sets.items()}
    i = rng.integers(0, len(ticks), 4 * n)
    j = np.minimum(i + rng.integers(10, 200, 4 * n), len(ticks) - 1)
    b = rng.integers(0, B, 4 * n)
    t, u = ticks[i], ticks[j]
    m = course[t, b] & course[u, b] & lit[t, b] & lit[u, b] & (lid[t, b] == lid[u, b])
    t, u, b = t[m], u[m], b[m]
    d = np.linalg.norm(pos[t, b] - pos[u, b], axis=-1)
    z = logit(net, D, t, u, b, b)
    look = fp[u, b] & ~fp[t, b]
    sets = {"same_spot_3_60s_later": (d < 80) & ~fp[u, b] & ~fp[t, b], "same_spot_3_60s_later_now_first_person": (d < 80) & look, "moved_300_700": (d >= 300) & (d < 700), "moved_700_1500": (d >= 700) & (d < 1500), "moved_over_1500": d >= 1500}
    out["same_life_3_60s"] = {k_: {"n": int(v.sum()), "called_same": round(float((z[v] > 0).mean()), 4) if v.any() else None} for k_, v in sets.items()}
    return out


def surgery(net):
    return {n: [round(float(p.grad.norm()), 5) if p.grad is not None else None, round(float(p.norm()), 3)] for n, p in net.named_parameters()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--B", type=int, default=384)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--top", type=int, default=48)
    ap.add_argument("--device", default="cuda:2")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    dev, rng, out = torch.device(a.device), np.random.default_rng(a.seed), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    arms = []
    for r in a.train:
        D = load(r, dev)
        arms.append((D, {"ticks": np.flatnonzero(D["at"] >= 0), "push": np.cumsum(D["pad"][..., 0] != STILL, 0), "still": still_runs(D)}))
        print(json.dumps({"loaded": r, "frames": int(len(D["tok"])), "still_runs": len(arms[-1][1]["still"])}), flush=True)
    test = load(a.test, dev)
    test["run"] = a.test
    net = far.Reach(a.k, a.top).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.1)
    log, t0, acc = [], time.time(), []
    for step in range(a.steps):
        D, I = arms[int(rng.integers(len(arms)))]
        xa, xb, y = pairs(D, I, a.B, rng)
        za, wa = net.enc(xa)
        zb, wb = net.enc(xb)
        z = net.pair(za, wa, zb, wb)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(z, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        acc.append((float(loss.detach()), float(((z > 0).float() == y).float().mean())))
        if (step + 1) % 250 == 0 or step + 1 == a.steps:
            row = {"step": step + 1, "loss": round(float(np.mean([v[0] for v in acc])), 4), "acc": round(float(np.mean([v[1] for v in acc])), 4), "minutes": round((time.time() - t0) / 60, 2)}
            if (step + 1) % 1000 == 0 or step + 1 == a.steps:
                net.eval()
                row |= evaluate(net, test, np.random.default_rng(1))
                row["surgery_grad_weight"] = surgery(net)
                net.train()
            log.append(row)
            print(json.dumps(row), flush=True)
            acc = []
    torch.save({"net": net.state_dict(), "k": a.k, "top": a.top, "log": log}, out / "reach.pt")
    json.dump({"args": vars(a), "log": log}, open(out / "fit.json", "w"), indent=1)


if __name__ == "__main__":
    main()
