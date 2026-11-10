import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from climb_read import SUMMIT, telemetry
from couch.agent import far


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)).astype(np.float64), np.argsort(np.argsort(b)).astype(np.float64)
    return float(np.corrcoef(ra, rb)[0, 1]) if len(a) > 2 and ra.std() > 0 and rb.std() > 0 else float("nan")


def truth(run, T):
    D = telemetry(run)
    lv, pos = D["level"][:T], D["pos"][:T]
    y = pos[..., 1]
    c = (lv == 9) & (np.abs(pos[..., 0]) + np.abs(pos[..., 2]) > 0)
    landed = np.zeros_like(c)
    for b in range(c.shape[1]):
        on = False
        for t in range(c.shape[0]):
            if not c[t, b]:
                on = False
            elif not on and y[t, b] <= 50:
                on = True
            landed[t, b] = on
    dh = np.hypot(pos[..., 0] - SUMMIT[0], pos[..., 2] - SUMMIT[2])
    mount = c & landed & (dh < 5000)
    return {"y": y, "pos": pos, "course": c & landed, "mount": mount, "up": np.where(mount, np.clip(y, 0, None) / 1000.0, 0.0).astype(np.float32)}


def arm(run, pay, sense=None):
    D = far.read(run)
    T = len(D["lid"])
    tr = truth(run, T)
    T = min(T, len(tr["y"]))
    D = {k: (v[:T] if isinstance(v, np.ndarray) and k != "pay" else v) for k, v in D.items()}
    tr = {k: v[:T] for k, v in tr.items()}
    if pay == "oracle":
        phi = tr["up"]
    elif pay == "recorded":
        phi = D["phis"]
    else:
        phi = sense(run)[:T]
    rec, peak = far.records(phi, D["lid"], D["lit"])
    r = far.pay_rows(D) if pay == "recorded" else rec
    return {"run": str(run), "h": D["h"], "r": r, "peak": peak, "phi": phi, "live": far.alive(D["lid"]), "lid": D["lid"], "lit": D["lit"], "fresh": D["fresh"], "pad": D["pad"], "tr": tr, "T": T}


def inputs(A, dev, extra):
    x = torch.as_tensor(A["h"], device=dev)
    if extra == "none":
        return x, None
    e = np.stack([A["peak"]] + ([A["phi"]] if extra == "both" else []), -1)
    return x, torch.as_tensor(e, device=dev, dtype=torch.float16)


def cat(x, e, sl):
    return x[sl].float() if e is None else torch.cat([x[sl].float(), e[sl].float()], -1)


@torch.no_grad()
def values(net, x, e, bs=4096):
    T, n = x.shape[:2]
    out = torch.empty(T, n, len(net.gammas), device=x.device)
    for t in range(0, T, bs // n):
        out[t:t + bs // n] = net(cat(x, e, slice(t, t + bs // n)))
    return out


def ridge(arms, xs, G, lam=100.0):
    k = xs[0][0].shape[-1] + (0 if xs[0][1] is None else xs[0][1].shape[-1]) + 1
    dev = xs[0][0].device
    A, b = torch.zeros(k, k, device=dev, dtype=torch.float64), torch.zeros(k, G[0].shape[-1], device=dev, dtype=torch.float64)
    for (x, e), g in zip(xs, G):
        T = len(x) - 3000
        for t in range(0, T, 256):
            z = cat(x, e, slice(t, min(t + 256, T))).flatten(0, 1).double()
            z = torch.cat([z, torch.ones(len(z), 1, device=dev, dtype=torch.float64)], -1)
            A += z.T @ z
            b += z.T @ torch.as_tensor(g[t:min(t + 256, T)], device=dev).flatten(0, 1).double()
    n = float(A[-1, -1])
    return torch.linalg.solve(A + lam * n * 1e-4 * torch.eye(k, device=dev, dtype=torch.float64), b).float()


@torch.no_grad()
def lin_values(w, x, e):
    T = len(x)
    out = torch.empty(T, x.shape[1], w.shape[1], device=x.device)
    for t in range(0, T, 256):
        z = cat(x, e, slice(t, t + 256))
        out[t:t + 256] = torch.cat([z, torch.ones(*z.shape[:-1], 1, device=x.device)], -1) @ w
    return out


def credit(r, live, v, fresh, gamma, lam):
    T = len(r)
    nxt = np.concatenate([v[1:], np.zeros_like(v[:1])])
    d = r + gamma * live * nxt - v
    A, acc = np.zeros_like(d), np.zeros(d.shape[1], np.float32)
    for t in range(T - 1, -1, -1):
        dec = fresh[t + 1] if t + 1 < T else np.zeros(d.shape[1], bool)
        acc = d[t] + gamma * live[t] * np.where(dec, lam, 1.0) * acc
        A[t] = acc
    return A, d


def read(A, v, gi, gamma, lam, name, cut=3000):
    tr, T = A["tr"], A["T"]
    G = A["mc"][..., gi]
    ok = np.zeros((T, G.shape[1]), bool)
    ok[:T - cut] = True
    out = {"ev": round(1.0 - float(((G - v)[ok] ** 2).mean() / max(G[ok].var(), 1e-12)), 4), "v_sd": round(float(v[ok].std()), 4), "G_sd": round(float(G[ok].std()), 4)}
    cr, d = credit(A["r"], A["live"], v, A["fresh"], gamma, lam)
    up = tr["up"]
    fut = np.zeros_like(up)
    m = np.zeros_like(up)
    run_max = np.zeros(up.shape[1], np.float32)
    for t in range(T):
        new = (A["lid"][t] != A["lid"][t - 1]) if t else np.ones(up.shape[1], bool)
        run_max = np.where(new, 0.0, np.maximum(run_max, up[t]))
        m[t] = run_max
    W = 600
    best = np.full(up.shape[1], -np.inf, np.float32)
    from collections import deque
    win = deque()
    for t in range(T - 1, -1, -1):
        win.append(up[t])
        if len(win) > W:
            win.popleft()
        fut[t] = np.max(np.stack(win), 0)
    gain = np.clip(fut - m, 0, None)
    d30 = np.zeros_like(up)
    d30[:-300] = up[300:] - up[:-300]
    dec = A["fresh"] & A["lit"] & ok
    for zone, mask in (("course", dec & tr["course"]), ("mountain", dec & tr["mount"] & (tr["y"] > 800))):
        if mask.sum() < 50:
            continue
        out[zone] = {"decisions": int(mask.sum()), "credit_sd": round(float(cr[mask].std()), 5),
                     "credit~gain60_spearman": round(spearman(cr[mask], gain[mask]), 4), "credit~gain60_pearson": round(float(np.corrcoef(cr[mask], gain[mask])[0, 1]), 4),
                     "credit~d30_spearman": round(spearman(cr[mask], d30[mask]), 4), "credit~d30_pearson": round(float(np.corrcoef(cr[mask], d30[mask])[0, 1]), 4),
                     "v~height_spearman": round(spearman(v[mask], up[mask]), 4)}
    return {name: out}


@torch.no_grad()
def policy_terms(net, A, x, dev):
    from couch.agent.one import NB, eff_of, pad32, probs
    T, n = A["lid"].shape
    prev = np.concatenate([np.tile(np.array([12] + [0] * NB, np.uint8), (1, n, 1)), A["pad"][:-1]])
    psi, feat = [], []
    for t in range(0, T, 512):
        h = x[t:t + 512].float()
        lo = max(0, t - 7)
        ef = eff_of(torch.as_tensor(prev[lo:t + 512], device=dev).transpose(0, 1)).transpose(0, 1)[t - lo:]
        lg = net.act(h.flatten(0, 1), ef.flatten(0, 1))
        psi.append((pad32(torch.as_tensor(A["pad"][t:t + 512], device=dev).long()) - probs(lg).view(*h.shape[:2], -1)).half())
    return torch.cat(psi)


@torch.no_grad()
def agreement(net, arms, X, terms, credits, dev, per=4):
    out = {}
    names = list(credits)
    G = {k: [] for k in names}
    for j, (A, (x, _), psi) in enumerate(zip(arms, X, terms)):
        dec = torch.as_tensor(A["fresh"] & A["lit"], device=dev)
        dec[-3000:] = False
        W = torch.stack([torch.as_tensor(credits[k][j], device=dev) * dec for k in names])
        acc = torch.zeros(len(names), per, psi.shape[-1], net.d + 1, device=dev)
        for t in range(0, len(psi), 1024):
            h = x[t:t + 1024].float()
            f = torch.cat([(h - net.fast_mu) / net.fast_sd, torch.ones(*h.shape[:2], 1, device=dev)], -1)
            for g in range(per):
                acc[:, g] += torch.einsum("tbi,tbj,ktb->kij", psi[t:t + 1024, g::per].float(), f[:, g::per], W[:, t:t + 1024, g::per].float())
        for q, k in enumerate(names):
            for g in range(per):
                G[k].append((acc[q, g] / dec[:, g::per].sum().clamp(min=1)).flatten())
    for name in names:
        U = torch.stack(G[name])
        U = U / U.norm(dim=1, keepdim=True).clamp(min=1e-12)
        pr = (U @ U.T)[torch.triu(torch.ones(len(U), len(U), dtype=torch.bool, device=dev), 1)]
        out[name] = {"groups": len(U), "agree": round(float(pr.mean()), 4), "se": round(float(pr.std() / len(pr) ** 0.5), 4)}
    return out


def surgery(net, opt_steps, last):
    rows = {}
    for n_, p in net.named_parameters():
        if p.grad is not None and p.dim() > 1:
            rows[n_] = {"grad": round(float(p.grad.norm()), 5), "w": round(float(p.norm()), 3), "moved": round(float((p.detach() - last[n_]).norm() / (last[n_].norm() + 1e-9)), 5)}
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--test", nargs="+", required=True)
    ap.add_argument("--pay", default="oracle", help="oracle: the life's own record of true height on the mountain, a diagnostic that pays nothing live (H1); recorded: the pays the run itself gave")
    ap.add_argument("--extra", default="both", choices=("none", "peak", "both"), help="beside the trunk state the critic reads the life's own record on the pay sense (peak) and the sense now (both)")
    ap.add_argument("--w", type=int, default=1024)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--ckpt", default="/home/yezus/agent/runs/lab/O56-three/20261108-013218/merged/net.pt", help="the policy whose decisions are credited, for the agreement read")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--L", type=int, default=512)
    ap.add_argument("--B", type=int, default=48)
    ap.add_argument("--lam", type=float, default=0.998)
    ap.add_argument("--trace", type=float, default=0.8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--device", default="cuda:2")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev, rng = torch.device(a.device), np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    arms = {k: [arm(r, a.pay) for r in rs] for k, rs in (("train", a.train), ("test", a.test))}
    for A in arms["train"] + arms["test"]:
        A["mc"] = far.mc(A["r"], A["live"], far.HORIZONS)
        print(json.dumps({"arm": A["run"], "ticks": A["T"], "pay_per_body_h": round(float(A["r"].sum() / (A["T"] * A["r"].shape[1] / 36000)), 3), "lives": int((A["live"] == 0).sum()),
                          "decisions": int(A["fresh"].sum()), "mount_ticks": int(A["tr"]["mount"].sum()), "max_y": float(A["tr"]["y"][A["tr"]["course"]].max()) if A["tr"]["course"].any() else None}), flush=True)
    X = {k: [inputs(A, dev, a.extra) for A in v] for k, v in arms.items()}
    d = X["train"][0][0].shape[-1]
    k = 0 if X["train"][0][1] is None else X["train"][0][1].shape[-1]
    net = far.Far(d, k, a.w, a.layers).to(dev)
    s1, s2, n = torch.zeros(d + k, device=dev, dtype=torch.float64), torch.zeros(d + k, device=dev, dtype=torch.float64), 0
    for x, e in X["train"]:
        for t in range(0, len(x), 512):
            z = cat(x, e, slice(t, t + 512)).flatten(0, 1).double()
            s1, s2, n = s1 + z.sum(0), s2 + (z ** 2).sum(0), n + len(z)
    net.mu.copy_((s1 / n).float())
    net.sd.copy_((s2 / n - (s1 / n) ** 2).clamp(min=1e-6).sqrt().float())
    tgt = far.Far(d, k, a.w, a.layers).to(dev)
    tgt.load_state_dict(net.state_dict())
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
    R = [(torch.as_tensor(A["r"], device=dev), torch.as_tensor(A["live"], device=dev)) for A in arms["train"]]
    gi = len(far.HORIZONS) - 1
    t0, log = time.time(), []

    def evaluate(step):
        net.eval()
        row = {"step": step, "minutes": round((time.time() - t0) / 60, 2)}
        for A, (x, e) in zip(arms["test"], X["test"]):
            v = values(net, x, e).cpu().numpy()
            row.setdefault("test", []).append({"arm": Path(A["run"]).name, "ev_by_horizon": [round(1.0 - float(((A["mc"][:-3000, :, j] - v[:-3000, :, j]) ** 2).mean() / max(A["mc"][:-3000, :, j].var(), 1e-12)), 4) for j in range(len(far.HORIZONS))]}
                                               | read(A, v[..., gi], gi, far.HORIZONS[gi], a.trace, "deep"))
        net.train()
        print(json.dumps(row), flush=True)
        log.append(row)

    last = {n_: p.detach().clone() for n_, p in net.named_parameters()}
    for step in range(a.steps + 1):
        if step % 1000 == 0:
            evaluate(step)
        ia = rng.integers(0, len(R), a.B)
        xs, rs, ls = [], [], []
        for j in ia:
            x, e = X["train"][j]
            s, b = int(rng.integers(0, len(x) - a.L)), int(rng.integers(0, x.shape[1]))
            xs.append(cat(x, e, (slice(s, s + a.L), b)))
            rs.append(R[j][0][s:s + a.L, b])
            ls.append(R[j][1][s:s + a.L, b])
        xb, rb, lb = torch.stack(xs, 1), torch.stack(rs, 1), torch.stack(ls, 1)
        with torch.no_grad():
            G = far.returns(rb, lb, tgt(xb), far.HORIZONS, a.lam)
        loss = net.loss(xb[:-1], G[:-1]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0))
        opt.step()
        with torch.no_grad():
            for p, q in zip(net.parameters(), tgt.parameters()):
                q.lerp_(p, 0.01)
        if step % 250 == 0:
            print(json.dumps({"step": step, "loss": round(float(loss), 5), "grad": round(gn, 4), "G_mean": round(float(G[..., gi].mean()), 4), "G_sd": round(float(G[..., gi].std()), 4)}), flush=True)
    sur = surgery(net, a.steps, last)
    with torch.no_grad():
        act = net.body((xb.float() - net.mu) / net.sd)
    sur["last_layer_dead"] = round(float((act.abs().flatten(0, 1).max(0).values < 1e-6).float().mean()), 4)
    G_tr = [A["mc"] for A in arms["train"]]
    w = ridge(arms["train"], X["train"], G_tr)
    lin, cred = [], {"none": [], "linear": [], "deep": [], "deep_33s": [], "linear_33s": []}
    net.eval()
    for A, (x, e) in zip(arms["test"], X["test"]):
        vl, vd = lin_values(w, x, e).cpu().numpy(), values(net, x, e).cpu().numpy()
        zero = np.zeros_like(vl[..., gi])
        lin.append({"arm": Path(A["run"]).name} | read(A, vl[..., gi], gi, far.HORIZONS[gi], a.trace, "linear") | read(A, zero, gi, far.HORIZONS[gi], a.trace, "no_critic"))
        for name, v, j in (("none", zero, gi), ("linear", vl[..., gi], gi), ("deep", vd[..., gi], gi), ("deep_33s", vd[..., 1], 1), ("linear_33s", vl[..., 1], 1)):
            cred[name].append(credit(A["r"], A["live"], v, A["fresh"], far.HORIZONS[j], a.trace)[0])
        for lam in (0.5, 0.65, 0.95, 0.99):
            for name, v in (("none", zero), ("linear", vl[..., gi]), ("deep", vd[..., gi])):
                cred.setdefault(f"{name}_trace{lam}", []).append(credit(A["r"], A["live"], v, A["fresh"], far.HORIZONS[gi], lam)[0])
        lin[-1]["credit_sd"] = {k_: round(float(v_[-1][A["fresh"] & A["lit"]].std()), 5) for k_, v_ in cred.items()}
    from one import load_net
    pol = load_net(a.ckpt, dev)[0]
    terms = [policy_terms(pol, A, x, dev) for A, (x, _) in zip(arms["test"], X["test"])]
    cred |= {k_ + "_bodies_shuffled": [np.roll(c, 7, axis=1) for c in cred[k_]] for k_ in ("none", "deep")}
    agree = agreement(pol, arms["test"], X["test"], terms, cred, dev)
    far.save(net, out / "far.pt", extra=a.extra, pay=a.pay, steps=a.steps, train=a.train)
    res = {"args": vars(a), "log": log, "linear": lin, "agreement": agree, "surgery": sur}
    json.dump(res, open(out / "fit.json", "w"), indent=1)
    print(json.dumps({"linear": lin, "agreement": agree, "surgery": sur}), flush=True)


if __name__ == "__main__":
    main()
