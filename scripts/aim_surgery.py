import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from couch.agent.aim import L, MC_H, Hands, Ring, TwoHot, World, gather, hands_loss, logp, policy, world_batch, world_loss
from aim_fit import POST, auc, evaluate, spearman, telemetry


def rel_change(a, b):
    out = {}
    for k in a:
        if k in b and a[k].dtype.is_floating_point:
            mod = k.split(".")[0]
            d, n = float((b[k].float() - a[k].float()).pow(2).sum()), float(a[k].float().pow(2).sum())
            o = out.setdefault(mod, [0.0, 0.0])
            o[0] += d
            o[1] += n
    return {k: round((v[0] / max(v[1], 1e-12)) ** 0.5, 5) for k, v in out.items()}


def grad_norms(model):
    out = {}
    for k, p in model.named_parameters():
        if p.grad is not None:
            mod = k.split(".")[0]
            out[mod] = out.get(mod, 0.0) + float(p.grad.float().pow(2).sum())
    return {k: round(v ** 0.5, 5) for k, v in out.items()}


def activity(model, x_fn):
    acts, hooks = {}, []
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.SiLU):
            hooks.append(mod.register_forward_hook(lambda m_, i_, o_, name=name: acts.setdefault(name, []).append(o_.detach().float().movedim(1, -1).flatten(0, -2) if o_.dim() == 4 else o_.detach().float().flatten(0, -2) if o_.dim() > 2 else o_.detach().float())))
    with torch.no_grad():
        x_fn()
    for h in hooks:
        h.remove()
    out = {}
    for name, v in acts.items():
        a = torch.cat([t.reshape(-1, t.shape[-1]) for t in v])
        dead = (a.abs() < 1e-3).float().mean(0)
        out[name] = {"dead_units": round(float((dead > 0.99).float().mean()), 4), "mean_abs": round(float(a.abs().mean()), 4)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--world0", required=True)
    ap.add_argument("--hands0", default="")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    dev = torch.device(a.device)
    run = Path(a.run)
    rng = np.random.default_rng(a.seed)
    cfg = json.load(open(run / "config.json"))
    meta = json.load(open(run / "meta.json"))
    n = cfg["envs"]
    ring = Ring(cfg["cap"], n)
    ring.load(run / "learner_replay.npz")
    off = int(meta["off"])
    k0, T = telemetry(str(run))
    rep = {"run": str(run), "ring_t": ring.t, "rows": int(min(ring.t, ring.c)), "off": off}

    w0, w1 = World().to(dev), World().to(dev)
    w0.load_state_dict(torch.load(a.world0, map_location=dev, weights_only=False)["net"])
    wsrc = next(p for p in (run / "world.pt", run / "world_pub.pt") if p.exists())
    w1.load_state_dict(torch.load(wsrc, map_location=dev, weights_only=False)["net"])
    rep["world_rel_change"] = rel_change(w0.state_dict(), w1.state_dict())
    X, A = torch.from_numpy(ring.x), torch.from_numpy(ring.a)
    b = world_batch(ring, X, A, rng, 256, dev)
    w1.zero_grad()
    with torch.autocast("cuda", torch.bfloat16):
        loss, st = world_loss(w1, *b[:8], nce_mode=cfg.get("nce", "life"))
    loss.backward()
    rep["world_grad"] = grad_norms(w1)
    rep["world_loss_probe"] = {"loss": round(float(loss), 4)} | {k: round(v, 4) for k, v in st.items()}
    w1.zero_grad()
    w1.eval()
    rep["world_activity"] = activity(w1, lambda: w1.encode(*b[:4]))
    rep["world_eval_own_play"] = evaluate(w1, [(ring, off)], list(range(n)), dev, seed=a.seed, tel=[(k0, T)])
    rep["world0_eval_own_play"] = evaluate(w0.eval(), [(ring, off)], list(range(n)), dev, seed=a.seed, tel=[(k0, T)])

    hsrc = next((p for p in (run / "hands.pt", run / "hands_pub.pt") if p.exists()), None)
    if hsrc is not None:
        h1, th = Hands().to(dev), TwoHot().to(dev)
        h1.load_state_dict(torch.load(hsrc, map_location=dev, weights_only=False)["net"])
        h0 = Hands().to(dev)
        h0src = a.hands0 or str(run / "hands_init.pt")
        if Path(h0src).exists():
            h0.load_state_dict(torch.load(h0src, map_location=dev, weights_only=False)["net"])
        rep["hands_rel_change"] = rel_change(h0.state_dict(), h1.state_dict())
        hi = ring.t - MC_H - L - 2
        r = rng.integers(max(ring.lo() + 6, hi - 200000), hi, 4096)
        bb = rng.integers(n, size=4096)
        ok = ~ring.h[(r + 1) % ring.c, bb] & ring.lit[r % ring.c, bb] & ring.same(r - 4, r + 1, bb)
        r, bb = r[ok][:2048], bb[ok][:2048]
        ks = [np.where(ring.same(r - o, r, bb), r - o, r) % ring.c for o in Hands.STACK]
        xs = [gather(X, k, bb, dev) for k in ks]
        a0, a1 = gather(A, ks[0], bb, dev), gather(A, np.where(ring.same(r - 1, r, bb), r - 1, r) % ring.c, bb, dev)
        act = torch.as_tensor(ring.a[(r + 1) % ring.c, bb], device=dev)
        G = torch.as_tensor(ring.G[r % ring.c, bb], device=dev, dtype=torch.float32)
        prac = torch.as_tensor(ring.mode[(r + 1) % ring.c, bb] == 2, device=dev)
        zg = torch.zeros(len(r), device=dev)
        h1.zero_grad()
        with torch.autocast("cuda", torch.bfloat16):
            lpi, lv, hst = hands_loss(h1, th, xs, a0, a1, xs[0], zg, act, G, prac)
        (lpi + lv).backward()
        rep["hands_grad"] = grad_norms(h1)
        rep["hands_loss_probe"] = {"pi": round(float(lpi), 4), "v": round(float(lv), 4)} | {k: round(v, 4) for k, v in hst.items()}
        h1.zero_grad()
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            f1, f0 = h1.feat(xs, a0, a1), h0.feat(xs, a0, a1)
            g0 = torch.zeros(len(r), 256, device=dev)
            l1, l0 = h1.logits(f1, g0, zg), h0.logits(f0, g0, zg)
            p1, b1 = policy(l1)
            p0, b0 = policy(l0)
            kl = (p0 * (p0.log() - p1.log())).sum(-1) + (b0 * (b0.log() - b1.log()) + (1 - b0) * ((1 - b0).log() - (1 - b1).log())).sum(-1)
            v1 = th.mean(h1.v(f1)).float()
        rep["hands_behaviour"] = {"kl_start_to_end": round(float(kl.mean()), 4), "stick_entropy": round(float(-(p1 * p1.log()).sum(-1).mean()), 4),
                                  "button_prob_sum": round(float(b1.sum(-1).mean()), 4), "exec_logp": round(float(logp(l1, act).mean()), 4),
                                  "v_G_corr": round(float(np.corrcoef(v1.cpu().numpy(), G.cpu().numpy())[0, 1]), 4) if G.std() > 0 else None}
        rep["hands_activity"] = activity(h1, lambda: h1.feat(xs, a0, a1))
        lo = ring.lo()
        pos = np.argwhere((ring.r > 0.2) & ring.lit)
        rows_pos = (pos[:, 0] - (ring.t % ring.c)) % ring.c + max(0, ring.t - ring.c)
        back = {}
        for k in (1, 10, 30, 100):
            rr = rows_pos - k
            keep = (rr - 4 >= lo) & ring.same(rr, rows_pos, pos[:, 1])
            if keep.sum() < 8:
                continue
            rr, bb2 = rr[keep][:1024], pos[:, 1][keep][:1024]
            ks2 = [np.where(ring.same(rr - o, rr, bb2), rr - o, rr) % ring.c for o in Hands.STACK]
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                f = h1.feat([gather(X, q, bb2, dev) for q in ks2], gather(A, ks2[0], bb2, dev), gather(A, np.where(ring.same(rr - 1, rr, bb2), rr - 1, rr) % ring.c, bb2, dev))
                v = th.mean(h1.v(f)).float().cpu().numpy()
            Gk = ring.G[rr % ring.c, bb2]
            back[f"{k}_ticks_before_pay"] = {"n": int(len(rr)), "G": round(float(Gk.mean()), 4), "V": round(float(v.mean()), 4), "adv": round(float((Gk - v).mean()), 4)}
        rep["credit_back"] = back
    rep["pay"] = {"positive_rows": int((ring.r > 0).sum()), "positive_sum": round(float(ring.r[ring.r > 0].sum()), 3), "death_rows": int(ring.dead.sum()),
                  "reach_rows": int(((ring.cnt > 0.5) & (ring.cnt < 1.5)).sum()), "practice_rows": int((ring.mode == 2).sum()), "search_rows": int((ring.mode == 1).sum())}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(rep, open(a.out, "w"), indent=1)
    print(json.dumps(rep)[:4000])


if __name__ == "__main__":
    main()
