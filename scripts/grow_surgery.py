import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from couch.agent.aim import SPEC, Resid, Ring, TwoHot, kl_ref, logp, resid_from, resid_loss
from aim_fit import members, mm


def load_ring(path):
    info = members(path)
    x = mm(path, "x", info)
    ring = Ring.__new__(Ring)
    ring.c, ring.n = x.shape[:2]
    for k, (s, d) in SPEC.items():
        setattr(ring, k, mm(path, k, info) if k in info else np.zeros((ring.c, ring.n, *s), np.dtype(str(d).split(".")[1])))
    ring.meta = np.array([int(mm(path, "t", info)), 0, 0, 0])
    return ring


def rows_batch(ring, r, b, dev):
    ks = [np.where(ring.same(r - o, r, b), r - o, r) % ring.c for o in Resid.STACK]
    k1 = np.where(ring.same(r - 1, r, b), r - 1, r) % ring.c
    t = lambda v, dt=None: torch.as_tensor(np.asarray(v), device=dev, dtype=dt)
    return ([t(ring.x[k, b]) for k in ks], t(ring.a[ks[0], b]), t(ring.a[k1, b]), t(ring.hl[ks[0], b]), t(ring.a[(r + 1) % ring.c, b]), t(ring.G[r % ring.c, b], torch.float32),
            t(ring.lb[r % ring.c, b], torch.float32))


@torch.no_grad()
def probe(net, th, ring, r, b, dev):
    out = {"n": int(len(r))}
    if not len(r):
        return out
    acc = {k: [] for k in ("V", "G", "A", "d_abs", "kl", "dlogp")}
    for s in range(0, len(r), 512):
        xs, a0, a1, hl, act, G, _ = rows_batch(ring, r[s:s + 512], b[s:s + 512], dev)
        d, vl = net(xs, a0, a1)
        V = th.mean(vl).float()
        lg = hl.float() + d
        acc["V"].append(V)
        acc["G"].append(G)
        acc["A"].append(G - V)
        acc["d_abs"].append(d.abs().mean(-1))
        acc["kl"].append(kl_ref(hl.float(), lg))
        acc["dlogp"].append(logp(lg, act) - logp(hl.float(), act))
    return out | {k: round(float(torch.cat(v).mean()), 4) for k, v in acc.items()}


def main():
    ap = argparse.ArgumentParser(description="model surgery of a grow run: gradients, dead units, probes, credit before paid events")
    ap.add_argument("run")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    run, dev = Path(a.run), torch.device(a.device)
    ring = load_ring(str(run / "learner_replay.npz"))
    net, s = resid_from(a.ckpt or str(run / "resid.pt"), dev)
    net.eval()
    th = TwoHot().to(dev)
    rng = np.random.default_rng(0)
    lo, t = max(0, ring.t - ring.c), ring.t
    res = {"ckpt": a.ckpt or str(run / "resid.pt"), "updates": int(s.get("updates", 0)), "ring_t": int(t), "judged_share": round(float(np.asarray(ring.jd).mean()), 4)}
    r = rng.integers(lo + 6, t - 14, 60000)
    b = rng.integers(ring.n, size=len(r))
    ok = ring.jd[r % ring.c, b] & ~ring.h[(r + 1) % ring.c, b] & ring.lit[r % ring.c, b] & ring.same(r - 4, r + 1, b)
    rj, bj = r[ok][:4096], b[ok][:4096]
    res["probe_random"] = probe(net, th, ring, rj, bj, dev)
    ev = []
    if (run / "judge.jsonl").exists():
        for row in map(json.loads, open(run / "judge.jsonl")):
            ev += [(int(x), int(row["body"])) for x in row.get("events_paid", [])]
    ev = [(x, i) for x, i in ev if lo + 110 <= x < t - 2]
    res["events_in_ring"] = len(ev)
    if ev:
        er, eb = np.array([x for x, _ in ev]), np.array([i for _, i in ev])
        res["before_events"] = {}
        for k in (1, 3, 10, 30, 100):
            rr = er - k
            fresh = ~ring.h[(rr + 1) % ring.c, eb] & ring.same(rr - 4, rr + 1, eb)
            res["before_events"][str(k)] = probe(net, th, ring, rr[fresh], eb[fresh], dev)
    dr = [(x, i) for x, i in zip(*np.nonzero(np.asarray(ring.dead)))]
    rows_d = np.array([(t - 1) - ((t - 1 - x) % ring.c) for x, _ in dr]) if dr else np.zeros(0, int)
    if len(rows_d):
        bd = np.array([i for _, i in dr])
        keep = rows_d - 30 >= lo + 6
        res["before_deaths_30"] = probe(net, th, ring, rows_d[keep] - 30, bd[keep], dev)
    net.train()
    xs, a0, a1, hl, act, G, lb = rows_batch(ring, rj[:512], bj[:512], dev)
    grads = {}
    for part in ("pi", "v"):
        net.zero_grad()
        with torch.autocast("cuda", torch.bfloat16):
            d, vl = net(xs, a0, a1)
            V = th.mean(vl).detach()
            A = G - V
            ratio = torch.exp(logp(hl.float(), act) - lb).clamp(max=5.0).detach()
            w = torch.exp((A / A.std().clamp(min=0.05)).clamp(-3, 3)).clamp(max=20) * ratio
            lg = hl.float() + d
            lpi = -(w * logp(lg, act)).sum() / w.sum() + 0.1 * kl_ref(hl.float(), lg).mean()
            loss = lpi if part == "pi" else th.loss(vl, G).mean()
        loss.backward()
        grads[part] = {n: round(float(p.grad.norm()), 6) for n, p in net.named_parameters() if p.grad is not None and p.dim() > 1}
    res["grad_norm"] = grads
    opt = s.get("opt") or {}
    st = opt.get("state", {})
    names = [n for n, _ in net.named_parameters()]
    lr = (opt.get("param_groups") or [{}])[0].get("lr", 1e-4)
    upd = {}
    for k, v in st.items():
        if "exp_avg" in v and int(k) < len(names) and v["exp_avg"].dim() > 1:
            step = float(v["step"]) if "step" in v else 1.0
            m = v["exp_avg"] / (1 - 0.9 ** step)
            vv = v["exp_avg_sq"] / (1 - 0.999 ** step)
            upd[names[int(k)]] = round(float((lr * m / (vv.sqrt() + 1e-5)).abs().mean()), 8)
    res["adam_update_mean_abs"] = upd
    acts = {}
    with torch.no_grad():
        f = net.feat(*rows_batch(ring, rj[:2048], bj[:2048], dev)[:3])
        hd = net.d[:3](f)
        hv = net.v[:3](f)
    for name, h in (("trunk", f), ("d_hidden", hd), ("v_hidden", hv)):
        dead = (h.abs() < 1e-3).float().mean(0) >= 0.99
        acts[name] = {"units": int(h.shape[-1]), "dead": int(dead.sum()), "mean_abs": round(float(h.abs().mean()), 4)}
    res["units"] = acts
    txt = json.dumps(res, indent=1)
    print(txt)
    if a.out:
        Path(a.out).write_text(txt)


if __name__ == "__main__":
    main()
