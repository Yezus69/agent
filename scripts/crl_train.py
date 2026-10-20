import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from couch.agent.crl import CRL, Windows, device, losses, stats, stores

WEIGHT = {"foot": 1.0, "sup": 1.0, "saw": 0.5, "fade": 1.0, "hit": 0.5, "lat": 0.25, "q": 0.5, "v": 0.5, "reach": 0.5, "ens": 1.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/home/yezus/agent/runs/s3/crl")
    ap.add_argument("--twin", type=int, default=0, help="T0: the same model with the belief off (s0 = e_t)")
    ap.add_argument("--dev", default="cuda:1")
    ap.add_argument("--dyn", default="/home/yezus/agent/runs/s3/crl/dyn0.pt")
    ap.add_argument("--minutes", type=float, default=100, help="training wall time of this process")
    ap.add_argument("--windows", type=int, default=16)
    ap.add_argument("--save", type=float, default=15, help="minutes between checkpoints")
    ap.add_argument("--reindex", type=float, default=10, help="minutes between re-indexing grown stores")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", default=None, help="start a new lineage from these weights (fresh optimizer); a lineage's own checkpoint wins when it exists")
    ap.add_argument("--xp-arm", default=None, help="the xp stratum keeps only xp rows of bodies in this arm of <run>/xp_arms.json")
    ap.add_argument("--name", default="", help="lineage name: checkpoints and logs are crl_<name>*")
    ap.add_argument("--remap-weight", type=float, default=0.5, help="share of windows drawn from remapped controller segments (<run>/maps.bin, map > 0); held-out maps are never drawn")
    a = ap.parse_args()
    out, name, dev = Path(a.out), ("t0" if a.twin else "crl") + (f"_{a.name}" if a.name else ""), torch.device(a.dev)
    out.mkdir(parents=True, exist_ok=True)
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
    win = Windows(stores(), seed=a.seed + 7 * a.twin, arm=a.xp_arm, remap=a.remap_weight)
    factors, ck = win.src[0].factors, out / f"{name}.pt"
    m = CRL.warm(a.dyn, factors, belief=not a.twin)
    step, state = 0, None
    src = ck if ck.exists() else Path(a.init) if a.init else None
    if src is not None:
        state = torch.load(src, map_location="cpu")
        own = m.state_dict()
        miss = m.load_state_dict({k: v for k, v in state["crl"].items() if not k.startswith("ens.") or (k in own and own[k].shape == v.shape)}, strict=False).missing_keys
        if any(not k.startswith("ens.") for k in miss):
            raise KeyError(f"{src} lacks {miss}")
        step = state["step"]
        if src != ck or miss:
            state.pop("opt", None)
    else:
        m.mu, m.sd = stats(win)
    m.to(dev).train()
    warm = [p for k, p in m.named_parameters() if k.startswith("dyn.")]
    new = [p for k, p in m.named_parameters() if not k.startswith("dyn.")]
    opt = torch.optim.AdamW([{"params": warm, "lr": 1e-4}, {"params": new, "lr": 3e-4}], weight_decay=0.05)
    if state is not None and "opt" in state:
        opt.load_state_dict(state["opt"])
    log = open(out / f"{name}_train.jsonl", "a")
    w = lambda **r: (log.write(json.dumps(r) + "\n"), log.flush())
    w(event="start", time=time.time(), step=step, twin=a.twin, dev=a.dev, init=str(src), xp_arm=a.xp_arm, remap_weight=a.remap_weight, params=sum(p.numel() for p in m.parameters()),
      stores={str(s.root): {"rows": s.R, "n": s.n, "train_bodies": len(s.bodies), "sense": s.sense, "labels": s.labels, "cells": s.cells, "events": {k: int(len(v[0])) for k, v in s.ev.items()}} for s in win.src})
    q = win.stream(a.windows)
    t0 = last = saved = indexed = time.time()
    ema, wait, n0 = {}, 0.0, step
    names = list(Windows.MIX) + ["raised_own_sense", "not_raised", "identity", "remapped"]
    fs, fn = torch.zeros(len(names), device=dev), torch.zeros(len(names), device=dev)
    while time.time() - t0 < a.minutes * 60:
        tw = time.time()
        bt = device(q.get(), dev)
        wait += time.time() - tw
        diag = {}
        with torch.autocast(dev.type, dtype=torch.bfloat16):
            l = losses(m, bt, diag)
        g = torch.stack([bt["cat"].flatten(), len(Windows.MIX) + 1 - bt["raised"].flatten().long(), len(Windows.MIX) + 2 + bt["mapped"].long().repeat_interleave(bt["pos"].shape[1])])
        for gi in g:
            fs.index_add_(0, gi, diag["foot"].float())
            fn.index_add_(0, gi, diag["n"].float())
        loss = sum(WEIGHT[k] * v for k, v in l.items())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        step += 1
        for k, v in l.items():
            ema[k] = 0.98 * ema.get(k, float(v)) + 0.02 * float(v)
        now = time.time()
        if step % 100 == 0:
            w(event="step", step=step, time=now, sps=round((step - n0) / (now - last), 2), wait=round(wait / (now - last), 3), grad=round(float(gn), 3),
              mem=round(torch.cuda.max_memory_allocated(dev) / 2 ** 30, 2) if dev.type == "cuda" else 0, **{k: round(v, 5) for k, v in ema.items()})
            last, n0, wait = now, step, 0.0
        if step % 1000 == 0:
            s, c = fs.tolist(), fn.tolist()
            w(event="strata", step=step, time=now, foot={k: round(s[i] / c[i], 5) if c[i] else None for i, k in enumerate(names)}, labelled_slots={k: int(c[i]) for i, k in enumerate(names)})
            fs.zero_()
            fn.zero_()
        if now - indexed >= a.reindex * 60:
            indexed = now
            w(event="reindex", step=step, time=now, grown=win.refresh(), cells={str(s.root): s.cells for s in win.src if s.map is not None})
        if now - saved >= a.save * 60:
            saved = now
            m.save(ck, opt=opt.state_dict(), step=step)
            m.save(out / f"{name}_s{step}.pt", step=step)
            w(event="save", step=step, time=now, path=str(out / f"{name}_s{step}.pt"))
    m.save(ck, opt=opt.state_dict(), step=step)
    m.save(out / f"{name}_s{step}.pt", step=step)
    w(event="end", step=step, time=time.time())


if __name__ == "__main__":
    main()
