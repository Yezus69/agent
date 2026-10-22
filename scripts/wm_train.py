import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from couch.agent.wm import WEIGHT, Data, device, losses, resume, stores, twin

NAME = {"none": "wm", "t0": "t0", "ta": "ta"}


def update(x, bt, lr, perm, W=0.0, wt=WEIGHT):
    for g in x["opt"].param_groups:
        g["lr"] = lr
    dev = bt["tok"].device
    bk = dict(bt, m=torch.zeros_like(bt["m"])) if x["kind"] == "t0" and bt.get("m") is not None else bt
    with torch.autocast(dev.type, dtype=torch.bfloat16):
        o = x["m"](bk, shuffle=perm if x["kind"] == "ta" else None)
        c = x["m"].contrast(o, bk) if W else {}
    l = losses(o, bk)
    loss = sum(wt[k] * v for k, v in l.items())
    if c:
        loss = loss + W * c["ctr"]
    x["opt"].zero_grad(set_to_none=True)
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(x["m"].parameters(), 1.0)
    if not torch.isfinite(gn):
        return None
    x["opt"].step()
    l = l | c
    for k, v in l.items():
        x["ema"][k] = 0.98 * x["ema"].get(k, v.detach()) + 0.02 * v.detach()
    x["gn"] = gn.detach()
    return l


def rnd(v):
    return round(float(v), 5) if v.numel() == 1 else [round(float(u), 4) for u in v]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--twin", default="none", help="comma list of none|t0|ta; every lineage listed trains on the same batches in this process")
    ap.add_argument("--out", default="/home/yezus/agent/runs/s4/wm")
    ap.add_argument("--dev", default="cuda:0")
    ap.add_argument("--hours", type=float, default=12)
    ap.add_argument("--save-min", type=float, default=30)
    ap.add_argument("--every-steps", type=int, default=0)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--anchors", type=int, default=6)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--stores", default="")
    ap.add_argument("--remap-share", type=float, default=0.0, help="share of windows drawn whole inside one remapped controller segment (maps.bin map > 0); held-out maps are never drawn")
    ap.add_argument("--store-weight", default="", help="NAME=FACTOR,... multiplies the draw probability of stores whose path contains /NAME/")
    ap.add_argument("--blind", type=float, default=0.5, help="share of windows whose last 1-30 frames are masked (pads kept): the state must predict from memory and its own actions")
    ap.add_argument("--recur", type=int, default=0, help="1 adds the recurrent summary token (a GRU over the frames' final-layer tokens) to the state; an 18-token checkpoint resumes with rd zero-padded and the new parts fresh")
    ap.add_argument("--contrast", type=float, default=None, help="weight of the temporal InfoNCE head: the state plus the future pads must pick the true frame at t+k among the window's other targets and the batch's (0 = off); overrides contrast= in --weights")
    ap.add_argument("--move", type=int, default=0, help="1 adds the move head: the camera-compensated displacement of the avatar at the store's flow horizons (y labels, px), from the state and the action GRU; an older checkpoint resumes with the head fresh")
    ap.add_argument("--weights", default="", help="NAME=W,... overrides loss weights (grid foot vis sup out ent ent_vis move contrast); the realised dict is in the start event")
    a = ap.parse_args()
    wt = WEIGHT | {"contrast": 0.0}
    for k, v in (x.split("=") for x in a.weights.split(",") if x):
        assert k in wt, f"unknown weight {k}"
        wt[k] = float(v)
    if a.contrast is not None:
        wt["contrast"] = a.contrast
    out, dev = Path(a.out), torch.device(a.dev)
    out.mkdir(parents=True, exist_ok=True)
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
    sw = {k: float(v) for k, v in (x.split("=") for x in a.store_weight.split(",") if x)}
    kinds = a.twin.split(",")
    tag = "_".join(NAME[k] for k in kinds)
    log = open(out / f"{tag}_train.jsonl", "a")
    w = lambda **r: (log.write(json.dumps(r) + "\n"), log.flush())
    roots = [Path(x) for x in a.stores.split(",")] if a.stores else stores()
    t0 = time.time()
    data = Data(roots, A=a.anchors, seed=a.seed, threads=a.threads, remap=a.remap_share, weight=sw, blind=a.blind, log=lambda s: w(event="skip", why=s))
    w(event="data", seconds=round(time.time() - t0, 1), **data.info())
    lin = []
    for k in kinds:
        torch.manual_seed(a.seed)
        m = twin(k, recur=a.recur, move=a.move).to(dev).train()
        opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=0.05, betas=(0.9, 0.95))
        ck = out / f"{NAME[k]}.pt"
        if ck.exists():
            resume(m, opt, torch.load(ck, map_location="cpu", weights_only=False))
        lin.append({"kind": k, "name": NAME[k], "m": m, "opt": opt, "ck": ck, "ema": {}})
    step = max(0, min(torch.load(x["ck"], map_location="cpu", weights_only=False)["step"] for x in lin) if all(x["ck"].exists() for x in lin) else 0)
    w(event="start", time=time.time(), step=step, kinds=kinds, dev=a.dev, batch=a.batch, anchors=a.anchors, remap_share=a.remap_share, store_weight=sw, blind=a.blind, recur=a.recur, move=a.move, contrast=wt["contrast"], weights=wt, params={x["name"]: sum(p.numel() for p in x["m"].parameters()) for x in lin})
    data.rng = np.random.default_rng([a.seed, step])
    q = data.stream(a.batch)
    stop = out / f"STOP_{tag}"
    gen = torch.Generator(device=dev).manual_seed(a.seed + 1 + step)
    start = last = saved = time.time()
    n0, wait = step, 0.0

    def save(final=False):
        for x in lin:
            x["m"].save(x["ck"], opt=x["opt"].state_dict(), step=step)
            x["m"].save(out / f"{x['name']}_s{step}.pt", step=step)
        w(event="save", step=step, time=time.time(), final=final)

    while time.time() - start < a.hours * 3600 and not stop.exists():
        tw = time.time()
        bt = device(q.get(), dev)
        wait += time.time() - tw
        lr = a.lr * min(1.0, (step + 1) / 500)
        rp = torch.randperm(a.batch, device=dev, generator=gen)
        perm = torch.empty_like(rp)
        perm[rp] = rp.roll(1)
        for x in lin:
            if update(x, bt, lr, perm, wt["contrast"], wt) is None:
                x["bad"] = x.get("bad", 0) + 1
                w(event="nonfinite", step=step, name=x["name"], bad=x["bad"])
        step += 1
        now = time.time()
        if step % min(50, a.every_steps or 50) == 0:
            dt = now - last
            w(event="step", step=step, time=now, sps=round((step - n0) / dt, 3), windows_s=round((step - n0) * a.batch / dt, 1), frames_s=round((step - n0) * a.batch * 150 / dt, 1), wait=round(wait / dt, 3),
              mem=round(torch.cuda.max_memory_allocated(dev) / 2 ** 30, 2) if dev.type == "cuda" else 0.0, **{x["name"]: {k: rnd(v) for k, v in x["ema"].items()} | {"gn": round(float(x["gn"]), 3), "bad": x.get("bad", 0)} for x in lin})
            last, n0, wait = now, step, 0.0
        if now - saved >= a.save_min * 60 or (a.every_steps and step % a.every_steps == 0):
            saved = now if now - saved >= a.save_min * 60 else saved
            save()
    save(True)
    log.close()


if __name__ == "__main__":
    main()
    os._exit(0)
