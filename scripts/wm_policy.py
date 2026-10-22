import argparse
import glob
import json
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from couch.agent.motor import H, Chunks
from couch.agent.scorer import PX, price
from couch.agent.wm import WM, Data, device, stores
from couch.agent.wmp import MIX, ORDER, QK, Moments, Policy, cost, gfeat, roll, summary, tally, tdloss


def latest(path):
    p = Path(path)
    if p.is_file():
        return str(p)
    snaps = {int(re.search(r"_s(\d+)\.pt$", x)[1]): x for x in glob.glob(str(p / "wm_s*.pt"))}
    return snaps[max(snaps)] if snaps else None


def goals(bt, pos, rng, dev):
    B, A = pos.shape
    ar = torch.arange(B, device=dev)[:, None]
    f0 = torch.nan_to_num(bt["foot"][ar, pos]).flatten(0, 1)
    kg = torch.as_tensor(rng.integers(10, 51, (B, A)), device=dev)
    fk = bt["foot"][ar, (pos + kg).clamp(max=bt["foot"].shape[1] - 1)].flatten(0, 1)
    ok = torch.isfinite(fk[:, :2]).all(-1) & (fk[:, 2] > 0.5)
    hind = torch.where(ok[:, None], torch.nan_to_num(fk[:, :2]), f0[:, :2])
    u = torch.as_tensor(rng.random(B * A), device=dev)
    rnd = (f0[:, :2] + torch.as_tensor(rng.uniform(-120, 120, (B * A, 2)), device=dev, dtype=torch.float32)).clamp(torch.tensor([0.0, 0.0], device=dev), torch.tensor([319.0, 239.0], device=dev))
    g = torch.where((u < 0.5)[:, None], hind, rnd)
    has = (u < 0.8) & ((u >= 0.5) | ok)
    return f0, g, has.float(), hind, ok.float()


def step_losses(wm, pol, bt, a, rng, chunks, P, dev):
    pos = bt["pos"]
    B, A = pos.shape
    ar, span, W = torch.arange(B, device=dev)[:, None], 1 + torch.arange(max(QK), device=dev), getattr(a, "curiosity", 0.0)
    pb = pos + bt["qd"]
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=dev.type == "cuda"):
        mm = wm.state(bt | {"pos": torch.cat([pos, pb], 1)})[0]
        mem, memb = mm[:, :A].flatten(0, 1), mm[:, A:].flatten(0, 1)
        fut = bt["pad"][ar[..., None], pos[..., None] + span].flatten(0, 1)
        hzq = roll(wm, mem, fut[:, None], QK)[0][:, 0]
        hzb = roll(wm, memb, bt["pad"][ar[..., None], pb[..., None] + span].flatten(0, 1)[:, None], QK)[0][:, 0]
    s, N = summary(mem), B * A
    prev = bt["pad"][ar, pos].flatten(0, 1)
    logged = fut[:, :H]
    f0, g, has, hind, hok = goals(bt, pos, rng, dev)
    gi, gh = gfeat(f0, g, has), gfeat(f0, hind, hok)
    smp = pol.actor.sample(s, gi, prev, a.samples, temp=a.temp)
    rnd = chunks.gseq(N, a.random, dev)
    cand = torch.cat([smp, logged[:, None], rnd], 1)
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=dev.type == "cuda"):
        c, info = cost(wm, pol, mem, cand, f0[:, :2], g, has, P, H, a.tcost, a.beta, ref=a.samples, curiosity=W)
        hza = roll(wm, mem, smp, [H])[0][:, :, 0]
    c = c.float()
    sd = c.std(1, keepdim=True) + 1.0
    w = torch.softmax(-(c - c.mean(1, keepdim=True)) / sd / a.tau, 1)
    trust = torch.exp(-info["dis"].float().mean(1) / sd[:, 0])
    lp, ent = pol.actor.logp(s, gi, prev, cand)
    l_im = -(trust * (w * lp).sum(1)).sum() / trust.sum().clamp_min(1e-6) / H
    lb, _ = pol.actor.logp(s, gh, prev, logged[:, None])
    l_bc = -lb.mean() / H
    m = (bt["qm"].flatten(0, 1)[..., None] * bt["sensed"].repeat_interleave(A, 0)[:, None]).expand(-1, -1, 4)
    l_q, q, y = tdloss(pol.critic, hzq.float(), hzb.float(), bt["qy"].flatten(0, 1), bt["qb"].flatten(0, 1), m)
    with torch.no_grad():
        qa, ql = torch.sigmoid(pol.critic(hza.float()))[..., ORDER], torch.sigmoid(q[:, QK.index(H)])[..., ORDER]
        ym = lambda j: (y[..., j] * m[..., j]).sum() / m[..., j].sum().clamp_min(1)
    S = a.samples
    st = smp[..., 0]
    with torch.no_grad():
        met = {"c_actor": c[:, :S].mean(), "c_logged": c[:, S], "c_random": c[:, S + 1:].mean(), "best_actor": (c.argmin(1) < S).float().mean(), "ent": ent[:, :S].mean(), "trust": trust.mean(),
               "press": (smp[..., 1:] > 0).float().mean(), "press_logged": (logged[..., 1:] > 0).float().mean(), "switch_logged": (logged[:, 1:, 0] != logged[:, :-1, 0]).float().mean(), "cells": torch.tensor([float(len(torch.unique(x))) for x in st[:8].flatten(0, 1)]).mean(), "switch": (st[..., 1:] != st[..., :-1]).float().mean(),
               "div": (st[:, :, None] != st[:, None]).float().mean(), "p_hit": info["p"][..., 1].mean(), "p_death": info["p"][..., 0].mean(), "q_hit": torch.sigmoid(q[..., 0]).mean(), "gc": info["gc"].mean(),
               "qa_ms": qa[..., 3].mean(), "ql_ms": ql[..., 3].mean(), "qa_hit": qa[..., 1].mean(), "ql_hit": ql[..., 1].mean(), "qa_death": qa[..., 0].mean(), "ql_death": ql[..., 0].mean(), "gc_actor": info["gc"][:, :S].mean(), "gc_logged": info["gc"][:, S].mean(),
               "y_hit": ym(0), "y_death": ym(1), "y_ms": ym(3), "boot": (bt["qb"].flatten(0, 1) * m > 0).float().sum() / m.sum().clamp_min(1)}
        if W:
            met |= {"cur_actor": info["cur"][:, :S].mean(), "cur_logged": info["cur"][:, S].mean(), "cur_random": info["cur"][:, S + 1:].mean()}
    return {"im": l_im, "bc": l_bc, "q": l_q, "ent": ent[:, :S].mean()}, {k: float(v.mean()) for k, v in met.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wm", required=True, help="a world-model checkpoint, or a directory whose newest wm_s*.pt is used (and followed with --follow)")
    ap.add_argument("--out", default="/home/yezus/agent/runs/s4/wm/policy")
    ap.add_argument("--name", default="wmp")
    ap.add_argument("--dev", default="cuda:1")
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--save-min", type=float, default=30)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--anchors", type=int, default=4)
    ap.add_argument("--samples", type=int, default=16, help="actor chunks per remembered moment, scored in imagination")
    ap.add_argument("--random", type=int, default=4, help="random chunks per moment (baseline in the AWR pool and the metrics)")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--bc", type=float, default=0.5, help="weight of the own-pad prior (hindsight goal) that keeps the actor inside the model's data")
    ap.add_argument("--entropy", type=float, default=0.02)
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=1.0, help="pessimism: cost + beta * |ensemble disagreement|")
    ap.add_argument("--curiosity", type=float, default=0.0, help="the actor's cost - W * the ensemble's foot/outcome disagreement (priced) where both members see little harm; the critic's target never sees it")
    ap.add_argument("--nstep", type=int, default=2, help="chunks of sensed outcomes before the critic bootstraps from its own value at the remembered moment that many chunks later")
    ap.add_argument("--mix", default=",".join(map(str, MIX)), help="practice-moment shares: before sensed events, forced/xp rows, thinker spots (experiment/program/effect), plan flags (commit/wait), uniform")
    ap.add_argument("--tcost", type=float, default=3.0)
    ap.add_argument("--ret", type=float, default=60.0, help="seconds a death costs (the scorer's default)")
    ap.add_argument("--ms-admit", default="", help="a file whose existence admits the measured milestone price (t_ms); until then t_ms is None and a milestone is priced like a death (scorer.price), so the actor does not chase an ungated milestone head")
    ap.add_argument("--warm", type=int, default=2000, help="steps of the own-pad prior and the critic alone before imagination trains the actor")
    ap.add_argument("--stores", default="")
    ap.add_argument("--refresh-min", type=float, default=30, help="re-index the stores this often (the fleet's own store grows)")
    ap.add_argument("--follow", type=int, default=0, help="1: reload the newest world-model snapshot at each refresh")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out, dev = Path(a.out), torch.device(a.dev)
    out.mkdir(parents=True, exist_ok=True)
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
    log = open(out / f"{a.name}_train.jsonl", "a")
    w = lambda **r: (log.write(json.dumps(r) + "\n"), log.flush())
    roots = lambda: [Path(x) for x in a.stores.split(",")] if a.stores else stores()

    def index():
        t0 = time.time()
        d = Data(roots(), A=a.anchors, seed=a.seed, threads=a.threads, log=lambda s: w(event="skip", why=s))
        mo = Moments(d, mix=[float(x) for x in a.mix.split(",")], A=a.anchors, seed=a.seed, threads=a.threads, n=a.nstep)
        st = tally(d.src)
        w(event="data", seconds=round(time.time() - t0, 1), stores=len(d.src), train_frames=int(d.U.sum()), moments=mo.info(), prices=st)
        return mo, st

    def model(path):
        m = WM.load(path, dev)
        for p in m.parameters():
            p.requires_grad_(False)
        return m

    wpath = latest(a.wm)
    wm = model(wpath)
    pol = Policy(wm.factors, wm.cfg["d"]).to(dev).train()
    opt = torch.optim.AdamW([{"params": [p for k, p in pol.named_parameters() if k != "actor.keep"], "base": a.lr}, {"params": [pol.actor.keep], "base": 30 * a.lr, "weight_decay": 0.0}], lr=a.lr, weight_decay=0.01)
    ck = out / f"{a.name}.pt"
    if ck.exists():
        st = torch.load(ck, map_location="cpu", weights_only=False)
        pol.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        pol.step = st.get("step", 0)
    mo, stt = index()
    for k, v in stt.items():
        setattr(pol, k, v if k != "t_ms" or (a.ms_admit and os.path.exists(a.ms_admit)) else None)
    pol.wm_path = wpath
    rng = np.random.default_rng(a.seed + 7)
    chunks = Chunks(1, wm.factors, a.seed)
    P = lambda n: torch.as_tensor(price(pol, np.full(n, PX * a.ret, np.float32)), device=dev)
    w(event="start", time=time.time(), wm=wpath, wm_step=wm.step, step=pol.step, args=vars(a), prices=P(1)[0].tolist(), params=sum(p.numel() for p in pol.parameters()))
    q = mo.stream(a.batch)
    start = saved = refreshed = last = time.time()
    ema, n0 = {}, pol.step

    def save(final=False):
        pol.save(ck, opt=opt.state_dict())
        pol.save(out / f"{a.name}_s{pol.step}.pt")
        w(event="save", step=pol.step, time=time.time(), wm=pol.wm_path, final=final)

    while time.time() - start < a.minutes * 60 and not (out / f"STOP_{a.name}").exists():
        bt = device(q.get(), dev)
        lr = min(1.0, (pol.step + 1) / 200)
        for g in opt.param_groups:
            g["lr"] = g["base"] * lr
        l, met = step_losses(wm, pol, bt, a, rng, chunks, P(a.batch * a.anchors), dev)
        loss = (l["im"] if pol.step >= a.warm else 0.0) + a.bc * l["bc"] + l["q"] - a.entropy * l["ent"]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(pol.parameters(), 1.0)
        opt.step()
        pol.step += 1
        for k, v in list(l.items()) + list(met.items()):
            v = float(v.detach()) if torch.is_tensor(v) else float(v)
            ema[k] = v if k not in ema else 0.95 * ema[k] + 0.05 * v
        now = time.time()
        if pol.step % 25 == 0:
            w(event="step", step=pol.step, time=now, sps=round((pol.step - n0) / (now - last), 3), gn=round(float(gn), 3), mem=round(torch.cuda.max_memory_allocated(dev) / 2 ** 30, 2) if dev.type == "cuda" else 0, **{k: round(v, 5) for k, v in ema.items()})
            last, n0 = now, pol.step
        if now - saved >= a.save_min * 60:
            saved = now
            save()
        if a.refresh_min and now - refreshed >= a.refresh_min * 60:
            refreshed = now
            mo.alive = False
            mo, stt = index()
            for k, v in stt.items():
                setattr(pol, k, v if k != "t_ms" or (a.ms_admit and os.path.exists(a.ms_admit)) else None)
            q = mo.stream(a.batch)
            if a.follow:
                np_ = latest(a.wm)
                if np_ and np_ != pol.wm_path:
                    wm, pol.wm_path = model(np_), np_
                    w(event="wm", path=np_, wm_step=wm.step, step=pol.step)
    save(True)
    log.close()


if __name__ == "__main__":
    main()
    os._exit(0)
