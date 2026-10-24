import argparse
import glob
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn.functional as F

from couch.agent.motor import H, Chunks, Dyn
from couch.agent.scorer import PX, price
from couch.agent.wm import MOVE, WM, Data, device
from couch.agent.wmp import MIX, ORDER, QK, REL, RSC, Moments, Policy, attach, cost, gfeat, neutral, roll, summary, tally, tdloss

SMALL = 0.1


def resume(pol, opt, st):
    own = pol.state_dict()
    pol.load_state_dict({k: v if own[k].shape == v.shape else torch.cat([v.to(own[k].device), own[k][len(v):]]) for k, v in st["model"].items()})
    if all(own[k].shape == v.shape for k, v in st["model"].items()):
        opt.load_state_dict(st["opt"])
    pol.step = st.get("step", 0)


def latest(path):
    p = Path(path)
    if p.is_file():
        return str(p)
    snaps = {int(re.search(r"_s(\d+)\.pt$", x)[1]): x for x in glob.glob(str(p / "wm_s*.pt"))}
    return snaps[max(snaps)] if snaps else None


def goals(bt, pos, rng, dev):
    B, A = pos.shape
    ar = torch.arange(B, device=dev)[:, None]
    foot = bt["foot"][ar, pos].flatten(0, 1)
    visible = torch.isfinite(foot[:, :2]).all(-1) & (foot[:, 2] > 0.5)
    f0 = torch.nan_to_num(foot)
    move = bt["move"][:, :, MOVE.index(H)].flatten(0, 1)
    ok = torch.isfinite(move).all(-1) & visible
    hind = f0[:, :2] + torch.where(ok[:, None], move, 0.0)
    u = torch.as_tensor(rng.random(B * A), device=dev)
    rnd = (f0[:, :2] + torch.as_tensor(rng.uniform(-120, 120, (B * A, 2)), device=dev, dtype=torch.float32)).clamp(torch.tensor([0.0, 0.0], device=dev), torch.tensor([319.0, 239.0], device=dev))
    g = torch.where((u < 0.5)[:, None], hind, rnd)
    has = visible & (u < 0.8) & ((u >= 0.5) | ok)
    return f0, g, has.float(), hind, ok.float()


def dynstate(bt, factors):
    pos, dev = bt["pos"], bt["pos"].device
    ar = torch.arange(len(pos), device=dev)[:, None, None]
    ix = pos[..., None] + torch.arange(-2, 1, device=dev)
    seg = bt["seg"][ar, ix]
    first = torch.where(seg[..., 1] != seg[..., 2], pos, torch.where(seg[..., 0] != seg[..., 2], pos - 1, pos - 2))
    tok3 = bt["tok"][ar, ix.clamp_min(first[..., None])].flatten(0, 1)
    foot3 = torch.nan_to_num(bt["foot"][ar, ix.clamp_min(first[..., None])]).flatten(0, 1)
    prev = bt["pad"][ar, ix[..., :2] + 1]
    prev = torch.where((seg[..., :2] == seg[..., 2:])[..., None], prev, neutral(factors, dev)).flatten(0, 1)
    return tok3, prev, foot3


def wmstate(wm, bt, dev):
    pos = bt["pos"]
    B, A = pos.shape
    ar, span = torch.arange(B, device=dev)[:, None], 1 + torch.arange(max(QK), device=dev)
    pb = pos + bt["qd"]
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=dev.type == "cuda"):
        mm = wm.state(bt | {"pos": torch.cat([pos, pb], 1)})[0]
        mem, memb = mm[:, :A].flatten(0, 1), mm[:, A:].flatten(0, 1)
        fut = bt["pad"][ar[..., None], pos[..., None] + span].flatten(0, 1)
        hzq = roll(wm, mem, fut[:, None], QK)[0][:, 0]
        hzb = roll(wm, memb, bt["pad"][ar[..., None], pb[..., None] + span].flatten(0, 1)[:, None], QK)[0][:, 0]
    return mem, fut, hzq, hzb


def rel_loss(pol, bt, hzq, hzb, perm=None):
    B, A = bt["pos"].shape
    rl, rm = bt["rl"], bt["rm"] * bt["rs"][:, None, None]
    if perm is not None:
        rl, rm = rl[perm], rm[perm]
    rl, rm = rl.flatten(0, 1).float(), rm.flatten(0, 1).float()
    q = pol.critic(hzq.float())[..., 4:].float()
    with torch.no_grad():
        qb = pol.critic(hzb.float())[..., 4:].float()
        yh = (rl[:, None, 0] + rl[:, None, 1] * torch.sigmoid(qb[..., 0])).clamp(0, 1)
        yp = RSC * rl[:, None, 2] + rl[:, None, 3] * qb[..., 1]
    mh, k = rm[:, None, 0].expand_as(yh), QK.index(H)
    lh = (F.binary_cross_entropy_with_logits(q[..., 0], yh, reduction="none") * mh).sum() / mh.sum().clamp_min(1)
    lp = (F.smooth_l1_loss(q[..., 1], yp, reduction="none") * mh).sum() / mh.sum().clamp_min(1)
    l5 = (F.binary_cross_entropy_with_logits(q[:, k, 2], rl[:, 4], reduction="none") * rm[:, 1]).sum() / rm[:, 1].sum().clamp_min(1)
    with torch.no_grad():
        mt = lambda x, m: float((x * m).sum() / m.sum().clamp_min(1))
        met = {"y_held": mt(yh[:, k], mh[:, k]), "q_held": mt(torch.sigmoid(q[:, k, 0]), mh[:, k]), "y_prog": mt(yp[:, k], mh[:, k]), "q_prog": mt(q[:, k, 1], mh[:, k]),
               "y50": mt(rl[:, 4], rm[:, 1]), "p50": mt(torch.sigmoid(q[:, k, 2]), rm[:, 1]), "rel_rows": float(rm[:, 0].sum())}
    return lh + lp + l5, met


def step_losses(wm, pol, bt, a, rng, chunks, P, dev, pre=None, perm=None, *, dyn):
    pos = bt["pos"]
    B, A = pos.shape
    ar, W = torch.arange(B, device=dev)[:, None], getattr(a, "curiosity", 0.0)
    mem, fut, hzq, hzb = pre if pre is not None else wmstate(wm, bt, dev)
    s, N = summary(mem), B * A
    prev = bt["pad"][ar, pos].flatten(0, 1)
    logged = fut[:, :H]
    f0, g, has, hind, hok = goals(bt, pos, rng, dev)
    gi, gh = gfeat(f0, g, has), gfeat(f0, hind, hok)
    smp = pol.actor.sample(s, gi, prev, a.samples, temp=a.temp)
    rnd = chunks.gseq(N, a.random, dev)
    cand = torch.cat([smp, logged[:, None], rnd], 1)
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=dev.type == "cuda"):
        anchor_xy = dyn.rollout(*dynstate(bt, wm.factors), cand)
        c, info = cost(wm, pol, mem, cand, f0[:, :2], g, has, P, H, a.tcost, a.beta, ref=a.samples, curiosity=W, anchor_xy=anchor_xy)
        hza = roll(wm, mem, smp, [H])[0][:, :, 0]
    c = c.float()
    sd = c.std(1, keepdim=True) + 1.0
    w = torch.softmax(-(c - c.mean(1, keepdim=True)) / sd / a.tau, 1)
    trust = torch.exp(-info["dis"].float().mean(1) / sd[:, 0])
    lp, ent = pol.actor.logp(s, gi, prev, cand)
    l_im = -(trust * (w * lp).sum(1)).sum() / trust.sum().clamp_min(1e-6) / H
    lb, _ = pol.actor.logp(s, gh, prev, logged[:, None])
    l_bc = -(lb[:, 0] * hok).sum() / hok.sum().clamp_min(1) / H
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
               "y_hit": ym(0), "y_death": ym(1), "y_ms": ym(3), "boot": (bt["qb"].flatten(0, 1) * m > 0).float().sum() / m.sum().clamp_min(1), "hindsight_rows": hok.sum()}
        if W:
            met |= {"cur_actor": info["cur"][:, :S].mean(), "cur_logged": info["cur"][:, S].mean(), "cur_random": info["cur"][:, S + 1:].mean()}
    out = {"im": l_im, "bc": l_bc, "q": l_q, "ent": ent[:, :S].mean()}
    met = {k: float(v.mean()) for k, v in met.items()}
    if pol.rel and "rl" in bt:
        out["rel"], mr = rel_loss(pol, bt, hzq, hzb, perm)
        met |= mr | ({"rel_actor": float(info["rel"][:, :S].mean()), "rel_logged": float(info["rel"][:, S].mean()), "p50_actor": float(info["p50"][:, :S].mean()), "p50_logged": float(info["p50"][:, S].mean())} if "rel" in info else {})
    return out, met


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wm", required=True, help="a world-model checkpoint, or a directory whose newest wm_s*.pt is used (and followed with --follow)")
    ap.add_argument("--dyn", required=True, help="the runtime planner's Dyn checkpoint, frozen for camera-compensated navigation costs")
    ap.add_argument("--out", required=True, help="explicit output directory; an existing NAME.pt is resumed with its optimizer")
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
    ap.add_argument("--stores", required=True, help="explicit comma-separated own-experience stores; verify their ancestry before training")
    ap.add_argument("--refresh-min", type=float, default=30, help="re-index the stores this often (the fleet's own store grows)")
    ap.add_argument("--follow", type=int, default=0, help="1: reload the newest world-model snapshot at each refresh")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--relation", default="", help="a relation from the general vocabulary (near, touching, on_top, away_from, inside) between the avatar and the target entity, counted only on tracks the fleet's judge confirmed (events.jsonl attempt rows; stores without them carry no relation labels): its progress and held events join the critic's TD targets; only the progress is priced, at SMALL times its measured ticks per unit (the judged attempt successes carry the reward)")
    ap.add_argument("--target-id", type=int, default=3, help="the target's entity id in the thinker's chain.json entities")
    ap.add_argument("--target-cls", type=int, default=0, help="match the target by entity class instead of id")
    ap.add_argument("--rel-conf", type=float, default=0.3)
    ap.add_argument("--twin", type=int, default=0, help="1: also train a shuffled-relation twin in this process on the same batches (relation labels permuted across windows)")
    ap.add_argument("--weight", default="", help="store sampling factors, e.g. s4/lantern2=8")
    a = ap.parse_args()
    if not any(x.strip() for x in a.stores.split(",")):
        ap.error("--stores must name the own-experience stores explicitly")
    out, dev = Path(a.out), torch.device(a.dev)
    out.mkdir(parents=True, exist_ok=True)
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
    log = open(out / f"{a.name}_train.jsonl", "a")
    w = lambda **r: (log.write(json.dumps(r) + "\n"), log.flush())
    roots = lambda: [Path(x.strip()) for x in a.stores.split(",") if x.strip()]

    def index():
        t0 = time.time()
        d = Data(roots(), A=a.anchors, seed=a.seed, threads=a.threads, log=lambda s: w(event="skip", why=s), weight={k: float(v) for k, v in (x.split("=") for x in a.weight.split(",") if x)})
        rp = attach(d.src, a.target_cls or a.target_id, a.relation, "cls" if a.target_cls else "id", a.rel_conf) if a.relation else None
        mo = Moments(d, mix=[float(x) for x in a.mix.split(",")], A=a.anchors, seed=a.seed, threads=a.threads, n=a.nstep)
        st = tally(d.src) | ({"rprice": [None, SMALL * rp["prog"]]} if rp else {})
        if rp:
            w(event="relation", prices=rp, rel=a.relation, target=a.target_cls or a.target_id, by="cls" if a.target_cls else "id", conf=a.rel_conf, events=[int(s.rev[:, s.bodies].sum()) for s in d.src], on=[int(s.ron[:, s.bodies].sum()) for s in d.src])
        w(event="data", seconds=round(time.time() - t0, 1), stores=len(d.src), train_frames=int(d.U.sum()), moments=mo.info(), prices=st)
        return mo, st

    def model(path):
        m = WM.load(path, dev)
        for p in m.parameters():
            p.requires_grad_(False)
        return m

    wpath = latest(a.wm)
    wm = model(wpath)
    dyn = Dyn(wm.factors).to(dev).eval()
    with open(a.dyn, "rb") as fh:
        geometry = {"frame": "anchor_camera", "hindsight_ticks": H, "dyn": str(Path(a.dyn).resolve()), "sha256": hashlib.file_digest(fh, "sha256").hexdigest()}
        fh.seek(0)
        sd = torch.load(fh, map_location="cpu", weights_only=False)
    dyn.load_state_dict(sd.get("dyn", sd))
    dyn.requires_grad_(False)
    names = [a.name] + ([a.name + "_shuf"] if a.twin else [])
    pols, opts, cks = [], [], []
    for nm in names:
        pol = Policy(wm.factors, wm.cfg["d"], rel=REL if a.relation else 0).to(dev).train()
        opt = torch.optim.AdamW([{"params": [p for k, p in pol.named_parameters() if k != "actor.keep"], "base": a.lr}, {"params": [pol.actor.keep], "base": 30 * a.lr, "weight_decay": 0.0}], lr=a.lr, weight_decay=0.01)
        ck = out / f"{nm}.pt"
        if ck.exists():
            resume(pol, opt, torch.load(ck, map_location="cpu", weights_only=False))
        pols.append(pol)
        opts.append(opt)
        cks.append(ck)
    mo, stt = index()

    def setstats(stt):
        for pol in pols:
            for k, v in stt.items():
                setattr(pol, k, v if k != "t_ms" or (a.ms_admit and os.path.exists(a.ms_admit)) else None)

    setstats(stt)
    pol = pols[0]
    for p in pols:
        p.wm_path = wpath
    rng = np.random.default_rng(a.seed + 7)
    chunks = Chunks(1, wm.factors, a.seed)
    P = lambda n: torch.as_tensor(price(pol, np.full(n, PX * a.ret, np.float32)), device=dev)
    w(event="start", time=time.time(), wm=wpath, wm_step=wm.step, step=pol.step, args=vars(a), geometry=geometry, prices=P(1)[0].tolist(), rprice=pol.rprice, names=names, params=sum(p.numel() for p in pol.parameters()))
    q = mo.stream(a.batch)
    start = saved = refreshed = last = time.time()
    ema, n0 = [{} for _ in pols], pol.step

    def save(final=False):
        for p, o, ck, nm in zip(pols, opts, cks, names):
            p.save(ck, opt=o.state_dict(), geometry=geometry)
            p.save(out / f"{nm}_s{p.step}.pt", geometry=geometry)
        w(event="save", step=pol.step, time=time.time(), wm=pol.wm_path, final=final)

    while time.time() - start < a.minutes * 60 and not (out / f"STOP_{a.name}").exists():
        bt = device(q.get(), dev)
        pre = wmstate(wm, bt, dev)
        B = bt["pos"].shape[0]
        gns = []
        for i, (p, opt) in enumerate(zip(pols, opts)):
            lr = min(1.0, (p.step + 1) / 200)
            for g in opt.param_groups:
                g["lr"] = g["base"] * lr
            perm = (torch.arange(B, device=dev) + int(rng.integers(1, B))) % B if i else None
            l, met = step_losses(wm, p, bt, a, rng, chunks, P(a.batch * a.anchors), dev, pre, perm, dyn=dyn)
            loss = (l["im"] if p.step >= a.warm else 0.0) + a.bc * l["bc"] + l["q"] + l.get("rel", 0.0) - a.entropy * l["ent"]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gns.append(round(float(torch.nn.utils.clip_grad_norm_(p.parameters(), 1.0)), 3))
            opt.step()
            p.step += 1
            for k, v in list(l.items()) + list(met.items()):
                v = float(v.detach()) if torch.is_tensor(v) else float(v)
                ema[i][k] = v if k not in ema[i] else 0.95 * ema[i][k] + 0.05 * v
        now = time.time()
        if pol.step % 25 == 0:
            for i, nm in enumerate(names):
                w(event="step", name=nm, step=pols[i].step, time=now, sps=round((pol.step - n0) / (now - last), 3), gn=gns[i], mem=round(torch.cuda.max_memory_allocated(dev) / 2 ** 30, 2) if dev.type == "cuda" else 0, **{k: round(v, 5) for k, v in ema[i].items()})
            last, n0 = now, pol.step
        if now - saved >= a.save_min * 60:
            saved = now
            save()
        if a.refresh_min and now - refreshed >= a.refresh_min * 60:
            refreshed = now
            mo.alive = False
            mo, stt = index()
            setstats(stt)
            q = mo.stream(a.batch)
            if a.follow:
                np_ = latest(a.wm)
                if np_ and np_ != pol.wm_path:
                    wm = model(np_)
                    for p in pols:
                        p.wm_path = np_
                    w(event="wm", path=np_, wm_step=wm.step, step=pol.step)
    save(True)
    log.close()


if __name__ == "__main__":
    main()
    os._exit(0)
