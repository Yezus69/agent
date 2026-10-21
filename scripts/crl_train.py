import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from couch.agent.crl import CHAIN, CRL, HZ, PLACES, Windows, device, fit, goals, losses, stats, stores

WEIGHT = {"foot": 1.0, "sup": 1.0, "saw": 0.5, "fade": 1.0, "hit": 0.5, "lat": 0.25, "q": 0.5, "v": 0.5, "reach": 0.5, "ens": 1.0, "pv": 1.0, "pv0": 1.0, "u": 1.0, "u0": 1.0, "hz": 1.0, "prop": 0.5, "opp": 0.25, "opp_m": 0.5, "ent": 0.5, "ent_c": 0.5}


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
    ap.add_argument("--progress", default=None, help="dir of <run>.npz place labels (tick, body, place, place2): trains the progress value pv by TD toward the chain's waypoints")
    ap.add_argument("--chain", default=CHAIN, help="waypoint phrases embedded once as the goals of pv (kept in the checkpoint after that)")
    ap.add_argument("--shuffle-outcomes", type=int, default=0, help="1: lineage Fs, every store's outcome bits (hit, death, exit, dealt, milestone) are rolled per body by a seeded offset in [R/3, 2R/3]; same windows, same compute")
    ap.add_argument("--prop-arms", default="V", help="comma list of crl arms (<run>/crl_arms.json) whose planned rows (not FORCED/XP) train the proposal head on the executed chunk with the plan's goal; F takes V, its twin Fs takes W")
    ap.add_argument("--imagined", default="", help="scripts/imagine.py output of this lineage (imagined_<name>.bin): its agreed solutions train the proposal head at their rows, weighted by agreement; re-read when it changes")
    ap.add_argument("--ms-gate", default="", help="path of an admission file: until it exists the checkpoint carries t_ms None, so the scorer prices milestones 0 while the head keeps training")
    ap.add_argument("--arrive-milestone", type=int, default=1, help="1: a verified chain advance (ev ARRIVE, chain.jsonl advance why=verified) is a milestone positive at its row for u and the price; Fs rolls it with the other outcomes")
    ap.add_argument("--reinit", default="", help="comma list of heads re-initialised after loading: fade (ev row 3), u, hz")
    ap.add_argument("--opp-mem", type=int, default=0, help="1: the scene head reads a per-cell memory (GRU over each cell's last 4.5 s at 0.5 s steps)")
    ap.add_argument("--every-steps", type=int, default=0, help="also save <name>_s<step>.pt at every multiple of this step count (step-matched comparisons across lineages)")
    ap.add_argument("--until-step", type=int, default=0, help="stop (and save) at this step")
    ap.add_argument("--stores", default="", help="comma list of store dirs to train on instead of every store under runs/")
    ap.add_argument("--hold", type=int, default=6, help="bodies b %% hold == hold - 1 are held out of training")
    a = ap.parse_args()
    roots = (lambda: [Path(x) for x in a.stores.split(",")]) if a.stores else stores
    out, name, dev = Path(a.out), ("t0" if a.twin else "crl") + (f"_{a.name}" if a.name else ""), torch.device(a.dev)
    out.mkdir(parents=True, exist_ok=True)
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
    ck = out / f"{name}.pt"
    src = ck if ck.exists() else Path(a.init) if a.init else None
    state = torch.load(src, map_location="cpu") if src is not None else None
    G = state.get("goals") if state is not None else None
    if G is None and a.progress:
        G = goals(a.chain, a.dev)
        torch.cuda.empty_cache() if dev.type == "cuda" else None
    keep = {} if G is None else {"goals": G}
    gv = None
    if G is not None and a.progress:
        ids = [x["id"] for x in json.load(open(a.chain))["waypoints"]]
        assert set(ids) <= set(G), f"goals lack {set(ids) - set(G)}"
        gv = [G[k] for k in ids][:PLACES]
    win = Windows(roots(), hold=a.hold, seed=a.seed + 7 * a.twin, arm=a.xp_arm, remap=a.remap_weight, place=a.progress, goals=gv, shuffle=a.seed + 1 if a.shuffle_outcomes else None, parms=[x for x in a.prop_arms.split(",") if x], imagined=a.imagined or None, arrive=bool(a.arrive_milestone))
    factors = win.src[0].factors
    m = CRL.warm(a.dyn, factors, belief=not a.twin, mem=state.get("mem", a.opp_mem) if state is not None and src == ck else a.opp_mem)
    step, grown, miss = 0, [], [k for k in m.state_dict()]
    if state is not None:
        own = m.state_dict()
        sd, grown = fit({k: v for k, v in state["crl"].items() if not k.startswith("ens.") or (k in own and own[k].shape == v.shape)}, own)
        miss = m.load_state_dict(sd, strict=False).missing_keys
        if any(not k.startswith(("ens.", "pv.", "u.", "hz.", "prop.", "opp.", "enth.")) for k in miss):
            raise KeyError(f"{src} lacks {miss}")
        step = state["step"]
        miss = miss + grown
        if src != ck or miss:
            state.pop("opt", None)
    else:
        m.mu, m.sd = stats(win)
    fresh = src != ck
    re = set(x for x in a.reinit.split(",") if x) if fresh else set()
    if "fade" in re:
        with torch.no_grad():
            ref = torch.nn.Linear(m.ev.in_features, 1)
            m.ev.weight[3], m.ev.bias[3] = ref.weight[0], ref.bias[0]
    for k in ("u", "hz"):
        if k in re:
            for x in getattr(m, k):
                if hasattr(x, "reset_parameters"):
                    x.reset_parameters()
    pdh = lambda: (lambda n, f: (f, n, f / n if n else 0.0))(*(sum(s.dh[i] for s in win.src) for i in (0, 1)))

    def tally():
        m.events = [sum(s.count[i] for s in win.src) for i in range(4)]
        m.hzevents = [m.events[e] for e, _ in HZ]
        n, f = (sum(s.dm[i] for s in win.src) for i in (0, 1))
        m.p_md, tm = f / n if n else 0.0, [t for s in win.src for t in s.tm]
        m.t_ms = float(np.median(tm)) if tm and (not a.ms_gate or os.path.exists(a.ms_gate)) else None
        m.props = sum(s.props for s in win.src)
        return pdh()

    nf, nh, m.p_dh = tally()
    m.to(dev).train()
    pvt = copy.deepcopy(m.pv).requires_grad_(False)
    if state is not None and "pvt" in state and not any(k.startswith("pv.") for k in miss):
        pvt.load_state_dict(state["pvt"])
    ut = copy.deepcopy(m.u).requires_grad_(False)
    if state is not None and "ut" in state and "u" not in re and not any(k.startswith("u.") and k not in grown for k in miss):
        ut.load_state_dict(fit(state["ut"], ut.state_dict())[0])
    warm = [p for k, p in m.named_parameters() if k.startswith("dyn.")]
    new = [p for k, p in m.named_parameters() if not k.startswith("dyn.")]
    opt = torch.optim.AdamW([{"params": warm, "lr": 1e-4}, {"params": new, "lr": 3e-4}], weight_decay=0.05)
    if state is not None and "opt" in state:
        opt.load_state_dict(state["opt"])
    log = open(out / f"{name}_train.jsonl", "a")
    w = lambda **r: (log.write(json.dumps(r) + "\n"), log.flush())
    w(event="start", time=time.time(), step=step, twin=a.twin, shuffle_outcomes=a.shuffle_outcomes, arrive_milestone=a.arrive_milestone, reinit=sorted(re), p_dh=[nf, nh, m.p_dh], events=m.events, p_md=m.p_md, t_ms=m.t_ms, props=m.props, prop_arms=a.prop_arms, imagined=a.imagined, grown=grown, dev=a.dev, init=str(src), xp_arm=a.xp_arm, remap_weight=a.remap_weight, params=sum(p.numel() for p in m.parameters()),
      progress=a.progress, goals=list(G) if G else None,
      stores={str(s.root): {"rows": s.R, "n": s.n, "train_bodies": len(s.bodies), "sense": s.sense, "labels": s.labels, "cells": s.cells, "events": {k: int(len(v[0])) for k, v in s.ev.items()}, "places": int((s.lab >= 0).sum()), "deaths": int(s.death.sum()), "ev": (s.root / "ev.bin").exists(), "sensed": s.sensed.tolist(), "outcomes": s.count, "arrive": int(s.arr[:, s.bodies].sum())} for s in win.src})
    if fresh:
        evs, hzev = m.events, m.hzevents
        new = lambda h: h in re or any(k.startswith(h + ".") and k not in grown for k in miss)
        m.events = [0] * len(evs) if new("u") else [x if i < 2 or "u.2.weight" not in grown else 0 for i, x in enumerate(evs)]
        m.hzevents = [0] * len(hzev) if new("hz") else hzev
        m.save(out / f"{name}_h0.pt", step=step, pvt=pvt.state_dict(), ut=ut.state_dict(), **keep)
        m.events, m.hzevents = evs, hzev
        w(event="save", step=step, time=time.time(), path=str(out / f"{name}_h0.pt"))
    q = win.stream(a.windows)
    t0 = last = saved = indexed = time.time()
    ema, wait, n0 = {}, 0.0, step
    names = list(win.MIX) + ["raised_own_sense", "not_raised", "identity", "remapped"]
    fs, fn = torch.zeros(len(names), device=dev), torch.zeros(len(names), device=dev)
    pc = np.zeros(4, np.int64)
    while time.time() - t0 < a.minutes * 60 and not (a.until_step and step >= a.until_step):
        tw = time.time()
        bt = q.get()
        if "pk" in bt:
            pc += np.bincount(np.where(bt["pk"].numpy() == 1, 1 + (bt["py"].numpy() < 0.5), 3 * (bt["pk"].numpy() == 2)).ravel(), minlength=4)
        bt = device(bt, dev)
        wait += time.time() - tw
        diag = {}
        with torch.autocast(dev.type, dtype=torch.bfloat16):
            l = losses(m, bt, diag, pvt, ut)
        g = torch.stack([bt["cat"].flatten(), len(win.MIX) + 1 - bt["raised"].flatten().long(), len(win.MIX) + 2 + bt["mapped"].long().repeat_interleave(bt["pos"].shape[1])])
        for gi in g:
            fs.index_add_(0, gi, diag["foot"].float())
            fn.index_add_(0, gi, diag["n"].float())
        loss = sum(WEIGHT[k] * v for k, v in l.items())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            if "pv" in l:
                torch._foreach_lerp_(list(pvt.parameters()), list(m.pv.parameters()), 0.005)
            torch._foreach_lerp_(list(ut.parameters()), list(m.u.parameters()), 0.005)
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
            w(event="strata", step=step, time=now, foot={k: round(s[i] / c[i], 5) if c[i] else None for i, k in enumerate(names)}, labelled_slots={k: int(c[i]) for i, k in enumerate(names)},
              pv_targets=dict(zip(("none", "arrive", "stop", "boot"), pc.tolist())))
            fs.zero_()
            fn.zero_()
            pc[:] = 0
        if now - indexed >= a.reindex * 60:
            indexed = now
            nf, nh, m.p_dh = tally()
            w(event="reindex", step=step, time=now, grown=win.refresh(roots()), props=m.props, skipped=win.skipped, cells={str(s.root): s.cells for s in win.src if s.map is not None}, places={str(s.root): int((s.lab >= 0).sum()) for s in win.src if s.lstamp is not None})
        if a.every_steps and step % a.every_steps == 0:
            m.save(out / f"{name}_s{step}.pt", step=step, pvt=pvt.state_dict(), ut=ut.state_dict(), **keep)
        if now - saved >= a.save * 60:
            saved = now
            m.save(ck, opt=opt.state_dict(), step=step, pvt=pvt.state_dict(), ut=ut.state_dict(), **keep)
            m.save(out / f"{name}_s{step}.pt", step=step, pvt=pvt.state_dict(), ut=ut.state_dict(), **keep)
            w(event="save", step=step, time=now, path=str(out / f"{name}_s{step}.pt"))
    m.save(ck, opt=opt.state_dict(), step=step, pvt=pvt.state_dict(), ut=ut.state_dict(), **keep)
    m.save(out / f"{name}_s{step}.pt", step=step, pvt=pvt.state_dict(), ut=ut.state_dict(), **keep)
    w(event="end", step=step, time=time.time())
    log.close()


if __name__ == "__main__":
    main()
    os._exit(0)
