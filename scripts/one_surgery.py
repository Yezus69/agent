import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from couch.agent.one import CHUNK, GAMMA, SIL, SPEC, STICK, TwoHot, confirm, eff_of, fetch, future_death, lam_returns, logp, pad32, plan, policy, replay_edges, state, symlog, train_loss
from one import load_net, npz_memmap, read_goals

TERMS = ("rec", "cons", "dec", "v", "rew", "dead", "pain", "prog", "imag", "pi", "out", "place", "inv", "goal", "gpi", "adv", "ev")


class Saved:
    def __init__(self, path):
        z = np.load(path)
        self.x = npz_memmap(path, "x")
        self.c, self.n = self.x.shape[:2]
        for k in SPEC:
            if k != "x":
                kind = torch.zeros(0, dtype=SPEC[k][1]).numpy().dtype
                fill = False if kind == bool else {"mem": 0.0, "kw": 1.0}.get(k, np.nan) if kind.kind == "f" else -1
                setattr(self, k, np.asarray(z[k]) if k in z.files else np.full((self.c, self.n, *SPEC[k][0]), fill, kind))
        if "achieved" not in z.files:
            self.achieved[:] = np.where(self.won, self.gid, -1)
        self.meta = np.array([int(z["t"]), 0, 0, max(int(z.get("lo", 0)), int(z.get("t_end", z["t"])) - self.c)])

    @property
    def t(self):
        return int(self.meta[0])

    def lo(self):
        return max(0, self.t - self.c, int(self.meta[3]))


def part_of(name):
    return name.split(".")[0]


def windows_at(ring, rng, B, T, bodies=None, margin=64):
    bodies = np.arange(ring.n) if bodies is None else np.asarray(bodies)
    s = rng.integers(ring.lo() + margin, ring.t - T - 2, B)
    return s, bodies[rng.integers(len(bodies), size=B)]


def weights(a, b):
    out = {}
    for k in [k for k in a if k in b and a[k].shape == b[k].shape]:
        p = part_of(k)
        d = out.setdefault(p, [0.0, 0.0])
        d[0] += float((b[k].float() - a[k].float()).pow(2).sum())
        d[1] += float(a[k].float().pow(2).sum())
    return {p: round((d[0] / max(d[1], 1e-12)) ** 0.5, 5) for p, d in out.items()}


def pulls(net, th, ring, rng, dev, P, T, batches, memory=0):
    w0 = {k: 0.0 for k in TERMS} | {"mem": memory}
    share = {}
    for _ in range(batches):
        bt = fetch(ring, *windows_at(ring, rng, 8, P + T), P + T, dev)
        for term in TERMS:
            w = dict(w0)
            w[term] = 1.0
            net.zero_grad(set_to_none=True)
            with torch.autocast("cuda", torch.bfloat16):
                loss, _ = train_loss(net, th, bt, P, w, S=8, KD=10, pi_on=True)
            if not loss.requires_grad:
                continue
            loss.backward()
            for name, prm in net.named_parameters():
                if prm.grad is not None:
                    d = share.setdefault(part_of(name), {})
                    d[term] = d.get(term, 0.0) + float(prm.grad.float().norm()) / batches
    net.zero_grad(set_to_none=True)
    return {p: {k: round(v, 5) for k, v in d.items() if v > 0} for p, d in share.items()}


@torch.no_grad()
def dead_units(net, ring, rng, dev, P, T):
    acts = {}
    hooks = []
    for i, blk in enumerate(net.blocks):
        hooks.append(blk.mlp[1].register_forward_hook(lambda m, inp, out, i=i: acts.setdefault(i, []).append((out.float() > 0).reshape(-1, out.shape[-1]).any(0).cpu())))
    bt = fetch(ring, *windows_at(ring, rng, 8, P + T), P + T, dev)
    with torch.autocast("cuda", torch.bfloat16):
        net(bt["x"][:, :-1], bt["a"][:, :-1], bt["sc"][:, :-1], bt["f"][:, :-1])
    for h in hooks:
        h.remove()
    return {f"block{i}": round(1 - float(torch.stack(v).any(0).float().mean()), 4) for i, v in acts.items()}


@torch.no_grad()
def heads(net, th, ring, rng, dev, P, T, batches, KMAX=17, M=15):
    out = {"v": [], "g": [], "gl": [], "vlong": [], "glong": [], "fo": [], "fol": [], "wl": [], "won": [], "auc": {3: [], 7: [], 17: []}, "pred": {3: [], 7: [], 17: []}, "pers": {3: [], 7: [], 17: []}, "death_s": [], "death_y": [], "kl_played": [], "prog": [],
           "plan_agree": [], "adv_hit": [], "ev_s": [], "ev_y": [], "phi": []}
    w_long = GAMMA ** np.arange(2000)
    for _ in range(batches):
        s_, b_ = windows_at(ring, rng, 8, P + T)
        bt = fetch(ring, s_, b_, P + T, dev)
        T1 = bt["x"].shape[1] - 1
        with torch.autocast("cuda", torch.bfloat16):
            h = state(net, bt, T1).float()
        say = net.told(bt["gid"][:, :T1]).float()
        hg = h + say
        B = h.shape[0]
        valid, terminal, group = replay_edges(bt)
        jm = bt["jd"][:, P:T1].bool() & valid[:, P:T1]
        fol, won, near, _ = confirm(bt, P, T1)
        outcome = torch.where(won.bool(), bt["achieved"][:, P:T1], bt["gid"][:, P:T1])
        ho = h[:, P:] + net.told(outcome)
        fo = net.out(ho).float()
        out["fo"].append(fo[..., 0][jm & (near > 0)].cpu())
        out["fol"].append(symlog(fol)[jm & (near > 0)].cpu())
        out["wl"].append(net.win(ho).float()[..., 0][jm].cpu())
        out["won"].append(won[jm].cpu())
        vv = net.values(h[:, P:], th).float()
        v = vv[..., 0]
        out["v"].append(v[jm].cpu())
        out["g"].append(lam_returns(bt["r"][:, P + 1:T1 + 1].float(), vv[..., 1], valid=valid[:, P:T1], terminal=terminal[:, P + 1:T1 + 1])[jm].cpu())
        out["gl"].append(bt["G"][:, P:T1][jm].float().cpu())
        for j in range(len(s_)):
            lo_, hi_ = s_[j] + P + 1, s_[j] + T1 + len(w_long) - 1
            if hi_ < ring.t:
                rows = np.arange(lo_ - 1, hi_ + 1) % ring.c
                edges = {k: torch.from_numpy(getattr(ring, k)[rows, b_[j]])[None] for k in ("dead", "objective", "f", "unreceived", "lid", "tg")}
                _, done, segment = replay_edges(edges)
                windows = np.lib.stride_tricks.sliding_window_view
                observed = windows(segment[0, 1:].numpy(), len(w_long)) == segment[0, :T].numpy()[:, None]
                usable = jm[j].cpu().numpy() & (observed[:, -1] | (observed & windows(done[0, 1:].numpy(), len(w_long))).any(1))
                if usable.any():
                    r = windows(ring.r[rows[1:], b_[j]], len(w_long))
                    out["glong"].append((r[usable] * observed[usable]) @ w_long)
                    out["vlong"].append(vv[j].mean(-1).cpu().numpy()[usable])
        pp = bt["pp"][:, P:T1].float()
        has = pp.sum(-1) > 0.5
        if has.any():
            p1, b1 = policy(net.act(hg[:, P:], eff_of(bt["a"][:, :T1])[:, P:]).float())
            p0, b0 = pp[..., :STICK].clamp(min=1e-6), pp[..., STICK:].clamp(1e-6, 1 - 1e-6)
            k_ = (p0 * (p0.log() - p1.log())).sum(-1) + (b0 * (b0.log() - b1.log()) + (1 - b0) * ((1 - b0).log() - (1 - b1).log())).sum(-1)
            out["kl_played"].append(float(k_[has].mean()))
        rt, lid = bt["rt"][:, P:T1].float(), bt["lid"][:, P:T1]
        phi = net.prog(hg[:, P:]).float()[..., 0]
        out["phi"].append(phi.reshape(-1).cpu())
        for b in range(B):
            ok = torch.isfinite(rt[b])
            for life in lid[b][ok].unique():
                sel = ok & (lid[b] == life)
                if int(sel.sum()) >= 4:
                    r1 = rt[b][sel].argsort().argsort().float()
                    r2 = phi[b][sel].argsort().argsort().float()
                    out["prog"].append(float(torch.corrcoef(torch.stack([r1, r2]))[0, 1]))
        hp_ = h[:, P:]
        advl = bt["adv"][:, P:T1].long()
        on = advl[..., 0] >= 0
        if bool(on.any()):
            top = net.adv(hp_[on]).float().argmax(-1)
            out["adv_hit"].append(float((advl[on] == top[:, None]).any(-1).float().mean()))
        evl = bt["ev"][:, P:T1]
        on = (evl >= 0) & (evl != 1)
        if bool(on.any()):
            out["ev_s"].append(net.ev(hp_[on]).float()[:, 0].cpu())
            out["ev_y"].append((evl[on] > 1.5).cpu())
        act = bt["a"][:, 1:T1 + 1]
        t0 = torch.randint(P, T1 - CHUNK * KMAX - 1, (B, 8), device=dev)
        bi = torch.arange(B, device=dev)[:, None].expand(B, 8)
        bb = bi.reshape(-1)
        N = len(bb)
        seqs = torch.stack([act[bi, t0 + j] for j in range(CHUNK * KMAX)], 2).reshape(N, CHUNK * KMAX, -1)
        alt = seqs[torch.randint(0, N, (N, M), device=dev)]
        allseq = torch.cat([seqs[:, None], alt], 1).reshape(N * (M + 1), CHUNK * KMAX, -1)
        hh = h[bi, t0].reshape(N, -1).repeat_interleave(M + 1, 0)
        alive = torch.ones(N * (M + 1), device=dev)
        for k in range(1, KMAX + 1):
            with torch.autocast("cuda", torch.bfloat16):
                hh = net.dyn(hh, pad32(allseq[:, CHUNK * (k - 1):CHUNK * k]).to(dev)).float()
            alive = alive * (1 - torch.sigmoid(net.dead(hh).float()[:, 0]))
            if k in out["auc"]:
                to = (t0 + CHUNK * k).reshape(-1)
                seen = group[bb, to] == group[bb, t0.reshape(-1)]
                if not seen.any():
                    continue
                tgt = h[bb, to]
                d = (hh.view(N, M + 1, -1) - tgt[:, None]).pow(2).mean(-1)
                d = d[seen]
                out["auc"][k].append(float(((d[:, 1:] > d[:, :1]).float() + 0.5 * (d[:, 1:] == d[:, :1]).float()).mean()))
                with torch.autocast("cuda", torch.bfloat16):
                    xp = net.dec(hh.view(N, M + 1, -1)[:, 0]).float()
                xt = (bt["x"][bb, (t0 + CHUNK * k).reshape(-1)].float() / 32).clamp(-4, 4)
                x0 = (bt["x"][bb, t0.reshape(-1)].float() / 32).clamp(-4, 4)
                out["pred"][k].append(float((xp[seen] - xt[seen]).pow(2).mean()))
                out["pers"][k].append(float((x0[seen] - xt[seen]).pow(2).mean()))
            if k == 10:
                death, observed = future_death(bt["dead"], valid, CHUNK * k)
                mask = observed[bb, t0.reshape(-1)]
                out["death_s"].append((1 - alive.view(N, M + 1)[:, 0])[mask].cpu())
                out["death_y"].append(death[bb, t0.reshape(-1)][mask].cpu())
        hs = h[bi, t0].reshape(N, -1)
        es = eff_of(bt["a"][:, :h.shape[1]])[bi, t0].reshape(N, -1)
        with torch.autocast("cuda", torch.bfloat16):
            _, tgt, _ = plan(net, th, hs, n=32, k=10, eff=es, say=say[bi, t0].reshape(N, -1))
        pnow, _ = policy(net.act(hg[bi, t0].reshape(N, -1), es).float())
        out["plan_agree"].append(float((tgt[:, :STICK].argmax(-1) == pnow.argmax(-1)).float().mean()))
    vg = torch.stack([torch.cat(out["v"]), torch.cat(out["g"]), torch.cat(out["gl"])])
    r = {"value_corr": round(float(torch.corrcoef(vg[:2])[0, 1]), 4) if vg.shape[1] > 10 else None,
         "value_corr_life": round(float(torch.corrcoef(vg[::2])[0, 1]), 4) if vg.shape[1] > 10 else None,
         "value_corr_long": round(float(np.corrcoef(np.concatenate(out["vlong"]), np.concatenate(out["glong"]))[0, 1]), 4) if out["glong"] else None,
         "value_bias_long": round(float(np.mean(np.concatenate(out["vlong"]) - np.concatenate(out["glong"]))), 4) if out["glong"] else None,
         "auc_executed_vs_shuffled": {f"{k * CHUNK / 10:.1f}s": round(float(np.mean(v)), 4) if v else None for k, v in out["auc"].items()},
         "pred_vs_persistence": {f"{k * CHUNK / 10:.1f}s": round(float(np.mean(v) / max(np.mean(out["pers"][k]), 1e-9)), 4) if v else None for k, v in out["pred"].items()},
         "kl_to_played": round(float(np.mean(out["kl_played"])), 4) if out["kl_played"] else None,
         "progress_rank_corr_within_life": round(float(np.nanmean(out["prog"])), 4) if out["prog"] else None, "progress_lives": len(out["prog"]),
         "plan_policy_stick_agree": round(float(np.mean(out["plan_agree"])), 4),
         "progress_pct_1_50_99": [round(float(q), 3) for q in np.percentile(torch.cat(out["phi"]).numpy(), [1, 50, 99])]}
    fo, fol, wl, won = (torch.cat(out[k]) for k in ("fo", "fol", "wl", "won"))
    r["forecast_corr"] = round(float(torch.corrcoef(torch.stack([fo, fol]))[0, 1]), 4) if len(fo) > 10 and float(fol.std()) > 0 else None
    r["star_life_rows"] = int(won.sum())
    if 0 < int(won.sum()) < len(won):
        pos, neg = wl[won > 0], wl[won == 0][:20000]
        r["star_life_auc"] = round(float((pos[:, None] > neg[None]).float().mean()), 4)
    r["advice_top1_in_terra"] = round(float(np.mean(out["adv_hit"])), 4) if out["adv_hit"] else None
    if out["ev_s"]:
        es, ey = torch.cat(out["ev_s"]), torch.cat(out["ev_y"])
        r["event_rows"], r["event_pos"] = int(len(ey)), int(ey.sum())
        if ey.any() and (~ey).any():
            r["event_auc"] = round(float((es[ey][:, None] > es[~ey][None]).float().mean() + 0.5 * (es[ey][:, None] == es[~ey][None]).float().mean()), 4)
    ds, dy = torch.cat(out["death_s"]), torch.cat(out["death_y"])
    if dy.any() and (~dy).any():
        pos, neg = ds[dy], ds[~dy]
        r["death_auc_3s"] = round(float((pos[:, None] > neg[None]).float().mean() + 0.5 * (pos[:, None] == neg[None]).float().mean()), 4)
        r["deaths"] = int(dy.sum())
    return r


@torch.no_grad()
def credit(start, end, ring, dev, ahead=(3, 10, 30), samples=4000, seed=0):
    rng = np.random.default_rng(seed)
    lo, hi = ring.lo() + 400, ring.t - 2
    cnt = ring.cnt.astype(np.float32)
    groups = {}
    for name, ev in (("coin", np.argwhere((cnt > 0.05) & (cnt < 5))), ("star", np.argwhere(cnt >= 40)), ("death", np.argwhere(ring.dead))):
        for k in ahead:
            sel = []
            for s, b in ev[rng.permutation(len(ev))]:
                row = ring.lo() + (s - ring.lo()) % ring.c - k
                if lo <= row < hi and not ring.h[(row + 1) % ring.c, b] and ring.lid[row % ring.c, b] == ring.lid[s, b]:
                    sel.append((int(row), int(b)))
            groups[f"{name}_before_{k}"] = sel[:samples // len(ahead)]
    for g, lab in (("before_verified", 2), ("before_other_step", 1)):
        sel = []
        for s, b in np.argwhere(ring.ev == lab):
            if ring.ev[(s - 1) % ring.c, b] == lab:
                continue
            base = ring.lo() + (s - ring.lo()) % ring.c
            sel += [(int(base - k), int(b)) for k in range(1, SIL + 1) if lo <= base - k < hi and not ring.h[(base - k + 1) % ring.c, b]]
        groups[g] = sel[:samples // len(ahead)]
    rr = rng.integers(lo, hi, samples // 2)
    bb = rng.integers(0, ring.n, samples // 2)
    groups["random"] = [(int(r), int(b)) for r, b in zip(rr, bb) if not ring.h[(r + 1) % ring.c, b]]
    res = {}
    for g, sel in groups.items():
        if not sel:
            continue
        dl = []
        for j in range(0, len(sel), 16):
            chunk = sel[j:j + 16]
            s = np.array([r - 300 for r, _ in chunk])
            b = np.array([b for _, b in chunk])
            bt = fetch(ring, s, b, 301, dev)
            act = bt["a"][:, 301]
            lps = []
            for net in (start, end):
                with torch.autocast("cuda", torch.bfloat16):
                    h = state(net, bt, 301)
                lps.append(logp(net.act(h[:, -1] + net.told(bt["gid"][:, 300]).to(h.dtype), eff_of(bt["a"][:, :301])[:, -1]).float(), act))
            dl.append((lps[1] - lps[0]).cpu())
        d = torch.cat(dl)
        res[g] = {"n": len(d), "dlogp": round(float(d.mean()), 4), "se": round(float(d.std() / len(d) ** 0.5), 4) if len(d) > 1 else None}
    for group in res.values():
        group["over_random"] = round(group["dlogp"] - res["random"]["dlogp"], 4) if "random" in res else None
    return res


@torch.no_grad()
def steps(net, th, ring, dev, P, before=15, after=30, K=10, most=256):
    on = [(r, b) for b in range(ring.n) for r in range(ring.lo() + P + before + 2, ring.t - K * CHUNK - after - 2)
          if ring.ev[r % ring.c, b] >= 1.5 > ring.ev[(r - 1) % ring.c, b] and ring.lid[(r - before) % ring.c, b] == ring.lid[(r + after) % ring.c, b]][:most]
    if not on:
        return {"steps": 0}
    rr, bb = np.array([r for r, _ in on]), np.array([b for _, b in on])
    rise, gap_phi, gap_score = [], [], []
    for i in range(0, len(rr), 32):
        r_, b_ = rr[i:i + 32], bb[i:i + 32]
        bt = fetch(ring, r_ - before - P, b_, P + before + after, dev)
        with torch.autocast("cuda", torch.bfloat16):
            h = state(net, bt, bt["x"].shape[1])
            say = net.told(bt["gid"]).to(h.dtype)
            phi = net.prog(h + say).float()[..., 0]
            rise.append((phi[:, P + before + after] - phi[:, P]).cpu())
            h0, s0 = h[:, P], say[:, P]
            out = {}
            for nm in ("executed", "stand"):
                acts = bt["a"][:, P + 1:P + 1 + K * CHUNK].clone()
                if nm == "stand":
                    acts[..., 0], acts[..., 1:] = 12, 0
                hh, s = h0, torch.zeros(len(r_), device=dev)
                for k in range(K):
                    hh = net.dyn(hh, torch.stack([pad32(acts[:, CHUNK * k + j]) for j in range(CHUNK)], 1).to(hh.dtype))
                    s = s + th.mean(net.rew(hh)).float()
                ph = net.prog(hh + s0).float()[:, 0]
                out[nm] = (ph, s + net.values(hh, th).mean(-1).float() + ph - net.prog(h0 + s0).float()[:, 0])
            gap_phi.append((out["executed"][0] - out["stand"][0]).cpu())
            gap_score.append((out["executed"][1] - out["stand"][1]).cpu())
    rise, gap_phi, gap_score = (torch.cat(x).numpy() for x in (rise, gap_phi, gap_score))
    return {"steps": len(on), "progress_rise_3s": round(float(rise.mean()), 4), "share_rise_ge_0_5": round(float((rise >= 0.5).mean()), 4),
            "imagined_progress_gap_vs_stand": round(float(gap_phi.mean()), 4), "imagined_score_gap_vs_stand": round(float(gap_score.mean()), 4),
            "share_score_prefers_executed": round(float((gap_score > 0).mean()), 4)}


def main():
    ap = argparse.ArgumentParser(description="model surgery for one (D038): what each part learned, what moves it, how its heads read the agent's own frames, and whether credit reaches the choices that caused pay")
    ap.add_argument("run")
    ap.add_argument("--start", default="", help="the checkpoint the run started from (default: the run's earliest ckpt_u*.pt)")
    ap.add_argument("--end", default="", help="default: the run's net.pt")
    ap.add_argument("--replay", default="", help="default: the run's learner_replay.npz")
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--P", type=int, default=128)
    ap.add_argument("--T", type=int, default=256)
    ap.add_argument("--batches", type=int, default=6)
    ap.add_argument("--credit-samples", type=int, default=4000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    run, dev = Path(a.run), torch.device(a.device)
    cks = sorted(run.glob("ckpt_u*.pt"), key=lambda p: int(p.stem.split("_u")[1]))
    start_p = Path(a.start) if a.start else cks[0]
    end_p = Path(a.end) if a.end else run / "net.pt"
    ring = Saved(a.replay or run / "learner_replay.npz")
    start, s0 = load_net(start_p, dev)
    end, s1 = load_net(end_p, dev)
    if (run / "goals.pt").exists():
        read_goals(run / "goals.pt", end, list(s1.get("goals", [])))
    if s1.get("goals", [])[:len(s0.get("goals", []))] == s0.get("goals", []):
        start.set_words(end.words)
    th = TwoHot().to(dev)
    rng = np.random.default_rng(0)
    rep = {"start": str(start_p), "end": str(end_p), "updates": [s0.get("updates"), s1.get("updates")], "rows": int(ring.t - ring.lo())}
    rep["weight_change"] = weights(s0["net"], s1["net"])
    end.train()
    config = run / "config.json"
    memory = json.loads(config.read_text()).get("mem", 0) if config.is_file() else 0
    rep["pull"] = pulls(end, th, ring, rng, dev, a.P, a.T, a.batches, memory)
    end.eval()
    rep["dead_mlp_units"] = dead_units(end, ring, rng, dev, a.P, a.T)
    rep["heads_end"] = heads(end, th, ring, rng, dev, a.P, a.T, a.batches)
    rep["heads_start"] = heads(start, th, ring, np.random.default_rng(0), dev, a.P, a.T, a.batches)
    rep["credit_dlogp"] = credit(start, end, ring, dev, samples=a.credit_samples)
    rep["steps_end"], rep["steps_start"] = steps(end, th, ring, dev, a.P), steps(start, th, ring, dev, a.P)
    json.dump(rep, open(a.out, "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
