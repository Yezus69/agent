import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from couch.agent.squirrel import BURN, load, logp_ent, onehot, policy, sample

KS = (2, 8, 24, 48)


def seqs(rp, rng, B, T, bodies):
    lo = max(0, rp.t - rp.c)
    s = rng.integers(lo, rp.t - T + 1, B)
    e = rng.choice(bodies, B)[:, None]
    k = (s[:, None] + np.arange(T)) % rp.c
    return rp.x[k, e], rp.a[k, e], rp.f[k, e], rp.dead[k, e], rp.h[k, e]


@torch.no_grad()
def feats(ag, x, a, f):
    with ag.amp():
        h, z, _, _ = ag.observe_seq(torch.as_tensor(x, device=ag.dev), onehot(torch.as_tensor(a, device=ag.dev)), torch.as_tensor(f, device=ag.dev))
    return torch.cat([h, z], -1).float()


def pairs(f, dead, held, n, kmax, gen, k=None):
    B, T = f.shape
    dev = f.device
    b = torch.randint(B, (n,), device=dev, generator=gen)
    kk = torch.full((n,), k, device=dev) if k is not None else torch.randint(1, kmax + 1, (n,), device=dev, generator=gen)
    t = BURN + (torch.rand(n, device=dev, generator=gen) * (T - 1 - BURN - kk).clamp(min=1)).long()
    ok = t + kk < T
    cut = (f | dead).float().cumsum(1)
    ok = ok & (cut[b, (t + kk).clamp(max=T - 1)] == cut[b, t]) & ~held[b, (t + 1).clamp(max=T - 1)]
    return b[ok], t[ok], kk[ok]


def train(ag, rp, actors, updates, bodies, log, B=32, T=64, n=1024, kmax=48):
    rng, gen = np.random.default_rng(11), torch.Generator(device=ag.dev).manual_seed(11)
    opts = {k: torch.optim.Adam(a_.parameters(), 1e-4, eps=1e-5) for k, a_ in actors.items()}
    t0 = time.time()
    for u in range(updates):
        x, a, f, dead, held = seqs(rp, rng, B, T, bodies)
        fe = feats(ag, x, a, f)
        A = torch.as_tensor(a, device=ag.dev).float()
        F_, Dd, Hh = torch.as_tensor(f, device=ag.dev), torch.as_tensor(dead, device=ag.dev), torch.as_tensor(held, device=ag.dev)
        b, t, k = pairs(F_, Dd, Hh, n, kmax, gen)
        s, s1, g, act = fe[b, t], fe[b, t + 1], fe[b, t + k], A[b, t + 1]
        with torch.no_grad(), ag.amp():
            adv = (ag.dist(s, g) - ag.dist(s1, g)).float() - 1.0
        tau = adv.abs().mean().clamp(min=0.1)
        w = torch.exp((adv / tau).clamp(-3.0, 3.0)) * (0.98 ** k.float())
        w = w / w.mean()
        stats = {"pairs": int(len(b)), "adv_mean": round(float(adv.mean()), 3), "w_max": round(float(w.max()), 3)}
        for name, actor in actors.items():
            gg = g if name == "learn" else fe[torch.randint(B, (len(b),), device=ag.dev, generator=gen), torch.randint(BURN, T, (len(b),), device=ag.dev, generator=gen)]
            with ag.amp():
                lp, _ = logp_ent(actor(s, gg, torch.ones(len(b), device=ag.dev)), act)
            loss = -(w * lp.float()).mean()
            opts[name].zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 100.0)
            opts[name].step()
            stats[name] = round(float(loss.detach()), 4)
        if (u + 1) % 250 == 0:
            log({"phase": "train", "update": u + 1, "minutes": round((time.time() - t0) / 60, 2)} | stats)


@torch.no_grad()
def evaluate(ag, rp, actors, bodies, log, B=64, T=64, reps=8):
    rng, gen = np.random.default_rng(99), torch.Generator(device=ag.dev).manual_seed(99)
    out = {name: {"info": {}, "top_true": {}, "top_other": {}} for name in actors}
    acc = {name: {k: [[], [], []] for k in KS} for name in actors}
    starts = []
    for r in range(reps):
        x, a, f, dead, held = seqs(rp, rng, B, T, bodies)
        fe = feats(ag, x, a, f)
        A = torch.as_tensor(a, device=ag.dev).float()
        F_, Dd, Hh = torch.as_tensor(f, device=ag.dev), torch.as_tensor(dead, device=ag.dev), torch.as_tensor(held, device=ag.dev)
        for k in KS:
            b, t, kk = pairs(F_, Dd, Hh, 2048, 0, gen, k=k)
            if not len(b):
                continue
            s, g, act = fe[b, t], fe[b, t + kk], A[b, t + 1]
            other = fe[(b + 1 + torch.randint(B - 1, (len(b),), device=ag.dev, generator=gen)) % B, torch.randint(BURN, T, (len(b),), device=ag.dev, generator=gen)]
            m = torch.ones(len(b), device=ag.dev)
            for name, actor in actors.items():
                with ag.amp():
                    lt, _ = logp_ent(actor(s, g, m), act)
                    lo, _ = logp_ent(actor(s, other, m), act)
                    pt, _ = policy(actor(s, g, m))
                    po, _ = policy(actor(s, other, m))
                acc[name][k][0].append((lt.float() - lo.float()).cpu())
                acc[name][k][1].append((pt.argmax(-1) == act[:, 0].long()).float().cpu())
                acc[name][k][2].append((po.argmax(-1) == act[:, 0].long()).float().cpu())
        for H in (8, 32):
            ok = ~((F_ | Dd)[:, 9:9 + H + 1].any(1))
            if ok.any():
                starts.append((H, fe[ok, 8], fe[ok, 8 + H], A[ok, 9]))
    for name in actors:
        for k in KS:
            if acc[name][k][0]:
                out[name]["info"][k] = round(float(torch.cat(acc[name][k][0]).mean()), 4)
                out[name]["top_true"][k] = round(float(torch.cat(acc[name][k][1]).mean()), 4)
                out[name]["top_other"][k] = round(float(torch.cat(acc[name][k][2]).mean()), 4)
    D = ag.rssm.deter
    for name, actor in actors.items():
        out[name]["following"] = {}
        for H in (8, 32):
            s0, sg, a0 = (torch.cat([s[j] for s in starts if s[0] == H])[:256] for j in (1, 2, 3))
            ends = {}
            for mode, mval in (("goal", 1.0), ("no_goal", 0.0)):
                h, z, G, prev = s0[:, :D].repeat(8, 1), s0[:, D:].repeat(8, 1), sg.repeat(8, 1), a0.repeat(8, 1)
                M = torch.full((len(h),), mval, device=ag.dev)
                with ag.amp():
                    for step in range(H):
                        new = sample(actor(torch.cat([h, z], -1), G, M))
                        keep = (torch.rand(len(h), device=ag.dev, generator=gen) < ag.stick) & (step > 0)
                        prev = torch.where(keep[:, None], prev, new)
                        h = ag.rssm.step(h, z, onehot(prev))
                        z = ag.rssm.sample(ag.rssm.prior(h))
                    ends[mode] = float(ag.dist(torch.cat([h, z], -1).float(), G).float().mean())
            with ag.amp():
                ends["start"] = float(ag.dist(s0, sg).float().mean())
            out[name]["following"][H] = {k: round(v, 3) for k, v in ends.items()}
    out["stick_hold"] = float(ag.stick)
    log({"phase": "eval"} | out)
    return out


def main():
    ap = argparse.ArgumentParser(description="offline check: weighted hindsight goal imitation for the lineage's actor on its own recorded play, scored on held-out bodies")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--run", default="..")
    ap.add_argument("--updates", type=int, default=4000)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    run = Path(a.run)
    run.mkdir(parents=True, exist_ok=True)

    def log(row):
        print(json.dumps(row), flush=True)
        with open(run / "hands_wgcsl.jsonl", "a") as fh:
            fh.write(json.dumps(row) + "\n")
    dev = torch.device(a.device)
    torch.cuda.set_device(dev)
    ag = load(a.ckpt, 32, dev, learn=True, replay=True)
    rp = ag.replay
    held = np.arange(rp.n) % 4 == 3
    log({"phase": "load", "replay_t": rp.t, "held_bodies": np.flatnonzero(held).tolist()})
    actors = {"learn": copy.deepcopy(ag.actor), "control": copy.deepcopy(ag.actor)}
    for p in ag.parameters():
        p.requires_grad_(False)
    for act_ in actors.values():
        for p in act_.parameters():
            p.requires_grad_(True)
    evaluate(ag, rp, {"untrained": ag.actor}, np.flatnonzero(held), log)
    train(ag, rp, actors, a.updates, np.flatnonzero(~held), log)
    res = evaluate(ag, rp, actors | {"untrained": ag.actor}, np.flatnonzero(held), log)
    L = res["learn"]
    rules = {"information": L["info"].get(8, 0.0) >= 0.25, "direction": (L["top_true"].get(8, 0.0) - L["top_other"].get(8, 0.0)) >= 0.05,
             "following": L["following"][8]["goal"] <= 0.8 * L["following"][8]["no_goal"]}
    rules["pass"] = all(rules.values())
    log({"phase": "rules"} | rules)
    torch.save(actors["learn"].state_dict(), run / "actor_wgcsl.pt")


if __name__ == "__main__":
    if not {"-h", "--help"} & set(sys.argv) and f"/runs/lab/{os.environ.get('LAB_CARD', '-')}/" not in str(Path(__file__).resolve()):
        raise SystemExit("start this with scripts/lab.py launch <card> (AGENTS.md, protocol 2)")
    main()
