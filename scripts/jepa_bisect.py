import argparse
import json

import numpy as np
import torch

from couch.agent.archive import Archive, stores
from couch.agent.learn import FAST, load
from couch.agent.policy import cem
from couch.agent.wm import FACT, Feed, padvec

HIST = 150


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--n", type=int, default=1000)
    a = ap.parse_args()
    dev = torch.device(a.device)
    torch.manual_seed(7)
    ag = load(a.ckpt, 1, FACT, a.device, plan=False)
    md = ag.model
    S, E, it = ag.search
    feed = Feed(Archive(stores(), seed=7), HIST)
    L = HIST + 21
    keys = feed.keys(a.n, L, "held", np.zeros(a.n, bool))
    rows = []
    for i in range(0, a.n, 50):
        x = feed.read(keys[i:i + 50], L)
        tok, pad = x["tokens"].to(dev), x["pad"].to(dev)
        with torch.autocast("cuda", torch.bfloat16):
            rows.append((md.encode(tok).float(), pad))
    out = {}
    for h in (10, 20):
        for K in sorted({h, 20}):
            for gkind in ("moment", "frame", "frame_reach", "moment_reach"):
                for space in ("place",):
                    for ctrl in (False, True):
                        fn = md.place if space == "place" else (lambda q: q)
                        rk, gap = [], []
                        for z, pad in rows:
                            N = len(z)
                            zc, ac = z[:, :HIST], padvec(pad[:, :HIST])
                            gi = torch.arange(N, device=dev).roll(1) if ctrl else torch.arange(N, device=dev)
                            g = fn(z[gi][:, [HIST - 1 + h + o for o in FAST]].mean(1) if gkind.startswith("moment") else z[gi, HIST - 1 + h])
                            reach = gkind.endswith("reach")
                            tr = []
                            with torch.autocast("cuda", torch.bfloat16):
                                cem(md, zc, ac, g, K, 1, S=S, E=E, iters=it, prior=ag.prior, space=fn, chunk=ag.chunk, trace=tr, reach=reach)
                                ex = md.imagine(zc, ac, padvec(pad[:, HIST - 1:HIST - 1 + K])[:, None])[:, 0].float()
                            ce = (fn(ex) - g[:, None]).pow(2).sum(-1).amin(-1) if reach else (fn(ex[:, -1]) - g).pow(2).sum(-1)
                            allc = torch.cat(tr, 1).float()
                            rk.append((allc < ce[:, None]).float().mean(1).cpu())
                            gap.append((ce - allc.min(1).values).cpu())
                        r, gp = torch.cat(rk).numpy(), torch.cat(gap).numpy()
                        out[f"goal_t+{h}_horizon{K}_{gkind}_{space}{'_control' if ctrl else ''}"] = {"median_rank": round(float(np.median(r)), 4), "top5pct": round(float((r <= 0.05).mean()), 4), "median_gap": round(float(np.median(gp)), 4)}
    res = {"ckpt": a.ckpt, "n": a.n, "search": [S, E, it], "chunk": ag.chunk, "candidates": S * it, "ranks": out,
           "note": "rank = share of the planner's sampled candidates (iterations x samples) whose imagined terminal cost is below the executed chunk's; 0 = executed best, ~0.5 = chance; control = goal taken from another window"}
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
