import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from couch.agent.actor import BTN, PLAN, VERBS, Actor, cells, fit, nll, score, targets, verb_of
from couch.agent.forward import NB, Forward, pads, programs

DEV = "cuda"
KEYS = ("ctx", "chunk", "a", "q", "q0")


def load(paths, sets):
    out, spans = {}, []
    for path in paths.split(","):
        z = np.load(path)
        for s in sets:
            if f"{s}.ctx" not in z.files:
                continue
            d = {k: torch.as_tensor(z[f"{s}.{k}"]) for k in KEYS}
            if s in out:
                d["a"] = d["a"] + len(out[s]["ctx"])
                if s == "train":
                    spans.append((len(out[s]["q"]), len(out[s]["q"]) + len(d["q"])))
                out[s] = {k: torch.cat([out[s][k], d[k]]) for k in KEYS}
            else:
                if s == "train":
                    spans.append((0, len(d["q"])))
                out[s] = d
    out["spans"] = spans
    return out


def pools(D, k, n):
    v = verb_of(D["chunk"][:, :k])
    return [(torch.nonzero(v == i).squeeze(1), n[i]) for i in range(len(VERBS))]


def subsets(Q0):
    return {"level": (Q0[:, 1].abs() < 15) & (Q0[:, 0].abs() < 60) & (Q0.norm(dim=-1) > 15), "up": (Q0[:, 1] < -25) & (Q0[:, 0].abs() < 60), "far": Q0.norm(dim=-1) > 80, "all": torch.ones(len(Q0), dtype=torch.bool, device=Q0.device)}


def stats(pad, prev_a):
    a = pad[..., 1] > 0
    ea = a & ~torch.cat([prev_a[:, None] > 0, a[:, :-1]], 1)
    flip = (pad[:, 1:, 0] != pad[:, :-1, 0]).float().mean()
    return {"A_edge": round(float(ea.float().mean()), 4), "Z": round(float((pad[..., 3] > 0).float().mean()), 4), "B": round(float((pad[..., 2] > 0).float().mean()), 4), "flip": round(float(flip), 3), "still": round(float((pad[..., 0] == 12).float().mean()), 3)}


@torch.no_grad()
def evaluate(m, models, actor, D, P, pl, chunks, n=1500, seed=0):
    g = torch.Generator().manual_seed(seed)
    gd = torch.Generator(device=DEV).manual_seed(seed)
    idx = torch.randperm(len(D["q"]), generator=g)[:n]
    C, Q, Q0 = D["ctx"][D["a"][idx]].to(DEV), D["q"][idx].to(DEV), D["q0"][idx].to(DEV)
    prev = C[:, -(2 + NB):]
    hc = m.encode(C, Q)
    res = {}
    played = score(models, C, Q, Q0, D["chunk"][D["a"][idx], :m.k].to(DEV), prev)[:, 0]
    best806, rand806 = [], []
    for j in range(0, n, 8):
        c = score(models, C[j:j + 8], Q[j:j + 8], Q0[j:j + 8], P.repeat(min(8, n - j), 1, 1), prev[j:j + 8])
        best806.append(c.min(1).values), rand806.append(c[:, torch.randint(len(P), (1,), generator=gd, device=DEV)][:, 0])
    best806, rand806 = torch.cat(best806), torch.cat(rand806)
    pc = D["chunk"][D["a"][idx], :PLAN].to(DEV)
    cache = stats(torch.cat([cells(pc)[..., None], (pc[..., 2:2 + BTN] > 0).long()], -1), prev[:, 2])
    for v, name in enumerate(VERBS):
        verb = F.one_hot(torch.full((n,), v, device=DEV), len(VERBS)).float()
        pool, k = pl[v]
        j = pool[torch.randint(len(pool), (n, k), generator=g)]
        bestk = torch.cat([score(models, C[s:s + 32], Q[s:s + 32], Q0[s:s + 32], chunks[j[s:s + 32].flatten(), :m.k].to(DEV), prev[s:s + 32]).min(1).values for s in range(0, n, 32)])
        row = {"cache_pads": cache, "played": {}, "best806": {}, "rand806": {}, "bestK": {}}
        perm = torch.randperm(n, generator=g).to(DEV)
        plans = {"exploit": actor.plan(hc, Q0, verb), "sample": actor.plan(hc, Q0, verb, True, gd), "decoy": actor.plan(m.encode(C, Q[perm]), Q0[perm], verb)}
        costs = {}
        for mode, pad in plans.items():
            ch = actor.chunks(pad, m.k)
            costs[mode] = {"max": score(models, C, Q, Q0, ch, prev)[:, 0]} | {f"m{i}": score([mm], C, Q, Q0, ch, prev)[:, 0] for i, mm in enumerate(models)}
            row[mode] = {"pads": stats(pad, prev[:, 2]), "toward": round(float((torch.sign(actor.xy[pad[:, 0, 0]][:, 0]) == torch.sign(Q0[:, 0])).float().mean()), 3)}
        for sub, sel in subsets(Q0).items():
            row[sub] = {"n": int(sel.sum()), "played": round(float(played[sel].median()), 1), "best806": round(float(best806[sel].median()), 1), "rand806": round(float(rand806[sel].median()), 1), "bestK": round(float(bestk[sel].median()), 1)}
            for mode, c in costs.items():
                row[sub][mode] = {k_: round(float(c_[sel].median()), 1) for k_, c_ in c.items()}
        res[name] = row
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", required=True, help="scoring consequence models, comma separated; the first one's encoder feeds the actor")
    p.add_argument("--data", required=True, help="forward .data.npz files, comma separated (train sets are concatenated)")
    p.add_argument("--out", required=True)
    p.add_argument("--buttons", default="A,B,Z,C_LEFT,C_RIGHT")
    p.add_argument("--rows", type=int, default=200000)
    p.add_argument("--k", default="192,96,32", help="candidate own chunks per verb (go, jump, pound)")
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--bs", type=int, default=1024)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--held", default="held_r2")
    p.add_argument("--recent", type=int, default=0, help="rows of the last this-many --data files count 3x in the search sample")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval-only", action="store_true")
    a = p.parse_args()
    buttons = tuple(a.buttons.split(","))
    assert buttons[:3] == ("A", "B", "Z") and len(buttons) == NB, buttons
    models = [Forward.load(x, DEV) for x in a.models.split(",")]
    m = models[0]
    D = load(a.data, ("train", a.held))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    log = lambda r: (print(json.dumps(r), flush=True), open(out.with_suffix(".jsonl"), "a").write(json.dumps(r) + "\n"))
    gen = torch.Generator().manual_seed(a.seed)
    pl = pools(D["train"], m.k, tuple(int(x) for x in a.k.split(",")))
    log({"pools": {VERBS[i]: int(len(pool)) for i, (pool, _) in enumerate(pl)}, "held": {VERBS[i]: int((verb_of(D[a.held]["chunk"][:, :m.k]) == i).sum()) for i in range(len(VERBS))}, "spans": D["spans"]})
    t0 = time.time()
    tfile = out.with_suffix(".targets.pt")
    if tfile.exists():
        T = torch.load(tfile, map_location="cpu")
    else:
        pool = torch.arange(len(D["train"]["q"]))
        for lo, hi in D["spans"][-a.recent:] if a.recent else []:
            pool = torch.cat([pool, torch.arange(lo, hi).repeat(2)])
        rows = pool[torch.randperm(len(pool), generator=gen)[:a.rows]]
        T = targets(models, D["train"], pl, rows, m.k, D["train"]["chunk"], gen=gen, log=log)
        torch.save(T, tfile)
    H = targets(models, D[a.held], pl, torch.randperm(len(D[a.held]["q"]), generator=gen)[:6000], m.k, D["train"]["chunk"], gen=gen, log=log)
    log({"targets_min": round((time.time() - t0) / 60, 1), "n": int(len(T["row"])), "cost_med": {VERBS[v]: round(float(T["cost"][T["verb"] == v].median()), 1) for v in range(len(VERBS))}})
    if a.eval_only:
        actor = Actor.load(out, DEV)
    else:
        actor = fit(m, D["train"], T, steps=a.steps, bs=a.bs, lr=a.lr, seed=a.seed, log=log, held=H, DH=D[a.held])
        actor.save(out, args=vars(a), models=a.models)
    P = torch.as_tensor(np.stack([pads(x) for x in programs(m.k, NB, 0, 2)[0]]), device=DEV, dtype=torch.float32)
    res = {"min": round((time.time() - t0) / 60, 1), "held_nll": nll(m, actor, D[a.held], H, DEV), "held": evaluate(m, models, actor, D[a.held], P, pl, D["train"]["chunk"])}
    print(json.dumps(res, indent=1), flush=True)
    out.with_suffix(".eval.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
