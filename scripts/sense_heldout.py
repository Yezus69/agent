import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from ladder import NEAR, SUMMIT  # noqa: E402
from landings import telemetry  # noqa: E402

from couch.agent.squirrel import load, mlp, onehot  # noqa: E402


def own_reviews(run):
    rows = [json.loads(x) for x in open(Path(run) / "judge.jsonl") if x.strip()]
    rev = [r for r in rows if r.get("kind") == "review" and r["pairs"] > 0]
    names = sorted(p.name for p in (Path(run) / "judged").glob("c*.npz"))[-len(rev):]
    return dict(zip(names, rev, strict=True))


def zone_of(r, ts, tel):
    lv, pos = tel["level"], tel["pos"]
    i, b, e = r["body"], r["born"], min(r["end"], len(lv))
    land = np.flatnonzero((lv[b:e, i] == 9) & (np.abs(pos[b:e, i]).sum(-1) > 0) & (pos[b:e, i, 1] <= 50))
    t_land = b + int(land[0]) if len(land) else 1 << 40
    k = np.clip(ts - 1, 0, len(lv) - 1)
    p, L = pos[k, i], lv[k, i]
    d = np.linalg.norm(p - np.array(SUMMIT), axis=1)
    c = (L == 9) & (np.abs(p).sum(-1) > 0) & (ts >= t_land)
    z = np.full(len(ts), "other", object)
    z[c & (d >= NEAR) & (p[:, 1] < 150) & (p[:, 2] < 4000)] = "trench"
    z[c & (d < NEAR) & (p[:, 1] < 1000)] = "hill"
    z[c & (d < NEAR) & (p[:, 1] >= 1000) & (p[:, 1] < 1600)] = "foot"
    z[c & (d < NEAR) & (p[:, 1] >= 1600)] = "climb"
    return z, c & (d < NEAR) & (p[:, 0] >= 4500) & (p[:, 1] < 1450)


@torch.no_grad()
def features(ag, x, a, f, k, seed, bs=256):
    fx, fm = [], []
    for s in range(0, len(x), bs):
        ff = f[s:s + bs].copy()
        ff[:, 0] = True
        X, A, Fl = torch.as_tensor(x[s:s + bs], device=ag.dev), onehot(torch.as_tensor(a[s:s + bs], device=ag.dev)), torch.as_tensor(ff, device=ag.dev)
        out = []
        for j in range(k):
            torch.manual_seed(seed + j)
            with ag.amp():
                h, z, post, _ = ag.observe_seq(X, A, Fl)
            out.append(torch.cat([h[:, -1], z[:, -1]], -1).float())
            if j == 0:
                fm.append(torch.cat([h[:, -1].float(), F.one_hot(post[:, -1].float().argmax(-1), post.shape[-1]).flatten(1).float()], -1).half().cpu())
        fx.append(torch.stack(out, 1).half().cpu())
    return torch.cat(fx), torch.cat(fm)


def build(dirs, zone_runs, ag, k, seed):
    rows, tels = {}, {}
    for run in zone_runs:
        tels[run] = telemetry(run)
        for nm, r in own_reviews(run).items():
            rows[nm] = (r, run)
    chunks, seen = [], set()
    for d in dirs:
        d, own = (d[:-4], True) if d.endswith(",own") else (d, False)
        for nm in sorted(p.name for p in Path(d).glob("c*.npz")):
            if nm in seen or (own and nm not in rows):
                continue
            seen.add(nm)
            z = np.load(Path(d) / nm)
            if "xs" in z.files:
                side = Path(d) / ("r" + nm[1:])
                r = z if "rs" in z.files else np.load(side)
                rec = {"name": nm, "kind": "rev", "ts": r["ts"].astype(np.int64), "rs": r["rs"].astype(np.float64), "n": len(z["xs"]), "y": z["y"]}
                rec["fx"], rec["fm"] = features(ag, z["xs"], z["as"], z["fs"], k, seed)
                if nm in rows:
                    row, run = rows[nm]
                    rec["key"], rec["body"], rec["run"] = row["key"], row["body"], run
                    rec["zone"], rec["east"] = zone_of(row, rec["ts"], tels[run])
            else:
                fa, _ = features(ag, z["xa"], z["aa"], z["fa"], k, seed)
                fb, _ = features(ag, z["xb"], z["ab"], z["fb"], k, seed)
                rec = {"name": nm, "kind": "pair", "fa": fa, "fb": fb, "y": z["y"].astype(np.float32)}
            chunks.append(rec)
    return chunks


def novelty(pool, k=10):
    rv = [i for i, c in enumerate(pool) if c["kind"] == "rev"]
    X = torch.cat([pool[i]["fm"].float() for i in rv]).cuda()
    own = torch.as_tensor(np.concatenate([[i] * pool[i]["n"] for i in rv]), device=X.device)
    nov = torch.zeros(len(X), device=X.device)
    for s in range(0, len(X), 1024):
        d = torch.cdist(X[s:s + 1024], X)
        d[own[s:s + 1024, None] == own[None]] = float("inf")
        nov[s:s + 1024] = d.topk(k, largest=False).values.mean(1)
    nov, own = nov.cpu().numpy(), own.cpu().numpy()
    return {i: nov[own == i] for i in rv}


def trim(pool, cap, front):
    rv = [i for i, c in enumerate(pool) if c["kind"] == "rev"]
    nov = novelty(pool)
    top = {i: pool[i]["rs"].max() for i in rv}
    floor = float(np.median(list(top.values())))
    score = {i: float(nov[i][pool[i]["rs"] >= top[i]].max()) for i in rv if top[i] >= floor}
    res = sorted(score, key=lambda i: (-score[i], -i))[:front]
    old = [i for i in rv if i not in res]
    drop = set(old[:max(0, len(old) - cap)])
    keep = [i for i in range(len(pool)) if i not in drop]
    return [pool[i] for i in keep], [keep.index(i) for i in res]


def train(pool, reserve, a, init_sd, shuffle, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    head = mlp(next(c["fx"].shape[-1] for c in pool if c["kind"] == "rev"), 1, 128).cuda()
    if init_sd is not None:
        head.load_state_dict(init_sd)
    opt = torch.optim.AdamW(head.parameters(), 3e-4, eps=1e-5, weight_decay=0.05)
    rs = [c["rs"] if c["kind"] == "rev" else None for c in pool]
    ys = [c["y"] for c in pool]
    if shuffle:
        prng = np.random.default_rng([seed, 1])
        rs = [None if r is None else prng.permutation(r) for r in rs]
        ys = [prng.permutation(y) for y in ys]
    idx = [(i, -1) for i, c in enumerate(pool) if c["kind"] == "rev" for _ in range(64)] + [(i, r) for i, c in enumerate(pool) if c["kind"] == "pair" for r in range(len(c["y"])) if r % 10 != 9]
    idx = np.array(idx)
    kres = int(round(a.batch * a.share)) if reserve else 0
    curve = []
    for u in range(a.updates):
        pick = idx[rng.integers(len(idx), size=a.batch - kres)]
        if kres:
            pick = np.concatenate([pick, np.stack([np.array(reserve)[rng.integers(len(reserve), size=kres)], -np.ones(kres, int)], 1)])
        fa, fb, t, y, reg = [], [], [], [], []
        for i, r in pick:
            c = pool[i]
            j = int(rng.integers(c["fx"].shape[1] if c["kind"] == "rev" else c["fa"].shape[1]))
            if c["kind"] == "rev":
                for _ in range(16):
                    p, q = (int(v) for v in rng.integers(c["n"], size=2))
                    if abs(int(c["ts"][p]) - int(c["ts"][q])) >= 50:
                        break
                d = (rs[i][p] - rs[i][q]) / a.tau
                fa.append(c["fx"][p, j])
                fb.append(c["fx"][q, j])
                t.append(d)
                y.append(1 / (1 + np.exp(-d)))
                reg.append(True)
            else:
                fa.append(c["fa"][r, j])
                fb.append(c["fb"][r, j])
                t.append(np.nan)
                y.append(ys[i][r])
                reg.append(False)
        A, B = torch.stack(fa).cuda().float(), torch.stack(fb).cuda().float()
        pa, pb = head(A).squeeze(-1), head(B).squeeze(-1)
        d, T, Y, M = pa - pb, torch.tensor(t, device="cuda", dtype=torch.float32), torch.tensor(y, device="cuda", dtype=torch.float32), torch.tensor(reg, device="cuda")
        loss = 1e-3 * torch.cat([pa, pb]).pow(2).mean()
        if M.any():
            loss = loss + F.huber_loss(d[M], T[M], delta=a.delta, reduction="sum") / len(d)
        if (~M).any():
            loss = loss + F.binary_cross_entropy_with_logits(d[~M], Y[~M], reduction="sum") / len(d)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 100.0)
        opt.step()
        if (u + 1) % 500 == 0:
            curve.append(round(float(loss.detach()), 4))
    return head, curve


@torch.no_grad()
def score(head, c):
    return head(c["fx"].cuda().float()).squeeze(-1).mean(1).cpu().numpy()


def judge(head, pool, held):
    east = np.concatenate([score(head, c)[c["east"]] for c in pool if c["kind"] == "rev" and "east" in c and c["name"] != held["name"]])
    s = score(head, held)
    z = held["zone"]
    med = {k: (round(float(np.median(s[z == k])), 3) if (z == k).any() else None) for k in ("climb", "foot", "hill", "trench")}
    terra = {k: (round(float(np.median(held["rs"][z == k])), 2) if (z == k).any() else None) for k in ("climb", "foot", "hill", "trench")}
    east_med = round(float(np.median(east)), 3)
    out = {"key": held.get("key"), "chunk": held["name"], "climb_anchors": int((z == "climb").sum()), "sense": med, "terra": terra, "east_hillside_pool": east_med,
           "above_hillside": bool(med["climb"] is not None and med["climb"] > east_med), "above_trench": bool(med["climb"] is not None and med["trench"] is not None and med["climb"] > med["trench"])}
    need_foot = terra["climb"] is not None and terra["foot"] is not None and terra["climb"] - terra["foot"] > 1.0
    out["foot_required"] = bool(need_foot)
    out["above_foot"] = bool(med["climb"] is not None and med["foot"] is not None and med["climb"] > med["foot"])
    out["pass"] = bool(out["above_hillside"] and out["above_trench"] and (out["above_foot"] or not need_foot))
    return out


def main():
    ap = argparse.ArgumentParser(description="link 3: does the C2 sense recognise a climb it never trained on - leave one climbing review out, train the sense as in C2 on frozen world-model features, score the held-out life's anchors (telemetry tags for evaluation only)")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--judged", action="append", default=[], help="judged dirs in age order; a trailing ,own keeps only chunks that map to a --zones run's own reviews")
    ap.add_argument("--zones", action="append", default=[], help="runs whose judge.jsonl and telem/ tag their own review chunks (evaluation only)")
    ap.add_argument("--held", default="", help="comma-separated chunk names to hold out, one fold each")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--updates", type=int, default=6000)
    ap.add_argument("--c2-updates", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--tau", type=float, default=5.0)
    ap.add_argument("--delta", type=float, default=2.0)
    ap.add_argument("--share", type=float, default=0.25)
    ap.add_argument("--cap", type=int, default=200)
    ap.add_argument("--front", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.cuda.set_device(a.device)
    ag = load(a.ckpt, 2, a.device, learn=False, replay=False)
    init = {k: v.clone() for k, v in ag.ps.state_dict().items()}
    chunks = build(a.judged, a.zones, ag, a.k, a.seed)
    held = [c for c in chunks if c["name"] in set(a.held.split(","))]
    res = {"ckpt": a.ckpt, "chunks": len(chunks), "reviews": sum(c["kind"] == "rev" for c in chunks), "folds": {}}
    for h in held:
        pool, reserve = trim([c for c in chunks if c is not h], a.cap, a.front)
        f = {"pool_chunks": len(pool), "reserve": [pool[i]["name"] for i in reserve]}
        for arm, init_sd, upd, sh in (("fresh", None, a.updates, False), ("as_c2", init, a.c2_updates, False), ("control", None, a.updates, True)):
            a_ = argparse.Namespace(**(vars(a) | {"updates": upd}))
            head, curve = train(pool, reserve, a_, init_sd, sh, a.seed)
            f[arm] = judge(head, pool, h) | {"loss_curve": curve}
            print(json.dumps({"held": h["name"], "arm": arm, **{k: f[arm][k] for k in ("sense", "terra", "east_hillside_pool", "above_hillside", "above_trench", "above_foot", "pass")}}), flush=True)
        res["folds"][h["name"]] = f
    pool, reserve = trim(chunks, a.cap, a.front)
    pool += [h for h in held if all(h is not c for c in pool)]
    head, curve = train(pool, reserve, a, None, False, a.seed)
    res["in_sample"] = {h["name"]: judge(head, [c for c in pool if c is not h], h) for h in held} | {"loss_curve": curve}
    fresh = [f["fresh"]["pass"] for f in res["folds"].values()]
    res["verdict"] = {"fresh_passes": int(sum(fresh)), "folds": len(fresh), "pass": bool(len(fresh) and all(fresh)),
                      "as_c2_passes": int(sum(f["as_c2"]["pass"] for f in res["folds"].values())), "control_passes": int(sum(f["control"]["pass"] for f in res["folds"].values()))}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print(json.dumps(res["verdict"]), flush=True)


if __name__ == "__main__":
    main()
