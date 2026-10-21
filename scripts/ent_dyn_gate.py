import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch.agent.crl import CRL, ER, NE, OK, Source, entarr, ent_rows
from couch.agent.motor import H
from couch.agent.trigger import auc

MID = (10, 20, 30)
CTX = 152


def rows(s, bodies, col, cls, every, cap, seed):
    rng, out = np.random.default_rng(seed), []
    for b in bodies:
        x = entarr(np.asarray(s.ent[:s.R, b]))
        on = ((x[..., col] == cls) & (x[..., 10] > 0)).any(-1)
        t = np.flatnonzero(on)
        t = t[(t >= CTX) & (t + ER < s.R)]
        t = t[(s.seg[t - CTX + 1, b] == s.seg[t + ER, b])]
        t = t[np.r_[True, np.diff(t // every) > 0]] if len(t) else t
        out += [(b, int(r)) for r in np.sort(rng.permutation(t)[:cap])]
    return np.array(out, np.int64).reshape(-1, 2)


def fetch(s, b, t, C):
    i = t[:, None] + np.arange(-C + 1, 1)[None]
    tok = np.stack([s.frames(int(bb), int(tt) - C + 1, C, np.empty((C, 15, 20, 64), np.int8)) for bb, tt in zip(b, t)])
    g = lambda x: torch.from_numpy(np.ascontiguousarray(x[i, b[:, None]]))
    ent = torch.from_numpy(entarr(np.asarray(s.ent[i, b[:, None]])))
    return torch.from_numpy(tok), torch.nan_to_num(g(s.foot).float()), g(s.pad).long(), g(s.flag).long(), ent


@torch.no_grad()
def predict(net, s, b, t, dev, perm=None, shuf=None, B=16):
    C, out = CTX if net.belief else 4, []
    for i in range(0, len(t), B):
        bb, tt = b[i:i + B], t[i:i + B]
        tok, foot, pad, flag, ent = (x.to(dev) for x in fetch(s, bb, tt, C))
        if shuf is not None:
            _, _, _, _, e2 = fetch(s, b[shuf[i:i + B]], t[shuf[i:i + B]], C)
            ent[:, :-3] = e2[:, :-3].to(dev)
        e, bel = net.context(tok, foot, torch.cat([pad, pad[:, -1:]], 1), flag, ent=ent)
        st, bl = net.start(e[:, -1], bel[:, -2]), bel[:, -2]
        src = np.arange(i, i + len(bb)) if perm is None else perm[i:i + len(bb)]
        fut = torch.from_numpy(np.stack([np.asarray(s.pad[t[j]:t[j] + H, b[j]], np.int64) for j in src])).to(dev)
        o, idx, ok = ent_rows(net, net.roll(st, fut), bl, ent[:, -1])
        out.append((o.float().cpu(), idx.cpu(), ok.cpu()))
    return tuple(torch.cat([x[j] for x in out]) for j in range(3))


def boot(diff, group, n=2000, seed=0):
    ok = np.isfinite(diff)
    diff, group = diff[ok], group[ok]
    ug = np.unique(group)
    per = [diff[group == u] for u in ug]
    rng = np.random.default_rng(seed)
    bs = [np.concatenate([per[j] for j in rng.integers(len(per), size=len(per))]).mean() for _ in range(n)]
    return {"mean": round(float(diff.mean()), 3), "ci": [round(float(np.quantile(bs, 0.025)), 3), round(float(np.quantile(bs, 0.975)), 3)], "rows": int(len(diff)), "groups": int(len(ug))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True, help="name=checkpoint")
    ap.add_argument("--store", required=True)
    ap.add_argument("--bodies", default="1,3,5,7")
    ap.add_argument("--cls", type=int, default=2)
    ap.add_argument("--id", type=int, default=0, help="select one entity id instead of a class")
    ap.add_argument("--every", type=int, default=3)
    ap.add_argument("--cap", type=int, default=1500)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dev", default="cuda:0")
    a = ap.parse_args()
    s = Source(a.store, hold=10 ** 6)
    col, val = (0, a.id) if a.id else (1, a.cls)
    bt = rows(s, [int(x) for x in a.bodies.split(",")], col, val, a.every, a.cap, 0)
    b, t = bt[:, 0], bt[:, 1]
    tg = [s.etarget(int(tt), int(bb)) for bb, tt in zip(b, t)]
    ey, em, ec, ecm = (np.stack([x[j] for x in tg]) for j in range(4))
    x0 = entarr(np.asarray(s.ent[t, b]))
    slot = np.array([int(np.flatnonzero((r[:, col] == val) & (r[:, 10] > 0))[0]) for r in x0])
    ar = np.arange(len(t))
    ey, em, ec, ecm = ey[ar, slot], em[ar, slot], ec[ar, slot], ecm[ar, slot]
    v = x0[ar, slot][:, 6:8]
    kk = np.array(OK, np.float32)
    pred = {"zero": np.zeros((len(t), len(OK), 2), np.float32), "cv": v[:, None] * kk[None, :, None]}
    rng = np.random.default_rng(1)
    perm = rng.permutation(len(t))
    shuf = np.array([(j + len(t) // 2) % len(t) for j in range(len(t))])
    cont = {}
    for spec in a.model:
        name, path = spec.split("=", 1)
        net = CRL.load(path, a.dev)
        for tag, kw in (("", {}), ("|foreign", {"perm": perm}), ("|shuf", {"shuf": shuf})):
            if tag and not net.belief and tag == "|shuf":
                continue
            o, idx, ok = predict(net, s, b, t, a.dev, **kw)
            j = (idx.numpy() == slot[:, None]).argmax(1)
            hit = (idx.numpy() == slot[:, None]).any(1) & ok.numpy()[ar, j]
            oo = o.numpy()[ar, j]
            p = np.where(hit[:, None, None], oo[..., :2] * 50, np.nan)
            if tag != "|foreign":
                pred[name + tag] = p
            cont[name + tag] = np.where(hit[:, None], 1 / (1 + np.exp(-oo[..., 4])), np.nan)
            print(name + tag, "slot found", float(hit.mean()), flush=True)
    err = {k: np.where(em > 0, np.linalg.norm(p - ey[..., :2], axis=-1), np.nan) for k, p in pred.items()}
    mid = [OK.index(k) for k in MID]
    body, block = b, b * 1000 + t // 600
    res = {"models": dict(x.split("=", 1) for x in a.model), "store": a.store, "rows": int(len(t)), "bodies": sorted(set(b.tolist())), "ok": OK, "err_px": {}, "vs": {}, "contact": {}}
    for k, e in err.items():
        res["err_px"][k] = {"1-3s": round(float(np.nanmean(e[:, mid])), 2)} | {f"k{K}": round(float(np.nanmean(e[:, i])), 2) for i, K in enumerate(OK)} | {"n": int(np.isfinite(e[:, mid]).any(1).sum()), "n_k": [int(np.isfinite(e[:, i]).sum()) for i in range(len(OK))]}
    names = [x.split("=", 1)[0] for x in a.model]
    for mn in names:
        for base in [x for x in err if x != mn]:
            dd = np.nanmean(err[base][:, mid] - err[mn][:, mid], 1)
            res["vs"][f"{base}-{mn}"] = {"body": boot(dd, body), "block": boot(dd, block)}
    ev = np.asarray(s.view("ev", np.uint8)[:s.R])
    hit = np.stack([[(ev[tt + 1:tt + K + 1, bb] & 1).any() for K in OK] for bb, tt in zip(b, t)]).astype(np.float32)
    for i, K in enumerate(OK):
        y = hit[:, i]
        res["contact"][f"hit_k{K}"] = {"pos": int(y.sum()), "n": int(len(y))} | {k: round(float(auc(c[:, i][np.isfinite(c[:, i])], y[np.isfinite(c[:, i])])), 3) for k, c in cont.items()}
        m = ecm[:, i] > 0
        res["contact"][f"k{K}"] = {"pos": int(ec[m, i].sum()), "n": int(m.sum())} | {k: round(float(auc(c[m, i][np.isfinite(c[m, i])], ec[m, i][np.isfinite(c[m, i])])), 3) for k, c in cont.items()}
    json.dump(res, open(a.out, "w"), indent=1)
    lines = [f"rows {res['rows']} bodies {res['bodies']}"]
    lines += [f"  err {k:16s} 1-3s {v['1-3s']:7.2f}  " + " ".join(f"k{K} {v[f'k{K}']:6.2f}" for K in OK) + f"  n {v['n']} {v['n_k']}" for k, v in res["err_px"].items()]
    lines += [f"  {k:24s} body {v['body']['mean']:+.2f} {v['body']['ci']}  block {v['block']['ci']} ({v['block']['groups']} blocks)" for k, v in res["vs"].items()]
    lines += [f"  contact {k}: " + json.dumps(v) for k, v in res["contact"].items()]
    print("\n".join(lines))
    Path(a.out).with_suffix(".txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
