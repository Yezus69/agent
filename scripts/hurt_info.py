import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from credit_offline import telem_chunks
from hurt import WIN, Run

from couch.agent.land import auc

from couch.agent.squirrel import load, onehot

TRAIN, HELD = tuple(range(20)), tuple(range(24, 32))


def truth(run, tel, rows, b):
    k0, lv, _, hp, act = tel
    k = rows - run.off - 1 - k0
    ok = (k >= 0) & (k < len(hp))
    k = np.clip(k, 0, len(hp) - 1)
    h, L, A = np.where(ok, hp[k, b], 0), np.where(ok, lv[k, b], -1), np.where(ok, act[k, b], 0)
    alive = ok & (A != 0) & (h >= 0x100)
    return np.minimum(h >> 8, 8), alive, L, (A & 0x1C0) == 0xC0


@torch.no_grad()
def walk(agent, run, bodies, keep, chunk=512):
    b = np.asarray(bodies)
    h = torch.zeros(len(b), agent.rssm.deter, device=agent.dev)
    z = torch.zeros(len(b), 32 * 32, device=agent.dev)
    rows = np.arange(run.t - run.c, run.t)
    S, E = [], []
    for s in range(0, len(rows), chunk):
        ks = rows[s:s + chunk] % run.c
        x = torch.as_tensor(np.asarray(run.x[ks[:, None], b[None]]), device=agent.dev)
        act = onehot(torch.as_tensor(np.asarray(run.a[ks[:, None], b[None]]), device=agent.dev))
        f = torch.as_tensor(np.asarray(run.f[ks[:, None], b[None]]), device=agent.dev)
        cs, ce = [], []
        with agent.amp():
            e = agent.enc(x)
            for j in range(len(ks)):
                m = (~f[j]).float()[:, None]
                h = agent.rssm.step(h * m, z * m, act[j] * m)
                z = agent.rssm.sample(agent.rssm.post(h, e[j]))
                if keep[s + j]:
                    cs.append(torch.cat([h, z], -1).half())
                    ce.append(e[j].half())
        if cs:
            S.append(torch.stack(cs).cpu())
            E.append(torch.stack(ce).cpu())
    S, E = torch.cat(S).numpy(), torch.cat(E).numpy()
    return S.transpose(1, 0, 2).reshape(-1, S.shape[-1]), E.transpose(1, 0, 2).reshape(-1, E.shape[-1])


class TokProbe(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(64, 32, 1), nn.SiLU(), nn.Conv2d(32, 32, 3, 1, 1), nn.SiLU(), nn.Flatten(), nn.Linear(15 * 20 * 32, 256), nn.SiLU(), nn.Linear(256, 9))

    def forward(self, x):
        return self.net(x.float().div(127).permute(0, 3, 1, 2))


def vec_probe(d):
    return nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 256), nn.SiLU(), nn.Linear(256, 9))


def train_probe(net, X, y, dev, steps=4000, B=512, seed=0):
    g = torch.Generator().manual_seed(seed)
    net = net.to(dev)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=0.01)
    cnt = np.bincount(y, minlength=9).astype(float)
    w = torch.as_tensor(np.where(cnt[y] > 0, 1.0 / np.maximum(cnt[y], 1), 0.0))
    for _ in range(steps):
        i = torch.multinomial(w, B, replacement=True, generator=g).numpy()
        loss = F.cross_entropy(net(torch.as_tensor(X[i], device=dev)), torch.as_tensor(y[i], device=dev).long())
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def predict(net, X, dev, B=4096):
    out = []
    for s in range(0, len(X), B):
        p = net(torch.as_tensor(X[s:s + B], device=dev)).float().softmax(-1)
        out.append((p * torch.arange(9, device=dev)).sum(-1).cpu().numpy())
    return np.concatenate(out)


def score(lev, w, alive, L, water, rowsets):
    out = {"acc": [], "within1": []}
    drops = []
    for s, e in rowsets:
        a, ww, ll, wa, pl = alive[s:e], w[s:e], L[s:e], water[s:e], lev[s:e]
        out["acc"].append(np.round(pl[a]) == ww[a])
        out["within1"].append(np.abs(pl[a] - ww[a]) <= 1.0)
        pair = a[10:] & a[:-10] & (ll[10:] == ll[:-10])
        y = (ww[:-10] > ww[10:])[pair]
        d = (pl[:-10] - pl[10:])[pair]
        drops.append((y, d, wa[10:][pair], (ww[:-10] == 8)[pair]))
    y, d, wa, full = (np.concatenate([x[j] for x in drops]) for j in range(4))
    res = {"level_acc": round(float(np.concatenate(out["acc"]).mean()), 4), "level_within1": round(float(np.concatenate(out["within1"]).mean()), 4),
           "drop_pairs": int(len(y)), "drops": int(y.sum()), "drop_auc": auc(d, y), "drop_auc_land": auc(d[~wa], y[~wa]), "drop_auc_water": auc(d[wa], y[wa]),
           "drop_auc_from_full": auc(d[full], y[full])}
    for name, m in (("all", np.ones(len(y), bool)), ("land", ~wa), ("water", wa)):
        yy, dd = y[m], d[m]
        if yy.sum() < 5:
            continue
        for th in (0.5, 0.75):
            s = dd >= th
            res[f"{name}_th{th}_recall"] = round(float((s & yy).sum() / yy.sum()), 4)
            res[f"{name}_th{th}_precision"] = round(float((s & yy).sum() / max(s.sum(), 1)), 4)
            res[f"{name}_th{th}_false_per_10k"] = round(float((s & ~yy).sum() / max((~yy).sum(), 1) * 1e4), 2)
    return res


def main():
    ap = argparse.ArgumentParser(description="diagnostic only (H1 oracle, quarantined): can a probe read the health display from the tokens, the world model's encoder, or its state")
    ap.add_argument("--run", default="Q4-pay/20261031-035531/learn")
    ap.add_argument("--ckpts", required=True, help="name=path,... world models whose encoder and state are probed")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = torch.device(a.device)
    torch.cuda.set_device(dev)
    run = Run(a.run)
    tel = telem_chunks(run.dir)
    rows = np.arange(run.t - run.c, run.t)
    keep_tr = (np.arange(len(rows)) % a.stride == 0) & (np.arange(len(rows)) >= WIN)
    keep_ho = np.arange(len(rows)) >= WIN
    lab = {}
    for name, bodies, keep in (("train", TRAIN, keep_tr), ("held", HELD, keep_ho)):
        r = rows[keep]
        cols = [truth(run, tel, r, b) for b in bodies]
        lab[name] = (r, [np.concatenate([c[j] for c in cols]) for j in range(4)], [(i * len(r), (i + 1) * len(r)) for i in range(len(bodies))])
    res = {"run": a.run, "train_bodies": TRAIN, "held_bodies": HELD}
    tok = {}
    for name, bodies in (("train", TRAIN), ("held", HELD)):
        r = lab[name][0] % run.c
        tok[name] = np.concatenate([np.asarray(run.x[r, b]) for b in bodies])
    w_tr, al_tr = lab["train"][1][0], lab["train"][1][1]
    w_ho, al_ho, L_ho, wa_ho = lab["held"][1]
    net = train_probe(TokProbe(), tok["train"][al_tr], w_tr[al_tr], dev)
    res["tokens"] = score(predict(net, tok["held"], dev), w_ho, al_ho, L_ho, wa_ho, lab["held"][2])
    print(json.dumps({"tokens": res["tokens"]}), flush=True)
    del tok
    for spec in a.ckpts.split(","):
        name, path = spec.split("=")
        agent = load(path, 32, dev, learn=False)
        torch.manual_seed(0)
        feats = {part: walk(agent, run, bodies, keep) for part, bodies, keep in (("train", TRAIN, keep_tr), ("held", HELD, keep_ho))}
        for k, j in (("state", 0), ("encoder", 1)):
            Xtr, Xho = feats["train"][j].astype(np.float32), feats["held"][j].astype(np.float32)
            net = train_probe(vec_probe(Xtr.shape[1]), Xtr[al_tr], w_tr[al_tr], dev)
            res[f"{name}_{k}"] = score(predict(net, Xho, dev), w_ho, al_ho, L_ho, wa_ho, lab["held"][2])
            print(json.dumps({f"{name}_{k}": res[f"{name}_{k}"]}), flush=True)
        del agent, feats
        torch.cuda.empty_cache()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
