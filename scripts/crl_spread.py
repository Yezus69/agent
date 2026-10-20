import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from crl_gate import CRLM, LAND, OUT, RUNS, Run, chunks, fetch, held, landings
from couch.agent.crl import EK, spread
from couch.agent.motor import Store, onehot
from couch.agent.trigger import auc


@torch.no_grad()
def rows_spread(m, run, rows, B=16):
    sp, err = [], []
    for i in range(0, len(rows), B):
        r = rows[i:i + B]
        b, t = [x["b"] for x in r], [x["t"] for x in r]
        tok, foot, pad, flag = (x.to(m.dev) for x in fetch(run, b, t, m.C))
        s0, bel = m.state(tok, foot, pad, flag)
        fut = chunks(run, b, t).to(m.dev)
        h = m.net.roll(s0, fut)
        sp.append(spread({"ens": m.net.ens(s0, onehot(fut, m.net.factors), EK).permute(1, 0, 2, 3)[:, None]})[:, 0].cpu())
        o = m.net.dyn.out(h)[..., :2]
        k = torch.tensor([Store.SLOTS[x["sl"]] for x in r], device=m.dev)
        y = torch.from_numpy(np.stack([x["y"] for x in r])).to(m.dev)
        err.append((o[torch.arange(len(r)), k] - y).norm(dim=-1).cpu())
    return torch.cat(sp).numpy(), torch.cat(err).numpy()


def ratio(a, b, n=1000, seed=0):
    g = np.random.default_rng(seed)
    bs = [np.median(a[g.integers(0, len(a), len(a))]) / np.median(b[g.integers(0, len(b), len(b))]) for _ in range(n)]
    return {"ratio": round(float(np.median(a) / np.median(b)), 3), "ci90": [round(float(v), 3) for v in np.percentile(bs, [5, 95])]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    torch.set_num_threads(16)
    dev = torch.device(a.device)
    m = CRLM(a.ckpt, dev)
    if m.net.ens is None:
        raise KeyError(f"{a.ckpt} has no ensemble heads")
    S, E, Y = [], [], []
    for nm in LAND:
        if not (RUNS / nm / "store/meta.json").exists():
            continue
        run = Run(nm)
        rows = landings(run, [b for b in range(run.n) if held(b)], ratio=4)
        if rows:
            s, e = rows_spread(m, run, rows)
            S.append(s)
            E.append(e)
            Y.append(np.array([x["cls"] for x in rows], bool))
            print(nm, "raised", int(Y[-1].sum()), "flat", int((~Y[-1]).sum()), flush=True)
    s, e, y = np.concatenate(S), np.concatenate(E), np.concatenate(Y)
    sp = lambda u, v: float(np.corrcoef(np.argsort(np.argsort(u)), np.argsort(np.argsort(v)))[0, 1])
    rep = {"ckpt": a.ckpt, "n_raised": int(y.sum()), "n_flat": int((~y).sum()),
           "spread_px": {"raised_med": round(float(np.median(s[y])), 2), "flat_med": round(float(np.median(s[~y])), 2)}, "spread_raised_over_flat": ratio(s[y], s[~y]),
           "spread_auc_raised_vs_flat": round(auc(s, y), 3), "err_px": {"raised_med": round(float(np.median(e[y])), 2), "flat_med": round(float(np.median(e[~y])), 2)},
           "err_raised_over_flat": ratio(e[y], e[~y]), "spearman_spread_err": {"all": round(sp(s, e), 3), "raised": round(sp(s[y], e[y]), 3), "flat": round(sp(s[~y], e[~y]), 3)}}
    rep["pass"] = bool(rep["spread_raised_over_flat"]["ratio"] > 1.3 and rep["spread_raised_over_flat"]["ci90"][0] > 1 and rep["spearman_spread_err"]["all"] > 0.2)
    print(json.dumps(rep), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(rep, open(OUT / f"spread_{Path(a.ckpt).stem}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
