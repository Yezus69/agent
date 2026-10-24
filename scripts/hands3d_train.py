import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from couch.agent.hands3d import ENTITY, HZ, Data, Disk, Goal3, bound, evaluate, fit_step, inputs, label, precommitted, reached, scales


def strata(rec, scale):
    q = np.round(np.nan_to_num(rec["goal"]) / scale).astype(np.int64)
    key = np.stack([rec["gkind"].astype(np.int64), np.where(rec["gkind"] == ENTITY, rec["geid"], 0), q[:, 0], q[:, 1], q[:, 2]], 1)
    return np.unique(key, axis=0, return_inverse=True)[1].reshape(-1)


def save(obj, path):
    torch.save(obj, Path(path).with_suffix(".tmp"))
    os.replace(Path(path).with_suffix(".tmp"), path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True, help="an own-experience Store directory with its win.bin window-state columns")
    ap.add_argument("--out", required=True, help="weights of the real arm; the action-shuffled twin goes to <out>.twin.pt, the evaluation to <out>.eval.json")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--minutes", type=float, default=60, help="wall cap for both arms together")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--hold", type=int, default=6, help="bodies with body %% hold == hold - 1 are held out for the evaluation")
    ap.add_argument("--stride", type=int, default=5, help="one chunk record every stride rows (a record is 2.7 KB)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    d, dev, out = Disk(a.store), torch.device(a.device), Path(a.out)
    w, foot, ev, flag, pad, tok = d.win(latest=True), d.view("foot"), d.view("ev"), d.view("flag"), d.view("pad"), d.view("tok")
    R = min(len(w), len(foot), len(ev), len(flag), len(pad), len(tok))
    if R <= HZ[-1] + 3:
        raise SystemExit(f"{a.store}: {R} rows with window state, too short")
    lim, nl = bound(w[:R])
    rec = label(w[:R], foot, ev, flag, pad, 2, R - HZ[-1], a.stride, lim)
    held = rec["body"] % a.hold == a.hold - 1
    scale, r, nv = scales(rec[~held])
    src = Data(rec[~held], tok, foot, pad)
    prov = {"store": str(Path(a.store).resolve()), "rows": int(R), "records": int(len(rec)), "train_records": int(len(src.ok)), "held_bodies": sorted(int(b) for b in np.unique(rec["body"][held])),
            "link_bound_p95": lim, "links": nl, "scale_median_disp20": scale, "r_median_disp5": r, "label_count": nv, "args": vars(a)}
    print(json.dumps(prov), flush=True)
    nets, t0 = {}, time.time()
    for name, shuffle in (("real", False), ("twin", True)):
        torch.manual_seed(a.seed)
        m = Goal3(d.factors, scale=scale, r=r).to(dev).train()
        opt, rng, loss, t1 = torch.optim.AdamW(m.parameters(), a.lr, weight_decay=0.05), np.random.default_rng(a.seed), 0.0, time.time()
        while int(m.steps) < a.steps and time.time() - t1 < a.minutes * 30:
            loss = 0.99 * loss + 0.01 * fit_step(m, opt, src, rng, a.batch, shuffle)
            if int(m.steps) % 1000 == 0:
                print(json.dumps({"arm": name, "steps": int(m.steps), "loss": round(loss, 4), "minutes": round((time.time() - t0) / 60, 1)}), flush=True)
        save({"model": m.state_dict(), "factors": d.factors, "scale": scale, "r": r, "shuffled_actions": shuffle, "steps": int(m.steps), "loss": loss, "provenance": prov}, out if name == "real" else out.with_suffix(".twin.pt"))
        nets[name] = m.eval()
    sel = precommitted(rec[held])
    ok, known = reached(w[:R], flag, ev, sel, r, lim=lim) if len(sel) else (np.zeros(0, bool), np.zeros(0, bool))
    sel, ok = sel[known], ok[known]
    report = {"provenance": prov, "precommitted": int(len(known)), "known": int(known.sum())}
    if len(sel) and ok.any() and not ok.all():
        tk, prev, f3, fut = inputs(src, sel, dev)
        x = (tk, prev, f3, torch.as_tensor(np.nan_to_num(sel["goal"]), device=dev), torch.as_tensor(np.nan_to_num(sel["gunc"], posinf=1e6), device=dev), fut)
        report |= evaluate(nets["real"], x, sel["body"], strata(sel, scale), ok, seed=a.seed, twin=nets["twin"])
    else:
        report["verdict"] = "inconclusive: no held-out precommitted goal chunks with both outcomes"
    json.dump(report, open(out.with_suffix(".eval.json"), "w"), indent=1)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
