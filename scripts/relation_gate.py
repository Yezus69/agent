import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, "/home/yezus/agent/runs/rl/build")

import numpy as np

from couch.agent.crl import Source, entarr
from couch.agent.motor import H
from couch.agent.relation import HOLD, relation
from couch.agent.wm import CTX, FUT, L
from couch.agent.wmp import W50

STAKE, TOPY, TOPD = (260.0, 1920.0), 900.0, 150.0


def telem_top(run, R, n):
    from eval_score import stages
    t = stages.telem(str(Path(run) / "telem"))
    lv, pos = t["level"][:R], t["pos"][:R]
    top = (lv == 9) & (np.hypot(pos[..., 0] - STAKE[0], pos[..., 2] - STAKE[1]) < TOPD) & (pos[..., 1] > TOPY)
    out = np.zeros((R, n), bool)
    out[:len(top)] = top
    return out


def sense(s, target_id, rel, conf=0.3):
    R = min(s.R, len(s.ent))
    keys = ("verified", "on", "held", "event", "prog", "near", "touching", "on_top")
    out = {k: np.zeros((R, s.n), np.float32 if k == "prog" else bool) for k in keys}
    for b in range(s.n):
        r = relation(entarr(np.asarray(s.ent[:R, b])), target_id, rel, seg=s.seg[:R, b], conf=conf)
        for k in keys:
            out[k][:, b] = r[k]
    return out


def near_any(x, lo, hi):
    c = np.r_[np.zeros((1,) + x.shape[1:], np.int64), np.cumsum(x, 0)]
    i = np.arange(len(x))
    return (c[np.clip(i + hi + 1, 0, len(x))] - c[np.clip(i + lo, 0, len(x))]) > 0


def agree(on, ev, top):
    tw = near_any(top, -HOLD, 5)
    starts = top & ~np.r_[np.zeros((1, top.shape[1]), bool), top[:-1]]
    sw = near_any(on, -5, 30)
    return {"tick_precision": float(top[on].mean()) if on.any() else None, "tick_recall": float(on[top].mean()) if top.any() else None,
            "event_precision": float(tw[ev].mean()) if ev.any() else None, "event_recall": float(sw[starts].mean()) if starts.any() else None}


def labels(a):
    res = {}
    for run in a.runs.split(","):
        s = Source(Path(run) / "store")
        R = min(s.R, len(s.ent))
        f = sense(s, a.target, a.relation, a.rel_conf)
        top = telem_top(run, R, s.n)
        bh = R * s.n / 36000
        rng = np.random.default_rng(0)
        sh = []
        for _ in range(20):
            k = rng.integers(R // 4, 3 * R // 4, s.n)
            idx = (np.arange(R)[:, None] + k[None]) % R
            on, ev = np.take_along_axis(f["on_top"], idx, 0), np.take_along_axis(f["event"], idx, 0)
            sh.append(agree(on, ev, top))
        shm = {k: float(np.mean([x[k] for x in sh if x[k] is not None])) if any(x[k] is not None for x in sh) else None for k in sh[0]}
        res[run] = {"rows": R, "bodies": s.n, "body_hours": round(bh, 2), "verified_share": float(f["verified"].mean()), "on_top_ticks_per_bh": float(f["on_top"].sum() / bh), "held_events_per_bh": float(f["event"].sum() / bh),
                    "near_share": float(f["near"].mean()), "touching_share": float(f["touching"].mean()), "telem_top_ticks": int(top.sum()), "telem_top_runs": int((top & ~np.r_[np.zeros((1, s.n), bool), top[:-1]]).sum()),
                    "held_events": int(f["event"].sum()), "on_top_ticks": int(f["on_top"].sum()), "agree": agree(f["on_top"], f["event"], top), "shuffled": shm,
                    "prog_pos_median": float(np.median(f["prog"][f["prog"] > 0])) if (f["prog"] > 0).any() else None, "per_body_events": f["event"].sum(0).tolist()}
        print(json.dumps({run: res[run]}, indent=1), flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


def rows_for(s, R, mode, stride, seed):
    if mode == "forced":
        fr, fb, _ = s.forced
        x = [(int(b), int(t)) for t, b in zip(fr, fb)]
    else:
        x = [(b, t) for b in range(s.n) for t in range(CTX, R - FUT, stride)]
    out = []
    for b, t in sorted(set(x)):
        w0 = t - CTX + 1
        if b % 6 == 5 and w0 >= 1 and w0 + L <= R and s.cont[w0 - 1, b] == s.cont[w0 + L - 1, b] and (s.bad is None or not s.bad[w0 - 1:w0 + L, b].any()):
            out.append((b, t))
    return out


def within(s, on, b, t, w=W50):
    st = s.ustop[t + 1:t + w + 1, b] | (s.seg[t + 1:t + w + 1, b] != s.seg[t, b])
    s0 = int(np.argmax(st)) + 1 if st.any() else w
    return bool((on[t + 1:t + w + 1, b] & (np.arange(1, w + 1) <= s0)).any())


def gate(a):
    import torch
    from couch.agent.scorer import PX, price
    from couch.agent.wm import WM, device, fetch, prep, stack
    from couch.agent.wmp import RSC, Policy, attach, cost, gfeat, roll, summary
    dev = torch.device(a.dev)
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
    wm = WM.load(a.wm, dev)
    spec = [(n, p.split("@")[0], float(p.split("@")[1])) for n, p in (x.split("=") for x in a.pols.split(","))]
    pols = {n: Policy.load(p, dev) for n, p, _ in spec}
    conf = {n: c for n, _, c in spec}
    gen = torch.Generator(dev).manual_seed(a.seed)
    rec = []
    for run in a.runs.split(","):
        s = prep(Source(Path(run) / "store"))
        R = min(s.R, len(s.ent))
        top = telem_top(run, R, s.n)
        on = {}
        for c in sorted(set(conf.values())):
            attach([s], a.target, a.relation, conf=c)
            on[c] = s.ron.copy()
        x = rows_for(s, R, a.mode, a.stride, a.seed)
        if len({b for b, _ in x}) < 2:
            continue
        other = []
        for i in range(len(x)):
            j = (i + len(x) // 2) % len(x)
            while x[j][0] == x[i][0]:
                j = (j + 1) % len(x)
            other.append(x[j])
        for i in range(0, len(x), a.batch):
            part, op = x[i:i + a.batch], other[i:i + a.batch]
            bt = device(stack([fetch(s, b, t - CTX + 1, np.array([CTX - 1])) for b, t in part]), dev)
            B = len(part)
            ex = bt["pad"][:, CTX:CTX + H]
            fo = torch.from_numpy(np.stack([s.pad[t:t + H, b].astype(np.int64) for b, t in op])).to(dev)
            f0 = torch.nan_to_num(bt["foot"][:, CTX - 1])
            prev = bt["pad"][:, CTX - 1]
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=dev.type == "cuda"):
                mem = wm.state(bt)[0][:, 0]
                row = [{"run": run, "b": b, "t": t, "ys": {c: within(s, on[c], b, t) for c in on}, "yt": within(s, top, b, t)} for b, t in part]
                for n, pol in pols.items():
                    smp = pol.actor.sample(summary(mem), gfeat(f0, f0[:, :2], torch.zeros(B, device=dev)), prev, a.samples, gen=gen)
                    cand = torch.cat([ex[:, None], fo[:, None], smp], 1)
                    P = torch.as_tensor(price(pol, np.full(B, PX * 60.0, np.float32)) * np.array([1, 1, 1, 0], np.float32), device=dev)
                    c, _ = cost(wm, pol, mem, cand, f0[:, :2], f0[:, :2], torch.zeros(B, device=dev), P, H, 3.0, 1.0)
                    qa = pol.critic(roll(wm, mem, cand, [H])[0][:, :, 0].float()).float()
                    held, prog, p50 = torch.sigmoid(qa[..., 4]), qa[..., 5] / RSC, torch.sigmoid(qa[..., 6])
                    top_i = 2 + c[:, 2:].float().argmin(1)
                    ar = torch.arange(B, device=dev)
                    for j in range(B):
                        row[j][n] = {"c": [float(c[j, 0]), float(c[j, 1]), float(c[j, top_i[j]])], "held": [float(held[j, 0]), float(held[j, 1]), float(held[j, top_i[j]])],
                                     "prog": [float(prog[j, 0]), float(prog[j, 1]), float(prog[j, top_i[j]])], "p50": [float(p50[j, 0]), float(p50[j, 1]), float(p50[ar[j], top_i[j]])]}
            rec += row
        print("gate", run, a.mode, len(x), flush=True)
    return rec, conf


def auc(p, y):
    p, y = np.asarray(p, np.float64), np.asarray(y, bool)
    P, N = y.sum(), (~y).sum()
    if not P or not N:
        return float("nan")
    u, inv, cnt = np.unique(p, return_inverse=True, return_counts=True)
    rk = (np.cumsum(cnt) - (cnt - 1) / 2)[inv]
    return float((rk[y].sum() - P * (P + 1) / 2) / (P * N))


def boot(units, f, B=1000, seed=0):
    rng, us = np.random.default_rng(seed), sorted(set(units))
    arr = np.array([us.index(u) for u in units])
    groups = [np.flatnonzero(arr == i) for i in range(len(us))]
    v = [x for x in (f(np.concatenate([groups[i] for i in rng.integers(0, len(us), len(us))])) for _ in range(B)) if np.isfinite(x)]
    return [round(float(q), 4) for q in np.percentile(v, [5, 95])] if v else None


def greport(rec, conf, seed):
    out, units, al = {}, [(r["run"], r["b"]) for r in rec], np.arange(len(rec))
    V = {n: {k: np.array([r[n][k] for r in rec]) for k in ("c", "held", "prog", "p50")} for n in conf}
    pref = {n: {"value": v["c"][:, 1] - v["c"][:, 0], "held": v["held"][:, 0] - v["held"][:, 1], "prog": v["prog"][:, 0] - v["prog"][:, 1], "p50": v["p50"][:, 0] - v["p50"][:, 1]} for n, v in V.items()}
    for lab in ("telem", "sensed"):
        Y = {n: np.array([r["yt"] if lab == "telem" else r["ys"][c] for r in rec], bool) for n, c in conf.items()}
        res = {}
        for n in conf:
            y, v = Y[n], V[n]
            res[n] = {"n": len(rec), "pos": int(y.sum()), "pos_bodies": len({u for u, yy in zip(units, y) if yy}), "bodies": len(set(units))}
            for k, x in pref[n].items():
                f = lambda sel, x=x, y=y: auc(x[sel], y[sel])
                res[n][k] = [round(f(al), 4), boot(units, f, seed=seed)]
            res[n]["exec_value"] = round(auc(-v["c"][:, 0], y), 4)
            res[n]["p50_top"], res[n]["p50_logged"], res[n]["p50_foreign"], res[n]["realised_logged"] = (round(float(x), 4) for x in (v["p50"][:, 2].mean(), v["p50"][:, 0].mean(), v["p50"][:, 1].mean(), y.mean()))
            res[n]["p50_top_minus_logged"] = [round(float((v["p50"][:, 2] - v["p50"][:, 0]).mean()), 4), boot(units, lambda sel, v=v: float((v["p50"][sel, 2] - v["p50"][sel, 0]).mean()), seed=seed)]
            res[n]["p50_top_pos"], res[n]["p50_logged_pos"] = (round(float(x[y].mean()), 4) if y.any() else None for x in (v["p50"][:, 2], v["p50"][:, 0]))
            res[n]["value_top_minus_logged"] = round(float((v["c"][:, 0] - v["c"][:, 2]).mean()), 2)
        for n in conf:
            t = n + "_shuf"
            if t in conf:
                for k in ("value", "held", "p50"):
                    d = lambda sel, n=n, t=t, k=k: auc(pref[n][k][sel], Y[n][sel]) - auc(pref[t][k][sel], Y[t][sel])
                    res[f"{n}_minus_twin_{k}"] = [round(d(al), 4), boot(units, d, seed=seed)]
        out[lab] = res
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["labels", "gate"])
    ap.add_argument("--runs", default="/home/yezus/agent/runs/s4/lantern2/probe,/home/yezus/agent/runs/s4/wmfleet3/run")
    ap.add_argument("--target", type=int, default=3)
    ap.add_argument("--relation", default="on_top")
    ap.add_argument("--rel-conf", type=float, default=0.3)
    ap.add_argument("--out", default="/home/yezus/agent/runs/s5/labels.json")
    ap.add_argument("--wm", default="/home/yezus/agent/runs/s5/wm.pt")
    ap.add_argument("--pols", default="", help="name=path@conf,... (a shuffled twin is named name_shuf)")
    ap.add_argument("--rows", default="forced", help="forced or all (held-out rows every --stride ticks)")
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--dev", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.mode == "labels":
        return labels(a)
    a.mode = a.rows
    rec, conf = gate(a)
    res = {"pols": a.pols, "rows": a.rows, "runs": a.runs, "report": greport(rec, conf, a.seed)}
    json.dump(res, open(a.out, "w"), indent=1)
    json.dump(rec, open(a.out.replace(".json", "_rows.json"), "w"))
    print(json.dumps(res["report"], indent=1), flush=True)


if __name__ == "__main__":
    main()
