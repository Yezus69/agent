import argparse
import inspect
from functools import lru_cache
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from couch.agent.chain import CEIL, FLOOR
from couch.agent.sense import LV, Hits, Hurt
from sense_label import OUT, R, dec, ex, fades, pieces, piece, telem

GATE = {"s3/x3C": range(8), "s3/x3D": range(8), "hands/f5": (10, 11), "vrl/exp/v0": range(12)}
TRAIN = {"hands/f5": range(10), "s3/x3D": range(8, 16), "s3/x3C": range(8, 16)}
BOB, HOUR, TAG = 9, 36000, "hurt7"


@torch.no_grad()
def apply(net, run, b, dev, gap=8, B=256):
    path = OUT + f"apply/{TAG}_{run.replace('/', '_')}_b{b}.npz"
    if os.path.exists(path):
        return dict(np.load(path))
    ts, pr, pp, lum = [], [], [], []
    tail = None
    for f, _ in pieces(run, b):
        tk, jpg, off = piece(f)
        for s in range(0, len(tk), 2048):
            ims = torch.from_numpy(np.stack(list(ex.map(lambda i: dec(jpg, off, i), range(s, min(s + 2048, len(tk))))))).to(dev)
            with torch.autocast("cuda", torch.bfloat16):
                fs = torch.cat([net.feat(ims[k:k + B]) for k in range(0, len(ims), B)]).float()
            full = fs if tail is None else torch.cat([tail, fs])
            k = len(full) - len(fs)
            p = torch.zeros(len(fs), device=dev)
            lo = max(gap - k, 0)
            p[lo:] = net.drop(full[k + lo - gap:len(full) - gap], full[k + lo:])
            z = net.state(fs)
            z = z if z.shape[1] == 8 else torch.cat([torch.full_like(z[:, :1], 9.0), torch.full((len(z), 6), -9.0, device=dev), torch.full_like(z[:, :1], -9.0)], 1)
            pr.append(torch.cat([z[:, :7].softmax(1), torch.sigmoid(z[:, 7:])], 1).cpu().numpy().astype(np.float16))
            pp.append(p.cpu().numpy().astype(np.float16))
            lum.append((ims.float() @ torch.tensor([0.299, 0.587, 0.114], device=dev)).mean((1, 2)).cpu().numpy().astype(np.float16))
            ts.append(tk[s:s + 2048])
            tail = fs[-gap:]
    out = {"tick": np.concatenate(ts), "prob": np.concatenate(pr), "pair": np.concatenate(pp), "lum": np.concatenate(lum)}
    os.makedirs(OUT + "apply", exist_ok=True)
    np.savez(path, **out)
    return out


def rule(a, wetok, back=30):
    T = len(a["tick"])
    pr, p, lum = a["prob"].astype(np.float32), a["pair"].astype(np.float32), a["lum"].astype(np.float32)
    dark = (lum < FLOOR) | (lum > CEIL)
    wet = (pr[:, 7] >= 0.5) if wetok else (pr[:, :7].argmax(1) == 1)
    lowp = ~dark & (pr[:, 4:7].sum(1) >= 0.5)
    hits, onsets, low = [], [], []
    calm, wrun, wett, lowt = 99, 0, -10 ** 9, -10 ** 9
    for t in range(T):
        if dark[t] and (t == 0 or not dark[t - 1]):
            onsets.append(t)
            low.append(t - lowt <= back)
        wrun = wrun + 1 if wet[t] and not dark[t] else 0
        if wrun >= 3:
            wett = t
        if lowp[t]:
            lowt = t
        h = p[t] >= 0.5 and calm >= 15 and t - wett > 30 and not dark[t]
        calm = 0 if h else calm + 1
        if h:
            hits.append(t)
    return np.array(hits, int), np.array(onsets, int), np.array(low, bool), (pr[:, :7].argmax(1)), dark


def match(det, truth, lo, hi):
    used, tp = set(), 0
    for d in det:
        c = [i for i, t in enumerate(truth) if lo <= d - t <= hi and i not in used]
        if c:
            used.add(c[0])
            tp += 1
    return tp, len(used)


def pr(tp, nd, found, ne):
    return {"precision": round(tp / max(nd, 1), 3), "recall": round(found / max(ne, 1), 3), "detections": int(nd), "events": int(ne)}


def signals(a, wetok):
    pr, lum = a["prob"].astype(np.float32), a["lum"].astype(np.float32)
    return pr[:, :7].argmax(1), (pr[:, 7] >= 0.5) if wetok else (pr[:, :7].argmax(1) == 1), a["pair"].astype(np.float32), (lum < FLOOR) | (lum > CEIL)


def decode(arrs, wetok, kw):
    n, T = len(arrs), max(len(x["tick"]) for x in arrs)
    S = [np.zeros((T, n), int), np.zeros((T, n), bool), np.zeros((T, n), np.float32), np.ones((T, n), bool)]
    for i, x in enumerate(arrs):
        for s, v in zip(S, signals(x, wetok)):
            s[:len(v), i] = v
    d, hit, lvl = Hits(n, **kw), np.zeros((T, n), bool), np.zeros((T, n), int)
    for t in range(T):
        hit[t] = d.step(S[0][t], S[1][t], S[2][t], S[3][t])
        lvl[t] = LV[d.s]
    return [(np.flatnonzero(hit[:len(x["tick"]), i]), lvl[:len(x["tick"]), i]) for i, x in enumerate(arrs)]


@lru_cache(None)
def body(net, run, b, dev):
    tl = telem(run)
    hp, lv, act = tl["health"].astype(np.int64) >> 8, tl["level"], tl["action"].astype(np.int64)
    a = apply(net, run, b, dev)
    ok = a["tick"].astype(int) < len(hp)
    a = {k: v[ok] for k, v in a.items()}
    tick = a["tick"].astype(int)
    T = len(tick)
    h, l, ac = hp[tick, b], lv[tick, b], act[tick, b]
    swim = np.convolve(((ac & 0x1C0) == 0xC0).astype(float), np.ones(31), "full")[:T] > 0
    lvch = np.convolve(np.r_[False, l[1:] != l[:-1]].astype(float), np.ones(41), "same") > 0
    same = np.r_[False, l[1:] == l[:-1]]
    drop = np.flatnonzero(same & np.r_[False, h[1:] < h[:-1]])
    mask = swim | lvch
    th = drop[~mask[drop]]
    tr = {"tick": tick, "h": h, "mask": mask, "drop": drop, "th": th, "ev": th[np.r_[True, np.diff(th) > 10]] if len(th) else th,
          "death": np.flatnonzero(same & (l == BOB) & np.r_[False, (h[1:] < 1) & (h[:-1] >= 1)]),
          "d_all": np.flatnonzero(same & np.r_[False, (h[1:] < 1) & (h[:-1] >= 1)])}
    return a, tr, rule(a, net.wetok > 0)


def hitcount(hits, tr):
    dh = hits[~tr["mask"][hits]] if len(hits) else hits
    out = {}
    for k, det, tru in (("hit", dh, tr["th"]), ("hit_event", dh, tr["ev"]), ("hit_raw", hits, tr["drop"])):
        tp, found = match(det, tru, -10, 10)
        out[k] = (tp, len(det), found, len(tru))
    return out


def add(acc, k, v):
    acc[k] = [x + y for x, y in zip(acc.get(k, [0, 0, 0, 0]), v)]


def score(net, dev, wetok, shift=False, dec=None, sets=GATE, quiet=False):
    res = {}
    for run, bodies in sets.items():
        lf = {}
        for e, t in fades(run):
            lf.setdefault(e, []).append(t)
        acc, bh, sym = {}, 0.0, [0, 0, 0, 0]
        data = [body(net, run, b, dev) for b in bodies]
        decs = decode([a for a, _, _ in data], wetok, dec) if dec is not None else None
        for i, (b, (a, tr, (hits, onsets, low, band, dark))) in enumerate(zip(bodies, data)):
            tick, T = tr["tick"], len(tr["tick"])
            bh += T / HOUR
            lvl = np.array([8, 8, 7, 5, 3, 1, 0])[band]
            if decs is not None:
                hits, lvl = decs[i]
            sh = (lambda x: np.sort((np.asarray(x, int) + T // 2) % T)) if shift else (lambda x: np.asarray(x, int))
            for k, v in hitcount(sh(hits), tr).items():
                add(acc, k, v)
            bl = lvl[~dark]
            hh = np.minimum(tr["h"], 8)
            sym = [x + y for x, y in zip(sym, (int((np.diff(bl) < 0).sum()), int((np.diff(bl) > 0).sum()), int((np.diff(hh) < 0).sum()), int((np.diff(hh) > 0).sum())))]
            if run in ("s3/x3C", "s3/x3D"):
                ti = {int(t): j for j, t in enumerate(tick)}
                v0, v1 = [], []
                for t in [ti[t] for t in lf.get(b, []) if t in ti]:
                    on = onsets[onsets <= t]
                    if len(on) and t - on[-1] <= 80:
                        v0.append(int(on[-1]))
                        if low[len(on) - 1]:
                            v1.append(int(on[-1]))
                for k, det in (("death_v1", sh(v1)), ("death_v0", sh(v0))):
                    tp, found = match(det, tr["death"], 0, 100)
                    add(acc, k, (tp, len(det), found, len(tr["death"])))
            else:
                det = sh([int(o) for o, w in zip(onsets, low) if w])
                tp, found = match(det, tr["d_all"], 0, 100)
                add(acc, "death_any_fade", (tp, len(det), found, len(tr["d_all"])))
        res[run] = {k: pr(*v) for k, v in acc.items() if v[1] or v[3]} | {"body_h": round(bh, 2), "bodies": list(bodies), "band_down_up_sensed_vs_true": sym}
        if not quiet:
            print(run, json.dumps(res[run]), flush=True)
    return res


def pooled(res, keys=("hit", "hit_event", "death_v1", "death_v0")):
    tot = {}
    for k in keys:
        v = np.zeros(4)
        for run, r in res.items():
            r = r.get(k)
            if r and (k.startswith("hit") or run in ("s3/x3C", "s3/x3D")):
                v += [r["precision"] * r["detections"], r["detections"], r["recall"] * r["events"], r["events"]]
        tot[k] = pr(*np.round(v).astype(int))
    return tot


def merit(tot, k="hit_event"):
    return min(tot[k]["precision"] / 0.8, tot[k]["recall"] / 0.7)


GRID = {"k": (2, 3, 4, 5, 6, 8), "m": (0, 5, 10, 20), "j": (1, 3, 5), "th": (0.5, 0.8), "refr": (5, 15, 30), "w": (0, 10), "alone": (False, True), "wetback": (10, 30, 60), "back": (0, 50, 100, 300, 1000)}


def tune(net, dev, wetok, passes=2):
    kw, log = dict(k=5, m=10, j=3, th=0.5, refr=15, w=0, alone=False, wetback=30, back=100), []
    best = merit(pooled(score(net, dev, wetok, dec=kw, sets=TRAIN, quiet=True)))
    for _ in range(passes):
        for key, vals in GRID.items():
            for v in vals:
                c = kw | {key: v}
                tot = pooled(score(net, dev, wetok, dec=c, sets=TRAIN, quiet=True), ("hit", "hit_event"))
                log.append([c, tot["hit_event"], tot["hit"]])
                if merit(tot) > best:
                    best, kw = merit(tot), c
            print(key, kw, round(best, 3), flush=True)
    return kw, best, log


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", default=OUT + "hurt7.pt")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--decode", default="", help="'' = the old per-tick rule; 'live' = sense.Hits defaults; 'tune' = coordinate search on TRAIN, then the held-out sets")
    a = ap.parse_args()
    sd = torch.load(a.head, map_location=a.device)
    sd.setdefault("wetok", torch.zeros(()))
    net = Hurt(classes=sd["state.3.weight"].shape[0]).to(a.device).eval()
    net.load_state_dict(sd)
    TAG = os.path.basename(a.head)[:-3]
    wetok = bool(net.wetok > 0)
    out = {"head": a.head, "wet_logit": wetok}
    dec = None
    if a.decode == "tune":
        dec, best, log = tune(net, a.device, wetok)
        json.dump({"split": {k: list(v) for k, v in TRAIN.items()}, "objective": "min(P/0.8, R/0.7) of hit_event pooled over TRAIN", "best": best, "decoder": dec, "log": log}, open(OUT + ("decoder_tune.json" if TAG == "hurt7" else f"decoder_tune_{TAG}.json"), "w"), indent=1)
    elif a.decode == "live":
        dec = {}
    if dec is not None:
        out["decoder"] = {k: v.default for k, v in inspect.signature(Hits).parameters.items() if k != "n"} | dec
        out["train"] = score(net, a.device, wetok, dec=dec, sets=TRAIN)
        out["train_pooled"] = pooled(out["train"], ("hit", "hit_event"))
    out["real"], out["shifted"] = score(net, a.device, wetok, dec=dec), score(net, a.device, wetok, shift=True, dec=dec)
    tot = out["pooled"] = pooled(out["real"])
    out["shifted_pooled"] = pooled(out["shifted"], ("hit", "hit_event"))
    out["first_drop_share"] = round(tot["hit_event"]["events"] / max(tot["hit"]["events"], 1), 3)
    out["pass"] = {"death": bool(tot["death_v1"]["precision"] >= 0.9 and tot["death_v1"]["recall"] >= 0.8)} | {k: bool(tot[k]["precision"] >= 0.8 and tot[k]["recall"] >= 0.7) for k in ("hit", "hit_event")}
    name = ("gate" if TAG == "hurt7" else f"gate_{TAG}") + ("_decoded" if dec is not None and TAG == "hurt7" else "" if dec is not None or TAG == "hurt7" else "_rule")
    json.dump(out, open(OUT + name + ".json", "w"), indent=1)
    print(json.dumps({"pooled": tot, "pass": out["pass"], "decoder": dec}), flush=True)
