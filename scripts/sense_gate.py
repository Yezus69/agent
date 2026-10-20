import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from couch.agent.chain import CEIL, FLOOR
from couch.agent.sense import Hurt
from sense_label import OUT, R, dec, ex, fades, pieces, piece, telem

GATE = {"s3/x3C": range(8), "s3/x3D": range(8), "hands/f5": (10, 11), "vrl/exp/v0": range(12)}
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


def score(net, dev, wetok, shift=False):
    res = {}
    for run, bodies in GATE.items():
        tl = telem(run)
        hp, lv, act = tl["health"].astype(np.int64) >> 8, tl["level"], tl["action"].astype(np.int64)
        lf = {}
        for e, t in fades(run):
            lf.setdefault(e, []).append(t)
        acc = {k: [0, 0, 0, 0] for k in ("hit", "hit_raw", "death_v1", "death_v0", "death_any_fade")}
        bh, sym = 0.0, [0, 0, 0, 0]
        for b in bodies:
            a = apply(net, run, b, dev)
            tick = a["tick"].astype(int)
            ok = tick < len(hp)
            a = {k: v[ok] for k, v in a.items()}
            tick = tick[ok]
            T = len(tick)
            bh += T / HOUR
            hits, onsets, low, band, dark = rule(a, wetok)
            sh = (lambda x: np.sort((np.asarray(x, int) + T // 2) % T)) if shift else (lambda x: np.asarray(x, int))
            hits = sh(hits)
            h, l, ac = hp[tick, b], lv[tick, b], act[tick, b]
            swim = np.convolve(((ac & 0x1C0) == 0xC0).astype(float), np.ones(31), "full")[:T] > 0
            lvch = np.convolve(np.r_[False, l[1:] != l[:-1]].astype(float), np.ones(41), "same") > 0
            same = np.r_[False, l[1:] == l[:-1]]
            drop = np.flatnonzero(same & np.r_[False, h[1:] < h[:-1]])
            mask = swim | lvch
            th = drop[~mask[drop]]
            dh = hits[~mask[hits]] if len(hits) else hits
            tp, found = match(dh, th, -10, 10)
            acc["hit"] = [x + y for x, y in zip(acc["hit"], (tp, len(dh), found, len(th)))]
            tp, found = match(hits, drop, -10, 10)
            acc["hit_raw"] = [x + y for x, y in zip(acc["hit_raw"], (tp, len(hits), found, len(drop)))]
            death = np.flatnonzero(same & (l == BOB) & np.r_[False, (h[1:] < 1) & (h[:-1] >= 1)])
            band_lvl = np.array([8, 8, 7, 5, 3, 1, 0])[band]
            ok2 = ~dark
            bl = band_lvl[ok2]
            sym[0] += int((np.diff(bl) < 0).sum())
            sym[1] += int((np.diff(bl) > 0).sum())
            hh = np.minimum(h, 8)
            sym[2] += int((np.diff(hh) < 0).sum())
            sym[3] += int((np.diff(hh) > 0).sum())
            if run in ("s3/x3C", "s3/x3D"):
                ti = {int(t): i for i, t in enumerate(tick)}
                lv_ticks = [ti[t] for t in lf.get(b, []) if t in ti]
                v0, v1 = [], []
                for t in lv_ticks:
                    on = onsets[onsets <= t]
                    if len(on) and t - on[-1] <= 80:
                        v0.append(int(on[-1]))
                        if low[len(on) - 1]:
                            v1.append(int(on[-1]))
                for k, det in (("death_v1", sh(v1)), ("death_v0", sh(v0))):
                    tp, found = match(det, death, 0, 100)
                    acc[k] = [x + y for x, y in zip(acc[k], (tp, len(det), found, len(death)))]
            else:
                det = sh([int(o) for o, w in zip(onsets, low) if w])
                d_all = np.flatnonzero(same & np.r_[False, (h[1:] < 1) & (h[:-1] >= 1)])
                tp, found = match(det, d_all, 0, 100)
                acc["death_any_fade"] = [x + y for x, y in zip(acc["death_any_fade"], (tp, len(det), found, len(d_all)))]
        res[run] = {k: pr(*v) for k, v in acc.items() if v[1] or v[3]} | {"body_h": round(bh, 2), "bodies": list(bodies),
                                                                          "band_down_up_sensed_vs_true": sym}
        print(run, json.dumps(res[run]), flush=True)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", default=OUT + "hurt7.pt")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    sd = torch.load(a.head, map_location=a.device)
    sd.setdefault("wetok", torch.zeros(()))
    net = Hurt(classes=sd["state.3.weight"].shape[0]).to(a.device).eval()
    net.load_state_dict(sd)
    TAG = os.path.basename(a.head)[:-3]
    wetok = bool(net.wetok > 0)
    out = {"head": a.head, "wet_logit": wetok, "real": score(net, a.device, wetok), "shifted": score(net, a.device, wetok, shift=True)}
    tot = {}
    for k in ("hit", "death_v1", "death_v0"):
        v = np.zeros(4)
        for run in ("s3/x3C", "s3/x3D") + (("hands/f5", "vrl/exp/v0") if k == "hit" else ()):
            r = out["real"][run].get(k)
            if r:
                v += [r["precision"] * r["detections"], r["detections"], r["recall"] * r["events"], r["events"]]
        tot[k] = pr(*np.round(v).astype(int))
    out["pooled"] = tot
    out["pass"] = {"death": bool(tot["death_v1"]["precision"] >= 0.9 and tot["death_v1"]["recall"] >= 0.8), "hit": bool(tot["hit"]["precision"] >= 0.8 and tot["hit"]["recall"] >= 0.7)}
    json.dump(out, open(OUT + ("gate.json" if TAG == "hurt7" else f"gate_{TAG}.json"), "w"), indent=1)
    print(json.dumps({"pooled": tot, "pass": out["pass"]}), flush=True)
