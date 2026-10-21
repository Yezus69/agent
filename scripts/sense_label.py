import argparse
import collections
import glob
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from couch.agent.sense import Hurt

R = "/home/yezus/agent/runs/"
OUT = R + "s4/sense/"
SRC = {"s3/x1K": range(8), "s3/x3C": range(8, 16), "hands/m6": range(12), "hands/m7": range(12), "motor/worth/couch16": range(8), "motor/worth/couch17": range(8)}
OLD = {0: 0, 5: 1, 1: 2, 2: 3, 3: 4, 4: 5}
COL = {"blue": 2, "green": 3, "yellow": 4, "red": 5, "empty": 6}
SCH = {"type": "object", "properties": {"meter_visible": {"type": "boolean"}, "colour": {"type": "string", "enum": ["none", "blue", "green", "yellow", "red", "empty"]},
                                         "all_8_filled": {"type": "boolean"}, "mario_in_water": {"type": "boolean"}},
       "required": ["meter_visible", "colour", "all_8_filled", "mario_in_water"], "additionalProperties": False}
SRC8 = {"s3/x3C": range(8, 16), "hands/f5": range(10), "s4/gbN": range(20), "s4/gbR": range(20)}
ASK8 = ("This is one frame of Super Mario 64, upscaled 3x. Is the POWER meter (the round pie with the rainbow word POWER, Mario's health gauge of 8 wedges in a gold rim) "
        "visible anywhere in this frame? If yes, what colour are its filled wedges (blue, green, yellow, red; \"empty\" for an all-dark pie), and are all 8 wedges filled "
        "with no dark wedge? If it is not visible, answer colour \"none\". Separately: is Mario in water right now (swimming, wading, splashing into it, or under water)? Answer as JSON.")
PAIR8 = ("These are two frames of Super Mario 64, upscaled 3x, the second 0.8 seconds after the first. The POWER meter is Mario's health gauge: a round pie of 8 wedges in a gold rim "
         "with the rainbow word POWER; it is hidden at full health. Is the meter visible in the first frame, in the second frame? Between the first and the second frame, did the "
         "meter lose a wedge (fewer filled wedges in the second)? Answer as JSON.")
PSCH8 = {"type": "object", "properties": {"meter_in_first": {"type": "boolean"}, "meter_in_second": {"type": "boolean"}, "lost_wedge": {"type": "boolean"}},
         "required": ["meter_in_first", "meter_in_second", "lost_wedge"], "additionalProperties": False}
ex = ThreadPoolExecutor(32)


@lru_cache(None)
def pieces(run, b):
    out = []
    for f in sorted(glob.glob(R + f"{run}/episodes/e{b:02d}_*.npz")):
        t = np.load(f)["film_tick"]
        if len(t):
            out.append((f, t))
    return out


@lru_cache(4)
def piece(f):
    z = np.load(f)
    return z["film_tick"], z["film_jpg"], z["film_off"]


def dec(jpg, off, i):
    return cv2.imdecode(np.asarray(jpg[off[i]:off[i + 1]]), cv2.IMREAD_COLOR)[..., ::-1]


def frame(run, b, t):
    for f, ticks in pieces(run, b):
        if ticks[0] <= t <= ticks[-1]:
            tk, jpg, off = piece(f)
            i = int(np.searchsorted(tk, t))
            if tk[i] == t:
                return dec(jpg, off, i)
    return None


def band(a):
    if not isinstance(a, dict):
        return -1
    if not a["meter_visible"] or a["colour"] == "none":
        return 0
    c = COL.get(a["colour"], -1)
    return 1 if c == 2 and a["all_8_filled"] else c


def fades(run):
    p = R + run + "/chain.jsonl"
    out = []
    if os.path.exists(p):
        for line in open(p):
            d = json.loads(line)
            if d.get("kind") == "leave" and d.get("why") == "fade":
                out.append((d["env"], d["tick"]))
    return out


@torch.no_grad()
def pick(dev, per=30, n_shown=2000, n_full=1100, n_rand=1700, n_fade=1200, seed=0):
    rng = np.random.default_rng(seed)
    net = Hurt(classes=6).to(dev).eval()
    net.load_state_dict(torch.load(R + "hands/harm_map/student.pt", map_location=dev))
    cand = []
    for run, bodies in SRC.items():
        ps = [(b, f, t) for b in bodies for f, t in pieces(run, b)]
        for k in rng.permutation(len(ps))[:per]:
            b, f, _ = ps[k]
            tk, jpg, off = piece(f)
            idx = np.sort(rng.choice(len(tk), min(len(tk), 400), replace=False))
            ims = np.stack(list(ex.map(lambda i: dec(jpg, off, i), idx)))
            st = torch.cat([net.state(net.feat(torch.from_numpy(ims[s:s + 200]).to(dev))) for s in range(0, len(ims), 200)]).argmax(1).cpu().numpy()
            cand += [(run, int(b), int(tk[i]), int(c)) for i, c in zip(idx, st)]
        print(run, len(cand), flush=True)
    cand = np.array(cand, dtype=object)
    c = cand[:, 3].astype(int)
    items = []
    for m, n, src in ((np.isin(c, (1, 2, 3, 4)), n_shown, "shown"), (c == 5, n_full, "full"), (np.ones(len(c), bool), n_rand, "rand")):
        ix = np.flatnonzero(m)
        items += [(*cand[i, :3], src) for i in rng.permutation(ix)[:n]]
    fe = [(run, e, t) for run in ("s3/x1K", "s3/x3C") for e, t in fades(run) if e in SRC[run]]
    for k in rng.permutation(len(fe))[:n_fade // 4]:
        run, e, t = fe[k]
        items += [(run, int(e), int(t - d), "fade") for d in rng.choice(np.arange(10, 90), 4, replace=False)]
    seen, out = set(), []
    for x in items:
        k = (x[0], int(x[1]), int(x[2]))
        if k not in seen:
            seen.add(k)
            out.append([x[0], int(x[1]), int(x[2]), x[3]])
    json.dump(out, open(OUT + "items.json", "w"))
    import collections
    print(len(out), collections.Counter(x[3] for x in out), flush=True)


def done(path):
    out = {}
    if os.path.exists(path):
        for line in open(path):
            d = json.loads(line)
            if isinstance(d.get("answer"), dict) and d.get("key"):
                out[d["key"]] = d["answer"]
    return out


def ask(log=OUT + "labels.jsonl", workers=16, part=0, parts=1):
    from couch.agent.s2 import Local
    prompt = yaml.safe_load(open(os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/couch/configs/sm64.yaml"))["band_prompt"]
    items = sorted(json.load(open(OUT + "items.json")), key=lambda x: (x[0], x[1], x[2]))
    items = items[part * len(items) // parts:(part + 1) * len(items) // parts]
    have = done(log)
    q = Local(temperature=0.0, workers=workers, timeout=120.0, max_tokens=200, log=log, instructions="Answer only with the requested JSON.")
    t0, futs = time.time(), []
    try:
        for run, b, t, src in items:
            k = f"{run}:{b}:{t}"
            if k in have:
                continue
            fr = frame(run, b, t)
            if fr is None:
                continue
            futs.append(q.ask(prompt, [fr], schema=SCH, scale=3, key=k))
            while sum(not f.done() for f in futs[-128:]) > 2 * workers:
                time.sleep(0.01)
            if len(futs) % 500 == 0:
                print(len(futs), round(time.time() - t0), q.stats(), flush=True)
        for f in futs:
            f.result()
    finally:
        q.close()
    print("done", len(futs), round(time.time() - t0), q.stats(), flush=True)


@lru_cache(None)
def telem(run):
    fs = sorted(glob.glob(R + run + "/telem/t*.npz"))
    zs = [np.load(f) for f in fs]
    return {k: np.concatenate([z[k] for z in zs]) for k in ("health", "action", "level")}


def wet_truth(run, b, t, back=0):
    tl = telem(run)
    a = tl["action"][max(t - back, 0):t + 1, b].astype(np.int64)
    return bool(((a & 0x1C0) == 0xC0).any())


def quality(n=300, seed=0):
    lab = done(OUT + "labels.jsonl")
    keys = [k for k in lab if os.path.isdir(R + k.split(":")[0] + "/telem")]
    rng = np.random.default_rng(seed)
    keys = [keys[i] for i in rng.permutation(len(keys))[:n]]
    tp = fp = fn = 0
    conf = np.zeros((7, 9), int)
    for k in keys:
        run, b, t = k.split(":")[0], int(k.split(":")[1]), int(k.split(":")[2])
        tl = telem(run)
        if t >= len(tl["health"]):
            continue
        w, y = wet_truth(run, b, t), bool(lab[k]["mario_in_water"])
        tp, fp, fn = tp + (w and y), fp + (y and not w), fn + (w and not y)
        c = band(lab[k])
        if c >= 0:
            conf[c, min(int(tl["health"][t, b]) >> 8, 8)] += 1
    r = {"n": len(keys), "wet_tp": tp, "wet_fp": fp, "wet_fn": fn, "wet_precision": round(tp / max(tp + fp, 1), 3), "wet_recall": round(tp / max(tp + fn, 1), 3),
         "band_rows": ["hidden", "full", "high", "mid", "low", "critical", "empty"], "hp_cols": list(range(9)), "band_vs_hp": conf.tolist()}
    r["wet_pass"] = r["wet_precision"] >= 0.9 and r["wet_recall"] >= 0.8
    json.dump(r, open(OUT + "quality.json", "w"), indent=1)
    print(json.dumps(r), flush=True)
    return r


def pick8(dev, n_shown=2400, n_pair=1600, n_dry=1600, gap=8, seed=1):
    import sense_gate as G
    G.TAG = "hurt7"
    rng = np.random.default_rng(seed)
    sd = torch.load(OUT + "hurt7.pt", map_location=dev)
    net = Hurt(classes=8).to(dev).eval()
    net.load_state_dict(sd)
    shown, unsure = [], []
    for run, bodies in SRC8.items():
        for b in bodies:
            a = G.apply(net, run, b, dev)
            pr, tk, p = a["prob"].astype(np.float32), a["tick"].astype(int), a["pair"].astype(np.float32)
            lum = a["lum"].astype(np.float32)
            ok = (lum > 30) & (lum < 225)
            bd = pr[:, :7].argmax(1)
            for i in np.flatnonzero(ok & (bd >= 1) & (bd <= 6)):
                shown.append((run, b, int(tk[i]), int(bd[i]), float(pr[i, :7].max()), float(pr[i, 7])))
            ok8 = ok & np.r_[np.zeros(gap, bool), ok[:-gap]] & np.r_[np.zeros(gap, bool), tk[gap:] - tk[:-gap] == gap]
            for i in np.flatnonzero(ok8 & (p >= 0.05) & (p <= 0.95)):
                unsure.append((run, b, int(tk[i - gap]), int(tk[i]), float(p[i])))
    items, pairs = [], []
    per = n_shown // len(SRC8)
    for run in SRC8:
        ix = [i for i, x in enumerate(shown) if x[0] == run]
        w = np.array([1.0 + 2.0 * (shown[i][4] < 0.7) + 1.0 * (shown[i][3] in (1, 2)) for i in ix])
        for i in rng.choice(ix, min(per, len(ix)), replace=False, p=w / w.sum()):
            items.append(list(shown[i][:3]) + ["shown8"])
        jx = [i for i, x in enumerate(unsure) if x[0] == run]
        w = np.array([2.0 if 0.2 <= unsure[i][4] <= 0.8 else 1.0 for i in jx])
        for i in rng.choice(jx, min(n_pair // len(SRC8), len(jx)), replace=False, p=w / w.sum()):
            pairs.append(list(unsure[i][:4]))
    dry = [i for i, x in enumerate(shown) if x[5] < 0.5]
    rd = np.random.default_rng(seed + 1)
    for run in SRC8:
        ix = [i for i in dry if shown[i][0] == run]
        w = np.array([1.0 + 2.0 * (shown[i][3] in (1, 2)) for i in ix])
        for i in rd.choice(ix, min(n_dry // len(SRC8), len(ix)), replace=False, p=w / w.sum()):
            items.append(list(shown[i][:3]) + ["dry8"])
    json.dump({"items": items, "pairs": pairs}, open(OUT + "items8.json", "w"))
    import collections
    print(len(shown), len(dry), len(unsure), len(items), len(pairs), collections.Counter(x[0] for x in items), collections.Counter(x[0] for x in pairs), flush=True)


def ask8(log=OUT + "labels8.jsonl", workers=8):
    from couch.agent.s2 import Local
    it = json.load(open(OUT + "items8.json"))
    have = done(log)
    q = Local(temperature=0.0, workers=workers, timeout=120.0, max_tokens=200, log=log, instructions="Answer only with the requested JSON.")
    jobs = [(f"{r}:{b}:{t}", (lambda r=r, b=b, t=t: [frame(r, b, t)]), ASK8, SCH) for r, b, t, _ in it["items"]]
    jobs += [(f"p:{r}:{b}:{ta}:{tb}", (lambda r=r, b=b, ta=ta, tb=tb: [frame(r, b, ta), frame(r, b, tb)]), PAIR8, PSCH8) for r, b, ta, tb in it["pairs"]]
    order = np.random.default_rng(0).permutation(len(jobs))
    t0, futs = time.time(), []
    try:
        for j in order:
            k, fr, pr, sch = jobs[j]
            if k in have:
                continue
            fs = fr()
            if any(x is None for x in fs):
                continue
            futs.append(q.ask(pr, fs, schema=sch, scale=3, key=k))
            while sum(not f.done() for f in futs[-64:]) > workers:
                time.sleep(0.01)
            if len(futs) % 500 == 0:
                print(len(futs), round(time.time() - t0), q.stats(), flush=True)
        for f in futs:
            f.result()
    finally:
        q.close()
    print("done", len(futs), round(time.time() - t0), q.stats(), flush=True)


def pair8(a):
    if not a["meter_in_second"]:
        return (0, 0) if not a["meter_in_first"] else (-1, -1)
    return (1, 1) if a["lost_wedge"] else (0, -1)


def quality8(n=300, seed=0):
    lab = done(OUT + "labels8.jsonl")
    rng = np.random.default_rng(seed)
    sk = [k for k in lab if not k.startswith("p:")]
    pk = [k for k in lab if k.startswith("p:")]
    sk, pk = [sk[i] for i in rng.permutation(len(sk))[:n]], [pk[i] for i in rng.permutation(len(pk))[:n]]
    conf, wd, vis = np.zeros((7, 9), int), [], np.zeros((2, 2), int)
    for k in sk:
        run, b, t = k.rsplit(":", 2)[0], int(k.rsplit(":", 2)[1]), int(k.rsplit(":", 2)[2])
        hp = min(int(telem(run)["health"][t, b]) >> 8, 8)
        w = wet_truth(run, b, t, 30)
        a, c = lab[k], band(lab[k])
        if c >= 0:
            conf[c, hp] += 1
        if not w:
            vis[int(a["meter_visible"]), int(hp < 8)] += 1
        if a["meter_visible"] and a["colour"] == "blue":
            wd.append(int(a["all_8_filled"]) - int(hp == 8))
    wd = np.array(wd)
    lv = np.array([8, 8, 7, 5, 3, 1, 0])
    ok = sum(conf[c, h] for c in range(7) for h in range(9) if (c == 0 and h == 8) or (c == 1 and h == 8) or (c == 2 and h == 7) or (c == 3 and h in (5, 6)) or (c == 4 and h in (3, 4)) or (c == 5 and h in (1, 2)) or (c == 6 and h == 0))
    pt = np.zeros((3, 2), int)
    for k in pk:
        _, rest = k.split(":", 1)
        run, b, ta, tb = rest.rsplit(":", 3)[0], *map(int, rest.rsplit(":", 3)[1:])
        tl = telem(run)
        if tl["level"][ta, b] != tl["level"][tb, b]:
            continue
        hd = tl["health"][ta:tb + 1, b].astype(np.int64) >> 8
        dropped = bool((np.diff(hd) < 0).any())
        y = pair8(lab[k])[0]
        pt[y + 1, int(dropped)] += 1
    r = {"single_n": len(sk), "band_vs_hp": conf.tolist(), "band_rows": ["hidden", "full", "high", "mid", "low", "critical", "empty"], "band_exact": round(ok / max(conf.sum(), 1), 3),
         "dry_visible_vs_hurt": vis.tolist(), "shown_precision_dry": round(vis[1, 1] / max(vis[1].sum(), 1), 3), "hidden_precision_dry": round(vis[0, 0] / max(vis[0].sum(), 1), 3),
         "shown_recall_dry": round(vis[1, 1] / max(vis[:, 1].sum(), 1), 3),
         "blue_all8_agree": round(float((wd == 0).mean()), 3) if len(wd) else None, "blue_n": len(wd),
         "pair_n": int(pt.sum()), "pair_rows_label": ["unknown", "no_loss", "lost"], "pair_cols_telem": ["no_drop", "drop"], "pair_table": pt.tolist(),
         "pair_lost_precision": round(pt[2, 1] / max(pt[2].sum(), 1), 3), "pair_lost_recall": round(pt[2, 1] / max(pt[1:, 1].sum(), 1), 3), "pair_noloss_precision": round(pt[1, 0] / max(pt[1].sum(), 1), 3)}
    json.dump(r, open(OUT + "quality8.json", "w"), indent=1)
    print(json.dumps(r), flush=True)
    return r


def old_frame(run, e, t):
    return frame("motor/worth/" + run, e, t)


def data(wet_ok):
    sys.path.insert(0, R + "hands/harm_map")
    from train_student import parse
    single, pairs = parse([R + "hands/harm_map/labels_q1.jsonl", R + "hands/harm_map/labels_full.jsonl", R + "hands/harm_map/labels_q2.jsonl"], ("couch16", "couch17"))
    st = {("motor/worth/" + k[0], k[1], k[2]): (OLD[c], -1) for k, c in single.items() if c >= 0}
    for k, a in done(OUT + "labels.jsonl").items():
        run, b, t = k.split(":")[0], int(k.split(":")[1]), int(k.split(":")[2])
        st[(run, b, t)] = (band(a), int(a["mario_in_water"]) if wet_ok else -1)
    pr = [("motor/worth/" + p[0], p[1], p[2], p[3], p[4], p[5], p[6]) for p in pairs]
    for k, a in done(OUT + "labels8.jsonl").items():
        if k.startswith("p:"):
            run, b, ta, tb = k[2:].rsplit(":", 3)[0], *map(int, k[2:].rsplit(":", 3)[1:])
            h, c = pair8(a)
            pr.append((run, b, ta, tb, h, 0 if h == 1 or (h == 0 and c == 0) else -1, c))
        else:
            run, b, t = k.rsplit(":", 2)[0], int(k.rsplit(":", 2)[1]), int(k.rsplit(":", 2)[2])
            st[(run, b, t)] = (band(a), int(a["mario_in_water"]) if wet_ok else -1)
    return st, pr


def train(dev, steps=5000, seed=0, shuffle=False, wet_ok=True, out=OUT + "hurt7.pt", init="", batch=64):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    st, pr = data(wet_ok)
    keys = sorted(set(st) | {(p[0], p[1], p[2]) for p in pr} | {(p[0], p[1], p[3]) for p in pr})
    ims = list(ex.map(lambda k: frame(*k), keys))
    ok = [i for i, x in enumerate(ims) if x is not None]
    keys, X = [keys[i] for i in ok], torch.from_numpy(np.stack([ims[i] for i in ok]))
    idx = {k: i for i, k in enumerate(keys)}
    sk = [k for k in st if k in idx and st[k][0] >= 0]
    sy = np.array([st[k] for k in sk])
    P = np.array([(idx[(p[0], p[1], p[2])], idx[(p[0], p[1], p[3])], p[4], p[5], p[6]) for p in pr if (p[0], p[1], p[2]) in idx and (p[0], p[1], p[3]) in idx])
    if shuffle:
        sy = sy[rng.permutation(len(sy))]
        P[:, 2:] = P[rng.permutation(len(P)), 2:]
    print("frames", len(X), "states", len(sk), np.bincount(sy[:, 0], minlength=7).tolist(), "wet", int((sy[:, 1] == 1).sum()), "/", int((sy[:, 1] >= 0).sum()), "pairs", len(P), flush=True)
    si, sy, P = torch.as_tensor([idx[k] for k in sk], device=dev), torch.as_tensor(sy, device=dev), torch.as_tensor(P, device=dev)
    net = Hurt().to(dev)
    old = torch.load(init or R + "hands/harm_map/student.pt", map_location=dev)
    net.load_state_dict({k: v for k, v in old.items() if init or not k.startswith("state.3")}, strict=False)
    net.wetok.fill_(float(wet_ok))
    wcls = (1.0 / torch.bincount(sy[:, 0], minlength=7).float().clamp_min(20)) ** 0.5
    wcls = wcls / wcls.mean()
    chg = torch.nonzero(P[:, 4] == 1)[:, 0]
    opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 6e-4, total_steps=steps, pct_start=0.1)

    def aug(x):
        x = x.float()
        x = x * (0.8 + 0.4 * torch.rand(len(x), 1, 1, 1, device=dev)) + 24 * (torch.rand(len(x), 1, 1, 3, device=dev) - 0.5)
        return torch.roll(x, (int(rng.integers(-6, 7)), int(rng.integers(-8, 9))), (1, 2)).clamp(0, 255)

    for s in range(steps):
        b = torch.cat([torch.randint(0, len(P), (batch * 5 // 8,), device=dev), chg[torch.randint(0, len(chg), (batch * 3 // 8,), device=dev)]])
        pp = P[b]
        flip = torch.rand(len(pp), device=dev) < 0.5
        ia, ib = torch.where(flip, pp[:, 1], pp[:, 0]), torch.where(flip, pp[:, 0], pp[:, 1])
        hurt = torch.where(flip, pp[:, 3], pp[:, 2]).float()
        j = torch.randint(0, len(si), (batch * 3 // 2,), device=dev)
        o = net.pairlogit(net.feat(aug(X[ia.cpu()].to(dev))), net.feat(aug(X[ib.cpu()].to(dev))))
        m, mc = hurt >= 0, pp[:, 4] >= 0
        loss = F.binary_cross_entropy_with_logits(o[m, 0], hurt[m]) + F.binary_cross_entropy_with_logits(o[mc, 1], pp[mc, 4].float())
        z = net.state(net.feat(aug(X[si[j].cpu()].to(dev))))
        y = sy[j]
        loss = loss + F.cross_entropy(z[:, :7], y[:, 0], weight=wcls)
        mw = y[:, 1] >= 0
        if mw.any():
            loss = loss + F.binary_cross_entropy_with_logits(z[mw, 7], y[mw, 1].float())
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if s % 500 == 0:
            print(s, round(float(loss), 4), flush=True)
    torch.save(net.state_dict(), out)
    return net.eval()


W1 = R + "s4/full/W1/"
SRCD = {"s4/n1": 16, "s4/gbN": 20, "s4/gbR": 20, "s3/x3C": 16, "s3/x3D": 16, "s3/x1K": 8}
GAP = 10
ASKD = ("These are two frames of Super Mario 64, upscaled 3x, the second 1 second after the first. Between the first and the second frame, did Mario, by his own action "
        "(a punch, a kick, a jump or stomp onto it, a ground pound, a throw, a dive), do something to another thing in the world: defeat, flatten, knock back, knock over or "
        "make explode an enemy or creature, or break, open, press, push or change an object (a box, a post, a switch, a block)? Mario only touching a coin or star, walking, "
        "jumping in the air, or getting hurt himself does not count. Answer as JSON: dealt is true only if such an effect of Mario's action is visible in these frames.")
SCHD = {"type": "object", "properties": {"mario_visible": {"type": "boolean"}, "kind": {"type": "string", "enum": ["none", "enemy_defeated", "enemy_knocked", "object_changed", "item_collected", "mario_hurt"]},
                                         "what": {"type": "string", "maxLength": 80}, "dealt": {"type": "boolean"}},
        "required": ["mario_visible", "kind", "what", "dealt"], "additionalProperties": False}


def held(b):
    return b % 6 == 5


def dpick(n_act=1800, n_rand=900, seed=0, out=W1 + "items.npz", runs=None):
    rng = np.random.default_rng(seed)
    keys, jpgs = [], []
    old = {k.rsplit(":", 1)[0] for k in ditems()[0]} if os.path.exists(W1 + "items.npz") else set()
    src = {r: SRCD.get(r, 40) for r in runs} if runs else SRCD
    for run, nb in src.items():
        ps = [(b, f) for b in range(nb) for f, _ in pieces(run, b)]
        quota = {"act": n_act * nb // sum(src.values()), "rand": n_rand * nb // sum(src.values())}
        act, rnd = [], []
        for k in rng.permutation(len(ps))[:max(8, len(ps) // 3)]:
            b, f = ps[k]
            tk, pad = np.load(f)["film_tick"], np.load(f)["film_pad"]
            for i in range(0, len(tk) - GAP, 5):
                if tk[i + GAP] != tk[i] + GAP:
                    continue
                w = pad[max(i - 5, 0):i + GAP]
                (act if (w[:, 2] > 0).any() or (w[:, 3] > 0).any() else rnd).append((b, f, i))
        for src, pool in (("act", act), ("rand", rnd + act)):
            for j in rng.permutation(len(pool))[:quota[src]]:
                b, f, i = pool[j]
                tk, jpg, off = piece(f)
                if f"{run}:{b}:{int(tk[i])}" in old:
                    continue
                a, c = bytes(jpg[off[i]:off[i + 1]]), bytes(jpg[off[i + GAP]:off[i + GAP + 1]])
                if cv2.imdecode(np.frombuffer(a, np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_4).mean() < 30:
                    continue
                keys.append(f"{run}:{b}:{int(tk[i])}:{src}")
                jpgs += [a, c]
        print(run, len(act), len(rnd), len(keys), flush=True)
    order = np.argsort(keys)
    keys, jpgs = [keys[i] for i in order], [x for i in order for x in jpgs[2 * i:2 * i + 2]]
    _, u = np.unique([k.rsplit(":", 1)[0] for k in keys], return_index=True)
    keys, jpgs = [keys[i] for i in u], [x for i in u for x in jpgs[2 * i:2 * i + 2]]
    off = np.r_[0, np.cumsum([len(x) for x in jpgs])]
    np.savez(out, keys=np.array(keys), jpg=np.frombuffer(b"".join(jpgs), np.uint8), off=off)
    print("items", len(keys), flush=True)


def ditems(paths=None):
    zs = [np.load(p) for p in paths or sorted(glob.glob(W1 + "items*.npz"))]
    keys, src = [], []
    for j, z in enumerate(zs):
        keys += list(z["keys"])
        src += [(j, k) for k in range(len(z["keys"]))]
    data = [(z["jpg"], z["off"]) for z in zs]
    return keys, lambda k: (dec(*data[src[k][0]], 2 * src[k][1]), dec(*data[src[k][0]], 2 * src[k][1] + 1))


def dask(log=W1 + "qwen.jsonl", workers=8):
    from couch.agent.s2 import Local
    keys, get = ditems()
    have = done(log)
    q = Local(temperature=0.0, workers=workers, timeout=120.0, max_tokens=200, log=log, instructions="Answer only with the requested JSON.")
    t0, futs = time.time(), []
    try:
        for k in np.random.default_rng(0).permutation(len(keys)):
            if keys[k] in have:
                continue
            futs.append(q.ask(ASKD, list(get(k)), schema=SCHD, scale=3, key=keys[k]))
            while sum(not f.done() for f in futs[-64:]) > workers:
                time.sleep(0.01)
            if len(futs) % 250 == 0:
                print(len(futs), round(time.time() - t0), q.stats(), flush=True)
        for f in futs:
            f.result()
    finally:
        q.close()
    print("done", len(futs), round(time.time() - t0), q.stats(), flush=True)


ASKD2 = ("These are two frames of Super Mario 64, upscaled 3x, the second 1 second after the first. Look carefully at every enemy, creature and object near Mario in both frames. "
         "Name the one thing Mario acted on (or \"none\"), describe its state in the first frame and in the second frame, and say whether Mario's own action (a punch, kick, stomp, "
         "ground pound, throw or dive) caused a visible change to it: defeated, flattened, knocked back or over, exploded, broken, opened, pressed or pushed. The camera moving, Mario "
         "moving, Mario collecting a coin, or Mario getting hurt is not such a change. dealt is true only if you can point to that change in these two frames.")
SCHD2 = {"type": "object", "properties": {"thing": {"type": "string", "maxLength": 60}, "first": {"type": "string", "maxLength": 100}, "second": {"type": "string", "maxLength": 100},
                                          "caused_by_mario": {"type": "boolean"}, "dealt": {"type": "boolean"}},
         "required": ["thing", "first", "second", "caused_by_mario", "dealt"], "additionalProperties": False}
LUNAD = ("You audit pairs of frames from a video game (Super Mario 64). Each pair is two consecutive images: the first and then the same view 1 second later. For every pair, in order, "
         "decide whether between its two frames the player character, by his own action (a punch, kick, stomp or jump onto it, ground pound, throw or dive), visibly did something to "
         "another thing in the world: defeated, flattened, knocked back or over, or exploded an enemy or creature, or broke, opened, pressed or pushed an object. The camera or the "
         "character moving, collecting a coin or star, or the character getting hurt himself does not count. dealt is yes only if the change is visible in the pair, no if it is not, "
         "unclear if the frames are too dark or occluded to tell.")


def lunad_schema(k):
    row = {"type": "object", "properties": {"pair": {"type": "integer"}, "thing": {"type": "string"}, "change": {"type": "string"}, "dealt": {"type": "string", "enum": ["yes", "no", "unclear"]}},
           "required": ["pair", "thing", "change", "dealt"], "additionalProperties": False}
    return {"type": "object", "properties": {"pairs": {"type": "array", "items": row, "minItems": k, "maxItems": k}}, "required": ["pairs"], "additionalProperties": False}


def dlook2(log=W1 + "qwen2.jsonl", workers=8):
    from couch.agent.s2 import Local
    keys, get = ditems()
    first, have = done(W1 + "qwen.jsonl"), done(log)
    q = Local(temperature=0.0, workers=workers, timeout=120.0, max_tokens=300, log=log, instructions="Answer only with the requested JSON.")
    futs = [q.ask(ASKD2, list(get(k)), schema=SCHD2, scale=3, key=keys[k]) for k in range(len(keys)) if first.get(keys[k], {}).get("dealt") and keys[k] not in have]
    for f in futs:
        f.result()
    q.close()
    print("look2", len(futs), q.stats(), flush=True)


def dlabels(luna=True):
    keys, get = ditems()
    a, b = done(W1 + "qwen.jsonl"), done(W1 + "qwen2.jsonl")
    y = np.array([-1 if k not in a else 0 if not a[k]["dealt"] else (1 if b.get(k, {}).get("dealt") and b[k].get("caused_by_mario") else -1) for k in keys])
    c = {json.loads(x)["key"]: json.loads(x)["dealt"] for x in open(W1 + "luna_clean.jsonl")} if luna and os.path.exists(W1 + "luna_clean.jsonl") else {}
    y = np.array([{"yes": 1, "no": 0}.get(c[k], -1) if v == 1 and k in c else v for k, v in zip(keys, y)])
    e = done(W1 + "effect.jsonl")
    y = np.array([{"yes": 1, "no": 0}[e[k]["dealt"]] if k in e else v for k, v in zip(keys, y)])
    body = np.array([int(k.split(":")[1]) for k in keys])
    return keys, get, y, body


def deffect(dirs, out=W1):
    keys, jpgs, labs = [], [], []
    for d in dirs:
        d = Path(d if os.path.isabs(d) else R + d)
        for name in ("experiments.jsonl", "effects.jsonl"):
            for r in (json.loads(x) for x in open(d / name) if '"effect"' in x) if (d / name).exists() else ():
                f = d / "effects" / f"{str(r.get('mid', '')).replace(':', '_')}.npz"
                key = f"{r.get('run') or str(d).replace(R, '')}:{r['env']}:{r['tick']}:effect"
                if r.get("kind") != "effect" or r.get("yes") is None or not f.exists() or key in keys:
                    continue
                fr = np.load(f)["frames"]
                keys.append(key)
                jpgs += [cv2.imencode(".jpg", np.ascontiguousarray(x[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes() for x in fr[:2]]
                labs.append({"key": key, "answer": {"dealt": "yes" if r["yes"] else "no", "expect": r.get("expect"), "seen": r.get("seen")}})
    off = np.r_[0, np.cumsum([len(x) for x in jpgs])]
    np.savez(out + "items_effect.npz", keys=np.array(keys), jpg=np.frombuffer(b"".join(jpgs), np.uint8), off=off)
    with open(out + "effect.jsonl", "w") as fh:
        for x in labs:
            fh.write(json.dumps(x) + "\n")
    print("effect items", len(keys), "yes", sum(x["answer"]["dealt"] == "yes" for x in labs), flush=True)
    return keys


def auc(p, y):
    from scipy.stats import rankdata
    p, y = np.asarray(p, float), np.asarray(y, bool)
    if y.all() or not y.any():
        return float("nan")
    r = rankdata(p)
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def dfit(dev, X, y, tr, steps, seed, lr=3e-4, batch=64):
    from couch.agent.sense import Dealt
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = Dealt().to(dev)
    m.eye.load_state_dict(torch.load(OUT + "hurt8.pt", map_location=dev), strict=False)
    opt = torch.optim.AdamW([{"params": m.eye.parameters(), "lr": lr / 3}, {"params": m.head.parameters(), "lr": lr}], weight_decay=0.05)
    pos, neg = tr[y[tr] == 1], tr[y[tr] == 0]
    for s in range(steps):
        j = np.r_[rng.choice(pos, batch // 4), rng.choice(neg, batch - batch // 4)]
        x = X[j].to(dev).float()
        x = x * (0.8 + 0.4 * torch.rand(len(x), 1, 1, 1, 1, device=dev)) + 24 * (torch.rand(len(x), 1, 1, 1, 3, device=dev) - 0.5)
        x = torch.roll(x, (int(rng.integers(-6, 7)), int(rng.integers(-8, 9))), (2, 3)).clamp(0, 255)
        o = m.logit(m.feat(x[:, 0]), m.feat(x[:, 1]))
        loss = F.binary_cross_entropy_with_logits(o, torch.as_tensor(y[j], device=dev).float())
        opt.zero_grad()
        loss.backward()
        opt.step()
        if s % 250 == 0:
            print(s, round(float(loss), 4), flush=True)
    return m.eval()


@torch.no_grad()
def dprob(m, X, ix, dev):
    return np.concatenate([torch.sigmoid(m.logit(m.feat(X[ix[s:s + 64], 0].to(dev)), m.feat(X[ix[s:s + 64], 1].to(dev)))).float().cpu().numpy() for s in range(0, len(ix), 64)]) if len(ix) else np.zeros(0)


def dtrain(dev, steps=1500, seed=0, out=W1 + "dealt.pt", prec=0.8, which=("real", "shuffled"), batch=64):
    keys, get, y, body = dlabels()
    X = torch.from_numpy(np.stack(list(ex.map(lambda k: np.stack(get(k)), range(len(keys))))))
    tr, va, ho = [np.flatnonzero((y >= 0) & f) for f in (body % 6 < 4, body % 6 == 4, body % 6 == 5)]
    print("pairs", len(keys), "labelled", int((y >= 0).sum()), "pos", int((y == 1).sum()), "train/val/held", len(tr), len(va), len(ho), "pos", [int((y[i] == 1).sum()) for i in (tr, va, ho)], flush=True)
    r = {"n_pairs": len(keys), "pos_train": int((y[tr] == 1).sum()), "neg_train": int((y[tr] == 0).sum())}
    ys = y.copy()
    ys[y >= 0] = np.random.default_rng(seed + 7).permutation(y[y >= 0])
    for tag, yy in (("real", y), ("shuffled", ys)):
        if tag not in which:
            continue
        m = dfit(dev, X, yy, tr, steps, seed, batch=batch)
        pv, ph = dprob(m, X, va, dev), dprob(m, X, ho, dev)
        th = next((t for t in np.linspace(0.3, 0.98, 69) if (pv >= t).sum() >= 3 and y[va][pv >= t].mean() >= prec), 0.9)
        r[tag] = {"auc_val": round(auc(pv, y[va] == 1), 3), "auc_held": round(auc(ph, y[ho] == 1), 3), "th": round(float(th), 3), "held_fired": int((ph >= th).sum()),
                  "held_prec_vs_qwen": round(float(y[ho][ph >= th].mean()), 3) if (ph >= th).any() else None, "held_recall_vs_qwen": round(float((ph[y[ho] == 1] >= th).mean()), 3) if (y[ho] == 1).any() else None,
                  "n_val": len(va), "n_held": len(ho), "pos_held": int((y[ho] == 1).sum())}
        print(tag, r[tag], flush=True)
        m.th.fill_(float(th))
        torch.save(m.state_dict(), out if tag == "real" else out.replace(".pt", "_shuffled.pt"))
    json.dump(r, open(W1 + f"train_{'_'.join(which)}.json", "w"), indent=1)


@torch.no_grad()
def dscan(dev, runs=("s4/n1",), bodies=None, path=W1 + "dealt.pt", out=W1 + "scan_n1.json"):
    from couch.agent.sense import Pulse, load_dealt
    from couch.agent.chain import CEIL, FLOOR
    m = load_dealt(path, dev)
    g, rows, ticks = int(m.gap), [], 0
    for run in runs:
        nb = SRCD.get(run, 16)
        for b in (range(nb) if bodies is None else [x for x in bodies if x < nb]):
            for f, _ in pieces(run, b):
                tk, jpg, off = piece(f)
                pulse, fs, ok = Pulse(1, float(m.th)), [], []
                for s0 in range(0, len(tk), 256):
                    ims = np.stack(list(ex.map(lambda i: dec(jpg, off, i), range(s0, min(s0 + 256, len(tk))))))
                    x = torch.from_numpy(ims).to(dev)
                    fs.append(torch.cat([m.feat(x[j:j + 128]) for j in range(0, len(x), 128)]))
                    lum = ims[:, ::4, ::4].astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
                    lum = lum.mean((1, 2))
                    ok.append((lum >= FLOOR) & (lum <= CEIL))
                fs, ok = torch.cat(fs), np.concatenate(ok)
                cont = np.r_[np.zeros(g, bool), tk[g:] - tk[:-g] == g]
                okp = cont & ok & np.r_[np.zeros(g, bool), ok[:-g]]
                p = np.zeros(len(tk), np.float32)
                p[g:] = np.concatenate([torch.sigmoid(m.logit(fs[s:s + 512][:len(fs) - g - s], fs[s + g:s + g + 512])).float().cpu().numpy() for s in range(0, len(fs) - g, 512)]) if len(fs) > g else []
                for i in range(len(tk)):
                    if pulse.step(p[i:i + 1], okp[i:i + 1])[0]:
                        rows.append([run, int(b), int(tk[i]), round(float(p[i]), 3)])
                ticks += len(tk)
            print(run, b, len(rows), ticks, flush=True)
    r = {"runs": list(runs), "th": float(m.th), "events": len(rows), "film_ticks": ticks, "body_hours": round(ticks / 36000, 2), "per_body_hour": round(len(rows) / max(ticks / 36000, 1e-9), 2), "rows": rows}
    json.dump(r, open(out, "w"))
    print({k: v for k, v in r.items() if k != "rows"}, flush=True)
    return r


def luna(pairs, log, k=8, per_min=4.0, seed=0):
    from couch.agent.s2 import S2
    have = {}
    if os.path.exists(log):
        for line in open(log):
            d = json.loads(line)
            have[d["key"]] = d
    todo = [pairs[i] for i in np.random.default_rng(seed).permutation(len(pairs)) if pairs[i][0] not in have]
    cli = S2(model="gpt-6-luna", effort="low", instructions="Answer only with the requested JSON.", workers=2, limit=2, timeout=180.0, max_weekly=99, log=W1 + "luna_s2.jsonl")
    try:
        cli.meter()
        m0 = cli.weekly
        for s0 in range(0, len(todo), k):
            grp, t0 = todo[s0:s0 + k], time.time()
            txt = LUNAD + f"\nThere are {len(grp)} pairs, {2 * len(grp)} images: " + ", ".join(f"images {2 * j + 1}-{2 * j + 2} are pair {j + 1}" for j in range(len(grp))) + ". Answer for every pair in order."
            try:
                ans = cli.ask(txt, [x for g in grp for x in g[1:3]], schema=lunad_schema(len(grp)), effort="low", key=f"luna:{os.path.basename(log)}:{s0}", scale=2, timeout=180).result(200)
            except Exception as e:
                ans = {"error": str(e)[:200]}
            rows = ans.get("pairs") if isinstance(ans, dict) else None
            with open(log, "a") as fh:
                for j, g in enumerate(grp):
                    a = rows[j] if isinstance(rows, list) and len(rows) == len(grp) else {}
                    d = {"key": g[0], "dealt": a.get("dealt"), "thing": a.get("thing"), "change": a.get("change")}
                    have[g[0]] = d
                    fh.write(json.dumps(d) + "\n")
            print(s0, len(todo), round(time.time() - t0, 1), flush=True)
            time.sleep(max(0.0, 60.0 / per_min - (time.time() - t0)))
        cli.meter()
        print("luna meter", m0, "->", cli.weekly, flush=True)
    finally:
        cli.close()
    return have


def dclean(log=W1 + "luna_clean.jsonl"):
    keys, get, y, body = dlabels(luna=False)
    pairs = [(keys[k], *get(k)) for k in np.flatnonzero(y == 1)]
    r = luna(pairs, log)
    print("clean", collections.Counter(d["dealt"] for d in r.values()), flush=True)


def drecall(n_rand=240, n_act=80, seed=0, log=W1 + "luna_recall.jsonl", run=""):
    keys, get, y, body = dlabels(luna=False)
    a = done(W1 + "qwen.jsonl")
    rng = np.random.default_rng(seed)
    pick = []
    for src, n in (("rand", n_rand), ("act", n_act)):
        ix = [k for k in range(len(keys)) if keys[k].endswith(":" + src) and keys[k] in a and (run or not a[keys[k]]["dealt"]) and keys[k].startswith(run)]
        pick += [ix[i] for i in rng.permutation(len(ix))[:n]]
    luna([(keys[k], *get(k)) for k in pick], log, seed=seed)
    rate()


def wilson(k, n, z=1.96):
    if not n:
        return [0.0, 1.0]
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(c - h, 0), 4), round(min(c + h, 1), 4)]


def rate(out=W1 + "rate.json"):
    keys, _ = ditems()
    a = done(W1 + "qwen.jsonl")
    lj = lambda p: {json.loads(x)["key"]: json.loads(x)["dealt"] for x in open(p)} if os.path.exists(p) else {}
    clean, rec = lj(W1 + "luna_clean.jsonl"), lj(W1 + "luna_recall.jsonl") | lj(W1 + "luna_recall_n1.jsonl")
    r = {}
    for src in ("rand", "act"):
        ks = [k for k in keys if k.endswith(":" + src) and k in a]
        qy = [k for k in ks if a[k]["dealt"]]
        qn = [k for k in ks if not a[k]["dealt"]]
        cy, cn = [clean[k] for k in qy if k in clean], [rec[k] for k in qn if k in rec]
        py = cy.count("yes") / max(cy.count("yes") + cy.count("no"), 1)
        pn = cn.count("yes") / max(cn.count("yes") + cn.count("no"), 1)
        p = (len(qy) * py + len(qn) * pn) / max(len(ks), 1)
        r[src] = {"pairs": len(ks), "qwen_yes": len(qy), "luna_on_qwen_yes": [cy.count("yes"), len(cy)], "qwen_precision": round(py, 3), "qwen_precision_ci": wilson(cy.count("yes"), cy.count("yes") + cy.count("no")),
                  "luna_on_qwen_no": [cn.count("yes"), len(cn)], "miss_rate": round(pn, 4), "miss_ci": wilson(cn.count("yes"), cn.count("yes") + cn.count("no")), "dealt_per_window": round(p, 5),
                  "qwen_recall": round(len(qy) * py / max(len(qy) * py + len(qn) * pn, 1e-9), 3)}
    r["dealt_per_body_hour_est"] = round(r["rand"]["dealt_per_window"] * 3600, 1)
    for run in SRCD:
        v = [clean.get(k) or rec.get(k) for k in keys if k.startswith(run + ":") and k.endswith(":rand") and (k in clean or k in rec)]
        y, n = v.count("yes"), v.count("yes") + v.count("no")
        r["rand_" + run] = {"luna_judged": n, "yes": y, "per_body_hour": round(3600 * y / max(n, 1), 1), "per_body_hour_ci": [round(3600 * x, 1) for x in wilson(y, n)]}
    r["things_yes"] = [(k, clean.get(k) or rec.get(k)) for k in keys if (clean.get(k) == "yes" or rec.get(k) == "yes")]
    json.dump(r, open(out, "w"), indent=1)
    print(json.dumps(r), flush=True)
    return r


def daudit(n=120, shift=50, seed=0, scan=W1 + "scan_held.json", log=W1 + "luna_audit.jsonl", out=W1 + "audit.json"):
    rng = np.random.default_rng(seed)
    ev = json.load(open(scan))["rows"]
    ev = [ev[i] for i in rng.permutation(len(ev))[:n]]
    pairs = []
    for kind, dt in (("event", 0), ("shifted", shift)):
        for r, b, t, p in ev:
            a, c = frame(r, b, t + dt - GAP), frame(r, b, t + dt)
            if a is not None and c is not None:
                pairs.append((f"{kind}:{r}:{b}:{t + dt}", a, c))
    have = luna(pairs, log, seed=seed)
    res = {"scan": scan, "th": json.load(open(scan))["th"]}
    for kind in ("event", "shifted"):
        v = [d["dealt"] for kk, d in have.items() if kk.startswith(kind + ":")]
        yes, no = v.count("yes"), v.count("no")
        res[kind] = {"n": len(v), "yes": yes, "no": no, "unclear_or_none": len(v) - yes - no, "precision": round(yes / max(yes + no, 1), 3)}
    res["pass"] = res["event"]["yes"] + res["event"]["no"] >= 100 and res["event"]["precision"] >= 0.8
    json.dump(res, open(out, "w"), indent=1)
    print(res, flush=True)
    return res

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("pick", "ask", "quality", "train", "pick8", "ask8", "quality8", "dpick", "dask", "dlook2", "dtrain", "dscan", "daudit", "dclean", "drecall", "rate", "deffect"))
    ap.add_argument("--init", default="")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--shuffle", type=int, default=0)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--out", default=OUT + "hurt7.pt")
    ap.add_argument("--runs", default="s4/n1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-rand", type=int, default=240)
    ap.add_argument("--n-act", type=int, default=80)
    ap.add_argument("--prefix", default="")
    ap.add_argument("--log", default="luna_recall.jsonl")
    ap.add_argument("--which", default="real,shuffled")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--bodies", default="all")
    a = ap.parse_args()
    if a.mode == "pick":
        pick(a.device)
    elif a.mode == "ask":
        ask(part=a.part, parts=a.parts)
    elif a.mode == "quality":
        quality()
    elif a.mode == "pick8":
        pick8(a.device)
    elif a.mode == "ask8":
        ask8()
    elif a.mode == "quality8":
        quality8()
    elif a.mode == "dpick":
        dpick(seed=a.seed, out=W1 + ("items.npz" if a.seed == 0 else f"items{a.seed + 1}.npz"), n_act=a.n_act, n_rand=a.n_rand, runs=None if a.runs == "s4/n1" else a.runs.split(","))
    elif a.mode == "dask":
        dask()
    elif a.mode == "dlook2":
        dlook2()
    elif a.mode == "dtrain":
        torch.set_num_threads(a.threads)
        dtrain(a.device, a.steps, which=tuple(a.which.split(",")), batch=a.batch)
    elif a.mode == "dscan":
        dscan(a.device, tuple(a.runs.split(",")), None if a.bodies == "all" else [b for b in range(40) if b % 6 == 5], out=a.out)
    elif a.mode == "daudit":
        daudit(scan=a.out)
    elif a.mode == "dclean":
        dclean()
    elif a.mode == "drecall":
        drecall(n_rand=a.n_rand, n_act=a.n_act, run=a.prefix, log=W1 + a.log)
    elif a.mode == "rate":
        rate()
    elif a.mode == "deffect":
        deffect(a.runs.split(","), a.prefix or W1)
    else:
        q = json.load(open(OUT + "quality.json")) if os.path.exists(OUT + "quality.json") else {"wet_pass": False}
        train(a.device, a.steps, shuffle=bool(a.shuffle), wet_ok=bool(q["wet_pass"]), out=a.out, init=a.init, batch=a.batch)
