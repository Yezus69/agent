import argparse
import glob
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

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


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("pick", "ask", "quality", "train", "pick8", "ask8", "quality8"))
    ap.add_argument("--init", default="")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--shuffle", type=int, default=0)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--out", default=OUT + "hurt7.pt")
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
    else:
        q = json.load(open(OUT + "quality.json")) if os.path.exists(OUT + "quality.json") else {"wet_pass": False}
        train(a.device, a.steps, shuffle=bool(a.shuffle), wet_ok=bool(q["wet_pass"]), out=a.out, init=a.init, batch=a.batch)
