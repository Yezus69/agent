import argparse
import collections
import glob
import json
import os
import sys
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, "/home/yezus/agent/runs/rl/build")

from couch.agent.relation import features

R = "/home/yezus/agent/runs/"
OUT = R + "s5/ontop/"
RUNS = {"s4/lantern2/probe": 24, "s4/wmfleet3/run": 40}
STAKE, TOPY, TOPD, SURF, CORNER = (260.0, 1920.0), 900.0, 150.0, 973.0, (-6954.0, 4377.0)
TARGET, SEP, GAP = 3, 50, 5
QUOTA = {"stand": 60, "over": 130, "fire": 100, "behind": 60, "beside": 45, "hud": 45, "corner": 40, "castle": 40, "course": 50}
ASK = ("These are three frames of a video game in time order, {gap} apart. The player's character is Mario. Judge frame 2; frames 1 and 3 show what happens just before and just after it. "
       "The named object is: \"{phrase}\". In frame 2, is Mario standing on top of the named object (supported by it, feet on its top surface), not beside, behind or in front of it? "
       "Being in the air above it, hanging from its edge, or standing on another object that looks similar does not count. "
       "Separately, over: in frame 2, is Mario directly above the named object's top surface, either standing on it or in the air over it? Give a one-line reason, then yes and over.")
CONFIRM = ("These are three frames of a video game in time order, {gap} apart. The player's character is Mario. Judge frame 2; frames 1 and 3 show what happens just before and just after it. "
           "The named object is: \"{phrase}\". First, visible: is the named object itself visible in frame 2? A different object (a platform, block, pillar, bar, rock, tree, fence or wall) is not it; say false if you cannot point to it. "
           "Then yes: is Mario standing on top of the named object in frame 2 (supported by it, feet on its top surface), not beside, behind or in front of it, not in the air above it? "
           "And over: is Mario directly above the named object's top surface in frame 2, either standing on it or in the air over it? If visible is false, yes and over are false. Give a one-line reason.")
CSCH = {"type": "object", "properties": {"visible": {"type": "boolean"}, "reason": {"type": "string", "maxLength": 200}, "yes": {"type": "boolean"}, "over": {"type": "boolean"}},
        "required": ["visible", "reason", "yes", "over"], "additionalProperties": False}
SCH = {"type": "object", "properties": {"reason": {"type": "string", "maxLength": 200}, "yes": {"type": "boolean"}, "over": {"type": "boolean"}},
       "required": ["reason", "yes", "over"], "additionalProperties": False}


def split(b):
    return "test" if b % 6 == 5 else "val" if b % 6 == 4 else "train"


def phrase():
    e = next(e for e in json.load(open(R + "s4/lantern2/probe/chain.json"))["entities"] if int(e["id"]) == TARGET)
    return e["phrase"] + (" (also described as: " + "; ".join(e.get("alts", [])) + ")" if e.get("alts") else "")


@lru_cache(None)
def telem(run):
    from eval_score import stages
    t = stages.telem(R + run + "/telem")
    lv, pos, a = t["level"], t["pos"], t["action"].astype(np.int64)
    d = np.hypot(pos[..., 0] - STAKE[0], pos[..., 2] - STAKE[1])
    g = a & 0x1C0
    top = (lv == 9) & (d < TOPD) & (pos[..., 1] > TOPY)
    stand = top & (np.abs(pos[..., 1] - SURF) < 2) & ((g == 0) | (g == 0x40))
    corner = (lv == 9) & (np.hypot(pos[..., 0] - CORNER[0], pos[..., 2] - CORNER[1]) < 600)
    return {"lv": lv, "d": d, "y": pos[..., 1], "top": top, "stand": stand, "corner": corner, "air": g == 0x80}


@lru_cache(None)
def ents(run):
    from couch.agent.crl import entarr
    from couch.perception.entities import REC
    n = RUNS[run]
    p = R + run + "/entities.bin"
    return np.memmap(p, REC, "r", shape=(os.path.getsize(p) // (n * 8 * REC.itemsize), n, 8)), entarr


def hudbox(e):
    s = e[:, 1:]
    on = (s[..., 0] > 0) & (s[..., 0] == TARGET)
    hud = on & ((s[..., 3] < 40) | ((s[..., 3] > 200) & (s[..., 2] > 250)))
    av = e[:, 0]
    ax0, ay0, ax1, ay1 = av[:, 2] - av[:, 4] / 2, av[:, 3] - av[:, 5] / 2, av[:, 2] + av[:, 4] / 2, av[:, 3] + av[:, 5] / 2
    tx0, ty0, tx1, ty1 = s[..., 2] - s[..., 4] / 2, s[..., 3] - s[..., 5] / 2, s[..., 2] + s[..., 4] / 2, s[..., 3] + s[..., 5] / 2
    iw = np.clip(np.minimum(ax1[:, None], tx1) - np.maximum(ax0[:, None], tx0), 0, None)
    ih = np.clip(np.minimum(ay1[:, None], ty1) - np.maximum(ay0[:, None], ty0), 0, None)
    onav = on & (av[:, None, 0] > 0) & (iw * ih / np.maximum(s[..., 4] * s[..., 5], 1e-6) > 0.5)
    return (hud | onav).any(1)


def strata(run, b):
    tl = telem(run)
    rec, entarr = ents(run)
    T = min(len(rec), len(tl["lv"]))
    e = entarr(np.asarray(rec[:T, b]))
    f = features(e, TARGET, conf=0.2)
    top, stand = tl["top"][:T, b], tl["stand"][:T, b]
    near, lv9 = tl["d"][:T, b] < 500, tl["lv"][:T, b] == 9
    behind = f["verified"] & (f["touching"] | f["inside"]) & ~top
    s = {"stand": stand, "over": top & ~stand, "fire": f["on_top"] & ~top, "behind": behind & lv9 & ~f["on_top"], "beside": lv9 & near & ~top & ~behind & ~f["on_top"],
         "hud": hudbox(e) & ~top, "corner": tl["corner"][:T, b] & ~top, "castle": (tl["lv"][:T, b] != 9) & (tl["lv"][:T, b] > 0), "course": lv9 & ~near & ~tl["corner"][:T, b]}
    return s, T


@lru_cache(None)
def pieces(run, b):
    out = []
    for f in sorted(glob.glob(R + f"{run}/episodes/e{b:02d}_*.npz")):
        z = np.load(f)
        for kind in ("film_", ""):
            t = z[kind + "tick"]
            if len(t):
                out.append((f, kind, int(t[0]), int(t[-1])))
    return out


@lru_cache(8)
def piece(f, kind):
    z = np.load(f)
    return z[kind + "tick"], z[kind + "jpg"], z[kind + "off"]


def frame(run, b, t, film=True):
    for f, kind, lo, hi in pieces(run, b):
        if lo <= t <= hi and (kind == "film_") == film:
            tk, jpg, off = piece(f, kind)
            i = int(np.searchsorted(tk, t))
            if i < len(tk) and tk[i] == t:
                return cv2.imdecode(np.asarray(jpg[off[i]:off[i + 1]]), cv2.IMREAD_COLOR)[..., ::-1]
    return None


def clip(run, b, t):
    for gap, film in ((GAP, True), (2 * GAP, False)):
        fs = [frame(run, b, t + k * gap, film) for k in (-1, 0, 1)]
        if all(x is not None for x in fs) and min(float(x[::4, ::4].mean()) for x in fs) > 30:
            return gap, fs
    return None, None


def films(run, b):
    return {(k == "film_") for _, k, _, _ in pieces(run, b)}


def pick(seed=0):
    rng = np.random.default_rng(seed)
    cand = collections.defaultdict(list)
    for run, n in RUNS.items():
        for b in range(n):
            s, T = strata(run, b)
            film = True in films(run, b)
            ok = np.zeros(T, bool)
            ok[2 * GAP:T - 2 * GAP] = True
            if not film:
                ok &= np.arange(T) % (2 * GAP) == 0
            for k, m in s.items():
                for t in np.flatnonzero(m & ok):
                    cand[k].append((run, b, int(t)))
        print(run, {k: len(v) for k, v in cand.items()}, flush=True)
    taken, items = collections.defaultdict(list), []
    for k, q in QUOTA.items():
        c = cand[k]
        byb = collections.defaultdict(list)
        for i in rng.permutation(len(c)):
            byb[c[i][:2]].append(c[i])
        keys = [byb_k for byb_k in byb]
        keys = [keys[i] for i in rng.permutation(len(keys))]
        got, rounds = 0, 0
        while got < q and any(byb[x] for x in keys) and rounds < 200:
            rounds += 1
            for x in keys:
                while byb[x] and got < q:
                    run, b, t = byb[x].pop()
                    if any(abs(t - u) < SEP for u in taken[(run, b)]):
                        continue
                    gap, fs = clip(run, b, t)
                    if gap is None:
                        continue
                    tl = telem(run)
                    taken[(run, b)].append(t)
                    items.append({"run": run, "b": b, "t": t, "gap": gap, "stratum": k, "split": split(b), "top": bool(tl["top"][t, b]), "stand": bool(tl["stand"][t, b]),
                                  "d": round(float(tl["d"][t, b]), 1), "y": round(float(tl["y"][t, b]), 1)})
                    got += 1
                    break
        print(k, got, flush=True)
    Path(OUT).mkdir(parents=True, exist_ok=True)
    json.dump(items, open(OUT + "items.json", "w"))
    print(len(items), collections.Counter(x["stratum"] for x in items), collections.Counter(x["split"] for x in items), "top", sum(x["top"] for x in items), "stand", sum(x["stand"] for x in items), flush=True)


def done(path):
    out = {}
    if os.path.exists(path):
        for line in open(path):
            d = json.loads(line)
            if isinstance(d.get("answer"), dict) and d.get("key") and "yes" in d["answer"]:
                out[d["key"]] = d["answer"]
    return out


def key(x):
    return f"{x['run']}:{x['b']}:{x['t']}"


def client(model, flight):
    from couch.agent.s2 import S2
    from couch.agent.verify import LUNA_BASE
    return S2(model=model, effort="low", instructions="Answer only with the requested JSON.", base=LUNA_BASE, workers=flight, limit=flight, timeout=90.0, max_weekly=99, log=OUT + "labels.jsonl")


def ask(items, cap, model="gpt-6.1-sol", flight=3, prefix="", text=ASK, schema=SCH):
    have = done(OUT + "labels.jsonl")
    todo = [x for x in items if prefix + key(x) not in have][:cap]
    if not todo:
        return
    cli = client(model, flight)
    print("weekly", cli.weekly, "todo", len(todo), flush=True)
    ph, t0, futs = phrase(), time.time(), []
    try:
        for x in todo:
            gap, fs = clip(x["run"], x["b"], x["t"])
            if gap is None:
                continue
            futs.append(cli.ask(text.format(gap="half a second" if gap == GAP else "one second", phrase=ph), fs, schema=schema, key=prefix + key(x), timeout=90))
            while sum(not f.done() for f in futs) >= flight + 1:
                time.sleep(0.05)
            if len(futs) % 50 == 0:
                print(len(futs), round(time.time() - t0), cli.stats(), flush=True)
        for f in futs:
            f.result()
    finally:
        cli.close()
    print("done", len(futs), round(time.time() - t0), cli.stats(), flush=True)


def wilson(k, n, z=1.645):
    if not n:
        return [0.0, 1.0]
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(c - h, 0), 3), round(min(c + h, 1), 3)]


def pr(yhat, y):
    tp, fp, fn = int((yhat & y).sum()), int((yhat & ~y).sum()), int((~yhat & y).sum())
    return {"n": int(len(y)), "pos": int(y.sum()), "said": int(yhat.sum()), "precision": round(tp / max(tp + fp, 1), 3), "prec_ci90": wilson(tp, tp + fp), "recall": round(tp / max(tp + fn, 1), 3), "rec_ci90": wilson(tp, tp + fn)}


def labels():
    lab = done(OUT + "labels.jsonl")
    out = {}
    for k, a in lab.items():
        if not k.startswith(("confirm:", "audit:")):
            c = lab.get("confirm:" + k)
            out[k] = {"yes": a["yes"] and (c is None or c["yes"]), "over": a["over"] and (c is None or c["over"]), "first": a, "confirm": c}
    return out


def audit():
    items, lab = json.load(open(OUT + "items.json")), labels()
    xs = [x for x in items if key(x) in lab]
    yes, over = np.array([lab[key(x)]["yes"] for x in xs], bool), np.array([lab[key(x)]["over"] for x in xs], bool)
    top, stand = np.array([x["top"] for x in xs], bool), np.array([x["stand"] for x in xs], bool)
    st = np.array([x["stratum"] for x in xs])
    r = {"labelled": len(xs), "of": len(items), "sol_yes": int(yes.sum()), "sol_over": int(over.sum()),
         "yes_vs_stand": pr(yes, stand), "yes_vs_top": pr(yes, top), "over_vs_top": pr(over, top), "per_stratum": {}}
    for k in QUOTA:
        m = st == k
        r["per_stratum"][k] = {"n": int(m.sum()), "sol_yes": int(yes[m].sum()), "sol_over": int(over[m].sum()), "telem_top": int(top[m].sum()), "telem_stand": int(stand[m].sum()),
                               "yes_and_top": int((yes & top)[m].sum()), "yes_not_top": int((yes & ~top)[m].sum())}
    json.dump(r, open(OUT + "audit.json", "w"), indent=1)
    print(json.dumps(r, indent=1), flush=True)


@lru_cache(None)
def toks(run):
    p, n = R + run + "/store/tok.bin", RUNS[run]
    return np.memmap(p, np.int8, "r", shape=(os.path.getsize(p) // (n * 19200), n, 15, 20, 64))


def entrows(run, b, ts):
    rec, entarr = ents(run)
    return entarr(np.asarray(rec[ts, b]))


def dataset():
    items, lab = json.load(open(OUT + "items.json")), labels()
    xs = [x for x in items if key(x) in lab]
    X = np.stack([np.stack([toks(x["run"])[[x["t"] + j - GAP, x["t"] + j, x["t"] + j + GAP], x["b"]] for j in (-1, 0, 1)]) for x in xs])
    E = np.stack([np.stack([entrows(x["run"], x["b"], [x["t"] + j - GAP, x["t"] + j, x["t"] + j + GAP]) for j in (-1, 0, 1)]) for x in xs])
    Y = np.array([[lab[key(x)]["yes"], lab[key(x)]["over"]] for x in xs], np.float32)
    return xs, X, E, Y


def aug(tok, ent, rng):
    flip = rng.random(len(tok)) < 0.5
    tok, ent = tok.copy(), ent.copy()
    tok[flip] = tok[flip][:, :, :, ::-1]
    ent[flip, ..., 2], ent[flip, ..., 6] = 320.0 - ent[flip, ..., 2], -ent[flip, ..., 6]
    return tok, ent


def fit(X, E, Y, tr, dev, steps, seed, batch=64):
    import torch
    import torch.nn.functional as F
    from couch.agent.sense import Support
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = Support().to(dev).train()
    opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps, pct_start=0.1)
    pw = torch.as_tensor(np.sqrt((1 - Y[tr]).sum(0) / np.maximum(Y[tr].sum(0), 1)), device=dev)
    for s in range(steps):
        i, j = rng.choice(tr, batch), rng.integers(0, 3, batch)
        tok, ent = aug(X[i, j], E[i, j], rng)
        lo = m.logits(torch.from_numpy(np.ascontiguousarray(tok)).to(dev), torch.from_numpy(ent).to(dev), TARGET)[0]
        y = torch.from_numpy(Y[i]).to(dev)[None].expand_as(lo)
        loss = F.binary_cross_entropy_with_logits(lo, y, pos_weight=pw)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if s % 500 == 0:
            print(s, round(float(loss), 4), flush=True)
    return m.eval()


def prob(m, tok, ent, dev, bs=512):
    import torch
    out = []
    with torch.no_grad():
        for s0 in range(0, len(tok), bs):
            out.append(m(torch.from_numpy(np.ascontiguousarray(tok[s0:s0 + bs])).to(dev), torch.from_numpy(np.ascontiguousarray(ent[s0:s0 + bs])).to(dev), TARGET).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 2), np.float32)


def auc(p, y):
    p, y = np.asarray(p, np.float64), np.asarray(y, bool)
    if y.all() or not y.any():
        return None
    _, inv, cnt = np.unique(p, return_inverse=True, return_counts=True)
    r = (np.cumsum(cnt) - (cnt - 1) / 2)[inv]
    return round(float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum())), 3)


def train(dev, steps, seed=0):
    import torch
    xs, X, E, Y = dataset()
    sp = np.array([x["split"] for x in xs])
    tr = np.flatnonzero(sp == "train")
    Ys = Y.copy()
    Ys[tr] = Y[tr][np.random.default_rng(seed + 7).permutation(len(tr))]
    res = {"clips": len(xs), "pos_train": Y[tr].sum(0).tolist(), "pos_val": Y[sp == "val"].sum(0).tolist(), "pos_test": Y[sp == "test"].sum(0).tolist()}
    print(res, flush=True)
    top, stand = np.array([x["top"] for x in xs]), np.array([x["stand"] for x in xs])
    for tag, yy in (("real", Y), ("shuffled", Ys)):
        m = fit(X, E, yy, tr, dev, steps, seed)
        p = prob(m, X[:, 1], E[:, 1], dev)
        r = {}
        for part in ("train", "val", "test"):
            k = sp == part
            r[part] = {h: {"auc_sol": auc(p[k, i], Y[k, i]), "vs_sol": pr(p[k, i] >= 0.5, Y[k, i] > 0), "vs_telem": pr(p[k, i] >= 0.5, (stand if i == 0 else top)[k]), "auc_telem": auc(p[k, i], (stand if i == 0 else top)[k])}
                       for i, h in enumerate(("stand", "over"))}
        res[tag] = r
        print(tag, json.dumps({k: {h: (v[h]["auc_sol"], v[h]["vs_sol"]["precision"], v[h]["vs_sol"]["recall"]) for h in v} for k, v in r.items()}), flush=True)
        torch.save(m.state_dict(), OUT + ("ontop.pt" if tag == "real" else "ontop_shuffled.pt"))
    json.dump(res, open(OUT + "train.json", "w"), indent=1)


def scan(dev, bodies=lambda b: b % 6 == 5, tag="test"):
    from couch.agent.sense import load_support
    ms = {name: load_support(OUT + name + ".pt", dev) for name in ("ontop", "ontop_shuffled")}
    ms["ontop_free"] = load_support(OUT + "ontop.pt", dev)
    ms["ontop_free"].near.fill_(0.0)
    out = {}
    for run, n in RUNS.items():
        rec, entarr = ents(run)
        tk = toks(run)
        for b in [b for b in range(n) if bodies(b)]:
            T = min(len(rec), len(tk))
            tok, ent = np.asarray(tk[:T, b]), entarr(np.asarray(rec[:T, b]))
            for name, m in ms.items():
                p = np.zeros((T, 2), np.float16)
                for s0 in range(GAP, T - GAP, 4096):
                    ix = np.arange(s0, min(s0 + 4096, T - GAP))
                    w = np.stack([ix - GAP, ix, ix + GAP], 1)
                    p[ix] = prob(m, tok[w], ent[w], dev, 1024)
                out[f"{name}|{run}|{b}"] = p
                print(name, run, b, T, round(float((p[:, 0] >= 0.5).mean()), 4), round(float((p[:, 1] >= 0.5).mean()), 4), flush=True)
    np.savez_compressed(OUT + f"scan_{tag}.npz", **out)


def runs_of(on):
    prev = np.r_[False, on[:-1]]
    t = np.arange(len(on))
    last = np.maximum.accumulate(np.where(on & ~prev, t, -1))
    return np.where(on, t - last + 1, 0)


def window(x, lo, hi):
    c = np.r_[0, np.cumsum(x)]
    i = np.arange(len(x))
    return (c[np.clip(i + hi + 1, 0, len(x))] - c[np.clip(i + lo, 0, len(x))]) > 0


def bboot(units, ok, B=2000, seed=0):
    rng, us = np.random.default_rng(seed), sorted(set(units))
    g = [np.flatnonzero(np.array([u == v for u in units])) for v in us]
    v = []
    for _ in range(B):
        sel = np.concatenate([g[i] for i in rng.integers(0, len(us), len(us))])
        if len(sel):
            v.append(ok[sel].mean())
    return [round(float(q), 3) for q in np.percentile(v, [5, 95])] if v else None


def events(p, th=0.5, hold=3):
    return runs_of(p >= th) == hold


def gate(tag="test", n_audit=100, seed=0):
    from couch.agent.relation import relation
    z = np.load(OUT + f"scan_{tag}.npz")
    rng = np.random.default_rng(seed)
    res = {}
    for name in ("ontop", "ontop_free", "ontop_shuffled", "box"):
        for hi, head in enumerate(("stand", "over")):
            if name == "box" and head == "stand":
                continue
            evs, rows = [], collections.defaultdict(list)
            for k in z.files:
                if not k.startswith("ontop|"):
                    continue
                _, run, b = k.split("|")
                b = int(b)
                tl = telem(run)
                s, T = strata(run, b)
                truth = (tl["stand"] if head == "stand" else tl["top"])[:T, b]
                if name == "box":
                    rec, entarr = ents(run)
                    ev = relation(entarr(np.asarray(rec[:T, b])), TARGET, "on_top", conf=0.2)["event"]
                else:
                    ev = events(z[f"{name}|{run}|{b}"][:T, hi].astype(np.float32))
                ok = window(truth, -3, 5)
                starts = truth & ~np.r_[False, truth[:-1]]
                hit = window(ev, -5, 30)
                rows["units"] += [(run, b)] * int(ev.sum())
                rows["ok"] += ok[ev].tolist()
                rows["st"] += [[k2 for k2, m in s.items() if m[t]] for t in np.flatnonzero(ev)]
                rows["sunits"] += [(run, b)] * int(starts.sum())
                rows["found"] += hit[starts].tolist()
                rows["bh"].append(T / 36000)
                evs += [(run, b, int(t), bool(ok[t])) for t in np.flatnonzero(ev)]
            ok, found = np.array(rows["ok"], bool), np.array(rows["found"], bool)
            r = {"events": int(len(ok)), "per_bh": round(len(ok) / sum(rows["bh"]), 2), "precision": round(float(ok.mean()), 3) if len(ok) else None,
                 "prec_body_ci90": bboot(rows["units"], ok) if len(ok) else None, "prec_wilson90": wilson(int(ok.sum()), len(ok)),
                 "truth_starts": int(len(found)), "recall": round(float(found.mean()), 3) if len(found) else None, "rec_body_ci90": bboot(rows["sunits"], found) if len(found) else None, "strata": {}}
            for k2 in QUOTA:
                m = np.array([k2 in x for x in rows["st"]], bool)
                r["strata"][k2] = {"events": int(m.sum()), "true": int(ok[m].sum())}
            if name != "box":
                sep, last = [], {}
                for e in sorted(evs, key=lambda e: (e[0], e[1], e[2])):
                    if e[2] - last.get(e[:2], -10 ** 9) >= SEP:
                        sep.append(e)
                        last[e[:2]] = e[2]
                pick = [sep[i] for i in sorted(rng.permutation(len(sep))[:n_audit])]
                ak = np.array([e[3] for e in pick], bool)
                r["audit"] = {"separated": len(sep), "n": len(pick), "bodies": len({e[:2] for e in pick}), "true": int(ak.sum()), "precision": round(float(ak.mean()), 3) if len(ak) else None,
                              "wilson90": wilson(int(ak.sum()), len(ak)), "body_ci90": bboot([e[:2] for e in pick], ak) if len(ak) else None,
                              "pass": bool(len(ak) >= 100 and wilson(int(ak.sum()), len(ak))[0] >= 0.95 and (bboot([e[:2] for e in pick], ak) or [0])[0] >= 0.95)}
                if name == "ontop" and tag == "test":
                    json.dump(pick, open(OUT + f"audit_{head}.json", "w"))
            res[f"{name}:{head}"] = r
            print(name, head, json.dumps({k: v for k, v in r.items() if k != "strata"}), r["strata"], flush=True)
    json.dump(res, open(OUT + f"gate_{tag}.json", "w"), indent=1)


def frame_for(run, b, t, run_on):
    for u in [t] + [u for u in range(t - 10, t + 11) if run_on(u)]:
        gap, fs = clip(run, b, u)
        if gap is not None:
            return u, gap, fs
    return None, None, None


def recheck(head="over", n=30, model="gpt-6.1-sol", flight=3):
    z = np.load(OUT + "scan_test.npz")
    pick = json.load(open(OUT + f"audit_{head}.json"))
    hi = ("stand", "over").index(head)
    rng = np.random.default_rng(1)
    have = done(OUT + "labels.jsonl")
    cli, ph, futs, got = None, phrase(), [], []
    for run, b, t, ok in [pick[i] for i in rng.permutation(len(pick))]:
        if len(got) >= n:
            break
        p = z[f"ontop|{run}|{b}"][:, hi].astype(np.float32)
        u, gap, fs = frame_for(run, b, t, lambda u: 0 <= u < len(p) and p[u] >= 0.5)
        if u is None:
            continue
        k = f"audit:{run}:{b}:{u}"
        got.append((k, run, b, t, u, ok))
        if k in have:
            continue
        cli = cli or client(model, flight)
        futs.append(cli.ask(CONFIRM.format(gap="half a second" if gap == GAP else "one second", phrase=ph), fs, schema=CSCH, key=k, timeout=90))
        while sum(not f.done() for f in futs) >= flight + 1:
            time.sleep(0.05)
    for f in futs:
        f.result()
    if cli is not None:
        cli.close()
    have = done(OUT + "labels.jsonl")
    rows = [(k, run, b, t, u, ok, have[k]["yes" if head == "stand" else "over"], have[k]["yes"], have[k]["reason"]) for k, run, b, t, u, ok in got if k in have]
    y = np.array([r[6] for r in rows], bool)
    tel = np.array([r[5] for r in rows], bool)
    r = {"head": head, "n": len(rows), "sol_yes": int(y.sum()), "sol_precision": round(float(y.mean()), 3) if len(y) else None, "sol_wilson90": wilson(int(y.sum()), len(y)),
         "sol_stand_yes": int(sum(r[7] for r in rows)), "telem_true": int(tel.sum()), "agree": int((y == tel).sum()), "rows": rows}
    json.dump(r, open(OUT + f"recheck_{head}.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in r.items() if k != "rows"}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("pick", "ask", "confirm", "audit", "train", "scan", "gate", "recheck"))
    ap.add_argument("--cap", type=int, default=520)
    ap.add_argument("--model", default="gpt-6.1-sol")
    ap.add_argument("--flight", type=int, default=3)
    ap.add_argument("--dev", default="cuda:0")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--head", default="over")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--tag", default="test", choices=("test", "val"))
    a = ap.parse_args()
    if a.mode == "pick":
        pick()
    elif a.mode == "ask":
        ask(json.load(open(OUT + "items.json")), a.cap, a.model, a.flight)
    elif a.mode == "confirm":
        lab = done(OUT + "labels.jsonl")
        ask([x for x in json.load(open(OUT + "items.json")) if key(x) in lab and (lab[key(x)]["yes"] or lab[key(x)]["over"])], a.cap, a.model, a.flight, "confirm:", CONFIRM, CSCH)
    elif a.mode == "audit":
        audit()
    elif a.mode == "train":
        train(a.dev, a.steps)
    elif a.mode == "scan":
        scan(a.dev, (lambda b: b % 6 == 5) if a.tag == "test" else (lambda b: b % 6 == 4), a.tag)
    elif a.mode == "gate":
        gate(a.tag)
    else:
        recheck(a.head, a.n, a.model, a.flight)


if __name__ == "__main__":
    main()
