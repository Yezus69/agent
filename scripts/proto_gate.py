import argparse
import collections
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from identity_gate import DEEP, LEVEL, PAD, POST, TOP, Film, Telem, boxed, project, wilson

from couch.agent.verify import LUNA_BASE
from couch.perception.entities import REC, SLOTS

L2, R41 = Path("runs/s4/lantern2/probe"), Path("runs/s5/loop/run41/run")
TARGET, ENEMY, AVATAR, NEAR, HW = 3, 2, 1, 1500.0, (240, 320)
SEED = ("This is one frame of a video game. A magenta rectangle marks one candidate object. The named object is: \"{phrase}\". visible: is the named object itself visible anywhere in the frame? "
        "A different object (a platform, block, pillar, bar, rock, tree, fence, sign, cannon or wall) is not it; say false if you cannot point to it. yes: is the named object clearly visible INSIDE the "
        "magenta rectangle, the rectangle on the object itself and not on a similar-looking different object? Answer yes only if certain. object: name what you see inside the rectangle.")
SSCH = {"type": "object", "properties": {"visible": {"type": "boolean"}, "yes": {"type": "boolean"}, "object": {"type": "string", "maxLength": 160}}, "required": ["visible", "yes", "object"], "additionalProperties": False}


def held(b, k):
    return b % 6 == 5 if k == "held" else b % 6 not in (4, 5)


def label(tel, i, t, b):
    if t >= len(tel.lev) or tel.lev[t, i] != LEVEL:
        return None
    d = float(np.hypot(tel.pos[t, i, 0] - POST[0], tel.pos[t, i, 2] - POST[1]))
    pts = [project(tel.cam[t, i], tel.foc[t, i], np.array([POST[0], y, POST[1]]), HW) for y in (TOP - 140, TOP - 80, TOP - 20)]
    inview = [(round(float(x), 1), round(float(y), 1), round(float(z))) for x, y, z in pts if 0 < z and 0 <= x < HW[1] and 0 <= y < HW[0]]
    out = {"d": round(d), "inview": inview}
    if b is not None:
        p = max(PAD, 0.3 * max(b[2], b[3]))
        out["on"] = any(0 < z <= DEEP and abs(x - b[0]) <= b[2] / 2 + p and abs(y - b[1]) <= b[3] / 2 + p for x, y, z in pts)
    return out


def tracks(e, eid):
    return [[round(float(e[k][f]), 1) for f in "xywh"] + [round(float(e[k]["conf"]), 3), int(k), int(e[k]["age"])] for k in np.flatnonzero((e["id"] == eid) & (e["vis"] > 0) & (e["w"] > 0) & (e["h"] > 0))]


def cands(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    frames = []
    tel, film = Telem(L2), Film(L2)
    E = np.memmap(L2 / "entities.bin", REC, "r").reshape(-1, tel.lev.shape[1], SLOTS)
    T = min(len(E), len(tel.lev))
    for i in range(tel.lev.shape[1]):
        for t in range(0, T, a.every):
            if tel.lev[t, i] != LEVEL:
                continue
            f, ft = film.get(i, t)
            if f is None or ft != t:
                continue
            e = E[t, i]
            lb = label(tel, i, t, None)
            c = tracks(e, TARGET)
            for b in c:
                b.append(bool(label(tel, i, t, b[:4])["on"]))
            frames.append({"src": "l2", "env": i, "t": t, "cand": c, "enemy": tracks(e, ENEMY), "avatar": tracks(e, AVATAR)} | lb)
    print(json.dumps({"l2_frames": len(frames), "l2_cands": sum(len(f["cand"]) for f in frames)}), flush=True)
    tel = Telem(R41)
    E = np.memmap(R41 / "entities.bin", REC, "r").reshape(-1, tel.lev.shape[1], SLOTS)
    rows = [json.loads(x) for x in open(R41 / "events.jsonl")]
    rows = [r for r in rows if r.get("ask") == "identify" and r.get("identity") is not None and (R41 / "loop" / "shots" / (r["mid"].replace(":", "_") + ".npz")).exists()]
    for r in rows:
        tc = r["ticks"][2]
        lb = label(tel, r["env"], tc, r["box"]) or {"d": None, "inview": [], "on": False}
        e = E[tc, r["env"]]
        k, born = r["track"]
        frames.append({"src": "r41", "env": r["env"], "t": tc, "mid": r["mid"], "sol": bool(r["identity"]), "cand": [list(r["box"]) + [0.0, int(k), int(tc - born), bool(lb["on"])]],
                       "enemy": tracks(e, ENEMY), "avatar": tracks(e, AVATAR), "d": lb["d"], "inview": lb["inview"]})
    print(json.dumps({"r41_shots": len(rows), "on": sum(f["cand"][0][-1] for f in frames if f["src"] == "r41")}), flush=True)
    (out / "frames.jsonl").write_text("".join(json.dumps(f) + "\n" for f in frames))


def image(f, film=None):
    if f["src"] == "r41":
        return np.load(R41 / "loop" / "shots" / (f["mid"].replace(":", "_") + ".npz"))["frames"][2]
    if f["src"] == "r41p":
        return Film(R41).get(f["env"], f["t"])[0]
    return film.get(f["env"], f["t"])[0]


def feats(a):
    from couch.perception.encoder import Eyes
    out = Path(a.out)
    fr = [json.loads(x) for x in open(out / "frames.jsonl")]
    N, B = len(fr), 64
    eyes = Eyes(a.dev, HW, batch_size=B)
    mm = np.lib.format.open_memmap(Path(a.cache) / "patches.npy", "w+", np.float16, (N, HW[0] // 16, HW[1] // 16, 768))
    pool, t0 = ThreadPoolExecutor(16), time.time()
    by = collections.defaultdict(list)
    for j, f in enumerate(fr):
        by[f["env"] if f["src"] == "l2" else 1000].append(j)

    def load(js):
        fl = Film(L2)
        return [(j, image(fr[j], fl)) for j in js]
    jobs = [pool.submit(load, js) for js in by.values()]
    buf = []
    for job in jobs:
        for j, im in job.result():
            buf.append((j, im))
            if len(buf) == B:
                p, _ = eyes(np.stack([x for _, x in buf]))
                mm[[j for j, _ in buf]] = p.float().cpu().numpy().reshape(B, HW[0] // 16, HW[1] // 16, -1)
                buf = []
    if buf:
        p, _ = eyes(np.stack([x for _, x in buf]))
        mm[[j for j, _ in buf]] = p.float().cpu().numpy().reshape(len(buf), HW[0] // 16, HW[1] // 16, -1)
    mm.flush()
    print(json.dumps({"frames": N, "secs": round(time.time() - t0, 1)}), flush=True)


def picks(fr, n, gap=300, seed=0):
    rng, by = np.random.default_rng(seed), collections.defaultdict(list)
    for j, f in enumerate(fr):
        if f["src"] == "l2" and held(f["env"], "train"):
            for b in f["cand"]:
                if b[2] >= 8 and b[3] >= 16:
                    by[f["env"]].append((j, b))
    for v in by.values():
        rng.shuffle(v)
    out, last = [], collections.defaultdict(list)
    while len(out) < n and any(by.values()):
        for e in sorted(by):
            while by[e]:
                j, b = by[e].pop()
                if all(abs(fr[j]["t"] - u) >= gap for u in last[e]):
                    out.append({"src": "l2", "env": e, "t": fr[j]["t"], "j": j, "box": b[:4], "on": b[-1], "d": fr[j]["d"]})
                    last[e].append(fr[j]["t"])
                    break
            if len(out) >= n:
                break
    return out


def seed(a):
    from couch.agent.s2 import S2
    out = Path(a.out)
    fr = [json.loads(x) for x in open(out / "frames.jsonl")]
    phrase = next(e["phrase"] for e in json.loads((R41 / "chain.json").read_text())["entities"] if int(e["id"]) == TARGET)
    rows = picks(fr, a.n)
    film = Film(L2)
    ims = [image(fr[r["j"]], film) for r in rows]
    for r in map(json.loads, open(a.tracks)):
        if r.get("stratum") != "probe":
            continue
        run = Path(r.get("run") or R41)
        im, ft = Film(run).get(r["env"] % 100, r["tc"])
        if im is None or ft != r["tc"]:
            continue
        tel = Telem(run)
        lb = label(tel, r["env"] % 100, r["tc"], r["box"])
        rows.append({"src": "track", "run": str(run), "env": r["env"] % 100, "t": r["tc"], "box": r["box"], "on": bool(lb["on"]), "d": lb["d"]})
        ims.append(im)
    np.savez_compressed(out / "seed_frames.npz", frames=np.stack(ims))
    s2 = S2(model=a.model, effort="low", instructions="Answer only with the requested JSON.", base=LUNA_BASE, workers=6, limit=6, timeout=90.0, max_weekly=60, log=str(out / "seed_s2.jsonl"))
    print(json.dumps({"asks": len(rows), "weekly_before": s2.meter()}), flush=True)
    futs = [s2.ask(SEED.format(phrase=phrase), [boxed(im, r["box"])], schema=SSCH, key=f"seed:{r['src']}:{r['env']}:{r['t']}", timeout=90.0) for r, im in zip(rows, ims)]
    for r, f in zip(rows, futs):
        try:
            r["answer"] = f.result(300)
        except Exception:
            r["answer"] = None
        r["yes"] = bool(isinstance(r["answer"], dict) and r["answer"].get("visible") and r["answer"].get("yes"))
    print(json.dumps({"weekly_after": s2.meter()}), flush=True)
    s2.close()
    (out / "seeds.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    for g in ("l2", "track"):
        rs = [r for r in rows if r["src"] == g]
        y = [r for r in rs if r["yes"]]
        print(json.dumps({"group": g, "asked": len(rs), "yes": len(y), "no": sum(r["answer"] is not None and not r["yes"] for r in rs), "failed": sum(r["answer"] is None for r in rs),
                          "yes_real": sum(r["on"] for r in y), "no_real": sum(r["on"] for r in rs if not r["yes"])}), flush=True)


AXIS, DEEP2, RECALL, FPREC, STEP = (780.0, 820.0, 860.0, 900.0, 935.0), 3000.0, 0.55, 0.9, 0.025


def axis(tel, i, t):
    return [project(tel.cam[t, i], tel.foc[t, i], np.array([POST[0], y, POST[1]]), HW) for y in AXIS]


def on(pts, b):
    p = max(PAD, 0.3 * max(b[2], b[3]))
    return any(0 < z <= DEEP2 and abs(x - b[0]) <= b[2] / 2 + p and abs(y - b[1]) <= b[3] / 2 + p for x, y, z in pts)


def visible(pts):
    return any(z > 0 and 0 <= x < HW[1] and 0 <= y < HW[0] for x, y, z in pts)


def grids(m, dev, frames, B=64):
    from couch.perception.encoder import prep
    out = []
    with torch.no_grad():
        for i in range(0, len(frames), B):
            h = m(pixel_values=prep(np.stack(frames[i:i + B]), dev, long_side=HW[1]).to(torch.bfloat16)).last_hidden_state[:, 5:].float()
            out.append(h.reshape(len(h), HW[0] // 16, HW[1] // 16, -1).cpu().numpy())
    return np.concatenate(out)


def boot(rows, key, B=2000, seed=0):
    bodies = sorted({r["env"] for r in rows})
    rng, ps, rs = np.random.default_rng(seed), [], []
    by = collections.defaultdict(list)
    for r in rows:
        by[r["env"]].append(r)
    for _ in range(B):
        bb = [by[b] for b in rng.choice(bodies, len(bodies))]
        y = [r for g in bb for r in g if r[key]]
        pos = [r for g in bb for r in g if r["pos"]]
        if y:
            ps.append(sum(r["true"] for r in y) / len(y))
        if pos:
            rs.append(sum(r[key] for r in pos) / len(pos))
    y, pos = [r for r in rows if r[key]], [r for r in rows if r["pos"]]
    q = lambda v: [round(float(np.percentile(v, 5)), 3), round(float(np.percentile(v, 95)), 3)] if v else None
    return {"n": len(rows), "bodies": len(bodies), "yes": len(y), "true_yes": sum(r["true"] for r in y), "precision": round(sum(r["true"] for r in y) / len(y), 3) if y else None, "precision_ci90": q(ps),
            "pos": len(pos), "recall_k": sum(r[key] for r in pos), "recall": round(sum(r[key] for r in pos) / len(pos), 3) if pos else None, "recall_ci90": q(rs), "recall_wilson90": wilson(sum(r[key] for r in pos), len(pos))}


def gate(a):
    from transformers import AutoModel

    from couch.perception.encoder import NAME
    from couch.perception.prototype import Look, Prototype, column, near
    out, t0 = Path(a.out), time.time()
    phrase = next(e["phrase"] for e in json.loads((R41 / "chain.json").read_text())["entities"] if int(e["id"]) == TARGET)
    fr = [json.loads(x) for x in open(out / "frames.jsonl")]
    seeds = [json.loads(x) for x in open(out / "seeds.jsonl")]
    SF = np.load(out / "seed_frames.npz")["frames"]
    PT = np.load(Path(a.cache) / "patches.npy", mmap_mode="r")
    tel = {"l2": Telem(L2), "r41": Telem(R41)}
    m = AutoModel.from_pretrained(NAME, dtype=torch.float32).to(a.dev, torch.bfloat16).eval()
    look = Look(m, a.dev, batch=128)
    film = Film(L2)
    def im(j):
        return image(fr[j], film)
    for f in fr:
        f["axis"] = axis(tel[f["src"]], f["env"], f["t"])
    seedj = {s["j"] for s in seeds if s["src"] == "l2"}
    cand = [(j, b) for j, f in enumerate(fr) if f["src"] == "r41" or held(f["env"], "held") or held(f["env"], "train") for b in f["cand"]]
    cimg = {}
    for j, _ in cand:
        if j not in cimg:
            cimg[j] = im(j)
    desc = look([cimg[j] for j, _ in cand], [b[:4] for _, b in cand])
    print(json.dumps({"candidates": len(cand), "secs": round(time.time() - t0)}), flush=True)
    yes = np.array([s["yes"] for s in seeds])
    sd = look(list(SF), [s["box"] for s in seeds])
    sg = grids(m, a.dev, list(SF))
    trj = [j for j, f in enumerate(fr) if f["src"] == "l2" and held(f["env"], "train")]
    rng = np.random.default_rng(0)
    gmu = np.asarray(PT[np.sort(rng.choice(trj, 1000, replace=False))], np.float32).reshape(-1, PT.shape[-1]).mean(0)
    trc = np.array([fr[j]["src"] == "l2" and held(fr[j]["env"], "train") for j, _ in cand])
    mu = desc[trc].mean(0)
    cols = lambda m_: np.concatenate([column(g, s["box"]) for g, s, k in zip(sg, seeds, m_) if k])
    ctx = np.array([near(b, fr[j]["enemy"], fr[j]["avatar"][0][:4] if fr[j]["avatar"] else None) for j, b in cand])
    truth = np.array([on(fr[j]["axis"], b) for j, b in cand])
    dd = np.array([fr[j]["d"] if fr[j]["d"] is not None else 1e9 for j, _ in cand])
    noseed = np.array([j not in seedj for j, _ in cand])
    res = {}
    for arm, py in (("proto", yes), ("swapped", ~yes)):
        P = Prototype.fit(sd[py], mu, sd[~py], cols(py), cols(~py), gmu, phrase=phrase)
        sc = P.score(desc, ctx)
        tp = trc & noseed & truth & (dd <= NEAR)
        P.thr = float(np.quantile(sc[tp], 1 - RECALL))
        trf = trj[::3]
        def finder(js):
            wins, own = [], []
            for j in js:
                f = fr[j]
                av = f["avatar"][0][:4] if f["avatar"] else None
                for w in P.windows(P.cells(np.asarray(PT[j], np.float32), [b[:4] for b in f["cand"]]), av):
                    wins.append(w)
                    own.append(j)
            img = {j: cimg[j] if j in cimg else im(j) for j in dict.fromkeys(own)}
            s = P.score(look([img[j] for j in own], wins), [near(w, fr[j]["enemy"], fr[j]["avatar"][0][:4] if fr[j]["avatar"] else None) for w, j in zip(wins, own)]) if wins else []
            best = {}
            for w, j, v in zip(wins, own, s):
                if j not in best or v > best[j][0]:
                    best[j] = (float(v), w)
            return best
        bt = finder(trf)
        grid = np.round(np.arange(P.thr, 1.0, STEP), 3)
        def fprec(t):
            acc = [j for j, (v, _) in bt.items() if v >= t]
            return sum(on(fr[j]["axis"], bt[j][1]) for j in acc) / len(acc) if acc else 1.0
        P.fthr = float(next((t for t in grid if fprec(t) >= FPREC), 1.0))
        P.save(out / f"prototype_{arm}.npz")
        r = {"thr": round(P.thr, 4), "fthr": round(P.fthr, 4), "seeds_pos": int(py.sum()), "seeds_neg": int((~py).sum()), "K": len(P.pos), "Kg": 0 if P.grid is None else len(P.grid),
             "train_finder": {"frames": len(trf), "accepted": sum(v >= P.fthr for v, _ in bt.values()), "precision": round(fprec(P.fthr), 3)}}
        rows41 = []
        for i, (j, b) in enumerate(cand):
            f = fr[j]
            if f["src"] != "r41":
                continue
            rows41.append({"env": f["env"], "t": f["t"], "mid": f["mid"], "score": round(float(sc[i]), 4), "ctx": bool(ctx[i]), "yes": bool(sc[i] >= P.thr), "sol": f["sol"], "true": bool(truth[i]),
                           "pos": bool(truth[i] and dd[i] <= NEAR), "pos_any": bool(truth[i]), "pos900": bool(truth[i] and dd[i] <= 900), "d": f["d"], "box": b[:4]})
        for k in ("held", "train"):
            rs = [x for x in rows41 if held(x["env"], k) or (k == "train" and not held(x["env"], "held"))]
            r[f"r41_{k}"] = boot(rs, "yes")
            r[f"r41_{k}_any"] = boot([x | {"pos": x["pos_any"]} for x in rs], "yes")
            r[f"r41_{k}_900"] = boot([x | {"pos": x["pos900"]} for x in rs], "yes")
            r[f"r41_{k}_sol"] = boot(rs, "sol")
        hj = [j for j, f in enumerate(fr) if f["src"] == "l2" and held(f["env"], "held")]
        bh = finder(hj)
        rowsl2 = []
        for i, (j, b) in enumerate(cand):
            f = fr[j]
            if f["src"] == "l2" and held(f["env"], "held"):
                rowsl2.append({"env": f["env"], "t": f["t"], "kind": "det", "score": round(float(sc[i]), 4), "yes": bool(sc[i] >= P.thr), "true": bool(truth[i]), "pos": bool(truth[i] and dd[i] <= NEAR), "d": f["d"], "box": b[:4]})
        for j in hj:
            f = fr[j]
            v, w = bh.get(j, (-9.0, None))
            if w is not None:
                rowsl2.append({"env": f["env"], "t": f["t"], "kind": "finder", "score": round(v, 4), "yes": bool(v >= P.fthr), "true": bool(on(f["axis"], w)), "pos": False, "d": f["d"], "box": [round(x, 1) for x in w]})
        r["l2_held"] = boot(rowsl2, "yes")
        r["l2_held_det"] = boot([x for x in rowsl2 if x["kind"] == "det"], "yes")
        popn = []
        for j in hj:
            f = fr[j]
            if f["d"] <= NEAR and visible(f["axis"]) and not any(on(f["axis"], b) for b in f["cand"]):
                v, w = bh.get(j, (-9.0, None))
                popn.append({"env": f["env"], "pos": True, "found": bool(w is not None and v >= P.fthr and on(f["axis"], w)), "true": True})
        r["l2_held_finder_recall"] = boot(popn, "found")
        trows = [{"env": fr[j]["env"], "yes": bool(sc[i] >= P.thr), "true": bool(truth[i]), "pos": bool(truth[i] and dd[i] <= NEAR)} for i, (j, b) in enumerate(cand) if trc[i] and noseed[i]]
        r["l2_train_det"] = boot(trows, "yes")
        res[arm] = r
        (out / f"rows_{arm}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows41 + rowsl2))
        print(json.dumps({arm: {k: (v if not isinstance(v, dict) or "precision" not in v else {kk: v.get(kk) for kk in ("n", "yes", "precision", "precision_ci90", "pos", "recall", "recall_ci90")}) for k, v in r.items()}}), flush=True)
    p = res["proto"]
    ok = lambda x: x["precision"] is not None and x["precision"] >= 0.9 and (x["recall"] or 0) >= 0.5
    res["pass"] = bool(ok(p["r41_held"]) and ok(p["l2_held"]))
    res["secs"] = round(time.time() - t0)
    (out / "result.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({"pass": res["pass"], "secs": res["secs"]}), flush=True)


def clean(f, b):
    from couch.agent.loop import marked
    r = cv2.dilate((marked(np.zeros_like(f), b) == (255, 0, 255)).all(-1).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    m = r & (f == (255, 0, 255)).all(-1)
    return cv2.inpaint(np.ascontiguousarray(f), m.astype(np.uint8), 3, cv2.INPAINT_TELEA), int(m.sum()), int((f == (255, 0, 255)).all(-1).sum())


def roster(src):
    ch = json.loads((src / "chain.json").read_text())
    ents = {int(e["id"]): e for e in ch["entities"]}
    pid = int(ch["practice"]["entity"])
    ph = ents[pid]["phrase"]
    return pid, ph, {k for k, e in ents.items() if k != pid and e.get("kind") != "avatar" and e["phrase"].lower() in ph.lower()}, next(k for k, e in ents.items() if e.get("kind") == "avatar")


def scene(E, t, i, cids, av):
    e = E[t, i]
    en = [[float(e[k][f]) for f in ("x", "y", "w", "h", "conf")] for k in range(SLOTS) if int(e[k]["id"]) in cids and e[k]["vis"] > 0.5 and e[k]["w"] > 0]
    a = next(([float(e[k][f]) for f in "xywh"] for k in range(SLOTS) if int(e[k]["id"]) == av and e[k]["vis"] > 0.5 and e[k]["w"] > 0), None)
    return en, a


def solsays(r):
    from couch.agent.loop import identity
    a = r.get("answer")
    if not isinstance(a, dict) or "marked" not in a:
        return None
    if r.get("identity") is True or (r["ask"] == "attempt" and identity(a, r["box0"], r["hw"])):
        return 1
    return 0 if a.get("marked") is False or a.get("target_visible") is False else None


def choose(sc, y, want=0.95):
    sc, y = np.asarray(sc, float), np.asarray(y, bool)
    if not len(sc) or not y.any():
        return None, "none"
    for t in np.unique(sc):
        if y[sc >= t].mean() >= want:
            return float(t), "precision"
    f1 = lambda t: 2 * (y & (sc >= t)).sum() / ((sc >= t).sum() + y.sum())
    return float(max(np.unique(sc), key=f1)), "f1"


def pr(yes, truth):
    yes, truth = np.asarray(yes, bool), np.asarray(truth, bool)
    k, n, m = int((yes & truth).sum()), int(yes.sum()), int(truth.sum())
    return {"n": len(yes), "yes": n, "true_yes": k, "precision": round(k / n, 3) if n else None, "precision_ci90": wilson(k, n), "pos": m, "recall": round(k / m, 3) if m else None, "recall_ci90": wilson(k, m)}


def onto(pts, b, deep):
    p = max(PAD, 0.3 * max(b[2], b[3]))
    return any(0 < z <= deep and abs(x - b[0]) <= b[2] / 2 + p and abs(y - b[1]) <= b[3] / 2 + p for x, y, z in pts)


def inbox(w, b):
    p = max(PAD, 0.3 * max(b[2], b[3]))
    return bool(abs(w[0] - b[0]) <= b[2] / 2 + p and abs(w[1] - b[1]) <= b[3] / 2 + p)


def finder(P, look, f, en, av):
    from couch.perception.prototype import near
    g = grids(look.m, look.dev, [f])[0]
    ws = P.windows(P.cells(g), av)
    if not ws:
        return None, None
    v = P.score(look([f] * len(ws), ws), [near(w, en, av) for w in ws])
    k = int(np.argmax(v))
    return float(v[k]), [round(float(x), 1) for x in ws[k]]


def own(a):
    from transformers import AutoModel

    from couch.agent.loop import quads
    from couch.perception.encoder import NAME
    from couch.perception.prototype import Look, Prototype, column, near
    src, out, t0 = Path(a.src), Path(a.out), time.time()
    out.mkdir(parents=True, exist_ok=True)
    pid, phrase, cids, av = roster(src)
    film = Film(src)
    n = max(film.files) + 1
    E = np.memmap(src / "entities.bin", REC, "r").reshape(-1, n, SLOTS)
    rows = []
    for r in map(json.loads, open(src / "events.jsonl")):
        if r["kind"] != "attempt" or r.get("entity") != pid or solsays(r) is None:
            continue
        z = np.load(src / "loop" / "shots" / (r["mid"].replace(":", "_") + ".npz"))
        f, hit, px = clean(z["frames"][r["mark"] - 1], r["box0"])
        t = int(z["ticks"][r["mark"] - 1])
        rows.append({"mid": r["mid"], "env": r["env"], "t": t, "box": r["box0"], "y": solsays(r), "ask": r["ask"], "held": held(r["env"], "held"), "live": r.get("proto"), "hit": hit, "px": px,
                     "answer": r["answer"], "f": f, "ctx": scene(E, t, r["env"], cids, av)})
    print(json.dumps({"rows": len(rows), "pos": sum(r["y"] for r in rows), "magenta_found": sum(r["hit"] for r in rows), "rect_px": sum(r["px"] for r in rows)}), flush=True)
    np.savez_compressed(out / "rows_frames.npz", frames=np.stack([r["f"] for r in rows]))
    seen = collections.defaultdict(set)
    for x in open(src / "loop" / "log.jsonl"):
        if '"proto"' in x:
            q = json.loads(x)
            T = int(round(q["tick"] / 10) * 10)
            if not held(q["env"], "held") and abs(T - q["tick"]) <= 5:
                seen[q["env"]].add(T)
    rng = np.random.default_rng(0)
    frames = sorted((i, int(T)) for i in seen for T in rng.choice(sorted(seen[i]), min(len(seen[i]), a.per), replace=False))
    bg, bgb = [], []
    for i, T in frames:
        im, ft = film.get(i, T)
        if im is None or ft != T:
            continue
        e = E[T, i]
        bs = [[float(e[k][f]) for f in "xywh"] for k in range(SLOTS) if int(e[k]["id"]) == pid and e[k]["vis"] > 0.5 and e[k]["w"] > 0 and e[k]["h"] > 0]
        if bs:
            bg.append((i, T, im))
            bgb += [(len(bg) - 1, b) for b in bs]
    m = AutoModel.from_pretrained(NAME, dtype=torch.float32).to(a.dev, torch.bfloat16).eval()
    look = Look(m, a.dev, batch=128)
    mu = look([bg[j][2] for j, _ in bgb], [b for _, b in bgb]).mean(0)
    gmu = np.concatenate([grids(m, a.dev, [x[2] for x in bg[k:k + 256]]).reshape(-1, 768) for k in range(0, len(bg), 256)]).mean(0)
    print(json.dumps({"centering_frames": len(bg), "centering_boxes": len(bgb), "bodies": len({i for i, _, _ in bg}), "secs": round(time.time() - t0)}), flush=True)
    desc = look([r["f"] for r in rows], [r["box"] for r in rows])
    g = grids(m, a.dev, [r["f"] for r in rows])
    ctx = np.array([near(r["box"], r["ctx"][0], r["ctx"][1]) for r in rows])
    y, ho = np.array([r["y"] for r in rows], bool), np.array([r["held"] for r in rows], bool)
    res, protos = {}, {}
    for arm, lab in (("proto", y), ("swapped", ~y)):
        tr = ~ho
        cols = lambda k: np.concatenate([column(g[j], rows[j]["box"]) for j in np.flatnonzero(tr & k)]) if (tr & k).any() else ()
        P = Prototype.fit(desc[tr & lab], mu, desc[tr & ~lab], cols(lab), cols(~lab), gmu, phrase=phrase)
        sc = P.score(desc, ctx)
        P.thr, how = choose(sc[ho], lab[ho])
        best = []
        for j in np.flatnonzero(ho):
            r = rows[j]
            v, w = finder(P, look, r["f"], *r["ctx"])
            if w is None:
                continue
            q = r["answer"].get("quadrant")
            sol = inbox(w, r["box"]) if lab[j] else False if not r["answer"].get("target_visible") or q in ("none", None) or q not in quads(w[:2] + [1, 1], r["f"].shape[:2]) else None
            if sol is not None:
                best.append((v, bool(sol), r["mid"], w))
        P.fthr, fhow = choose([b[0] for b in best], [b[1] for b in best]) if best else (None, "none")
        P.fthr, P.thr = 1.0 if P.fthr is None else P.fthr, 1.0 if P.thr is None else P.thr
        protos[arm] = P
        res[arm] = {"thr": round(P.thr, 4), "thr_rule": how, "fthr": round(P.fthr, 4), "fthr_rule": fhow, "K": len(P.pos), "Kneg": 0 if P.neg is None else len(P.neg), "Kg": 0 if P.grid is None else len(P.grid),
                    "held_sol": pr(sc[ho] >= P.thr, lab[ho]), "train_sol_in_sample": pr(sc[~ho] >= P.thr, lab[~ho]),
                    "finder_held_sol": {"frames": int(ho.sum()), "proposing": len(best), "rows": best, **pr([b[0] >= P.fthr for b in best], [b[1] for b in best])}, "scores": [round(float(x), 4) for x in sc]}
    P = protos["proto"]
    P.save(out / "prototype.npz")
    protos["swapped"].save(out / "prototype_swapped.npz")
    side = {"source_run": str(src), "chain": str(src / "chain.json"), "entity": pid, "phrase": phrase, "commit": a.commit, "built": time.strftime("%F %T"),
            "rule": "positives: kind attempt rows of the practice entity with identity true (identify looks) or loop.identity(answer, box0, hw) true (attempt looks); negatives: answer marked false or target_visible false; "
                    "the marked frame with the drawn magenta box inpainted; fit on bodies env%6 != 5; thr and fthr = smallest score with held-out (env%6 == 5) Sol-label precision >= 0.95, else best F1; "
                    "no telemetry, no placed starts, nothing from runs/s4 or an older prototype",
            "centering": {"frames": len(bg), "boxes": len(bgb), "per_body": a.per, "from": "episode frames (every 10 ticks) of train bodies within 5 ticks of a loop proto score row (in course); every target-class detector box in them"},
            "counts": {"pos_train": int((y & ~ho).sum()), "neg_train": int((~y & ~ho).sum()), "pos_held": int((y & ho).sum()), "neg_held": int((~y & ho).sum()),
                       "pos_identify": sum(r["y"] == 1 and r["ask"] == "identify" for r in rows), "pos_attempt": sum(r["y"] == 1 and r["ask"] == "attempt" for r in rows)},
            "rows": [{k: r[k] for k in ("mid", "env", "t", "box", "y", "ask", "held")} for r in rows], "thr": P.thr, "thr_rule": res["proto"]["thr_rule"], "fthr": P.fthr, "fthr_rule": res["proto"]["fthr_rule"]}
    (out / "prototype.json").write_text(json.dumps(side, indent=1))
    print(json.dumps({k: {kk: v[kk] for kk in ("thr", "thr_rule", "fthr", "fthr_rule", "held_sol", "finder_held_sol")} for k, v in res.items()}), flush=True)
    tel = Telem(src)
    old = Prototype.load(a.old)
    s42 = old.score(desc, ctx)
    truth = {d: np.array([onto(axis(tel, r["env"], r["t"]), r["box"], dd) for r in rows]) for d, dd in (("strict", DEEP2), ("uncapped", 1e9))}
    ev = {"rows": [{k: r[k] for k in ("mid", "env", "t", "box", "y", "ask", "held", "live")} | {"new": res["proto"]["scores"][j], "swapped": res["swapped"]["scores"][j], "old": round(float(s42[j]), 4),
                                                                                              "strict": bool(truth["strict"][j]), "uncapped": bool(truth["uncapped"][j])} for j, r in enumerate(rows)]}
    for d in truth:
        for part, msk in (("held", ho), ("all_in_sample", np.ones(len(rows), bool))):
            ev[f"{part}_{d}"] = {"new": pr(np.array(res["proto"]["scores"])[msk] >= P.thr, truth[d][msk]), "run42": pr(s42[msk] >= old.thr, truth[d][msk]),
                                "swapped": pr(np.array(res["swapped"]["scores"])[msk] >= protos["swapped"].thr, truth[d][msk]), "sol": pr(y[msk], truth[d][msk])}
    lv = []
    for x in open(src / "loop" / "log.jsonl"):
        if '"proto"' in x:
            q = json.loads(x)
            if q["env"] in film.files and rng.random() < 0.05:
                im, ft = film.get(q["env"], q["tick"])
                if ft == q["tick"]:
                    lv.append((q, im))
    lv = [lv[j] for j in rng.choice(len(lv), min(len(lv), 400), replace=False)] if lv else []
    if lv:
        v = old.score(look([im for _, im in lv], [q["box"] for q, _ in lv]), [near(q["box"], *scene(E, q["tick"], q["env"], cids, av)) for q, _ in lv])
        u = np.array([q["score"] for q, _ in lv])
        ev["old_rescored_vs_live_log"] = {"n": len(lv), "bodies": len({q["env"] for q, _ in lv}), "pearson": round(float(np.corrcoef(u, v)[0, 1]), 3), "mean_abs": round(float(np.abs(u - v).mean()), 4),
                                         "same_side_of_thr": round(float(((u >= old.thr) == (v >= old.thr)).mean()), 3)}
    res["eval"], res["secs"] = ev, round(time.time() - t0)
    (out / "result43.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: v for k, v in ev.items() if k != "rows"}), flush=True)


def check(a):
    from transformers import AutoModel

    from couch.agent.loop import MINBOX
    from couch.agent.s2 import S2
    from couch.perception.encoder import NAME
    from couch.perception.prototype import Look, Prototype, near
    src, out = Path(a.src), Path(a.out)
    pid, phrase, cids, av = roster(src)
    film, tel = Film(src), Telem(src)
    n = max(film.files) + 1
    E = np.memmap(src / "entities.bin", REC, "r").reshape(-1, n, SLOTS)
    used = collections.defaultdict(list)
    for r in json.loads((out / "prototype.json").read_text())["rows"]:
        used[r["env"]].append(r["t"])
    T = min(len(E), len(tel.lev))
    pool = []
    for i in range(n):
        for t in range(0, T, 10):
            if tel.lev[t, i] != LEVEL or np.hypot(tel.pos[t, i, 0] - POST[0], tel.pos[t, i, 2] - POST[1]) > NEAR or any(abs(t - u) <= 10 for u in used[i]):
                continue
            e = E[t, i]
            for k in range(SLOTS):
                if int(e[k]["id"]) == pid and e[k]["vis"] > 0.5 and e[k]["w"] >= MINBOX[0] and e[k]["h"] >= MINBOX[1]:
                    pool.append({"env": i, "t": t, "box": [round(float(e[k][f]), 1) for f in "xywh"]})
    ims = {}
    for q in pool:
        if (q["env"], q["t"]) not in ims:
            im, ft = film.get(q["env"], q["t"])
            ims[(q["env"], q["t"])] = im if ft == q["t"] else None
    pool = [q for q in pool if ims[(q["env"], q["t"])] is not None]
    m = AutoModel.from_pretrained(NAME, dtype=torch.float32).to(a.dev, torch.bfloat16).eval()
    P, old, sw = Prototype.load(out / "prototype.npz"), Prototype.load(a.old), Prototype.load(out / "prototype_swapped.npz")
    desc = Look(m, a.dev, batch=128)([ims[(q["env"], q["t"])] for q in pool], [q["box"] for q in pool])
    ctx = np.array([near(q["box"], *scene(E, q["t"], q["env"], cids, av)) for q in pool])
    for name, X in (("new", P), ("old", old), ("swapped", sw)):
        for q, v in zip(pool, X.score(desc, ctx)):
            q[name] = round(float(v), 4)
    print(json.dumps({"pool": len(pool), "bodies": len({q["env"] for q in pool}), "frames": len({(q["env"], q["t"]) for q in pool})}), flush=True)
    rng = np.random.default_rng(1)
    edges = np.quantile([q["new"] for q in pool], [0.25, 0.5, 0.75])
    pick = []
    for b in range(4):
        by = collections.defaultdict(list)
        for q in pool:
            if np.searchsorted(edges, q["new"]) == b:
                by[q["env"]].append(q)
        for v in by.values():
            rng.shuffle(v)
        got, last = [], collections.defaultdict(list)
        while len(got) < a.k // 4 and any(by.values()):
            for e in sorted(by, key=lambda e: rng.random()):
                while by[e]:
                    q = by[e].pop()
                    if all(abs(q["t"] - u) >= 30 for u in last[e]):
                        got.append(q | {"bin": b})
                        last[e].append(q["t"])
                        break
                if len(got) >= a.k // 4:
                    break
        pick += got
    s2 = S2(model=a.model, effort="low", instructions="Answer only with the requested JSON.", base=LUNA_BASE, workers=6, limit=6, timeout=90.0, max_weekly=60, log=str(out / "check_s2.jsonl"))
    print(json.dumps({"asks": len(pick), "weekly_before": s2.meter()}), flush=True)
    futs = [s2.ask(SEED.format(phrase=phrase), [boxed(ims[(q["env"], q["t"])], q["box"])], schema=SSCH, key=f"check:{q['env']}:{q['t']}", timeout=90.0) for q in pick]
    for q, f in zip(pick, futs):
        try:
            q["answer"] = f.result(300)
        except Exception as x:
            q["answer"] = {"error": str(x)[:200]}
        q["sol"] = bool(isinstance(q["answer"], dict) and q["answer"].get("visible") and q["answer"].get("yes"))
        q["failed"] = not isinstance(q["answer"], dict) or "yes" not in q["answer"]
        pts = axis(tel, q["env"], q["t"])
        q["strict"], q["uncapped"], q["held"] = onto(pts, q["box"], DEEP2), onto(pts, q["box"], 1e9), held(q["env"], "held")
    print(json.dumps({"weekly_after": s2.meter()}), flush=True)
    s2.close()
    ok = [q for q in pick if not q["failed"]]
    res = {"pool": len(pool), "asked": len(pick), "answered": len(ok), "sol_yes": sum(q["sol"] for q in ok), "bins": [round(float(x), 4) for x in edges], "bodies": len({q["env"] for q in ok}), "held_bodies_rows": sum(q["held"] for q in ok)}
    for name, X in (("new", P), ("old", old), ("swapped", sw)):
        res[name] = {"thr": round(X.thr, 4), "vs_sol": pr([q[name] >= X.thr for q in ok], [q["sol"] for q in ok]), "vs_strict": pr([q[name] >= X.thr for q in ok], [q["strict"] for q in ok]),
                     "vs_uncapped": pr([q[name] >= X.thr for q in ok], [q["uncapped"] for q in ok])}
    res["sol_vs_strict"] = pr([q["sol"] for q in ok], [q["strict"] for q in ok])
    res["sol_vs_uncapped"] = pr([q["sol"] for q in ok], [q["uncapped"] for q in ok])
    (out / "check_rows.jsonl").write_text("".join(json.dumps(q) + "\n" for q in pick))
    np.savez_compressed(out / "check_frames.npz", frames=np.stack([boxed(ims[(q["env"], q["t"])], q["box"]) for q in pick]))
    (out / "check43.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res), flush=True)


def main():
    ap = argparse.ArgumentParser(description="prototype identity gate: Sol-confirmed seed views -> DINOv3 prototypes -> identity check + finder; telemetry scores only")
    ap.add_argument("mode", choices=("cands", "feats", "seed", "gate", "own", "check"))
    ap.add_argument("--out", default="runs/s5/loop/proto")
    ap.add_argument("--cache", default="runs/s5/loop/proto")
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--dev", default="cuda:0")
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--model", default="gpt-6.1-sol")
    ap.add_argument("--tracks", default="runs/s5/loop/gate42/rows.jsonl")
    ap.add_argument("--src", default="runs/s5/loop/run42/run")
    ap.add_argument("--old", default="runs/s5/loop/run42/prototype.npz")
    ap.add_argument("--per", type=int, default=60)
    ap.add_argument("--k", type=int, default=60)
    ap.add_argument("--commit", default="")
    a = ap.parse_args()
    {"cands": cands, "feats": feats, "seed": seed, "gate": gate, "own": own, "check": check}[a.mode](a)


if __name__ == "__main__":
    main()
