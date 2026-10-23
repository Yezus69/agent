import argparse
import collections
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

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


def main():
    ap = argparse.ArgumentParser(description="prototype identity gate: Sol-confirmed seed views -> DINOv3 prototypes -> identity check + finder; telemetry scores only")
    ap.add_argument("mode", choices=("cands", "feats", "seed", "gate"))
    ap.add_argument("--out", default="runs/s5/loop/proto")
    ap.add_argument("--cache", default="runs/s5/loop/proto")
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--dev", default="cuda:0")
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--model", default="gpt-6.1-sol")
    ap.add_argument("--tracks", default="runs/s5/loop/gate42/rows.jsonl")
    a = ap.parse_args()
    {"cands": cands, "feats": feats, "seed": seed, "gate": gate}[a.mode](a)


if __name__ == "__main__":
    main()
