import collections
import glob
import heapq
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from couch.agent.map import Map, view

LOOP = Path("/home/yezus/agent/runs/s5/loop")
OUT = Path("/home/yezus/agent/runs/s5/map")
B = 64


def frames(run, b):
    seen = set()
    for f in sorted(glob.glob(str(run / "episodes" / f"e{b:02d}_*.npz"))) + [str(run / "now" / f"e{b:02d}.npz")]:
        if not Path(f).exists():
            continue
        z = np.load(f)
        ticks, off, jpg = z["tick"], z["off"], z["jpg"]
        for k in range(len(ticks)):
            t = int(ticks[k])
            if t not in seen:
                seen.add(t)
                yield t, jpg[off[k]:off[k + 1]]


def signals(run):
    rows = []
    for l in open(run / "events.jsonl"):
        r = json.loads(l)
        if r["kind"] in ("entry", "death", "fade"):
            rows.append((r["env"], r["tick"], {"entry": "entry", "death": "death", "fade": "exit"}[r["kind"]]))
    for l in open(run / "chain.jsonl"):
        r = json.loads(l)
        if r["kind"] in ("enter", "leave") and r["env"] >= 0:
            rows.append((r["env"], r["tick"], "entry" if r["kind"] == "enter" else "exit"))
    out = collections.defaultdict(list)
    for b, t, k in sorted(set(rows)):
        out[b].append((t, k))
    return out


def telem(run):
    lv, ps = [], []
    for f in sorted(glob.glob(str(run / "telem" / "t*.npz"))):
        z = np.load(f)
        lv.append(z["level"])
        ps.append(z["pos"])
    return np.concatenate(lv), np.concatenate(ps)


def load(name, dev):
    run, d = LOOP / name / "run", OUT / f"feat_{name}"
    body, tick = np.load(d / "body.npy").astype(np.int64), np.load(d / "tick.npy").astype(np.int64)
    o = np.lexsort((body, tick))
    body, tick = body[o], tick[o]
    cls, grid = np.load(d / "cls.npy", mmap_mode="r"), np.load(d / "grid.npy", mmap_mode="r")
    x = torch.empty(len(o), cls.shape[1] + grid.shape[1] * grid.shape[2], dtype=torch.half, device=dev)
    for s in range(0, len(o), 1 << 14):
        k = o[s:s + (1 << 14)]
        x[s:s + len(k)] = view(torch.from_numpy(cls[k]).to(dev), torch.from_numpy(grid[k]).to(dev))
    sig = signals(run)
    level, why, seg = np.empty(len(body), object), np.empty(len(body), object), np.zeros(len(body), np.int64)
    for b in np.unique(body):
        m = np.flatnonzero(body == b)
        ev, j, lv, s = sig.get(int(b), []), 0, "out", int(b) * 1000
        for i in m:
            w = None
            while j < len(ev) and ev[j][0] <= tick[i]:
                w = ev[j][1]
                lv = "in" if w == "entry" else "out"
                j += 1
            if w is not None:
                s += 1
            level[i], why[i], seg[i] = lv, w, s
    tl, tp = telem(run)
    k = np.clip(tick, 0, len(tl) - 1)
    return dict(name=name, body=body, tick=tick, x=x, level=level, why=why, seg=seg, tlevel=tl[k, body], pos=tp[k, body])


def walk(m, D, grow, rec=None, amnesic=False):
    body, tick, x, level, why = D["body"], D["tick"], D["x"], D["level"], D["why"]
    cut = np.flatnonzero(np.diff(tick)) + 1
    t0 = time.time()
    for n, (a, b) in enumerate(zip(np.r_[0, cut], np.r_[cut, len(tick)])):
        for i in range(a, b):
            if why[i] is not None:
                m.reset(int(body[i]), int(tick[i]), why[i], grow)
        if amnesic:
            m.belief = {}
        out = m.step(body[a:b], tick[a:b], x[a:b], list(level[a:b]), grow)
        if rec is not None:
            for i, h in zip(range(a, b), out):
                rec[i] = (h[:3], m.conf.get(int(body[i]), 0.0))
        if n % 500 == 0:
            print(D["name"], "grow" if grow else "frozen", n, len(cut), len(m.lv), f"{time.time() - t0:.0f}s", flush=True)


def build(D, out):
    m, name = Map(D["x"].device), D["name"]
    for L in ("in", "out"):
        k = np.flatnonzero(D["level"] == L)
        m.calibrate(L, D["x"][k], D["body"][k], D["tick"][k], D["seg"][k])
    m.prov["sources"].append(dict(run=str(LOOP / name / "run"), frames=int(len(D["body"])), bodies=int(len(np.unique(D["body"]))), ticks=[int(D["tick"].min()), int(D["tick"].max())],
                                  levels={L: int((D["level"] == L).sum()) for L in ("in", "out")}, continuity="events.jsonl entry/death/fade + chain.jsonl enter/leave"))
    walk(m, D, True)
    for L in ("in", "out"):
        m.refit(L)
    m.save(out)
    return m


NEAR, FAR, GAP = 300.0, 600.0, 100
TH = (None, 0.5, 0.7, 0.9, 0.95, 0.99, 0.999)


def places(m, D):
    key = D["tick"] * 64 + D["body"]
    pos, lv, spread = np.full((len(m.lv), 3), np.nan), np.full(len(m.lv), -1), np.full((len(m.lv), 2), np.nan)
    for n, mem in enumerate(m.mem):
        if not mem:
            continue
        k = np.searchsorted(key, [t * 64 + b for b, t in mem])
        l = D["tlevel"][k]
        v, c = np.unique(l, return_counts=True)
        lv[n] = v[np.argmax(c)]
        pos[n] = np.median(D["pos"][k[l == lv[n]]], 0)
        d = np.where(l == lv[n], np.linalg.norm(D["pos"][k] - pos[n], axis=1), np.inf)
        spread[n] = np.median(d), np.quantile(d, 0.9)
    return pos, lv, spread


def localise(m, D, amnesic=False):
    m.belief, m.conf, m.prev, m.at, m.fresh = {}, {}, {}, {}, {}
    rec = [None] * len(D["body"])
    walk(m, D, False, rec, amnesic)
    return np.array([h[0][0] if isinstance(h[0][0], int) else -1 for h, _ in rec]), np.array([c if isinstance(h[0][0], int) else 0.0 for h, c in rec])


def dist(D, pos, lv, top):
    d, k = np.full(len(top), np.inf), top >= 0
    d[k] = np.where(D["tlevel"][k] == lv[top[k]], np.linalg.norm(D["pos"][k] - pos[top[k]], axis=1), np.inf)
    return d


def boot(bodies, f, reps=300, seed=0):
    rng, u = np.random.default_rng(seed), np.unique(bodies)
    v = [x for x in (f(rng.choice(u, len(u))) for _ in range(reps)) if x == x]
    return [float(np.quantile(v, 0.05)), float(np.quantile(v, 0.95))] if v else [float("nan")] * 2


def visits(D, pos, lv, loc, near, sample):
    out = []
    for b in np.unique(D["body"]):
        f = np.flatnonzero(D["body"] == b)
        tk, P, L = D["tick"][f], D["pos"][f], D["tlevel"][f]
        hit = np.zeros((len(f) + 1, len(sample)), np.int32)
        k = loc[f] >= 0
        hit[1:][k] = near[loc[f][k]]
        cs = np.cumsum(hit, 0)
        for c in range(0, len(sample), 512):
            nn = sample[c:c + 512]
            w = (np.linalg.norm(P[:, None] - pos[nn][None], axis=2) < NEAR) & (L[:, None] == lv[nn][None])
            for j, n in enumerate(nn, c):
                ix = np.flatnonzero(w[:, j - c])
                if not len(ix):
                    continue
                br = np.flatnonzero(np.diff(tk[ix]) >= GAP)
                for s0, s1 in zip(np.r_[0, br + 1], np.r_[br, len(ix) - 1]):
                    a, e = ix[s0], ix[s1]
                    got = cs[e + 1, j] - cs[a, j] > 0
                    dl = int(tk[a + int(np.argmax(hit[a + 1:e + 2, j] > 0))] - tk[a]) if got else -1
                    out.append((int(b), int(n), bool(got), dl, D["level"][f[a]]))
    return out


def stays(D, top):
    out = collections.defaultdict(list)
    for b in np.unique(D["body"]):
        last = None
        for i in np.flatnonzero(D["body"] == b):
            if top[i] >= 0 and (top[i], D["seg"][i]) != last:
                out[(int(b), int(D["seg"][i]))].append((int(top[i]), int(D["tick"][i])))
                last = (top[i], D["seg"][i])
    return out


def rank(a):
    _, inv, cnt = np.unique(a, return_inverse=True, return_counts=True)
    return (np.cumsum(cnt) - (cnt - 1) / 2)[inv]


def spearman(a, b):
    return float(np.corrcoef(rank(np.asarray(a)), rank(np.asarray(b)))[0, 1]) if len(a) > 2 else float("nan")


def paths(m, st, cap=20000, seed=0):
    occ = collections.defaultdict(list)
    for (b, _), ss in st.items():
        for i, (a, ta) in enumerate(ss):
            seen = {a}
            for n, tn in ss[i + 1:]:
                if n not in seen:
                    seen.add(n)
                    occ[(a, n)].append((b, tn - ta))
    keys = list(occ)
    if len(keys) > cap:
        keys = [keys[i] for i in np.random.default_rng(seed).choice(len(keys), cap, replace=False)]
    src = collections.defaultdict(list)
    for a, n in keys:
        src[a].append(n)
    g, est = m.out_edges(), {}
    for a, ns in src.items():
        dd, q = {a: 0.0}, [(0.0, a)]
        while q:
            d, u = heapq.heappop(q)
            if d > dd[u]:
                continue
            for v, w in g.get(u, ()):
                if d + w < dd.get(v, float("inf")):
                    dd[v] = d + w
                    heapq.heappush(q, (d + w, v))
        est.update({(a, n): dd[n] for n in ns if n in dd})
    return [(k, est[k], occ[k]) for k in keys if k in est], len(occ), len(keys)


def rates(TE, top, p, pos, lv, near, th, bh, sample):
    loc = top.copy() if th is None else np.where(p >= th, top, -1)
    d, b, lk = np.where(loc >= 0, dist(TE, pos, lv, top), np.inf), TE["body"], loc >= 0
    o = np.lexsort((TE["tick"], b))
    ev = np.zeros(len(loc), bool)
    lo, bo, so = loc[o], b[o], TE["seg"][o]
    ev[o] = (lo >= 0) & ~np.r_[False, (lo[1:] == lo[:-1]) & (bo[1:] == bo[:-1]) & (so[1:] == so[:-1])]
    prec = lambda w: lambda bs: (lambda z: ((d < NEAR) & z).sum() / max(1, z.sum()))(w & np.isin(b, bs))
    V = visits(TE, pos, lv, loc, near, sample)
    vb, vg = np.array([v[0] for v in V]), np.array([v[2] for v in V])
    vr = lambda bs: (lambda z: vg[z].mean() if z.any() else float("nan"))(np.isin(vb, bs))
    dl = [v[3] for v in V if v[2]]
    lvl = TE["level"]
    return dict(th="MAP" if th is None else th, localised=float(lk.mean()),
                frame_precision=float(prec(lk)(np.unique(b))), frame_precision_ci90=boot(b, prec(lk)), frames_localised=int(lk.sum()), frames_false=int((lk & (d > FAR)).sum()),
                event_precision=float(prec(ev)(np.unique(b))), event_precision_ci90=boot(b, prec(ev)), events=int(ev.sum()),
                false_events=int((ev & (d > FAR)).sum()), false_per_body_hour=float((ev & (d > FAR)).sum() / bh),
                visit_recall=float(vg.mean()) if len(vg) else float("nan"), visit_recall_ci90=boot(vb, vr) if len(vg) else None, visits=len(V), visit_bodies=int(len(np.unique(vb))),
                delay_ticks_median=float(np.median(dl)) if dl else float("nan"), delay_ticks_p90=float(np.quantile(dl, 0.9)) if dl else float("nan"),
                by_level={L: dict(visit_recall=float(np.mean([v[2] for v in V if v[4] == L])) if any(v[4] == L for v in V) else float("nan"), visits=sum(v[4] == L for v in V),
                                  frame_precision=float(((d < NEAR) & lk & (lvl == L)).sum() / max(1, (lk & (lvl == L)).sum())),
                                  unlocalised=float((~lk & (lvl == L)).sum() / max(1, (lvl == L).sum())), frames=int((lvl == L).sum())) for L in ("in", "out")})


def evaluate(m, TR, TE, tag, shuffle=False, sweep=TH, loc=None, amnesic=False):
    pos, lv, spread = places(m, TR)
    if shuffle:
        rng = np.random.default_rng(1)
        for L in m.A:
            m.A[L][:m.n[L]] = m.A[L][torch.from_numpy(rng.permutation(m.n[L])).to(m.A[L].device)]
    top, p = loc or localise(m, TE, amnesic)
    ok = np.isfinite(pos[:, 0])
    sample = np.sort(np.random.default_rng(3).permutation(np.flatnonzero(ok))[:3000])
    near = np.concatenate([(np.linalg.norm(pos[c:c + 4096, None] - pos[sample][None], axis=2) < NEAR) & (lv[c:c + 4096, None] == lv[sample][None]) for c in range(0, len(pos), 4096)])
    bh = len(TE["body"]) * 10 / 36000
    R = dict(tag=tag, train=TR["name"], test=TE["name"], nodes=len(m.lv), nodes_by_level=dict(m.n), frames=int(len(top)), bodies=int(len(np.unique(TE["body"]))), body_hours=bh)
    rng, base = np.random.default_rng(2), {}
    for L in ("in", "out"):
        k = np.flatnonzero(TE["level"] == L)
        if len(k) and m.n.get(L):
            kk = rng.choice(k, min(20000, len(k)))
            nn = np.array(m.rows[L])[rng.integers(0, m.n[L], len(kk))]
            base[L] = float(((TE["tlevel"][kk] == lv[nn]) & (np.linalg.norm(TE["pos"][kk] - pos[nn], axis=1) < NEAR)).mean())
    R["chance_frame_precision"] = base
    R["sweep"] = []
    R["visit_node_sample"] = int(len(sample))
    for th in sweep:
        R["sweep"].append(rates(TE, top, p, pos, lv, near, th, bh, sample))
        print(tag, {k: R["sweep"][-1][k] for k in ("th", "localised", "frame_precision", "event_precision", "visit_recall", "false_per_body_hour", "visits")}, flush=True)
    d, per = dist(TE, pos, lv, top), collections.defaultdict(list)
    for i in np.flatnonzero(top >= 0):
        per[int(top[i])].append(d[i])
    pur = [(n, float(np.median(v)), float(np.quantile(v, 0.9)), len(v)) for n, v in per.items()]
    for mn in (1, 5):
        q = [x for x in pur if x[3] >= mn]
        R[f"heldout_purity_min{mn}"] = dict(nodes=len(q), median_of_median=float(np.median([x[1] for x in q])) if q else None, median_of_p90=float(np.median([x[2] for x in q])) if q else None,
                                            merged_share=float(np.mean([x[2] > FAR for x in q])) if q else None, merged_frames_share=float(sum(x[3] for x in q if x[2] > FAR) / max(1, sum(x[3] for x in q))))
    multi = np.array([len(mm) > 1 for mm in m.mem]) & np.isfinite(spread[:, 1])
    R["build_purity"] = dict(nodes=int(np.isfinite(spread[:, 0]).sum()), multi_member_nodes=int(multi.sum()), median_of_median=float(np.nanmedian(spread[:, 0])),
                             median_of_p90=float(np.median(spread[multi, 1])), merged_share_multi=float(np.mean(spread[multi, 1] > FAR)))
    vox = collections.Counter((int(l), *map(int, np.floor(q / NEAR))) for q, l in zip(pos, lv) if np.isfinite(q[0]))
    c = np.array(list(vox.values()))
    R["fragmentation"] = dict(regions=int(len(c)), nodes_per_region_median=float(np.median(c)), p90=float(np.quantile(c, 0.9)), max=int(c.max()), mean=float(c.mean()))
    st = stays(TE, top)
    tr = [(a[0], b_[0]) for ss in st.values() for a, b_ in zip(ss, ss[1:])]
    E = {k for k, v in m.edge.items() if k[0] != k[1] and v[0]}
    used = set(tr)
    R["edges"] = dict(heldout_transitions=len(tr), in_map=float(np.mean([t in E for t in tr])) if tr else None, map_edges=len(E),
                      map_edges_untraversed=float(np.mean([e not in used for e in E])) if E else None)
    rows, npairs, nsamp = paths(m, st)
    est, act = np.array([r[1] for r in rows]), np.array([np.median([t for _, t in r[2]]) for r in rows])
    R["paths"] = dict(pairs_observed=npairs, pairs_sampled=nsamp, pairs_with_map_path=len(rows), spearman=spearman(est, act))
    if rows:
        def sp(bs):
            w, e_, a_ = collections.Counter(bs.tolist()), [], []
            for r in rows:
                ts = [t for b_, t in r[2] for _ in range(w.get(b_, 0))]
                if ts:
                    e_.append(r[1])
                    a_.append(np.median(ts))
            return spearman(e_, a_)
        R["paths"]["spearman_ci90"] = boot(np.array(sorted({b_ for r in rows for b_, _ in r[2]})), sp, 100)
        for lo, hi in ((0, 300), (300, 1200), (1200, 10 ** 9)):
            k = (act >= lo) & (act < hi)
            R["paths"][f"spearman_actual_{lo}_{hi}_ticks"] = [spearman(est[k], act[k]), int(k.sum())]
    return R, dict(top=top, p=p, pos=pos, lv=lv, pur=pur, spread=spread)


def pool(*Ds):
    out = {k: [] for k in Ds[0] if k != "name"}
    for j, D in enumerate(Ds):
        for k in out:
            v = D[k]
            out[k].append(v + 100 * j if k == "body" else v + 10 ** 6 * j if k == "seg" else v)
    R = {k: torch.cat(v) if k == "x" else np.concatenate(v) for k, v in out.items()}
    R["name"] = "+".join(D["name"] for D in Ds)
    return R


STILL = {}


def still(name, b, t):
    if "+" in name:
        name, b = name.split("+")[b // 100], b % 100
    f = STILL.get((name, b))
    if f is None:
        f = STILL[(name, b)] = [(int(np.load(p)["tick"][0]), int(np.load(p)["tick"][-1]), p) for p in sorted(glob.glob(str(LOOP / name / "run" / "episodes" / f"e{b:02d}_*.npz")))]
    for t0, t1, p in f:
        if t0 <= t <= t1:
            z = np.load(p)
            k = int(np.argmin(np.abs(z["tick"] - t)))
            return cv2.resize(cv2.imdecode(z["jpg"][z["off"][k]:z["off"][k + 1]], cv2.IMREAD_COLOR), (192, 144))
    return np.zeros((144, 192, 3), np.uint8)


def tile(im, text):
    band = np.zeros((14, im.shape[1], 3), np.uint8)
    cv2.putText(band, text, (2, 11), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1)
    return np.vstack([band, im])


def sheets(m, TR, TE, top):
    pos, lv, spread = places(m, TR)
    d, per = dist(TE, pos, lv, top), collections.defaultdict(list)
    for i in np.flatnonzero(top >= 0):
        per[int(top[i])].append(d[i])
    pur = {n: (np.median(v), np.quantile(v, 0.9), len(v)) for n, v in per.items()}
    good = sorted([n for n, (md, p9, c) in pur.items() if c >= 4 and len(m.mem[n]) >= 4 and p9 < NEAR], key=lambda n: -len(m.mem[n]))
    rng, rows = np.random.default_rng(0), []
    pick = [good[i] for i in sorted(rng.choice(len(good), min(12, len(good)), replace=False))] if good else []
    for n in pick:
        mem = m.exemplar(n)
        ex = [mem[0]] + [mem[i] for i in sorted(rng.choice(np.arange(1, len(mem)), 3, replace=False))]
        ho = np.flatnonzero(top == n)
        ho = ho[rng.choice(len(ho), min(2, len(ho)), replace=False)]
        tiles = [tile(still(TR["name"], b, t), f"n{n} {lv[n]} e{b} t{t}") for b, t in ex]
        tiles += [tile(still(TE["name"], int(TE["body"][i]), int(TE["tick"][i])), f"HO e{TE['body'][i]} t{TE['tick'][i]} {np.linalg.norm(TE['pos'][i] - pos[n]):.0f}u") for i in ho]
        while len(tiles) < 6:
            tiles.append(np.zeros_like(tiles[0]))
        rows.append(np.hstack(tiles))
    if rows:
        cv2.imwrite(str(OUT / "sheet_good.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
    rows = []
    merged = sorted([n for n, (md, p9, c) in pur.items() if c >= 5 and p9 > FAR], key=lambda n: -pur[n][2])[:6]
    for n in merged:
        mem = m.exemplar(n)
        ex = [mem[0]] + [mem[i] for i in sorted(rng.choice(np.arange(1, len(mem)), min(1, len(mem) - 1), replace=False))] if len(mem) > 1 else [mem[0]]
        ho = np.flatnonzero(top == n)
        dd = d[ho]
        ho = ho[np.argsort(-np.where(np.isfinite(dd), dd, 1e9))][:4]
        tiles = [tile(still(TR["name"], b, t), f"MERGED n{n} build e{b} t{t}") for b, t in ex]
        tiles += [tile(still(TE["name"], int(TE["body"][i]), int(TE["tick"][i])), f"HO e{TE['body'][i]} t{TE['tick'][i]} " + (f"{np.linalg.norm(TE['pos'][i] - pos[n]):.0f}u" if TE["tlevel"][i] == lv[n] else f"lvl{TE['tlevel'][i]}")) for i in ho]
        while len(tiles) < 6:
            tiles.append(np.zeros_like(tiles[0]))
        rows.append(np.hstack(tiles[:6]))
    vox = collections.defaultdict(list)
    for n, (q, l) in enumerate(zip(pos, lv)):
        if np.isfinite(q[0]):
            vox[(int(l), *map(int, np.floor(q / NEAR)))].append(n)
    for key, ns in sorted(vox.items(), key=lambda kv: -len(kv[1]))[:6]:
        ns = sorted(ns, key=lambda n: -len(m.mem[n]))[:6]
        tiles = [tile(still(TR["name"], *m.anchor[n]), f"FRAG {len(vox[key])} in cell n{n} {len(m.mem[n])}m") for n in ns]
        while len(tiles) < 6:
            tiles.append(np.zeros_like(tiles[0]))
        rows.append(np.hstack(tiles))
    if rows:
        cv2.imwrite(str(OUT / "sheet_bad.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])


def sub(D, k, name):
    return {key: (name if key == "name" else v[torch.from_numpy(k).to(v.device)] if torch.is_tensor(v) else v[k]) for key, v in D.items()}


def gate(dev):
    j, R42 = OUT / "M1.json", load("run42", dev)
    res = json.loads(j.read_text()) if j.exists() else {}
    save = lambda: j.write_text(json.dumps(res, indent=1, default=float))
    if not (OUT / "map_run42.npz").exists():
        build(R42, OUT / "map_run42")
    T45, T46 = load("run45", dev), load("run46", dev)
    HO = pool(T45, T46)
    del T45, T46
    res["provenance_map42"] = Map.load(OUT / "map_run42", dev).prov
    if "map42_on_45+46" not in res:
        res["map42_on_45+46"], aux = evaluate(Map.load(OUT / "map_run42", dev), R42, HO, "map42_on_45+46")
        np.savez(OUT / "loc_map42_on_45+46.npz", top=aux["top"], p=aux["p"])
        save()
    z = np.load(OUT / "loc_map42_on_45+46.npz")
    for i, name in enumerate(("run45", "run46")):
        k = np.flatnonzero(HO["body"] // 100 == i)
        if f"map42_on_{name}" not in res:
            res[f"map42_on_{name}"], _ = evaluate(Map.load(OUT / "map_run42", dev), R42, sub(HO, k, name), f"map42_on_{name}", sweep=(None, 0.9, 0.99), loc=(z["top"][k], z["p"][k]))
            save()
    STILL.clear()
    sheets(Map.load(OUT / "map_run42", dev), R42, HO, z["top"])
    if "continuity_off_map42_on_45+46" not in res:
        res["continuity_off_map42_on_45+46"], _ = evaluate(Map.load(OUT / "map_run42", dev), R42, HO, "continuity_off", sweep=(None, 0.9, 0.99), amnesic=True)
        save()
    if "shuffled_map42_on_45+46" not in res:
        res["shuffled_map42_on_45+46"], _ = evaluate(Map.load(OUT / "map_run42", dev), R42, HO, "shuffled", shuffle=True, sweep=(None, 0.9, 0.99))
        save()
    T45 = sub(HO, np.flatnonzero(HO["body"] < 100), "run45")
    del HO
    build(T45, OUT / "map_run45")
    res["provenance_map45"] = Map.load(OUT / "map_run45", dev).prov
    res["map45_on_run42"], _ = evaluate(Map.load(OUT / "map_run45", dev), T45, R42, "map45_on_run42", sweep=(None, 0.9, 0.99))
    save()


def levels(dev):
    j, R42 = OUT / "M1_levels.json", load("run42", dev)
    res, HO, z = {}, pool(load("run45", dev), load("run46", dev)), np.load(OUT / "loc_map42_on_45+46.npz")
    for L in ("in", "out"):
        k = np.flatnonzero(HO["level"] == L)
        res[f"map42_on_45+46_{L}"], _ = evaluate(Map.load(OUT / "map_run42", dev), R42, sub(HO, k, HO["name"]), f"map42_on_45+46_{L}", sweep=(None, 0.9, 0.99), loc=(z["top"][k], z["p"][k]))
        j.write_text(json.dumps(res, indent=1, default=float))


def post(dev):
    TR, m = load("run42", dev), Map.load(OUT / "map_run42", dev)
    pos, lv, spread = places(m, TR)
    sz, out = np.array([len(x) for x in m.mem]), {}
    for L in ("in", "out"):
        rows = np.array(m.rows[L])
        multi = rows[(sz[rows] > 1) & np.isfinite(spread[rows, 1])]
        bad = spread[multi, 1] > FAR
        out[L] = dict(nodes=len(rows), singletons=int((sz[rows] == 1).sum()), members=int(sz[rows].sum()), multi_member_nodes=len(multi), merged_share_multi=float(bad.mean()),
                      merged_member_share=float(sz[multi][bad].sum() / sz[rows].sum()), median_p90_spread=float(np.median(spread[multi, 1])),
                      telemetry_levels=dict(collections.Counter(map(int, lv[rows]))))
    E = {k: v for k, v in m.edge.items() if k[0] != k[1]}
    out["edges"] = dict(n=len(E), traversals=int(sum(v[0] for v in E.values())), median_count=float(np.median([v[0] for v in E.values()])),
                        mean_ticks_q10_50_90=np.quantile([v[1] / v[0] for v in E.values()], [0.1, 0.5, 0.9]).tolist(), nodes_with_failures=len(m.fail),
                        failures=dict(sum((v[0] for v in m.fail.values()), collections.Counter())))
    out["frontier_no_out_traversal"] = int(sum(r[1] == 0 for r in m.frontier()))
    print(json.dumps(out, indent=1))
    (OUT / "M1_build.json").write_text(json.dumps(out, indent=1))


def why(dev):
    TR, HO, m = load("run42", dev), pool(load("run45", dev), load("run46", dev)), Map.load(OUT / "map_run42", dev)
    pos, lv, spread = places(m, TR)
    z = np.load(OUT / "loc_map42_on_45+46.npz")
    top, nn, sv = z["top"], np.full(len(z["top"]), -1), np.zeros(len(z["top"]))
    for L in ("in", "out"):
        q = np.flatnonzero(HO["level"] == L)
        for s in range(0, len(q), 4096):
            k = q[s:s + 4096]
            v, j = (HO["x"][k] @ m.A[L][:m.n[L]].T).float().max(1)
            nn[k], sv[k] = np.array(m.rows[L])[j.cpu().numpy()], v.cpu().numpy()
    dh, dn, sp, out = dist(HO, pos, lv, top), dist(HO, pos, lv, nn), spread[np.maximum(top, 0), 1], {}
    for L in ("in", "out"):
        k = HO["level"] == L
        kl = k & (top >= 0)
        wrong = kl & (dh >= NEAR)
        out[L] = dict(frames=int(k.sum()), localised=int(kl.sum()), filter_precision=float((dh[kl] < NEAR).mean()), filter_precision_600=float((dh[kl] <= FAR).mean()),
                      nearest_anchor_precision=float((dn[k] < NEAR).mean()), wrong=int(wrong.sum()), wrong_within_600=float((dh[wrong] <= FAR).mean()),
                      wrong_on_merged_node=float((sp[wrong] > FAR).mean()), localised_on_pure_nodes=float((kl & (sp <= FAR)).sum() / kl.sum()),
                      precision_on_pure_nodes=float((dh[kl & (sp <= FAR)] < NEAR).mean()), agree_with_nearest_anchor=float((top[kl] == nn[kl]).mean()),
                      nearest_anchor_by_similarity={str(a): [float((dn[k & (sv >= a)] < NEAR).mean()), float((k & (sv >= a)).sum() / k.sum())] for a in (0.94, 0.96, 0.97, 0.98)})
    o = np.lexsort((HO["tick"], HO["body"]))
    same = HO["body"][o][1:] == HO["body"][o][:-1]
    out["top_change_rate"] = dict(filter=float(np.mean((top[o][1:] != top[o][:-1])[same])), nearest_anchor=float(np.mean((nn[o][1:] != nn[o][:-1])[same])))
    print(json.dumps(out, indent=1))
    (OUT / "M1_why.json").write_text(json.dumps(out, indent=1))


def feat(name, dev):
    from couch.agent.map import describe
    from couch.perception.encoder import Eyes
    run, out = LOOP / name / "run", OUT / f"feat_{name}"
    out.mkdir(parents=True, exist_ok=True)
    eyes, pool = Eyes(torch.device(dev), batch_size=B), ThreadPoolExecutor(32)
    n = len({Path(f).name[1:3] for f in glob.glob(str(run / "episodes" / "e*_*.npz"))})
    E, T, C, G, t0 = [], [], [], [], time.time()
    for b in range(n):
        fr = list(frames(run, b))
        ims = list(pool.map(lambda x: cv2.cvtColor(cv2.imdecode(x[1], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB), fr))
        for s in range(0, len(ims), B):
            x = np.stack(ims[s:s + B])
            pad = B - len(x)
            if pad:
                x = np.concatenate([x, np.zeros((pad,) + x.shape[1:], x.dtype)])
            p, c = eyes(x)
            c, g = describe(p[:B - pad], c[:B - pad], eyes.hw)
            C.append(c.cpu().numpy())
            G.append(g.cpu().numpy())
        E.append(np.full(len(fr), b, np.int16))
        T.append(np.array([t for t, _ in fr], np.int32))
        print(name, b, sum(map(len, E)), f"{time.time() - t0:.0f}s", flush=True)
    for k, v in dict(body=E, tick=T, cls=C, grid=G).items():
        np.save(out / f"{k}.npy", np.concatenate(v))


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "feat":
        feat(sys.argv[2], sys.argv[3])
    if mode == "build":
        build(load(sys.argv[2], sys.argv[3]), OUT / f"map_{sys.argv[2]}")
    if mode == "gate":
        gate(sys.argv[2])
    if mode == "post":
        post(sys.argv[2])
    if mode == "why":
        why(sys.argv[2])
    if mode == "levels":
        levels(sys.argv[2])
