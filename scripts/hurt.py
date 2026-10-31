import argparse
import json
import sys
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from couch.agent.judge import BASE, HURT, hurt_prompt, life_sheets
from couch.agent.squirrel import WIN
from couch.configs import load

LAB = Path("/home/yezus/agent/runs/lab")
RUNS = ("Q4-C1/20261030-120852/learn", "Q4-pay/20261031-035531/learn", "Q4-mem/20261031-071347/learn", "Q3-review2/20261030-095014/rev")
HELD = tuple(range(24, 32))
VAL = (20, 21, 22, 23)
BAR = {"recall_1s": 0.75, "precision": 0.80, "false_per_body_hour": 3.0, "recall_1s_no_death": 0.70, "control_recall_gap": 0.40}
K = 12
DEV = "Label the frames you are given and answer with the requested JSON. Do not run commands and do not read or write files."


def member(path, name):
    info = zipfile.ZipFile(path).getinfo(name + ".npy")
    with open(path, "rb") as fh:
        fh.seek(info.header_offset)
        h = fh.read(30)
        fh.seek(info.header_offset + 30 + int.from_bytes(h[26:28], "little") + int.from_bytes(h[28:30], "little"))
        major, _ = np.lib.format.read_magic(fh)
        shape, fortran, dtype = (np.lib.format.read_array_header_1_0 if major == 1 else np.lib.format.read_array_header_2_0)(fh)
        off = fh.tell()
    return np.memmap(path, dtype=dtype, mode="r", shape=shape, offset=off, order="F" if fortran else "C")


class Run:
    def __init__(self, arm):
        self.arm, self.dir = arm, LAB / arm
        self.off = next(int(json.loads(x)["row_off"]) for x in open(self.dir / "judge.jsonl") if "row_off" in x)
        rp = self.dir / "learner_replay.npz"
        self.x, self.a, self.f = (member(rp, k) for k in ("x", "a", "f"))
        with np.load(rp) as z:
            self.t = int(z["t"])
        self.c = self.x.shape[0]
        self.where = {}
        for p in sorted((self.dir / "frames").glob("f*.npz")):
            with np.load(p) as z:
                for i, (t, b) in enumerate(zip(z["tick"].tolist(), z["body"].tolist())):
                    self.where[(t, b)] = (p, i)

    def row(self, tick):
        return tick + 1 + self.off

    def covered(self, tick):
        r = self.row(tick)
        return self.t - self.c + WIN <= r < self.t

    def frames(self, keys):
        out, cache = {}, {}
        for t, b in keys:
            p, i = self.where[(t, b)]
            if p not in cache:
                with np.load(p) as z:
                    cache = {p: (z["jpg"], z["off"])}
            jpg, off = cache[p]
            out[(t, b)] = cv2.imdecode(jpg[off[i]:off[i + 1]], cv2.IMREAD_COLOR)[..., ::-1]
        return out

    def strip(self, b, end):
        ts = [end - 10 * (K - 1 - j) for j in range(K)]
        return ts if all((t, b) in self.where and self.covered(t) for t in ts) else None

    def deaths(self):
        return [(int(e["tick"]), int(e["body"])) for e in map(json.loads, open(self.dir / "events.jsonl")) if e.get("kind") == "death"]


def strips(runs, n_death, n_random, rng, bodies, back=40):
    out = []
    for run in runs:
        ds = [(t, b) for t, b in run.deaths() if b in bodies]
        for j in rng.permutation(len(ds)):
            t, b = ds[j]
            ts = run.strip(b, (t - 1 - back) // 10 * 10)
            if ts:
                out.append(("death", run.arm, b, ts))
    death = [out[j] for j in rng.permutation(len(out))[:n_death]]
    lo = {r.arm: (r.t - r.c + WIN - 1 - r.off) // 10 * 10 + 10 * K for r in runs}
    hi = {r.arm: (r.t - 2 - r.off) // 10 * 10 for r in runs}
    rand, tries = [], 0
    while len(rand) < n_random and tries < 100000:
        tries += 1
        run = runs[rng.integers(len(runs))]
        b = int(rng.choice(sorted(bodies)))
        ts = run.strip(b, int(rng.integers(lo[run.arm] // 10, hi[run.arm] // 10 + 1)) * 10)
        if ts:
            rand.append(("random", run.arm, b, ts))
    return death + rand


def ask(s2, prompt, items, runs, out, effort):
    out.mkdir(parents=True, exist_ok=True)
    (out / "sheets").mkdir(exist_ok=True)
    by = {r.arm: r for r in runs}
    jobs = []
    for why, arm, b, ts in items:
        ims = by[arm].frames([(t, b) for t in ts])
        img = life_sheets([ims[(t, b)] for t in ts], [f"{n + 1}  +{n} s" for n in range(len(ts))], cols=4, rows=3, size=(512, 384))[0]
        name = f"{arm.split('/')[0]}_b{b}_t{ts[-1]}"
        cv2.imwrite(str(out / "sheets" / f"{name}.jpg"), np.ascontiguousarray(img[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 90])
        jobs.append((why, arm, b, ts, name, s2.ask(prompt, [img], schema=HURT, effort=effort, key=name, scale=1, timeout=900.0)))
    rows = []
    with open(out / "labels.jsonl", "a") as fh:
        for why, arm, b, ts, name, f in jobs:
            try:
                ans = f.result() or {}
            except Exception:
                ans = {}
            got = {int(x["n"]): x for x in ans.get("frames", []) if isinstance(x, dict) and "n" in x}
            for n in range(2, len(ts) + 1):
                x = got.get(n)
                r = {"arm": arm, "body": b, "t0": ts[n - 2], "t1": ts[n - 1], "why": why, "sheet": name, "n": n, "full": ans.get("full")}
                r |= {"hurt": bool(x["hurt"]), "lost": int(x["lost"])} if x and isinstance(x.get("lost"), int) else {"missing": True}
                rows.append(r)
                fh.write(json.dumps(r) + "\n")
    return rows


def truth(rows, runs):
    from credit_offline import telem_chunks
    tel = {r.arm: telem_chunks(r.dir) for r in runs}
    out = []
    for r in rows:
        k0, lv, pos, hp, act = tel[r["arm"]]
        j0, j1 = r["t0"] - k0, r["t1"] - k0
        seg = slice(j0, j1 + 1)
        w = np.where(act[seg, r["body"]] != 0, hp[seg, r["body"]] >> 8, -1)
        ok = w >= 0
        out.append(int(max(0, w[0] - w[ok].min())) if ok.any() and w[0] >= 0 else -1)
    return out


def score(rows, runs):
    rows = [r for r in rows if not r.get("missing")]
    lost = truth(rows, runs)
    by = {}
    for r, t in zip(rows, lost, strict=True):
        by.setdefault(r["sheet"], {})[r["n"]] = (r["hurt"], t)
    tp_r = fn = tp_p = fp = 0
    for d in by.values():
        for n, (h, t) in d.items():
            near = [d.get(m, (False, 0)) for m in (n - 1, n, n + 1)]
            if t > 0:
                tp_r, fn = tp_r + any(x[0] for x in near), fn + (not any(x[0] for x in near))
            if h:
                tp_p, fp = tp_p + any(x[1] > 0 for x in near), fp + (not any(x[1] > 0 for x in near))
    n_true = tp_r + fn
    return {"transitions": len(rows), "true_hurts": n_true, "terra_hurts": tp_p + fp, "recall_pm1": round(tp_r / max(n_true, 1), 3), "precision_pm1": round(tp_p / max(tp_p + fp, 1), 3),
            "exact_agree": round(float(np.mean([(r["hurt"]) == (t > 0) for r, t in zip(rows, lost, strict=True) if t >= 0])), 3), "unscored": sum(t < 0 for t in lost)}


class Labelled:
    def __init__(self, rows, runs, shuffle=False, seed=0, share=0.25):
        by = {r.arm: r for r in runs}
        xs, acts, fs = [], [], []
        for q in rows:
            run, b = by[q["arm"]], int(q["body"])
            ks = np.arange(run.row(q["t1"]) - WIN + 1, run.row(q["t1"]) + 1) % run.c
            xs.append(np.asarray(run.x[ks, b]))
            acts.append(np.asarray(run.a[ks, b]))
            f = np.asarray(run.f[ks, b]).copy()
            f[0] = True
            fs.append(f)
        self.x, self.a, self.f = np.stack(xs), np.stack(acts), np.stack(fs)
        self.y = np.array([bool(q["hurt"]) for q in rows])
        if shuffle:
            self.y = np.random.default_rng([seed, 7]).permutation(self.y)
        self.pos, self.neg, self.share = np.flatnonzero(self.y), np.flatnonzero(~self.y), share

    def sample(self, rng, B):
        k = int(round(B * self.share)) if len(self.pos) else 0
        i = np.concatenate([rng.choice(self.pos, k), rng.choice(self.neg, B - k)]).astype(int)
        return self.x[i], self.a[i], self.f[i], self.y[i]


def window_p(agent, store, bs=128):
    import torch

    from couch.agent.squirrel import onehot
    out = []
    with torch.no_grad():
        for s in range(0, len(store.y), bs):
            x, a, f = (torch.as_tensor(v[s:s + bs], device=agent.dev) for v in (store.x, store.a, store.f))
            with agent.amp():
                h, z, _, _ = agent.observe_seq(x, onehot(a), f)
            out.append(agent.hurt_value(torch.cat([h[:, -1], z[:, -1]], -1)).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def auc(p, y):
    y = np.asarray(y, bool)
    if y.all() or not y.any():
        return float("nan")
    _, inv, cnt = np.unique(p, return_inverse=True, return_counts=True)
    r = (np.cumsum(cnt) - (cnt - 1) / 2)[inv]
    n1, n0 = int(y.sum()), int((~y).sum())
    return round(float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)), 4)


def best_theta(p, y):
    best = (-1.0, 0.5)
    for th in (0.01, 0.02, 0.03) + tuple(np.round(np.arange(0.05, 0.96, 0.05), 2)):
        s = p >= th
        best = max(best, (2 * float((s & y).sum()) / max(float(s.sum() + y.sum()), 1.0), float(th)))
    return best[1], round(best[0], 4)


def told(runs, bodies, n, rng, share=0.25):
    from credit_offline import telem_chunks
    pos, neg = [], []
    for run in runs:
        k0, lv, _, hp, act = telem_chunks(run.dir)
        for b in bodies:
            ks = np.arange((run.t - run.c + WIN - 1 - run.off), run.t - 1 - run.off)
            k = np.clip(ks - k0, 0, len(hp) - 1)
            ok = (ks - k0 >= 0) & (ks - k0 < len(hp))
            h, L, A = hp[k, b], lv[k, b], act[k, b]
            play = ok & (A != 0)
            alive, w = h >= 0x100, np.minimum(h >> 8, 8)
            drop = np.r_[False, play[1:] & play[:-1] & (L[1:] == L[:-1]) & alive[1:] & alive[:-1] & (w[1:] < w[:-1])]
            recent = np.zeros(len(drop), bool)
            for d in range(10):
                recent[d:] |= drop[:len(drop) - d]
            pos += [(run.arm, b, int(t)) for t in ks[recent & play]]
            neg += [(run.arm, b, int(t)) for t in ks[~recent & play]]
    m = int(round(n * share))
    pick = [pos[j] for j in rng.choice(len(pos), min(m, len(pos)), replace=False)] + [neg[j] for j in rng.choice(len(neg), n - min(m, len(pos)), replace=False)]
    return [{"arm": arm, "body": b, "t1": t, "hurt": j < min(m, len(pos))} for j, (arm, b, t) in enumerate(pick)]


def fit(a):
    import torch
    from credit_offline import Bodies

    from couch.agent.squirrel import load
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = torch.load(a.ckpt, map_location="cpu", weights_only=False)["cfg"]
    dev = torch.device(a.device)
    torch.cuda.set_device(dev)
    agent = load(a.ckpt, cfg["n"], dev, learn=True, replay=True, cap=cfg["cap"], batch=cfg["B"], ratio=cfg["ratio"], seed=a.seed)
    agent.replay.sample = Bodies(agent.replay, [b for b in range(agent.replay.n) if b not in HELD])
    runs = [Run(r) for r in RUNS]
    if a.oracle:
        rng = np.random.default_rng([a.seed, 3])
        rows = told(runs, [b for b in range(32) if b not in HELD + VAL], a.oracle, rng) + told(runs, list(VAL), a.oracle // 5, rng)
    else:
        rows = list({(r["arm"], r["body"], r["t1"]): r for d in reversed(a.labels.split(",")) for r in map(json.loads, open(Path(d) / "labels.jsonl"))
                     if not r.get("missing") and r["body"] not in HELD}.values())
    train = Labelled([r for r in rows if r["body"] not in VAL], runs, shuffle=a.arm == "shuffled", seed=a.seed)
    val = Labelled([r for r in rows if r["body"] in VAL], runs)
    agent.hurt_src, agent.hurt_w, agent.hurt_detach = train, a.w, a.arm == "detached"
    head = {"arm": a.arm, "oracle": a.oracle, "ckpt": a.ckpt, "updates0": agent.updates, "w": a.w, "train": len(train.y), "train_hurt": int(train.y.sum()), "val": len(val.y), "val_hurt": int(val.y.sum()),
            "held": list(HELD), "val_bodies": list(VAL)}
    print(json.dumps(head), flush=True)
    log, t0 = [], time.time()
    for u in range(1, a.updates + 1):
        st = agent.train_step(log=u % 50 == 0)
        if u % 50 == 0:
            row = {"u": u, "min": round((time.time() - t0) / 60, 2)} | {k: round(float(st[k]), 5) for k in ("hurt", "hurt_acc", "hurt_p_pos", "hurt_p_neg", "rec", "rew", "dyn", "g_wm") if k in st}
            if u % 500 == 0 or u == a.updates:
                row["val_auc"] = auc(window_p(agent, val), val.y)
            log.append(row)
            print(json.dumps(row), flush=True)
    theta, f1 = best_theta(window_p(agent, val), val.y)
    agent.hurt_src = None
    agent.save(out / "final.pt")
    json.dump({"head": head, "log": log, "theta": theta, "val_f1": f1, "val_auc": log[-1].get("val_auc") if log else None}, open(out / "fit.json", "w"))
    print(json.dumps({"theta": theta, "val_f1": f1}), flush=True)


def sense(agent, run, bodies, chunk=512, seed=0):
    import torch

    from couch.agent.squirrel import onehot
    torch.manual_seed(seed)
    b = np.asarray(bodies)
    h = torch.zeros(len(b), agent.rssm.deter, device=agent.dev)
    z = torch.zeros(len(b), 32 * 32, device=agent.dev)
    rows, out = np.arange(run.t - run.c, run.t), []
    with torch.no_grad():
        for s in range(0, len(rows), chunk):
            ks = rows[s:s + chunk] % run.c
            x = torch.as_tensor(np.asarray(run.x[ks[:, None], b[None]]), device=agent.dev)
            act = onehot(torch.as_tensor(np.asarray(run.a[ks[:, None], b[None]]), device=agent.dev))
            f = torch.as_tensor(np.asarray(run.f[ks[:, None], b[None]]), device=agent.dev)
            ps = []
            with agent.amp():
                e = agent.enc(x)
                for j in range(len(ks)):
                    m = (~f[j]).float()[:, None]
                    h = agent.rssm.step(h * m, z * m, act[j] * m)
                    z = agent.rssm.sample(agent.rssm.post(h, e[j]))
                    ps.append(agent.hurt(torch.cat([h, z], -1)).float().squeeze(-1))
            out.append(torch.sigmoid(torch.stack(ps)).cpu().numpy())
    return rows, np.concatenate(out)


def within(sorted_ticks, lo, hi):
    j = np.searchsorted(sorted_ticks, lo)
    return (j < len(sorted_ticks)) & (sorted_ticks[np.minimum(j, len(sorted_ticks) - 1)] <= hi) if len(sorted_ticks) else np.zeros(np.shape(lo), bool)


def events(rows, p, run, tel, b, theta):
    k0, lv, _, hp, act = tel
    k = rows - run.off - 1 - k0
    ok = (k >= 0) & (k < len(hp))
    k = np.clip(k, 0, len(hp) - 1)
    h, L, A = np.where(ok, hp[k, b], 0), np.where(ok, lv[k, b], -1), np.where(ok, act[k, b], 0)
    play = ok & (A != 0)
    pair = np.r_[False, play[1:] & play[:-1] & (L[1:] == L[:-1])]
    alive, w = h >= 0x100, np.minimum(h >> 8, 8)
    drop = pair & np.r_[False, alive[1:] & alive[:-1] & (w[1:] < w[:-1])]
    death = pair & np.r_[False, alive[:-1] & ~alive[1:]]
    di, dt = np.flatnonzero(drop), np.flatnonzero(death)
    ev = di[np.r_[True, np.diff(di) > 10]] if len(di) else di
    lost = np.array([int(w[i - 1] - w[min(i + 10, len(w) - 1)]) if alive[min(i + 10, len(w) - 1)] else int(w[i - 1] - w[i]) for i in ev], int)
    above = p >= theta
    prev = np.zeros(len(above), bool)
    for s in range(1, 11):
        prev[s:] |= above[:-s]
    on = np.flatnonzero(above & ~prev)
    dec = np.flatnonzero(drop | death)
    yt = np.zeros(len(p), bool)
    for s in range(10):
        yt[:len(yt) - s] |= drop[s:]
    lag = np.array([int(on[np.searchsorted(on, e)] - e) if within(on, e, e + 10) else -1 for e in ev], int)
    return {"ev": len(ev), "det1": int(within(on, ev, ev + 10).sum()), "det2": int(within(on, ev, ev + 20).sum()), "lost": int(lost.sum()), "lost_det1": int(lost[within(on, ev, ev + 10)].sum()),
            "nodeath": int((~within(dt, ev + 1, ev + 100)).sum()), "nodeath_det1": int((within(on, ev, ev + 10) & ~within(dt, ev + 1, ev + 100)).sum()),
            "water": int(((A[ev] & 0x1C0) == 0xC0).sum()), "water_det1": int((within(on, ev, ev + 10) & ((A[ev] & 0x1C0) == 0xC0)).sum()),
            "deaths": len(dt), "deaths_det1": int(within(on, dt - 10, dt + 10).sum()) if len(dt) else 0,
            "onsets": len(on), "true": int(within(dec, on - 15, on + 5).sum()), "false": int((~within(dec, on - 30, on + 30)).sum()),
            "hours": len(rows) / 36000, "play_hours": float(play.sum()) / 36000, "lags": lag[lag >= 0].tolist(),
            "pick": {"det": ev[within(on, ev, ev + 10)].tolist(), "miss": ev[~within(on, ev, ev + 10)].tolist(), "false": on[~within(dec, on - 30, on + 30)].tolist()},
            "auc_y": yt[play], "auc_p": p[play]}


def summary(evs, rng):
    s = {k: sum(e[k] for e in evs) for k in ("ev", "det1", "det2", "lost", "lost_det1", "nodeath", "nodeath_det1", "water", "water_det1", "deaths", "deaths_det1", "onsets", "true", "false")}
    hours = sum(e["hours"] for e in evs)
    y, p = np.concatenate([e["auc_y"] for e in evs]), np.concatenate([e["auc_p"] for e in evs])
    i = rng.choice(len(y), min(len(y), 200000), replace=False)
    lags = sum((e["lags"] for e in evs), [])
    return {"drop_events": s["ev"], "body_hours": round(hours, 2), "drops_per_body_hour": round(s["ev"] / hours, 2), "recall_1s": round(s["det1"] / max(s["ev"], 1), 4),
            "recall_2s": round(s["det2"] / max(s["ev"], 1), 4), "precision": round(s["true"] / max(s["onsets"], 1), 4), "onsets": s["onsets"], "onsets_per_body_hour": round(s["onsets"] / hours, 2),
            "false": s["false"], "false_per_body_hour": round(s["false"] / hours, 3), "recall_1s_no_death": round(s["nodeath_det1"] / max(s["nodeath"], 1), 4), "no_death_events": s["nodeath"],
            "recall_1s_water": round(s["water_det1"] / max(s["water"], 1), 4), "water_events": s["water"], "recall_1s_dry": round((s["det1"] - s["water_det1"]) / max(s["ev"] - s["water"], 1), 4),
            "wedges_seen_share": round(s["lost_det1"] / max(s["lost"], 1), 4), "deaths": s["deaths"], "deaths_sensed_1s": s["deaths_det1"],
            "lag_p50": float(np.median(lags)) if lags else None, "auc_10hz": auc(p[i], y[i])}


def film(arm_dir, picks, runs, out, rng, k=12):
    by = {r.arm: r for r in runs}
    for kind in ("det", "miss", "false"):
        items = [(arm, b, int(t)) for arm, b, d in picks for t in d[kind]]
        items = [items[j] for j in rng.permutation(len(items))[:k]]
        tiles = []
        for arm, b, i in items:
            run = by[arm]
            tick = int(run.t - run.c + i - run.off - 1)
            ts = [tick // 10 * 10 + d for d in (-10, 0, 10)]
            if not all((t, b) in run.where for t in ts):
                continue
            ims = run.frames([(t, b) for t in ts])
            strip = np.concatenate([ims[(t, b)] for t in ts], 1).copy()
            cv2.putText(strip, f"{arm.split('/')[0]} b{b} tick {tick}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1, cv2.LINE_AA)
            tiles.append(strip)
        if tiles:
            cv2.imwrite(str(out / f"{Path(arm_dir).name}_{kind}.jpg"), np.ascontiguousarray(np.concatenate(tiles, 0)[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 85])


def pick(a):
    import torch

    from couch.agent.squirrel import load
    runs = [Run(r) for r in RUNS]
    agent = load(str(Path(a.head) / "final.pt"), 32, torch.device(a.device), learn=False)
    theta = json.load(open(Path(a.head) / "fit.json"))["theta"]
    taken = {(r["arm"], r["body"], r["t1"]) for d in a.labels.split(",") for r in map(json.loads, open(Path(d) / "labels.jsonl"))}
    rng, bodies, cands = np.random.default_rng(a.seed), [b for b in range(32) if b not in HELD], []
    for run in runs:
        rows, P = sense(agent, run, bodies, seed=a.seed)
        for j, b in enumerate(bodies):
            above = P[:, j] >= theta
            prev = np.zeros(len(above), bool)
            for d in range(1, 11):
                prev[d:] |= above[:-d]
            for i in np.flatnonzero(above & ~prev):
                ts = run.strip(b, (int(run.t - run.c + i - run.off - 1) + 50) // 10 * 10)
                if ts:
                    cands.append(("onset", run.arm, b, ts))
    out = []
    for g in ([cands[j] for j in rng.permutation(len(cands))], strips(runs, 0, 4 * a.random, rng, set(bodies))):
        k = 0
        for why, arm, b, ts in g:
            if k >= (a.onsets if why == "onset" else a.random) or any((arm, b, t) in taken for t in ts[1:]):
                continue
            out.append((why, arm, b, ts))
            taken |= {(arm, b, t) for t in ts[1:]}
            k += 1
    json.dump(out, open(a.out, "w"))
    print(json.dumps({"theta": theta, "onset_candidates": len(cands), "onset": sum(x[0] == "onset" for x in out), "random": sum(x[0] == "random" for x in out)}), flush=True)


def read(a):
    import torch
    from credit_offline import telem_chunks

    from couch.agent.squirrel import load
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = [Run(r) for r in RUNS]
    tels = {r.arm: telem_chunks(r.dir) for r in runs}
    res, rng = {}, np.random.default_rng(a.seed)
    for spec in a.arms.split(","):
        name, d = spec.split("=")
        theta = json.load(open(Path(d) / "fit.json"))["theta"]
        agent = load(str(Path(d) / "final.pt"), 32, torch.device(a.device), learn=False)
        evs, picks = [], []
        for run in runs:
            rows, P = sense(agent, run, HELD, seed=a.seed)
            for j, b in enumerate(HELD):
                e = events(rows, P[:, j], run, tels[run.arm], b, theta)
                evs.append(e)
                picks.append((run.arm, b, e["pick"]))
        res[name] = summary(evs, rng) | {"theta": theta, "per_run": {run.arm: summary(evs[i * len(HELD):(i + 1) * len(HELD)], rng) for i, run in enumerate(runs)}}
        if name == "joint":
            film(d, picks, runs, out, rng)
        print(json.dumps({name: {k: v for k, v in res[name].items() if k != "per_run"}}), flush=True)
    j, c = res.get("joint"), res.get("shuffled")
    if j:
        res["passed"] = bool(j["recall_1s"] >= BAR["recall_1s"] and j["precision"] >= BAR["precision"] and j["false_per_body_hour"] <= BAR["false_per_body_hour"]
                             and j["recall_1s_no_death"] >= BAR["recall_1s_no_death"] and (c is None or j["recall_1s"] - c["recall_1s"] >= BAR["control_recall_gap"]))
    res["bar"] = BAR
    (out / "read.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({"passed": res.get("passed")}), flush=True)


def main():
    ap = argparse.ArgumentParser(description="offline instrument: Terra labels hurts on consecutive full frames of the agent's own play; a head on the world model's state learns them")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("label")
    p.add_argument("--out", required=True)
    p.add_argument("--death", type=int, default=4)
    p.add_argument("--random", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--effort", default="high")
    p.add_argument("--model", default="gpt-6.1-terra")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--cap", type=float, default=80)
    p.add_argument("--back", type=int, default=40, help="ticks before the sensed death at which a pre-death strip ends")
    p.add_argument("--strips", default="", help="a JSON list of strips from the pick step instead of drawing them here")
    p.add_argument("--runs", default="", help="comma-separated run arms to draw strips from (default all)")
    q = sub.add_parser("score")
    q.add_argument("--labels", required=True)
    q = sub.add_parser("fit")
    q.add_argument("--labels", required=True)
    q.add_argument("--ckpt", required=True)
    q.add_argument("--arm", choices=("joint", "detached", "shuffled"), required=True)
    q.add_argument("--w", type=float, default=1.0)
    q.add_argument("--updates", type=int, default=3000)
    q.add_argument("--seed", type=int, default=0)
    q.add_argument("--device", default="cuda:0")
    q.add_argument("--out", required=True)
    q.add_argument("--oracle", type=int, default=0, help="diagnostic only, never a parent: this many training windows labelled by telemetry instead of Terra (H1 oracle arm)")
    q = sub.add_parser("pick")
    q.add_argument("--head", required=True, help="a fit directory whose head picks the strips Terra labels next")
    q.add_argument("--labels", required=True, help="comma-separated label dirs whose transitions are not asked again")
    q.add_argument("--onsets", type=int, default=200)
    q.add_argument("--random", type=int, default=200)
    q.add_argument("--seed", type=int, default=21)
    q.add_argument("--device", default="cuda:0")
    q.add_argument("--out", required=True)
    q = sub.add_parser("read")
    q.add_argument("--arms", required=True, help="name=dir,... with fit.json and final.pt in each dir")
    q.add_argument("--seed", type=int, default=0)
    q.add_argument("--device", default="cuda:0")
    q.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = load("sm64")
    if a.cmd == "fit":
        return fit(a)
    if a.cmd == "read":
        return read(a)
    if a.cmd == "pick":
        return pick(a)
    if a.cmd == "score":
        rows = [json.loads(x) for x in open(a.labels)]
        runs = [Run(r) for r in sorted({x["arm"] for x in rows})]
        print(json.dumps(score(rows, runs)))
        return
    if a.cmd == "label":
        from couch.agent.s2 import S2
        runs = [Run(r) for r in (a.runs.split(",") if a.runs else RUNS)]
        items = [tuple(x) for x in json.load(open(a.strips))] if a.strips else strips(runs, a.death, a.random, np.random.default_rng(a.seed), set(range(32)) - set(HELD), a.back)
        s2 = S2(model=a.model, effort=a.effort, log=Path(a.out) / "s2.jsonl", max_weekly=a.cap, base=BASE, instructions=DEV, timeout=900.0, workers=a.workers)
        print(json.dumps({"weekly_before": s2.weekly, "strips": len(items)}), flush=True)
        rows = []
        try:
            rows = ask(s2, hurt_prompt(cfg["brief"], cfg["avatar"], K), items, runs, Path(a.out), a.effort)
        finally:
            ok = [r for r in rows if not r.get("missing")]
            print(json.dumps({"weekly_after": s2.meter(), "transitions": len(rows), "answered": len(ok), "hurt": sum(r["hurt"] for r in ok),
                              "lost": np.bincount([min(r["lost"], 8) for r in ok if r["hurt"]], minlength=9).tolist()}), flush=True)
            s2.close()


if __name__ == "__main__":
    main()
