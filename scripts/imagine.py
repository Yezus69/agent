import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch.agent.crl import CRL, KS, Source, roll, stores, take
from couch.agent.motor import DEATH, H, Chunks, onehot
from couch.agent import scorer as SC
from couch.agent.scorer import G20, PX, ROW, Scorer
from couch.agent.trigger import auc

IMG = np.dtype([("root", "<u4"), ("row", "<i4"), ("body", "<i2"), ("chunk", "i1", (H, 9)), ("weight", "<f2")])
BUTTONS = ("A", "B", "Z", "C_LEFT", "C_RIGHT", "C_UP", "C_DOWN", "START")
F_ = [25] + [2] * 8
CTX, DEALT, STOPS, BACK, HITW = 152, 128, (0, 2, 4, 7, 10, 14), 150, 30
BEFORE = (5, 10, 20, 40, 80, 150)
NAMES = ("s3/x1K", "s3/x3C", "s3/x3D", "s4/gbN", "s4/gbR", "s4/n1")
RUNS = Path("/home/yezus/agent/runs")


class Mem:
    def __init__(self, root, shuffle=None):
        self.root = Path(root)
        self.s = s = Source(self.root, shuffle=shuffle)
        self.sid, self.n, self.R, self.size = s.sid, s.n, s.R, s.size()
        self.tick = np.asarray(s.view("tick", np.int64)[:s.R, 0]) if s.R else np.zeros(0, np.int64)
        self.dealt, self.ms = self.bits("ev", DEALT), self.bits("ms", 255)
        if shuffle is not None:
            rng = np.random.default_rng([shuffle, s.sid, 1])
            self.dealt, self.ms = (roll(x, rng) for x in (self.dealt, self.ms))
        self.goal, self.has = np.zeros((s.R, s.n, 2), np.float32), np.zeros((s.R, s.n), bool)
        p = s.run / "plan.bin"
        if p.exists() and s.R:
            pl = np.fromfile(p, ROW)
            pl = pl[:len(pl) // s.n * s.n].reshape(-1, s.n)
            pt = pl["tick"][:, 0].astype(np.int64)
            o = np.argsort(pt, kind="stable")
            i = o[np.clip(np.searchsorted(pt[o], self.tick), 0, len(pt) - 1)]
            ok = pt[i] == self.tick
            self.has = ok[:, None] & (pl["i"][i] >= 0)
            self.goal = np.stack([pl["gx"][i], pl["gy"][i]], -1).astype(np.float32)
        self.spots = self.experiments()

    def bits(self, c, bit):
        p, s = self.root / f"{c}.bin", self.s
        if not p.exists() or not s.R:
            return np.zeros((s.R, s.n), bool)
        e = np.fromfile(p, np.uint8)[:s.R * s.n]
        e = np.r_[e, np.zeros(s.R * s.n - len(e), np.uint8)].reshape(s.R, s.n)
        return (e & bit) > 0

    def experiments(self):
        p = self.s.run / "experiments.jsonl"
        if not p.exists() or not self.R:
            return np.zeros((0, 2), np.int64)
        u, first, cnt = np.unique(self.tick, return_index=True, return_counts=True)
        out = []
        for line in open(p):
            if '"experiment"' not in line:
                continue
            try:
                j = json.loads(line)
            except ValueError:
                continue
            if j.get("kind") == "experiment" and isinstance(j.get("tick"), int) and isinstance(j.get("env"), int):
                k = int(np.searchsorted(u, j["tick"]))
                if k < len(u) and u[k] == j["tick"] and cnt[k] == 1:
                    out.append((first[k], j["env"]))
        return np.array(out, np.int64).reshape(-1, 2)

    def valid(self, t, b):
        s = self.s
        t, b = np.asarray(t), np.asarray(b)
        ok = (t - CTX + 1 >= 0) & (t + H < s.R)
        t0, t1 = np.clip(t - CTX + 1, 0, s.R - 1), np.clip(t + H, 0, s.R - 1)
        ok &= s.mseg[t0, b] == s.mseg[t1, b]
        if s.bad is not None:
            ok &= ~s.bad[np.clip(t, 0, s.R - 1), b]
        return ok & self.has[np.clip(t, 0, s.R - 1), b]

    def moments(self, rng, bodies=None):
        s = self.s
        bodies = s.bodies if bodies is None else np.asarray(bodies)
        ev = s.hit.astype(bool) | s.death.astype(bool) | s.dt.astype(bool) | self.dealt | self.ms
        r, b = np.nonzero(ev[:, bodies])
        b = bodies[b]
        d = np.array(BEFORE)
        t, bb = (r[:, None] - d[None]).ravel(), np.repeat(b, len(d))
        sp = self.spots[np.isin(self.spots[:, 1], bodies)]
        t, bb = np.r_[t, sp[:, 0]], np.r_[bb, sp[:, 1]]
        ok = self.valid(t, bb)
        same = s.cont[np.clip(t, 0, s.R - 1), bb] == s.cont[np.clip(np.r_[np.repeat(r, len(d)), sp[:, 0]], 0, s.R - 1), bb]
        k = np.unique(np.stack([t[ok & same], bb[ok & same]], 1), axis=0)
        return k[rng.permutation(len(k))]

    def randomized(self, bodies):
        fr, fb, fx = self.s.forced
        k = np.isin(fb, bodies)
        fr, fb, fx = fr[k], fb[k], fx[k]
        ok = self.valid(fr, fb) & (fr + BACK < self.R)
        return np.stack([fr[ok], fb[ok], fx[ok]], 1)

    def window(self, rows):
        s, t, b = self.s, rows[:, 0], rows[:, 1]
        tok = np.empty((len(rows), CTX, 15, 20, 64), np.int8)
        for k in range(len(rows)):
            s.frames(int(b[k]), int(t[k]) - CTX + 1, CTX, tok[k])
        i = t[:, None] + np.arange(-CTX + 1, 1)[None]
        foot = np.nan_to_num(s.foot[i, b[:, None]].astype(np.float32))
        pad = s.pad[i, b[:, None]].astype(np.int64)
        pad[:, -1] = pad[:, -2]
        ex = s.pad[t[:, None] + np.arange(H)[None], b[:, None]].astype(np.int64)
        return [torch.from_numpy(x) for x in (tok, foot, pad, s.flag[i, b[:, None]].astype(np.int64), ex, self.goal[t, b])]

    def outcome(self, rows):
        s, t, b = self.s, rows[:, 0], rows[:, 1]
        c = s.cont[t, b]
        w = lambda a, L: np.array([bool((a[r + 1:r + L + 1, e].astype(bool) & (s.cont[r + 1:r + L + 1, e] == q)).any()) for r, e, q in zip(t, b, c)])
        return w(s.hit, HITW), w(s.death, BACK)


class Pool:
    def __init__(self, seed, dev, rand=512, struct=48, kids=256, rounds=2, top=16):
        self.seed, self.dev, self.rand, self.struct, self.kids, self.rounds, self.top = seed, dev, rand, struct, kids, rounds, top
        self.ch = Chunks(1, F_, seed)
        self.sc = Scorer(1, F_, BUTTONS, ("A", "B", "Z"), tempfile.mkdtemp(), seed=seed)
        self.g = torch.Generator(dev).manual_seed(seed)
        self.ch.gen[dev] = self.g

    def draw(self, foot, goal):
        B, dev = len(goal), self.dev
        futs = self.ch.gseq(B, self.rand, dev)
        for m, k in enumerate(STOPS):
            futs[:, m, k:, 0], futs[:, m, k:, 1:] = F_[0] // 2, 0
        k = self.sc.toward(goal - foot)
        mem = torch.randint(0, len(self.sc.fam), (B, self.struct), generator=self.g, device=dev)
        st = self.sc.chunk(mem.flatten(), k.repeat_interleave(self.struct))[0].view(B, self.struct, H, -1)
        return torch.cat([futs, st], 1)

    def mutate(self, par):
        B, T, dev, n = *par.shape[:2], self.dev, self.kids
        u = lambda *s: torch.rand(*s, generator=self.g, device=dev)
        c = take(par, (u(B, n) * T).long().clamp(max=T - 1)).clone()
        t = torch.arange(H, device=dev)
        a, L, kind = (u(B, n) * H).long(), 1 + (u(B, n) * 8).long(), (u(B, n) * 3).long()
        span = (t >= a[..., None]) & (t < (a + L)[..., None])
        c[..., 0] = torch.where(span & (kind == 0)[..., None], (u(B, n) * F_[0]).long().clamp(max=F_[0] - 1)[..., None], c[..., 0])
        oh = F.one_hot(1 + (u(B, n) * 3).long().clamp(max=2), len(F_)).bool()
        c = torch.where((span & (kind == 1)[..., None])[..., None] & oh[:, :, None], (u(B, n) < 0.5).long()[..., None, None], c)
        sh = torch.where(u(B, n) < 0.5, -1, 1) * (1 + (u(B, n) * 3).long())
        src = (t[None, None] - sh[..., None]).clamp(0, H - 1)
        moved = c.gather(2, src[..., None].expand(-1, -1, -1, len(F_)))
        return torch.where((kind == 2)[..., None, None], moved, c)


@torch.no_grad()
def state(m, tok, foot, pad, flag):
    with torch.autocast(tok.device.type, torch.bfloat16, enabled=tok.device.type == "cuda"):
        e, b = m.context(tok, foot, pad, flag)
        s0 = m.start(e[:, -1], b[:, -2])
    return s0.float(), b[:, -2].float()


@torch.no_grad()
def worth(m, h, b, ev, B, S):
    hit, fade = torch.sigmoid(ev[..., 4]), torch.sigmoid(ev[..., 3])
    if hasattr(m, "horizon") and hasattr(SC, "worth"):
        return SC.worth({"u": m.value(h[:, -1], b).float().view(B, S, -1), "hz": m.horizon(h[:, -1], b).float().view(B, S, -1), "hit": hit, "fade": fade}, m)
    u = torch.sigmoid(m.risk(h[:, -1], b).float()).view(B, S, 2)
    return torch.stack([fade.amax(-1) + G20 * u[..., 0], hit.amax(-1) + G20 * u[..., 1]], -1)


def evaluate(m, s0, bb, foot, goal, futs, P):
    B, S = futs.shape[:2]
    on = s0.device.type == "cuda"
    with torch.autocast(s0.device.type, torch.bfloat16, enabled=on):
        x = s0[:, None].expand(-1, S, -1).reshape(B * S, -1)
        h = m.roll(x, futs.flatten(0, 1))
        o, ev = m.dyn.out(h).float().view(B, S, H, 3), m.ev(h).float().view(B, S, H, 5)
        w = worth(m, h, bb.repeat_interleave(S, 0).to(h.dtype), ev, B, S).float()
        y = m.ens(x, onehot(futs.flatten(0, 1), m.factors).to(x.dtype), KS).float() if m.ens is not None else None
    g, f0, ks = goal[:, None, None], foot[:, None, None], torch.tensor(KS, device=s0.device)
    stand = ev[..., :3].softmax(-1)[..., 0]
    dist = stand * (f0 + o[..., :2] - g).norm(dim=-1) + (1 - stand) * (f0 - g).norm(dim=-1)
    gc = (dist[:, :, ks] + 3.0 * (ks + 1).float()).min(-1).values + dist[:, :, -1]
    risk = (P[:, None] * w).sum(-1)
    out = {"cost": gc + risk, "risk": risk}
    if y is not None:
        sm = stand[:, :, ks][None]
        de = sm * (f0[None] + y.view(-1, B, S, len(KS), 2) - g[None]).norm(dim=-1) + (1 - sm) * (f0[None] - g[None]).norm(dim=-1)
        out["ens"] = (de + 3.0 * (ks + 1).float()).min(-1).values + de[..., -1] + risk[None]
    return out


def prices(m, B, dev, ret):
    pd = np.full(B, PX * ret, np.float32)
    P = SC.price(m, pd) if hasattr(m, "horizon") and hasattr(SC, "price") else np.stack([pd, pd * float(m.p_dh or 0.0)], 1)
    return torch.as_tensor(P, dtype=torch.float32, device=dev)


@torch.no_grad()
def imagine(m, pool, batch, ex, ret=60.0, q=0.1):
    tok, foot, pad, flag, goal = (x.to(pool.dev) for x in batch)
    s0, bb = state(m, tok, foot, pad, flag)
    f0, ex = foot[:, -1, :2], ex.to(pool.dev)
    P = prices(m, len(goal), pool.dev, ret)
    cand = torch.cat([pool.draw(f0, goal), ex[:, None]], 1)
    outs = [evaluate(m, s0, bb, f0, goal, cand, P)]
    base = cand.shape[1] - 1
    for _ in range(pool.rounds):
        c = torch.cat([o["cost"] for o in outs], 1).clone()
        c[:, base] = float("inf")
        top = c.topk(pool.top, largest=False).indices
        kids = pool.mutate(take(cand, top))
        outs.append(evaluate(m, s0, bb, f0, goal, kids, P))
        cand = torch.cat([cand, kids], 1)
    out = {k: torch.cat([o[k] for o in outs], -1) for k in outs[0]}
    cost = out["cost"].clone()
    cost[:, base] = float("inf")
    best = cost.argmin(1)
    ar = torch.arange(len(best), device=best.device)
    r = {"chunk": cand[ar, best], "cost": out["cost"], "risk": out["risk"], "ex": base, "best": best, "improve": out["cost"][:, base] - out["cost"][ar, best], "base": base}
    if "ens" in out:
        e = out["ens"].clone()
        e[:, :, base] = float("inf")
        eb = e[:, ar, best]
        rank = (e < eb[..., None]).float().sum(-1) / (e.shape[-1] - 1)
        r["agree"] = ((rank <= q) & (eb < out["ens"][:, ar, base])).float().mean(0)
    else:
        r["agree"] = torch.ones(len(best), device=best.device)
    return r


def batches(rows, B):
    for i in range(0, len(rows), B):
        yield rows[i:i + B]


def solve(m, mem, rows, pool, B, ret, q):
    for i, rs in enumerate(batches(rows, B)):
        pool.g.manual_seed(pool.seed * 1000003 + i)
        tok, foot, pad, flag, ex, goal = mem.window(rs)
        yield rs, imagine(m, pool, (tok, foot, pad, flag, goal), ex, ret, q)


def write(out, sols, roots, meta, name=""):
    rec = np.zeros(len(sols), IMG)
    for i, ((sid, row, body), (chunk, w)) in enumerate(sorted(sols.items())):
        rec[i] = (sid, row, body, chunk, w)
    out.mkdir(parents=True, exist_ok=True)
    stem = "imagined" + (f"_{name}" if name else "")
    tmp = out / f"{stem}.bin.tmp"
    rec.tofile(tmp)
    os.replace(tmp, out / f"{stem}.bin")
    tj = out / f"{stem}.json.tmp"
    json.dump(meta | {"rows": len(rec), "roots": {str(k): v for k, v in roots.items()}}, open(tj, "w"))
    os.replace(tj, out / f"{stem}.json")
    return rec


def read(path):
    p = Path(path)
    return np.fromfile(p, IMG) if p.exists() else np.zeros(0, IMG)


def practice(a):
    dev = torch.device(a.dev)
    out, rng, mems, sols, roots, mt, m = Path(a.out), np.random.default_rng(a.seed), {}, {}, {}, None, None
    pool = Pool(a.seed, dev, a.rand, a.struct, a.kids, a.rounds, a.top)
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / ("imagine" + (f"_{a.name}" if a.name else "") + ".jsonl"), "a")
    done = set()
    while True:
        t0 = time.time()
        if os.stat(a.crl).st_mtime != mt:
            mt, m, done = os.stat(a.crl).st_mtime, CRL.load(a.crl, dev, ens=True), set()
        for r in roots_of(a.runs):
            if str(r) not in mems or os.path.getsize(Path(r) / "tok.bin") != mems[str(r)].size:
                try:
                    mems[str(r)] = Mem(r, a.seed + 1 if a.shuffle_outcomes else None)
                except (OSError, ValueError, KeyError) as e:
                    print(f"skip {r}: {e!r}", flush=True)
        todo = []
        for k, mem in mems.items():
            roots[mem.sid] = k
            todo += [(k, int(t), int(b)) for t, b in mem.moments(rng) if (mem.sid, int(t), int(b)) not in done]
        todo = [todo[i] for i in rng.permutation(len(todo))[:a.cap]]
        st = {"moments": 0, "agreed": 0, "improve": []}
        for k in sorted({x[0] for x in todo}):
            mem = mems[k]
            rows = np.array([(t, b) for kk, t, b in todo if kk == k], np.int64)
            for rs, r in solve(m, mem, rows, pool, a.batch, a.ret, a.q):
                ag, im, ch = r["agree"].cpu().numpy(), r["improve"].float().cpu().numpy(), r["chunk"].cpu().numpy().astype(np.int8)
                for (t, b), w, d, c in zip(rs, ag, im, ch):
                    key = (mem.sid, int(t), int(b))
                    done.add(key)
                    st["moments"] += 1
                    if w >= a.agree and d > 0:
                        sols[key] = (c, w)
                        st["agreed"] += 1
                    else:
                        sols.pop(key, None)
                    st["improve"].append(float(d))
        rec = write(out, sols, roots, {"crl": a.crl, "mtime": mt, "time": time.time(), "shuffle_outcomes": a.shuffle_outcomes}, a.name)
        line = {"time": time.time(), "secs": round(time.time() - t0, 1), "moments": st["moments"], "agreed": st["agreed"], "share": round(st["agreed"] / max(1, st["moments"]), 4),
                "improve_med": float(np.median(st["improve"])) if st["improve"] else None, "rows": len(rec), "stores": len(mems)}
        log.write(json.dumps(line) + "\n")
        log.flush()
        print(json.dumps(line), flush=True)
        if not a.loop:
            return
        time.sleep(max(0.0, a.loop * 60 - (time.time() - t0)))


def roots_of(runs):
    return stores() if runs == "all" else [RUNS / x / "store" for x in runs.split(",") if (RUNS / x / "store/meta.json").exists()]


def boot(rows, fn, B=1000, seed=0):
    us = sorted({(r["run"], r["b"]) for r in rows})
    by = {u: [r for r in rows if (r["run"], r["b"]) == u] for u in us}
    rng, v = np.random.default_rng(seed), []
    for _ in range(B):
        s = [x for j in rng.integers(0, len(us), len(us)) for x in by[us[j]]]
        x = fn(s)
        if np.isfinite(x):
            v.append(x)
    return [round(float(p), 4) for p in np.percentile(v, [5, 95])] if v else None


def strata(rows, k, f, bins=4):
    if not rows:
        return float("nan")
    sc = np.array([r[k]["scene"] for r in rows])
    cut = np.quantile(sc, np.linspace(0, 1, bins + 1)[1:-1])
    g = np.searchsorted(cut, sc, "right")
    w = [(auc([r[k][f] for r, gi in zip(rows, g) if gi == i], [r["y"] for r, gi in zip(rows, g) if gi == i]), sum(r["y"] for r, gi in zip(rows, g) if gi == i)) for i in range(bins)]
    w = [(v, n) for v, n in w if np.isfinite(v)]
    return float(sum(v * n for v, n in w) / sum(n for _, n in w)) if w else float("nan")


def gate(a):
    dev = torch.device(a.dev)
    models = {k: CRL.load(p, dev, ens=True) for k, p in (("F", a.crl), ("Fs", a.twin)) if p}
    rng, rec, share = np.random.default_rng(a.seed), [], {}
    for name in a.runs.split(","):
        root = RUNS / name / "store"
        if not (root / "meta.json").exists():
            continue
        mem = Mem(root)
        held = np.array([b for b in range(mem.n) if b % 6 == 5])
        rows = mem.randomized(held)
        if a.cap and len(rows) > a.cap:
            rows = rows[np.sort(rng.choice(len(rows), a.cap, replace=False))]
        yh, yd = mem.outcome(rows) if len(rows) else (np.zeros(0, bool), np.zeros(0, bool))
        res = {}
        for k, m in models.items():
            pool = Pool(a.seed, dev, a.rand, a.struct, a.kids, a.rounds, a.top)
            res[k] = []
            for rs, r in solve(m, mem, rows[:, :2], pool, a.batch, a.ret, a.q):
                cost, risk, base, best = r["cost"].float(), r["risk"].float(), r["base"], r["best"]
                ar = torch.arange(len(rs), device=cost.device)
                z = torch.randint(STOPS[-1] + 1, base, (len(rs),), generator=pool.g, device=cost.device)
                ce, cz = cost[:, base], cost[ar, z]
                pc = torch.cat([cost[:, :base], cost[:, base + 1:]], 1)
                pr = torch.cat([risk[:, :base], risk[:, base + 1:]], 1)
                for j in range(len(rs)):
                    res[k].append({"qe": float((pc[j] < ce[j]).float().mean()), "qz": float((pc[j] < cz[j]).float().mean()), "re": float(ce[j] - pc[j].min()), "rz": float(cz[j] - pc[j].min()),
                                   "qre": float((pr[j] < risk[j, base]).float().mean()), "qrz": float((pr[j] < risk[j, z[j]]).float().mean()), "agree": float(r["agree"][j]), "improve": float(r["improve"][j]),
                                   "scene": float(pr[j].median()), "rex": float(risk[j, base])})
        for j, (t, b, x) in enumerate(rows):
            rec.append({"run": name, "t": int(t), "b": int(b), "xp": bool(x), "hit": bool(yh[j]), "death": bool(yd[j]), "y": bool(yh[j] or yd[j])} | {k: res[k][j] for k in models})
        print(name, "rows", len(rows), "adverse", int((yh | yd).sum()), flush=True)
    rep = {"crl": a.crl, "twin": a.twin, "runs": a.runs, "rows": len(rec), "units": len({(r["run"], r["b"]) for r in rec}), "adverse": sum(r["y"] for r in rec), "hits": sum(r["hit"] for r in rec), "deaths": sum(r["death"] for r in rec),
           "xp_rows": sum(r["xp"] for r in rec)}
    A = lambda s, k, f: auc([r[k][f] for r in s], [r["y"] for r in s]) if s else float("nan")
    for k in models:
        d = {f: round(A(rec, k, f), 4) for f in ("qe", "qz", "re", "rz", "qre", "qrz")}
        d["qe_ci90"] = boot(rec, lambda s: A(s, k, "qe"))
        d["qe_minus_qz_ci90"] = boot(rec, lambda s: A(s, k, "qe") - A(s, k, "qz"))
        d["qre_minus_qrz_ci90"] = boot(rec, lambda s: A(s, k, "qre") - A(s, k, "qrz"))
        d["scene"], d["rex"] = round(A(rec, k, "scene"), 4), round(A(rec, k, "rex"), 4)
        d["qe_within_scene"], d["qz_within_scene"] = round(strata(rec, k, "qe"), 4), round(strata(rec, k, "qz"), 4)
        d["qe_within_scene_minus_qz_ci90"] = boot(rec, lambda s: strata(s, k, "qe") - strata(s, k, "qz"))
        top = [r for r in rec if r[k]["qe"] >= 0.75]
        low = [r for r in rec if r[k]["qe"] < 0.25]
        d["adverse_rate_ex_worst_quartile"] = [round(float(np.mean([r["y"] for r in top])), 4) if top else None, len(top)]
        d["adverse_rate_ex_best_quartile"] = [round(float(np.mean([r["y"] for r in low])), 4) if low else None, len(low)]
        d["agreed_share"] = round(float(np.mean([r[k]["agree"] >= a.agree and r[k]["improve"] > 0 for r in rec])), 4) if rec else None
        d["agree_mean"] = round(float(np.mean([r[k]["agree"] for r in rec])), 4) if rec else None
        for sub in ("forced", "xp"):
            s = [r for r in rec if r["xp"] == (sub == "xp")]
            d[f"qe_{sub}"], d[f"qz_{sub}"], d[f"n_{sub}"], d[f"adverse_{sub}"] = round(A(s, k, "qe"), 4), round(A(s, k, "qz"), 4), len(s), sum(r["y"] for r in s)
        rep[k] = d
    if "F" in models and "Fs" in models:
        rep["F_minus_Fs_qe_ci90"] = boot(rec, lambda s: A(s, "F", "qe") - A(s, "Fs", "qe"))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(rep | {"records": rec}, open(a.out, "w"))
    print(json.dumps(rep), flush=True)
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crl", required=True)
    ap.add_argument("--twin", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dev", default="cuda:1")
    ap.add_argument("--gate", type=int, default=0)
    ap.add_argument("--runs", default=",".join(NAMES))
    ap.add_argument("--cap", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--rand", type=int, default=512)
    ap.add_argument("--struct", type=int, default=48)
    ap.add_argument("--kids", type=int, default=256)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--top", type=int, default=16)
    ap.add_argument("--ret", type=float, default=60.0)
    ap.add_argument("--q", type=float, default=0.1)
    ap.add_argument("--agree", type=float, default=0.75)
    ap.add_argument("--loop", type=float, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="", help="lineage name: writes imagined_<name>.bin beside crl_<name>.pt")
    ap.add_argument("--shuffle-outcomes", type=int, default=0, help="1: the twin's practice, moments chosen from outcome bits rolled exactly as crl_train --shuffle-outcomes 1 --seed <seed> rolls them")
    a = ap.parse_args()
    if a.dev.startswith("cuda"):
        torch.cuda.set_device(torch.device(a.dev))
    (gate if a.gate else practice)(a)


if __name__ == "__main__":
    main()
