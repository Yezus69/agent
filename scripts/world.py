import argparse
import glob
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch.agent.world import HIST, K, World, features

XY = torch.tensor([[(c % 5 - 2) / 2, (c // 5 - 2) / 2] for c in range(25)])
TEL = ("level", "x", "y", "z", "cam_yaw", "face_yaw")


def trace(path, n):
    run, stem = path.stem.split("_", 1)
    p = path.parent.parent / run / "eval_trace" / f"{stem}.npz"
    out = np.full((n, len(TEL)), np.nan, np.float32)
    if p.exists():
        t = np.load(p)
        if len(t["x"]) == n:
            out[:] = np.stack([t[k].astype(np.float32) for k in TEL], 1)
    return out


def prep(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(f for g in a.cache.split(",") for f in glob.glob(g))
    parts = {k: [] for k in ("pooled", "win", "misc", "pad", "ok", "seg", "file", "tel")}
    names, seg0 = [], 0
    for fi, f in enumerate(files):
        e = np.load(f)
        n = len(e["pad"])
        if n < HIST + K + 4:
            continue
        pad = e["pad"]
        if any(Path(f).name.startswith(d) for d in a.delayed.split(",") if d):
            pad = np.concatenate([np.array([[12] + [0] * (pad.shape[1] - 1)], pad.dtype), pad[:-1]])
        pooled, win, misc = features(e["tok"], e["feet"], pad)
        ok = e["dark"][HIST:] >= a.dark
        seg = seg0 + np.cumsum(~ok)
        seg0 = int(seg[-1]) + 1
        for k, v in (("pooled", pooled.numpy()), ("win", win.numpy()), ("misc", misc.numpy()), ("pad", pad[HIST:].astype(np.int8)), ("ok", ok), ("seg", seg.astype(np.int32)),
                     ("file", np.full(n - HIST, len(names), np.int32)), ("tel", trace(Path(f), n)[HIST:])):
            parts[k].append(v)
        names.append(Path(f).name)
        if fi % 50 == 0:
            print(json.dumps({"file": fi, "of": len(files), "ticks": sum(len(x) for x in parts["ok"])}), flush=True)
    for k, v in parts.items():
        np.save(out / f"{k}.npy", np.concatenate(v))
    (out / "files.json").write_text(json.dumps(names))
    print(json.dumps({"ticks": sum(len(x) for x in parts["ok"]), "files": len(names), "traced": int(sum(np.isfinite(x[:, 1]).sum() for x in parts["tel"]))}))


def merge(a):
    src, out = Path(a.src), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    base = {k: np.load(src / f"{k}.npy", mmap_mode="r") for k in ("pooled", "win", "misc", "pad", "ok", "seg", "file", "tel")}
    names = json.loads((src / "files.json").read_text())
    parts = {k: [np.asarray(v)] for k, v in base.items()}
    seg0 = int(np.asarray(base["seg"]).max()) + 1
    for run in a.runs.split(","):
        for f in sorted((Path(run) / "feats").glob("*.npz")):
            e = np.load(f)
            tr = Path(run) / "eval_trace" / f.name
            n = len(e["tick"])
            tel = np.full((n, len(TEL)), np.nan, np.float32)
            if tr.exists():
                t = np.load(tr)
                tick = e["tick"] - (1 if e["tick"].max() >= len(t["x"]) else 0)
                k = (tick >= 0) & (tick < len(t["x"]))
                tel[k] = np.stack([t[c].astype(np.float32) for c in TEL], 1)[tick[k]]
            ok = (e["dark"] >= a.dark) & np.concatenate([[True], np.diff(e["tick"]) == 1])
            ok[1:] &= np.diff(e["tick"]) == 1
            seg = seg0 + np.cumsum(~ok)
            seg0 = int(seg[-1]) + 1
            for k, v in (("pooled", e["pooled"]), ("win", e["win"]), ("misc", e["misc"]), ("pad", e["pad"]), ("ok", ok), ("seg", seg.astype(np.int32)), ("file", np.full(n, len(names), np.int32)), ("tel", tel)):
                parts[k].append(v)
            names.append(f"{Path(run).name}_{f.name}")
    for k, v in parts.items():
        np.save(out / f"{k}.npy", np.concatenate(v))
    (out / "files.json").write_text(json.dumps(names))
    print(json.dumps({"ticks": int(sum(len(x) for x in parts["ok"])), "files": len(names), "new_files": len(names) - len(json.loads((src / "files.json").read_text()))}))


class Data:
    def __init__(self, d, held, dev="cuda"):
        d = Path(d)
        self.dev = dev
        self.names = json.loads((d / "files.json").read_text())
        ld = lambda k: np.load(d / f"{k}.npy", mmap_mode="r")
        self.pooled = torch.from_numpy(np.ascontiguousarray(ld("pooled"))).to(dev)
        self.win = torch.from_numpy(np.ascontiguousarray(ld("win"))).to(dev)
        self.misc = torch.from_numpy(np.ascontiguousarray(ld("misc"))).to(dev)
        self.pad = torch.from_numpy(ld("pad").astype(np.int64)).to(dev)
        ok, seg, file = ld("ok"), ld("seg"), ld("file")
        self.tel = np.asarray(ld("tel"))
        self.file, self.seg = np.asarray(file), np.asarray(seg)
        n = len(ok)
        c = np.concatenate([[0], np.cumsum(ok.astype(np.int64))])
        idx = np.arange(n)
        end = np.minimum(idx + K + 1, n)
        full = (c[end] - c[idx]) == (end - idx)
        same = np.zeros(n, bool)
        same[:n - K] = self.file[:n - K] == self.file[K:]
        good = full & same & (idx + K < n)
        hold = np.array([any(self.names[f].startswith(h) for h in held) for f in range(len(self.names))])
        ho = hold[self.file]
        self.train, self.test = np.flatnonzero(good & ~ho), np.flatnonzero(good & ho)
        self.goals = np.flatnonzero(np.asarray(ok) & ~ho)
        self.xy = XY.to(dev)
        print(json.dumps({"ticks": n, "train_anchors": len(self.train), "test_anchors": len(self.test), "goals": len(self.goals), "held_files": int(hold.sum())}), flush=True)

    def obs(self, i):
        i = torch.as_tensor(i, device=self.dev)
        return self.pooled[i], self.win[i], self.misc[i]

    def chunk(self, i):
        i = torch.as_tensor(i, device=self.dev)
        p = self.pad[i[:, None] + torch.arange(K, device=self.dev)]
        return torch.cat([self.xy[p[..., 0]], p[..., 1:].float()], -1)


def fit(a):
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    D = Data(a.prep, a.held.split(","))
    m = World().to("cuda")
    opt = torch.optim.AdamW(m.parameters(), a.lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.03)
    lam, out = a.lam, Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for s in range(a.steps):
        i = rng.choice(D.train, a.bs)
        g = rng.choice(D.goals, a.bs)
        z, x = m.encode(*D.obs(np.concatenate([i, i + 1, i + K, g])), hidden=True)
        zt, z1, zk, zg = z.split(a.bs)
        xt = x[:a.bs]
        dl, dg = m.dist(zt, z1), m.dist(zt, zg)
        zp = m.step(zt, D.chunk(i), xt)
        dd = m.dist(zp, zk) + m.dist(zk, zp)
        loss_max = (F.softplus(a.beta * (a.cap - dg)) / a.beta).mean()
        v = F.relu(dl - 1)
        loss_loc = torch.where(v < 1, v.pow(2), 2 * v - 1).mean()
        loss_dyn = (dd / K).pow(2).mean() + F.relu(m.dist(zt, zp) - K).div(K).pow(2).mean()
        loss = loss_max + lam * loss_loc + a.wdyn * loss_dyn
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        sch.step()
        lam *= math.exp(a.lr_lam * (1 if float(loss_loc.detach()) > a.eps ** 2 else -1))
        if s % 500 == 0 or s == a.steps - 1:
            with torch.no_grad():
                row = {"step": s, "sec": round(time.time() - t0), "max": round(float(loss_max), 4), "loc": round(float(loss_loc), 4), "dyn": round(float(loss_dyn), 4), "lam": round(lam, 3),
                       "d1": round(float(dl.mean()), 2), "dk": round(float(m.dist(zt, zk).mean()), 2), "dg": round(float(dg.mean()), 1), "dpk": round(float(dd.mean() / 2), 2), "alpha": round(float(torch.sigmoid(m.alpha)), 3)}
                row |= probe(m, D, D.test, rng, 512)
            print(json.dumps(row), flush=True)
    m.save(out, prep=a.prep, held=a.held)


@torch.no_grad()
def encode(m, D, i, bs=8192, hidden=False):
    out = [m.encode(*D.obs(i[s:s + bs]), hidden=True) for s in range(0, len(i), bs)]
    z = torch.cat([o[0] for o in out])
    return (z, torch.cat([o[1] for o in out])) if hidden else z


@torch.no_grad()
def probe(m, D, pool, rng, n, dts=(12, 60, 240)):
    out = {}
    for dt in dts:
        i = rng.choice(pool, n)
        j = i + dt
        keep = (j < len(D.seg)) & (D.seg[np.minimum(j, len(D.seg) - 1)] == D.seg[i])
        if keep.sum() < 16:
            continue
        i, j = i[keep], j[keep]
        out[f"test_d{dt}"] = round(float(m.dist(encode(m, D, i), encode(m, D, j)).mean()), 1)
    return out


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def auc(pos, neg):
    s = np.concatenate([pos, neg])
    r = np.argsort(np.argsort(s)) + 1
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


@torch.no_grad()
def evaluate(a):
    rng = np.random.default_rng(a.seed)
    m = World.load(a.model)
    D = Data(a.prep, a.held.split(","))
    pool = D.test
    res = {}
    rows = []
    for dt in (1, 3, 12, 30, 60, 120, 240, 480, 960):
        i = rng.choice(pool, 4000)
        j = i + dt
        keep = (j < len(D.seg)) & (D.seg[np.minimum(j, len(D.seg) - 1)] == D.seg[i])
        i, j = i[keep], j[keep]
        if len(i) < 50:
            continue
        d = m.dist(encode(m, D, i), encode(m, D, j)).cpu().numpy()
        rows += [(dt, x) for x in d]
        res[f"d_dt{dt}"] = {"n": int(len(d)), "median": round(float(np.median(d)), 1), "p10": round(float(np.percentile(d, 10)), 1), "p90": round(float(np.percentile(d, 90)), 1), "le_dt": round(float((d <= dt * 1.05 + 1).mean()), 3)}
    r = np.array(rows)
    res["spearman_d_dt"] = round(spearman(r[:, 1], r[:, 0]), 3)
    tel = D.tel
    course = np.flatnonzero(np.isfinite(tel[:, 1]) & (tel[:, 0] == a.level))
    course = np.intersect1d(course, pool)
    if len(course) > 1000:
        x, y = rng.choice(course, 6000), rng.choice(course, 6000)
        cross = D.file[x] != D.file[y]
        x, y = x[cross], y[cross]
        dist3 = np.linalg.norm(tel[x][:, 1:4] - tel[y][:, 1:4], axis=1)
        zx, zy = encode(m, D, x), encode(m, D, y)
        dxy, dyx = m.dist(zx, zy).cpu().numpy(), m.dist(zy, zx).cpu().numpy()
        sym = np.minimum(dxy, dyx)
        near, far = dist3 < 300, dist3 > 1500
        res["place_cross_episode"] = {"n": int(len(x)), "near": int(near.sum()), "far": int(far.sum()), "spearman_min_d_vs_dist": round(spearman(sym, dist3), 3),
                                      "auc_near_vs_far": round(auc(-sym[near], -sym[far]), 3) if near.sum() > 10 and far.sum() > 10 else None,
                                      "median_d_near": round(float(np.median(sym[near])), 1) if near.any() else None, "median_d_far": round(float(np.median(sym[far])), 1) if far.any() else None}
    for dt in (12, 30, 60):
        i = rng.choice(pool, 2000)
        j = i + dt
        keep = (j < len(D.seg)) & (D.seg[np.minimum(j, len(D.seg) - 1)] == D.seg[i])
        i, j = i[keep], j[keep]
        cand = rng.choice(D.train, 63)
        (z, x), zg = encode(m, D, i, hidden=True), encode(m, D, j)
        own = m.dist(m.step(z, D.chunk(i), x), zg)
        ch = D.chunk(cand)
        q = torch.stack([m.dist(m.step(z, ch[c:c + 1].expand(len(i), -1, -1).reshape(len(i), K, -1), x), zg) for c in range(len(cand))], 1)
        pct = (q > own[:, None]).float().mean(1).cpu().numpy() + 0.5 * (q == own[:, None]).float().mean(1).cpu().numpy()
        res[f"chunk_pct_dt{dt}"] = {"n": int(len(i)), "mean": round(float(pct.mean()), 3), "top8": round(float((pct >= 56 / 63).mean()), 3)}
    res |= steer(m, D, pool, rng, a.level)
    print(json.dumps(res, indent=1))
    Path(a.model).with_suffix(".eval.json").write_text(json.dumps(res, indent=1))


def yaw_err(a, b):
    return np.abs((a - b + math.pi) % (2 * math.pi) - math.pi)


@torch.no_grad()
def steer(m, D, pool, rng, level, n=3000, cands=256):
    tel = D.tel
    ok = pool[np.isfinite(tel[pool, 1]) & (tel[pool, 0] == level)]
    if len(ok) < 500:
        return {}
    i = rng.choice(ok, n)
    dt = rng.integers(40, 300, n)
    j = i + dt
    keep = (j < len(D.seg)) & (D.seg[np.minimum(j, len(D.seg) - 1)] == D.seg[i])
    i, j = i[keep], j[keep]
    dx, dz = tel[j, 1] - tel[i, 1], tel[j, 3] - tel[i, 3]
    far = np.hypot(dx, dz) > 300
    i, j, dx, dz = i[far], j[far], dx[far], dz[far]
    want = np.arctan2(dx, dz)
    cam = tel[i, 4] * 2 * math.pi / 65536
    cand = rng.choice(D.train, cands)
    ch = D.chunk(cand)
    (z, x), zg = encode(m, D, i, hidden=True), encode(m, D, j)
    q = torch.stack([m.dist(m.step(z, ch[c:c + 1].expand(len(i), -1, -1).reshape(len(i), K, -1), x), zg) for c in range(cands)], 1)
    best = q.argmin(1).cpu().numpy()
    s = ch[:, :4, :2].mean(1).cpu().numpy()
    moving = np.hypot(s[:, 0], s[:, 1]) > 0.3
    out = {}
    for name, sgn in (("up_neg", -1), ("up_pos", 1)):
        yaw = np.arctan2(s[:, 0], sgn * s[:, 1]) + cam[:, None]
        e_best = yaw_err(yaw[np.arange(len(i)), best], want)
        e_rand = yaw_err(yaw[:, moving], want[:, None]).mean(1)
        own = D.chunk(i)[:, :4, :2].mean(1).cpu().numpy()
        e_own = yaw_err(np.arctan2(own[:, 0], sgn * own[:, 1]) + cam, want)
        mv = moving[best]
        out[f"steer_{name}"] = {"n": int(len(i)), "best_moving": round(float(mv.mean()), 3), "best_err_deg_med": round(float(np.degrees(np.median(e_best[mv]))), 1),
                                "best_within45": round(float((e_best[mv] < math.pi / 4).mean()), 3), "random_err_deg_med": round(float(np.degrees(np.median(e_rand))), 1),
                                "played_within45": round(float((e_own < math.pi / 4).mean()), 3)}
    return out


def dyn(a):
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    D = Data(a.prep, a.held.split(","))
    m = World.load(a.model)
    Z, X = encode(m, D, np.arange(len(D.seg)), hidden=True)
    Z, X = Z.half(), X.half()
    var = Z[torch.as_tensor(rng.choice(D.train, 20000), device="cuda")].float().var(0).mean()
    for p in m.parameters():
        p.requires_grad_(False)
    step = [m.inp, m.h0, m.gru, m.out]
    for mod in step:
        mod.reset_parameters() if hasattr(mod, "reset_parameters") else [x.reset_parameters() for x in mod if hasattr(x, "reset_parameters")]
        for p in mod.parameters():
            p.requires_grad_(True)
    m.train()
    opt = torch.optim.AdamW([p for mod in step for p in mod.parameters()], a.lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.03)
    t0 = time.time()
    for s in range(a.steps):
        i = rng.choice(D.train, a.bs)
        it = torch.as_tensor(i, device="cuda")
        z, zk = Z[it].float(), Z[it + K].float()
        zp = m.step(z, D.chunk(i), X[it].float())
        mse = ((zp - zk) ** 2).mean(-1) / var
        qd = (m.dist(zp, zk) + m.dist(zk, zp)) / 2
        loss = mse.mean() + a.wq * qd.mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sch.step()
        if s % 1000 == 0 or s == a.steps - 1:
            with torch.no_grad():
                base = ((z - zk) ** 2).mean(-1) / var
            print(json.dumps({"step": s, "sec": round(time.time() - t0), "mse": round(float(mse.mean()), 4), "copy_mse": round(float(base.mean()), 4), "qd": round(float(qd.mean()), 3), "d_true": round(float(m.dist(z, zk).mean()), 3)}), flush=True)
    m.eval()
    m.save(a.out, prep=a.prep, base=a.model)


def critic(a):
    from couch.agent.world import Critic

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    D = Data(a.prep, a.held.split(","))
    m = World.load(a.model)
    Z, X = encode(m, D, np.arange(len(D.seg)), hidden=True)
    Z, X = Z.half(), X.half()
    c = Critic(gview=a.gview).cuda()
    opt = torch.optim.AdamW(c.parameters(), a.lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.03)
    t0 = time.time()
    for s in range(a.steps):
        i = rng.choice(D.train, a.bs)
        j = goals(D, i, rng, 0.5)
        it, jt = torch.as_tensor(i, device="cuda"), torch.as_tensor(j, device="cuda")
        z, x, z1, zg = Z[it].float(), X[it].float(), Z[it + K].float(), Z[jt].float()
        with torch.no_grad():
            d0 = m.dist(z, zg)
            prog = (d0 - m.dist(z1, zg)) / a.scale
            w = (d0 < a.near).float()
        pred = c(z, x, zg, D.chunk(i), X[jt].float())
        loss = (F.smooth_l1_loss(pred, prog, reduction="none") * w).sum() / w.sum().clamp(min=1)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(c.parameters(), 1.0)
        opt.step()
        sch.step()
        if s % 1000 == 0 or s == a.steps - 1:
            with torch.no_grad():
                corr = float(torch.corrcoef(torch.stack([pred[w > 0], prog[w > 0]]))[0, 1])
            print(json.dumps({"step": s, "sec": round(time.time() - t0), "loss": round(float(loss), 4), "corr": round(corr, 3), "used": round(float(w.mean()), 3)}), flush=True)
    c.save(a.out, model=a.model, scale=a.scale)


@torch.no_grad()
def critic_eval(a):
    from couch.agent.world import Critic

    rng = np.random.default_rng(a.seed)
    D = Data(a.prep, a.held.split(","))
    m, c = World.load(a.model), Critic.load(a.critic)
    tel = D.tel
    pool = D.test[np.isfinite(tel[D.test, 1]) & (tel[D.test, 0] == a.level)]
    cand = rng.choice(D.train, a.cands)
    ch = D.chunk(cand)
    res = {}
    for name in ("hindsight", "random_course"):
        i = rng.choice(pool, 3000)
        if name == "hindsight":
            j = goals(D, i, rng, 0.0, 40, 400)
            keep = D.seg[j] == D.seg[i]
        else:
            j = rng.choice(pool, 3000)
            keep = D.file[j] != D.file[i]
        dx, dz = tel[j, 1] - tel[i, 1], tel[j, 3] - tel[i, 3]
        gap = np.hypot(dx, dz)
        keep &= (gap > 800) & (gap < 4000) & np.isfinite(gap)
        i, j, dx, dz = i[keep], j[keep], dx[keep], dz[keep]
        want = np.arctan2(dx, dz)
        cam = tel[i, 4] * 2 * math.pi / 65536
        (z, x), (zg, xg) = encode(m, D, i, hidden=True), encode(m, D, j, hidden=True)
        n = len(i)
        qc = torch.stack([c(z, x, zg, ch[k:k + 1].expand(n, -1, -1).reshape(n, K, -1), xg) for k in range(len(cand))], 1)
        qt = torch.stack([m.dist(m.step(z, ch[k:k + 1].expand(n, -1, -1).reshape(n, K, -1), x), zg) for k in range(len(cand))], 1)
        s = ch[:, :4, :2].mean(1).cpu().numpy()
        yaw = np.arctan2(s[:, 0], -s[:, 1]) + cam[:, None]
        moving = np.hypot(s[:, 0], s[:, 1]) > 0.3
        own = D.chunk(i)[:, :4, :2].mean(1).cpu().numpy()
        row = {"n": int(n)}
        for k, b in (("critic", qc.argmax(1)), ("world_step", qt.argmin(1))):
            b = b.cpu().numpy()
            e = yaw_err(yaw[np.arange(n), b], want)
            mv = moving[b]
            row[k] = {"moving": round(float(mv.mean()), 3), "within45": round(float((e[mv] < math.pi / 4).mean()), 3), "err_deg_med": round(float(np.degrees(np.median(e[mv]))), 1)}
        e_own = yaw_err(np.arctan2(own[:, 0], -own[:, 1]) + cam, want)
        row["played_within45"] = round(float((e_own < math.pi / 4).mean()), 3)
        row["random_within45"] = round(float((yaw_err(yaw[:, moving], want[:, None]) < math.pi / 4).mean()), 3)
        res[name] = row
    print(json.dumps(res, indent=1))
    Path(a.critic).with_suffix(".eval.json").write_text(json.dumps(res, indent=1))


def goals(D, i, rng, rand=0.3, lo=12, hi=600):
    n = len(D.seg)
    j = i + np.exp(rng.uniform(np.log(lo), np.log(hi), len(i))).astype(int)
    ok = (j < n) & (D.seg[np.minimum(j, n - 1)] == D.seg[i])
    far = ~ok | (rng.random(len(i)) < rand)
    j[far] = rng.choice(D.goals, far.sum())
    return j


def guide(a):
    from couch.agent.world import Guide

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    D = Data(a.prep, a.held.split(","))
    m = World.load(a.model)
    Z, X = encode(m, D, np.arange(len(D.seg)), hidden=True)
    Z, X = Z.half(), X.half()
    g = Guide().cuda()
    opt = torch.optim.AdamW(g.parameters(), a.lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.03)
    ar = torch.arange(K, device="cuda")
    t0 = time.time()
    for s in range(a.steps):
        i = rng.choice(D.train, a.bs)
        j = goals(D, i, rng, a.rand)
        it, jt = torch.as_tensor(i, device="cuda"), torch.as_tensor(j, device="cuda")
        z, z1, zg = Z[it].float(), Z[it + K].float(), Z[jt].float()
        with torch.no_grad():
            adv = m.dist(z, zg) - m.dist(z1, zg)
            w = torch.exp((a.beta * (adv - adv.mean()) / (adv.std() + 1e-6)).clamp(max=math.log(a.wmax)))
        ls, lb = g(z, zg, X[it].float(), X[jt].float(), D.misc[it])
        pad = D.pad[it[:, None] + ar]
        ce = F.cross_entropy(ls.flatten(0, 1), pad[..., 0].flatten(), reduction="none").view(len(i), K).sum(1)
        ce = ce + F.binary_cross_entropy_with_logits(lb, pad[..., 1:].float(), reduction="none").sum((1, 2))
        loss = (w * ce).sum() / w.sum()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(g.parameters(), 1.0)
        opt.step()
        sch.step()
        if s % 1000 == 0 or s == a.steps - 1:
            print(json.dumps({"step": s, "sec": round(time.time() - t0), "loss": round(float(loss), 3), "w_max": round(float(w.max()), 2), "adv_pos": round(float((adv > 0).float().mean()), 3)} | decoy(g, D, Z, X, rng)), flush=True)
    g.save(a.out, model=a.model)


@torch.no_grad()
def decoy(g, D, Z, X, rng, n=4096):
    i = rng.choice(D.test, n)
    j = goals(D, i, rng, 0.0, 12, 120)
    it = torch.as_tensor(i, device="cuda")
    pad = D.pad[it[:, None] + torch.arange(K, device="cuda")]
    out = {}
    for name, jj in (("real", j), ("decoy", rng.permutation(j))):
        jt = torch.as_tensor(jj, device="cuda")
        ls, lb = g(Z[it].float(), Z[jt].float(), X[it].float(), X[jt].float(), D.misc[it])
        out[f"nll_{name}"] = round(float(F.cross_entropy(ls.flatten(0, 1), pad[..., 0].flatten()) * K + F.binary_cross_entropy_with_logits(lb, pad[..., 1:].float(), reduction="none").sum((1, 2)).mean()), 3)
    return out


@torch.no_grad()
def guide_eval(a):
    from couch.agent.world import Guide

    rng = np.random.default_rng(a.seed)
    D = Data(a.prep, a.held.split(","))
    m, g = World.load(a.model), Guide.load(a.guide)
    tel = D.tel
    pool = D.test[np.isfinite(tel[D.test, 1]) & (tel[D.test, 0] == a.level)]
    res = {}
    for name in ("hindsight", "random_course"):
        i = rng.choice(pool, 4000)
        if name == "hindsight":
            j = goals(D, i, rng, 0.0, 40, 400)
            keep = D.seg[j] == D.seg[i]
        else:
            j = rng.choice(pool, 4000)
            keep = D.file[j] != D.file[i]
        dx, dz = tel[j, 1] - tel[i, 1], tel[j, 3] - tel[i, 3]
        gap = np.hypot(dx, dz)
        keep &= (gap > 800) & (gap < 4000) & np.isfinite(gap)
        i, j, dx, dz = i[keep], j[keep], dx[keep], dz[keep]
        want = np.arctan2(dx, dz)
        cam = tel[i, 4] * 2 * math.pi / 65536
        (z, x), (zg, xg) = encode(m, D, i, hidden=True), encode(m, D, j, hidden=True)
        it = torch.as_tensor(i, device="cuda")
        plan = g.plan(z, zg, x, xg, D.misc[it]).cpu().numpy()
        perm = torch.randperm(len(zg), device="cuda")
        dec = g.plan(z, zg[perm], x, xg[perm], D.misc[it]).cpu().numpy()
        own = D.pad[it[:, None] + torch.arange(K, device="cuda")].cpu().numpy()
        row = {"n": int(len(i))}
        for k, p in (("guide", plan), ("decoy_goal", dec), ("played", own)):
            s = XY[p[:, :4, 0]].mean(1).numpy()
            mv = np.hypot(s[:, 0], s[:, 1]) > 0.3
            e = yaw_err(np.arctan2(s[:, 0], -s[:, 1]) + cam, want)
            row[k] = {"moving": round(float(mv.mean()), 3), "within45": round(float((e[mv] < math.pi / 4).mean()), 3), "err_deg_med": round(float(np.degrees(np.median(e[mv]))), 1)}
        res[name] = row
    print(json.dumps(res, indent=1))
    Path(a.guide).with_suffix(".eval.json").write_text(json.dumps(res, indent=1))


BINS = (800, 1200, 1600, 2000, 2400, 2800, 3400, 4001)


def errands(run, ticks=300):
    rows, L = [], {}
    for x in (Path(run) / "errands.jsonl").read_text().splitlines():
        if not x.strip():
            continue
        e = json.loads(x)
        if "trace" in e:
            if e["trace"] not in L:
                f = Path(run) / "eval_trace" / f"{e['trace']}.npz"
                L[e["trace"]] = len(np.load(f)["x"]) if f.exists() else -1
            if e["t0"] + ticks > L[e["trace"]]:
                continue
        rows.append(e)
    return rows


def rate(rows, w=None):
    h = np.array([e["hit"] for e in rows], float)
    if w is None:
        return h.mean() if len(h) else 0.0, len(h)
    b = np.digitize([e["d0"] for e in rows], BINS) - 1
    return sum(w[k] * h[b == k].mean() for k in range(len(BINS) - 1) if (b == k).any()), len(h)


def weights(rows):
    b = np.digitize([e["d0"] for e in rows], BINS) - 1
    return np.bincount(b, minlength=len(BINS) - 1)[:len(BINS) - 1] / max(len(rows), 1)


def compare(a):
    runs = a.runs.split(",")
    rng = np.random.default_rng(0)
    rows = {r: errands(r) for r in runs}
    res = {}
    for r, x in rows.items():
        res[Path(r).name] = {"errands": len(x), "hit": round(rate(x)[0], 3), "gain_med": round(float(np.median([e["d0"] - e["dmin"] for e in x])), 1) if x else None,
                             "d0_med": round(float(np.median([e["d0"] for e in x]))) if x else None,
                             "hit_by_d0": {f"{lo}-{hi}": round(rate([e for e in x if lo <= e["d0"] < hi])[0], 3) for lo, hi in ((800, 1600), (1600, 2800), (2800, 4001))}}
    base = runs[0]
    for r in runs[1:]:
        ca, cb = {}, {}
        for e in rows[base]:
            ca.setdefault(e.get("trace", id(e)), []).append(e)
        for e in rows[r]:
            cb.setdefault(e.get("trace", id(e)), []).append(e)
        ka, kb = list(ca), list(cb)
        w0 = weights(rows[base] + rows[r])
        raw, std = [], []
        for _ in range(2000):
            sa = [e for k in rng.choice(len(ka), len(ka)) for e in ca[ka[k]]]
            sb = [e for k in rng.choice(len(kb), len(kb)) for e in cb[kb[k]]]
            raw.append(rate(sa)[0] - rate(sb)[0])
            w = weights(sa + sb)
            std.append(rate(sa, w)[0] - rate(sb, w)[0])
        ci = lambda v: [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)]
        res[f"{Path(base).name}-{Path(r).name}"] = {"raw": round(rate(rows[base])[0] - rate(rows[r])[0], 3), "raw_ci": ci(raw),
                                                    "std": round(rate(rows[base], w0)[0] - rate(rows[r], w0)[0], 3), "std_ci": ci(std)}
    print(json.dumps(res, indent=1))


def coverage(a):
    tel = np.asarray(np.load(Path(a.prep) / "tel.npy", mmap_mode="r"))
    mem = tel[np.isfinite(tel[:, 1]) & (tel[:, 0] == a.level)]
    cell = lambda x, y, z: set(zip((x // a.grid).astype(int), (z // a.grid).astype(int), (y // a.band).astype(int)))
    known = cell(mem[:, 1], mem[:, 2], mem[:, 3])
    res = {"memory_cells": len(known), "memory_y_max": round(float(mem[:, 2].max()))}
    for run in a.runs.split(","):
        seen, ticks, ymax, above, eps = set(), 0, -1e9, {1500: 0, 2000: 0}, []
        for f in sorted((Path(run) / "eval_trace").glob("*.npz")):
            t = np.load(f)
            s = t["level"] == a.level
            if not s.any():
                continue
            x, y, z = t["x"][s], t["y"][s], t["z"][s]
            seen |= cell(x, y, z)
            ticks += int(s.sum())
            ymax = max(ymax, float(y.max()))
            eps.append(float(y.max()))
            for k in above:
                above[k] += int((y > k).sum())
        new = seen - known
        res[Path(run).name] = {"course_ticks": ticks, "cells": len(seen), "new_cells": len(new), "new_per_10k_ticks": round(1e4 * len(new) / max(ticks, 1), 2), "y_max": round(ymax),
                               "episode_y_max_med": round(float(np.median(eps))) if eps else None, "ticks_above": above}
    print(json.dumps(res, indent=1))


def look(a):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [e for e in errands(a.run) if e["end"] != "left"]
    rng = np.random.default_rng(0)
    pick = [rows[i] for i in rng.permutation(len(rows))[:a.n]]
    c = int(np.ceil(np.sqrt(len(pick))))
    fig, ax = plt.subplots(c, c, figsize=(3 * c, 3 * c))
    for k, e in enumerate(pick):
        x = ax.flat[k]
        t = np.load(Path(a.run) / "eval_trace" / f"{e['trace']}.npz")
        s = slice(e["t0"], e["t0"] + e["ticks"] + 1)
        px, pz = t["x"][s], t["z"][s]
        x.plot(px, pz, "-", color="tab:green" if e["hit"] else "tab:gray", lw=1)
        x.plot(px[:1], pz[:1], "o", color="tab:blue")
        x.plot([e["gpos"][0]], [e["gpos"][2]], "*", color="tab:red", ms=12)
        x.add_patch(plt.Circle((e["gpos"][0], e["gpos"][2]), 300, fill=False, color="tab:red", lw=0.5))
        x.set_title(f"d0 {e['d0']} min {e['dmin']} {e['end']}", fontsize=7)
        x.set_aspect("equal")
        x.tick_params(labelsize=5)
    for k in range(len(pick), c * c):
        ax.flat[k].axis("off")
    fig.tight_layout()
    out = Path(a.run) / "look_errands.png"
    fig.savefig(out, dpi=80)
    print(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    x = sub.add_parser("prep")
    x.add_argument("--cache", required=True)
    x.add_argument("--out", required=True)
    x.add_argument("--dark", type=float, default=20.0)
    x.add_argument("--delayed", default="r1_,r2_,r3_,a1_", help="cache prefixes recorded with --delay 1: the applied pad is the recorded pad one tick earlier")
    g = sub.add_parser("merge")
    g.add_argument("--src", required=True)
    g.add_argument("--runs", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--dark", type=float, default=20.0)
    f = sub.add_parser("fit")
    f.add_argument("--prep", required=True)
    f.add_argument("--out", required=True)
    f.add_argument("--held", default="r3_,b9_")
    f.add_argument("--steps", type=int, default=20000)
    f.add_argument("--bs", type=int, default=1024)
    f.add_argument("--lr", type=float, default=3e-4)
    f.add_argument("--cap", type=float, default=300.0)
    f.add_argument("--beta", type=float, default=0.02)
    f.add_argument("--lam", type=float, default=1.0)
    f.add_argument("--lr-lam", type=float, default=0.01)
    f.add_argument("--eps", type=float, default=0.25)
    f.add_argument("--wdyn", type=float, default=1.0)
    f.add_argument("--seed", type=int, default=0)
    e = sub.add_parser("eval")
    e.add_argument("--prep", required=True)
    e.add_argument("--model", required=True)
    e.add_argument("--held", default="r3_,b9_")
    e.add_argument("--level", type=int, default=9)
    e.add_argument("--seed", type=int, default=1)
    u = sub.add_parser("guide")
    u.add_argument("--prep", required=True)
    u.add_argument("--model", required=True)
    u.add_argument("--out", required=True)
    u.add_argument("--held", default="r3_,b9_")
    u.add_argument("--steps", type=int, default=20000)
    u.add_argument("--bs", type=int, default=1024)
    u.add_argument("--lr", type=float, default=3e-4)
    u.add_argument("--beta", type=float, default=1.0)
    u.add_argument("--wmax", type=float, default=20.0)
    u.add_argument("--rand", type=float, default=0.3)
    u.add_argument("--seed", type=int, default=0)
    y = sub.add_parser("dyn")
    y.add_argument("--prep", required=True)
    y.add_argument("--model", required=True)
    y.add_argument("--out", required=True)
    y.add_argument("--held", default="r3_,b9_")
    y.add_argument("--steps", type=int, default=20000)
    y.add_argument("--bs", type=int, default=1024)
    y.add_argument("--lr", type=float, default=1e-3)
    y.add_argument("--wq", type=float, default=0.1)
    y.add_argument("--seed", type=int, default=0)
    v = sub.add_parser("guide-eval")
    v.add_argument("--prep", required=True)
    v.add_argument("--model", required=True)
    v.add_argument("--guide", required=True)
    v.add_argument("--held", default="r3_,b9_")
    v.add_argument("--level", type=int, default=9)
    v.add_argument("--seed", type=int, default=1)
    c = sub.add_parser("compare")
    c.add_argument("--runs", required=True)
    k = sub.add_parser("critic")
    k.add_argument("--prep", required=True)
    k.add_argument("--model", required=True)
    k.add_argument("--out", required=True)
    k.add_argument("--held", default="r3_,b9_")
    k.add_argument("--steps", type=int, default=20000)
    k.add_argument("--bs", type=int, default=1024)
    k.add_argument("--lr", type=float, default=3e-4)
    k.add_argument("--scale", type=float, default=2.0)
    k.add_argument("--near", type=float, default=60.0)
    k.add_argument("--gview", action="store_true", help="the critic also sees the goal's view features")
    k.add_argument("--seed", type=int, default=0)
    ke = sub.add_parser("critic-eval")
    ke.add_argument("--prep", required=True)
    ke.add_argument("--model", required=True)
    ke.add_argument("--critic", required=True)
    ke.add_argument("--held", default="r3_,b9_")
    ke.add_argument("--level", type=int, default=9)
    ke.add_argument("--cands", type=int, default=256)
    ke.add_argument("--seed", type=int, default=1)
    o = sub.add_parser("coverage")
    o.add_argument("--runs", required=True)
    o.add_argument("--prep", default="runs/w1/prep")
    o.add_argument("--level", type=int, default=9)
    o.add_argument("--grid", type=float, default=500.0)
    o.add_argument("--band", type=float, default=250.0)
    l = sub.add_parser("look")
    l.add_argument("--run", required=True)
    l.add_argument("--n", type=int, default=25)
    a = p.parse_args()
    {"merge": merge, "critic": critic, "critic-eval": critic_eval, "compare": compare, "coverage": coverage, "look": look, "prep": prep, "fit": fit, "eval": evaluate, "guide": guide, "guide-eval": guide_eval, "dyn": dyn}[a.cmd](a)
