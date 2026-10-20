import argparse
import glob
import json
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, "/home/yezus/agent/runs/rl/build")
from eval_score import stages
from couch.agent.motor import Dyn, H, Store, onehot
from couch.agent.trigger import auc

RUNS = Path("/home/yezus/agent/runs")
OUT = RUNS / "s3/crl/gate"
DYN0 = RUNS / "s3/crl/dyn0.pt"
F_ = [25, 2, 2, 2, 2, 2, 2, 2, 2]
SL = np.array(Store.SLOTS) + 1
SCALE = torch.linspace(8, 60, H)[list(Store.SLOTS)]
JUMP = (0x03000880, 0x03000881, 0x01000882, 0x01000887, 0x01000883, 0x03000888)
LAND = ("hands/f1", "hands/f2", "hands/f3", "hands/f4", "hands/f5", "s3/x1S")
FORCED = LAND + ("hands/m7", "hands/x1", "hands/x2", "s3/x1F")
CALIB = ("hands/f1", "hands/f3", "hands/f4")
PROBE = {"raised_err": (41, 52), "a_effect": (7.5, 18), "flat_err": (20, 23)}
CTX = 152
ARM = {"A": 1, "U": 2}
GX = ("s3/x1K", "s3/x1F")


def held(b):
    return b % 6 == 5


def groups(ticks):
    return np.split(np.arange(len(ticks)), np.flatnonzero(ticks[1:] < ticks[:-1] - 100) + 1)


class Run:
    def __init__(self, name, root=RUNS):
        d = Path(root) / name
        self.name, self.n = name, json.load(open(d / "store/meta.json"))["n"]
        V = lambda c, dt, sh: np.memmap(d / f"store/{c}.bin", dt, "r").reshape(-1, self.n, *sh)
        self.tok, self.foot, self.pad, self.y, self.flag = V("tok", np.int8, (15, 20, 64)), V("foot", np.float16, (5,)), V("pad", np.int8, (9,)), V("y", np.float16, (4, 2)), V("flag", np.uint8, ())
        tick = V("tick", np.int64, ())
        R = self.R = min(len(self.tok), len(self.foot), len(self.pad), len(self.y), len(self.flag), len(tick))
        self.tk = tk = np.asarray(tick[:R, 0])
        cut = np.r_[0, np.flatnonzero(np.diff(tk) != 1) + 1, R]
        self.seg = list(zip(cut[:-1].tolist(), cut[1:].tolist()))
        self.launch = np.repeat(np.arange(len(self.seg)), np.diff(cut))
        self.start, self.end = cut[:-1][self.launch], cut[1:][self.launch]
        self.clock = np.cumsum(np.r_[0, np.diff(tk) < 0])
        fo = np.asarray(self.foot[:R:5], np.float32)
        own = np.stack([fo[..., 4] > 0.5, (fo[..., 3] < 0.3) & (fo[..., 4] < 0.3), fo[..., 3] > 0.5], -1)
        t = stages.telem(d / "telem")
        T, n = len(t["level"]), self.n
        ta, tw = (t["action"][:, :n].astype(np.int64) & 0x800) > 0, (t["action"][:, :n].astype(np.int64) & 0x1C0) == 0x0C0
        tel = np.stack([ta, tw, ~ta & ~tw & (t["level"][:, :n] >= 0)], -1)

        def corr(o, r0, r1):
            r = np.arange(-(-r0 // 5) * 5, r1, 5)
            r = r[(o + r - r0 >= 0) & (o + r - r0 < T)][:: max(1, len(r) // 4000)]
            if len(r) < 200:
                return -1.0
            a, b = tel[o + r - r0].reshape(-1, 3).astype(float), own[r // 5].reshape(-1, 3).astype(float)
            return float(sum(np.corrcoef(a[:, j], b[:, j])[0, 1] for j in range(3) if a[:, j].std() > 0 and b[:, j].std() > 0))

        files = {int(p.stem[1:]) for p in (d / "telem").glob("t*.npz")}
        self.trow, self.align, acc = np.full(R, -1, np.int64), [], 0
        for r0, r1 in self.seg:
            sc = {o: corr(o, r0, r1) for o in {acc, int(tk[r0])} | files}
            o = max(sc, key=sc.get)
            self.align.append({"rows": [r0, r1], "telem": o, "corr": round(sc[o], 3), "corr_pm1": [round(corr(o - 1, r0, r1), 3), round(corr(o + 1, r0, r1), 3)]})
            if sc[o] > 0.5:
                self.trow[r0:r1] = o + np.arange(r1 - r0)
            acc = o + (r1 - r0) + H
        ok = (self.trow >= 0) & (self.trow < T)
        g = lambda k, fill: np.where(ok.reshape((-1,) + (1,) * (t[k].ndim - 1)), t[k][np.clip(self.trow, 0, T - 1), :n], fill)
        self.lv, self.act, self.pos = g("level", -1), g("action", 0).astype(np.int64), g("pos", 0.0)
        self.wet = (self.act & 0x1C0) == 0x0C0
        self.moat = (self.lv == 16) & self.wet
        self.edge, sb = None, d / "sense.bin"
        if sb.exists() and 0 <= sb.stat().st_size // (2 * n) - R - H * (len(self.seg) - 1) <= 2 * H:
            s = np.fromfile(sb, np.uint8)
            s = s[:len(s) // (2 * n) * 2 * n].reshape(-1, n, 2)[..., 0]
            e = np.r_[np.zeros((1, n), bool), (s[1:] >= 128) & (s[:-1] < 128)]
            self.edge = e[np.arange(R) + H * self.launch]
        self.xp, p = np.zeros((0, 5), np.int64), d / "experiments.jsonl"
        if p.exists():
            ev = [json.loads(line) for line in open(p) if '"forced"' in line or '"xp"' in line]
            ev = np.array([(e["env"], e["tick"], e["kind"] == "xp", e.get("len", 0), ARM.get(e.get("xarm"), 0)) for e in ev if e.get("kind") in ("forced", "xp")], np.int64).reshape(-1, 5)
            gx, gs = groups(ev[:, 1]) if len(ev) else [], [np.flatnonzero(self.clock == c) for c in range(self.clock[-1] + 1)]
            rows, k = [], min(len(gx), len(gs))
            for ix, rs in zip(gx[len(gx) - k:], gs[len(gs) - k:]):
                j = np.clip(np.searchsorted(tk[rs], ev[ix, 1]), 0, len(rs) - 1)
                hit = tk[rs][j] == ev[ix, 1]
                rows.append(np.c_[rs[j[hit]], ev[ix][hit][:, [0, 2, 3, 4]]])
            self.xp = np.concatenate(rows) if rows else self.xp
        self.plan = None
        if (d / "plan.bin").exists():
            from couch.agent.scorer import ROW
            pl = np.fromfile(d / "plan.bin", ROW)
            pl = pl[:len(pl) // n * n].reshape(-1, n)
            self.plan = (pl["tick"][:, 0].astype(np.int64), pl["flag"])

    def full(self, r, b, L):
        from couch.agent.scorer import XP
        if self.plan is None:
            return np.zeros(len(r), bool)
        pt, fl = self.plan
        i = np.clip(np.searchsorted(pt, self.tk[r]), 0, len(pt) - 1)
        ok = (pt[i] == self.tk[r]) & (i + L <= len(pt))
        return np.array([o and bool((fl[j:j + l, e] & XP).all()) and pt[min(j + l, len(pt)) - 1] == pt[j] + l - 1 for o, j, l, e in zip(ok, i, L, b)])

    def fits(self, t, C=CTX):
        return (t - C + 1 >= self.start[t]) & (t + H < self.end[t])


def landings(run, bodies, ctx=CTX, ratio=None):
    A = np.asarray(run.pad[:run.R, :, 1]) > 0
    air, Y, rows = (run.act & 0x800) > 0, run.pos[..., 1], []
    for r0, r1 in run.seg:
        v = np.flatnonzero(run.lv[r0:r1].max(1) >= 0)
        if not len(v):
            continue
        R = r0 + v[-1] + 1 - 30
        for b in bodies:
            dd = np.diff(np.r_[0, air[r0:R, b].astype(int), 0])
            for s, e in zip(np.flatnonzero(dd == 1) + r0, np.flatnonzero(dd == -1) + r0):
                if s < r0 + 30 or e >= R or run.lv[s - 1, b] != run.lv[e, b] or run.lv[e, b] < 0 or run.wet[s - 1, b] or run.wet[e, b] or run.act[s, b] not in JUMP:
                    continue
                k = s - 1
                while k >= s - 6 and not A[k, b]:
                    k -= 1
                if k < s - 6:
                    continue
                while k > r0 and A[k - 1, b]:
                    k -= 1
                need = np.flatnonzero(SL >= e - k + 1)
                if not len(need) or k - ctx + 1 < r0:
                    continue
                yy = np.asarray(run.y[k, b, need[0]], np.float32)
                if not np.isfinite(yy).all() or float(run.foot[k, b, 2]) < 0.5:
                    continue
                r = float(Y[e, b] - Y[s - 1, b])
                if r >= 150 or abs(r) < 30:
                    rows.append({"b": int(b), "t": int(k), "sl": int(need[0]), "cls": int(r >= 150), "y": yy, "rise": r, "hold": int(np.argmin(A[k:, b]))})
    pos, neg = [r for r in rows if r["cls"]], [r for r in rows if not r["cls"]]
    if ratio:
        neg = [neg[i] for i in np.random.default_rng(0).choice(len(neg), min(len(neg), ratio * len(pos)), replace=False)]
    return pos + neg


def fetch(run, b, t, C):
    b, t = np.asarray(b)[:, None], np.asarray(t)
    i = np.maximum(t[:, None] + np.arange(-C + 1, 1)[None], run.start[t][:, None])
    tok = torch.from_numpy(np.ascontiguousarray(run.tok[i, b]))
    foot = torch.nan_to_num(torch.from_numpy(np.asarray(run.foot[i, b], np.float32)))
    return tok, foot, torch.from_numpy(np.asarray(run.pad[i[:, :-1], b], np.int64)), torch.from_numpy(np.asarray(run.flag[i, b], np.int64))


def chunks(run, b, t):
    return torch.from_numpy(np.asarray(run.pad[np.asarray(t)[:, None] + np.arange(H), np.asarray(b)[:, None]], np.int64))


def derange(n, seed):
    q, p = np.random.default_rng(seed).permutation(n), np.empty(n, np.int64)
    p[q] = np.roll(q, -1)
    return p


class DynM:
    C, B = 3, 256

    def __init__(self, path, dev):
        self.dev, self.net = dev, Dyn(F_).eval().to(dev)
        self.net.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["dyn"])

    def state(self, tok, foot, pad, flag):
        return self.net.init(tok[:, -3:], torch.cat([onehot(pad[:, -2], F_), onehot(pad[:, -1], F_)], -1), foot[:, -3:])

    def roll(self, s, fut):
        return {"foot": self.net.out(self.net.gru(onehot(fut, F_), s[None].contiguous())[0])}


class CRLM:
    B = 4

    def __init__(self, path, dev):
        from couch.agent.crl import CRL, pool
        self.dev, self.net, self.pool = dev, CRL.load(path, dev).eval(), pool
        self.C = CTX if self.net.belief else 4

    def state(self, tok, foot, pad, flag):
        e, b = self.net.context(tok, foot, torch.cat([pad, pad[:, -1:]], 1), flag)
        return self.net.start(e[:, -1], b[:, -2]), b[:, -2]

    def roll(self, s, fut):
        o, ev, lat, q, v = self.net.heads(self.net.roll(s[0], fut), s[1])
        return {"foot": o, "saw": ev[..., :3], "fade": ev[..., 3], "hit": ev[..., 4], "lat": lat, "q": q}

    def lat_target(self, tok0, tokk):
        return (self.pool(tokk.to(self.dev)) - self.pool(tok0.to(self.dev)) - self.net.mu[-1]) / self.net.sd[-1]


def load(path, dev):
    return CRLM(path, dev) if "crl" in torch.load(path, map_location="cpu", weights_only=False) else DynM(path, dev)


@torch.no_grad()
def predict(model, run, b, t, futs):
    out = [{} for _ in futs]
    for i in range(0, len(t), model.B):
        s = model.state(*(x.to(model.dev) for x in fetch(run, b[i:i + model.B], t[i:i + model.B], model.C)))
        for o, fut in zip(out, futs):
            for k, v in model.roll(s, fut[i:i + model.B].to(model.dev)).items():
                o.setdefault(k, []).append(v.float().cpu())
    return [{k: torch.cat(v) for k, v in o.items()} for o in out]


def med(x, seed=0, n=1000):
    x = np.asarray(x, float)
    bs = np.median(x[np.random.default_rng(seed).integers(0, len(x), (n, len(x)))], 1)
    return {"med": round(float(np.median(x)), 2), "ci90": [round(float(v), 2) for v in np.percentile(bs, [5, 95])], "n": int(len(x))}


def c1(models, runs, rows, seed=0):
    res, keep = {m: {} for m in models}, {}
    for cls, key in ((1, "raised"), (0, "flat")):
        parts = [(name, [r for r in rs if r["cls"] == cls]) for name, rs in rows.items()]
        parts = [(name, rs, np.array([r["b"] for r in rs]), np.array([r["t"] for r in rs])) for name, rs in parts if rs]
        if not parts:
            continue
        sel = [(name, r) for name, rs, _, _ in parts for r in rs]
        f = torch.cat([chunks(runs[name], b, t) for name, _, b, t in parts])
        na, ne = f.clone(), f.clone()
        na[..., 1], ne[..., 0] = 0, F_[0] // 2
        vs, yy, k = [f, na, ne, f[derange(len(f), seed + cls)]], np.stack([r["y"] for _, r in sel]), np.array([SL[r["sl"]] - 1 for _, r in sel])
        for m, model in models.items():
            preds, at = [], 0
            for name, rs, b, t in parts:
                preds.append(predict(model, runs[name], b, t, [v[at:at + len(t)] for v in vs]))
                at += len(t)
            ends = [torch.cat([p[j]["foot"] for p in preds]).numpy()[np.arange(len(sel)), k, :2] for j in range(4)]
            e1, e0, e2, ep = (np.linalg.norm(x - yy, axis=1) for x in ends)
            res[m][key] = {"err": med(e1), "err_noA": med(e0), "err_neutral": med(e2), "err_perm": med(ep), "a_effect": med(np.linalg.norm(ends[0] - ends[1], axis=1)),
                           "up_shift_mean": round(float((ends[0] - ends[1])[:, 1].mean()), 2), "perm_gap": round(float(np.median(ep) - np.median(e1)), 2),
                           "label_dy_mean": round(float(yy[:, 1].mean()), 2), "logged_closer_than_noA": round(float((e1 < e0).mean()), 3)}
            if cls:
                keep[m] = (sel, ends, yy)
    for r in res.values():
        r["pass"] = bool(r.get("raised") and r.get("flat") and r["raised"]["err"]["med"] <= 32 and r["raised"]["a_effect"]["med"] >= 30 and r["flat"]["err"]["med"] <= 25 and r["raised"]["perm_gap"] >= 10)
    return res, keep


def nll(saw, fu, ms):
    t3 = torch.stack([fu[..., 3], fu[..., 4], (1 - fu[..., 3] - fu[..., 4]).clamp_min(0)], -1).clamp_min(0)
    lw = -(t3 / t3.sum(-1, keepdim=True).clamp_min(1e-6) * saw.log_softmax(-1)).sum(-1)
    return (lw * ms).sum(1).numpy(), ms.sum(1).numpy()


def scores(o, run, b, t, model):
    y = torch.from_numpy(np.asarray(run.y[t, b], np.float32))
    f0 = torch.from_numpy(np.asarray(run.foot[t, b], np.float32))
    fut = t[:, None] + 1 + np.arange(H)
    fu = torch.from_numpy(np.asarray(run.foot[fut, b[:, None]], np.float32))
    m = torch.isfinite(y[..., 0]) & (f0[:, 2] > 0.5)[:, None]
    lf = F.smooth_l1_loss(o["foot"][:, list(Store.SLOTS), :2] / SCALE[None, :, None], torch.nan_to_num(y, posinf=0.0, neginf=0.0) / SCALE[None, :, None], reduction="none").sum(-1)
    ms = torch.isfinite(fu[..., 3]) & (fu[..., 2] > 0.5) & (f0[:, 2] > 0.5)[:, None]
    fu = torch.nan_to_num(fu)
    ls = F.binary_cross_entropy_with_logits(o["foot"][..., 2], (fu[..., 3] + fu[..., 4]).clamp(0, 1), reduction="none")
    out = {"foot_sum": (lf * m).sum(1).numpy(), "foot_n": m.sum(1).numpy(), "sup_sum": (ls * ms).sum(1).numpy(), "sup_n": ms.sum(1).numpy(), "moat": run.moat[t, b]}
    if "saw" in o:
        out["saw_sum"], out["saw_n"] = nll(o["saw"], fu, ms)
    if "lat" in o:
        tgt = model.lat_target(*(torch.from_numpy(np.ascontiguousarray(run.tok[t + dt, b])) for dt in (0, H))).cpu()
        out["lat19"] = ((o["lat"][:, -1] - tgt) ** 2).mean(-1).numpy()
    if "fade" in o:
        out["fade_p"], out["fade_y"] = torch.sigmoid(o["fade"][:, -1]).numpy(), np.asarray(run.flag[fut, b[:, None]]).any(1)
    if "hit" in o and run.edge is not None:
        out["hit_p"], out["hit_y"] = torch.sigmoid(o["hit"][:, -1]).numpy(), run.edge[fut, b[:, None]].any(1)
    return out


def evaluate(model, runs, rows, perm=None):
    parts = [(name, rs[:, 1], rs[:, 0]) for name, rs in rows.items() if len(rs)]
    f = torch.cat([chunks(runs[name], b, t) for name, b, t in parts])
    f, acc, at = f if perm is None else f[perm], [], 0
    for name, b, t in parts:
        acc.append(scores(predict(model, runs[name], b, t, [f[at:at + len(t)]])[0], runs[name], b, t, model))
        at += len(t)
    keys = set.intersection(*(set(a) for a in acc))
    return {k: np.concatenate([a[k] for a in acc]) for k in keys}


def mean(s, k, mask=None):
    m = np.ones(len(s[k + "_sum"]), bool) if mask is None else mask
    return round(float(s[k + "_sum"][m].sum() / max(1, s[k + "_n"][m].sum())), 4)


def aucs(s, key):
    return round(auc(s[key + "_p"], s[key + "_y"]), 4) if key + "_p" in s else None


def forced_rows(runs, course=False):
    out = {}
    for name, run in runs.items():
        x = run.xp[held(run.xp[:, 1]) & run.fits(run.xp[:, 0])] if len(run.xp) else run.xp
        out[name] = x[run.lv[x[:, 0], x[:, 1]] == 9] if course else x
    return out


def course_rows(runs, per=600, seed=0):
    rng, out = np.random.default_rng(seed), {}
    for name, run in runs.items():
        if run.edge is None:
            continue
        hb = np.flatnonzero(held(np.arange(run.n)))
        r, c = np.nonzero(run.edge[:, hb])
        ts, bs = (rng.integers(CTX, run.R - H - 1, 20 * per), r - rng.integers(1, H + 1, len(r))), (rng.choice(hb, 20 * per), hb[c])
        pick = []
        for t, b in zip(ts, bs):
            ok = (t >= 0) & (t < run.R)
            t, b = t[ok], b[ok]
            ok = run.fits(t) & (run.lv[t, b] == 9)
            pick.append(np.c_[t[ok], b[ok]][rng.permutation(int(ok.sum()))[:per]])
        out[name] = np.unique(np.concatenate(pick), axis=0)
    return out


def boot(p, q, y, n=200, seed=0):
    i = np.random.default_rng(seed).integers(0, len(y), (n, len(y)))
    return [round(float(x), 4) for x in np.nanpercentile([auc(p[j], y[j]) - auc(q[j], y[j]) for j in i], [5, 95])]


def c2(models, runs, rows, base):
    res, n = {}, sum(len(v) for v in rows.values())
    perm = derange(n, 7)
    for m, model in models.items():
        lg, pm = evaluate(model, runs, rows), evaluate(model, runs, rows, perm)
        nm = ~lg["moat"]
        r = {"rows": n, "label_rows": int((lg["foot_n"] > 0).sum()), "moat_share": round(float(lg["moat"].mean()), 3),
             "foot": [mean(lg, "foot"), mean(pm, "foot")], "foot_nonmoat": [mean(lg, "foot", nm), mean(pm, "foot", nm)], "sup": [mean(lg, "sup"), mean(pm, "sup")]}
        r |= {"foot_gain": round(1 - r["foot"][0] / r["foot"][1], 4), "foot_gain_nonmoat": round(1 - r["foot_nonmoat"][0] / r["foot_nonmoat"][1], 4), "sup_gain_nats": round(r["sup"][1] - r["sup"][0], 4)}
        if "saw_sum" in lg:
            r |= {"saw": [mean(lg, "saw"), mean(pm, "saw")], "saw_gain_nats": round(mean(pm, "saw") - mean(lg, "saw"), 4), "saw_gain_nats_nonmoat": round(mean(pm, "saw", nm) - mean(lg, "saw", nm), 4)}
        if "lat19" in lg:
            r |= {"lat19": [round(float(lg["lat19"].mean()), 5), round(float(pm["lat19"].mean()), 5)], "lat19_gain": round(float(1 - lg["lat19"].mean() / pm["lat19"].mean()), 4)}
        res[m] = r
    for r in res.values():
        r["foot_vs_base"] = round(r["foot"][0] / res[base]["foot"][0] - 1, 4)
        r["pass"] = bool(r["foot_gain"] >= 0.10 and r.get("saw_gain_nats", -1) >= 0.02 and r.get("lat19_gain", -1) >= 0.02 and r["foot_gain_nonmoat"] > 0
                         and r.get("saw_gain_nats_nonmoat", -1) > 0 and r["foot_vs_base"] <= 0.02)
    return res


def c3(model, twin, runs, rows):
    res, ss = {}, {}
    for m, net in (("model", model), ("twin", twin)):
        if net is not None:
            s = ss[m] = evaluate(net, runs, rows)
            res[m] = {"rows": int(len(s["foot_sum"])), "hits": int(s["hit_y"].sum()) if "hit_y" in s else None, "hit_auc": aucs(s, "hit"), "foot": mean(s, "foot")}
    if twin is not None:
        a, w = res["model"], res["twin"]
        if a["hit_auc"] is not None and w["hit_auc"] is not None:
            res["hit_gap_ci90"] = boot(ss["model"]["hit_p"], ss["twin"]["hit_p"], ss["model"]["hit_y"])
        res["pass"] = bool((a["hit_auc"] is not None and w["hit_auc"] is not None and a["hit_auc"] - w["hit_auc"] >= 0.02) or a["foot"] <= 0.97 * w["foot"])
    return res


def gv(models, runs, rows):
    res, n = {}, sum(len(v) for v in rows.values())
    perm = derange(n, 11)
    for m, model in models.items():
        lg, pm = evaluate(model, runs, rows), evaluate(model, runs, rows, perm)
        res[m] = {"rows": n}
        for k in ("hit", "fade"):
            if k + "_p" in lg:
                r = res[m][k] = {"positives": int(lg[k + "_y"].sum()), "auc": aucs(lg, k), "auc_perm": aucs(pm, k)}
                r["pass"] = bool(r["auc"] == r["auc"] and r["auc"] >= 0.70 and r["auc"] - r["auc_perm"] >= 0.03)
                if r["auc"] == r["auc"]:
                    r["gap_ci90"] = boot(lg[k + "_p"], pm[k + "_p"], lg[k + "_y"])
    return res


def gx_rows(runs):
    out, info = {}, {}
    for name in GX:
        run = runs.get(name)
        if run is None or not len(run.xp):
            continue
        x = run.xp[(run.xp[:, 2] == 1) & held(run.xp[:, 1])]
        f = run.full(x[:, 0], x[:, 1], x[:, 3])
        x = x[f & run.fits(x[:, 0])]
        out[name], info[name] = x, {"held_xp": int(len(f)), "full": int(f.sum()), "rows": int(len(x))}
    return out, info


@torch.no_grad()
def gx(models, runs, rows):
    acc, meta = {m: [] for m in models}, []
    B = min(m.B for m in models.values())
    for name, rs in rows.items():
        run = runs[name]
        for i in range(0, len(rs), B):
            t, b = rs[i:i + B, 0], rs[i:i + B, 1]
            tok, foot, pad, flag = fetch(run, b, t, max(m.C for m in models.values()))
            f = chunks(run, b, t)
            na = f.clone()
            na[..., 1] = 0
            y = torch.from_numpy(np.asarray(run.y[t, b], np.float32))
            fin = torch.isfinite(y[..., 0])
            fu = torch.from_numpy(np.asarray(run.foot[t[:, None] + 1 + np.arange(H), b[:, None]], np.float32))
            ms = torch.isfinite(fu[..., 3]) & (fu[..., 2] > 0.5) & torch.from_numpy(np.asarray(run.foot[t, b, 2], np.float32) > 0.5)[:, None]
            last = torch.where(fin, torch.arange(4), -1).max(1).values
            dy = torch.where(last >= 0, y[torch.arange(len(t)), last.clamp_min(0), 1], torch.zeros(len(t)))
            meta.append(np.c_[(run.act[t[:, None] + 1 + np.arange(H), b[:, None]] & 0x800).any(1) > 0, (last >= 0).numpy(), (dy <= -25).numpy() & (last >= 0).numpy(), (f[..., 1] > 0).any(1).numpy(), rs[i:i + B, 4]])
            for m, model in models.items():
                C = model.C
                s = model.state(tok[:, -C:].to(model.dev), foot[:, -C:].to(model.dev), pad[:, -(C - 1):].to(model.dev), flag[:, -C:].to(model.dev))
                o1, o0 = ({k: v.float().cpu() for k, v in model.roll(s, x.to(model.dev)).items()} for x in (f, na))
                p1, p0 = o1["foot"][:, SL - 1, :2], o0["foot"][:, SL - 1, :2]
                e = torch.where(fin, (p1 - torch.nan_to_num(y, posinf=0.0, neginf=0.0)).norm(dim=-1), torch.zeros(()))
                r = np.c_[(e.sum(1) / fin.sum(1).clamp_min(1)).numpy(), (p1 - p0).norm(dim=-1).mean(1).numpy()]
                acc[m].append(np.c_[r, np.c_[nll(o1["saw"], torch.nan_to_num(fu), ms)] if "saw" in o1 else np.full((len(t), 2), np.nan)])
    meta = np.concatenate(meta)
    air, lab, up, hasA, arm = (meta[:, k].astype(bool) if k < 4 else meta[:, k] for k in range(5))
    return {m: np.concatenate(v) for m, v in acc.items()}, {"all": np.ones(len(air), bool), "air": air, "ground": ~air, "raised": up, "flat": lab & ~up, "armA": arm == 1, "armU": arm == 2}, lab, hasA


def gx_report(r, splits, lab, hasA, ref=None, seed=0):
    out = {}
    for k, m in splits.items():
        e, a = r[m & lab, 0], r[m & hasA, 1]
        out[k] = {"rows": int(m.sum()), "err": med(e) if len(e) else None, "a_effect": med(a) if len(a) else None}
        if np.isfinite(r[m, 2]).all() and m.any():
            i = np.random.default_rng(seed).integers(0, m.sum(), (1000, m.sum()))
            sm, sn = r[m, 2], r[m, 3]
            out[k]["nll"] = {"mean": round(float(sm.sum() / max(1, sn.sum())), 4), "ci90": [round(float(v), 4) for v in np.percentile(sm[i].sum(1) / np.maximum(1, sn[i].sum(1)), [5, 95])]}
        if ref is not None and len(e):
            out[k]["d_err_vs_ref"] = med(r[m & lab, 0] - ref[m & lab, 0])
            out[k]["d_aeff_vs_ref"] = med(r[m & hasA, 1] - ref[m & hasA, 1]) if len(a) else None
    return out


def films(root, b):
    out, last = [], None
    for f in sorted((Path(root) / "episodes").glob(f"e{b:02d}_*.npz")):
        ft = np.load(f)["film_tick"]
        if len(ft):
            if last is None or ft[0] < last:
                out.append([])
            out[-1].append((int(ft[0]), int(ft[-1]), f))
            last = int(ft[-1])
    return out


def frame(run, b, r, cache):
    fg = cache.setdefault((run.name, b), films(RUNS / run.name, b))
    g = len(fg) - (run.clock[-1] + 1) + run.clock[r]
    for lo, hi, f in fg[g] if 0 <= g < len(fg) else []:
        if lo <= run.tk[r] <= hi:
            z = np.load(f)
            k = int(np.flatnonzero(z["film_tick"] == run.tk[r])[0])
            return cv2.resize(cv2.imdecode(np.frombuffer(z["film_jpg"][z["film_off"][k]:z["film_off"][k + 1]].tobytes(), np.uint8), cv2.IMREAD_COLOR), (640, 480), interpolation=cv2.INTER_NEAREST)
    return None


def sheet(keep, runs, base, path, count=8, seed=1):
    (sel, ends, yy), bends = keep["model"], keep[base][1] if base != "model" else None
    cache, picked = {}, []
    P = lambda p: (int(round(float(p[0]) * 2)), int(round(float(p[1]) * 2)))
    for i in np.random.default_rng(seed).permutation(len(sel)):
        name, r = sel[i]
        run, land = runs[name], r["t"] + SL[r["sl"]]
        a, z = frame(run, r["b"], r["t"], cache), frame(run, r["b"], land, cache)
        if a is None or z is None:
            continue
        f0, fz = np.asarray(run.foot[r["t"], r["b"], :2], np.float32), np.asarray(run.foot[land, r["b"], :2], np.float32)
        cv2.circle(a, P(f0), 6, (255, 255, 255), 2)
        cv2.circle(a, P(f0 + yy[i]), 7, (0, 255, 0), -1)
        cv2.drawMarker(a, P(f0 + ends[0][i]), (0, 0, 255), cv2.MARKER_TILTED_CROSS, 18, 3)
        cv2.drawMarker(a, P(f0 + ends[1][i]), (255, 255, 0), cv2.MARKER_TILTED_CROSS, 18, 3)
        if bends is not None:
            cv2.drawMarker(a, P(f0 + bends[0][i]), (0, 255, 255), cv2.MARKER_DIAMOND, 12, 2)
        if np.isfinite(fz).all():
            cv2.circle(z, P(fz), 7, (0, 255, 0), 2)
        cap = np.zeros((26, 1280, 3), np.uint8)
        cv2.putText(cap, f"{name} b{r['b']} row {r['t']} A held {r['hold']} rise {r['rise']:.0f}u  err logged {np.linalg.norm(ends[0][i] - yy[i]):.0f}px  noA {np.linalg.norm(ends[1][i] - yy[i]):.0f}px  "
                    f"shift {np.linalg.norm(ends[0][i] - ends[1][i]):.0f}px  | right: +{SL[r['sl']]} ticks", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        picked.append(np.vstack([cap, np.hstack([a, z])]))
        if len(picked) == count:
            break
    if not picked:
        return None
    key = np.zeros((30, 1280, 3), np.uint8)
    cv2.putText(key, "white: foot at jump start, green: real standing endpoint, red X: predicted for the logged chunk, cyan X: predicted with A removed" + (", yellow: base, logged" if bends is not None else ""),
                (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    cv2.imwrite(str(path), np.vstack([key] + picked), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return str(path)


def lineage(path):
    m = re.match(r"crl_(?:([A-Za-z]+)_)?s(\d+)$", Path(path).stem)
    return (m.group(1) or "main", int(m.group(2))) if m else (Path(path).stem, -1)


def many(a, dev):
    paths = list(dict.fromkeys(p for g_ in a.many.split(",") for p in sorted(glob.glob(g_), key=lambda q: lineage(q)[1])))
    runs = {nm: Run(nm) for nm in GX if (RUNS / nm / "store/meta.json").exists()}
    rows, info = gx_rows(runs)
    print("G-X rows", info, flush=True)
    models = {Path(q).stem: load(q, dev) for q in paths}
    res, splits, lab, hasA = gx(models, runs, rows)
    ref = Path(paths[0]).stem
    curve = [{"ckpt": q, "lineage": lineage(q)[0], "step": lineage(q)[1]} | gx_report(res[Path(q).stem], splits, lab, hasA, None if Path(q).stem == ref else res[ref]) for q in paths]
    out = Path(a.out or OUT)
    out.mkdir(parents=True, exist_ok=True)
    json.dump({"ref": paths[0], "rows": info, "splits": {k: int(v.sum()) for k, v in splits.items()}, "labelled": int(lab.sum()), "with_A": int(hasA.sum()), "curve": curve}, open(out / "gx_curve.json", "w"), indent=1)
    for c in curve:
        e, x, d = c["all"]["err"], c["all"]["a_effect"], c["all"].get("d_err_vs_ref")
        print(f"{c['lineage']:5s} s{c['step']:<7d} rows {c['all']['rows']} err {e['med']} {e['ci90']} aeff {x['med']} {x['ci90']} raised err {c['raised']['err']['med'] if c['raised']['err'] else None} nll {c['all'].get('nll', {}).get('mean')}"
              + (f" d_err {d['med']} {d['ci90']}" if d else ""), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(DYN0))
    ap.add_argument("--base", default=str(DYN0))
    ap.add_argument("--twin", default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=None)
    ap.add_argument("--calib", type=int, default=0)
    ap.add_argument("--only", default="c1,c2,c3,v")
    ap.add_argument("--many", default=None, help="comma-separated checkpoint globs: G-X only, every checkpoint on identical rows, paired against the first; writes gx_curve.json")
    a = ap.parse_args()
    torch.set_num_threads(16)
    t0, dev, only = time.time(), torch.device(a.device), set(a.only.split(","))
    if dev.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(3.5 * 2 ** 30 / torch.cuda.get_device_properties(dev).total_memory, dev)
    if a.many:
        many(a, dev)
        print("seconds", round(time.time() - t0, 1), flush=True)
        return
    out = Path(a.out or OUT / Path(a.ckpt).stem)
    out.mkdir(parents=True, exist_ok=True)
    runs = {nm: Run(nm) for nm in (CALIB if a.calib else FORCED + (GX if "gx" in only else ())) if (RUNS / nm / "store/meta.json").exists()}
    for nm, run in runs.items():
        print(nm, "rows", run.R, "launches", len(run.seg), "telem", [(x["telem"], x["corr"]) for x in run.align], "sense", run.edge is not None, "xp", len(run.xp), flush=True)
    models = {"model": load(a.ckpt, dev)}
    if Path(a.base).resolve() != Path(a.ckpt).resolve():
        models["base"] = load(a.base, dev)
    base = "base" if "base" in models else "model"
    rep = {"ckpt": a.ckpt, "base": a.base, "twin": a.twin, "align": {nm: r.align for nm, r in runs.items()}}
    if a.calib:
        rep["calib"] = {}
        for nm in CALIB:
            r = c1(models, runs, {nm: landings(runs[nm], range(runs[nm].n), ctx=1, ratio=3)})[0]["model"]
            got = {"raised_err": r["raised"]["err"]["med"], "a_effect": r["raised"]["a_effect"]["med"], "flat_err": r["flat"]["err"]["med"], "raised_n": r["raised"]["err"]["n"], "flat_n": r["flat"]["err"]["n"]}
            got["within_3px_of_probe"] = bool(all(PROBE[k][0] - 3 <= got[k] <= PROBE[k][1] + 3 for k in PROBE))
            rep["calib"][nm] = got
            print("calib", nm, got, flush=True)
        rep["calib_pass"] = bool(all(v["within_3px_of_probe"] for v in rep["calib"].values()))
    else:
        if "c1" in only:
            res, keep = c1(models, runs, {nm: landings(runs[nm], [b for b in range(runs[nm].n) if held(b)]) for nm in LAND if nm in runs})
            rep["G-C1"], rep["sheet"] = res, sheet(keep, runs, base, out / "landings.jpg")
            print("G-C1", json.dumps(res), flush=True)
        if "c2" in only:
            rep["G-C2"] = c2(models, runs, forced_rows({nm: runs[nm] for nm in FORCED if nm in runs}), base)
            print("G-C2", json.dumps(rep["G-C2"]), flush=True)
        if "c3" in only:
            rep["G-C3"] = c3(models["model"], load(a.twin, dev) if a.twin else None, runs, course_rows({nm: runs[nm] for nm in FORCED if nm in runs}))
            print("G-C3", json.dumps(rep["G-C3"]), flush=True)
        if "v" in only:
            rep["G-V"] = gv(models, runs, forced_rows({nm: runs[nm] for nm in FORCED if nm in runs}, course=True))
            print("G-V", json.dumps(rep["G-V"]), flush=True)
        if "gx" in only:
            rows, info = gx_rows(runs)
            res, splits, lab, hasA = gx(models, runs, rows)
            rep["G-X"] = {"rows": info} | {m: gx_report(res[m], splits, lab, hasA, None if m == base else res[base]) for m in models}
            print("G-X", json.dumps(rep["G-X"]), flush=True)
        c1p, c2p = rep.get("G-C1", {}).get("model", {}).get("pass", False), rep.get("G-C2", {}).get("model", {}).get("pass", False)
        rep["ship"] = "live arms, read as button consequences" if c1p and c2p else ("live arms, read as a navigation model" if c2p else "no live arm: FAILED entry, keep the checkpoint")
        print("ship:", rep["ship"], flush=True)
    rep["seconds"] = round(time.time() - t0, 1)
    json.dump(rep, open(out / ("calib.json" if a.calib else "gate.json"), "w"), indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))
    print("wrote", out, "seconds", rep["seconds"], flush=True)


if __name__ == "__main__":
    main()
