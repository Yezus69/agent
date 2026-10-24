import copy
import json
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from couch.agent.motor import DEATH, EXIT, H, heat, layout, onehot, tokmap
from couch.perception.entities import SLOTS

HZ, KS, VERSION, WITHIN = (5, 10, 20, 50), (5, 10, 20), 1, 200
UNKNOWN, MEASURED, PREDICTED = 0, 1, 2
NOGOAL, POINT, ENTITY = 0, 1, 2
CAPTURE, PUBLISH, DECISION = 0, 1, 2
STATE, HISTORY, KEPT = 1, 2, 4
DECIDED = ("tick", "goal", "gunc", "geid", "gkind", "plan", "planned", "models", "ack", "t")


def wdtype(nf, slots=SLOTS):
    return np.dtype([("tick", "<i8"), ("win", "<i8"), ("rev", "<i4"), ("pwin", "<i8"), ("S", "<f4", (4, 4)), ("sunc", "<f4"),
                     ("xyz", "<f4", (3,)), ("unc", "<f4"), ("status", "u1"),
                     ("eid", "<i8", (slots,)), ("exyz", "<f4", (slots, 3)), ("eunc", "<f4", (slots,)), ("estatus", "u1", (slots,)),
                     ("goal", "<f4", (3,)), ("gunc", "<f4"), ("geid", "<i8"), ("gkind", "u1"), ("plan", "i1", (H, nf)), ("planned", "u1"),
                     ("models", "<i8", (2,)), ("ack", "u1"), ("t", "<f8", (3,)), ("valid", "u1")])


def cdtype(nf, slots=SLOTS):
    L, Z = len(HZ), HZ[-1]
    return np.dtype([("cid", "<i8"), ("body", "<i2"), ("instance", "<i4"), ("episode", "<i4"), ("row", "<i8"), ("tick", "<i8"),
                     ("kids", "<i8", (3,)), ("win", "<i8"), ("rev", "<i4"), ("models", "<i8", (2,)),
                     ("goal", "<f4", (3,)), ("gunc", "<f4"), ("geid", "<i8"), ("gkind", "u1"),
                     ("plan", "i1", (H, nf)), ("pads", "i1", (Z, nf)), ("ack", "u1", (Z,)), ("kept", "u1"), ("dur", "<f4", (L,)),
                     ("s0", "<f4", (3,)), ("u0", "<f4"), ("st0", "u1"), ("wend", "<i8", (L,)), ("rend", "<i4", (L,)), ("xend", "<f4", (L, 3)),
                     ("disp", "<f4", (L, 3)), ("vel", "<f4", (L, 3)), ("dunc", "<f4", (L,)), ("dok", "u1", (L,)),
                     ("eid", "<i8", (slots,)), ("e0", "<f4", (slots, 3)), ("roff0", "<f4", (slots, 3)), ("ru0", "<f4", (slots,)),
                     ("eend", "<f4", (L, slots, 3)), ("roff", "<f4", (L, slots, 3)), ("rvel", "<f4", (L, slots, 3)), ("runc", "<f4", (L, slots)), ("rok", "u1", (L, slots)),
                     ("mode", "<f4", (L, 3)), ("air", "<f4", (L,)), ("wet", "<f4", (L,)), ("ev", "u1", (L,)),
                     ("cut", "u1"), ("cens", "u1", (L,)), ("valid", "u1")])


def blank(dt, n):
    r = np.zeros(n, dt)
    r["win"] = r["pwin"] = r["eid"] = r["geid"] = -1
    r["S"] = np.eye(4, dtype=np.float32)
    r["sunc"] = r["unc"] = r["eunc"] = r["gunc"] = np.inf
    r["xyz"] = r["exyz"] = r["goal"] = np.nan
    r["t"] = np.nan
    return r


class Win:
    def __init__(self, store, slots=SLOTS):
        self.store, self.n = store, store.n
        self.dt = wdtype(store.cols["pad"][1][0], slots)
        self.rdt = np.dtype([("row", "<i8"), ("body", "<i2"), ("rec", self.dt)])
        self.path, self.rpath, mp = store.root / "win.bin", store.root / "win_rev.bin", store.root / "win.json"
        meta = {"version": VERSION, "n": self.n, "slots": slots, "descr": repr(self.dt.descr)}
        if mp.exists() and json.load(open(mp)) != meta:
            raise ValueError(f"window store {mp} was written with a different layout")
        json.dump(meta, open(mp, "w"))
        size = self.n * self.dt.itemsize
        have = self.path.stat().st_size // size if self.path.exists() else 0
        with open(self.path, "r+b" if self.path.exists() else "wb") as fh:
            fh.truncate(min(have, store.rows) * size)
            fh.seek(0, 2)
            if store.rows > have:
                fh.write(blank(self.dt, self.n * (store.rows - have)).tobytes())
        self.rows, self.pend = store.rows, {}
        self.fh, self.rh = open(self.path, "ab"), open(self.rpath, "ab")
        store.ext.append(self)

    def put(self, tick, rec):
        self.pend[int(tick)] = np.array(rec, self.dt).reshape(self.n)

    def ack(self, tick, ok):
        r = self.pend.get(int(tick))
        if r is not None:
            r["ack"] = np.asarray(ok, np.uint8)

    def added(self, cols):
        tick = int(np.asarray(cols.get("tick", -1)).reshape(-1)[0])
        r = self.pend.pop(tick, None)
        if r is None:
            r = blank(self.dt, self.n)
            r["tick"] = tick
        for k in [k for k in self.pend if k < tick]:
            del self.pend[k]
        self.fh.write(r.tobytes())
        self.fh.flush()
        self.rows += 1

    def revise(self, row, body, rev, **fields):
        if set(fields) & set(DECIDED):
            raise ValueError(f"a correction cannot rewrite what was decided: {sorted(set(fields) & set(DECIDED))}")
        x = np.zeros(1, self.rdt)
        x["row"], x["body"], x["rec"] = row, body, self.view()[row, body]
        for k, v in fields.items():
            x["rec"][k] = v
        x["rec"]["rev"] = rev
        self.rh.write(x.tobytes())
        self.rh.flush()

    def view(self, latest=False):
        return wview(self.path, self.rpath, self.dt, self.n, latest)

    def close(self):
        self.fh.close()
        self.rh.close()


def wview(path, rpath, dt, n, latest=False):
    rows = Path(path).stat().st_size // (n * dt.itemsize) if Path(path).exists() else 0
    v = np.memmap(path, dt, "r", shape=(rows, n)) if rows else np.zeros((0, n), dt)
    if not latest or not Path(rpath).exists():
        return v
    fix = np.fromfile(rpath, np.dtype([("row", "<i8"), ("body", "<i2"), ("rec", dt)]))
    fix = fix[fix["row"] < rows]
    if not len(fix):
        return v
    v = np.array(v)
    for f in fix[np.argsort(fix["rec"]["rev"], kind="stable")]:
        if f["rec"]["rev"] >= v[f["row"], f["body"]]["rev"]:
            v[f["row"], f["body"]] = f["rec"]
    return v


class Disk:
    def __init__(self, root, slots=SLOTS):
        self.root = Path(root)
        meta = json.load(open(self.root / "meta.json"))
        self.n, self.factors = meta["n"], meta["factors"]
        self.cols, self.dt = layout(self.factors), wdtype(len(self.factors), slots)

    def view(self, c):
        dt, shape = self.cols[c]
        f = self.root / {"ent": "../entities.bin"}.get(c, f"{c}.bin")
        rows = f.stat().st_size // (self.n * np.dtype(dt).itemsize * int(np.prod(shape)))
        return np.memmap(f, dt, "r", shape=(rows, self.n, *shape)) if rows else np.zeros((0, self.n, *shape), dt)

    def win(self, latest=True):
        return wview(self.root / "win.bin", self.root / "win_rev.bin", self.dt, self.n, latest)


def sc(G):
    return np.abs(np.linalg.det(G[..., :3, :3])) ** (1 / 3)


def app(M, p):
    return np.einsum("...ij,...j->...i", M[..., :3, :3], p) + M[..., :3, 3]


def episodes(flag, ev, tick=None):
    term = (np.asarray(ev) & (DEATH | EXIT)) > 0
    cut = np.concatenate([np.zeros((1,) + term.shape[1:], bool), term[:-1]]) | np.asarray(flag).astype(bool)
    if tick is not None:
        cut[1:] |= np.diff(np.asarray(tick), axis=0) != 1
    return np.cumsum(cut, 0)


def links(w):
    ch = np.zeros(w.shape, bool)
    ch[1:] = w["win"][1:] != w["win"][:-1]
    prev = np.concatenate([w["win"][:1], w["win"][:-1]])
    ok = ch & (w["pwin"] == prev) & (prev >= 0) & (w["win"] >= 0) & np.isfinite(w["S"]).all((-1, -2)) & np.isfinite(w["sunc"])
    return ch, ok


def bound(w, q=95):
    s = np.asarray(w["sunc"])[links(w)[1]]
    return (float(np.percentile(s, q)) if len(s) else float("inf")), int(len(s))


def chain(w, ep, lim):
    ch, ok = links(w)
    ok &= w["sunc"] <= lim
    brk = (ch & ~ok) | (w["win"] < 0)
    brk[1:] |= ep[1:] != ep[:-1]
    brk[0] = True
    at = np.flatnonzero(brk | ch)
    Gs, Cs = np.empty((len(at), 4, 4)), np.empty(len(at))
    S, su, g, c = w["S"].astype(np.float64), w["sunc"].astype(np.float64), np.eye(4), 0.0
    for q, k in enumerate(at):
        if brk[k]:
            g, c = np.eye(4), 0.0
        else:
            c, g = c + (sc(g) * su[k]) ** 2, g @ S[k]
        Gs[q], Cs[q] = g, c
    ix = np.searchsorted(at, np.arange(len(w)), "right") - 1
    return Gs[ix], Cs[ix], np.cumsum(brk)


def mode(foot):
    f = np.asarray(foot, np.float32)
    m = np.stack([f[..., 3], f[..., 4], np.clip(1 - f[..., 3] - f[..., 4], 0, 1)], -1)
    return np.where((f[..., 2] >= 0.5)[..., None], m, np.nan)


def label(w, foot, ev, flag, pad, lo=2, hi=None, stride=1, lim=None, bodies=None):
    R, n = w.shape[:2]
    hi, lo = R if hi is None else min(hi, R), max(lo, 2)
    lim = bound(w)[0] if lim is None else lim
    a, b = lo - 2, min(hi + HZ[-1] + 1, R)
    t0, out = np.arange(lo, hi, stride) - a, [np.zeros(0, cdtype(pad.shape[-1], w.dtype["eid"].shape[0]))]
    for e in (range(n) if bodies is None else bodies) if len(t0) else ():
        ep = episodes(flag[:b, e], ev[:b, e], w["tick"][:b, e])[a:]
        out.append(label1(np.asarray(w[a:b, e]), mode(foot[a:b, e]), np.asarray(ev[a:b, e]), ep, np.asarray(pad[a:b, e]), t0, a, e, lim))
    return np.concatenate(out)


def label1(w, md, ev, ep, pad, t0, a, e, lim):
    R, N, Z, ar = len(w), len(t0), HZ[-1], np.arange(len(t0))
    r = np.zeros(N, cdtype(pad.shape[-1], w["eid"].shape[-1]))
    for k in ("xend", "disp", "vel", "eend", "roff", "rvel", "mode", "air", "wet", "dur", "e0", "roff0"):
        r[k] = np.nan
    r["dunc"] = r["runc"] = r["ru0"] = np.inf
    r["wend"] = -1
    G, C, seg = chain(w, ep, lim)
    Gi, s0, x0, st0, u0 = np.linalg.inv(G[t0]), sc(G[t0]), w["xyz"][t0].astype(np.float64), w["status"][t0], w["unc"][t0].astype(np.float64)
    r["cid"], r["body"], r["instance"], r["episode"], r["row"], r["tick"] = (np.int64(e) << 40) | (t0 + a), e, e, ep[t0], t0 + a, w["tick"][t0]
    r["kids"] = np.stack([w["win"][t0 - 2], w["win"][t0 - 1], w["win"][t0]], 1)
    for k in ("win", "rev", "models", "goal", "gunc", "geid", "gkind", "plan"):
        r[k] = w[k][t0]
    r["s0"], r["u0"], r["st0"] = x0, u0, st0
    off = t0[:, None] + np.arange(Z)
    oc = np.minimum(off, R - 1)
    same = (off < R) & (ep[oc] == ep[t0][:, None])
    r["pads"], r["ack"] = np.where(same[..., None], pad[oc], 0), np.where(same, w["ack"][oc], 0)
    eq = (pad[oc[:, :H]] == w["plan"][t0]).all(-1) & same[:, :H] & (w["ack"][oc[:, :H]] > 0) & (w["planned"][t0] > 0)[:, None]
    r["kept"] = np.cumprod(eq, 1).sum(1)
    tk = t0[:, None] + np.arange(1, Z + 1)
    cut = (tk < R) & (ep[np.minimum(tk, R - 1)] != ep[t0][:, None])
    r["cut"] = np.where(cut.any(1), cut.argmax(1) + 1, 255)
    eid0 = w["eid"][t0]
    eok0 = (eid0 >= 0) & (w["estatus"][t0] > 0) & (st0 > 0)[:, None]
    e0, eu0 = w["exyz"][t0].astype(np.float64), w["eunc"][t0].astype(np.float64)
    rel0 = x0[:, None] - e0
    r["eid"], r["e0"], r["roff0"] = eid0, e0, np.where(eok0[..., None], rel0, np.nan)
    r["ru0"] = np.where(eok0, np.sqrt(u0[:, None] ** 2 + eu0 ** 2), np.inf)
    evr, air, wet = np.zeros(N, np.uint8), np.full(N, np.nan), np.full(N, np.nan)
    pp, okp, relp, rokp = x0, st0 > 0, rel0, eok0
    for k in range(1, Z + 1):
        t = t0 + k
        inr, tc = t < R, np.minimum(t, R - 1)
        live = inr & (ep[tc] == ep[t0])
        evr |= np.where(live, ev[tc], 0).astype(np.uint8)
        air, wet = np.fmax(air, np.where(live, md[tc, 1], np.nan)), np.fmax(wet, np.where(live, md[tc, 2], np.nan))
        sup = live & (seg[tc] == seg[t0]) & (st0 > 0) & (w["status"][tc] > 0)
        M = Gi @ G[tc]
        ms = sc(M)
        pk = app(M, w["xyz"][tc].astype(np.float64))
        uk = np.sqrt(u0 ** 2 + (ms * w["unc"][tc]) ** 2 + np.maximum(C[tc] - C[t0], 0) / s0 ** 2)
        mt = (eid0[:, :, None] == w["eid"][tc][:, None, :]) & (eid0[:, :, None] >= 0) & (w["estatus"][tc][:, None, :] > 0)
        jj = mt.argmax(-1)
        ek = app(M[:, None], np.take_along_axis(w["exyz"][tc], jj[..., None], 1).astype(np.float64))
        euk = np.take_along_axis(w["eunc"][tc], jj, 1)
        rel, rok = pk[:, None] - ek, sup[:, None] & mt.any(-1) & eok0
        if k in HZ:
            j = HZ.index(k)
            r["disp"][:, j] = np.where(sup[:, None], pk - x0, np.nan)
            r["vel"][:, j] = np.where((sup & okp)[:, None], pk - pp, np.nan)
            r["dunc"][:, j], r["dok"][:, j] = np.where(sup, uk, np.inf), sup
            r["wend"][:, j], r["rend"][:, j] = np.where(inr, w["win"][tc], -1), np.where(inr, w["rev"][tc], 0)
            r["xend"][:, j] = np.where(live[:, None], w["xyz"][tc], np.nan)
            r["eend"][:, j] = np.where((live[:, None] & mt.any(-1))[..., None], np.take_along_axis(w["exyz"][tc], jj[..., None], 1), np.nan)
            r["roff"][:, j] = np.where(rok[..., None], rel, np.nan)
            r["rvel"][:, j] = np.where((rok & rokp)[..., None], rel - relp, np.nan)
            r["runc"][:, j] = np.where(rok, np.sqrt(uk[:, None] ** 2 + eu0 ** 2 + (ms[:, None] * euk) ** 2), np.inf)
            r["rok"][:, j] = rok
            r["mode"][:, j] = np.where(live[:, None], md[tc], np.nan)
            r["air"][:, j], r["wet"][:, j], r["ev"][:, j], r["cens"][:, j] = air, wet, evr, ~inr
            r["dur"][:, j] = np.where(inr, w["t"][tc, CAPTURE] - w["t"][t0, CAPTURE], np.nan)
        pp, okp, relp, rokp = pk, sup, rel, rok
    hist = (ep[t0 - 2] == ep[t0])
    r["valid"] = STATE * ((st0 > 0) & (w["win"][t0] >= 0)) | HISTORY * hist | KEPT * (r["kept"] >= H)
    return r


def scales(rec):
    a, b = (np.linalg.norm(rec["disp"][:, HZ.index(k)], axis=-1)[rec["dok"][:, HZ.index(k)] > 0] for k in (20, 5))
    return (float(np.median(a)) if len(a) else 1.0), (float(np.median(b)) if len(b) else 1.0), int(len(a))


class Goal3(nn.Module):
    def __init__(self, factors, k=64, c=128, w=256, scale=1.0, r=1.0):
        super().__init__()
        self.factors, A = list(factors), sum(factors)
        self.enc = nn.Sequential(nn.Conv2d(3 * k + 3, c, 3, padding=1), nn.GELU(), nn.Conv2d(c, c, 3, 2, 1), nn.GELU(), nn.Conv2d(c, c, 3, 2, 1), nn.GELU(), nn.Flatten(), nn.Linear(c * 4 * 5, w), nn.GELU())
        self.prev, self.gin, self.h0 = nn.Linear(2 * A + 15, w // 2), nn.Linear(5, w // 2), nn.Linear(2 * w, w)
        self.gru, self.out = nn.GRU(A, w, batch_first=True), nn.Linear(w, 2)
        self.register_buffer("scale", torch.tensor(float(scale)))
        self.register_buffer("r", torch.tensor(float(r)))
        self.register_buffer("steps", torch.zeros((), dtype=torch.long))

    def init(self, tok3, prev, foot3, g, gu):
        f = torch.stack([foot3[..., 0] / 160 - 1, foot3[..., 1] / 120 - 1, foot3[..., 2], foot3[..., 3], foot3[..., 4]], -1).flatten(1)
        p = torch.cat([onehot(prev[:, 0], self.factors), onehot(prev[:, 1], self.factors), f], -1)
        q = torch.cat([g / self.scale, g.norm(dim=-1, keepdim=True) / self.scale, torch.log1p(torch.nan_to_num(gu, posinf=1e6).clamp(0, 1e6)[:, None] / self.scale)], -1)
        return torch.tanh(self.h0(torch.cat([self.enc(torch.cat([tokmap(tok3), heat(foot3)], 1)), F.gelu(self.prev(p)), F.gelu(self.gin(q))], -1)))

    def forward(self, tok3, prev, foot3, g, gu, futs):
        B, S = futs.shape[:2]
        h0 = self.init(tok3, prev, foot3, g, gu)[:, None].expand(-1, S, -1).reshape(B * S, -1)
        h = self.gru(onehot(futs, self.factors).flatten(0, 1), h0[None].contiguous())[0]
        o = self.out(h[:, [k - 1 for k in KS]]).view(B, S, len(KS), 2)
        return o[..., 0] * self.scale, o[..., 1]

    def ticks(self, prog, reach, g):
        q = torch.sigmoid(reach).cummax(-1).values
        rem = (g.norm(dim=-1)[:, None] - prog[..., -1]).clamp_min(0)
        return KS[0] + (KS[1] - KS[0]) * (1 - q[..., 0]) + (KS[2] - KS[1]) * (1 - q[..., 1]) + (1 - q[..., 2]) * rem * KS[-1] / self.scale


class Term:
    def __init__(self, model, n, lock=None):
        self.model, self.lock, dev = model, lock or threading.Lock(), model.scale.device
        self.g, self.gu, self.on, self.eid = torch.zeros(n, 3, device=dev), torch.zeros(n, device=dev), np.zeros(n, bool), np.full(n, -1, np.int64)

    def set(self, i, g, gu=0.0, eid=-1):
        self.g[i], self.gu[i], self.on[i], self.eid[i] = torch.as_tensor(g, dtype=torch.float32), float(gu), True, eid

    def clear(self, i):
        self.on[i], self.eid[i] = False, -1

    def __call__(self, idx, tok3, prev, foot3, futs, price):
        out = torch.zeros(futs.shape[:2], device=futs.device)
        J = [j for j, i in enumerate(idx) if self.on[i]]
        if not J:
            return out
        jt, ids = torch.as_tensor(J, device=futs.device), torch.as_tensor(np.asarray(idx)[J], device=self.g.device)
        with self.lock, torch.no_grad():
            g = self.g[ids]
            prog, reach = self.model(tok3[jt], prev[jt], foot3[jt], g, self.gu[ids], futs[jt])
            out[jt] = (price * self.model.ticks(prog, reach, g)).to(out)
        return out


class Hands:
    def __init__(self, store, model=None, lock=None, source=None, slots=SLOTS):
        self.win, self.n, self.source, self.rev = Win(store, slots), store.n, source, 0
        self.term = Term(model, store.n, lock) if model is not None else None

    def tick(self, tick, plan, planned, env=None):
        r = blank(self.win.dt, self.n) if self.source is None else np.array(self.source(tick), self.win.dt).reshape(self.n)
        r["tick"] = tick
        on = np.asarray(planned, bool) & np.array([b is not None for b in plan.best])
        if on.any():
            r["plan"][on] = torch.stack([plan.best[i] for i in np.flatnonzero(on)]).cpu().numpy()
        r["planned"], r["ack"], r["models"][:, 0] = on, 1, self.rev
        if self.term is not None:
            g = self.term.on
            r["goal"][g], r["gunc"][g], r["geid"][g] = self.term.g[torch.as_tensor(g, device=self.term.g.device)].cpu().numpy(), self.term.gu.cpu().numpy()[g], self.term.eid[g]
            r["gkind"][g], r["models"][:, 1] = np.where(self.term.eid[g] >= 0, ENTITY, POINT), int(self.term.model.steps)
        if env is not None and hasattr(env, "frame_times_ns"):
            r["t"][:, CAPTURE] = np.where(np.isnan(r["t"][:, CAPTURE]), env.frame_times_ns() / 1e9, r["t"][:, CAPTURE])
        r["t"][:, DECISION] = time.time()
        if env is not None and hasattr(env, "late_actions"):
            self.win.ack(tick - 1, ~np.asarray(env.late_actions(), bool))
        self.win.put(tick, r)


class Data:
    def __init__(self, rec, tok, foot, pad):
        self.rec, self.tok, self.foot, self.pad = rec, tok, foot, pad
        self.ok = np.flatnonzero((rec["valid"] & (STATE | HISTORY)) == (STATE | HISTORY))


class Source(Data):
    def __init__(self, store, win, stride=1):
        self.store, self.win, self.stride, self.rows, self.lims = store, win, stride, 2, []
        super().__init__(np.zeros(0, cdtype(store.cols["pad"][1][0], win.dt["eid"].shape[0])), None, None, None)

    def refresh(self):
        w = self.win.view(latest=True)
        R = min(len(w), self.store.view("flag").shape[0])
        if R - HZ[-1] <= self.rows:
            return
        lim, nl = bound(w[:R])
        new = label(w[:R], self.store.view("foot"), self.store.view("ev"), self.store.view("flag"), self.store.view("pad"), self.rows, R - HZ[-1], self.stride, lim)
        self.lims.append((self.rows, R - HZ[-1], lim, nl))
        self.rows = R - HZ[-1]
        Data.__init__(self, np.concatenate([self.rec, new]), self.store.view("tok"), self.store.view("foot"), self.store.view("pad"))


def inputs(src, rec, dev):
    t, e = rec["row"].astype(np.int64), rec["body"].astype(np.int64)
    tok = np.stack([src.tok[t - 2, e], src.tok[t - 1, e], src.tok[t, e]], 1)
    foot = np.nan_to_num(np.stack([src.foot[t - 2, e], src.foot[t - 1, e], src.foot[t, e]], 1).astype(np.float32))
    prev = np.stack([src.pad[t - 2, e], src.pad[t - 1, e]], 1).astype(np.int64)
    return tuple(torch.from_numpy(np.ascontiguousarray(x)).to(dev) for x in (tok, prev, foot, rec["pads"][:, :H].astype(np.int64)))


def goals(rec, rng, scale, r):
    B, ar, hk = len(rec), np.arange(len(rec)), [HZ.index(k) for k in KS]
    D, dok, du = rec["disp"].astype(np.float64), rec["dok"] > 0, rec["dunc"].astype(np.float64)
    j, o, jo = rng.integers(0, len(HZ), B), rng.permutation(B), rng.integers(0, len(HZ), B)
    rok = (rec["rok"][:, hk] > 0).all(1) & np.isfinite(rec["roff0"]).all(-1)
    slot = (rng.random(rok.shape) * rok).argmax(1)
    cand = np.stack([D[ar, j] + rng.normal(0, r, (B, 3)), D[o, jo], -rec["roff0"][ar, slot].astype(np.float64)], 1)
    cu = np.stack([du[ar, j], du[o, jo], rec["ru0"][ar, slot].astype(np.float64)], 1)
    valid = np.stack([dok[ar, j], dok[o, jo], rok[ar, slot]], 1) & np.isfinite(cand).all(-1)
    kind = (rng.random((B, 3)) * valid).argmax(1)
    any_ = valid.any(1)
    g, gu = np.nan_to_num(cand[ar, kind]), np.nan_to_num(cu[ar, kind], posinf=1e6)
    pdist = np.linalg.norm(g[:, None] - D[:, hk], axis=-1)
    edist = np.linalg.norm(rec["roff"][ar[:, None], hk, slot[:, None]].astype(np.float64), axis=-1)
    ent = (kind == 2)[:, None]
    dist = np.where(ent, edist, pdist)
    m = np.where(ent, rec["rok"][ar[:, None], hk, slot[:, None]] > 0, dok[:, hk]) & any_[:, None] & np.isfinite(dist)
    unc = np.where(ent, rec["runc"][ar[:, None], hk, slot[:, None]], du[:, hk])
    y = np.where(m, np.linalg.norm(g, axis=-1)[:, None] - np.nan_to_num(dist), 0.0)
    z = np.where(m, np.nan_to_num(dist, nan=np.inf) < r, False)
    w = np.where(m, 1 / (1 + (np.nan_to_num(unc, posinf=1e9) / scale) ** 2), 0.0)
    f = lambda x: x.astype(np.float32)
    return f(g), f(gu), f(y), f(z), f(w)


def fit_step(live, opt, src, rng, batch=256, shuffle=False):
    dev, s = live.scale.device, live.scale
    sel = src.rec[rng.choice(src.ok, batch)]
    tok, prev, foot, fut = inputs(src, sel, dev)
    if shuffle:
        fut = fut[torch.as_tensor(rng.permutation(len(fut)), device=dev)]
    g, gu, y, z, w = (torch.from_numpy(x).to(dev) for x in goals(sel, rng, float(s), float(live.r)))
    prog, reach = live(tok, prev, foot, g, gu, fut[:, None])
    l = (F.smooth_l1_loss(prog[:, 0] / s, y / s, reduction="none") + F.binary_cross_entropy_with_logits(reach[:, 0], z, reduction="none")) * w
    loss = l.sum() / (w > 0).sum().clamp_min(1)
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(live.parameters(), 1.0)
    opt.step()
    live.steps += 1
    return float(loss.detach())


class Fit(threading.Thread):
    def __init__(self, model, src, dev, lr=3e-4, batch=256, sync=50, shuffle=False, seed=0):
        super().__init__(daemon=True)
        self.model, self.src, self.batch, self.sync, self.shuffle = model, src, batch, sync, shuffle
        self.live = copy.deepcopy(model).to(dev).train()
        self.opt = torch.optim.AdamW(self.live.parameters(), lr, weight_decay=0.05)
        self.lock, self.stop, self.steps, self.loss, self.rng = threading.Lock(), False, 0, 0.0, np.random.default_rng(seed)

    def run(self):
        while not self.stop:
            if hasattr(self.src, "refresh"):
                self.src.refresh()
            if len(self.src.ok) < 64:
                time.sleep(0.5)
                continue
            self.loss = 0.99 * self.loss + 0.01 * fit_step(self.live, self.opt, self.src, self.rng, self.batch, self.shuffle)
            self.steps += 1
            if self.steps % self.sync == 0:
                state = {k: v.detach().to(self.model.scale.device) for k, v in self.live.state_dict().items()}
                with self.lock:
                    self.model.load_state_dict(state)


def precommitted(rec):
    sel = rec[((rec["valid"] & (STATE | HISTORY | KEPT)) == (STATE | HISTORY | KEPT)) & (rec["gkind"] > NOGOAL)]
    sel = sel[np.lexsort((sel["row"], sel["body"]))]
    keep, last = np.zeros(len(sel), bool), {}
    for q, (b, t) in enumerate(zip(sel["body"], sel["row"])):
        if t - last.get(int(b), -10 ** 18) >= H:
            keep[q], last[int(b)] = True, int(t)
    return sel[keep]


def reached(w, flag, ev, rec, r, within=WITHIN, lim=None):
    lim = bound(w)[0] if lim is None else lim
    ok, known = np.zeros(len(rec), bool), np.zeros(len(rec), bool)
    for e in np.unique(rec["body"]):
        q = np.flatnonzero(rec["body"] == e)
        we, t0 = np.asarray(w[:, e]), rec["row"][q].astype(np.int64)
        G, C, seg = chain(we, episodes(flag[:len(w), e], ev[:len(w), e], we["tick"]), lim)
        Gi, x0, g, ge, ent = np.linalg.inv(G[t0]), we["xyz"][t0].astype(np.float64), rec["goal"][q].astype(np.float64), rec["geid"][q], rec["gkind"][q] == ENTITY
        hit, alive = np.zeros(len(q), bool), we["status"][t0] > 0
        for k in range(1, within + 1):
            tc = np.minimum(t0 + k, len(we) - 1)
            alive &= (t0 + k < len(we)) & (seg[tc] == seg[t0]) & (we["status"][tc] > 0)
            M = Gi @ G[tc]
            pk = app(M, we["xyz"][tc].astype(np.float64))
            mt = (we["eid"][tc] == ge[:, None]) & (we["estatus"][tc] > 0)
            ek = app(M, we["exyz"][tc][np.arange(len(q)), mt.argmax(1)].astype(np.float64))
            d = np.where(ent, np.where(mt.any(1), np.linalg.norm(pk - ek, axis=-1), np.inf), np.linalg.norm(x0 + g - pk, axis=-1))
            hit |= alive & (d < r)
        ok[q], known[q] = hit, hit | alive
    return ok, known


def neutral(fut, factors):
    x = torch.zeros_like(fut)
    x[..., 0] = factors[0] // 2
    return x


def derange(stratum, rng, same):
    idx, s = np.arange(len(stratum)), np.asarray(stratum)
    out = idx.copy()
    for v in np.unique(s):
        a = idx[s == v]
        pool = a if same else idx[s != v]
        if len(pool) and (not same or len(a) > 1):
            out[a] = np.roll(rng.permutation(a), 1) if same else rng.choice(pool, len(a))
    return out


@torch.no_grad()
def scores(model, x, stratum, rng, twin=None):
    tok, prev, foot, g, gu, fut = x
    f = lambda m, ff, gg, uu: -m.ticks(*m(tok, prev, foot, gg, uu, ff[:, None]), gg)[:, 0].float().cpu().numpy()
    p, o = torch.as_tensor(derange(stratum, rng, True), device=fut.device), torch.as_tensor(derange(stratum, rng, False), device=fut.device)
    out = {"real": f(model, fut, g, gu), "blind": f(model, neutral(fut, model.factors), g, gu), "shuffled": f(model, fut[p], g, gu), "wrong": f(model, fut, g[o], gu[o])}
    if twin is not None:
        out["twin"] = f(twin, fut, g, gu)
    return out


def rank(body, stratum, ok, sc_, boots=2000, seed=0, real="real", bar=(200, 8, 40, 40), acc_bar=0.65, gain_bar=0.10):
    body, stratum, ok = np.asarray(body), np.asarray(stratum), np.asarray(ok, bool)
    I, J = [], []
    for v in np.unique(stratum):
        a = np.flatnonzero(stratum == v)
        s, f = a[ok[a]], a[~ok[a]]
        I.append(np.repeat(s, len(f)))
        J.append(np.tile(f, len(s)))
    I, J = np.concatenate(I).astype(np.int64), np.concatenate(J).astype(np.int64)
    ub, bi = np.unique(body, return_inverse=True)
    c = {k: (np.asarray(v)[I] > np.asarray(v)[J]) + 0.5 * (np.asarray(v)[I] == np.asarray(v)[J]) for k, v in sc_.items()}
    acc = {k: float(v.mean()) if len(v) else float("nan") for k, v in c.items()}
    rng, boot = np.random.default_rng(seed), {k: [] for k in c}
    for _ in range(boots if len(I) else 0):
        wb = rng.multinomial(len(ub), np.full(len(ub), 1 / len(ub)))
        pw = wb[bi[I]] * wb[bi[J]]
        if pw.sum() == 0:
            continue
        for k, v in c.items():
            boot[k].append(float((pw * v).sum() / pw.sum()))
    ci = lambda x: [float(np.percentile(x, 5)), float(np.percentile(x, 95))] if len(x) else [float("nan")] * 2
    ctl = [k for k in c if k != real]
    gain = {k: acc[real] - acc[k] for k in ctl}
    gci = {k: ci(np.asarray(boot[real]) - np.asarray(boot[k])) for k in ctl}
    n, nb, ns, nf = len(ok), len(ub), int(ok.sum()), int((~ok).sum())
    adequate = n >= bar[0] and nb >= bar[1] and ns >= bar[2] and nf >= bar[3]
    return {"n": n, "bodies": nb, "strata": int(len(np.unique(stratum))), "successes": ns, "failures": nf, "pairs": int(len(I)), "adequate": bool(adequate),
            "acc": acc, "ci90": {k: ci(boot[k]) for k in c}, "gain": gain, "gain_ci90": gci,
            "pass": bool(adequate and acc[real] >= acc_bar and all(gain[k] >= gain_bar and gci[k][0] > 0 for k in ctl if k != "twin"))}


def evaluate(model, x, body, stratum, ok, seed=0, twin=None, **kw):
    return rank(body, stratum, ok, scores(model, x, stratum, np.random.default_rng(seed), twin), seed=seed, **kw)
