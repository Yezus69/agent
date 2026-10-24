import json
import queue
import threading
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from couch.agent.crl import entarr, mlp
from couch.agent.motor import H, onehot
from couch.agent.relation import prices as rprices, relation
from couch.agent.scorer import COMMIT, GAMMA, ROW, WAIT
from couch.agent.wm import CTX, FACT, KS, L, MOVE, WARM, WM, labels, stack
from couch.perception.entities import pack

QK, G, NSTEP = (20, 30, 50, 100), 5, 2
ORDER = [1, 0, 2, 3]
STATS = ("p_dh", "p_md", "t_ms", "events", "rprice")
REL, RSC, W50 = 3, 10.0, 50
SOURCES, MIX = ("event", "forced", "thinker", "flag", "uniform"), (0.3, 0.15, 0.2, 0.1, 0.25)
SPOTS = (b'"kind": "experiment', b'"kind": "program', b'"kind": "effect"')


def gfeat(foot, goal, has):
    f = torch.nan_to_num(foot[..., :2].float())
    has = has.float()
    return torch.cat([(goal.float() - f) / 100 * has[..., None], f / torch.tensor([160.0, 120.0], device=f.device) - 1, has[..., None]], -1)


def summary(mem):
    return torch.cat([mem[..., -1, :], mem.mean(-2)], -1).float()


class Actor(nn.Module):
    def __init__(self, factors=FACT, d=256, w=256):
        super().__init__()
        self.factors, P = list(factors), sum(factors)
        self.inp, self.cell, self.out, self.keep = mlp(2 * d + G, w, w), nn.GRUCell(P, w), nn.Linear(w, P), nn.Parameter(torch.zeros(len(factors)))
        self.register_buffer("fi", torch.repeat_interleave(torch.arange(len(factors)), torch.tensor(factors)))
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def h0(self, s, g):
        return torch.tanh(self.inp(torch.cat([s, g], -1)))

    def logp(self, s, g, prev, chunk):
        N, C, T = chunk.shape[:3]
        h = self.h0(s, g).repeat_interleave(C, 0)
        ch = chunk.flatten(0, 1)
        x = onehot(torch.cat([prev.repeat_interleave(C, 0)[:, None], ch[:, :-1]], 1), self.factors)
        lg = []
        for t in range(T):
            h = self.cell(x[:, t], h)
            lg.append(self.out(h) + self.keep[self.fi] * x[:, t])
        lg = torch.stack(lg, 1).float()
        lp, ent, o = 0.0, 0.0, 0
        for j, k in enumerate(self.factors):
            ls = lg[..., o:o + k].log_softmax(-1)
            o += k
            lp = lp + ls.gather(-1, ch[..., j:j + 1].long())[..., 0]
            ent = ent - (ls.exp() * ls).sum(-1)
        return lp.sum(-1).view(N, C), ent.mean(-1).view(N, C)

    @torch.no_grad()
    def sample(self, s, g, prev, M, gen=None, T=H, temp=1.0):
        N, dev = len(s), s.device
        h = self.h0(s, g).repeat_interleave(M, 0)
        x = onehot(prev.repeat_interleave(M, 0), self.factors)
        out = torch.zeros(N * M, T, len(self.factors), dtype=torch.long, device=dev)
        for t in range(T):
            h = self.cell(x.to(h.dtype), h)
            lg = (self.out(h) + self.keep[self.fi] * x).float() / temp - torch.log(-torch.log(torch.rand(N * M, sum(self.factors), generator=gen, device=dev).clamp(1e-9, 1 - 1e-9)))
            o = 0
            for j, k in enumerate(self.factors):
                out[:, t, j] = lg[:, o:o + k].argmax(-1)
                o += k
            x = onehot(out[:, t], self.factors)
        return out.view(N, M, T, -1)


class Policy(nn.Module):
    def __init__(self, factors=FACT, d=256, w=256, rel=0):
        super().__init__()
        self.cfg = {"factors": list(factors), "d": d, "w": w} | ({"rel": rel} if rel else {})
        self.actor, self.critic, self.rel = Actor(factors, d, w), mlp(2 * d, w, 4 + rel), rel
        nn.init.constant_(self.critic[-1].bias, -4.0)
        if rel:
            nn.init.zeros_(self.critic[-1].bias[5:6])
        self.p_dh = self.p_md = self.t_ms = self.events = self.rprice = None
        self.wm_path, self.step = None, 0

    def save(self, path, **extra):
        torch.save({"cfg": self.cfg, "model": self.state_dict(), "stats": {k: getattr(self, k) for k in STATS}, "wm_path": self.wm_path, "step": self.step} | extra, str(path) + ".tmp")
        Path(str(path) + ".tmp").replace(path)

    @classmethod
    def load(cls, path, dev="cpu"):
        st = torch.load(path, map_location="cpu", weights_only=False)
        p = cls(**st["cfg"])
        p.load_state_dict(st["model"])
        for k, v in st.get("stats", {}).items():
            setattr(p, k, v)
        p.wm_path, p.step = st.get("wm_path"), st.get("step", 0)
        return p.to(dev).eval()


def roll(wm, mem, pads, ks):
    N, M, T = pads.shape[:3]
    h = wm.rd(mem.flatten(1))
    h0 = torch.tanh(wm.h0(h))[:, None].expand(-1, M, -1).reshape(1, N * M, -1).contiguous()
    o = wm.act(onehot(pads.flatten(0, 1), wm.factors).to(h0.dtype), h0)[0]
    z = o[:, [k - 1 for k in ks]] + wm.kemb[[KS.index(k) for k in ks]].to(o.dtype)
    hz = torch.cat([h.repeat_interleave(M, 0)[:, None].expand(-1, len(ks), -1).to(z.dtype), z], -1)
    foot = torch.stack([f(hz) for f in wm.footh]).view(-1, N, M, len(ks), 5)
    out = torch.stack([f(hz) for f in wm.outh]).view(-1, N, M, len(ks), 4)
    return hz.view(N, M, len(ks), -1), foot.float(), out.float()


def neutral(factors, dev):
    return torch.tensor([factors[0] // 2] + [0] * (len(factors) - 1), device=dev)


def place(cand, dl, T, factors):
    t = torch.arange(T, device=cand.device)
    src = t - dl[..., None]
    inside = (src >= 0) & (src < cand.shape[-2])
    got = cand.gather(-2, src.clamp(0, cand.shape[-2] - 1)[..., None].expand(*src.shape, cand.shape[-1]))
    return torch.where(inside[..., None], got, neutral(factors, cand.device))


def price_terms(wm, pol, mem, pads, foot0, goal, has, P, kend, tcost, ks=(5, 10, 20), ref=None, dl=0, anchor_xy=None):
    N, M, T = pads.shape[:3]
    kmax = int(kend.max()) if torch.is_tensor(kend) else int(kend)
    kk = [k for k in KS if k <= kmax]
    kend = torch.as_tensor(kend, device=pads.device).expand(N, M)
    hz, fo, out = roll(wm, mem, pads, kk)
    kt = torch.tensor(kk, device=pads.device, dtype=torch.float32)
    je = (kt[None, None] < kend[..., None]).sum(-1)
    sel = torch.tensor([k in ks for k in kk], device=pads.device)[None, None] | (kt[None, None] > ks[-1])
    sel = sel & (kt[None, None] <= kend[..., None])
    E = fo.shape[0]
    if anchor_xy is None:
        if has.bool().any():
            raise ValueError("goal costs require camera-compensated anchor_xy positions; raw WM screen feet are not navigation geometry")
        gc = fo.new_zeros(E, N, M)
    else:
        if anchor_xy.shape != (N, M, T, 2):
            raise ValueError("anchor_xy must give each candidate tick's position in the anchor camera frame")
        dist = (anchor_xy[:, :, [k - 1 for k in kk]].float() - goal[:, None, None]).norm(dim=-1)
        near = torch.where(sel, dist + tcost * kt, float("inf")).min(-1).values + tcost * torch.as_tensor(dl, device=pads.device)
        gc = ((near + dist.gather(-1, je[..., None])[..., 0]) * has.float()[:, None])[None].expand(E, -1, -1)
    p = torch.sigmoid(out.gather(-2, je[None, ..., None, None].expand(E, N, M, 1, 4))[..., 0, :])[..., ORDER]
    qa = pol.critic(hz.gather(2, je[..., None, None].expand(N, M, 1, hz.shape[-1]))[:, :, 0]).float()
    q = torch.sigmoid(qa[..., :4])[..., ORDER][None]
    if ref is not None:
        q = torch.where(P[None, :, None] < 0, torch.minimum(q, q[:, :, [ref]]), q)
    w = p + (1 - p) * q
    c = gc + (P[None, :, None] * w).sum(-1)
    fe = 60 * fo.gather(-2, je[None, ..., None, None].expand(E, N, M, 1, 5))[..., 0, :2]
    info = {"gc": gc.mean(0), "p": p.mean(0), "q": q[0], "dis": (c[0] - c[-1]).abs(), "w": w, "fe": fe}
    if getattr(pol, "rel", 0) and pol.rprice:
        rv = float(pol.rprice[0] or 0.0) * torch.sigmoid(qa[..., 4]) + float(pol.rprice[1]) * qa[..., 5] / RSC
        c = c - rv[None]
        info |= {"rel": rv, "p50": torch.sigmoid(qa[..., 6])}
    return c, info


def curious(info, P):
    w, fe = info["w"], info["fe"]
    u = (fe[0] - fe[-1]).norm(dim=-1) + (P.abs()[:, None] * (w[0] - w[-1]).abs()).sum(-1)
    return u * (1 - w[..., :2]).prod(-1).min(0).values


def cost(wm, pol, mem, pads, foot0, goal, has, P, kend=H, tcost=3.0, beta=1.0, ref=None, curiosity=0.0, dl=0, anchor_xy=None):
    c, info = price_terms(wm, pol, mem, pads, foot0, goal, has, P, kend, tcost, ref=ref, dl=dl, anchor_xy=anchor_xy)
    c = c.mean(0) + beta * info["dis"]
    if curiosity:
        info["cur"] = curious(info, P)
        c = c - curiosity * info["cur"]
    return c, info


def tdlabels(e, stop, seg, pos, ks=QK, n=NSTEP, h=H, gamma=GAMMA, ctx=CTX, w=None):
    pos = np.asarray(pos, np.int64)
    A, K, C = len(pos), len(ks), e.shape[1]
    r, b, m = np.zeros((A, K, C), np.float32), np.zeros((A, K, C), np.float32), np.zeros((A, K), np.float32)
    d = np.clip(ctx - 1 - pos, 0, n * h)
    for a, p in enumerate(pos):
        p, da = int(p), int(d[a])
        for j, k in enumerate(ks):
            lo, hi = p + k, p + k + da
            if da < 1 or hi > len(e) - 1 or (stop[p + 1:lo + 1] | (seg[p + 1:lo + 1] != seg[p])).any():
                continue
            sl = slice(lo + 1, hi + 1)
            st = stop[sl] | (seg[sl] != seg[p])
            s0 = int(np.argmax(st)) + 1 if st.any() else da
            ev = e[sl].astype(bool) & (np.arange(1, da + 1) <= s0)[:, None]
            got, f = ev.any(0), ev.argmax(0)
            r[a, j] = np.where(got, gamma ** (f + 1.0) * (1.0 if w is None else w[sl][f, np.arange(C)]), 0.0)
            b[a, j] = np.where(got | st.any(), 0.0, gamma ** da)
            m[a, j] = 1
    return r, b, m, d


def tdloss(critic, hz, hzb, r, b, m):
    with torch.no_grad():
        y = r + b * torch.sigmoid(critic(hzb)[..., :4].float())
    q = critic(hz)[..., :4].float()
    return (F.binary_cross_entropy_with_logits(q, y, reduction="none") * m).sum() / m.sum().clamp_min(1), q, y


def rellabels(ev, prog, on, stop, seg, pos, n=NSTEP, h=H, gamma=GAMMA, ctx=CTX, w=W50):
    pos = np.asarray(pos, np.int64)
    r, m = np.zeros((len(pos), 5), np.float32), np.zeros((len(pos), 2), np.float32)
    d = np.clip(ctx - 1 - pos, 0, n * h)
    for a, p in enumerate(pos):
        p, D = int(p), int(d[a])
        hi = p + max(D, w)
        if hi > len(ev) - 1:
            continue
        st = stop[p + 1:hi + 1] | (seg[p + 1:hi + 1] != seg[p])
        s0 = int(np.argmax(st)) + 1 if st.any() else hi - p
        al = np.arange(1, hi - p + 1) <= s0
        r[a, 4], m[a, 1] = float((on[p + 1:p + w + 1] & al[:w]).any()), 1
        if D < 1:
            continue
        e, alive = ev[p + 1:p + D + 1] & al[:D], not st[:D].any()
        r[a, 0] = gamma ** (e.argmax() + 1.0) if e.any() else 0.0
        r[a, 1] = gamma ** D if alive and not e.any() else 0.0
        r[a, 2] = float((gamma ** np.arange(D) * prog[p + 1:p + D + 1] * al[:D]).sum())
        r[a, 3] = gamma ** D if alive else 0.0
        m[a, 0] = 1
    return r, m, d


def window(s, b, w0, pos, n=NSTEP):
    sl = slice(w0, w0 + L)
    e = s.evs[sl, b]
    y, gm = labels(e, s.ustop[sl, b], s.seg[sl, b], pos)
    qy, qb, qm, qd = tdlabels(e, s.ustop[sl, b], s.seg[sl, b], pos, n=n, w=np.c_[np.ones((L, 3), np.float32), s.msw[sl, b]] if hasattr(s, "msw") else None)
    ent = np.zeros((L, 8, 11), np.float32)
    if s.ent is not None and w0 < len(s.ent):
        x = entarr(np.asarray(s.ent[w0:w0 + L, b]))
        ent[:len(x)] = x
    t = w0 + np.asarray(pos, np.int64)
    move = np.asarray(s.y[t, b], np.float32) if s.labels else np.full((len(t), len(MOVE), 2), np.nan, np.float32)
    ok = np.isfinite(move).all(-1) & (s.seg[t[:, None] + np.asarray(MOVE), b] == s.seg[t, b][:, None]) & (np.nan_to_num(s.foot[t, b, 2].astype(np.float32)) > 0.5)[:, None]
    move[~ok] = np.nan
    out = {"tok": s.frames(b, w0, CTX, np.empty((CTX, 15, 20, 64), np.int8)), "pad": s.pad[w0 - 1:w0 + L, b].astype(np.int64), "foot": s.foot[sl, b].astype(np.float32), "ev": e.astype(np.float32),
           "ent": ent, "pos": np.asarray(pos, np.int64), "y": y, "gm": gm, "qy": qy, "qb": qb, "qm": qm, "qd": qd, "sensed": s.wsens.astype(np.float32), "move": move, "seg": s.seg[sl, b]}
    if hasattr(s, "rev"):
        rl, rm, _ = rellabels(s.rev[sl, b], s.rprog[sl, b], s.ron[sl, b], s.ustop[sl, b], s.seg[sl, b], pos, n=n)
        out |= {"rl": rl, "rm": rm, "rs": np.float32(s.rsens and w0 + L <= len(s.ent))}
    return out


def confirmed(run):
    keep, p = {}, Path(run) / "events.jsonl"
    for line in open(p, "rb") if p.exists() else ():
        if b'"kind": "attempt"' not in line:
            continue
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if (r.get("confirmed") or r.get("identity") is True) and isinstance(r.get("track"), list):
            keep.setdefault(int(r["env"]), set()).add(tuple(int(x) for x in r["track"]))
    return keep


def attach(src, target, rel="on_top", by="id", conf=0.3):
    E, Pg, S = [], [], []
    for s in src:
        s.rev, s.rprog, s.ron = np.zeros((s.R, s.n), bool), np.zeros((s.R, s.n), np.float32), np.zeros((s.R, s.n), bool)
        keep = confirmed(s.run)
        s.rsens = s.ent is not None and bool(keep)
        if not s.rsens:
            continue
        R = min(s.R, len(s.ent))
        t = np.concatenate([t0 + np.arange(k) for t0, k in zip(s.tick0, s.lens)])[:R]
        for b in range(s.n):
            x = entarr(np.asarray(s.ent[:R, b]))
            born = np.rint(t[:, None] - x[..., 8]).astype(np.int64)
            known = np.isin(np.arange(x.shape[1])[None] * 2 ** 40 + born, [k * 2 ** 40 + t0 for k, t0 in keep.get(b, ())])
            x[..., 0] = np.where((x[..., 1 if by == "cls" else 0] == target) & ~known, 0, x[..., 0])
            r = relation(x, target, rel, by, seg=s.seg[:R, b], conf=conf)
            s.rev[:R, b], s.rprog[:R, b], s.ron[:R, b] = r["event"], r["prog"], r["on"]
        E.append(s.rev[:, s.bodies])
        Pg.append(s.rprog[:, s.bodies])
        S.append(s.seg[:, s.bodies])
    return rprices(E, Pg, S)


def rowsat(s, t):
    t, out = np.asarray(t, np.int64), np.full(len(t), -1, np.int64)
    for r0, t0, k in zip(s.starts, s.tick0, s.lens):
        x = (t >= t0) & (t < t0 + k)
        out = np.where(x, np.where(out == -1, r0 + t - t0, -2), out)
    return np.maximum(out, -1)


def spots(s, flags=COMMIT | WAIT):
    t, b = [], []
    for f in ("events.jsonl", "experiments.jsonl"):
        p = s.run / f
        for line in open(p, "rb") if p.exists() else ():
            if not any(k in line for k in SPOTS):
                continue
            try:
                j = json.loads(line)
            except ValueError:
                continue
            if isinstance(j.get("tick"), int) and isinstance(j.get("env"), int):
                t.append(j["tick"])
                b.append(j["env"])
    th = np.c_[rowsat(s, t), np.asarray(b, np.int64)].reshape(-1, 2)
    fl, p = np.zeros((0, 2), np.int64), s.run / "plan.bin"
    if p.exists() and p.stat().st_size >= ROW.itemsize * s.n:
        pl = np.memmap(p, ROW, "r", shape=(p.stat().st_size // (ROW.itemsize * s.n), s.n))
        on = (np.asarray(pl["flag"]) & flags) > 0
        r, c = np.nonzero(on & ~np.r_[np.zeros((1, s.n), bool), on[:-1]])
        fl = np.c_[rowsat(s, np.asarray(pl["tick"][r, 0])), c].reshape(-1, 2)
    keep = lambda x: np.unique(x[np.isin(x[:, 1], s.bodies) & (x[:, 0] > WARM + H) & (x[:, 0] + L < s.R)], axis=0)
    return keep(th), keep(fl)


class Moments:
    def __init__(self, data, mix=MIX, A=4, seed=0, threads=16, n=NSTEP):
        self.d, self.A, self.n, self.lock = data, A, n, threading.Lock()
        self.ev, self.th, self.fl = [], [], []
        for s in data.src:
            r, b = np.nonzero(s.evs.any(-1) | (s.rev if hasattr(s, "rev") else False))
            k = np.isin(b, s.bodies) & (r > WARM)
            self.ev.append(np.c_[r[k], b[k]])
            th, fl = spots(s)
            self.th.append(th)
            self.fl.append(fl)
        f = data.f if len(data.src) else np.zeros(0)
        self.N = np.c_[[len(x) for x in self.ev] * f, data.Fn, [len(x) for x in self.th] * f, [len(x) for x in self.fl] * f, data.U].reshape(-1, len(SOURCES)).astype(np.float64)
        mix = np.asarray(mix, np.float64) * (self.N.sum(0) > 0)
        self.mix, self.rng, self.at = mix / mix.sum(), np.random.default_rng(seed), (self.ev, [s.fx for s in data.src], self.th, self.fl)
        from concurrent.futures import ThreadPoolExecutor
        self.pool = ThreadPoolExecutor(threads)

    def info(self, n=2000):
        rng, got = np.random.default_rng(12345), np.zeros(len(SOURCES))
        for _ in range(n if self.d.src else 0):
            got[self.draw(rng)[0]] += 1
        return {"counts": dict(zip(SOURCES, self.N.sum(0).astype(int).tolist())), "mix": dict(zip(SOURCES, self.mix.round(3).tolist())), "drawn": dict(zip(SOURCES, (got / max(got.sum(), 1)).round(3).tolist())), "nstep": self.n}

    def draw(self, rng):
        d, kind = self.d, int(rng.choice(len(SOURCES), p=self.mix))
        for i in range(400):
            k = kind if i < 200 else len(SOURCES) - 1
            si = int(rng.choice(len(d.src), p=self.N[:, k] / self.N[:, k].sum()))
            s = d.src[si]
            if k == len(SOURCES) - 1:
                b, t = int(rng.choice(s.bodies)), int(rng.integers(CTX, s.R - CTX))
            else:
                x = self.at[k][si]
                r, b = x[rng.integers(len(x))]
                t = int(r) - (int(rng.integers(1, CTX + 1)) if k == 0 else 0 if k == 1 else int(rng.integers(0, H + 1)))
            b, p = int(b), int(rng.integers(WARM, CTX))
            if d.valid(s, b, t - p):
                return k, s, b, t - p, np.sort(np.r_[p, rng.integers(WARM, CTX, self.A - 1)])
        raise RuntimeError("no valid window")

    def one(self, seed):
        rng = np.random.default_rng(seed)
        kind, s, b, w0, pos = self.draw(rng)
        return window(s, b, w0, pos, self.n) | {"kind": np.int64(kind)}

    def batch(self, B):
        with self.lock:
            seeds = self.rng.integers(2 ** 63, size=B)
        return stack(list(self.pool.map(self.one, seeds)))

    def stream(self, B, depth=4, workers=2):
        q = queue.Queue(depth)

        self.alive = True

        def fill():
            while self.alive:
                bt = self.batch(B)
                while self.alive:
                    try:
                        q.put(bt, timeout=1)
                        break
                    except queue.Full:
                        pass

        for _ in range(workers):
            threading.Thread(target=fill, daemon=True).start()
        return q


def tally(src):
    n, f = (sum(s.dh[i] for s in src) for i in (0, 1))
    nm, fm = (sum(s.dm[i] for s in src) for i in (0, 1))
    tm = [t for s in src for t in s.tm]
    return {"p_dh": f / n if n else 0.0, "p_md": fm / nm if nm else 0.0, "t_ms": float(np.median(tm)) if tm else None, "events": [sum(s.count[i] for s in src) for i in range(4)]}


EVCOL = {("ev", 1): 0, ("ev", 2): 1, ("ev", 128): 2, ("ms", 1): 3, ("ms", 2): 3}


class Belief:
    def __init__(self, n, factors, dev, ctx=CTX):
        self.n, self.ctx, self.factors, self.dev = n, ctx, list(factors), dev
        self.tok = torch.zeros(n, ctx, 15, 20, 64, dtype=torch.int8, device=dev)
        self.pad = torch.zeros(n, ctx, len(factors), dtype=torch.long, device=dev)
        self.foot, self.ev, self.ent = torch.zeros(n, ctx, 5, device=dev), torch.zeros(n, ctx, 4, device=dev), torch.zeros(n, ctx, 8, 11, device=dev)
        self.now, self.last = torch.zeros(n, 4, device=dev), neutral(factors, dev).expand(n, -1).clone()
        self.len, self.head = 0, 0

    def mark(self, i, back, bit, col="ev"):
        for (c, b), j in EVCOL.items():
            if c == col and bit & b:
                if back <= 0:
                    self.now[i, j] = 1
                elif back <= self.len:
                    self.ev[i, (self.head - back) % self.ctx, j] = 1

    def push(self, tok, foot, pads, ent=None):
        h = self.head
        self.tok[:, h], self.foot[:, h], self.pad[:, h], self.ev[:, h] = tok.to(self.dev), foot.float().to(self.dev), self.last, self.now
        self.ent[:, h] = 0 if ent is None else torch.from_numpy(entarr(pack(np.asarray(ent, np.float32)))).to(self.dev)
        self.now, self.last = torch.zeros_like(self.now), torch.tensor(np.asarray(pads), dtype=torch.long, device=self.dev)
        self.head, self.len = (h + 1) % self.ctx, min(self.len + 1, self.ctx)

    def order(self):
        t = torch.arange(self.ctx, device=self.dev)
        return (self.head - self.len + (t - (self.ctx - self.len)).clamp_min(0)) % self.ctx

    def mem(self, wm, rows, tok, foot, ent=None):
        r = torch.as_tensor(np.asarray(rows), device=self.dev).long()
        e = torch.zeros(len(r), 8, 11, device=self.dev) if ent is None else torch.from_numpy(entarr(pack(np.asarray(ent, np.float32)))).to(self.dev)
        cur = (tok.to(self.dev), self.last[r], foot.float().to(self.dev), self.now[r], e)
        ring = (self.tok, self.pad, self.foot, self.ev, self.ent)
        o = self.order()[None, 1:]
        x = [c[:, None].expand(-1, self.ctx, *c.shape[1:]) if not self.len else torch.cat([m[r[:, None], o], c[:, None]], 1) for m, c in zip(ring, cur)]
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=self.tok.is_cuda):
            return wm.encode(*x)[:, -1]


def load(wm_path, pol_path, dev):
    pol = Policy.load(pol_path, dev)
    wm = WM.load(wm_path or pol.wm_path, dev)
    for p in list(wm.parameters()) + list(pol.parameters()):
        p.requires_grad_(False)
    return wm, pol
