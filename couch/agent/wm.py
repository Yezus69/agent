import math
import os
import queue
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

FACT = (25,) + (2,) * 8
TICK = 25 + 8
CAM = (3, 4, 5, 6)
NEUTRAL = (12,) + (0,) * 8
CAMDIR = "/home/yezus/agent/runs/s5/learner/cam"
EVDIR = "/home/yezus/agent/runs/s5/learner/events"
YY, XX = torch.meshgrid(torch.arange(15), torch.arange(20), indexing="ij")


def avatar(foot):
    u = (foot[..., 0] / 16).floor().clamp(0, 19)
    v = (foot[..., 1] / 16).floor().clamp(0, 14)
    yy, xx = YY.to(foot.device), XX.to(foot.device)
    m = ((yy - v[..., None, None]).abs() <= 1) & ((xx - u[..., None, None]).abs() <= 1)
    m |= ((yy - v[..., None, None] + 2).abs() <= 1) & ((xx - u[..., None, None]).abs() <= 1)
    return m & (torch.nan_to_num(foot[..., 2]) > 0.5)[..., None, None]


R5 = torch.arange(-5, 6)
NB = ((YY.flatten()[:, None, None] + 5 + R5[None, :, None]) * 30 + XX.flatten()[:, None, None] + 5 + R5[None, None, :]).flatten(1)


def corr(a, b):
    a, b = F.normalize(a, dim=1), F.pad(F.normalize(b, dim=1), (5, 5, 5, 5))
    s = a.flatten(2).transpose(1, 2) @ b.flatten(2)
    return s.gather(2, NB.to(a.device).expand(len(a), -1, -1)).transpose(1, 2).reshape(len(a), 121, 15, 20)


def flowfield(flow, a, b, prev):
    p = F.gelu(flow.pin(prev))[..., None, None].expand(-1, -1, 15, 20)
    x = torch.cat([a, b, corr(a, b), corr(b, a), p, flow.pos.expand(len(a), -1, -1, -1)], 1)
    return flow.flow(flow.body(flow.inp(x)))


def cammotion(o, av):
    yy, xx = YY.to(o.device).float() * 16 - 112, XX.to(o.device).float() * 16 - 152
    dx, dy = o[:, 0].masked_fill(av, float("nan")), o[:, 1].masked_fill(av, float("nan"))
    r2 = xx.square() + yy.square()
    z = ((xx * dx + yy * dy) / r2).masked_fill(r2 < 1600, float("nan"))
    return torch.stack([dx.flatten(1).nanmedian(1).values, dy.flatten(1).nanmedian(1).values, 100 * z.flatten(1).nanmedian(1).values], -1).nan_to_num()


def parallax(o, av, c):
    yy, xx = YY.to(o.device).float() * 16 - 112, XX.to(o.device).float() * 16 - 152
    z = c[:, 2, None, None] / 100
    rx, ry = o[:, 0] - c[:, 0, None, None] - z * xx, o[:, 1] - c[:, 1, None, None] - z * yy
    ok = ~av & (o[:, 3] > 0)
    r = torch.hypot(rx, ry).masked_fill(~ok, float("nan"))
    return torch.stack([r.flatten(1).nanmedian(1).values.nan_to_num(nan=float("inf")), ok.flatten(1).float().mean(1)], -1)


def decode(t):
    return t.float() * (4 / 127)


def padvec(pad):
    return torch.cat([F.one_hot(pad[..., 0].long(), 25).float(), pad[..., 1:].float()], -1)


def blocks(pad, k):
    B, T = pad.shape[:2]
    return padvec(pad[:, :T // k * k]).reshape(B, T // k, k * TICK)


def mlp(i, w, o, norm=nn.BatchNorm1d):
    return nn.Sequential(nn.Linear(i, w), norm(w), nn.GELU(), nn.Linear(w, o))


def rows(net, x):
    return net(x.reshape(-1, x.shape[-1])).view(*x.shape[:-1], -1)


class SIGReg(nn.Module):
    def __init__(self, knots=17, proj=1024):
        super().__init__()
        t = torch.linspace(0, 3, knots)
        w = torch.full((knots,), 2 * 3 / (knots - 1))
        w[[0, -1]] = 3 / (knots - 1)
        self.proj = proj
        self.register_buffer("t", t)
        self.register_buffer("phi", torch.exp(-t.square() / 2))
        self.register_buffer("w", w * torch.exp(-t.square() / 2))

    def forward(self, z):
        with torch.autocast(z.device.type, enabled=False):
            A = torch.randn(z.shape[-1], self.proj, device=z.device)
            x = (z.float() @ (A / A.norm(dim=0))).unsqueeze(-1) * self.t
            err = (x.cos().mean(-3) - self.phi).square() + x.sin().mean(-3).square()
            return ((err @ self.w) * z.shape[-2]).mean()


class Layer(nn.Module):
    def __init__(self, d, heads, dh, hid, drop):
        super().__init__()
        self.h, self.dh, self.drop = heads, dh, drop
        self.n1, self.n2 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6), nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.qkv, self.out = nn.Linear(d, 3 * heads * dh, bias=False), nn.Linear(heads * dh, d)
        self.ff = nn.Sequential(nn.Linear(d, hid), nn.GELU(), nn.Dropout(drop), nn.Linear(hid, d), nn.Dropout(drop))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(d, 6 * d))
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def split(self, x):
        return x.unflatten(-1, (self.h, self.dh)).transpose(-2, -3)

    def forward(self, x, c, past=None):
        s1, g1, b1, s2, g2, b2 = self.ada(c).chunk(6, -1)
        y = self.qkv(self.n1(x) * (1 + g1) + s1)
        if past is None:
            q, k, v = (self.split(u) for u in y.chunk(3, -1))
            a = F.scaled_dot_product_attention(q, k, v, dropout_p=self.drop if self.training else 0.0, is_causal=True)
            kv = (k, v)
            a = a.transpose(-2, -3).flatten(-2)
        else:
            N, S = x.shape[:2]
            q, k, v = (u.reshape(N, S, self.h, self.dh).transpose(1, 2) for u in y.chunk(3, -1))
            kp, vp, ks, vs = past
            ks, vs = (k[..., None, :], v[..., None, :]) if ks is None else (torch.cat([ks, k[..., None, :]], -2), torch.cat([vs, v[..., None, :]], -2))
            sc = torch.cat([q @ kp.transpose(-1, -2), (q[..., None, :] @ ks.transpose(-1, -2))[..., 0, :]], -1) / math.sqrt(self.dh)
            w = sc.float().softmax(-1).to(q.dtype)
            P = kp.shape[-2]
            a = w[..., :P] @ vp + (w[..., None, P:] @ vs)[..., 0, :]
            kv = (ks, vs)
            a = a.transpose(1, 2).reshape(N, S, 1, self.h * self.dh)
        x = x + b1 * self.out(a)
        return x + b2 * self.ff(self.n2(x) * (1 + g2) + s2), kv


EV, HOR, QUIET, VIEW, SLOW = ("lives", "coins", "stars", "term"), (5, 25), 10, 16, 25
CAMSCALE = torch.tensor([8.0, 4.0, 1.5])


def shift(x, j, fill):
    return torch.cat([x[:, j:], torch.full_like(x[:, :j], fill)], 1) if j > 0 else torch.cat([torch.full_like(x[:, :-j], fill), x[:, :j]], 1)


def events(evb, term, hor=HOR, back=100):
    e = evb.long()
    B, T = e.shape
    st = torch.stack([(e >> j) & 1 for j in range(3)] + [shift(term.bool(), -1, False).long()], -1)
    un = torch.stack([(e >> (3 + j)) & 1 for j in range(3)] + [torch.zeros_like(e)], -1)
    on, bad = st, un
    cs = lambda x: torch.cat([torch.zeros_like(x[:, :1]), x.cumsum(1)], 1)
    co, cb = cs(on), cs(bad)
    t = torch.arange(T, device=e.device)
    past = (co[:, t + 1] - co[:, (t - back).clamp(min=0)]) == 0
    ys, ms = [], []
    for n in hor:
        q = (t + n).clamp(max=T - 1)
        ys.append((co[:, q + 1] - co[:, t + 1]) > 0)
        ms.append(past & ((cb[:, q + 1] - cb[:, (t - QUIET).clamp(min=0)]) == 0) & ((t >= QUIET) & (t + n <= T - 1))[None, :, None])
    return torch.stack(ys, -1).float(), torch.stack(ms, -1)


class Slow(nn.Module):
    def __init__(self, d, ds=128, hid=256, block=SLOW):
        super().__init__()
        self.block, self.ds = block, ds
        self.gru = nn.GRU(d + TICK, hid, batch_first=True)
        self.out = mlp(hid, 1024, ds)
        self.pred = nn.Sequential(nn.Linear(ds + block * TICK, 1024), nn.GELU(), nn.Linear(1024, 1024), nn.GELU(), nn.Linear(1024, ds))
        self.aux = mlp(2 * ds, 256, 3, nn.LayerNorm)
        nn.init.zeros_(self.pred[-1].weight)
        nn.init.zeros_(self.pred[-1].bias)

    def state(self, x, pv):
        B, J = x.shape[:2]
        with torch.autocast(x.device.type, enabled=False):
            h = self.gru(torch.cat([x, pv], -1).flatten(0, 1).float())[0][:, -1]
        return self.out(h).view(B, J, self.ds)

    def step(self, s, pv):
        return s + rows(self.pred, torch.cat([s, pv.flatten(-2)], -1))


def still(pad, foot, n=64, lo=5, hi=30):
    B, T = pad.shape[:2]
    ok = (pad[..., 0] == NEUTRAL[0]) & (pad[..., 1:4] == 0).all(-1)
    sup = (torch.nan_to_num(foot[..., 2]) > 0.5) & (torch.nan_to_num(foot[..., 3] + foot[..., 4]) > 0.5) if foot is not None else torch.ones_like(ok)
    run = torch.zeros(B, T + 1, dtype=torch.long, device=pad.device)
    for t in range(T - 1, -1, -1):
        run[:, t] = (run[:, t + 1] + 1) * ok[:, t]
    run = run[:, :T]
    b, t = ((run > lo) & sup).nonzero(as_tuple=True)
    if len(b) == 0:
        z = torch.zeros(0, dtype=torch.long, device=pad.device)
        return z, z, z
    i = torch.randint(0, len(b), (n,), device=pad.device)
    b, t = b[i], t[i]
    k = (lo + (torch.rand(n, device=pad.device) * (torch.minimum(run[b, t], torch.full_like(t, hi + 1)) - lo)).long()).clamp(max=T - 1 - t)
    v = sup[b, t + k] & (k >= lo)
    return b[v], t[v], k[v]


class Model(nn.Module):
    def __init__(self, block=1, d=256, depth=6, heads=8, dh=64, hid=1024, drop=0.1, span=200, ctx=150, idm=5, lam=0.1, widm=1.0, view=VIEW, wview=1.0, wev=1.0, winv=0.0, wslow=0.0, waux=0.1, wplace=0.0, pc=64, pq=0.1):
        super().__init__()
        self.cfg = {"block": block, "d": d, "depth": depth, "heads": heads, "dh": dh, "hid": hid, "drop": drop, "span": span, "ctx": ctx, "idm": idm, "lam": lam, "widm": widm, "view": view, "wview": wview, "wev": wev, "winv": winv, "wslow": wslow, "waux": waux, "wplace": wplace, "pc": pc, "pq": pq}
        self.k, self.d, self.span, self.ctx, self.lam, self.widm, self.v, self.wview, self.wev = block, d, span, ctx, lam, widm, view, wview, wev
        self.winv, self.wslow, self.waux, self.wplace, self.pc, self.pq = winv, wslow, waux, wplace, pc, pq
        self.slow = Slow(d - view) if wslow else None
        self.m = max(1, idm // block)
        self.enc = nn.Sequential(nn.Conv2d(64, 128, 3, 1, 1), nn.GELU(), nn.Conv2d(128, 256, 3, 2, 1), nn.GELU(), nn.Conv2d(256, 256, 3, 2, 1), nn.GELU(), nn.Flatten(), nn.Linear(256 * 20, d))
        self.proj, self.pproj = mlp(d, 2048, d), mlp(d, 2048, d)
        nn.init.zeros_(self.pproj[-1].weight)
        nn.init.zeros_(self.pproj[-1].bias)
        self.act = nn.Sequential(nn.Linear(block * TICK, 4 * d), nn.SiLU(), nn.Linear(4 * d, d))
        self.pos = nn.Parameter(torch.randn(span // block, d) * 0.02)
        self.layers = nn.ModuleList(Layer(d, heads, dh, hid, drop) for _ in range(depth))
        self.norm = nn.LayerNorm(d)
        self.idm = mlp(2 * d, 512, self.m * block * TICK, nn.LayerNorm)
        self.vh = mlp(2 * view, 128, 3, nn.LayerNorm)
        self.ep, self.es = mlp(d, 512, len(EV) * len(HOR), nn.LayerNorm), mlp(d, 512, len(EV) * len(HOR), nn.LayerNorm)
        self.sig = SIGReg()

    def encode(self, tok):
        lead = tok.shape[:-3]
        x = self.enc(decode(tok.reshape(-1, 15, 20, 64)).permute(0, 3, 1, 2))
        return self.proj(x).view(*lead, self.d)

    def place(self, z):
        return z[..., self.v:]

    def placec(self, z):
        return z[..., self.v:self.v + self.pc]

    def moment(self, z):
        return self.place(z).float().mean(-2)

    def predict(self, z, a, start=0):
        x = z + self.pos[start:start + z.shape[1]]
        c = self.act(a)
        for l in self.layers:
            x = l(x, c)[0]
        return z + rows(self.pproj, self.norm(x))

    def prefix(self, z, a):
        x, c, kv = z + self.pos[:z.shape[1]], self.act(a), []
        for l in self.layers:
            x, p = l(x, c)
            kv.append(p)
        return kv

    def extend(self, kv, sfx, z, a, at):
        x, c, out = z + self.pos[at], self.act(a), []
        for l, (kp, vp), s in zip(self.layers, kv, sfx or [(None, None)] * len(self.layers)):
            x, p = l(x, c, (kp, vp, *s))
            out.append(p)
        return z + rows(self.pproj, self.norm(x)), out

    def imagine(self, z, a, plan, kv=None):
        N, P = z.shape[:2]
        if kv is None:
            kv = self.prefix(z[:, :-1], a[:, :P - 1]) if P > 1 else [(z.new_zeros(N, l.h, 0, l.dh), z.new_zeros(N, l.h, 0, l.dh)) for l in self.layers]
        S, K = plan.shape[1:3]
        x, sfx, out = z[:, -1:, None].expand(N, S, 1, -1), None, []
        for j in range(K):
            x, sfx = self.extend(kv, sfx, x, plan[:, :, j:j + 1], P - 1 + j)
            out.append(x)
        return torch.cat(out, 2)

    def rollout(self, z, a, fut):
        return self.imagine(z, a, fut[:, None])[:, 0]

    def inverse(self, z0, z1):
        return rows(self.idm, torch.cat([z0, z1], -1)).unflatten(-1, (self.m * self.k, TICK))

    def targets(self, pad, L):
        return pad.unfold(1, self.m * self.k, self.k)[:, :L].transpose(-1, -2)

    def event(self, x, state=False):
        return rows(self.es if state else self.ep, x).unflatten(-1, (len(EV), len(HOR)))

    def view(self, z0, z1):
        return rows(self.vh, torch.cat([z0[..., :self.v], z1[..., :self.v]], -1))

    def slowstate(self, z, pad):
        J = z.shape[1] // SLOW
        x = self.place(z[:, :J * SLOW]).unflatten(1, (J, SLOW))
        return self.slow.state(x, padvec(pad[:, :J * SLOW]).unflatten(1, (J, SLOW)))

    def loss(self, tok, pad, cam=None, evb=None, term=None, foot=None, par=None, keep=False):
        z = self.encode(tok)
        a = blocks(pad, self.k)
        zk = z[:, ::self.k][:, :a.shape[1]]
        p = self.predict(zk[:, :-1], a[:, :-1])
        pred = (p - zk[:, 1:]).pow(2).mean()
        f = z.reshape(-1, self.d)
        n = min(128, len(f))
        sig = self.sig(f[torch.randperm(len(f), device=f.device)[:len(f) // n * n]].view(-1, n, self.d))
        lg = self.inverse(zk[:, :-self.m], zk[:, self.m:]).float()
        tgt = self.targets(pad, lg.shape[1])
        st = F.cross_entropy(lg[..., :25].flatten(0, -2), tgt[..., 0].flatten().long())
        bt = F.binary_cross_entropy_with_logits(lg[..., 25:], tgt[..., 1:].float())
        out = {"pred": pred, "sigreg": sig, "idm_stick": st, "idm_btn": bt}
        loss = pred + self.lam * sig + self.widm * (st + bt)
        if cam is not None:
            ok = torch.isfinite(cam).all(-1)[:, 1:]
            y = (torch.nan_to_num(cam[:, 1:]) / CAMSCALE.to(cam.device)).clamp(-6, 6)
            e = F.smooth_l1_loss(self.view(z[:, :-1], z[:, 1:]).float(), y, reduction="none").sum(-1)
            out["view"] = (e * ok).sum() / ok.sum().clamp_min(1)
            loss = loss + self.wview * out["view"]
        if evb is not None and self.k == 1:
            y, m = events(evb, term)
            y, m = y[:, :-1], m[:, :-1]
            for name, x in (("ev_pred", self.event(p)), ("ev_state", self.event(zk[:, :-1].detach(), True))):
                b = F.binary_cross_entropy_with_logits(x.float(), y, reduction="none")
                out[name] = (b * m).sum() / m.sum().clamp_min(1)
                loss = loss + self.wev * out[name]
            out["ev_rate"] = (y * m).sum((0, 1, 3)).float() / m.sum((0, 1, 3)).clamp_min(1)
        if self.winv:
            b, t, kk = still(pad, foot)
            if len(b):
                out["inv"] = (self.place(z[b, t]) - self.place(z[b, t + kk])).float().pow(2).mean()
                loss = loss + self.winv * out["inv"]
            out["inv_pairs"] = torch.tensor(float(len(b)), device=z.device)
        if self.wplace and par is not None:
            B, T = z.shape[:2]
            k = torch.randint(1, 51, (B, 64), device=z.device)
            t = (torch.rand(B, 64, device=z.device) * (T - k)).long()
            b = torch.arange(B, device=z.device)[:, None].expand_as(t)
            r = torch.where(torch.isfinite(par[..., 0]) & (par[..., 1] > 0.3), par[..., 0], float("inf"))
            c = torch.cat([torch.zeros_like(r[:, :1]), r.cumsum(1)], 1)
            P = c[b, t + k + 1] - c[b, t + 1]
            ok = torch.isfinite(P)
            if ok.sum() > 8:
                q = torch.quantile(P[ok], self.pq)
                pos = ok & (P <= q)
                out["place_tie"] = (self.placec(z[b, t]) - self.placec(z[b, t + k])).float().pow(2).mean(-1)[pos].mean()
                out["place_pairs"] = pos.float().sum()
                loss = loss + self.wplace * out["place_tie"]
        if self.slow is not None and z.shape[1] >= 3 * SLOW:
            sj = self.slowstate(z, pad)
            J = sj.shape[1]
            pv = padvec(pad[:, :J * SLOW]).unflatten(1, (J, SLOW))
            s1 = self.slow.step(sj[:, :-1], pv[:, 1:])
            s2 = self.slow.step(s1[:, :-1], pv[:, 2:])
            out["slow1"], out["slow2"] = (s1 - sj[:, 1:]).float().pow(2).mean(), (s2 - sj[:, 2:]).float().pow(2).mean()
            f = sj.reshape(-1, sj.shape[-1])
            n = min(128, len(f))
            out["slow_sig"] = self.sig(f[torch.randperm(len(f), device=f.device)[:len(f) // n * n]].view(-1, n, f.shape[-1]))
            loss = loss + self.wslow * (out["slow1"] + out["slow2"] + self.lam * out["slow_sig"])
            if cam is not None:
                c = cam[:, :J * SLOW].unflatten(1, (J, SLOW))[:, 1:]
                ok = torch.isfinite(c).all(-1).all(-1)
                y = (torch.nan_to_num(c).sum(2) / (CAMSCALE.to(cam.device) * SLOW ** 0.5)).clamp(-6, 6)
                e = F.smooth_l1_loss(rows(self.slow.aux, torch.cat([sj[:, :-1], sj[:, 1:]], -1)).float(), y, reduction="none").sum(-1)
                out["slow_aux"] = (e * ok).sum() / ok.sum().clamp_min(1)
                loss = loss + self.waux * out["slow_aux"]
        with torch.no_grad():
            out["idm_acc"] = (lg[..., :25].argmax(-1) == tgt[..., 0]).float().mean()
            out["idm_major"] = (tgt[..., 0] == tgt[..., 0].flatten().mode().values).float().mean()
            out["persist"] = (zk[:, :-1] - zk[:, 1:]).pow(2).mean()
            out["std"] = z.float().std((0, 1)).mean()
        out["loss"] = loss
        if keep:
            out["z"] = z.detach()
        return out


class Feed:
    def __init__(self, archive, hist=150, threads=32, camdir=CAMDIR):
        self.ar, self.hist, self.lock, self.cursor, self.camdir = archive, hist, threading.Lock(), 0, camdir
        self.fd = [os.open(r.root / "tok.bin", os.O_RDONLY) for r in archive.runs]
        self.cams, self.pars, self.evs, self.drawn = [None] * len(archive.runs), [None] * len(archive.runs), [None] * len(archive.runs), {}
        self.objs = [None] * len(archive.runs)
        self.pool = ThreadPoolExecutor(threads)

    def keys(self, batch, L, split="train", recent=None):
        recent = np.arange(batch) < batch // 2 if recent is None else recent
        with self.lock:
            self.cursor += batch
            k = np.array([self.ar.window(L, bool(recent[i]), split) for i in range(batch)], np.int64).reshape(batch, 3)
            for s in k[:, 0]:
                self.drawn[int(s)] = self.drawn.get(int(s), 0) + 1
            return k

    def cam(self, s, t, b, L, kind="cam"):
        run, c, w = self.ar.runs[s], self.cams[s] if kind == "cam" else self.pars[s], 3 if kind == "cam" else 2
        if c is None or len(c) < t + L:
            f = os.path.join(self.camdir, str(run.root).split("/runs/")[-1].replace("/", "_") + (".bin" if kind == "cam" else ".par.bin"))
            k = os.path.getsize(f) // (run.n * 2 * w) if os.path.exists(f) else 0
            c = np.memmap(f, np.float16, "r", shape=(k, run.n, w)) if k else np.zeros((0, run.n, w), np.float16)
            if kind == "cam":
                self.cams[s] = c
            else:
                self.pars[s] = c
        out = np.full((L, w), np.nan, np.float32)
        x = np.asarray(c[t:t + L, b], np.float32)
        out[:len(x)] = x
        return out

    def evb(self, s, t, b, L):
        run = self.ar.runs[s]
        if self.evs[s] is None or len(self.evs[s]) < t + L:
            f = os.path.join(EVDIR, str(run.root).split("/runs/")[-1].replace("/", "_") + ".bin")
            k = os.path.getsize(f) // run.n if os.path.exists(f) else 0
            self.evs[s] = np.memmap(f, np.uint8, "r", shape=(k, run.n)) if k else np.zeros((0, run.n), np.uint8)
        out = np.full(L, 56, np.uint8)
        x = np.asarray(self.evs[s][t:t + L, b])
        out[:len(x)] = x
        return out

    def obj(self, s, t, b, L):
        from couch.agent.ledger import LABELS, name
        run = self.ar.runs[s]
        if run.v.get("r") is not None:
            x = (np.asarray(run.v["r"][t:t + L, b], np.float32), np.asarray(run.v["rsrc"][t:t + L, b], np.uint8))
        else:
            if self.objs[s] is None or len(self.objs[s][0]) < t + L:
                f = os.path.join(LABELS, name(run.root))
                k = os.path.getsize(f + ".src.bin") // run.n if os.path.exists(f + ".src.bin") else 0
                self.objs[s] = (np.memmap(f + ".r.bin", np.float16, "r", shape=(k, run.n)), np.memmap(f + ".src.bin", np.uint8, "r", shape=(k, run.n))) if k else (np.zeros((0, run.n), np.float16), np.zeros((0, run.n), np.uint8))
            x = (np.asarray(self.objs[s][0][t:t + L, b], np.float32), np.asarray(self.objs[s][1][t:t + L, b], np.uint8))
        r, src = np.zeros(L, np.float32), np.zeros(L, np.uint8)
        r[:len(x[0])], src[:len(x[1])] = x
        return r, src

    def one(self, s, t, b, L):
        run, out = self.ar.runs[s], np.empty((L, 15, 20, 64), np.int8)
        for i in range(L):
            out[i] = np.frombuffer(os.pread(self.fd[s], 19200, ((t + i) * run.n + b) * 19200), np.int8).reshape(15, 20, 64)
        r = np.arange(t, t + L)
        foot = np.asarray(run.v["foot"][t:t + L, b], np.float32) if run.v.get("foot") is not None else np.full((L, 5), np.nan, np.float32)
        cnt = np.asarray(run.v["count"][t:t + L, b], np.int16) if run.v.get("count") is not None else np.full((L, 4), -1, np.int16)
        flag = np.asarray(run.v["flag"][t:t + L, b], np.uint8)
        return (out, np.asarray(run.v["pad"][t:t + L, b], np.int64), self.cam(s, t, b, L), self.evb(s, t, b, L), run.term[r, b], foot, self.cam(s, t, b, L, "par"), *self.obj(s, t, b, L), cnt, flag)

    def read(self, key, L):
        cols = zip(*self.pool.map(lambda x: self.one(int(x[0]), int(x[1]), int(x[2]), L), key))
        return {k: torch.from_numpy(np.stack(v)) for k, v in zip(("tokens", "pad", "cam", "evb", "term", "foot", "par", "r", "src", "cnt", "flag"), cols)}

    def sample(self, batch, seq_len, hist=None, split="train"):
        L = (self.hist if hist is None else hist) + seq_len
        key = self.keys(batch, L, split)
        return self.read(key, L) | {"key": torch.from_numpy(key)}

    def stream(self, batch, seq_len, depth=6, workers=3):
        q = queue.Queue(depth)

        def fill():
            while True:
                x = self.sample(batch, seq_len)
                q.put({k: v.pin_memory() for k, v in x.items()} if torch.cuda.is_available() else x)

        for _ in range(workers):
            threading.Thread(target=fill, daemon=True).start()
        return q

    def state_dict(self):
        return {"archive": self.ar.state(), "cursor": self.cursor}

    def load_state_dict(self, st):
        self.ar.load(st["archive"])
        self.cursor = st["cursor"]
