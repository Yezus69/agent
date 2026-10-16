import copy
import math
import threading
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

H, CELL, CROP, PAD = 20, 16, 64, 40
YY, XX = torch.meshgrid(torch.arange(15), torch.arange(20), indexing="ij")
GRID = torch.stack([XX.flatten() * CELL + 8, YY.flatten() * CELL + 8], -1).float()


def onehot(p, factors):
    return torch.cat([F.one_hot(p[..., j].long(), k) for j, k in enumerate(factors)], -1).float()


def q8(x):
    return (x * (127 / 4)).round().clamp(-127, 127).to(torch.int8)


def decode(t):
    return t.float() * (4 / 127)


class Chunks:
    def __init__(self, n, factors, seed, press=(0.35, 0.15, 0.15, 0.08, 0.08, 0.04, 0.04, 0.0), outer=0.7, lo=2, hi=25):
        self.n, self.factors, self.rng = n, list(factors), np.random.default_rng(seed)
        nb = len(factors) - 1
        self.press, self.outer, self.lo, self.hi = np.array(press[:nb] + (0.0,) * max(0, nb - len(press))), outer, lo, hi
        g = int(round(math.sqrt(factors[0])))
        self.ring = [c for c in range(factors[0]) if max(abs(c % g - g // 2), abs(c // g - g // 2)) == g // 2]
        self.cur, self.pos = self.seq(n, 400), 0

    def seq(self, k, h=H):
        r, S = self.rng, max(2, h // self.lo + 1)
        d = np.round(np.exp(r.uniform(math.log(self.lo), math.log(self.hi), (k, S)))).astype(int)
        seg = (np.arange(h)[None, :, None] >= np.cumsum(d, 1)[:, None, :]).sum(-1)
        start = np.concatenate([np.zeros((k, 1), int), np.cumsum(d, 1)[:, :-1]], 1)
        cell = np.where(r.random((k, S)) < self.outer, np.array(self.ring)[r.integers(0, len(self.ring), (k, S))], r.integers(0, self.factors[0], (k, S)))
        out = np.zeros((k, h, len(self.factors)), np.int64)
        out[..., 0] = np.take_along_axis(cell, seg, 1)
        nb = len(self.factors) - 1
        on = r.random((k, S, nb)) < self.press
        held = r.random((k, S, nb)) < 0.3
        at = (r.random((k, S, nb)) * d[..., None]).astype(int)
        width = r.integers(1, 4, (k, S, nb))
        t = np.arange(h)[None, :, None] - np.take_along_axis(start, seg, 1)[..., None]
        ix = seg[..., None].repeat(nb, -1)
        g = lambda a: np.take_along_axis(a, ix, 1)
        out[..., 1:] = g(on) & (g(held) | ((t >= g(at)) & (t < g(at) + g(width))))
        return out

    def step(self):
        if self.pos >= self.cur.shape[1]:
            self.cur, self.pos = self.seq(self.n, 400), 0
        self.pos += 1
        return self.cur[:, self.pos - 1]


def block(i, o, d=1):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=d, dilation=d), nn.GroupNorm(8, o), nn.GELU())


class Stage(nn.Module):
    def __init__(self, body, w, glob):
        super().__init__()
        self.body, self.head, self.glob = nn.Sequential(*body), nn.Conv2d(w, 3, 1), nn.Linear(2 * w, glob)

    def forward(self, x):
        h = self.body(x)
        o = self.head(h)
        a = o[:, 0].flatten(1).softmax(1)
        return o[:, 0], torch.sigmoid(o[:, 1:3]), self.glob(torch.cat([h.mean((2, 3)), (h.flatten(2) * a[:, None]).sum(2)], 1))


def point(heat, off, cell):
    W = heat.shape[-1]
    k = heat.flatten(1).argmax(1)
    i, j, b = k // W, k % W, torch.arange(len(k), device=k.device)
    return torch.stack([(j + off[b, 0, i, j]) * cell, (i + off[b, 1, i, j]) * cell], 1)


class Foot(nn.Module):
    def __init__(self, k=64):
        super().__init__()
        self.coarse = Stage((block(3 * k, 128), block(128, 128), block(128, 128, 2), block(128, 128, 4), block(128, 128)), 128, 5)
        self.fine = Stage((block(3, 32), nn.MaxPool2d(2), block(32, 64), nn.MaxPool2d(2), block(64, 96), block(96, 96, 2), block(96, 96, 4), block(96, 96)), 96, 4)

    @torch.no_grad()
    def forward(self, tok3, img=None):
        heat, off, g = self.coarse(decode(tok3).permute(0, 1, 4, 2, 3).flatten(1, 2))
        uv, pc = point(heat, off, CELL), g[:, 1:].softmax(1)
        if img is not None:
            p = F.pad(img.permute(0, 3, 1, 2), (PAD, PAD, PAD, PAD))
            x0 = (uv[:, 0].round().long() - CROP // 2).clamp(-PAD, 320 + PAD - CROP)
            y0 = (uv[:, 1].round().long() - CROP // 2).clamp(-PAD, 240 + PAD - CROP)
            r, b = torch.arange(CROP, device=img.device), torch.arange(len(uv), device=img.device)[:, None, None]
            c = p[b, :, ((y0 + PAD)[:, None] + r)[:, :, None], ((x0 + PAD)[:, None] + r)[:, None, :]].permute(0, 3, 1, 2)
            fh, fo, fg = self.fine(c.float() / 127.5 - 1)
            fine = torch.stack([x0, y0], 1).float() + point(fh, fo, 4)
            uv = torch.where(((fine - uv).norm(dim=1) < 8)[:, None], fine, uv)
            pc = (pc + fg.softmax(1)) / 2
        return torch.cat([uv, torch.sigmoid(g[:, :1]), pc[:, :2]], 1)


def corr(a, b, r=5):
    a, b = F.normalize(a, dim=1), F.normalize(b, dim=1)
    bp = F.pad(b, (r, r, r, r))
    return torch.stack([(a * bp[:, :, dy:dy + 15, dx:dx + 20]).sum(1) for dy in range(2 * r + 1) for dx in range(2 * r + 1)], 1)


class Res(nn.Module):
    def __init__(self, w, d):
        super().__init__()
        self.c1, self.c2 = nn.Conv2d(w, w, 3, padding=d, dilation=d), nn.Conv2d(w, w, 3, padding=1)
        self.n1, self.n2, self.g = nn.GroupNorm(8, w), nn.GroupNorm(8, w), nn.Linear(w, w)

    def forward(self, x):
        h = F.gelu(self.n1(self.c1(x)))
        return F.gelu(x + self.n2(self.c2(h)) + self.g(h.mean((2, 3)))[..., None, None])


class Flow(nn.Module):
    def __init__(self, factors, k=64, w=160, fut=4):
        super().__init__()
        self.factors, A = list(factors), sum(factors)
        self.pin, self.fin = nn.Linear(2 * A, 32), nn.Linear(fut * A, 64)
        self.inp = nn.Conv2d(2 * k + 2 * 121 + 34, w, 1)
        self.body = nn.Sequential(Res(w, 1), Res(w, 2), Res(w, 4), Res(w, 1), Res(w, 2))
        self.flow = nn.Conv2d(w, 4, 1)
        self.fb = nn.Sequential(nn.Conv2d(w + 64, w, 3, padding=1), nn.GELU(), nn.Conv2d(w, w, 3, padding=2, dilation=2), nn.GELU(), nn.Conv2d(w, 4, 1))
        self.register_buffer("pos", torch.stack(torch.meshgrid(torch.linspace(-1, 1, 15), torch.linspace(-1, 1, 20), indexing="ij"))[None])

    def forward(self, a, b, prev):
        p = F.gelu(self.pin(prev))[..., None, None].expand(-1, -1, 15, 20)
        x = torch.cat([a, b, corr(a, b), corr(b, a), p, self.pos.expand(len(a), -1, -1, -1)], 1)
        return self.flow(self.body(self.inp(x)))

    @torch.no_grad()
    def carry(self, px, tok_prev, tok_now, prev):
        o = self(decode(tok_prev).permute(0, 3, 1, 2), decode(tok_now).permute(0, 3, 1, 2), torch.cat([onehot(prev[:, 0], self.factors), onehot(prev[:, 1], self.factors)], -1))
        g = torch.stack([(px[..., 0] - 8) / 152 - 1, (px[..., 1] - 8) / 112 - 1], -1)
        s = F.grid_sample(o, g[:, :, None], align_corners=True, padding_mode="border")[..., 0].permute(0, 2, 1)
        return px + s[..., :2], torch.sigmoid(s[..., 3])


class Dyn(nn.Module):
    def __init__(self, factors, k=64, w=256, drop=0.5, tdrop=0.2):
        super().__init__()
        self.factors, A = list(factors), sum(factors)
        self.drop, self.tdrop = nn.Dropout(drop), nn.Dropout2d(tdrop)
        self.enc = nn.Sequential(nn.Conv2d(3 * k + 3, 128, 3, padding=1), nn.GELU(), nn.Conv2d(128, 128, 3, 2, 1), nn.GELU(), nn.Conv2d(128, 128, 3, 2, 1), nn.GELU(), nn.Flatten(), nn.Linear(128 * 4 * 5, 512), nn.GELU())
        self.prev, self.h0 = nn.Linear(2 * A + 15, 128), nn.Linear(640, w)
        self.gru, self.out = nn.GRU(A, w, batch_first=True), nn.Linear(w, 3)

    def init(self, tok3, prev, foot3):
        g = torch.stack(torch.meshgrid(torch.arange(15, device=foot3.device), torch.arange(20, device=foot3.device), indexing="ij"), -1).float()
        u, v = (foot3[..., 0] - 8) / 16, (foot3[..., 1] - 8) / 16
        heat = torch.exp(-((g[None, None, ..., 1] - u[..., None, None]) ** 2 + (g[None, None, ..., 0] - v[..., None, None]) ** 2) / 0.98) * foot3[..., 2, None, None]
        f = torch.stack([foot3[..., 0] / 160 - 1, foot3[..., 1] / 120 - 1, foot3[..., 2], foot3[..., 3], foot3[..., 4]], -1).flatten(1)
        x = torch.cat([self.tdrop(decode(tok3).permute(0, 1, 4, 2, 3).flatten(1, 2)), heat], 1)
        return torch.tanh(self.h0(self.drop(torch.cat([self.enc(x), F.gelu(self.prev(torch.cat([prev, f], -1)))], -1))))

    def forward(self, tok3, prev, foot3, fut):
        return self.out(self.gru(fut, self.init(tok3, prev, foot3)[None])[0])

    @torch.no_grad()
    def rollout(self, tok3, prev, foot3, futs):
        B, S = futs.shape[:2]
        p = torch.cat([onehot(prev[:, 0], self.factors), onehot(prev[:, 1], self.factors)], -1)
        h = self.init(tok3, p, foot3)[:, None].expand(-1, S, -1).reshape(B * S, -1)
        o = self.out(self.gru(onehot(futs, self.factors).flatten(0, 1), h[None].contiguous())[0]).view(B, S, futs.shape[2], 3)
        return foot3[:, -1, None, None, :2] + o[..., :2]


class Planner:
    def __init__(self, n, chunks, samples=256, cost=3.0, ks=(4, 9, 19)):
        self.chunks, self.samples, self.cost, self.ks, self.best = chunks, samples, cost, ks, [None] * n

    def __call__(self, dyn, idx, tok3, prev, foot3, goals):
        seq = np.stack([self.chunks.seq(self.samples) for _ in idx])
        for j, i in enumerate(idx):
            if self.best[i] is not None:
                seq[j, -1] = np.concatenate([self.best[i][1:], self.best[i][-1:]], 0)
        pred = dyn.rollout(tok3, prev, foot3, torch.as_tensor(seq, device=goals.device))
        ks = torch.tensor(self.ks, device=goals.device)
        d = (pred[:, :, ks] - goals[:, None, None]).norm(dim=-1) + self.cost * (ks + 1).float()
        b = d.min(-1).values.argmin(-1).cpu().numpy()
        for j, i in enumerate(idx):
            self.best[i] = seq[j, b[j]]
        return seq[np.arange(len(idx)), b, 0]


class Press:
    def __init__(self, n):
        self.want, self.left, self.btn = np.full(n, -1), np.zeros(n, int), np.zeros(n, int)

    def set(self, i, b):
        self.want[i], self.left[i] = b, 0

    def reset(self, d):
        self.want[d], self.left[d] = -1, 0

    def __call__(self, pads, has, gap, radius=40):
        go = has & (gap < radius) & (self.want >= 0) & (self.left == 0)
        self.btn[go], self.left[go], self.want[go] = self.want[go], 4, -1
        for i in np.flatnonzero(self.left > 0):
            pads[i, 1 + self.btn[i]] = int(self.left[i] > 1)
        self.left -= self.left > 0
        return pads


class Asks:
    def __init__(self, n, dev, hw=(240, 320)):
        self.grid, self.hw = GRID.to(dev), hw
        self.pts, self.vis, self.live = self.grid[None].repeat(n, 1, 1), torch.ones(n, 300, device=dev), np.zeros(n, bool)

    def seed(self, i):
        self.pts[i], self.vis[i], self.live[i] = self.grid, 1.0, True

    def void(self, d):
        self.live[d] = False

    def update(self, pts, vis):
        self.pts, self.vis = pts, torch.minimum(self.vis, vis)

    def map(self, i, x, y, radius=24.0):
        if not self.live[i]:
            return None
        p = torch.tensor([float(x), float(y)], device=self.grid.device)
        d = (self.grid - p).norm(dim=-1)
        w = ((d < radius) & (self.vis[i] > 0.5)).float() / (d + 4)
        if (w > 0).sum() < 2:
            return None
        q = p + (w[:, None] * (self.pts[i] - self.grid)).sum(0) / w.sum()
        if not (0 <= q[0] < self.hw[1] and 0 <= q[1] < self.hw[0]):
            return None
        return q


class Head(nn.Module):
    def __init__(self, frames=3, k=64, w=96, drop=0.2):
        super().__init__()
        self.frames, self.drop = frames, nn.Dropout(drop)
        self.inp = nn.Conv2d(frames * k + 2, w, 1)
        self.body = nn.Sequential(Res(w, 1), Res(w, 2), Res(w, 4), Res(w, 1))
        self.out = nn.Conv2d(w, 3, 1)
        self.edge = nn.Sequential(nn.Linear(2 * w, w), nn.GELU(), nn.Linear(w, 4))
        self.register_buffer("pos", torch.stack(torch.meshgrid(torch.linspace(-1, 1, 15), torch.linspace(-1, 1, 20), indexing="ij"))[None])

    def forward(self, tok):
        x = decode(tok[:, -self.frames:]).permute(0, 1, 4, 2, 3).flatten(1, 2)
        h = self.body(self.inp(torch.cat([self.drop(x), self.pos.expand(len(x), -1, -1, -1)], 1)))
        o = self.out(h)
        a = o[:, 0].flatten(1).softmax(1)
        return torch.cat([o[:, 0].flatten(1), self.edge(torch.cat([h.mean((2, 3)), (h.flatten(2) * a[:, None]).sum(2)], 1))], 1), torch.sigmoid(o[:, 1:3])

    @torch.no_grad()
    def point(self, tok):
        logits, off = self(tok)
        p = logits.softmax(1)
        on = p[:, :300].sum(1) >= p[:, 300:].sum(1)
        logits = logits.clone()
        logits[on, 300:], logits[~on, :300] = -1e9, -1e9
        k = logits.argmax(1)
        c, b = k.clamp(max=299), torch.arange(len(k), device=k.device)
        i, j = c // 20, c % 20
        return k, torch.stack([(j + off[b, 0, i, j]) * CELL, (i + off[b, 1, i, j]) * CELL], 1)


class Proposer:
    instant, edges = True, ("left", "right", "top", "bottom")

    def __init__(self, head, n, every=120, gap=30):
        self.head, self.n, self.every, self.gap = head, n, every, gap
        self.asked, self.fut, self.tok3, self.answers = np.full(n, -10 ** 9), [None] * n, None, []

    def offer(self, jpgs):
        pass

    def drop(self, i):
        self.asked[i] = -10 ** 9

    def __call__(self, t, idle, free=None):
        out = [None] * self.n
        due = [i for i in range(self.n) if (free is None or free[i]) and (t - self.asked[i] >= self.every or (idle[i] and t - self.asked[i] >= self.gap))]
        if self.tok3 is None or not due:
            return out
        k, xy = self.head.point(self.tok3[due])
        for j, i in enumerate(due):
            self.asked[i] = t
            kk = int(k[j])
            out[i] = ("edge", self.edges[kk - 300]) if kk >= 300 else ("goal", float(xy[j, 0]), float(xy[j, 1]), "walk", -1)
            self.answers.append({"env": i, "t": int(t), "k": kk})
        return out


class Labels:
    def __init__(self, n, factors, dev, ring=3000, k=H):
        self.n, self.R, self.K, self.dev = n, ring, k, dev
        self.tok = torch.zeros(n, ring, 15, 20, 64, dtype=torch.int8, device=dev)
        self.pad = torch.zeros(ring, n, len(factors), dtype=torch.long, device=dev)
        self.foot = torch.zeros(ring, n, 5, device=dev)
        self.y = torch.full((ring, n, k, 2), float("nan"), device=dev)
        self.done = torch.zeros(ring, n, dtype=torch.bool, device=dev)
        self.live, self.traj = torch.zeros(k, n, 300, 2, device=dev), torch.zeros(k, k + 1, n, 300, 2, device=dev)
        self.vis = torch.ones(k, k + 1, n, 300, device=dev)
        self.grid, self.t, self.launch = GRID.to(dev), 0, [-1] * k

    def step(self, flow, tok3, prev, foot, pads, done=None):
        t, s, n, K = self.t, self.t % self.R, self.n, self.K
        self.tok[:, s], self.foot[s], self.pad[s] = tok3[:, 2], foot, pads
        self.done[s] = False if done is None else done
        if t > 0:
            moved, vis = flow.carry(self.live.permute(1, 0, 2, 3).reshape(n, K * 300, 2), tok3[:, 1], tok3[:, 2], prev)
            self.live = moved.view(n, K, 300, 2).permute(1, 0, 2, 3).contiguous()
            vis = vis.view(n, K, 300).permute(1, 0, 2)
            for j in range(K):
                a = t - self.launch[j]
                if self.launch[j] >= 0 and 1 <= a <= K:
                    self.traj[j, a], self.vis[j, a] = self.live[j], torch.minimum(self.vis[j, a - 1], vis[j])
        slot = t % K
        if self.launch[slot] >= 0 and t - self.launch[slot] == K:
            self.finish(self.launch[slot], slot)
        g = self.grid[None].expand(n, -1, -1)
        self.live[slot], self.traj[slot, 0], self.vis[slot, 0], self.launch[slot] = g, g, 1.0, t
        self.t += 1

    def finish(self, s0, slot):
        f0, g = self.foot[s0 % self.R], self.grid[None]
        box = ((g[..., 0] - f0[:, None, 0]).abs() < 28) & (g[..., 1] > f0[:, None, 1] - 60) & (g[..., 1] < f0[:, None, 1] + 6)
        cross = torch.stack([self.done[(s0 + j) % self.R] for j in range(1, self.K + 1)], 1).cummax(1).values
        for k in range(1, self.K + 1):
            fk, pk = self.foot[(s0 + k) % self.R], self.traj[slot, k]
            d = (pk - fk[:, None, :2]).norm(dim=-1)
            cand = (d < 32) & (pk[..., 1] >= fk[:, None, 1] - 8) & ~box & (self.vis[slot, k] > 0.5)
            w = cand / (d + 4)
            est = fk[:, :2] + (w[..., None] * (g - pk)).sum(1) / w.sum(1, keepdim=True).clamp_min(1e-9) - f0[:, :2]
            ok = (cand.sum(1) >= 2) & (fk[:, 2] >= 0.5) & (f0[:, 2] >= 0.5) & (fk[:, 3] >= 0.5) & ~cross[:, k - 1]
            self.y[s0 % self.R, :, k - 1] = torch.where(ok[:, None], est, torch.full_like(est, float("nan")))


class Learner(threading.Thread):
    def __init__(self, dyn, labels, envs, lr=1e-4, sync=50, batch=256):
        super().__init__(daemon=True)
        self.dyn, self.live, self.labels, self.envs = dyn, copy.deepcopy(dyn).train(), labels, list(envs)
        self.opt = torch.optim.AdamW(self.live.parameters(), lr, weight_decay=0.05)
        self.lock, self.stop, self.sync, self.batch, self.steps, self.loss = threading.Lock(), False, sync, batch, 0, 0.0
        self.scale = torch.linspace(8, 60, labels.K, device=labels.dev)

    def run(self):
        L, dev, R = self.labels, self.labels.dev, self.labels.R
        while not self.stop:
            hi = L.t - L.K - 2
            if hi < 10:
                time.sleep(0.05)
                continue
            t = torch.randint(max(2, hi - R + L.K + 4), hi, (self.batch,), device=dev)
            e = torch.as_tensor(self.envs, device=dev)[torch.randint(0, len(self.envs), (self.batch,), device=dev)]
            y = L.y[t % R, e]
            m = torch.isfinite(y[..., 0])
            keep = m.any(1) & ~L.done[(t - 1) % R, e] & ~L.done[t % R, e]
            t, e, y, m = t[keep], e[keep], y[keep], m[keep]
            if len(t) < 16:
                time.sleep(0.02)
                continue
            r = lambda u: u % R
            x = torch.stack([L.tok[e, r(t - 2)], L.tok[e, r(t - 1)], L.tok[e, r(t)]], 1)
            f3 = torch.stack([L.foot[r(t - 2), e], L.foot[r(t - 1), e], L.foot[r(t), e]], 1)
            prev = torch.cat([onehot(L.pad[r(t - 2), e], self.dyn.factors), onehot(L.pad[r(t - 1), e], self.dyn.factors)], -1)
            fut = onehot(L.pad[r(t[:, None] + torch.arange(H, device=dev)[None]), e[:, None].expand(-1, H)], self.dyn.factors)
            o = self.live(x, prev, f3, fut)
            l = F.smooth_l1_loss(o[..., :2] / self.scale[None, :, None], torch.nan_to_num(y) / self.scale[None, :, None], reduction="none").sum(-1)
            loss = (l * m).sum() / m.sum()
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
            self.steps += 1
            self.loss = 0.99 * self.loss + 0.01 * float(loss.detach())
            if self.steps % self.sync == 0:
                with self.lock:
                    self.dyn.load_state_dict(self.live.state_dict())
