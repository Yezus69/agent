import collections
import copy
import json
import math
import os
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from couch.perception.entities import REC, SLOTS, pack

H, CELL, CROP, PAD, BACK = 20, 16, 64, 40, 600
HIT, DEATH, WET, FADE, EXIT, ENTRY, ARRIVE, DEALT = 1, 2, 4, 8, 16, 32, 64, 128
MILESTONE, ATTEMPT_OK = 1, 2
BINS = (10, 20, 40, 80, 160, 320, 640, 1280, 2560)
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
        self.cur, self.pos, self.gen = self.seq(n, 400), 0, {}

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

    def gseq(self, b, k, dev, h=H, press=None):
        S, nb, g = max(2, h // self.lo + 1), len(self.factors) - 1, self.gen.get(dev)
        if g is None:
            g = self.gen[dev] = torch.Generator(dev).manual_seed(int(self.rng.integers(2 ** 31)))
        u = lambda *s: torch.rand(*s, generator=g, device=dev)
        d = torch.exp(math.log(self.lo) + u(b, k, S) * math.log(self.hi / self.lo)).round().long()
        end = d.cumsum(-1)
        seg = (torch.arange(h, device=dev)[:, None] >= end[..., None, :]).sum(-1).clamp(max=S - 1)
        start = end - d
        ring = torch.as_tensor(self.ring, device=dev)
        cell = torch.where(u(b, k, S) < self.outer, ring[(u(b, k, S) * len(ring)).long().clamp(max=len(ring) - 1)], (u(b, k, S) * self.factors[0]).long().clamp(max=self.factors[0] - 1))
        out = torch.zeros(b, k, h, len(self.factors), dtype=torch.long, device=dev)
        out[..., 0] = cell.gather(-1, seg)
        on = u(b, k, S, nb) < (torch.as_tensor(self.press, dtype=torch.float32, device=dev) if press is None else torch.as_tensor(press, dtype=torch.float32, device=dev)[:, None, None, :])
        held, at, width = u(b, k, S, nb) < 0.3, (u(b, k, S, nb) * d[..., None]).long(), 1 + (u(b, k, S, nb) * 3).long().clamp(max=2)
        ix = seg[..., None].expand(-1, -1, -1, nb)
        t = (torch.arange(h, device=dev) - start.gather(-1, seg))[..., None]
        out[..., 1:] = (on.gather(2, ix) & (held.gather(2, ix) | ((t >= at.gather(2, ix)) & (t < at.gather(2, ix) + width.gather(2, ix))))).long()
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


def heat(foot3):
    g = torch.stack(torch.meshgrid(torch.arange(15, device=foot3.device), torch.arange(20, device=foot3.device), indexing="ij"), -1).float()
    u, v = (foot3[..., 0] - 8) / 16, (foot3[..., 1] - 8) / 16
    return torch.exp(-((g[None, None, ..., 1] - u[..., None, None]) ** 2 + (g[None, None, ..., 0] - v[..., None, None]) ** 2) / 0.98) * foot3[..., 2, None, None]


def tokmap(tok3):
    return decode(tok3).permute(0, 1, 4, 2, 3).flatten(1, 2)


def match(tok_s, tok_g, foot_g):
    a, b = F.normalize(decode(tok_s).flatten(1, 2), dim=-1), F.normalize(decode(tok_g).flatten(1, 2), dim=-1)
    sim = a @ b.transpose(1, 2)
    u, v = ((foot_g[:, 0] - 8) / CELL).round().long().clamp(0, 19), ((foot_g[:, 1] - 8) / CELL).round().long().clamp(0, 14)
    yy, xx = torch.meshgrid(torch.arange(15, device=sim.device), torch.arange(20, device=sim.device), indexing="ij")
    near = (((yy.flatten()[None] - v[:, None]).abs() <= 1) & ((xx.flatten()[None] - u[:, None]).abs() <= 1)).float()
    place = (sim + (near[:, None] - 1) * 4).amax(-1)
    return torch.stack([sim.amax(-1), place, (place * 8).softmax(-1) * 30], 1).view(-1, 3, 15, 20) * (foot_g[:, 2] > 0.5).float()[:, None, None, None]


class Dyn(nn.Module):
    def __init__(self, factors, k=64, w=256, drop=0.5, tdrop=0.2, bins=BINS):
        super().__init__()
        self.factors, A = list(factors), sum(factors)
        self.drop, self.tdrop = nn.Dropout(drop), nn.Dropout2d(tdrop)
        self.enc = nn.Sequential(nn.Conv2d(3 * k + 6, 128, 3, padding=1), nn.GELU(), nn.Conv2d(128, 128, 3, 2, 1), nn.GELU(), nn.Conv2d(128, 128, 3, 2, 1), nn.GELU(), nn.Flatten(), nn.Linear(128 * 4 * 5, 512), nn.GELU())
        self.prev, self.h0 = nn.Linear(2 * A + 15, 128), nn.Linear(640, w)
        self.gru, self.out = nn.GRU(A, w, batch_first=True), nn.Linear(w, 3)
        self.register_buffer("bins", torch.log(torch.tensor(bins, dtype=torch.float32)))
        self.psi = nn.Sequential(nn.Conv2d(3 * k + 3, 128, 3, padding=1), nn.GELU(), nn.Conv2d(128, 128, 3, 2, 1), nn.GELU(), nn.Conv2d(128, 128, 3, 2, 1), nn.GELU(), nn.Flatten(), nn.Linear(128 * 4 * 5, 512), nn.GELU(), nn.Linear(512, w))
        self.far = nn.Sequential(nn.Linear(3 * w, 512), nn.GELU(), nn.Linear(512, 512), nn.GELU(), nn.Linear(512, len(bins) + 1))
        self.lift = nn.Sequential(nn.Conv2d(3 * k + 8, 96, 1), Res(96, 1), Res(96, 2), Res(96, 4), Res(96, 1), nn.Conv2d(96, 3, 1))
        self.register_buffer("pos", torch.stack(torch.meshgrid(torch.linspace(-1, 1, 15), torch.linspace(-1, 1, 20), indexing="ij"))[None])

    def init(self, tok3, prev, foot3, tokg=None, footg=None):
        f = torch.stack([foot3[..., 0] / 160 - 1, foot3[..., 1] / 120 - 1, foot3[..., 2], foot3[..., 3], foot3[..., 4]], -1).flatten(1)
        m = match(tok3[:, -1], tokg, footg) if tokg is not None else torch.zeros(len(tok3), 3, 15, 20, device=tok3.device)
        x = torch.cat([self.tdrop(tokmap(tok3)), heat(foot3), m], 1)
        return torch.tanh(self.h0(self.drop(torch.cat([self.enc(x), F.gelu(self.prev(torch.cat([prev, f], -1)))], -1))))

    def goal(self, tok3, foot3):
        return self.psi(torch.cat([self.tdrop(tokmap(tok3)), heat(foot3)], 1))

    def where(self, tok3, foot3, tokg, footg):
        x = torch.cat([self.tdrop(tokmap(tok3)), heat(foot3), match(tok3[:, -1], tokg, footg), self.pos.expand(len(tok3), -1, -1, -1)], 1)
        o = self.lift(x)
        return o[:, 0].flatten(1), torch.sigmoid(o[:, 1:3])

    @torch.no_grad()
    def pixel(self, tok3, foot3, tokg, footg):
        logits, off = self.where(tok3, foot3, tokg, footg)
        return point(logits.view(-1, 15, 20), off, CELL)

    def forward(self, tok3, prev, foot3, fut, tokg=None, footg=None):
        h0 = self.init(tok3, prev, foot3, tokg, footg)
        h = self.gru(fut, h0[None])[0]
        return self.out(h), torch.cat([h0[:, None], h], 1)

    def reach(self, h, psi):
        return self.far(torch.cat([h, psi, h * psi], -1))

    def ticks(self, logits):
        p = logits.softmax(-1)
        return torch.exp((p[..., :-1] * self.bins).sum(-1) / p[..., :-1].sum(-1).clamp_min(1e-6)), p[..., -1]

    @torch.no_grad()
    def rollout(self, tok3, prev, foot3, futs, psi=None, tokg=None, footg=None, support=False):
        B, S, T = futs.shape[:3]
        p = torch.cat([onehot(prev[:, 0], self.factors), onehot(prev[:, 1], self.factors)], -1)
        h0 = self.init(tok3, p, foot3, tokg, footg)[:, None].expand(-1, S, -1).reshape(B * S, -1)
        h = self.gru(onehot(futs, self.factors).flatten(0, 1), h0[None].contiguous())[0]
        self.last = (futs, h0.view(B, S, -1)[:, 0], h.view(B, S, T, -1))
        o = self.out(h).view(B, S, T, 3)
        pix = foot3[:, -1, None, None, :2] + o[..., :2]
        if support:
            return pix, torch.sigmoid(o[..., 2])
        if psi is None:
            return pix
        hs = torch.cat([h0[:, None], h], 1).view(B, S, T + 1, -1)
        t, never = self.ticks(self.reach(hs, psi[:, None, None].expand(-1, S, T + 1, -1)))
        far = torch.exp(self.bins[-1]) * 2
        return pix, (torch.arange(T + 1, device=t.device).float() + (1 - never) * t + never * far).min(-1).values


class Planner:
    def __init__(self, n, chunks, samples=256, cost=3.0, ks=(4, 9, 19), stops=(0, 2, 4, 7, 10, 14), support=0.0, eps=0.0, commit=10, seed=0, keep=0.0):
        self.chunks, self.samples, self.cost, self.ks, self.stops, self.best, self.support, self.keep = chunks, samples, cost, ks, stops, [None] * n, support, keep
        self.eps, self.commit, self.left, self.rng, self.forced = eps, commit, np.zeros(n, int), np.random.default_rng(seed + 29), []
        self.outcome, self.score, self.flip = None, None, []

    def __call__(self, dyn, idx, tok3, prev, foot3, goals, psi=None, frame=None, tokg=None, footg=None, allow=None, haz=None, hold=None, risk=None, eps=None, goal3=None):
        dev = goals.device
        futs = self.chunks.gseq(len(idx), self.samples, dev) if self.score is None else self.score.pool(self, idx, foot3, goals, allow, tok3, prev)
        for j, i in enumerate(idx):
            if self.best[i] is not None:
                futs[j, -1] = torch.cat([self.best[i][1:], self.best[i][-1:]], 0)
        for m, k in enumerate(self.stops):
            futs[:, m, k:, 0], futs[:, m, k:, 1:] = self.chunks.factors[0] // 2, 0
        if allow is not None:
            futs[..., 1:] *= torch.as_tensor(np.asarray(allow), dtype=futs.dtype, device=dev)[:, None, None, :]
        sup = None
        if psi is None and self.support:
            pred, sup = dyn.rollout(tok3, prev, foot3, futs, support=True)
        elif psi is None:
            pred = dyn.rollout(tok3, prev, foot3, futs)
        else:
            pred, far = dyn.rollout(tok3, prev, foot3, futs, psi, tokg, footg)
        d = self.dist(pred, goals)
        if hold is not None:
            d = torch.where(torch.as_tensor(hold, device=dev)[:, None], (pred - goals[:, None, None]).norm(dim=-1).mean(-1), d)
        if psi is not None:
            d = torch.where(torch.as_tensor(frame, device=dev)[:, None], far, d)
        if haz is not None:
            d = d + self.danger(pred, *haz)
        if sup is not None:
            dry = (foot3[:, -1, 3] + foot3[:, -1, 4] > 0.5).float()[:, None]
            d = d + self.support * dry * (1 - sup[:, :, -5:].mean(-1))
        if risk is not None:
            d = d + self.risky(pred, *risk)
        if self.keep:
            warm = torch.as_tensor([self.best[i] is not None for i in idx], device=dev)
            d[:, -1] = torch.where(warm, d[:, -1] - self.keep, d[:, -1])
        if self.score is not None:
            d = self.score.cost(idx, tok3, prev, foot3, futs, d, goals)
        if goal3 is not None:
            g3 = goal3(idx, tok3, prev, foot3, futs, self.cost)
            b0, b1 = d.argmin(-1).tolist(), (d + g3).argmin(-1).tolist()
            self.flip = [(int(i), x, y) for i, x, y in zip(idx, b0, b1) if x != y]
            d = d + g3
        b = d.argmin(-1)
        if self.outcome is not None:
            b = self.outcome.choose(idx, futs, d, pred, sup if sup is not None else torch.ones_like(pred[..., 0]), foot3[:, -1], goals)
        eps = np.full(len(idx), self.eps) if eps is None else np.asarray(eps)
        if eps.any():
            if self.score is not None and hasattr(self.score, "plain"):
                m = self.score.plain(idx, d)
                k = (m.sum(-1) // 4).clamp(min=1)
                top = torch.where(m, d, torch.full_like(d, float("inf"))).argsort(-1)[:, :int(k.max())]
                pick = top[torch.arange(len(idx), device=dev), (torch.rand(len(idx), device=dev) * k).long().clamp(max=top.shape[1] - 1)]
                self.top = k
            else:
                top = d.argsort(-1)[:, :max(1, self.samples // 4)]
                pick = top[torch.arange(len(idx), device=dev), torch.randint(0, top.shape[1], (len(idx),), device=dev)]
            for j, i in enumerate(idx):
                if self.left[i] <= 0 and self.rng.random() < eps[j] / self.commit:
                    self.left[i] = self.commit
                    self.forced.append((int(i), int((d[j] < d[j, pick[j]]).sum())))
            on = torch.as_tensor(self.left[idx] > 0, device=dev)
            fresh = on & torch.as_tensor(self.left[idx] == self.commit, device=dev)
            b = torch.where(fresh, pick, torch.where(on, torch.full_like(b, self.samples - 1), b))
            self.left[idx] -= self.left[idx] > 0
        if self.score is not None:
            self.score.chose(self, idx, b)
        best = futs[torch.arange(len(idx), device=dev), b]
        for j, i in enumerate(idx):
            self.best[i] = best[j]
        return best[:, 0].cpu().numpy()

    def dist(self, pred, goals):
        ks = torch.tensor(self.ks, device=goals.device)
        return ((pred[:, :, ks] - goals[:, None, None]).norm(dim=-1) + self.cost * (ks + 1).float()).min(-1).values + (pred[:, :, -1] - goals[:, None]).norm(dim=-1)

    @staticmethod
    def risky(pred, maps, ks, weight):
        B, S = pred.shape[:2]
        out = torch.zeros(B, S, device=pred.device)
        for j, k in enumerate(ks):
            q = pred[:, :, min(k, pred.shape[2]) - 1]
            g = torch.stack([(q[..., 0] - 8) / 152 - 1, (q[..., 1] - 8) / 112 - 1], -1)[:, :, None]
            out = out + F.grid_sample(maps[:, j:j + 1], g, align_corners=True, padding_mode="border")[:, 0, :, 0]
        return weight[:, None] * out

    @staticmethod
    def danger(pred, pts, live, weight=120.0, sigma=14.0):
        near = torch.exp(-((pred[:, :, :, None] - pts[:, None, None]) ** 2).sum(-1) / (2 * sigma ** 2)) * live[:, None, None]
        return weight * near.mean(2).sum(-1)


class Ring:
    def __init__(self, n, dev, every=10, size=60):
        self.n, self.every, self.size = n, every, size
        self.tok = torch.zeros(n, size, 15, 20, 64, dtype=torch.int8, device=dev)
        self.foot = torch.zeros(n, size, 5, device=dev)
        self.len, self.head = np.zeros(n, int), np.zeros(n, int)

    def void(self, d):
        self.len[d], self.head[d] = 0, 0

    def step(self, t, tok, foot):
        if t % self.every:
            return
        self.tok[:, self.head[0]], self.foot[:, self.head[0]] = tok, foot
        self.head, self.len = (self.head + 1) % self.size, np.minimum(self.len + 1, self.size)

    def frames(self, i):
        m = self.len[i]
        return self.tok[i, :m], self.foot[i, :m]


@torch.no_grad()
def subgoal(dyn, tok3, foot3, prev, ring, i, gtok, gfoot, near=40):
    mt, mf = ring.frames(i)
    m = len(mt)
    pz = torch.cat([onehot(prev[:, 0], dyn.factors), onehot(prev[:, 1], dyn.factors)], -1)
    tg, fg = torch.cat([mt, gtok[None]]), torch.cat([mf, gfoot[None]])
    a, _ = dyn.ticks(dyn.reach(dyn.init(tok3.expand(m + 1, -1, -1, -1, -1), pz.expand(m + 1, -1), foot3.expand(m + 1, -1, -1), tg, fg), dyn.goal(tg[:, None].expand(-1, 3, -1, -1, -1), fg[:, None].expand(-1, 3, -1))))
    if m == 0 or a[-1] <= near:
        return gtok, gfoot
    neutral = torch.zeros(m, 2 * sum(dyn.factors), device=tok3.device)
    neutral[:, dyn.factors[0] // 2] = neutral[:, sum(dyn.factors) + dyn.factors[0] // 2] = 1
    b, _ = dyn.ticks(dyn.reach(dyn.init(mt[:, None].expand(-1, 3, -1, -1, -1), neutral, mf[:, None].expand(-1, 3, -1), gtok[None].expand(m, -1, -1, -1), gfoot[None].expand(m, -1)), dyn.goal(gtok[None, None].expand(m, 3, -1, -1, -1), gfoot[None, None].expand(m, 3, -1))))
    cost = torch.where(a[:m] <= near, a[:m] + b, torch.full_like(b, float("inf")))
    if not torch.isfinite(cost).any():
        j = int(a[:m].argmin())
    else:
        j = int(cost.argmin())
    return mt[j], mf[j]


class Program:
    def __init__(self, n, cap=300, jitter=0, neutral=12, seed=0):
        self.queue, self.then, self.pos, self.loop, self.ran, self.cap = [None] * n, [None] * n, np.zeros(n, int), np.zeros(n, int), np.zeros(n, int), cap
        self.jitter, self.neutral, self.rng, self.delays, self.lastdelay = jitter, neutral, np.random.default_rng(seed + 17), [], np.full(n, -1)
        self.gaps, self.grng = [], np.random.default_rng(seed + 19)

    def set(self, i, pads, cycles=1, gap=0):
        if gap and len(pads):
            p = next(k for k in range(1, len(pads) + 1) if k == len(pads) or (pads[k:] == pads[:-k]).all())
            btn = pads[:p, 1:]
            runs = np.flatnonzero(btn.any(1) & np.r_[True, (btn[1:] != btn[:-1]).any(1)])
            if len(runs) >= 2:
                e = runs[0] + int(np.argmax((btn[runs[0]:] != btn[runs[0]]).any(1)))
                d = int(self.grng.integers(0, gap + 1))
                at = np.repeat(np.arange(e, len(pads), p), d)
                wait = pads[at]
                wait[:, 1:] = 0
                pads = np.insert(pads, at, wait, 0)
                self.gaps.append((i, d))
        if self.jitter and len(pads) and int(cycles) <= 1 and pads[:, 1:].any():
            d = int(self.rng.integers(0, self.jitter + 1))
            wait = np.zeros((d, pads.shape[1]), pads.dtype)
            wait[:, 0] = self.neutral
            pads = np.concatenate([wait, pads], 0)
            self.delays.append((i, d))
            self.lastdelay[i] = d
        elif len(pads):
            self.lastdelay[i] = -1
        self.queue[i], self.pos[i], self.loop[i], self.ran[i] = (pads if len(pads) else None), 0, max(1, int(cycles)) if len(pads) else 0, 0

    def clear(self, i):
        self.queue[i], self.then[i], self.loop[i] = None, None, 0

    def arm(self, i, pads):
        self.then[i] = pads if pads is not None and len(pads) else None

    def arrived(self, idx):
        for i in idx:
            if self.then[i] is not None:
                self.set(i, self.then[i])
                self.then[i] = None

    def reset(self, d):
        for i in np.flatnonzero(d):
            self.clear(i)

    def active(self):
        return np.array([q is not None for q in self.queue])

    def remaining(self):
        return np.array([len(q) - self.pos[i] if q is not None else 0 for i, q in enumerate(self.queue)])

    def elapsed(self):
        return np.where(self.active(), self.ran, 0)

    def total(self):
        return np.array([min(self.cap, len(q) * self.loop[i]) if q is not None else 0 for i, q in enumerate(self.queue)])

    def __call__(self, pads):
        for i in np.flatnonzero(self.active()):
            pads[i] = self.queue[i][self.pos[i]]
            self.pos[i] += 1
            self.ran[i] += 1
            if self.pos[i] >= len(self.queue[i]):
                if self.ran[i] < min(self.cap, len(self.queue[i]) * self.loop[i]):
                    self.pos[i] = 0
                else:
                    self.queue[i], self.loop[i] = None, 0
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
        return p + (w[:, None] * (self.pts[i] - self.grid)).sum(0) / w.sum()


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
            out[i] = ("edge", self.edges[kk - 300]) if kk >= 300 else ("goal", float(xy[j, 0]), float(xy[j, 1]), None, -1)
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
            o, _ = self.live(x, prev, f3, fut)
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



def soft(px):
    g = torch.stack(torch.meshgrid(torch.arange(15, device=px.device), torch.arange(20, device=px.device), indexing="ij"), -1).float()
    d2 = (g[None, ..., 1] - ((px[:, 0] - 8) / CELL)[:, None, None]) ** 2 + (g[None, ..., 0] - ((px[:, 1] - 8) / CELL)[:, None, None]) ** 2
    h = torch.exp(-d2 / 2).flatten(1)
    return h / h.sum(1, keepdim=True)


def aim_loss(logits, off, px):
    nll = -(soft(px) * logits.log_softmax(-1)).sum(-1)
    c = ((px[:, 1] - 8) / CELL).round().long().clamp(0, 14) * 20 + ((px[:, 0] - 8) / CELL).round().long().clamp(0, 19)
    frac = torch.stack([(px[:, 0] - 8) / CELL - (c % 20), (px[:, 1] - 8) / CELL - (c // 20)], 1) + 0.5
    return nll + (off.flatten(2)[torch.arange(len(px), device=px.device), :, c] - frac).abs().sum(1)


def twohot(k, bins):
    x = torch.log(k.float().clamp_min(1.0))
    i = torch.bucketize(x, bins).clamp(1, len(bins) - 1)
    w = ((x - bins[i - 1]) / (bins[i] - bins[i - 1])).clamp(0, 1)
    t = torch.zeros(len(k), len(bins) + 1, device=k.device)
    t.scatter_(1, (i - 1)[:, None], (1 - w)[:, None])
    t.scatter_add_(1, i[:, None], w[:, None])
    never = ~torch.isfinite(k) | (k > bins.exp()[-1])
    return torch.where(never[:, None], F.one_hot(torch.full_like(i, len(bins)), len(bins) + 1).float(), t)


ACK = np.dtype([("ok", "u1"), ("late", "u1"), ("obs_ns", "<i8"), ("act_ns", "<i8"), ("seq", "<i8")])
ROW = np.dtype([("tick", "<i4"), ("i", "<i2"), ("flag", "u1"), ("allow", "u1"), ("cell", "u1"), ("gx", "<f2"), ("gy", "<f2"), ("sum", "<i8")])
FORCED, XP, COMMIT, ACTIVE, CONTROL, PV, PROP, WAIT = 1, 2, 4, 8, 16, 32, 64, 128
THUMB, VERSION = (72, 96), 2


def layout(factors, extra=True):
    return {"tok": (np.int8, (15, 20, 64)), "foot": (np.float16, (5,)), "pad": (np.int8, (len(factors),)), "y": (np.float16, (len(Store.SLOTS), 2)), "flag": (np.uint8, ()), "count": (np.int16, (4,)), "tick": (np.int64, ()),
            "ev": (np.uint8, ()), "meter": (np.uint8, ()), "ms": (np.uint8, ()), "ent": (REC, (SLOTS,))} | ({"thumb": (np.int64, (2,)), "hud": (np.int16, (4,)), "prob": (np.float16, ()), "ack": (ACK, ()), "err": (np.float16, ()), "r": (np.float16, ()), "rsrc": (np.uint8, ())} if extra else {})


def jpeg(rgb, quality=90):
    return [cv2.imencode(".jpg", np.ascontiguousarray(x[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes() for x in np.asarray(rgb, np.uint8)]


def unjpeg(blob, ix):
    o, k = int(ix[0]), int(ix[1])
    return None if o < 0 or k <= 0 else cv2.imdecode(np.frombuffer(blob[o:o + k], np.uint8), cv2.IMREAD_COLOR)[..., ::-1]


class Store:
    SLOTS = (4, 9, 14, 19)
    FILL = {"ev": 0, "meter": 255, "ms": 0, "ent": 0, "thumb": 255, "hud": 255, "prob": 255, "ack": 255, "err": 255, "r": 0, "rsrc": 0}
    MARK = ("ev", "ms")
    FILE = {"ent": "../entities.bin"}

    def __init__(self, root, n, factors, stride=1, extra=True):
        self.root, self.n, self.stride, self.K = Path(root), n, stride, H
        self.root.mkdir(parents=True, exist_ok=True)
        self.cols = layout(factors, extra)
        meta = {"n": n, "factors": list(factors), "stride": stride}
        if (self.root / "meta.json").exists() and json.load(open(self.root / "meta.json")) != meta:
            raise ValueError(f"store {self.root} was written with a different layout: {json.load(open(self.root / 'meta.json'))}")
        json.dump(meta, open(self.root / "meta.json", "w"))
        size = {c: n * np.dtype(dt).itemsize * int(np.prod(shape)) for c, (dt, shape) in self.cols.items()}
        have = {c: self.file(c).stat().st_size // size[c] if self.file(c).exists() else 0 for c in self.cols}
        base = min(v for c, v in have.items() if c not in self.FILL)
        for c, v in self.FILL.items():
            if c in have and have[c] < base:
                with open(self.file(c), "r+b" if self.file(c).exists() else "wb") as fh:
                    fh.truncate(have[c] * size[c])
                    fh.seek(0, 2)
                    fh.write(np.full((base - have[c]) * size[c], v, np.uint8).tobytes())
                have[c] = base
        self.rows, self.counts = min(have.values()), collections.deque(maxlen=H + 1)
        self.q, self.meters, self.ents, self.now, self.clamps = {c: collections.deque(maxlen=H + 1) for c in self.MARK}, collections.deque(maxlen=H + 1), collections.deque(maxlen=H + 1), {c: np.zeros(n, np.uint8) for c in self.MARK}, 0
        for c in self.cols:
            if have[c] > self.rows:
                with open(self.file(c), "r+b") as fh:
                    fh.truncate(self.rows * size[c])
        self.fh = {c: open(self.file(c), "ab") for c in self.cols}
        self.fd, self.hist = {c: os.open(self.file(c), os.O_RDWR) for c in self.MARK}, collections.deque(maxlen=5 * BACK)
        self.ext, self.blob = [], None
        if extra:
            vp = self.root / "version.json"
            v = json.load(open(vp)) if vp.exists() else {"version": VERSION, "since": self.rows, "thumb": {"hw": list(THUMB), "codec": "jpeg", "blob": "thumb.dat", "index": "thumb.bin [offset, length] int64, -1 absent"},
                                                         "flag": {"1": "done", "2": "cut", "4": "death"}, "row": "observation t + the pad executed after it"}
            json.dump(v, open(vp, "w"))
            ix, end, r = self.view("thumb"), 0, self.rows
            while r > 0 and not end:
                e = np.asarray(ix[max(r - 4096, 0):r]).sum(-1)
                end, r = max(int(e.max()), 0), r - 4096
            with open(self.root / "thumb.dat", "r+b" if (self.root / "thumb.dat").exists() else "wb") as fh:
                fh.truncate(end)
            self.blob, self.bend = open(self.root / "thumb.dat", "ab"), end

    def file(self, c):
        return self.root / self.FILE.get(c, f"{c}.bin")

    def add(self, **cols):
        for c, (dt, shape) in self.cols.items():
            if cols.get(c) is None:
                x = np.full(self.n * np.dtype(dt).itemsize * int(np.prod(shape)), self.FILL[c], np.uint8)
            elif c == "thumb":
                js = jpeg(cols[c])
                k = np.array([len(j) for j in js], np.int64)
                x = np.stack([self.bend + np.r_[0, np.cumsum(k)[:-1]], k], 1)
                self.blob.write(b"".join(js))
                self.blob.flush()
                self.bend += int(k.sum())
            else:
                x = np.asarray(cols[c], dt) if np.dtype(dt).names else np.asarray(cols[c]).astype(dt)
                x = np.ascontiguousarray(x.reshape(self.n, *shape) if x.size == self.n * int(np.prod(shape)) else np.broadcast_to(x, (self.n, *shape)))
            self.fh[c].write(x.tobytes())
        for f in self.fh.values():
            f.flush()
        self.rows += 1
        for x in self.ext:
            x.added(cols)

    def mark(self, i, back, bit, col="ev"):
        back, q = max(int(back), 0), self.q[col]
        j = back - H - 1
        if len(q) > H and 0 <= j < len(self.hist) and self.hist[-1 - j] >= 0:
            off = self.hist[-1 - j] * self.n + i
            os.pwrite(self.fd[col], bytes([os.pread(self.fd[col], 1, off)[0] | bit]), off)
            return
        b = min(back, H, len(q))
        self.clamps += b != back
        if b == 0:
            self.now[col][i] |= bit
        else:
            q[-b][i] |= bit

    def step(self, labels, count=None, tick=0, ev=None, meter=None, ms=None, ent=None):
        self.counts.append(np.full((self.n, 4), -1) if count is None else np.asarray(count))
        for c, x in (("ev", ev), ("ms", ms)):
            self.q[c].append(self.now[c] | (0 if x is None else np.asarray(x, np.uint8)))
            self.now[c] = np.zeros(self.n, np.uint8)
        self.meters.append(np.full(self.n, 255, np.uint8) if meter is None else np.asarray(meter, np.uint8))
        self.ents.append(np.zeros((self.n, SLOTS), REC) if ent is None else pack(ent))
        t0 = labels.t - 1 - self.K
        if t0 < 0 or t0 % self.stride:
            if len(self.q["ev"]) > H:
                self.hist.append(-1)
            return
        s = t0 % labels.R
        y = labels.y[s][:, list(self.SLOTS)].cpu().numpy()
        self.add(tok=labels.tok[:, s].cpu().numpy(), foot=labels.foot[s].cpu().numpy(), pad=labels.pad[s].cpu().numpy(), y=np.nan_to_num(y, nan=np.inf),
                 flag=labels.done[s].cpu().numpy().astype(np.uint8), count=self.counts[0], tick=np.full(self.n, tick - self.K),
                 ev=self.q["ev"][0], meter=self.meters[0], ms=self.q["ms"][0], ent=self.ents[0])
        self.hist.append(self.rows - 1)

    def view(self, c):
        dt, shape = self.cols[c]
        rows = self.file(c).stat().st_size // (self.n * np.dtype(dt).itemsize * int(np.prod(shape)))
        return np.memmap(self.file(c), dt, "r", shape=(rows, self.n, *shape)) if rows else np.zeros((0, self.n, *shape), dt)

    def close(self):
        for f in self.fh.values():
            f.close()
        for fd in self.fd.values():
            os.close(fd)
        for x in self.ext:
            x.close()
        if self.blob is not None:
            self.blob.close()


class Study(threading.Thread):
    def __init__(self, dyn, store, dev, lr=1e-4, batch=256, sync=100, kmax=2560, deaths=False):
        super().__init__(daemon=True)
        self.dyn, self.store, self.dev, self.kmax, self.deaths = dyn, store, torch.device(dev), kmax, deaths
        self.live = copy.deepcopy(dyn).to(self.dev).train()
        self.opt = torch.optim.AdamW(self.live.parameters(), lr, weight_decay=0.05)
        self.lock, self.stop, self.batch, self.sync, self.steps, self.loss = threading.Lock(), False, batch, sync, 0, (0.0, 0.0, 0.0)
        self.rows, self.ep, self.dead = 0, np.zeros((0, store.n), np.int32), np.zeros((0, store.n), np.int32)
        self.scale = torch.linspace(8, 60, H, device=self.dev)[list(Store.SLOTS)]
        self.rng = np.random.default_rng(0)

    def refresh(self):
        flag, ev = self.store.view("flag"), self.store.view("ev")
        R = min(flag.shape[0], ev.shape[0])
        if R <= self.rows:
            return
        s = max(self.rows - BACK, 0)
        f, e = np.asarray(flag[s:R]).astype(bool), np.asarray(ev[max(s - 1, 0):R])
        term = (e & (DEATH | EXIT)) > 0
        cut = term[:-1] if s else np.concatenate([np.zeros((1, self.store.n), bool), term[:-1]])
        ep = np.cumsum(f | cut, 0).astype(np.int32) + (self.ep[s - 1] if s else 0)
        dead = np.cumsum((e[-len(f):] & DEATH) > 0, 0).astype(np.int32) + (self.dead[s - 1] if s else 0)
        self.ep, self.dead, self.rows = np.concatenate([self.ep[:s], ep]), np.concatenate([self.dead[:s], dead]), R

    def sample(self, B):
        R, n = self.rows, self.store.n
        t = self.rng.integers(2, R - H - 1, B)
        e = self.rng.integers(0, n, B)
        k = np.exp(self.rng.uniform(0, np.log(self.kmax), B)).round().astype(np.int64)
        tg = np.minimum(t + k, R - 1)
        ok = (self.ep[t - 2, e] == self.ep[t, e]) & (self.ep[t + H, e] == self.ep[t, e]) & (self.ep[tg, e] == self.ep[t, e]) & (tg == t + k)
        death = (self.dead[tg, e] != self.dead[t, e]) & self.deaths
        return t[ok], e[ok], tg[ok], np.where(death, np.inf, k.astype(np.float64))[ok]

    def rows3(self, t, e):
        tok, foot = self.store.view("tok"), self.store.view("foot")
        x = torch.from_numpy(np.stack([tok[t - 2, e], tok[t - 1, e], tok[t, e]], 1)).to(self.dev, non_blocking=True)
        f = torch.from_numpy(np.stack([foot[t - 2, e], foot[t - 1, e], foot[t, e]], 1).astype(np.float32)).to(self.dev, non_blocking=True)
        return x, torch.nan_to_num(f)

    def run(self):
        while not self.stop:
            self.refresh()
            if self.rows < 200:
                time.sleep(0.5)
                continue
            t, e, tg, k = self.sample(self.batch)
            if len(t) < 32:
                time.sleep(0.05)
                continue
            xs, fs = self.rows3(t, e)
            xg, fg = self.rows3(tg, e)
            pad = torch.from_numpy(np.stack([self.store.view("pad")[t - 2 + j, e] for j in range(H + 2)], 1).astype(np.int64)).to(self.dev)
            y = torch.from_numpy(np.asarray(self.store.view("y")[t, e]).astype(np.float32)).to(self.dev)
            prev = torch.cat([onehot(pad[:, 0], self.live.factors), onehot(pad[:, 1], self.live.factors)], -1)
            o, hs = self.live(xs, prev, fs, onehot(pad[:, 2:], self.live.factors), xg[:, -1], fg[:, -1])
            m = torch.isfinite(y[..., 0]) & (fs[:, -1, 2] > 0.5)[:, None]
            lp = (F.smooth_l1_loss(o[:, list(Store.SLOTS), :2] / self.scale[None, :, None], torch.nan_to_num(y) / self.scale[None, :, None], reduction="none").sum(-1) * m).sum() / m.sum().clamp_min(1)
            fu = torch.from_numpy(np.stack([self.store.view("foot")[t + 1 + j, e] for j in range(H)], 1).astype(np.float32)).to(self.dev)
            ms = torch.isfinite(fu[..., 3]) & (fu[..., 2] > 0.5) & (fs[:, -1, 2] > 0.5)[:, None]
            lsup = (F.binary_cross_entropy_with_logits(o[..., 2], torch.nan_to_num(fu[..., 3] + fu[..., 4]).clamp(0, 1), reduction="none") * ms).sum() / ms.sum().clamp_min(1)
            kk = torch.as_tensor(k, device=self.dev).float()
            lab = torch.where(torch.isfinite(kk)[:, None], (kk[:, None] - torch.arange(H + 1, device=self.dev)[None]).clamp_min(1), kk[:, None].expand(-1, H + 1))
            psi = self.live.goal(xg, fg)
            ld = -(twohot(lab.flatten(), self.live.bins).view(len(t), H + 1, -1) * self.live.reach(hs, psi[:, None].expand(-1, H + 1, -1)).log_softmax(-1)).sum(-1).mean()
            sl = torch.randint(0, len(Store.SLOTS), (len(t),), device=self.dev)
            tn = t + np.array(Store.SLOTS)[sl.cpu().numpy()] + 1
            xn, fn = self.rows3(tn, e)
            pxl = fs[:, -1, :2] + y[torch.arange(len(t), device=self.dev), sl]
            okl = torch.isfinite(pxl).all(1) & (pxl[:, 0] >= 0) & (pxl[:, 0] < 320) & (pxl[:, 1] >= 0) & (pxl[:, 1] < 240) & (fs[:, -1, 2] > 0.5) & (fn[:, -1, 2] > 0.5)
            ll = torch.zeros((), device=self.dev)
            if okl.any():
                logits, off = self.live.where(xs[okl], fs[okl], xn[okl, -1], fn[okl, -1])
                ll = aim_loss(logits, off, pxl[okl]).mean()
            self.opt.zero_grad()
            (lp + ld + ll + lsup).backward()
            torch.nn.utils.clip_grad_norm_(self.live.parameters(), 1.0)
            self.opt.step()
            self.steps += 1
            self.loss = (0.99 * self.loss[0] + 0.01 * float(lp.detach()), 0.99 * self.loss[1] + 0.01 * float(ld.detach()), 0.99 * self.loss[2] + 0.01 * float(lsup.detach()))
            if self.steps % self.sync == 0:
                state = {k: v.detach().to(self.dyn.bins.device) for k, v in self.live.state_dict().items()}
                with self.lock:
                    self.dyn.load_state_dict(state)
