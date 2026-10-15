import itertools
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

SLOT = 24576
HOST = ("pad", "counts", "first", "r_task", "r_nov", "r_rev", "size", "gdid", "gcmd", "told")
LIFE = ("size", "pad", "counts", "r_task", "first")


def store(obj, path):
    torch.save(obj, f"{path}.tmp")
    os.replace(f"{path}.tmp", path)


def move(x, dev):
    return (x if x.is_cuda else x.pin_memory()).to(dev, non_blocking=True) if dev.type == "cuda" else x.to(dev)


class Tokens(nn.Module):
    def __init__(self, d=768, k=64, grid=(15, 20), need=100000, per=32):
        super().__init__()
        self.k, self.grid, self.need, self.per, self.got, self.kept = k, tuple(grid), need, per, [], None
        self.register_buffer("mean", torch.zeros(d))
        self.register_buffer("proj", torch.zeros(d, k))
        self.register_buffer("ready", torch.tensor(False))

    def offer(self, patches):
        x = patches.flatten(0, -2)
        self.got.append(x[torch.randperm(len(x), device=x.device)[:self.per * len(patches)]].float())
        if sum(map(len, self.got)) >= self.need:
            self.fit(torch.cat(self.got))
            self.got = []
        return bool(self.ready)

    def fit(self, x):
        self.mean.copy_(x.mean(0))
        x = x - self.mean
        val, vec = torch.linalg.eigh(x.T @ x / len(x))
        top = val.flip(0)[:self.k].clamp(min=1e-8)
        self.proj.copy_(vec.flip(1)[:, :self.k] / top.sqrt())
        self.ready.fill_(True)
        self.kept = float(top.sum() / val.sum())

    def encode(self, patches):
        y = (patches.float() - self.mean) @ self.proj
        return (y * 127 / 4).round().clamp(-127, 127).to(torch.int8).view(len(patches), *self.grid, self.k)

    def decode(self, q):
        return q.float() * (4 / 127)


class Replay:
    def __init__(self, n, cap, factors, grid=(15, 20), k=64, d=768, hid=512, device="cpu", frames=None, slot=SLOT, to=None):
        self.dev, self.to = torch.device(device), torch.device(to or device)
        z = lambda dt, *s, dev="cpu": torch.zeros(cap, n, *s, dtype=dt, device=dev)
        self.tok, self.cls, self.h = z(torch.int8, *grid, k, dev=self.dev), z(torch.half, d, dev=self.dev), z(torch.half, hid, dev=self.dev)
        self.pad, self.counts, self.first, self.r_task, self.r_nov, self.r_rev, self.size = z(torch.int8, len(factors)), z(torch.half, 8), z(torch.bool), z(torch.float32), z(torch.float32), z(torch.float32), z(torch.int32)
        self.gdid, self.gcmd, self.told = z(torch.int32) - 1, z(torch.int32) - 1, z(torch.int8) - 1
        self.fields = ("tok", "cls", "pad", "counts", "first", "r_task", "r_nov", "h", "gcmd")
        self.bytes = sum(getattr(self, f)[0, 0].numel() * getattr(self, f).element_size() for f in self.fields + ("r_rev", "size", "gdid", "told"))
        ring = lambda f, dt, *s: np.lib.format.open_memmap(f, "r+" if Path(f).exists() else "w+", dt, (cap, *s))
        self.jpg, self.stamp = (None, None) if frames is None else (ring(frames, np.uint8, n, slot), ring(Path(frames).with_suffix(".tick.npy"), np.int64))
        self.n, self.cap, self.slot, self.lo, self.head, self.lock = n, cap, slot, 0, 0, threading.Lock()

    def added(self):
        return self.head * self.n

    def add(self, tick, *values):
        *values, jpgs = values
        values = dict(zip(self.fields, map(torch.as_tensor, values), strict=True))
        on = [f for f, v in values.items() if f in HOST and v.is_cuda]
        if on:
            got = iter(torch.cat([values[f].reshape(-1).view(torch.uint8) for f in on]).cpu().split([values[f].numel() * values[f].element_size() for f in on]))
            values |= {f: next(got).view(values[f].dtype).view(values[f].shape) for f in on}
        with self.lock:
            if self.head == self.lo:
                self.lo = self.head = tick
            assert tick == self.head, (tick, self.head)
            for f, v in values.items():
                getattr(self, f)[tick % self.cap].copy_(v)
            self.r_rev[tick % self.cap], self.gdid[tick % self.cap], self.told[tick % self.cap] = 0, -1, -1
            if self.jpg is not None:
                self.stamp[tick % self.cap] = -1
                for e, b in enumerate(jpgs):
                    if len(b) > self.slot:
                        b = cv2.imencode(".jpg", cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR), [cv2.IMWRITE_JPEG_QUALITY, 50])[1].tobytes()
                    self.jpg[tick % self.cap, e, :len(b)], self.size[tick % self.cap, e] = np.frombuffer(b, np.uint8), len(b)
                self.stamp[tick % self.cap] = tick
            self.head = tick + 1

    def pay(self, e, t, v):
        with self.lock:
            t = t if max(self.lo, self.head - self.cap) <= t < self.head else self.head - 1
            self.r_task[t % self.cap, e] += float(v)
        return t

    def credit(self, e, ticks, vals, over=True):
        with self.lock:
            lo, paid = max(self.lo, self.head - self.cap), 0
            for a, b, v in zip(ticks, ticks[1:], vals[1:]):
                t = torch.arange(max(a + 1, lo), min(b + 1, self.head)) % self.cap
                self.r_rev[t, e] = torch.where(over | (self.r_rev[t, e] == 0), v / (b - a), self.r_rev[t, e])
                paid += len(t)
        return paid

    def segment(self, e, a, z, gid):
        with self.lock:
            t = torch.arange(max(a, self.lo, self.head - self.cap), min(z + 1, self.head)) % self.cap
            self.gdid[t, e] = gid
        return len(t)

    def shown(self, e, ticks):
        with self.lock:
            lo = max(self.lo, self.head - self.cap)
            return [int(self.gcmd[t % self.cap, e]) if lo <= t < self.head else -1 for t in ticks]

    def judge(self, e, a, z, gid, at=None):
        with self.lock:
            lo = max(self.lo, self.head - self.cap)
            t = torch.arange(max(a, lo), min(z + 1, self.head))
            t = t[self.gcmd[t % self.cap, e] == gid]
            before = t < at if at is not None else torch.ones(len(t), dtype=torch.bool)
            self.told[t % self.cap, e] = torch.where(before, 0, -1).to(torch.int8)
            if at is not None and before.any() and lo <= at < self.head:
                self.told[at % self.cap, e] = 1
        return int(before.sum())

    def span(self, e, a, z, step):
        with self.lock:
            t = [x for x in range(a, z, step) if max(self.lo, self.head - self.cap) <= x < self.head and self.stamp[x % self.cap] == x]
            cls = self.cls[torch.tensor(t, device=self.dev) % self.cap, e].cpu()
        return t, [self.frame(x, e) for x in t], cls

    def frame(self, t, e):
        return cv2.imdecode(self.jpg[t % self.cap, e, :int(self.size[t % self.cap, e])], cv2.IMREAD_COLOR)[..., ::-1]

    def life(self, e, a, z):
        with self.lock:
            t = np.arange(max(a, self.lo, self.head - self.cap), z + 1)
            cols = {f: getattr(self, f)[t % self.cap, e].numpy() for f in LIFE}
        jpg = [self.jpg[j, e, :k].tobytes() for j, k in zip(t % self.cap, cols["size"])]
        ok = self.stamp[t % self.cap] == t
        return {f: v[ok] for f, v in cols.items()} | {"tick": t[ok], "jpg": np.frombuffer(b"".join(itertools.compress(jpg, ok)), np.uint8)}

    def save(self, path):
        self.jpg.flush()
        self.stamp.flush()
        store({f: getattr(self, f) for f in HOST} | {"lo": self.lo, "head": self.head}, path)

    def load(self, path):
        s = torch.load(path, weights_only=False)
        for f in HOST:
            if f in s:
                getattr(self, f).copy_(s[f])
        t = np.arange(max(s["lo"], s["head"] - self.cap), s["head"])
        bad = t[self.stamp[t % self.cap] != t]
        self.lo, self.head = int(bad[-1]) + 1 if len(bad) else s["lo"], s["head"]

    @torch.no_grad()
    def refill(self, eyes, net, chunk=16):
        from couch.agent.policy import start_pad

        dev, t0, a, n = net.sigma.device, time.time(), max(self.lo, self.head - self.cap), self.n
        start, h = torch.tensor(start_pad(net.factors), device=dev), torch.zeros(1, n, net.cfg["hid"], device=dev)
        firsts, pads, counts = self.first.to(dev), self.pad.to(dev).long(), self.counts.to(dev)
        prev, ticks = start.expand(n, -1), [torch.arange(s, min(s + chunk, self.head)) % self.cap for s in range(a, self.head, chunk)]
        with ThreadPoolExecutor(8) as pool:
            load = lambda t: pool.map(lambda te: self.frame(*te), [(int(i), e) for i in t for e in range(n)])
            got = load(ticks[0]) if ticks else None
            for k, t in enumerate(ticks):
                cur, got = got, load(ticks[k + 1]) if k + 1 < len(ticks) else None
                patches, cls = eyes(np.stack(list(cur)))
                i, j = t.to(dev, non_blocking=True), t.to(self.dev, non_blocking=True)
                tok, first, pad = net.tokens.encode(patches).view(len(t), n, *net.grid, -1), firsts[i], pads[i]
                y, last = net.features(net.tokens.decode(tok), torch.where(first[..., None], start, torch.cat([prev[None], pad[:-1]])), counts[i], h, first,
                                       self.first[t].any(-1).nonzero().flatten().tolist())
                self.tok[j], self.cls[j], self.h[j] = tok.to(self.dev), cls.view(len(t), n, -1).to(self.dev), (torch.cat([h, y[:-1]]) * ~first[..., None]).half().to(self.dev)
                h, prev = last, pad[-1]
        return (self.head - a) / max(time.time() - t0, 1e-6)

    def sample(self, B, L, ahead, skip=0, later=(10, 1200), hot=0.25, margin=32):
        with self.lock:
            lo, hi, head, cap, n = max(self.lo, self.head - self.cap) + 1 + margin, self.head - L, self.head, self.cap, self.n
            if hi < lo:
                return None
            s, e = torch.randint(lo, hi + 1, (B,)), torch.randint(n, (B,))
            nz, m = [x.nonzero() for x in (self.r_task, self.r_rev) if x.any()], int(hot * B)
            if nz and m:
                nz = torch.cat([x[torch.randint(len(x), (m,))] for x in nz])[torch.randperm(m * len(nz))[:m]]
                t = head - 1 - (head - 1 - nz[:, 0]) % cap
                a, b = torch.maximum(t - L + 1, torch.tensor(lo)), torch.minimum(t - skip - 1, torch.tensor(hi))
                ok = a <= b
                s[:m] = torch.where(ok, a + (torch.rand(m) * (b - a + 1).clamp(min=1)).long(), s[:m])
                e[:m] = torch.where(ok, nz[:, 1], e[:m])
        t = s[None] + torch.arange(L + ahead)[:, None]
        idx = (t % cap) * n + e
        row = lambda f, i: getattr(self, f).flatten(0, 1).index_select(0, i.flatten()).view(*i.shape, *getattr(self, f).shape[2:])
        t0 = s + skip
        tt = t0[:, None] + torch.arange(1, later[1] + 1)
        stop = row("first", (tt % cap) * n + e[:, None]) | (tt >= head)
        kmax = torch.where(stop.any(1), stop.int().argmax(1), later[1])
        k = torch.minimum((later[0] * (later[1] / later[0]) ** torch.rand(B)).long(), kmax)
        out = {f: row(f, idx) for f in ("pad", "first")} | {f: row(f, idx[:L]) for f in ("counts", "r_task", "r_nov", "r_rev", "gdid", "gcmd", "told")}
        out |= {"ok": t < head, "pad0": row("pad", ((s - 1) % cap) * n + e), "hind": kmax > 0}
        cuts = out["first"].any(-1).nonzero().flatten().tolist()
        i, w, g = move(torch.cat([idx.flatten(), (s % cap) * n + e, ((t0 + k) % cap) * n + e]), self.dev).split([idx.numel(), B, B])
        out = {f: move(v, self.to) for f, v in (out | {"cls": row("cls", i.view(idx.shape)), "tok": row("tok", i.view(idx.shape)[:L]), "h": row("h", w), "goal": row("cls", g)}).items()}
        return out | {"cuts": cuts}
