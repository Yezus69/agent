import threading

import torch
import torch.nn as nn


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
    def __init__(self, n, cap, factors, grid=(15, 20), k=64, d=768, hid=512, before=70, after=30):
        z = lambda dt, *s: torch.zeros(cap, n, *s, dtype=dt)
        self.tok, self.cls, self.pad, self.counts = z(torch.int8, *grid, k), z(torch.half, d), z(torch.int8, len(factors)), z(torch.half, 8)
        self.first, self.cut, self.r_task, self.r_nov = z(torch.bool), z(torch.bool), z(torch.float32), z(torch.float32)
        self.h, self.up, self.dead = z(torch.half, hid), z(torch.bool), z(torch.bool)
        self.fields = ("tok", "cls", "pad", "counts", "first", "cut", "r_task", "r_nov", "h", "up", "dead")
        self.bytes = sum(getattr(self, f)[0, 0].numel() * getattr(self, f).element_size() for f in self.fields)
        self.n, self.cap, self.lo, self.head, self.lock = n, cap, 0, 0, threading.Lock()
        self.before, self.after, self.born, self.until = before, after, torch.zeros(n, dtype=torch.long), torch.full((n,), -1)

    def added(self):
        return (self.head - self.lo) * self.n

    def add(self, tick, *values):
        values = [torch.as_tensor(v) for v in values]
        on = [v for v in values if v.is_cuda]
        if on:
            got = iter(torch.cat([v.reshape(-1).view(torch.uint8) for v in on]).cpu().split([v.numel() * v.element_size() for v in on]))
            values = [next(got).view(v.dtype).view(v.shape) if v.is_cuda else v for v in values]
        with self.lock:
            if self.head == self.lo:
                self.lo = self.head = tick
            assert tick == self.head, (tick, self.head)
            first, died = values[4].bool(), values[-1].bool()
            self.born = torch.where(first, tick, self.born)
            self.until = torch.where(died, tick + self.after, torch.where(first, -1, self.until))
            values[-1] = self.until >= tick
            for f, v in zip(self.fields, values, strict=True):
                getattr(self, f)[tick % self.cap].copy_(v)
            for e in died.nonzero().flatten().tolist():
                self.dead[torch.arange(max(tick - self.before, int(self.born[e]), self.lo, tick - self.cap + 1), tick) % self.cap, e] = True
            self.head = tick + 1

    def sample(self, B, L, ahead, skip=0, later=(10, 1200), hot=0.25, margin=32):
        with self.lock:
            lo, hi, head, cap, n = max(self.lo, self.head - self.cap) + 1 + margin, self.head - L, self.head, self.cap, self.n
            if hi < lo:
                return None
            s, e = torch.randint(lo, hi + 1, (B,)), torch.randint(n, (B,))
            nz = self.r_task.nonzero()
            if len(nz) and int(hot * B):
                j = torch.randint(len(nz), (int(hot * B),))
                t = head - 1 - (head - 1 - nz[j, 0]) % cap
                a, b = torch.maximum(t - L + 1, torch.tensor(lo)), torch.minimum(t - skip - 1, torch.tensor(hi))
                ok = a <= b
                m = len(j)
                s[:m] = torch.where(ok, a + (torch.rand(m) * (b - a + 1).clamp(min=1)).long(), s[:m])
                e[:m] = torch.where(ok, nz[j, 1], e[:m])
        t = s[None] + torch.arange(L + ahead)[:, None]
        idx = (t % cap) * n + e
        row = lambda f, i: getattr(self, f).flatten(0, 1).index_select(0, i.flatten()).view(*i.shape, *getattr(self, f).shape[2:])
        out = {f: row(f, idx) for f in ("cls", "pad", "first")} | {f: row(f, idx[:L]) for f in ("tok", "counts", "cut", "r_task", "r_nov", "up", "dead")}
        out["ok"], out["h"], out["pad0"] = t < head, row("h", (s % cap) * n + e), row("pad", ((s - 1) % cap) * n + e)
        t0 = s + skip
        tt = t0[:, None] + torch.arange(1, later[1] + 1)
        stop = row("first", (tt % cap) * n + e[:, None]) | (tt >= head)
        kmax = torch.where(stop.any(1), stop.int().argmax(1), later[1])
        k = torch.minimum((later[0] * (later[1] / later[0]) ** torch.rand(B)).long(), kmax)
        out["goal"], out["hind"] = row("cls", ((t0 + k) % cap) * n + e), kmax > 0
        return out
