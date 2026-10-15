import fcntl
import hashlib
import itertools
import os
import shutil
import tempfile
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
    with open(f"{path}.tmp", "wb") as fh:
        torch.save(obj, fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(f"{path}.tmp", path)
    fd = os.open(Path(path).parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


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
    def __init__(self, n, cap, factors, grid=(15, 20), k=64, d=768, hid=512, frames=None, slot=SLOT, to="cpu", tokens=None):
        self.dev, self.to, self.tokens = torch.device("cpu"), torch.device(to), tokens
        self.temp = tempfile.TemporaryDirectory(prefix="replay-") if frames is None else None
        self.root = Path(self.temp.name) if self.temp else Path(frames).parent
        self.root.mkdir(parents=True, exist_ok=True)
        self.n, self.cap, self.slot, self.lo, self.head = n, cap, slot, 0, 0
        self.lock, self.pool, self.writer, self.fds = threading.Lock(), ThreadPoolExecutor(16), ThreadPoolExecutor(1), {}
        self.pending, self.error = {}, None
        self.fields = ("tok", "cls", "pad", "counts", "first", "r_task", "r_nov", "h", "gcmd")
        self.spec = {"tok": (np.int8, (n, cap, *grid, k)), "cls": (np.float16, (n, cap, d)), "h": (np.float16, (n, cap, hid))}
        self.spec |= {f: (dt, (cap, n, *shape)) for f, dt, shape in (("pad", np.int8, (len(factors),)), ("counts", np.float16, (8,)), ("first", np.bool_, ()),
                      ("r_task", np.float32, ()), ("r_nov", np.float32, ()), ("r_rev", np.float32, ()), ("size", np.int32, ()), ("gdid", np.int32, ()), ("gcmd", np.int32, ()), ("told", np.int8, ()))}
        self.bytes = int(sum(np.dtype(dt).itemsize * np.prod(shape[2:]) for dt, shape in self.spec.values()))
        self.spec |= {"jpg": (np.uint8, (cap, n, slot)), "stamp": (np.int64, (cap,))}
        self.shape = (n, tuple(factors), tuple(grid), k, d, hid, slot)
        self.fds["root"] = (os.open(self.root, os.O_DIRECTORY), 0)
        try:
            fcntl.flock(self.fds["root"][0], fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            self.close()
            raise ValueError(f"Replay run directory already open: {self.root}") from exc
        try:
            meta = self.root / "replay.pt"
            old = torch.load(meta, map_location="cpu", weights_only=False) if meta.exists() else {}
            self.payments, self.ledger = old.get("payments", {}), old.get("ledger")
            self.check(old)
            source = self.root / old["files"] if "layout" in old else None
            for p in self.root.glob("replay-*"):
                if p.is_dir() and p != source:
                    shutil.rmtree(p)
            reuse = self.adopted = source is not None and old["cap"] == cap
            allocated = sum(p.stat().st_blocks * 512 for p in source.iterdir()) if reuse else 0
            need = int(max(0, n * cap * (self.bytes + slot) + cap * 8 + len(self.spec) * 4096 - allocated) * 1.1)
            free = shutil.disk_usage(self.root).free
            if need > free:
                raise ValueError(f"Replay cap={cap}, envs={n} needs {max(need, 0) / 1e12:.3f} TB free (features + full JPEG slots + 10% margin); only {free / 1e12:.3f} TB available; reduce --cap")
            self.directory = source if reuse else Path(tempfile.mkdtemp(prefix="replay-", dir=self.root))
            self.maps = {}
            for f, (dt, shape) in self.spec.items():
                path = self.directory / f"{f}.npy"
                if reuse and not path.exists():
                    raise ValueError(f"Replay store is incomplete: {path}")
                x = np.lib.format.open_memmap(path, "r+" if reuse else "w+", dtype=dt, shape=shape)
                if x.shape != shape or x.dtype != np.dtype(dt):
                    raise ValueError(f"Replay column {f} has incompatible shape or dtype")
                with open(path, "r+b") as fh:
                    os.posix_fallocate(fh.fileno(), 0, path.stat().st_size)
                if not reuse and f in ("gdid", "gcmd", "told", "stamp"):
                    x[:] = -1
                self.maps[f] = x
                setattr(self, f, torch.from_numpy(x).transpose(0, 1) if f in ("tok", "cls", "h") else x if f == "jpg" else x.copy() if f == "stamp" else torch.from_numpy(x.copy()))
                if f in ("tok", "cls", "h"):
                    self.fds[f] = (os.open(path, os.O_RDONLY), x.offset)
            self.hot_counts = np.zeros((2, (cap * n + 4095) // 4096), np.int64)
            self.needs_refill, self.retired = False, []
        except BaseException:
            self.close()
            raise

    def identity(self):
        if self.tokens is None or not bool(self.tokens.ready):
            return None
        return hashlib.sha256(b"facebook/dinov3-vitb16-pretrain-lvd1689m" + b"".join(x.detach().cpu().contiguous().numpy().tobytes() for x in (self.tokens.mean, self.tokens.proj))).hexdigest()

    def check(self, s):
        if "layout" in s and (s["layout"] != 1 or s["shape"] != self.shape):
            raise ValueError("Replay layout/encoder dimensions do not match this network and adapter")
        if "layout" in s and s["identity"] != self.identity():
            raise ValueError("Replay encoder/PCA identity differs from net.tokens mean/proj; refusing to mix features")

    def close(self):
        self.writer.shutdown()
        self.pool.shutdown()
        if hasattr(self, "directory") and not self.adopted:
            shutil.rmtree(self.directory, ignore_errors=True)
        for fd, _ in self.fds.values():
            os.close(fd)
        self.fds.clear()

    def __del__(self):
        if hasattr(self, "pool"):
            self.close()

    def hotrows(self, stream, block):
        a = block * 4096
        f = (self.r_task, self.r_rev)[stream].numpy().reshape(-1)
        rows = np.flatnonzero(f[a:a + 4096]) + a
        t = self.stamp[rows // self.n]
        return rows[(t >= max(self.lo, self.head - self.cap)) & (t < self.head)]

    def index(self, stream, ticks, envs):
        rows = (np.asarray(ticks) % self.cap) * self.n + np.asarray(envs)
        for block in np.unique(rows // 4096):
            self.hot_counts[stream, block] = len(self.hotrows(stream, block))

    def heated(self, stream, m):
        while True:
            counts = self.hot_counts[stream].cumsum(0)
            if not counts[-1]:
                return None
            rank = torch.randint(int(counts[-1]), (m,)).numpy()
            block = np.searchsorted(counts, rank, side="right")
            got = np.empty(m, np.int64)
            for b in np.unique(block):
                rows = self.hotrows(stream, b)
                if len(rows) != self.hot_counts[stream, b]:
                    self.hot_counts[stream, b] = len(rows)
                    break
                ix = block == b
                got[ix] = rows[rank[ix] - (counts[b - 1] if b else 0)]
            else:
                return torch.from_numpy(np.stack([got // self.n, got % self.n], -1))

    def added(self):
        return self.head * self.n

    def add(self, tick, *values):
        if self.error is not None:
            raise self.error
        *values, jpgs = values
        values = dict(zip(self.fields, map(torch.as_tensor, values), strict=True))
        on = [f for f, v in values.items() if v.is_cuda]
        if on:
            got = iter(torch.cat([values[f].reshape(-1).view(torch.uint8) for f in on]).cpu().split([values[f].numel() * values[f].element_size() for f in on]))
            values |= {f: next(got).view(values[f].dtype).view(values[f].shape) for f in on}
        features = {f: values.pop(f).to(dtype=getattr(self, f).dtype, device="cpu", copy=True) for f in ("tok", "cls", "h")}
        with self.lock:
            if self.head == self.lo:
                self.lo = self.head = tick
            assert tick == self.head, (tick, self.head)
            self.stamp[tick % self.cap] = -1
            for f, v in values.items():
                getattr(self, f)[tick % self.cap].copy_(v)
            self.r_rev[tick % self.cap], self.gdid[tick % self.cap], self.told[tick % self.cap] = 0, -1, -1
            self.size[tick % self.cap] = torch.tensor([len(b) for b in jpgs]) if jpgs is not None else 0
            self.pending[tick] = features, jpgs
            self.stamp[tick % self.cap] = tick
            self.head = tick + 1
            for stream in range(2):
                self.index(stream, tick, np.arange(self.n))
            self.writer.submit(self.write, tick, features | {f: getattr(self, f)[tick % self.cap].clone() for f in HOST}, jpgs)

    def write(self, tick, features, jpgs=None, e=None):
        try:
            a = tick % self.cap
            if e is not None:
                for f, v in features.items():
                    self.maps[f][a.numpy(), e] = v.numpy()
                return
            self.maps["stamp"][a] = -1
            for f, v in features.items():
                self.maps[f][a if f in HOST else (slice(None), a)] = v.numpy()
            if jpgs is not None:
                sizes = []
                for e, b in enumerate(jpgs):
                    if len(b) > self.slot:
                        b = cv2.imencode(".jpg", cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR), [cv2.IMWRITE_JPEG_QUALITY, 50])[1].tobytes()
                    if len(b) > self.slot:
                        raise ValueError("Replay JPEG exceeds its slot after recompression")
                    self.jpg[a, e, :len(b)] = np.frombuffer(b, np.uint8)
                    sizes.append(len(b))
                self.maps["size"][a] = sizes
                with self.lock:
                    if self.stamp[a] == tick:
                        self.size[a] = torch.tensor(sizes)
            self.maps["stamp"][a] = tick
            with self.lock:
                self.pending.pop(tick)
        except Exception as exc:
            self.error = exc
            raise

    def settle(self, payments, ledger=None):
        with self.lock:
            out = []
            changed = ledger is not None and list(ledger) != self.ledger
            if ledger is not None:
                self.ledger = list(map(float, ledger))
            for e, t, v in payments:
                valid = max(self.lo, self.head - self.cap) <= t < self.head and self.stamp[t % self.cap] == t
                if valid:
                    self.r_task[t % self.cap, e] += float(v)
                    self.payments[t, e] = float(self.r_task[t % self.cap, e])
                    self.index(0, t, e)
                out.append(t if valid else -1)
        if changed or payments:
            self.save(self.root / "replay.pt", wait=False)
        return out

    def credit(self, e, ticks, vals, over=True):
        with self.lock:
            lo, paid = max(self.lo, self.head - self.cap), 0
            for a, b, v in zip(ticks, ticks[1:], vals[1:]):
                t = torch.arange(max(a + 1, lo), min(b + 1, self.head)) % self.cap
                self.r_rev[t, e] = torch.where(over | (self.r_rev[t, e] == 0), v / (b - a), self.r_rev[t, e])
                self.writer.submit(self.write, t, {"r_rev": self.r_rev[t, e]}, e=e)
                self.index(1, torch.arange(max(a + 1, lo), min(b + 1, self.head)).numpy(), e)
                paid += len(t)
        return paid

    def segment(self, e, a, z, gid):
        with self.lock:
            t = torch.arange(max(a, self.lo, self.head - self.cap), min(z + 1, self.head)) % self.cap
            self.gdid[t, e] = gid
            self.writer.submit(self.write, t, {"gdid": self.gdid[t, e]}, e=e)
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
                t = torch.cat([t, torch.tensor([at])])
            self.writer.submit(self.write, t, {"told": self.told[t % self.cap, e]}, e=e)
        return int(before.sum())

    def span(self, e, a, z, step):
        with self.lock:
            t = np.array([x for x in range(a, z, step) if max(self.lo, self.head - self.cap) <= x < self.head and self.stamp[x % self.cap] == x], dtype=np.int64)
        cls = self.gather("cls", t, np.full(len(t), e), 1)[0]
        frames = [self.frame(x, e) for x in t]
        with self.lock:
            ok = self.stamp[t % self.cap] == t
        return t[ok].tolist(), list(itertools.compress(frames, ok)), cls[ok]

    def raw(self, t, e):
        with self.lock:
            pending = self.pending.get(t)
            size = int(self.size[t % self.cap, e])
        return pending[1][e] if pending is not None and pending[1] is not None else self.jpg[t % self.cap, e, :size].tobytes()

    def frame(self, t, e):
        return cv2.imdecode(np.frombuffer(self.raw(t, e), np.uint8), cv2.IMREAD_COLOR)[..., ::-1]

    def life(self, e, a, z):
        with self.lock:
            t = np.arange(max(a, self.lo, self.head - self.cap), min(z + 1, self.head))
            cols = {f: getattr(self, f)[t % self.cap, e].numpy() for f in LIFE}
        jpg = [self.raw(int(x), e) for x in t]
        with self.lock:
            ok = self.stamp[t % self.cap] == t
        cols["size"] = np.array(list(map(len, jpg)), np.int32)
        return {f: v[ok] for f, v in cols.items()} | {"tick": t[ok], "jpg": np.frombuffer(b"".join(itertools.compress(jpg, ok)), np.uint8)}

    def save(self, path, wait=True):
        with self.lock:
            s = {"layout": 1, "lo": self.lo, "head": self.head, "cap": self.cap, "n": self.n,
                 "shape": self.shape, "files": self.directory.name, "payments": dict(self.payments), "ledger": self.ledger}
            future = self.writer.submit(self.persist, path, s)
        if wait:
            future.result()

    def persist(self, path, s):
        try:
            if self.error is not None:
                raise self.error
            if self.needs_refill:
                raise ValueError("Replay migration requires JPEG refill before saving")
            for x in self.maps.values():
                x.flush()
            self.adopted = True
            store(s | {"identity": self.identity()}, path)
            for (t, e), v in s["payments"].items():
                if self.maps["stamp"][t % self.cap] == t:
                    self.maps["r_task"][t % self.cap, e] = v
            self.maps["r_task"].flush()
            for p in self.retired:
                shutil.rmtree(p) if p.is_dir() else p.unlink(missing_ok=True)
            self.retired.clear()
        except Exception as exc:
            self.error = exc
            raise

    def load(self, path, vocab=None):
        s = torch.load(path, map_location="cpu", weights_only=False)
        self.check(s)
        source = self.root / s["files"] if "layout" in s else None
        oldcap = s["cap"] if source else len(s["pad"])
        stamp = np.load(source / "stamp.npy" if source else self.root / "frames.tick.npy", mmap_mode="r")
        t = np.arange(max(s["lo"], s["head"] - min(self.cap, oldcap)), s["head"])
        bad = t[stamp[t % oldcap] != t]
        self.lo, self.head = int(bad[-1]) + 1 if len(bad) else s["lo"], s["head"]
        if source != self.directory:
            jpg = np.load(source / "jpg.npy" if source else self.root / "frames.npy", mmap_mode="r")
            if jpg.shape[1:] != (self.n, self.slot):
                raise ValueError("Replay JPEG slots/envs do not match the source store")
            features = {f: np.load(source / f"{f}.npy", mmap_mode="r") for f in ("tok", "cls", "h")} if source else {}
            host = {f: np.load(source / f"{f}.npy", mmap_mode="r") for f in HOST} if source else {f: v.numpy() for f, v in s.items() if f in HOST}
            for tick in range(max(self.lo, self.head - self.cap, self.head - oldcap), self.head):
                a, b = tick % self.cap, tick % oldcap
                self.stamp[a] = -1
                for f, x in host.items():
                    getattr(self, f)[a].copy_(torch.as_tensor(x[b].copy()))
                    self.maps[f][a] = x[b]
                for f, x in features.items():
                    getattr(self, f)[a].copy_(torch.from_numpy(x[:, b].copy()))
                for e in range(self.n):
                    size = int(self.size[a, e])
                    self.jpg[a, e, :size] = jpg[b, e, :size]
                self.stamp[a] = self.maps["stamp"][a] = tick
            self.lo = max(self.lo, self.head - oldcap)
            self.needs_refill = source is None and self.head > max(self.lo, self.head - self.cap)
            self.retired = [source] if source else [self.root / "frames.npy", self.root / "frames.tick.npy"]
        if vocab is not None and (gid := max(int(self.gdid.max()), int(self.gcmd.max()))) >= vocab:
            raise ValueError(f"Replay phrase ID {gid} exceeds loaded vocabulary ({vocab} phrases); restore words.pt")
        self.payments = {(t, e): v for (t, e), v in self.payments.items() if max(self.lo, self.head - self.cap) <= t < self.head and self.stamp[t % self.cap] == t}
        for (t, e), v in self.payments.items():
            self.r_task[t % self.cap, e] = v
        for stream in range(2):
            for block in range(self.hot_counts.shape[1]):
                self.hot_counts[stream, block] = len(self.hotrows(stream, block))
        return self.needs_refill

    @torch.no_grad()
    def refill(self, eyes, net, chunk=16):
        from couch.agent.policy import start_pad

        if not self.needs_refill:
            return 0.0
        dev, t0, a, n = net.sigma.device, time.time(), max(self.lo, self.head - self.cap), self.n
        start, h = torch.tensor(start_pad(net.factors), device=dev), torch.zeros(1, n, net.cfg["hid"], device=dev)
        prev, ticks = start.expand(n, -1), [torch.arange(s, min(s + chunk, self.head)) % self.cap for s in range(a, self.head, chunk)]
        with ThreadPoolExecutor(8) as pool:
            load = lambda t: pool.map(lambda te: self.frame(*te), [(int(i), e) for i in t for e in range(n)])
            got = load(ticks[0]) if ticks else None
            for k, t in enumerate(ticks):
                cur, got = got, load(ticks[k + 1]) if k + 1 < len(ticks) else None
                patches, cls = eyes(np.stack(list(cur)))
                tok, first, pad = net.tokens.encode(patches).view(len(t), n, *net.grid, -1), self.first[t].to(dev), self.pad[t].to(dev).long()
                y, last = net.features(net.tokens.decode(tok), torch.where(first[..., None], start, torch.cat([prev[None], pad[:-1]])), self.counts[t].to(dev), h, first,
                                       self.first[t].any(-1).nonzero().flatten().tolist())
                self.tok[t], self.cls[t], self.h[t] = tok.to(self.dev), cls.view(len(t), n, -1).to(self.dev), (torch.cat([h, y[:-1]]) * ~first[..., None]).half().to(self.dev)
                h, prev = last, pad[-1]
        self.needs_refill = False
        return (self.head - a) / max(time.time() - t0, 1e-6)

    def gather(self, f, starts, envs, length):
        x = getattr(self, f)
        out = torch.empty((len(starts), length, *x.shape[2:]), dtype=x.dtype, pin_memory=self.to.type == "cuda")
        target, (fd, offset) = out.numpy(), self.fds[f]
        size = int(np.prod(x.shape[2:])) * x.element_size()

        def read(i):
            a, left, at = int(starts[i]) % self.cap, length, 0
            while left:
                count = min(left, self.cap - a)
                data = os.pread(fd, count * size, offset + (int(envs[i]) * self.cap + a) * size)
                if len(data) != count * size:
                    raise OSError(f"Short replay read: {f}")
                target[i, at:at + count] = np.frombuffer(data, dtype=target.dtype).reshape(count, *x.shape[2:])
                left, at, a = left - count, at + count, 0

        with self.lock:
            pending = [(t % self.cap, values[f]) for t, (values, _) in self.pending.items()]
        list(self.pool.map(read, range(len(starts))))
        for a, v in pending:
            for i, (s, e) in enumerate(zip(starts, envs)):
                at = (a - int(s)) % self.cap
                for j in range(at, length, self.cap):
                    out[i, j].copy_(v[int(e)])
        return out.transpose(0, 1)

    def sample(self, B, L, ahead, skip=0, later=(10, 1200), hot=0.25, margin=32):
        while True:
            with self.lock:
                lo, hi, head, cap, n = max(self.lo, self.head - self.cap) + 1 + margin, self.head - L, self.head, self.cap, self.n
                if hi < lo:
                    return None
                s, e = torch.randint(lo, hi + 1, (B,)), torch.randint(n, (B,))
                m = int(hot * B)
                nz = [x for stream in range(2) if self.hot_counts[stream].any() and (x := self.heated(stream, m)) is not None] if m else []
                if nz:
                    nz = torch.cat(nz)[torch.randperm(m * len(nz))[:m]]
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
                goal = t0 + k
                out = {f: row(f, idx) for f in ("pad", "first")} | {f: row(f, idx[:L]) for f in ("counts", "r_task", "r_nov", "r_rev", "gdid", "gcmd", "told")}
                out |= {"ok": t < head, "pad0": row("pad", ((s - 1) % cap) * n + e), "hind": kmax > 0}
                watched = torch.cat([t[t < head], s - 1, goal, tt[tt < head]]).numpy()
                stamps = self.stamp[watched % cap].copy()
                valid = (stamps == watched).all()
            cls = self.gather("cls", s, e, L + ahead)
            tok = self.gather("tok", s, e, L)
            h = self.gather("h", s, e, 1)[0]
            g = self.gather("cls", goal, e, 1)[0]
            with self.lock:
                valid = valid and np.array_equal(self.stamp[watched % cap], stamps)
            if valid:
                break
            del cls, tok, h, g, out
        cuts = out["first"].any(-1).nonzero().flatten().tolist()
        return {f: move(v, self.to) for f, v in (out | {"cls": cls, "tok": tok, "h": h, "goal": g}).items()} | {"cuts": cuts}
