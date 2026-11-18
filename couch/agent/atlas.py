"""The fleet's memory of places: every distinct view any body has seen, and how far from power-on the reproduced ones lie.

A view is stored only when nothing stored resembles it (a net at `area`). A stored view is reproduced once a frame of
another life resembles it; only reproduced views carry a depth: the count of hops from power-on by the shortest
reproduced way. A view that never repeats (water, particles, a camera oddity) is stored once, never reproduced, never
counts, and is the first to be overwritten when the store is full. When every stored view is reproduced, the one that has
gone longest without a frame resembling it is overwritten, the deepest tenth excepted: the frontier is kept.
Pixels only; one store shared by every actor of a pool.
"""
import fcntl
import os

import numpy as np
import torch

UNKNOWN = 1e9


class Atlas:
    def __init__(self, path, dev, cap=1 << 20, area=0.80, same=0.85, k=8, dim=768):
        os.makedirs(path, exist_ok=True)
        self.lock = open(os.path.join(path, "lock"), "a+")
        fcntl.flock(self.lock, fcntl.LOCK_EX)
        try:
            new = not os.path.exists(os.path.join(path, "meta.npy"))
            mk = lambda name, shape, dt: np.lib.format.open_memmap(os.path.join(path, name + ".npy"), mode="w+" if new else "r+", dtype=dt, shape=shape if new else None)
            self.view, self.depth, self.owner, self.stamp = mk("view", (cap, dim), np.float16), mk("depth", (cap,), np.float32), mk("owner", (cap,), np.int64), mk("stamp", (cap,), np.int64)
            self.last = mk("last", (cap,), np.int64)                    # the write count when a frame last resembled this view
            if new:
                self.depth[:] = UNKNOWN
            self.meta = mk("meta", (3,), np.int64)                      # views stored, writes so far, where the next overwrite looks
        finally:
            fcntl.flock(self.lock, fcntl.LOCK_UN)
        self.dev, self.area, self.same, self.k, self.cap = dev, area, same, k, len(self.depth)
        self.n, self.seen, self.full, self.fresh, self.lost = 0, 0, 0, [], 0
        self.rng = np.random.default_rng(os.getpid())
        self.V = torch.zeros(self.cap, dim, device=dev, dtype=torch.half)

    def sync(self):
        n, ver = int(self.meta[0]), int(self.meta[1])
        if ver != self.seen:
            idx = np.flatnonzero(np.asarray(self.stamp[:n]) > self.seen)
            if len(idx):
                self.V[torch.as_tensor(idx, device=self.dev)] = torch.from_numpy(np.asarray(self.view[idx])).to(self.dev)
            self.n, self.seen = n, ver

    def add(self, v, owner):
        fcntl.flock(self.lock, fcntl.LOCK_EX)
        try:
            self.sync()
            n, ver, hand = (int(x) for x in self.meta)
            if n < self.cap:
                slot, n = n, n + 1
            else:
                some = self.rng.integers(self.cap, size=8192)
                dep = np.asarray(self.depth[some])
                free = dep >= UNKNOWN / 10
                if free.mean() >= 0.1:                                  # room is kept for views waiting to be reproduced:
                    slot = None                                         # overwrite the oldest of them
                    for start in range(0, self.cap, 8192):
                        seg = (hand + start + np.arange(8192)) % self.cap
                        f = np.flatnonzero(np.asarray(self.depth[seg]) >= UNKNOWN / 10)
                        if len(f):
                            slot = int(seg[f[0]])
                            break
                    if slot is None:
                        self.full += 1
                        return
                    hand = (slot + 1) % self.cap
                else:                                                   # else the reproduced view longest unseen, the deepest tenth excepted
                    some, dep = some[~free], dep[~free]
                    some = some[dep <= np.quantile(dep, 0.9)]
                    slot = int(some[np.asarray(self.last[some]).argmin()])
                    self.lost += 1
            self.view[slot], self.owner[slot], self.depth[slot], self.stamp[slot] = v.cpu().numpy(), owner, UNKNOWN, ver + 1
            self.meta[:] = (n, ver + 1, hand)
            self.V[slot] = v
            self.n, self.seen = n, ver + 1
            self.fresh.append(slot)
        finally:
            fcntl.flock(self.lock, fcntl.LOCK_UN)

    def step(self, vw, life, lit, jump, ds, ok, firm):
        """One tick of one actor. vw [B, dim] unit views; life [B] ids unique across the fleet; lit [B]; jump [B]: the frame
        follows darkness or opens a life, so its depth is read, not counted; ds [B] each body's depth so far and ok [B]
        whether it has one; firm [B] how many frames in a row the map agreed with the body's own count. ds, ok and firm
        are updated in place. Returns the depth of each frame, nan where it is not reproduced."""
        self.sync()
        self.fresh = []
        n0, out = self.n, np.full(len(life), np.nan, np.float32)
        vh = vw.half()
        if n0:
            m = min(self.cap, -(-n0 // 65536) * 65536)                  # whole blocks: the unused rows are zero and match nothing,
            top = (vh @ self.V[:m].T).float().topk(self.k, dim=1)       # and the product keeps one size while the store fills a block
            tv, ti = top.values.cpu().numpy(), top.indices.cpu().numpy()
        for i in np.flatnonzero(lit):
            idx, sim = (ti[i][tv[i] >= self.area], tv[i][tv[i] >= self.area]) if n0 else (np.zeros(0, np.int64), np.zeros(0, np.float32))
            if self.fresh:                                              # views this tick stored after the product above
                fresh = np.asarray(self.fresh)
                keep = ~np.isin(idx, fresh)
                extra = (vh[i] @ self.V[torch.as_tensor(fresh, device=self.dev)].T).float().cpu().numpy()
                more = extra >= self.area
                idx, sim = np.concatenate([idx[keep], fresh[more]]), np.concatenate([sim[keep], extra[more]])
            if not len(idx):
                self.add(vh[i], int(life[i]))                           # a new view: stored, not reproduced
                firm[i] = 0
                continue
            dep = np.asarray(self.depth[idx])
            known = dep < UNKNOWN / 10
            if not (known.any() or (np.asarray(self.owner[idx]) != life[i]).any()):
                continue                                                # only this life's own unreproduced views
            mid = float(np.sort(dep[known])[(int(known.sum()) - 1) // 2]) if known.any() else None
            if ok[i] and not jump[i]:
                d = ds[i] + 1.0 if mid is None else min(max(mid, ds[i] - 1.0), ds[i] + 1.0)   # a hop changes depth by at most one
                firm[i] = firm[i] + 1 if mid is not None and abs(mid - ds[i]) <= 1.0 else 0
            elif mid is not None:
                d, firm[i] = mid, 0
            elif ok[i]:
                d, firm[i] = ds[i] + 1.0, 0
            else:
                continue
            if (~known).any():
                self.depth[idx[~known]] = d                             # the views it reproduces take its depth
            self.last[idx] = self.seen
            j = int(sim.argmax())
            if firm[i] >= 5 and sim[j] >= self.same and self.depth[idx[j]] > d + 1.0:
                self.depth[idx[j]] = d + 1.0                            # a shorter way to a known view
            out[i], ds[i], ok[i] = d, d, True
        return out
