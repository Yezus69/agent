import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from couch.agent.archive import EXCLUDE, Run

STEP, K, WIDE, HOP, SAME, CTX, AHEAD, REACH, GAP, INF = 5, 5, 24, 5, 50, 25, 15, 20, 50, 2 ** 30


def pooled(tok, dev):
    x = (tok if torch.is_tensor(tok) else torch.as_tensor(np.asarray(tok))).to(dev).float().permute(0, 3, 1, 2)
    x = F.avg_pool2d(x, (3, 4)).round().clamp(-128, 127).permute(0, 2, 3, 1).reshape(len(x), 25, 64)
    return F.normalize(x, dim=-1).reshape(len(x), 1600) / 5


class Recall:
    def __init__(self, archive, device, dim=128, split=None, step=STEP, k=K, hop=HOP, cut=1.0, tie=1.0, fit=40000, seed=0, build=True):
        self.dev, self.dim, self.step, self.k, self.hop, self.cutp, self.tiep, self.nfit = torch.device(device), dim, step, k, hop, cut, tie, fit
        self.runs = list(archive.runs)
        self.allow = [np.array([b in set(archive.bodies[split][i].tolist()) for b in range(r.n)]) if split else np.ones(r.n, bool) for i, r in enumerate(self.runs)]
        self.rng, self.io = np.random.default_rng(seed), ThreadPoolExecutor(4)
        self.routes, self.cache, self.lookup, self.info, self.goals = OrderedDict(), OrderedDict(), {}, {}, {}
        self.W, self.cut, self.tie, self.N, self.F, self.g = None, None, None, 0, None, None
        self.S, self.R, self.B, self.nxt, self.prv, self.gap, self.jmp = (np.zeros(0, t) for t in (np.int32, np.int64, np.int32, np.int64, np.int64, np.int32, bool))
        self.pairs, self.ksim, self.done, self.last = np.zeros((0, 2), np.int64), np.zeros((0, k), np.float32), [0] * len(self.runs), {}
        if build:
            self.build()

    def where(self, root):
        root = str(Path(root).resolve())
        for i, r in enumerate(self.runs):
            if str(r.root.resolve()) == root:
                return i
        return None

    def project(self, x):
        return F.normalize(x @ self.W, dim=-1).half()

    def feats(self, tok):
        return torch.cat([self.project(pooled(tok[a:a + 4096], self.dev)) for a in range(0, len(tok), 4096)]) if len(tok) else torch.zeros(0, self.dim, device=self.dev, dtype=torch.half)

    def grid(self, i, lo, hi):
        run = self.runs[i]
        rows = np.arange(-(-lo // self.step) * self.step, hi, self.step)
        return rows, ~run.scene[rows] & self.allow[i][None]

    def build(self):
        t0 = time.time()
        if self.W is None:
            keys = []
            for i, run in enumerate(self.runs):
                rows, ok = self.grid(i, 0, run.R)
                r, b = np.nonzero(ok)
                keys.append(np.stack([np.full(len(r), i), rows[r], b], 1))
            keys = np.concatenate(keys)
            keys = keys[np.sort(self.rng.choice(len(keys), min(self.nfit, len(keys)), replace=False))]
            x = np.stack(list(self.io.map(lambda key: np.asarray(self.runs[key[0]].v["tok"][key[1], key[2]]), keys)))
            p = torch.cat([pooled(x[a:a + 4096], self.dev) for a in range(0, len(x), 4096)])
            w, v = torch.linalg.eigh(p.T @ p / len(p))
            self.W = v[:, -self.dim:].flip(1).contiguous()
            del p
        self.grow(sum(int(self.grid(i, self.done[i], run.R)[1].sum()) for i, run in enumerate(self.runs)))
        cand = []
        for i, run in enumerate(self.runs):
            cand.append(self.add(i, self.done[i], run.R))
        c = np.concatenate([x[2] for x in cand])
        self.cut = float(np.percentile(c, self.cutp)) if self.cut is None else self.cut
        self.tie = float(np.percentile(c, self.tiep)) if self.tie is None else self.tie
        for e in cand:
            self.link(*e)
        self.info |= {"t_index": round(time.time() - t0, 1)}
        t1 = time.time()
        self.retrieve(np.arange(self.N))
        self.info |= {"t_knn": round(time.time() - t1, 1), "t_build": round(time.time() - t0, 1)}
        self.graph()

    def grow(self, m):
        if self.F is None or self.F.shape[0] < self.N + m:
            cap = max(self.N + m, int(1.25 * (self.N + m)) + 2 ** 16)
            G = torch.zeros(cap, self.dim, device=self.dev, dtype=torch.half)
            if self.F is not None:
                G[:self.N] = self.F[:self.N]
            self.F = G

    def add(self, i, lo, hi):
        run = self.runs[i]
        rows, ok = self.grid(i, lo, hi)
        self.grow(int(ok.sum()))
        base, out = self.N, []
        chunks = [(a, rows[a:a + 64]) for a in range(0, len(rows), 64)]
        read = lambda c: np.asarray(run.v["tok"][c[1]]) if len(c[1]) else None
        fut = [self.io.submit(read, c) for c in chunks[:2]]
        for j, (a, rr) in enumerate(chunks):
            x = fut[j].result()
            if j + 2 < len(chunks):
                fut.append(self.io.submit(read, chunks[j + 2]))
            fut[j] = None
            m = ok[a:a + len(rr)]
            r, b = np.nonzero(m)
            if not len(r):
                continue
            f = self.feats(x[r, b])
            self.F[self.N:self.N + len(f)] = f
            self.N += len(f)
            out.append((np.full(len(r), i, np.int32), rr[r], b.astype(np.int32)))
        self.done[i] = max(self.done[i], hi)
        if not out:
            return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.float32)
        S, R, B = (np.concatenate(z) for z in zip(*out))
        self.S, self.R, self.B = np.r_[self.S, S], np.r_[self.R, R], np.r_[self.B, B]
        self.nxt, self.prv, self.gap = np.r_[self.nxt, np.full(len(S), -1)], np.r_[self.prv, np.full(len(S), -1)], np.r_[self.gap, np.zeros(len(S), np.int32)]
        self.jmp = np.r_[self.jmp, np.zeros(len(S), bool)]
        self.ksim = np.r_[self.ksim, np.full((len(S), self.k), -2.0, np.float32)]
        self.lookup.pop(i, None)
        idx = base + np.lexsort((R, B))
        prev = np.r_[-1, idx[:-1]]
        prev[np.r_[True, self.B[idx][1:] != self.B[idx][:-1]]] = -1
        for j in np.flatnonzero(prev < 0):
            prev[j] = self.last.get((i, int(self.B[idx[j]])), -1)
        for b in np.unique(B):
            self.last[(i, int(b))] = int(idx[self.B[idx] == b][-1])
        u, v = prev[prev >= 0], idx[prev >= 0]
        okt = (v - u > 0) & (self.R[v] - self.R[u] <= GAP) & (run.lend[self.R[u], self.B[u]] >= self.R[v])
        u, v = u[okt], v[okt]
        c = self.cos(u, v)
        return u, v, c

    def cos(self, u, v):
        if not len(u):
            return np.zeros(0, np.float32)
        out = []
        for a in range(0, len(u), 2 ** 20):
            uu, vv = torch.as_tensor(u[a:a + 2 ** 20], device=self.dev), torch.as_tensor(v[a:a + 2 ** 20], device=self.dev)
            out.append((self.F[uu].float() * self.F[vv].float()).sum(-1).cpu().numpy())
        return np.concatenate(out)

    def link(self, u, v, c):
        self.nxt[u], self.prv[v], self.gap[u], self.jmp[u] = v, u, (self.R[v] - self.R[u]).astype(np.int32), c < self.cut
        self.info["temporal"], self.info["jumps"] = int((self.nxt >= 0).sum()), int(self.jmp.sum())

    def knn(self, q, qb=1024, db=131072):
        vals, idx = [], []
        for a in range(0, len(q), qb):
            f = self.F[torch.as_tensor(q[a:a + qb], device=self.dev)]
            bv = torch.full((len(f), WIDE), -2.0, device=self.dev, dtype=torch.half)
            bi = torch.zeros((len(f), WIDE), dtype=torch.long, device=self.dev)
            for c in range(0, self.N, db):
                s = f @ self.F[c:min(c + db, self.N)].T
                v, i = s.topk(min(WIDE, s.shape[1]), dim=1)
                bv, j = torch.cat([bv, v], 1).topk(WIDE, 1)
                bi = torch.gather(torch.cat([bi, i + c], 1), 1, j)
            vals.append(bv.float().cpu().numpy())
            idx.append(bi.cpu().numpy())
        v, i = np.concatenate(vals), np.concatenate(idx)
        own = (self.S[i] == self.S[q][:, None]) & (self.B[i] == self.B[q][:, None]) & (np.abs(self.R[i] - self.R[q][:, None]) <= SAME) | (v < -1)
        o = np.argsort(own, 1, kind="stable")[:, :self.k]
        return np.take_along_axis(v, o, 1), np.take_along_axis(i, o, 1), ~np.take_along_axis(own, o, 1)

    def offset(self, x, s):
        p = self.nxt if s > 0 else self.prv
        for _ in range(abs(s)):
            y = np.where(x >= 0, p[np.maximum(x, 0)], -1)
            x = np.where((y >= 0) & ~self.jmp[np.maximum(x if s > 0 else y, 0)], y, -1)
        return x

    def guard(self, i, j):
        tot, cnt = np.zeros(len(i), np.float32), np.zeros(len(i), np.float32)
        for s in (-2, 2):
            x, y = self.offset(i, s), self.offset(j, s)
            m = (x >= 0) & (y >= 0)
            tot[m] += self.cos(x[m], y[m])
            cnt += m
        return np.where(cnt > 0, tot / np.maximum(cnt, 1), -2.0)

    def retrieve(self, q):
        if not len(q):
            return
        v, i, ok = self.knn(q)
        old = q.min()
        for c in range(self.k):
            self.ksim[q, c] = np.where(ok[:, c], v[:, c], -2.0)
        qq, ii, vv = np.repeat(q, self.k)[ok.ravel()], i.ravel()[ok.ravel()], v.ravel()[ok.ravel()]
        back = ii < old
        if back.any():
            y, s = ii[back], vv[back]
            lo = self.ksim[y].min(1)
            up = s > lo
            for yy, ss in zip(y[up], s[up]):
                kk = self.ksim[yy]
                kk[kk.argmin()] = max(kk.min(), ss)
        key = qq * self.N + ii
        rev = ii * self.N + qq
        mutual = np.isin(rev, key) | (back & (vv >= self.ksim[ii].min(1)))
        good = mutual & (vv >= self.tie) & ((qq < ii) | back)
        a, b = np.minimum(qq[good], ii[good]), np.maximum(qq[good], ii[good])
        if len(a):
            u = np.unique(a * self.N + b)
            a, b = u // self.N, u % self.N
        g = self.guard(a, b) >= self.tie if len(a) else np.zeros(0, bool)
        self.info["mutual"] = self.info.get("mutual", 0) + len(a)
        self.info["lookalike_cut"] = self.info.get("lookalike_cut", 0) + int((~g).sum())
        self.pairs = np.r_[self.pairs, np.stack([a[g], b[g]], 1)]
        self.info["retrieval"] = len(self.pairs)

    def graph(self, pairs=None, temporal=True):
        pairs = self.pairs if pairs is None else pairs
        t = np.flatnonzero(self.nxt >= 0) if temporal else np.zeros(0, np.int64)
        src = np.r_[t, pairs[:, 0], pairs[:, 1]]
        dst = np.r_[self.nxt[t], pairs[:, 1], pairs[:, 0]]
        w = np.r_[2 * self.gap[t], np.full(2 * len(pairs), 2 * self.hop + 1)]
        self.g = tuple(torch.as_tensor(x.astype(np.int64 if k < 2 else np.int32), device=self.dev) for k, x in enumerate((src, dst, w)))
        self.routes.clear()
        self.goals.clear()

    def route(self, goal, cap=4096):
        if goal in self.routes:
            self.routes.move_to_end(goal)
            return self.routes[goal]
        t0 = time.time()
        src, dst, w = self.g
        d = torch.full((self.N,), INF, dtype=torch.int32, device=self.dev)
        d[goal] = 0
        for it in range(cap):
            nd = d.scatter_reduce(0, src, (d[dst] + w).clamp(max=INF), "amin")
            if it % 16 == 15 and torch.equal(nd, d):
                break
            d = nd
        c = (d[dst] + w).clamp(max=INF)
        hit = (c == d[src]) & (d[src] < INF) & (src != goal)
        succ = torch.full((self.N,), -1, dtype=torch.long, device=self.dev)
        succ.scatter_reduce_(0, src[hit], dst[hit], "amax")
        self.routes[goal] = (d.cpu().numpy(), succ.cpu().numpy())
        while len(self.routes) > 64:
            self.routes.popitem(last=False)
        self.info |= {"t_route": round(time.time() - t0, 3), "route_iters": it + 1, "routes": int(self.info.get("routes", 0)) + 1}
        return self.routes[goal]

    def locate(self, f, top=3):
        sims, idx = [], []
        for c in range(0, self.N, 2 ** 20):
            v, i = (f @ self.F[c:min(c + 2 ** 20, self.N)].T).topk(min(top, min(c + 2 ** 20, self.N) - c), dim=1)
            sims.append(v.float())
            idx.append(i + c)
        v, j = torch.cat(sims, 1).topk(min(top, self.N), 1)
        return v.cpu().numpy(), torch.gather(torch.cat(idx, 1), 1, j).cpu().numpy()

    def node(self, i, r, b):
        if i not in self.lookup:
            m = np.flatnonzero(self.S == i)
            o = np.lexsort((self.R[m], self.B[m]))
            self.lookup[i] = (self.B[m][o].astype(np.int64) * 2 ** 40 + self.R[m][o], m[o])
        key, ids = self.lookup[i]
        j = np.searchsorted(key, b * 2 ** 40 + r, "right") - 1
        if j >= 0 and key[j] // 2 ** 40 == b and r - key[j] % 2 ** 40 < self.step and self.runs[i].lend[key[j] % 2 ** 40, b] >= r:
            return int(ids[j])
        return None

    def goal(self, ref):
        if ref is None:
            return None
        key = (ref.cpu().numpy() if torch.is_tensor(ref) else ref).tobytes() if torch.is_tensor(ref) or isinstance(ref, np.ndarray) else str(ref)
        if key not in self.goals:
            self.goals[key] = self.resolve(ref)
        return self.goals[key]

    def resolve(self, ref):
        if torch.is_tensor(ref) or isinstance(ref, np.ndarray):
            v, i = self.locate(self.feats(ref.reshape(1, 15, 20, 64)), 1)
            return int(i[0, 0]) if v[0, 0] >= self.tie else None
        s, r, b = (ref["store"], ref["row"], ref["body"]) if isinstance(ref, dict) else ref
        i = s if isinstance(s, (int, np.integer)) else self.where(s)
        if i is not None:
            n = self.node(i, int(r), int(b))
            if n is not None:
                return n
            run = self.runs[i]
        else:
            run = Run(s, EXCLUDE)
        return self.resolve(np.asarray(run.v["tok"][int(r), int(b)]))

    def ahead(self, u, g, succ):
        v, t, pick = u, 0, None
        for _ in range(256):
            w = succ[v]
            if v == g or w < 0:
                break
            if self.nxt[v] == w and self.jmp[v]:
                return v, t
            if t >= REACH:
                break
            t += self.gap[v] if self.nxt[v] == w else 0
            v = int(w)
            if pick is None and t >= AHEAD:
                pick = v, t
        return (v, t) if v == g or pick is None else pick

    def frames(self, v):
        if v in self.cache:
            self.cache.move_to_end(v)
            return self.cache[v]
        i, r, b = int(self.S[v]), int(self.R[v]), int(self.B[v])
        run = self.runs[i]
        rows = np.clip(np.arange(r - CTX + 1, r + 1), run.lbeg[r, b], r)
        th = [run.thumb(x, b) for x in rows]
        out = {"tok": np.asarray(run.v["tok"][rows, b]), "thumb": np.stack([x[0] for x in th]), "has_thumb": np.array([x[1] for x in th]), "hud": run.hud(rows, b),
               "pad": np.asarray(run.v["pad"][rows, b]).astype(np.int64), "ref": {"store": str(run.root), "row": r, "body": b}}
        self.cache[v] = out
        while len(self.cache) > 512:
            self.cache.popitem(last=False)
        return out

    @torch.no_grad()
    def subgoals(self, tok, goals):
        t0 = time.time()
        out = [(None, 0.0)] * len(goals)
        on = [i for i, g in enumerate(goals) if g is not None]
        if not on or not self.N:
            return out
        tok = tok if torch.is_tensor(tok) else torch.as_tensor(np.asarray(tok))
        sim, nb = self.locate(self.feats(tok[on]))
        for j, i in enumerate(on):
            g = self.goal(goals[i])
            if g is None:
                continue
            d, succ = self.route(g)
            pick = [c for c in range(nb.shape[1]) if sim[j, c] >= self.tie and d[nb[j, c]] < INF]
            if not pick:
                continue
            u = int(nb[j, pick[0]])
            v, t = self.ahead(u, g, succ)
            out[i] = (self.frames(v) | {"node": v, "at": u, "goal": g, "left": int(t), "total": int(d[u] // 2), "jump": bool(self.jmp[v] and succ[v] == self.nxt[v] and v != g)}, float(sim[j, pick[0]]))
        self.info["t_call"] = round(time.time() - t0, 4)
        return out

    @torch.no_grad()
    def refresh(self, live):
        root = Path(live if isinstance(live, (str, Path)) else live.root)
        i = self.where(root)
        if i is None:
            self.runs.append(Run(root, EXCLUDE))
            self.allow.append(np.ones(self.runs[-1].n, bool))
            self.done.append(0)
            i = len(self.runs) - 1
        run = self.runs[i]
        run.index()
        if run.R <= self.done[i]:
            return 0
        n0 = self.N
        self.link(*self.add(i, self.done[i], run.R))
        self.retrieve(np.arange(n0, self.N))
        self.graph()
        self.cache.clear()
        return self.N - n0

    def state(self):
        return {"W": self.W.cpu(), "cut": self.cut, "tie": self.tie, "F": self.F[:self.N].cpu(), "S": self.S, "R": self.R, "B": self.B, "nxt": self.nxt, "prv": self.prv, "gap": self.gap, "jmp": self.jmp,
                "pairs": self.pairs, "ksim": self.ksim, "done": list(self.done), "last": dict(self.last), "roots": [str(r.root) for r in self.runs], "allow": [a.copy() for a in self.allow],
                "cfg": {"dim": self.dim, "step": self.step, "k": self.k, "hop": self.hop}, "info": dict(self.info)}

    def load(self, st):
        for root in st["roots"][len(self.runs):]:
            self.runs.append(Run(root, EXCLUDE))
        self.allow = [np.asarray(a) for a in st["allow"]]
        for x in ("cut", "tie", "S", "R", "B", "nxt", "prv", "gap", "jmp", "pairs", "ksim", "last", "info"):
            setattr(self, x, st[x])
        self.dim, self.step, self.k, self.hop = (st["cfg"][x] for x in ("dim", "step", "k", "hop"))
        self.done, self.W, self.N, self.F = list(st["done"]), st["W"].to(self.dev), 0, None
        self.grow(len(st["S"]))
        self.N = len(st["S"])
        self.F[:self.N] = st["F"].to(self.dev)
        self.lookup, self.cache = {}, OrderedDict()
        self.graph()

    def stats(self):
        return {"nodes": int(self.N), "temporal": int((self.nxt >= 0).sum()), "retrieval": int(len(self.pairs)), "cut": self.cut, "tie": self.tie, "gpu_mb": round(self.F.numel() * 2 / 2 ** 20, 1) if self.F is not None else 0,
                "cached_routes": len(self.routes)} | {k: v for k, v in self.info.items() if k not in ("temporal", "retrieval")}
