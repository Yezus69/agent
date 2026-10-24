import collections
import heapq
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as tf

GRID = (3, 4)


def unit(x):
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-6)


def describe(patches, cls, hw):
    h, w = hw[0] // 16, hw[1] // 16
    g = patches.float().reshape(len(patches), h, w, -1).permute(0, 3, 1, 2)
    g = tf.adaptive_avg_pool2d(g, GRID).flatten(2).transpose(1, 2)
    return unit(cls.float()).half(), unit(g).half()


def view(cls, grid):
    return torch.cat([cls.float() * 0.5 ** 0.5, grid.flatten(1).float() * (0.5 / grid.shape[1]) ** 0.5], 1).half()


def pav(y, w):
    v, ww, n = [], [], []
    for a, b in zip(y, w):
        v.append(a), ww.append(b), n.append(1)
        while len(v) > 1 and v[-2] > v[-1]:
            v[-2] = (v[-2] * ww[-2] + v[-1] * ww[-1]) / (ww[-2] + ww[-1])
            ww[-2] += ww[-1]
            n[-2] += n[-1]
            v.pop(), ww.pop(), n.pop()
    return np.repeat(v, n)


def ratio(same, far, mix=False):
    bins = max(2, int(2 * (len(same) + len(far)) ** (1 / 3)))
    edges = np.unique(np.quantile(np.concatenate([same, far]), np.linspace(0, 1, bins + 1)))
    hs, hf = np.histogram(same, edges)[0], np.histogram(far, edges)[0]
    B = len(hs)
    ps, pf = (hs + 1) / (len(same) + B), (hf + 1) / (len(far) + B)
    llr = pav(np.log(ps) - np.log(pf), hs + hf + 2)
    if not mix:
        return edges, llr, 0.0, ps
    pi = float(np.exp(-llr.max()))
    return edges, pav(np.log(ps) - np.log(np.maximum(pf - pi * ps, 1 / (len(far) + B))), hs + hf + 2), pi, ps


def push(buf, n, x):
    if buf is None or n + len(x) > len(buf):
        b = torch.zeros((max(1024, 2 * (n + len(x))),) + tuple(x.shape[1:]), device=x.device, dtype=x.dtype)
        if n:
            b[:n] = buf[:n]
        buf = b
    buf[n:n + len(x)] = x
    return buf


class Map:
    def __init__(self, dev="cpu", k=16, far=32):
        self.dev, self.k, self.far = torch.device(dev), k, far
        self.lv, self.ri, self.anchor, self.mem = [], [], [], []
        self.A, self.rows, self.n = {}, {}, {}
        self.c, self.tot, self.ver = collections.defaultdict(collections.Counter), collections.Counter(), collections.Counter()
        self.edge = collections.defaultdict(lambda: [0, 0.0, 0.0])
        self.fail = collections.defaultdict(lambda: [collections.Counter(), 0.0])
        self.lr, self.kern, self.step_llr, self.far_s, self.ms, self.radius, self.g, self.prov = {}, {}, {}, {}, {}, {}, {}, {"calibration": {}, "sources": []}
        self.belief, self.conf, self.prev, self.at, self.fresh, self.cache = {}, {}, {}, {}, {}, {}

    def calibrate(self, level, x, body, tick, seg, seed=0):
        o = np.lexsort((tick, body))
        step = int(np.median(np.diff(tick[o])[np.diff(body[o]) == 0]))
        lag = lambda k: (body[o][k:] == body[o][:-k]) & (tick[o][k:] - tick[o][:-k] == k * step) & (seg[o][k:] == seg[o][:-k])
        one, two = lag(1), lag(2)
        rng = np.random.default_rng(seed)
        nf = self.far * one.sum()
        fa, fb = rng.integers(0, len(body), 2 * nf), rng.integers(0, len(body), 2 * nf)
        keep = body[fa] != body[fb]
        same, near = self.pairs(x, o[:-1][one], o[1:][one]), self.pairs(x, o[:-2][two], o[2:][two])
        far = self.pairs(x, fa[keep][:nf], fb[keep][:nf])
        edges, llr, pi, ps = ratio(same, far, True)
        e2, l2, _, _ = ratio(same, near)
        self.lr[level] = tuple(torch.tensor(v, device=self.dev, dtype=torch.float32) for v in (edges, llr))
        self.kern[level] = tuple(torch.tensor(v, device=self.dev, dtype=torch.float32) for v in (edges, ps))
        self.step_llr[level] = torch.tensor(llr, device=self.dev, dtype=torch.float32)
        self.far_s[level] = far
        self.radius[level] = float(e2[np.argmax(l2 > 0)]) if (l2 > 0).any() else 1.0
        self.prov["calibration"][level] = dict(
            llr_rule="before any node exists: log LR(s) = log p(s | same place) - log p(s | different place), p(s | same place) = the same body's next frame (same "
                     "continuity segment); random frame pairs of two different bodies in this level are a mixture pi * p(s | same place) + (1 - pi) * p(s | different "
                     "place); pi = 1 / (the largest isotonic ratio of the two histograms), i.e. the revisit share where different places vanish; p(s | different) = "
                     "(p_far - pi * p_same) floored at one count; histogram on pooled quantile bins (Rice rule 2n^(1/3)), +1 smoothing, isotonic in s. refit() then "
                     "replaces p(s | same place) by the similarity of the map's own members to their node's anchor (see refit). A node carries belief only where log LR > 0.",
            conf_rule="place confidence = posterior mass of all nodes whose anchor is more likely one own step from the top node's anchor than unrelated (initial log LR > 0)",
            kernel_rule="unobserved transitions: the next view's similarity to the current node's anchor is distributed as the agent's own one-step similarity "
                        "(histogram of consecutive frames), shared uniformly among the nodes at that similarity",
            radius_rule="a frame joins the node whose anchor view it resembles most if that similarity is at least the radius: the lowest s at which the agent's own frames "
                        "one step apart are more likely than its frames two steps apart (isotonic log ratio of the two histograms > 0), i.e. a node is one own step wide; "
                        "otherwise the frame becomes the anchor of a new node. Node identity is appearance; continuity enters localisation, not membership.",
            pi=pi, step_ticks=step, n_same=len(same), n_two=len(near), n_far=len(far), bins=len(llr), seed=seed, radius=self.radius[level],
            s_llr0=float(edges[np.argmax(llr > 0)]) if (llr > 0).any() else 1.0,
            same_q=np.quantile(same, [0.05, 0.25, 0.5, 0.75, 0.95]).round(4).tolist(), two_q=np.quantile(near, [0.05, 0.25, 0.5, 0.75, 0.95]).round(4).tolist(),
            far_q=np.quantile(far, [0.05, 0.25, 0.5, 0.75, 0.95]).round(4).tolist(), edges=edges.round(5).tolist(), llr=llr.round(4).tolist())

    def pairs(self, x, a, b, ch=1 << 15):
        return np.concatenate([(x[a[s:s + ch]].float() * x[b[s:s + ch]].float()).sum(1).cpu().numpy() for s in range(0, len(a), ch)] or [np.zeros(0)])

    def refit(self, level):
        ms = np.array(self.ms.get(level, []))
        if len(ms) < 2:
            return
        edges, llr, pi, _ = ratio(ms, self.far_s[level], True)
        self.lr[level] = tuple(torch.tensor(v, device=self.dev, dtype=torch.float32) for v in (edges, llr))
        self.prov["calibration"][level]["refit"] = dict(rule="p(s | at node) = similarity of the map's own members (not anchors) to their node's anchor; p(s | elsewhere) as before "
                                                            "(random different-body pairs, revisit mixture removed)", n_members=len(ms), pi=pi, bins=len(llr),
                                                       member_q=np.quantile(ms, [0.05, 0.25, 0.5, 0.75, 0.95]).round(4).tolist(),
                                                       s_llr0=float(edges[np.argmax(llr > 0)]) if (llr > 0).any() else 1.0, edges=edges.round(5).tolist(), llr=llr.round(4).tolist())

    def kllr(self, level, s):
        e, v = self.kern[level][0], self.step_llr[level]
        return v[torch.bucketize(s, e[1:-1])]

    def llr(self, level, s):
        e, v = self.lr[level]
        return v[torch.bucketize(s, e[1:-1])]

    def node(self, level, x, body, tick):
        n = self.n.get(level, 0)
        self.A[level] = push(self.A.get(level), n, x[None].to(self.dev))
        self.n[level] = n + 1
        i = len(self.lv)
        self.rows.setdefault(level, []).append(i)
        self.ri.append(n)
        self.lv.append(level)
        self.anchor.append((int(body), int(tick)))
        self.mem.append([])
        return i

    def dense(self, m, level):
        N, u, key = self.n.get(level, 0), "u:" + level, (m, level)
        hit = self.cache.get(key)
        if hit is not None and hit[0] == (self.ver[m], N):
            return hit[1:]
        r = self.c.get(m) or {}
        t = sum(r.values())
        lam = t / (t + len(r)) if t else 0.0
        v = torch.zeros(N, device=self.dev)
        ids = [(self.ri[n], c) for n, c in r.items() if isinstance(n, int) and self.lv[n] == level]
        if ids:
            j, c = zip(*ids)
            v[list(j)] = torch.tensor(c, device=self.dev, dtype=torch.float32) * (lam / t)
        out = (v, lam * r.get(u, 0) / t if t else 0.0, lam)
        self.cache[key] = ((self.ver[m], N),) + out
        return out

    def back(self, level):
        tot, unk = self.g.get(level, (0, 0))
        return (unk + 1) / (tot + 2)

    def prior(self, level, belief):
        N, u = self.n.get(level, 0), "u:" + level
        gu = self.back(level)
        sparse, dense, kern, floor, pu = collections.defaultdict(float), [], [], 0.0, 0.0
        for m, b in belief.items():
            if isinstance(m, int) and self.lv[m] == level:
                r, t = self.c.get(m) or {}, self.tot.get(m, 0)
                lam = t / (t + len(r)) if t else 0.0
                for n, cn in r.items():
                    if n == u:
                        pu += b * lam * cn / t
                    elif isinstance(n, int) and self.lv[n] == level:
                        sparse[self.ri[n]] += b * lam * cn / t
                rest = b * (1 - lam)
                pu += rest * gu
                kern.append((self.ri[m], rest * (1 - gu)))
            else:
                v, to_u, lam = self.dense(m, level)
                dense.append((b, v))
                rest = b * (1 - lam)
                pu += b * to_u + rest * gu
                floor += rest * (1 - gu) / max(N, 1)
        return sparse, floor, pu, dense, kern

    def near(self, level, rows):
        A, (e, ps) = self.A[level][:self.n[level]], self.kern[level]
        k = torch.bucketize((A[rows] @ A.T).float(), e[1:-1])
        c = torch.zeros(len(rows), len(ps), device=self.dev).scatter_add_(1, k, torch.ones_like(k, dtype=torch.float32))
        w = ps[k] / c.gather(1, k)
        return w / w.sum(1, keepdim=True)

    def count(self, b, level, cur, created):
        prev, u = self.prev.get(b, "u:" + level), "u:" + level
        for a, z in ((prev, u if created else cur),) + (((u, u if created or cur == self.fresh[b] else cur),) if self.fresh.get(b) is not None else ()):
            self.c[a][z] += 1
            self.tot[a] += 1
            self.ver[a] += 1
        if isinstance(prev, int) and self.lv[prev] == level:
            g = self.g.setdefault(level, [0, 0])
            g[0] += 1
            g[1] += created
        self.fresh[b] = cur if created else None
        self.prev[b] = cur

    def step(self, bodies, ticks, x, levels, grow=True):
        out = [None] * len(bodies)
        for L in sorted(set(levels)):
            js = [i for i, l in enumerate(levels) if l == L]
            N, u = self.n.get(L, 0), "u:" + L
            pri = [self.prior(L, self.belief.get(int(bodies[i])) or {u: 1.0}) for i in js]
            lpu = torch.tensor([math.log(max(p[2], 1e-30)) for p in pri], device=self.dev)
            join = [None] * len(js)
            if N:
                s = (x[js].to(self.dev).half() @ self.A[L][:N].T).float()
                P = torch.tensor([p[1] for p in pri], device=self.dev)[:, None].repeat(1, N)
                rc = [(r, j, v) for r, p in enumerate(pri) for j, v in p[0].items()]
                if rc:
                    rr, cc, vv = zip(*rc)
                    P[list(rr), list(cc)] += torch.tensor(vv, device=self.dev)
                for r, p in enumerate(pri):
                    for w, v in p[3]:
                        P[r] += w * v
                kr = [(r, j, w) for r, p in enumerate(pri) for j, w in p[4]]
                if kr:
                    rr, jj, ww = zip(*kr)
                    P.index_add_(0, torch.tensor(rr, device=self.dev), self.near(L, torch.tensor(jj, device=self.dev)) * torch.tensor(ww, device=self.dev)[:, None])
                ll = self.llr(L, s)
                lp = torch.where(ll > 0, P.clamp_min(1e-30).log() + ll, -torch.inf)
                z = torch.logsumexp(torch.cat([lp, lpu[:, None]], 1), 1)
                post = (lp - z[:, None]).exp()
                top = torch.topk(lp, min(self.k, N), 1)
                A = self.A[L][:N]
                conf = (post * (self.kllr(L, (A[top.indices[:, 0]] @ A.T).float()) > 0)).sum(1).cpu().tolist()
                tv, ti, pu = post.gather(1, top.indices).cpu().tolist(), top.indices.cpu().tolist(), (lpu - z).exp().cpu().tolist()
                if grow:
                    v, j = s.max(1)
                    join = [(int(jj), float(post[r, jj]), vv) if vv >= self.radius[L] else None for r, (vv, jj) in enumerate(zip(v.cpu().tolist(), j.cpu().tolist()))]
            else:
                tv, ti, pu, conf = [[] for _ in js], [[] for _ in js], [1.0] * len(js), [0.0] * len(js)
            for r, i in enumerate(js):
                b, t = int(bodies[i]), int(ticks[i])
                post = {self.rows[L][j]: v for j, v in zip(ti[r], tv[r]) if v > 0}
                post[u] = pu[r]
                if grow:
                    if join[r] is None:
                        best = self.node(L, x[i], b, t)
                        post[best] = post.pop(u)
                    else:
                        best = self.rows[L][join[r][0]]
                        post[best] = max(post.get(best, 0.0), join[r][1])
                        self.ms.setdefault(L, []).append(join[r][2])
                    self.count(b, L, best, join[r] is None)
                    self.mem[best].append((b, t))
                    self.travel(b, t, best)
                self.belief[b], self.conf[b] = post, conf[r]
                out[i] = sorted(post.items(), key=lambda kv: -kv[1])
        return out

    def travel(self, b, t, n):
        m = self.at.get(b)
        if m is None or m[0] != n:
            if m is not None:
                e, dt = self.edge[(m[0], n)], t - m[1]
                e[0] += 1
                e[1] += dt
                e[2] += dt * dt
            self.at[b] = (n, t)

    def reset(self, b, t, why, grow=True):
        m = self.at.pop(b, None)
        if grow and m is not None and why in ("death", "exit"):
            f = self.fail[m[0]]
            f[0][why] += 1
            f[1] += t - m[1]
        self.belief[b], self.conf[b] = {"ev:" + why: 1.0}, 0.0
        self.prev[b], self.fresh[b] = "ev:" + why, None

    def localise(self, b):
        return sorted(self.belief.get(b, {}).items(), key=lambda kv: -kv[1]), self.conf.get(b, 0.0)

    def exemplar(self, n):
        return list(self.mem[n])

    def stats(self, m, n):
        c, s, s2 = self.edge[(m, n)] if (m, n) in self.edge else (0, 0.0, 0.0)
        mu = s / c if c else float("nan")
        return dict(count=c, mean=mu, sd=math.sqrt(max(s2 / c - mu * mu, 0.0)) if c else float("nan"), fail=dict(self.fail[m][0]) if m in self.fail else {})

    def out_edges(self):
        g = collections.defaultdict(list)
        for (m, n), (c, s, _) in self.edge.items():
            if m != n and c:
                g[m].append((n, s / c))
        return g

    def path(self, a, b, g=None):
        g = g or self.out_edges()
        dist, back, q = {a: 0.0}, {}, [(0.0, a)]
        while q:
            d, m = heapq.heappop(q)
            if m == b:
                break
            if d > dist[m]:
                continue
            for n, w in g.get(m, ()):
                if d + w < dist.get(n, float("inf")):
                    dist[n], back[n] = d + w, m
                    heapq.heappush(q, (d + w, n))
        if b not in dist:
            return None
        seq = [b]
        while seq[-1] != a:
            seq.append(back[seq[-1]])
        seq = seq[::-1]
        return dict(nodes=seq, time=dist[b], hops=[self.stats(m, n) for m, n in zip(seq, seq[1:])])

    def frontier(self):
        outs = collections.Counter()
        for (m, n), (c, _, _) in self.edge.items():
            if m != n:
                outs[m] += c
        return sorted(((n, outs[n], len(self.mem[n])) for n in range(len(self.lv))), key=lambda r: (r[1], -r[2]))

    def save(self, path):
        path = Path(path)
        arr = {}
        for L in self.n:
            arr[f"A_{L}"] = self.A[L][:self.n[L]].cpu().numpy()
            arr[f"rows_{L}"] = np.array(self.rows[L], np.int64)
        for L in self.lr:
            for k, t in zip(("edges", "llr", "kedges", "ps", "sllr"), self.lr[L] + self.kern[L] + (self.step_llr[L],)):
                arr[f"lr_{L}_{k}"] = t.cpu().numpy()
        mn = np.array([i for i, m in enumerate(self.mem) for _ in m], np.int64)
        mb = np.array([x for m in self.mem for x in m], np.int64).reshape(-1, 2)
        np.savez(path.with_suffix(".npz"), anchor=np.array(self.anchor, np.int64).reshape(-1, 2), mem_node=mn, mem=mb, **arr)
        j = dict(prov=self.prov, k=self.k, far=self.far, levels=self.lv, radius=self.radius, g=self.g,
                 c=[[a, n, v] for a, r in self.c.items() for n, v in r.items()],
                 edge=[[m, n, *v] for (m, n), v in self.edge.items()],
                 fail=[[m, dict(v[0]), v[1]] for m, v in self.fail.items()])
        path.with_suffix(".json").write_text(json.dumps(j))

    @classmethod
    def load(cls, path, dev="cpu"):
        path = Path(path)
        z, j = np.load(path.with_suffix(".npz")), json.loads(path.with_suffix(".json").read_text())
        m = cls(dev, j["k"], j["far"])
        m.prov, m.lv, m.radius, m.g = j["prov"], j["levels"], j["radius"], j["g"]
        m.anchor = [tuple(a) for a in z["anchor"].tolist()]
        m.mem = [[] for _ in m.lv]
        for i, (b, t) in zip(z["mem_node"].tolist(), z["mem"].tolist()):
            m.mem[i].append((b, t))
        m.ri = [0] * len(m.lv)
        for L in {k[2:] for k in z.files if k.startswith("A_")}:
            m.A[L], m.n[L], m.rows[L] = torch.from_numpy(z[f"A_{L}"]).to(m.dev), len(z[f"A_{L}"]), z[f"rows_{L}"].tolist()
            for q, i in enumerate(m.rows[L]):
                m.ri[i] = q
        for L in {k[3:].rsplit("_", 1)[0] for k in z.files if k.startswith("lr_")}:
            m.lr[L] = tuple(torch.from_numpy(z[f"lr_{L}_{k}"]).to(m.dev) for k in ("edges", "llr"))
            m.kern[L] = tuple(torch.from_numpy(z[f"lr_{L}_{k}"]).to(m.dev) for k in ("kedges", "ps"))
            m.step_llr[L] = torch.from_numpy(z[f"lr_{L}_sllr"]).to(m.dev)
        key = lambda s: s if isinstance(s, str) else int(s)
        for a, n, v in j["c"]:
            m.c[key(a)][key(n)] = v
            m.tot[key(a)] += v
        for a, n, c, s, s2 in j["edge"]:
            m.edge[(a, n)] = [c, s, s2]
        for a, d, s in j["fail"]:
            m.fail[a] = [collections.Counter(d), s]
        return m
