import heapq
from pathlib import Path

import numpy as np
import torch

from couch.agent.nav import Nav, R, C, CELL, decode_wp

LOST, REACH, EXPLORE, HOLD, CARRY = 80, 0.85, (30, 90), (15, 40), 0.5


def carry(patches, desc, goal, win=2):
    P = torch.nn.functional.normalize(patches.float(), dim=-1).view(len(patches), R, C, -1)
    col = (goal[:, 0] / CELL).long().clamp(0, C - 1)
    row = (goal[:, 1] / CELL).long().clamp(0, R - 1)
    best, out = torch.full((len(P),), -2.0, device=P.device), goal.clone()
    for dr in range(-win, win + 1):
        for dc in range(-win, win + 1):
            r, c = (row + dr).clamp(0, R - 1), (col + dc).clamp(0, C - 1)
            s = (P[torch.arange(len(P)), r, c] * desc).sum(-1) - 0.02 * (abs(dr) + abs(dc))
            m = s > best
            best = torch.where(m, s, best)
            out = torch.where(m[:, None], torch.stack([(c + 0.5) * CELL, (r + 0.5) * CELL], -1).float(), out)
    return out, best


def describe(patches, goal):
    P = torch.nn.functional.normalize(patches.float(), dim=-1).view(len(patches), R, C, -1)
    col = (goal[:, 0] / CELL).long().clamp(0, C - 1)
    row = (goal[:, 1] / CELL).long().clamp(0, R - 1)
    return P[torch.arange(len(P)), row, col]


def dijkstra(edges, src, n):
    dist, prev = np.full(n, np.inf), np.full(n, -1)
    dist[src] = 0
    adj = {}
    for (a, b), w in edges.items():
        adj.setdefault(a, []).append((b, w))
    q = [(0.0, src)]
    while q:
        d, a = heapq.heappop(q)
        if d > dist[a]:
            continue
        for b, w in adj.get(a, ()):
            if d + w < dist[b]:
                dist[b], prev[b] = d + w, a
                heapq.heappush(q, (d + w, b))
    return dist, prev


def path_to(prev, dst):
    out = []
    while dst >= 0:
        out.append(int(dst))
        dst = prev[dst]
    return out[::-1]


class Explorer:
    def __init__(self, nav_path, graph_path, n, seed, device, temp=0.3, mode="frontier"):
        self.dev, self.n, self.temp, self.mode = torch.device(device), n, temp, mode
        ck = torch.load(nav_path, weights_only=False, map_location="cpu")
        self.net = Nav().to(self.dev).eval()
        self.net.load_state_dict(ck["net"])
        t = ck["tokens"]
        self.mu, self.W, self.keep = t["mu"].to(self.dev), t["W"].to(self.dev), t["keep"].to(self.dev)
        self.graph_path, self.stamp = Path(graph_path), None
        self.rngs = [np.random.default_rng([seed, i, 11]) for i in range(n)]
        self.target, self.path, self.ptr = np.full(n, -1), [[] for _ in range(n)], np.zeros(n, int)
        self.since, self.left, self.goal, self.hold = np.zeros(n, int), np.zeros(n, int), np.zeros((n, 2), np.float32), np.zeros(n, int)
        self.node = np.full(n, -1)
        self.desc = None
        self.fresh = np.zeros(n, bool)
        self.clock = np.zeros(n, int)
        self.start = np.zeros(n, int)
        self.held = None
        self.log = []
        self.reload()

    def reload(self):
        s = self.graph_path.stat().st_mtime_ns
        if s == self.stamp:
            return
        g = torch.load(self.graph_path, weights_only=False, map_location="cpu")
        self.C = torch.as_tensor(g["C"], device=self.dev)
        self.gcls = torch.as_tensor(g["gcls"], device=self.dev)
        self.score, self.edges = np.asarray(g["score"], np.float64), g["edges"]
        self.stamp = s
        self.target[:] = -1

    def reset(self, i):
        self.target[i], self.path[i], self.ptr[i], self.left[i], self.hold[i], self.node[i], self.clock[i] = -1, [], 0, 0, 0, -1, 0

    @torch.no_grad()
    def tokens(self, patches):
        return (((patches.float() - self.mu) @ self.W) * self.keep[None, :, None]).half()

    def choose(self, i, here):
        dist, prev = dijkstra(self.edges, here, len(self.score))
        ok = np.isfinite(dist) & (dist > 5)
        if not ok.any():
            return False
        w = np.where(ok, self.score / (1 + dist / 60.0), 0)
        if self.mode == "random":
            w = ok.astype(float)
        p = np.exp(np.log(w + 1e-12) / self.temp)
        p[~ok] = 0
        k = int(self.rngs[i].choice(len(p), p=p / p.sum()))
        self.target[i], self.path[i], self.ptr[i], self.since[i], self.start[i] = k, path_to(prev, k), 0, 0, self.clock[i]
        return True

    @torch.no_grad()
    def __call__(self, patches, active):
        tok = self.tokens(patches)
        cls, e = self.net.embed(tok)
        sim = e.float() @ self.C.T
        here = sim.argmax(1).cpu().numpy()
        hs = sim.max(1).values.cpu().numpy()
        gi = np.zeros(self.n, int)
        use_img = np.zeros(self.n, bool)
        self.clock += 1
        for i in np.flatnonzero(active):
            self.node[i] = here[i]
            if self.left[i] > 0:
                self.left[i] -= 1
                if self.left[i] == 0:
                    self.target[i] = -1
            elif self.target[i] < 0:
                if not self.choose(i, here[i]):
                    self.left[i] = self.rngs[i].integers(*EXPLORE)
            else:
                p = self.path[i]
                nxt = self.ptr[i] + 1
                s_next = float(sim[i, p[nxt]]) if nxt < len(p) else 0
                if nxt < len(p) and (here[i] == p[nxt] or s_next >= REACH):
                    self.ptr[i], self.since[i] = nxt, 0
                self.since[i] += 1
                if self.ptr[i] >= len(p) - 1 or here[i] == self.target[i]:
                    self.log.append((i, int(self.target[i]), True, int(self.start[i])))
                    self.left[i], self.target[i] = self.rngs[i].integers(*EXPLORE), -1
                elif self.since[i] > LOST:
                    self.log.append((i, int(self.target[i]), False, int(self.start[i])))
                    self.left[i], self.target[i] = self.rngs[i].integers(*EXPLORE), -1
            if self.target[i] >= 0:
                p = self.path[i]
                gi[i], use_img[i] = p[min(self.ptr[i] + 2, len(p) - 1)], True
            elif self.hold[i] <= 0:
                r = self.rngs[i]
                self.goal[i] = (r.uniform(16, C * CELL - 16), r.uniform(5 * CELL, R * CELL - 8))
                self.hold[i], self.fresh[i] = r.integers(*HOLD), True
            self.hold[i] -= 1
        dev = self.dev
        g = torch.as_tensor(self.goal, device=dev)
        if self.desc is None:
            self.desc = describe(patches, g)
        f = torch.as_tensor(self.fresh, device=dev)
        self.desc = torch.where(f[:, None], describe(patches, g), self.desc)
        moved, score = carry(patches, self.desc, g)
        keep = ~f & ~torch.as_tensor(use_img, device=dev)
        g = torch.where(keep[:, None], moved, g)
        lost = (keep & (score < CARRY)).cpu().numpy()
        self.hold[lost & active] = 0
        self.goal = g.cpu().numpy()
        self.fresh[:] = False
        wl_i, wo_i = self.net.waypoint(tok, gcls=self.gcls[torch.as_tensor(gi, device=dev)])
        wl_p, wo_p = self.net.waypoint(tok, gpt=g)
        m = torch.as_tensor(use_img, device=dev)
        wl = torch.where(m[:, None], wl_i, wl_p)
        wo = torch.where(m[:, None, None], wo_i, wo_p)
        wp = decode_wp(wl.float(), wo.float())
        sl, bl = self.net.act(tok, wp)
        stick = sl[:, 0].argmax(-1).cpu().numpy()
        btn = (torch.sigmoid(bl[:, 0].float()) > 0.5).cpu().numpy().astype(np.int64)
        self.held = np.zeros_like(btn) if self.held is None else self.held
        btn[self.held >= 3] = 0
        self.held = np.where(btn > 0, self.held + 1, 0)
        pad = np.concatenate([stick[:, None], btn], 1)
        return pad, {"wp": wp.cpu().numpy(), "node": here, "sim": hs, "target": self.target.copy(), "img": use_img}
