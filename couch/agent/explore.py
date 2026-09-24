import heapq
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from couch.agent.nav import Nav, R, C, CELL, decode_wp

LOST, REACH, EXPLORE, HOLD, CARRY, AHEAD = 80, 0.85, (30, 90), (15, 40), 0.5, 4


def dijkstra(adj, src, n):
    dist, prev = np.full(n, np.inf), np.full(n, -1)
    dist[src] = 0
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


def grid(patches):
    return F.normalize(patches.float(), dim=-1).view(len(patches), R, C, -1)


def cell(goal):
    return (goal[:, 1] / CELL).long().clamp(0, R - 1), (goal[:, 0] / CELL).long().clamp(0, C - 1)


def describe(P, goal):
    r, c = cell(goal)
    return P[torch.arange(len(P)), r, c]


def carry(P, desc, goal, win=2):
    row, col = cell(goal)
    best, out = torch.full((len(P),), -2.0, device=P.device), goal.clone()
    for dr in range(-win, win + 1):
        for dc in range(-win, win + 1):
            r, c = (row + dr).clamp(0, R - 1), (col + dc).clamp(0, C - 1)
            s = (P[torch.arange(len(P)), r, c] * desc).sum(-1) - 0.02 * (abs(dr) + abs(dc))
            m = s > best
            best = torch.where(m, s, best)
            out = torch.where(m[:, None], torch.stack([(c + 0.5) * CELL, (r + 0.5) * CELL], -1).float(), out)
    return out, best


class Explorer:
    def __init__(self, nav_path, graph_path, n, seed, device, temp=0.3, mode="frontier"):
        assert mode in ("frontier", "random")
        self.dev, self.n, self.temp, self.mode = torch.device(device), n, temp, mode
        ck = torch.load(nav_path, weights_only=False, map_location="cpu")
        self.net = Nav().to(self.dev).eval()
        self.net.load_state_dict(ck["net"])
        self.buttons = tuple(ck.get("buttons", ("A", "B", "Z", "C_LEFT", "C_RIGHT")))
        t = ck["tokens"]
        self.mu, self.W, self.keep = t["mu"].to(self.dev), t["W"].to(self.dev), t["keep"].to(self.dev)
        self.graph_path, self.stamp, self.version = Path(graph_path), None, 0
        self.rngs = [np.random.default_rng([seed, i, 11]) for i in range(n)]
        self.target, self.path, self.ptr = np.full(n, -1), [[] for _ in range(n)], np.zeros(n, int)
        self.since, self.left, self.hold, self.start = np.zeros(n, int), np.zeros(n, int), np.zeros(n, int), np.zeros(n, int)
        self.goal, self.fresh, self.desc = np.zeros((n, 2), np.float32), np.ones(n, bool), None
        self.held = np.zeros((n, len(self.buttons)), int)
        self.log = []
        self.reload()

    def reload(self, tick=None, ep=None):
        s = self.graph_path.stat().st_mtime_ns
        if s == self.stamp:
            return
        g = torch.load(self.graph_path, weights_only=False, map_location="cpu")
        if tick is not None:
            for i in np.flatnonzero(self.target >= 0):
                self.end(i, None, tick[i], ep[i])
        self.C = torch.as_tensor(g["C"], device=self.dev)
        self.gcls = torch.as_tensor(g["gcls"], device=self.dev)
        self.score = np.asarray(g["score"], np.float64)
        self.adj = {}
        for (a, b), w in g["edges"].items():
            self.adj.setdefault(a, []).append((b, w))
        self.stamp, self.version = s, self.version + 1

    def end(self, i, reached, tick, ep):
        self.log.append({"env": int(i), "target": int(self.target[i]), "reached": reached, "start": int(self.start[i]), "end": int(tick), "episode": int(ep), "graph": self.version})
        self.target[i] = -1

    def drop(self, i, tick, ep):
        if self.target[i] >= 0:
            self.end(i, None, tick, ep)
        self.path[i], self.ptr[i], self.left[i], self.hold[i], self.fresh[i], self.held[i] = [], 0, 0, 0, True, 0

    @torch.no_grad()
    def tokens(self, patches):
        return (((patches.float() - self.mu) @ self.W) * self.keep[None, :, None]).half()

    def choose(self, i, here, tick):
        dist, prev = dijkstra(self.adj, here, len(self.score))
        ok = np.isfinite(dist) & (dist > 5)
        if not ok.any():
            return False
        score = self.score if self.mode == "frontier" else self.rngs[i].permutation(self.score)
        w = np.where(ok, score / (1 + dist / 60.0), 0)
        p = np.exp(np.log(w + 1e-12) / self.temp)
        p[~ok] = 0
        k = int(self.rngs[i].choice(len(p), p=p / p.sum()))
        self.target[i], self.path[i], self.ptr[i], self.since[i], self.start[i] = k, path_to(prev, k), 0, 0, tick
        return True

    @torch.no_grad()
    def __call__(self, patches, active, tick, ep):
        tok = self.tokens(patches)
        _, e = self.net.embed(tok)
        sim = (e.float() @ self.C.T).cpu().numpy()
        here = sim.argmax(1)
        gi = np.zeros(self.n, int)
        use_img = np.zeros(self.n, bool)
        for i in np.flatnonzero(active):
            if self.left[i] > 0:
                self.left[i] -= 1
            elif self.target[i] < 0:
                if not self.choose(i, here[i], tick[i]):
                    self.left[i] = self.rngs[i].integers(*EXPLORE)
            else:
                p, q = self.path[i], self.ptr[i]
                ahead = np.array(p[q + 1:q + 1 + AHEAD], int)
                hit = np.flatnonzero((ahead == here[i]) | (sim[i, ahead] >= REACH)) if len(ahead) else []
                if len(hit):
                    self.ptr[i], self.since[i] = q + 1 + hit[-1], 0
                self.since[i] += 1
                if self.ptr[i] >= len(p) - 1 or here[i] == self.target[i]:
                    self.end(i, True, tick[i], ep[i])
                    self.left[i] = self.rngs[i].integers(*EXPLORE)
                elif self.since[i] > LOST:
                    self.end(i, False, tick[i], ep[i])
                    self.left[i] = self.rngs[i].integers(*EXPLORE)
            if self.target[i] >= 0:
                p = self.path[i]
                gi[i], use_img[i] = p[min(self.ptr[i] + 2, len(p) - 1)], True
            elif self.hold[i] <= 0:
                r = self.rngs[i]
                self.goal[i] = (r.uniform(16, C * CELL - 16), r.uniform(5 * CELL, R * CELL - 8))
                self.hold[i], self.fresh[i] = r.integers(*HOLD), True
            self.hold[i] -= 1
        dev = self.dev
        P = grid(patches)
        g = torch.as_tensor(self.goal, device=dev)
        f = torch.as_tensor(self.fresh, device=dev)
        self.desc = describe(P, g) if self.desc is None else torch.where(f[:, None], describe(P, g), self.desc)
        moved, score = carry(P, self.desc, g)
        keep = ~f & ~torch.as_tensor(use_img, device=dev)
        g = torch.where(keep[:, None], moved, g)
        lost = (keep & (score < CARRY)).cpu().numpy() & active
        self.hold[lost] = 0
        self.goal = g.cpu().numpy()
        self.fresh[active] = False
        wl_i, wo_i = self.net.waypoint(tok, gcls=self.gcls[torch.as_tensor(gi, device=dev)])
        wl_p, wo_p = self.net.waypoint(tok, gpt=g)
        m = torch.as_tensor(use_img, device=dev)
        wl = torch.where(m[:, None], wl_i, wl_p)
        wo = torch.where(m[:, None, None], wo_i, wo_p)
        wp = decode_wp(wl.float(), wo.float())
        sl, bl = self.net.act(tok, wp)
        stick = sl[:, 0].argmax(-1).cpu().numpy()
        btn = (torch.sigmoid(bl[:, 0].float()) > 0.5).cpu().numpy().astype(np.int64)
        btn[self.held >= 3] = 0
        self.held = np.where(btn > 0, self.held + 1, 0)
        return np.concatenate([stick[:, None], btn], 1), {"wp": wp.cpu().numpy(), "node": here, "target": self.target.copy(), "img": use_img}
