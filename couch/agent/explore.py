from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from couch.agent.nav import Nav, R, C, CELL, decode_wp

LOST, JOIN, STEP, EXPLORE, HOLD, CARRY, AHEAD, GUIDE, TEMP, STILL, LEAD = 80, 0.8, 0.8, (30, 90), (15, 40), 0.5, 8, 2.0, 0.7, 0.16, 2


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
        self.net = Nav(**ck.get("cfg", {})).to(self.dev).eval()
        self.net.load_state_dict(ck["net"])
        self.buttons = tuple(ck.get("buttons", ("A", "B", "Z", "C_LEFT", "C_RIGHT")))
        t = ck["tokens"]
        self.mu, self.W, self.keep = t["mu"].to(self.dev), t["W"].to(self.dev), t["keep"].to(self.dev)
        self.graph_path, self.stamp, self.version = Path(graph_path), None, 0
        self.rngs = [np.random.default_rng([seed, i, 11]) for i in range(n)]
        self.target, self.path, self.ptr = np.full(n, -1), [(0, 0) for _ in range(n)], np.zeros(n, int)
        self.since, self.left, self.hold, self.start = np.zeros(n, int), np.zeros(n, int), np.zeros(n, int), np.zeros(n, int)
        self.goal, self.fresh, self.desc = np.zeros((n, 2), np.float32), np.ones(n, bool), None
        self.held = np.zeros((n, len(self.buttons)), int)
        self.hist, self.moving = [], np.zeros(n, int)
        self.gen = torch.Generator(device=self.dev).manual_seed(seed)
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
        self.score = np.asarray(g["score"], np.float64)
        K = g["keys"]
        self.kemb = torch.as_tensor(K["emb"], device=self.dev).float()
        self.kcls = torch.as_tensor(K["cls"], device=self.dev).float()
        self.kgrid = torch.as_tensor(K["tok"] if self.net.fuse and K["tok"].shape[1] else K["grid"], device=self.dev)
        self.kstart, self.best, self.reach = np.asarray(K["start"]), np.asarray(g["best"]), np.asarray(g["reach"], np.float64)
        self.stamp, self.version = s, int(g.get("id", self.version + 1))

    def end(self, i, reached, tick, ep):
        self.log.append({"env": int(i), "target": int(self.target[i]), "reached": reached, "start": int(self.start[i]), "end": int(tick), "episode": int(ep), "graph": self.version, "route": [int(x) for x in self.path[i]], "ptr": int(self.ptr[i])})
        self.target[i] = -1

    def drop(self, i, tick, ep):
        if self.target[i] >= 0:
            self.end(i, None, tick, ep)
        self.path[i], self.ptr[i], self.left[i], self.hold[i], self.fresh[i], self.held[i], self.moving[i] = (0, 0), 0, 0, 0, True, 0, 0

    @torch.no_grad()
    def tokens(self, patches):
        return (((patches.float() - self.mu) @ self.W) * self.keep[None, :, None]).half()

    def choose(self, i, e, tick):
        ok = (self.best >= 0) & (self.reach > 5)
        if not ok.any():
            return False
        score = self.score if self.mode == "frontier" else self.rngs[i].permutation(self.score)
        w = np.where(ok, score / (1 + self.reach / 60.0), 0)
        p = np.exp(np.log(w + 1e-12) / self.temp)
        p[~ok] = 0
        for k in self.rngs[i].choice(len(p), 8, p=p / p.sum()):
            b = int(self.best[k])
            a = int(self.kstart[b])
            sim = (self.kemb[a:b + 1] @ e).cpu().numpy()
            j = int(sim.argmax())
            if sim[j] >= JOIN and b - (a + j) >= 5:
                self.target[i], self.path[i], self.ptr[i], self.since[i], self.start[i] = int(k), (a, b), a + j, 0, tick
                return True
        return False

    @torch.no_grad()
    def __call__(self, patches, active, tick, ep):
        tok = self.tokens(patches)
        _, e = self.net.embed(tok)
        sim = (e.float() @ self.C.T).cpu().numpy()
        here = sim.argmax(1)
        gi = np.zeros(self.n, int)
        use_img = np.zeros(self.n, bool)
        pool = F.adaptive_avg_pool2d(patches.float().view(len(patches), R, C, -1).permute(0, 3, 1, 2), (3, 4)).flatten(1)
        self.hist = (self.hist + [pool])[-7:]
        change = ((pool - self.hist[0]).norm(dim=1) / self.hist[0].norm(dim=1).clamp(min=1e-6)).cpu().numpy()
        blocked = (self.moving >= 6) & (change < STILL) & (len(self.hist) == 7)
        for i in np.flatnonzero(active & blocked):
            self.moving[i] = 0
            if self.target[i] >= 0:
                self.since[i] += 20
            else:
                r = self.rngs[i]
                side = 1 if self.goal[i, 0] < C * CELL / 2 else 0
                self.goal[i] = (r.uniform(C * CELL / 2 * side + 16, C * CELL / 2 * (side + 1) - 16), r.uniform(5 * CELL, R * CELL - 8))
                self.hold[i], self.fresh[i] = r.integers(10, 20), True
        for i in np.flatnonzero(active):
            if self.left[i] > 0:
                self.left[i] -= 1
            elif self.target[i] < 0:
                if not self.choose(i, e[i].float(), tick[i]):
                    self.left[i] = self.rngs[i].integers(*EXPLORE)
            else:
                (a, b), q = self.path[i], self.ptr[i]
                win = (self.kemb[q + 1:min(q + 1 + AHEAD, b + 1)] @ e[i].float()).cpu().numpy()
                hit = np.flatnonzero(win >= STEP)
                if len(hit):
                    self.ptr[i], self.since[i] = q + 1 + hit[-1], 0
                self.since[i] += 1
                if self.ptr[i] >= b - 1:
                    self.end(i, True, tick[i], ep[i])
                    self.left[i] = self.rngs[i].integers(*EXPLORE)
                elif self.since[i] > LOST:
                    self.end(i, False, tick[i], ep[i])
                    self.left[i] = self.rngs[i].integers(*EXPLORE)
            if self.target[i] >= 0:
                gi[i], use_img[i] = min(self.ptr[i] + LEAD, self.path[i][1]), True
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
        gt = torch.as_tensor(gi, device=dev)
        gb = torch.randint(len(self.kcls), (self.n,), device=dev, generator=self.gen)
        wl_i, wo_i = self.net.waypoint(tok, gcls=self.kcls[gt], gtok=self.kgrid[gt])
        wl_ib, _ = self.net.waypoint(tok, gcls=self.kcls[gb], gtok=self.kgrid[gb])
        wl_p, wo_p = self.net.waypoint(tok, gpt=g)
        rp = torch.rand(self.n, 2, device=dev, generator=self.gen) * torch.tensor([C * CELL, R * CELL], device=dev)
        wl_pb, _ = self.net.waypoint(tok, gpt=rp)
        m = torch.as_tensor(use_img, device=dev)
        wl = torch.where(m[:, None], wl_i + GUIDE * (wl_i - wl_ib), wl_p + GUIDE * (wl_p - wl_pb))
        wo = torch.where(m[:, None, None], wo_i, wo_p)
        wp = decode_wp(wl.float(), wo.float())
        sl, bl = self.net.act(tok, wp)
        stick = torch.multinomial(torch.softmax(sl[:, 0].float() / TEMP, -1), 1, generator=self.gen)[:, 0].cpu().numpy()
        btn = (torch.rand(bl[:, 0].shape, device=dev, generator=self.gen) < torch.sigmoid(bl[:, 0].float())).cpu().numpy().astype(np.int64)
        self.moving = np.where(stick != 12, self.moving + 1, 0)
        btn[self.held >= 3] = 0
        self.held = np.where(btn > 0, self.held + 1, 0)
        return np.concatenate([stick[:, None], btn], 1), {"wp": wp.cpu().numpy(), "node": here, "target": self.target.copy(), "img": use_img}
