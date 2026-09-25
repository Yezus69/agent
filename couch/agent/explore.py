from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from couch.agent.avatar import Avatar
from couch.agent.nav import Nav, R, C, CELL, decode_wp

STEER = ("motor", "servo_wp", "servo_goal")
LOST, JOIN, STEP, EXPLORE, HOLD, CARRY, AHEAD, GUIDE, TEMP, STILL, SPAN, NEAR, FAR, PACE, OVER, COMMIT, HOP, REACH, SCAN = 80, 0.8, 0.8, (30, 90), (15, 40), 0.5, 8, 2.0, 0.7, 0.16, (20, 60), 24, 0.5, 2, 100, (150, 250), 6, 90, (20, 10, 8)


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


def shift(A, B, valid, mx=8, my=2):
    scores = torch.zeros(len(A), 2 * my + 1, 2 * mx + 1, device=A.device)
    for dy in range(-my, my + 1):
        for dx in range(-mx, mx + 1):
            ra, rb = slice(max(0, -dy), R - max(0, dy)), slice(max(0, dy), R + min(0, dy))
            ca, cb = slice(max(0, -dx), C - max(0, dx)), slice(max(0, dx), C + min(0, dx))
            v = valid[ra, ca] & valid[rb, cb]
            scores[:, dy + my, dx + mx] = ((A[:, ra, ca] * B[:, rb, cb]).sum(-1) * v).sum((1, 2)) / v.sum().clamp(min=1)
    flat = scores.flatten(1).argmax(1)
    iy, ix = flat // (2 * mx + 1), flat % (2 * mx + 1)
    n = torch.arange(len(A), device=A.device)
    l, c, r = scores[n, iy, (ix - 1).clamp(min=0)], scores[n, iy, ix], scores[n, iy, (ix + 1).clamp(max=2 * mx)]
    den = l - 2 * c + r
    sub = torch.where((ix > 0) & (ix < 2 * mx) & (den < -1e-6), 0.5 * (l - r) / den, torch.zeros_like(den)).clamp(-0.5, 0.5)
    return torch.stack([(ix - mx).float() + sub, (iy - my).float()], 1) * CELL


class Explorer:
    def __init__(self, nav_path, graph_path, n, seed, device, temp=0.3, mode="frontier", control=0.0, avatar="runs/h0/avatar/avatar.pt", steer="motor", sticks="runs/h0/sticks.npy", commit="none", scan=False):
        assert mode in ("frontier", "random", "repeat", "roam", "spawn", "fspawn", "rspawn")
        self.dev, self.n, self.temp, self.mode, self.control = torch.device(device), n, temp, mode, control
        self.load_nav(nav_path)
        self.av = Avatar(avatar, self.dev)
        self.steer = STEER if steer == "mix" else (steer,)
        assert set(self.steer) <= set(STEER), steer
        T = torch.as_tensor(np.load(sticks), device=self.dev).float()
        k = torch.arange(25, device=self.dev)[:, None]
        self.table = torch.where(torch.maximum((k % 5 - 2).abs(), (k // 5 - 2).abs()) == 2, F.normalize(T, dim=-1), torch.zeros_like(T))
        self.how = np.zeros(n, int)
        self.commit = {"none": np.zeros(n, bool), "half": np.arange(n) % 2 == 0, "all": np.ones(n, bool)}[commit]
        self.hop, self.turn, self.do_scan = self.buttons.index("A"), self.buttons.index("C_RIGHT"), scan
        self.graph_path, self.stamp, self.version = Path(graph_path), None, 0
        self.rngs = [np.random.default_rng([seed, i, 11]) for i in range(n)]
        self.target, self.path, self.ptr, self.ctrl = np.full(n, -1), [(0, 0) for _ in range(n)], np.zeros(n, int), np.zeros(n, bool)
        self.seen, self.left, self.hold, self.start, self.budget = np.zeros(n, int), np.zeros(n, int), np.zeros(n, int), np.zeros(n, int), np.zeros(n, int)
        self.goal, self.fresh, self.desc = np.zeros((n, 2), np.float32), np.ones(n, bool), None
        self.issue, self.issued, self.far, self.donor, self.claim = np.zeros(n, bool), np.zeros(n, int), np.zeros(n, bool), np.zeros(n, int), np.full(n, -1)
        self.used, self.on = np.zeros(n, bool), np.full(n, -1)
        self.held = np.zeros((n, len(self.buttons)), int)
        self.hist, self.moving = [], np.zeros(n, int)
        self.gen = torch.Generator(device=self.dev).manual_seed(seed)
        self.log = []
        self.reload()

    def load_nav(self, path):
        ck = torch.load(path, weights_only=False, map_location="cpu")
        self.net = Nav(**ck.get("cfg", {})).to(self.dev).eval()
        self.net.load_state_dict(ck["net"])
        self.buttons = tuple(ck.get("buttons", ("A", "B", "Z", "C_LEFT", "C_RIGHT")))
        t = ck["tokens"]
        self.mu, self.W, self.keep = t["mu"].to(self.dev), t["W"].to(self.dev), t["keep"].to(self.dev)
        self.valid = self.keep.view(R, C) > 0
        self.nav = Path(path).as_posix()

    def reload(self, tick=None, ep=None):
        s = self.graph_path.stat().st_mtime_ns
        if s == self.stamp:
            return
        g = torch.load(self.graph_path, weights_only=False, map_location="cpu")
        if g.get("nav", self.nav) != self.nav:
            self.load_nav(g["nav"])
        if tick is not None:
            for i in np.flatnonzero(self.target >= 0):
                self.end(i, None, tick[i], ep[i])
        self.C = torch.as_tensor(g["C"], device=self.dev)
        self.score = np.asarray(g["score"], np.float64)
        K = g["keys"]
        self.kemb = torch.as_tensor(K["emb"], device=self.dev).float()
        self.kpt = np.asarray(K["pt"], np.float32)
        self.ktok = torch.as_tensor(K["tok8"], device=self.dev)
        self.ktix, self.kstart, self.kend, self.knode = np.asarray(K["tix"]), np.asarray(K["start"]), np.asarray(K["end"]), np.asarray(K["node"])
        k = np.arange(len(self.ktix))
        self.starts = np.flatnonzero((self.ktix >= 0) & (self.kend - k >= SPAN[0]))
        self.firsts = np.flatnonzero((self.ktix >= 0) & (self.kend - k >= SPAN[1]) & (k - self.kstart < 3))
        self.best, self.reach = np.asarray(g["best"]), np.asarray(g["reach"], np.float64)
        self.stamp, self.version = s, int(g.get("id", self.version + 1))

    def end(self, i, reached, tick, ep):
        self.log.append({"env": int(i), "target": int(self.target[i]), "reached": reached, "start": int(self.start[i]), "end": int(tick), "episode": int(ep), "graph": self.version, "route": [int(x) for x in self.path[i]], "ptr": int(self.ptr[i]), "control": bool(self.ctrl[i]), "mode": self.mode, "claim": int(self.claim[i]), "steer": self.steer[self.how[i]]})
        self.target[i] = -1

    def drop(self, i, tick, ep):
        if self.target[i] >= 0:
            self.end(i, None, tick, ep)
        self.path[i], self.ptr[i], self.left[i], self.hold[i], self.fresh[i], self.held[i], self.moving[i], self.issue[i], self.used[i] = (0, 0), 0, 0, 0, True, 0, 0, False, False
        self.on[i] = -1

    @torch.no_grad()
    def tokens(self, patches):
        return (((patches.float() - self.mu) @ self.W) * self.keep[None, :, None]).half()

    def choose(self, i, e, tick):
        r = self.rngs[i]
        spawn = self.mode in ("spawn", "fspawn", "rspawn")
        if self.mode == "roam" or (spawn and (self.used[i] or tick - self.on[i] > 100)):
            return False
        sim = (self.kemb @ e).cpu().numpy()
        if spawn:
            ok = self.firsts[sim[self.firsts] >= JOIN]
            if not len(ok):
                return False
            if self.mode == "spawn":
                j = int(r.choice(ok))
                b = int(min(j + r.integers(SPAN[0], SPAN[1] + 1), self.kend[j]))
            else:
                score = self.score if self.mode == "fspawn" else r.permutation(self.score)
                J, B = zip(*[(j, k) for j in ok for k in range(j + SPAN[0], min(j + REACH, self.kend[j]) + 1)])
                v = score[self.knode[np.array(B)]]
                p = np.exp((np.log(v + 1e-12) - np.log(v.max() + 1e-12)) / self.temp)
                c = int(r.choice(len(p), p=p / p.sum()))
                j, b = int(J[c]), int(B[c])
            target, self.used[i] = b, True
        elif self.mode == "repeat":
            ok = self.starts[sim[self.starts] >= JOIN]
            for j in r.choice(ok, min(8, len(ok)), replace=False) if len(ok) else ():
                cand = np.arange(j + SPAN[0], min(j + SPAN[1], self.kend[j]) + 1)
                far = cand[(self.kemb[cand] @ self.kemb[j]).cpu().numpy() < FAR]
                if len(far):
                    j, b = int(j), int(r.choice(far))
                    break
            else:
                return False
            target = b
        else:
            ok = (self.best >= 0) & (self.reach > 5)
            if not ok.any():
                return False
            score = self.score if self.mode == "frontier" else r.permutation(self.score)
            w = np.where(ok, score / (1 + self.reach / 60.0), 0)
            p = np.exp(np.log(w + 1e-12) / self.temp)
            p[~ok] = 0
            for target in r.choice(len(p), 8, p=p / p.sum()):
                b = int(self.best[target])
                a = int(self.kstart[b])
                j = a + int(sim[a:b + 1].argmax())
                if sim[j] >= JOIN and b - j >= 5 and self.ktix[j] >= 0:
                    break
            else:
                return False
        self.target[i], self.path[i], self.ptr[i], self.start[i], self.seen[i] = int(target), (j, b), j, tick, tick
        self.budget[i], self.ctrl[i], self.issue[i], self.donor[i], self.claim[i] = 20 * (b - j) + 200, r.random() < self.control, True, r.choice(self.firsts if spawn else self.starts), -1
        self.how[i] = r.integers(len(self.steer))
        return True

    def points(self, idx, tok):
        keys = []
        for i in idx:
            (a, b), q = self.path[i], self.ptr[i]
            if self.ctrl[i]:
                d = self.donor[i]
                q, b = min(d + q - a, self.kend[d]), self.kend[d]
            nxt = q + np.flatnonzero(self.ktix[q:b + 1] >= 0)
            keys.append(int(nxt[0]) if len(nxt) else -1)
        keys = np.array(keys)
        ok = keys >= 0
        idx, keys = idx[ok], keys[ok]
        if not len(idx):
            return idx, None
        A = self.ktok[torch.as_tensor(self.ktix[keys], device=self.dev)].float().view(len(keys), R, C, -1) / 127
        B = F.normalize(tok[torch.as_tensor(idx, device=self.dev)].float(), dim=-1).view(len(idx), R, C, -1)
        g = torch.as_tensor(self.kpt[keys], device=self.dev) + shift(A, B, self.valid)
        return idx, torch.stack([g[:, 0].clamp(8, C * CELL - 8), g[:, 1].clamp(8, R * CELL - 8)], 1).cpu().numpy()

    @torch.no_grad()
    def __call__(self, patches, active, tick, ep):
        tok = self.tokens(patches)
        _, e = self.net.embed(tok)
        ef = e.float()
        here = (ef @ self.C.T).argmax(1).cpu().numpy()
        feet, vis = (x.cpu().numpy() for x in self.av.feet(patches))
        arrived = vis & self.far & (np.linalg.norm(self.goal - feet, axis=1) < NEAR) & (tick - self.issued >= 5)
        pool = F.adaptive_avg_pool2d(patches.float().view(len(patches), R, C, -1).permute(0, 3, 1, 2), (3, 4)).flatten(1)
        self.hist = (self.hist + [pool])[-7:]
        change = ((pool - self.hist[0]).norm(dim=1) / self.hist[0].norm(dim=1).clamp(min=1e-6)).cpu().numpy()
        blocked = (self.moving >= 6) & (change < STILL) & (len(self.hist) == 7)
        for i in np.flatnonzero(active & blocked):
            self.moving[i] = 0
            if self.target[i] >= 0:
                self.seen[i] -= 20
                self.issue[i] = True
            else:
                r = self.rngs[i]
                side = 1 if self.goal[i, 0] < C * CELL / 2 else 0
                self.goal[i] = (r.uniform(C * CELL / 2 * side + 16, C * CELL / 2 * (side + 1) - 16), r.uniform(4 * CELL, 8 * CELL) if self.commit[i] else r.uniform(5 * CELL, R * CELL - 8))
                self.hold[i], self.fresh[i] = r.integers(*COMMIT) if self.commit[i] else r.integers(10, 20), True
        self.on = np.where(active & (self.on < 0), tick, self.on)
        for i in np.flatnonzero(active):
            if self.left[i] > 0:
                self.left[i] -= 1
            elif self.target[i] < 0:
                if not self.choose(i, ef[i], tick[i]):
                    self.left[i] = 3 if self.mode in ("spawn", "fspawn", "rspawn") and not self.used[i] and tick[i] - self.on[i] <= 100 else self.rngs[i].integers(*EXPLORE)
            else:
                (a, b), q = self.path[i], self.ptr[i]
                cap = min(b, a + 2 + PACE * (tick[i] - self.start[i]) // 10)
                win = (self.kemb[q:max(q + 1, min(q + 1 + AHEAD, cap + 1))] @ ef[i]).cpu().numpy()
                if win.max() >= STEP - 0.1:
                    self.seen[i] = tick[i]
                k = int(win.argmax())
                if k > 0 and win[k] >= STEP:
                    self.ptr[i], self.issue[i] = q + k, True
                elif arrived[i] and q < cap:
                    self.ptr[i], self.issue[i] = q + 1, True
                if self.claim[i] < 0 and q + k >= b - 1 and win[k] >= STEP:
                    self.claim[i], self.ptr[i], self.issue[i] = tick[i], b, True
                if self.claim[i] >= 0 and (tick[i] - self.claim[i] >= OVER or arrived[i]):
                    self.end(i, True, tick[i], ep[i])
                    self.left[i] = self.rngs[i].integers(*EXPLORE)
                elif self.claim[i] < 0 and (tick[i] - self.seen[i] > LOST or tick[i] - self.start[i] > self.budget[i]):
                    self.end(i, False, tick[i], ep[i])
                    self.left[i] = self.rngs[i].integers(*EXPLORE)
            if self.target[i] < 0 and self.hold[i] <= 0:
                r = self.rngs[i]
                if self.commit[i]:
                    self.goal[i], self.hold[i] = (r.uniform(24, C * CELL - 24), r.uniform(4 * CELL, 8 * CELL)), r.integers(*COMMIT)
                else:
                    self.goal[i], self.hold[i] = (r.uniform(16, C * CELL - 16), r.uniform(5 * CELL, R * CELL - 8)), r.integers(*HOLD)
                self.fresh[i] = True
            self.hold[i] -= 1
        want = np.flatnonzero(active & self.issue & (self.target >= 0))
        self.issue[want] = False
        idx, pts = self.points(want, tok)
        if pts is not None:
            self.goal[idx], self.fresh[idx], self.issued[idx] = pts, True, tick[idx]
            self.far[idx] = vis[idx] & (np.linalg.norm(pts - feet[idx], axis=1) > 2 * NEAR)
        dev = self.dev
        P = grid(patches)
        g = torch.as_tensor(self.goal, device=dev)
        f = torch.as_tensor(self.fresh, device=dev)
        self.desc = describe(P, g) if self.desc is None else torch.where(f[:, None], describe(P, g), self.desc)
        moved, score = carry(P, self.desc, g)
        g = torch.where(~f[:, None], moved, g)
        lost = (~f & (score < CARRY)).cpu().numpy() & active
        self.hold[lost & (self.target < 0) & ~self.commit] = 0
        self.issue[lost & (self.target >= 0)] = True
        self.goal = g.cpu().numpy()
        re = np.flatnonzero(lost & (self.target < 0) & self.commit)
        for i in re:
            self.goal[i] = (np.clip(self.goal[i, 0] + self.rngs[i].uniform(-40, 40), 24, C * CELL - 24), self.rngs[i].uniform(4 * CELL, 8 * CELL))
        if len(re):
            g = torch.as_tensor(self.goal, device=dev)
            ri = torch.as_tensor(re, device=dev)
            self.desc[ri] = describe(P[ri], g[ri])
        self.fresh[active] = False
        wl_p, wo_p = self.net.waypoint(tok, gpt=g)
        rp = torch.rand(self.n, 2, device=dev, generator=self.gen) * torch.tensor([C * CELL, R * CELL], device=dev)
        wl_pb, _ = self.net.waypoint(tok, gpt=rp)
        wp = decode_wp((wl_p + GUIDE * (wl_p - wl_pb)).float(), wo_p.float())
        sl, bl = self.net.act(tok, wp)
        stick = torch.multinomial(torch.softmax(sl[:, 0].float() / TEMP, -1), 1, generator=self.gen)[:, 0].cpu().numpy()
        how = np.where(self.target >= 0, np.array(self.steer)[self.how], np.where(self.commit | (self.steer != ("motor",)), "servo_goal", "motor"))
        for name, aim in (("servo_wp", wp), ("servo_goal", g)):
            m = how == name
            if m.any():
                d = aim.float() - torch.as_tensor(feet, device=dev)
                sv = torch.where(d.norm(dim=-1) < 12, 12, (F.normalize(d, dim=-1) @ self.table.T).argmax(-1)).cpu().numpy()
                stick = np.where(m & vis, sv, stick)
        btn = (torch.rand(bl[:, 0].shape, device=dev, generator=self.gen) < torch.sigmoid(bl[:, 0].float())).cpu().numpy().astype(np.int64)
        self.moving = np.where(stick != 12, self.moving + 1, 0)
        since = tick - self.on
        look = self.do_scan & (self.on >= 0) & (since >= SCAN[0]) & (since < SCAN[0] + SCAN[1] * SCAN[2])
        stick[look] = 12
        btn[look] = 0
        btn[look, self.turn] = ((since[look] - SCAN[0]) % SCAN[2] == 0).astype(np.int64)
        roam = self.commit & (self.target < 0) & ~look
        btn[roam, self.hop] = (tick[roam] % HOP == 0).astype(np.int64)
        btn[self.held >= 3] = 0
        self.held = np.where(btn > 0, self.held + 1, 0)
        ptr = np.where(look, -3, np.where(self.target >= 0, self.ptr, np.where(self.commit, -2, -1)))
        return np.concatenate([stick[:, None], btn], 1), {"wp": wp.cpu().numpy(), "node": here, "target": self.target.copy(), "ptr": ptr, "goal": self.goal.copy(), "ctrl": self.ctrl.copy()}
