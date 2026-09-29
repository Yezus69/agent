from collections import deque
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch

from couch.agent.forward import Forward, flow_at, pads, programs, window
from couch.agent.hindsight import BLK, H, W

VERB = {"go": 0, "jump": 1, "pound": 2, "touch": 3}


def blocks(a, b, dis):
    fl = dis.calc(a, b, None)
    return np.median(fl.reshape(H // BLK, BLK, W // BLK, BLK, 2).transpose(0, 2, 1, 3, 4).reshape(H // BLK, W // BLK, -1, 2), 2)


def timings(progs, kinds, start, lock, a, z, zs):
    extra = []
    for j in np.flatnonzero(kinds == "pound"):
        s = int(np.argmax(progs[j, :, 1 + a] > 0))
        for dz in zs:
            if dz != 6 and s + dz < progs.shape[1]:
                q = progs[j].copy()
                q[:, 1 + z] = 0
                q[s + dz, 1 + z] = 1
                extra.append((q, j))
    if not extra:
        return progs, kinds, start, lock
    idx = np.array([j for _, j in extra])
    return np.concatenate([progs, np.stack([q for q, _ in extra])]), np.concatenate([kinds, kinds[idx]]), np.concatenate([start, start[idx]]), np.concatenate([lock, lock[idx]])


class Sense:
    def __init__(self, n, path, device="cuda", workers=8, seed=0):
        self.n, self.dev = n, device
        self.rng = np.random.default_rng([seed, 17])
        self.net = Forward.load(path, device)
        self.k = self.net.k
        self.dis = [cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST) for _ in range(n)]
        self.gray, self.back = [None] * n, [deque(maxlen=3) for _ in range(n)]
        self.feet, self.pads = [deque(maxlen=4) for _ in range(n)], [deque(maxlen=4) for _ in range(n)]
        self.plan, self.left, self.pos = [None] * n, np.zeros(n, int), np.zeros(n, int)
        self.pool = ThreadPoolExecutor(workers)
        self.used, self.window = np.zeros(n, bool), []
        self.aim, self.head = [None] * n, np.zeros(n, int)

    def observe(self, frames, fu, fv, seen, pad, d, live=None):
        live = np.ones(self.n, bool) if live is None else live
        gray = [cv2.cvtColor(np.ascontiguousarray(f), cv2.COLOR_RGB2GRAY) if live[i] else None for i, f in enumerate(frames)]
        prev = self.gray
        bl = list(self.pool.map(lambda i: blocks(gray[i], prev[i], self.dis[i]) if gray[i] is not None and prev[i] is not None and not d[i] else None, range(self.n)))
        for i in range(self.n):
            if d[i] or not live[i]:
                self.back[i].clear(), self.feet[i].clear(), self.pads[i].clear()
                self.plan[i], self.left[i], self.aim[i] = None, 0, None
            if bl[i] is not None:
                self.back[i].append(bl[i])
            self.feet[i].append(np.array([fu[i], fv[i], float(seen[i])]))
            self.pads[i].append(pad[i].copy())
        self.gray = gray

    def ready(self, i):
        return len(self.back[i]) == 3 and len(self.feet[i]) == 4 and all(f[2] >= 0.5 for f in self.feet[i]) and len(self.pads[i]) == 4

    def context(self, i, tok):
        fs = list(self.feet[i])
        f = fs[-1][:2]
        pooled = tok.reshape(3, 5, 4, 5, 32).mean((1, 3)).reshape(-1)
        disp = np.concatenate([(f - fs[-1 - j][:2]) / 20 for j in (1, 2, 3)])
        bk = list(self.back[i])
        ground = np.concatenate([flow_at(bk[-j], f, [f]) / 20 for j in (1, 2, 3)])
        return np.concatenate([window(tok, f[0], f[1], 2), pooled, f / [W, H], [fs[-1][2]], disp, ground, pads(np.stack(list(self.pads[i]))).reshape(-1)]).astype(np.float32)

    def query(self, tk, run, pts):
        Q = np.stack([np.concatenate([window(t, pts[i][0], pts[i][1], 1), (pts[i] - self.feet[i][-1][:2]) / 100, pts[i] / [W, H]]) for i, t in zip(run, tk)]).astype(np.float32)
        Q0 = np.stack([pts[i] - self.feet[i][-1][:2] for i in run]).astype(np.float32)
        return torch.as_tensor(Q, device=self.dev), torch.as_tensor(Q0, device=self.dev)

    def emit(self, out, todo):
        for i in todo:
            if self.plan[i] is None:
                continue
            step = self.plan[i][min(self.pos[i], len(self.plan[i]) - 1)]
            out[i] = torch.as_tensor(step[: out.shape[1]], device=out.device, dtype=out.dtype)
            self.pos[i] += 1
            self.left[i] -= 1
            self.used[i] = True
        return out, self.used.copy()


class Act(Sense):
    def __init__(self, n, path, actor, buttons, device="cuda", workers=8, seed=0, near=40.0, lock=12, sample=False):
        super().__init__(n, path, device, workers, seed)
        from couch.agent.actor import VERBS, Actor
        self.actor, self.verbs, self.near, self.lock = Actor.load(actor, device), VERBS, near, lock
        self.sample = np.full(n, bool(sample)) if isinstance(sample, bool) else np.asarray(sample, bool)
        self.gen = torch.Generator(device).manual_seed(seed)
        self.cols = [0] + [1 + buttons.index(b) for b in ("A", "B", "Z")]
        self.a, self.z = 1 + buttons.index("A"), 1 + buttons.index("Z")
        self.nb, self.locks, self.plans = len(buttons), 0, 0

    @torch.no_grad()
    def __call__(self, act, tok, goals, verbs, ground=None):
        out = act.clone()
        self.used[:] = False
        for i in range(self.n):
            if goals[i] is None and self.left[i] <= 1:
                self.plan[i], self.left[i] = None, 0
        todo = [i for i in range(self.n) if (goals[i] is not None and self.ready(i)) or (self.plan[i] is not None and self.left[i] > 0)]
        run = [i for i in todo if goals[i] is not None and not (self.plan[i] is not None and self.left[i] > 0)]
        if run:
            tk = tok[run].float().cpu().numpy()
            pts = list(goals)
            for i in run:
                g = ground[i] if ground is not None and ground[i] is not None else goals[i]
                d = g - self.feet[i][-1][:2]
                pts[i] = g if np.hypot(d[0], 2.0 * d[1]) > self.near else goals[i]
            C = torch.as_tensor(np.stack([self.context(i, t) for i, t in zip(run, tk)]), device=self.dev)
            Q, Q0 = self.query(tk, run, pts)
            v = torch.as_tensor([self.verbs.index(verbs[i]) if verbs[i] in self.verbs else 1 for i in run], device=self.dev)
            hc, vv = self.net.encode(C, Q), torch.nn.functional.one_hot(v, len(self.verbs)).float()
            plan = self.actor.plan(hc, Q0, vv).cpu().numpy()
            if self.sample[run].any():
                plan[self.sample[run]] = self.actor.plan(hc, Q0, vv, True, self.gen).cpu().numpy()[self.sample[run]]
            for j, i in enumerate(run):
                p = np.zeros((plan.shape[1], 1 + self.nb), np.int64)
                p[:, self.cols] = plan[j]
                held = np.concatenate([self.pads[i][-1][None, [self.a, self.z]], p[:-1][:, [self.a, self.z]]])
                press = np.flatnonzero(((p[:, [self.a, self.z]] > 0) & (held == 0)).any(1))
                self.plan[i], self.pos[i], self.left[i] = p, 0, int(press[0]) + self.lock if len(press) else 1
                self.locks += int(len(press) > 0)
                self.plans += 1
        return self.emit(out, todo)

    def stats(self):
        p, l, self.plans, self.locks = self.plans, self.locks, 0, 0
        return {"plans": p, "locks": l}


class Planner(Sense):
    def __init__(self, n, path, buttons, device="cuda", depth=2.0, workers=8, land=12.0, explore=0.0, near=40.0, seed=0, zs=(6,), p=0.5, thompson=False):
        super().__init__(n, path, device, workers, seed)
        self.depth, self.land, self.explore, self.near, self.thompson = depth, land, explore, near, thompson
        self.tried = 0
        self.ev = self.net.cfg.get("heads", 0) > 0
        if self.ev:
            self.land = -float(np.log(p / (1 - p)))
        a, z = buttons.index("A"), buttons.index("Z")
        self.progs, self.kinds, start, self.lock = timings(*programs(self.k, len(buttons), a, z), a, z, zs)
        P = torch.as_tensor(np.stack([pads(p) for p in self.progs]), device=device, dtype=torch.float32)
        t = np.arange(self.k)[None]
        press = np.argmax(self.progs[:, :, 1 + a] > 0, 1)
        air = (t >= press[:, None]) & (t < np.where(start > press, start, press + 12)[:, None])
        late = torch.as_tensor(t < start[:, None], device=device)
        airborne = torch.as_tensor(np.where((self.kinds == "jump")[:, None], ~air, t < start[:, None]), device=device)
        self.early = torch.as_tensor(press <= 12, device=device)
        self.cands = {}
        for v in VERB:
            act = "jump" if v == "touch" else v
            idx = np.flatnonzero((self.kinds == "go") | (self.kinds == act) | ((v == "go") & (self.lock > 1)))
            kinds = np.where(self.kinds[idx] == act, v, self.kinds[idx])
            self.cands[v] = (idx, P[idx], (airborne if v == "touch" else late)[idx], kinds, self.lock[idx] > 1, self.early[idx])

    def score(self, C, Q, P, Q0, late, nc, k=None, early=None, heads=None):
        out = self.net(C, Q, P.repeat(len(C), 1, 1), Q0, ev=k is not None)
        pred, e = out if k is not None else (out, None)
        d = torch.hypot(pred[..., 0], self.depth * pred[..., 1]).view(len(C), nc, self.k).masked_fill(late, float("inf")).min(-1).values.cpu().numpy()
        if e is None:
            return d, None
        e = e[..., k].view(len(e), len(C), nc)
        e = e[torch.as_tensor(heads, device=e.device), torch.arange(len(C), device=e.device)] if self.thompson else e.mean(0)
        return d, -e.masked_fill(~early, -1e4).cpu().numpy()

    @torch.no_grad()
    def __call__(self, act, tok, goals, verbs, ground=None):
        out = act.clone()
        self.used[:] = False
        for i in range(self.n):
            if goals[i] is None and self.left[i] <= 1:
                self.plan[i], self.left[i] = None, 0
        todo = [i for i in range(self.n) if (goals[i] is not None and self.ready(i)) or (self.plan[i] is not None and self.left[i] > 0)]
        run = [i for i in todo if goals[i] is not None and not (self.plan[i] is not None and self.left[i] > 0)]
        if run:
            tk = tok[run].float().cpu().numpy()
            C = torch.as_tensor(np.stack([self.context(i, t) for i, t in zip(run, tk)]), device=self.dev)
            Q, Q0 = self.query(tk, run, goals)
            flat = ground is None or all(ground[i] is None or np.array_equal(ground[i], goals[i]) for i in run)
            Qg, Q0g = (Q, Q0) if flat else self.query(tk, run, [goals[i] if ground[i] is None else ground[i] for i in range(self.n)])
            for v in sorted({verbs[i] for i in run}):
                js = [j for j, i in enumerate(run) if verbs[i] == v]
                idx, P, late, kinds, now, early = self.cands[v]
                for j in js:
                    i = run[j]
                    if self.aim[i] is None or np.hypot(*(goals[i] - self.aim[i])) > 40:
                        self.aim[i], self.head[i] = goals[i].copy(), self.rng.integers(self.net.cfg.get("heads", 0) or 1)
                dist, cost = self.score(C[js], Q[js], P, Q0[js], late, len(idx), (1 if v == "touch" else 0) if self.ev and v != "go" else None, early, self.head[[run[j] for j in js]])
                walk = dist if flat or v == "go" else self.score(C[js], Qg[js], P, Q0g[js], late, len(idx))[0]
                score = dist if cost is None else cost
                for s, g, j in zip(score, walk, js):
                    if v == "go":
                        b = int(s.argmin())
                    else:
                        sn, sa, sw = np.where((kinds == v) & now, s, np.inf), np.where(kinds == v, s, np.inf), np.where(kinds == "go", g, np.inf)
                        b = int(sn.argmin()) if sn.min() < self.land else int(sa.argmin()) if sa.min() < self.land else int(sw.argmin())
                    i = run[j]
                    if v != "go" and self.explore and sn.min() >= self.land:
                        gp = goals[i] if ground is None or ground[i] is None else ground[i]
                        d = gp - self.feet[i][-1][:2]
                        if np.hypot(d[0], self.depth * d[1]) < self.near and self.rng.random() < self.explore:
                            b = int(self.rng.choice(np.argsort(sn)[:4]))
                            self.tried += 1
                    self.plan[i], self.left[i], self.pos[i] = self.progs[idx[b]], self.lock[idx[b]], 0
                    self.window.append((v, kinds[b], float(s[b])))
        return self.emit(out, todo)

    def stats(self):
        w, self.window = self.window, []
        return {"plans": len(w), "plan_score_med": round(float(np.median([x[2] for x in w])), 1) if w else None, "acts_tried": self.tried}
