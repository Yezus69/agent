import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from couch.agent.forward import NB, pads

K, HIST = 12, 4
W, H = 320, 240


def features(tok, feet, pad):
    tok = torch.as_tensor(tok)
    T = len(tok) - HIST
    x = tok[HIST:].permute(0, 3, 1, 2).float()
    pooled = F.avg_pool2d(x, 2, 2, ceil_mode=True).half()
    f = np.asarray(feet, np.float32)
    rr = np.clip(f[HIST:, 1] // 16, 0, 14).astype(int)
    cc = np.clip(f[HIST:, 0] // 16, 0, 19).astype(int)
    g = F.pad(tok[HIST:], (0, 0, 2, 2, 2, 2))
    j = torch.arange(5)
    win = g[torch.arange(T)[:, None, None], torch.as_tensor(rr)[:, None, None] + j[None, :, None], torch.as_tensor(cc)[:, None, None] + j[None, None, :]].reshape(T, -1).half()
    cur = f[HIST:, :2]
    disp = np.concatenate([(cur - f[HIST - j_:len(f) - j_, :2]) / 20 for j_ in (1, 2, 3)], 1)
    p = pads(np.asarray(pad))
    past = np.concatenate([p[HIST - j_:len(p) - j_] for j_ in range(HIST, 0, -1)], 1)
    misc = np.concatenate([cur / [W, H], f[HIST:, 2:3], disp, past], 1).astype(np.float32)
    return pooled, win, torch.as_tensor(misc)


def iqe(x, y, k):
    x, y = torch.broadcast_tensors(x.unflatten(-1, (k, -1)), y.unflatten(-1, (k, -1)))
    lo, order = x.sort(-1)
    hi = torch.maximum(x, y).gather(-1, order)
    run = hi.cummax(-1).values
    prev = torch.cat([torch.full_like(run[..., :1], -1e9), run[..., :-1]], -1)
    return (hi - torch.maximum(lo, prev)).clamp(min=0).sum(-1)


class World(nn.Module):
    def __init__(self, h=512, k=32, m=16, scale=10.0):
        super().__init__()
        self.cfg = {"h": h, "k": k, "m": m, "scale": scale}
        z = k * m
        self.conv = nn.Sequential(nn.Conv2d(32, 64, 3, 1, 1), nn.GELU(), nn.Conv2d(64, 128, 3, 2, 1), nn.GELU(), nn.Conv2d(128, 128, 3, 2, 1), nn.GELU(), nn.Flatten(), nn.Linear(128 * 2 * 3, h))
        self.win = nn.Sequential(nn.Linear(800, 256), nn.GELU())
        self.misc = nn.Sequential(nn.Linear(9 + HIST * (2 + NB), 64), nn.GELU())
        self.mix = nn.Sequential(nn.LayerNorm(h + 320), nn.Linear(h + 320, h), nn.GELU(), nn.Linear(h, z))
        self.inp, self.h0 = nn.Linear(2 + NB, 64), nn.Linear(z + h, h)
        self.gru = nn.GRU(64, h, batch_first=True)
        self.out = nn.Sequential(nn.Linear(h + z, h), nn.GELU(), nn.Linear(h, z))
        self.alpha = nn.Parameter(torch.zeros(()))

    def encode(self, pooled, win, misc, hidden=False):
        x = self.mix[2](self.mix[1](self.mix[0](torch.cat([self.conv(pooled.float()), self.win(win.float()), self.misc(misc)], -1))))
        z = self.mix[3](x)
        return (z, x) if hidden else z

    def step(self, z, chunk, x):
        r = chunk.shape[0] // z.shape[0]
        z, x = z.repeat_interleave(r, 0), x.repeat_interleave(r, 0)
        y, _ = self.gru(self.inp(chunk), self.h0(torch.cat([z, x], -1))[None].contiguous())
        return z + self.out(torch.cat([y[:, -1], z], -1))

    def dist(self, x, y):
        d = iqe(x, y, self.cfg["k"])
        a = torch.sigmoid(self.alpha)
        return self.cfg["scale"] * (a * d.amax(-1) + (1 - a) * d.mean(-1))

    def save(self, path, **extra):
        torch.save({"cfg": self.cfg, "net": self.state_dict(), **extra}, path)

    @classmethod
    def load(cls, path, device="cuda"):
        c = torch.load(path, map_location="cpu", weights_only=False)
        m = cls(**c["cfg"])
        own = m.state_dict()
        m.load_state_dict({k: v for k, v in c["net"].items() if k in own and own[k].shape == v.shape}, strict=False)
        return m.to(device).eval()


class Critic(nn.Module):
    def __init__(self, z=512, h=512, g=512, gview=False):
        super().__init__()
        self.cfg = {"z": z, "h": h, "g": g, "gview": gview}
        self.ctx = nn.Sequential(nn.Linear(3 * z + h * (1 + gview), g), nn.GELU(), nn.Linear(g, g))
        self.inp, self.gru = nn.Linear(2 + NB, 64), nn.GRU(64, g, batch_first=True)
        self.head = nn.Sequential(nn.Linear(2 * g, g), nn.GELU(), nn.Linear(g, 1))

    def forward(self, z, x, zg, chunk, xg=None):
        c = self.ctx(torch.cat([z, zg, zg - z, x] + ([xg] if self.cfg["gview"] else []), -1))
        r = chunk.shape[0] // c.shape[0]
        c = c.repeat_interleave(r, 0)
        y, _ = self.gru(self.inp(chunk), c[None].contiguous())
        return self.head(torch.cat([y[:, -1], c], -1))[:, 0]

    def save(self, path, **extra):
        torch.save({"cfg": self.cfg, "net": self.state_dict(), **extra}, path)

    @classmethod
    def load(cls, path, device="cuda"):
        c = torch.load(path, map_location="cpu", weights_only=False)
        m = cls(**c["cfg"])
        m.load_state_dict(c["net"])
        return m.to(device).eval()


class Guide(nn.Module):
    def __init__(self, z=512, hid=1024, k=K, nb=NB):
        super().__init__()
        self.cfg = {"z": z, "hid": hid, "k": k, "nb": nb}
        self.net = nn.Sequential(nn.Linear(3 * z + 2 * 512 + 9 + HIST * (2 + NB), hid), nn.GELU(), nn.Linear(hid, hid), nn.GELU(), nn.Linear(hid, hid), nn.GELU())
        self.stick, self.btn = nn.Linear(hid, k * 25), nn.Linear(hid, k * nb)

    def forward(self, z, zg, x, xg, misc):
        x = self.net(torch.cat([z, zg, zg - z, x, xg, misc], -1))
        return self.stick(x).view(-1, self.cfg["k"], 25), self.btn(x).view(-1, self.cfg["k"], self.cfg["nb"])

    def plan(self, z, zg, x, xg, misc):
        s, b = self(z, zg, x, xg, misc)
        return torch.cat([s.argmax(-1, keepdim=True), (b > 0).long()], -1)

    def save(self, path, **extra):
        torch.save({"cfg": self.cfg, "net": self.state_dict(), **extra}, path)

    @classmethod
    def load(cls, path, device="cuda"):
        c = torch.load(path, map_location="cpu", weights_only=False)
        m = cls(**c["cfg"])
        m.load_state_dict(c["net"])
        return m.to(device).eval()


XY = torch.tensor([[(c % 5 - 2) / 2, (c // 5 - 2) / 2] for c in range(25)])


def chunks(p):
    p = torch.as_tensor(p)
    return torch.cat([XY.to(p.device)[p[..., 0].long()], p[..., 1:].float()], -1)


def observe(tok, fh, ph):
    B = len(tok)
    x = tok.float()
    pooled = F.avg_pool2d(x.permute(0, 3, 1, 2), 2, 2, ceil_mode=True).half()
    cur = fh[:, -1, :2]
    rr = torch.as_tensor(np.clip(cur[:, 1] // 16, 0, 14).astype(int), device=tok.device)
    cc = torch.as_tensor(np.clip(cur[:, 0] // 16, 0, 19).astype(int), device=tok.device)
    j = torch.arange(5, device=tok.device)
    win = F.pad(x, (0, 0, 2, 2, 2, 2))[torch.arange(B, device=tok.device)[:, None, None], rr[:, None, None] + j[None, :, None], cc[:, None, None] + j[None, None, :]].reshape(B, -1).half()
    disp = np.concatenate([(cur - fh[:, -1 - k, :2]) / 20 for k in (1, 2, 3)], 1)
    misc = np.concatenate([cur / [W, H], fh[:, -1, 2:3], disp, pads(ph).reshape(B, -1)], 1).astype(np.float32)
    return pooled, win, torch.as_tensor(misc, device=tok.device)


class Return:
    def __init__(self, n, model, feet, pool, device="cuda", commit=4, hold=8, critic=None, cells=None, hop=(2.0, 10.0), record=None, horizon=1):
        from collections import deque

        from couch.agent.spot import Spot

        self.n, self.dev, self.commit, self.hold = n, device, commit, hold
        self.ms = [World.load(x, device) for x in str(model).split(",")]
        self.m, self.feet = self.ms[0], Spot(feet, device)
        self.critic = Critic.load(critic, device) if critic else None
        self.cells, self.hop = cells, hop
        self.pool = torch.as_tensor(pool, device=device).long()
        self.cands, self.horizon = chunks(self.pool), horizon
        self.fh, self.ph = [deque(maxlen=HIST + 1) for _ in range(n)], [deque(maxlen=HIST) for _ in range(n)]
        self.aim, self.aimx, self.plan = [None] * n, [None] * n, [None] * n
        self.pos, self.left = np.zeros(n, int), np.zeros(n, int)
        self.plans, self.q = 0, []
        self.z, self.ready, self.wander = torch.zeros(n, self.m.cfg["k"] * self.m.cfg["m"], device=device), np.zeros(n, bool), np.zeros(n, bool)
        self.oracle = np.full(n, -1)
        self.record, self.tick, self.ep, self.buf = record, np.full(n, -1), np.zeros(n, int), [[] for _ in range(n)]
        if record:
            __import__("pathlib").Path(record).mkdir(parents=True, exist_ok=True)
        self.rng = np.random.default_rng(17)

    def set(self, i, z, x=None):
        self.aim[i], self.aimx[i], self.plan[i], self.left[i] = z, x, None, 0

    def via(self, z, zg):
        if self.cells is None:
            return zg
        lo, hi = self.hop
        dz = self.m.dist(z[:, None], self.cells[None])
        dg = self.m.dist(self.cells[None], zg[:, None])
        direct = self.m.dist(z, zg)
        cost = torch.where((dz >= lo) & (dz <= hi) & (dg < direct[:, None] - lo), dz + dg, torch.full_like(dz, float("inf")))
        best, k = cost.min(1)
        use = torch.isfinite(best) & (direct > hi)
        return torch.where(use[:, None], self.cells[k], zg)

    def flush(self, i):
        b, self.buf[i] = self.buf[i], []
        if len(b) > HIST + K + 4:
            cols = list(zip(*b))
            np.savez(f"{self.record}/e{i:02d}_{self.ep[i]:05d}.npz", tick=np.array(cols[0]), pooled=np.stack(cols[1]), win=np.stack(cols[2]), misc=np.stack(cols[3]), pad=np.stack(cols[4]).astype(np.int8), dark=np.array(cols[5], np.float32))
        self.ep[i] += 1

    @torch.no_grad()
    def __call__(self, act, tok, patches, d, live, frames=None):
        self.frames = frames
        if self.record:
            for i in np.flatnonzero(d):
                self.flush(i)
            self.tick = np.where(d, 0, self.tick + 1)
        p, base, _ = self.feet(patches)
        fb = torch.cat([base, p[:, None]], 1).float().cpu().numpy()
        out = act.clone()
        for i in range(self.n):
            if d[i] or not live[i]:
                self.fh[i].clear(), self.ph[i].clear()
                self.plan[i], self.left[i] = None, 0
            if live[i]:
                self.fh[i].append(fb[i])
        self.ready = np.array([bool(live[i]) and len(self.fh[i]) == HIST + 1 and len(self.ph[i]) == HIST for i in range(self.n)])
        allr = np.flatnonzero(self.ready)
        run = [i for i in allr if self.aim[i] is not None and self.left[i] <= 0]
        if len(allr):
            obs = observe(tok[allr], np.stack([np.stack(self.fh[i]) for i in allr]), np.stack([np.stack(self.ph[i]) for i in allr]))
            za, xa = self.m.encode(*obs, hidden=True)
            self.z[torch.as_tensor(allr, device=self.dev)] = za
            if self.record and frames is not None:
                ob = [o.cpu().numpy() for o in obs]
                for j, i in enumerate(allr):
                    self.buf[i].append((int(self.tick[i]), ob[0][j], ob[1][j], ob[2][j], None, float(frames[i][::8, ::8].mean())))
        for i in range(self.n):
            if self.wander[i] and self.aim[i] is None and self.left[i] <= 0 and live[i]:
                self.plan[i], self.pos[i], self.left[i] = self.pool[int(self.rng.integers(len(self.pool)))].cpu().numpy(), 0, K
        if run:
            sel = torch.as_tensor([int(np.flatnonzero(allr == i)[0]) for i in run], device=self.dev)
            z, x = za[sel], xa[sel]
            R = len(self.cands)
            zg = self.via(z, torch.stack([self.aim[i] for i in run]))
            if self.critic is not None:
                xg = torch.stack([self.aimx[i] for i in run]) if self.critic.cfg.get("gview") else None
                q = -self.critic(z, x, zg, self.cands[:, :K].repeat(len(run), 1, 1), xg).view(len(run), R)
            else:
                q = 0
                for m in self.ms:
                    zp = m.step(z, self.cands[:, :K].repeat(len(run), 1, 1), x)
                    xr = x.repeat_interleave(R, 0)
                    for h in range(1, self.horizon):
                        zp = m.step(zp, self.cands[:, h * K:(h + 1) * K].repeat(len(run), 1, 1), xr)
                    q = q + m.dist(zp, zg.repeat_interleave(R, 0))
                q = (q / len(self.ms)).view(len(run), R)
            best = q.argmin(1)
            now = self.m.dist(z, torch.stack([self.aim[i] for i in run])).cpu().numpy()
            for k, i in enumerate(run):
                plan = self.pool[best[k]].cpu().numpy()
                self.plan[i], self.pos[i] = plan, 0
                self.left[i] = self.hold if (plan[:self.commit, 1:4] > 0).any() else self.commit
                self.q.append((float(now[k]), float(q[k, best[k]])))
            self.plans += len(run)
        for i in range(self.n):
            if self.aim[i] is None and not self.wander[i]:
                self.plan[i], self.left[i] = None, 0
            elif self.plan[i] is not None and self.left[i] > 0:
                out[i] = torch.as_tensor(self.plan[i][self.pos[i], :out.shape[1]], device=out.device, dtype=out.dtype)
                self.pos[i] += 1
                self.left[i] -= 1
        for i in np.flatnonzero(self.oracle >= 0):
            out[i] = 0
            out[i, 0] = int(self.oracle[i])
        sent = out.cpu().numpy()
        for i in range(self.n):
            if live[i]:
                self.ph[i].append(sent[i])
            if self.record and self.buf[i] and self.buf[i][-1][4] is None:
                self.buf[i][-1] = self.buf[i][-1][:4] + (sent[i].copy(),) + self.buf[i][-1][5:]
        return out

    def stats(self):
        q, self.q = self.q, []
        return {"world_plans": len(q), "world_d_now": round(float(np.median([x[0] for x in q])), 1) if q else None, "world_d_next": round(float(np.median([x[1] for x in q])), 1) if q else None}


def sym(m, a, b):
    return torch.maximum(m.dist(a[:, None], b[None]), m.dist(b[None], a[:, None]))


def cover(m, Z, r, bs=4096, cap=50000):
    C, n = Z[:1].clone(), [0]
    for s in range(0, len(Z), bs):
        z = Z[s:s + bs]
        d = torch.cat([sym(m, z, C[c:c + 1024]) for c in range(0, len(C), 1024)], 1)
        best, k = d.min(1)
        new = []
        for i in torch.nonzero(best > r).flatten().tolist():
            if new and float(sym(m, z[i:i + 1], torch.stack(new)).min()) <= r:
                continue
            new.append(z[i])
        if new and len(C) < cap:
            C = torch.cat([C, torch.stack(new)])
        n += [0] * (len(C) - len(n))
        for kk in k[best <= r].tolist():
            n[kk] += 1
    return C, torch.as_tensor(n, dtype=torch.float32, device=Z.device)


ASK = ("{brief}\n\nYou are System 2 of this agent. Image 1 is what the agent sees now. Images 2-{last} are places it has already been "
       "and can walk back to by itself. Which ONE of those places should it go back to now to make the most progress on the objective in the "
       "brief? Reply only JSON: {{\"pick\": <image number 2-{last}>, \"why\": \"<at most 12 words>\"}}")


class Frontier:
    def __init__(self, n, ret, cells, visits, r=3.0, hit=2.0, go=300, explore=100, near=40.0, alpha=1.0, seed=0, log=None, s2=None, brief="", k=6, wait=150):
        self.n, self.ret, self.C, self.v = n, ret, cells, visits
        self.r, self.hit, self.go, self.explore, self.near, self.alpha, self.log = r, hit, go, explore, near, alpha, log
        self.rng = np.random.default_rng([seed, 31])
        self.phase, self.goal, self.t = ["idle"] * n, np.full(n, -1), np.zeros(n, int)
        self.born, self.window = 0, []
        self.s2, self.brief, self.k, self.wait = s2, brief, k, wait
        self.thumb, self.ask, self.cands, self.asked = {}, [None] * n, [None] * n, 0

    def question(self, i, z):
        d = sym(self.ret.m, z[None], self.C)[0]
        ok = [int(c) for c in torch.nonzero((d > 2 * self.r) & (d < self.near)).flatten().tolist() if int(c) in self.thumb]
        if len(ok) < 2 or self.ret.frames is None:
            return False
        w = 1.0 / np.sqrt(self.v[ok].cpu().numpy() + 1)
        pick = self.rng.choice(ok, min(self.k, len(ok)), replace=False, p=w / w.sum())
        self.cands[i] = [int(c) for c in pick]
        frames = [np.ascontiguousarray(self.ret.frames[i])] + [self.thumb[c] for c in self.cands[i]]
        self.ask[i] = self.s2.ask(ASK.format(brief=self.brief, last=len(frames)), frames, key=f"frontier{i}", scale=1)
        self.asked += 1
        return True

    def pick(self, z):
        d = sym(self.ret.m, z[None], self.C)[0]
        ok = torch.nonzero((d > 2 * self.r) & (d < self.near)).flatten()
        if not len(ok):
            return -1
        w = (1.0 / (self.v[ok] + 1).sqrt()) ** self.alpha
        return int(ok[torch.multinomial(w / w.sum(), 1)])

    def __call__(self, d, live):
        z, ready = self.ret.z, self.ret.ready
        run = [i for i in range(self.n) if ready[i] and live[i]]
        if run:
            zz = z[run]
            dist = torch.cat([sym(self.ret.m, zz, self.C[c:c + 4096]) for c in range(0, len(self.C), 4096)], 1)
            best, k = dist.min(1)
            for j, i in enumerate(run):
                if float(best[j]) > self.r:
                    self.C = torch.cat([self.C, zz[j:j + 1]])
                    self.v = torch.cat([self.v, torch.ones(1, device=self.v.device)])
                    self.born += 1
                    if self.s2 is not None and self.ret.frames is not None:
                        self.thumb[len(self.C) - 1] = np.ascontiguousarray(self.ret.frames[i]).copy()
                else:
                    self.v[k[j]] += 1
        for i in range(self.n):
            if d[i] or not live[i]:
                if self.phase[i] == "go":
                    self.end(i, "reset")
                self.ask[i] = None
                self.phase[i], self.t[i] = "idle", 0
                self.ret.set(i, None)
                self.ret.wander[i] = False
                continue
            self.t[i] += 1
            if self.phase[i] == "go":
                near = float(sym(self.ret.m, z[i:i + 1], self.C[self.goal[i]:self.goal[i] + 1])) if ready[i] else 1e9
                if near < self.hit or self.t[i] >= self.go:
                    self.end(i, "hit" if near < self.hit else "timeout")
                    self.phase[i], self.t[i] = "explore", 0
                    self.ret.set(i, None)
                    self.ret.wander[i] = True
            elif self.phase[i] == "explore" and self.t[i] >= self.explore:
                self.phase[i], self.t[i] = "idle", 0
                self.ret.wander[i] = False
            elif self.phase[i] == "idle" and ready[i]:
                if self.s2 is not None and self.question(i, z[i]):
                    self.phase[i], self.t[i] = "ask", 0
                    self.ret.wander[i] = True
                    continue
                g = self.pick(z[i])
                if g >= 0:
                    self.phase[i], self.goal[i], self.t[i] = "go", g, 0
                    self.ret.set(i, self.C[g])
            elif self.phase[i] == "ask" and (self.ask[i].done() or self.t[i] >= self.wait):
                ans = self.ask[i].result() if self.ask[i].done() else None
                n = ans.get("pick") if isinstance(ans, dict) else None
                g = self.cands[i][n - 2] if isinstance(n, int) and 2 <= n < 2 + len(self.cands[i]) else self.pick(z[i])
                self.ret.wander[i] = False
                if g >= 0:
                    self.phase[i], self.goal[i], self.t[i] = "go", g, 0
                    self.ret.set(i, self.C[g])
                else:
                    self.phase[i], self.t[i] = "idle", 0

    def end(self, i, how):
        row = {"env": int(i), "cell": int(self.goal[i]), "ticks": int(self.t[i]), "end": how, "cells": int(len(self.C))}
        self.window.append(row)
        if self.log:
            with open(self.log, "a") as f:
                f.write(__import__("json").dumps(row) + "\n")

    def stats(self):
        w, self.window, b, self.born = self.window, [], self.born, 0
        a, self.asked = self.asked, 0
        return {"frontier_goes": len(w), "frontier_hits": sum(r["end"] == "hit" for r in w), "cells": int(len(self.C)), "new_cells": b, "s2_asks": a}
