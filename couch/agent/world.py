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
    x, y = x.unflatten(-1, (k, -1)), y.unflatten(-1, (k, -1))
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
    def __init__(self, n, model, feet, pool, device="cuda", commit=4, hold=8):
        from collections import deque

        from couch.agent.spot import Spot

        self.n, self.dev, self.commit, self.hold = n, device, commit, hold
        self.m, self.feet = World.load(model, device), Spot(feet, device)
        self.pool = torch.as_tensor(pool, device=device).long()
        self.cands = chunks(self.pool)
        self.fh, self.ph = [deque(maxlen=HIST + 1) for _ in range(n)], [deque(maxlen=HIST) for _ in range(n)]
        self.aim, self.plan = [None] * n, [None] * n
        self.pos, self.left = np.zeros(n, int), np.zeros(n, int)
        self.plans, self.q = 0, []

    def set(self, i, z):
        self.aim[i], self.plan[i], self.left[i] = z, None, 0

    @torch.no_grad()
    def __call__(self, act, tok, patches, d, live):
        p, base, _ = self.feet(patches)
        fb = torch.cat([base, p[:, None]], 1).float().cpu().numpy()
        out = act.clone()
        for i in range(self.n):
            if d[i] or not live[i]:
                self.fh[i].clear(), self.ph[i].clear()
                self.plan[i], self.left[i] = None, 0
            if live[i]:
                self.fh[i].append(fb[i])
        run = [i for i in range(self.n) if self.aim[i] is not None and live[i] and len(self.fh[i]) == HIST + 1 and len(self.ph[i]) == HIST and self.left[i] <= 0]
        if run:
            obs = observe(tok[run], np.stack([np.stack(self.fh[i]) for i in run]), np.stack([np.stack(self.ph[i]) for i in run]))
            z, x = self.m.encode(*obs, hidden=True)
            R = len(self.cands)
            zp = self.m.step(z, self.cands.repeat(len(run), 1, 1), x)
            q = self.m.dist(zp, torch.stack([self.aim[i] for i in run]).repeat_interleave(R, 0)).view(len(run), R)
            best = q.argmin(1)
            now = self.m.dist(z, torch.stack([self.aim[i] for i in run])).cpu().numpy()
            for k, i in enumerate(run):
                plan = self.pool[best[k]].cpu().numpy()
                self.plan[i], self.pos[i] = plan, 0
                self.left[i] = self.hold if (plan[:self.commit, 1:4] > 0).any() else self.commit
                self.q.append((float(now[k]), float(q[k, best[k]])))
            self.plans += len(run)
        for i in range(self.n):
            if self.aim[i] is None:
                self.plan[i], self.left[i] = None, 0
            elif self.plan[i] is not None and self.left[i] > 0:
                out[i] = torch.as_tensor(self.plan[i][self.pos[i], :out.shape[1]], device=out.device, dtype=out.dtype)
                self.pos[i] += 1
                self.left[i] -= 1
        sent = out.cpu().numpy()
        for i in range(self.n):
            if live[i]:
                self.ph[i].append(sent[i])
        return out

    def stats(self):
        q, self.q = self.q, []
        return {"world_plans": len(q), "world_d_now": round(float(np.median([x[0] for x in q])), 1) if q else None, "world_d_next": round(float(np.median([x[1] for x in q])), 1) if q else None}
