import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

K, HIST, NB = 12, 4, 5
W, H = 320, 240


def pads(p):
    s = p[..., 0].astype(np.float32)
    return np.concatenate([np.stack([(s % 5 - 2) / 2, (s // 5 - 2) / 2], -1), p[..., 1:1 + NB].astype(np.float32)], -1)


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
