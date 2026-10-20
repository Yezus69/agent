import torch
import torch.nn as nn
import torch.nn.functional as F

import numpy as np

from couch.agent.chain import CEIL, FLOOR
from couch.agent.motor import Res, heat, tokmap

HIT, DEATH, WET, FADE, EXIT, ENTRY, ARRIVE = 1, 2, 4, 8, 16, 32, 64


def conv(i, o, s=1):
    return nn.Sequential(nn.Conv2d(i, o, 3, s, 1), nn.GroupNorm(8, o), nn.GELU())


class Hurt(nn.Module):
    def __init__(self, w=128, heads=4, classes=8):
        super().__init__()
        self.body = nn.Sequential(conv(5, 32, 2), conv(32, 48, 2), conv(48, 64), conv(64, 96, 2), conv(96, 96), conv(96, w, 2), conv(w, w))
        self.att = nn.Conv2d(w, heads, 1)
        self.state = nn.Sequential(nn.Linear(w * (heads + 1), 256), nn.GELU(), nn.Dropout(0.2), nn.Linear(256, classes))
        self.pair = nn.Sequential(nn.Linear(3 * w * (heads + 1), 256), nn.GELU(), nn.Dropout(0.2), nn.Linear(256, 2))
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, 240), torch.linspace(-1, 1, 320), indexing="ij")
        self.register_buffer("pos", torch.stack([xx, yy])[None])
        self.register_buffer("wetok", torch.ones(()))

    def feat(self, img):
        x = img.permute(0, 3, 1, 2).float() / 127.5 - 1
        h = self.body(torch.cat([x, self.pos.expand(len(x), -1, -1, -1)], 1))
        a = self.att(h).flatten(2).softmax(-1)
        return torch.cat([h.mean((2, 3)), (h.flatten(2)[:, None] * a[:, :, None]).sum(-1).flatten(1)], 1)

    def pairlogit(self, fa, fb):
        return self.pair(torch.cat([fa, fb, fb - fa], 1))

    @torch.no_grad()
    def drop(self, fa, fb):
        return torch.sigmoid(self.pairlogit(fa, fb)[:, 0])


class Danger(nn.Module):
    def __init__(self, k=64, w=96, ks=(5, 10, 20)):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(3 * k + 5, w, 1), Res(w, 1), Res(w, 2), Res(w, 4), Res(w, 1), nn.Conv2d(w, len(ks), 1))
        self.register_buffer("pos", torch.stack(torch.meshgrid(torch.linspace(-1, 1, 15), torch.linspace(-1, 1, 20), indexing="ij"))[None])
        self.register_buffer("bias", torch.zeros(len(ks)))

    @torch.no_grad()
    def forward(self, tok3, foot3):
        x = torch.cat([tokmap(tok3), heat(foot3), self.pos.expand(len(tok3), -1, -1, -1)], 1)
        return torch.sigmoid((self.net(x) + self.bias[None, :, None, None]).mean((2, 3)))


class Sense:
    def __init__(self, hurt, danger, n, dev, gap=8, back=30):
        self.hurt, self.danger, self.gap, self.back = hurt, danger, gap, back
        self.bands = hurt.state[-1].out_features == 8
        self.ring, self.t = None, 0
        self.p, self.risk, self.calm, self.hits = torch.zeros(n, device=dev), torch.zeros(n, 3, device=dev), torch.full((n,), 99, device=dev), 0
        self.meter = np.full(n, 255, np.uint8)
        self.lowt, self.wett, self.onset = np.full(n, -10 ** 9), np.full(n, -10 ** 9), np.full(n, -10 ** 9)
        self.wrun, self.dark, self.low = np.zeros(n, int), np.zeros(n, bool), np.zeros(n, bool)

    @torch.no_grad()
    def step(self, frames, tok3, foot3, d):
        self.t += 1
        f = self.hurt.feat(frames)
        self.ring = f[None].repeat(self.gap + 1, 1, 1) if self.ring is None else torch.cat([self.ring[1:], f[None]])
        self.ring[:, d] = f[d]
        self.p = self.hurt.drop(self.ring[0], self.ring[-1])
        lum = (frames.float() @ torch.tensor([0.299, 0.587, 0.114], device=frames.device)).mean((1, 2)).cpu().numpy()
        dark = (lum < FLOOR) | (lum > CEIL)
        on = dark & ~self.dark
        self.low[on], self.onset[on] = self.t - self.lowt[on] <= self.back, self.t
        self.dark = dark
        bits = np.zeros(len(lum), np.uint8)
        if self.bands:
            z = self.hurt.state(f)
            pr = z[:, :7].softmax(1).cpu().numpy()
            self.meter = np.where(dark, 255, pr.argmax(1) + 0).astype(np.uint8)
            self.lowt = np.where(~dark & (pr[:, 4:7].sum(1) >= 0.5), self.t, self.lowt)
            wet = (torch.sigmoid(z[:, 7]).cpu().numpy() >= 0.5) if self.hurt.wetok > 0 else (self.meter == 1)
            self.wrun = np.where(wet & ~dark, self.wrun + 1, 0)
            self.wett = np.where(self.wrun >= 3, self.t, self.wett)
            bits |= np.where(self.wrun >= 3, WET, 0).astype(np.uint8)
        hit = (self.p >= 0.5) & (self.calm >= 15) & torch.as_tensor((self.t - self.wett > 30) & ~dark, device=self.p.device)
        self.calm = torch.where(hit, torch.zeros_like(self.calm), self.calm + 1)
        self.hits += int(hit.sum())
        bits |= np.where(hit.cpu().numpy(), HIT, 0).astype(np.uint8)
        self.risk = self.danger(tok3, foot3)
        return bits, self.meter.copy()

    def died(self, i):
        return bool(self.low[i]) if self.bands else None


def outcome(why, low):
    if why == "enter":
        return ENTRY
    if why in ("fade", "exit"):
        return DEATH | FADE if low or (low is None and why == "fade") else FADE | (EXIT if why == "exit" else 0)
    return 0


def load(hurt_path, danger_path, n, dev):
    sd = torch.load(hurt_path, map_location=dev)
    h, g = Hurt(classes=sd["state.3.weight"].shape[0]).to(dev).eval(), Danger().to(dev).eval()
    sd.setdefault("wetok", torch.zeros(()))
    h.load_state_dict(sd)
    g.load_state_dict(torch.load(danger_path, map_location=dev))
    return Sense(h, g, n, dev)
