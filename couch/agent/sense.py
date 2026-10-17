import torch
import torch.nn as nn
import torch.nn.functional as F

from couch.agent.motor import Res, heat, tokmap


def conv(i, o, s=1):
    return nn.Sequential(nn.Conv2d(i, o, 3, s, 1), nn.GroupNorm(8, o), nn.GELU())


class Hurt(nn.Module):
    def __init__(self, w=128, heads=4, classes=6):
        super().__init__()
        self.body = nn.Sequential(conv(5, 32, 2), conv(32, 48, 2), conv(48, 64), conv(64, 96, 2), conv(96, 96), conv(96, w, 2), conv(w, w))
        self.att = nn.Conv2d(w, heads, 1)
        self.state = nn.Sequential(nn.Linear(w * (heads + 1), 256), nn.GELU(), nn.Dropout(0.2), nn.Linear(256, classes))
        self.pair = nn.Sequential(nn.Linear(3 * w * (heads + 1), 256), nn.GELU(), nn.Dropout(0.2), nn.Linear(256, 2))
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, 240), torch.linspace(-1, 1, 320), indexing="ij")
        self.register_buffer("pos", torch.stack([xx, yy])[None])

    def feat(self, img):
        x = img.permute(0, 3, 1, 2).float() / 127.5 - 1
        h = self.body(torch.cat([x, self.pos.expand(len(x), -1, -1, -1)], 1))
        a = self.att(h).flatten(2).softmax(-1)
        return torch.cat([h.mean((2, 3)), (h.flatten(2)[:, None] * a[:, :, None]).sum(-1).flatten(1)], 1)

    @torch.no_grad()
    def drop(self, fa, fb):
        return torch.sigmoid(self.pair(torch.cat([fa, fb, fb - fa], 1))[:, 0])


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
    def __init__(self, hurt, danger, n, dev, gap=8):
        self.hurt, self.danger, self.gap = hurt, danger, gap
        self.ring = None
        self.p, self.risk, self.calm, self.hits = torch.zeros(n, device=dev), torch.zeros(n, 3, device=dev), torch.full((n,), 99, device=dev), 0

    @torch.no_grad()
    def step(self, frames, tok3, foot3, d):
        f = self.hurt.feat(frames)
        self.ring = f[None].repeat(self.gap + 1, 1, 1) if self.ring is None else torch.cat([self.ring[1:], f[None]])
        self.ring[:, d] = f[d]
        self.p = self.hurt.drop(self.ring[0], self.ring[-1])
        hit = (self.p >= 0.5) & (self.calm >= 15)
        self.calm = torch.where(hit, torch.zeros_like(self.calm), self.calm + 1)
        self.hits += int(hit.sum())
        self.risk = self.danger(tok3, foot3)
        return hit


def load(hurt_path, danger_path, n, dev):
    h, g = Hurt().to(dev).eval(), Danger().to(dev).eval()
    h.load_state_dict(torch.load(hurt_path, map_location=dev))
    g.load_state_dict(torch.load(danger_path, map_location=dev))
    return Sense(h, g, n, dev)
