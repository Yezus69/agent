from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

CELL, SIDES = 16, ("none", "left", "right", "ahead", "behind")


def decode(t):
    return t.float() * (4 / 127)


def heat(foot3):
    g = torch.stack(torch.meshgrid(torch.arange(15, device=foot3.device), torch.arange(20, device=foot3.device), indexing="ij"), -1).float()
    u, v = (foot3[..., 0] - 8) / 16, (foot3[..., 1] - 8) / 16
    return torch.exp(-((g[None, None, ..., 1] - u[..., None, None]) ** 2 + (g[None, None, ..., 0] - v[..., None, None]) ** 2) / 0.98) * foot3[..., 2, None, None]


class Res(nn.Module):
    def __init__(self, w, d):
        super().__init__()
        self.c1, self.c2 = nn.Conv2d(w, w, 3, padding=d, dilation=d), nn.Conv2d(w, w, 3, padding=1)
        self.n1, self.n2, self.g = nn.GroupNorm(8, w), nn.GroupNorm(8, w), nn.Linear(w, w)

    def forward(self, x, gamma, beta):
        h = F.gelu(self.n1(self.c1(x)) * (1 + gamma[..., None, None]) + beta[..., None, None])
        return F.gelu(x + self.n2(self.c2(h)) + self.g(h.mean((2, 3)))[..., None, None])


class Student(nn.Module):
    def __init__(self, frames=3, k=64, w=128, e=256, z=256, dil=(1, 2, 4, 1, 2, 1), drop=0.2, tdrop=0.1):
        super().__init__()
        self.frames, self.w, self.drop, self.tdrop = frames, w, nn.Dropout(drop), nn.Dropout2d(tdrop)
        self.inp = nn.Conv2d(frames * k + frames + 2, w, 1)
        self.txt = nn.Sequential(nn.Linear(e, z), nn.GELU(), nn.Linear(z, z), nn.GELU())
        self.body = nn.ModuleList(Res(w, d) for d in dil)
        self.film = nn.Linear(z, len(dil) * 2 * w)
        self.q, self.out = nn.Linear(z, w), nn.Conv2d(w, 1, 1)
        self.edge = nn.Sequential(nn.Linear(2 * w + z, w), nn.GELU(), nn.Linear(w, 3 + len(SIDES)))
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.register_buffer("pos", torch.stack(torch.meshgrid(torch.linspace(-1, 1, 15), torch.linspace(-1, 1, 20), indexing="ij"))[None])

    def forward(self, tok3, foot3, e):
        x = decode(tok3[:, -self.frames:]).permute(0, 1, 4, 2, 3).flatten(1, 2)
        z = self.txt(e.float())
        h = self.inp(torch.cat([self.tdrop(x), heat(foot3[:, -self.frames:]), self.pos.expand(len(x), -1, -1, -1)], 1))
        fs = self.film(z).view(len(z), len(self.body), 2, self.w)
        for j, b in enumerate(self.body):
            h = b(h, fs[:, j, 0], fs[:, j, 1])
        cell = self.out(h).flatten(1) + (h.flatten(2) * self.q(z)[..., None]).sum(1) / self.w ** 0.5
        a = cell.softmax(1)
        g = self.edge(self.drop(torch.cat([h.mean((2, 3)), (h.flatten(2) * a[:, None]).sum(2), z], 1)))
        return cell, g[:, 0], g[:, 1], g[:, 2], g[:, 3:]


def readout(cell, k=5):
    p = cell.softmax(1)
    c = p.argmax(1)
    b = torch.arange(len(c), device=c.device)
    yy, xx = torch.meshgrid(torch.arange(15, device=c.device), torch.arange(20, device=c.device), indexing="ij")
    pc = p.view(-1, 1, 15, 20)
    num = F.avg_pool2d(pc * (torch.stack([xx, yy])[None] * CELL + CELL / 2), k, 1, k // 2).flatten(2)[b, :, c]
    den = F.avg_pool2d(pc, k, 1, k // 2).flatten(1)[b, c]
    return num / den[:, None], den * k * k


@torch.no_grad()
def step(net, tok3, foot3, e):
    cell, done, jump, vis, side = net(tok3, foot3, e)
    xy, conf = readout(cell)
    return xy, torch.sigmoid(jump), torch.sigmoid(done), conf, torch.sigmoid(vis), side.argmax(1)


def load(path=Path(__file__).parent / "student.pt", device="cpu"):
    sd = torch.load(path, map_location=device, weights_only=False)
    net = Student(**sd.get("cfg", {})).to(device).eval()
    net.load_state_dict(sd["net"])
    return net
