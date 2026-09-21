import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from couch.adapter.base import stick_dir

CELLS = np.array([[ux * ring / 2, uy * ring / 2] for ux, uy, ring in map(stick_dir, range(25))], np.float32)
GEO = 5
META = 3


def ortho(m, gain=math.sqrt(2)):
    nn.init.orthogonal_(m.weight, gain)
    nn.init.zeros_(m.bias)
    return m


class S1(nn.Module):
    def __init__(self, factors, patches, feat=768, text=768, dim=256, hidden=512, heads=4, press=0.1):
        super().__init__()
        self.factors, self.nf = list(factors), sum(factors)
        self.proj, self.pos = ortho(nn.Linear(feat, dim)), nn.Parameter(torch.zeros(patches, dim))
        self.text = ortho(nn.Linear(text, dim))
        self.target = nn.Sequential(ortho(nn.Linear(feat + GEO, dim)), nn.ReLU(), ortho(nn.Linear(dim, dim)))
        self.meta = ortho(nn.Linear(META, dim))
        self.scene = nn.Parameter(torch.zeros(1, 1, dim))
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.motion = nn.Sequential(
            ortho(nn.Conv2d(2, 32, 8, 4)), nn.ReLU(), ortho(nn.Conv2d(32, 64, 4, 2)), nn.ReLU(), ortho(nn.Conv2d(64, 64, 3, 1)), nn.ReLU(), nn.AdaptiveAvgPool2d(2), nn.Flatten(), ortho(nn.Linear(256, dim)), nn.ReLU()
        )
        self.pad = ortho(nn.Linear(self.nf, 64))
        self.mix = nn.Sequential(ortho(nn.Linear(5 * dim + dim + 64, hidden)), nn.ReLU())
        self.gru = nn.GRUCell(hidden, hidden)
        self.actor = nn.Sequential(ortho(nn.Linear(hidden, hidden), 0.1), nn.ReLU(), ortho(nn.Linear(hidden, self.nf), 0.01))
        self.value = ortho(nn.Linear(hidden, 1), 0.01)
        self.success = ortho(nn.Linear(hidden, 1), 0.01)
        self.effect = nn.Sequential(ortho(nn.Linear(hidden + self.nf, hidden)), nn.ReLU(), ortho(nn.Linear(hidden, 3), 0.1))
        bias, i = self.actor[-1].bias.data, self.factors[0]
        for f in self.factors[1:]:
            bias[i + 1] = math.log(press / (1 - press))
            i += f
        self.hidden = hidden
        self.register_buffer("base", bias.clone())

    def onehot(self, pad):
        return torch.cat([F.one_hot(pad[..., i], f) for i, f in enumerate(self.factors)], -1).float()

    def see(self, x):
        k = self.proj(x["patches"].float()) + self.pos
        q = torch.cat([self.text(x["text"]).unsqueeze(1), self.target(x["target"]), self.meta(x["meta"]).unsqueeze(1), self.scene.expand(len(k), -1, -1)], 1)
        a = self.attn(q, k, k, need_weights=False)[0].flatten(1)
        g = x["gray"].float() / 255
        m = self.motion(torch.stack([g[:, 0], g[:, 0] - g[:, 1]], 1))
        return self.mix(torch.cat([a, m, self.pad(self.onehot(x["prev_pad"]))], 1))

    def forward(self, x, h, action=None):
        T, B = x["done"].shape
        z = self.see({k: v.flatten(0, 1) for k, v in x.items() if k not in ("done", "prior")}).view(T, B, -1)
        hs = []
        for t in range(T):
            h = self.gru(z[t], h * (1 - x["done"][t]).unsqueeze(1))
            hs.append(h)
        hs = torch.stack(hs)
        logp = [F.log_softmax(l, -1) for l in (self.actor(hs).float() + x["prior"]).split(self.factors, -1)]
        if action is None:
            action = torch.cat([torch.multinomial(p.flatten(0, 1).exp(), 1) for p in logp], 1).view(T, B, -1)
        lp = sum(p.gather(-1, action[..., i : i + 1]).squeeze(-1) for i, p in enumerate(logp))
        ent = sum(-(p.exp() * p).sum(-1) for p in logp)
        ref = [F.log_softmax(l, -1) for l in (x["prior"] + self.base).split(self.factors, -1)]
        drift = sum((p.exp() * (p - r)).sum(-1) for p, r in zip(logp, ref))
        effect = self.effect(torch.cat([hs, self.onehot(action)], -1)).float()
        return action, lp, ent, self.value(hs).squeeze(-1).float(), self.success(hs).squeeze(-1).float(), effect, drift, h


class Calibration:
    def __init__(self, floor=2000):
        self.a, self.b, self.k, self.floor = np.eye(2) * 1e-3, np.zeros((2, 2)), 0, floor

    def update(self, stick, rel_before, rel_after):
        ok = np.isfinite(rel_before).all(1) & np.isfinite(rel_after).all(1) & (np.abs(stick).sum(1) > 0)
        s, y = stick[ok], (rel_before - rel_after)[ok]
        self.a += s.T @ s
        self.b += y.T @ s
        self.k += int(ok.sum())

    def stick_for(self, rel):
        m = self.b @ np.linalg.inv(self.a)
        if self.k < self.floor or abs(np.linalg.det(m)) < 1e-8:
            return rel * np.array([1.0, -1.0], np.float32)
        return rel @ np.linalg.inv(m).T

    def state(self):
        return {"a": self.a, "b": self.b, "k": self.k}

    def load(self, s):
        self.a, self.b, self.k = s["a"], s["b"], s["k"]


def prior_logits(factors, buttons, rel, mode, named, beta, calib):
    out = np.zeros((len(rel), sum(factors)), np.float32)
    sign = np.array([{"toward": 1.0, "away": -1.0}.get(m, 0.0) for m in mode], np.float32)
    want = calib.stick_for(np.where(np.isfinite(rel), rel, 0.0) * sign[:, None])
    unit = want / np.maximum(np.linalg.norm(want, axis=1, keepdims=True), 1e-6)
    out[:, :25] = beta[:, None] * (unit @ CELLS.T) * (np.linalg.norm(want, axis=1, keepdims=True) > 1e-6)
    i = factors[0]
    for j, b in enumerate(buttons):
        out[:, i + 1] = -0.5 * beta * np.array([b not in names for names in named], np.float32)
        i += factors[1 + j]
    return out
