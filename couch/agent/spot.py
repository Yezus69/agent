import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

GRID, CELL = (15, 20), 16


class Head(nn.Module):
    def __init__(self, d=768, h=128):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(d, h, 1), nn.GELU(), nn.Conv2d(h, h, 3, 1, 1), nn.GELU(), nn.Conv2d(h, h, 3, 1, 1), nn.GELU(), nn.Conv2d(h, 4, 1))

    def forward(self, x):
        return self.net(x.float().view(len(x), *GRID, -1).permute(0, 3, 1, 2))


def target(box, sigma=0.7):
    if box is None:
        return np.zeros(GRID, np.float32), np.zeros(3, np.float32), 0, False
    x1, y1, x2, y2 = box
    u, v = (x1 + x2) / 2 / CELL, min(y2, GRID[0] * CELL - 0.1) / CELL
    r, c = min(int(v), GRID[0] - 1), min(int(u), GRID[1] - 1)
    rr, cc = np.mgrid[:GRID[0], :GRID[1]]
    heat = np.exp(-((rr + 0.5 - v) ** 2 + (cc + 0.5 - u) ** 2) / (2 * sigma ** 2)).astype(np.float32)
    return heat, np.array([u - c - 0.5, v - r - 0.5, (y2 - y1) / CELL], np.float32), r * GRID[1] + c, True


def fit(X, boxes, steps=3000, batch=64, lr=1e-3, device="cuda", seed=0):
    torch.manual_seed(seed)
    X = torch.as_tensor(X, device=device)
    T = [target(b) for b in boxes]
    H = torch.as_tensor(np.stack([t[0] for t in T]), device=device)
    O = torch.as_tensor(np.stack([t[1] for t in T]), device=device)
    K = torch.as_tensor([t[2] for t in T], device=device)
    P = torch.as_tensor([t[3] for t in T], device=device)
    m = X.shape[0] * X.shape[1]
    moment = lambda f: sum(f(X[a:a + 256].float().reshape(-1, X.shape[-1])).sum(0) for a in range(0, len(X), 256))
    mu = moment(lambda x: x) / m
    sd = (moment(lambda x: (x - mu) ** 2) / (m - 1)).sqrt() + 1e-6
    head = Head(X.shape[-1]).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr, weight_decay=1e-2)
    for s in range(steps):
        i = torch.randint(len(X), (batch,), device=device)
        out = head((X[i].float() - mu) / sd)
        lg = out[:, 0]
        w = 1 + 30 * H[i]
        heat = (F.binary_cross_entropy_with_logits(lg, H[i], reduction="none") * w).mean()
        o = out.flatten(2)[torch.arange(batch, device=device), 1:, K[i]]
        reg = (F.smooth_l1_loss(o, O[i], reduction="none").sum(1) * P[i]).sum() / P[i].sum().clamp(min=1)
        loss = heat + reg
        opt.zero_grad()
        loss.backward()
        opt.step()
        for g in opt.param_groups:
            g["lr"] = lr * 0.5 * (1 + np.cos(np.pi * (s + 1) / steps))
    return {"head": head.state_dict(), "mu": mu.cpu(), "sd": sd.cpu(), "d": X.shape[-1]}


class Spot:
    def __init__(self, path, device="cuda"):
        v = path if isinstance(path, dict) else torch.load(path, map_location="cpu", weights_only=False)
        self.head = Head(v["d"]).to(device).eval()
        self.head.load_state_dict(v["head"])
        self.mu, self.sd, self.thr, self.text = v["mu"].to(device), v["sd"].to(device), float(v.get("thr", 0.5)), v.get("text", "")

    @torch.no_grad()
    def top(self, patches, thr):
        out = self.head((patches.float() - self.mu) / self.sd)
        heat = out[:, 0].sigmoid()
        heat[:, :3] = 0
        rows = torch.arange(GRID[0], device=out.device)[None, :, None].expand_as(heat)
        k = torch.where(heat >= thr, rows * GRID[1] - heat, torch.full_like(heat, 1e9)).flatten(1).argmin(1)
        p = heat.flatten(1).gather(1, k[:, None])[:, 0] * (heat.flatten(1).max(1).values >= thr)
        r, c = k // GRID[1], k % GRID[1]
        o = out.flatten(2)[torch.arange(len(out), device=out.device), 1:, k]
        base = torch.stack([(c + 0.5 + o[:, 0]) * CELL, (r + 0.5 + o[:, 1]) * CELL], 1)
        return p, base, o[:, 2].clamp(min=0) * CELL

    @torch.no_grad()
    def __call__(self, patches):
        out = self.head((patches.float() - self.mu) / self.sd)
        p, k = out[:, 0].flatten(1).sigmoid().max(1)
        r, c = k // GRID[1], k % GRID[1]
        o = out.flatten(2)[torch.arange(len(out), device=out.device), 1:, k]
        base = torch.stack([(c + 0.5 + o[:, 0]) * CELL, (r + 0.5 + o[:, 1]) * CELL], 1)
        return p, base, o[:, 2].clamp(min=0) * CELL
