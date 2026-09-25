import math
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from couch.agent.film import jpegs
from couch.perception.encoder import MEAN, STD, Encoder

H, W, P = 240, 320, 16
ROWS, COLS = H // P, W // P


def centres(device=None):
    ys, xs = torch.meshgrid(torch.arange(ROWS, device=device), torch.arange(COLS, device=device), indexing="ij")
    return torch.stack([xs.flatten(), ys.flatten()], 1).float() * P + (P / 2 - 0.5)


def fourier(p):
    a = p[..., None] * (2 ** torch.arange(4, device=p.device, dtype=p.dtype) * math.pi)
    return torch.cat([a.sin(), a.cos()], -1).flatten(-2)


class Head(nn.Module):
    def __init__(self, dim=768, width=512, layers=6):
        super().__init__()
        self.ln = nn.LayerNorm(dim)
        self.inp = nn.Linear(dim + 16, width)
        self.blocks = nn.ModuleList(nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width)) for _ in range(layers))
        self.out = nn.Linear(width, 4)

    def forward(self, x, pos):
        f = fourier(pos)
        h = self.inp(torch.cat([self.ln(x.float()), f.expand(*x.shape[:-1], f.shape[-1])], -1))
        for b in self.blocks:
            h = h + b(h)
        return self.out(h)


def dilate(prob, thr=0.5):
    return F.max_pool2d((prob > thr).float()[:, None], 3, 1, 1)[:, 0].flatten(1) > 0


def frames(keys):
    out = [None] * len(keys)
    for path in dict.fromkeys(k[0] for k in keys):
        z = np.load(path)
        idx = [j for j, k in enumerate(keys) if k[0] == path]
        at = np.searchsorted(z["film_tick"], [keys[j][1] for j in idx])
        assert (z["film_tick"][at] == [keys[j][1] for j in idx]).all()
        for j, im in zip(idx, jpegs(z, at)):
            out[j] = im
    return np.stack(out)


@torch.no_grad()
def depth(m, device, r=8, least=3, chunk=2400):
    R = torch.as_tensor(m["R"], dtype=torch.float32, device=device)
    C = torch.as_tensor(m["C"], dtype=torch.float32, device=device)
    X = torch.as_tensor(m["X"], dtype=torch.float32, device=device)
    obs = torch.as_tensor(m["obs"], dtype=torch.float32, device=device)
    fr = obs[:, 0].long()
    obs = obs[torch.argsort(fr, stable=True)]
    b = torch.searchsorted(obs[:, 0].long().contiguous(), torch.arange(len(C) + 1, device=device)).tolist()
    ys, xs = torch.meshgrid(torch.arange(H // 2, device=device), torch.arange(W // 2, device=device), indexing="ij")
    S = torch.stack([xs.flatten(), ys.flatten()], 1).float() * 2 + 0.5
    D = torch.zeros(len(C), len(S), device=device)
    for f in range(len(C)):
        q = obs[b[f]:b[f + 1]]
        z = (X[q[:, 1].long()] - C[f]) @ R[f, 2]
        uv = q[z > 0, 2:4]
        z, o = z[z > 0].sort()
        if len(z) < least:
            continue
        uv = uv[o]
        for s in range(0, len(S), chunk):
            inside = ((S[s:s + chunk, None] - uv[None]).abs() <= r).all(-1)
            n = inside.sum(1)
            cs = inside.int().cumsum(1, dtype=torch.int32)
            lo = (cs < ((n - 1) // 2 + 1)[:, None]).sum(1).clamp(max=len(z) - 1)
            hi = (cs < (n // 2 + 1)[:, None]).sum(1).clamp(max=len(z) - 1)
            D[f, s:s + chunk] = torch.where(n >= least, 0.5 * (z[lo] + z[hi]), 0)
    return D.view(len(C), H // 2, W // 2)


def warp(img, s, t, bright, contrast):
    ys, xs = torch.meshgrid(torch.arange(H, device=img.device), torch.arange(W, device=img.device), indexing="ij")
    c = torch.tensor([(W - 1) / 2, (H - 1) / 2], device=img.device)
    p = (torch.stack([xs, ys], -1).float()[None] - c - t[:, None, None]) / s[:, None, None, None] + c
    g = torch.stack([(p[..., 0] + 0.5) / W * 2 - 1, (p[..., 1] + 0.5) / H * 2 - 1], -1)
    x = F.grid_sample(img, g, mode="bilinear", padding_mode="reflection", align_corners=False)
    x = ((x - 0.5) * contrast[:, None, None, None] + 0.5 + bright[:, None, None, None]).clamp(0, 1)
    return (x - MEAN.to(x)) / STD.to(x)


def fit(m, steps=9000, bs=64, lr=1e-3, skip=None, avatar=None, device="cuda", log=print):
    dev = torch.device(device)
    m = m if isinstance(m, dict) else torch.load(m, weights_only=False)
    t0 = time.time()
    ims = torch.from_numpy(frames(m["keys"])).to(dev).permute(0, 3, 1, 2).contiguous()
    D = depth(m, dev)
    log({"frames": len(ims), "target_patch_share": round(float((D > 0).float().mean()), 3), "sec": round(time.time() - t0)})
    R = torch.as_tensor(m["R"], dtype=torch.float32, device=dev)
    C = torch.as_tensor(m["C"], dtype=torch.float32, device=dev)
    K, step = np.asarray(m["K"], np.float64), float(m["step"])
    fl, cx, cy = float(K[0, 0]), float(K[0, 2]), float(K[1, 2])
    mu, scale = C.mean(0), 10 * step
    skip = torch.zeros(H, W, dtype=torch.bool, device=dev) if skip is None else torch.as_tensor(np.asarray(skip, bool), device=dev)
    enc = Encoder(dev, (H, W))
    head = Head().to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=max(1, steps), pct_start=0.05)
    cen = centres(dev)
    pos = cen / torch.tensor([W, H], device=dev)
    c = torch.tensor([(W - 1) / 2, (H - 1) / 2], device=dev)
    rows = []
    for it in range(steps):
        fi = torch.randint(0, len(ims), (bs,), device=dev)
        on = (torch.rand(bs, device=dev) < 0.8).float()
        s = torch.exp(torch.empty(bs, device=dev).uniform_(math.log(0.8), math.log(1.25)) * on)
        t = torch.empty(bs, 2, device=dev).uniform_(-12, 12) * on[:, None]
        x = warp(ims[fi].float() / 255, s, t, torch.empty(bs, device=dev).uniform_(-0.08, 0.08) * on, 1 + torch.empty(bs, device=dev).uniform_(-0.15, 0.15) * on)
        tok = enc(x)[0].half()
        p = (cen[None] - c - t[:, None]) / s[:, None, None] + c
        use = (p[..., 0] >= 0) & (p[..., 0] < W) & (p[..., 1] >= 0) & (p[..., 1] < H)
        use &= ~skip[p[..., 1].round().long().clamp(0, H - 1), p[..., 0].round().long().clamp(0, W - 1)]
        if avatar is not None:
            use &= ~dilate(avatar.prob(tok))
        z = D[fi[:, None], ((p[..., 1] - 0.5) / 2).round().long().clamp(0, H // 2 - 1), ((p[..., 0] - 0.5) / 2).round().long().clamp(0, W // 2 - 1)]
        ok = use & (z > 0)
        ray = torch.stack([(p[..., 0] - cx) / fl, (p[..., 1] - cy) / fl, torch.ones_like(z)], -1)
        tgt = C[fi][:, None] + z[..., None] * torch.einsum("bij,bpi->bpj", R[fi], ray)
        out = head(tok, pos)
        err = (mu + scale * out[..., :3] - tgt).norm(dim=-1)
        reg = (err[ok] / z[ok].clamp_min(step)).mean()
        bce = F.binary_cross_entropy_with_logits(out[..., 3][use], ok[use].float())
        loss = reg + 0.1 * bce
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if it % 500 == 0 or it == steps - 1:
            rows.append({"step": it, "reg": round(reg.item(), 4), "bce": round(bce.item(), 4), "err3d_median": round(err[ok].median().item(), 1), "sec": round(time.time() - t0)})
            log(rows[-1])
    head.eval()
    feet = []
    if avatar is not None:
        with torch.no_grad():
            for b in range(0, len(ims), 64):
                x = ims[b:b + 64].float() / 255
                f, found = avatar.feet(enc((x - MEAN.to(x)) / STD.to(x))[0].half())
                feet.append(f[found].cpu().numpy())
    feet = np.concatenate(feet) if feet else np.zeros((0, 2))
    ck = {"state": {k: v.cpu() for k, v in head.state_dict().items()}, "K": K, "up": np.asarray(m["up"], np.float64), "mu": mu.cpu().numpy().astype(np.float64), "scale": scale,
          "skip": skip.cpu().numpy(), "feet0": np.median(feet, 0) if len(feet) else np.array([W / 2, 0.7 * H]), "gate": 48, "thr": 12.0, "iters": 1000, "log": rows}
    del ims, D, enc
    torch.cuda.empty_cache()
    return Locator(ck, device)


class Locator:
    def __init__(self, ck, device="cuda", threads=8):
        self.ck, self.device = ck, torch.device(device)
        self.head = Head().to(self.device).eval().requires_grad_(False)
        self.head.load_state_dict(ck["state"])
        self.K, self.up, self.feet0 = ck["K"], ck["up"] / np.linalg.norm(ck["up"]), np.asarray(ck["feet0"], np.float64)
        self.mu, self.scale = torch.as_tensor(ck["mu"], dtype=torch.float32, device=self.device), float(ck["scale"])
        self.gate, self.thr, self.iters = ck["gate"], ck["thr"], ck["iters"]
        cen = centres()
        self.p2 = cen.double().numpy()
        self.pos = (cen / torch.tensor([W, H])).to(self.device)
        self.use = ~np.asarray(ck["skip"], bool)[cen[:, 1].long().numpy(), cen[:, 0].long().numpy()]
        a = np.eye(3)[2] - self.up[2] * self.up if abs(self.up[2]) < 0.9 else np.eye(3)[0] - self.up[0] * self.up
        self.a = a / np.linalg.norm(a)
        self.b = np.cross(self.up, self.a)
        self.pool = ThreadPoolExecutor(threads)

    def save(self, path):
        torch.save(self.ck, path)

    @classmethod
    def load(cls, path, device="cuda", threads=8):
        return cls(torch.load(path, weights_only=False), device, threads)

    def pnp(self, X, lg, use):
        m = use & (lg > 0)
        if m.sum() < 12:
            m = use
        o = np.flatnonzero(m)[np.argsort(-lg[m])]
        if len(o) < 6:
            return None
        ok, rv, tv, inl = cv2.solvePnPRansac(X[o], self.p2[o], self.K, None, flags=cv2.USAC_DEFAULT, iterationsCount=self.iters, reprojectionError=self.thr, confidence=0.999)
        if not ok or inl is None or len(inl) < 15:
            return None
        inl = inl[:, 0]
        rv, tv = cv2.solvePnPRefineLM(X[o][inl], self.p2[o][inl], self.K, None, rv, tv)
        R = cv2.Rodrigues(rv)[0]
        return R, (-R.T @ tv)[:, 0], len(inl)

    @torch.no_grad()
    def __call__(self, patches, drop=None):
        o = self.head(patches, self.pos)
        X = (self.mu + self.scale * o[..., :3]).double().cpu().numpy()
        lg = o[..., 3].float().cpu().numpy()
        use = np.broadcast_to(self.use, lg.shape) if drop is None else self.use & ~drop.cpu().numpy()
        n = len(X)
        R, C, inl = np.full((n, 3, 3), np.nan), np.full((n, 3), np.nan), np.zeros(n, int)
        for i, r in enumerate(self.pool.map(self.pnp, X, lg, use)):
            if r is not None:
                R[i], C[i], inl[i] = r
        f = R[:, 2]
        return {"R": R, "C": C, "inliers": inl, "ok": inl >= self.gate, "pts": X, "valid": use & (lg > 0), "yaw": np.arctan2(f @ self.b, f @ self.a)}

    def mario(self, out, feet, found):
        feet = np.where(np.asarray(found, bool)[:, None], np.asarray(feet, np.float64), self.feet0)
        G = np.full((len(feet), 3), np.nan)
        Ki = np.linalg.inv(self.K)
        for i, (fx, fy) in enumerate(feet):
            v, pts, R, C = out["valid"][i].reshape(ROWS, COLS), out["pts"][i].reshape(ROWS, COLS, 3), out["R"][i], out["C"][i]
            r, c = min(max(int(fy // P) - 1, 0), ROWS - 1), min(max(int(fx // P), 0), COLS - 1)
            side = [pts[r, max(c - s, 0):c + s + 1][v[r, max(c - s, 0):c + s + 1]] for s in (4, 6)]
            below = pts[r + 1:r + 4, max(c - 1, 0):c + 2][v[r + 1:r + 4, max(c - 1, 0):c + 2]]
            below = below if len(below) else pts[r + 1:, max(c - 1, 0):c + 2][v[r + 1:, max(c - 1, 0):c + 2]]
            ray = R.T @ Ki @ [fx, r * P + P / 2 - 0.5, 1.0]
            if np.isfinite(C).all() and len(side[1]):
                w = side[0] if len(side[0]) else side[1]
                G[i] = C + np.median((w - C) @ R[2]) * ray
            elif len(below):
                G[i] = np.median(below, 0)
                if np.isfinite(C).all() and ray @ self.up < 0:
                    t = (np.median(below @ self.up) - C @ self.up) / (ray @ self.up)
                    if 0 < t * np.linalg.norm(ray) < 2 * np.median(np.linalg.norm(below - C, axis=1)):
                        G[i] = C + t * ray
        return G
