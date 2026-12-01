import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NAME = "facebook/vjepa2-vitl-fpc64-256"
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
EPS = 1e-6


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return F.rms_norm(x.float(), (x.shape[-1],), self.w.float(), self.eps).to(x.dtype)


def sincos(pos, dim):
    f = 10000.0 ** (-torch.arange(dim // 2, dtype=torch.float64, device=pos.device) / (dim // 2))
    a = pos.double()[..., None] * f
    return torch.cat([a.sin(), a.cos()], -1).float()


def grid_pos(n, dim, span=8):
    c = (torch.arange(n, dtype=torch.float64) + 0.5) * (span / n)
    yy, xx = torch.meshgrid(c, c, indexing="ij")
    return torch.cat([sincos(yy.flatten(), dim // 2), sincos(xx.flatten(), dim // 2)], -1)


def projection(seed, d_in=1024, d_out=256):
    g = torch.Generator().manual_seed(int(seed))
    q, r = torch.linalg.qr(torch.randn(d_in, d_out, generator=g, dtype=torch.float64))
    return (q * torch.sign(torch.diagonal(r))).float()


def pool(x, k):
    return F.avg_pool2d(x.permute(0, 3, 1, 2), k).flatten(2).transpose(1, 2)


class CrossAttn(nn.Module):
    def __init__(self, d, heads, dropout):
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.nq, self.nk, self.n2 = RMSNorm(d), RMSNorm(d), RMSNorm(d)
        self.q, self.kv, self.proj = nn.Linear(d, d), nn.Linear(d, 2 * d), nn.Linear(d, d)
        self.qn, self.kn = RMSNorm(self.dh), RMSNorm(self.dh)
        self.drop = nn.Dropout(dropout)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * d, d))

    def forward(self, q, x):
        B, Nq, D = q.shape
        qq = self.qn(self.q(self.nq(q)).view(B, Nq, self.h, self.dh).transpose(1, 2))
        k, v = self.kv(self.nk(x)).view(B, x.shape[1], 2, self.h, self.dh).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(qq, self.kn(k), v).transpose(1, 2).reshape(B, Nq, D)
        q = q + self.drop(self.proj(a))
        return q + self.drop(self.mlp(self.n2(q)))


class Tokenizer(nn.Module):
    def __init__(self, d_in=256, d=384, queries=16, heads=6, dropout=0.1):
        super().__init__()
        self.register_buffer("pos", torch.cat([grid_pos(8, d_in), grid_pos(4, d_in)]), persistent=False)
        self.kind = nn.Parameter(torch.randn(2, d_in) * 0.02)
        self.inp = nn.Linear(d_in, d)
        self.q = nn.Parameter(torch.randn(queries, d) * 0.02)
        self.attn = CrossAttn(d, heads, dropout)

    def forward(self, X, D):
        lead = X.shape[:-2]
        dt = self.inp.weight.dtype
        x = torch.cat([X.to(dt) + self.kind[0], D.to(dt) + self.kind[1]], -2) + self.pos
        x = self.inp(x.reshape(-1, *x.shape[-2:]))
        s = self.attn(self.q.expand(x.shape[0], -1, -1), x)
        return s.view(*lead, *s.shape[-2:])


class StreamNorm:
    def __init__(self, n_streams, dim, n0=1.0, device="cpu"):
        z = lambda *s: torch.zeros(*s, dtype=torch.float64, device=device)
        self.n0 = float(n0)
        self.mean, self.sq, self.n = z(n_streams, dim), z(n_streams, dim), z(n_streams)
        self.pmean, self.psq, self.pn = z(dim), z(dim), z(())
        self.restart()

    def restart(self, mask=None):
        m = slice(None) if mask is None else torch.as_tensor(mask, device=self.n.device).bool()
        self.mean[m] = self.pmean
        self.sq[m] = self.psq
        self.n[m] = torch.clamp(self.pn, max=self.n0)

    def __call__(self, x, idx=None, update=True, feed=None):
        dev = self.n.device
        idx = torch.arange(self.n.shape[0], device=dev) if idx is None else torch.as_tensor(idx, device=dev).long()
        if update:
            m, s = x.double().mean(-2), x.double().pow(2).mean(-2)
            c = self.n[idx] + 1
            self.mean[idx] += (m - self.mean[idx]) / c[:, None]
            self.sq[idx] += (s - self.sq[idx]) / c[:, None]
            self.n[idx] = c
            if feed is not None:
                f = torch.as_tensor(feed, device=dev).bool()
                k = f.sum()
                if k > 0:
                    pn = self.pn + k
                    self.pmean += (m[f].sum(0) - k * self.pmean) / pn
                    self.psq += (s[f].sum(0) - k * self.psq) / pn
                    self.pn = pn
        mu = self.mean[idx]
        sd = ((self.sq[idx] - mu * mu).clamp_min(0) + EPS).sqrt()
        return (x.float() - mu[:, None].float()) / sd[:, None].float()


class Eye:
    def __init__(self, device, n_streams=1, clip_t=8, hw=256, d=256, seed=0, n0=1.0, graph=None, chunk=64,
                 feed_prior=False, model=None, name=NAME):
        self.dev = torch.device(device)
        self.n, self.T, self.hw, self.chunk, self.n0, self.seed = int(n_streams), int(clip_t), int(hw), int(chunk), float(n0), int(seed)
        self.g = self.hw // 16
        if model is None:
            from transformers import VJEPA2Model
            model = VJEPA2Model.from_pretrained(name, dtype=torch.float32, attn_implementation="sdpa")
            model = model.to(self.dev, torch.bfloat16).eval().requires_grad_(False)
        self.model = model
        self.R = projection(seed, model.config.hidden_size, d).to(self.dev)
        self.norm = {k: StreamNorm(self.n, d, n0, self.dev) for k in ("x", "d", "s")}
        self.feed_prior = torch.full((self.n,), bool(feed_prior), device=self.dev)
        self.mean = torch.tensor(MEAN, device=self.dev).view(1, 3, 1, 1)
        self.std = torch.tensor(STD, device=self.dev).view(1, 3, 1, 1)
        self.ring = torch.zeros(self.n, self.T, 3, self.hw, self.hw, device=self.dev, dtype=torch.bfloat16)
        self.refill = torch.ones(self.n, dtype=torch.bool, device=self.dev)
        self.graph = None
        if (self.n == 1 and self.dev.type == "cuda") if graph is None else graph:
            self._capture()

    @torch.no_grad()
    def _capture(self):
        s = torch.cuda.Stream(self.dev)
        s.wait_stream(torch.cuda.current_stream(self.dev))
        with torch.cuda.stream(s):
            for _ in range(3):
                self.model(pixel_values_videos=self.ring, skip_predictor=True)
        torch.cuda.current_stream(self.dev).wait_stream(s)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=s):
            self.out = self.model(pixel_values_videos=self.ring, skip_predictor=True).last_hidden_state

    def _prep(self, frames):
        x = frames if torch.is_tensor(frames) else torch.from_numpy(np.ascontiguousarray(frames))
        x = (x[None] if x.ndim == 3 else x).to(self.dev, non_blocking=True).permute(0, 3, 1, 2).float().div_(255.0)
        if tuple(x.shape[-2:]) != (self.hw, self.hw):
            x = F.interpolate(x, (self.hw, self.hw), mode="bilinear", align_corners=False)
        return ((x - self.mean) / self.std).to(torch.bfloat16)

    def _encode(self, clips):
        return torch.cat([self.model(pixel_values_videos=clips[i:i + self.chunk], skip_predictor=True).last_hidden_state
                          for i in range(0, clips.shape[0], self.chunk)]).float()

    def reset(self, mask=None):
        m = torch.ones(self.n, dtype=torch.bool, device=self.dev) if mask is None else torch.as_tensor(mask, device=self.dev).bool()
        self.refill |= m
        for nm in self.norm.values():
            nm.restart(m)

    @torch.no_grad()
    def step(self, frames, new=None):
        if new is not None:
            self.reset(new)
        f = self._prep(frames)
        assert f.shape[0] == self.n
        self.ring[:, :-1] = self.ring[:, 1:].clone()
        self.ring[:, -1] = f
        if bool(self.refill.any()):
            self.ring[self.refill] = f[self.refill][:, None].expand(-1, self.T, -1, -1, -1)
            self.refill[:] = False
        if self.graph is not None:
            self.graph.replay()
            out = self.out.float()
        else:
            out = self._encode(self.ring)
        x = out.view(self.n, self.T // 2, self.g, self.g, -1)
        X = pool(x[:, -1], 2) @ self.R
        D = pool(x[:, -1] - x[:, 0], 4) @ self.R
        return self.norm["x"](X, feed=self.feed_prior), self.norm["d"](D, feed=self.feed_prior)

    @torch.no_grad()
    def still(self, frames, streams=None, update=True):
        f = self._prep(frames)
        out = self._encode(f[:, None].expand(-1, 2, -1, -1, -1))
        X = pool(out.view(f.shape[0], self.g, self.g, -1), 2) @ self.R
        idx = torch.arange(f.shape[0], device=self.dev) if streams is None else torch.as_tensor(streams, device=self.dev).long()
        return self.norm["s"](X, idx, update=update, feed=self.feed_prior[idx] if update else None)

    def state_dict(self):
        return {"R": self.R.cpu(), "seed": self.seed, "n0": self.n0,
                "prior": {k: [v.pmean.cpu(), v.psq.cpu(), v.pn.cpu()] for k, v in self.norm.items()}}

    def load_state_dict(self, sd):
        self.R = sd["R"].to(self.dev)
        for k, v in self.norm.items():
            v.pmean, v.psq, v.pn = (t.to(self.dev, torch.float64) for t in sd["prior"][k])
        self.reset()
