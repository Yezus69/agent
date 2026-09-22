import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from couch.adapter.base import stick_dir

CELLS = np.array([[ux * ring / 2, uy * ring / 2] for ux, uy, ring in map(stick_dir, range(25))], np.float32)
GEO = 5
META = 3
BOUND = 0.35


def ortho(m, gain=math.sqrt(2)):
    nn.init.orthogonal_(m.weight, gain)
    nn.init.zeros_(m.bias)
    return m


class S1(nn.Module):
    def __init__(self, factors, patches, feat=768, text=768, dim=256, hidden=512, heads=4, press=0.1, direct=True):
        super().__init__()
        self.direct = direct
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
        self.gru = nn.GRU(hidden, hidden)
        self.actor = nn.Sequential(ortho(nn.Linear(hidden, hidden), 0.1), nn.ReLU(), ortho(nn.Linear(hidden, self.nf), 0.0))
        self.value = ortho(nn.Linear(hidden, 1), 0.01)
        self.success = ortho(nn.Linear(hidden, 1), 0.01)
        base, i = torch.zeros(self.nf), self.factors[0]
        for f in self.factors[1:]:
            base[i + 1] = math.log(press / (1 - press))
            i += f
        self.hidden = hidden
        self.register_buffer("base", base)

    def onehot(self, pad):
        return torch.cat([F.one_hot(pad[..., i], f) for i, f in enumerate(self.factors)], -1).float()

    def see(self, x):
        k = self.proj(x["patches"].float()) + self.pos
        q = torch.cat([self.text(x["text"]).unsqueeze(1), self.target(x["target"]), self.meta(x["meta"]).unsqueeze(1), self.scene.expand(len(k), -1, -1)], 1)
        a = self.attn(q, k, k, need_weights=False)[0]
        a = (F.layer_norm(a, (a.shape[-1],)) + F.layer_norm(q, (q.shape[-1],)) if self.direct else a).flatten(1)
        g = x["gray"].float() / 255
        m = self.motion(torch.stack([g[:, 0], g[:, 0] - g[:, 1]], 1))
        return self.mix(torch.cat([a, m, self.pad(self.onehot(x["prev_pad"]))], 1))

    def forward(self, x, h, action=None, compute_drift=True):
        T, B = x["meta"].shape[:2]
        z = self.see({k: v.flatten(0, 1) for k, v in x.items() if k not in ("prior", "open")}).view(T, B, -1)
        with torch.autocast("cuda", enabled=False):
            hs, h = self.gru(z.float(), h.float()[None].contiguous())
        ref = x["prior"] + self.base
        r = self.actor(hs).float()
        r = (r if self.direct else BOUND * torch.tanh(r / BOUND)) * x["open"]
        logp = [F.log_softmax(l, -1) for l in (ref + r).split(self.factors, -1)]
        if action is None:
            action = torch.cat([torch.multinomial(p.flatten(0, 1).exp(), 1) for p in logp], 1).view(T, B, -1)
        drift = sum((p.exp() * (p - F.log_softmax(q, -1))).sum(-1) for p, q in zip(logp, ref.split(self.factors, -1))) if compute_drift else None
        probs, feat = torch.cat([p.exp() for p in logp], -1), hs if self.direct else hs.detach()
        return action, r, probs, self.value(feat).squeeze(-1).float(), self.success(feat).squeeze(-1).float(), drift, h[0]

    @torch.no_grad()
    def capture(self, x, h):
        inputs, state = {k: v.clone() for k, v in x.items()}, h.clone()
        stream = torch.cuda.Stream(h.device)
        stream.wait_stream(torch.cuda.current_stream(h.device))
        with torch.cuda.stream(stream), torch.autocast("cuda", torch.bfloat16, cache_enabled=False):
            for _ in range(3):
                self(inputs, state, compute_drift=False)
        torch.cuda.current_stream(h.device).wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream), torch.autocast("cuda", torch.bfloat16, cache_enabled=False):
            outputs = self(inputs, state, compute_drift=False)

        def replay(x, h):
            for k, v in x.items():
                inputs[k].copy_(v)
            state.copy_(h)
            graph.replay()
            return tuple(v.clone() if v is not None else None for v in outputs)

        return replay


def prior_logits(factors, buttons, rel, mode, named, beta, prev):
    out = np.zeros((len(rel), sum(factors)), np.float32)
    sign = np.array([{"toward": 1.0, "away": -1.0}.get(m, 0.0) for m in mode], np.float32)
    want = np.where(np.isfinite(rel), rel, 0.0) * sign[:, None] * np.array([1.0, -1.0], np.float32)
    norm = np.linalg.norm(want, axis=1, keepdims=True)
    out[:, :25] = beta[:, None] * (want / np.maximum(norm, 1e-6) @ CELLS.T) * (norm > 1e-6)
    blind = norm[:, 0] <= 1e-6
    out[blind, prev[blind]] += beta[blind]
    i = factors[0]
    for j, b in enumerate(buttons):
        out[:, i + 1] = -2.5 * np.array([b not in names for names in named], np.float32)
        i += factors[1 + j]
    return out


class Motor(nn.Module):
    def __init__(self, factors, hidden=128):
        super().__init__()
        self.factors, self.nf, self.hidden = list(factors), sum(factors), hidden
        self.register_buffer("projection", torch.randn(768, 32, generator=torch.Generator().manual_seed(0)) / math.sqrt(768))
        self.visual = nn.Sequential(nn.Linear(1280, hidden), nn.SiLU())
        self.past = nn.Sequential(nn.Linear(5 * self.nf, hidden), nn.SiLU())
        self.context = nn.Sequential(nn.Linear(4 * hidden, hidden), nn.SiLU())
        self.target = nn.Linear(768, hidden)
        self.geometry = nn.Linear(17, hidden)
        self.action = nn.ModuleList([nn.Linear(self.nf, hidden), nn.Linear(5 * self.nf, hidden)])
        self.effect = nn.Sequential(nn.Linear(3 * hidden, hidden), nn.SiLU(), nn.Linear(hidden, 4))
        nn.init.zeros_(self.effect[-1].weight)
        nn.init.zeros_(self.effect[-1].bias)

    def onehot(self, pad):
        return torch.cat([F.one_hot(pad[..., i].long(), size) for i, size in enumerate(self.factors)], -1).float()

    @torch.no_grad()
    def observe(self, patches, cls, hw):
        rows, cols = int(hw[0]) // 16, int(hw[1]) // 16
        with torch.autocast(patches.device.type, enabled=False):
            grid = patches.float().reshape(len(patches), rows, cols, 768).permute(0, 3, 1, 2)
            pooled = F.adaptive_avg_pool2d(grid, (4, 4)).permute(0, 2, 3, 1).reshape(len(patches), 16, 768)
            return torch.cat([cls.float(), (pooled @ self.projection.float()).flatten(1)], -1).half()

    def features(self, visual, match, query, past_pad):
        visual, match, query = visual.float(), torch.nan_to_num(match.float()), query.float()
        visual = torch.cat([F.layer_norm(visual[..., :768], (768,)), F.layer_norm(visual[..., 768:], (512,))], -1)
        state = self.context(torch.cat([self.visual(visual).flatten(1), self.past(self.onehot(past_pad).flatten(1))], -1))
        if query.ndim == 2:
            query = query.unsqueeze(0).expand(len(visual), -1, -1)
        geometry = torch.cat([match.permute(0, 2, 1, 3).flatten(2), query[..., 768:]], -1)
        return F.silu(state[:, None] + self.target(F.layer_norm(query[..., :768], (768,))) + self.geometry(geometry))

    def forward(self, visual, match, query, past_pad, future_pad):
        state = self.features(visual, match, query, past_pad)
        pad = self.onehot(future_pad)
        action = torch.stack([self.action[0](pad[:, :, 0]), self.action[1](pad.flatten(2))], 2)
        state, action = torch.broadcast_tensors(state[:, None, :, None], action[:, :, None])
        return self.effect(torch.cat([state, action, state * action], -1))


class Critic(nn.Module):
    def __init__(self, factors, hidden=128):
        super().__init__()
        self.factors, self.hidden = list(factors), hidden
        self.heads = nn.ModuleDict()
        self.register_buffer("anchor", torch.empty(0), persistent=False)

    def ensure(self, key):
        if key not in self.heads:
            head = nn.Sequential(nn.Linear(self.hidden + 3 + sum(self.factors), self.hidden), nn.SiLU(), nn.Linear(self.hidden, 1))
            nn.init.zeros_(head[-1].weight)
            nn.init.constant_(head[-1].bias, 0.5)
            self.heads[key] = head.to(self.anchor.device)
        return self.heads[key]

    def forward(self, feature, pad, key):
        if key not in self.heads:
            return feature.new_full(pad.shape[:-1], 0.5)
        action = torch.cat([F.one_hot(pad[..., i].long(), size) for i, size in enumerate(self.factors)], -1).float()
        if pad.ndim == 3:
            feature = feature[:, None].expand(-1, pad.shape[1], -1)
        return self.heads[key](torch.cat([feature.float(), action], -1)).squeeze(-1)

    def load_state_dict(self, state_dict, strict=True, assign=False):
        for name in state_dict:
            if name.startswith("heads."):
                self.ensure(name.split(".")[1])
        return super().load_state_dict(state_dict, strict=strict, assign=assign)
