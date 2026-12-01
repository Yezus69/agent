import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import VJEPA2Model

NAME = "facebook/vjepa2-vitl-fpc64-256"


class VJEPA2Backbone:
    """Real-time streaming V-JEPA 2 ViT-L visual-physics backbone (H2 + H5)."""

    def __init__(self, device, batch_size=1, clip_t=8, hw=(256, 256), use_graph=True, name=NAME):
        self.device = torch.device(device)
        self.batch_size = int(batch_size)
        self.clip_t = int(clip_t)
        self.hw = tuple(hw)
        self.gh, self.gw = self.hw[0] // 16, self.hw[1] // 16
        self.ntub = self.clip_t // 2
        self.model = VJEPA2Model.from_pretrained(name, dtype=torch.float32).to(self.device, torch.bfloat16).eval().requires_grad_(False)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device, dtype=torch.bfloat16).view(1, 1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device, dtype=torch.bfloat16).view(1, 1, 3, 1, 1)
        self.ring = torch.zeros(self.batch_size, self.clip_t, 3, *self.hw, device=self.device, dtype=torch.bfloat16)
        self._tmp = torch.zeros(self.batch_size, self.clip_t - 1, 3, *self.hw, device=self.device, dtype=torch.bfloat16)
        self._has_init = torch.zeros(self.batch_size, dtype=torch.bool, device=self.device)
        self.graph = None
        self.static_out = None
        if use_graph and self.device.type == "cuda":
            s = torch.cuda.Stream(self.device)
            s.wait_stream(torch.cuda.current_stream(self.device))
            with torch.inference_mode(), torch.cuda.stream(s):
                for _ in range(3):
                    self.model(pixel_values_videos=self.ring, skip_predictor=True)
            torch.cuda.current_stream(self.device).wait_stream(s)
            self.graph = torch.cuda.CUDAGraph()
            with torch.inference_mode(), torch.cuda.graph(self.graph, stream=s):
                self.static_out = self.model(pixel_values_videos=self.ring, skip_predictor=True).last_hidden_state

    def reset(self, mask=None):
        if mask is None:
            self._has_init.zero_()
        else:
            m = torch.as_tensor(mask, device=self.device, dtype=torch.bool)
            self._has_init[m] = False

    def _prep_frame(self, frames):
        x = frames if torch.is_tensor(frames) else torch.from_numpy(np.ascontiguousarray(frames))
        if x.ndim == 3:
            x = x[None]
        if x.shape[-1] == 3:
            x = x.to(self.device, non_blocking=True).permute(0, 3, 1, 2).float().div_(255.0)
        else:
            x = x.to(self.device, non_blocking=True).float()
            if x.max() > 1.5:
                x = x.div_(255.0)
        if tuple(x.shape[-2:]) != self.hw:
            x = F.interpolate(x, self.hw, mode="bilinear", align_corners=False)
        return (x.to(torch.bfloat16).unsqueeze(1) - self.mean) / self.std

    @staticmethod
    def pool_spatial_4x4(out, ntub, gh, gw):
        # out: (B, ntub*gh*gw, 1024) -> last_4x4 (B, 16, 1024), delta_4x4 (B, 16, 1024)
        B, _, D = out.shape
        x = out.view(B, ntub, gh, gw, D)
        last = x[:, -1].permute(0, 3, 1, 2)
        first = x[:, 0].permute(0, 3, 1, 2)
        last_4 = F.adaptive_avg_pool2d(last, (4, 4)).flatten(2).transpose(1, 2)
        first_4 = F.adaptive_avg_pool2d(first, (4, 4)).flatten(2).transpose(1, 2)
        return last_4, last_4 - first_4

    @torch.inference_mode()
    def step(self, frames, first=None):
        f = self._prep_frame(frames)  # (B, 1, 3, H, W)
        B = f.shape[0]
        if first is not None:
            reset_m = torch.as_tensor(first, device=self.device, dtype=torch.bool) | ~self._has_init[:B]
        else:
            reset_m = ~self._has_init[:B]

        if B == self.batch_size and self.graph is not None:
            self._tmp.copy_(self.ring[:, 1:])
            self.ring[:, :-1].copy_(self._tmp)
            self.ring[:, -1:].copy_(f)
            if reset_m.any():
                self.ring[reset_m] = f[reset_m].expand(-1, self.clip_t, -1, -1, -1)
                self._has_init[reset_m] = True
            self.graph.replay()
            out = self.static_out
        else:
            ring = self.ring[:B].clone()
            ring[:, :-1] = self.ring[:B, 1:]
            ring[:, -1:] = f
            if reset_m.any():
                ring[reset_m] = f[reset_m].expand(-1, self.clip_t, -1, -1, -1)
                self._has_init[:B][reset_m] = True
            self.ring[:B].copy_(ring)
            out = self.model(pixel_values_videos=ring, skip_predictor=True).last_hidden_state

        last_4, delta_4 = self.pool_spatial_4x4(out.float(), self.ntub, self.gh, self.gw)
        return last_4, delta_4

    @torch.inference_mode()
    def encode_clip_batch(self, clips_bf16):
        # clips_bf16: (B, clip_t, 3, H, W) already normalized
        out = self.model(pixel_values_videos=clips_bf16, skip_predictor=True).last_hidden_state.float()
        return self.pool_spatial_4x4(out, self.ntub, self.gh, self.gw)


class FrozenProjector(nn.Module):
    """Frozen whitened PCA projection of V-JEPA 2 (last_4x4, delta_4x4) -> (16, 2*k) target space.

    Because this target space has zero learned parameters during WM/RL training,
    representational collapse is structurally impossible.
    """

    def __init__(self, d_in=1024, k_each=128):
        super().__init__()
        self.d_in = d_in
        self.k_each = k_each
        self.register_buffer("mean_last", torch.zeros(d_in))
        self.register_buffer("proj_last", torch.zeros(d_in, k_each))
        self.register_buffer("mean_delta", torch.zeros(d_in))
        self.register_buffer("proj_delta", torch.zeros(d_in, k_each))
        self.register_buffer("ready", torch.tensor(False))

    @torch.no_grad()
    def fit(self, last_tokens, delta_tokens, max_samples=150000):
        # last_tokens, delta_tokens: (..., 1024)
        xl = last_tokens.reshape(-1, self.d_in).float()
        xd = delta_tokens.reshape(-1, self.d_in).float()
        if len(xl) > max_samples:
            idx = torch.randperm(len(xl), device=xl.device)[:max_samples]
            xl, xd = xl[idx], xd[idx]
        for x, mbuf, pbuf in ((xl, self.mean_last, self.proj_last), (xd, self.mean_delta, self.proj_delta)):
            mu = x.mean(0)
            xc = x - mu
            cov = (xc.T @ xc) / len(xc)
            vals, vecs = torch.linalg.eigh(cov)
            top_v = vals.flip(0)[:self.k_each].clamp(min=1e-5)
            top_e = vecs.flip(1)[:, :self.k_each]
            mbuf.copy_(mu)
            pbuf.copy_(top_e / top_v.sqrt())
        self.ready.fill_(True)
        return self

    def forward(self, last_4, delta_4):
        zl = (last_4.float() - self.mean_last) @ self.proj_last
        zd = (delta_4.float() - self.mean_delta) @ self.proj_delta
        return torch.cat([zl, zd], dim=-1).clamp(-6.0, 6.0)
