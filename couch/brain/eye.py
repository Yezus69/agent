import numpy as np
import torch
import torch.nn.functional as F

from couch.brain.perception import MEAN, STD, StreamNorm, projection

DINO_NAME = "facebook/dinov3-vitb16-pretrain-lvd1689m"
VJEPA_NAME = "facebook/vjepa2-vitl-fpc64-256"


class DualEye:
    def __init__(self, device, n_streams=1, hw=128, clip_t=4, d=128, seed=0, n0=4.0, graph=None, chunk=64,
                 dino=None, vjepa=None):
        self.dev = torch.device(device)
        self.n, self.hw, self.T, self.d, self.chunk = int(n_streams), int(hw), int(clip_t), int(d), int(chunk)
        self.seed, self.n0 = int(seed), float(n0)
        self.g = self.hw // 16
        assert self.g == 8 and self.T % 2 == 0 and self.T >= 4
        if dino is None:
            from transformers import AutoModel
            dino = AutoModel.from_pretrained(DINO_NAME, dtype=torch.bfloat16, attn_implementation="sdpa")
            dino = dino.to(self.dev).eval().requires_grad_(False)
        if vjepa is None:
            from transformers import VJEPA2Model
            vjepa = VJEPA2Model.from_pretrained(VJEPA_NAME, dtype=torch.bfloat16, attn_implementation="sdpa")
            vjepa = vjepa.to(self.dev).eval().requires_grad_(False)
        self.dino, self.vjepa = dino, vjepa
        self.n_reg = int(getattr(dino.config, "num_register_tokens", 4))
        self.R_s = projection(seed, dino.config.hidden_size, d).to(self.dev)
        self.R_m = projection(seed + 1009, vjepa.config.hidden_size, d).to(self.dev)
        self.norm_s = StreamNorm(self.n, d, n0, self.dev)
        self.norm_m = StreamNorm(self.n, d, n0, self.dev)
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
                self.dino(pixel_values=self.ring[:, -1])
                self.vjepa(pixel_values_videos=self.ring, skip_predictor=True)
        torch.cuda.current_stream(self.dev).wait_stream(s)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=s):
            self._out_d = self.dino(pixel_values=self.ring[:, -1]).last_hidden_state
            self._out_v = self.vjepa(pixel_values_videos=self.ring, skip_predictor=True).last_hidden_state

    def _prep(self, frames):
        x = frames if torch.is_tensor(frames) else torch.from_numpy(np.ascontiguousarray(frames))
        x = (x[None] if x.ndim == 3 else x).to(self.dev, non_blocking=True).permute(0, 3, 1, 2).float().div_(255.0)
        if tuple(x.shape[-2:]) != (self.hw, self.hw):
            x = F.interpolate(x, (self.hw, self.hw), mode="bilinear", align_corners=False)
        return ((x - self.mean) / self.std).to(torch.bfloat16)

    def reset(self, mask=None):
        m = torch.ones(self.n, dtype=torch.bool, device=self.dev) if mask is None else torch.as_tensor(mask, device=self.dev).bool()
        self.refill |= m
        self.norm_s.restart(m)
        self.norm_m.restart(m)

    @torch.no_grad()
    def step(self, frames, new=None, update_norm=True):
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
            od, ov = self._out_d.float(), self._out_v.float()
        else:
            od = torch.cat([self.dino(pixel_values=f[i:i + self.chunk]).last_hidden_state
                            for i in range(0, self.n, self.chunk)]).float()
            ov = torch.cat([self.vjepa(pixel_values_videos=self.ring[i:i + self.chunk], skip_predictor=True).last_hidden_state
                            for i in range(0, self.n, self.chunk)]).float()
        ps = od[:, 1 + self.n_reg:, :] @ self.R_s
        v = ov.view(self.n, self.T // 2, 64, -1)
        pm = (v[:, -1] - v[:, 0]) @ self.R_m
        S = self.norm_s(ps, update=update_norm)
        M = self.norm_m(pm, update=update_norm)
        V = F.normalize(S, dim=-1)
        return S, M, V

    @torch.no_grad()
    def encode_goal(self, frames, streams=None):
        f = self._prep(frames)
        od = torch.cat([self.dino(pixel_values=f[i:i + self.chunk]).last_hidden_state
                        for i in range(0, f.shape[0], self.chunk)]).float()
        ps = od[:, 1 + self.n_reg:, :] @ self.R_s
        idx = torch.arange(f.shape[0], device=self.dev) if streams is None else torch.as_tensor(streams, device=self.dev).long()
        S = self.norm_s(ps, idx=idx, update=False)
        return S, F.normalize(S, dim=-1)

    def state_dict(self):
        return {
            "R_s": self.R_s.cpu(), "R_m": self.R_m.cpu(), "seed": self.seed, "n0": self.n0, "d": self.d,
            "hw": self.hw, "T": self.T,
            "prior_s": [self.norm_s.pmean.cpu(), self.norm_s.psq.cpu(), self.norm_s.pn.cpu()],
            "prior_m": [self.norm_m.pmean.cpu(), self.norm_m.psq.cpu(), self.norm_m.pn.cpu()],
        }

    def load_state_dict(self, sd):
        self.R_s = sd["R_s"].to(self.dev)
        self.R_m = sd["R_m"].to(self.dev)
        for nm, key in ((self.norm_s, "prior_s"), (self.norm_m, "prior_m")):
            if key in sd:
                nm.pmean, nm.psq, nm.pn = (t.to(self.dev, torch.float64) for t in sd[key])
        self.reset()
