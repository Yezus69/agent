import numpy as np
import torch
import torch.nn.functional as tf
from transformers import AutoModel

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def prep(rgb, device=None, long_side=320):
    x = rgb if torch.is_tensor(rgb) else torch.from_numpy(np.ascontiguousarray(rgb))
    if x.ndim == 3:
        x = x[None]
    x = x.to(device or x.device, non_blocking=True).permute(0, 3, 1, 2).float().div_(255)
    hw = x.shape[-2:]
    s = long_side / max(hw)
    hw2 = tuple(max(16, round(v * s / 16) * 16) for v in hw)
    if hw2 != tuple(hw):
        x = tf.interpolate(x, hw2, mode="bilinear", antialias=True, align_corners=False)
    return (x - MEAN.to(x)) / STD.to(x)


class Encoder:
    def __init__(self, device, hw=(240, 320), name="facebook/dinov3-vitb16-pretrain-lvd1689m", compile=True):
        self.device = torch.device(device)
        self.hw = tuple(hw)
        self.R, self.C = hw[0] // 16, hw[1] // 16
        self.P = self.R * self.C
        self.model = AutoModel.from_pretrained(name, dtype=torch.bfloat16).to(self.device).eval().requires_grad_(False)
        self.fwd = self.model
        self.compiled = False
        self.static_in = torch.zeros(1, 3, *self.hw, device=self.device, dtype=torch.bfloat16)
        if compile:
            try:
                fwd = torch.compile(self.model)
                fwd(pixel_values=self.static_in)
                self.fwd, self.compiled = fwd, True
            except Exception:
                torch._dynamo.reset()
        s = torch.cuda.Stream(self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            for _ in range(3):
                self.fwd(pixel_values=self.static_in)
        torch.cuda.current_stream(self.device).wait_stream(s)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=s):
            self.static_out = self.fwd(pixel_values=self.static_in).last_hidden_state

    @torch.no_grad()
    def __call__(self, x):
        out = self.model(pixel_values=x.to(torch.bfloat16)).last_hidden_state
        return out[:, 5:], out[:, 0]

    @torch.no_grad()
    def one(self, rgb):
        self.static_in.copy_(prep(rgb, self.device))
        self.graph.replay()
        return self.static_out[:, 5:].clone(), self.static_out[:, 0].clone()


def _pca(x, k, floor):
    n, d = x.shape
    mu = torch.zeros(d, device=x.device)
    cov = torch.zeros(d, d, device=x.device)
    for c in x.split(65536):
        mu += c.float().sum(0)
    mu /= n
    for c in x.split(65536):
        c = c.float() - mu
        cov.addmm_(c.T, c)
    lam, v = torch.linalg.eigh(cov / (n - 1))
    lam, v = lam.flip(0)[:k].clamp_min(0), v.flip(1)[:, :k]
    if floor is not None:
        v = v / lam.clamp_min(floor * lam[0]).sqrt()
    return mu, v.contiguous()


class PCA:
    def fit(self, X, cls, patch_dim=128, cls_dim=192, mean_dim=64, whiten_floor=0.01):
        self.mu_p, self.W_p = _pca(X.reshape(-1, X.shape[-1]), patch_dim, whiten_floor)
        self.mu_c, self.W_c = _pca(cls, cls_dim, None)
        self.mu_m, self.W_m = _pca(torch.cat([c.float().mean(1) for c in X.split(256)]), mean_dim, None)
        return self

    @torch.no_grad()
    def __call__(self, X, cls):
        X = X.float()
        F = (X - self.mu_p) @ self.W_p
        c = (cls.float() - self.mu_c) @ self.W_c
        m = (X.mean(1) - self.mu_m) @ self.W_m
        desc = tf.normalize(torch.cat([c, m], 1), dim=1)
        return F.half(), c.half(), desc.half()

    def save(self, path):
        torch.save({k: v.cpu() for k, v in vars(self).items()}, path)

    @staticmethod
    def load(path, device):
        p = PCA()
        vars(p).update({k: v.to(device) for k, v in torch.load(path).items()})
        return p
