"""The eyes: a frozen visual embedding of every frame.

DINOv2-small (frozen, on disk) embeds a frame as grid-pooled patch features:
layout, not just semantics, so two frames embed alike when the same things
are in the same parts of the view. The pilot reads it, the replay keys its
places by it, the body remembers hazards and controller effects against it.
The eyes are the fixed sensory periphery: nothing downstream re-runs vision.
"""

from __future__ import annotations

import numpy as np

DINO_SMALL = "facebook/dinov2-with-registers-small"
DINO_SMALL_REV = "0d9846e56b43a21fa46d7f3f5070f0506a5795a9"


class PlaceEmbedder:
    """Frame (H,W,3 uint8) -> unit-norm embedding, batched on the GPU.

    Layout, not semantics: the global (CLS) token of a vision transformer
    says *what* is in view and barely moves as the player walks (0.94-0.98
    cosine across a whole field), so patch tokens are average-pooled onto
    a coarse grid and concatenated. Two frames embed alike when the same
    things are in the same parts of the view."""

    def __init__(self, device=None, model_id: str = DINO_SMALL, revision: str = DINO_SMALL_REV,
                 grid: tuple[int, int] = (3, 4), input_hw: tuple[int, int] = (126, 224)) -> None:
        import torch
        from transformers import AutoModel

        self.torch = torch
        self.device = device or (torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu"))
        self.model = AutoModel.from_pretrained(model_id, revision=revision, local_files_only=True).to(self.device).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)
        self.grid = tuple(grid)
        self.input_hw = tuple(input_hw)
        patch = int(getattr(self.model.config, "patch_size", 14))
        self.tokens_hw = (self.input_hw[0] // patch, self.input_hw[1] // patch)
        self.n_special = 1 + int(getattr(self.model.config, "num_register_tokens", 0))
        self.dim = int(self.model.config.hidden_size) * self.grid[0] * self.grid[1]

    def __call__(self, frames: np.ndarray) -> np.ndarray:
        """frames: (N,H,W,3) or (H,W,3) uint8 -> (N,dim) float32, unit norm."""
        x = np.asarray(frames)
        if x.ndim == 3:
            x = x[None]
        t = self.torch.from_numpy(np.ascontiguousarray(x)).to(self.device)
        return self.embed_tensor(t).float().cpu().numpy()

    def patches(self, frames: np.ndarray, input_hw: tuple[int, int] = (182, 322)) -> np.ndarray:
        """frames: (N,H,W,3) uint8 -> (N, gh, gw, hidden) float32 unit patch features at a finer input than the
        place embedding (13x23 patches at 182x322: ~14 px of a 320-wide picture each, ~10 ms on a 4090). The
        navigator's traversability memory reads these; nothing else does."""
        torch = self.torch
        x = np.asarray(frames)
        if x.ndim == 3:
            x = x[None]
        patch = int(getattr(self.model.config, "patch_size", 14))
        gh, gw = input_hw[0] // patch, input_hw[1] // patch
        with torch.no_grad():
            t = torch.from_numpy(np.ascontiguousarray(x)).to(self.device).permute(0, 3, 1, 2).float() / 255.0
            t = torch.nn.functional.interpolate(t, size=input_hw, mode="bilinear", align_corners=False)
            t = (t - self.mean) / self.std
            out = self.model(pixel_values=t).last_hidden_state
            p = out[:, self.n_special:self.n_special + gh * gw]
            p = torch.nn.functional.normalize(p, dim=-1)
        return p.reshape(x.shape[0], gh, gw, -1).float().cpu().numpy()

    @property
    def patch_dim(self) -> int:
        return int(self.model.config.hidden_size)

    def embed_tensor(self, frames_u8):
        """frames_u8: (N,H,W,3) uint8 tensor on any device -> (N,dim) float32 on this device."""
        torch = self.torch
        with torch.no_grad():
            t = frames_u8.to(self.device).permute(0, 3, 1, 2).float() / 255.0
            t = torch.nn.functional.interpolate(t, size=self.input_hw, mode="bilinear", align_corners=False)
            t = (t - self.mean) / self.std
            out = self.model(pixel_values=t).last_hidden_state
            patches = out[:, self.n_special:self.n_special + self.tokens_hw[0] * self.tokens_hw[1]]
            n, _, d = patches.shape
            grid = patches.reshape(n, self.tokens_hw[0], self.tokens_hw[1], d).permute(0, 3, 1, 2)
            pooled = torch.nn.functional.adaptive_avg_pool2d(grid, self.grid)     # (n, d, gh, gw)
            emb = torch.nn.functional.normalize(pooled.flatten(1), dim=-1)
        return emb.float()


__all__ = ["PlaceEmbedder", "DINO_SMALL"]
