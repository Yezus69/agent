"""Frozen pretrained eyes: DINOv2-S(+registers) features, available at t=0.

The agent stops spending its first hours learning to see. Features are
computed in-stream during collection (one batched forward per fleet tick)
and stored per episode, so no decoded-pixel cache ever exists and every
retrain downstream is minutes, not hours.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

DIM = 384
_SIDE = 168  # 12x12 patches at patch-14, matches the pinned v5 preproc size
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


def _weights_dir() -> Path:
    hub = Path.home() / ".cache" / "huggingface" / "hub"
    root = hub / "models--facebook--dinov2-with-registers-small" / "snapshots"
    snapshots = sorted(root.glob("*")) if root.exists() else []
    if not snapshots:
        raise FileNotFoundError(
            "DINOv2 weights not found in the HF cache; expected under "
            f"{root}"
        )
    return snapshots[-1]


def encoder_identity() -> str:
    """Stable identity of the encoder weights actually loaded — recorded
    per run so features are never silently mixed across revisions."""

    import hashlib

    weights = _weights_dir() / "model.safetensors"
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()
    return f"dinov2-with-registers-small:{_weights_dir().name}:{digest[:16]}"


class FrozenEncoder:
    """uint8 frames [B, H, W, 3] -> fp32 features [B, 384] (mean patch token)."""

    def __init__(self, device: str, *, microbatch_size: int | None = None) \
            -> None:
        from transformers import AutoModel

        if microbatch_size is not None and (
                isinstance(microbatch_size, bool)
                or not isinstance(microbatch_size, int)
                or microbatch_size <= 0):
            raise ValueError("microbatch_size must be a positive integer")
        self.device = torch.device(device)
        # BF16 CUDA kernels are observably batch-shape dependent.  Most legacy
        # callers retain their original throughput-oriented behavior, while a
        # numerically identity-bound consumer can pin one invariant shape.
        self.microbatch_size = microbatch_size
        self.model = (
            AutoModel.from_pretrained(_weights_dir(), local_files_only=True)
            .to(self.device, dtype=torch.bfloat16)
            .eval()
        )
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        registers = int(getattr(self.model.config, "num_register_tokens", 0))
        self._skip = 1 + registers  # CLS + register tokens
        mean = torch.tensor(_IMAGENET_MEAN, device=self.device).view(1, 3, 1, 1)
        std = torch.tensor(_IMAGENET_STD, device=self.device).view(1, 3, 1, 1)
        self._mean, self._std = mean, std

    @torch.no_grad()
    def _tokens(self, frames: np.ndarray) -> torch.Tensor:
        if frames.ndim == 3:
            frames = frames[None]
        if self.microbatch_size is not None \
                and len(frames) > self.microbatch_size:
            return torch.cat([
                self._tokens(frames[offset:offset + self.microbatch_size])
                for offset in range(0, len(frames), self.microbatch_size)
            ], dim=0)
        x = torch.from_numpy(np.ascontiguousarray(frames)).to(self.device)
        x = x.permute(0, 3, 1, 2).float().div_(255.0)
        x = F.interpolate(x, size=(_SIDE, _SIDE), mode="bilinear",
                          antialias=True)
        x = (x - self._mean) / self._std
        tokens = self.model(pixel_values=x.to(torch.bfloat16)).last_hidden_state
        return tokens[:, self._skip:, :]  # [B, 144, 384] patch tokens

    @torch.no_grad()
    def encode(self, frames: np.ndarray) -> np.ndarray:
        return self._tokens(frames).mean(dim=1).float().cpu().numpy()

    @torch.no_grad()
    def encode_full(self, frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(pooled [B,384], grid [B,9,384]) — 3x3 spatial means of the 12x12
        patch grid. The grid keeps WHERE; pooled keeps only WHAT (measured:
        pooled goal-conditioning does not steer)."""

        patches = self._tokens(frames)
        b = patches.shape[0]
        grid = patches.reshape(b, 12, 12, DIM).float()
        grid = grid.reshape(b, 3, 4, 3, 4, DIM).mean(dim=(2, 4))
        return (patches.mean(dim=1).float().cpu().numpy(),
                grid.reshape(b, 9, DIM).cpu().numpy())

    @torch.no_grad()
    def encode_paths(self, paths: list[Path], batch: int = 64) -> np.ndarray:
        from PIL import Image

        out = np.empty((len(paths), DIM), dtype=np.float32)
        for i in range(0, len(paths), batch):
            chunk = [np.asarray(Image.open(p).convert("RGB")) for p in
                     paths[i:i + batch]]
            out[i:i + len(chunk)] = self.encode(np.stack(chunk))
        return out
