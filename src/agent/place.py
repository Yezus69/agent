"""Places from pixels: a frozen visual embedding and an online codebook.

Games that expose no coordinates (a live shooter, a PC game without a
telemetry hook) still need "where am I" for the archive's cell key and
for progress along a chain. This module gives every frame a discrete
place code: DINOv2-small (frozen, already on disk) embeds the frame, and
an online codebook assigns the embedding to the nearest known centroid or
opens a new one when nothing is close. The code is what a MeasureSchema
with empty ``place_fields`` reads from ``m["place"]``.

A place code is a label, not a coordinate: two codes being numerically
close means nothing. Progress along a chain of codes is therefore the
chain index of the current code (monotone), see ``code_progress``.
"""

from __future__ import annotations

import json
from pathlib import Path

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


class PlaceCodebook:
    """Online nearest-centroid codebook over unit embeddings."""

    def __init__(self, threshold: float = 0.95, max_codes: int = 50_000, path: str | Path | None = None) -> None:
        self.threshold = float(threshold)
        self.max_codes = int(max_codes)
        self.centroids: np.ndarray | None = None
        self.counts: list[int] = []
        self.path = Path(path) if path else None
        if self.path and self.path.exists():
            self.load()

    def __len__(self) -> int:
        return 0 if self.centroids is None else int(self.centroids.shape[0])

    def assign(self, emb: np.ndarray, learn: bool = True) -> int:
        e = np.asarray(emb, dtype=np.float32).reshape(-1)
        if self.centroids is None or len(self) == 0:
            if not learn:
                return -1
            self.centroids = e[None].copy()
            self.counts = [1]
            return 0
        sims = self.centroids @ e
        j = int(np.argmax(sims))
        if sims[j] >= self.threshold or (not learn) or len(self) >= self.max_codes:
            if learn and sims[j] >= self.threshold:
                # running mean keeps the centroid representative; renormalize
                n = self.counts[j]
                self.centroids[j] = (self.centroids[j] * n + e) / (n + 1)
                self.centroids[j] /= (np.linalg.norm(self.centroids[j]) + 1e-8)
                self.counts[j] = n + 1
            return j
        self.centroids = np.concatenate([self.centroids, e[None]], axis=0)
        self.counts.append(1)
        return len(self) - 1

    def save(self) -> None:
        if self.path is None:
            return
        np.save(self.path.with_suffix(".npy"), self.centroids if self.centroids is not None else np.zeros((0, 1)))
        self.path.write_text(json.dumps({"threshold": self.threshold, "counts": self.counts}))

    def load(self) -> None:
        arr = np.load(self.path.with_suffix(".npy"))
        self.centroids = arr if arr.size else None
        meta = json.loads(self.path.read_text())
        self.counts = list(meta.get("counts", []))
        self.threshold = float(meta.get("threshold", self.threshold))


class PlaceCoder:
    """frame -> place code, for adapters without coordinates."""

    def __init__(self, embedder: PlaceEmbedder | None = None, codebook: PlaceCodebook | None = None) -> None:
        # `or` would drop an EMPTY codebook (len 0 is falsy) and with it its path and threshold
        self.embedder = embedder if embedder is not None else PlaceEmbedder()
        self.codebook = codebook if codebook is not None else PlaceCodebook()

    def __call__(self, frame: np.ndarray) -> int:
        return self.codebook.assign(self.embedder(frame)[0])

    def batch(self, frames: np.ndarray) -> list[int]:
        embs = self.embedder(frames)
        return [self.codebook.assign(e) for e in embs]


def code_progress(chain_codes, code: int, last_index: float = 0.0, lookahead: int = 6) -> float:
    """Progress along a chain of place codes: the highest chain index within
    [last-1, last+lookahead] whose code equals the current one, else the last
    known index. Monotone like ``progress_along`` but for labels."""
    n = len(chain_codes)
    if n == 0:
        return 0.0
    lo = max(0, int(last_index) - 1)
    hi = min(n - 1, int(last_index) + lookahead)
    best = None
    for i in range(hi, lo - 1, -1):
        if int(chain_codes[i]) == int(code):
            best = i
            break
    return float(best) if best is not None else float(min(last_index, n - 1))


__all__ = ["PlaceEmbedder", "PlaceCodebook", "PlaceCoder", "code_progress", "DINO_SMALL"]
