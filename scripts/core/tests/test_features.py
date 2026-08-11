"""Golden tests for invariant-shape frozen visual encoding.

The default suite exercises the contract with the cached startup frames and a
small deterministic stand-in model.  ``--real`` additionally runs the same
max-absolute-difference bar through the locally cached DINOv2 weights on an
RTX 4090; it is intentionally explicit because that check requires the model
cache and GPU runtime.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[3]
CORE = ROOT / "scripts" / "core"
if str(CORE) not in sys.path:
    sys.path.insert(0, str(CORE))

from features import FrozenEncoder  # noqa: E402


CACHED_FRAMES = ROOT / "binaries" / "reference" / "startup_v2" / "frames.npy"
PARITY_FRAME_INDICES = (0, 5, 10, 15)
BATCH_PARITY_MAX_ABS_DIFF = 1e-6


class _BatchSensitiveModel:
    """Cheap stand-in that makes an accidental batch-N forward obvious."""

    def __init__(self) -> None:
        self.batch_sizes: list[int] = []

    def __call__(self, *, pixel_values: torch.Tensor) -> SimpleNamespace:
        batch = len(pixel_values)
        self.batch_sizes.append(batch)
        # Deliberately inject the forward batch size into every token.  The
        # singleton pin removes this term from batch-1 versus batch-N parity.
        values = pixel_values.mean(dim=(1, 2, 3), keepdim=True).float()
        values = values.reshape(batch, 1, 1).expand(batch, 6, 8) + batch
        return SimpleNamespace(last_hidden_state=values)


def _stand_in_encoder() -> FrozenEncoder:
    encoder = object.__new__(FrozenEncoder)
    encoder.device = torch.device("cpu")
    encoder.microbatch_size = 1
    encoder.model = _BatchSensitiveModel()
    encoder._skip = 2
    encoder._mean = torch.zeros((1, 3, 1, 1))
    encoder._std = torch.ones((1, 3, 1, 1))
    return encoder


def _frames() -> np.ndarray:
    cached = np.load(CACHED_FRAMES, mmap_mode="r", allow_pickle=False)
    return np.asarray(cached[list(PARITY_FRAME_INDICES)]).copy()


def _max_abs_diff(left: torch.Tensor, right: torch.Tensor) -> float:
    return float(torch.max(torch.abs(left.float() - right.float())).item())


def test_singleton_microbatch_is_batch_shape_invariant_on_cached_frames() \
        -> None:
    frames = _frames()
    unpinned = _stand_in_encoder()
    unpinned.microbatch_size = None
    raw_batch_n = unpinned._tokens(frames)
    raw_batch_1 = torch.cat([
        unpinned._tokens(frame) for frame in frames], dim=0)
    assert _max_abs_diff(raw_batch_1, raw_batch_n) \
        > BATCH_PARITY_MAX_ABS_DIFF

    encoder = _stand_in_encoder()
    batch_n = encoder._tokens(frames)
    batch_1 = torch.cat([encoder._tokens(frame) for frame in frames], dim=0)
    max_abs_diff = _max_abs_diff(batch_1, batch_n)

    assert encoder.model.batch_sizes == [1] * (2 * len(frames))
    assert max_abs_diff <= BATCH_PARITY_MAX_ABS_DIFF, max_abs_diff


def real_cached_frame_parity() -> float:
    """Return the real DINO max-abs diff or fail the permanent strict bar."""

    from harness import pick_4090

    frames = _frames()
    encoder = FrozenEncoder(pick_4090(), microbatch_size=1)
    batch_n = encoder._tokens(frames)
    batch_1 = torch.cat([encoder._tokens(frame) for frame in frames], dim=0)
    max_abs_diff = _max_abs_diff(batch_1, batch_n)
    assert max_abs_diff <= BATCH_PARITY_MAX_ABS_DIFF, max_abs_diff
    return max_abs_diff


if __name__ == "__main__":
    test_singleton_microbatch_is_batch_shape_invariant_on_cached_frames()
    if "--real" in sys.argv[1:]:
        print(f"real cached-frame max_abs_diff={real_cached_frame_parity():.9g}")
    print("features tests pass")
