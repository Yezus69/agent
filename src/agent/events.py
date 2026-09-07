"""Events from pixels, for any game: what the screen shows changing.

Three universal signals, none of them game-specific:
- a CUT: consecutive frames are not continuous (a level load, a death
  transition, a menu, a cutscene jump). The world moved without the
  avatar walking there.
- BLACK: the frame is (nearly) uniform: loading.
- a HUD change: a HUD is the part of the screen that stays put while the
  world moves. Its pixels have low temporal variance over a long window
  of MOVING-WORLD frames (a still avatar would make the whole screen look
  like HUD) AND edges in the time-averaged picture (a flat sky or lawn is
  constant too, but it has no structure; digits, icons and bars do); when
  such a pixel region changes, a counter, a bar or a message changed. What it means (a star collected, a coin, health lost)
  is for the mind to judge once from the before/after crops; from then
  on the same region changing the same way is the same event.
- a FREEZE: the picture stops changing for a while: a dialog box, a
  cutscene, a menu, or a body pushed against a wall. Flagged once at onset;
  the body's reflexes decide what to do about it.

The detector works on a small grey copy of every frame (45x80), per
instance, and is cheap enough to run every decision.
"""

from __future__ import annotations

import numpy as np

from agent.replay import FLAG_BLACK, FLAG_CUT, FLAG_FREEZE, FLAG_HUD


def small_gray(frames: np.ndarray, hw: tuple[int, int] = (45, 80)) -> np.ndarray:
    """(N,H,W,3) uint8 -> (N,h,w) float32 grey, area-resampled (cv2: ~10x faster than numpy means)."""
    import cv2
    N, H, W, _ = frames.shape
    h, w = hw
    out = np.empty((N, h, w), dtype=np.float32)
    for i in range(N):
        g = cv2.cvtColor(np.ascontiguousarray(frames[i]), cv2.COLOR_RGB2GRAY)
        out[i] = cv2.resize(g, (w, h), interpolation=cv2.INTER_AREA)
    return out


class EventDetector:
    def __init__(self, n_inst: int, hw: tuple[int, int] = (45, 80), *, cut_diff: float = 90.0,
                 black_mean: float = 12.0, hud_var_max: float = 60.0, hud_grad_min: float = 12.0, hud_change_min: float = 25.0,
                 hud_min_pixels: int = 3, warmup: int = 300, ema: float = 0.995, moving_min: float = 3.0,
                 freeze_diff: float = 1.0, freeze_steps: int = 30, fade_lum: float = 6.0, hud_max_area: float = 0.25) -> None:
        self.N = int(n_inst)
        self.hw = hw
        self.cut_diff = float(cut_diff)
        self.black_mean = float(black_mean)
        self.hud_var_max = float(hud_var_max)
        self.hud_grad_min = float(hud_grad_min)
        self.hud_change_min = float(hud_change_min)
        self.hud_min_pixels = int(hud_min_pixels)
        self.warmup = int(warmup)
        self.ema = float(ema)
        self.prev = np.zeros((self.N, *hw), dtype=np.float32)
        self.have_prev = np.zeros(self.N, dtype=bool)
        # temporal variance of every pixel, shared across instances (one game, one HUD layout)
        self.var = np.full(hw, 1e4, dtype=np.float32)
        self.mean = np.zeros(hw, dtype=np.float32)          # time-averaged picture (moving frames only)
        self.seen = 0
        self.last_hud_box: list[tuple | None] = [None] * self.N
        self.moving_min = float(moving_min)      # mean abs frame diff below which the world is "still"
        self.fade_lum = float(fade_lum)          # mean-luminance change that marks a fade/flash, not a HUD event
        self.hud_max_area = float(hud_max_area)  # a HUD change's bounding box may cover at most this screen share
        self.freeze_diff = float(freeze_diff)
        self.freeze_steps = int(freeze_steps)
        self.still_for = np.zeros(self.N, dtype=np.int64)
        self.frozen = np.zeros(self.N, dtype=bool)

    @property
    def hud_mask(self) -> np.ndarray:
        """Pixels that hardly ever change while play continues AND sit on structure in the
        average picture (the HUD): a constant lawn is not a counter."""
        if self.seen < self.warmup:
            return np.zeros(self.hw, dtype=bool)
        gy, gx = np.gradient(self.mean)
        g = np.sqrt(gy * gy + gx * gx)
        # dilate by one pixel so the flat interior of a digit or a bar counts with its edges
        d = g.copy()
        d[1:] = np.maximum(d[1:], g[:-1])
        d[:-1] = np.maximum(d[:-1], g[1:])
        d[:, 1:] = np.maximum(d[:, 1:], d[:, :-1])
        d[:, :-1] = np.maximum(d[:, :-1], d[:, 1:])
        return (self.var < self.hud_var_max) & (d > self.hud_grad_min)

    def reset(self, i: int) -> None:
        self.have_prev[i] = False

    def update(self, frames: np.ndarray, feat_cos: np.ndarray | None = None,
               cut_cos: float = 0.4) -> tuple[np.ndarray, list[dict]]:
        """frames (N,H,W,3) uint8 -> (flags per instance (uint8), details per instance).
        Details: {'cut': float, 'black': bool, 'hud': (y0,y1,x0,x1)|None, 'hud_delta': float, 'freeze': bool}.
        ``feat_cos`` (N,), optional: cosine between this frame's and the previous frame's eye features;
        a drop below ``cut_cos`` is a cut too (a scene that swaps without a black frame, e.g. the mock's door)."""
        g = small_gray(frames, self.hw)
        flags = np.zeros(self.N, dtype=np.uint8)
        details: list[dict] = []
        diff = np.abs(g - self.prev)
        mean_diff = diff.mean(axis=(1, 2))
        mean_lum = g.mean(axis=(1, 2))
        mask = self.hud_mask
        for i in range(self.N):
            d: dict = {"cut": float(mean_diff[i]), "black": bool(mean_lum[i] < self.black_mean), "hud": None, "hud_delta": 0.0,
                       "freeze": False}
            if d["black"]:
                flags[i] |= FLAG_BLACK
            # freeze: the picture stopped changing (a dialog, a cutscene pause, a menu); flagged once at onset
            if self.have_prev[i] and mean_diff[i] < self.freeze_diff and not d["black"]:
                self.still_for[i] += 1
                if self.still_for[i] == self.freeze_steps:
                    flags[i] |= FLAG_FREEZE
                    d["freeze"] = True
                    self.frozen[i] = True
            else:
                self.still_for[i] = 0
                self.frozen[i] = False
            if self.have_prev[i]:
                cos_cut = feat_cos is not None and float(feat_cos[i]) < cut_cos
                if mean_diff[i] > self.cut_diff or cos_cut or (d["black"] != bool(self.prev[i].mean() < self.black_mean)):
                    flags[i] |= FLAG_CUT
                elif mask.any() and abs(float(mean_lum[i]) - float(self.prev[i].mean())) < self.fade_lum:
                    # a global luminance shift (a fade to black before a death, a flash) changes every HUD
                    # pixel too; it is not a counter changing (live: the death fade became the most
                    # frequent "progress" event and the objectives it made were drowning sites)
                    changed = (diff[i] > self.hud_change_min) & mask
                    n = int(changed.sum())
                    if n >= self.hud_min_pixels:
                        ys, xs = np.nonzero(changed)
                        box = (int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1)
                        area = (box[1] - box[0]) * (box[3] - box[2])
                        if area <= self.hud_max_area * self.hw[0] * self.hw[1]:     # a counter, not the whole screen
                            d["hud"] = box
                            d["hud_delta"] = float((g[i] - self.prev[i])[changed].mean())   # signed: lit or dimmed
                            flags[i] |= FLAG_HUD
                            self.last_hud_box[i] = d["hud"]
            details.append(d)
        # learn the variance map from continuous MOVING frames only: cuts would make everything look volatile,
        # and a still world would make everything look like HUD
        cont = [i for i in range(self.N) if self.have_prev[i] and not (flags[i] & (FLAG_CUT | FLAG_BLACK))
                and mean_diff[i] >= self.moving_min]
        if cont:
            dd = (diff[cont] ** 2).mean(axis=0)
            gm = g[cont].mean(axis=0)
            if self.seen == 0:
                self.var[:] = dd
                self.mean[:] = gm
            else:
                self.var = self.ema * self.var + (1.0 - self.ema) * dd
                self.mean = self.ema * self.mean + (1.0 - self.ema) * gm
            self.seen += 1
        self.prev = g
        self.have_prev[:] = True
        return flags, details

    def hud_box_full_res(self, box: tuple, frame_hw: tuple[int, int]) -> tuple[int, int, int, int]:
        """Map a small-grid box to full-resolution pixel coordinates with a margin."""
        y0, y1, x0, x1 = box
        H, W = frame_hw
        fy, fx = H / self.hw[0], W / self.hw[1]
        return (max(0, int((y0 - 1) * fy)), min(H, int((y1 + 1) * fy)), max(0, int((x0 - 1) * fx)), min(W, int((x1 + 1) * fx)))


__all__ = ["EventDetector", "small_gray"]
