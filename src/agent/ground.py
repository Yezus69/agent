"""How the picture moves when the body moves: the frame-only ground of navigation.

Three instruments, all cheap (CPU, a few ms at 320 px) and game-agnostic:

* `GroundMotion` fits, every decision, one homography that carries the previous picture's background onto the
  current one (sparse KLT corners, forward-backward checked, RANSAC) and reports how well it fits. A destination
  chosen on the screen is carried by these homographies: it survives leaving the frame, occlusion by the body,
  and untextured ground, which a pixel tracker does not. A camera cut is a decision the background cannot be
  carried across.
* `BodyTrack` keeps the controlled body's screen position between the slow mind's looks, carried by the flow
  inside its box. (Discovering the body from motion statistics alone was tried and refuted on this game: under a
  following camera the body is as screen-fixed as the interface, and every plane the homography misses moves
  with the stick too. The mind that chooses destinations can see which thing it controls.)
* `ServoModel` learns, by recursive least squares on every moving decision, the linear map from the stick to
  the body's velocity relative to the ground (in screen pixels at the feet), and chooses the stick direction
  whose predicted motion best aligns with a screen-space error. Under a follow camera the map is anisotropic
  (forward motion moves the ground under the feet far less than sideways motion); the servo needs only its
  directions.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Motion:
    H: np.ndarray | None          # 3x3, NORMALISED coordinates (x/w, y/h): p_cur ~ H p_prev
    tracked: int = 0
    inliers: int = 0
    ratio: float = 0.0            # inliers / tracked: the fit's confidence (>= 0.8: sub-pixel; < 0.4: unusable)
    shift: float = 0.0            # median displacement of the tracked corners, px at the working width
    failed: bool = False          # no fit this decision (a wall of one colour, a swing too fast, a cut): carry as is
    cut: bool = False             # the owner of this motion knows the picture was cut (a scene change, a load)
    still: bool = False           # the picture did not move

    @property
    def ok(self) -> bool:
        return self.H is not None and not self.cut

    def carry(self, p) -> np.ndarray:
        """Carry a normalised point through this decision (identity when the fit is missing)."""
        if self.H is None:
            return np.asarray(p, dtype=np.float64)
        q = self.H @ np.array([p[0], p[1], 1.0])
        if abs(q[2]) < 1e-9:
            return np.asarray(p, dtype=np.float64)
        return q[:2] / q[2]


class GroundMotion:
    """One instance's frame-to-frame background homography."""

    CELLS = (3, 4)
    PER_CELL = 25
    MIN_TRACKED = 12
    MIN_RATIO = 0.35
    STILL_PX = 0.5

    def __init__(self, width: int = 320) -> None:
        self.width = int(width)
        self.prev: np.ndarray | None = None
        self.prev_corners: np.ndarray | None = None
        self.h = self.w = 0
        self.last = Motion(None, failed=True)
        self.lk = dict(winSize=(15, 15), maxLevel=3,
                       criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.02))
        # screen-fixed evidence: corners that did not move while the background did (an interface, a counter,
        # an animated icon that the variance-based HUD mask misses); coarse cells, decays slowly
        self.FIXED = (9, 16)
        self.fixed = np.zeros(self.FIXED, dtype=np.float32)

    def gray(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        if w != self.width:
            frame = cv2.resize(frame, (self.width, round(h * self.width / w)), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)

    def _mask(self, exclude, hud) -> np.ndarray:
        h, w = self.h, self.w
        m = np.full((h, w), 255, np.uint8)
        m[:2] = m[-2:] = 0
        m[:, :2] = m[:, -2:] = 0
        if hud is not None:
            m[cv2.resize(hud.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0] = 0
        for box in exclude or ():
            if box is None:
                continue
            x0, y0, x1, y1 = (np.asarray(box, float) * [w, h, w, h]).astype(int)
            m[max(0, y0 - 4):y1 + 4, max(0, x0 - 4):x1 + 4] = 0
        return m

    def _corners(self, g: np.ndarray, mask: np.ndarray) -> np.ndarray:
        h, w = g.shape
        rows, cols = self.CELLS
        found = []
        for r in range(rows):
            for c in range(cols):
                ys, ye, xs, xe = r * h // rows, (r + 1) * h // rows, c * w // cols, (c + 1) * w // cols
                p = cv2.goodFeaturesToTrack(g[ys:ye, xs:xe], self.PER_CELL, 0.01, 4, mask=mask[ys:ye, xs:xe], blockSize=3)
                if p is not None:
                    found.append(p[:, 0] + [xs, ys])
        return (np.concatenate(found) if found else np.empty((0, 2))).astype(np.float32)

    def reset(self) -> None:
        self.prev = None
        self.prev_corners = None
        self.last = Motion(None, failed=True)

    @property
    def fixed_mask(self) -> np.ndarray:
        """Coarse boolean mask of screen-fixed cells (rows, cols of FIXED)."""
        return self.fixed > 0.5

    def step(self, frame: np.ndarray, exclude=(), hud: np.ndarray | None = None) -> Motion:
        """Background motion from the previous frame given to `step` to this one."""
        g = self.gray(frame)
        self.h, self.w = g.shape
        mask = self._mask(exclude, hud)
        if self.prev is None:
            self.prev, self.prev_corners = g, self._corners(g, mask)
            self.last = Motion(None, failed=True)
            return self.last
        p0 = self.prev_corners
        if p0 is None or len(p0) < self.MIN_TRACKED:
            p0 = self._corners(self.prev, mask)
        motion = Motion(None)
        if len(p0) >= self.MIN_TRACKED:
            p0 = p0.reshape(-1, 1, 2)
            p1, st, _ = cv2.calcOpticalFlowPyrLK(self.prev, g, p0, None, **self.lk)
            p0b, stb, _ = cv2.calcOpticalFlowPyrLK(g, self.prev, p1, None, **self.lk)
            ok = (st[:, 0] == 1) & (stb[:, 0] == 1) & (np.linalg.norm(p0b[:, 0] - p0[:, 0], axis=1) < 1.0)
            motion.tracked = int(ok.sum())
            if motion.tracked >= self.MIN_TRACKED:
                a, b = p0[ok, 0], p1[ok, 0]
                d = np.linalg.norm(b - a, axis=1)
                motion.shift = float(np.median(d))
                if motion.shift > 2.0:
                    fr, fc = self.FIXED
                    cells = (np.minimum((a[:, 1] * fr / self.h).astype(int), fr - 1),
                             np.minimum((a[:, 0] * fc / self.w).astype(int), fc - 1))
                    hit = np.zeros(self.FIXED, np.float32)
                    cnt = np.zeros(self.FIXED, np.float32)
                    np.add.at(hit, cells, (d < 0.5).astype(np.float32))
                    np.add.at(cnt, cells, 1.0)
                    seen = cnt > 0
                    self.fixed[seen] = 0.9 * self.fixed[seen] + 0.1 * (hit[seen] / cnt[seen])
                Hpx, inl = cv2.findHomography(a, b, cv2.RANSAC, 1.5)
                if Hpx is not None and inl is not None:
                    motion.inliers = int(inl.sum())
                    motion.ratio = motion.inliers / motion.tracked
                    if motion.inliers >= self.MIN_TRACKED and motion.ratio >= self.MIN_RATIO:
                        S = np.diag([1.0 / self.w, 1.0 / self.h, 1.0])
                        motion.H = S @ Hpx @ np.linalg.inv(S)
        motion.failed = motion.H is None
        motion.still = motion.H is not None and motion.shift < self.STILL_PX
        self.prev = g
        self.prev_corners = self._corners(g, mask)
        self.last = motion
        return motion


class BodyTrack:
    """Where the controlled body is on the screen, between the slow mind's looks.

    The mind names the body (a box and the point between its feet) each time it picks a destination; in between,
    the box is carried by the flow inside it, so a fixed camera sees it walk across the picture and a following
    camera sees it stay. Trust decays until the next look; a camera cut ends it."""

    def __init__(self, width: int = 320, hold: int = 400) -> None:
        self.width = int(width)
        self.hold = int(hold)
        self.flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
        self.box: np.ndarray | None = None       # normalised xyxy
        self.feet: np.ndarray | None = None      # normalised (x, y)
        self.age = 0                             # decisions since the mind's last look
        self.prev: np.ndarray | None = None

    def look(self, box, feet) -> None:
        """The mind saw the body here (normalised coordinates of the frame it looked at)."""
        self.box = np.asarray(box, dtype=np.float64).copy()
        self.feet = np.asarray(feet, dtype=np.float64).copy()
        self.age = 0

    def lose(self) -> None:
        self.box = self.feet = None
        self.prev = None

    def step(self, gray: np.ndarray, motion: Motion) -> None:
        prev, self.prev = self.prev, gray
        if self.box is None:
            return
        self.age += 1
        if motion.cut:
            self.lose()
            return
        if prev is None or motion.still:
            return
        h, w = gray.shape
        x0, y0, x1, y1 = np.clip((self.box * [w, h, w, h]).astype(int), 0, [w, h, w, h])
        if x1 - x0 < 4 or y1 - y0 < 4:
            return
        # the flow inside the box, weighted by texture (the body's own pixels, not the flat ground between them)
        flow = self.flow.calc(prev, gray, None)
        g = gray[y0:y1, x0:x1]
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        tw = np.minimum(np.hypot(gx, gy) / 60.0, 1.0)
        if tw.sum() < 4:
            return
        f = flow[y0:y1, x0:x1]
        d = np.array([(f[..., 0] * tw).sum(), (f[..., 1] * tw).sum()]) / tw.sum() / [w, h]
        self.box = self.box + np.r_[d, d]
        self.feet = self.feet + d

    @property
    def known(self) -> bool:
        return self.box is not None and self.age <= self.hold

    def summary(self) -> dict:
        return dict(box=None if self.box is None else np.round(self.box, 3).tolist(), age=self.age)


class ServoModel:
    """v = M u: the body's velocity relative to the ground (px at the working width, at the feet) per unit stick."""

    DIRS = np.array([(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)], dtype=np.float64)
    DIRS /= np.linalg.norm(DIRS, axis=1, keepdims=True)

    def __init__(self, forget: float = 0.995, min_samples: int = 30) -> None:
        self.forget = float(forget)
        self.min_samples = int(min_samples)
        self.P = np.eye(2) * 100.0            # RLS covariance over the stick (2)
        self.M = np.zeros((2, 2))             # rows: stick component -> px velocity; used as v = u @ M
        self.n = 0
        self.residual = 0.0                   # EMA of |v - M u| on moving samples
        self.gain = 0.0                       # EMA of predicted speed on moving samples

    def update(self, u: np.ndarray, v: np.ndarray) -> None:
        """One moving decision: stick vector `u` (unit-ish) produced body velocity `v` (px)."""
        u = np.asarray(u, dtype=np.float64)
        v = np.asarray(v, dtype=np.float64)
        if np.linalg.norm(u) < 0.3 or not np.isfinite(v).all():
            return
        Pu = self.P @ u
        k = Pu / (self.forget + u @ Pu)
        err = v - u @ self.M
        self.M += np.outer(k, err)
        self.P = (self.P - np.outer(k, Pu)) / self.forget
        self.n += 1
        pred = u @ self.M
        self.residual = 0.95 * self.residual + 0.05 * float(np.linalg.norm(v - pred))
        self.gain = 0.95 * self.gain + 0.05 * float(np.linalg.norm(pred))

    @property
    def ready(self) -> bool:
        return self.n >= self.min_samples and self.gain > 1.0

    def predict(self, u) -> np.ndarray:
        return np.asarray(u, dtype=np.float64) @ self.M

    def choose(self, error_px: np.ndarray, current: int | None = None, margin: float = 0.08) -> int:
        """Direction index (0-7, ServoModel.DIRS order) whose predicted motion best aligns with `error_px`;
        keeps `current` unless another direction is better by `margin` in cosine."""
        e = np.asarray(error_px, dtype=np.float64)
        en = np.linalg.norm(e)
        if en < 1e-6:
            return 0 if current is None else current
        pred = self.DIRS @ self.M                                   # (8, 2)
        pn = np.linalg.norm(pred, axis=1) + 1e-6
        score = (pred @ e) / (pn * en) + 0.02 * pn / pn.max()       # alignment, speed as a tie-break
        best = int(np.argmax(score))
        if current is not None and 0 <= current < 8 and score[best] - score[current] < margin:
            return current
        return best

    def summary(self) -> dict:
        return dict(samples=self.n, M=np.round(self.M, 2).tolist(), residual=round(self.residual, 2),
                    gain=round(self.gain, 2), ready=self.ready)

    def state(self) -> dict:
        return dict(M=self.M.tolist(), P=self.P.tolist(), n=self.n, residual=self.residual, gain=self.gain)

    def load(self, s: dict) -> None:
        self.M = np.asarray(s["M"], dtype=np.float64)
        self.P = np.asarray(s["P"], dtype=np.float64)
        self.n, self.residual, self.gain = int(s["n"]), float(s["residual"]), float(s["gain"])


class GroundAppearance:
    """What walkable ground looks like, learned from the ground under the body's own feet.

    A coarse HSV histogram of the patch just below the feet, accumulated only while the body moves at its normal
    pace (so water, where it crawls, is never learned), tells for any pixel how much it looks like ground that was
    walked on. A destination is offered only if the straight screen path from the feet to it stays on such ground:
    the far side of a moat or a pit looks like ground too, but the way there does not.
    """

    BINS = (18, 4, 4)

    def __init__(self, width: int = 320, decay: float = 0.999) -> None:
        self.width = int(width)
        self.hist = np.zeros(self.BINS, dtype=np.float64)
        self.decay = float(decay)
        self.samples = 0

    def _bins(self, rgb: np.ndarray) -> tuple:
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        h = np.minimum(hsv[..., 0].astype(int) * self.BINS[0] // 180, self.BINS[0] - 1)
        s = np.minimum(hsv[..., 1].astype(int) * self.BINS[1] // 256, self.BINS[1] - 1)
        v = np.minimum(hsv[..., 2].astype(int) * self.BINS[2] // 256, self.BINS[2] - 1)
        return h, s, v

    def update(self, rgb: np.ndarray, feet) -> None:
        """`rgb` at the working width; `feet` normalised. Call only while walking at normal pace."""
        h, w = rgb.shape[:2]
        x, y = int(feet[0] * w), int(feet[1] * h)
        patch = rgb[min(h - 1, y + 2):min(h, y + 12), max(0, x - 14):min(w, x + 14)]
        if patch.size < 30:
            return
        hb, sb, vb = self._bins(patch)
        self.hist *= self.decay
        np.add.at(self.hist, (hb.ravel(), sb.ravel(), vb.ravel()), 1.0)
        self.samples += 1

    @property
    def ready(self) -> bool:
        return self.samples >= 150

    def walkable(self, rgb: np.ndarray) -> np.ndarray:
        """Per-pixel score in [0, 1]: how much this looks like ground that was walked on."""
        hb, sb, vb = self._bins(rgb)
        peak = self.hist.max() + 1e-9
        # a ground walked on a hundredth as often as the commonest one is still ground (a path beside a lawn)
        return np.minimum(self.hist[hb, sb, vb] / (0.01 * peak), 1.0)

    def connected(self, rgb: np.ndarray, feet, point, body_box=None) -> float:
        """Fraction of the straight screen path from the feet to `point` that lies on walkable-looking ground."""
        h, w = rgb.shape[:2]
        score = self.walkable(rgb)
        n = 40
        xs = np.clip((feet[0] + (point[0] - feet[0]) * np.linspace(0, 1, n)) * w, 0, w - 1).astype(int)
        ys = np.clip((feet[1] + (point[1] - feet[1]) * np.linspace(0, 1, n)) * h, 0, h - 1).astype(int)
        vals = score[ys, xs]
        keep = np.ones(n, bool)
        if body_box is not None:
            x0, y0, x1, y1 = np.asarray(body_box) * [w, h, w, h]
            keep &= ~((xs >= x0 - 3) & (xs <= x1 + 3) & (ys >= y0 - 3) & (ys <= y1 + 3))
        keep[-3:] = False                      # the destination's own pixels may be a post, a sign, a door
        if keep.sum() < 5:
            return 1.0
        return float(np.mean(vals[keep] > 0.3))


__all__ = ["Motion", "GroundMotion", "BodyTrack", "ServoModel", "GroundAppearance"]
