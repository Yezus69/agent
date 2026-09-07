"""Short-lived, frame-only correspondence for a visually selected destination."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class BackgroundMotion:
    valid: bool = False
    affine_motion: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    inliers: int = 0


def background_motion(before_rgb, after_rgb, exclude_boxes=(), *, max_width=320):
    """Distributed geometric scene motion, excluding normalized target/body xyxy boxes.

    Supply exclusions from both endpoints. ``affine_motion`` contains normalized
    center translation, log scale and rotation; distinct inputs alone do not
    establish distinct observed motions. Invalid evidence must not classify HUD.
    Pixel displacement is measured at the working resolution, at most max_width.
    """
    before, after = np.asarray(before_rgb), np.asarray(after_rgb)
    if (before.shape != after.shape or before.ndim != 3 or before.shape[2] != 3
            or before.dtype != np.uint8 or after.dtype != np.uint8):
        return BackgroundMotion()
    h, w = before.shape[:2]
    if min(h, w) < 24:
        return BackgroundMotion()
    if w > max_width:
        size = (int(max_width), max(1, round(h * max_width / w)))
        before = cv2.resize(before, size, interpolation=cv2.INTER_AREA)
        after = cv2.resize(after, size, interpolation=cv2.INTER_AREA)
        h, w = before.shape[:2]
    before = cv2.cvtColor(before, cv2.COLOR_RGB2GRAY)
    after = cv2.cvtColor(after, cv2.COLOR_RGB2GRAY)
    mask = np.full((h, w), 255, np.uint8)
    mask[:3] = mask[-3:] = 0
    mask[:, :3] = mask[:, -3:] = 0
    for box in exclude_boxes:
        if box is None:
            continue
        box = np.asarray(box, dtype=float)
        if box.shape != (4,) or not np.isfinite(box).all():
            return BackgroundMotion()
        low, high = box.reshape(2, 2)
        padding = np.maximum((high - low) * 0.20, [3 / w, 3 / h])
        x0, y0 = np.clip(np.floor((low - padding) * [w, h]).astype(int), [0, 0], [w, h])
        x1, y1 = np.clip(np.ceil((high + padding) * [w, h]).astype(int), [0, 0], [w, h])
        mask[y0:y1, x0:x1] = 0
    points = []
    # A single animated object must not supply all the scene's correspondences.
    for row in range(3):
        for col in range(4):
            y0, y1 = row * h // 3, (row + 1) * h // 3
            x0, x1 = col * w // 4, (col + 1) * w // 4
            found = cv2.goodFeaturesToTrack(before[y0:y1, x0:x1], 12, 0.02, 4,
                                             mask=mask[y0:y1, x0:x1], blockSize=3)
            if found is not None:
                points.append(found + np.array([x0, y0], dtype=np.float32))
    if not points:
        return BackgroundMotion()
    points = np.concatenate(points)
    if len(points) < 12:
        return BackgroundMotion()
    params = dict(winSize=(17, 17), maxLevel=3,
                  criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 25, 0.03))
    nxt, forward, error = cv2.calcOpticalFlowPyrLK(before, after, points, None, **params)
    if nxt is None:
        return BackgroundMotion()
    back, backward, _ = cv2.calcOpticalFlowPyrLK(after, before, nxt, None, **params)
    if back is None:
        return BackgroundMotion()
    p, q = points[:, 0], nxt[:, 0]
    valid = (forward[:, 0] > 0) & (backward[:, 0] > 0) & np.isfinite(q).all(axis=1)
    valid &= (np.linalg.norm(back[:, 0] - p, axis=1) < 1.2) & (error[:, 0] < 35)
    valid &= (q[:, 0] >= 3) & (q[:, 0] < w - 3) & (q[:, 1] >= 3) & (q[:, 1] < h - 3)
    q_index = np.clip(np.nan_to_num(q).astype(int), [0, 0], [w - 1, h - 1])
    valid &= mask[q_index[:, 1], q_index[:, 0]] > 0
    if valid.sum() < 12 or valid.mean() < 0.35:
        return BackgroundMotion()
    p, q = p[valid], q[valid]
    affine, inliers = cv2.estimateAffine2D(p, q, method=cv2.RANSAC, ransacReprojThreshold=1.8,
                                         maxIters=200, confidence=0.99, refineIters=8)
    if affine is None or inliers is None:
        return BackgroundMotion()
    inliers = inliers[:, 0].astype(bool)
    count, fraction = int(inliers.sum()), float(inliers.mean())
    if count < 12 or fraction < 0.55:
        return BackgroundMotion(inliers=count)
    support = p[inliers]
    coverage = float(cv2.contourArea(cv2.convexHull(support)) / (w * h))
    cells = np.clip((support / [w, h] * [4, 3]).astype(int), [0, 0], [3, 2])
    distributed = len(np.unique(cells, axis=0)) >= 4 and coverage >= 0.10
    linear = affine[:, :2]
    singular = np.linalg.svd(linear, compute_uv=False)
    if not distributed or np.linalg.det(linear) <= 0 or singular.min() < 0.6 or singular.max() > 1.7:
        return BackgroundMotion(inliers=count)
    predicted = support @ linear.T + affine[:, 2]
    median_pixels = float(np.median(np.linalg.norm(predicted - support, axis=1)))
    center = np.array([w / 2, h / 2])
    delta = (linear @ center + affine[:, 2] - center) / [w, h]
    scale = float(np.log(np.sqrt(np.linalg.det(linear))))
    rotation = float(np.arctan2(linear[1, 0] - linear[0, 1], linear[0, 0] + linear[1, 1]))
    motion = (float(delta[0]), float(delta[1]), scale, rotation)
    return BackgroundMotion(median_pixels >= 2.0, motion, count)


@dataclass(frozen=True)
class LandmarkReading:
    xy: tuple[float, float] | None
    bbox: tuple[float, float, float, float] | None
    confidence: float
    lost: bool
    avatar_xy: tuple[float, float] | None = None
    avatar_confidence: float = 0.0
    avatar_bbox: tuple[float, float, float, float] | None = None


class _Patch:
    """Keep original coordinates: replenished corners never redefine the anchor."""

    def __init__(self, gray, bbox, anchor, max_age):
        self.h, self.w = gray.shape
        b = np.asarray(bbox, dtype=np.float64)
        if b.shape != (4,) or not np.isfinite(b).all() or (b < 0).any() or (b > 1).any():
            raise ValueError("bbox must be normalized (x0, y0, x1, y1)")
        x0, y0, x1, y1 = b * [self.w, self.h, self.w, self.h]
        if x1 <= x0 or y1 <= y0:
            raise ValueError("bbox must have positive width and height")
        self.corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)
        if anchor is None:
            anchor = ((b[0] + b[2]) / 2, b[3])
        a = np.asarray(anchor, dtype=np.float64)
        if a.shape != (2,) or not np.isfinite(a).all() or (a < 0).any() or (a > 1).any():
            raise ValueError("anchor must be normalized image (x, y)")
        self.anchor = a * [self.w, self.h]
        # This sampling grid and reference stay fixed, including across corner replenishment.
        pw, ph = max(4, min(64, int(x1 - x0))), max(4, min(64, int(y1 - y0)))
        xx, yy = np.meshgrid(np.linspace(x0, x1 - 1, pw), np.linspace(y0, y1 - 1, ph))
        self.grid = np.stack([xx, yy, np.ones_like(xx)], axis=-1).astype(np.float32)
        self.transform = np.eye(3, dtype=np.float64)
        self.reference = self._sample(gray, self.transform)
        self.previous_patch = self.reference.copy()
        self.prev = gray
        self.points = self._features(gray)
        self.age = 0
        self.max_age = max_age
        self.confidence = 1.0 if min(x1 - x0, y1 - y0) >= 4 and self.reference.std() >= 5 else 0.0
        self.lost = self.confidence == 0

    def _sample(self, gray, transform):
        coords = self.grid @ transform[:2].T
        return cv2.remap(gray, coords[..., 0].astype(np.float32), coords[..., 1].astype(np.float32),
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT).astype(np.float32)

    def _features(self, gray):
        mask = np.zeros_like(gray)
        corners = cv2.transform(self.corners[None], self.transform[:2])[0]
        cv2.fillConvexPoly(mask, np.rint(corners).astype(np.int32), 255)
        mask[:3] = mask[-3:] = 0
        mask[:, :3] = mask[:, -3:] = 0
        p = cv2.goodFeaturesToTrack(gray, 48, 0.015, 3, mask=mask, blockSize=3)
        return np.empty((0, 1, 2), np.float32) if p is None else p

    @staticmethod
    def _correlation(a, b):
        a, b = a - a.mean(), b - b.mean()
        return float(np.sum(a * b) / max(1e-6, np.linalg.norm(a) * np.linalg.norm(b)))

    def fail(self):
        self.lost = True
        self.confidence = 0.0

    def _template(self, gray):
        """A small rigid landmark need not contain four corners, but must match uniquely."""
        corners = cv2.transform(self.corners[None], self.transform[:2])[0]
        low, high = corners.min(axis=0), corners.max(axis=0)
        size = np.rint(high - low).astype(int)
        if size.min() < 4 or size.max() > min(self.h, self.w):
            return False
        center = (low + high - 1) / 2
        template = cv2.getRectSubPix(self.prev, tuple(size), tuple(center.astype(float)))
        if template.std() < 5:
            return False
        radius = max(8, min(int(0.15 * np.hypot(self.w, self.h)), int(size.max() * 2)))
        start = np.maximum(np.floor(low).astype(int) - radius, 0)
        stop = np.minimum(np.ceil(high).astype(int) + radius, [self.w, self.h])
        search = gray[start[1]:stop[1], start[0]:stop[0]]
        if (np.array(search.shape[::-1]) < size).any():
            return False
        scores = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
        _, peak, _, where = cv2.minMaxLoc(scores)
        x, y = where
        # Other translations of the same peak are not competing identities.
        others = scores.copy()
        rx, ry = max(2, int(size[0] // 3)), max(2, int(size[1] // 3))
        others[max(0, y - ry):y + ry + 1, max(0, x - rx):x + rx + 1] = -1
        margin = float(peak - others.max())
        if peak < 0.78 or margin < 0.08:
            return False
        subpixel = np.array(where, dtype=float)
        for axis, c in enumerate((x, y)):
            values = scores[y, :] if axis == 0 else scores[:, x]
            if 0 < c < len(values) - 1:
                a, b, d = (float(v) for v in values[c - 1:c + 2])
                denominator = a - 2 * b + d
                if denominator < -1e-6:
                    subpixel[axis] += np.clip(0.5 * (a - d) / denominator, -0.5, 0.5)
        matched_center = start + subpixel + (size - 1) / 2
        delta = matched_center - center
        candidate = self.transform.copy()
        candidate[:2, 2] += delta
        patch = self._sample(gray, candidate)
        initial_match = self._correlation(self.reference, patch)
        if initial_match < 0.55:
            return False
        self.transform = candidate
        self.previous_patch = patch
        self.prev = gray
        self.points = self._features(gray)
        self.confidence = float(min(peak, initial_match, min(1.0, margin / 0.15)))
        return True

    def _recover(self, gray):
        if not self._dense(gray) and not self._template(gray):
            self.fail()

    def _dense(self, gray):
        """Recover a surface using distributed transport, including foreshortening.

        Tiny ground patches often contain too few corners for sparse tracking.
        Dense forward/backward correspondence supplies spatial support, while
        the original appearance anchor still prevents gradual identity drift.
        """
        if not hasattr(self, '_transport'):
            self._transport = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        forward = self._transport.calc(self.prev, gray, None)
        backward = self._transport.calc(gray, self.prev, None)
        corners = cv2.transform(self.corners[None], self.transform[:2])[0]
        low, high = corners.min(axis=0), corners.max(axis=0)
        xx, yy = np.meshgrid(np.linspace(low[0], high[0], 9), np.linspace(low[1], high[1], 9))
        p = np.c_[xx.ravel(), yy.ravel()].astype(np.float32)
        q = p + cv2.remap(forward, p[:, 0:1], p[:, 1:2], cv2.INTER_LINEAR)[:, 0]
        back = q + cv2.remap(backward, q[:, 0:1], q[:, 1:2], cv2.INTER_LINEAR)[:, 0]
        valid = ((p >= 2) & (p < [self.w-2, self.h-2]) &
                 (q >= 2) & (q < [self.w-2, self.h-2])).all(axis=1)
        valid &= np.linalg.norm(back-p, axis=1) < 1.
        if valid.sum() < 20:
            return False
        affine, inliers = cv2.estimateAffine2D(p[valid], q[valid], method=cv2.RANSAC,
                                               ransacReprojThreshold=1., maxIters=100)
        if affine is None or inliers.mean() < .7 or np.linalg.det(affine[:, :2]) <= 0:
            return False
        singular = np.linalg.svd(affine[:, :2], compute_uv=False)
        if singular.min() < .6 or singular.max() > 1.7:
            return False
        candidate = np.vstack([affine, [0, 0, 1]]) @ self.transform
        anchor = candidate[:2] @ np.r_[self.anchor, 1]
        if (anchor < 0).any() or (anchor >= [self.w, self.h]).any():
            return False
        patch = self._sample(gray, candidate)
        original = self._correlation(self.reference, patch)
        recent = self._correlation(self.previous_patch, patch)
        if original < .42 or recent < .55 or patch.std() < 4:
            return False
        self.transform, self.previous_patch, self.prev = candidate, patch, gray
        self.points = self._features(gray)
        self.confidence = float(min(original, recent, valid.mean()))
        return True

    def update(self, gray):
        self.age += 1
        if self.lost:
            return
        if self.age >= self.max_age:
            self.fail()
            return
        if len(self.points) < 4:
            self._recover(gray)
            return
        params = dict(winSize=(15, 15), maxLevel=3,
                      criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))
        nxt, ok, error = cv2.calcOpticalFlowPyrLK(self.prev, gray, self.points, None, **params)
        if nxt is None:
            self._recover(gray)
            return
        back, back_ok, _ = cv2.calcOpticalFlowPyrLK(gray, self.prev, nxt, None, **params)
        if back is None:
            self._recover(gray)
            return
        p, q = self.points[:, 0], nxt[:, 0]
        fb = np.linalg.norm(back[:, 0] - p, axis=1)
        valid = (ok[:, 0] > 0) & (back_ok[:, 0] > 0) & np.isfinite(q).all(axis=1)
        valid &= (fb < 1.2) & (error[:, 0] < 35)
        valid &= (q[:, 0] >= 2) & (q[:, 0] < self.w - 2) & (q[:, 1] >= 2) & (q[:, 1] < self.h - 2)
        valid &= np.linalg.norm(q - p, axis=1) < 0.22 * np.hypot(self.w, self.h)
        if valid.sum() < 4 or valid.mean() < 0.4:
            self._recover(gray)
            return
        p, q = p[valid], q[valid]
        affine, inliers = cv2.estimateAffine2D(p, q, method=cv2.RANSAC,
                                                     ransacReprojThreshold=1.8, maxIters=120,
                                                     confidence=0.98, refineIters=5)
        if affine is None or inliers is None:
            self._recover(gray)
            return
        inliers = inliers[:, 0].astype(bool)
        if inliers.sum() < 4 or inliers.mean() < 0.6:
            self._recover(gray)
            return
        # Small clusters do not constrain a scale/rotation estimate. Their median displacement does.
        spread = np.linalg.norm(np.ptp(p[inliers], axis=0))
        if spread < 8:
            delta = np.median(q[inliers] - p[inliers], axis=0)
            affine = np.array([[1, 0, delta[0]], [0, 1, delta[1]]], dtype=np.float64)
        scales = np.linalg.svd(affine[:, :2], compute_uv=False)
        angle = abs(np.arctan2(affine[1, 0], affine[0, 0]))
        if scales.min() < .70 or scales.max() > 1.45 or np.linalg.det(affine[:, :2]) <= 0 or angle > 0.45:
            self._recover(gray)
            return
        candidate = np.vstack([affine, [0, 0, 1]]) @ self.transform
        corners = cv2.transform(self.corners[None], candidate[:2])[0]
        anchor = candidate[:2] @ np.r_[self.anchor, 1]
        # Off-screen destinations need a new visual observation; clipping would invent correspondence.
        if (anchor < 0).any() or (anchor >= [self.w, self.h]).any():
            self.fail()
            return
        inside = ((corners >= [0, 0]) & (corners < [self.w, self.h])).all(axis=1)
        patch = self._sample(gray, candidate)
        initial_match = self._correlation(self.reference, patch)
        recent_match = self._correlation(self.previous_patch, patch)
        # Both anchors are needed: a recent template alone silently walks across an occluder.
        if inside.sum() < 3 or initial_match < 0.42 or recent_match < 0.50 or patch.std() < 4:
            self._recover(gray)
            return
        survival = float(valid.mean() * inliers.mean())
        geometry = float(np.exp(-np.median(fb[valid][inliers])))
        appearance = float(np.clip((initial_match - 0.35) / 0.55, 0, 1))
        self.confidence = float(np.clip((survival * geometry * appearance) ** (1 / 3), 0, 1))
        self.transform = candidate
        self.previous_patch = patch
        self.prev = gray
        self.points = q[inliers].reshape(-1, 1, 2).astype(np.float32)
        if len(self.points) < 20:
            self.points = self._features(gray)

    def position(self):
        if self.lost:
            return None, None
        p = (self.transform[:2] @ np.r_[self.anchor, 1]) / [self.w, self.h]
        corners = cv2.transform(self.corners[None], self.transform[:2])[0] / [self.w, self.h]
        box = np.r_[corners.min(axis=0), corners.max(axis=0)]
        return tuple(float(v) for v in p), tuple(float(v) for v in box)


class _Body:
    """Deformable appearance correspondence learned from the body and its surround."""

    def __init__(self, rgb, bbox, anchor):
        self.h, self.w = rgb.shape[:2]
        box = np.asarray(bbox, dtype=float) * [self.w, self.h, self.w, self.h]
        if (box.shape != (4,) or not np.isfinite(box).all() or (box < 0).any()
                or (box > [self.w, self.h, self.w, self.h]).any()):
            raise ValueError("avatar bbox must be normalized xyxy")
        wh = box[2:] - box[:2]
        self.lost, self.confidence = False, 0.0
        if wh.min() < 4:
            self.fail()
            return
        center = (box[:2] + box[2:]) / 2
        x0, y0, x1, y1 = np.rint(box).astype(int)
        bw, bh = np.rint(wh).astype(int)
        foreground = np.zeros((self.h, self.w), bool)
        foreground[y0:y1, x0:x1] = True
        surround = np.zeros_like(foreground)
        surround[max(0, y0-bh):min(self.h, y1+bh), max(0, x0-bw):min(self.w, x1+bw)] = True
        surround &= ~foreground
        ids = self._ids(rgb)
        fg = np.bincount(ids[foreground], minlength=576).astype(float)
        bg = np.bincount(ids[surround], minlength=576).astype(float)
        fg /= max(1, fg.sum())
        bg /= max(1, bg.sum())
        self.lut = np.maximum(0, (fg-bg) / (fg+bg+1e-6))
        self.lut[fg < 0.002] = 0
        size = np.clip(np.rint(wh*1.5).astype(int), [4, 4], [self.w, self.h])
        corner = np.clip(np.rint(center-size/2).astype(int), [0, 0], [self.w, self.h]-size)
        self.window = tuple(int(v) for v in np.r_[corner, size])
        self.window, self.mass0, self.hist0 = self._observe(rgb, self.window)
        x, y, w, h = self.window
        self.initial_center = np.array([x+w/2, y+h/2])
        if anchor is None:
            anchor = [(bbox[0]+bbox[2])/2, bbox[3]]
        anchor = np.asarray(anchor, dtype=float)
        if anchor.shape != (2,) or not np.isfinite(anchor).all() or (anchor < 0).any() or (anchor > 1).any():
            raise ValueError("avatar anchor must be normalized image xy")
        self.offset = anchor * [self.w, self.h] - self.initial_center
        self.initial_box = box
        self.lost = self.mass0 < 6
        self.confidence = 0.0 if self.lost else 1.0

    @staticmethod
    def _ids(rgb):
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.int32)
        return hsv[:, :, 0]//10*32 + hsv[:, :, 1]//32*4 + hsv[:, :, 2]//64

    def _observe(self, rgb, window):
        ids = self._ids(rgb)
        posterior = self.lut[ids].astype(np.float32)
        _, window = cv2.meanShift((255*posterior).astype(np.uint8), window,
                                 (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.5))
        x, y, w, h = window
        crop = posterior[y:y+h, x:x+w]
        mass = float(crop.sum())
        hist = np.bincount(ids[y:y+h, x:x+w].ravel(), weights=crop.ravel(), minlength=576)
        hist /= max(1e-9, hist.sum())
        return window, mass, hist

    def fail(self):
        self.lost, self.confidence = True, 0.0

    def update(self, rgb):
        if self.lost:
            return
        candidate, mass, hist = self._observe(rgb, self.window)
        ratio = mass / max(1e-6, self.mass0)
        similarity = float(np.sqrt(self.hist0*hist).sum())
        x, y, w, h = candidate
        px, py, pw, ph = self.window
        displacement = np.linalg.norm((np.array([x, y])-[px, py])/[pw, ph])
        # Pose can change pixels, but an occluder must not inherit the body's identity.
        # Histogram agreement alone accepts color noise; retained foreground mass is also necessary.
        if not 0.20 <= ratio <= 3 or similarity < 0.72 or displacement > 1:
            self.fail()
            return
        self.window = candidate
        self.confidence = float(np.sqrt(min(1.0, ratio, 1/ratio)) * similarity)

    def position(self):
        if self.lost:
            return None, None
        x, y, w, h = self.window
        center = np.array([x+w/2, y+h/2])
        anchor = (center + self.offset) / [self.w, self.h]
        shift = center-self.initial_center
        box = (self.initial_box + np.r_[shift, shift]) / [self.w, self.h, self.w, self.h]
        return tuple(float(v) for v in anchor), tuple(float(v) for v in box)


class ScreenLandmarkTracker:
    """Track a VLM-selected RGB rectangle between semantic observations.

    Boxes use normalized ``(x0, y0, x1, y1)``; anchors use normalized image ``(x, y)``.
    An omitted anchor is the box's bottom center. Loss is sticky until ``reset``;
    callers must obtain a fresh observation instead of steering with a stale position.
    """

    def __init__(self, max_width=320, max_age=240):
        self.max_width = int(max_width)
        self.max_age = int(max_age)
        if self.max_width < 32 or self.max_age < 1:
            raise ValueError("max_width must be >= 32 and max_age >= 1")
        self.clear()

    def clear(self):
        self.target = None
        self.avatar = None
        self._shape = None
        self._prev = None

    def _rgb(self, rgb):
        rgb = np.asarray(rgb)
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
            raise ValueError("rgb must be an HxWx3 uint8 image")
        h, w = rgb.shape[:2]
        if w > self.max_width:
            rgb = cv2.resize(rgb, (self.max_width, max(1, round(h * self.max_width / w))),
                             interpolation=cv2.INTER_AREA)
        return rgb

    def reset(self, rgb, bbox, *, anchor=None, avatar_bbox=None, avatar_anchor=None):
        self.clear()
        self._shape = np.asarray(rgb).shape
        rgb = self._rgb(rgb)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        self._prev = gray
        self.target = _Patch(gray, bbox, anchor, self.max_age)
        if avatar_bbox is not None:
            self.avatar = _Body(rgb, avatar_bbox, avatar_anchor)
        return self.reading()

    def update(self, rgb, *, broken=False):
        if self.target is None:
            return self.reading()
        cut = broken or np.asarray(rgb).shape != self._shape
        rgb = self._rgb(rgb)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        if not cut:
            # Abrupt global changes must not seed an optical-flow match in another scene.
            old = cv2.resize(self._prev, (32, 18)).astype(np.float32)
            new = cv2.resize(gray, (32, 18)).astype(np.float32)
            cut = np.mean(np.abs(old - new)) > 65 and _Patch._correlation(old, new) < 0.10
        for patch in (self.target, self.avatar):
            if patch is not None:
                patch.fail() if cut else patch.update(rgb if patch is self.avatar else gray)
        self._prev = gray
        return self.reading()

    def reading(self):
        if self.target is None:
            return LandmarkReading(None, None, 0.0, True)
        xy, bbox = self.target.position()
        avatar_xy, avatar_confidence, avatar_bbox = None, 0.0, None
        if self.avatar is not None:
            avatar_xy, avatar_bbox = self.avatar.position()
            avatar_confidence = self.avatar.confidence
        return LandmarkReading(xy, bbox, self.target.confidence, self.target.lost,
                               avatar_xy, avatar_confidence, avatar_bbox)


__all__ = ["ScreenLandmarkTracker", "LandmarkReading", "BackgroundMotion", "background_motion"]
