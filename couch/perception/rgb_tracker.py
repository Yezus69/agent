import cv2
import numpy as np


class RGBTracker:
    def __init__(self, cfg=None):
        self.cfg = cfg or {}
        cv2.setNumThreads(1)
        self.clear()

    def clear(self):
        self.active = self.reacquired = self.changed = False
        self.confidence, self.t, self.missing = 0.0, -1, 0
        self.tf = np.zeros(8, np.float32)
        self.area_hist = np.zeros(50, np.float32)
        self.box = self.gray = self.points = self.corners = None
        self.template = self.reference = self.hist = self.rel = None
        self.scale = 1.0

    def set(self, rgb, box_2d, t):
        self.clear()
        h, w = rgb.shape[:2]
        box = np.asarray(box_2d, np.float32)
        if box.shape != (4,) or not np.isfinite(box).all():
            return self.tf
        y1, x1, y2, x2 = np.clip(box, 0, 1000) * [h, w, h, w] / 1000
        if min(x2 - x1, y2 - y1) < 2:
            return self.tf
        corners = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], np.float32)
        self.h, self.w, self.t, self.active = h, w, int(t), True
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        pad = max(x2 - x1, y2 - y1) * self.cfg.get("context", 0.4)
        tx1, ty1, tx2, ty2 = np.array([max(0, x1 - pad), max(0, y1 - pad), min(w, x2 + pad), min(h, y2 + pad)], int)
        self.template = gray[ty1:ty2, tx1:tx2].copy()
        self.rel = corners - np.array([tx1, ty1], np.float32)
        self.reference = self._crop(rgb, corners)
        self.hist = self._histogram(self.reference)
        for value in (self.template, self.rel, self.reference, self.hist):
            value.flags.writeable = False
        points = self._features(gray, corners)
        self._commit(gray, corners, points, 1.0)
        self.area_hist[-1] = self.tf[2]
        return self.tf

    def _crop(self, rgb, corners):
        dst = np.array([[0, 0], [31, 0], [31, 31], [0, 31]], np.float32)
        return cv2.warpPerspective(rgb, cv2.getPerspectiveTransform(corners.astype(np.float32), dst), (32, 32))

    def _histogram(self, rgb):
        hist = cv2.calcHist([cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)], [0, 1], None, [12, 8], [0, 180, 0, 256])
        return hist / max(hist.sum(), 1)

    def _appearance(self, rgb, corners):
        hist = self._histogram(self._crop(rgb, corners))
        return cv2.compareHist(self.hist, hist, cv2.HISTCMP_BHATTACHARYYA) < self.cfg.get("hist_distance", 0.75)

    def _features(self, gray, corners, points=None):
        limit = self.cfg.get("points", 32)
        if points is not None and len(points) >= min(20, limit):
            return points
        mask = np.zeros_like(gray)
        cv2.fillPoly(mask, [corners.astype(np.int32)], 255)
        if points is not None:
            for point in points[:, 0]:
                cv2.circle(mask, tuple(point.astype(int)), 2, 0, -1)
        extra = cv2.goodFeaturesToTrack(
            gray, limit - (0 if points is None else len(points)), 0.01, 3, mask=mask, blockSize=3
        )
        return extra if points is None else points if extra is None else np.concatenate([points, extra])

    def _commit(self, gray, corners, points, confidence):
        self.gray, self.corners, self.points = gray, corners, points
        self.confidence, self.changed, self.missing = float(confidence), False, 0
        self.scale = float(np.linalg.norm(corners[1] - corners[0]) / np.linalg.norm(self.rel[1] - self.rel[0]))
        cx, cy = corners.mean(0) / [self.w, self.h]
        frame = np.array([[0, 0], [self.w, 0], [self.w, self.h], [0, self.h]], np.float32)
        area = cv2.intersectConvexConvex(corners.astype(np.float32), frame)[0] / (self.w * self.h)
        self.tf[:4] = cx, cy, max(0, min(1, area)), 0
        distances = np.array([cy * self.h, (1 - cy) * self.h, cx * self.w, (1 - cx) * self.w])
        self.tf[4:] = 0
        if distances.min() <= self.cfg.get("edge_px", 32):
            self.tf[4 + int(distances.argmin())] = 1
        self.box = (
            np.clip(
                [
                    corners[:, 1].min() / self.h,
                    corners[:, 0].min() / self.w,
                    corners[:, 1].max() / self.h,
                    corners[:, 0].max() / self.w,
                ],
                0,
                1,
            ).astype(np.float32)
            * 1000
        )

    def _lost(self, elapsed):
        self.tf[2:4] = 0, 1
        self.box, self.confidence = None, 0.0
        self.missing += elapsed
        self.changed = self.missing >= self.cfg.get("changed_ticks", 20) and not self.tf[4:].any()

    def _flow(self, rgb, gray):
        if self.points is None or len(self.points) < 3:
            return False
        kw = dict(winSize=(15, 15), maxLevel=3, criteria=(3, 20, 0.01))
        new, ok, error = cv2.calcOpticalFlowPyrLK(self.gray, gray, self.points, None, **kw)
        if new is None:
            return False
        back, reverse, _ = cv2.calcOpticalFlowPyrLK(gray, self.gray, new, None, **kw)
        if back is None:
            return False
        good = (ok[:, 0] > 0) & (reverse[:, 0] > 0) & (error[:, 0] < 20)
        good &= np.linalg.norm(back - self.points, axis=2)[:, 0] < self.cfg.get("fb_error", 1.0)
        src, dst = self.points[good, 0], new[good, 0]
        if len(src) < 3:
            return False
        matrix, inliers = cv2.estimateAffinePartial2D(
            src, dst, method=cv2.RANSAC, ransacReprojThreshold=1, maxIters=100, confidence=0.99
        )
        if matrix is None:
            return False
        inliers = inliers[:, 0].astype(bool)
        scale = np.linalg.norm(matrix[:, :2], axis=0).mean()
        if inliers.sum() < 3 or inliers.mean() < 0.5 or not 0.8 < scale < 1.25:
            return False
        corners = cv2.transform(self.corners[None], matrix)[0]
        cx, cy = corners.mean(0)
        if not 0 < cx < self.w or not 0 < cy < self.h or not self._appearance(rgb, corners):
            return False
        points = self._features(gray, corners, dst[inliers, None].astype(np.float32))
        self._commit(gray, corners, points, inliers.mean())
        return True

    def _find(self, rgb, gray):
        if self.template.std() < 2:
            return False
        small = cv2.resize(gray, (self.w // 2, self.h // 2), interpolation=cv2.INTER_AREA)
        choices = []
        for scale in self.scale * np.array([0.7, 0.85, 1.0, 1.15, 1.3]):
            w, h = (round(self.template.shape[1] * scale) // 2, round(self.template.shape[0] * scale) // 2)
            if min(w, h) < 4 or w >= small.shape[1] or h >= small.shape[0]:
                continue
            template = cv2.resize(self.template, (w, h), interpolation=cv2.INTER_AREA)
            scores = cv2.matchTemplate(small, template, cv2.TM_CCOEFF_NORMED)
            _, peak, _, (x, y) = cv2.minMaxLoc(scores)
            scores[max(0, y - h // 2) : y + h // 2 + 1, max(0, x - w // 2) : x + w // 2 + 1] = -1
            choices.append((peak, peak - float(scores.max()), scale, x * 2, y * 2))
        if not choices:
            return False
        peak, margin, scale, x, y = max(choices)
        if peak < self.cfg.get("min_similarity", 0.68) or margin < self.cfg.get("margin", 0.08):
            return False
        corners = self.rel * scale + np.array([x, y], np.float32)
        if not self._appearance(rgb, corners):
            return False
        points = self._features(gray, corners)
        if points is None or len(points) < 3:
            return False
        self._commit(gray, corners, points, peak)
        self.reacquired = True
        return True

    def update(self, rgb, t):
        t = int(t)
        if not self.active or t == self.t:
            return self.tf
        if t < self.t:
            raise ValueError("RGB tracker ticks must advance")
        if rgb.shape[:2] != (self.h, self.w):
            raise ValueError("RGB tracker frame shape changed")
        elapsed = t - self.t
        self.reacquired = False
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        tracked = not self.tf[3] and elapsed == 1 and self._flow(rgb, gray)
        if not tracked and not self._find(rgb, gray):
            self._lost(elapsed)
        self.t = t
        self.area_hist[:-1] = self.area_hist[1:]
        self.area_hist[-1] = self.tf[2]
        return self.tf
