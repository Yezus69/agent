"""A persistent visual identity; an unseen objective has no observed position."""

import cv2
import numpy as np

from agent.landmarks import LandmarkReading, _Patch


class _ObjectivePatch(_Patch):
    def _recover(self, gray):
        # Local flow failure hands identity back to original-descriptor matching.
        self.fail()


class ObjectiveAnchor:
    def __init__(self, max_width=320):
        self.max_width = int(max_width)
        self.sift = cv2.SIFT_create(nfeatures=700, contrastThreshold=.015)
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        self.patch = self.descriptors = self.source_points = None
        self.hypothesis = None
        self.age = self.recoveries = self.matches = 0
        self._shape = None
        self.object_mode = False
        self._reading = LandmarkReading(None, None, 0., True)

    def _gray(self, frame):
        frame = np.asarray(frame)
        if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
            raise ValueError("objective frames must be H x W x 3 uint8 RGB")
        h, w = frame.shape[:2]
        if w > self.max_width:
            frame = cv2.resize(frame, (self.max_width, round(h * self.max_width / w)),
                               interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)

    def initialize(self, frame, bbox, point=None, mask=None):
        gray = self._gray(frame)
        bbox = np.asarray(bbox, float)
        if bbox.shape != (4,):
            raise ValueError("objective bbox must be normalized xyxy")
        point = (bbox[:2] + bbox[2:]) / 2 if point is None else point
        self.patch = _ObjectivePatch(gray, bbox, point, max_age=1_000_000_000)
        self._shape = gray.shape
        self.age = self.recoveries = self.matches = 0
        self.hypothesis = None
        self.object_mode = mask is not None
        self._reading = LandmarkReading(None, None, 0., True)
        # Detect in the whole image so descriptor neighborhoods retain context;
        # retain only features whose centers belong to the selected object patch.
        keys, descriptors = self.sift.detectAndCompute(gray, None)
        points = np.asarray([k.pt for k in keys], np.float32).reshape(-1, 2)
        low, high = bbox.reshape(2, 2) * [gray.shape[1], gray.shape[0]]
        inside = ((points >= low) & (points <= high)).all(1)
        if mask is not None:
            mask = np.asarray(mask, np.uint8)
            if mask.shape != np.asarray(frame).shape[:2]:
                raise ValueError("objective mask must match frame dimensions")
            _, components = cv2.connectedComponents(mask)
            h, w = mask.shape
            x, y = np.minimum(np.asarray(point) * [w, h], [w - 1, h - 1]).astype(int)
            component = components[y, x]
            mask = ((components == component) & (component != 0)).astype(np.uint8)
            mask = cv2.resize(mask, gray.shape[::-1], interpolation=cv2.INTER_NEAREST)
            ix, iy = points.astype(int).T
            inside = mask[iy, ix] > 0
        self.source_points = points[inside]
        self.descriptors = descriptors[inside].copy() if descriptors is not None else None
        if not self._distributed(self.source_points) or (not self.object_mode and self.patch.lost):
            self.patch.fail()
            self.descriptors = None
            return False
        if self.object_mode:
            self._accept_object(gray, self.source_points, self.source_points, 1.)
        return True

    def _distributed(self, points):
        if self.object_mode:
            return (len(points) >= 8 and len(np.unique(np.rint(points), axis=0)) >= 6
                    and np.ptp(points, axis=0).min() >= 6
                    and cv2.contourArea(cv2.convexHull(points.astype(np.float32))) >= 25)
        if len(points) < 6 or len(np.unique(np.rint(points), axis=0)) < 4:
            return False
        extent = np.ptp(self.patch.corners, axis=0)
        spread = np.ptp(points, axis=0) / np.maximum(extent, 1)
        coverage = cv2.contourArea(cv2.convexHull(points.astype(np.float32))) / max(np.prod(extent), 1)
        return bool(spread.min() >= .25 and coverage >= .08)

    def observe(self, frame, broken=False):
        if self.patch is None or self.descriptors is None:
            return self.reading()
        gray = self._gray(frame)
        self.age += 1
        if gray.shape != self._shape:
            self.patch.fail()
            self._reading = LandmarkReading(None, None, 0., True)
            return self.reading()
        if broken:
            self.patch.fail()
            self._reading = LandmarkReading(None, None, 0., True)
        elif self.object_mode and self.visible:
            self._track_object(gray)
        elif not self.object_mode and not self.patch.lost:
            self.patch.update(gray)
            if not self.patch.lost:
                correlation = self.patch._correlation(self.patch.reference,
                                                       self.patch._sample(gray, self.patch.transform))
                if correlation < .55:
                    self.patch.fail()
        if not self.visible and not broken and self.age % 8 == 0:
            self._recover(gray)
        return self.reading()

    def _accept_object(self, gray, original, current, confidence):
        self._original, self._points, self._previous = original.copy(), current.copy(), gray
        h, w = gray.shape
        xy = tuple(np.median(current, axis=0) / [w, h])
        bbox = tuple(np.r_[current.min(axis=0), current.max(axis=0)] / [w, h, w, h])
        # This is the actual observed support, not an extrapolated location of
        # the original point when that part of the object has left the screen.
        self._reading = LandmarkReading(xy, bbox, float(confidence), False)

    def _track_object(self, gray):
        self._reading = LandmarkReading(None, None, 0., True)
        before = np.ascontiguousarray(self._points[:, None], np.float32)
        params = dict(winSize=(15, 15), maxLevel=3,
                      criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, .03))
        after, forward, error = cv2.calcOpticalFlowPyrLK(self._previous, gray, before, None, **params)
        if after is None or not np.isfinite(after).all():
            return
        back, backward, _ = cv2.calcOpticalFlowPyrLK(gray, self._previous, after, None, **params)
        if back is None:
            return
        h, w = gray.shape
        q = after[:, 0]
        valid = (forward[:, 0] > 0) & (backward[:, 0] > 0) & (error[:, 0] < 25)
        valid &= np.linalg.norm(back[:, 0] - self._points, axis=1) < 1.
        valid &= ((q >= 2) & (q < [w - 2, h - 2])).all(1)
        if not self._distributed(self._original[valid]):
            return
        affine, inliers = cv2.estimateAffine2D(self._points[valid], q[valid], method=cv2.RANSAC,
                                               ransacReprojThreshold=1.5, maxIters=150)
        if affine is None or inliers is None or inliers.mean() < .65:
            return
        scale = np.linalg.svd(affine[:, :2], compute_uv=False)
        if np.linalg.det(affine[:, :2]) <= 0 or scale.min() < .6 or scale.max() > 1.6:
            return
        p, q = self._original[valid][inliers[:, 0] > 0], q[valid][inliers[:, 0] > 0]
        if self._distributed(p) and self._distributed(q):
            self._accept_object(gray, p, q, min(valid.mean(), inliers.mean()))

    def _recover(self, gray):
        keys, descriptors = self.sift.detectAndCompute(gray, None)
        if descriptors is None or len(descriptors) < 2:
            return
        pairs = self.matcher.knnMatch(self.descriptors, descriptors, k=2)
        good = [a for a, b in pairs if a.distance < .68 * b.distance]
        # One destination feature cannot provide several independent votes.
        good = sorted(good, key=lambda m: m.distance)
        unique = {}
        for match in good:
            unique.setdefault(match.trainIdx, match)
        good = list(unique.values())
        if len(good) < (8 if self.object_mode else 6):
            return
        p = self.source_points[[m.queryIdx for m in good]]
        q = np.asarray([keys[m.trainIdx].pt for m in good], np.float32)
        affine, inliers = cv2.estimateAffine2D(p, q, method=cv2.RANSAC, ransacReprojThreshold=1.5,
                                               maxIters=300, confidence=.995, refineIters=10)
        if affine is None or inliers is None:
            return
        keep = inliers[:, 0].astype(bool)
        if keep.mean() < (.5 if self.object_mode else .65) or not self._distributed(p[keep]):
            return
        scale = np.linalg.svd(affine[:, :2], compute_uv=False)
        if np.linalg.det(affine[:, :2]) <= 0 or scale.min() < .35 or scale.max() > 3:
            return
        if self.object_mode:
            if self._distributed(q[keep]):
                self._accept_object(gray, p[keep], q[keep], keep.mean())
                self.matches = int(keep.sum())
                self.recoveries += 1
            return
        transform = np.vstack([affine, [0, 0, 1]])
        corners = cv2.transform(self.patch.corners[None], affine)[0]
        h, w = gray.shape
        if not ((corners >= 1) & (corners < [w - 1, h - 1])).all():
            return
        sample = self.patch._sample(gray, transform)
        correlation = self.patch._correlation(self.patch.reference, sample)
        if correlation < .65:
            return
        self.patch.transform, self.patch.prev = transform, gray
        self.patch.previous_patch = sample
        self.patch.points = self.patch._features(gray)
        self.patch.lost = False
        self.patch.confidence = float(min(correlation, keep.mean()))
        self.matches = int(keep.sum())
        self.recoveries += 1

    @property
    def visible(self):
        if self.object_mode:
            return not self._reading.lost
        return self.patch is not None and not self.patch.lost

    def reading(self):
        if not self.visible:
            return LandmarkReading(None, None, 0., True)
        if self.object_mode:
            return self._reading
        xy, bbox = self.patch.position()
        return LandmarkReading(xy, bbox, self.patch.confidence, False)

    def summary(self):
        return dict(visible=self.visible, confidence=self.reading().confidence,
                    features=0 if self.descriptors is None else len(self.descriptors),
                    recoveries=self.recoveries, matched_features=self.matches)
