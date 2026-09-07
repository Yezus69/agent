"""Observe controller effects throughout the image, independently of intentions."""
from collections import deque

import cv2
import numpy as np


class FieldObserver:
    def __init__(self, space, memory, pulse=3, release=5):
        self.space, self.memory = space, memory
        self.memory.field_mode = True
        self.memory._effect_cache.clear()
        self.pulse, self.release = max(1, int(pulse)), max(0, int(release))
        self.gray = self.body = self.mask = self.feat = None
        self.points = np.empty((0, 2), np.float32)
        self.velocity = np.empty((0, 2), np.float32)
        self.quality = np.empty(0, np.float32)
        self.last_action = None
        self.active = None
        self.step = -1
        self.completed = deque(maxlen=1)
        self.cloud_age = self.neutral_age = 0
        self.quiet_age = 0
        self.neutral_used = False
        self.body_speed = self.scene_speed = np.inf
        self.stats = dict(interventions=0, landmarks=0, incomplete=0, screen_fixed=0)

    @staticmethod
    def _image(frame, body_mask):
        h, w = frame.shape[:2]
        size = (320, round(h * 320 / w))
        gray = cv2.cvtColor(cv2.resize(frame, size, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
        mask = None if body_mask is None else cv2.resize(np.asarray(body_mask, np.uint8), size,
                                                        interpolation=cv2.INTER_NEAREST)
        if mask is not None:
            mask = cv2.dilate(mask, np.ones((7, 7), np.uint8)) > 0
        return gray, mask

    def _seed(self):
        h, w = self.gray.shape
        mask = np.full((h, w), 255, np.uint8)
        mask[:4] = mask[-4:] = 0
        mask[:, :4] = mask[:, -4:] = 0
        if self.mask is not None:
            mask[self.mask] = 0
        found = []
        for row in range(3):
            for col in range(4):
                y0, y1 = row * h // 3, (row + 1) * h // 3
                x0, x1 = col * w // 4, (col + 1) * w // 4
                points = cv2.goodFeaturesToTrack(self.gray[y0:y1, x0:x1], 10, .015, 5,
                                                mask=mask[y0:y1, x0:x1], blockSize=3)
                if points is not None:
                    found.append(points[:, 0] + np.array([x0, y0], np.float32))
        points = np.concatenate(found) if found else np.empty((0, 2), np.float32)
        velocity = np.zeros_like(points)
        if len(points) and len(self.points):
            distance = np.sum(((points[:, None] - self.points[None]) / [w, h]) ** 2, axis=2)
            nearest = distance.argmin(1)
            nearby = distance[np.arange(len(points)), nearest] < .12 ** 2
            velocity[nearby] = self.velocity[nearest[nearby]]
        self.points, self.velocity = points, velocity
        self.quality = np.ones(len(points), np.float32)
        self.cloud_age = 0

    def _start(self, command):
        h, w = self.gray.shape
        self.active = dict(command=int(command), age=0, origin=self.points.copy() / [w, h],
                           velocity=self.velocity.copy(), body=self.body.copy(), feat=self.feat.copy(),
                           start_step=self.step - 1, quiet_start=self.quiet_age >= 5,
                           stable=0, perspective="first_person" if self.mask is None else "third_person")

    def _track(self, gray, body, mask):
        self.body_speed = float(np.linalg.norm(body - self.body))
        self.scene_speed = np.inf
        if not len(self.points):
            self.quiet_age = 0
            return
        h, w = gray.shape
        params = dict(winSize=(19, 19), maxLevel=3,
                      criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 25, .03))
        before = np.ascontiguousarray(self.points[:, None], np.float32)
        after, forward, error = cv2.calcOpticalFlowPyrLK(self.gray, gray, before, None, **params)
        back = None
        if after is not None:
            safe_after = after.copy()
            finite = np.isfinite(after).all(axis=(1, 2))
            safe_after[~finite] = before[~finite]
            back, backward, _ = cv2.calcOpticalFlowPyrLK(gray, self.gray, safe_after, None, **params)
        if after is None or back is None:
            self.quiet_age = 0
            self.points, self.velocity, self.quality = self.points[:0], self.velocity[:0], self.quality[:0]
            if self.active is not None:
                self.active['origin'] = self.active['origin'][:0]
                self.active['velocity'] = self.active['velocity'][:0]
            return
        q = after[:, 0]
        fb = np.linalg.norm(back[:, 0] - self.points, axis=1)
        valid = (forward[:, 0] > 0) & (backward[:, 0] > 0) & np.isfinite(q).all(1)
        valid &= (fb < 1.0) & (error[:, 0] < 30)
        valid &= (q[:, 0] >= 3) & (q[:, 0] < w - 3) & (q[:, 1] >= 3) & (q[:, 1] < h - 3)
        if self.mask is not None:
            p_index = np.clip(self.points.astype(int), [0, 0], [w - 1, h - 1])
            valid &= ~self.mask[p_index[:, 1], p_index[:, 0]]
        if mask is not None:
            q_index = np.clip(np.nan_to_num(q).astype(int), [0, 0], [w - 1, h - 1])
            valid &= ~mask[q_index[:, 1], q_index[:, 0]]
        delta = (q[valid] - self.points[valid]) / [w, h] - (body - self.body)
        if len(delta) >= 6:
            self.scene_speed = float(np.quantile(np.linalg.norm(delta, axis=1), .75))
        self.quiet_age = self.quiet_age + 1 if self.body_speed < .004 and self.scene_speed < .004 else 0
        self.velocity = .6 * self.velocity[valid] + .4 * delta
        self.points = q[valid]
        self.quality = self.quality[valid] * np.exp(-.25 * fb[valid] - .002 * error[valid, 0])
        if self.active is not None:
            self.active['origin'] = self.active['origin'][valid]
            self.active['velocity'] = self.active['velocity'][valid]
        self.cloud_age += 1

    def _finish(self, body):
        trial, self.active = self.active, None
        if trial is None or len(self.points) < 6:
            self.stats['incomplete'] += int(trial is not None)
            return
        h, w = self.gray.shape
        p, q = trial['origin'], self.points / [w, h]
        valid = np.ones(len(p), bool)
        if len(p) >= 12:
            before, after = (p * [w, h]).astype(np.float32), self.points
            affine, inliers = cv2.estimateAffine2D(before, after, method=cv2.RANSAC,
                                                  ransacReprojThreshold=1.5, maxIters=150)
            if affine is not None and inliers is not None:
                support = before[inliers[:, 0] > 0]
                cells = np.clip((support / [w, h] * [4, 3]).astype(int), [0, 0], [3, 2])
                if len(support) >= 12 and len(np.unique(cells, axis=0)) >= 4:
                    predicted = before @ affine[:, :2].T + affine[:, 2]
                    fixed = (np.linalg.norm(after - before, axis=1) < .7)
                    fixed &= np.linalg.norm(predicted - before, axis=1) > 2
                    fixed &= np.linalg.norm(after - predicted, axis=1) > 1.5
                    valid &= ~fixed
                    self.stats['screen_fixed'] += int(fixed.sum())
        # One well-tracked observation per image cell keeps the full spatial
        # effect without letting a textured patch occupy the entire memory.
        cells = np.clip((p * [4, 3]).astype(int), [0, 0], [3, 2])
        selected = []
        for cell in np.unique(cells[valid], axis=0):
            rows = np.flatnonzero(valid & np.all(cells == cell, axis=1))
            selected.append(rows[self.quality[rows].argmax()])
        if len(selected) < 2:
            self.stats['incomplete'] += 1
            return
        selected = np.asarray(selected)
        error = p[selected] - trial['body']
        effect = q[selected] - body - error
        self.memory.add_effect(trial['command'], trial['feat'], error, effect, trial['velocity'][selected],
                               horizon=self.pulse, release=self.release, perspective=trial['perspective'])
        self.stats['interventions'] += 1
        self.stats['landmarks'] += len(selected)
        if trial['quiet_start'] and trial['command'] != 0:
            self.completed.append((trial['start_step'], self.step))

    def observe(self, frame, feat, action, body_point, body_mask, broken=False):
        self.step += 1
        gray, mask = self._image(frame, body_mask)
        body = None if body_point is None else np.asarray(body_point, np.float32)
        body_valid = body is not None and body.shape == (2,) and np.isfinite(body).all() and np.all((body >= 0) & (body <= 1))
        action = None if action is None else np.asarray(action, np.int64)
        changed_reference = self.body is not None and (self.mask is None) != (mask is None)
        if broken or changed_reference or not body_valid or self.gray is None or self.body is None or self.gray.shape != gray.shape:
            self.active = None
            self.points = np.empty((0, 2), np.float32)
            self.velocity = np.empty((0, 2), np.float32)
            self.quality = np.empty(0, np.float32)
            self.gray, self.body, self.mask, self.feat = gray, body if body_valid else None, mask, np.asarray(feat).copy()
            self.last_action = action
            self.neutral_age, self.neutral_used = 0, False
            self.quiet_age = 0
            if body_valid:
                self._seed()
            return
        if action is None:
            self.active = None
            self._track(gray, body, mask)
        else:
            neutral = np.array_equal(action, self.space.neutral())
            changed = self.last_action is None or not np.array_equal(action, self.last_action)
            self.neutral_age = self.neutral_age + 1 if neutral else 0
            if not neutral:
                self.neutral_used = False
            if self.active is not None:
                expected = self.memory.actions[self.active['command']] if self.active['age'] < self.pulse else self.space.neutral()
                if not np.array_equal(action, expected):
                    self.active = None
                    self.stats['incomplete'] += 1
            if self.active is None:
                if len(self.points) < 48 or self.cloud_age >= 20:
                    self._seed()
                matches = np.flatnonzero(np.all(self.memory.actions == action, axis=1))
                if not neutral and changed and len(matches) == 1:
                    self._start(matches[0])
                elif neutral and self.neutral_age > self.release and self.quiet_age >= 5 and not self.neutral_used:
                    # Start only after measured body and scene motion have been
                    # quiet for five frames; elapsed release time is not rest.
                    # One control per neutral run avoids unlimited idle evidence.
                    self._start(0)
                    self.neutral_used = True
            self._track(gray, body, mask)
            if self.active is not None:
                self.active['age'] += 1
                released = self.active['age'] - self.pulse
                if released > 0:
                    stable = self.body_speed < .004 and self.scene_speed < .004
                    self.active['stable'] = self.active['stable'] + 1 if stable else 0
                if released >= self.release and self.active['stable'] >= 5:
                    self._finish(body)
                elif released >= 24:
                    self.active = None
                    self.stats['incomplete'] += 1
        self.gray, self.body, self.mask, self.feat = gray, body, mask, np.asarray(feat).copy()
        self.last_action = action

    def velocity_at(self, point):
        if self.gray is None or not len(self.points):
            return np.zeros(2)
        h, w = self.gray.shape
        distance = np.sum((self.points / [w, h] - np.asarray(point)) ** 2, axis=1)
        rows = np.argsort(distance)[:4]
        rows = rows[distance[rows] < .2 ** 2]
        if not len(rows):
            return np.zeros(2)
        weight = 1 / np.maximum(distance[rows], .0025)
        return np.average(self.velocity[rows], axis=0, weights=weight)

    @property
    def releasing(self):
        """Neutral is still being observed, including a separate neutral control."""
        return self.active is not None and (self.active['command'] == 0 or self.active['age'] >= self.pulse)

    def summary(self):
        return {**self.stats, 'tracked_points': len(self.points)}
