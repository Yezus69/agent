"""Discover a visible controlled object from controller interventions.

No location, color, game identity, or semantic body box is supplied. Motion
which a local background cannot explain proposes an object; repeated press /
release experiments test its responsiveness before it becomes a body estimate.
"""
from collections import deque

import cv2
import numpy as np


class Embodiment:
    def __init__(self, space, segmenter, *, seed=0):
        self.space, self.segmenter = space, segmenter
        self.rng = np.random.default_rng(seed)
        vectors = space.axis_vectors()
        magnitude = np.linalg.norm(vectors, axis=1)
        self.moves = np.flatnonzero(magnitude >= max(magnitude.max() * .9, .01))
        if not len(self.moves):
            self.moves = np.arange(1, space.heads[space.axis].size)
        self.flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        self.prev = self.evidence = self.observation = None
        self.age = self.tracked = self.lost_frames = 0
        self.confirmed = False
        self.trials = deque(maxlen=16)
        self.trial = None
        self.last_action = space.neutral()
        self.probe_age = 0
        self.probe_left = 0
        self.probe_pressed = False
        self.probe_moves = []
        self.command = space.neutral()
        self.diagnostics = {}
        self.veto = None

    def probe(self):
        """Balanced isolated presses identify effects before relying on an intention."""
        if self.probe_left == 0:
            self.probe_pressed = not self.probe_pressed
            self.probe_left = int(self.rng.integers(4 if self.probe_pressed else 5, 10))
            if self.probe_pressed:
                if not self.probe_moves:
                    self.probe_moves = list(self.rng.permutation(self.moves))
                self.command = self.space.neutral()
                if self.probe_moves:
                    self.command[self.space.axis] = int(self.probe_moves.pop())
        action = self.command.copy() if self.probe_pressed else self.space.neutral()
        self.probe_left -= 1
        self.probe_age += 1
        return action

    @staticmethod
    def _small(frame):
        h, w = frame.shape[:2]
        return cv2.resize(frame, (320, round(h * 320 / w)), interpolation=cv2.INTER_AREA)

    def observe(self, frame, action=None, *, broken=False):
        rgb = self._small(frame)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        self.age += 1
        if broken or self.prev is None or self.prev.shape != gray.shape:
            self.prev = gray
            self.evidence = np.zeros(gray.shape, np.float32)
            self.veto = np.zeros(gray.shape, np.float32)
            self.observation = None
            self.confirmed = False
            self.tracked = 0
            self.trials.clear()
            self.trial = None
            self.last_action = self.space.neutral() if action is None else np.asarray(action).copy()
            return
        h, w = gray.shape
        yy, xx = np.mgrid[:h, :w].astype(np.float32)
        flow = self.flow.calc(self.prev, gray, None)
        points = np.stack([xx[::6, ::6], yy[::6, ::6]], -1).reshape(-1, 2)
        after = points + flow[::6, ::6].reshape(-1, 2)
        affine, inliers = cv2.estimateAffine2D(points, after, method=cv2.RANSAC,
                                             ransacReprojThreshold=1.2, maxIters=100)
        if affine is None:
            self.lost_frames += 1
            self.trial = None
            if action is not None:
                self.last_action = np.asarray(action).copy()
            if self.observation is not None:
                self.observation = self.segmenter.track(frame)
            self.prev = gray
            return
        background = np.stack([xx, yy, np.ones_like(xx)], -1) @ affine.T - np.stack([xx, yy], -1)
        residual = np.linalg.norm(flow - background, axis=-1)
        change = np.abs(gray.astype(np.float32) - self.prev) / 255
        # The product rejects both inert screen overlays and a rigid scene's
        # ordinary camera motion. Residuals alone confuse HUD with a body.
        salience = np.minimum(residual, 8) * np.minimum(change * 10, 1)
        salience = cv2.GaussianBlur(salience.astype(np.float32), (15, 15), 3)
        transported = cv2.remap(self.evidence, xx-flow[..., 0], yy-flow[..., 1],
                                cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        self.evidence = .9 * transported + .1 * salience
        self.veto = .98 * cv2.remap(self.veto, xx-flow[..., 0], yy-flow[..., 1], cv2.INTER_LINEAR)
        self.evidence[:5] = self.evidence[-5:] = 0
        self.evidence[:, :5] = self.evidence[:, -5:] = 0
        previously_seen = self.observation is not None and not self.lost_frames and self.observation.confidence >= .45
        if self.observation is None:
            candidates = self.evidence * (1-self.veto)
            if self.age >= 12 and candidates.max() > .6:
                y, x = np.unravel_index(candidates.argmax(), candidates.shape)
                # A peak often lies on one articulated part. The connected
                # response footprint supplies the object's extent, preventing
                # a high-confidence hat/hand mask from becoming a whole body.
                component = (self.evidence >= self.evidence[y, x] * .25).astype(np.uint8)
                _, labels = cv2.connectedComponents(component)
                py, px = np.nonzero(labels == labels[y, x])
                box = (max(0., (px.min()-3)/w), max(0., (py.min()-3)/h),
                       min(1., (px.max()+4)/w), min(1., (py.max()+4)/h))
                self.observation = self.segmenter.initialize(frame, box=box)
                self.tracked = 0
                self.trials.clear()
                self.trial = None
                self.diagnostics = dict(seed=[float(x/w), float(y/h)], discovery_step=self.age)
        else:
            previous_mask = cv2.resize(self.observation.mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
            self.observation = self.segmenter.track(frame)
        obs = self.observation
        if obs is not None:
            self.tracked += 1
            if obs.confidence < .45 or obs.mask.mean() < .0003 or obs.mask.mean() > .3:
                self.lost_frames += 1
                self.trial = None
            else:
                self.lost_frames = 0
            # Occlusion is not a new identity. Keep the original video memory
            # while the controller searches for another view; publish no body
            # coordinates until the object is actually observed again.
            if self.lost_frames >= (60 if self.confirmed else 3):
                self.observation = None
                self.confirmed = False
                self.evidence *= .1
                self.trials.clear()
                self.trial = None
            elif action is not None and self.lost_frames == 0 and previously_seen:
                mask = cv2.resize(obs.mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
                deformation = 0.
                if self.tracked > 1:
                    py, px = np.nonzero(previous_mask)
                    points = np.ascontiguousarray(np.c_[px, py][::3], dtype=np.float32)
                    moved = points + flow[points[:, 1].astype(int), points[:, 0].astype(int)]
                    transform = None
                    if len(points) >= 6:
                        transform, _ = cv2.estimateAffine2D(points, moved, method=cv2.RANSAC,
                                                           ransacReprojThreshold=1.2, maxIters=100)
                    if transform is not None:
                        rigid = cv2.warpAffine(previous_mask, transform, (w, h), flags=cv2.INTER_NEAREST).astype(bool)
                        deformation = 1-float(np.sum(rigid & mask.astype(bool)) / max(1, np.sum(rigid | mask.astype(bool))))
                # Forward flow lives on the previous image, whereas SAM's
                # mask lives on the current one. Compare the same object pixels.
                mask = cv2.remap(mask, xx+flow[..., 0], yy+flow[..., 1], cv2.INTER_NEAREST).astype(bool)
                self._response(mask, flow, change, action, deformation)
                if len(self.trials) >= 8 and not self.confirmed:
                    self.veto = np.maximum(self.veto, cv2.dilate(mask.astype(np.uint8), np.ones((21, 21), np.uint8)))
                    self.observation = None
                    self.diagnostics['rejected'] = True
        self.prev = gray
        if action is not None:
            self.last_action = np.asarray(action).copy()

    def _response(self, mask, flow, change, action, deformation=0.):
        # Condition on the object's surrounding motion. Near scenery undergoing
        # parallax is a bad self candidate even if a global affine cannot fit it.
        near = cv2.dilate(mask.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
        ring = cv2.dilate(mask.astype(np.uint8), np.ones((51, 51), np.uint8)).astype(bool) & ~near
        if mask.sum() < 8 or ring.sum() < 20:
            return
        local = np.median(flow[ring], axis=0)
        body_motion = float(np.median(np.linalg.norm(flow[mask] - local, axis=1)))
        surround_motion = float(np.median(np.linalg.norm(flow[ring] - local, axis=1)))
        activity = body_motion * min(1., float(change[mask].mean()) * 15)
        active = bool(np.any(action != self.space.neutral()))
        if active and not np.array_equal(action, self.last_action):
            self._finish_trial()
            self.trial = dict(action=action.copy(), active=[], neutral=[], contrast=[], shape_active=[], shape_neutral=[])
        if self.trial is not None:
            self.trial['active' if active else 'neutral'].append(activity)
            self.trial['shape_active' if active else 'shape_neutral'].append(deformation)
            if active:
                self.trial['contrast'].append(body_motion / max(.2, surround_motion))
            if not active and len(self.trial['neutral']) >= 5:
                self._finish_trial()
        self.last_action = action.copy()

    def _finish_trial(self):
        trial, self.trial = self.trial, None
        if trial is None or len(trial['active']) < 3 or len(trial['neutral']) < 3:
            return
        press = float(np.mean(trial['active'][1:]))
        release = float(np.mean(trial['neutral'][-3:]))
        contrast = float(np.median(trial['contrast']))
        shape_effect = float(np.mean(trial['shape_active'][1:]) - np.mean(trial['shape_neutral'][-3:]))
        self.trials.append(dict(action=trial['action'].tolist(), press=press, release=release,
                               contrast=contrast, effect=press-release, shape_effect=shape_effect))
        effects = np.array([t['effect'] for t in self.trials])
        contrasts = np.array([t['contrast'] for t in self.trials])
        shapes = np.array([t['shape_effect'] for t in self.trials])
        # Evidence is counted per intervention, never per video frame. Require
        # replicated responses to distinct presses rather than one striking cut.
        support = (effects > .15) & (contrasts > 1.5)
        supported = int(support.sum())
        distinct = len({tuple(t['action']) for t, valid in zip(self.trials, support) if valid})
        # Rigid parallax and smearing around static overlays can also respond to
        # controls. Require replicated internal shape change after removing each
        # candidate's own affine motion, relative to its released baseline.
        shape_lower = float(shapes.mean() - 2 * shapes.std(ddof=1) / np.sqrt(len(shapes))) if len(shapes) >= 4 else -1.
        identified = distinct >= 2 and supported >= 3 and shape_lower > 0
        # A body does not lose its identity merely because a wall prevents its
        # motion. Visual loss, above, invalidates the correspondence instead.
        self.confirmed = self.confirmed or bool(identified)
        self.diagnostics.update(interventions=len(self.trials), distinct=distinct, supported=supported,
                                effects=effects.tolist(), contrast=contrasts.tolist(), shape_effects=shapes.tolist(),
                                shape_lower=shape_lower, confirmed=self.confirmed)

    @property
    def confidence(self):
        return self.observation.confidence if self.confirmed and self.observation is not None and not self.lost_frames else 0.

    @property
    def lost(self):
        return self.confidence < .45

    def position(self):
        if self.lost:
            return None, None
        return self.observation.contact, self.observation.box
