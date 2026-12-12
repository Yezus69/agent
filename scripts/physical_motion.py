"""Recover movement from a masked player and multiview camera estimates during practice."""

from dataclasses import dataclass

import cv2
import numpy as np

from couch.adapter.base import CELLS, stick_dir


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def support_normal(foot, height, mask, depth, intrinsics):
    """Estimate a starting ground normal by fitting inverse depth near the feet."""
    y, x = np.indices(depth.shape)
    area = (y > foot[1] - height) & (abs(x - foot[0]) < 3 * height)
    area &= ~mask & np.isfinite(depth) & (depth > 0)
    if area.sum() < 3:
        raise ValueError("no visible support")
    rays = np.stack([x[area], y[area], np.ones(area.sum())], 1) @ np.linalg.inv(intrinsics).T
    target = 1 / depth[area]
    weights = np.ones(len(rays))
    for _ in range(8):
        coef = np.linalg.lstsq(rays * weights[:, None], target * weights, rcond=None)[0]
        error = abs(rays @ coef - target)
        weights = 1 / (1 + error / (np.median(error) + 1e-6))
    return unit(coef)


def measure(masks, depth, intrinsics, extrinsics):
    """Return independent tracks in each starting camera, scaled by apparent player height."""
    batch, n, h, w = depth.shape
    if masks.shape[:2] != (batch, n):
        raise ValueError("mask and depth histories disagree")
    pixel = np.full((batch, n, 3), np.nan)
    scale = np.full((batch, n), np.nan)
    normals = []
    for i, t in np.ndindex(batch, n):
        segment = cv2.resize(masks[i, t].astype("uint8"), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        segment &= np.isfinite(depth[i, t]) & (depth[i, t] > 0)
        y, x = np.where(segment)
        if len(y) < 4:
            continue
        low, high = np.quantile(y, [.02, .98])
        foot = np.array([np.median(x), high, 1.])
        z = np.median(depth[i, t, segment])
        height = max(1., high - low)
        pixel[i, t] = foot * z
        scale[i, t] = height * z / intrinsics[i, t, 1, 1]
        if not t:
            normals.append(support_normal(foot, height, segment, depth[i, t], intrinsics[i, t]))
    if not normals:
        raise ValueError("controlled character absent in all starting views")
    location = np.linalg.solve(intrinsics, pixel[..., None])[..., 0]
    rotation = extrinsics[..., :3]
    # The camera extrinsics map world to camera. Work relative to each first image even
    # if the reconstruction chose an arbitrary world origin or global orientation.
    relative = rotation[:, :1] @ rotation.swapaxes(-1, -2)
    position = (relative @ (location - extrinsics[..., 3])[..., None])[..., 0]
    displacement = (position - position[:, :1]) / scale[:, :1, None]
    return dict(displacement=displacement, camera=relative, normal=unit(np.median(normals, 0)),
                location=location, scale=scale, intrinsics=intrinsics)


@dataclass
class Reference:
    axes: np.ndarray
    trail: np.ndarray

    @classmethod
    def start(cls, normal):
        right = unit(np.cross([0., 0., 1.], -normal))
        if np.linalg.norm(right) < .5:
            raise ValueError("ambiguous ground plane")
        return cls(np.stack([right, np.cross(right, normal), -normal]), np.zeros((1, 3)))

    def visit(self, track, row, end):
        segment = track["displacement"][row, 1:end+1] @ self.axes.T
        if not len(segment) or not np.isfinite(segment).all():
            raise ValueError("incomplete motion estimate")
        trail = np.vstack([self.trail, segment + self.trail[-1]])
        return Reference(self.axes @ track["camera"][row, end], trail)

    def record(self):
        return {"axes": self.axes.tolist(), "trail": self.trail.tolist()}


def bearings(note, depth, track, axes, valid):
    """Project the teacher's proposed image points with the same camera as the player."""
    h, w = depth.shape[-2:]
    rays = []
    for item in note.get("places") or []:
        point = item.get("point") if isinstance(item, dict) else None
        if not isinstance(point, list) or len(point) != 2 or not all(isinstance(v, int | float) for v in point):
            continue
        uv = np.array(point) * [w, h] / 1000
        if not ((uv >= 0).all() and (uv < [w, h]).all()):
            continue
        z = depth[valid, 0, int(uv[1]), int(uv[0])]
        pixel = z[:, None] * np.r_[uv, 1.]
        point = np.linalg.solve(track["intrinsics"][valid, 0], pixel[..., None])[..., 0]
        local = (point - track["location"][valid, 0]) @ axes.T / track["scale"][valid, 0, None]
        rays.append(np.nanmedian(local[:, :2], axis=0))
    return unit(np.array(rays)) if rays else np.empty((0, 2))


def identify_controls(sticks, local, view, valid, passive=None):
    """Infer stick axes from all attempted movements, including those that ended badly."""
    controls = np.array([stick_dir(int(s))[:2] if s < CELLS else (0., 0.) for s in sticks])
    delta = np.diff(local[..., :2], axis=1)
    right = view[:, :-1, ::-1] * [1, -1]
    frame = np.stack((right, view[:, :-1]), axis=2)
    motion = np.einsum("btij,btj->bti", frame, delta)
    if passive is not None and (passive & valid).any():
        coast = np.median(motion[passive & valid], axis=0)
        motion = motion - np.nan_to_num(coast)
    measured = unit(np.nansum(motion, axis=1))
    use = valid & controls.any(1) & measured.any(1)
    if not use.any():
        return controls, 0.
    # Orthogonal Procrustes also permits swapped or reflected axes. One measured
    # direction alone is insufficient to identify a full controller frame.
    u, s, vt = np.linalg.svd(controls[use].T @ measured[use])
    predicted = controls @ (u @ vt)
    confidence = np.clip(2 * s.min() / use.sum(), 0, 1)
    return predicted, float(confidence)


def opportunities(track, depth, note, state, sticks, ticks, valid, passive=None):
    """Score every observed stopping point, including the useful part of a failed attempt."""
    local = track["displacement"] @ state.axes.T
    good = valid & np.isfinite(local[:, 0]).all(-1)
    if not good.any():
        return []
    rays = bearings(note, depth, track, state.axes, good)
    sign = note.get("vertical")
    if sign not in (-1, 1):
        sign = 0
    view = unit((track["camera"][..., 2] @ state.axes.T)[..., :2])
    headings, confidence = identify_controls(sticks, local, view, good, passive)
    options = []
    for i in np.flatnonzero(good & (sticks < CELLS)):
        x, y = headings[i]
        if not (x or y):
            continue
        heading = np.arctan2(x, y) + np.arctan2(view[i, :, 0], view[i, :, 1])
        expected = np.stack([np.sin(heading), np.cos(heading)], -1)
        delta = np.diff(local[i, :, :2], axis=0)
        distance = np.linalg.norm(delta, axis=-1).cumsum()
        forward = np.sum(delta * expected[:-1], axis=1).cumsum()
        for k, tick in enumerate(ticks[1:], 1):
            if not np.isfinite(distance[k-1]):
                break
            change = local[i, k]
            target = state.trail[-1] + change
            novelty = np.linalg.norm(target[None, :2] - state.trail[:, :2], axis=1).min()
            length = max(1e-8, distance[k-1])
            agreement = 1 - confidence * (1 - np.clip(forward[k-1] / length, 0, 1))
            efficiency = np.clip(np.linalg.norm(change[:2]) / length, 0, 1)
            prior = np.max(rays @ unit(change[:2]), initial=0.)
            rise = sign * change[2]
            # Traversing level ground can be useful. Penalize lost height in body units
            # continuously, even when all proposed directions descend.
            score = novelty * agreement * efficiency * (1 + prior) * (1 + np.tanh(rise))
            if np.isfinite(score) and score > 0:
                options.append(dict(index=int(i), sample=k, tick=int(tick), score=float(score),
                                    gain=float(rise), novelty=float(novelty), agreement=float(agreement),
                                    prior=float(prior), xyz=target.tolist()))
    return sorted(options, key=lambda item: item["score"], reverse=True)
