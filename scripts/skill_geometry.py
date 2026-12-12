"""Estimate steering corrections from the visual effects of the player's experiments."""

import cv2
import numpy as np

from couch.adapter.base import CELLS, STICK, stick_dir
from scripts.skill_trials import neutral


def agreement(rows, shape):
    """Undo the reflection of the second observation and require overlapping localizations."""
    h, w = shape[:2]
    boxes, centers = [], []
    for i, row in enumerate(rows):
        if not isinstance(row, dict) or not isinstance(row.get("target"), list) or len(row["target"]) != 4:
            return None
        try:
            left, top, right, bottom = np.asarray(row["target"], float) / 1000
        except (ValueError, TypeError):
            return None
        if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
            return None
        if i:
            left, right = 1-right, 1-left
        boxes.append([left*w, top*h, right*w, bottom*h])
        for key in ("head", "feet"):
            xy = row.get(key)
            if isinstance(xy, list) and xy and isinstance(xy[0], (int, float)) and 0 <= xy[0] <= 1000:
                centers.append((1000-xy[0] if i else xy[0]) * w/1000)
    if len(boxes) != 2:
        return None
    a = np.array(boxes)
    if np.any(a[:, :2].max(0) >= a[:, 2:].min(0)):
        return None
    return a.mean(0), float(np.mean(centers)) if centers else w/2


def track(box, frames):
    """Track a textured target by mutual local features and robust similarity transforms."""
    x0, y0, x1, y1 = np.rint(box).astype(int)
    sift, matcher = cv2.SIFT_create(contrastThreshold=.01), cv2.BFMatcher()
    mask = np.zeros(frames.shape[2:4], np.uint8)
    mask[y0:y1, x0:x1] = 255
    ref, desc = sift.detectAndCompute(cv2.cvtColor(frames[0, 0], cv2.COLOR_RGB2GRAY), mask)
    locations = np.full((*frames.shape[:2], 4), np.nan, np.float32)
    if len(ref) < 4:
        return locations
    source = np.array([k.pt for k in ref])
    center = np.array([(x0+x1)/2, (y0+y1)/2, 1])
    for t, batch in enumerate(frames):
        for i, rgb in enumerate(batch):
            keys, values = sift.detectAndCompute(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), None)
            if len(keys) < 4:
                continue
            back = matcher.match(values, desc)
            matches = [m for m in matcher.match(desc, values) if back[m.trainIdx].trainIdx == m.queryIdx]
            if len(matches) < 4:
                continue
            src = source[[m.queryIdx for m in matches]]
            dst = np.array([keys[m.trainIdx].pt for m in matches])
            matrix, inliers = cv2.estimateAffinePartial2D(src, dst)
            if matrix is not None:
                scale = np.linalg.norm(matrix[0, :2])
                if scale > 0:
                    locations[t, i] = [*(matrix @ center), scale, inliers.sum()]
    return locations


def reliable(support):
    counts = np.nan_to_num(support)
    signal = (255 * np.log1p(counts) / np.log1p(max(1, counts.max()))).astype(np.uint8)
    boundary = cv2.threshold(signal, 0, 255, cv2.THRESH_OTSU)[0]
    return (signal > boundary) & (counts >= 4)


def bracket(probes, locations, center, span):
    """Interpolate between observed motions that put the object on opposite sides."""
    stick = probes[0, :, 0]
    moving = (stick != STICK["center"]) & (stick < CELLS)
    if not moving.any():
        return None
    loc = locations[1:len(probes)-span+1]
    u, size, support = loc[:, :, 0], loc[:, :, 2], loc[:, :, 3]
    good = np.minimum.accumulate(reliable(support), axis=0)
    gain = np.nansum(np.where(good, support, 0) * np.log(size), axis=0)
    best = np.where(moving, gain, -np.inf).argmax()
    opposite = np.sign(u-center) * np.sign(u[:, best:best+1]-center) < 0
    candidates = moving & good & good[:, best:best+1] & opposite
    if not candidates.any():
        return None
    xy = np.array([stick_dir(int(k))[:2] for k in stick.clip(max=CELLS-1)])
    other = np.where(candidates.any(0), xy @ xy[best], -np.inf).argmax()
    t = candidates[:, other]
    weight = (center-u[t, best]) / (u[t, other]-u[t, best])
    return dict(heading=int(stick[best]), correction=int(stick[other]), span=span,
                approach=int(good[:, best].sum()), fraction=weight.tolist(), gains=gain.tolist())


def refine(model, buttons, control, rng, count):
    span, length = model["span"], model["approach"]
    probes = neutral(length + 2*span, count, buttons)
    probes[:length, :, 0] = model["heading"]
    weight = rng.permutation(np.resize(model["fraction"], count))
    duration = np.rint(weight*length).astype(int).clip(0, length)
    phase = rng.permutation(np.linspace(0, 1, count))
    times = rng.permutation(np.linspace(0, length, count)).astype(int)
    for i, (n, location, press) in enumerate(zip(duration, phase, times, strict=True)):
        start = round(location*(length-n))
        probes[start:start+n, i, 0] = model["correction"]
        if control in buttons:
            probes[press:press+span, i, buttons.index(control)+1] = 1
    return probes


def closer(locations, box, center):
    """Rank sustained approaches by apparent target size and horizontal alignment."""
    x, scale = locations[:, :, 0], locations[:, :, 2]
    relative = (x-center) / (scale*(box[2]-box[0]))
    scores = np.where(reliable(locations[:, :, 3]), scale / (1+relative**2), 0)
    score = np.median(scores, axis=0)
    return int(score.argmax()) if score.max() > 0 else None
