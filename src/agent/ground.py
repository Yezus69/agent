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
import heapq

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
    still: bool = False           # the picture did not move: by the fit, or by the pixels when there is no fit
                                  # (a featureless lawn under a standing body fits nothing and changes nothing)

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

    def relative_velocity(self, previous, current, *, min_ratio: float = 0.35) -> np.ndarray | None:
        """Body displacement against the background, in normalised coordinates per decision.

        The homography maps a point in the PREVIOUS picture onto the current background. Subtracting that
        carried previous body position from its current measurement separates locomotion from camera motion.
        This works when the camera follows the body, stays fixed, or moves independently; a still background
        is valid evidence. The caller must provide consecutive reliable observations of the same body, without
        a localisation correction between them, and multiply by the image dimensions to obtain pixels.

        Unlike ``carry``, a missing or unreliable transform is not treated as an identity: an absent camera
        measurement must not become a fabricated movement lesson.
        """
        if not self.ok or self.failed or not np.isfinite(self.ratio) or self.ratio < min_ratio:
            return None
        try:
            before = np.asarray(previous, dtype=np.float64)
            after = np.asarray(current, dtype=np.float64)
            H = np.asarray(self.H, dtype=np.float64)
        except (TypeError, ValueError):
            return None
        if before.shape != (2,) or after.shape != (2,) or H.shape != (3, 3):
            return None
        if not np.isfinite(before).all() or not np.isfinite(after).all() or not np.isfinite(H).all():
            return None
        carried = H @ np.r_[before, 1.0]
        if not np.isfinite(carried).all() or abs(carried[2]) < 1e-9:
            return None
        velocity = after - carried[:2] / carried[2]
        return velocity if np.isfinite(velocity).all() else None


class GroundMotion:
    """One instance's frame-to-frame background homography."""

    CELLS = (3, 4)
    PER_CELL = 25
    MIN_TRACKED = 12
    MIN_RATIO = 0.35
    STILL_PX = 1.0         # the moat's scrolling texture reads ~0.5 px with a still camera (sealed)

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
        motion.still = (motion.shift < self.STILL_PX if motion.H is not None
                        else float(cv2.absdiff(g, self.prev).mean()) < self.STILL_PX)
        self.prev = g
        self.prev_corners = self._corners(g, mask)
        self.last = motion
        return motion


class VideoBodyTrack:
    """Keep a visually seeded object's identity through a forward-only video stream.

    The lowest visible mask edge is an image anchor, not evidence of ground support.
    An empty mask leaves the session alive so an occluded body can reappear.
    """

    MODEL = "facebook/sam2.1-hiera-tiny"
    REVISION = "de431c4043854a71d8101e17995dfe596bf101a5"

    def __init__(self, device="cpu", shared=None) -> None:
        import threading
        import torch

        self.torch = torch
        if shared is None:
            from transformers import Sam2VideoModel, Sam2VideoProcessor

            self.device = torch.device(device)
            self.dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
            self.model = Sam2VideoModel.from_pretrained(
                self.MODEL, revision=self.REVISION, local_files_only=True, dtype=self.dtype,
            ).to(self.device).eval()
            self.processor = Sam2VideoProcessor.from_pretrained(
                self.MODEL, revision=self.REVISION, local_files_only=True,
            )
            self._lock = threading.RLock()
        else:
            self.device, self.dtype = shared.device, shared.dtype
            self.model, self.processor, self._lock = shared.model, shared.processor, shared._lock
        self.reset()

    def reset(self) -> None:
        with self._lock:
            self.session, self.last, self._step, self._index = None, None, None, 0
            self._prepared = None

    @staticmethod
    def prepare_batch(trackers, frames, step: int) -> None:
        """Encode current frames together; each tracker retains its own mask history and decoder."""
        if len(trackers) < 2:
            return
        leader = trackers[0]
        if len(trackers) != len(frames) or any(
                t.model is not leader.model or t.session is None or (t._step is not None and step <= t._step)
                for t in trackers):
            raise ValueError("batched video frames need active shared-model sessions and increasing steps")
        with leader._lock, leader.torch.inference_mode():
            inputs = leader.processor(images=list(frames), device=leader.device, return_tensors="pt").to(
                leader.device, dtype=leader.dtype)
            features = leader.model.get_image_features(inputs.pixel_values, return_dict=True)
            for j, tracker in enumerate(trackers):
                tracker.session.cache.cache_vision_features(tracker._index, {
                    "vision_feats": [f[:, j:j + 1].contiguous() for f in features.fpn_hidden_states],
                    "vision_pos_embeds": [p[:, j:j + 1].contiguous() for p in features.fpn_position_encoding],
                })
                tracker._prepared = (step, inputs.pixel_values[j:j + 1], inputs.original_sizes[j:j + 1])

    def seed(self, rgb, box, step: int) -> dict:
        """Start from a current-frame box observed independently of this tracker."""
        box = np.asarray(box, dtype=float)
        if box.shape != (4,) or not np.isfinite(box).all():
            raise ValueError("video body seed needs finite normalized xyxy extents")
        box = np.clip(box, 0, 1)
        if np.any(box[2:] <= box[:2]):
            raise ValueError("video body seed has no visible area")
        with self._lock:
            self.reset()
            self.session = self.processor.init_video_session(
                inference_device=self.device, inference_state_device=self.device,
                video_storage_device=self.device, dtype=self.dtype,
            )
            return self._run(rgb, int(step), box)

    def track(self, rgb, step: int) -> dict:
        with self._lock:
            if self.session is None:
                return dict(box=None, feet=None, clipped=False, mask=None, score=None, step=int(step))
            if self._step is not None and int(step) <= self._step:
                if int(step) == self._step:
                    return self.last
                raise ValueError("video body frames must arrive in increasing decision order")
            return self._run(rgb, int(step))

    def _run(self, rgb, step, box=None) -> dict:
        rgb = np.array(rgb, dtype=np.uint8, order="C", copy=True)
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("video body tracking needs an RGB frame")
        h, w = rgb.shape[:2]
        prepared, self._prepared = self._prepared, None
        if prepared is not None and prepared[0] == step:
            pixels, original_sizes = prepared[1:]
        else:
            inputs = self.processor(images=rgb, device=self.device, return_tensors="pt").to(self.device, dtype=self.dtype)
            pixels, original_sizes = inputs.pixel_values, inputs.original_sizes
        if box is not None:
            self.processor.add_inputs_to_inference_session(
                self.session, frame_idx=0, obj_ids=1,
                input_boxes=[[(box * [w, h, w, h]).tolist()]], original_size=original_sizes[0],
            )
        with self.torch.inference_mode():
            output = self.model(inference_session=self.session, frame_idx=self._index, frame=pixels[0])
            mask = self.processor.post_process_masks(
                [output.pred_masks], original_sizes=original_sizes, binarize=True,
            )[0].squeeze().cpu().numpy().astype(bool)
            score = float(output.object_score_logits.squeeze().float().cpu())
        if not np.isfinite(score) or score <= 0:
            mask.fill(False)
        ys, xs = np.nonzero(mask)
        extents, feet, clipped = None, None, False
        if len(xs):
            extents = np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]) / [w, h, w, h]
            clipped = bool(ys.max() == h - 1)
            if not clipped:
                feet = [(extents[0] + extents[2]) / 2, extents[3]]
            extents = extents.tolist()
        # The installed streaming API retains all frames by default. Future forward inference
        # uses the conditioning output plus only these recent mask memories/object pointers.
        keep = max(self.model.config.num_maskmem, self.model.config.max_object_pointers_in_encoder)
        for key in list(self.session.processed_frames):
            if key not in (0, self._index):
                del self.session.processed_frames[key]
        for bank in self.session.output_dict_per_obj.values():
            for key in list(bank["non_cond_frame_outputs"]):
                if key < self._index - keep + 1:
                    del bank["non_cond_frame_outputs"][key]
        for bank in self.session.frames_tracked_per_obj.values():
            for key in list(bank):
                if key != 0 and key < self._index - keep + 1:
                    del bank[key]
        self._index += 1
        self._step = step
        self.last = dict(box=extents, feet=feet, clipped=clipped, mask=mask, score=score, step=step)
        return self.last


class BodyTrack:
    """Where the controlled body is on the screen, between the slow mind's looks.

    The mind names the body (a box and the point between its feet) each time it picks a destination. From those
    boxes the loop LEARNS what the body looks like: a colour histogram of the pixels inside the mind's boxes
    against the pixels outside them (the background changes from look to look, the body does not), read as a
    per-pixel likelihood ratio by back-projection. Every decision the body is measured as the densest blob of
    body-coloured pixels near where it was (the flow inside the box carries it in between; a fixed camera sees
    the body cross the picture, a following one sees it stay). Sealed on this game's recording: a template of the
    body ages within five decisions (land hit rate 42-52%), while its colours find it in 97% of frames.

    A first-person view has no visible body: `look(None, None)` places the feet at a fixed point near the bottom
    of the picture and the servo learns how the stick moves the world past that point instead."""

    BINS = (18, 4, 4)
    SEARCH = 30            # px around the carried box in which the body is looked for
    SEARCH_LOST = 60       # ... when it was not found for a while
    LOOKS_READY = 2        # mind's boxes needed before the colour model is trusted
    PEAK = 0.30            # template match that moves the box (sealed: land hit 0.42 -> 0.52 vs 0.50)
    LEARN = 0.50           # template match the servo may learn from (wrong-fresh 4% on land)
    REFRESH = 0.80         # a match this good renews the template (the body animates)
    FIRST_PERSON_FEET = (0.5, 0.9)

    def __init__(self, width: int = 320, hold: int = 400, lost_after: int = 8) -> None:
        self.width = int(width)
        self.hold = int(hold)
        self.lost_after = int(lost_after)
        self.flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
        self.box: np.ndarray | None = None       # normalised xyxy
        self.feet: np.ndarray | None = None      # normalised (x, y)
        self.age = 0                             # decisions since the mind's last look
        self.prev: np.ndarray | None = None
        self.since_measured = 0                  # decisions since the body was last found
        self.measured = 0
        self.fixed = False                       # no visible body: the feet are a fixed screen point
        self.body_hist = np.zeros(self.BINS, dtype=np.float32)
        self.bg_hist = np.zeros(self.BINS, dtype=np.float32)
        self.looks = 0
        self.ratio: np.ndarray | None = None     # back-projection table, uint8 scaled log likelihood ratio
        self.template: np.ndarray | None = None  # RGB crop of the body, the fallback when its colours do not find it
        self.template_peak = 0.0                 # the last template match
        self.by_colour = 0                       # measurements by colour / by template, for the record
        self.by_template = 0
        self.body_hw = np.array([24.0, 32.0])    # the mind's actual box size, never a dilated search window
        self.feet_offset = np.array([0.0, 0.5]) # feet relative to box centre, in units of box width/height
        self.measured_centre: np.ndarray | None = None  # last appearance/semantic measurement, before flow drift

    # -- the colour model ------------------------------------------------------------------------------------
    @staticmethod
    def _hsv(rgb: np.ndarray) -> np.ndarray:
        return cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2HSV)

    def _learn(self, rgb: np.ndarray) -> None:
        """The mind's box: its pixels are the body, the rest of the picture is not."""
        h, w = rgb.shape[:2]
        x0, y0, x1, y1 = np.clip((self.box * [w, h, w, h]).astype(int), 0, [w, h, w, h])
        if x1 - x0 < 4 or y1 - y0 < 4:
            return
        hsv = self._hsv(rgb)
        hb, sb, vb = self.BINS
        body = cv2.calcHist([hsv[y0:y1, x0:x1]], [0, 1, 2], None, [hb, sb, vb], [0, 180, 0, 256, 0, 256])
        mask = np.full((h, w), 255, np.uint8)
        mask[max(0, y0 - 6):y1 + 6, max(0, x0 - 6):x1 + 6] = 0
        bg = cv2.calcHist([hsv], [0, 1, 2], mask, [hb, sb, vb], [0, 180, 0, 256, 0, 256])
        self.body_hist = 0.8 * self.body_hist + body / max(1.0, body.sum())
        self.bg_hist = 0.8 * self.bg_hist + bg / max(1.0, bg.sum())
        self.looks += 1
        pb = self.body_hist / max(1e-9, self.body_hist.sum())
        pg = self.bg_hist / max(1e-9, self.bg_hist.sum())
        lr = np.log((pb + 1e-5) / (pg + 1e-5))
        lr[pb < 0.01] = 0.0                       # a colour the box hardly holds is not the body's
        # colours at least five times likelier inside the body than outside count; scaled to 0..255
        self.ratio = np.clip((lr - np.log(5.0)) / (np.log(60.0) - np.log(5.0)), 0.0, 1.0).astype(np.float32) * 255.0

    @property
    def model_ready(self) -> bool:
        return self.ratio is not None and self.looks >= self.LOOKS_READY and float(self.ratio.max()) > 100.0

    def _find_body(self, rgb: np.ndarray, radius: int) -> tuple | None:
        """The densest body-sized window of body-coloured pixels within `radius` px of the current box:
        (cx, cy, bw, bh, density) in px, or None when no window is a quarter body-coloured."""
        h, w = rgb.shape[:2]
        bw, bh = (int(round(v)) for v in np.clip(self.body_hw, 4, [w, h]))
        cx, cy = (self.box[:2] + self.box[2:]) / 2 * [w, h]
        xs, ys = int(max(0, cx - radius - bw)), int(max(0, cy - radius - bh))
        xe, ye = int(min(w, cx + radius + bw)), int(min(h, cy + radius + bh))
        if xe - xs < bw + 2 or ye - ys < bh + 2:
            return None
        hsv = self._hsv(rgb[ys:ye, xs:xe])
        # Explicit bin lookup avoids OpenCV interpreting the last histogram axis as image channels. With
        # the 18x4x4 histogram, some builds return zero even for colours whose learned likelihood is 255.
        bins = hsv.astype(np.uint16) * np.asarray(self.BINS, dtype=np.uint16) // [180, 256, 256]
        bp = self.ratio[bins[..., 0], bins[..., 1], bins[..., 2]] / 255.0
        dens = cv2.boxFilter(bp, -1, (bw, bh), normalize=True)
        yy, xx = np.mgrid[0:dens.shape[0], 0:dens.shape[1]]
        dist = np.hypot(xx + xs - cx, yy + ys - cy)
        score = dens * np.clip(1.0 - 0.25 * dist / max(1.0, radius + max(bw, bh)), 0.7, 1.0)
        # windows must lie inside the region: the filter is undefined near its border
        score[:bh // 2] = 0
        score[-(bh // 2) or None:] = 0
        score[:, :bw // 2] = 0
        score[:, -(bw // 2) or None:] = 0
        k = int(np.argmax(score))
        py, px = divmod(k, dens.shape[1])
        if dens[py, px] < 0.12:                   # a body is only part body-coloured (a third, on this game)
            return None
        return (xs + px, ys + py, bw, bh, float(dens[py, px]))

    # -- the interface ---------------------------------------------------------------------------------------
    def look(self, box, feet, seen: np.ndarray | None = None, now: np.ndarray | None = None) -> None:
        """The mind saw the body at `box` (normalised) in the picture `seen` (RGB at the working width); `now` is
        the current picture. `box` None = no visible body (a first-person view)."""
        self.age = 0
        if box is None:
            self.fixed = True
            self.feet = np.array(self.FIRST_PERSON_FEET, dtype=np.float64)
            fx, fy = self.feet
            self.box = np.array([fx - 0.05, fy - 0.08, fx + 0.05, fy])
            self.since_measured = 0
            return
        self.fixed = False
        self.box = np.asarray(box, dtype=np.float64).copy()
        self.feet = np.asarray(feet, dtype=np.float64).copy()
        self.measured_centre = (self.box[:2] + self.box[2:]) / 2
        self.since_measured = 3                   # the mind's frame is old: not yet measured in the current one
        self.template = None
        if seen is not None:
            h, w = seen.shape[:2]
            size = self.box[2:] - self.box[:2]
            self.body_hw = np.clip(size * [w, h], 4, [w, h])
            self.feet_offset = (self.feet - (self.box[:2] + self.box[2:]) / 2) / np.maximum(size, 1e-6)
            self._learn(seen)
            self._cut_template(seen)
        if now is not None:
            self._measure(now, self.SEARCH_LOST)

    def _cut_template(self, rgb: np.ndarray) -> None:
        h, w = rgb.shape[:2]
        x0, y0, x1, y1 = np.clip((self.box * [w, h, w, h]).astype(int), 0, [w, h, w, h])
        if x1 - x0 < 6 or y1 - y0 < 8:
            return
        t = rgb[y0:y1, x0:x1]
        if t.std() >= 8:
            self.template = np.ascontiguousarray(t)

    def _template_match(self, rgb: np.ndarray, s: int) -> tuple[np.ndarray | None, float]:
        """Template displacement and score, without changing identity before colour/template arbitration."""
        if self.template is None:
            return None, 0.0
        h, w = rgb.shape[:2]
        th, tw_ = self.template.shape[:2]
        x0, y0 = self.box[:2] * [w, h]
        xs, ys = int(max(0, x0 - s)), int(max(0, y0 - s))
        xe, ye = int(min(w, x0 + tw_ + s)), int(min(h, y0 + th + s))
        if xe - xs <= tw_ + 2 or ye - ys <= th + 2:
            return None, 0.0
        res = cv2.matchTemplate(rgb[ys:ye, xs:xe], self.template, cv2.TM_CCOEFF_NORMED)
        _, peak, _, loc = cv2.minMaxLoc(res)
        d = np.array([(xs + loc[0]) / w, (ys + loc[1]) / h]) - self.box[:2]
        return d, float(peak)

    def _measure(self, rgb: np.ndarray, radius: int) -> bool:
        """Find the body by colour, using a reliable nearby template to distinguish competing appearances.

        The flow prior can drift onto moving scenery. Colour must be allowed to recover the body elsewhere
        in the search window without agreement from that failed prior. A strong competing template near the
        last measured body can resolve an ambiguity; a distant background match cannot veto recovery. Neither
        detector may enlarge the identity box or move its feet independently of measured body geometry.
        """
        h, w = rgb.shape[:2]
        found = self._find_body(rgb, radius) if self.model_ready else None
        delta, peak = self._template_match(rgb, radius)
        self.template_peak = peak
        prior = (self.box[:2] + self.box[2:]) / 2 * [w, h]
        stable = prior if self.measured_centre is None else self.measured_centre * [w, h]
        tolerance = max(6.0, 0.6 * float(max(self.body_hw)))
        if found is not None:
            colour_centre = np.array(found[:2])
            conflicts = delta is not None and peak >= self.REFRESH and \
                np.linalg.norm(prior + delta * [w, h] - stable) <= tolerance and \
                np.linalg.norm(colour_centre - (prior + delta * [w, h])) > tolerance / 2
            if conflicts:
                found = None
        if found is not None:
            cx, cy, bw, bh, _ = found
            self.box = np.array([(cx - bw / 2) / w, (cy - bh / 2) / h,
                                 (cx + bw / 2) / w, (cy + bh / 2) / h])
            self.feet = (np.array([cx, cy]) + self.feet_offset * [bw, bh]) / [w, h]
            self.measured_centre = np.array([cx / w, cy / h])
            self.since_measured = 0
            self.measured += 1
            self.by_colour += 1
            return True
        if delta is not None and peak >= self.LEARN:
            self.box = self.box + np.r_[delta, delta]
            self.feet = self.feet + delta
            self.measured_centre = (self.box[:2] + self.box[2:]) / 2
            if peak >= self.REFRESH:
                self._cut_template(rgb)
            self.since_measured = 0
            self.measured += 1
            self.by_template += 1
            return True
        return False

    def lose(self) -> None:
        self.box = self.feet = None
        self.measured_centre = None
        self.prev = None
        self.fixed = False

    def step(self, rgb: np.ndarray, gray: np.ndarray, motion: Motion) -> None:
        """`rgb` and `gray`: the current picture at the working width."""
        prev, self.prev = self.prev, gray
        if self.box is None:
            return
        self.age += 1
        if motion.cut:
            self.lose()
            return
        if self.fixed:
            return
        self.since_measured += 1
        h, w = gray.shape
        # 1. prior: the flow inside the box (texture-weighted)
        # Background stillness does not imply body stillness: a fixed camera sees the avatar move across it.
        if prev is not None:
            x0, y0, x1, y1 = np.clip((self.box * [w, h, w, h]).astype(int), 0, [w, h, w, h])
            if x1 - x0 >= 4 and y1 - y0 >= 4:
                flow = self.flow.calc(prev, gray, None)
                g = gray[y0:y1, x0:x1]
                gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
                gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
                tw = np.minimum(np.hypot(gx, gy) / 60.0, 1.0)
                if tw.sum() >= 4:
                    f = flow[y0:y1, x0:x1]
                    d = np.array([(f[..., 0] * tw).sum(), (f[..., 1] * tw).sum()]) / tw.sum() / [w, h]
                    self.box = self.box + np.r_[d, d]
                    self.feet = self.feet + d
        # 2. measurement: the body's own colours, else its template, near the carried box
        self._measure(rgb, self.SEARCH if self.since_measured <= 3 else self.SEARCH_LOST)

    @property
    def known(self) -> bool:
        if self.box is None or self.age > self.hold:
            return False
        if self.fixed:
            return True
        return self.since_measured <= self.lost_after

    @property
    def fresh(self) -> bool:
        """Measured within the last two decisions (or a fixed first-person body): evidence the servo may learn from."""
        return self.box is not None and (self.fixed or self.since_measured <= 2)

    def summary(self) -> dict:
        return dict(box=None if self.box is None else np.round(self.box, 3).tolist(), age=self.age,
                    measured=self.measured, since_measured=self.since_measured, fixed=self.fixed,
                    looks=self.looks, model_ready=self.model_ready, by_colour=self.by_colour, by_template=self.by_template)


class ServoModel:
    """v = M u: the body's velocity relative to the ground (px at the working width, at the feet) per unit stick.

    The FAST map adapts to current motion. The REFERENCE map bootstraps from that map, then changes only through
    explicitly confirmed ordinary locomotion supplied to ``update_reference``. Its own predicted speed is not
    evidence that a surface is ordinary: using that prediction to admit corrections locks in a bad calibration.
    The MEDIUM ratio compares achieved motion with this independently maintained reference."""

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
        self.M_ref: np.ndarray | None = None  # the map of the usual medium
        self.ref_n = 0

    def update(self, u: np.ndarray, v: np.ndarray) -> float | None:
        """One moving decision: stick vector `u` (unit-ish) produced body velocity `v` (px). Returns the medium
        ratio of this sample against the reference map (None before there is one)."""
        u = np.asarray(u, dtype=np.float64)
        v = np.asarray(v, dtype=np.float64)
        if np.linalg.norm(u) < 0.3 or not np.isfinite(v).all():
            return None
        ratio = self.medium(u, v)
        prior = self.P / self.forget
        Pu = prior @ u
        k = Pu / (1.0 + u @ Pu)
        err = v - u @ self.M
        self.M += np.outer(k, err)
        # Joseph form preserves covariance positivity; subtraction alone amplifies tiny
        # asymmetries across thousands of retained samples until the gains become invalid.
        remainder = np.eye(2) - np.outer(k, u)
        self.P = self._covariance(remainder @ prior @ remainder.T + np.outer(k, k))
        self.n += 1
        pred = u @ self.M
        self.residual = 0.95 * self.residual + 0.05 * float(np.linalg.norm(v - pred))
        self.gain = 0.95 * self.gain + 0.05 * float(np.linalg.norm(pred))
        if self.M_ref is None:
            if self.ready:
                self.M_ref = self.M.copy()
                self.ref_n = 1
        return ratio

    def update_reference(self, u, v, rate: float = 0.04) -> bool:
        """Correct the observed direction using independently confirmed ordinary motion.

        The caller must verify body identity and grounded, button-free locomotion
        in the sample's own source frame. A medium ratio or predicted movement
        must never authorize this update. Orthogonal input directions remain unchanged.
        """
        u, v = np.asarray(u, dtype=np.float64), np.asarray(v, dtype=np.float64)
        if (u.shape != (2,) or v.shape != (2,) or not np.isfinite(u).all() or not np.isfinite(v).all()
                or not np.isfinite(rate) or not 0 < rate <= 1):
            return False
        energy = float(u @ u)
        if energy < 0.09 or np.linalg.norm(v) < 1e-6:
            return False
        if self.M_ref is None:
            self.M_ref = np.zeros((2, 2), dtype=np.float64)
        error = v - u @ self.M_ref
        self.M_ref += float(rate) * np.outer(u, error) / energy
        self.ref_n += 1
        return True

    def medium(self, u, v) -> float | None:
        """Achieved speed over the speed the reference map predicts for this stick (None without a reference)."""
        if self.M_ref is None:
            return None
        pred = np.linalg.norm(np.asarray(u, dtype=np.float64) @ self.M_ref)
        if pred < 2.0:                            # a direction that barely moves the picture cannot be read
            return None
        return float(np.linalg.norm(v) / pred)

    @property
    def ready(self) -> bool:
        """Calibration survives a slow medium: weak recent motion does not erase a learned controller.

        Bootstrap still requires enough samples and real motion. Once a usable reference was learned, it is
        also sufficient for readiness, matching ``M_use`` which steers with that reference when the fast map
        collapses against an obstacle or in a different medium.
        """
        if self.n < self.min_samples:
            return False
        if self.gain > 1.0:
            return True
        if self.M_ref is None or not np.isfinite(self.M_ref).all():
            return False
        return float(np.linalg.norm(self.DIRS @ self.M_ref, axis=1).mean()) > 1.0

    @property
    def M_use(self) -> np.ndarray:
        """The map to steer by: the fast map while it is strong, else the reference (in a slow medium the fast map
        fits noise, but the stick's DIRECTIONS do not change with the medium under a camera-relative control)."""
        if self.M_ref is None:
            return self.M
        ref_gain = float(np.linalg.norm(self.DIRS @ self.M_ref, axis=1).mean())
        fast_gain = float(np.linalg.norm(self.DIRS @ self.M, axis=1).mean())
        return self.M if fast_gain >= 0.5 * ref_gain and self.residual < 1.5 * max(fast_gain, 1e-6) else self.M_ref

    def predict(self, u) -> np.ndarray:
        return np.asarray(u, dtype=np.float64) @ self.M_use

    def choose(self, error_px: np.ndarray, current: int | None = None, margin: float = 0.08) -> int:
        """Direction index (0-7, ServoModel.DIRS order) whose predicted motion best aligns with `error_px`;
        keeps `current` unless another direction is better by `margin` in cosine."""
        e = np.asarray(error_px, dtype=np.float64)
        en = np.linalg.norm(e)
        if en < 1e-6:
            return 0 if current is None else current
        pred = self.DIRS @ self.M_use                               # (8, 2)
        pn = np.linalg.norm(pred, axis=1) + 1e-6
        score = (pred @ e) / (pn * en) + 0.02 * pn / pn.max()       # alignment, speed as a tie-break
        best = int(np.argmax(score))
        if current is not None and 0 <= current < 8 and score[best] - score[current] < margin:
            return current
        return best

    def summary(self) -> dict:
        return dict(samples=self.n, M=np.round(self.M, 2).tolist(), residual=round(self.residual, 2),
                    gain=round(self.gain, 2), ready=self.ready,
                    M_ref=None if self.M_ref is None else np.round(self.M_ref, 2).tolist(), ref_n=self.ref_n)

    def state(self) -> dict:
        return dict(M=self.M.tolist(), P=self.P.tolist(), n=self.n, residual=self.residual, gain=self.gain,
                    M_ref=None if self.M_ref is None else self.M_ref.tolist(), ref_n=self.ref_n)

    @staticmethod
    def _covariance(value) -> np.ndarray:
        p = np.asarray(value, dtype=np.float64)
        if (p.shape != (2, 2) or not np.isfinite(p).all()
                or not np.allclose(p, p.T, rtol=1e-6, atol=1e-8)):
            return np.eye(2) * 100.0
        eigenvalues, vectors = np.linalg.eigh((p + p.T) * 0.5)
        if eigenvalues.min() <= 0:
            return np.eye(2) * 100.0
        # An unobserved input remains as uncertain as at bootstrap, without exponential
        # covariance growth eventually destroying the observed direction's precision.
        return (vectors * np.clip(eigenvalues, 1e-6, 100.0)) @ vectors.T

    def load(self, s: dict) -> None:
        self.M = np.asarray(s["M"], dtype=np.float64)
        self.P = self._covariance(s["P"])
        self.n, self.residual, self.gain = int(s["n"]), float(s["residual"]), float(s["gain"])
        self.M_ref = None if s.get("M_ref") is None else np.asarray(s["M_ref"], dtype=np.float64)
        self.ref_n = int(s.get("ref_n", 0))


class DepthGround:
    """Temporary floor geometry from an RGB frame and independently grounded feet.

    Relative inverse depth of a plane is affine in image coordinates. Fit that
    relation just below the body; excess inverse depth indicates a surface in
    front of the predicted floor. Missing or inconsistent geometry stays unknown.
    These predictions are never observations for the persistent ground learner.
    """

    MODEL = "depth-anything/Depth-Anything-V2-Small-hf"
    REVISION = "5426e4f0f36572d16453bbda7a8389317b1bef99"

    def __init__(self, device, *, local_files_only: bool = True):
        import threading
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self.device = torch.device(device)
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        options = dict(revision=self.REVISION, local_files_only=local_files_only)
        self.processor = AutoImageProcessor.from_pretrained(self.MODEL, **options)
        self.model = AutoModelForDepthEstimation.from_pretrained(self.MODEL, dtype=self.dtype, **options).to(self.device).eval()
        self.lock = threading.Lock()

    def snapshot(self, rgb, feet, body_box):
        """Return same-frame ``blocked/ground/known`` masks, or None without a supported floor fit."""
        import torch

        image = np.asarray(rgb, dtype=np.uint8)
        if self._seed(image.shape[:2], feet, body_box) is None:
            return None
        with self.lock, torch.inference_mode():
            inputs = self.processor(images=image, return_tensors="pt").to(self.device, dtype=self.dtype)
            prediction = self.model(**inputs).predicted_depth
            depth = torch.nn.functional.interpolate(prediction[:, None].float(), size=image.shape[:2],
                                                    mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
        return self.fit(depth, feet, body_box)

    @staticmethod
    def _seed(shape, feet, body_box):
        feet, box = np.asarray(feet, float), np.asarray(body_box, float)
        if (feet.shape != (2,) or box.shape != (4,) or not np.isfinite(np.r_[feet, box]).all()
                or (feet < 0).any() or (feet > 1).any() or (box[2:] <= box[:2]).any()):
            return None
        h, w = shape
        half_width = np.clip((box[2] - box[0]) * 1.25, 0.035, 0.12)
        x0, x1 = max(0.01, feet[0] - half_width), min(0.99, feet[0] + half_width)
        y0, y1 = feet[1] + 0.02, min(0.98, feet[1] + max(0.08, 0.6 * (box[3] - box[1])))
        if x1 - x0 < 0.04 or y1 - y0 < 0.035:
            return None
        seed = np.zeros((h, w), bool)
        seed[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)] = True
        bx0, by0, bx1, by1 = np.clip(box, 0, 1) * [w, h, w, h]
        seed[int(by0):int(np.ceil(by1)), int(bx0):int(np.ceil(bx1))] = False
        return seed

    @classmethod
    def fit(cls, depth, feet, body_box):
        """Fit geometry without retaining it; exposed separately for inspecting recorded observations."""
        depth = np.asarray(depth, dtype=np.float64)
        if depth.ndim != 2 or not np.isfinite(depth).all():
            return None
        seed = cls._seed(depth.shape, feet, body_box)
        if seed is None or seed.sum() < 64:
            return None
        h, w = depth.shape
        yy, xx = np.indices(depth.shape, dtype=np.float64)
        x, y = xx / w - feet[0], yy / h - feet[1]
        design = np.stack([x[seed], y[seed], np.ones(seed.sum())], axis=1)
        values = depth[seed]
        span = float(np.percentile(depth, 98) - np.percentile(depth, 2))
        if span < 1e-6 or np.linalg.cond(design) > 500:
            return None
        keep = np.ones(len(values), bool)
        for _ in range(3):
            plane = np.linalg.lstsq(design[keep], values[keep], rcond=None)[0]
            residual = values - design @ plane
            spread = max(1.4826 * float(np.median(abs(residual[keep]))), 0.005 * span)
            keep = abs(residual) <= 3 * spread
            if keep.mean() < 0.65:
                return None
        error = float(np.sqrt(np.mean(residual[keep] ** 2)))
        if error > 0.04 * span:
            return None
        # Very flat seed predictions contain too little perspective evidence to extrapolate.
        if float(np.ptp(design[keep] @ plane)) < max(4 * error, 0.025 * span):
            return None
        expected = plane[0] * x + plane[1] * y + plane[2]
        tolerance = max(4 * error, 0.04 * span)
        difference = depth - expected
        ground = abs(difference) <= tolerance
        # A surface well behind the extrapolated supporting plane is a drop/gap,
        # not evidence that the intervening ground exists.
        blocked = (difference > tolerance) | (difference < -2 * tolerance)
        bx0, by0, bx1, by1 = np.clip(body_box, 0, 1) * [w, h, w, h]
        for mask in (ground, blocked):
            mask[int(by0):int(np.ceil(by1)), int(bx0):int(np.ceil(bx1))] = False
        return dict(blocked=blocked, ground=ground, known=ground | blocked, seed=seed,
                    plane=plane, error=error / span, tolerance=tolerance / span)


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
        return self.samples >= 60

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

    def waypoint(self, rgb: np.ndarray, feet, target, body_box=None, bad=None):
        """Follow learned ground around obstacles toward a normalized point or the base of an object box.

        Returns ``{point, path, frontier}``, or None when no useful approach is visible. ``bad`` is an
        optional image/grid mask of witnessed bad ground. Unknown appearance is expensive, not forbidden;
        the returned path stops after a short probe into it. This cannot distinguish two surfaces that
        share appearance or infer a route hidden behind an obstacle.
        """
        if not self.ready:
            return None
        h, w = rgb.shape[:2]
        cols, rows = 40, max(8, round(40 * h / w))
        shape = np.array([cols, rows])
        pixel = np.array([w / cols, h / rows])
        feet, target = np.asarray(feet, float), np.asarray(target, float)
        if feet.shape != (2,) or target.shape not in ((2,), (4,)) or not np.isfinite(np.r_[feet, target]).all():
            return None
        goal = target if len(target) == 2 else np.array([(target[0] + target[2]) / 2, target[3]])
        start = np.minimum(np.maximum((feet * shape).astype(int), 0), shape - 1)
        goal_cell = np.minimum(np.maximum((goal * shape).astype(int), 0), shape - 1)
        known = cv2.resize(self.walkable(rgb).astype(np.float32), (cols, rows), interpolation=cv2.INTER_AREA)
        blocked = np.zeros((rows, cols), bool) if bad is None else \
            cv2.resize(np.asarray(bad, np.uint8), (cols, rows), interpolation=cv2.INTER_NEAREST).astype(bool)
        if body_box is not None:
            box = np.asarray(body_box, float)
            lo = np.maximum(np.floor(box[:2] * shape).astype(int), 0)
            hi = np.minimum(np.ceil(box[2:] * shape).astype(int) + 1, shape)
            known[lo[1]:hi[1], lo[0]:hi[0]] = 1.0  # the avatar hides the ground immediately behind it
            blocked[lo[1]:hi[1], lo[0]:hi[0]] = False
        sx, sy = start
        blocked[sy, sx], known[sy, sx] = False, 1.0
        cost = 1.0 + 18.0 * (1.0 - known) ** 2
        distance = np.full((rows, cols), np.inf)
        distance[sy, sx] = 0.0
        parent = np.full((rows, cols, 2), -1, np.int32)
        queue = [(0.0, int(sx), int(sy))]
        moves = [(dx, dy, float(np.hypot(pixel[0] * dx, pixel[1] * dy)))
                 for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))]
        while queue:
            d, x, y = heapq.heappop(queue)
            if d > distance[y, x]:
                continue
            for dx, dy, step_length in moves:
                nx, ny = x + dx, y + dy
                if not (0 <= nx < cols and 0 <= ny < rows) or blocked[ny, nx]:
                    continue
                if dx and dy and (blocked[y, nx] or blocked[ny, x]):
                    continue
                nd = d + step_length * (cost[y, x] + cost[ny, nx]) * 0.5
                if nd < distance[ny, nx]:
                    distance[ny, nx], parent[ny, nx] = nd, [x, y]
                    heapq.heappush(queue, (float(nd), nx, ny))
        yy, xx = np.indices((rows, cols))
        separation = np.hypot((xx - goal_cell[0]) * pixel[0], (yy - goal_cell[1]) * pixel[1])
        terminal = separation <= 2 * pixel.max()
        if len(target) == 4:
            terminal &= (yy >= goal_cell[1]) & (xx >= target[0] * cols - 1) & (xx <= target[2] * cols + 1)
        candidates = terminal & np.isfinite(distance) & ~blocked
        if not candidates.any():
            candidates = np.isfinite(distance) & (known > 0.3) & ~blocked
        if not candidates.any():
            return None
        total = distance + 12.0 * separation
        ey, ex = np.unravel_index(np.argmin(np.where(candidates, total, np.inf)), total.shape)
        path = [(int(ex), int(ey))]
        while path[-1] != (sx, sy):
            px, py = parent[path[-1][1], path[-1][0]]
            if px < 0:
                return None
            path.append((int(px), int(py)))
        path.reverse()
        unknown, frontier = 0, not bool(terminal[ey, ex])
        for k, (x, y) in enumerate(path):
            unknown = unknown + 1 if known[y, x] < 0.3 else 0
            if unknown >= 3:
                path, frontier = path[:k + 1], True
                break
        # A waypoint across a bend would make a straight servo cut through the obstacle. Select only a
        # direct segment whose cost is comparable to the actual connected path, with no known bad cells.
        chosen = None
        for x, y in path[1:]:
            point = (np.array([x, y], float) + 0.5) / shape
            length = float(np.linalg.norm((point - feet) * [w, h]))
            n = max(2, int(length / pixel.min()) + 1)
            line = np.clip((feet + (point - feet) * np.linspace(0, 1, n)[:, None]) * shape, 0, shape - 1).astype(int)
            if blocked[line[:, 1], line[:, 0]].any() or length * cost[line[:, 1], line[:, 0]].mean() > distance[y, x] * 1.2 + pixel.max():
                break
            chosen = point
            if length >= 0.20 * w:
                break
        if chosen is None or np.linalg.norm((chosen - feet) * [w, h]) < 0.025 * w:
            return None
        return dict(point=chosen.tolist(), path=((np.asarray(path) + 0.5) / shape).tolist(), frontier=frontier)


class Traversability:
    """What ground the body can walk on, learned from its own motion: a two-class memory over patch features.

    Every decision the patch under the feet is labelled by the body's medium ratio (achieved speed over what the
    reference servo map predicts): walking as usual is a POSITIVE, moving at a fraction of it (water, mud, a ledge
    the body slid down) a NEGATIVE. When a destination ends with the body sunk into a slow medium, the patch the
    mind chose and the last part of the screen path to it are negatives too: the consequence is attributed to
    the appearance that led there, so the next look vetoes it wherever it appears (from the hill the moat looked
    like a blue platform; after one sinking every blue-platform ring is known). Nothing here is told what water
    is. Two reservoirs of unit patch vectors; a patch is scored by its nearest positives against its nearest
    negatives, and is UNKNOWN when it resembles neither (never walked: the mind may still choose it)."""

    CAP = 512
    K = 7
    KNOWN = 0.80           # a patch is known only if an example this alike exists (sealed on this game's frames:
                           # same-class nearest neighbours sit at 0.82-0.93, cross-class ones at 0.67-0.78)
    BAD = 0.3              # vote share of walkable among the close neighbours below which known ground is vetoed

    def __init__(self, dim: int, device=None, seed: int = 0) -> None:
        import torch
        self.torch = torch
        self.device = device if device is not None else torch.device("cpu")
        self.dim = int(dim)
        self.pos = torch.zeros((self.CAP, self.dim), device=self.device)
        self.neg = torch.zeros((self.CAP, self.dim), device=self.device)
        self.n_pos = self.n_neg = 0         # slots filled
        self.seen_pos = self.seen_neg = 0   # samples ever offered (reservoir)
        self.rng = np.random.default_rng(seed)

    def _offer(self, bank, n, seen, x) -> tuple[int, int]:
        x = self.torch.as_tensor(np.asarray(x, dtype=np.float32), device=self.device)
        x = x / (x.norm() + 1e-6)
        seen += 1
        if n < self.CAP:
            bank[n] = x
            n += 1
        else:
            j = int(self.rng.integers(0, seen))
            if j < self.CAP:
                bank[j] = x
        return n, seen

    def add_positive(self, x) -> None:
        self.n_pos, self.seen_pos = self._offer(self.pos, self.n_pos, self.seen_pos, x)

    def add_negative(self, x) -> None:
        self.n_neg, self.seen_neg = self._offer(self.neg, self.n_neg, self.seen_neg, x)

    @property
    def ready(self) -> bool:
        return self.n_pos + self.n_neg > 0

    def score(self, patches):
        """patches: (..., dim) array/tensor of unit patch features -> (score in [0,1], known) as numpy arrays of
        shape (...). Among the K nearest examples of both classes, the share that is walkable, weighted by how
        alike they are; KNOWN when the nearest example is at least KNOWN alike. A patch that resembles nothing
        walked or sunk in is unknown, and unknown ground is never vetoed."""
        torch = self.torch
        X = torch.as_tensor(patches, device=self.device, dtype=torch.float32)
        shape = X.shape[:-1]
        X = X.reshape(-1, self.dim)
        X = X / (X.norm(dim=1, keepdim=True) + 1e-6)
        with torch.no_grad():
            bank = torch.cat([self.pos[:self.n_pos], self.neg[:self.n_neg]], 0)
            label = torch.cat([torch.ones(self.n_pos, device=self.device), torch.zeros(self.n_neg, device=self.device)])
            if bank.shape[0] == 0:
                return np.ones(shape, dtype=np.float32), np.zeros(shape, dtype=bool)
            sims = X @ bank.T
            k = min(self.K, bank.shape[0])
            top, idx = sims.topk(k, dim=1)
            w = torch.clamp(top - (self.KNOWN - 0.1), min=0.0)          # examples far below KNOWN do not vote
            votes = (w * label[idx]).sum(1) / (w.sum(1) + 1e-6)
            known = top[:, 0] >= self.KNOWN
            score = torch.where(w.sum(1) > 0, votes, torch.ones_like(votes))
        return score.reshape(shape).cpu().numpy(), known.reshape(shape).cpu().numpy()

    def summary(self) -> dict:
        return dict(pos=self.n_pos, neg=self.n_neg, seen_pos=self.seen_pos, seen_neg=self.seen_neg)

    def state(self) -> dict:
        return dict(pos=self.pos[:self.n_pos].cpu().numpy(), neg=self.neg[:self.n_neg].cpu().numpy(),
                    seen=np.array([self.seen_pos, self.seen_neg]))

    def load(self, st: dict) -> None:
        pos, neg = np.asarray(st["pos"]), np.asarray(st["neg"])
        self.n_pos, self.n_neg = int(len(pos)), int(len(neg))
        if self.n_pos:
            self.pos[:self.n_pos] = self.torch.as_tensor(pos, device=self.device)
        if self.n_neg:
            self.neg[:self.n_neg] = self.torch.as_tensor(neg, device=self.device)
        self.seen_pos, self.seen_neg = (int(v) for v in st.get("seen", [self.n_pos, self.n_neg]))


__all__ = ["Motion", "GroundMotion", "BodyTrack", "ServoModel", "GroundAppearance", "Traversability"]
