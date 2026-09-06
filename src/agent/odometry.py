"""Path integration: a central complex built from optic flow and the agent's own presses.

The fly keeps a heading and a position by integrating self-motion: optic flow turns its heading ring, the
efference copy of its own steps advances a position in the heading's frame. Nothing about the world is
assumed except that the view is a camera. This module does the same for any 3D game the agent watches.

  * HEADING from the FAR band of the picture (above the horizon): a following camera orbits the avatar, so
    the near ground barely moves when the camera swings while the far field moves with the full rotation.
    The band's whole shift by phase correlation (robust to the 30-100 px swings a follow camera makes in one
    decision, where a corner tracker loses its corners) divided by the focal length is the yaw change.
    Sealed (SM64, 160x90, a clean steady-running reference): median error 1 degree over 3 decisions, 4 over
    12, 5 over 50; sharp turns read ~25% short (the band holds hills at a few camera distances, not only sky).
  * DISPLACEMENT from the efference copy: the ground under a high, distant camera flows well under a pixel per
    decision at this resolution (sealed: no reader separates running from standing), so the magnitude is the
    stick the agent held (its magnitude) times a movement evidence - the frozen eye feature's frame-to-frame
    change, which a wall or a ledge silences (sealed: a quarter of babble's held-stick decisions on land move
    the avatar less than 3 units). The direction is the stick's camera-relative vector with a first-order lag
    for the avatar's turning inertia, rotated by the integrated heading. Swimming reads as land speed: the
    map's unit is "decisions at full stick", consistent for the agent's own routes.
  * FRAMES: every scene cut (a door, a death, a load) starts a new coordinate frame. Frames are linked when a
    known place is recognised: a view stored with its heading in one frame matched now in another gives the
    rotation between the frames (FrameLinks), so a walk recorded in one life can be replayed in the next.

A top-down camera (the mock gym) is the degenerate case: the whole picture's shift is the translation and
there is no rotation. The camera model and, when known, the field of view are the adapter's choice
(GameSpec.camera / hfov_deg); the default 70 degrees is what the SM64 port's frames implied on the probe.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

THIRD_PERSON = "third_person"
TOP_DOWN = "top_down"


def wrap(a):
    return np.angle(np.exp(1j * np.asarray(a, dtype=np.float64)))


@dataclass
class OdoReading:
    dyaw: np.ndarray        # (N,) heading change this decision (rad)
    speed: np.ndarray       # (N,) displacement this decision in map units (full-stick decisions)
    quality: np.ndarray     # (N,) phase-correlation response of the far band (0 = nothing read)
    lost: np.ndarray        # (N,) bool: the picture jumped or could not be read: no heading was integrated
    moved: np.ndarray       # (N,) bool: displacement above the standing threshold


class FrameLinks:
    """Rotations between odometry frames, learnt from places recognised across cuts. ``rot[f]`` turns a
    heading measured in frame f into the root frame (the boot frame, rot 0); a frame is known once one of
    its views matched a view stored in a known frame. Estimates are circular running means."""

    def __init__(self) -> None:
        self.vec: dict[int, complex] = {0: 1.0 + 0j}    # frame -> unit-ish vector of its rotation (weight = |vec|)
        self.stats = {"links": 0}

    def known(self, f: int) -> bool:
        return int(f) in self.vec

    def rot(self, f: int) -> float | None:
        v = self.vec.get(int(f))
        return None if v is None else float(np.angle(v))

    def to_root(self, psi: float, f: int) -> float | None:
        r = self.rot(f)
        return None if r is None else float(wrap(psi + r))

    def between(self, f_from: int, f_to: int) -> float | None:
        """The angle to add to a heading in f_from to express it in f_to."""
        if int(f_from) == int(f_to):
            return 0.0
        a, b = self.rot(f_from), self.rot(f_to)
        return None if a is None or b is None else float(wrap(a - b))

    def note_match(self, f_now: int, psi_now: float, f_ref: int, psi_ref: float, weight: float = 1.0) -> None:
        """The camera looked the same way at psi_now (frame f_now) as at psi_ref (frame f_ref)."""
        f_now, f_ref = int(f_now), int(f_ref)
        if f_now == f_ref:
            return
        self.stats["links"] += 1
        a, b = self.vec.get(f_now), self.vec.get(f_ref)
        if b is not None and a is None:
            self.vec[f_now] = weight * np.exp(1j * (np.angle(b) + psi_ref - psi_now))
        elif a is not None and b is None:
            self.vec[f_ref] = weight * np.exp(1j * (np.angle(a) + psi_now - psi_ref))
        elif a is not None and b is not None:
            # both known: pull the less certain one toward consistency
            want_now = np.angle(b) + psi_ref - psi_now
            want_ref = np.angle(a) + psi_now - psi_ref
            if abs(a) <= abs(b):
                self.vec[f_now] = a + weight * np.exp(1j * want_now)
            else:
                self.vec[f_ref] = b + weight * np.exp(1j * want_ref)
        # two unknown frames: nothing to anchor to yet

    def summary(self) -> dict:
        return {"frames_known": len(self.vec), **self.stats}


class Odometry:
    """Per-instance path integration from grey frames (N,H,W) uint8 and the actions executed between them."""

    STAND_SPEED = 0.15    # below this fraction of a full-stick decision the avatar did not move
    SNAP_PX = 0.45        # a far-band shift beyond this share of the width in one decision is a snap, not a swing
    FAR_RESP = 0.03       # phase-correlation response below which the far band said nothing
    FACING_LAG = 0.5      # the avatar's facing follows the stick with this first-order gain per decision
    HORIZON = 0.45        # share of the height above which the picture is "far" (sky, distant geometry)
    HUD_TOP = 0.12        # the top rows a HUD usually occupies, excluded from the far band before the mask is learnt
    EVIDENCE_LO = 0.015   # eye-feature change (1 - cosine) at which the avatar is standing still ...
    EVIDENCE_HI = 0.030   # ... and at which it is certainly moving (sealed medians: stuck 0.022, running 0.043)
    STILL_RESP = 0.93     # a far band this well correlated (and unshifted) is a picture that did not move at all:
    STILL_FACTOR = 0.3    # the evidence is cut to this share (a wall, a ledge; sealed: stuck 0.28 vs running 0.95)
    MOMENTUM = 0.5        # speed kept per decision when the stick is neutral (the avatar slides to a stop)

    def __init__(self, n_inst: int, hw: tuple[int, int], axis_vectors: np.ndarray, *, axis: int = 0,
                 camera: str = THIRD_PERSON, hfov_deg: float | None = None, avatar_box: tuple | None = None,
                 camera_head: int | None = None) -> None:
        """``axis_vectors`` (S,2): the (right, forward) vector the movement axis' values command; ``hfov_deg``:
        the horizontal field of view when the adapter knows it (None: 70 degrees); ``camera_head``: the pad head
        whose presses turn the camera (the picture then changes without the avatar moving)."""
        self.N = int(n_inst)
        self.camera_head = camera_head
        self.H, self.W = int(hw[0]), int(hw[1])
        self.camera = camera
        self.axis = int(axis)
        v = np.asarray(axis_vectors, dtype=np.float32)
        m = np.linalg.norm(v, axis=1)
        self.axis_dir = np.where(m[:, None] > 1e-6, v / np.maximum(m, 1e-6)[:, None], 0.0)   # unit (right, forward)
        self.axis_mag = m / max(1e-6, float(m.max()))
        # "full" values: the largest magnitude available in each direction (a stick with three rings, or a pad
        # with one value per direction)
        full = np.zeros(len(m), dtype=bool)
        for k in range(len(m)):
            if m[k] <= 1e-6:
                continue
            same_dir = (self.axis_dir @ self.axis_dir[k] > 0.99) & (m > 1e-6)
            full[k] = m[k] >= 0.99 * m[same_dir].max()
        self.axis_full = full
        self.hfov = float(hfov_deg) if hfov_deg is not None else 70.0
        self.f = (self.W / 2.0) / np.tan(np.deg2rad(self.hfov) / 2.0)
        if avatar_box is None:
            avatar_box = (0.30, 0.85, 0.38, 0.62) if camera == THIRD_PERSON else (0.40, 0.60, 0.44, 0.56)
        y0, y1, x0, x1 = avatar_box
        self.avatar = (int(y0 * self.H), int(y1 * self.H), int(x0 * self.W), int(x1 * self.W))
        self.far_rows = (int(self.HUD_TOP * self.H), int(self.HORIZON * self.H))
        self._hann = cv2.createHanningWindow((self.W, self.far_rows[1] - self.far_rows[0]), cv2.CV_32F)
        self._hann_full = cv2.createHanningWindow((self.W, self.H), cv2.CV_32F)
        # state
        self.x = np.zeros(self.N, dtype=np.float64)
        self.z = np.zeros(self.N, dtype=np.float64)
        self.psi = np.zeros(self.N, dtype=np.float64)
        self.frame = np.zeros(self.N, dtype=np.int64)          # coordinate frame id (a new one after every cut)
        self.facing = np.tile(np.array([0.0, 1.0]), (self.N, 1))   # camera-relative (right, forward) unit
        self.speed = np.zeros(self.N, dtype=np.float64)
        self.evidence = np.ones(self.N, dtype=np.float64)      # smoothed movement evidence
        self.cam_hold = np.zeros(self.N, dtype=np.int64)       # decisions left in which the picture change is the camera's
        self.prev: list[np.ndarray | None] = [None] * self.N
        self.quality = np.zeros(self.N, dtype=np.float64)
        self.top_shift = -1.0                                  # top-down camera: running full-stick shift (px)
        self._shift_samples: list[float] = []
        self.links = FrameLinks()
        self.corrected = np.zeros(self.N, dtype=np.float64)   # |heading corrections| accumulated (reset by the caller)
        self._next_frame = 1
        self.stats = {"measured": 0, "unmeasured": 0, "snaps": 0, "cuts": 0, "compass": 0}
        self.last = OdoReading(np.zeros(self.N), np.zeros(self.N), np.zeros(self.N), np.zeros(self.N, dtype=bool),
                               np.zeros(self.N, dtype=bool))

    # -- frames -----------------------------------------------------------------------------------------
    def new_frame(self, i: int) -> int:
        """A scene cut: the picture is another place with no known relation to the last; start a fresh frame."""
        self.frame[i] = self._next_frame
        self._next_frame += 1
        self.x[i] = self.z[i] = self.psi[i] = 0.0
        self.speed[i] = 0.0
        self.prev[i] = None
        self.stats["cuts"] += 1
        return int(self.frame[i])

    def correct_heading(self, i: int, psi_ref: float, gain: float) -> float:
        """A landmark reset of the compass: the camera is known to look the way it looked when a stored view was
        tagged with heading ``psi_ref`` (same frame); pull the integrated heading toward it. Returns the change."""
        d = float(wrap(float(psi_ref) - self.psi[i])) * float(np.clip(gain, 0.0, 1.0))
        self.psi[i] = float(wrap(self.psi[i] + d))
        self.corrected[i] += abs(d)
        return d

    def pose(self, i: int) -> tuple[int, float, float, float]:
        return int(self.frame[i]), float(self.x[i]), float(self.z[i]), float(self.psi[i])

    def rows(self) -> np.ndarray:
        """(N,6) float32: frame, x, z, heading, speed, quality - what a replay row stores."""
        return np.stack([self.frame.astype(np.float64), self.x, self.z, self.psi, self.speed, self.quality],
                        axis=1).astype(np.float32)

    # -- the flow measurement --------------------------------------------------------------------------------
    def _mask(self, hud_mask: np.ndarray | None) -> np.ndarray:
        m = np.full((self.H, self.W), 255, dtype=np.uint8)
        y0, y1, x0, x1 = self.avatar
        m[y0:y1, x0:x1] = 0                                  # the avatar sits at the centre of a following camera
        if hud_mask is not None and hud_mask.shape == (self.H, self.W):
            hm = cv2.dilate(hud_mask.astype(np.uint8), np.ones((5, 5), np.uint8))
            m[hm > 0] = 0
        else:
            m[:self.far_rows[0], :] = 0                      # before the HUD is learnt: the usual HUD rows
        m[:2, :] = 0
        m[-2:, :] = 0
        m[:, :2] = 0
        m[:, -2:] = 0
        return m

    def _phase_shift(self, prev: np.ndarray, cur: np.ndarray, rows: tuple[int, int], mask: np.ndarray,
                     win: np.ndarray) -> tuple[float, float, float]:
        """Whole-band translation (px) by phase correlation and its response (0 = nothing)."""
        r0, r1 = rows
        m = (mask[r0:r1] > 0).astype(np.float32)
        a = prev[r0:r1].astype(np.float32)
        b = cur[r0:r1].astype(np.float32)
        a = (a - a.mean()) * m
        b = (b - b.mean()) * m
        if float(a.std()) < 1.5 or float(b.std()) < 1.5:
            return 0.0, 0.0, 0.0
        (dx, dy), resp = cv2.phaseCorrelate(a, b, win)
        return float(dx), float(dy), float(resp)

    # -- one decision ---------------------------------------------------------------------------------------
    def update(self, gray: np.ndarray, actions: np.ndarray, broken: np.ndarray | None = None,
               feat_cos: np.ndarray | None = None, hud_mask: np.ndarray | None = None) -> OdoReading:
        """``gray`` (N,H,W) uint8 the current frames; ``actions`` (N,n_heads) the actions EXECUTED between the
        previous frame and this one; ``broken`` (N,) bool: the transition is not continuous (a cut, a black
        frame, a restart): nothing is integrated and the frame history restarts; ``feat_cos`` (N,) the cosine
        between this frame's and the previous frame's eye features (movement evidence; None = assume moving)."""
        N = self.N
        dyaw = np.zeros(N)
        speed = np.zeros(N)
        quality = np.zeros(N)
        lost = np.zeros(N, dtype=bool)
        mask = self._mask(hud_mask)
        acts = np.asarray(actions)
        stick = acts[:, self.axis].astype(np.int64)
        cam = acts[:, self.camera_head] > 0 if (self.camera_head is not None and acts.shape[1] > self.camera_head) else np.zeros(N, dtype=bool)
        for i in range(N):
            cur = gray[i]
            prev = self.prev[i]
            self.prev[i] = cur
            if cam[i]:
                self.cam_hold[i] = 2
            if broken is not None and broken[i]:
                lost[i] = True
                self.prev[i] = None
                self.speed[i] = 0.0
                continue
            if prev is None:
                lost[i] = True
                continue
            if self.camera == TOP_DOWN:
                dx, dy, resp = self._phase_shift(prev, cur, (0, self.H), mask, self._hann_full)
                quality[i] = resp
                if resp < self.FAR_RESP:
                    self.stats["unmeasured"] += 1
                    lost[i] = True
                    self.speed[i] *= self.MOMENTUM
                    continue
                self.stats["measured"] += 1
                mag = float(np.hypot(dx, dy))
                self._update_top_shift(mag, stick[i] != 0)
                sp = mag / self.top_shift if self.top_shift > 0 else 0.0
                if mag > 1e-3:
                    self.facing[i] = np.array([-dx, -dy]) / mag        # image x = map x, image y = map z
                speed[i] = sp
                self.speed[i] = sp
                self.x[i] += sp * self.facing[i, 0]
                self.z[i] += sp * self.facing[i, 1]
                continue
            # -- heading from the far band
            fdx, fdy, fresp = self._phase_shift(prev, cur, self.far_rows, mask, self._hann)
            quality[i] = fresp
            if fresp < self.FAR_RESP:
                self.stats["unmeasured"] += 1
                lost[i] = True                                       # the heading holds; the walk still counts
            elif abs(fdx) > self.SNAP_PX * self.W:
                self.stats["snaps"] += 1
                lost[i] = True
            else:
                self.stats["measured"] += 1
                yaw = fdx / self.f
                dyaw[i] = yaw
                self.psi[i] = float(wrap(self.psi[i] + yaw))
            # -- displacement from the efference copy, gated by movement evidence
            v = stick[i]
            if v != 0 and self.axis_mag[v] > 0:
                cmd = self.axis_dir[v]
                fc = self.facing[i] + self.FACING_LAG * (cmd - self.facing[i])
                nrm = np.linalg.norm(fc)
                self.facing[i] = fc / nrm if nrm > 1e-6 else cmd
                ev = 1.0
                if feat_cos is not None:
                    change = 1.0 - float(feat_cos[i])
                    ev = float(np.clip((change - self.EVIDENCE_LO) / (self.EVIDENCE_HI - self.EVIDENCE_LO), 0.0, 1.0))
                    if fresp > self.STILL_RESP and abs(fdx) < 2.0:
                        ev *= self.STILL_FACTOR
                if self.cam_hold[i] > 0:
                    # a camera press changed the picture, not the avatar's place: keep the last evidence instead
                    self.cam_hold[i] -= 1
                    ev = self.evidence[i]
                self.evidence[i] = 0.5 * self.evidence[i] + 0.5 * ev
                # any held stick moves the avatar at close to its running speed (sealed: the inner ring of the
                # N64 stick runs at 75% of the outer, the middle at 95%): the magnitude is not a speed
                sp = self.evidence[i]
            else:
                sp = self.speed[i] * self.MOMENTUM
            speed[i] = sp
            self.speed[i] = sp
            r, fwd = self.facing[i]
            cs, sn = np.cos(self.psi[i]), np.sin(self.psi[i])
            # camera forward = (cos psi, sin psi); camera right = (sin psi, -cos psi)
            self.x[i] += sp * (fwd * cs + r * sn)
            self.z[i] += sp * (fwd * sn - r * cs)
        self.quality = quality
        self.last = OdoReading(dyaw, speed, quality, lost, speed > self.STAND_SPEED)
        return self.last

    def _update_top_shift(self, mag: float, commanded: bool) -> None:
        """Top-down cameras: the running full-stick picture shift (px), one metre for the fleet."""
        if not commanded:
            return
        s = self._shift_samples
        s.append(mag)
        if len(s) >= 128:
            q = float(np.percentile(s, 90))
            self.top_shift = q if self.top_shift < 0 else 0.9 * self.top_shift + 0.1 * q
            del s[:]
        elif self.top_shift < 0 and len(s) >= 24:
            self.top_shift = float(np.percentile(s, 90))

    # -- geometry helpers for the rest of the agent ----------------------------------------------------------
    @staticmethod
    def to_camera(dx: float, dz: float, psi: float) -> tuple[float, float]:
        """A map displacement -> (right, forward) in the frame of a camera heading psi."""
        cs, sn = np.cos(psi), np.sin(psi)
        return float(dx * sn - dz * cs), float(dx * cs + dz * sn)

    @staticmethod
    def to_map(right: float, forward: float, psi: float) -> tuple[float, float]:
        cs, sn = np.cos(psi), np.sin(psi)
        return float(forward * cs + right * sn), float(forward * sn - right * cs)

    @staticmethod
    def bearing(x: float, z: float, psi: float, gx: float, gz: float) -> tuple[float, float, float]:
        """The goal's position in the camera frame: (right, forward) unit vector and the distance."""
        dx, dz = float(gx) - float(x), float(gz) - float(z)
        dist = float(np.hypot(dx, dz))
        if dist < 1e-6:
            return 0.0, 0.0, 0.0
        r, fwd = Odometry.to_camera(dx, dz, psi)
        return r / dist, fwd / dist, dist

    def stick_for(self, right: float, forward: float) -> int:
        """The full-magnitude axis value nearest a camera-relative (right, forward) direction."""
        cos = self.axis_dir @ np.array([right, forward])
        cos[~self.axis_full] = -2.0
        return int(np.argmax(cos))

    def stick_toward(self, i: int, gx: float, gz: float) -> tuple[int, float]:
        """The full-magnitude axis value that points most nearly at map point (gx, gz), and the distance."""
        r, fwd, dist = self.bearing(self.x[i], self.z[i], self.psi[i], gx, gz)
        if dist < 1e-6:
            return 0, 0.0
        return self.stick_for(r, fwd), dist

    def summary(self) -> dict:
        return {**self.stats, "frames": int(self._next_frame), **self.links.summary()}


__all__ = ["Odometry", "OdoReading", "FrameLinks", "THIRD_PERSON", "TOP_DOWN", "wrap"]
