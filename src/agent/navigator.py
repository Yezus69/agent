"""The body: frames in, pad out, the mind consulted between destinations.

A destination is a point on the screen chosen by the mind. The fast loop carries it through the background
motion, keeps the body's identity between looks, and walks: by the SERVO (a learned linear stick-to-motion map,
the teacher) or by the PILOT (the learned goal-conditioned policy) once the pilot's arrival rate has earned it
goals. Controller experiments retain measured, camera-compensated effects across situations. Executed approaches
retain before/after images; a scene change is a consequence the mind judges, never automatically a success.
Every decision exports the feet, the homography, the objective and which arm acted, so the replay can turn the
body's own motion into hindsight goals for the pilot.
"""

from __future__ import annotations

import json
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from agent.experience import Experience
from agent.ground import BodyTrack, DepthGround, GroundAppearance, GroundMotion, Motion, ServoModel, Traversability, VideoBodyTrack
from agent.mind import Mind
from agent.motor_memory import MotorMemory
from agent.perception import VisualHistory
from agent.replay import (ARM_BABBLE, ARM_IDLE, ARM_PILOT, ARM_REFLEX, ARM_SERVO, ARM_TRIAL, FLAG_BLACK, FLAG_CUT,
                          KIND_ENTER, KIND_REACH)


def _num(v, n):
    """Fractions of the image; a model that answers on a 0-1000 grid is read the same way."""
    try:
        a = np.asarray(v, dtype=float)
    except (TypeError, ValueError):
        return None
    if a.shape != (n,) or not np.isfinite(a).all():
        return None
    if a.max() > 1.5:
        a = a / 1000.0
    if (a < -0.05).any() or (a > 1.05).any():
        return None
    return np.clip(a, 0.0, 1.0)


class _Goal:
    def __init__(self, point, look: dict, step: int, template, kind: str = "walk", arm: str = "servo",
                 chooser: str = "mind") -> None:
        self.point = np.asarray(point, dtype=np.float64)      # normalised, in the CURRENT frame
        self.origin = self.point.copy()
        self.look = look
        self.kind = kind               # walk | return (back to firm ground) | enter (into the objective)
        self.arm = arm                 # servo | pilot: who steers this destination
        self.chooser = chooser         # mind | critic: who named it
        self.novelty = 0.0             # intrinsic reward gathered on the way (the replay's per-row novelty)
        self.novel = 0                 # places founded on the way: the chooser's success
        self.born = step
        self.sigma = 0.01              # how far the carried point may be off (normalised)
        self.template = template       # small gray patch at the working width, or None
        self.measured = 0
        self.since_meas = 0
        self.blocked_events = 0
        self.outcome: str | None = None
        self.min_dist = np.inf
        self.last_dist: float | None = None
        self.pace = 0.0                # EMA of the distance closed per pushing decision (px)
        self.slow = 0                  # consecutive pushing decisions well below the normal pace
        self.helper: int | None = None # a button that restored the pace: kept for the rest of the way
        self.feat = None               # the eye feature of the place the mind was looking from
        self.reached = -1              # return goals: the step the point was reached without recovery
        self.budget = 160
        self.experience_token = None
        self.motor = None
        self.motor_phase = 0
        self.motor_feature = None
        self.motor_baseline = 0.0
        self.motor_baseline_count = 0
        self.motor_progress = 0.0
        self.motor_valid = 0
        self.motor_tried = set()
        self.executed = 0
        self.baseline = deque(maxlen=18)
        self.control_history = []
        self.chunk = None              # the pilot's current chunk and cursor
        self.chunk_i = 0
        self.handed_off = False        # the pilot stalled and the servo took over
        self.pilot_steps = 0           # decisions the pilot drove, and how many of them held the stick neutral
        self.pilot_idle = 0
        self.pilot_actions: list = []  # what the pilot pressed (the first 60 decisions), for the owner's diagnosis


class _Inst:
    def __init__(self, width: int) -> None:
        self.gm = GroundMotion(width)
        self.body = BodyTrack(width)
        self.video = None
        self.video_started = None
        self.video_result = None
        self.video_disagreement = None  # (first source step, consecutive independent corrections)
        self.frame = None
        self.hist: deque[Motion] = deque(maxlen=400)
        # An action after one look's source cannot be confirmed until the following look returns.
        self.history = VisualHistory(capacity=192)
        self.goal: _Goal | None = None
        self.pending = None                 # (future, step, frame, patches)
        self.next = None                    # a look that came back while a destination was still active
        self.judging = None                 # (future, key, token): a scene change awaiting the mind's judgement
        self.last_request = -10**9
        self.outcomes: deque[dict] = deque(maxlen=4)
        self.dir: int | None = None
        self.hold = 0
        self.babble_left = 0
        self.babble_dir = 0
        self.failed = 0
        self.crawling = 0
        self.escape_left = 0
        self.escape_dir = 0
        self.escapes = 0
        self.small = None
        self.objective = None           # dict(point, text, born, sigma, intent): the mind's lasting purpose, carried
        self.purpose = ""               # the purpose's words, kept after its point is gone
        self.purpose_step = -1
        self.overlay = "none"           # the mind's word for an interface element covering the screen
        self.overlay_looks = 0
        self.overlay_left = 0
        self.objective_side = ""        # where the objective went when its point was last carried
        self.objective_side_step = -1
        self.looks_blind = 0            # looks in a row that saw no ring on the objective
        self.scan_left = 0
        self.scans = 0
        self.scan_step = -10**9
        self.scan_value = 1
        self.scan_views = deque(maxlen=12)
        self.recent: deque = deque(maxlen=3)   # (place feature, cell) of the last destinations, for consequences
        self.hazard_marked = False
        self.medium = 1.0               # EMA of the medium ratio (1: walking as usual)
        self.slow_for = 0
        self.good_for = 0
        self.sunk = False
        self.sunk_step = -1
        self.returned = False
        self.last_escape = -10**9
        self.pending_labels: list = []  # (step, patch, walkable), verified against the SAME frame the mind saw
        self.pending_motion: list = []  # (step, stick, velocity): the servo also waits for identity confirmation
        self.pending_motor: list = []   # completed effects wait for a look confirming the tracked body
        self.pending_ground: list = []  # (step, feet), frames retained by the bounded visual history
        self.terrain_contacts = deque(maxlen=96)
        self.terrain_ground = -1
        self.terrain_pending = None
        self.action_owners = deque(maxlen=384)
        self.action_owner = None
        self.consequence_ground = None
        self.consequence_pending = None
        self.look_step = -1
        self.body_state = "unknown"     # the mind's word for what the body is doing
        self.slow_looks = 0
        self.ground_looks = 0
        self.last_black = -10**9        # step of the last black frame (a load)
        self.fail_streak = 0
        self.firm = None                # dict(point, sigma, step): where the feet last stood on usual ground
        self.still_for = 0
        self.reflex_left = 0
        self.reflex_button = 0
        self.reflexes = 0
        self.last_stick = 0
        self.tmap = None
        self.feature = None
        self.transition = None          # pending episode; completed only against a visible post-load frame
        self.last_visible = None
        self.was_black = False
        self.stable_after_black = 0
        self.last_attempt = None
        self.backtracks = []
        self.backtrack_age = 0
        self.unseen_looks = 0
        self.arm = ARM_IDLE             # who produced this decision's action (exported to the replay)
        self.last_arm = ARM_IDLE        # ... and the previous decision's: what produced the current frame
        self.credit_goal = None         # the destination the current frame was walked under (closed or not)
        self.closed: list = []          # walks closed this decision, tallied once the frame's novelty is in
        self.next_arm = "mind"          # the chooser drawn when the waiting look arrived


class Navigator:
    """Frames in, pad out; the mind consulted between destinations; the pilot given goals as it earns them."""

    ARRIVE_PX = 10.0           # at the working width
    NEAR_PX = 45.0             # ask for the next destination when this close, so the body keeps walking
    ENTER_PX = 80.0            # an objective this close to the feet after an arrival is walked into
    GOAL_STEPS = 160
    RETURN_STEPS = 150
    ENTER_STEPS = 160
    REQUEST_GAP = 8            # decisions between two looks for one instance
    BODY_LOOK_STEPS = 24       # refresh identity during long walks
    BLOCKED_AFTER = 8          # pushing decisions at a collapsed pace before the buttons are tried
    ESCAPE_AFTER = 80
    ESCAPE_STEPS = 60
    SUNK_ESCAPE_AFTER = 120
    SUNK_ESCAPE_STEPS = 80
    SUNK_RATIO = 0.55
    FREEZE_AFTER = 15
    REFLEX_STEPS = 12
    PLACE_COS = 0.94           # eye features this alike are one place (hazards, where an objective was seen from)
    COMMIT = 2                 # decisions executed from a pilot chunk before re-querying
    PLAN_EVERY_LOOKS = 40      # the notebook is reviewed at least this often
    PILOT_FLOOR = 0.1          # the pilot's minimum share of walks once it is ready
    CHOOSER_FLOOR = 0.1        # each chooser's minimum share of the mind's picks once the critic is ready
    CRITIC_TEMPERATURE = 0.05  # Boltzmann over the critic's expected returns (in units of "reward 1 forever")
    CRITIC_EXPLORE = 0.15      # the critic's share of uniformly drawn rings: its reach labels are only where it went

    def __init__(self, space, n: int, mind, out: Path, *, log=print, seed: int = 0, width: int = 320,
                 workers: int = 2, eyes=None, device=None, pilot=None, critic=None) -> None:
        self.space, self.N, self.mind, self.log = space, int(n), mind, log
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.width = int(width)
        self.rng = np.random.default_rng(seed)
        self.axis = space.axis
        self.vectors = np.asarray(space.axis_vectors(), dtype=np.float64)
        self.vectors /= max(1e-6, np.linalg.norm(self.vectors, axis=1).max())
        self.buttons = [k for k, h in enumerate(space.heads) if k != self.axis and h.size == 2]
        self.servo = ServoModel()                              # one body, one map: shared by every instance
        self.pilot = pilot                                     # PilotActor or None
        self.critic = critic                                   # CriticActor or None
        self.experience = Experience(self.out / "experience")
        self.mind.experience = self.experience
        self.motor = MotorMemory(space, path=self.out / "motor_memory.npz", seed=seed)
        self.normal_pace = 0.0
        self.hazards: list[dict] = []                          # dict(feat, cell, fails): destinations that failed from a place
        self.seen_from: list[dict] = []                        # dict(feat, where, step): where the objective was seen from
        self.ground = GroundAppearance(self.width)
        self.mind.ground = self.ground
        self.eyes = eyes
        self.mind.eyes = eyes
        self.mind.depth = None
        if eyes is not None:
            try:
                self.mind.depth = DepthGround(eyes.device)
                self.log("navigator: visual floor geometry available from cached depth model")
            except (OSError, ImportError) as exc:
                self.log(f"navigator: visual floor geometry unavailable: {exc}")
        self.trav = Traversability(int(eyes.patch_dim), device, seed) if eyes is not None else None
        self._patches = None
        self.camera_head = next((k for k, h in enumerate(space.heads) if k != space.axis and h.size > 2), None)
        self.inst = [_Inst(self.width) for _ in range(self.N)]
        if eyes is not None:
            try:
                video = VideoBodyTrack(eyes.device)
                for i, it in enumerate(self.inst):
                    it.video = video if i == 0 else VideoBodyTrack(eyes.device, shared=video)
                self.log("navigator: persistent body identity available from cached video segmentation")
            except (OSError, ImportError) as exc:
                self.log(f"navigator: video body tracking unavailable: {exc}")
        self.pool = ThreadPoolExecutor(max_workers=max(1, int(workers)), thread_name_prefix="mind")
        self.step = 0
        self._started = False
        self.stats = dict(looks=0, goals=0, arrived=0, blocked=0, cut=0, lost=0, timeout=0, sunk=0, recovered=0,
                          return_failed=0, entered=0, not_entered=0, trials=0, helpers=0, no_body=0, halts=0,
                          reflexes=0, labels_pos=0, labels_neg=0, objective_walks=0)
        self.arms = {"servo": dict(goals=0, arrived=0), "pilot": dict(goals=0, arrived=0, handed_off=0)}
        self.choosers = {"mind": dict(goals=0, novel=0), "critic": dict(goals=0, novel=0)}
        self.recent_outcomes: deque = deque(maxlen=12)
        self.plan_future = None
        self.looks_since_plan = 0
        self.on_judged = None                                  # callable(i, key, judgement, previous, at=None)
        self.on_relocalized = None                             # callable(i, first_disputed_step): retire wrong replay geometry
        self.film = None
        self.film_path = self.out / "play.mp4"
        self.log_path = self.out / "goals.jsonl"
        state = self.out / "navigator.json"
        if state.exists():
            s = json.loads(state.read_text(encoding="utf-8"))
            self.servo.load(s["servo"])
            pace = s.get("normal_pace", 0.0)
            if isinstance(pace, (int, float)) and np.isfinite(pace) and pace >= 0:
                self.normal_pace = float(pace)
            if "ground" in s:
                self.ground.hist[:] = np.asarray(s["ground"]["hist"], dtype=np.float32)
                self.ground.samples = int(s["ground"]["samples"])
            self.stats.update(s.get("stats", {}))
            for k, v in s.get("arms", {}).items():
                self.arms.setdefault(k, {}).update(v)
            for k, v in s.get("choosers", {}).items():
                self.choosers.setdefault(k, {}).update(v)
            self.log(f"navigator: resumed servo ({self.servo.n} samples)")
        hz = self.out / "hazards.npz"
        if hz.exists():
            z = np.load(hz)
            self.hazards = [dict(feat=f, cell=tuple(int(c) for c in cell), fails=int(n))
                            for f, cell, n in zip(z["feat"], z["cell"], z["fails"])]
        tp = self.out / "traversability.npz"
        if self.trav is not None and tp.exists():
            self.trav.load(dict(np.load(tp)))
            self.log(f"navigator: resumed traversability {self.trav.summary()}")

    # -- helpers --------------------------------------------------------------------------------------------
    def _u(self, action) -> np.ndarray:
        return self.vectors[int(action[self.axis])]

    def _stick_index(self, d: int) -> int:
        """The full-magnitude axis value closest to ServoModel.DIRS[d]."""
        target = ServoModel.DIRS[d]
        norms = np.linalg.norm(self.vectors, axis=1)
        full = norms >= 0.9 * norms.max()
        cos = (self.vectors @ target) / (norms + 1e-9)
        cos[~full] = -2
        return int(np.argmax(cos))

    def _template(self, gray: np.ndarray, point) -> np.ndarray | None:
        h, w = gray.shape
        x, y = int(round(point[0] * w)), int(round(point[1] * h))
        r = 10
        if x - r < 0 or y - r < 0 or x + r >= w or y + r >= h:
            return None
        t = gray[y - r:y + r + 1, x - r:x + r + 1]
        return t.copy() if t.std() >= 6 else None

    def _same_place(self, feat, entries: list[dict]) -> list[dict]:
        if feat is None or not entries:
            return []
        f = np.asarray(feat, dtype=np.float32)
        sims = np.stack([e["feat"] for e in entries]) @ f
        return [e for e, s in zip(entries, sims) if s >= self.PLACE_COS]

    def _add_hazard(self, feat, cell, fails: int = 1) -> None:
        if feat is None or cell is None or tuple(cell) == (-1, -1):
            return
        for e in self._same_place(feat, self.hazards):
            if e["cell"] == tuple(cell):
                e["fails"] += fails
                return
        self.hazards.append(dict(feat=np.asarray(feat, dtype=np.float32).copy(), cell=tuple(cell), fails=int(fails)))
        if len(self.hazards) > 256:
            self.hazards.pop(0)

    def _hazard_cells(self, feat) -> set:
        return {e["cell"] for e in self._same_place(feat, self.hazards) if e["fails"] >= 2}

    @staticmethod
    def _transport(point, sigma: float, motion: Motion, size):
        """Carry a visual measurement with a motion-quality error estimate, not an age penalty."""
        p, scale = np.asarray(point, dtype=float), np.asarray(size, dtype=float)
        if motion.cut or not np.isfinite(p).all():
            return p, float("inf")
        if motion.still and motion.H is None:
            return p, sigma                # the picture did not change: nothing to carry, nothing to doubt
        if not motion.ok or motion.failed or not np.isfinite(motion.ratio) or motion.ratio < 0.35:
            return p, float(np.hypot(sigma, max(4.0, motion.shift) / scale[0]))
        q = motion.carry(p)
        displacement = float(np.linalg.norm((q - p) * scale))
        if not np.isfinite(q).all() or displacement > 0.3 * scale[0]:
            return p, float("inf")
        if motion.still and motion.ratio >= 0.8 and displacement < 1.0:
            return q, sigma
        H = motion.H
        denominator = float(H[2] @ np.r_[p, 1.0])
        if abs(denominator) < 1e-8:
            return p, float("inf")
        jacobian = (H[:2, :2] - q[:, None] * H[2, :2]) / denominator
        stretch = float(np.linalg.norm(jacobian * scale[:, None] / scale[None, :], ord=2))
        error_px = 0.25 + displacement * (0.05 + max(0.0, 0.8 - motion.ratio))
        return q, float(np.hypot(sigma * stretch, error_px / scale[0]))

    def _uncertain(self, it: _Inst, g: _Goal) -> bool:
        if not np.isfinite(g.point).all() or (g.point < 0).any() or (g.point > 1).any():
            return True
        if not it.body.known:
            return not np.isfinite(g.sigma) or g.sigma * it.gm.w > self.NEAR_PX
        dist = np.linalg.norm((g.point - it.body.feet) * [it.gm.w, it.gm.h])
        # half the remaining distance, never less than the arrival tolerance allows: a point carried with that
        # error still steers the right way and is arrived at, and the hazard and traversability guards hold at
        # every step (live: a cap shrinking with the distance closed 21 of 25 walks within reach of their point)
        return not np.isfinite(g.sigma) or g.sigma * it.gm.w > max(self.NEAR_PX, 0.5 * dist)

    def _measure(self, gray: np.ndarray, g: _Goal) -> None:
        """Look for the destination's own template near where it was carried to."""
        if g.template is None:
            return
        h, w = gray.shape
        r = g.template.shape[0] // 2
        x, y = int(round(g.point[0] * w)), int(round(g.point[1] * h))
        s = int(12 + 200 * min(g.sigma, 0.5))
        x0, y0, x1, y1 = max(0, x - r - s), max(0, y - r - s), min(w, x + r + s + 1), min(h, y + r + s + 1)
        if x1 - x0 <= 2 * r + 2 or y1 - y0 <= 2 * r + 2:
            return
        res = cv2.matchTemplate(gray[y0:y1, x0:x1], g.template, cv2.TM_CCOEFF_NORMED)
        loc = self._distinct_peak(res, g.template.shape, 0.8)
        if loc is None:
            return
        px, py = x0 + loc[0] + r, y0 + loc[1] + r
        g.point = np.array([px / w, py / h])
        g.sigma = 0.01
        g.measured += 1
        g.since_meas = 0

    @staticmethod
    def _distinct_peak(scores, shape, minimum):
        """Repeated edges and floor tiles are resemblance, not a location measurement."""
        _, peak, _, loc = cv2.minMaxLoc(scores)
        if peak < minimum:
            return None
        alternatives = scores.copy()
        h, w = shape
        x, y = loc
        alternatives[max(0, y - h):y + h + 1, max(0, x - w):x + w + 1] = -1
        if peak - float(alternatives.max()) < 0.05:
            return None
        return loc

    @staticmethod
    def _find(gray: np.ndarray, template: np.ndarray | None, near=None, radius: float = 0.35):
        """The destination's own patch anywhere in the picture (a sharp peak, near `near` if given), or None."""
        if template is None:
            return None
        h, w = gray.shape
        r = template.shape[0] // 2
        res = cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED)
        if near is not None:
            ys, xs = np.mgrid[0:res.shape[0], 0:res.shape[1]]
            far = np.hypot((xs + r) / w - near[0], (ys + r) / h - near[1]) > radius
            res = np.where(far, -1.0, res)
        loc = Navigator._distinct_peak(res, template.shape, 0.85)
        if loc is None:
            return None
        return np.array([(loc[0] + r) / w, (loc[1] + r) / h])

    # -- the traversability memory ----------------------------------------------------------------------------
    def _patch_at(self, grid: np.ndarray, point, below: float = 0.0):
        if grid is None:
            return None
        gh, gw = grid.shape[:2]
        x, y = float(point[0]), float(point[1]) + below
        if not (0.0 <= x < 1.0 and 0.0 <= y < 1.0):
            return None
        return grid[min(gh - 1, int(y * gh)), min(gw - 1, int(x * gw))]

    def _known_bad(self, it: _Inst, point) -> bool:
        """A surface with adverse consequences witnessed by the learner."""
        x, y = float(point[0]), float(point[1])
        if not (0.0 <= x < 1.0 and 0.0 <= y < 1.0) or it.tmap is None:
            return False
        score, known = it.tmap
        gh, gw = score.shape
        r, c = min(gh - 1, int(y * gh)), min(gw - 1, int(x * gw))
        return bool(known[r, c] and score[r, c] < Traversability.BAD)

    def _path_bad(self, it: _Inst, feet, point, n: int = 12) -> float:
        """Fraction of the straight screen path from the feet to the point (its last 70%) that is known bad."""
        if it.tmap is None:
            return 0.0
        bad = 0
        for t in np.linspace(0.3, 1.0, n):
            bad += self._known_bad(it, (feet[0] + (point[0] - feet[0]) * t, feet[1] + (point[1] - feet[1]) * t))
        return bad / n

    def _credit_terrain_transition(self, it: _Inst, at: int, state: str, agree: bool) -> None:
        """Two confirmed slow observations can credit the surface observed at the first."""
        if not agree:
            it.terrain_contacts.clear()
            it.terrain_pending = None
            it.terrain_ground = at if state == "ground" else -1
            return
        if state in ("ground", "air"):
            it.terrain_pending = None
            it.terrain_ground = at if state == "ground" else -1
        elif state == "slow" and self.trav is not None:
            if it.terrain_pending is not None and at > it.terrain_pending[0]:
                candidates = it.terrain_pending[1]
                if candidates:
                    _, known = self.trav.score(np.stack(candidates))
                    committed = 0
                    for patch, was_known in zip(candidates, known):
                        if not was_known:
                            self.trav.add_negative(patch)
                            committed += 1
                    self.stats["labels_neg"] += committed
                    if committed:
                        self.log(f"nav: learned {committed} unfamiliar contacted ground patches from two confirmed slow observations")
                it.terrain_pending, it.terrain_ground = None, -1
            elif it.terrain_ground >= 0:
                candidates = [p for step, p, ratio in it.terrain_contacts
                              if step == at and ratio < 0.6 and it.history.get(step) is not None]
                unique = []
                if candidates:
                    _, known = self.trav.score(np.stack(candidates))
                    for patch, was_known in zip(candidates, known):
                        if not was_known and not any(float(patch @ old) >= 0.98 for old in unique):
                            unique.append(patch)
                            if len(unique) == 8:
                                break
                it.terrain_pending = (at, unique)
        if state in ("ground", "air", "slow"):
            it.terrain_contacts = deque((v for v in it.terrain_contacts if v[0] > at), maxlen=96)

    def _associate_consequence(self, i: int, at: int, state: str, agree: bool, frame) -> None:
        """Associate observed consequences with a continuous executed sequence, never its last goal alone."""
        it = self.inst[i]
        if not agree or state not in ("ground", "air", "slow"):
            it.consequence_ground = it.consequence_pending = None
            it.action_owners.clear()
            return
        if state == "ground":
            it.consequence_ground, it.consequence_pending = (at, frame.copy()), None
            return
        if state == "air":
            if it.consequence_pending is not None:
                it.consequence_ground = it.consequence_pending = None
            return
        pending = it.consequence_pending
        start = pending[1] if pending is not None else it.consequence_ground[0] if it.consequence_ground else None
        if start is None or at <= start:
            return
        window = [(step, owner) for step, owner in it.action_owners if start < step <= at]
        continuous = len(window) == at - start and all(step == start + n + 1 for n, (step, _) in enumerate(window))
        if not continuous:
            it.consequence_ground = it.consequence_pending = None
            return
        if pending is not None:
            ground, first_at, first_frame, tokens = pending
            if self.experience.consequence(i, tokens, (ground[0], first_at, at), (ground[1], first_frame, frame)):
                self.stats["consequences"] = self.stats.get("consequences", 0) + 1
            it.consequence_ground = it.consequence_pending = None
        else:
            tokens = list(dict.fromkeys(owner for _, owner in window if owner))
            if tokens and len(tokens) <= 8 and all(owner is not None for _, owner in window):
                it.consequence_pending = (it.consequence_ground, at, frame.copy(), tokens)
            it.consequence_ground = None

    def _verify_evidence(self, it: _Inst, at: int, agree: bool, state=None) -> None:
        """A look verifies only its past. A veto is a decision, never a new ground observation."""
        for step, feature, program, effect, weight, goal in it.pending_motor:
            if step <= at and agree and it.history.get(step) is not None:
                if self.motor.update(feature, program, effect, weight):
                    self.stats["motor_lessons"] = self.stats.get("motor_lessons", 0) + 1
                    if effect > 0.5:
                        if it.goal is goal:
                            goal.helper = program.id
                            goal.motor_tried.discard(program.id)
                        self.stats["helpers"] += 1
                    self.log(f"nav: learned control {program.head}/{program.mode} effect {effect:+.2f} "
                             f"after identity confirmation of decision {step}")
        for step, u, v in it.pending_motion:
            if step <= at and agree and it.history.get(step) is not None:
                self.servo.update(u, v)
                if step == at and state == "ground" and not it.sunk:
                    self.servo.update_reference(u, v)
                self.stats["motion_confirmed"] = self.stats.get("motion_confirmed", 0) + 1
        for step, p, walkable in it.pending_labels:
            if (step <= at and agree and self.trav is not None and it.history.get(step) is not None
                    and (state is None or (step == at and state == ("ground" if walkable else "slow")))):
                if walkable:
                    self.trav.add_positive(p)
                    self.stats["labels_pos"] += 1
                else:
                    self.trav.add_negative(p)
                    self.stats["labels_neg"] += 1
        for step, feet in it.pending_ground:
            obs = it.history.get(step)
            if step <= at and agree and obs is not None and state is None:
                self.ground.update(obs.rgb, feet)
        it.pending_motion = [s for s in it.pending_motion if s[0] > at] if agree else []
        it.pending_motor = [s for s in it.pending_motor if s[0] > at] if agree else []
        it.pending_labels = [s for s in it.pending_labels if s[0] > at] if agree else []
        it.pending_ground = [s for s in it.pending_ground if s[0] > at] if agree else []
        if not agree and it.goal is not None:
            it.goal.motor = None
            it.goal.baseline.clear()

    def _body_state(self, i: int, state: str) -> None:
        """Sinking is the mind's verdict (two looks), recovery likewise: screen speed cannot tell water from land."""
        it = self.inst[i]
        it.body_state = state
        if state == "slow":
            it.slow_looks, it.ground_looks = it.slow_looks + 1, 0
        elif state == "ground":
            it.ground_looks, it.slow_looks = it.ground_looks + 1, 0
        else:
            it.slow_looks = it.ground_looks = 0
        if not it.sunk and it.slow_looks >= 2:
            it.sunk, it.sunk_step = True, self.step
            self.stats["sunk_events"] = self.stats.get("sunk_events", 0) + 1
            self.log(f"nav {i}: SUNK (the mind sees the body in a slow medium, {it.slow_looks} looks; medium {it.medium:.2f})")
            if self.on_judged is not None:
                # the body's own locomotion collapsed: a setback measured by the body, whatever the mind makes of
                # the pictures (live, a moat with coins in it read as a reward)
                self.on_judged(i, "body:sunk", dict(name="the body sank into a slow medium", kind="setback", valence=-0.5,
                                                     respawn=False), False)
        elif it.sunk and it.ground_looks >= 2:
            it.sunk, it.slow_for, it.returned = False, 0, False
            self.stats["recovery_events"] = self.stats.get("recovery_events", 0) + 1
            self.log(f"nav {i}: recovered (the mind sees the body on solid ground) after {self.step - it.sunk_step} decisions")

    @staticmethod
    def _video_measurement(it: _Inst, reading: dict) -> None:
        """Install current visible-body geometry; a mask does not classify the supporting surface."""
        it.video_result = {k: reading[k] for k in ("box", "feet", "clipped", "score", "step")}
        if reading["feet"] is None:
            it.body.lose()
            return
        it.body.box = np.asarray(reading["box"], dtype=float)
        it.body.feet = np.asarray(reading["feet"], dtype=float)
        it.body.fixed = False
        it.body.age = it.body.since_measured = 0
        it.body.measured += 1
        it.body.measured_centre = (it.body.box[:2] + it.body.box[2:]) / 2
        it.body.prev = it.gm.prev.copy()

    def _accept_body(self, i: int, res: dict, at: int, grid=None) -> bool:
        """Apply a semantic measurement immediately, then replay the body's own motion to the present."""
        it = self.inst[i]
        source = it.history.get(at)
        later = it.history.since(at, self.step)
        if source is None or later is None:
            self.stats["body_stale"] = self.stats.get("body_stale", 0) + 1
            return False
        independent = res.get("independent_body", res)
        box, feet = _num(independent.get("avatar"), 4), _num(independent.get("avatar_point"), 2)
        first_person = res.get("body_status") == "first_person"
        video_source = it.video_started is not None and at >= it.video_started
        agree = False
        if first_person:
            agree = source.known and source.fixed
        elif box is not None and feet is not None and source.known and not source.fixed:
            scale = np.array([it.gm.w, it.gm.h])
            size = (box[2:] - box[:2]) * scale
            old_size = (source.box[2:] - source.box[:2]) * scale
            tolerance = max(8.0, 0.6 * min(np.linalg.norm(size), np.linalg.norm(old_size)))
            agree = np.linalg.norm((feet - source.feet) * scale) <= tolerance
        controls = {step: u for step, u, _ in it.pending_motion if step > at}
        traversed = agree and any(at - 3 <= step <= at and np.linalg.norm(v) > 1.0
                                 for step, _, v in it.pending_motion)
        self._credit_terrain_transition(it, at, res.get("body_state", "unknown"), agree)
        self._associate_consequence(i, at, res.get("body_state", "unknown"), agree, source.rgb)
        self._verify_evidence(it, at, agree, res.get("body_state", "unknown"))
        if agree and res.get("body_state") == "ground" and feet is not None:
            self.ground.update(source.rgb, source.feet if video_source and source.known else feet)
            point, sigma = source.feet.copy(), 0.01
            for obs in later:
                point, sigma = self._transport(point, sigma, obs.motion, (it.gm.w, it.gm.h))
            it.firm = dict(point=point, sigma=sigma, step=at)
        if agree or not video_source:
            self._body_state(i, res.get("body_state", "unknown"))
        if traversed and grid is not None and self.trav is not None and feet is not None:
            patch = self._patch_at(grid, feet, below=0.03)
            if patch is not None and it.body_state == "ground" and not it.sunk:
                self.trav.add_positive(patch)
                self.stats["labels_pos"] += 1
            elif patch is not None and it.body_state == "slow" and it.sunk:
                self.trav.add_negative(patch)
                self.stats["labels_neg"] += 1
        it.overlay = res.get("overlay", "none")
        it.overlay_looks = it.overlay_looks + 1 if it.overlay != "none" else 0
        if it.overlay != "none" and it.overlay_left == 0:
            it.overlay_left = 12                               # tap a button, then look again
            self.stats["overlays"] = self.stats.get("overlays", 0) + 1
            if it.overlay_looks <= 2 or it.overlay_looks % 3 == 0:
                self.log(f"nav {i}: the mind sees a {it.overlay}: pressing a button to get past it ({it.overlay_looks} looks)")
        key = "track_confirmed" if agree else "track_wrong" if source.known else "track_acquired"
        self.stats[key] = self.stats.get(key, 0) + 1
        it.look_step = at
        if video_source and not first_person:
            self.stats["video_confirmed" if agree else "video_disagreed"] = self.stats.get(
                "video_confirmed" if agree else "video_disagreed", 0) + 1
            if agree or box is None or feet is None:
                it.video_disagreement = None
                return True
            first, count = it.video_disagreement or (at, 0)
            it.video_disagreement = (first, count + 1)
            if count < 1:
                return True
            it.video.reset()
            it.video_started = it.video_result = it.video_disagreement = None
            controls = {}  # a corrected identity is not a locomotion sample
            if self.on_relocalized is not None:
                self.on_relocalized(i, first)
            if it.goal is not None:
                it.goal.last_dist, it.goal.pace, it.goal.slow, it.goal.chunk = None, 0.0, 0, None
            self.stats["video_relocalizations"] = self.stats.get("video_relocalizations", 0) + 1
            self.log(f"nav {i}: video identity rejected twice; replaying independent body observation from decision {at}")
        if first_person:
            if it.video is not None:
                it.video.reset()
                it.video_started = it.video_result = it.video_disagreement = None
            it.body.look(None, None)
        elif box is not None and feet is not None:
            it.body.look(box, feet, source.rgb)
            it.body.since_measured = 0      # the semantic measurement belongs exactly to this source frame
        else:
            it.body.lose()                  # an occluded body/menu is unknown, never a made-up first-person body
            return True
        it.body.prev = source.gray.copy()
        it.history.retrack(at, it.body)
        it.pending_motion.clear()
        it.pending_labels.clear()
        it.pending_ground.clear()
        for obs in later:
            previous = it.body.feet.copy() if it.body.known and it.body.fresh else None
            it.body.step(obs.rgb, obs.gray, obs.motion)
            it.history.retrack(obs.step, it.body)
            v = obs.motion.relative_velocity(previous, it.body.feet) if it.body.known and it.body.fresh else None
            if obs.step in controls and v is not None:
                it.pending_motion.append((obs.step, controls[obs.step], v * [it.gm.w, it.gm.h]))
                if (it.body_state == "ground" and not it.sunk and obs.motion.ratio >= 0.5
                        and np.linalg.norm(v * [it.gm.w, it.gm.h]) > 1.0):
                    it.pending_ground.append((obs.step, it.body.feet.copy()))
        self.stats["body_updates"] = self.stats.get("body_updates", 0) + 1
        self.stats["body_replayed_frames"] = self.stats.get("body_replayed_frames", 0) + len(later)
        if (it.video is not None and it.video.session is None and it.body.known and it.body.fresh
                and not it.body.fixed and it.frame is not None):
            try:
                reading = it.video.seed(it.frame, it.body.box, self.step)
                it.video_started = self.step
                it.video_disagreement = None
                self._video_measurement(it, reading)
                it.history.retrack(self.step, it.body)
                it.pending_motion = [sample for sample in it.pending_motion if sample[0] != self.step]
            except Exception as exc:  # noqa: BLE001
                it.video.reset()
                it.video_started = it.video_result = it.video_disagreement = None
                self.log(f"nav {i}: video identity initialization failed: {exc}")
        return True

    def _close(self, i: int, outcome: str, note: str = "") -> None:
        it = self.inst[i]
        g = it.goal
        if g is None:
            return
        g.outcome = outcome
        if g.experience_token is not None and g.executed == 0 and outcome != "transition":
            self.experience.discard(g.experience_token)
        elif g.experience_token is not None:
            self.experience.annotate(g.experience_token, [c for c in g.control_history if c["executed"] > 0])
            if outcome == "transition":
                it.transition = (g.experience_token, self.step - g.born, self.step - 1)
            elif it.small is not None:
                self.experience.finish(g.experience_token, it.small, outcome, self.step - g.born)
            it.last_attempt = (g.experience_token, self.step, self.step - g.born)
        self.stats[outcome] = self.stats.get(outcome, 0) + 1
        # a destination is accounted to the arm that started it; one the pilot handed to the servo is a pilot failure
        started = "pilot" if g.arm == "pilot" or g.handed_off else "servo"
        self.arms[started]["goals"] += 1
        self.arms[started]["arrived"] += int(outcome in ("arrived", "transition") and not g.handed_off)
        if g.kind == "walk" and outcome != "superseded":       # a walk cut short by the mind's pick proves nothing
            it.closed.append(g)                                 # tallied in credit(), with this frame's novelty in
        rec = dict(step=self.step, inst=i, outcome=outcome, kind=g.kind, arm=started, handed_off=g.handed_off,
                   chooser=g.chooser, novelty=round(g.novelty, 2), novel=g.novel,
                   pilot_steps=g.pilot_steps, pilot_idle=g.pilot_idle, pilot_actions=g.pilot_actions,
                   decisions=self.step - g.born, id=g.look["id"], objective=g.look["objective"], goal=g.look["goal"],
                   origin=np.round(g.origin, 3).tolist(), final=np.round(g.point, 3).tolist(),
                   min_dist_px=round(float(g.min_dist), 1), measured=g.measured, blocked_events=g.blocked_events,
                   helper=g.helper, sigma=round(g.sigma, 3), medium=round(it.medium, 2), note=note)
        if not note and it.crawling >= 20:
            note = "after it the body could barely move"
        summary = dict(objective=g.look["objective"][:80], goal=g.look["goal"][:80], outcome=outcome,
                       decisions=self.step - g.born,
                       **({"around": g.look["around"]} if g.look.get("around", "none") != "none" else {}),
                       **({"note": note} if note else {}))
        it.outcomes.append(summary)
        self.recent_outcomes.append(dict(summary, actor=i, step=self.step))
        if g.kind == "walk":
            cell = tuple(g.look.get("cell", (-1, -1)))
            it.recent.append((g.feat, cell))
            if outcome in ("timeout", "blocked", "lost", "sunk") and cell != (-1, -1):
                self._add_hazard(g.feat, cell, 2 if outcome == "sunk" else 1)
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        self.log(f"nav {i}: {outcome} after {self.step - g.born} decisions [{g.kind}/{g.chooser}/{g.arm}]: '{g.look['goal']}' "
                 f"(min {g.min_dist:.0f}px, measured {g.measured}x, blocked {g.blocked_events}, medium {it.medium:.2f}, "
                 f"novelty {g.novelty:.1f}/{g.novel})" + (f" - {note}" if note else ""))
        it.goal = None
        it.dir = None
        if self.pilot is not None:
            self.pilot.reset(i)
        if g.kind == "enter" and outcome in ("not_entered", "blocked"):
            # An unsuccessful interaction ends the intention too, else the next short walk reconstructs the same test.
            it.objective, it.purpose, it.next = None, "", None
            if self.camera_head is not None:
                it.scan_left, it.scan_step = 6, self.step
                it.scans += 1

    # -- the mind's slow jobs -------------------------------------------------------------------------------
    def _plan_context(self) -> dict:
        crossings = [dict(objective=r.get("objective", "")[:80], goal=r.get("goal", "")[:80], decisions=r.get("decisions"),
                          returned=("returned_to" in r), judgement=r.get("judgement"))
                     for r in self.experience.records if r["outcome"] == "transition"][-6:]
        return dict(outcomes=list(self.recent_outcomes),
                    experience=dict(self.experience.summary(), crossings=crossings),
                    controls=self.motor.report(),
                    messages=[m["text"][:200] for m in self.experience.messages[-4:]],
                    arms=self.arms)

    def _maybe_plan(self, frame: np.ndarray, reason: str, sheet=None, force: bool = False) -> None:
        """Ask the mind to review its notebook, at most one review in flight."""
        plan = getattr(self.mind, "plan", None)
        if plan is None or (self.plan_future is not None and not self.plan_future.done()):
            return
        # a forced review still waits for a few looks of new evidence, except the very first
        if (self._started and self.looks_since_plan < (3 if force else self.PLAN_EVERY_LOOKS)
                and self.mind.notebook.updated > 0):
            return
        self.looks_since_plan = 0
        self.plan_future = self.pool.submit(plan, np.ascontiguousarray(frame).copy(), self._plan_context(), sheet, reason)

    def _judge_transition(self, i: int, token: int, event_step: int) -> None:
        """A scene change completed: the mind decides whether it was progress, off the fast loop."""
        it = self.inst[i]
        judge = getattr(self.mind, "judge", None)
        if judge is None or it.judging is not None or it.small is None:
            return
        before = [it.history.get(s).rgb for s in range(it.last_black - 9, it.last_black, 3) if it.history.get(s) is not None]
        if not before and it.last_visible is not None:
            before = [it.last_visible]
        if not before:
            return
        record = next((r for r in self.experience.records if r["id"] == token), None)
        context = "" if record is None else f"walking toward '{record.get('objective', '')}' ({record.get('goal', '')})"
        back = None if record is None else record.get("returned_to")
        if back is not None:
            context += f"; the new view matches a view this learner saw before (confidence {back['confidence']})"
        key = f"cut:{self.step}:{i}"
        fut = self.pool.submit(judge, key, [b.copy() for b in before], it.small.copy(), context)
        it.judging = (fut, key, token, before[-1].copy(), it.small.copy(), back, event_step)

    def _poll_judgement(self, i: int) -> None:
        it = self.inst[i]
        if it.judging is None or not it.judging[0].done():
            return
        fut, key, token, before, after, back, event_step = it.judging
        it.judging = None
        try:
            res = fut.result()
        except Exception as exc:  # noqa: BLE001
            res = None
            self.log(f"nav {i}: judgement failed: {exc!r}")
        if res is None:
            return
        if res["kind"] == "progress" and (res.get("respawn") or (back is not None and back.get("confidence", 0) >= 0.5)):
            # a place seen before is not a new place, whatever the model made of the pictures (live: a death's
            # respawn at the start was judged "transition to the courtyard")
            res = dict(res, kind="neutral", valence=0.0, name=res["name"] + " (a view seen before)")
        self.experience.annotate_judgement(token, res)
        self.stats[f"judged_{res['kind']}"] = self.stats.get(f"judged_{res['kind']}", 0) + 1
        if self.on_judged is not None:
            self.on_judged(i, key, res, True, at=event_step)
        if res["kind"] == "setback" or res.get("respawn"):
            # the destinations that led here are a consequence to remember from their places
            for feat, cell in list(it.recent)[-2:]:
                self._add_hazard(feat, cell, 2)
        sheet = np.concatenate([before, after], axis=1) if before.shape == after.shape else None
        self._maybe_plan(after, f"the scene changed and it was judged {res['kind']}: {res.get('name', '')}", sheet, force=True)

    # -- the loop ------------------------------------------------------------------------------------------
    def observe(self, frames: np.ndarray, feats=None, acted=None, flags=None, hud=None) -> None:
        """After every fleet step: carry every belief through the motion the executed action produced; read the
        body's medium; label the ground under its feet."""
        if self.eyes is not None:
            try:
                self._patches = self.eyes.patches(np.ascontiguousarray(frames))
            except Exception as exc:  # noqa: BLE001
                self._patches = None
                self.log(f"navigator: patches failed: {exc!r}")
        video_instances = [i for i, it in enumerate(self.inst) if it.video is not None and it.video.session is not None
                           and not (flags is not None and flags[i] & (FLAG_CUT | FLAG_BLACK))]
        if len(video_instances) > 1:
            try:
                VideoBodyTrack.prepare_batch([self.inst[i].video for i in video_instances],
                                             [frames[i] for i in video_instances], self.step)
                self.stats["video_encoder_batches"] = self.stats.get("video_encoder_batches", 0) + 1
                self.stats["video_encoder_frames"] = self.stats.get("video_encoder_frames", 0) + len(video_instances)
            except Exception as exc:  # noqa: BLE001
                self.log(f"navigator: batched video encoder unavailable; using individual frames: {exc!r}")
        for i in range(self.N):
            it = self.inst[i]
            if feats is not None:
                it.feature = np.asarray(feats[i], dtype=np.float32).copy()
            trial_executed = False
            g = it.goal
            if g is not None and g.motor is not None and g.motor_phase > 0 and acted is not None:
                expected = np.zeros(self.space.n_heads, dtype=np.int64)
                expected[self.axis] = self._stick_index(g.motor_dir)
                g.motor.apply(expected, g.motor_phase - 1)
                trial_executed = np.array_equal(expected, acted[i])
                if trial_executed:
                    g.control_history[-1]["executed"] += 1
                else:
                    g.motor = None
                    g.baseline.clear()
            if g is not None:
                g.motor_end_valid = False
            cut = flags is not None and bool(flags[i] & (FLAG_CUT | FLAG_BLACK))
            black = flags is not None and bool(flags[i] & FLAG_BLACK)
            if black:
                it.last_black = self.step                     # a load: the only cut that is a scene change
                it.stable_after_black = 0
                if not it.was_black and it.goal is None and it.last_attempt is not None:
                    token, ended, duration = it.last_attempt
                    if self.step - ended < 20:
                        it.transition = (token, duration, self.step - 1)
            elif not cut:
                it.stable_after_black += 1
            it.was_black = black
            if cut:
                it.gm.reset()
                it.body.lose()
                if it.video is not None:
                    it.video.reset()
                    it.video_started = it.video_result = it.video_disagreement = None
                it.firm = None
                it.terrain_contacts.clear()
                it.terrain_pending, it.terrain_ground = None, -1
                it.action_owners.clear()
                it.consequence_ground = it.consequence_pending = None
                it.pending_labels.clear()
                it.pending_motion.clear()
                it.pending_motor.clear()
                it.pending_ground.clear()
            previous_feet = it.body.feet.copy() if it.body.known and it.body.fresh else None
            exclude = [it.body.box] if it.body.known and not it.body.fixed else ()
            m = it.gm.step(frames[i], exclude=exclude, hud=hud)
            it.backtrack_age += 1
            if cut or it.backtrack_age > 120:
                it.backtracks = []
            else:
                it.backtracks = [m.carry(p) for p in it.backtracks]
            it.small = cv2.resize(frames[i], (it.gm.w, it.gm.h), interpolation=cv2.INTER_AREA)
            it.frame = np.ascontiguousarray(frames[i]).copy()
            if it.transition is not None and not black and not cut and it.stable_after_black >= 5:
                token, duration, event_step = it.transition
                if self.experience.finish(token, it.small, "transition", duration) is not None:
                    it.transition = None
                    it.next = None
                    it.purpose = ""
                    it.last_request = self.step - self.REQUEST_GAP
                    self._judge_transition(i, token, event_step)
            if not black and not cut:
                it.last_visible = it.small.copy()
            it.failed = it.failed + 1 if m.failed else 0
            if cut or it.failed >= 6:
                m.cut = True
            if it.video is not None and it.video.session is not None and not cut:
                try:
                    self._video_measurement(it, it.video.track(it.frame, self.step))
                except Exception as exc:  # noqa: BLE001
                    it.video.reset()
                    it.video_started = it.video_result = it.video_disagreement = None
                    it.body.lose()
                    self.log(f"nav {i}: video identity lost after inference failure: {exc}")
            else:
                it.body.step(it.small, it.gm.prev, m)
            it.hist.append(m)
            it.history.append(self.step, it.small, it.gm.prev, m, it.body)
            if m.cut:
                it.action_owners.clear()
                it.consequence_ground = it.consequence_pending = None
            else:
                owner = None
                if acted is not None:
                    if not np.any(acted[i]):
                        owner = 0
                    elif it.action_owner is not None and np.array_equal(acted[i], it.action_owner[1]):
                        owner = it.action_owner[0]
                it.action_owners.append((self.step, owner))
            for name in ("pending_motion", "pending_motor", "pending_labels", "pending_ground"):
                setattr(it, name, [sample for sample in getattr(it, name) if it.history.get(sample[0]) is not None])
            it.still_for = it.still_for + 1 if (m.still and not m.cut) else 0
            u = self._u(acted[i]) if acted is not None else np.zeros(2)
            it.last_stick = int(acted[i][self.axis]) if acted is not None else 0
            camera = acted is not None and any(int(acted[i][k]) != 0 for k, h in enumerate(self.space.heads)
                                               if k != self.axis and h.size > 2)
            grid = self._patches[i] if self._patches is not None else None
            it.tmap = self.trav.score(grid) if (self.trav is not None and grid is not None and self.trav.ready) else None
            ratio = None
            velocity = m.relative_velocity(previous_feet, it.body.feet) if it.body.known and it.body.fresh else None
            g = it.goal
            if g is not None and acted is not None and previous_feet is not None:
                if velocity is not None and m.ratio >= 0.5 and g.sigma < 0.35:
                    bearing = (m.carry(g.point) - m.carry(previous_feet)) * [it.gm.w, it.gm.h]
                    forward = float((velocity * [it.gm.w, it.gm.h]) @ bearing / max(1e-6, np.linalg.norm(bearing)))
                    if g.motor is not None and trial_executed:
                        g.motor_progress += forward
                        g.motor_valid += 1
                        g.motor_end_valid = True
                    elif not any(acted[i][k] for k in range(self.space.n_heads) if k != self.axis):
                        g.baseline.append((int(acted[i][self.axis]), forward))
            if velocity is not None and np.linalg.norm(velocity * [it.gm.w, it.gm.h]) > 1.0:
                it.still_for = 0              # a fixed-camera avatar can move against a still background
            if velocity is not None and not camera and np.linalg.norm(u) > 0.3:
                feet = it.body.feet
                v = velocity * [it.gm.w, it.gm.h]
                speed = float(np.linalg.norm(v))
                clean = m.ratio >= 0.5 and not any(int(acted[i][b]) for b in self.buttons) and it.body_state != "air"
                ratio = self.servo.medium(u, v)
                if clean and ratio is not None and np.isfinite(ratio) and grid is not None:
                    contact = self._patch_at(grid, feet, below=0.03)
                    if contact is not None:
                        it.terrain_contacts.append((self.step, contact.copy(), float(ratio)))
                if clean and len(it.pending_motion) < it.history.capacity:
                    it.pending_motion.append((self.step, u.copy(), v.copy()))
                if clean and speed > 1.0 and not it.sunk and it.body_state in ("ground", "unknown") \
                        and not (it.goal is not None and it.goal.helper is not None):
                    if len(it.pending_ground) < it.history.capacity:
                        it.pending_ground.append((self.step, feet.copy()))
                if ratio is not None:
                    it.medium = 0.75 * it.medium + 0.25 * min(ratio, 2.0)
                    moving = speed > 0.3
                    it.slow_for = it.slow_for + 1 if (it.medium < self.SUNK_RATIO and moving) else 0
                    it.good_for = it.good_for + 1 if 0.8 <= it.medium <= 1.5 else 0
                    it.crawling = it.crawling + 1 if ratio < 0.2 else 0
                    helper = it.goal is not None and it.goal.helper is not None
                    usual = it.body_state == "ground" and 0.5 <= ratio <= 2.5 and not helper and not it.sunk
                    if self.trav is not None and grid is not None:
                        p = self._patch_at(grid, feet, below=0.03)
                        if p is not None and len(it.pending_labels) < 400:
                            if usual:
                                it.pending_labels.append((self.step, p, True))
                            elif it.body_state == "slow" and it.sunk and moving:
                                it.pending_labels.append((self.step, p, False))
                    if it.crawling >= 30 and not it.hazard_marked:
                        it.hazard_marked = True
                        marked = [(f, c) for f, c in list(it.recent)[-2:] if f is not None and c != (-1, -1)]
                        for f, c in marked:
                            self._add_hazard(f, c, 2)
                        if marked:
                            self.stats["hazards"] = self.stats.get("hazards", 0) + len(marked)
                            self.log(f"nav {i}: crawling; marked {[c for _, c in marked]} as hazards")
                    elif it.crawling == 0:
                        it.hazard_marked = False
            if it.firm is not None:
                if m.cut:
                    it.firm = None
                else:
                    it.firm["point"], it.firm["sigma"] = self._transport(it.firm["point"], it.firm["sigma"], m, (it.gm.w, it.gm.h))
                    if it.firm["sigma"] > 0.6 or self.step - it.firm["step"] > 600:
                        it.firm = None
            o = it.objective
            if o is not None:
                if m.cut:
                    it.objective = None
                else:
                    o["point"], o["sigma"] = self._transport(o["point"], o["sigma"], m, (it.gm.w, it.gm.h))
                    x, y = o["point"]
                    where = ("in view" if 0 <= x <= 1 and 0 <= y <= 1 else
                             "out of the picture to the " + ("left" if x < 0 else "right" if x > 1 else "far side"))
                    it.objective_side, it.objective_side_step = where, self.step
                    if it.feature is not None:
                        same = self._same_place(it.feature, self.seen_from)
                        if same:
                            same[0].update(where=where, step=self.step)
                        else:
                            self.seen_from.append(dict(feat=it.feature.copy(), where=where, step=self.step))
                            if len(self.seen_from) > 64:
                                self.seen_from.pop(0)
                    if o["sigma"] > 3.0 or self.step - o["born"] > 1800:
                        it.objective = None
            g = it.goal
            if g is not None:
                if m.cut:
                    loaded = self.step - it.last_black <= 12          # a camera cut near a wall is not an entry
                    if loaded and g.kind in ("enter", "walk"):
                        self._close(i, "transition", note="the screen faded; the next visible scene must be compared with experience")
                        it.objective = None
                        it.purpose = ""
                        it.objective_side = ""
                        self.seen_from.clear()
                    elif g.kind == "enter":
                        self._close(i, "not_entered", note="the camera cut but the scene did not change")
                    else:
                        self._close(i, "cut")
                    continue
                g.point, g.sigma = self._transport(g.point, g.sigma, m, (it.gm.w, it.gm.h))
                g.since_meas += 1
                if 0.0 <= g.point[0] <= 1.0 and 0.0 <= g.point[1] <= 1.0:
                    self._measure(it.gm.prev, g)
                if g.since_meas >= 15 and g.sigma > 0.12 and g.template is not None:
                    found = self._find(it.gm.prev, g.template, near=g.point, radius=0.5)
                    if found is not None:
                        g.point, g.sigma, g.measured, g.since_meas = found, 0.01, g.measured + 1, 0
                if g.kind != "walk" and (g.point[0] < -0.8 or g.point[0] > 1.8 or g.point[1] > 1.6 or g.point[1] < -0.8):
                    self._close(i, "return_failed" if g.kind == "return" else "not_entered",
                                note="the way was lost from the picture")

    def replay_rows(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """What the replay stores for the current frames: feet (N,2), homography (N,3,3), objective (N,2), arm (N,)."""
        feet = np.full((self.N, 2), np.nan, dtype=np.float32)
        H = np.full((self.N, 3, 3), np.nan, dtype=np.float32)
        objective = np.full((self.N, 2), np.nan, dtype=np.float32)
        arm = np.zeros(self.N, dtype=np.int8)
        for i, it in enumerate(self.inst):
            if it.body.known and it.body.feet is not None:
                feet[i] = it.body.feet
            m = it.gm.last
            if m.ok and not m.failed and m.ratio >= GroundMotion.MIN_RATIO:
                H[i] = m.H
            if it.objective is not None:
                objective[i] = it.objective["point"]
            arm[i] = it.arm
        return feet, H, objective, arm

    def _context(self, i: int) -> dict:
        it = self.inst[i]
        notes = []
        if sum(o["outcome"] == "blocked" for o in list(it.outcomes)[-2:]) == 2:
            notes.append("the last destinations were blocked: choose a different direction or objective")
        if it.sunk:
            notes.append(f"the body is in a slow medium (your own judgement, {self.step - it.sunk_step} decisions ago) and the "
                         "way back did not work: choose the nearest firm ground that is visibly connected, a bank or a ramp, "
                         "even if it is a small step; keep the lasting objective for after")
        elif it.crawling >= 40:
            notes.append(f"for the last {it.crawling} decisions the body has moved at a small fraction of its usual "
                         "pace whatever the controller does (water? a pit? a corner?): choose the nearest way out onto firm ground")
        objective = None
        o = it.objective
        if o is not None:
            x, y = o["point"]
            if 0 <= x <= 1 and 0 <= y <= 1:
                where = "in the picture"
            else:
                side = "left" if x < 0 else "right" if x > 1 else ""
                vert = "above the top" if y < 0 else "below the bottom" if y > 1 else ""
                where = "out of the picture to the " + " and ".join(w for w in (side, vert) if w)
            objective = dict(text=o["text"], where=where, kept_for_decisions=self.step - o["born"])
        elif it.purpose:
            where = "not in the picture now"
            if it.objective_side and self.step - it.objective_side_step < 3000:
                where += f"; it went {it.objective_side} {self.step - it.objective_side_step} decisions ago"
            mem = self._same_place(it.feature, self.seen_from)
            if mem:
                where += f"; from this very place it was once seen {mem[0]['where']}"
            if it.scans and it.scan_left == 0 and self.step - it.scan_step < 30:
                where += "; the view was just turned to look for it"
            objective = dict(text=it.purpose, where=where)
        g = it.goal
        current = None if g is None else dict(goal=g.look["goal"], decisions=self.step - g.born,
                                             approaching=g.pace > 0.25 * max(self.normal_pace, 1.0),
                                             stalled_decisions=g.slow, controller_experiment=g.motor is not None)
        return dict(actor=i, step=self.step, previous=list(it.outcomes), objective=objective,
                    current_approach=current, note="; ".join(notes))

    def _synthetic_look(self, goal: str, objective: str) -> dict:
        return dict(id=0, cell=(-1, -1), goal=goal, objective=objective, evidence="", avatar=None, avatar_point=None)

    def _pick_arm(self) -> str:
        """Who walks the next destination: Thompson sampling over each arm's arrivals, with a floor of exploration
        for the pilot so it keeps getting the walks it learns from."""
        if self.pilot is None or not self.pilot.ready:
            return "servo"
        s, p = self.arms["servo"], self.arms["pilot"]
        draw_s = self.rng.beta(s["arrived"] + 1.0, s["goals"] - s["arrived"] + 1.0)
        draw_p = self.rng.beta(p["arrived"] + 1.0, p["goals"] - p["arrived"] + 1.0)
        pilot = draw_p > draw_s or self.rng.random() < self.PILOT_FLOOR
        n = self.stats.get("arm_draws", 0)
        self.stats["arm_draws"] = n + 1
        self.stats["pilot_share"] = round((self.stats.get("pilot_share", 0.0) * n + float(pilot)) / (n + 1), 3)
        return "pilot" if pilot else "servo"

    def _pick_chooser(self) -> str:
        """Who names the destination when a look arrives: Thompson sampling over the share of each chooser's walks
        that founded a new place, with a floor for each so both stay measured."""
        if self.critic is None or not self.critic.ready:
            return "mind"
        draws = {k: self.rng.beta(v["novel"] + 1.0, v["goals"] - v["novel"] + 1.0) for k, v in self.choosers.items()}
        pick = max(draws, key=draws.get)
        u = self.rng.random()
        if u < self.CHOOSER_FLOOR:
            pick = "critic"
        elif u < 2 * self.CHOOSER_FLOOR:
            pick = "mind"
        n = self.stats.get("chooser_draws", 0)
        self.stats["chooser_draws"] = n + 1
        self.stats["critic_share"] = round((self.stats.get("critic_share", 0.0) * n + float(pick == "critic")) / (n + 1), 3)
        return pick

    def _new_goal(self, it: _Inst, point, look: dict, template, kind: str = "walk", chooser: str = "mind") -> _Goal:
        g = _Goal(point, look, self.step, template, kind=kind, arm=self._pick_arm() if kind == "walk" else "servo",
                  chooser=chooser)
        g.feat = None if it.feature is None else it.feature.copy()
        return g

    def credit(self, novelty: np.ndarray) -> None:
        """The replay's intrinsic reward of the rows just written, credited to the walk each frame was made under
        (not to one that took over during this decision), unless a camera reflex made the frame; then the walks
        closed this decision are tallied for their chooser: a success founded a place never seen before."""
        for i, it in enumerate(self.inst):
            g = it.credit_goal
            if g is not None and it.last_arm != ARM_REFLEX:
                g.novelty += float(novelty[i])
                g.novel += int(novelty[i] >= 0.999)
            for g in it.closed:
                self.choosers[g.chooser]["goals"] += 1
                self.choosers[g.chooser]["novel"] += int(g.novel >= 1)
            it.closed = []

    def _candidate_filters(self, it: _Inst, hud):
        """What the ring generator must keep off for this instance: the interface and screen-fixed cells, hazard
        cells known from this place, and the learned walkable-ground and traversability tests."""
        fixed = it.gm.fixed_mask
        if fixed.any():
            hm = cv2.resize(fixed.astype(np.uint8), (fixed.shape[1] * 4, fixed.shape[0] * 4),
                            interpolation=cv2.INTER_NEAREST) > 0
            if hud is not None:
                hm |= cv2.resize(hud.astype(np.uint8), (hm.shape[1], hm.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        else:
            hm = hud
        connected = bad = None
        if it.body.known and it.small is not None:
            small, feet, box = it.small, it.body.feet.copy(), it.body.box.copy()
            tmap = it.tmap
            if self.ground.ready and not it.sunk:
                def connected(point, _s=small, _f=feet, _b=box):
                    return self.ground.connected(_s, _f, point, _b)
            if tmap is not None and (it.sunk or not self._known_bad(it, feet + [0.0, 0.03])):
                score, known = tmap
                gh, gw = score.shape

                def bad(point, _sc=score, _kn=known, _gh=gh, _gw=gw):
                    x, y = point
                    if 0.0 <= x < 1.0 and 0.0 <= y < 1.0:
                        r, c = min(_gh - 1, int(y * _gh)), min(_gw - 1, int(x * _gw))
                        return bool(_kn[r, c] and _sc[r, c] < Traversability.BAD)
                    return False
        return hm, self._hazard_cells(it.feature), connected, bad

    def _critic_free(self, it: _Inst) -> bool:
        """Nothing bars the critic from naming this instance's next walk: no reflex, escape, scan or overlay under
        way, the body known, the servo calibrated, the critic ready. Recovery is a learned walk too."""
        return (self.critic is not None and self.critic.ready and it.body.known and self.servo.ready
                and it.scan_left == 0 and it.escape_left == 0 and it.overlay_left == 0 and it.reflex_left == 0
                and it.overlay == "none" and it.small is not None and it.feature is not None)

    def _choose(self, i: int, frame: np.ndarray, thumb: np.ndarray, hud) -> bool:
        """The critic names this instance's next destination among the candidate rings of the current frame, now."""
        it = self.inst[i]
        hm, veto, connected, bad = self._candidate_filters(it, hud)
        body = it.body.box.copy() if not it.body.fixed else None
        scale = np.array([it.gm.w, it.gm.h])
        choices = [c for c in Mind.candidates(frame, body, hm, veto, connected, bad)
                   if it.sunk or not any(np.linalg.norm((np.asarray(c["point"]) - p) * scale) < 0.16 * it.gm.w for p in it.backtracks)]
        if not choices:
            return False
        points = np.array([c["point"] for c in choices], dtype=np.float64)
        reach, value = self.critic.score(it.feature, thumb, points, it.body.feet)
        score = reach * value
        if self.rng.random() < self.CRITIC_EXPLORE:
            j = int(self.rng.integers(0, len(choices)))          # the critic only knows where it has been
        else:
            logits = np.log(np.maximum(reach, 1e-8)) + value / self.CRITIC_TEMPERATURE
            p = np.exp(logits - logits.max())  # unreachable rings get no exploitation mass merely by scoring zero
            j = int(self.rng.choice(len(choices), p=p / p.sum()))
        c = choices[j]
        look = self._synthetic_look(f"the critic's pick: return {score[j]:.2f} (reach {reach[j]:.2f}, value {value[j]:.2f})", it.purpose)
        look.update(id=c["id"], cell=tuple(c["cell"]), chooser="critic")
        it.goal = self._new_goal(it, c["point"], look, self._template(it.gm.prev, c["point"]), chooser="critic")
        return True

    def act(self, frames: np.ndarray, feats=None, thumbs=None, hud=None) -> np.ndarray:
        """One action per instance from the current frames (the mind consulted asynchronously)."""
        N = self.N
        actions = np.zeros((N, self.space.n_heads), dtype=np.int64)
        if not self._started:
            self._maybe_plan(frames[0], "a new live session: reconcile the plan with the current screen", force=True)
            self._started = True
        if self.plan_future is not None and self.plan_future.done():
            try:
                self.plan_future.result()
            except Exception as exc:  # noqa: BLE001
                self.log(f"nav: plan failed: {exc!r}")
            self.plan_future = None
        for i in range(N):
            it = self.inst[i]
            it.action_owner = None
            it.last_arm, it.arm = it.arm, ARM_IDLE
            it.credit_goal = it.goal
            self._poll_judgement(i)
            # A fresh visual plan may replace a stalled walk; it need not wait for the old timeout.
            if it.pending is not None and it.pending[0].done():
                fut, at, seen, seen_grid = it.pending
                it.pending = None
                self.stats["looks"] += 1
                self.looks_since_plan += 1
                try:
                    res = fut.result()
                except Exception as exc:  # noqa: BLE001
                    res = None
                    self.log(f"nav {i}: mind failed: {exc!r}")
                valid_goal = res is not None and res.get("point") is not None
                it.fail_streak = 0 if valid_goal else min(it.fail_streak + 1, 6)
                accepted = res is not None and self._accept_body(i, res, at, seen_grid)
                if res is not None and res.get("replan"):
                    self._maybe_plan(frames[i], "the look found the current step done, impossible or unfitting", force=True)
                elif self.looks_since_plan >= self.PLAN_EVERY_LOOKS:
                    self._maybe_plan(frames[i], "a periodic review of the notebook")
                g = it.goal
                exploring_vantage = (g is not None and g.kind == "walk" and g.look.get("change_vantage")
                                     and g.slow < self.BLOCKED_AFTER and not self._uncertain(it, g))
                if accepted and res.get("intent") == "look":
                    valid_goal = False
                    it.fail_streak = 0
                    if (self.camera_head is not None and not it.sunk and not exploring_vantage
                            and (it.goal is None or it.goal.kind == "walk")):
                        if it.goal is not None and it.goal.chooser == "mind":
                            self._close(i, "interrupted", note="turning the view to find the continuing exploration target")
                        it.next = None
                        it.scan_left, it.scan_step = 6, self.step
                        it.scans += 1
                if (accepted and it.goal is not None and it.goal.kind == "enter" and it.goal.born <= at
                        and res.get("overlay") == "dialog" and res.get("message")):
                    self._close(i, "information", note="the interaction revealed: " + res["message"][:160])
                    it.objective, it.purpose, it.next = None, "", None
                    valid_goal = False
                if accepted:
                    incoming_vantage = valid_goal and res.get("change_vantage", False)
                    it.unseen_looks = it.unseen_looks + 1 if res.get("objective_point") is None and not incoming_vantage else 0
                    rejected_current = res.get("target_rejected") and res.get("objective", "")[:120] == it.purpose
                    testing = it.goal is not None and it.goal.kind == "enter"
                    if (rejected_current or it.unseen_looks >= 3) and not testing and not exploring_vantage and not incoming_vantage:
                        if it.goal is not None and it.goal.chooser == "mind":
                            self._close(i, "interrupted", note=res["target_rejected"] if rejected_current else
                                        "the intended object is no longer visually grounded")
                        it.objective, it.purpose, it.next = None, "", None
                        valid_goal = False
                        it.unseen_looks = 0
                        if self.camera_head is not None:
                            it.scan_left, it.scan_step = 6, self.step
                            it.scans += 1
                if accepted and valid_goal:
                    it.next = (res, at, seen, seen_grid)
                    it.backtracks = [np.asarray(p, dtype=float) for p in res.get("backtracks", [])]
                    for motion in (list(it.hist)[-(self.step - at):] if self.step > at else []):
                        it.backtracks = [motion.carry(p) for p in it.backtracks]
                    it.backtrack_age = self.step - at
                    # one draw per pick, when the critic could walk instead: the mind's pick either takes the next
                    # walk (at once, from the critic) or is only the mind's opinion this time
                    it.next_arm = self._pick_chooser() if self._critic_free(it) else "mind"
                    if it.next_arm == "mind" and it.goal is not None and it.goal.kind == "walk" and it.goal.chooser == "critic":
                        self._close(i, "superseded", note="the mind's pick takes the walk over from the critic")
            if it.next is not None and it.goal is not None and it.body.known:
                g = it.goal
                res, at, _, _ = it.next
                later = it.history.since(at, self.step)
                if (g.kind == "walk" and g.motor is None and later is not None
                        and not any(obs.motion.cut for obs in later)):
                    point, sigma = np.asarray(res["point"], dtype=float), 0.01
                    for obs in later:
                        point, sigma = self._transport(point, sigma, obs.motion, (it.gm.w, it.gm.h))
                    separation = np.linalg.norm((point - g.point) * [it.gm.w, it.gm.h])
                    different = separation > max(self.ARRIVE_PX, (sigma + g.sigma) * it.gm.w)
                    if ((self._uncertain(it, g) and sigma < g.sigma)
                            or (different and (g.slow >= self.BLOCKED_AFTER or g.motor_tried))):
                        self._close(i, "interrupted", note="a fresh visual approach replaces the stalled or uncertain waypoint")
            if it.next is not None and it.goal is not None and not it.body.known:
                self._close(i, "lost" if it.goal.kind == "walk" else ("return_failed" if it.goal.kind == "return" else "not_entered"),
                            note="the body was lost from sight")
            if it.next is not None and it.goal is None and it.escape_left == 0 and it.overlay_left == 0 and it.body.known:
                res, at, seen, seen_grid = it.next
                it.next = None
                later = list(it.hist)[len(it.hist) - (self.step - at):] if self.step - at > 0 else []
                ok = len(later) == self.step - at and not any(m.cut for m in later)
                if ok:
                    gray_seen = it.gm.gray(seen)
                    p, sigma = np.asarray(res["point"], dtype=np.float64), 0.01
                    for m in later:
                        p, sigma = self._transport(p, sigma, m, (it.gm.w, it.gm.h))
                    tmpl = self._template(gray_seen, res["point"])
                    found = self._find(it.gm.prev, tmpl, near=p if -0.5 < p[0] < 1.5 and -0.5 < p[1] < 1.5 else None)
                    inside = 0.0 <= p[0] <= 1.0 and 0.0 <= p[1] <= 1.0
                    if (it.next_arm == "critic" and thumbs is not None and self._critic_free(it)
                            and self._choose(i, frames[i], thumbs[i][..., 3:], hud)):
                        self.stats["picks_to_critic"] = self.stats.get("picks_to_critic", 0) + 1   # the critic walks instead
                    elif found is not None:
                        it.goal = self._new_goal(it, found, res, tmpl)
                        it.goal.measured = 1
                    elif inside and sigma * it.gm.w <= self.NEAR_PX:
                        it.goal = self._new_goal(it, p, res, tmpl)
                        it.goal.sigma = sigma
                    else:
                        self.stats["stale"] = self.stats.get("stale", 0) + 1
                        it.last_request = min(it.last_request, self.step - self.REQUEST_GAP)
                        self.log(f"nav {i}: waypoint needs a fresh view after transport ({sigma * it.gm.w:.0f}px uncertainty)")
                    text = str(res.get("objective", "")).strip()
                    if res.get("change_vantage"):
                        it.objective = None  # this measured ground step does not localize an object
                    if text and text[:120] != it.purpose:
                        it.objective = None  # a new semantic identity cannot inherit the old object's location
                        it.purpose, it.purpose_step = text[:120], self.step
                    it.looks_blind = 0 if res.get("objective_point") is not None else it.looks_blind + 1
                    if res.get("objective_point") is not None:
                        q, sigma = np.asarray(res["objective_point"], dtype=np.float64), 0.01
                        for m in later:
                            q, sigma = self._transport(q, sigma, m, (it.gm.w, it.gm.h))
                        it.objective = dict(point=q, text=res["objective"], intent=res.get("intent", "walk"),
                                            born=self.step, sigma=sigma)
                        self.stats["objectives"] = self.stats.get("objectives", 0) + 1
                    if it.goal is not None:
                        self.stats["goals"] += 1
                else:
                    self.log(f"nav {i}: look discarded (a cut since the frame it saw, {self.step - at} decisions ago)")
            g = it.goal
            if g is not None and g.kind == "walk" and self._uncertain(it, g):
                self._close(i, "interrupted", note="the waypoint's location needs a fresh visual measurement")
                if g.chooser == "mind":
                    it.objective = None  # discard coordinates, retain the semantic purpose and exploration parent
                it.last_request = min(it.last_request, self.step - self.REQUEST_GAP)
                g = None
            if g is not None and not it.sunk and it.backtracks and any(
                    np.linalg.norm((g.point - p) * [it.gm.w, it.gm.h]) < 0.16 * it.gm.w for p in it.backtracks):
                self._close(i, "interrupted", note="this crossing is learned to return to the explored parent region")
                it.objective = None
                it.purpose = ""
                it.next = None
                if self.camera_head is not None:
                    it.scan_left, it.scan_step = 6, self.step
                    it.scans += 1
                g = None
            # 2. the body sank on the way: the ground it was walking to is the lesson; walk back to firm ground
            if it.sunk:
                if g is not None and g.kind == "walk" and g.born < it.sunk_step:
                    self._close(i, "sunk", note="the body sank into a medium where it can barely move")
                    g = None
                if g is None and not it.returned and it.firm is not None and it.body.known and self.servo.ready \
                        and -0.3 < it.firm["point"][0] < 1.3 and -0.3 < it.firm["point"][1] < 1.3:
                    it.goal = g = self._new_goal(it, it.firm["point"],
                                                 self._synthetic_look("back to the firm ground the body came from", ""), None, kind="return")
                    g.sigma = it.firm["sigma"]
                    g.budget = self.RETURN_STEPS
                    it.firm = None
                    it.returned = True
                    self.stats["returns"] = self.stats.get("returns", 0) + 1
                    self.log(f"nav {i}: returning to firm ground at {np.round(g.point, 2).tolist()}")
            elif g is not None and g.kind == "return":
                self._close(i, "recovered", note="the way back reached firm ground")
                g = None
            # 3. an objective in the picture and nothing to walk to: walk toward it without a look
            if (g is None and it.next is None and it.pending is None and it.objective is not None and it.body.known
                    and self.servo.ready and not it.sunk and it.objective["sigma"] * it.gm.w <= self.NEAR_PX):
                q = it.objective["point"]
                feet = it.body.feet
                dist = float(np.linalg.norm((q - feet) * [it.gm.w, it.gm.h]))
                inside = 0.05 < q[0] < 0.95 and 0.05 < q[1] < 0.95
                on_bad = self._known_bad(it, feet + [0.0, 0.03])
                if inside and dist > self.NEAR_PX and it.objective["sigma"] * it.gm.w <= 0.5 * dist \
                        and (on_bad or (not self._known_bad(it, q) and self._path_bad(it, feet, q) == 0.0)) \
                        and (not self.ground.ready or self.ground.connected(it.small, feet, q, it.body.box) >= 0.6):
                    it.goal = g = self._new_goal(it, q, self._synthetic_look("toward the objective " + it.objective["text"][:60],
                                                                             it.objective["text"]), self._template(it.gm.prev, q))
                    g.sigma = it.objective["sigma"]
                    self.stats["objective_walks"] += 1
                    self.stats["goals"] += 1
            # the purpose is out of sight and the last looks found no way toward it: turn the view before the next look
            obj_visible = it.objective is not None and 0.0 <= it.objective["point"][0] <= 1.0 and 0.0 <= it.objective["point"][1] <= 1.0
            if (g is None and it.pending is None and it.next is None and it.purpose and not obj_visible
                    and it.looks_blind >= 3 and it.scan_left == 0 and self.camera_head is not None
                    and self.step - it.scan_step >= 40 and it.escape_left == 0 and it.reflex_left == 0):
                it.scan_left, it.scan_step = 6, self.step
                it.scans += 1
                it.looks_blind = 0
                self.stats["scans"] = self.stats.get("scans", 0) + 1
                self.log(f"nav {i}: looking around for '{it.purpose[:40]}' (scan {it.scans})")
            # the critic names the next destination when nothing else claims the body: the walk starts now, while
            # the mind is still looking
            if (g is None and it.next is None and thumbs is not None and self._critic_free(it)
                    and self._choose(i, frames[i], thumbs[i][..., 3:], hud)):
                g = it.goal
                self.stats["goals"] += 1
            # 4. observe after a tracked short movement
            near = g is not None and g.kind == "walk" and it.body.known and \
                np.linalg.norm((g.point - it.body.feet) * [it.gm.w, it.gm.h]) < self.NEAR_PX
            body_due = self.step - it.last_request >= self.BODY_LOOK_STEPS
            tracked_walk = (g is not None and g.kind == "walk" and it.body.known
                            and it.video_result is not None and it.video_result.get("step") == self.step)
            if tracked_walk:
                observe = g.slow >= self.BLOCKED_AFTER or self.step - g.born >= 64 or body_due
            else:
                observe = g is None or near or not it.body.known or body_due
            if (it.pending is None and (it.next is None or body_due) and it.scan_left == 0
                    and self.step - it.last_request >= self.REQUEST_GAP * (1 + it.fail_streak)
                    and observe):
                frame = np.ascontiguousarray(frames[i]).copy()
                body = it.body.box.copy() if it.body.known and not it.body.fixed else None
                fixed = it.gm.fixed_mask
                if fixed.any():
                    hm = cv2.resize(fixed.astype(np.uint8), (fixed.shape[1] * 4, fixed.shape[0] * 4),
                                    interpolation=cv2.INTER_NEAREST) > 0
                    if hud is not None:
                        hm |= cv2.resize(hud.astype(np.uint8), (hm.shape[1], hm.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
                else:
                    hm = hud
                veto = self._hazard_cells(it.feature)
                connected = None
                bad = None
                if it.body.known and it.small is not None:
                    small, feet, box = it.small, it.body.feet.copy(), it.body.box.copy()
                    tmap = it.tmap
                    if self.ground.ready:
                        def connected(point, _s=small, _f=feet, _b=box):
                            return self.ground.connected(_s, _f, point, _b)
                    if tmap is not None and not self._known_bad(it, feet + [0.0, 0.03]) and not it.sunk:
                        score, known = tmap
                        gh, gw = score.shape

                        def bad(point, _sc=score, _kn=known, _gh=gh, _gw=gw):
                            x, y = point
                            if 0.0 <= x < 1.0 and 0.0 <= y < 1.0:
                                r, c = min(_gh - 1, int(y * _gh)), min(_gw - 1, int(x * _gw))
                                return bool(_kn[r, c] and _sc[r, c] < Traversability.BAD)
                            return False
                obj = None if it.objective is None else it.objective["point"].copy()
                seen_grid = None if self._patches is None else self._patches[i].copy()
                tracking = None if it.video_result is None else dict(it.video_result)
                fut = self.pool.submit(self.mind.look, frame, self._context(i), body, hm, veto, connected, obj, bad, seen_grid, tracking)
                it.pending = (fut, self.step, frame, seen_grid)
                it.last_request = self.step
            # 5. walk
            a = actions[i]
            g = it.goal
            if g is not None and g.experience_token is None:
                choice = dict(g.look, point=g.point.tolist(), actor=i,
                              objective_point=None if it.objective is None else it.objective["point"].tolist())
                g.experience_token = self.experience.start(frames[i], choice)
            if g is not None and self.step - g.born > g.budget and not (it.body.known and self.servo.ready):
                self._close(i, "timeout" if g.kind == "walk" else ("return_failed" if g.kind == "return" else "not_entered"),
                            note="ran out of time with the body unknown")
                g = None
            if it.overlay_left > 0 and self.buttons:
                it.overlay_left -= 1
                b = self.buttons[((it.overlay_looks - 1) // 3) % len(self.buttons)]
                a[b] = 1 if self.step % 3 == 0 else 0
                it.arm = ARM_REFLEX
                it.last_request = min(it.last_request, self.step - self.REQUEST_GAP)
                continue
            if it.scan_left > 0:
                it.scan_left -= 1
                if it.scan_left == 5:
                    if it.feature is not None:
                        if any(float(it.feature @ view) > 0.98 for view in it.scan_views):
                            it.scan_value = it.scan_value % (self.space.heads[self.camera_head].size - 1) + 1
                        it.scan_views.append(it.feature.copy())
                    a[self.camera_head] = it.scan_value
                it.arm = ARM_REFLEX
                it.last_request = self.step - self.REQUEST_GAP        # a look right after the swing settles
                continue
            frozen = it.still_for >= (self.FREEZE_AFTER if it.last_stick != 0 else 3 * self.FREEZE_AFTER)
            if it.reflex_left == 0 and frozen and (it.last_stick != 0 or not it.body.known) and self.buttons and it.escape_left == 0:
                # the picture has not moved although the stick was pushed (or nothing is known to push): a menu,
                # a dialog, a wall; tap a button, a different one each time, until the picture moves again
                it.reflex_left = self.REFLEX_STEPS
                it.reflex_button = it.reflexes % len(self.buttons)
                it.reflexes += 1
                self.stats["reflexes"] += 1
            if it.reflex_left > 0:
                it.reflex_left -= 1
                if it.still_for == 0:
                    it.reflex_left = 0
                else:
                    a[self.buttons[it.reflex_button]] = 1 if self.step % 3 == 0 else 0
                    it.arm = ARM_REFLEX
                    continue
            stalled = g is None or (g.slow >= self.BLOCKED_AFTER and g.motor is None)
            sunk_long = (it.sunk and (it.returned or it.firm is None) and self.step - it.sunk_step >= self.SUNK_ESCAPE_AFTER
                         and self.step - it.last_escape >= self.SUNK_ESCAPE_AFTER and (g is None or g.kind == "walk"))
            if it.escape_left == 0 and stalled and (it.crawling >= self.ESCAPE_AFTER or sunk_long):
                it.escape_left = self.SUNK_ESCAPE_STEPS if sunk_long else self.ESCAPE_STEPS
                it.escape_dir = 2 if it.escapes == 0 else (it.escape_dir + 3) % 8      # away from the camera first
                it.escapes += 1
                it.last_escape = self.step
                self.stats["escapes"] = self.stats.get("escapes", 0) + 1
                self.log(f"nav {i}: escape {it.escapes} ({'sunk' if sunk_long else 'crawling'}), direction {it.escape_dir}")
                if g is not None:
                    self._close(i, "interrupted", note="the controller interrupted this approach to recover")
                    g = None
            if it.escape_left > 0:
                it.escape_left -= 1
                a[self.axis] = self._stick_index(it.escape_dir)
                if self.buttons:
                    a[self.buttons[(it.escapes - 1) % len(self.buttons)]] = 1 if self.step % 3 == 0 else 0
                it.arm = ARM_REFLEX
                if not it.sunk and it.crawling == 0 and self.step - it.last_escape > 10:
                    it.escape_left = 0                                # the medium is usual again: the push worked
                if it.escape_left == 0:
                    it.crawling = 0
            elif g is not None and it.body.known and self.servo.ready:
                feet = it.body.feet
                e = (g.point - feet) * [it.gm.w, it.gm.h]
                dist = float(np.linalg.norm(e))
                g.min_dist = min(g.min_dist, dist)
                # arrival tolerates the carried uncertainty: on untextured ground no template ever renews sigma,
                # and a body standing on the point must not push, stall and try buttons there
                at_point = it.body.fresh and dist < self.ARRIVE_PX + min(g.sigma * it.gm.w, 0.5 * self.NEAR_PX)
                if g.kind == "walk" and at_point and g.motor is None:
                    self._close(i, "arrived")
                    o = it.objective          # an objective right here is walked into until the scene changes
                    if o is not None and 0.0 <= o["point"][0] <= 1.0 and 0.0 <= o["point"][1] <= 1.0:
                        od = float(np.linalg.norm((o["point"] - feet) * [it.gm.w, it.gm.h]))
                        if od + o["sigma"] * it.gm.w < self.ENTER_PX and o.get("intent") == "test" and not it.sunk:
                            it.goal = self._new_goal(it, o["point"], self._synthetic_look("into " + o["text"][:60], o["text"]),
                                                     self._template(it.gm.prev, o["point"]), kind="enter")
                            it.goal.sigma = o["sigma"]
                            it.goal.budget = self.ENTER_STEPS
                            self.stats["enters"] = self.stats.get("enters", 0) + 1
                            self.log(f"nav {i}: walking into the objective '{o['text'][:60]}'")
                    continue
                if g.kind == "return" and at_point and g.reached < 0:
                    g.reached = self.step                     # keep pushing the same way a little: up the bank
                if g.kind == "return" and g.reached >= 0 and self.step - g.reached > 20:
                    self._close(i, "return_failed", note="the firm ground was reached on the picture but the body did not recover")
                    it.firm = None
                    continue
                if self.step - g.born > g.budget:
                    if g.kind == "walk":
                        self._close(i, "timeout")
                    elif g.kind == "return":
                        self._close(i, "return_failed", note="the way back took too long")
                    else:
                        self._close(i, "not_entered", note=f"walking into '{g.look['objective'][:60]}' did not change the scene")
                    continue
                # pace: how fast the destination is closing, against how fast destinations usually close
                if g.last_dist is not None:
                    closed = g.last_dist - dist
                    g.pace = 0.8 * g.pace + 0.2 * closed
                    if g.motor is None and self.step - g.born > 4 and g.kind == "walk" and not it.sunk:
                        self.normal_pace = 0.99 * self.normal_pace + 0.01 * max(closed, 0.0)
                g.last_dist = dist
                slow = self.step - g.born > 6 and g.pace < 0.25 * max(self.normal_pace, 1.0)
                g.slow = g.slow + 1 if slow else 0
                if g.arm == "pilot" and g.slow >= self.BLOCKED_AFTER:
                    # the pilot stalled: the servo and its controller experiments finish this destination
                    g.arm, g.handed_off, g.slow, g.chunk = "servo", True, 0, None
                    self.arms["pilot"]["handed_off"] += 1
                    self.pilot.reset(i)
                if g.arm == "pilot" and self.pilot is not None and feats is not None and thumbs is not None:
                    kind = KIND_ENTER if g.kind == "enter" else KIND_REACH
                    chunk, _ = self.pilot.decide(i, feats[i], thumbs[i], g.point, feet, kind)
                    if g.chunk is None or g.chunk_i >= self.COMMIT:
                        g.chunk = chunk
                        g.chunk_i = 0
                    a[:] = g.chunk[g.chunk_i]
                    g.chunk_i += 1
                    g.pilot_steps += 1
                    g.pilot_idle += int(a[self.axis] == 0)
                    if len(g.pilot_actions) < 60:
                        g.pilot_actions.append([int(v) for v in a])
                    it.arm = ARM_PILOT
                    pred = self.servo.predict(self._u(a))
                    if (g.kind == "walk" and not it.sunk and it.tmap is not None and dist > 2 * self.ARRIVE_PX
                            and np.linalg.norm(pred) > 0.5 and not self._known_bad(it, feet + [0.0, 0.03])
                            and any(self._known_bad(it, feet + pred / np.linalg.norm(pred) * length / [it.gm.w, it.gm.h])
                                    for length in (14.0, 28.0))):
                        self.stats["halts"] += 1
                        self._close(i, "interrupted", note="the next movement approaches a previously learned hazard; inspect another path")
                        continue
                    it.action_owner = (g.experience_token, a.copy())
                    continue
                if g.motor is not None:
                    if g.motor_phase >= g.motor.steps:
                        if (not g.motor.stationary and g.motor_valid >= 0.9 * g.motor.steps
                                and g.motor_end_valid and g.motor_baseline_count >= 6):
                            effect = (g.motor_progress / g.motor_valid - g.motor_baseline) / max(self.normal_pace, 1.0)
                            weight = min(g.motor_valid, g.motor_baseline_count) / g.motor.steps
                            it.pending_motor.append((self.step, g.motor_feature.copy(), g.motor, effect, weight, g))
                        g.motor, g.slow, g.pace = None, 0, 0.0
                elif self.buttons and (g.slow >= self.BLOCKED_AFTER or (g.kind == "enter" and self.step - g.born >= 6)):
                    # An approach that stalled is an opportunity to discover a control's effect.
                    stationary = len(g.motor_tried) % 2 == 0 if g.kind == "enter" else False
                    program = self.motor.select(it.feature, exclude=g.motor_tried, stationary=stationary)
                    if program is None and g.kind == "enter":
                        program = self.motor.select(it.feature, exclude=g.motor_tried)
                    if program is None:
                        self._close(i, "blocked", note="the available controller experiments did not complete this approach")
                        continue
                    g.motor = program
                    g.motor_phase, g.motor_progress, g.motor_valid = 0, 0.0, 0
                    g.motor_feature = it.feature.copy()
                    g.motor_tried.add(program.id)
                    g.motor_dir = self.servo.choose(e)
                    baseline = [v for axis, v in g.baseline if axis == self._stick_index(g.motor_dir)]
                    g.motor_baseline = float(np.mean(baseline)) if baseline else 0.0
                    g.motor_baseline_count = len(baseline)
                    g.control_history.append(dict(head=program.head, value=program.value, mode=program.mode,
                                                  stationary=program.stationary, executed=0))
                    g.slow = 0
                    self.stats["trials"] += 1
                d = g.motor_dir if g.motor is not None else self.servo.choose(e, current=it.dir if it.hold > 0 else None, margin=0.10)
                # the ground one step ahead is known to sink the body: do not take the step
                if g.kind == "walk" and not it.sunk and it.tmap is not None and dist > 2 * self.ARRIVE_PX \
                        and (g.motor is None or g.motor_phase == 0) \
                        and not self._known_bad(it, feet + [0.0, 0.03]):
                    pred = self.servo.predict(ServoModel.DIRS[d if g.motor is None else g.motor_dir])
                    pn = np.linalg.norm(pred)
                    if pn > 0.5:
                        direction = pred / pn
                        distances = [14.0, 28.0]
                        if it.body.box is not None:
                            # Near probes can lie entirely behind the visible avatar: inspect the first visible part
                            # of the same travel ray beyond its silhouette.
                            bounds = np.asarray(it.body.box) * [it.gm.w, it.gm.h, it.gm.w, it.gm.h]
                            origin = feet * [it.gm.w, it.gm.h]
                            exits = [(bounds[k + 2 if direction[k] > 0 else k] - origin[k]) / direction[k]
                                     for k in range(2) if abs(direction[k]) > 1e-6]
                            visible = max(0.0, min(exits)) + 7.0
                            if visible <= 0.5 * it.gm.w:
                                distances.append(max(28.0, visible))
                        if any(self._known_bad(it, feet + direction * length / [it.gm.w, it.gm.h]) for length in distances):
                            self.stats["halts"] += 1
                            self._close(i, "interrupted", note="the next movement approaches a previously learned hazard; inspect another path")
                            continue
                if d != it.dir:
                    it.dir, it.hold = d, 3
                it.hold -= 1
                a[self.axis] = self._stick_index(d)
                it.arm = ARM_SERVO
                if g.motor is not None:
                    a[self.axis] = self._stick_index(g.motor_dir)   # a fixed movement command keeps the effect interpretable
                    g.motor.apply(a, g.motor_phase)
                    g.motor_phase += 1
                    it.arm = ARM_TRIAL
                it.action_owner = (g.experience_token, a.copy())
            elif g is not None and not it.body.known:
                self.stats["no_body"] += 1
                if it.body.box is None:
                    self._close(i, "lost")
            elif not self.servo.ready:
                # the map from stick to motion is still being learned: coherent wandering with pauses gives the
                # servo moving decisions (it needs the body to be known first, which the mind's first look gives)
                if it.babble_left <= 0:
                    it.babble_left = int(self.rng.integers(6, 16))
                    it.babble_dir = int(self.rng.integers(0, 8)) if self.rng.random() < 0.8 else -1
                it.babble_left -= 1
                if it.babble_dir >= 0:
                    a[self.axis] = self._stick_index(it.babble_dir)
                    it.arm = ARM_BABBLE
            # else: nothing to walk to while the mind looks: stand, so its pick is not carried across our own motion
            if it.goal is not None and it.body.known and self.servo.ready and np.any(a):
                it.goal.executed += 1
        self.step += 1
        self._film(frames[0], actions[0])
        return actions

    # -- the owner's film ------------------------------------------------------------------------------------
    def _film(self, frame: np.ndarray, action) -> None:
        if self.step % 2:
            return
        h, w = frame.shape[:2]
        if self.film is None:
            self.film = cv2.VideoWriter(str(self.film_path), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (w, h))
        im = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        it = self.inst[0]
        if it.tmap is not None:
            score, known = it.tmap
            gh, gw = score.shape
            for r, c in zip(*np.nonzero(known & (score < Traversability.BAD))):
                cv2.circle(im, (int((c + 0.5) * w / gw), int((r + 0.5) * h / gh)), 3, (0, 0, 255), -1)
        if it.body.known:
            x0, y0, x1, y1 = (it.body.box * [w, h, w, h]).astype(int)
            cv2.rectangle(im, (x0, y0), (x1, y1), (0, 200, 0) if it.body.fresh else (0, 120, 120), 1)
            fx, fy = (it.body.feet * [w, h]).astype(int)
            cv2.drawMarker(im, (fx, fy), (0, 255, 0), cv2.MARKER_CROSS, 10, 1)
            u = self._u(action)
            if np.linalg.norm(u) > 0.1 and self.servo.ready:
                v = self.servo.predict(u) * (w / self.width)
                cv2.arrowedLine(im, (fx, fy), (int(fx + 3 * v[0]), int(fy + 3 * v[1])), (0, 255, 255), 2)
        if it.objective is not None:
            ox, oy = (it.objective["point"] * [w, h]).astype(int)
            if -50 < ox < w + 50 and -50 < oy < h + 50:
                cv2.drawMarker(im, (ox, oy), (255, 0, 255), cv2.MARKER_TILTED_CROSS, 18, 2)
        if it.firm is not None:
            fx, fy = (it.firm["point"] * [w, h]).astype(int)
            if -50 < fx < w + 50 and -50 < fy < h + 50:
                cv2.drawMarker(im, (fx, fy), (255, 200, 0), cv2.MARKER_SQUARE, 10, 1)
        g = it.goal
        if g is not None:
            gx, gy = (g.point * [w, h]).astype(int)
            colour = (0, 0, 255) if g.kind == "walk" else (255, 200, 0) if g.kind == "return" else (255, 0, 255)
            if -50 < gx < w + 50 and -50 < gy < h + 50:
                cv2.circle(im, (gx, gy), max(4, int(g.sigma * w)), colour, 2)
                if it.body.known:
                    fx, fy = (it.body.feet * [w, h]).astype(int)
                    cv2.line(im, (fx, fy), (gx, gy), colour, 1)
            cv2.putText(im, f"[{g.kind}/{g.chooser}/{g.arm}] " + g.look["goal"][:48], (4, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        p = self.arms["pilot"]
        st = (f"step {self.step} servo {'ready' if self.servo.ready else 'learning'} n={self.servo.n} medium {it.medium:.2f}"
              f"{' SUNK' if it.sunk else ''} arrived {self.stats['arrived']} pilot {p['arrived']}/{p['goals']} "
              f"share {self.stats.get('pilot_share', 0.0):.2f}")
        cv2.putText(im, st, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 0), 1)
        self.film.write(im)

    # -- bookkeeping ------------------------------------------------------------------------------------------
    def summary(self) -> dict:
        return dict(**self.stats, arms=self.arms, choosers=self.choosers, servo=self.servo.summary(), normal_pace=round(self.normal_pace, 2),
                    motor=self.motor.summary(), experience=self.experience.summary(),
                    hazards_known=len(self.hazards), ground_samples=self.ground.samples,
                    traversability=None if self.trav is None else self.trav.summary(),
                    medium=[round(it.medium, 2) for it in self.inst], sunk_now=[it.sunk for it in self.inst],
                    mind=self.mind.summary() if hasattr(self.mind, "summary") else
                    dict(calls=self.mind.calls, seconds_per_call=round(self.mind.seconds / max(1, self.mind.calls), 2),
                         failures=self.mind.failures),
                    body=[it.body.summary() for it in self.inst])

    def save(self) -> None:
        self.motor.save()
        self.experience.save()
        (self.out / "navigator.json").write_text(
            json.dumps(dict(servo=self.servo.state(), normal_pace=self.normal_pace,
                            ground=dict(hist=self.ground.hist.tolist(), samples=self.ground.samples), stats=self.stats,
                            arms=self.arms, choosers=self.choosers), indent=1), encoding="utf-8")
        if self.hazards:
            np.savez(self.out / "hazards.npz", feat=np.stack([e["feat"] for e in self.hazards]),
                     cell=np.array([e["cell"] for e in self.hazards], dtype=np.int64),
                     fails=np.array([e["fails"] for e in self.hazards], dtype=np.int64))
        if self.trav is not None:
            np.savez(self.out / "traversability.npz", **self.trav.state())

    def close(self) -> None:
        self.pool.shutdown(wait=False, cancel_futures=True)
        if hasattr(self.mind, "close"):
            self.mind.close()
        if self.film is not None:
            self.film.release()
            self.film = None
        self.save()


__all__ = ["Navigator"]
