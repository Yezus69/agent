"""The body: frames in, pad out; the mind's target carried and walked to without stopping.

The mind is asked to read the screen continuously (one request in flight per instance, about once a second). Each
answer names the one visible thing to go to and its box; the body turns the box into a ground point, carries it
through the background homographies between answers, and walks to it: by the SERVO (a learned linear stick-to-
motion map, the teacher) or by the PILOT (the learned goal-conditioned policy) once its arrival rate has earned it
walks. A walk ends only at arrival, a scene cut, a lost target, or a different thing named twice in a row. Close
to a thing with a ``how``, the adapter's program for it runs (push into a door, a held jump at a painting, a button
for a menu) until the scene changes or the mind's stage advances, which the mind then judges. Reflexes cover what
needs no thought: a dialog or menu (the adapter's reflex program), a body pushing against a wall (a hop, then a
step back), a target out of view (a camera turn). Every decision exports the feet, the homography, the target and
which arm acted, so the replay can turn the body's own motion into hindsight goals for the pilot and rewards for
the critic.
"""

from __future__ import annotations

import json
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from agent.gamespec import Program
from agent.ground import BodyTrack, GroundMotion, Motion, ServoModel, VideoBodyTrack
from agent.perception import VisualHistory
from agent.replay import ARM_IDLE, ARM_PILOT, ARM_PROGRAM, ARM_REFLEX, ARM_SERVO, FLAG_BLACK, FLAG_CUT, KIND_REACH

STUCK = Program("stuck", None, 0)                     # the generic wall-push escape: a hop, then a step back


def rings(frame: np.ndarray, body_box=None, hud=None, grid=(4, 8)) -> list[dict]:
    """Candidate points for the critic: the strongest corner in each cell of a coarse grid, off the interface and the
    body, away from the picture's edge (a border point ends 'lost')."""
    h, w = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    allowed = np.full((h, w), 255, np.uint8)
    if hud is not None:
        hm = cv2.resize(hud.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        allowed[cv2.dilate(hm, np.ones((9, 9), np.uint8)) > 0] = 0
    if body_box is not None:
        x0, y0, x1, y1 = (np.asarray(body_box) * [w, h, w, h]).astype(int)
        allowed[max(0, y0 - 6):y1 + 6, max(0, x0 - 6):x1 + 6] = 0
    rows, cols = grid
    out = []
    for r in range(rows):
        for c in range(cols):
            ys, ye, xs, xe = r * h // rows, (r + 1) * h // rows, c * w // cols, (c + 1) * w // cols
            cell = allowed[ys:ye, xs:xe]
            if cell.mean() < 128:
                continue
            my, mx = (ye - ys) // 5, (xe - xs) // 5
            p = cv2.goodFeaturesToTrack(gray[ys + my:ye - my, xs + mx:xe - mx], 1, 0.02, 4, mask=cell[my:-my, mx:-mx], blockSize=5)
            x, y = (p[0, 0] + [xs + mx, ys + my]) if p is not None else ((xs + xe) / 2, (ys + ye) / 2)
            point = (float(x) / w, float(y) / h)
            if 0.05 <= point[0] <= 0.95 and point[1] >= 0.08:
                out.append(dict(point=point, cell=(r, c)))
    return out


def _appearance(rgb: np.ndarray, box: np.ndarray) -> np.ndarray | None:
    """What the thing in the box looks like: its HSV colour distribution, for telling a re-detection of it from
    a box put on something else while it is out of view."""
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = np.clip(np.rint(box * [w, h, w, h]).astype(int), 0, [w, h, w, h])
    if x1 - x0 < 3 or y1 - y0 < 3:
        return None
    hsv = cv2.cvtColor(np.ascontiguousarray(rgb[y0:y1, x0:x1]), cv2.COLOR_RGB2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [18, 4, 4], [0, 180, 0, 256, 0, 256])
    return hist / max(1.0, hist.sum())


def _alike(a, b) -> bool:
    return a is None or b is None or float(cv2.compareHist(a.astype(np.float32), b.astype(np.float32), cv2.HISTCMP_CORREL)) >= 0.4


def _same_words(a: str, b: str) -> bool:
    """The mind's words for one thing vary a little between answers; the thing is the same when most words agree."""
    wa, wb = set(a.lower().split()), set(b.lower().split())
    return bool(wa and wb) and len(wa & wb) / len(wa | wb) >= 0.5


class _Goal:
    def __init__(self, point, step: int, template, *, target: dict | None, arm: str, chooser: str) -> None:
        self.point = np.asarray(point, dtype=np.float64)      # normalised, in the CURRENT frame
        self.origin = self.point.copy()
        self.target = target           # the mind's thing this walk is for (None: the critic's exploration)
        self.kind = "walk"             # walk | enter (the program for the thing runs)
        self.arm = arm                 # servo | pilot: who steers
        self.chooser = chooser         # mind | critic: who named it
        self.born = step
        self.entered = -1              # the step the program began
        self.sigma = 0.01              # how far the carried point may be off (normalised)
        self.template = template       # small gray patch at the working width, or None
        self.measured = 0
        self.min_dist = np.inf
        self.novelty = 0.0             # intrinsic reward gathered on the way (the replay's per-row novelty)
        self.novel = 0                 # places founded on the way: the chooser's success
        self.handed_off = False        # the pilot stalled and the servo took over
        self.chunk = None              # the pilot's current chunk and cursor
        self.chunk_i = 0
        self.pilot_steps = 0
        self.pilot_idle = 0
        self.pilot_actions: list = []
        self.escapes = 0
        self.leg = 0                   # a thing approached from behind: 0 beside it, 1 behind it, 2 engaging it

    @property
    def text(self) -> str:
        return "" if self.target is None else self.target["text"]

    @property
    def how(self) -> str:
        return "none" if self.target is None else self.target["how"]


class _Inst:
    def __init__(self, width: int) -> None:
        self.gm = GroundMotion(width)
        self.body = BodyTrack(width)
        self.video = None
        self.video_started = None
        self.video_result = None
        self.video_disagreement = None  # (first disputed step, consecutive independent disagreements)
        self.frame = None
        self.small = None
        self.feature = None
        self.hist: deque[Motion] = deque(maxlen=400)
        self.history = VisualHistory(capacity=192)
        self.goal: _Goal | None = None
        self.target: dict | None = None  # dict(text, point, sigma, how, seen, stage): the mind's thing, carried
        self.other = None               # (text, point, how, stage, count): a claim that disagrees with the carried thing
        self.see = None                 # (future, step): the request in flight
        self.see_step = -10**9
        self.sees_null = 0              # consecutive answers without a box
        self.body_missing = 0           # consecutive answers without a body
        self.achieved: list[str] = []   # judged progress, in order (the mind's memory; never persisted)
        self.recent: deque[str] = deque(maxlen=4)
        self.stages: deque[int] = deque(maxlen=3)
        self.stage = 1
        self.situation = "ground"
        self.situation_step = -10**9
        self.message = ""
        self.judging = None             # (future, key, text, how, stage, event_step, after_step)
        self.pending = None             # a progress verdict awaiting the mind's own confirmation from the new screen
        self.transition = None          # (text, how, stage, event_step): a crossing awaiting a visible frame
        self.last_attempt = None        # (text, how, stage, step ended): the last program that ran
        self.last_black = -10**9
        self.last_cut = -10**9
        self.last_visible_step = -1     # the last frame that was neither black nor cut: where a crossing's event lands
        self.was_black = False
        self.stable_after_black = 0
        self.last_visible = None
        self.pending_motion: list = []  # (step, stick, velocity): servo samples awaiting identity confirmation
        self.still_for = 0
        self.stuck = 0                  # decisions pushing against a still picture without moving
        self.program: list = []         # queued reflex decisions: (direction or None, press)
        self.swing = 0                  # decisions since a camera press: the carry is not a homography
        self.body_unknown_for = 0       # consecutive decisions without a known body
        self.pressed = {}               # situation -> press programs run for it without the situation changing
        self.shore = None               # dict(point, sigma): where the body last stood before going into water
        self.pressed_since = {}         # situation -> the step it stopped being believed
        self.scan_presses = 0
        self.scan_at = -10**9           # the step of the last camera turn: an answer about an earlier frame is stale
        self.answered_at = -10**9       # the frame step of the last answer that was not stale
        self.unknown_for = 0            # decisions the body has been unknown with a walk under way
        self.dir: int | None = None
        self.hold = 0
        self.last_stick = 0
        self.arm = ARM_IDLE
        self.last_arm = ARM_IDLE
        self.credit_goal = None
        self.closed: list = []
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="see")


class Navigator:
    """Frames in, pad out; the mind read continuously; the pilot given walks as it earns them."""

    ARRIVE_PX = 10.0           # at the working width
    NEAR_PX = 45.0
    ENTER_PX = 60.0            # a thing this close is walked into by its program
    SEE_GAP = 5                # decisions between two requests to the mind for one instance
    STALE = 40                 # decisions a target out of view is carried before it is given up
    STUCK_AFTER = 10           # decisions pushing against a still picture before the escape
    ENTER_STEPS = 200          # decisions a program may run before it counts as not entered
    GOAL_CAP = 600             # decisions a walk may last
    PRESS_STEPS = 12
    JUDGE_EVERY = 80           # decisions between judgements of a running program the adapter marks as judged
    SWING = 4                  # decisions after a camera press whose motion is an orbit, not a homography
    COMMIT = 2                 # decisions executed from a pilot chunk before re-querying
    PILOT_FLOOR = 0.1          # the pilot's minimum share of walks once it is ready
    CRITIC_TEMPERATURE = 0.05
    CRITIC_EXPLORE = 0.15

    def __init__(self, spec, n: int, mind, out: Path, *, log=print, seed: int = 0, width: int = 320,
                 workers: int = 2, eyes=None, device=None, pilot=None, critic=None) -> None:
        self.spec, self.space, self.N, self.mind, self.log = spec, spec.actions, int(n), mind, log
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.width = int(width)
        self.rng = np.random.default_rng(seed)
        self.axis = self.space.axis
        self.vectors = np.asarray(self.space.axis_vectors(), dtype=np.float64)
        self.vectors /= max(1e-6, np.linalg.norm(self.vectors, axis=1).max())
        self.heads = {h.name: k for k, h in enumerate(self.space.heads)}
        self.buttons = [k for k, h in enumerate(self.space.heads) if k != self.axis and h.size == 2]
        self.camera_head = next((k for k, h in enumerate(self.space.heads) if k != self.axis and h.size > 2), None)
        self.turns = (1, 2) if self.camera_head is not None else ()   # the two values of the camera head that turn the view
        self.servo = ServoModel()                              # one body, one map: shared by every instance
        self.pilot = pilot                                     # PilotActor or None
        self.critic = critic                                   # CriticActor or None
        self.eyes = eyes
        self.inst = [_Inst(self.width) for _ in range(self.N)]
        if eyes is not None and spec.body != "none":
            try:
                video = VideoBodyTrack(eyes.device)
                for i, it in enumerate(self.inst):
                    it.video = video if i == 0 else VideoBodyTrack(eyes.device, shared=video)
            except (OSError, ImportError) as exc:
                self.log(f"navigator: video body tracking unavailable: {exc}")
        for it in self.inst:
            if spec.body == "none":
                it.body.look(None, None)                       # a view through the body's eyes: the feet are fixed
        self.pool = ThreadPoolExecutor(max_workers=max(1, int(workers)), thread_name_prefix="judge")
        self.step = 0
        self.stats = dict(sees=0, goals=0, arrived=0, transition=0, not_entered=0, lost=0, timeout=0, cut=0, superseded=0,
                          escapes=0, presses=0, scans=0, no_body=0)
        self.arms = {"servo": dict(goals=0, arrived=0), "pilot": dict(goals=0, arrived=0, handed_off=0)}
        # per program: who ran it and how often the scene changed; the pilot competes once anyone has succeeded
        self.program_arms = {p.name: {"servo": dict(goals=0, entered=0), "pilot": dict(goals=0, entered=0)} for p in spec.programs}
        self.choosers = {"mind": dict(goals=0, novel=0), "critic": dict(goals=0, novel=0), "teacher": dict(goals=0, novel=0)}
        self.on_judged = None                                  # callable(i, key, judgement, previous, at=, kind=, pin=, after=)
        self.on_relocalized = None                             # callable(i, first disputed step)
        self.on_teacher = None                                 # callable(i, at, point): where the mind pointed, in frame at
        self.seen_before = None                                # callable(i, step, before) -> it stood in that place before the crossing
        self.film = None
        self.film_path = self.out / "play.mp4"
        self.log_path = self.out / "goals.jsonl"
        state = self.out / "navigator.json"
        if state.exists():
            s = json.loads(state.read_text(encoding="utf-8"))
            self.servo.load(s["servo"])
            self.stats.update(s.get("stats", {}))
            for k, v in s.get("arms", {}).items():
                self.arms.setdefault(k, {}).update(v)
            for k, v in s.get("program_arms", {}).items():
                if k in self.program_arms:
                    self.program_arms[k].update(v)
            for k, v in s.get("choosers", {}).items():
                self.choosers.setdefault(k, {}).update(v)
            self.log(f"navigator: resumed servo ({self.servo.n} samples)")

    # -- helpers --------------------------------------------------------------------------------------------
    def _u(self, action) -> np.ndarray:
        return self.vectors[int(action[self.axis])]

    def _stick_index(self, d: int, slow: bool = False) -> int:
        """The axis value closest to ServoModel.DIRS[d] at full magnitude (or the smallest that moves)."""
        target = ServoModel.DIRS[d % 8]
        norms = np.linalg.norm(self.vectors, axis=1)
        cos = (self.vectors @ target) / (norms + 1e-9)
        moving = norms > 1e-6
        band = norms <= 1.2 * norms[moving].min() if slow else norms >= 0.9 * norms.max()
        cos[~(moving & band)] = -2
        return int(np.argmax(cos))

    def _template(self, gray: np.ndarray, point) -> np.ndarray | None:
        h, w = gray.shape
        x, y = int(round(point[0] * w)), int(round(point[1] * h))
        r = 10
        if x - r < 0 or y - r < 0 or x + r >= w or y + r >= h:
            return None
        t = gray[y - r:y + r + 1, x - r:x + r + 1]
        return t.copy() if t.std() >= 6 else None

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
        error_px = 0.25 + displacement * (0.15 + max(0.0, 0.8 - motion.ratio))
        return q, float(np.hypot(sigma * stretch, error_px / scale[0]))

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
        return None if peak - float(alternatives.max()) < 0.05 else loc

    def _measure(self, gray: np.ndarray, g: _Goal) -> None:
        """Look for the destination's own template near where it was carried to."""
        if g.template is None or not (0.0 <= g.point[0] <= 1.0 and 0.0 <= g.point[1] <= 1.0):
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
        g.point = np.array([(x0 + loc[0] + r) / w, (y0 + loc[1] + r) / h])
        g.sigma = 0.01
        g.measured += 1

    def memory(self, i: int) -> dict:
        """What the mind is told it has done: judged progress, the last outcomes, the thing being walked to."""
        it = self.inst[i]
        return dict(achieved=list(it.achieved), recent=list(it.recent),
                    target=None if it.target is None else it.target["text"])

    def _stale(self) -> int:
        """Decisions a target may go unseen: three of the mind's round trips, at least STALE."""
        return max(self.STALE, int(30 * getattr(self.mind, "rtt", 0.0)))

    # -- the mind's answers ----------------------------------------------------------------------------------
    def _request_see(self, i: int, frame: np.ndarray) -> None:
        it = self.inst[i]
        if it.see is not None or self.step - it.see_step < self.SEE_GAP or getattr(self.mind, "see", None) is None:
            return
        it.see = (it.executor.submit(self.mind.see, np.ascontiguousarray(frame).copy(), self.memory(i)), self.step)
        it.see_step = self.step

    def _poll_see(self, i: int, hud) -> None:
        it = self.inst[i]
        if it.see is None or not it.see[0].done():
            return
        fut, at = it.see
        it.see = None
        self.stats["sees"] += 1
        try:
            res = fut.result()
        except Exception as exc:  # noqa: BLE001
            res = None
            self.log(f"nav {i}: see failed: {exc!r}")
        if res is None:
            return
        later = it.history.since(at, self.step)      # None: a cut since the frame the mind saw
        self._accept_body(i, res.get("body"), at, later, res["situation"])
        claimed = int(res["stage"])
        ahead = len(it.achieved) + 1                   # the step after the confirmed ones: the furthest a thing can belong to
        if it.pressed_since.get(res["situation"], -10**9) > self.step - 200:
            res = dict(res, situation="ground")        # a claimed menu or dialog that did not answer to presses: not believed for a while
        if res["situation"] != it.situation:
            it.pressed.pop(it.situation, None)
            if res["situation"] == "swimming" and it.situation == "ground" and it.body.known:
                # going into water is a setback the critic learns from, and the bank it came from is the way out
                it.shore = dict(point=it.body.feet.copy(), sigma=0.02)
                if self.on_judged is not None:
                    self.on_judged(i, f"body:{i}:water", dict(name="went into water", kind="setback", valence=-0.5, respawn=False),
                                   False, at=max(0, self.step - 10), kind=KIND_REACH)
                self.stats["water"] = self.stats.get("water", 0) + 1
            elif res["situation"] == "ground":
                it.shore = None
        it.situation, it.situation_step, it.message = res["situation"], self.step, res.get("message", "")
        if it.message and it.still_for >= 2 and (it.goal is not None and it.goal.kind == "enter" or it.situation == "dialog"):
            note = f"a message: {it.message[:120]}"
            if not it.recent or it.recent[-1] != note:
                it.recent.append(note)
        if it.pending is not None:
            self._confirm(i, claimed)
        it.stages.append(min(claimed, ahead))
        if len(it.stages) == 3 and len(set(it.stages)) == 1 and it.stages[0] != it.stage:
            advanced = it.stages[0] > it.stage
            it.stage = it.stages[0]
            if advanced and later is not None:
                self._advanced(i)                     # the mind sees the next step done: a crossing without a cut
        if later is None:
            return
        text, box = res.get("target") or "", res.get("box")
        if at < it.scan_at:
            return                                     # the view was turned since that frame: it says nothing about this one
        it.answered_at = at
        if claimed > ahead and box is not None:
            box = None                                 # a thing of a step not yet reached: the mind is ahead of the game
            self.stats["ahead"] = self.stats.get("ahead", 0) + 1
        if box is not None:
            box = np.asarray(box, dtype=float)
            # the ground under the thing: the bottom of its box; its middle when the bottom is cut off
            point = np.array([(box[0] + box[2]) / 2, box[3] if box[3] < 0.98 else (box[1] + box[3]) / 2])
            if self._vetoed(it, box, hud):
                box = None                             # the interface or the body itself is never a thing to go to
            elif self.on_teacher is not None:
                self.on_teacher(i, at, point.copy())   # a label for the critic's teacher head, in the frame it saw
            source = it.history.get(at)
            look = None if source is None or box is None else _appearance(source.rgb, box)
            sigma = 0.01
            for obs in later:
                point, sigma = self._transport(point, sigma, obs.motion, (it.gm.w, it.gm.h))
        if box is None:
            it.sees_null += 1
            it.other = None
            t = it.target
            inside = t is not None and 0.0 <= t["point"][0] <= 1.0 and 0.0 <= t["point"][1] <= 1.0
            near = inside and it.body.known and np.linalg.norm((t["point"] - it.body.feet) * [it.gm.w, it.gm.h]) < self.ENTER_PX
            if t is not None and not near and (not inside or not _same_words(t["text"], text)) and self.step - t["seen"] > self._stale():
                self._drop_target(i, "the mind no longer sees it")
            return
        it.sees_null = 0
        t = it.target
        scale = np.array([it.gm.w, it.gm.h])
        near = lambda p, q, tol: np.linalg.norm((np.asarray(p) - np.asarray(q)) * scale) < tol  # noqa: E731
        # the same thing again: where it was carried to (or near), of a comparable size, and looking alike
        same_thing = (t is not None and _alike(look, t.get("hist"))
                      and (t.get("size") is None or 0.4 <= (box[3] - box[1]) / max(1e-3, t["size"][1]) <= 2.5))
        if same_thing and near(point, t["point"], min(1.5 * self.ENTER_PX, max(self.ENTER_PX, 2 * t["sigma"] * it.gm.w))):
            t.update(text=text, point=point, sigma=sigma, how=res["how"], seen=self.step, stage=int(res["stage"]),
                     size=box[2:] - box[:2], facing=res.get("facing", "none"), hist=look)
            it.other = None
            return
        # a claim elsewhere: a mind answering about a thing out of view often boxes something else, so a claim
        # replaces the carried thing only when repeated in the same place (three answers; two once the thing has
        # gone unseen for a while or its carry is uncertain) or when there is nothing carried at all
        count = 1 + (it.other[4] if it.other is not None and near(point, it.other[1], self.ENTER_PX) else 0)
        it.other = (text, point, res["how"], int(res["stage"]), count)
        stale = t is None or self.step - t["seen"] > self._stale() or t["sigma"] * it.gm.w > self.NEAR_PX
        if t is None or count >= (2 if stale else 3):
            it.other = None
            it.target = dict(text=text, point=point, sigma=sigma, how=res["how"], seen=self.step, stage=int(res["stage"]),
                             size=box[2:] - box[:2], facing=res.get("facing", "none"), hist=look)
            self.log(f"nav {i}: target '{text}' ({res['how']}, step {res['stage']}) at {np.round(point, 2).tolist()}")
        elif same_thing and _same_words(t["text"], text):
            t["seen"] = self.step                     # the same thing, claimed elsewhere: not lost, not moved yet

    def _vetoed(self, it: _Inst, box: np.ndarray, hud) -> bool:
        """A box mostly on the interface (pixels that never move) or on the body is not a place in the world."""
        if it.body.known and not it.body.fixed:
            b = it.body.box
            cx, cy = (box[:2] + box[2:]) / 2
            bh = b[3] - b[1]
            if b[0] - 0.5 * (b[2] - b[0]) <= cx <= b[2] + 0.5 * (b[2] - b[0]) and b[1] - 0.25 * bh <= cy <= b[3] + 0.5 * bh:
                return True
        fixed = it.gm.fixed_mask
        if hud is not None or fixed.any():
            hh, ww = (hud.shape if hud is not None else fixed.shape)
            m = np.zeros((hh, ww), bool)
            if hud is not None:
                m |= hud.astype(bool)
            if fixed.any():
                m |= cv2.resize(fixed.astype(np.uint8), (ww, hh), interpolation=cv2.INTER_NEAREST) > 0
            x0, y0, x1, y1 = np.rint(box * [ww, hh, ww, hh]).astype(int)
            patch = m[max(0, y0):min(hh, y1 + 1), max(0, x0):min(ww, x1 + 1)]
            return bool(patch.size and patch.mean() > 0.5)
        return False

    def _drop_target(self, i: int, why: str) -> None:
        it = self.inst[i]
        if it.goal is not None and it.goal.target is it.target:
            self._close(i, "lost" if it.goal.kind == "walk" else "not_entered", note=why)
        it.target = None

    def _accept_body(self, i: int, box, at: int, later, situation: str) -> None:
        """The mind's body box belongs to the frame it saw: confirm the tracker there (and the servo samples it
        vouches for), or seed a new identity in that frame and replay it to the present."""
        it = self.inst[i]
        source = it.history.get(at)
        if source is None or later is None or self.spec.body == "none":
            return
        box = None if box is None else np.asarray(box, dtype=float)
        if box is None:
            it.body_missing += 1
            return
        it.body_missing = 0
        feet = np.array([(box[0] + box[2]) / 2, min(1.0, box[3])])
        scale = np.array([it.gm.w, it.gm.h])
        agree = False
        if source.known and not source.fixed:
            size = (box[2:] - box[:2]) * scale
            old = (source.box[2:] - source.box[:2]) * scale
            agree = np.linalg.norm((feet - source.feet) * scale) <= max(8.0, 0.6 * min(np.linalg.norm(size), np.linalg.norm(old)))
        if agree:
            for step, u, v in it.pending_motion:
                if step <= at:
                    self.servo.update(u, v)
                    if step == at and situation == "ground":
                        self.servo.update_reference(u, v)
        it.pending_motion = [s for s in it.pending_motion if s[0] > at] if agree else []
        key = "track_confirmed" if agree else "track_reseeded"
        self.stats[key] = self.stats.get(key, 0) + 1
        if it.video_started is not None and at >= it.video_started and source.known:
            if agree:
                it.video_disagreement = None
                return
            first, count = it.video_disagreement or (at, 0)
            it.video_disagreement = (first, count + 1)
            if count < 1:
                return                                          # one disagreement is the mind's error as often as ours
            it.video.reset()
            it.video_started = it.video_result = it.video_disagreement = None
            if self.on_relocalized is not None:
                self.on_relocalized(i, first)
            if it.goal is not None:
                it.goal.chunk = None
        it.body.look(box, feet, source.rgb)
        it.body.since_measured = 0
        it.body.prev = source.gray.copy()
        it.history.retrack(at, it.body)
        for obs in later:
            it.body.step(obs.rgb, obs.gray, obs.motion)
            it.history.retrack(obs.step, it.body)
        if it.video is not None and it.body.known and it.body.fresh and it.frame is not None:
            try:
                reading = it.video.seed(it.frame, it.body.box, self.step)
                it.video_started = self.step
                self._video_measurement(it, reading)
                it.history.retrack(self.step, it.body)
            except Exception as exc:  # noqa: BLE001
                it.video.reset()
                it.video_started = it.video_result = None
                self.log(f"nav {i}: video identity initialization failed: {exc}")

    @staticmethod
    def _video_measurement(it: _Inst, reading: dict) -> None:
        """Install the video tracker's current body geometry. A mask cut off by the picture's bottom edge (the camera
        close behind the body at a wall or a door) is a body whose feet are just below the edge, not a lost one."""
        it.video_result = {k: reading[k] for k in ("box", "feet", "clipped", "score", "step")}
        if reading["box"] is None:
            it.body.lose()
            return
        it.body.box = np.asarray(reading["box"], dtype=float)
        it.body.feet = (np.asarray(reading["feet"], dtype=float) if reading["feet"] is not None
                        else np.array([(it.body.box[0] + it.body.box[2]) / 2, 1.0]))
        it.body.fixed = False
        it.body.age = it.body.since_measured = 0
        it.body.measured += 1
        it.body.measured_centre = (it.body.box[:2] + it.body.box[2:]) / 2
        it.body.prev = it.gm.prev.copy()

    # -- outcomes and judgements ----------------------------------------------------------------------------
    def _close(self, i: int, outcome: str, note: str = "") -> None:
        it = self.inst[i]
        g = it.goal
        if g is None:
            return
        self.stats[outcome] = self.stats.get(outcome, 0) + 1
        started = "pilot" if g.arm == "pilot" or g.handed_off else "servo"
        if g.kind == "enter" and g.how in self.program_arms:
            self.program_arms[g.how][g.arm]["goals"] += 1
            self.program_arms[g.how][g.arm]["entered"] += int(outcome == "transition")
        else:
            self.arms[started]["goals"] += 1
            self.arms[started]["arrived"] += int(outcome in ("arrived", "transition") and not g.handed_off)
        if outcome != "superseded":                             # a walk cut short by a new target proves nothing
            it.closed.append(g)                                 # tallied in credit(), with this frame's novelty in
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(dict(step=self.step, inst=i, outcome=outcome, kind=g.kind, how=g.how, arm=started,
                                    handed_off=g.handed_off, chooser=g.chooser, novelty=round(g.novelty, 2), novel=g.novel,
                                    pilot_steps=g.pilot_steps, pilot_idle=g.pilot_idle, pilot_actions=g.pilot_actions,
                                    decisions=self.step - g.born, objective=g.text, stage=0 if g.target is None else g.target["stage"],
                                    origin=np.round(g.origin, 3).tolist(), final=np.round(g.point, 3).tolist(),
                                    min_dist_px=round(float(g.min_dist), 1), measured=g.measured, escapes=g.escapes,
                                    sigma=round(g.sigma, 3), note=note)) + "\n")
        self.log(f"nav {i}: {outcome} after {self.step - g.born} decisions [{g.kind}/{g.chooser}/{g.arm}]: '{g.text or 'exploration'}' "
                 f"(min {g.min_dist:.0f}px, measured {g.measured}x, novelty {g.novelty:.1f}/{g.novel})" + (f" - {note}" if note else ""))
        if g.target is not None:
            secs = (self.step - g.born) / 10
            if outcome == "transition":
                it.last_attempt = (g.text, g.how, g.target["stage"], self.step)
            elif outcome == "not_entered":
                it.recent.append(f"{g.how} '{g.text}' for {secs:.0f} s did not change the scene")
                it.target = None                                # else the next answer rebuilds the same failure at once
            elif outcome == "arrived":
                it.recent.append(f"reached '{g.text}'")
                it.target = None
            elif outcome in ("timeout", "lost"):
                it.recent.append(f"could not reach '{g.text}' ({note or outcome})")
                it.target = None
        it.goal = None
        it.dir = None
        if self.pilot is not None:
            self.pilot.reset(i)

    def _advanced(self, i: int) -> None:
        """The mind reports the mission a step further while or just after a program ran, with no cut: an interior
        door, a room reached. The program's thing is the crossing; the mind judges the before and after."""
        it = self.inst[i]
        if it.transition is not None or it.pending is not None or it.judging is not None:
            return                                    # a crossing is already being judged or confirmed
        g = it.goal
        if g is not None and g.kind == "enter":
            self._close(i, "transition", note="the mind sees the next mission step; judged without a cut")
        if it.last_attempt is None or self.step - it.last_attempt[3] > 60:
            return
        text, how, stage, _ = it.last_attempt
        end = it.last_cut if self.step - it.last_cut <= 60 else self.step - 10       # the frames before the cut, if one
        before = [it.history.get(s).rgb for s in range(end - 10, end, 4) if it.history.get(s) is not None]
        self._judge_transition(i, text, how, stage, end - 1, before, self.step)

    def _judge_transition(self, i: int, text: str, how: str, stage: int, event_step: int, before=None, after_step=None,
                          act: bool = False) -> None:
        """A scene change completed (or, ``act``, a judged program has run another while): the mind decides whether
        it was progress, off the fast loop."""
        it = self.inst[i]
        judge = getattr(self.mind, "judge", None)
        if judge is None or it.judging is not None or it.small is None:
            return
        if before is None:
            before = [it.history.get(s).rgb for s in range(it.last_black - 9, it.last_black, 3) if it.history.get(s) is not None]
            if not before and it.last_visible is not None:
                before = [it.last_visible]
        if not before:
            return
        context = f"{how} '{text}' for mission step {stage}" if text else "walking"
        if act:
            context += (f", under way for {(self.step - event_step) / 10:.0f} s: approaching or touching it is not progress;"
                        " only an effect on it counts (thrown, defeated, opened, taken, triggered), or harm to the character")
        key = f"{'act' if act else 'cut'}:{self.step}:{i}"
        fut = self.pool.submit(judge, key, [b.copy() for b in before], it.small.copy(), context, None, self.memory(i))
        it.judging = (fut, key, text, how, stage, event_step, self.step if after_step is None else after_step)

    def _poll_judgement(self, i: int) -> None:
        it = self.inst[i]
        if it.judging is None or not it.judging[0].done():
            return
        fut, key, text, how, stage, event_step, after_step = it.judging
        it.judging = None
        try:
            res = fut.result()
        except Exception as exc:  # noqa: BLE001
            res = None
            self.log(f"nav {i}: judgement failed: {exc!r}")
        if res is None:
            return
        program = self.spec.program(how)
        kind = KIND_REACH if program is None else 1 + self.spec.programs.index(program)
        if (key.startswith("cut:") and program is None and self.seen_before is not None and self.seen_before(i, after_step, event_step)
                and res["kind"] != "setback"):
            # a load with nothing entered that puts the body back where it has been: a respawn, whatever the pictures say
            res = dict(res, kind="setback", valence=-0.5, respawn=True, name="put back where it had been")
        self.stats[f"judged_{res['kind']}"] = self.stats.get(f"judged_{res['kind']}", 0) + 1
        if key.startswith("act:"):
            # an effect while the program runs: a reward where it happened, and a word to the mind; no mission step
            if res["kind"] != "neutral":
                res = dict(res, valence=max(-0.5, min(0.5, res["valence"])))
                if self.on_judged is not None:
                    self.on_judged(i, key, res, False, at=event_step, kind=kind, pin=f"step {stage} {how} act", after=after_step)
                it.recent.append(f"{how} '{text}': {res['kind']}, {res['name']}")
            return
        if res["kind"] == "progress":
            # a verdict from the before/after pictures is a claim: it becomes memory and reward only once the mind,
            # reading the new screen without being told, reports the mission a step further (twice)
            it.pending = dict(key=key, res=res, text=text, how=how, stage=stage, at=event_step, kind=kind, after=after_step,
                              yes=0, no=0)
            return
        if self.on_judged is not None:
            self.on_judged(i, key, res, True, at=event_step, kind=kind, pin=f"step {stage} {how}", after=after_step)
        if res["kind"] == "setback":
            it.recent.append(f"after {how} '{text}': setback, {res['name']}" if text else f"setback: {res['name']}")
        elif text:
            it.recent.append(f"{how} '{text}': the view changed but it was {res['name'] or 'nothing new'}")

    def _confirm(self, i: int, stage_seen: int) -> None:
        it = self.inst[i]
        p = it.pending
        if stage_seen > p["stage"]:
            p["yes"] += 1
        else:
            p["no"] += 1
        if p["yes"] < 2 and p["no"] < 3:
            return
        it.pending = None
        text, how, stage, res = p["text"], p["how"], p["stage"], p["res"]
        if p["yes"] >= 2:
            if self.on_judged is not None:
                self.on_judged(i, p["key"], res, True, at=p["at"], kind=p["kind"], pin=f"step {stage} {how}", after=p["after"])
            it.achieved.append(f"step {stage}: {res['name']}" + (f" (by {how} '{text}')" if text else ""))
            it.recent.append(f"{how} '{text}': progress, {res['name']}" if text else f"progress: {res['name']}")
            it.stage = max(it.stage, stage + 1)
            it.stages.clear()
            self.stats["confirmed"] = self.stats.get("confirmed", 0) + 1
        else:
            it.recent.append(f"after {how} '{text}' the view changed, but step {stage} was not done")
            self.stats["refuted"] = self.stats.get("refuted", 0) + 1
        self.log(f"nav {i}: progress '{res['name']}' {'confirmed' if p['yes'] >= 2 else 'refuted'} by the mind's own reading")

    # -- the loop ------------------------------------------------------------------------------------------
    def observe(self, frames: np.ndarray, feats=None, acted=None, flags=None, hud=None) -> None:
        """After every fleet step: carry every belief through the motion the executed action produced."""
        video_instances = [i for i, it in enumerate(self.inst) if it.video is not None and it.video.session is not None
                           and not (flags is not None and flags[i] & (FLAG_CUT | FLAG_BLACK))]
        if len(video_instances) > 1:
            try:
                VideoBodyTrack.prepare_batch([self.inst[i].video for i in video_instances],
                                             [frames[i] for i in video_instances], self.step)
            except Exception as exc:  # noqa: BLE001
                self.log(f"navigator: batched video encoder unavailable; using individual frames: {exc!r}")
        for i in range(self.N):
            it = self.inst[i]
            if feats is not None:
                it.feature = np.asarray(feats[i], dtype=np.float32).copy()
            cut = flags is not None and bool(flags[i] & (FLAG_CUT | FLAG_BLACK))
            black = flags is not None and bool(flags[i] & FLAG_BLACK)
            if black:
                it.last_black = self.step                     # a load: the only cut that is a scene change
                it.stable_after_black = 0
                if not it.was_black and it.goal is None:
                    recent = it.last_attempt is not None and self.step - it.last_attempt[3] < 20
                    text, how, stage = it.last_attempt[:3] if recent else ("", "none", it.stage)
                    it.transition = (text, how, stage, it.last_visible_step)
            elif not cut:
                it.stable_after_black += 1
            it.was_black = black
            if cut:
                it.gm.reset()
                if self.spec.body != "none":
                    it.body.lose()
                if it.video is not None:
                    it.video.reset()
                    it.video_started = it.video_result = it.video_disagreement = None
                it.pending_motion.clear()
                it.target = it.other = None
                it.program = []
            previous_feet = it.body.feet.copy() if it.body.known and it.body.fresh else None
            exclude = [it.body.box] if it.body.known and not it.body.fixed else ()
            m = it.gm.step(frames[i], exclude=exclude, hud=hud)
            it.small = cv2.resize(frames[i], (it.gm.w, it.gm.h), interpolation=cv2.INTER_AREA)
            it.frame = np.ascontiguousarray(frames[i]).copy()
            if it.transition is not None and not black and not cut and it.stable_after_black >= 12 and it.judging is None:
                text, how, stage, event_step = it.transition
                it.transition = None
                it.see_step = self.step - self.SEE_GAP
                self._judge_transition(i, text, how, stage, event_step, after_step=self.step - 2)
            if not black and not cut:
                it.last_visible = it.small.copy()
                it.last_visible_step = self.step
            if cut:
                m.cut = True
                it.last_cut = self.step
            if it.video is not None and it.video.session is not None and not cut:
                try:
                    self._video_measurement(it, it.video.track(it.frame, self.step))
                except Exception as exc:  # noqa: BLE001
                    it.video.reset()
                    it.video_started = it.video_result = None
                    it.body.lose()
                    self.log(f"nav {i}: video identity lost after inference failure: {exc}")
            else:
                it.body.step(it.small, it.gm.prev, m)
            it.hist.append(m)
            it.history.append(self.step, it.small, it.gm.prev, m, it.body)
            it.pending_motion = [s for s in it.pending_motion if it.history.get(s[0]) is not None]
            it.still_for = it.still_for + 1 if (m.still and not m.cut) else 0
            it.swing = max(0, it.swing - 1)
            u = self._u(acted[i]) if acted is not None else np.zeros(2)
            it.last_stick = int(acted[i][self.axis]) if acted is not None else 0
            buttons = acted is not None and any(int(acted[i][k]) for k in range(self.space.n_heads) if k != self.axis)
            if acted is not None and self.camera_head is not None and int(acted[i][self.camera_head]) != 0:
                it.swing = self.SWING
            pushing = np.linalg.norm(u) > 0.3
            screen_move = (np.linalg.norm((it.body.feet - previous_feet) * [it.gm.w, it.gm.h])
                           if previous_feet is not None and it.body.known and it.body.fresh else np.inf)
            # the wall-push signature: the stick held, the picture still, the body not moving on the screen
            it.stuck = it.stuck + 1 if (pushing and m.still and screen_move < 2.0 and it.situation in ("ground", "air")) else 0
            velocity = m.relative_velocity(previous_feet, it.body.feet) if previous_feet is not None and it.body.known and it.body.fresh else None
            if velocity is not None and pushing and not buttons and m.ratio >= 0.5 and it.situation == "ground" and it.swing == 0:
                v = velocity * [it.gm.w, it.gm.h]
                sure = it.video_result is not None and it.video_result["step"] == self.step and (it.video_result["score"] or 0) > 0
                if sure:
                    self.servo.update(u, v)                    # a confident video identity vouches for the sample now
                    self.servo.update_reference(u, v)
                elif len(it.pending_motion) < it.history.capacity:
                    it.pending_motion.append((self.step, u.copy(), v.copy()))
            t = it.target
            if t is not None:
                t["point"], t["sigma"] = self._transport(t["point"], t["sigma"], m, (it.gm.w, it.gm.h))
            if it.shore is not None:
                it.shore["point"], it.shore["sigma"] = self._transport(it.shore["point"], it.shore["sigma"], m, (it.gm.w, it.gm.h))
                if m.cut or not np.isfinite(it.shore["sigma"]):
                    it.shore = None
            if it.other is not None:
                it.other = (it.other[0], self._transport(it.other[1], 0.01, m, (it.gm.w, it.gm.h))[0], *it.other[2:])
            g = it.goal
            if g is None:
                continue
            if m.cut:
                if self.step - it.last_black <= 12:
                    self._close(i, "transition", note="the scene loaded; the mind judges what it led to")
                    recent = it.last_attempt is not None and self.step - it.last_attempt[3] < 20
                    text, how, stage = it.last_attempt[:3] if recent else ("", "none", it.stage)
                    it.transition = (text, how, stage, it.last_visible_step)
                else:
                    self._close(i, "cut", note="a camera cut; the mind re-detects the thing")
                continue
            if g.target is not None and g.target is t:
                g.point, g.sigma = t["point"].copy(), t["sigma"]  # the mind's re-detections refresh the walk
            else:
                g.point, g.sigma = self._transport(g.point, g.sigma, m, (it.gm.w, it.gm.h))
                self._measure(it.gm.prev, g)

    def replay_rows(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """What the replay stores for the current frames: feet (N,2), homography (N,3,3), objective (N,2), arm (N,).
        The decisions after a camera press get no homography: an orbit around the body is not one, and a hindsight
        goal must not be carried through it."""
        feet = np.full((self.N, 2), np.nan, dtype=np.float32)
        H = np.full((self.N, 3, 3), np.nan, dtype=np.float32)
        objective = np.full((self.N, 2), np.nan, dtype=np.float32)
        arm = np.zeros(self.N, dtype=np.int8)
        for i, it in enumerate(self.inst):
            if it.body.known and it.body.feet is not None:
                feet[i] = it.body.feet
            m = it.gm.last
            if m.ok and not m.failed and m.ratio >= GroundMotion.MIN_RATIO and it.swing == 0:
                H[i] = m.H
            if it.target is not None:
                objective[i] = it.target["point"]
            arm[i] = it.arm
        return feet, H, objective, arm

    def credit(self, novelty: np.ndarray) -> None:
        """The replay's intrinsic reward of the rows just written, credited to the walk each frame was made under;
        then the walks closed this decision are tallied for their chooser."""
        for i, it in enumerate(self.inst):
            g = it.credit_goal
            if g is not None and it.last_arm != ARM_REFLEX:
                g.novelty += float(novelty[i])
                g.novel += int(novelty[i] >= 0.999)
            for g in it.closed:
                self.choosers[g.chooser]["goals"] += 1
                self.choosers[g.chooser]["novel"] += int(g.novel >= 1)
            it.closed = []

    def _pick_arm(self, how: str | None = None) -> str:
        """Who walks the next destination, or runs the program ``how``: Thompson sampling over each arm's successes,
        with a floor for the pilot. A program is the pilot's to try once any arm has succeeded at it (that success is
        what it learned from)."""
        if self.pilot is None or not self.pilot.ready:
            return "servo"
        arms, key = (self.arms, "arrived") if how is None else (self.program_arms[how], "entered")
        s, p = arms["servo"], arms["pilot"]
        if how is not None and s[key] + p[key] == 0:
            return "servo"
        draw_s = self.rng.beta(s[key] + 1.0, s["goals"] - s[key] + 1.0)
        draw_p = self.rng.beta(p[key] + 1.0, p["goals"] - p[key] + 1.0)
        pilot = draw_p > draw_s or self.rng.random() < self.PILOT_FLOOR
        if how is not None:
            return "pilot" if pilot else "servo"
        n = self.stats.get("arm_draws", 0)
        self.stats["arm_draws"] = n + 1
        self.stats["pilot_share"] = round((self.stats.get("pilot_share", 0.0) * n + float(pilot)) / (n + 1), 3)
        return "pilot" if pilot else "servo"

    def _new_goal(self, it: _Inst, point, *, target=None, chooser="mind") -> _Goal:
        g = _Goal(point, self.step, self._template(it.gm.prev, point), target=target, arm=self._pick_arm(), chooser=chooser)
        if target is not None:
            g.sigma = target["sigma"]
        self.stats["goals"] += 1
        return g

    def _explore(self, i: int, frame: np.ndarray, thumb: np.ndarray, hud) -> bool:
        """The critic names an exploration walk among the candidate rings of the current frame."""
        it = self.inst[i]
        scale = np.array([it.gm.w, it.gm.h])
        choices = [c for c in rings(frame, None if it.body.fixed else it.body.box, hud)
                   if np.linalg.norm((np.asarray(c["point"]) - it.body.feet) * scale) >= 2 * self.NEAR_PX]   # a walk, not a hop
        if not choices:
            return False
        points = np.array([c["point"] for c in choices], dtype=np.float64)
        chooser = "critic"
        if self.critic is None or not (self.critic.ready or self.critic.teacher_ready) or self.rng.random() < self.CRITIC_EXPLORE:
            j = int(self.rng.integers(0, len(choices)))          # the critic only knows where it has been
        else:
            reach, value, teacher = self.critic.score(it.feature, thumb, points, it.body.feet)
            if self.critic.teacher_ready:
                j, chooser = int(np.argmax(teacher)), "teacher"    # where the mind would have pointed, from the picture alone
            else:
                logits = np.log(np.maximum(reach, 1e-8)) + value / self.CRITIC_TEMPERATURE
                p = np.exp(logits - logits.max())
                j = int(self.rng.choice(len(choices), p=p / p.sum()))
        it.goal = self._new_goal(it, choices[j]["point"], chooser=chooser)
        return True

    def act(self, frames: np.ndarray, feats=None, thumbs=None, hud=None) -> np.ndarray:
        """One action per instance from the current frames (the mind consulted asynchronously)."""
        actions = np.zeros((self.N, self.space.n_heads), dtype=np.int64)
        for i in range(self.N):
            it = self.inst[i]
            it.last_arm, it.arm = it.arm, ARM_IDLE
            it.credit_goal = it.goal
            self._poll_judgement(i)
            self._poll_see(i, hud)
            self._request_see(i, frames[i])
            a = actions[i]
            g, t = it.goal, it.target
            # 1. the walk follows the mind's target; the critic explores only while the mind names nothing
            if (t is not None and (g is None or g.target is not t) and it.body.known
                    and not (g is not None and g.kind == "enter" and g.target is not None and t["stage"] <= g.target["stage"])):
                if g is not None:                                  # a running program yields only to the next mission step
                    self._close(i, "superseded", note=f"the mind names '{t['text']}'")
                it.goal = g = self._new_goal(it, t["point"], target=t)
            elif g is None and t is None and it.sees_null >= 4:
                if it.body.known and thumbs is not None and it.feature is not None and self._explore(i, frames[i], thumbs[i][..., 3:], hud):
                    g = it.goal                                    # turning the view found nothing: walk somewhere and look again
                    it.sees_null = 0
                else:
                    self.stats["blind"] = self.stats.get("blind", 0) + 1
            # 2. reflexes: the adapter's program for the situation, a body pushing against a wall, a target out of view
            fresh = self.step - it.situation_step < 4 * self.SEE_GAP
            reflex = self.spec.reflexes.get(it.situation) if fresh else None
            if reflex is not None and not reflex.push and it.still_for < 2:
                reflex = None                                      # a menu or a dialog freezes the game; this one moves
            if reflex is not None and not reflex.push:
                if not it.program:
                    it.program = [(None, reflex, k) for k in range(self.PRESS_STEPS)]
                    self.stats["presses"] += 1
                    it.pressed[it.situation] = it.pressed.get(it.situation, 0) + 1
                    if it.pressed[it.situation] > 3:               # pressing did not end it: the claim is not believed for a while
                        it.pressed[it.situation], it.pressed_since[it.situation] = 0, self.step
                        it.situation, it.program = "ground", []
                        self.stats["presses_disbelieved"] = self.stats.get("presses_disbelieved", 0) + 1
            elif fresh and it.situation == "cutscene":
                continue
            if it.stuck >= self.STUCK_AFTER and g is not None and not it.program:
                d = it.dir if it.dir is not None else 2
                # a hop first; then a step back; then along the wall, one way then the other, farther each time:
                # the way round a wall, a ledge or water is beside it, and the mind's answers keep the thing in view
                n = g.escapes
                if n == 0:
                    it.program = [(d, STUCK, k) for k in range(3)]
                elif n == 1:
                    it.program = [((d + 4) % 8, None, k) for k in range(6)]
                else:
                    side = (d + (2 if n % 2 else 6)) % 8
                    it.program = [(side, None, k) for k in range(10 * (n - 1))]
                g.escapes += 1
                it.stuck = 0
                self.stats["escapes"] += 1
            if it.program:
                d, program, k = it.program.pop(0)
                if d is not None:
                    a[self.axis] = self._stick_index(d)
                if program is STUCK and k == 1 and self.buttons:
                    a[self.buttons[0]] = 1
                elif program is not None and program.button in self.heads and k % program.period < program.hold:
                    a[self.heads[program.button]] = 1
                it.arm = ARM_REFLEX
                continue
            if (g is None and t is None and 2 <= it.sees_null < 4 and self.turns and it.situation == "ground"
                    and it.answered_at > it.scan_at):          # one turn per answer that looked and saw nothing; then a walk
                a[self.camera_head] = self.turns[(it.scan_presses // 8) % len(self.turns)]
                it.scan_presses += 1
                it.scan_at = self.step
                it.arm = ARM_REFLEX
                self.stats["scans"] += 1
                continue
            # 3. the walk
            it.unknown_for = 0 if it.body.known or g is None else it.unknown_for + 1
            it.body_unknown_for = 0 if it.body.known else it.body_unknown_for + 1
            if g is not None and it.body.known:
                self._walk(i, a, g, feats, thumbs, reflex)
            elif g is not None:
                self.stats["no_body"] += 1
                if it.dir is not None and it.unknown_for <= 4 * self.SEE_GAP:
                    a[self.axis] = self._stick_index(it.dir)       # keep going where it was going until the mind's next box
                    it.arm = ARM_PROGRAM if g.kind == "enter" else ARM_SERVO
                elif it.unknown_for > 4 * self.SEE_GAP:
                    self._close(i, "lost", note="the body was lost from sight")
            elif reflex is not None and reflex.push and not it.program:
                if it.shore is not None and it.body.known:        # in water with nothing named: back to the bank it came from
                    e = (it.shore["point"] - it.body.feet) * [it.gm.w, it.gm.h]
                    back = self.servo.choose(e) if np.linalg.norm(e) > self.ARRIVE_PX else 2
                    it.program = [(back, reflex, k) for k in range(10)]
                else:
                    it.program = [(2, reflex, k) for k in range(20)]
            elif it.body_unknown_for >= 6 * self.SEE_GAP and not it.program:
                it.program = [(2, None, k) for k in range(10)]     # unseen for seconds: a step forward changes the view
                it.body_unknown_for = 0
                self.stats["moves_to_see"] = self.stats.get("moves_to_see", 0) + 1
        self.step += 1
        self._film(frames[0], actions[0])
        return actions

    def _walk(self, i: int, a: np.ndarray, g: _Goal, feats, thumbs, reflex: Program | None) -> None:
        it = self.inst[i]
        if not np.isfinite(g.sigma) and g.kind == "walk":
            return                                                 # the carry failed: stand until the mind sees it again
        feet = it.body.feet
        e = (g.point - feet) * [it.gm.w, it.gm.h]
        dist = float(np.linalg.norm(e))
        g.min_dist = min(g.min_dist, dist)
        program = self.spec.program(g.how)
        going_round = (program is not None and program.approach == "behind" and g.leg < 2
                       and g.target.get("facing") == "toward" and g.target.get("size") is not None)
        grounded = g.target is not None and g.how != "jump_into" and g.point[1] < feet[1] - 0.2   # its base far above the feet: still far
        if g.kind == "walk":
            if (program is not None and not going_round and not grounded and dist + g.sigma * it.gm.w < self.ENTER_PX
                    and self.step - g.target["seen"] <= 3 * self.SEE_GAP):   # seen just now, not a carried guess
                g.kind, g.entered = "enter", self.step             # close enough: the program for the thing takes over
                g.arm, g.handed_off, g.chunk = self._pick_arm(g.how), False, None
                it.last_attempt = (g.text, g.how, it.stage, self.step)
                self.log(f"nav {i}: {g.how} '{g.text}' by the {g.arm}")
            elif it.body.fresh and dist < self.ARRIVE_PX + min(g.sigma * it.gm.w, 0.5 * self.NEAR_PX):
                self._close(i, "arrived")
                return
            elif self.step - g.born > self.GOAL_CAP:
                self._close(i, "timeout")
                return
        else:
            it.last_attempt = (g.text, g.how, it.stage, self.step)
            ran = self.step - g.entered
            if program.judged and ran > 0 and ran % self.JUDGE_EVERY == 0:
                before = [it.history.get(s).rgb for s in range(self.step - self.JUDGE_EVERY, self.step - 20, 20) if it.history.get(s) is not None]
                self._judge_transition(i, g.text, g.how, it.stage, self.step - self.JUDGE_EVERY, before, self.step, act=True)
            if ran > self.ENTER_STEPS * (3 if program.judged else 1):
                self._close(i, "not_entered", note=f"{g.how} '{g.text}' did not change the scene")
                return
        if g.arm == "pilot" and g.kind == "walk" and it.stuck >= self.STUCK_AFTER // 2:
            g.arm, g.handed_off, g.chunk = "servo", True, None     # the pilot stalled: the servo finishes
            self.arms["pilot"]["handed_off"] += 1
            self.pilot.reset(i)
        if g.arm == "pilot" and self.pilot is not None and feats is not None and thumbs is not None:
            # the pilot's own decisions, pad and buttons, for a walk (kind 0) or a program (its kind): what it learned
            # from the body's confirmed successes, sampled, so a fight it has seen won is fought its own way
            kind = KIND_REACH if g.kind == "walk" else 1 + self.spec.programs.index(program)
            chunk, _ = self.pilot.decide(i, feats[i], thumbs[i], g.point, feet, kind)
            if g.chunk is None or g.chunk_i >= self.COMMIT:
                g.chunk, g.chunk_i = chunk, 0
            a[:] = g.chunk[g.chunk_i]
            if self.camera_head is not None:
                a[self.camera_head] = 0                            # the view is the navigator's to turn, never the pilot's
            g.chunk_i += 1
            g.pilot_steps += 1
            g.pilot_idle += int(a[self.axis] == 0)
            if len(g.pilot_actions) < 60:
                g.pilot_actions.append([int(v) for v in a])
            it.arm = ARM_PILOT if g.kind == "walk" else ARM_PROGRAM
            return
        if g.kind == "walk" and going_round:
            # a thing that faces the body is gone round: beside it, then behind it, then taken from its back
            bw, bh = g.target["size"]
            side = 1.0 if feet[0] > g.point[0] else -1.0
            waypoint = g.point + (np.array([side * 1.5 * bw, 0.0]) if g.leg == 0 else np.array([0.0, -0.7 * bh]))
            e = (waypoint - feet) * [it.gm.w, it.gm.h]
            if np.linalg.norm(e) < self.ARRIVE_PX + 0.5 * self.NEAR_PX:
                g.leg += 1
                self.log(f"nav {i}: leg {g.leg} round '{g.text}'")
        d = self.servo.choose(e, current=it.dir if it.hold > 0 else None, margin=0.10)
        if d != it.dir:
            it.dir, it.hold = d, 3
        it.hold -= 1
        running = program if g.kind == "enter" else reflex if (reflex is not None and reflex.push) else None
        a[self.axis] = self._stick_index(d, slow=running is not None and running.slow)
        it.arm = ARM_PROGRAM if g.kind == "enter" else ARM_SERVO
        if running is not None and running.button in self.heads and running.period > 0:
            phase = self.step - (g.entered if g.kind == "enter" else g.born)
            if phase % running.period < running.hold:
                a[self.heads[running.button]] = 1

    # -- the owner's film ------------------------------------------------------------------------------------
    def _film(self, frame: np.ndarray, action) -> None:
        if self.step % 2:
            return
        h, w = frame.shape[:2]
        if self.film is None:
            self.film = cv2.VideoWriter(str(self.film_path), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (w, h))
        im = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        it = self.inst[0]
        if it.body.known:
            x0, y0, x1, y1 = (it.body.box * [w, h, w, h]).astype(int)
            cv2.rectangle(im, (x0, y0), (x1, y1), (0, 200, 0) if it.body.fresh else (0, 120, 120), 1)
            fx, fy = (it.body.feet * [w, h]).astype(int)
            u = self._u(action)
            if np.linalg.norm(u) > 0.1:
                v = self.servo.predict(u) * (w / self.width)
                cv2.arrowedLine(im, (fx, fy), (int(fx + 3 * v[0]), int(fy + 3 * v[1])), (0, 255, 255), 2)
        if it.target is not None:
            ox, oy = (it.target["point"] * [w, h]).astype(int)
            if -50 < ox < w + 50 and -50 < oy < h + 50:
                cv2.drawMarker(im, (ox, oy), (255, 0, 255), cv2.MARKER_TILTED_CROSS, 18, 2)
        g = it.goal
        if g is not None:
            gx, gy = (g.point * [w, h]).astype(int)
            colour = (0, 0, 255) if g.kind == "walk" else (255, 0, 255)
            if -50 < gx < w + 50 and -50 < gy < h + 50:
                cv2.circle(im, (gx, gy), int(min(w, max(4.0, g.sigma * w))), colour, 2)
                if it.body.known:
                    fx, fy = (it.body.feet * [w, h]).astype(int)
                    cv2.line(im, (fx, fy), (gx, gy), colour, 1)
            cv2.putText(im, f"[{g.kind}/{g.chooser}/{g.arm}] {g.how} {g.text[:40]}", (4, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        p = self.arms["pilot"]
        st = (f"step {self.step} stage {it.stage} {it.situation} servo {'calibrated' if self.servo.calibrated else 'prior'} n={self.servo.n} "
              f"arrived {self.stats['arrived']} entered {self.stats['transition']} pilot {p['arrived']}/{p['goals']} "
              f"share {self.stats.get('pilot_share', 0.0):.2f}")
        cv2.putText(im, st, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 0), 1)
        self.film.write(im)

    # -- bookkeeping ------------------------------------------------------------------------------------------
    def summary(self) -> dict:
        return dict(**self.stats, arms=self.arms, program_arms=self.program_arms, choosers=self.choosers, servo=self.servo.summary(),
                    stage=[it.stage for it in self.inst], situation=[it.situation for it in self.inst],
                    achieved=[list(it.achieved) for it in self.inst],
                    target=[None if it.target is None else it.target["text"] for it in self.inst],
                    mind=self.mind.summary() if hasattr(self.mind, "summary") else {},
                    body=[it.body.summary() for it in self.inst])

    def save(self) -> None:
        (self.out / "navigator.json").write_text(
            json.dumps(dict(servo=self.servo.state(), stats=self.stats, arms=self.arms, program_arms=self.program_arms,
                            choosers=self.choosers), indent=1),
            encoding="utf-8")

    def close(self) -> None:
        self.pool.shutdown(wait=False, cancel_futures=True)
        for it in self.inst:
            it.executor.shutdown(wait=False, cancel_futures=True)
        if self.film is not None:
            self.film.release()
            self.film = None
        self.save()


__all__ = ["Navigator", "rings"]
