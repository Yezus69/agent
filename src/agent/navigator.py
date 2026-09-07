"""Navigation by sight: the slow mind says where, the fast loop walks there.

The mind (a local VLM, ~3 s a look) sees the screen with numbered candidate points and names ONE point on the
ground to walk to next, toward an objective it keeps across looks, and where the controlled body is. The fast
loop (every decision, a few ms) keeps that destination as a belief in screen coordinates: carried by the
background homography of every decision (`ground.GroundMotion`), so it survives the body walking over it, the
camera swinging it out of the frame, and untextured ground; measured again whenever its own small template is
found near where it was carried to. The stick is chosen by the learned map from stick to the body's motion
against the ground (`ground.ServoModel`), which the loop keeps fitting from every moving decision. Nothing here
knows the game: the mind's prompt speaks of a screen, ground and a body; the servo learns handedness and the
camera's foreshortening from its own motion in seconds.

A destination ends as arrived (the point reached the feet), blocked (pushing moved nothing, a jump did not
help), cut (the camera cut and the belief could not be carried), lost (carried far outside the frame) or
timed out; the outcome goes back to the mind as feedback for its next choice. The mind is asked again only
when the current destination has ended, so the body keeps walking while the mind thinks.
"""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from agent.ground import BodyTrack, GroundAppearance, GroundMotion, Motion, ServoModel
from agent.llm import extract_tool_call
from agent.replay import FLAG_BLACK, FLAG_CUT

_SYSTEM = """You are the eyes and intentions of a learner in an unfamiliar interactive 3D world. You see only the
screen: no manual, no map, no memory of other games. You choose WHERE the controlled character should walk next;
another part of the learner works the controller. Reply with one JSON object and nothing else."""

_PROMPT = """Image 1 is the current screen. Image 2 is the SAME screen with numbered rings on candidate points.
Choose the ONE candidate the character should walk to next. Rules:
- It must lie on walkable GROUND that is visibly connected to where the character stands: not sky, water, a wall,
  a roof, a tree top, an interface icon, or the character itself. A doorway or opening counts only by the ground
  in front of it.
- Choose it along the way to a worthwhile OBJECTIVE. Worth most: a way INTO something or somewhere new - a
  doorway, an entrance, a bridge, a path or ramp that leads somewhere, stairs. Worth least: wandering toward
  hills, trees, edges and horizons for their own sake. If an entrance or a bridge is visible, that is the
  objective; walk the connected ground toward it step by step. Prefer a point a good distance ahead over one
  right beside the character, so each step covers ground, but never past the edge of visible ground.
- Water, pits, drops, cliffs and the far side of a gap are not walkable ground: a point beyond them cannot be
  reached and a step toward such an edge can end in the water or a fall. Stay on the near side of any edge.
- Keep pursuing the same objective across steps until it is reached or clearly impossible; when it is out of
  view, choose ground that would bring it back into view. If the last steps toward it were blocked, go around or
  pick another objective. If the context says the body has become nearly unable to move (water, a pit, a corner),
  the only worthwhile step is the nearest firm ground that is visibly connected: a bank, a ramp, a way out.
- Also name the ring ON the objective itself (any surface: a door, a bridge, a wall of the building), or null
  when it is not in the picture. The learner carries that identity across steps and camera swings; when the
  context says where the objective went, walk toward it by connected ground even if you cannot see it now.
- Also locate the controlled character: its bounding box and the point on the ground between its feet, as
  fractions 0..1 of the image width and height.

Available IDs: {ids}
Context (your previous choices and what happened): {context}
Return exactly:
{{"tool":"go","args":{{"candidate":12,"objective_candidate":3,"objective":"lasting purpose","goal":"this step's purpose",
"evidence":"what the chosen ring lies on","avatar":[left,top,right,bottom],"avatar_point":[x,y]}}}}"""


def _num(v, n):
    """Fractions of the image; a model that answers on a 0-1000 grid (a common convention) is read the same way."""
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


class Mind:
    """One look: candidates on the screen, one VLM call, one destination and the body's place."""

    GRID = (4, 8)

    def __init__(self, llm, out_dir: Path | None, *, log=print) -> None:
        self.llm, self.log = llm, log
        self.out = Path(out_dir) if out_dir is not None else None
        if self.out is not None:
            self.out.mkdir(parents=True, exist_ok=True)
        self.calls = 0
        self.seconds = 0.0
        self.failures = 0
        self._lock = threading.Lock()

    @classmethod
    def candidates(cls, frame: np.ndarray, body_box=None, hud=None, veto=(), connected=None) -> list[dict]:
        """`connected(point) -> fraction` optionally scores the screen path from the feet; below 0.6 is not offered."""
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        allowed = np.full((h, w), 255, np.uint8)
        if hud is not None:
            hm = cv2.resize(hud.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
            allowed[cv2.dilate(hm, np.ones((9, 9), np.uint8)) > 0] = 0
        if body_box is not None:
            x0, y0, x1, y1 = (np.asarray(body_box) * [w, h, w, h]).astype(int)
            allowed[max(0, y0 - 6):y1 + 6, max(0, x0 - 6):x1 + 6] = 0
            # nor right at the feet: a destination must cover some ground
            cv2.circle(allowed, (int((x0 + x1) / 2), y1), int(0.14 * w), 0, -1)
        rows, cols = cls.GRID
        out = []
        for r in range(rows):
            for c in range(cols):
                ys, ye, xs, xe = r * h // rows, (r + 1) * h // rows, c * w // cols, (c + 1) * w // cols
                cell = allowed[ys:ye, xs:xe]
                if cell.mean() < 128 or (r, c) in veto:
                    continue
                # the central part of the cell, so neighbours stay distinct on the picture
                my, mx = (ye - ys) // 5, (xe - xs) // 5
                sub = gray[ys + my:ye - my, xs + mx:xe - mx]
                p = cv2.goodFeaturesToTrack(sub, 1, 0.02, 4, mask=cell[my:-my, mx:-mx], blockSize=5)
                if p is not None:
                    x, y = p[0, 0] + [xs + mx, ys + my]
                else:
                    x, y = (xs + xe) / 2, (ys + ye) / 2
                point = [float(x) / w, float(y) / h]
                out.append(dict(id=0, point=point, cell=[r, c], ok=connected is None or connected(point) >= 0.6))
        kept = [c for c in out if c["ok"]]
        if len(kept) < 4:                      # nothing around looks walkable (water, a pit): let the mind judge
            kept = out
        for k, c in enumerate(kept):
            c["id"] = k + 1
            del c["ok"]
        return kept

    @staticmethod
    def annotate(frame: np.ndarray, choices: list[dict], objective=None) -> np.ndarray:
        image = frame.copy()
        h, w = image.shape[:2]
        if objective is not None and 0 <= objective[0] <= 1 and 0 <= objective[1] <= 1:
            ox, oy = np.rint(np.asarray(objective) * [w, h]).astype(int)
            cv2.drawMarker(image, (ox, oy), (255, 0, 255), cv2.MARKER_TILTED_CROSS, 22, 3)
        for ch in choices:
            x, y = np.rint(np.asarray(ch["point"]) * [w, h]).astype(int)
            cv2.circle(image, (x, y), 5, (0, 0, 0), 3)
            cv2.circle(image, (x, y), 5, (255, 255, 0), 1)
            pos = (max(1, min(w - 26, x + 6)), max(14, y - 6))
            cv2.putText(image, str(ch["id"]), pos, cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 0), 3)
            cv2.putText(image, str(ch["id"]), pos, cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1)
        return image

    def look(self, frame: np.ndarray, context: dict, body_box=None, hud=None, veto=(), connected=None,
             objective=None) -> dict | None:
        """Blocking; run it on a worker. Returns dict(point, cell, id, objective, goal, evidence, avatar, avatar_point)."""
        t0 = time.monotonic()
        with self._lock:
            self.calls += 1
            call = self.calls
        choices = self.candidates(frame, body_box, hud, veto, connected)
        # the objective's own ring is offered even where the ground path is not walkable: it is an identity
        objective_choice = None
        if objective is not None and 0.02 < objective[0] < 0.98 and 0.02 < objective[1] < 0.98:
            objective_choice = dict(id=len(choices) + 1, point=[float(objective[0]), float(objective[1])], cell=[-1, -1])
            choices = choices + [objective_choice]
        annotated = self.annotate(frame, choices, objective)
        prompt = _PROMPT.format(ids=[c["id"] for c in choices],
                                context=json.dumps(context, ensure_ascii=False, default=str)[:3000])
        reply, result, error = "", None, None
        try:
            reply = self.llm.chat([{"role": "system", "content": _SYSTEM}, {"role": "user", "content": prompt}],
                                  [frame, annotated], max_tokens=320, temperature=0.2,
                                  extra={"chat_template_kwargs": {"enable_thinking": False}})
            tool = extract_tool_call(reply)
            args = tool.get("args", {}) if isinstance(tool, dict) and tool.get("tool") == "go" else None
            if isinstance(args, dict):
                try:
                    cid = int(str(args.get("candidate")).lstrip("#"))
                except (TypeError, ValueError):
                    cid = -1
                choice = next((c for c in choices if c["id"] == cid and c["cell"] != [-1, -1]), None)
                try:
                    oid = int(str(args.get("objective_candidate")).lstrip("#"))
                except (TypeError, ValueError):
                    oid = -1
                obj_choice = next((c for c in choices if c["id"] == oid), None)
                box, feet = _num(args.get("avatar"), 4), _num(args.get("avatar_point"), 2)
                if box is not None and (box[2] - box[0] < 0.01 or box[3] - box[1] < 0.01):
                    box = None
                if box is not None:
                    # the feet are the bottom of the body, whatever point the model named
                    feet = np.array([(box[0] + box[2]) / 2, box[3]])
                elif feet is not None:
                    box = np.array([feet[0] - 0.04, feet[1] - 0.15, feet[0] + 0.04, feet[1]])
                if choice is not None:
                    result = dict(id=cid, point=choice["point"], cell=tuple(choice["cell"]),
                                  objective_point=None if obj_choice is None else list(obj_choice["point"]),
                                  objective=str(args.get("objective", ""))[:200],
                                  goal=str(args.get("goal", ""))[:200], evidence=str(args.get("evidence", ""))[:300],
                                  avatar=None if box is None else box.tolist(),
                                  avatar_point=None if feet is None else feet.tolist())
                else:
                    error = f"candidate {args.get('candidate')!r} not offered"
            else:
                error = "no go call"
        except Exception as exc:  # noqa: BLE001
            error = repr(exc)
        dt = time.monotonic() - t0
        with self._lock:
            self.seconds += dt
            self.failures += result is None
        if self.out is not None:
            from PIL import Image
            stem = f"look_{call:05d}"
            Image.fromarray(annotated).save(self.out / f"{stem}.png")
            with (self.out / "looks.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(dict(call=call, time=time.time(), seconds=round(dt, 2), context=context,
                                        result=result, error=error, reply=reply[:1500], image=f"{stem}.png"),
                                   ensure_ascii=False, default=str) + "\n")
        self.log(f"mind {call}: {dt:.1f}s " + (f"-> {result['id']} '{result['goal']}' (objective: {result['objective']})"
                                             if result else f"no destination ({error})"))
        return result


class _Goal:
    def __init__(self, point, look: dict, step: int, template) -> None:
        self.point = np.asarray(point, dtype=np.float64)      # normalised, in the CURRENT frame
        self.origin = self.point.copy()
        self.look = look
        self.born = step
        self.sigma = 0.01                                      # how far the carried point may be off (normalised)
        self.template = template                               # small gray patch at the working width, or None
        self.measured = 0
        self.since_meas = 0
        self.blocked_events = 0
        self.outcome: str | None = None
        self.min_dist = np.inf
        self.last_dist: float | None = None
        self.pace = 0.0                # EMA of the distance closed per pushing decision (px)
        self.slow = 0                  # consecutive pushing decisions well below the normal pace
        self.trial: int | None = None  # button head under trial (index into the 2-valued heads), or None
        self.trial_left = 0
        self.trial_pace: dict[int, float] = {}
        self.helper: int | None = None # a button that restored the pace: kept for the rest of the way
        self.node = -1                 # the atlas place the mind was looking from when it chose this


class _Inst:
    def __init__(self, width: int) -> None:
        self.gm = GroundMotion(width)
        self.body = BodyTrack(width)
        self.hist: deque[Motion] = deque(maxlen=400)
        self.goal: _Goal | None = None
        self.pending = None                 # (future, step, frame)
        self.next = None                    # a look that came back while a destination was still active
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
        self.node = -1
        self.small = None
        self.objective = None           # dict(point, text, born, sigma): the mind's lasting purpose, carried
        self.speeds: deque = deque(maxlen=2000)   # |v| of moving decisions: the body's usual speed
        self.recent: deque = deque(maxlen=3)   # (node, cell) of the last destinations, for consequences
        self.hazard_marked = False


class Navigator:
    """Replaces the arbiter in visible mode: frames in, pad out, the mind consulted between destinations."""

    ARRIVE_PX = 10.0           # at the working width
    PASS_PX = 50.0             # a destination at or below the feet line this close aside has been walked over
    NEAR_PX = 45.0             # ask for the next destination when this close, so the body keeps walking
    GOAL_STEPS = 160           # decisions a destination may take
    REQUEST_GAP = 8            # decisions between two looks for one instance
    BLOCKED_AFTER = 8          # pushing decisions at a collapsed pace before the buttons are tried
    ESCAPE_AFTER = 80          # crawling decisions before the escape reflex
    ESCAPE_STEPS = 60

    def __init__(self, space, n: int, mind: Mind, out: Path, *, log=print, seed: int = 0, width: int = 320,
                 workers: int = 2) -> None:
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
        self.normal_pace = 0.0                                 # EMA of the pace at which destinations usually close
        self.hazards: dict[int, set] = {}                      # atlas place -> grid cells whose destinations ended in crawling
        self.failures: dict[tuple, int] = {}                   # (place, cell) -> destinations from here that did not work
        self.ground = GroundAppearance(self.width)             # what walkable ground looks like, from under the feet
        self.inst = [_Inst(self.width) for _ in range(self.N)]
        self.pool = ThreadPoolExecutor(max_workers=max(1, int(workers)), thread_name_prefix="mind")
        self.step = 0
        self.stats = dict(looks=0, goals=0, arrived=0, blocked=0, cut=0, lost=0, timeout=0, trials=0, helpers=0, no_body=0)
        self.film = None
        self.film_path = self.out / "play.mp4"
        self.log_path = self.out / "goals.jsonl"
        state = self.out / "navigator.json"
        if state.exists():
            s = json.loads(state.read_text(encoding="utf-8"))
            self.servo.load(s["servo"])
            self.stats.update(s.get("stats", {}))
            self.hazards = {int(k): set(tuple(c) for c in v) for k, v in s.get("hazards", {}).items()}
            self.log(f"navigator: resumed servo ({self.servo.n} samples)")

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

    def _measure(self, gray: np.ndarray, g: _Goal) -> None:
        """Look for the destination's own template near where it was carried to."""
        if g.template is None:
            return
        h, w = gray.shape
        r = g.template.shape[0] // 2
        x, y = int(round(g.point[0] * w)), int(round(g.point[1] * h))
        s = int(12 + 200 * g.sigma)
        x0, y0, x1, y1 = max(0, x - r - s), max(0, y - r - s), min(w, x + r + s + 1), min(h, y + r + s + 1)
        if x1 - x0 <= 2 * r + 2 or y1 - y0 <= 2 * r + 2:
            return
        res = cv2.matchTemplate(gray[y0:y1, x0:x1], g.template, cv2.TM_CCOEFF_NORMED)
        _, peak, _, loc = cv2.minMaxLoc(res)
        if peak < 0.8:
            return
        px, py = x0 + loc[0] + r, y0 + loc[1] + r
        g.point = np.array([px / w, py / h])
        g.sigma = 0.01
        g.measured += 1
        g.since_meas = 0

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
        _, peak, _, loc = cv2.minMaxLoc(res)
        if peak < 0.85:
            return None
        return np.array([(loc[0] + r) / w, (loc[1] + r) / h])

    def _close(self, i: int, outcome: str) -> None:
        it = self.inst[i]
        g = it.goal
        if g is None:
            return
        if outcome in ("lost", "timeout") and g.min_dist < 2 * self.ARRIVE_PX:
            outcome = "arrived"                 # it was reached, then hidden by the body or swung out of the picture
        g.outcome = outcome
        self.stats[outcome] = self.stats.get(outcome, 0) + 1
        rec = dict(step=self.step, inst=i, outcome=outcome, decisions=self.step - g.born, id=g.look["id"],
                   objective=g.look["objective"], goal=g.look["goal"], origin=np.round(g.origin, 3).tolist(),
                   final=np.round(g.point, 3).tolist(), min_dist_px=round(float(g.min_dist), 1),
                   measured=g.measured, blocked_events=g.blocked_events, helper=g.helper, sigma=round(g.sigma, 3))
        note = "after it the body could barely move" if it.crawling >= 20 else ""
        it.outcomes.append(dict(objective=g.look["objective"][:80], goal=g.look["goal"][:80], outcome=outcome,
                                decisions=self.step - g.born, **({"note": note} if note else {})))
        it.recent.append((g.node, tuple(g.look.get("cell", (-1, -1)))))
        if outcome in ("timeout", "blocked", "lost") and g.node >= 0:
            key = (g.node, tuple(g.look.get("cell", (-1, -1))))
            self.failures[key] = self.failures.get(key, 0) + 1
            if self.failures[key] >= 2:
                self.hazards.setdefault(g.node, set()).add(key[1])
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        self.log(f"nav {i}: {outcome} after {self.step - g.born} decisions: '{g.look['goal']}' "
                 f"(min {g.min_dist:.0f}px, measured {g.measured}x, blocked {g.blocked_events})")
        it.goal = None
        it.dir = None

    # -- the loop ------------------------------------------------------------------------------------------
    def observe(self, frames: np.ndarray, feats=None, acted=None, flags=None, hud=None, nodes=None) -> None:
        """After every fleet step: carry every belief through the motion the executed action produced."""
        for i in range(self.N):
            it = self.inst[i]
            if nodes is not None:
                it.node = int(nodes[i])
            cut = flags is not None and bool(flags[i] & (FLAG_CUT | FLAG_BLACK))
            if cut:
                it.gm.reset()
                it.body.lose()
            exclude = [it.body.box] if it.body.known else ()
            m = it.gm.step(frames[i], exclude=exclude, hud=hud)
            it.small = cv2.resize(frames[i], (it.gm.w, it.gm.h), interpolation=cv2.INTER_AREA)
            it.failed = it.failed + 1 if m.failed else 0
            if cut or it.failed >= 6:
                m.cut = True
            it.body.step(it.gm.prev, m)
            it.hist.append(m)
            u = self._u(acted[i]) if acted is not None else np.zeros(2)
            camera = acted is not None and any(int(acted[i][k]) != 0 for k, h in enumerate(self.space.heads)
                                               if k != self.axis and h.size > 2)
            if it.body.known and m.ok and not camera:
                feet = it.body.feet
                v = (feet - m.carry(feet)) * [it.gm.w, it.gm.h]
                if np.linalg.norm(u) > 0.3 and not m.still:
                    predicted = np.linalg.norm(self.servo.predict(u)) if self.servo.ready else 0.0
                    it.crawling = it.crawling + 1 if predicted > 2.0 and np.linalg.norm(v) < 0.2 * predicted else 0
                    self.servo.update(u, v)
                    speed = float(np.linalg.norm(v))
                    it.speeds.append(speed)
                    ref = np.percentile(it.speeds, 90) if len(it.speeds) >= 100 else np.inf
                    helper = it.goal is not None and it.goal.helper is not None
                    # learn what ground looks like only while moving as fast as the body usually does, with no
                    # button needed to move at all: a swim or a crawl must not teach the memory that water is ground
                    if self.servo.ready and speed >= 0.4 * ref and it.crawling == 0 and not helper:
                        self.ground.update(it.small, feet)
                    if it.crawling >= 30 and not it.hazard_marked:
                        # the destinations that led here are a consequence to remember from their places
                        it.hazard_marked = True
                        marked = [(n, c) for n, c in list(it.recent)[-2:] if n >= 0]
                        for n, c in marked:
                            self.hazards.setdefault(n, set()).add(c)
                        if marked:
                            self.stats["hazards"] = self.stats.get("hazards", 0) + len(marked)
                            self.log(f"nav {i}: crawling; marked {marked} as hazards")
                    elif it.crawling == 0:
                        it.hazard_marked = False
            o = it.objective
            if o is not None:
                if m.cut:
                    it.objective = None
                else:
                    carried = m.carry(o["point"])
                    if np.linalg.norm(carried - o["point"]) <= 0.3:
                        o["point"] = carried
                    o["sigma"] += 0.003 + (0.03 if m.failed else 0.0)
                    if o["sigma"] > 1.0 or self.step - o["born"] > 900:
                        it.objective = None
            g = it.goal
            if g is not None:
                if m.cut:
                    self._close(i, "cut")
                    continue
                carried = m.carry(g.point)
                if np.linalg.norm(carried - g.point) > 0.3:      # flung: a fit that does not describe the picture
                    m.failed = True
                else:
                    g.point = carried
                g.sigma += 0.003 + (0.02 if m.ratio < 0.5 else 0.0) + (0.03 if m.failed else 0.0)
                g.since_meas += 1
                if 0.0 <= g.point[0] <= 1.0 and 0.0 <= g.point[1] <= 1.0:
                    self._measure(it.gm.prev, g)
                if g.since_meas >= 15 and g.sigma > 0.12 and g.template is not None:
                    found = self._find(it.gm.prev, g.template, near=g.point, radius=0.5)
                    if found is not None:
                        g.point, g.sigma, g.measured, g.since_meas = found, 0.01, g.measured + 1, 0
                if g.point[1] > 1.05 and it.body.known and abs(g.point[0] - it.body.feet[0]) * it.gm.w < self.PASS_PX:
                    self._close(i, "arrived")            # it went out under the bottom edge, right behind the feet
                elif g.point[0] < -0.6 or g.point[0] > 1.6 or g.point[1] > 1.4 or g.point[1] < -0.6:
                    self._close(i, "lost")

    def _context(self, i: int) -> dict:
        it = self.inst[i]
        notes = []
        if sum(o["outcome"] == "blocked" for o in list(it.outcomes)[-2:]) == 2:
            notes.append("the last destinations were blocked: choose a different direction or objective")
        if it.crawling >= 40:
            notes.append(f"for the last {it.crawling} decisions the body has moved at a small fraction of its usual "
                         "pace whatever the controller does (water? a pit? a corner?): choose the nearest way out onto firm ground")
        objective = None
        o = it.objective
        if o is not None:
            x, y = o["point"]
            if 0 <= x <= 1 and 0 <= y <= 1:
                where = "in the picture, marked by the magenta cross"
            else:
                side = "left" if x < 0 else "right" if x > 1 else ""
                vert = "above the top" if y < 0 else "below the bottom" if y > 1 else ""
                where = "out of the picture to the " + " and ".join(w for w in (side, vert) if w)
            objective = dict(text=o["text"], where=where, kept_for_decisions=self.step - o["born"])
        return dict(step=self.step, previous=list(it.outcomes), objective=objective,
                    controller=("learned" if self.servo.ready else "still being learned"), note="; ".join(notes))

    def act(self, frames: np.ndarray, feats=None, hud=None, nodes=None) -> np.ndarray:
        """One action per instance from the current frames (the mind consulted asynchronously)."""
        N = self.N
        actions = np.zeros((N, self.space.n_heads), dtype=np.int64)
        for i in range(N):
            it = self.inst[i]
            if nodes is not None:
                it.node = int(nodes[i])
            # 1. a look came back: keep it until there is nothing to walk to, then carry its point from the
            #    frame it saw to now
            if it.pending is not None and it.pending[0].done():
                fut, at, seen = it.pending
                it.pending = None
                self.stats["looks"] += 1
                try:
                    res = fut.result()
                except Exception as exc:  # noqa: BLE001
                    res = None
                    self.log(f"nav {i}: mind failed: {exc!r}")
                if res is not None:
                    it.next = (res, at, seen)
            if it.next is not None and it.goal is None:
                res, at, seen = it.next
                it.next = None
                later = list(it.hist)[len(it.hist) - (self.step - at):] if self.step - at > 0 else []
                ok = len(later) == self.step - at and not any(m.cut for m in later)
                if ok:
                    if res["avatar"] is not None and res["avatar_point"] is not None:
                        it.body.look(res["avatar"], res["avatar_point"])
                    p = np.asarray(res["point"], dtype=np.float64)
                    for m in later:
                        p = m.carry(p)
                    tmpl = self._template(it.gm.gray(seen), res["point"])
                    found = self._find(it.gm.prev, tmpl, near=p if -0.5 < p[0] < 1.5 and -0.5 < p[1] < 1.5 else None)
                    inside = -0.15 < p[0] < 1.15 and -0.15 < p[1] < 1.05
                    if found is not None:
                        it.goal = _Goal(found, res, self.step, tmpl)
                        it.goal.measured = 1
                    elif inside or not later:
                        it.goal = _Goal(p, res, self.step, tmpl)
                        it.goal.sigma = 0.01 + 0.004 * len(later)
                    else:
                        self.stats["stale"] = self.stats.get("stale", 0) + 1
                        self.log(f"nav {i}: look discarded (carried out of the picture during {len(later)} decisions)")
                    if res.get("objective_point") is not None:
                        q = np.asarray(res["objective_point"], dtype=np.float64)
                        for m in later:
                            q = m.carry(q)
                        it.objective = dict(point=q, text=res["objective"], born=self.step, sigma=0.01 + 0.004 * len(later))
                        self.stats["objectives"] = self.stats.get("objectives", 0) + 1
                    if it.goal is not None:
                        it.goal.node = it.node
                        self.stats["goals"] += 1
                else:
                    self.log(f"nav {i}: look discarded (a cut since the frame it saw, {self.step - at} decisions ago)")
            # 2. ask the mind when there is nothing to walk to, or the destination is nearly reached
            g = it.goal
            near = g is not None and it.body.known and np.linalg.norm((g.point - it.body.feet) * [it.gm.w, it.gm.h]) < self.NEAR_PX
            if (it.pending is None and it.next is None and self.step - it.last_request >= self.REQUEST_GAP
                    and (g is None or near or not it.body.known)):
                frame = np.ascontiguousarray(frames[i])
                body = it.body.box if it.body.known else None
                fixed = it.gm.fixed_mask
                if fixed.any():
                    hm = cv2.resize(fixed.astype(np.uint8), (fixed.shape[1] * 4, fixed.shape[0] * 4),
                                    interpolation=cv2.INTER_NEAREST) > 0
                    if hud is not None:
                        hm |= cv2.resize(hud.astype(np.uint8), (hm.shape[1], hm.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
                else:
                    hm = hud
                veto = self.hazards.get(it.node, set())
                connected = None
                if self.ground.ready and it.body.known and it.small is not None:
                    small, feet, box = it.small, it.body.feet.copy(), it.body.box.copy()
                    connected = lambda point, _s=small, _f=feet, _b=box: self.ground.connected(_s, _f, point, _b)
                obj = None if it.objective is None else it.objective["point"].copy()
                fut = self.pool.submit(self.mind.look, frame, self._context(i), body, hm, veto, connected, obj)
                it.pending = (fut, self.step, frame)
                it.last_request = self.step
            # 3. walk
            a = actions[i]
            g = it.goal
            if it.crawling >= self.ESCAPE_AFTER and it.escape_left == 0:
                # nothing the servo does moves the body (water, a pit, a corner): push hard one way with the
                # buttons tapped for a while, then look again; a new direction every time
                it.escape_left = self.ESCAPE_STEPS
                it.escape_dir = (it.escape_dir + int(self.rng.integers(2, 7))) % 8
                it.escapes += 1
                self.stats["escapes"] = self.stats.get("escapes", 0) + 1
                if g is not None:
                    self._close(i, "blocked")
                    g = None
            if it.escape_left > 0:
                it.escape_left -= 1
                a[self.axis] = self._stick_index(it.escape_dir)
                if self.buttons:
                    a[self.buttons[(it.escapes - 1) % len(self.buttons)]] = 1 if self.step % 3 == 0 else 0
                if it.escape_left == 0:
                    it.crawling = 0
            elif g is not None and it.body.known and self.servo.ready:
                feet = it.body.feet
                e = (g.point - feet) * [it.gm.w, it.gm.h]
                dist = float(np.linalg.norm(e))
                g.min_dist = min(g.min_dist, dist)
                if dist < self.ARRIVE_PX or (0.0 < e[1] < 40.0 and abs(e[0]) < self.PASS_PX):
                    self._close(i, "arrived")
                elif self.step - g.born > self.GOAL_STEPS:
                    self._close(i, "timeout")
                else:
                    # pace: how fast the destination is closing, against how fast destinations usually close
                    if g.last_dist is not None:
                        closed = g.last_dist - dist
                        g.pace = 0.8 * g.pace + 0.2 * closed
                        if g.trial is not None:
                            g.trial_pace[g.trial] = 0.7 * g.trial_pace.get(g.trial, closed) + 0.3 * closed
                        elif g.helper is None and self.step - g.born > 4:
                            self.normal_pace = 0.99 * self.normal_pace + 0.01 * max(closed, 0.0)
                    g.last_dist = dist
                    slow = self.step - g.born > 6 and g.pace < 0.25 * max(self.normal_pace, 1.0) and g.helper is None
                    g.slow = g.slow + 1 if slow else 0
                    if g.trial is not None:
                        g.trial_left -= 1
                        if g.trial_left <= 0:
                            best = max(g.trial_pace, key=g.trial_pace.get) if g.trial_pace else None
                            if best is not None and g.trial_pace[best] > 0.5 * max(self.normal_pace, 1.0):
                                g.helper, g.trial = best, None       # this button restored the pace: keep it
                                self.stats["helpers"] += 1
                            elif len(g.trial_pace) < len(self.buttons):
                                g.trial = next(b for b in range(len(self.buttons)) if b not in g.trial_pace)
                                g.trial_left, g.pace = 10, 0.0
                                self.stats["trials"] += 1
                            else:
                                g.blocked_events += 1
                                g.trial, g.trial_pace, g.slow = None, {}, 0
                                if g.blocked_events >= 2:
                                    self._close(i, "blocked")
                                    continue
                    elif g.slow >= self.BLOCKED_AFTER and self.buttons:
                        g.trial, g.trial_left, g.pace, g.slow = 0, 10, 0.0, 0
                        self.stats["trials"] += 1
                    d = self.servo.choose(e, current=it.dir if it.hold > 0 else None, margin=0.10)
                    if d != it.dir:
                        it.dir, it.hold = d, 3
                    it.hold -= 1
                    a[self.axis] = self._stick_index(d)
                    b = g.trial if g.trial is not None else g.helper
                    if b is not None:
                        a[self.buttons[b]] = 1 if (self.step - g.born) % 3 == 0 else 0     # taps, not a hold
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
            # else: nothing to walk to while the mind looks: stand, so its pick is not carried across our own motion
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
        if it.body.known:
            x0, y0, x1, y1 = (it.body.box * [w, h, w, h]).astype(int)
            cv2.rectangle(im, (x0, y0), (x1, y1), (0, 200, 0), 1)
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
        g = it.goal
        if g is not None:
            gx, gy = (g.point * [w, h]).astype(int)
            if -50 < gx < w + 50 and -50 < gy < h + 50:
                cv2.circle(im, (gx, gy), max(4, int(g.sigma * w)), (0, 0, 255), 2)
                if it.body.known:
                    fx, fy = (it.body.feet * [w, h]).astype(int)
                    cv2.line(im, (fx, fy), (gx, gy), (0, 0, 255), 1)
            cv2.putText(im, g.look["goal"][:60], (4, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        st = f"step {self.step} servo {'ready' if self.servo.ready else 'learning'} n={self.servo.n} " \
             f"arrived {self.stats['arrived']} blocked {self.stats['blocked']} cut {self.stats['cut']} lost {self.stats['lost']}"
        cv2.putText(im, st, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 0), 1)
        self.film.write(im)

    # -- bookkeeping ------------------------------------------------------------------------------------------
    def summary(self) -> dict:
        return dict(**self.stats, servo=self.servo.summary(), normal_pace=round(self.normal_pace, 2), hazard_places=len(self.hazards), ground_samples=self.ground.samples, mind_calls=self.mind.calls,
                    mind_seconds=round(self.mind.seconds / max(1, self.mind.calls), 2), mind_failures=self.mind.failures,
                    body=[it.body.summary() for it in self.inst])

    def save(self) -> None:
        (self.out / "navigator.json").write_text(
            json.dumps(dict(servo=self.servo.state(), stats=self.stats,
                            hazards={str(k): sorted(v) for k, v in self.hazards.items()}), indent=1), encoding="utf-8")

    def close(self) -> None:
        self.pool.shutdown(wait=False, cancel_futures=True)
        if self.film is not None:
            self.film.release()
            self.film = None
        self.save()


__all__ = ["Mind", "Navigator"]
