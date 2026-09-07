"""Navigation by sight: the slow mind says where, the fast loop walks there, the body says what it walked on.

The mind (a local VLM, ~1.5 s a look) sees the screen with numbered candidate points and names ONE point on the
ground to walk to next, toward an objective it keeps across looks, and where the controlled body is. The fast
loop (every decision, a few ms) keeps that destination as a belief in screen coordinates: carried by the
background homography of every decision (`ground.GroundMotion`), so it survives the body walking over it, the
camera swinging it out of the frame, and untextured ground; measured again whenever its own small template is
found near where it was carried to. The stick is chosen by the learned map from stick to the body's motion
against the ground (`ground.ServoModel`), fitted from timestamped motion whose body identity was confirmed. Nothing
here knows the game: the mind's prompt speaks of a screen, ground and a body; the servo learns handedness and
the camera's foreshortening from its own motion in seconds.

The body is the judge of the ground. Its MEDIUM ratio (achieved speed over what its reference servo map
predicts) labels observed patches under its feet: walking as usual is walkable, a sustained fraction of it is
not. Only a confirmed body observation commits these lessons (`ground.Traversability`, on frozen eye features).
Predicted refusals and unvisited destinations never generate ground labels. The next look vetoes
such ground wherever it appears, the fast loop halts before stepping onto it, and when the body does sink it
walks back to the last firm ground it stood on (carried by the homographies) before the mind is asked at all.

A destination ends as arrived (the point reached the feet), blocked (pushing moved nothing, a jump did not
help, or the ground ahead is known to sink), sunk (the medium collapsed on the way), cut, lost, timed out,
entered (the scene changed while walking INTO an objective) or recovered (the way back reached firm ground);
the outcome goes back to the mind as feedback for its next choice. The mind also refreshes body identity during
long walks. Delayed body observations are reconciled in their original frame and replayed to the present,
independently of when the current destination ends.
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

from agent.ground import BodyTrack, GroundAppearance, GroundMotion, Motion, ServoModel, Traversability
from agent.llm import extract_tool_call
from agent.perception import VisualHistory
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
- Rings are never offered on ground where the body sank or was stopped before. When the context says a step
  ended 'sunk', the body fell into a medium where it can barely move; the ground of that step is such ground.
- The context's objective is the learner's lasting purpose. Copy it into "objective" unchanged unless it was
  reached, or the context says it is clearly impossible, or nothing in the picture and nothing remembered leads
  toward it. When it is out of view, choose ground that would bring it back into view. When the context says the
  body is in a slow medium or nearly unable to move (water, a pit, a corner), THIS STEP's goal is the nearest
  firm ground that is visibly connected: a bank, a ramp, a way out; recovering is a step, not a new purpose, so
  "objective" stays what it was.
- If the objective lies across something the character cannot walk over (water, a fence, a wall, a gap), do not
  walk at it: choose a ring that walks ALONG the obstacle toward the side where a way around is likelier (an
  end of the fence, a bridge, a ramp, a slope), and say which side in "around" ("left", "right", or "none" when
  the way is straight ahead). The picture shows more of that side as the character walks there.
- Also name the ring ON the objective itself (any surface: a door, a bridge, a wall of the building), or null
  when it is not in the picture. The learner carries that identity across steps and camera swings; when the
  context says where the objective went, walk toward it by connected ground even if you cannot see it now. An
  objective one can go INTO (a doorway, an opening, a picture on a wall) is entered by walking into it; the
  learner does that by itself once the character is close, and the context says when the scene changed. When the
  context says the scene just changed because an objective was entered, the character now stands at the way it
  came in: do not name that as the objective again; look for ways further in (other doors, stairs, openings).
- The green box and cross, if present, are the fast tracker's estimate of the controlled body. Check against
  Image 1: body_status="confirmed" if correct, "corrected" and give a new tight avatar box if wrong.
  Give the box and feet as fractions 0..1 of width and height. If the body is hidden or cannot be located,
  use body_status="occluded", with null coordinates. Only use body_status="first_person" when this is
  clearly a view through the controlled character's eyes. A hidden character or a menu is not first person.
- Also say what the character is doing, body_state: "ground" (on solid ground: standing, walking, running, or
  pushing against a wall, a fence or a tree), "slow" (in water or another medium that slows every movement:
  swimming, wading, sinking), "air" (jumping or falling), or "hidden" (not visible, a menu, a dialog). Judge it
  from the picture, not from the context.
- Also say whether an interface element covers part of the screen, overlay: "dialog" (a text box, a message, a
  speech bubble, a sign being read), "menu" (a selection screen, a list of choices, a title), or "none". The
  learner presses buttons to get past dialogs and menus; the world does not respond until they are gone.

Available IDs: {ids} (ring 1 is the nearest to the character's feet, higher numbers are farther)
Context (your previous choices and what happened): {context}
Return exactly this shape; fill every <...> from the picture (no number in this template is a suggestion):
{{"tool":"go","args":{{"candidate":<ring id>,"candidate_at":[<x>,<y>],"objective_candidate":<ring id or null>,
"objective":"<lasting purpose>","goal":"<this step's purpose>","evidence":"<what the chosen ring lies on>",
"around":"<none|left|right>","overlay":"<none|dialog|menu>","body_status":"<confirmed|corrected|occluded|first_person>","body_state":"<ground|slow|air|hidden>",
"avatar":[<left>,<top>,<right>,<bottom>],"avatar_point":[<x>,<y>]}}}}"""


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
    def candidates(cls, frame: np.ndarray, body_box=None, hud=None, veto=(), connected=None, bad=None) -> list[dict]:
        """`connected(point) -> fraction` optionally scores the screen path from the feet; below 0.6 is not offered.
        `bad(point) -> bool` says the ground at the point is known to sink or stop the body: never offered."""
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
                out.append(dict(id=0, point=point, cell=[r, c],
                                ok=(connected is None or connected(point) >= 0.6) and not (bad is not None and bad(point))))
        # rings at the picture's borders end 'lost' as soon as the body moves: never offered
        out = [c for c in out if 0.05 <= c["point"][0] <= 0.95 and c["point"][1] >= 0.08]
        kept = [c for c in out if c["ok"]]
        if len(kept) < 4:                      # nothing around looks walkable (water, a pit): let the mind judge
            kept = out
        if body_box is not None:
            fx, fy = (body_box[0] + body_box[2]) / 2, body_box[3]
            kept.sort(key=lambda c: (c["point"][0] - fx) ** 2 + (c["point"][1] - fy) ** 2)
        for k, c in enumerate(kept):
            c["id"] = k + 1
            del c["ok"]
        return kept

    @staticmethod
    def annotate(frame: np.ndarray, choices: list[dict], objective=None, body_box=None) -> np.ndarray:
        image = frame.copy()
        h, w = image.shape[:2]
        if body_box is not None:
            x0, y0, x1, y1 = np.rint(np.asarray(body_box) * [w, h, w, h]).astype(int)
            cv2.rectangle(image, (x0, y0), (x1, y1), (0, 255, 0), 2)
            cv2.drawMarker(image, ((x0 + x1) // 2, y1), (0, 255, 0), cv2.MARKER_CROSS, 12, 2)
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
             objective=None, bad=None) -> dict | None:
        """Blocking; run it on a worker. Returns dict(point, cell, id, objective, goal, evidence, avatar, avatar_point)."""
        t0 = time.monotonic()
        with self._lock:
            self.calls += 1
            call = self.calls
        choices = self.candidates(frame, body_box, hud, veto, connected, bad)
        cls_grid = self.GRID
        # the objective's own ring is offered even where the ground path is not walkable: it is an identity
        objective_choice = None
        if objective is not None and 0.02 < objective[0] < 0.98 and 0.02 < objective[1] < 0.98:
            objective_choice = dict(id=len(choices) + 1, point=[float(objective[0]), float(objective[1])], cell=[-1, -1])
            choices = choices + [objective_choice]
        annotated = self.annotate(frame, choices, objective, body_box)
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
                at = _num(args.get("candidate_at"), 2)
                if choice is not None and at is not None:
                    # the ring's position is independent evidence of which ring was meant: a copied id fails it
                    if abs(at[0] - choice["point"][0]) > 1.0 / cls_grid[1] or abs(at[1] - choice["point"][1]) > 1.0 / cls_grid[0]:
                        near = min(choices, key=lambda c: (c["point"][0] - at[0]) ** 2 + (c["point"][1] - at[1]) ** 2)
                        if near["cell"] != [-1, -1] and abs(near["point"][0] - at[0]) <= 1.0 / cls_grid[1] \
                                and abs(near["point"][1] - at[1]) <= 1.0 / cls_grid[0]:
                            choice, cid = near, near["id"]              # the position names the ring the words did not
                        else:
                            choice = None
                            error = f"candidate {cid} does not lie at {np.round(at, 2).tolist()}"
                try:
                    oid = int(str(args.get("objective_candidate")).lstrip("#"))
                except (TypeError, ValueError):
                    oid = -1
                obj_choice = next((c for c in choices if c["id"] == oid), None)
                box, feet = _num(args.get("avatar"), 4), _num(args.get("avatar_point"), 2)
                body_status = str(args.get("body_status", "")).lower()
                # Coordinates are independent visual evidence. Some models say "confirmed" while
                # returning a different box; never overwrite that correction with our own estimate.
                if body_status == "confirmed" and body_box is not None and box is None and feet is None:
                    box = np.asarray(body_box, dtype=np.float64).copy()
                if body_status in ("occluded", "first_person"):
                    box = feet = None
                if box is not None and (box[2] - box[0] < 0.01 or box[3] - box[1] < 0.01):
                    box = None
                if box is not None:
                    # the feet are the bottom of the body, whatever point the model named
                    feet = np.array([(box[0] + box[2]) / 2, box[3]])
                elif feet is not None:
                    box = np.array([feet[0] - 0.04, feet[1] - 0.15, feet[0] + 0.04, feet[1]])
                if box is not None:
                    body_status = "confirmed" if body_status == "confirmed" and body_box is not None else "corrected"
                elif body_status != "first_person":
                    body_status = "occluded"
                # A useful body observation must survive an invalid/unavailable destination.
                result = dict(id=cid if choice is not None else 0,
                                  point=None if choice is None else choice["point"],
                                  cell=(-1, -1) if choice is None else tuple(choice["cell"]),
                                  objective_point=None if obj_choice is None else list(obj_choice["point"]),
                                  objective=str(args.get("objective", ""))[:200],
                                  goal=str(args.get("goal", ""))[:200], evidence=str(args.get("evidence", ""))[:300],
                                  avatar=None if box is None else box.tolist(),
                                  avatar_point=None if feet is None else feet.tolist(),
                                  body_status=body_status, no_body=body_status == "first_person",
                                  around=next((k for k in ("left", "right") if k in str(args.get("around", "")).lower()), "none"),
                                  overlay=next((k for k in ("dialog", "menu") if k in str(args.get("overlay", "")).lower()), "none"),
                                  body_state=next((k for k in ("slow", "air", "hidden", "ground")
                                                   if k in str(args.get("body_state", "")).lower()), "unknown"))
                if choice is None and not error:
                    error = f"candidate {args.get('candidate')!r} not offered"
            else:
                error = "no go call"
        except Exception as exc:  # noqa: BLE001
            error = repr(exc)
        dt = time.monotonic() - t0
        with self._lock:
            self.seconds += dt
            self.failures += result is None or result["point"] is None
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
    def __init__(self, point, look: dict, step: int, template, kind: str = "walk") -> None:
        self.point = np.asarray(point, dtype=np.float64)      # normalised, in the CURRENT frame
        self.origin = self.point.copy()
        self.look = look
        self.kind = kind               # walk | return (back to firm ground) | enter (into the objective)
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
        self.reached = -1              # return goals: the step the point was reached without recovery
        self.budget = 160


class _Inst:
    def __init__(self, width: int) -> None:
        self.gm = GroundMotion(width)
        self.body = BodyTrack(width)
        self.hist: deque[Motion] = deque(maxlen=400)
        self.history = VisualHistory(capacity=96)  # exact frames for delayed semantic corrections
        self.goal: _Goal | None = None
        self.pending = None                 # (future, step, frame, patches)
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
        self.gray_seen = None
        self.objective = None           # dict(point, text, born, sigma): the mind's lasting purpose, carried
        self.purpose = ""               # the purpose's words, kept after its point is gone
        self.purpose_step = -1
        self.overlay = "none"           # the mind's word for an interface element covering the screen
        self.overlay_looks = 0          # looks in a row that saw one
        self.overlay_left = 0           # decisions of the button program to get past it
        self.entry_node = -1            # the atlas place the body stood at right after its last entry: the way back out
        self.entry_step = -10**9
        self.objective_side = ""        # where the objective went when its point was last carried
        self.objective_side_step = -1
        self.looks_blind = 0            # looks in a row that saw no ring on the objective
        self.scan_left = 0              # decisions of turning the view to look for the objective
        self.scans = 0
        self.scan_step = -10**9
        self.recent: deque = deque(maxlen=3)   # (node, cell) of the last destinations, for consequences
        self.hazard_marked = False
        # the body's medium
        self.medium = 1.0               # EMA of the medium ratio (1: walking as usual)
        self.slow_for = 0               # consecutive readings of a collapsed medium while the body still moves
        self.good_for = 0               # consecutive readings of a usual medium
        self.sunk = False
        self.sunk_step = -1
        self.returned = False           # the way back was tried for this sinking
        self.last_helper = None         # the button that last restored the pace
        self.last_escape = -10**9
        self.pending_labels: list = []  # (step, patch, walkable), verified against the SAME frame the mind saw
        self.pending_motion: list = []  # (step, stick, velocity): the servo also waits for identity confirmation
        self.pending_ground: list = []  # (step, feet), frames retained by the bounded visual history
        self.look_step = -1             # step of the last look that named the body
        self.body_state = "unknown"     # the mind's word for what the body is doing: ground / slow / air / hidden
        self.slow_looks = 0             # consecutive looks that saw the body in a slow medium
        self.ground_looks = 0           # consecutive looks that saw it on solid ground
        self.last_black = -10**9        # step of the last black frame (a load)
        self.fail_streak = 0            # looks in a row that gave no destination
        self.firm = None                # dict(point, sigma, step): where the feet last stood on usual ground, carried
        self.still_for = 0
        self.reflex_left = 0
        self.reflex_button = 0
        self.reflexes = 0
        self.last_stick = 0
        self.tmap = None                # (score, known) of the current frame's patches, when the memory is ready


class Navigator:
    """Replaces the arbiter in visible mode: frames in, pad out, the mind consulted between destinations."""

    ARRIVE_PX = 10.0           # at the working width
    PASS_PX = 50.0             # a destination at or below the feet line this close aside has been walked over
    NEAR_PX = 45.0             # ask for the next destination when this close, so the body keeps walking
    ENTER_PX = 80.0            # an objective this close to the feet after an arrival is walked into
    GOAL_STEPS = 160           # decisions a destination may take
    RETURN_STEPS = 150         # decisions the way back to firm ground may take
    ENTER_STEPS = 50           # decisions of walking into an objective before giving up
    REQUEST_GAP = 8            # decisions between two looks for one instance
    BODY_LOOK_STEPS = 24       # refresh identity during long walks, without waiting for their destination
    BLOCKED_AFTER = 8          # pushing decisions at a collapsed pace before the buttons are tried
    ESCAPE_AFTER = 80          # crawling decisions before the escape reflex
    ESCAPE_STEPS = 60
    SUNK_ESCAPE_AFTER = 120    # decisions sunk (the way back tried, the mind's picks not helping) before a straight push
    SUNK_ESCAPE_STEPS = 80     # decisions of the push: a body that cannot see the exit goes straight until it finds one
    SUNK_RATIO = 0.55          # medium ratio below which the body is in a slow medium
    SUNK_AFTER = 12            # consecutive slow readings that make it sunk
    RECOVERED_AFTER = 10       # consecutive usual readings (of the smoothed medium) that make it recovered
    FREEZE_AFTER = 15          # still decisions (stick held, or no body) before the buttons are tapped
    REFLEX_STEPS = 12

    def __init__(self, space, n: int, mind: Mind, out: Path, *, log=print, seed: int = 0, width: int = 320,
                 workers: int = 2, eyes=None, device=None) -> None:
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
        self.eyes = eyes                                       # the frozen eyes: .patches(frames) -> (N, gh, gw, D)
        self.trav = Traversability(int(eyes.patch_dim), device, seed) if eyes is not None else None
        self._patches = None                                   # (N, gh, gw, D) of the current frames
        self._medium_rows: list = []                           # the owner's instrument: medium readings per decision
        self.seen_from: dict[int, tuple] = {}                  # atlas place -> (where the objective was seen from it, step)
        self.camera_head = next((k for k, h in enumerate(space.heads) if k != space.axis and h.size > 2), None)
        self.inst = [_Inst(self.width) for _ in range(self.N)]
        self.pool = ThreadPoolExecutor(max_workers=max(1, int(workers)), thread_name_prefix="mind")
        self.step = 0
        self.stats = dict(looks=0, goals=0, arrived=0, blocked=0, cut=0, lost=0, timeout=0, sunk=0, recovered=0,
                          return_failed=0, entered=0, not_entered=0, trials=0, helpers=0, no_body=0, halts=0,
                          reflexes=0, labels_pos=0, labels_neg=0, objective_walks=0)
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

    # -- the traversability memory ----------------------------------------------------------------------------
    def _patch_at(self, grid: np.ndarray, point, below: float = 0.0):
        """The patch feature of `grid` (gh, gw, D) under a normalised point (`below`: a fraction of the height
        further down, for the ground under the feet), or None outside the picture."""
        if grid is None:
            return None
        gh, gw = grid.shape[:2]
        x, y = float(point[0]), float(point[1]) + below
        if not (0.0 <= x < 1.0 and 0.0 <= y < 1.0):
            return None
        return grid[min(gh - 1, int(y * gh)), min(gw - 1, int(x * gw))]

    def _known_bad(self, it: _Inst, point) -> bool:
        """Is the ground at a normalised point of the current frame known to sink or stop the body?"""
        if it.tmap is None:
            return False
        score, known = it.tmap
        gh, gw = score.shape
        x, y = float(point[0]), float(point[1])
        if not (0.0 <= x < 1.0 and 0.0 <= y < 1.0):
            return False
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

    def _verify_evidence(self, it: _Inst, at: int, agree: bool) -> None:
        """A look verifies only its past. A veto is a decision, never a new ground observation."""
        for step, u, v in it.pending_motion:
            if step <= at and agree and it.history.get(step) is not None:
                self.servo.update(u, v)
                self.stats["motion_confirmed"] = self.stats.get("motion_confirmed", 0) + 1
        for step, p, walkable in it.pending_labels:
            if step <= at and agree and self.trav is not None and it.history.get(step) is not None:
                if walkable:
                    self.trav.add_positive(p)
                    self.stats["labels_pos"] += 1
                else:
                    self.trav.add_negative(p)
                    self.stats["labels_neg"] += 1
        for step, feet in it.pending_ground:
            obs = it.history.get(step)
            if step <= at and agree and obs is not None:
                self.ground.update(obs.rgb, feet)
        # A contradicted identity invalidates its unverified continuation too. Neither missing nor
        # contradicted evidence is evidence of recovery: the medium and recovery program survive.
        it.pending_motion = [s for s in it.pending_motion if s[0] > at] if agree else []
        it.pending_labels = [s for s in it.pending_labels if s[0] > at] if agree else []
        it.pending_ground = [s for s in it.pending_ground if s[0] > at] if agree else []

    def _body_state(self, i: int, state: str) -> None:
        """The mind saw what the body is doing. Sinking is its verdict (two looks, or one look with a collapsed
        pace), recovery likewise: the screen-space speed alone cannot tell water from land (sealed: on dry ground
        the feet's speed correlates with the true speed at 0.37, and a swim with strokes reads as fast as a run)."""
        it = self.inst[i]
        it.body_state = state
        if state == "slow":
            it.slow_looks, it.ground_looks = it.slow_looks + 1, 0
        elif state == "ground":
            it.ground_looks, it.slow_looks = it.ground_looks + 1, 0
        if not it.sunk and it.slow_looks >= 2:
            it.sunk, it.sunk_step = True, self.step
            self.stats["sunk_events"] = self.stats.get("sunk_events", 0) + 1
            self.log(f"nav {i}: SUNK (the mind sees the body in a slow medium, {it.slow_looks} looks; medium {it.medium:.2f})")
        elif it.sunk and (it.ground_looks >= 2 or (it.ground_looks >= 1 and it.medium >= 0.6)):
            it.sunk, it.slow_for, it.returned = False, 0, False
            self.log(f"nav {i}: recovered (the mind sees the body on solid ground) after {self.step - it.sunk_step} decisions")

    def _accept_body(self, i: int, res: dict, at: int) -> bool:
        """Apply a semantic measurement immediately, then replay the body's own motion to the present.

        Background homographies carry ground points, not independently moving characters. Comparing a
        past box with a current box also confuses camera motion with a wrong identity.
        """
        it = self.inst[i]
        source = it.history.get(at)
        later = it.history.since(at, self.step)
        if source is None or later is None:
            self.stats["body_stale"] = self.stats.get("body_stale", 0) + 1
            return False
        box, feet = _num(res.get("avatar"), 4), _num(res.get("avatar_point"), 2)
        first_person = res.get("body_status") == "first_person"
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
        self._verify_evidence(it, at, agree)
        self._body_state(i, res.get("body_state", "unknown"))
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
        if first_person:
            it.body.look(None, None)
        elif box is not None and feet is not None:
            it.body.look(box, feet, source.rgb)
            it.body.since_measured = 0      # the semantic measurement belongs exactly to this source frame
        else:
            # An occluded body/menu is unknown, never a made-up first-person body.
            it.body.lose()
            return True
        it.body.prev = source.gray.copy()
        it.history.retrack(at, it.body)
        # Replaying corrects the trajectory, so future lessons must use those corrected endpoints too.
        # The original actions remain causal facts; patches labelled under the old feet are discarded.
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
        self.stats["body_updates"] = self.stats.get("body_updates", 0) + 1
        self.stats["body_replayed_frames"] = self.stats.get("body_replayed_frames", 0) + len(later)
        return True

    def _close(self, i: int, outcome: str, note: str = "") -> None:
        it = self.inst[i]
        g = it.goal
        if g is None:
            return
        if g.kind == "walk" and outcome in ("lost", "timeout") and g.min_dist < 2 * self.ARRIVE_PX:
            outcome = "arrived"                 # it was reached, then hidden by the body or swung out of the picture
        g.outcome = outcome
        if g.helper is not None:
            it.last_helper = g.helper
        self.stats[outcome] = self.stats.get(outcome, 0) + 1
        rec = dict(step=self.step, inst=i, outcome=outcome, kind=g.kind, decisions=self.step - g.born, id=g.look["id"],
                   objective=g.look["objective"], goal=g.look["goal"], origin=np.round(g.origin, 3).tolist(),
                   final=np.round(g.point, 3).tolist(), min_dist_px=round(float(g.min_dist), 1),
                   measured=g.measured, blocked_events=g.blocked_events, helper=g.helper, sigma=round(g.sigma, 3),
                   medium=round(it.medium, 2), note=note)
        if not note and it.crawling >= 20:
            note = "after it the body could barely move"
        it.outcomes.append(dict(objective=g.look["objective"][:80], goal=g.look["goal"][:80], outcome=outcome,
                                decisions=self.step - g.born,
                                **({"around": g.look["around"]} if g.look.get("around", "none") != "none" else {}),
                                **({"note": note} if note else {})))
        if g.kind == "walk":
            it.recent.append((g.node, tuple(g.look.get("cell", (-1, -1)))))
            if outcome in ("timeout", "blocked", "lost", "sunk") and g.node >= 0 and g.look.get("cell", (-1, -1)) != (-1, -1):
                key = (g.node, tuple(g.look["cell"]))
                self.failures[key] = self.failures.get(key, 0) + 1
                if self.failures[key] >= 2 or outcome == "sunk":
                    self.hazards.setdefault(g.node, set()).add(key[1])
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        self.log(f"nav {i}: {outcome} after {self.step - g.born} decisions [{g.kind}]: '{g.look['goal']}' "
                 f"(min {g.min_dist:.0f}px, measured {g.measured}x, blocked {g.blocked_events}, medium {it.medium:.2f})"
                 + (f" - {note}" if note else ""))
        it.goal = None
        it.dir = None

    # -- the loop ------------------------------------------------------------------------------------------
    def observe(self, frames: np.ndarray, feats=None, acted=None, flags=None, hud=None, nodes=None) -> None:
        """After every fleet step: carry every belief through the motion the executed action produced; read the
        body's medium; label the ground under its feet."""
        if self.eyes is not None:
            try:
                self._patches = self.eyes.patches(np.ascontiguousarray(frames))
            except Exception as exc:  # noqa: BLE001
                self._patches = None
                self.log(f"navigator: patches failed: {exc!r}")
        for i in range(self.N):
            it = self.inst[i]
            if nodes is not None:
                it.node = int(nodes[i])
            cut = flags is not None and bool(flags[i] & (FLAG_CUT | FLAG_BLACK))
            if flags is not None and flags[i] & FLAG_BLACK:
                it.last_black = self.step                     # a load: the only cut that is a scene change
            if cut:
                it.gm.reset()
                it.body.lose()
                it.firm = None
                it.pending_labels.clear()
                it.pending_motion.clear()
                it.pending_ground.clear()
            previous_feet = it.body.feet.copy() if it.body.known and it.body.fresh else None
            exclude = [it.body.box] if it.body.known and not it.body.fixed else ()
            m = it.gm.step(frames[i], exclude=exclude, hud=hud)
            it.small = cv2.resize(frames[i], (it.gm.w, it.gm.h), interpolation=cv2.INTER_AREA)
            it.failed = it.failed + 1 if m.failed else 0
            if cut or it.failed >= 6:
                m.cut = True
            it.body.step(it.small, it.gm.prev, m)
            it.hist.append(m)
            it.history.append(self.step, it.small, it.gm.prev, m, it.body)
            # A slow/failed observer must retain the newest evidence, not fill the buffer with expired data.
            for name in ("pending_motion", "pending_labels", "pending_ground"):
                setattr(it, name, [sample for sample in getattr(it, name) if it.history.get(sample[0]) is not None])
            it.still_for = it.still_for + 1 if (m.still and not m.cut) else 0
            if 0 < self.step - it.entry_step <= 30 and it.node >= 0:
                it.entry_node = it.node                         # where the body stands just after coming in
            u = self._u(acted[i]) if acted is not None else np.zeros(2)
            it.last_stick = int(acted[i][self.axis]) if acted is not None else 0
            camera = acted is not None and any(int(acted[i][k]) != 0 for k, h in enumerate(self.space.heads)
                                               if k != self.axis and h.size > 2)
            grid = self._patches[i] if self._patches is not None else None
            if self.trav is not None and grid is not None and self.trav.ready:
                it.tmap = self.trav.score(grid)
            else:
                it.tmap = None
            ratio = None
            velocity = m.relative_velocity(previous_feet, it.body.feet) if it.body.known and it.body.fresh else None
            if velocity is not None and np.linalg.norm(velocity * [it.gm.w, it.gm.h]) > 1.0:
                it.still_for = 0              # a fixed-camera avatar can move against a still background
            if velocity is not None and not camera and np.linalg.norm(u) > 0.3:
                feet = it.body.feet
                v = velocity * [it.gm.w, it.gm.h]
                speed = float(np.linalg.norm(v))
                clean = m.ratio >= 0.5
                ratio = self.servo.medium(u, v)
                # the owner's instrument (never read by the agent): every medium reading, to be joined with the
                # sealed track by a probe; saved at close as visible/medium_rows.npy
                pred_ref = float(np.linalg.norm(u @ self.servo.M_ref)) if self.servo.M_ref is not None else float("nan")
                self._medium_rows.append((self.step, i, float(u[0]), float(u[1]), float(v[0]), float(v[1]), pred_ref,
                                          float("nan") if ratio is None else float(ratio), float(it.medium), float(it.sunk),
                                          float(m.ratio), float(m.shift), float(feet[0]), float(feet[1]),
                                          float(it.body.by_colour), float(it.body.by_template)))
                if clean:
                    if len(it.pending_motion) < it.history.capacity:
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
                    # what usual ground looks like, from under the feet, only while moving as usual with no button
                    usual = it.body_state == "ground" and 0.5 <= ratio <= 2.5 and not helper and not it.sunk
                    # the body labels the ground under its feet
                    if self.trav is not None and grid is not None:
                        p = self._patch_at(grid, feet, below=0.03)
                        if p is not None and len(it.pending_labels) < 400:
                            if usual:
                                it.pending_labels.append((self.step, p, True))
                            elif it.body_state == "slow" and it.sunk and moving:
                                it.pending_labels.append((self.step, p, False))
                    if it.crawling >= 30 and not it.hazard_marked:
                        # the destinations that led here are a consequence to remember from their places
                        it.hazard_marked = True
                        marked = [(n, c) for n, c in list(it.recent)[-2:] if n >= 0 and c != (-1, -1)]
                        for n, c in marked:
                            self.hazards.setdefault(n, set()).add(c)
                        if marked:
                            self.stats["hazards"] = self.stats.get("hazards", 0) + len(marked)
                            self.log(f"nav {i}: crawling; marked {marked} as hazards")
                    elif it.crawling == 0:
                        it.hazard_marked = False
            # the last firm ground: where the feet stood while the medium was usual, carried since
            if ratio is not None and 0.8 <= ratio <= 1.5 and it.body.fresh and not it.sunk:
                it.firm = dict(point=it.body.feet.copy(), sigma=0.01, step=self.step)
            elif it.firm is not None:
                if m.cut:
                    it.firm = None
                else:
                    carried = m.carry(it.firm["point"])
                    if np.linalg.norm(carried - it.firm["point"]) <= 0.3:
                        it.firm["point"] = carried
                    it.firm["sigma"] += 0.003 + (0.03 if m.failed else 0.0)
                    if it.firm["sigma"] > 0.6 or self.step - it.firm["step"] > 600:
                        it.firm = None
            o = it.objective
            if o is not None:
                if m.cut:
                    it.objective = None
                else:
                    carried = m.carry(o["point"])
                    if np.linalg.norm(carried - o["point"]) <= 0.3:
                        o["point"] = carried
                    o["sigma"] += 0.003 + (0.03 if m.failed else 0.0)
                    x, y = o["point"]
                    where = ("in view" if 0 <= x <= 1 and 0 <= y <= 1 else
                             "out of the picture to the " + ("left" if x < 0 else "right" if x > 1 else "far side"))
                    it.objective_side, it.objective_side_step = where, self.step
                    if it.node >= 0:
                        self.seen_from[it.node] = (where, self.step)
                    if o["sigma"] > 3.0 or self.step - o["born"] > 1800:
                        it.objective = None
            g = it.goal
            if g is not None:
                if m.cut:
                    near_obj = (o is not None and it.body.feet is not None and
                                np.linalg.norm((o["point"] - it.body.feet) * [it.gm.w, it.gm.h]) < self.ENTER_PX)
                    loaded = self.step - it.last_black <= 12          # a camera cut near a wall is not an entry
                    if loaded and g.kind in ("enter", "walk"):
                        # a load while walking is an entry of something, whether or not the objective's ring was near
                        text = g.look["objective"] if g.kind == "enter" else ((o or {}).get("text") or it.purpose or g.look["objective"])
                        self._close(i, "entered", note=f"the objective '{text}' was entered: the scene changed")
                        it.objective = None
                        # the way in has been used: the purpose is now whatever lies further in
                        if it.purpose and not it.purpose.startswith("further in"):
                            it.purpose = ("further in from " + it.purpose)[:120]
                        it.objective_side = ""
                        self.seen_from.clear()
                        it.entry_node, it.entry_step = it.node, self.step
                    elif g.kind == "enter":
                        self._close(i, "not_entered", note="the camera cut but the scene did not change")
                    else:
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
                if g.kind == "walk":
                    if g.point[1] > 1.05 and it.body.known and abs(g.point[0] - it.body.feet[0]) * it.gm.w < self.PASS_PX:
                        self._close(i, "arrived")            # it went out under the bottom edge, right behind the feet
                    elif g.point[0] < -0.6 or g.point[0] > 1.6 or g.point[1] > 1.4 or g.point[1] < -0.6:
                        self._close(i, "lost")
                elif g.point[0] < -0.8 or g.point[0] > 1.8 or g.point[1] > 1.6 or g.point[1] < -0.8:
                    self._close(i, "return_failed" if g.kind == "return" else "not_entered",
                                note="the way was lost from the picture")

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
        if 0 <= self.step - it.entry_step < 900 and it.node == it.entry_node:
            notes.append("the character came in through a doorway here " + str(self.step - it.entry_step) +
                         " decisions ago: the nearest doorway leads back out; explore away from it, toward other openings, stairs or rooms")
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
        elif it.purpose:
            # the purpose outlives its screen point: the mind is handed its own last purpose, not a blank
            where = "not in the picture now"
            if it.objective_side and self.step - it.objective_side_step < 3000:
                where += f"; it went {it.objective_side} {self.step - it.objective_side_step} decisions ago"
            mem = self.seen_from.get(it.node)
            if mem is not None and it.node >= 0:
                where += f"; from this very place it was once seen {mem[0]}"
            if it.scans and it.scan_left == 0 and self.step - it.scan_step < 30:
                where += "; the view was just turned to look for it"
            objective = dict(text=it.purpose, where=where)
        return dict(step=self.step, previous=list(it.outcomes), objective=objective, note="; ".join(notes))

    def _synthetic_look(self, goal: str, objective: str) -> dict:
        return dict(id=0, cell=(-1, -1), goal=goal, objective=objective, evidence="", avatar=None, avatar_point=None)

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
                fut, at, seen, seen_grid = it.pending
                it.pending = None
                self.stats["looks"] += 1
                try:
                    res = fut.result()
                except Exception as exc:  # noqa: BLE001
                    res = None
                    self.log(f"nav {i}: mind failed: {exc!r}")
                valid_goal = res is not None and res.get("point") is not None
                it.fail_streak = 0 if valid_goal else min(it.fail_streak + 1, 6)
                if res is not None and self._accept_body(i, res, at) and valid_goal:
                    it.next = (res, at, seen, seen_grid)
            if it.next is not None and it.goal is not None and not it.body.known:
                self._close(i, "lost" if it.goal.kind == "walk" else ("return_failed" if it.goal.kind == "return" else "not_entered"),
                            note="the body was lost from sight")
            if it.next is not None and it.goal is None:
                res, at, seen, seen_grid = it.next
                it.next = None
                later = list(it.hist)[len(it.hist) - (self.step - at):] if self.step - at > 0 else []
                ok = len(later) == self.step - at and not any(m.cut for m in later)
                if ok:
                    gray_seen = it.gm.gray(seen)
                    p = np.asarray(res["point"], dtype=np.float64)
                    for m in later:
                        p = m.carry(p)
                    tmpl = self._template(gray_seen, res["point"])
                    found = self._find(it.gm.prev, tmpl, near=p if -0.5 < p[0] < 1.5 and -0.5 < p[1] < 1.5 else None)
                    inside = -0.15 < p[0] < 1.15 and -0.15 < p[1] < 1.05
                    # at the place the body came in, a destination on the thing the mind names as the objective is
                    # the way back out (nav24: eight entries, eight exits within a hundred decisions each)
                    at_entry = it.node == it.entry_node and self.step - it.entry_step < 900
                    obj_pt = res.get("objective_point")
                    if at_entry and obj_pt is not None and np.linalg.norm((p - np.asarray(obj_pt)) * [it.gm.w, it.gm.h]) < 70:
                        found, inside = None, False
                        self.stats["way_in_vetoed"] = self.stats.get("way_in_vetoed", 0) + 1
                        self.log(f"nav {i}: a step onto the way back out was refused")
                    if found is not None:
                        it.goal = _Goal(found, res, self.step, tmpl)
                        it.goal.measured = 1
                    elif inside or not later:
                        it.goal = _Goal(p, res, self.step, tmpl)
                        it.goal.sigma = 0.01 + 0.004 * len(later)
                    else:
                        self.stats["stale"] = self.stats.get("stale", 0) + 1
                        self.log(f"nav {i}: look discarded (carried out of the picture during {len(later)} decisions)")
                    text = str(res.get("objective", "")).strip()
                    if text and "learned" not in text.lower():
                        it.purpose, it.purpose_step = text[:120], self.step
                    it.looks_blind = 0 if res.get("objective_point") is not None else it.looks_blind + 1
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
            g = it.goal
            # 2. the body sank on the way: the ground it was walking to is the lesson; walk back to firm ground
            if it.sunk:
                if g is not None and g.kind == "walk" and g.born <= it.sunk_step:
                    # Only witnessed ground under the body is labelled, after identity confirmation.
                    self._close(i, "sunk", note="the body sank into a medium where it can barely move")
                    g = None
                if g is None and not it.returned and it.firm is not None and it.body.known and self.servo.ready \
                        and -0.3 < it.firm["point"][0] < 1.3 and -0.3 < it.firm["point"][1] < 1.3:
                    it.goal = g = _Goal(it.firm["point"], self._synthetic_look("back to the firm ground the body came from", ""),
                                        self.step, None, kind="return")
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
                    and self.servo.ready and not it.sunk and it.objective["sigma"] < 0.3):
                q = it.objective["point"]
                feet = it.body.feet
                dist = float(np.linalg.norm((q - feet) * [it.gm.w, it.gm.h]))
                inside = 0.05 < q[0] < 0.95 and 0.05 < q[1] < 0.95
                on_bad = self._known_bad(it, feet + [0.0, 0.03])
                if inside and dist > self.NEAR_PX and (on_bad or (not self._known_bad(it, q) and self._path_bad(it, feet, q) == 0.0)) \
                        and (not self.ground.ready or self.ground.connected(it.small, feet, q, it.body.box) >= 0.6):
                    it.goal = g = _Goal(q, self._synthetic_look("toward the objective " + it.objective["text"][:60], it.objective["text"]),
                                        self.step, self._template(it.gm.prev, q))
                    g.node = it.node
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
            # 4. ask the mind when there is nothing to walk to, or the destination is nearly reached
            near = g is not None and g.kind == "walk" and it.body.known and \
                np.linalg.norm((g.point - it.body.feet) * [it.gm.w, it.gm.h]) < self.NEAR_PX
            body_due = self.step - it.last_request >= self.BODY_LOOK_STEPS
            if (it.pending is None and (it.next is None or body_due) and it.scan_left == 0
                    and self.step - it.last_request >= self.REQUEST_GAP * (1 + it.fail_streak)
                    and (g is None or near or not it.body.known or body_due)):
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
                veto = set(self.hazards.get(it.node, set()))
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

                        def bad(point, _sc=score, _kn=known, _f=feet, _gh=gh, _gw=gw):
                            pts = [point] + [(_f[0] + (point[0] - _f[0]) * t, _f[1] + (point[1] - _f[1]) * t) for t in (0.5, 0.75, 0.9)]
                            for x, y in pts:
                                if 0.0 <= x < 1.0 and 0.0 <= y < 1.0:
                                    r, c = min(_gh - 1, int(y * _gh)), min(_gw - 1, int(x * _gw))
                                    if _kn[r, c] and _sc[r, c] < Traversability.BAD:
                                        return True
                            return False
                obj = None if it.objective is None else it.objective["point"].copy()
                fut = self.pool.submit(self.mind.look, frame, self._context(i), body, hm, veto, connected, obj, bad)
                it.pending = (fut, self.step, frame, None)
                it.last_request = self.step
            # 5. walk
            a = actions[i]
            g = it.goal
            if g is not None and self.step - g.born > g.budget and not (it.body.known and self.servo.ready):
                self._close(i, "timeout" if g.kind == "walk" else ("return_failed" if g.kind == "return" else "not_entered"),
                            note="ran out of time with the body unknown")
                g = None
            if it.overlay_left > 0 and self.buttons:
                it.overlay_left -= 1
                b = self.buttons[((it.overlay_looks - 1) // 3) % len(self.buttons)]
                a[b] = 1 if self.step % 3 == 0 else 0
                it.last_request = min(it.last_request, self.step - self.REQUEST_GAP)
                continue
            if it.scan_left > 0:
                it.scan_left -= 1
                if it.scan_left == 5:
                    a[self.camera_head] = 1                       # the same tap each time: the view sweeps one way round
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
                    continue
            sunk_long = (it.sunk and (it.returned or it.firm is None) and self.step - it.sunk_step >= self.SUNK_ESCAPE_AFTER
                         and self.step - it.last_escape >= self.SUNK_ESCAPE_AFTER and (g is None or g.kind == "walk"))
            if it.escape_left == 0 and (it.crawling >= self.ESCAPE_AFTER or sunk_long):
                # nothing the servo does moves the body (water, a pit, a corner), or the sinking persists whatever
                # the mind picks: push one way with a button tapped for a while, a new direction every time; a
                # body that cannot see the exit goes straight until it finds one, then the mind looks again
                it.escape_left = self.SUNK_ESCAPE_STEPS if sunk_long else self.ESCAPE_STEPS
                it.escape_dir = 2 if it.escapes == 0 else (it.escape_dir + 3) % 8      # away from the camera first
                it.escapes += 1
                it.last_escape = self.step
                self.stats["escapes"] = self.stats.get("escapes", 0) + 1
                self.log(f"nav {i}: escape {it.escapes} ({'sunk' if sunk_long else 'crawling'}), direction {it.escape_dir}")
                if g is not None:
                    self._close(i, "blocked", note="escaping by a straight push")
                    g = None
            if it.escape_left > 0:
                it.escape_left -= 1
                a[self.axis] = self._stick_index(it.escape_dir)
                if self.buttons:
                    a[self.buttons[(it.escapes - 1) % len(self.buttons)]] = 1 if self.step % 3 == 0 else 0
                if not it.sunk and it.crawling == 0 and self.step - it.last_escape > 10:
                    it.escape_left = 0                                # the medium is usual again: the push worked
                if it.escape_left == 0:
                    it.crawling = 0
            elif g is not None and it.body.known and self.servo.ready:
                feet = it.body.feet
                e = (g.point - feet) * [it.gm.w, it.gm.h]
                dist = float(np.linalg.norm(e))
                g.min_dist = min(g.min_dist, dist)
                at_point = dist < self.ARRIVE_PX or (0.0 < e[1] < 40.0 and abs(e[0]) < self.PASS_PX)
                if g.kind == "walk" and at_point:
                    self._close(i, "arrived")
                    # an objective right here is walked into until the scene changes
                    o = it.objective
                    if o is not None and 0.0 <= o["point"][0] <= 1.0 and 0.0 <= o["point"][1] <= 1.0:
                        od = float(np.linalg.norm((o["point"] - feet) * [it.gm.w, it.gm.h]))
                        way_ok = (not self.ground.ready or it.small is None or
                                  self.ground.connected(it.small, feet, o["point"], it.body.box) >= 0.6)
                        at_entry = it.node == it.entry_node and self.step - it.entry_step < 900
                        if od < self.ENTER_PX and not self._known_bad(it, o["point"]) and way_ok and not at_entry:
                            it.goal = _Goal(o["point"], self._synthetic_look("into " + o["text"][:60], o["text"]), self.step,
                                            self._template(it.gm.prev, o["point"]), kind="enter")
                            it.goal.budget = self.ENTER_STEPS
                            it.goal.node = it.node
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
                    if g.trial is not None:
                        g.trial_pace[g.trial] = 0.7 * g.trial_pace.get(g.trial, closed) + 0.3 * closed
                    elif g.helper is None and self.step - g.born > 4 and g.kind == "walk" and not it.sunk:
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
                            if g.blocked_events >= 2 and g.kind != "return":
                                self._close(i, "blocked" if g.kind == "walk" else "not_entered")
                                continue
                elif g.slow >= self.BLOCKED_AFTER and self.buttons and g.kind == "enter" and not it.sunk:
                    self._close(i, "not_entered", note="walking into the objective was blocked (no jump while entering)")
                    continue
                elif g.slow >= self.BLOCKED_AFTER and self.buttons:
                    beyond_known = not (g.kind == "walk" and not it.sunk)     # a walk on firm ground: only into known ground
                    if g.kind == "walk" and it.tmap is not None and not it.sunk and not self._known_bad(it, feet + [0.0, 0.03]):
                        score, known = it.tmap
                        gh, gw = score.shape
                        beyond_known = False
                        for px_ahead in (30.0, 50.0):
                            q = feet + e / max(dist, 1e-6) * px_ahead / [it.gm.w, it.gm.h]
                            if 0.0 <= q[0] < 1.0 and 0.0 <= q[1] < 1.0:
                                r_, c_ = min(gh - 1, int(q[1] * gh)), min(gw - 1, int(q[0] * gw))
                                if known[r_, c_] and score[r_, c_] >= 0.6:
                                    beyond_known = True
                    if beyond_known:
                        g.trial, g.trial_left, g.pace, g.slow = 0, 10, 0.0, 0
                        self.stats["trials"] += 1
                    else:
                        # the way is blocked and what lies beyond is not ground the body has walked: a jump there
                        # would be a leap into the unknown (live: over a fence into the moat, every run)
                        self.stats["unknown_beyond"] = self.stats.get("unknown_beyond", 0) + 1
                        self._close(i, "blocked", note="blocked, and the ground beyond the obstacle is not known to be walkable")
                        continue
                d = self.servo.choose(e, current=it.dir if it.hold > 0 else None, margin=0.10)
                # the ground one step ahead is known to sink the body: do not take the step
                if g.kind == "walk" and not it.sunk and it.tmap is not None and dist > 2 * self.ARRIVE_PX \
                        and not self._known_bad(it, feet + [0.0, 0.03]):
                    pred = self.servo.predict(ServoModel.DIRS[d])
                    pn = np.linalg.norm(pred)
                    if pn > 0.5:
                        ahead = feet + pred / pn * 14.0 / [it.gm.w, it.gm.h]
                        if self._known_bad(it, ahead) or self._known_bad(it, feet + pred / pn * 28.0 / [it.gm.w, it.gm.h]):
                            self.stats["halts"] += 1
                            self._close(i, "blocked", note="the ground ahead looks like ground where the body sank before")
                            continue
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
            cv2.putText(im, f"[{g.kind}] " + g.look["goal"][:56], (4, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        st = f"step {self.step} servo {'ready' if self.servo.ready else 'learning'} n={self.servo.n} medium {it.medium:.2f}" \
             f"{' SUNK' if it.sunk else ''} arrived {self.stats['arrived']} sunk {self.stats['sunk']} rec {self.stats['recovered']} " \
             f"entered {self.stats['entered']} halts {self.stats['halts']}"
        cv2.putText(im, st, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 0), 1)
        self.film.write(im)

    # -- bookkeeping ------------------------------------------------------------------------------------------
    def summary(self) -> dict:
        return dict(**self.stats, servo=self.servo.summary(), normal_pace=round(self.normal_pace, 2),
                    hazard_places=len(self.hazards), ground_samples=self.ground.samples,
                    traversability=None if self.trav is None else self.trav.summary(),
                    medium=[round(it.medium, 2) for it in self.inst], sunk_now=[it.sunk for it in self.inst],
                    mind_calls=self.mind.calls, mind_seconds=round(self.mind.seconds / max(1, self.mind.calls), 2),
                    mind_failures=self.mind.failures, body=[it.body.summary() for it in self.inst])

    def save(self) -> None:
        (self.out / "navigator.json").write_text(
            json.dumps(dict(servo=self.servo.state(), stats=self.stats,
                            hazards={str(k): sorted(v) for k, v in self.hazards.items()}), indent=1), encoding="utf-8")
        if self.trav is not None:
            np.savez(self.out / "traversability.npz", **self.trav.state())
        if self._medium_rows:
            np.save(self.out / "medium_rows.npy", np.array(self._medium_rows, dtype=np.float64))

    def close(self) -> None:
        self.pool.shutdown(wait=False, cancel_futures=True)
        if self.film is not None:
            self.film.release()
            self.film = None
        self.save()


__all__ = ["Mind", "Navigator"]
