"""Frame-only navigation with a learned controller and memory of its own consequences.

A slow planner chooses concrete visual targets; a separate observer measures the body.
The fast loop carries both through visual motion and learns steering from confirmed tracks.
Controller experiments retain measured, camera-compensated effects across situations.
Executed approaches retain before/after images; a scene transition is a consequence to
inspect, never automatically a success. The planner retrieves those episodes and visible
instructions when deciding what to try next.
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

from agent.ground import BodyTrack, DepthGround, GroundAppearance, GroundMotion, Motion, ServoModel, Traversability, VideoBodyTrack
from agent.experience import Experience
from agent.motor_memory import MotorMemory
from agent.llm import extract_tool_call
from agent.perception import BodyObserver, TargetObserver, VisualHistory
from agent.replay import FLAG_BLACK, FLAG_CUT

_SYSTEM = """You are the eyes and intentions of a learner in an unfamiliar interactive 3D world. You see only the
screen: no manual, no map, no memory of other games. You choose WHERE the controlled character should walk next;
another part of the learner works the controller. Reply with one JSON object and nothing else."""

_PROMPT = """Image 1 is the current screen. Image 2 marks candidate destinations on the SAME screen.
Any later image is remembered experience, NOT the current screen.
Numbered rings and colored crosses are your own annotations, never game objects.

Explore this unfamiliar world, discover useful interactions and accomplish the challenges it presents.
Prefer accessible openings and connected paths into new spaces over scenery, roofs or distant decorations.
Choose one numbered ring on connected ground to approach a SPECIFIC visible thing worth investigating.
Give that thing's ring as objective_candidate (it can be on any surface), or null if hidden.
Name that concrete thing in objective: distinguish its appearance and location. A vague phrase like
"explore further" is not a target. Keep pursuing it across views while making progress. After repeated
failures, inspect a different approach or try another untested thing. Use your remembered consequences.
If memory contains exploration_goal, it is your continuing larger goal. Choose steps that find and use
that remembered crossing, rather than replacing it with nearby scenery. If it is hidden and no useful
approach is visible, set intent="look" and candidate=null to turn the view and search for it.
Do not repeatedly approach the same thing and call that progress. Reaching ground is only an approach;
testing an object may require contact or a controller experiment. Set intent="test" to investigate an
object at close range, or "walk" for ordinary travel. The body learns which buttons help through trials.
Read visible messages for clues. Do not assume game rules, routes, controls, or hidden destinations from
recognizing the game. An unfamiliar object is worth investigating even if it is not an obvious doorway.
A scene change is NOT necessarily progress: compare the remembered before/after images to distinguish
a new place, a return to an old place, and a setback. Choose an untried alternative when in a loop.

The chosen ground must connect to the body: go around walls, water, gaps and cliffs. Choose a point along
the accessible path, not beyond an obstacle. Set around="left" or "right" when going around one.
If the body is swimming or trapped, first find a visible way to firm ground while retaining the target.
If a target is out of view, choose a step that reveals it; do not claim to see it.

Judge body_state: "ground", "slow" (swimming/sinking), "air", or "hidden".
body_status is "visible", "occluded", or "first_person" ONLY for a view through its eyes.
overlay is "dialog", "menu", or "none". The body will experiment with buttons to dismiss an overlay.
If there is a message, copy its readable content into message; otherwise use an empty string. These
observed instructions will be remembered. Never invent missing or unreadable text.

Available ring IDs: {ids}
Your observed experience and current intention: {context}
Return one JSON object:
{{"tool":"go","args":{{"candidate":<ring>,"objective_candidate":<ring or null>,
"objective":"<specific target>","goal":"<next approach and why>","evidence":"<visible ground at ring>",
"intent":"<walk|test|look>","around":"<none|left|right>","overlay":"<none|dialog|menu>","message":"<visible text>",
"body_status":"<visible|occluded|first_person>","body_state":"<ground|slow|air|hidden>"}}}}"""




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
        self.search = {}
        self._lock = threading.Lock()
        self.body_observer = BodyObserver(llm)
        self.target_observer = TargetObserver(llm)
        self.body_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="body-observer")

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
                                connected=connected is None or connected(point) >= 0.6,
                                bad=bad is not None and bad(point)))
        # rings at the picture's borders end 'lost' as soon as the body moves: never offered
        out = [c for c in out if 0.05 <= c["point"][0] <= 0.95 and c["point"][1] >= 0.08]
        kept = [c for c in out if c["connected"] and not c["bad"]]
        if len(kept) < 4:
            kept = [c for c in out if not c["bad"]]  # unfamiliar ground is allowed; learned hazards stay excluded
        if body_box is not None:
            fx, fy = (body_box[0] + body_box[2]) / 2, body_box[3]
            kept.sort(key=lambda c: (c["point"][0] - fx) ** 2 + (c["point"][1] - fy) ** 2)
        for k, c in enumerate(kept):
            c["id"] = k + 1
            del c["connected"], c["bad"]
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
             objective=None, bad=None, patches=None, body_track=None) -> dict | None:
        """Blocking; run it on a worker. Returns dict(point, cell, id, objective, goal, evidence, avatar, avatar_point)."""
        t0 = time.monotonic()
        with self._lock:
            self.calls += 1
            call = self.calls
        body_future = self.body_pool.submit(self.body_observer.look, frame)
        remembered, evidence = {}, []
        if getattr(self, "experience", None) is not None:
            remembered, evidence = self.experience.recall(frame, limit=2, actor=context.get("actor", 0))
            context = dict(context, memory=remembered)
        independent_body = body_future.result()
        body_reading = independent_body
        if body_track is not None:
            # Persistent video identity supplies this frame's geometry. The independent
            # observer remains separate evidence for confirming learning, not a reseed.
            body_reading = dict(independent_body, avatar=body_track["box"], avatar_point=body_track["feet"],
                                feet_clipped=body_track["clipped"],
                                body_status="corrected" if body_track["feet"] is not None else "occluded")
            body_box = body_track["box"]
        observed_box = _num(body_reading.get("avatar"), 4)
        feet_clipped = bool(body_reading.get("feet_clipped", False))
        observed_feet = None
        geometry = None
        if observed_box is not None and np.all(observed_box[2:] > observed_box[:2]):
            body_box = observed_box
            observed_feet = None if feet_clipped else np.array([(body_box[0] + body_box[2]) / 2, body_box[3]])
            if getattr(self, "depth", None) is not None and observed_feet is not None:
                geometry = self.depth.snapshot(frame, observed_feet, body_box)
            ground = getattr(self, "ground", None)
            if ground is not None and ground.ready and observed_feet is not None:
                def connected(point):
                    return ground.connected(frame, observed_feet, point, body_box)
        if geometry is not None:
            obstacles = geometry["blocked"]
            def bad(point, _prior=bad):
                x, y = point
                obstacle = (0 <= x < 1 and 0 <= y < 1
                            and obstacles[int(y * obstacles.shape[0]), int(x * obstacles.shape[1])])
                return bool(obstacle or (_prior is not None and _prior(point)))
        path_rows = max(8, round(40 * frame.shape[0] / frame.shape[1]))
        blocked_path = None if bad is None else np.array([
            [bad(((x + 0.5) / 40, (y + 0.5) / path_rows)) for x in range(40)] for y in range(path_rows)])
        choices = self.candidates(frame, body_box, hud, veto, connected, bad)
        backtracks = [p for rec in remembered.get("backtracks", [])
                      for p in (rec.get("target_now"), rec.get("objective_now")) if p is not None]
        exhausted = [r["point"] for r in remembered.get("exhausted_targets", [])]
        veto_targets = backtracks + exhausted
        def returning(point, targets=None):
            scale = np.array([1.0, frame.shape[0] / frame.shape[1]])
            return any(np.linalg.norm((np.asarray(point) - p) * scale) < 0.16
                       for p in (backtracks + exhausted if targets is None else targets))
        alternatives = [c for c in choices if not returning(c["point"])]
        if len(alternatives) >= 3:
            choices = alternatives
        else:
            backtracks = []  # an explored route remains available when this view offers no alternative
        if objective is not None and returning(objective):
            objective = None
        # the objective's own ring is offered even where the ground path is not walkable: it is an identity
        objective_choice = None
        if objective is not None and 0.02 < objective[0] < 0.98 and 0.02 < objective[1] < 0.98:
            objective_choice = dict(id=max((c["id"] for c in choices), default=0) + 1,
                                    point=[float(objective[0]), float(objective[1])], cell=[-1, -1])
            choices = choices + [objective_choice]
        parent_goal = remembered.get("exploration_goal")
        actor = context.get("actor", 0)
        search_key = parent_goal["episode"] if parent_goal is not None else ("region", remembered.get("region", {}).get("id", 0))
        previous, attempts = self.search.get(actor, (None, 0))
        attempts = attempts if previous == search_key else 0
        change_vantage = attempts >= 7
        if change_vantage:
            def open_ground(candidate):
                if observed_feet is None or candidate["cell"] == [-1, -1] or returning(candidate["point"], veto_targets):
                    return False
                point = np.asarray(candidate["point"])
                distance = np.linalg.norm((point - observed_feet) * [1.0, frame.shape[0] / frame.shape[1]])
                if not 0.12 <= distance <= 0.35:
                    return False
                line = np.linspace(observed_feet, point, 24)
                line = line[~((line[:, 0] >= body_box[0]) & (line[:, 0] <= body_box[2])
                              & (line[:, 1] >= body_box[1]) & (line[:, 1] <= body_box[3]))]
                if len(line) < 4 or (bad is not None and any(bad(p) for p in line)):
                    return False
                supported = connected is not None and connected(point) >= 0.6
                if geometry is not None:
                    h, w = geometry["ground"].shape
                    xy = np.clip((line * [w, h]).astype(int), [0, 0], [w - 1, h - 1])
                    supported |= float(geometry["ground"][xy[:, 1], xy[:, 0]].mean()) >= 0.8
                return supported
            choices = [c for c in choices if open_ground(c)]
        landmark = None
        if parent_goal is not None and not change_vantage and patches is not None and getattr(self, "eyes", None) is not None:
            landmark = self.experience.landmark(parent_goal["episode"], patches, self.eyes,
                                                body_box=body_box, hud=hud)
            if landmark is not None:
                landmark = dict(landmark, candidate=max((c["id"] for c in choices), default=0) + 1)
                choices = choices + [dict(id=landmark["candidate"], point=landmark["point"], cell=[-1, -1])]
                context = dict(context, landmark_proposal=landmark)
        annotated = self.annotate(frame, choices)
        images = [frame, annotated]
        images.extend(evidence)
        prompt = _PROMPT.format(ids=[c["id"] for c in choices],
                                context=json.dumps(context, ensure_ascii=False, default=str))
        if change_vantage:
            prompt += ("\nRecent searches or rejected targets have not found a useful next interaction. This turn's "
                       "rings are nearby connected ground away from remembered veto targets. Choose one with intent=walk "
                       "to change the body's vantage point and inspect another view. Leave objective_candidate=null; "
                       "this step does not claim the remembered object is visible. If there are no rings, use intent=look.")
        if landmark is not None:
            prompt += ("\nThe landmark_proposal ring resembles the image patch at your previously used crossing. "
                       "It may show the enclosing structure while the small target itself is too far away to see. "
                       "Inspect that part of the current screen and choose a ground ring along a connected approach "
                       "to investigate it. The resemblance does not prove object identity or that the ring is walkable. "
                       "If an obstacle intervenes, choose a path around it. Keep the remembered crossing as the larger goal.")
        reply, result, error = "", None, None
        try:
            reply = self.llm.chat([{"role": "system", "content": _SYSTEM}, {"role": "user", "content": prompt}],
                                  images, max_tokens=480, temperature=0.2,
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
                reused = next((r for r in remembered.get("forward_crossings", [])
                               if r.get("target_now") is not None and not r.get("destination_active")
                               and r.get("confidence", 0) >= 0.5), None)
                if reused is not None and args.get("body_state") == "ground" and args.get("overlay", "none") == "none":
                    # Reuse an executed approach that revealed a deeper region, whenever its source
                    # geometry is recognized. This is a learned destination, never a recorded route.
                    choice = dict(point=reused["target_now"], cell=[-1, -1])
                    obj_choice = dict(point=reused.get("objective_now") or reused["target_now"])
                    args = dict(args, objective=reused["objective"], goal=reused["goal"], intent="test")
                    cid = 0
                else:
                    reused = None
                seeking = False
                parent = remembered.get("exploration_goal")
                if parent is not None and reused is None and args.get("body_state") == "ground" and args.get("overlay", "none") == "none":
                    if not change_vantage:
                        seeking = True
                        args = dict(args, objective=parent["next_crossing"], intent="test",
                                    goal="find and approach the previously used crossing: " + parent["next_crossing"])
                target_reading = None
                context_reading = None
                if (args.get("objective") and args.get("overlay", "none") == "none"
                        and (not change_vantage or reused is not None)
                        and (not feet_clipped or args.get("body_status") == "first_person")):
                    reference_id = reused["episode"] if reused is not None else parent["episode"] if seeking else None
                    reference = None if reference_id is None else self.experience.departure_image(reference_id)
                    target_reading = self.target_observer.look(
                        frame, str(args["objective"]), reference=reference,
                        proposal=None if obj_choice is None else obj_choice["point"])
                if (parent is not None and reused is None and not feet_clipped and observed_feet is not None
                        and args.get("body_state") == "ground" and args.get("overlay", "none") == "none"
                        and (target_reading is None or target_reading["visibility"] != "visible")):
                    reference = self.experience.departure_image(parent["episode"])
                    if reference is not None:
                        context_reading = self.target_observer.context(frame, parent["next_crossing"], reference)
                body_status = str(args.get("body_status", "")).lower()
                if args.get("message") and getattr(self, "experience", None) is not None:
                    self.experience.remember_message(frame, str(args["message"]))
                box, feet = _num(body_reading.get("avatar"), 4), _num(body_reading.get("avatar_point"), 2)
                body_status = "first_person" if body_status == "first_person" and (box is None or feet_clipped) else body_reading["body_status"]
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
                                  target_evidence=target_reading,
                                  recalled_crossing=None if reused is None else reused["episode"],
                                  change_vantage=change_vantage and reused is None,
                                  landmark_proposal=landmark,
                                  backtracks=backtracks,
                                  objective=str(args.get("objective", ""))[:200],
                                  intent=args["intent"] if args.get("intent") in ("test", "look") else "walk",
                                  message=str(args.get("message", ""))[:1200],
                                  goal=str(args.get("goal", ""))[:200], evidence=str(args.get("evidence", ""))[:300],
                                  avatar=None if box is None else box.tolist(),
                                  avatar_point=None if feet is None else feet.tolist(),
                                  body_status=body_status, no_body=body_status == "first_person",
                                  body_reply=body_reading.get("body_reply"), body_error=body_reading.get("body_error"),
                                  independent_body=independent_body, body_tracking=body_track,
                                  around=next((k for k in ("left", "right") if k in str(args.get("around", "")).lower()), "none"),
                                  overlay=next((k for k in ("dialog", "menu") if k in str(args.get("overlay", "")).lower()), "none"),
                                  body_state=next((k for k in ("slow", "air", "hidden", "ground")
                                                   if k in str(args.get("body_state", "")).lower()), "unknown"))
                if choice is None and not error and result["intent"] != "look":
                    error = f"candidate {args.get('candidate')!r} not offered"
                if target_reading is not None:
                    result["objective_point"] = target_reading.get("point")
                    result["target_box"] = target_reading.get("box")
                    if result["target_box"] is not None:
                        extents = np.asarray(result["target_box"])
                        if np.prod(extents[2:] - extents[:2]) < 0.2 and result["intent"] != "look":
                            # A bounded, visible object that has been approached is an interaction
                            # opportunity. Its controls are discovered by the body, not named by the VLM.
                            result["intent"] = "test"
                    if result["target_box"] is not None and hud is not None:
                        hh, ww = hud.shape
                        x0, y0, x1, y1 = np.rint(np.asarray(result["target_box"]) * [ww, hh, ww, hh]).astype(int)
                        patch = hud[max(0,y0):min(hh,y1+1), max(0,x0):min(ww,x1+1)]
                        if patch.size and patch.mean() > 0.3:
                            target_reading["visibility"] = "interface"
                            result["objective_point"] = result["point"] = None
                            result["target_rejected"] = "the target stays fixed on the screen while the world moves"
                    if result.get("target_box") is not None and box is not None:
                        target_box = np.asarray(result["target_box"])
                        overlap = np.maximum(0, np.minimum(target_box[2:], box[2:]) - np.maximum(target_box[:2], box[:2])).prod()
                        target_area = (target_box[2:] - target_box[:2]).prod()
                        if overlap / max(1e-8, target_area) > 0.5:
                            result["objective_point"] = result["point"] = None
                            result["target_rejected"] = "the proposed target is mostly covered by the controlled body; inspect another view"
                    if seeking:
                        if target_reading["visibility"] != "visible" or result.get("target_rejected"):
                            result["point"] = result["objective_point"] = result["target_box"] = None
                            result["intent"] = "look"
                            result["goal"] = "search the view for the remembered crossing"
                if result["point"] is not None and box is not None:
                    p = result["point"]
                    if box[0] <= p[0] <= box[2] and box[1] <= p[1] <= box[3]:
                        result["point"] = None
                        error = "the chosen destination lies on the freshly observed body"
                ground = getattr(self, "ground", None)
                if (ground is not None and ground.ready and box is not None and result.get("target_box") is not None
                        and not result.get("target_rejected") and result["body_state"] == "ground"):
                    path = ground.waypoint(frame, feet, result["target_box"], box, blocked_path)
                    if path is not None:
                        result["point"], result["cell"] = path["point"], (-1, -1)
                        result["ground_path"] = path
                        error = None
                if any(p is not None and returning(p, veto_targets) for p in (result["objective_point"], result["point"])):
                    result["target_rejected"] = "the grounded target or approach matches a remembered return or exhausted attempt"
                if result.get("target_rejected"):
                    result["point"] = result["objective_point"] = result["target_box"] = None
                    result["intent"], result["change_vantage"] = "look", False
                    result["goal"] = "search for another visible object or a connected approach from a different view"
                    result.pop("ground_path", None)
                    error = None
                if change_vantage and reused is None and result["body_state"] == "ground" and result["overlay"] == "none":
                    choice = next((c for c in choices if c["id"] == cid), choices[0] if choices else None) if box is not None else None
                    result.update(id=0 if choice is None else choice["id"],
                                  point=None if choice is None else choice["point"],
                                  cell=(-1, -1) if choice is None else tuple(choice["cell"]),
                                  objective_point=None, target_box=None, change_vantage=choice is not None,
                                  intent="look" if choice is None else "walk",
                                  objective=parent["next_crossing"] if parent is not None else "",
                                  goal="search for connected open ground" if choice is None else
                                  "change vantage along observed connected ground to inspect other objects")
                    result.pop("target_rejected", None)
                    error = None
                if context_reading is not None:
                    result["context_evidence"] = context_reading
                    if (context_reading.get("visibility") == "visible" and context_reading.get("box") is not None
                            and ground is not None and ground.ready and feet is not None and box is not None):
                        path = ground.waypoint(frame, feet, context_reading["box"], box, blocked_path)
                        if (path is not None and not returning(path["point"], backtracks)
                                and np.linalg.norm((np.asarray(path["point"]) - feet)
                                                   * [frame.shape[1], frame.shape[0]]) >= 0.1 * frame.shape[1]):
                            # A matching surrounding surface supports a short investigation, not
                            # target identity or an interaction. Exact-object grounding is retried after travel.
                            result.update(id=0, point=path["point"], cell=(-1, -1), ground_path=path,
                                          objective=parent["next_crossing"], objective_point=None, target_box=None,
                                          intent="walk", change_vantage=True, context_approach=True,
                                          goal="approach the observed surroundings of the remembered target: "
                                               + context_reading["description"])
                            result.pop("target_rejected", None)
                            error = None
                if feet_clipped and body_status != "first_person" and result["overlay"] == "none":
                    result.update(point=None, objective_point=None, target_box=None, intent="look", change_vantage=False,
                                  goal="adjust the view until the body's feet and nearby ground can be observed")
                    error = None
                result["feet_clipped"] = feet_clipped
                if result["body_state"] == "ground" and result["overlay"] == "none":
                    searching = result["point"] is None or result["intent"] == "look" or result.get("change_vantage", False)
                    self.search[actor] = (search_key, attempts + 1 if searching and not result.get("change_vantage") else 0)
            else:
                error = "no go call"
        except Exception as exc:  # noqa: BLE001
            error = repr(exc)
        dt = time.monotonic() - t0
        with self._lock:
            self.seconds += dt
            self.failures += result is None or (result["point"] is None and result["intent"] != "look")
        if self.out is not None:
            from PIL import Image
            stem = f"look_{call:05d}"
            Image.fromarray(annotated).save(self.out / f"{stem}.png")
            if geometry is not None:
                inspected = frame.copy()
                mask = geometry["blocked"]
                inspected[mask] = (0.45 * inspected[mask] + 0.55 * np.array([255, 30, 30])).astype(np.uint8)
                Image.fromarray(inspected).save(self.out / f"{stem}_geometry.png")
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
        self.helper: int | None = None # a button that restored the pace: kept for the rest of the way
        self.node = -1                 # the atlas place the mind was looking from when it chose this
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


class _Inst:
    def __init__(self, width: int) -> None:
        self.gm = GroundMotion(width)
        self.body = BodyTrack(width)
        self.video = None
        self.video_started = None
        self.video_result = None
        self.frame = None
        self.hist: deque[Motion] = deque(maxlen=400)
        # An action after one look's source cannot be confirmed until the following
        # look returns. Retain both observer intervals, not just one result's latency.
        self.history = VisualHistory(capacity=192)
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
        self.objective_side = ""        # where the objective went when its point was last carried
        self.objective_side_step = -1
        self.looks_blind = 0            # looks in a row that saw no ring on the objective
        self.scan_left = 0              # decisions of turning the view to look for the objective
        self.scans = 0
        self.scan_step = -10**9
        self.scan_value = 1
        self.scan_views = deque(maxlen=12)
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
        self.pending_motor: list = []   # completed effects wait for a look confirming the tracked body
        self.pending_ground: list = []  # (step, feet), frames retained by the bounded visual history
        self.terrain_contacts = deque(maxlen=96)  # actual clean foot contacts: (source step, patch, speed ratio)
        self.terrain_ground = -1
        self.terrain_pending = None              # first slow source step and distinct, still-uncredited contacts
        # Consequence attribution spans an earlier source, its delayed reply and
        # the next approach/observation; keep the cheap ownership trace longer than images.
        self.action_owners = deque(maxlen=384)    # observed step -> executed goal token, 0 neutral, None unowned
        self.action_owner = None                 # previous proposed goal token and exact controller command
        self.consequence_ground = None           # last identity-confirmed ground source and its picture
        self.consequence_pending = None          # first slow observation waits for a second confirmation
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
        self.feature = None
        self.transition = None          # pending episode; completed only against a visible post-load frame
        self.last_visible = None
        self.was_black = False
        self.stable_after_black = 0
        self.last_attempt = None
        self.backtracks = []
        self.backtrack_age = 0
        self.unseen_looks = 0


class Navigator:
    """Replaces the arbiter in visible mode: frames in, pad out, the mind consulted between destinations."""

    ARRIVE_PX = 10.0           # at the working width
    NEAR_PX = 45.0             # ask for the next destination when this close, so the body keeps walking
    ENTER_PX = 80.0            # an objective this close to the feet after an arrival is walked into
    GOAL_STEPS = 160           # decisions a destination may take
    RETURN_STEPS = 150         # decisions the way back to firm ground may take
    ENTER_STEPS = 160          # decisions of walking into an objective before giving up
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
        self.experience = Experience(self.out / "experience")
        self.mind.experience = self.experience
        self.motor = MotorMemory(space, path=self.out / "motor_memory.npz", seed=seed)
        self.normal_pace = 0.0                                 # EMA of the pace at which destinations usually close
        self.hazards: dict[int, set] = {}                      # atlas place -> grid cells whose destinations ended in crawling
        self.failures: dict[tuple, int] = {}                   # (place, cell) -> destinations from here that did not work
        self.ground = GroundAppearance(self.width)             # what walkable ground looks like, from under the feet
        self.mind.ground = self.ground
        self.eyes = eyes                                       # the frozen eyes: .patches(frames) -> (N, gh, gw, D)
        self.mind.eyes = eyes
        self.mind.depth = None
        if eyes is not None:
            try:
                self.mind.depth = DepthGround(eyes.device)
                self.log("navigator: visual floor geometry available from cached depth model")
            except (OSError, ImportError) as exc:
                self.log(f"navigator: visual floor geometry unavailable: {exc}")
        self.trav = Traversability(int(eyes.patch_dim), device, seed) if eyes is not None else None
        self._patches = None                                   # (N, gh, gw, D) of the current frames
        self._medium_rows: list = []                           # the owner's instrument: medium readings per decision
        self.seen_from: dict[int, tuple] = {}                  # atlas place -> (where the objective was seen from it, step)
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
            pace = s.get("normal_pace", 0.0)
            if isinstance(pace, (int, float)) and np.isfinite(pace) and pace >= 0:
                self.normal_pace = float(pace)
            if "ground" in s:
                self.ground.hist[:] = np.asarray(s["ground"]["hist"], dtype=np.float32)
                self.ground.samples = int(s["ground"]["samples"])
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

    @staticmethod
    def _transport(point, sigma: float, motion: Motion, size):
        """Carry a visual measurement with a motion-quality error estimate, not an age penalty.

        This radius is a tracking-quality heuristic, not a calibrated probability. Strong
        background fits can still miss a different depth plane; direct remeasurements reset it.
        """
        p, scale = np.asarray(point, dtype=float), np.asarray(size, dtype=float)
        if motion.cut or not np.isfinite(p).all():
            return p, float("inf")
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
        dist = np.linalg.norm((g.point - it.body.feet) * [it.gm.w, it.gm.h]) if it.body.known else np.inf
        allowance = max(0.5 * self.ARRIVE_PX, min(self.NEAR_PX, 0.5 * dist))
        return not np.isfinite(g.sigma) or g.sigma * it.gm.w > allowance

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
        """A surface with adverse consequences witnessed by the learner."""
        x, y = float(point[0]), float(point[1])
        if not (0.0 <= x < 1.0 and 0.0 <= y < 1.0):
            return False
        if it.tmap is None:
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
        """Two confirmed slow observations can credit the surface observed at the first.

        Delayed observations confirm only contacts at or before their source frame. Slow motion alone,
        a proposed destination, and unconfirmed future contacts never generate a negative lesson here.
        """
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
                    self.stats["contact_hazards"] = self.stats.get("contact_hazards", 0) + committed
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
            return                            # a witnessed jump can precede the first slow observation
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
                # The support judgement belongs to this exact picture. It cannot
                # relabel the earlier trajectory across a jump, landing or medium change.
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
        # A contradicted identity invalidates its unverified continuation too. Neither missing nor
        # contradicted evidence is evidence of recovery: the medium and recovery program survive.
        it.pending_motion = [s for s in it.pending_motion if s[0] > at] if agree else []
        it.pending_motor = [s for s in it.pending_motor if s[0] > at] if agree else []
        it.pending_labels = [s for s in it.pending_labels if s[0] > at] if agree else []
        it.pending_ground = [s for s in it.pending_ground if s[0] > at] if agree else []
        if not agree and it.goal is not None:
            it.goal.motor = None
            it.goal.baseline.clear()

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
        elif it.sunk and it.ground_looks >= 2 and it.medium >= 0.6:
            it.sunk, it.slow_for, it.returned = False, 0, False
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
            # Support belongs to the observed source frame, including when standing.
            # A later landing cannot make the preceding airborne trajectory ground.
            self.ground.update(source.rgb, source.feet if video_source and source.known else feet)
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
            # This track already observed every intervening frame. Replaying the slow
            # observer's box would replace its identity and duplicate corrected evidence.
            self.stats["video_confirmed" if agree else "video_disagreed"] = self.stats.get(
                "video_confirmed" if agree else "video_disagreed", 0) + 1
            return True
        if first_person:
            if it.video is not None:
                it.video.reset()
                it.video_started = it.video_result = None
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
                # Delayed looks often run back-to-back. Rebuilding only steering here would erase
                # every ground lesson before the next look can confirm its body identity.
                if (it.body_state == "ground" and not it.sunk and obs.motion.ratio >= 0.5
                        and np.linalg.norm(v * [it.gm.w, it.gm.h]) > 1.0):
                    it.pending_ground.append((obs.step, it.body.feet.copy()))
        self.stats["body_updates"] = self.stats.get("body_updates", 0) + 1
        self.stats["body_replayed_frames"] = self.stats.get("body_replayed_frames", 0) + len(later)
        if it.video is not None and it.video.session is None and it.body.known and not it.body.fixed and it.frame is not None:
            # The independent observation has just been carried through the actual
            # intervening images. Seed at the present frame, then keep temporal identity.
            try:
                reading = it.video.seed(it.frame, it.body.box, self.step)
                it.video_started = self.step
                self._video_measurement(it, reading)
                it.history.retrack(self.step, it.body)
                it.pending_motion = [sample for sample in it.pending_motion if sample[0] != self.step]
            except Exception as exc:  # noqa: BLE001
                it.video.reset()
                it.video_started = it.video_result = None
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
                it.transition = (g.experience_token, self.step - g.born)
            elif it.small is not None:
                self.experience.finish(g.experience_token, it.small, outcome, self.step - g.born)
            it.last_attempt = (g.experience_token, self.step, self.step - g.born)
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
        if g.kind == "enter" and outcome in ("not_entered", "blocked"):
            # An unsuccessful interaction ends the intention too. Otherwise the next short walk
            # immediately reconstructs the same test forever, ignoring its observed failure.
            it.objective, it.purpose, it.next = None, "", None
            if self.camera_head is not None:
                it.scan_left, it.scan_step = 6, self.step
                it.scans += 1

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
            if nodes is not None:
                it.node = int(nodes[i])
            cut = flags is not None and bool(flags[i] & (FLAG_CUT | FLAG_BLACK))
            if flags is not None and flags[i] & FLAG_BLACK:
                it.last_black = self.step                     # a load: the only cut that is a scene change
            black = flags is not None and bool(flags[i] & FLAG_BLACK)
            if black:
                it.stable_after_black = 0
                if not it.was_black and it.goal is None and it.last_attempt is not None:
                    token, ended, duration = it.last_attempt
                    if self.step - ended < 20:
                        it.transition = (token, duration)
            elif not cut:
                it.stable_after_black += 1
            it.was_black = black
            if cut:
                it.gm.reset()
                it.body.lose()
                if it.video is not None:
                    it.video.reset()
                    it.video_started = it.video_result = None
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
                token, duration = it.transition
                if self.experience.finish(token, it.small, "transition", duration) is not None:
                    it.transition = None
                    it.next = None
                    it.purpose = ""
                    it.last_request = self.step - self.REQUEST_GAP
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
                    it.video_started = it.video_result = None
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
            # A slow/failed observer must retain the newest evidence, not fill the buffer with expired data.
            for name in ("pending_motion", "pending_motor", "pending_labels", "pending_ground"):
                setattr(it, name, [sample for sample in getattr(it, name) if it.history.get(sample[0]) is not None])
            it.still_for = it.still_for + 1 if (m.still and not m.cut) else 0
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
                # the owner's instrument (never read by the agent): every medium reading, to be joined with the
                # sealed track by a probe; saved at close as visible/medium_rows.npy
                pred_ref = float(np.linalg.norm(u @ self.servo.M_ref)) if self.servo.M_ref is not None else float("nan")
                self._medium_rows.append((self.step, i, float(u[0]), float(u[1]), float(v[0]), float(v[1]), pred_ref,
                                          float("nan") if ratio is None else float(ratio), float(it.medium), float(it.sunk),
                                          float(m.ratio), float(m.shift), float(feet[0]), float(feet[1]),
                                          float(getattr(it.body, "by_colour", 0)), float(getattr(it.body, "by_template", 0))))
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
                    it.firm["point"], it.firm["sigma"] = self._transport(
                        it.firm["point"], it.firm["sigma"], m, (it.gm.w, it.gm.h))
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
                    if it.node >= 0:
                        self.seen_from[it.node] = (where, self.step)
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
        g = it.goal
        current = None if g is None else dict(goal=g.look["goal"], decisions=self.step - g.born,
                                             approaching=g.pace > 0.25 * max(self.normal_pace, 1.0),
                                             stalled_decisions=g.slow, controller_experiment=g.motor is not None)
        return dict(actor=i, step=self.step, previous=list(it.outcomes), objective=objective,
                    current_approach=current, note="; ".join(notes))

    def _synthetic_look(self, goal: str, objective: str) -> dict:
        return dict(id=0, cell=(-1, -1), goal=goal, objective=objective, evidence="", avatar=None, avatar_point=None)

    def act(self, frames: np.ndarray, feats=None, hud=None, nodes=None) -> np.ndarray:
        """One action per instance from the current frames (the mind consulted asynchronously)."""
        N = self.N
        actions = np.zeros((N, self.space.n_heads), dtype=np.int64)
        for i in range(N):
            it = self.inst[i]
            it.action_owner = None
            if nodes is not None:
                it.node = int(nodes[i])
            # A fresh visual plan may replace a stalled walk; it need not wait for the old timeout.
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
                accepted = res is not None and self._accept_body(i, res, at, seen_grid)
                g = it.goal
                exploring_vantage = (g is not None and g.kind == "walk" and g.look.get("change_vantage")
                                     and g.slow < self.BLOCKED_AFTER and not self._uncertain(it, g))
                if accepted and res.get("intent") == "look":
                    valid_goal = False
                    it.fail_streak = 0
                    if (self.camera_head is not None and not it.sunk and not exploring_vantage
                            and (it.goal is None or it.goal.kind == "walk")):
                        if it.goal is not None:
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
                        if it.goal is not None:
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
            if it.next is not None and it.goal is not None and it.body.known:
                g = it.goal
                res, at, _, _ = it.next
                later = it.history.since(at, self.step)
                if (g.kind == "walk" and g.motor is None and later is not None
                        and not any(obs.motion.cut for obs in later)):
                    point, sigma = np.asarray(res["point"], dtype=float), 0.01
                    for obs in later:
                        point, sigma = self._transport(point, sigma, obs.motion, (it.gm.w, it.gm.h))
                    # The look-ahead distance is not localization tolerance: a shorter
                    # approach on this side of a boundary can be close to the old point.
                    separation = np.linalg.norm((point - g.point) * [it.gm.w, it.gm.h])
                    different = separation > max(self.ARRIVE_PX, (sigma + g.sigma) * it.gm.w)
                    # Starting/completing trials resets slow. Remember that an experiment
                    # was needed so a fresh approach can replace this one between trials.
                    if ((self._uncertain(it, g) and sigma < g.sigma)
                            or (different and (g.slow >= self.BLOCKED_AFTER or g.motor_tried))):
                        self._close(i, "interrupted", note="a fresh visual approach replaces the stalled or uncertain waypoint")
            if it.next is not None and it.goal is not None and not it.body.known:
                self._close(i, "lost" if it.goal.kind == "walk" else ("return_failed" if it.goal.kind == "return" else "not_entered"),
                            note="the body was lost from sight")
            if it.next is not None and it.goal is None and it.escape_left == 0 and it.overlay_left == 0:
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
                    if found is not None:
                        it.goal = _Goal(found, res, self.step, tmpl)
                        it.goal.measured = 1
                    elif inside and sigma * it.gm.w <= self.NEAR_PX:
                        it.goal = _Goal(p, res, self.step, tmpl)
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
                        it.goal.node = it.node
                        self.stats["goals"] += 1
                else:
                    self.log(f"nav {i}: look discarded (a cut since the frame it saw, {self.step - at} decisions ago)")
            g = it.goal
            if g is not None and g.kind == "walk" and self._uncertain(it, g):
                self._close(i, "interrupted", note="the waypoint's location needs a fresh visual measurement")
                it.objective = None  # discard coordinates, retain the semantic purpose and exploration parent
                it.last_request = min(it.last_request, self.step - self.REQUEST_GAP)
                g = None
            if g is not None and it.backtracks and any(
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
                if g is not None and g.kind == "walk" and g.born <= it.sunk_step:
                    # Only witnessed ground under the body is labelled, after identity confirmation.
                    self._close(i, "sunk", note="the body sank into a medium where it can barely move")
                    g = None
                if g is None and not it.returned and it.firm is not None and it.body.known and self.servo.ready \
                        and -0.3 < it.firm["point"][0] < 1.3 and -0.3 < it.firm["point"][1] < 1.3:
                    it.goal = g = _Goal(it.firm["point"], self._synthetic_look("back to the firm ground the body came from", ""),
                                        self.step, None, kind="return")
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
                    it.goal = g = _Goal(q, self._synthetic_look("toward the objective " + it.objective["text"][:60], it.objective["text"]),
                                        self.step, self._template(it.gm.prev, q))
                    g.sigma = it.objective["sigma"]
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
            # 4. Observe after a tracked short movement. A slow reply can start a
            # goal long after last_request; immediately prefetching then photographs
            # its departure frame again, which the new movement makes stale.
            near = g is not None and g.kind == "walk" and it.body.known and \
                np.linalg.norm((g.point - it.body.feet) * [it.gm.w, it.gm.h]) < self.NEAR_PX
            body_due = self.step - it.last_request >= self.BODY_LOOK_STEPS
            tracked_walk = (g is not None and g.kind == "walk" and it.body.known
                            and it.video_result is not None and it.video_result.get("step") == self.step)
            if tracked_walk:
                # Persistent frame-by-frame identity keeps the controller grounded.
                # Still obtain independent observations during long or stalled walks.
                observe = g.slow >= self.BLOCKED_AFTER or self.step - g.born >= 64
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
                choice = dict(g.look, point=g.point.tolist(),
                              actor=i,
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
                it.last_request = min(it.last_request, self.step - self.REQUEST_GAP)
                continue
            if it.scan_left > 0:
                it.scan_left -= 1
                if it.scan_left == 5:
                    # Keep a view control while it reveals new views. If it stalls or returns to
                    # a searched view, try another available control rather than repeating it forever.
                    if it.feature is not None:
                        if any(float(it.feature @ view) > 0.98 for view in it.scan_views):
                            it.scan_value = it.scan_value % (self.space.heads[self.camera_head].size - 1) + 1
                        it.scan_views.append(it.feature.copy())
                    a[self.camera_head] = it.scan_value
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
                    self._close(i, "interrupted", note="the controller interrupted this approach to recover")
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
                at_point = (it.body.fresh and g.sigma * it.gm.w <= 0.5 * self.ARRIVE_PX
                            and dist + g.sigma * it.gm.w < self.ARRIVE_PX)
                if g.kind == "walk" and at_point and g.motor is None:
                    self._close(i, "arrived")
                    # an objective right here is walked into until the scene changes
                    o = it.objective
                    if o is not None and 0.0 <= o["point"][0] <= 1.0 and 0.0 <= o["point"][1] <= 1.0:
                        od = float(np.linalg.norm((o["point"] - feet) * [it.gm.w, it.gm.h]))
                        # A surface need not look like floor to be tested. Its connected approach was just walked.
                        if (od + o["sigma"] * it.gm.w < self.ENTER_PX
                                and o.get("intent") == "test" and not it.sunk):
                            it.goal = _Goal(o["point"], self._synthetic_look("into " + o["text"][:60], o["text"]), self.step,
                                            self._template(it.gm.prev, o["point"]), kind="enter")
                            it.goal.sigma = o["sigma"]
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
                    if g.motor is None and self.step - g.born > 4 and g.kind == "walk" and not it.sunk:
                        self.normal_pace = 0.99 * self.normal_pace + 0.01 * max(closed, 0.0)
                g.last_dist = dist
                slow = self.step - g.born > 6 and g.pace < 0.25 * max(self.normal_pace, 1.0)
                g.slow = g.slow + 1 if slow else 0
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
                    # Unknown ground is not automatically forbidden; actual learned hazards still veto it.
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
                d = g.motor_dir if g.motor is not None else self.servo.choose(
                    e, current=it.dir if it.hold > 0 else None, margin=0.10)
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
                            # Near probes can lie entirely behind the visible avatar. Inspect
                            # the first visible part of the same travel ray beyond its silhouette.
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
                if g.motor is not None:
                    # Keep the intervention's movement command fixed so its effect is interpretable.
                    a[self.axis] = self._stick_index(g.motor_dir)
                    g.motor.apply(a, g.motor_phase)
                    g.motor_phase += 1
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
            cv2.putText(im, f"[{g.kind}] " + g.look["goal"][:56], (4, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        st = f"step {self.step} servo {'ready' if self.servo.ready else 'learning'} n={self.servo.n} medium {it.medium:.2f}" \
             f"{' SUNK' if it.sunk else ''} arrived {self.stats['arrived']} sunk {self.stats['sunk']} rec {self.stats['recovered']} " \
             f"entered {self.stats['entered']} halts {self.stats['halts']}"
        cv2.putText(im, st, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 0), 1)
        self.film.write(im)

    # -- bookkeeping ------------------------------------------------------------------------------------------
    def summary(self) -> dict:
        return dict(**self.stats, servo=self.servo.summary(), normal_pace=round(self.normal_pace, 2),
                    motor=self.motor.summary(), experience=self.experience.summary(),
                    hazard_places=len(self.hazards), ground_samples=self.ground.samples,
                    traversability=None if self.trav is None else self.trav.summary(),
                    medium=[round(it.medium, 2) for it in self.inst], sunk_now=[it.sunk for it in self.inst],
                    mind_calls=self.mind.calls, mind_seconds=round(self.mind.seconds / max(1, self.mind.calls), 2),
                    mind_failures=self.mind.failures, body=[it.body.summary() for it in self.inst])

    def save(self) -> None:
        self.motor.save()
        self.experience.save()
        (self.out / "navigator.json").write_text(
            json.dumps(dict(servo=self.servo.state(), normal_pace=self.normal_pace,
                            ground=dict(hist=self.ground.hist.tolist(), samples=self.ground.samples), stats=self.stats,
                            hazards={str(k): sorted(v) for k, v in self.hazards.items()}), indent=1), encoding="utf-8")
        if self.trav is not None:
            np.savez(self.out / "traversability.npz", **self.trav.state())
        if self._medium_rows:
            np.save(self.out / "medium_rows.npy", np.array(self._medium_rows, dtype=np.float64))

    def close(self) -> None:
        self.pool.shutdown(wait=False, cancel_futures=True)
        if hasattr(self.mind, "body_pool"):
            self.mind.body_pool.shutdown(wait=False, cancel_futures=True)
        if self.film is not None:
            self.film.release()
            self.film = None
        self.save()


__all__ = ["Mind", "Navigator"]
