"""Let the slow mind select an observed, trackable image point, never invent one."""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

from agent.landmarks import ScreenLandmarkTracker
from agent.llm import extract_tool_call


_SYSTEM = """You are the visual intention of a learner in an unfamiliar interactive world.
Use only the supplied pictures and its own observed outcomes, not remembered game names, walkthroughs,
hidden objectives, control mappings, or facts outside this evidence. You choose WHAT visible place to
approach. Another learner discovers HOW the controller moves. Never provide controller commands.
Reply with one JSON object."""

_PROMPT = """Image 1 is the current screen. Image 2 is the SAME screen with numbered candidate points.
The rings and numbers are our annotations. Each ring center is an actual textured point that a visual
tracker can initially observe. Choose ONE candidate ID; you cannot move its point or invent coordinates.

Keep an objective beyond the immediate waypoint: investigate a visible opening, enter an unexplored area,
understand visible instructions, or advance a visible task. The chosen waypoint must be on a clearly
traversable GROUND SURFACE along the visible approach toward that objective. Choose a short useful step,
not a distant roof, wall, tree canopy, sky, void, the controlled character, or an animated object. A landmark's
face is not its ground support. HUD icons, counters, cursors, and screen-fixed interface symbols are not
world destinations. Among ground points, prefer one that advances the objective rather than wandering
around the foreground. Maintain a still-visible objective when a previous waypoint becomes untrackable.
Tracking loss is observer failure, not proof of a physical obstacle. Keep the objective when the camera
turns away from it. Also select objective_candidate: a point on the destination object or place itself,
which may differ from the ground waypoint. The objective_candidate CAN be on a wall, doorway, roof, or
other non-ground destination feature; it is an identity to recognize, not a place to walk into.
This separate visual identity will be tracked across movements.
Use only the current screen to select this identity. Select null if no destination is currently visible.
Replace the objective only with evidence of completion or a sustained physical blockage.
If feedback says objective_visible=false, its current direction is unknown. Choose a useful nearby
ground viewpoint to SEARCH for it, explaining the new area this movement would reveal. This is an
exploration waypoint, not a claim that the remembered destination lies in that direction.
Neutral input measures passive drift.
Do not infer completion merely because image points converge. If none of these points is a confidently
visible useful ground waypoint, select null and explain what is missing.

Available IDs: {ids}
{body_instruction}
Return exactly:
{{"tool":"visible_goal","args":{{"candidate":1,"objective_candidate":2,"objective":"persistent purpose supported by the screen",
"goal":"this waypoint's purpose","evidence":"what the chosen ring center lies on and why it helps",
"obstacle":"visible blockage or empty","previous_outcome":"unknown|ongoing|completed|blocked|unsafe|lost"
{body_shape}}}}}

Previous intention and this learner's observed outcomes:
{context}"""


def _coordinates(value, n):
    if not isinstance(value, (list, tuple, np.ndarray)) or len(value) != n:
        return None
    try:
        a = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return None
    if a.shape != (n,) or not np.isfinite(a).all() or (a < 0).any() or (a > 1).any():
        return None
    if n == 4 and (a[2] - a[0] < 0.008 or a[3] - a[1] < 0.008):
        return None
    return a.tolist()


def _body(hint):
    if not isinstance(hint, dict):
        return None
    point = _coordinates(hint.get("avatar_point", hint.get("point")), 2)
    box = _coordinates(hint.get("avatar", hint.get("bbox")), 4)
    perspective = hint.get("perspective", "third_person")
    if point is None or perspective not in ("first_person", "third_person"):
        return None
    if perspective == "third_person" and (box is None or not
            (box[0] <= point[0] <= box[2] and box[1] <= point[1] <= box[3])):
        return None
    return dict(avatar=box if perspective == "third_person" else None,
                avatar_point=point, perspective=perspective)


class VisibleMind:
    def __init__(self, llm, out_dir=None, *, log=print):
        self.llm, self.log = llm, log
        self.out = Path(out_dir) if out_dir is not None else None
        if self.out is not None:
            self.out.mkdir(parents=True, exist_ok=True)
        self.calls = 0
        self._patch_vetoes = []

    @staticmethod
    def _patch(frame, choice, *, mark=False):
        h, w = frame.shape[:2]
        box = np.asarray(choice["target"])
        # Local context distinguishes a physical surface from an ambiguous enlarged texture.
        center, extent = (box[:2] + box[2:]) / 2, (box[2:] - box[:2]) * 3
        low = np.maximum(0, np.floor((center - extent / 2) * [w, h]).astype(int))
        high = np.minimum([w, h], np.ceil((center + extent / 2) * [w, h]).astype(int))
        patch = frame[low[1]:high[1], low[0]:high[0]].copy()
        if mark:
            point = np.asarray(choice.get("target_point", center))
            pixel = tuple(np.rint(point * [w, h]).astype(int) - low)
            # A hollow ring preserves the material at the exact selected pixel.
            cv2.circle(patch, pixel, 8, (255, 0, 255), 1)
        return patch

    def _cached_veto(self, frame, choice):
        self._patch_vetoes = [v for v in self._patch_vetoes if v["expires"] > time.monotonic()]
        for veto in self._patch_vetoes:
            box = np.asarray(choice["target"])
            point = choice.get("target_point", (box[:2] + box[2:]) / 2)
            if (np.allclose(veto["box"], box, atol=1e-7, rtol=0)
                    and np.allclose(veto["point"], point, atol=1e-7, rtol=0)):
                patch = cv2.resize(self._patch(frame, choice), (24, 24)).astype(float)
                if np.abs(patch - veto["appearance"]).mean() < 6:
                    return True
        return False

    def _perceive_patch(self, frame, choice):
        """Independent local description can veto a proposal; it cannot prove traversability."""
        clean = self._patch(frame, choice)
        patch = self._patch(frame, choice, mark=True)
        prompt = ("This single image contains one thin MAGENTA ring added as an annotation. "
                  "Describe the UNMARKED pixels inside its center and what visible object they belong to. "
                  "The ring may be away from the image center. Ignore the ring itself and objects beside it; "
                  "the surrounding image is context, not the thing to classify. Choose one category from "
                  "exactly: interface_symbol, solid_surface, character, sky, water, empty_or_uncertain. "
                  "Clothing, skin, and body parts belonging to a visible character count as character, "
                  "not solid_surface. Letters, icons and counters count as interface_symbol. "
                  "Solid_surface means an environmental surface. Never describe or categorize the added ring. "
                  "Describe actual visible colors, shapes, and material at the ring; do not infer a task, goal, game name, "
                  "or unseen surroundings. Return only JSON: "
                  '{"tool":"describe_patch","args":{"description":"visible contents","category":"category"}}')
        start = time.monotonic()
        description, category, reply, error = "", "empty_or_uncertain", "", None
        try:
            reply = self.llm.chat([{"role": "system", "content": "Report only what the supplied image visibly contains."},
                                   {"role": "user", "content": prompt}], [patch], max_tokens=180, temperature=0.0,
                                  extra={"chat_template_kwargs": {"enable_thinking": False}})
            call = extract_tool_call(reply)
            args = call.get("args", {}) if isinstance(call, dict) and call.get("tool") == "describe_patch" else {}
            description = str(args.get("description", "")).strip()[:500]
            if description and args.get("category") in (
                    "interface_symbol", "solid_surface", "character", "sky", "water", "empty_or_uncertain"):
                category = args["category"]
        except Exception as exc:
            error = repr(exc)
        perception = dict(category=category, description=description, allowed=category == "solid_surface",
                          seconds=time.monotonic() - start, reply=reply, error=error)
        if not perception["allowed"] and error is None:
            box = np.asarray(choice["target"])
            point = choice.get("target_point", (box[:2] + box[2:]) / 2)
            self._patch_vetoes.append(dict(box=box.tolist(), point=list(point), expires=time.monotonic() + 30,
                                          appearance=cv2.resize(clean, (24, 24)).astype(float)))
            self._patch_vetoes = self._patch_vetoes[-16:]
        return perception, patch

    @staticmethod
    def candidates(frame, exclusions=None, avatar_hint=None):
        """Distribute actual textured patches across the image, excluding known identities."""
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        forbidden = np.zeros((h, w), np.uint8)
        if exclusions is not None:
            forbidden = (cv2.resize(np.asarray(exclusions, np.uint8), (w, h),
                                    interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8)
        body = _body(avatar_hint)
        if body is not None and body["avatar"] is not None:
            x0, y0, x1, y1 = np.rint(np.asarray(body["avatar"]) * [w, h, w, h]).astype(int)
            forbidden[y0:y1, x0:x1] = 1
        corners = cv2.goodFeaturesToTrack(gray, 800, 0.008, max(3, w // 160),
                                           mask=(255 * (1 - forbidden)).astype(np.uint8), blockSize=3)
        corners = np.empty((0, 2)) if corners is None else corners[:, 0]
        tracker = ScreenLandmarkTracker(max_width=320)
        choices = []
        for row in range(4):
            for col in range(8):
                center = np.array([(col + 0.5) * w / 8, (row + 0.5) * h / 4])
                in_cell = corners[(corners[:, 0] >= col * w / 8) & (corners[:, 0] < (col+1) * w / 8)
                                  & (corners[:, 1] >= row * h / 4) & (corners[:, 1] < (row+1) * h / 4)]
                if len(in_cell):
                    in_cell = in_cell[np.argsort(np.linalg.norm(in_cell - center, axis=1))[:5]]
                for pixel in in_cell:
                    point = pixel / [w, h]
                    box = np.r_[np.maximum(0, point - [0.045, 0.06]),
                                np.minimum(1, point + [0.045, 0.06])]
                    lo = np.floor(box[:2] * [w, h]).astype(int)
                    hi = np.ceil(box[2:] * [w, h]).astype(int)
                    if forbidden[lo[1]:hi[1], lo[0]:hi[0]].any():
                        continue
                    reading = tracker.reset(frame, box, anchor=point)
                    if not reading.lost and reading.confidence >= 0.7:
                        choices.append(dict(id=len(choices)+1, target=box.tolist(),
                                            target_point=point.tolist(), confidence=float(reading.confidence)))
                        break
        return choices

    @staticmethod
    def annotate(frame, choices):
        image = frame.copy()
        h, w = image.shape[:2]
        for choice in choices:
            x, y = np.rint(np.asarray(choice["target_point"]) * [w, h]).astype(int)
            cv2.circle(image, (x, y), 5, (0, 0, 0), 3)
            cv2.circle(image, (x, y), 5, (255, 255, 0), 1)
            position = (max(1, min(w-26, x+6)), max(14, y-6))
            cv2.putText(image, str(choice["id"]), position, cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 0), 3)
            cv2.putText(image, str(choice["id"]), position, cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1)
        return image

    def _objective(self, frame, annotated, choices, objective):
        prompt = ("The current clean screen and its numbered copy show the same scene. Select the candidate "
                  "on the visible destination itself for this intention: " + objective + ". "
                  "This is a visual identity to recognize again, not a locomotion waypoint. A point on the "
                  "destination's wall, door, window or other textured feature is appropriate. Do not select "
                  "the ground along the approach, the controlled body, or an interface icon. If the destination "
                  "is absent, return null. Return JSON only: "
                  '{"tool":"objective_identity","args":{"candidate":1,"evidence":"visible feature"}}')
        reply = self.llm.chat([{"role": "system", "content": _SYSTEM},
                               {"role": "user", "content": prompt}], [frame, annotated],
                              max_tokens=150, temperature=0.0,
                              extra={"chat_template_kwargs": {"enable_thinking": False}})
        call = extract_tool_call(reply)
        args = call.get('args', {}) if isinstance(call, dict) and call.get('tool') == 'objective_identity' else {}
        choice = next((c for c in choices if str(c['id']) == str(args.get('candidate')).lstrip('#')), None)
        return None if choice is None else dict(box=choice['target'], point=choice['target_point'])

    @staticmethod
    def validate(args, choices, avatar_hint=None, body_observer=False):
        if not isinstance(args, dict):
            return None
        anchor = next((c for c in choices if str(c['id']) == str(args.get('objective_candidate')).lstrip('#')), None)
        try:
            selected = int(str(args.get("candidate")).lstrip("#"))
        except (ValueError, TypeError):
            selected = None
        choice = next((c for c in choices if c["id"] == selected), None)
        body = _body(avatar_hint) or _body(args)
        if body is None and body_observer:
            first = args.get('perspective') == 'first_person'
            body = dict(avatar=None, avatar_point=[.5, .85] if first else None,
                        perspective='first_person' if first else 'third_person')
        if body is None or (choice is None and anchor is None):
            return None
        if choice is not None and body["avatar"] is not None:
            b, t = body["avatar"], choice["target"]
            if min(b[2], t[2]) > max(b[0], t[0]) and min(b[3], t[3]) > max(b[1], t[1]):
                if anchor is None:
                    return None
                choice = None
        goal, evidence = str(args.get("goal", "")).strip(), str(args.get("evidence", "")).strip()
        if not goal or not evidence:
            return None
        outcome = args.get("previous_outcome", "unknown")
        if outcome not in ("unknown", "ongoing", "completed", "blocked", "unsafe", "lost"):
            outcome = "unknown"
        return dict(objective=str(args.get("objective") or goal).strip()[:240], goal=goal[:240],
                    objective_anchor=None if anchor is None else dict(box=anchor['target'], point=anchor['target_point']),
                    target=None if choice is None else choice["target"],
                    target_point=None if choice is None else choice["target_point"],
                    candidate=None if choice is None else selected, waypoint_valid=choice is not None,
                    evidence=evidence[:500],
                    obstacle=str(args.get("obstacle", ""))[:240], previous_outcome=outcome, **body)

    def choose(self, frame, *, previous=None, feedback=None,
               exclusions=None, avatar_hint=None, body_observer=False, need_anchor=False, objective_hint=None):
        """A result belongs to this exact frame; the caller tracks it across model latency."""
        frame = np.asarray(frame, np.uint8)
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("visible intention requires one RGB screen")
        t0 = time.monotonic()
        self.calls += 1
        previous = {k: previous[k] for k in ("objective", "goal", "obstacle", "previous_outcome")
                    if k in previous} if previous else None
        if feedback:
            feedback = dict(feedback)
            feedback["recent_attempts"] = [{k: row[k] for k in ("action", "gain", "explore") if k in row}
                                           for row in feedback.get("recent_attempts", [])[-4:]]
        context = dict(previous=previous, feedback=feedback)
        tracked_objective = None
        if isinstance(objective_hint, dict):
            box = _coordinates(objective_hint.get('box'), 4)
            point = _coordinates(objective_hint.get('point'), 2)
            if box is not None and point is not None:
                tracked_objective = dict(box=box, point=point)
                context['tracked_objective'] = tracked_objective
        body = _body(avatar_hint)
        choices = self.candidates(frame, exclusions, body)
        vetoed = [c["id"] for c in choices if self._cached_veto(frame, c)]
        choices = [c for c in choices if c["id"] not in vetoed]
        annotated = self.annotate(frame, choices)
        if tracked_objective is not None:
            h, w = frame.shape[:2]
            box = np.rint(np.asarray(tracked_objective['box']) * [w, h, w, h]).astype(int)
            point = tuple(np.rint(np.asarray(tracked_objective['point']) * [w, h]).astype(int))
            cv2.rectangle(annotated, tuple(box[:2]), tuple(box[2:]), (255, 0, 255), 2)
            cv2.drawMarker(annotated, point, (255, 0, 255), cv2.MARKER_CROSS, 9, 1)
        body_instruction = ("The controlled body is already tracked. Do not return body coordinates or change perspective."
                            if body else "Also locate the ENTIRE controlled avatar, head through feet, in the clean image. "
                            "Return avatar:[left,top,right,bottom], avatar_point:[x,y] between its feet on the ground, "
                            "using whole-image fractions0..1. A visible resting/lying avatar is still third_person. "
                            "Only a genuinely first-person view has avatar:null and avatar_point:[0.5,0.85].")
        body_shape = "" if body else ',"avatar":[0.4,0.4,0.5,0.7],"avatar_point":[0.45,0.69],"perspective":"third_person"'
        if body_observer and body is None:
            body_instruction = "The controller independently localizes its body. Return only perspective: third_person or first_person; do not locate the body."
            body_shape = ',"perspective":"third_person"'
        prompt = _PROMPT.format(ids=[c["id"] for c in choices], body_instruction=body_instruction,
                                body_shape=body_shape, context=json.dumps(context, ensure_ascii=False, default=str)[:4500])
        if tracked_objective is not None:
            prompt += ("\nThe magenta rectangle and cross in image 2 mark the current observed position of the "
                       "tracked objective recorded in context. They are annotations, not game objects. "
                       "Choose a ground waypoint toward this specific visible identity.")
        reply, result, error = "", None, None
        proposal, perception, patch = None, None, None
        if choices:
            try:
                reply = self.llm.chat([{"role": "system", "content": _SYSTEM}, {"role": "user", "content": prompt}],
                                      [frame, annotated], max_tokens=450, temperature=0.2,
                                      extra={"chat_template_kwargs": {"enable_thinking": False}})
                call = extract_tool_call(reply)
                if isinstance(call, dict) and call.get("tool") == "visible_goal":
                    result = self.validate(call.get("args"), choices, body, body_observer)
                    if result is not None:
                        if need_anchor and result['objective_anchor'] is None and result['objective']:
                            result['objective_anchor'] = self._objective(frame, annotated, choices, result['objective'])
                        proposal = result
                        if result['target'] is not None:
                            perception, patch = self._perceive_patch(frame, result)
                            result = dict(result, waypoint_valid=perception['allowed'],
                                          patch_perception={k: perception[k] for k in ("category", "description")}) \
                                if perception["allowed"] or result['objective_anchor'] is not None else None
            except Exception as exc:
                error = repr(exc)
        elapsed = time.monotonic() - t0
        record = dict(time=time.time(), call=self.calls, seconds=elapsed, context=context,
                         choices=choices, result=result, proposal=proposal, patch_perception=perception,
                         cached_veto_candidates=vetoed, reply=reply, error=error)
        if self.out is not None:
            from PIL import Image

            stem = f"view_{self.calls:06d}_{time.time_ns()}"
            Image.fromarray(frame).save(self.out / f"{stem}.png")
            Image.fromarray(annotated).save(self.out / f"{stem}_choices.png")
            record.update(image=f"{stem}.png", annotated=f"{stem}_choices.png")
            if patch is not None:
                Image.fromarray(patch).save(self.out / f"{stem}_patch.png")
                record["patch_image"] = f"{stem}_patch.png"
            with (self.out / "intent.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        self.log(f"visible mind: {elapsed:.2f}s, " + (result["goal"] if result else f"no selected target ({error or 'abstained'})"))
        return result


__all__ = ["VisibleMind"]
