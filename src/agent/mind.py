"""The mind: the slow, general intelligence of the learner, a vision-language model with three jobs.

* ``plan``  keeps a NOTEBOOK: the long-term goal in this game, a short plan, the single next step, lessons from
            consequences, what the controls were seen to do and what places are known. It is rewritten from the
            game's one-sentence brief, the notebook itself, recent outcomes and the body's measurements whenever
            the world changes (a scene change, a setback) or the look asks for it.
* ``look``  chooses the next visible target on the current screen (a numbered ring on connected ground, the
            thing worth approaching, how to approach it) given the notebook and the learner's remembered
            experience; it also judges the body's state and interface overlays.
* ``judge`` says whether a change the fast loop detected (a scene change, an interface counter) was progress,
            a setback or nothing, so the replay can weight what led to it.

Every prompt is game-agnostic: the only game knowledge is the adapter's brief. The model is asked to use what
it knows about games of this kind, and to trust the screen over that knowledge.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from agent.llm import extract_tool_call
from agent.perception import BodyObserver, TargetObserver

SYSTEM = """You are the mind of a learner that plays an unfamiliar 3D game from the screen alone, holding an ordinary
controller, with no manual, no save states and no outside help. Use everything you know about games of this kind
to decide what matters and what to try, but the screen is the truth: never claim to see what is not visible and
never invent text. Another part of the learner works the controller; you decide what to pursue.
Reply with one JSON object and nothing else."""

LOOK_PROMPT = """Image 1 is the current screen. Image 2 marks candidate destinations on the SAME screen.
Any later image is remembered experience, NOT the current screen.
Numbered rings and colored crosses are your own annotations, never game objects.

The game: {brief}
Your notebook: {notebook}

Pursue the current step of your plan through what is visible now. Prefer accessible openings and connected paths
into new spaces over scenery, roofs or distant decorations. Choose one numbered ring on connected ground to
approach a SPECIFIC visible thing worth investigating; give that thing's ring as objective_candidate (it can be on
any surface), or null if hidden. Name that concrete thing in objective: distinguish its appearance and location.
A vague phrase like "explore further" is not a target. Keep pursuing it across views while making progress; after
repeated failures, inspect a different approach or another untested thing. Use your remembered consequences.
If memory contains exploration_goal, it is your continuing larger goal: choose steps that find and use that
remembered crossing rather than replacing it with nearby scenery; if it is hidden and no useful approach is
visible, set intent="look" and candidate=null to turn the view and search for it.
Do not repeatedly approach the same thing and call that progress. Reaching ground is only an approach; testing an
object may require contact or a controller experiment. Set intent="test" to investigate an object at close range,
or "walk" for ordinary travel. The body learns which buttons help through trials.
Read visible messages for clues. An unfamiliar object is worth investigating even if it is not an obvious doorway.
A scene change is NOT necessarily progress: compare the remembered before/after images to distinguish a new place,
a return to an old place, and a setback. Choose an untried alternative when in a loop.

The chosen ground must connect to the body: go around walls, water, gaps and cliffs. Choose a point along the
accessible path, not beyond an obstacle. Set around="left" or "right" when going around one.
If the body is swimming or trapped, first find a visible way to firm ground while retaining the target.
If a target is out of view, choose a step that reveals it; do not claim to see it.

Judge body_state: "ground", "slow" (swimming/sinking), "air", or "hidden".
body_status is "visible", "occluded", or "first_person" ONLY for a view through its eyes.
overlay is "dialog", "menu", or "none". The body will experiment with buttons to dismiss an overlay.
If there is a message, copy its readable content into message; otherwise use an empty string. These observed
instructions will be remembered. Never invent missing or unreadable text.
candidate is required: the ring to walk to NOW, always one of the available ring IDs; it may be null only with
intent="look". If the thing you want is far, choose the ring on connected ground that leads toward it.
Set replan=true when the current step of the plan is done, impossible from here, or no longer fits what you see.

Available ring IDs: {ids}
Your observed experience and current intention: {context}
Return one JSON object:
{{"tool":"go","args":{{"candidate":<ring>,"objective_candidate":<ring or null>,
"objective":"<specific target>","goal":"<next approach and why>","evidence":"<visible ground at ring>",
"intent":"<walk|test|look>","around":"<none|left|right>","overlay":"<none|dialog|menu>","message":"<visible text>",
"body_status":"<visible|occluded|first_person>","body_state":"<ground|slow|air|hidden>","replan":<true|false>}}}}"""

PLAN_PROMPT = """Image 1 is the current screen.{sheet_note}
The game: {brief}
Your notebook so far: {notebook}
What happened recently (newest last): {outcomes}
Places and crossings the learner has witnessed: {experience}
Controls tried by the body when an approach stalled, with their measured effect on progress (positive helps): {controls}
Messages read on screen: {messages}
Why you are planning now: {reason}

Rewrite the notebook from this evidence and your knowledge of games like this.
goal: the long-term objective in this game, in one sentence.
plan: three to six concrete steps from HERE toward it, in order, each something visible to find, approach or test.
now: the single next step to accomplish, stated as a visible thing to approach or test.
lessons: short facts learned from consequences that still hold (what failed, what hurt, what helped).
controls: what each control does, from the game brief and from the body's measurements (say which is which).
places: what areas are known and how they connect.
Keep every field short; the whole notebook under 900 characters. Return:
{{"tool":"plan","args":{{"goal":"...","plan":["..."],"now":"...","lessons":["..."],"controls":"...","places":"..."}}}}"""

JUDGE_PROMPT = """The learner's screen changed. Image 1 is a strip of the frames BEFORE the change (left to right in
time); Image 2 is the screen AFTER it.{crop_note}
The game: {brief}
The learner's notebook: {notebook}
What the learner was doing: {context}

Judge this change for progress in the game. kind is "progress" (something the game rewards or a new place reached
by the learner's own action), "setback" (a life lost, put back to an earlier position, a resource lost, the
same old place again) or "neutral" (a camera cut, a fade, a menu, nothing decided). respawn is true when the
character was put back to an earlier position or lost a life. valence is one of -1, -0.5, 0, 0.5, 1 and needs
concrete visual evidence; when unsure choose neutral and 0.{crop_ask} Return:
{{"tool":"judge","args":{{"name":"<a few words naming what changed>","kind":"<progress|setback|neutral>",
"valence":<-1|-0.5|0|0.5|1>,"respawn":<true|false>,"evidence":"<one sentence pointing at the pixels>",
"before":"<what the changed region read or showed before>","after":"<the same, after>"}}}}"""
COUNTER_PROMPT = """Read this interface crop by itself. Classify it as counter, gauge, other, or unreadable.
A counter has an explicitly PRINTED integer. Copy only its visible digits; never infer zero from absence,
count icons, or translate a filled circle/bar into a number. A segmented meter is a gauge even if it resembles
a digit. If no complete integer is readable, or several different counters are present, digits must be null.
Return {"tool":"read_counter","args":{"type":"counter|gauge|other|unreadable","digits":"<printed digits or null>"}}."""
JUDGE_HASH = hashlib.sha1((JUDGE_PROMPT + COUNTER_PROMPT).encode("utf-8")).hexdigest()[:12]

VALENCES = (-1.0, -0.5, 0.0, 0.5, 1.0)
NOTEBOOK_KEYS = ("goal", "plan", "now", "lessons", "controls", "places")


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


def filmstrip(before, after, *, width: int = 320) -> np.ndarray:
    """One picture: the BEFORE frames in a row (left to right in time), each at ``width`` px."""
    tiles = []
    for f in list(before)[-4:] + [after]:
        im = np.asarray(f, dtype=np.uint8)
        h, w = im.shape[:2]
        tiles.append(cv2.resize(im, (width, max(1, round(h * width / w))), interpolation=cv2.INTER_AREA))
    h = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, 4, cv2.BORDER_CONSTANT, value=(24, 24, 24)) for t in tiles]
    return np.concatenate(tiles, axis=1)


class Notebook:
    """The mind's persistent beliefs: the long-term goal, the plan, the step now, lessons, controls, places."""

    def __init__(self, path: Path | None) -> None:
        self.path = path
        self.data = {"goal": "", "plan": [], "now": "", "lessons": [], "controls": "", "places": ""}
        self.updated = 0
        self.lock = threading.Lock()
        if path is not None and path.exists():
            try:
                saved = json.loads(path.read_text(encoding="utf-8"))
                self.data.update({k: saved[k] for k in NOTEBOOK_KEYS if k in saved})
                self.updated = int(saved.get("updated", 0))
            except (OSError, ValueError):
                pass

    def update(self, args: dict) -> bool:
        clean = {}
        for k in NOTEBOOK_KEYS:
            v = args.get(k)
            if k in ("plan", "lessons"):
                if isinstance(v, str):
                    v = [v]
                if isinstance(v, (list, tuple)):
                    clean[k] = [str(x).strip()[:160] for x in v if str(x).strip()][:8]
            elif isinstance(v, str):
                clean[k] = v.strip()[:300]
        if not clean.get("goal") and not clean.get("now"):
            return False
        with self.lock:
            self.data.update(clean)
            self.updated += 1
            if self.path is not None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self.path.write_text(json.dumps({**self.data, "updated": self.updated}, ensure_ascii=False, indent=1),
                                     encoding="utf-8")
        return True

    def brief(self) -> dict:
        """What the look and the judge are told: the goal, the plan, the step now, the lessons."""
        with self.lock:
            d = self.data
            if not d["goal"] and not d["now"]:
                return {"goal": "not yet formed: find out what this game rewards", "plan": [], "now": "", "lessons": []}
            return {k: d[k] for k in ("goal", "plan", "now", "lessons")}

    def text(self) -> str:
        with self.lock:
            return json.dumps(self.data, ensure_ascii=False)


class Mind:
    """One VLM, three jobs. ``look`` is blocking (several seconds): run it on a worker."""

    GRID = (4, 8)

    def __init__(self, llm, out_dir: Path | None, *, brief: str = "", log=print) -> None:
        self.llm, self.log = llm, log
        self.brief = str(brief or "an unfamiliar 3D game")
        self.out = Path(out_dir) if out_dir is not None else None
        if self.out is not None:
            self.out.mkdir(parents=True, exist_ok=True)
        self.notebook = Notebook(None if self.out is None else self.out / "notebook.json")
        self.calls = 0
        self.seconds = 0.0
        self.failures = 0
        self.plans = 0
        self.judgements: dict[str, dict] = {}     # region -> latest judgement, valid only for identical crop pixels
        self.search = {}
        self._lock = threading.Lock()
        self.body_observer = BodyObserver(llm)
        self.target_observer = TargetObserver(llm)
        self.body_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="body-observer")
        self.experience = None          # set by the navigator
        self.ground = None
        self.eyes = None
        self.depth = None
        if self.out is not None and (self.out / "judgements.json").exists():
            try:
                saved = json.loads((self.out / "judgements.json").read_text(encoding="utf-8"))
                if saved.get("prompt") == JUDGE_HASH:          # verdicts of another prompt are not this one's
                    self.judgements = dict(saved["judgements"])
            except (OSError, ValueError, TypeError):
                pass

    # -- shared plumbing -------------------------------------------------------------------------------------
    def _ask(self, job: str, prompt: str, images: list, *, max_tokens: int, temperature: float = 0.2):
        """One chat call -> (args dict or None, raw reply, error)."""
        try:
            reply = self.llm.chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                                  images, max_tokens=max_tokens, temperature=temperature,
                                  extra={"chat_template_kwargs": {"enable_thinking": False}})
        except Exception as exc:  # noqa: BLE001
            return None, "", repr(exc)
        tool = extract_tool_call(reply)
        if isinstance(tool, dict) and isinstance(tool.get("args"), dict):
            return tool["args"], reply, None
        return None, reply, f"no {job} call in the reply"

    def _record(self, name: str, rec: dict) -> None:
        if self.out is not None:
            with (self.out / f"{name}.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")

    # -- job: plan ---------------------------------------------------------------------------------------------
    def plan(self, frame: np.ndarray, context: dict, sheet: np.ndarray | None = None, reason: str = "") -> dict | None:
        """Rewrite the notebook from the brief, the notebook and the evidence in ``context``. Blocking."""
        t0 = time.monotonic()
        prompt = PLAN_PROMPT.format(
            sheet_note=" Image 2 is the before/after of the latest scene change." if sheet is not None else "",
            brief=self.brief, notebook=self.notebook.text(),
            outcomes=json.dumps(context.get("outcomes", []), ensure_ascii=False, default=str)[:2500],
            experience=json.dumps(context.get("experience", {}), ensure_ascii=False, default=str)[:1500],
            controls=json.dumps(context.get("controls", {}), ensure_ascii=False, default=str)[:800],
            messages=json.dumps(context.get("messages", []), ensure_ascii=False, default=str)[:800],
            reason=str(reason or "a periodic review")[:200])
        images = [frame] + ([sheet] if sheet is not None else [])
        args, reply, error = self._ask("plan", prompt, images, max_tokens=700, temperature=0.3)
        ok = args is not None and self.notebook.update(args)
        dt = time.monotonic() - t0
        with self._lock:
            self.calls += 1
            self.seconds += dt
            self.plans += int(ok)
            self.failures += int(not ok)
        self._record("plans", dict(time=time.time(), seconds=round(dt, 2), reason=reason, context=context,
                                   notebook=self.notebook.data if ok else None, error=error, reply=reply[:2000]))
        nb = self.notebook.data
        self.log(f"mind plan ({dt:.1f}s): " + (f"goal '{nb['goal'][:80]}' now '{nb['now'][:80]}'" if ok else f"failed ({error})"))
        return dict(nb) if ok else None

    # -- job: judge --------------------------------------------------------------------------------------------
    def _read_counter(self, crop: np.ndarray) -> dict:
        """Transcribe one crop without the game, change direction, or judge's proposed reading."""
        args, reply, error = self._ask("read_counter", COUNTER_PROMPT, [crop], max_tokens=100, temperature=0.0)
        args = args or {}
        digits = args.get("digits")
        valid = (args.get("type") == "counter" and isinstance(digits, str) and 0 < len(digits) <= 9
                 and digits.isascii() and digits.isdecimal())
        return dict(value=int(digits) if valid else None, type=args.get("type"), reply=reply[:300], error=error)

    def judge(self, key: str, before: list, after: np.ndarray, context: str, crop: np.ndarray | None = None) -> dict | None:
        """Judge a change; a HUD reward needs independently read printed digits on both sides. Blocking."""
        pixels = hashlib.sha1(np.ascontiguousarray(crop).tobytes()).hexdigest() if crop is not None else None
        cached = self.judgements.get(key)
        if cached is not None and pixels is not None and cached.get("pixels") == pixels:
            return cached
        t0 = time.monotonic()
        images = [filmstrip(before, after), np.asarray(after, dtype=np.uint8)]
        crop_note = crop_ask = ""
        if crop is not None and np.asarray(crop).size:
            c = np.asarray(crop, dtype=np.uint8)
            images.append(cv2.resize(c, (c.shape[1] * 4, c.shape[0] * 4), interpolation=cv2.INTER_NEAREST))
            crop_note = (" Image 3 is the interface region that changed, magnified: BEFORE on the left of the white bar,"
                         " AFTER on the right.")
            crop_ask = (" Read what the region shows before and after (a number, an icon, a bar); if it reads the same,"
                        " the kind is neutral. A gauge or meter that fills, drains or merely appears is the character's"
                        " condition, not something gained: neutral.")
        prompt = JUDGE_PROMPT.format(crop_note=crop_note, crop_ask=crop_ask, brief=self.brief,
                                     notebook=json.dumps(self.notebook.brief()), context=str(context)[:600])
        args, reply, error = self._ask("judge", prompt, images, max_tokens=260)
        out, counters = None, []
        if args is not None:
            kind = str(args.get("kind", "neutral")).strip().lower()
            kind = kind if kind in ("progress", "setback", "neutral") else "neutral"
            try:
                v = float(args.get("valence", 0.0))
            except (TypeError, ValueError):
                v = 0.0
            valence = min(VALENCES, key=lambda x: abs(x - v))
            evidence = str(args.get("evidence", "")).strip()
            reading = ["" if args.get(k) in (None, "null", "none") else " ".join(str(args[k]).split()).lower()
                       for k in ("before", "after")]
            unchanged = bool(crop_ask) and kind != "neutral" and bool(reading[0]) and reading[0] == reading[1]
            if kind != "neutral" and not evidence:
                kind, valence = "neutral", 0.0   # a verdict without evidence is a guess the replay must not act on
            elif unchanged:
                kind, valence = "neutral", 0.0   # the region reads the same: nothing was gained or lost
            elif kind == "neutral":
                valence = 0.0
            elif (kind == "progress") != (valence > 0):
                valence = 0.5 if kind == "progress" else -0.5
            if key.startswith("hud:") and kind != "neutral":
                if crop_ask and c.shape[1] > 4:
                    half = (c.shape[1] - 4) // 2  # Life's pair has a four-pixel separator.
                    counters = [self._read_counter(part) for part in (c[:, :half], c[:, half + 4:])]
                values = [counter["value"] for counter in counters]
                if (len(values) != 2 or any(value is None for value in values) or values[0] == values[1]
                        or (values[1] > values[0]) != (kind == "progress")):
                    kind, valence = "neutral", 0.0
            respawn = args.get("respawn", False)
            respawn = respawn if isinstance(respawn, bool) else str(respawn).lower() in ("true", "yes", "1")
            out = dict(name=str(args.get("name", ""))[:80], kind=kind, valence=valence,
                       respawn=bool(respawn) and not key.startswith("hud:"),
                       evidence=evidence[:300], reading=" -> ".join(r[:60] for r in reading))
            if key.startswith("hud:") and pixels is not None:
                out.update(pixels=pixels, counter_values=[counter["value"] for counter in counters])
                self.judgements[key] = out
                if self.out is not None:
                    (self.out / "judgements.json").write_text(
                        json.dumps({"prompt": JUDGE_HASH, "judgements": self.judgements}, ensure_ascii=False, indent=1),
                        encoding="utf-8")
        dt = time.monotonic() - t0
        with self._lock:
            self.calls += 1 + len(counters)
            self.seconds += dt
            self.failures += int(out is None)
        self._record("judgements", dict(time=time.time(), seconds=round(dt, 2), key=key, context=context, result=out,
                                        error=error, reply=reply[:800], counter_reads=counters))
        self.log(f"mind judge {key} ({dt:.1f}s): " + (f"{out['kind']} {out['valence']:+.1f} '{out['name']}'" if out else f"failed ({error})"))
        return out

    # -- job: look ---------------------------------------------------------------------------------------------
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
            cv2.circle(allowed, (int((x0 + x1) / 2), y1), int(0.14 * w), 0, -1)   # a destination must cover some ground
        rows, cols = cls.GRID
        out = []
        for r in range(rows):
            for c in range(cols):
                ys, ye, xs, xe = r * h // rows, (r + 1) * h // rows, c * w // cols, (c + 1) * w // cols
                cell = allowed[ys:ye, xs:xe]
                if cell.mean() < 128 or (r, c) in veto:
                    continue
                my, mx = (ye - ys) // 5, (xe - xs) // 5      # the central part of the cell keeps neighbours distinct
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
        out = [c for c in out if 0.05 <= c["point"][0] <= 0.95 and c["point"][1] >= 0.08]   # border rings end 'lost'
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
        """Blocking; run it on a worker. Returns dict(point, cell, id, objective, goal, evidence, avatar, ...)."""
        t0 = time.monotonic()
        with self._lock:
            self.calls += 1
            call = self.calls
        body_future = self.body_pool.submit(self.body_observer.look, frame)
        remembered, evidence = {}, []
        if self.experience is not None:
            remembered, evidence = self.experience.recall(frame, limit=2, actor=context.get("actor", 0))
            context = dict(context, memory=remembered)
        independent_body = body_future.result()
        body_reading = independent_body
        if body_track is not None:
            # Persistent video identity supplies this frame's geometry. The independent observer remains
            # separate evidence for confirming learning, not a reseed.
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
            if self.depth is not None and observed_feet is not None:
                geometry = self.depth.snapshot(frame, observed_feet, body_box)
            ground = self.ground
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
        if objective is not None and 0.02 < objective[0] < 0.98 and 0.02 < objective[1] < 0.98:
            choices = choices + [dict(id=max((c["id"] for c in choices), default=0) + 1,
                                      point=[float(objective[0]), float(objective[1])], cell=[-1, -1])]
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
                    gh, gw = geometry["ground"].shape
                    xy = np.clip((line * [gw, gh]).astype(int), [0, 0], [gw - 1, gh - 1])
                    supported |= float(geometry["ground"][xy[:, 1], xy[:, 0]].mean()) >= 0.8
                return supported
            choices = [c for c in choices if open_ground(c)]
        landmark = None
        if parent_goal is not None and not change_vantage and patches is not None and self.eyes is not None:
            landmark = self.experience.landmark(parent_goal["episode"], patches, self.eyes, body_box=body_box, hud=hud)
            if landmark is not None:
                landmark = dict(landmark, candidate=max((c["id"] for c in choices), default=0) + 1)
                choices = choices + [dict(id=landmark["candidate"], point=landmark["point"], cell=[-1, -1])]
                context = dict(context, landmark_proposal=landmark)
        annotated = self.annotate(frame, choices)
        images = [frame, annotated] + list(evidence)
        prompt = LOOK_PROMPT.format(brief=self.brief, notebook=json.dumps(self.notebook.brief(), ensure_ascii=False),
                                    ids=[c["id"] for c in choices],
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
            reply = self.llm.chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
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
                if choice is None and obj_choice is not None and str(args.get("intent", "")).lower() != "look":
                    # the model named the thing but no ring to walk to: the nearest walkable ring toward it
                    walkable = [c for c in choices if c["cell"] != [-1, -1]]
                    if walkable:
                        choice = min(walkable, key=lambda c: np.linalg.norm(np.asarray(c["point"]) - np.asarray(obj_choice["point"])))
                        cid = choice["id"]
                reused = next((r for r in remembered.get("forward_crossings", [])
                               if r.get("target_now") is not None and not r.get("destination_active")
                               and r.get("confidence", 0) >= 0.5), None)
                if reused is not None and args.get("body_state") == "ground" and args.get("overlay", "none") == "none":
                    # Reuse an executed approach that revealed a deeper region, whenever its source geometry is
                    # recognized. This is a learned destination, never a recorded route.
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
                if args.get("message") and self.experience is not None:
                    self.experience.remember_message(frame, str(args["message"]))
                box, feet = _num(body_reading.get("avatar"), 4), _num(body_reading.get("avatar_point"), 2)
                body_status = "first_person" if body_status == "first_person" and (box is None or feet_clipped) else body_reading["body_status"]
                if body_status in ("occluded", "first_person"):
                    box = feet = None
                if box is not None and (box[2] - box[0] < 0.01 or box[3] - box[1] < 0.01):
                    box = None
                if box is not None:
                    feet = np.array([(box[0] + box[2]) / 2, box[3]])    # the feet are the bottom of the body
                elif feet is not None:
                    box = np.array([feet[0] - 0.04, feet[1] - 0.15, feet[0] + 0.04, feet[1]])
                if box is not None:
                    body_status = "corrected"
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
                                               if k in str(args.get("body_state", "")).lower()), "unknown"),
                              replan=args.get("replan") is True or str(args.get("replan", "")).lower() == "true")
                if choice is None and not error and result["intent"] != "look":
                    error = f"candidate {args.get('candidate')!r} not offered"
                if target_reading is not None:
                    result["objective_point"] = target_reading.get("point")
                    result["target_box"] = target_reading.get("box")
                    if target_reading["visibility"] == "absent" and obj_choice is not None:
                        result["target_rejected"] = "the claimed visible target was absent in the independent inspection"
                    if result["target_box"] is not None:
                        extents = np.asarray(result["target_box"])
                        if np.prod(extents[2:] - extents[:2]) < 0.2 and result["intent"] != "look":
                            # A bounded, visible object that has been approached is an interaction opportunity.
                            # Its controls are discovered by the body, not named by the model.
                            result["intent"] = "test"
                    if result["target_box"] is not None and hud is not None:
                        hh, ww = hud.shape
                        x0, y0, x1, y1 = np.rint(np.asarray(result["target_box"]) * [ww, hh, ww, hh]).astype(int)
                        patch = hud[max(0, y0):min(hh, y1 + 1), max(0, x0):min(ww, x1 + 1)]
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
                ground = self.ground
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
                            # A matching surrounding surface supports a short investigation, not target identity.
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
            stem = f"look_{call:05d}"
            cv2.imwrite(str(self.out / f"{stem}.png"), cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR))
            if geometry is not None:
                inspected = frame.copy()
                mask = geometry["blocked"]
                inspected[mask] = (0.45 * inspected[mask] + 0.55 * np.array([255, 30, 30])).astype(np.uint8)
                cv2.imwrite(str(self.out / f"{stem}_geometry.png"), cv2.cvtColor(inspected, cv2.COLOR_RGB2BGR))
            self._record("looks", dict(call=call, time=time.time(), seconds=round(dt, 2), context=context,
                                       notebook=self.notebook.brief(), result=result, error=error, reply=reply[:1500],
                                       image=f"{stem}.png"))
        self.log(f"mind {call}: {dt:.1f}s " + (f"-> {result['id']} '{result['goal']}' (objective: {result['objective']})"
                                             if result else f"no destination ({error})"))
        return result

    def close(self) -> None:
        self.body_pool.shutdown(wait=False, cancel_futures=True)

    def summary(self) -> dict:
        return dict(calls=self.calls, seconds_per_call=round(self.seconds / max(1, self.calls), 2), failures=self.failures,
                    plans=self.plans, judgements=len(self.judgements), notebook=self.notebook.brief())


__all__ = ["Mind", "Notebook", "filmstrip", "SYSTEM", "LOOK_PROMPT", "PLAN_PROMPT", "JUDGE_PROMPT"]
