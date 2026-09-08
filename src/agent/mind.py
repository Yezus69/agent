"""The mind: a vision-language model used as the slow teacher of the learner, with two jobs.

* ``see``   reads one screen and answers, in one call of about a second: which step of the game's mission is next,
            the ONE visible thing to go to now (or the landmark that leads toward it), its box, how to interact with
            it on arrival, the controlled body's box, and the situation (ground, swimming, dialog, menu, ...). The
            body carries that target through the world's motion and walks; the mind is asked again continuously, so
            the target is re-detected rather than re-chosen.
* ``judge`` says whether a change the fast loop detected (a scene change, an interface counter) was progress, a
            setback or nothing, so the replay can weight what led to it and the mission's memory can advance.

The only game knowledge is the adapter's brief and mission; the prompts themselves name no game.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from agent.llm import extract_tool_call

SYSTEM = """You are the eyes and judgement of a learner that plays a game from the screen alone, holding an ordinary
controller, with no manual, no save states and no outside help. Use what you know about games of this kind, but the
screen is the truth: never claim to see what is not visible and never invent text. Reply with one JSON object and
nothing else."""

SEE_PROMPT = """The game: {brief}
The mission, in order: {mission}

Look at the screen that follows. Which mission step is next (stage, the step's number)? Name the ONE visible thing the
controlled character should go to right now to advance that step: the step's own object if it is visible, else the
nearest visible thing on the way to it (the next piece of path, a bridge, a doorway, an opening, a slope), never a
point beyond water or a drop; if the character is in water, the nearest way onto firm ground. Keep naming the same
thing while it stays the right choice. Give its tight box in 0-1000 image coordinates, or null if nothing visible
helps and the view must be turned. how says what to do on reaching it: {hows}, or none for a thing on the way. body is
the controlled character's tight box (null if hidden). situation is one of ground, swimming, air, dialog, menu,
cutscene, dead. facing, for a creature as the target, is the way it faces: toward (the controlled character or
the camera), away, left or right; else none. message is any readable text shown on the screen, copied exactly,
else empty."""
SEE_SUFFIX = """Achieved so far: {achieved}
Recent outcomes: {recent}
The thing being walked to until now: {target}
Return: {{"tool":"see","args":{{"stage":<number>,"target":"<what>","box":[left_x,top_y,right_x,bottom_y] or null,
"how":"<{how_values}|none>","body":[left_x,top_y,right_x,bottom_y] or null,
"situation":"<ground|swimming|air|dialog|menu|cutscene|dead>","facing":"<toward|away|left|right|none>",
"message":"<text or empty>"}}}}"""

JUDGE_PROMPT = """The learner's screen changed. Image 1 is a strip of the frames BEFORE the change (left to right in
time); Image 2 is the screen AFTER it.{crop_note}
The game: {brief}
The mission, in order: {mission}
Achieved so far: {achieved}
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
SITUATIONS = ("ground", "swimming", "air", "dialog", "menu", "cutscene", "dead")
FACINGS = ("toward", "away", "left", "right")


def _box(v) -> np.ndarray | None:
    """A 0-1000 (or 0-1) box as normalised xyxy with positive area, else None."""
    try:
        a = np.asarray(v, dtype=float)
    except (TypeError, ValueError):
        return None
    if a.shape != (4,) or not np.isfinite(a).all():
        return None
    if a.max() > 1.5:
        a = a / 1000.0
    if (a < -0.05).any() or (a > 1.05).any():
        return None
    a = np.clip(a, 0.0, 1.0)
    return a if (a[2:] - a[:2] > 0.005).all() else None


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


class Mind:
    """One VLM, two jobs. Both calls block for about a second: run them on a worker."""

    def __init__(self, llm, out_dir: Path | None, *, brief: str = "", mission=(), hows=(), log=print) -> None:
        self.llm, self.log = llm, log
        self.brief = str(brief or "an unfamiliar 3D game")
        self.mission = [str(m) for m in mission] or ["make progress in the game"]
        self.hows = tuple(str(h) for h in hows)              # the adapter's programs: what can be done on arrival
        self.prefix = SEE_PROMPT.format(brief=self.brief, mission=self._mission_text(),
                                        hows=", ".join(self.hows) or "nothing in particular")
        self.rtt = 0.0                                        # EMA of a see's round trip (seconds)
        self.out = Path(out_dir) if out_dir is not None else None
        if self.out is not None:
            self.out.mkdir(parents=True, exist_ok=True)
        self.calls = 0
        self.seconds = 0.0
        self.failures = 0
        self.judgements: dict[str, dict] = {}     # region -> latest judgement, valid only for identical crop pixels
        self._lock = threading.Lock()
        if self.out is not None and (self.out / "judgements.json").exists():
            try:
                saved = json.loads((self.out / "judgements.json").read_text(encoding="utf-8"))
                if saved.get("prompt") == JUDGE_HASH:          # verdicts of another prompt are not this one's
                    self.judgements = dict(saved["judgements"])
            except (OSError, ValueError, TypeError):
                pass

    # -- shared plumbing -------------------------------------------------------------------------------------
    def _mission_text(self) -> str:
        return " ".join(f"{k + 1}. {m}" for k, m in enumerate(self.mission))

    def _ask(self, job: str, prompt: str, images: list, *, max_tokens: int, temperature: float = 0.0,
             suffix: str | None = None, attempts: int = 3, timeout: float | None = None):
        """One chat call -> (args dict or None, raw reply, error)."""
        try:
            reply = self.llm.chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                                  images, max_tokens=max_tokens, temperature=temperature, suffix=suffix,
                                  attempts=attempts, timeout=timeout,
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

    def _count(self, seconds: float, ok: bool, calls: int = 1) -> None:
        with self._lock:
            self.calls += calls
            self.seconds += seconds
            self.failures += int(not ok)

    # -- job: see ----------------------------------------------------------------------------------------------
    def see(self, frame: np.ndarray, memory: dict) -> dict | None:
        """Read one screen. ``memory``: achieved (list of str), recent (list of str), target (str or None).
        Returns dict(stage, target, box, how, body, situation) with normalised boxes (None when absent)."""
        t0 = time.monotonic()
        suffix = SEE_SUFFIX.format(achieved="; ".join(memory.get("achieved") or []) or "nothing yet",
                                   recent="; ".join(memory.get("recent") or []) or "none",
                                   target=memory.get("target") or "nothing", how_values="|".join(self.hows))
        # one attempt on a short leash: the next frame is the retry, and a hung call must not hold the body's slot
        args, reply, error = self._ask("see", self.prefix, [frame], max_tokens=260, suffix=suffix, attempts=1, timeout=12.0)
        result = None
        if args is not None:
            try:
                stage = int(args.get("stage"))
            except (TypeError, ValueError):
                stage = 0
            how = str(args.get("how", "none")).strip().lower()
            situation = str(args.get("situation", "ground")).strip().lower()
            target = " ".join(str(args.get("target") or "").split())[:120]
            box = _box(args.get("box"))
            result = dict(stage=max(1, min(len(self.mission), stage)), target=target,
                          box=None if box is None else box.tolist(),
                          how=how if how in self.hows else "none",
                          body=None if (b := _box(args.get("body"))) is None else b.tolist(),
                          situation=situation if situation in SITUATIONS else "ground",
                          facing=next((f for f in FACINGS if f in str(args.get("facing", "")).lower()), "none"),
                          message=" ".join(str(args.get("message") or "").split())[:300])
        dt = time.monotonic() - t0
        self.rtt = dt if self.rtt == 0.0 else 0.9 * self.rtt + 0.1 * dt
        self._count(dt, result is not None)
        image = None
        if self.out is not None and result is not None and self.calls % 5 == 0:
            image = f"see_{self.calls:05d}.png"                  # every fifth answer drawn on its frame, for the owner
            vis = np.ascontiguousarray(frame).copy()
            h, w = vis.shape[:2]
            for key, colour in (("box", (255, 0, 255)), ("body", (0, 255, 0))):
                if result[key] is not None:
                    x0, y0, x1, y1 = np.rint(np.asarray(result[key]) * [w, h, w, h]).astype(int)
                    cv2.rectangle(vis, (x0, y0), (x1, y1), colour, 2)
            cv2.putText(vis, f"{result['stage']} {result['target'][:50]} {result['how']} {result['situation']}", (4, h - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.imwrite(str(self.out / image), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
        self._record("sees", dict(time=time.time(), seconds=round(dt, 2), memory=memory, result=result, error=error,
                                  reply=reply[:600], image=image))
        return result

    # -- job: judge --------------------------------------------------------------------------------------------
    def _read_counter(self, crop: np.ndarray) -> dict:
        """Transcribe one crop without the game, change direction, or judge's proposed reading."""
        args, reply, error = self._ask("read_counter", COUNTER_PROMPT, [crop], max_tokens=100)
        args = args or {}
        digits = args.get("digits")
        valid = (args.get("type") == "counter" and isinstance(digits, str) and 0 < len(digits) <= 9
                 and digits.isascii() and digits.isdecimal())
        return dict(value=int(digits) if valid else None, type=args.get("type"), reply=reply[:300], error=error)

    def judge(self, key: str, before: list, after: np.ndarray, context: str, crop: np.ndarray | None = None,
              memory: dict | None = None) -> dict | None:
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
        prompt = JUDGE_PROMPT.format(crop_note=crop_note, crop_ask=crop_ask, brief=self.brief, mission=self._mission_text(),
                                     achieved="; ".join((memory or {}).get("achieved") or []) or "nothing yet",
                                     context=str(context)[:600])
        args, reply, error = self._ask("judge", prompt, images, max_tokens=260, temperature=0.2)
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
        self._count(dt, out is not None, 1 + len(counters))
        self._record("judgements", dict(time=time.time(), seconds=round(dt, 2), key=key, context=context, result=out,
                                        error=error, reply=reply[:800], counter_reads=counters))
        self.log(f"mind judge {key} ({dt:.1f}s): " + (f"{out['kind']} {out['valence']:+.1f} '{out['name']}'" if out else f"failed ({error})"))
        return out

    def summary(self) -> dict:
        return dict(calls=self.calls, seconds_per_call=round(self.seconds / max(1, self.calls), 2), failures=self.failures,
                    see_rtt=round(self.rtt, 2), judgements=len(self.judgements))


__all__ = ["Mind", "filmstrip", "SYSTEM", "SEE_PROMPT", "SEE_SUFFIX", "JUDGE_PROMPT", "SITUATIONS"]
