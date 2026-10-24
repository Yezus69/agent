import collections
import json
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from couch.adapter.base import stick_cell
from couch.agent import atlas_view

STICKS = ("none", "up", "up-right", "right", "down-right", "down", "down-left", "left", "up-left")
PLAY = ("You are playing this game yourself, for the first time, the way a person does on a couch: you hold the controller, you watch the screen, "
        "you remember what you saw and what happened when you tried things, you work out what the game wants and you go and do it. Several of your "
        "bodies play the same game in parallel from the same power-on; they all share the NOTEBOOK below, which is your own memory of this game, "
        "written by you from your own play. Use everything you already know about games like this. You are shown 4 frames of THIS body in time order: "
        "15 s ago, 10 s ago, 5 s ago and NOW (the last image), each the screen upscaled 2x. Under LAST DECISIONS are your recent instructions to this "
        "body, what you expected, and what the controller reports happened to each. Your answer reaches the body about {lat} s after the NOW frame. Your "
        "hands are fast: while you think, the controller keeps walking the body toward your intents, finding them again on every new frame; {hands} "
        "and with nothing left to do it stands still, so never leave a body waiting where it can be hurt without intents or a program. worked: whether your "
        "last instruction to this body did what you expected (yes, no, partly, unclear), judged from the frames and the controller's report. Then give "
        "the next action for this body. kind go: a point on the LAST image ({coords}) where the body's feet should stand next; the controller walks toward it ({steer}), so choose the next "
        "point on a clear ground path toward the objective, 2-10 s of walking away; use: the buttons the "
        "controller may press on the way (for example A to hop over a low obstacle or a gap), normally none; then: a program to run when it arrives "
        "or when it stops moving near the point (a jump, a dive, a ground pound, a punch, grabbing and throwing something with B, pressing A at a sign "
        "or a dialog, entering a door or a painting). intents: up to 3 places or things, in order, the body should head for after the point, each "
        "a few words naming it as it looks on the screen (for example 'the near end of the wooden bridge', 'the far end of the bridge', 'the grassy "
        "path left of the fenced field'); after the point (and its then-program) the controller finds each one on fresh frames and walks there "
        "(up to 25 s each), and asks you again when the body heads for the last one, so give 2-3 when the way ahead is clear and the body keeps "
        "playing while you think; an empty list means stop at the point. kind program: run the program now from this frame (precise moves, swimming strokes, a camera "
        "turn), then head for the intents; cycles: how many times in a row to run a program or a then-program (1 = once; up to 8, at most 30 s in "
        "all), for strokes, a long walk or repeated tries such as several ground pounds. kind edge: the place to go is off screen in that direction; the body walks that way for up to 10 s, then heads for the intents. A "
        "program is up to 16 steps, each a stick direction as the controls of the brief define it (up = forward, away from the camera), a tilt (full or "
        "half), the buttons held during the step, and a duration in ticks of 0.1 s (total at most 100 per cycle); stick toward means toward the goal "
        "object the controller tracks (up when it tracks none). Buttons listed in a step are held "
        "down for the whole step and the game counts that as ONE press; the same button in consecutive steps stays held; to press again put a step "
        "without it in between (ticks 1); a camera turn is one short press (ticks 1-2) per notch; a jump is A held 3-8 ticks, a higher jump longer. "
        "When you are asked again: for a go, about {lat} s before the body is expected to reach the point, so your answer lands as it arrives (decide "
        "what comes after the point and the intents if they will be done by then); for a program that presses buttons, once it has ended and the body "
        "has settled, so you can see what it did; for a stick-only or repeated program, about {lat} s before its end; end every program in a safe place. If the view changed so much while you were deciding that your point cannot "
        "be found, the controller looks for the first intent on the new frame instead and tells you; if the camera cuts to a new view (a new area, an arena, "
        "a screen), the controller drops the current instruction and any answer decided on the old view and asks you again. expect: what the screen "
        "should show if the action works, so you can check it next time. note: write a sentence ONLY when you learned something durable about this "
        "game worth keeping in the NOTEBOOK (where a place leads, what a button or combination does, a hazard, a trick that worked, what the objective "
        "needs), else an empty string. keep_frame: true when the NOW frame shows a place or thing worth remembering with the note. Prefer trying "
        "things over waiting; a body that is stuck or looping should try something it has not tried; YOUR ATTEMPTS shows how often your bodies tried each "
        "intent and how it went: do not keep sending bodies at what keeps failing, try another way. Answer JSON only.")
REFLECT = ("Rewrite your NOTEBOOK for this game. Below are the current NOTEBOOK, the notes your bodies wrote since the last rewrite (oldest first, with the "
           "body and the game time), your bodies' most recent decisions with their outcomes, and a sheet of the frames you chose to keep, numbered, with "
           "their notes. Keep what is true and useful for playing better; drop what is stale or wrong; merge duplicates. Every body reads the notebook "
           "without the sheet, so never refer to frame numbers or to a particular body, and do not repeat the game brief. Sections, in this order: MAP "
           "(places and what connects to what, as you found them); CONTROLS (what buttons and combinations do in this game, as you found them); OBJECTIVES "
           "(every objective you know of or suspect in the places your bodies can reach, from your own knowledge of games like this and from what you "
           "saw: for each, what it needs, how far your bodies got with it, and the next concrete step; the cheapest objectives first); WORKED (approaches "
           "that worked); FAILED (each approach that did not work, with its cause, so it is not repeated); OPEN QUESTIONS (what to try next to learn). At "
           "most 900 words, plain sentences; the notebook may grow as more of the game is seen, and CONTROLS keeps only what the brief does not say. Also "
           "give keep: the numbers of the kept frames still worth keeping (at most 16); and assign: for each body in order (body 0 first, {n} in all) the "
           "objective it pursues until the next rewrite, a short phrase from OBJECTIVES. Spread the bodies over the most promising objectives so that "
           "several are tried at once, and move bodies off an objective that made no progress. Answer JSON only.")
TILTS = ("full", "half")
try:
    FONT = ImageFont.truetype("arial.ttf", 22)
except OSError:
    FONT = ImageFont.load_default(22)


def schema(buttons, atlas=False):
    step = {"type": "object", "properties": {"stick": {"type": "string", "enum": list(STICKS) + ["toward"]}, "tilt": {"type": "string", "enum": list(TILTS)}, "buttons": {"type": "array", "items": {"type": "string", "enum": list(buttons)}}, "ticks": {"type": "integer"}},
            "required": ["stick", "tilt", "buttons", "ticks"], "additionalProperties": False}
    action = {"type": "object", "properties": {"kind": {"type": "string", "enum": ["go", "program", "edge"] + list(atlas_view.KINDS if atlas else ())}, "x": {"type": "integer"}, "y": {"type": "integer"}, "use": {"type": "array", "items": {"type": "string", "enum": list(buttons)}},
                                               "edge": {"type": "string", "enum": ["none", "left", "right", "top", "bottom"]}, "then": {"type": "array", "items": step}, "program": {"type": "array", "items": step}, "cycles": {"type": "integer"}},
              "required": ["kind", "x", "y", "use", "edge", "then", "program", "cycles"], "additionalProperties": False}
    if atlas:
        action["properties"] |= {"id": {"type": ["string", "null"]}, "surface": {"type": ["string", "null"]}, "relation": {"type": ["string", "null"], "enum": list(atlas_view.RELATIONS) + [None]}}
        action["required"] += ["id", "surface", "relation"]
    return {"type": "object", "properties": {"worked": {"type": "string", "enum": ["yes", "no", "partly", "unclear"]}, "where": {"type": "string"}, "action": action, "intents": {"type": "array", "items": {"type": "string"}, "maxItems": 3}, "expect": {"type": "string"},
                                            "note": {"type": "string"}, "keep_frame": {"type": "boolean"}}, "required": ["worked", "where", "action", "intents", "expect", "note", "keep_frame"], "additionalProperties": False}


REFLECTED = {"type": "object", "properties": {"notebook": {"type": "string"}, "keep": {"type": "array", "items": {"type": "integer"}}, "assign": {"type": "array", "items": {"type": "string"}}},
             "required": ["notebook", "keep", "assign"], "additionalProperties": False}
def toward(d, half, cells):
    g = int(round(np.sqrt(cells)))
    c, r, m = g // 2, 1 if half else g // 2, 0.0 if d is None else max(abs(d[0]), abs(d[1]))
    dx, dy = (0.0, -1.0) if m < 1e-6 else (d[0] / m, d[1] / m)
    return (c + int(round(-dy * r))) * g + c + int(round(dx * r))


def program(steps, buttons, factors, limit=100, d=None):
    out, total = [], 0
    for s in steps[:16]:
        n = max(1, min(int(s.get("ticks", 1)), limit - total))
        if total >= limit:
            break
        st, half = s.get("stick", "none"), s.get("tilt") == "half"
        pad = [factors[0] // 2 if st == "none" else toward(d, half, factors[0]) if st == "toward" else stick_cell(st, half)] + [0] * (len(factors) - 1)
        for b in s.get("buttons", []):
            if b in buttons:
                pad[1 + buttons.index(b)] = 1
        out += [pad] * n
        total += n
    return np.array(out, np.int64).reshape(-1, len(factors))


def looped(steps, buttons, factors, cycles=1, d=None):
    pads, cycles = program(steps or [], buttons, factors, d=d), min(8, max(1, int(cycles or 1)))
    if cycles > 1 and len(pads) and (pads[0, 1:] & pads[-1, 1:]).any():
        pads = np.concatenate([pads, np.array([[pads[-1, 0]] + [0] * (len(factors) - 1)], np.int64)], 0)
    return pads, cycles


def words(pads, buttons):
    names = {stick_cell(s, h): "stick " + s.replace("up", "forward").replace("down", "back") + (" half" if h else "") for s in STICKS[1:] for h in (False, True)}
    out = []
    for p in pads:
        w = " + ".join([names.get(int(p[0]), "")] * (int(p[0]) in names) + [b for b, v in zip(buttons, p[1:]) if v]) or "nothing"
        if out and out[-1][0] == w:
            out[-1][1] += 1
        else:
            out.append([w, 1])
    return ", then ".join(f"{w} for {k / 10:.1f} s" for w, k in out[:6]) + (", ..." if len(out) > 6 else "")


STOP = {"the", "a", "an", "of", "to", "on", "in", "at", "and", "toward", "towards", "with", "near", "beside", "from", "into", "onto", "its", "by", "for", "then", "that", "this", "is", "it"}


class Ledger:
    def __init__(self, path):
        self.path, self.rows, self.dirty = Path(path), json.loads(Path(path).read_text()) if Path(path).exists() else [], 0

    @staticmethod
    def words(phrase):
        return {w for w in "".join(c if c.isalnum() else " " for c in phrase.lower()).split() if w not in STOP and len(w) > 2}

    def find(self, phrase):
        w = self.words(phrase)
        best, score = None, 0.6
        for r in self.rows:
            k = set(r["words"])
            j = len(w & k) / max(1, len(w | k))
            if j >= score:
                best, score = r, j
        if best is None:
            best = {"phrase": phrase, "words": sorted(w), "tries": 0, "reached": 0, "gave_up": 0, "replaced": 0, "hurt": 0, "secs": 0.0}
            self.rows.append(best)
        return best

    def event(self, phrase, kind, secs=0.0):
        if not phrase:
            return
        r = self.find(phrase)
        r[kind] = r.get(kind, 0) + 1
        if kind == "reached":
            r["secs"] += secs
        self.dirty += 1
        if self.dirty >= 50:
            self.save()

    def save(self):
        self.dirty = 0
        self.path.write_text(json.dumps(self.rows))

    def text(self, k=14):
        rows = sorted(self.rows, key=lambda r: -r["tries"])[:k]
        return "".join(f"- '{r['phrase']}': tried {r['tries']}, reached {r['reached']}" + (f" (mean {r['secs'] / r['reached']:.0f} s)" if r["reached"] else "")
                       + f", gave up {r['gave_up']}, replaced before reaching {r['replaced']}, hurt on the way {r['hurt']}"
                       + (f", its program verified {r.get('verified', 0)} of {r.get('verified', 0) + r.get('not_verified', 0)} firings" if r.get("verified", 0) + r.get("not_verified", 0) else "") + "\n" for r in rows if r["tries"])


class Notebook:
    def __init__(self, root, limit=12):
        self.root, self.limit = Path(root), limit
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "places").mkdir(exist_ok=True)
        self.lock = threading.Lock()
        self.text = (self.root / "notebook.md").read_text() if (self.root / "notebook.md").exists() else ""
        self.places = [json.loads(l) for l in open(self.root / "places.jsonl")] if (self.root / "places.jsonl").exists() else []
        self.n = max([int(Path(r["frame"]).stem) for r in self.places] + [int(f.stem) for f in (self.root / "places").glob("*.jpg")], default=0)
        done = int((self.root / "reflected").read_text()) if (self.root / "reflected").exists() else 0
        self.fresh = [json.loads(l) for l in open(self.root / "notes.jsonl")][done:] if (self.root / "notes.jsonl").exists() else []
        self.written = done + len(self.fresh)
        self.assign = json.loads((self.root / "assign.json").read_text()) if (self.root / "assign.json").exists() else []
        self.ledger = Ledger(self.root / "ledger.json")

    def note(self, env, t, text, frame=None):
        with self.lock:
            row = {"env": int(env), "t": int(t), "note": text}
            if frame is not None:
                self.n += 1
                row["frame"] = f"places/{self.n:05d}.jpg"
                cv2.imwrite(str(self.root / row["frame"]), np.ascontiguousarray(frame[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 90])
                self.places.append(row)
                with open(self.root / "places.jsonl", "a") as fh:
                    fh.write(json.dumps(row) + "\n")
            self.fresh.append(row)
            self.written += 1
            with open(self.root / "notes.jsonl", "a") as fh:
                fh.write(json.dumps(row) + "\n")

    def sheet(self):
        with self.lock:
            kept = [r for r in self.places if r.get("kept")]
            new = [r for r in self.places if not r.get("kept")]
            rows = (kept[-self.limit:] + new)[-2 * self.limit:]
        if not rows:
            return None, []
        im = Image.new("RGB", (4 * 320, (len(rows) + 3) // 4 * (240 + 30)), (255, 255, 255))
        for j, r in enumerate(rows):
            x, y = (j % 4) * 320, (j // 4) * 270
            try:
                im.paste(Image.open(self.root / r["frame"]).resize((320, 240)), (x, y + 30))
            except OSError:
                continue
            ImageDraw.Draw(im).text((x + 4, y + 2), f"#{j + 1} {r['note'][:26]}", fill=(0, 0, 0), font=FONT)
        return np.asarray(im), rows

    def rewrite(self, text, keep, rows, seen, assign=()):
        with self.lock:
            if assign:
                self.assign = list(assign)
                (self.root / "assign.json").write_text(json.dumps(self.assign))
            kept = {rows[k - 1]["frame"] for k in keep if 1 <= k <= len(rows)}
            shown = {r["frame"] for r in rows}
            for r in self.places:
                if r["frame"] in kept:
                    r["kept"] = True
            for r in self.places:
                if r["frame"] in shown and r["frame"] not in kept:
                    (self.root / r["frame"]).unlink(missing_ok=True)
            self.places = [r for r in self.places if r["frame"] not in shown or r["frame"] in kept]
            self.text, self.fresh = text, self.fresh[seen:]
            (self.root / "notebook.md").write_text(text)
            (self.root / "reflected").write_text(str(self.written - len(self.fresh)))
            with open(self.root / "places.jsonl", "w") as fh:
                for r in self.places:
                    fh.write(json.dumps(r) + "\n")

    def recent(self):
        with self.lock:
            return list(self.fresh)


GROUND = ("The player controls Mario in this 3D game and wants this next: \"{intent}\". On this image, point_2d is where Mario's feet should stand next to get "
          "there: a spot on clear walkable ground toward it, about 2-5 s of walking from Mario, or the place itself when it is that close. done is true when Mario "
          "is already there. visible is false when the place is not on the image, and side then says where it is. hazards: every enemy or hazard on the image "
          "that could hurt Mario. All points relative to the image in 0-1000.")
HAZARDS = "The player controls Mario in this 3D game. hazards: every enemy or hazard on this image that could hurt Mario, points relative to the image in 0-1000."
STEP = ("The player controls Mario in this 3D game and is heading for: \"{intent}\". point_2d is a spot on solid walkable ground about two seconds of "
        "running ahead of Mario, clearly away from his feet, in the direction that makes progress toward that place (if it is off screen, toward the edge "
        "it lies beyond): not into water, not off an edge, not into an enemy. jump is true when Mario must jump now (onto a ledge or a platform, over a gap, "
        "an obstacle or an enemy). done is true only when Mario is already standing at that place. visible says whether the place itself is on the image. "
        "Points relative to the image in 0-1000.")
READY = (" Next the player will do this: {move}. ready is true only when, on this image, Mario is already at the spot where that must begin: right at "
         "or in front of the thing it acts on; false while he is still on the way or that spot is not on the image.")
READY_ON = (" Next the player will do this from where Mario stands: {move}. It starts by jumping or pounding straight up, so ready is true only when, "
            "on this image, Mario is standing ON TOP of the thing it acts on; false while he is beside it, under it or still on the way, or it is not on the image.")
PT = {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2}
CHECK = ("The player controls Mario in this 3D game and was trying to get to: \"{intent}\". Is Mario at that place now (standing on it, or right at it)? "
         "Answer yes only when you can see it.")
NEAR = ("The player controls Mario in this 3D game and is heading for: \"{intent}\". Is Mario close to that place now: the place itself is on the image and "
        "Mario is within a few steps of it, about two seconds of walking or less? Answer no when it is farther away, hidden, not on the image, or you are unsure.")
CHECKS = {"type": "object", "properties": {"yes": {"type": "boolean"}}, "required": ["yes"], "additionalProperties": False}
ARRIVE2 = ("{n} The player was trying to get the character to: \"{intent}\".{expect} Is the character at that place now, in the {last} frame? "
           "Answer yes when it stands on it or right at it; partly when the place is on the image and the character is at its edge, a step or two from it, or on the way onto it; "
           "no when it is farther away, not on the image, or you cannot tell.")
EXPECT = " The player expected this: \"{expect}\"."
ANSWER = {"type": "object", "properties": {"answer": {"type": "string", "enum": ["yes", "partly", "no"]}}, "required": ["answer"], "additionalProperties": False}


def arrival(now, intent, expect="", before=None):
    two = before is not None
    text = ARRIVE2.format(n="Two frames of a video game, one second apart; the second is now." if two else "One frame of a video game.", intent=intent, expect=EXPECT.format(expect=expect) if expect else "", last="second" if two else "")
    return ([before, now] if two else [now]), text.replace("in the  frame", "in this frame")
WHEN = ("This is one frame of a video game. Does the frame show this right now: \"{intent}\"? Answer yes only when you can see it; no when it is not "
        "on the image or you are unsure.")
ONTOP = ("The player controls Mario in this 3D game. Is Mario standing ON TOP of this: \"{intent}\"? Answer yes only when his feet are on its top "
         "surface; no when he is beside it, under it, in the air, on something else that looks similar, or it is not on the image.")
STEPS = {"type": "object", "properties": {"visible": {"type": "boolean"}, "side": {"type": "string", "enum": ["none", "left", "right", "ahead", "behind"]}, "done": {"type": "boolean"},
                                         "jump": {"type": "boolean"}, "point_2d": PT}, "required": ["visible", "side", "done", "jump", "point_2d"], "additionalProperties": False}
STEPSR = {**STEPS, "properties": {**STEPS["properties"], "ready": {"type": "boolean"}}, "required": STEPS["required"] + ["ready"]}
SEEN = {"type": "object", "properties": {"hazards": {"type": "array", "items": PT, "maxItems": 8}}, "required": ["hazards"], "additionalProperties": False}
FIND = {"type": "object", "properties": {"visible": {"type": "boolean"}, "side": {"type": "string", "enum": ["none", "left", "right", "ahead", "behind"]}, "done": {"type": "boolean"},
                                         "point_2d": PT, "hazards": SEEN["properties"]["hazards"]}, "required": ["visible", "side", "done", "point_2d", "hazards"], "additionalProperties": False}


class Grounder:
    def __init__(self, local, n, hw=(240, 320), overlay=0.3, fast=False):
        self.local, self.n, self.hw, self.overlay, self.fast = local, n, hw, overlay, fast
        self.fut, self.asked = [None] * n, np.full(n, -10 ** 9)
        self.cells, self.looks, self.calls, self.lost = np.zeros(300), 0, 0, 0
        self.checks = []

    def check(self, mid, stage, frame, intent):
        self.checks.append((mid, stage, self.local.ask((NEAR if stage == 2 else WHEN if stage == 3 else CHECK).format(intent=intent), [frame], schema=CHECKS, key=json.dumps({"check": mid, "stage": stage}), scale=1)))

    def ontop(self, mid, frame, intent):
        self.checks.append((mid, 0, self.local.ask(ONTOP.format(intent=intent), [frame], schema=CHECKS, key=json.dumps({"ontop": mid}), scale=1)))

    def verdicts(self):
        done, self.checks = [c for c in self.checks if c[2].done()], [c for c in self.checks if not c[2].done()]
        out = []
        for mid, stage, f in done:
            try:
                a = f.result()
            except Exception:
                a = None
            out.append((mid, stage, bool(a.get("yes")) if isinstance(a, dict) else None))
        return out

    def ask(self, i, t, frame, intent=None, move=None, on=False):
        if self.fast:
            text, schema, scale = (STEP.format(intent=intent) + (READY_ON if on else READY).format(move=move), STEPSR, 1) if move else (STEP.format(intent=intent), STEPS, 1)
        else:
            text, schema, scale = (GROUND.format(intent=intent), FIND, 2) if intent else (HAZARDS, SEEN, 2)
        self.fut[i], self.asked[i] = (t, intent, self.local.ask(text, [frame], schema=schema, key=json.dumps({"env": i, "t": int(t), "intent": intent, "fast": self.fast} | ({"move": move} if move else {})), scale=scale)), t
        self.calls += 1

    def px(self, p):
        return min(self.hw[1] - 1.0, max(0.0, p[0] * self.hw[1] / 1000)), min(self.hw[0] - 1.0, max(0.0, p[1] * self.hw[0] / 1000))

    def take(self, i):
        f = self.fut[i]
        if f is None or not f[2].done():
            return None
        self.fut[i] = None
        try:
            a = f[2].result()
        except Exception:
            a = None
        if not isinstance(a, dict):
            self.lost += 1
            return None
        pts = [self.px(p) for p in a.get("hazards") or [] if isinstance(p, list) and len(p) == 2]
        cell = [int(y // 16) * 20 + int(x // 16) for x, y in pts]
        self.looks += 1
        for c in set(cell):
            self.cells[c] += 1
        keep = [p for p, c in zip(pts, cell) if self.looks < 40 or self.cells[c] / self.looks < self.overlay]
        out = {"t": f[0], "intent": f[1], "hazards": keep}
        if f[1] and isinstance(a.get("point_2d"), list) and len(a["point_2d"]) == 2:
            out |= {"visible": bool(a.get("visible")), "side": a.get("side", "none"), "done": bool(a.get("done")), "jump": bool(a.get("jump")), "ready": bool(a.get("ready")), "target": self.px(a["point_2d"])}
        return out

    def stats(self):
        return {"ground_calls": self.calls, "ground_lost": self.lost} | {"ground_" + k[3:]: v for k, v in self.local.stats().items() if k in ("s2_p50", "s2_p90")}


class Player:
    instant = False

    def __init__(self, s2, brief, n, buttons, factors, notebook, hw=(240, 320), every=200, gap=10, effort="medium", reflect=600.0, hz=10.0, log=None, head=None, models=(("gpt-6.1-sol", 95), ("gpt-6-luna", 99)), reflector=None, avoid=False, rel=False, writer=None, lanes=(), atlas=None):
        self.s2, self.brief, self.n, self.buttons, self.factors, self.book, self.hw = s2, brief, n, list(buttons), list(factors), notebook, hw
        self.books = notebook if isinstance(notebook, list) else [notebook] * n
        self.book = self.books[0]
        self.every, self.gap, self.effort, self.reflect_every, self.hz, self.log, self.head = every, gap, effort, reflect, hz, log, head
        self.models, self.tier, self.streak, self.reflector, self.avoid, self.rel, self.writer, self.lanes = list(models), 0, 0, reflector, avoid, rel, writer, list(lanes)
        self.atlas = atlas
        self.schema = schema(self.buttons, atlas is not None)
        self.ring = [collections.deque(maxlen=151) for _ in range(n)]
        self.fut, self.asked, self.answers, self.void = [None] * n, np.full(n, -10 ** 9), [], np.zeros(n, bool)
        self.last = [collections.deque(maxlen=3) for _ in range(n)]
        self.outcome, self.tok3 = [""] * n, None
        self.reflecting, self.reflected, self.reflections, self.t0 = None, {}, 0, time.time()
        self.calls = self.failed = self.reflex = 0
        self.hasked, self.since, self.metered, self.lat, self.wait = np.full(n, -10 ** 9), np.full(n, -1), time.time(), 70, 60.0

    def offer(self, jpgs):
        for i, j in enumerate(jpgs):
            self.ring[i].append(j)

    def drop(self, i):
        self.void[i] = self.fut[i] is not None
        self.ring[i].clear()
        self.last[i].clear()
        self.outcome[i] = ""

    def attempt(self, phrase, kind, secs=0.0, env=0):
        self.books[env].ledger.event(phrase, kind, secs)

    def same(self, a, b):
        if not a or not b:
            return False
        x, y = Ledger.words(a), Ledger.words(b)
        return len(x & y) / max(1, len(x | y)) >= 0.6

    def report(self, i, what):
        self.outcome[i] = f"{self.outcome[i]}; {what}" if self.outcome[i] and what not in self.outcome[i] else what

    def settled(self, i, t):
        out = self.outcome[i]
        if self.since[i] >= 0:
            out = (out + "; " if out else "") + f"System 2 was unavailable and the body followed its reflex pointer for {round((t - self.since[i]) / self.hz)} s"
        return out

    def text(self, i, t):
        book = self.books[i]
        head = f"{self.brief}\n\nNOTEBOOK (your own, shared by all your bodies):\n{book.text or '(empty: you have just started this game)'}\n\n"
        fresh = book.recent()[-15:]
        notes = "RECENT NOTES from your bodies, not yet merged into the notebook (oldest first):\n" + ("".join(f"- body {r['env']}, {round((t - r['t']) / self.hz)} s ago: {r['note']}\n" for r in fresh) or "- none yet\n") + "\n"
        tried = book.ledger.text()
        notes += ("YOUR ATTEMPTS SO FAR (all bodies, this game; intents your bodies headed for and how it went):\n" + tried + "\n") if tried else ""
        last = "LAST DECISIONS for this body (oldest first):\n" + ("".join(f"- {round((t - u) / self.hz)} s ago, at {w}: {a}; expected: {e}; controller: {o or 'running'}\n" for u, w, a, e, o in self.last[i]) or "- none yet\n")
        goal = book.assign[i] if i < len(book.assign) and book.assign[i] else "none assigned yet: follow the notebook's OBJECTIVES"
        hands = ("it also steps away from enemies and hazards it sees, but not from drops or water," if self.avoid else "it does not avoid enemies, hazards, drops or water,")
        if getattr(self, "concrete_intents", False):
            hands += " each intent must name one visually distinguishable destination AND the observable relation that completes it, such as feet on top of a platform, through a doorway into the next room, or at the foot of a staircase; do not give only an object's name; avoid direction-only instructions or unbounded terrain such as open grass, continuing left, or a path away from something; use a program when there is no distinguishable destination,"
            notes += "Your hands now learn from verified outcomes of your own attempts. Use your own attempt history to practise unresolved obstacles that block the game's objective, then move on when they work; assign that practice yourself at notebook reflections.\n"
        return (head + notes + last + f"\nYou are body {i} of {self.n}. Game time for this body: {round(t / self.hz)} s since power-on. OBJECTIVE FOR THIS BODY (from your last notebook rewrite): {goal}\n\n"
                + PLAY.format(lat=max(1, round(self.lat / self.hz)), hands=hands, steer="steering around enemies but not drops or water" if self.avoid else "it avoids nothing",
                              coords="x and y relative to the image in 0-1000, 0 0 at the top left and 1000 1000 at the bottom right" if self.rel else "pixels of the ORIGINAL frame = half the position in the image you see; origin top left, x right, y down"))

    def ask(self, i, t):
        r = self.ring[i]
        if not len(r) or self.fut[i] is not None:
            return
        if self.last[i]:
            self.last[i][-1][4] = self.settled(i, t)
        self.since[i] = -1
        secs = getattr(self.s2, "secs", None)
        if secs:
            self.lat = int(np.clip(np.median(secs[-50:]) * self.hz, 30, 150))
        frames = [cv2.imdecode(np.frombuffer(r[max(0, len(r) - 1 - j)], np.uint8), cv2.IMREAD_COLOR)[..., ::-1] for j in (150, 100, 50, 0)]
        model, cap = self.models[self.tier]
        model = self.lanes[i % len(self.lanes)] if self.lanes and self.tier == 0 else model
        maps, extra = self.atlas.show(i, t) if self.atlas is not None else ([], "")
        text, key = self.text(i, t) + extra, f"play:{i}:{t}:{model}"
        if getattr(self.s2, "log", None):
            with open(Path(self.s2.log).with_name("prompts.jsonl"), "a") as fh:
                fh.write(json.dumps({"key": key, "text": text}) + "\n")
        pics = [cv2.resize(f, (f.shape[1] * 2, f.shape[0] * 2), interpolation=cv2.INTER_NEAREST) for f in frames] + maps if maps else frames
        self.fut[i], self.asked[i] = (t, frames[-1], self.s2.ask(text, pics, schema=self.schema, effort=self.effort, key=key, scale=1 if maps else 2, model=model, cap=cap, timeout=self.wait)), t
        self.calls += 1

    def describe(self, a):
        act, toward = a["action"], (", toward " + ", then ".join(f"'{x}'" for x in a["intents"][:3])) if isinstance(a.get("intents"), list) and a["intents"] else ""
        if act["kind"] == "go":
            return f"go to ({act['x']}, {act['y']})" + (f" using {'+'.join(act['use'])}" if act.get("use") else "") + (f" then {self.steps(act.get('then') or act.get('program') or [])}" if act.get("then") or act.get("program") else "") + toward
        if act["kind"] == "program":
            return f"program {self.steps(act['program'])}" + (f" x{act['cycles']}" if (act.get("cycles") or 1) > 1 else "") + toward
        if act["kind"] in atlas_view.KINDS:
            return f"map {act['kind']} {act.get('id')}" + (f" at ({act['x']}, {act['y']})" if act["kind"] == "click" else "") + (f" on {act['surface']}" if act.get("surface") else "") + (f" {act['relation']}" if act.get("relation") else "") + toward
        return f"go off screen to the {act['edge']}" + toward

    def steps(self, steps):
        return "; ".join(f"{s['stick']}{'/half' if s['tilt'] == 'half' else ''}{'+' + '+'.join(s['buttons']) if s['buttons'] else ''} x{s['ticks']}" for s in steps[:8])

    def __call__(self, t, idle, free=None):
        out = [None] * self.n
        for i in range(self.n):
            f = self.fut[i]
            if f is not None and f[2].done() and self.void[i]:
                self.fut[i], self.void[i] = None, False
            elif f is not None and f[2].done():
                t0, frame, fut = f
                self.fut[i] = None
                try:
                    a = fut.result()
                except Exception:
                    a = None
                try:
                    out[i] = self.decide(i, t0, t, frame, a)
                except (KeyError, TypeError, ValueError, AttributeError, IndexError):
                    out[i], a = None, None
                late = a is None and t - t0 >= self.wait * self.hz
                self.failed += a is None
                self.streak = self.streak + 1 if a is None and not late else 0
                self.answers.append({"env": i, "asked": int(t0), "t": int(t), "answer": a, "model": (self.lanes[i % len(self.lanes)] if self.lanes and self.tier == 0 else self.models[self.tier][0]) if self.tier < len(self.models) else "reflex"})
                if late:
                    self.report(i, "your previous answer did not arrive in time")
                    self.asked[i] = t - self.every
                elif a is None:
                    self.asked[i] = t + 300 - self.every
                    if self.streak >= 3 and self.tier + 1 < len(self.models):
                        self.tier, self.streak = self.tier + 1, 0
                    continue
            if time.time() - self.metered > 600:
                self.metered = time.time()
                self.s2.meter()
                self.tier = next((k for k, (_, cap) in enumerate(self.models) if (self.s2.weekly or 0) < cap), len(self.models))
            capped = self.tier >= len(self.models) or (self.s2.weekly or 0) >= self.models[self.tier][1]
            lane = self.lanes[i % len(self.lanes)] if self.lanes and self.tier == 0 else (self.models[self.tier][0] if self.tier < len(self.models) else None)
            blocked = capped or self.asked[i] > t or getattr(self.s2, "cooling", lambda m=None: False)(lane) or t < 15 * i
            if out[i] is None and self.fut[i] is None and not blocked and (free is None or free[i]) and (t - self.asked[i] >= self.every or (idle[i] and t - self.asked[i] >= self.gap)):
                self.ask(i, t)
            elif out[i] is None and blocked and self.head is not None and self.tok3 is not None and (t - self.hasked[i] >= 120 or (idle[i] and t - self.hasked[i] >= 30)):
                out[i] = self.point(i, t)
        self.reflect()
        return out

    def point(self, i, t):
        if self.since[i] < 0:
            self.since[i] = t
        self.hasked[i], self.reflex = t, self.reflex + 1
        with torch.no_grad():
            k, xy = self.head.point(self.tok3[i:i + 1])
        kk = int(k[0])
        return ("edge", ("left", "right", "top", "bottom")[kk - 300]) if kk >= 300 else ("goal", float(xy[0, 0]), float(xy[0, 1]), None, None, True)

    def decide(self, i, t0, t, frame, a):
        if not isinstance(a, dict) or not isinstance(a.get("action"), dict):
            raise ValueError("no action")
        act = a["action"]
        text = self.describe(a)
        intent = [str(x).strip()[:120] for x in (a.get("intents") or [])[:3] if str(x).strip()] if isinstance(a.get("intents"), list) else []
        cands = [program(x, self.buttons, self.factors) for x in (act.get("then"), act.get("program") if act["kind"] == "go" else None) if x]
        then = next((c for c in cands if len(c) and c[:, 1:].any()), cands[0] if cands else program([], self.buttons, self.factors))
        reps = min(8, max(1, int(act.get("cycles") or 1)))
        if act["kind"] == "go" and reps > 1 and len(then):
            gap = np.array([[then[-1, 0]] + [0] * (len(self.factors) - 1)], np.int64)
            then = np.concatenate([np.concatenate([then, gap], 0)] * reps, 0)[:300]
        g = None
        if act["kind"] in atlas_view.KINDS and self.atlas is not None:
            g = self.atlas.goal(i, {"kind": act["kind"], "id": act.get("id"), "rel": [act.get("x", 0), act.get("y", 0)], "surface": act.get("surface"), "relation": act.get("relation")})
            out = None if "error" in g else ("atlas", g, intent)
        elif act["kind"] == "program":
            out = ("program", *looped(act.get("program"), self.buttons, self.factors, act.get("cycles")), intent)
        elif act["kind"] == "edge":
            out = ("edge", act["edge"] if act["edge"] in ("left", "right", "top", "bottom") else "top", [b for b in (act.get("use") or []) if b in self.buttons], intent)
        else:
            x, y = (act["x"] * self.hw[1] / 1000, act["y"] * self.hw[0] / 1000) if self.rel else (act["x"], act["y"])
            out = ("goal", min(self.hw[1] - 1, max(0, int(x))), min(self.hw[0] - 1, max(0, int(y))), [b for b in (act.get("use") or []) if b in self.buttons], then, False, intent)
        if self.last[i] and not self.last[i][-1][4]:
            self.last[i][-1][4] = self.settled(i, t)
        self.last[i].append([t0, str(a.get("where", "")), text, str(a.get("expect", "")), ""])
        self.outcome[i], self.since[i] = "", -1
        if g is not None and "error" in g:
            self.report(i, f"the map answer could not be used: {g['error']}" + ("; layers under that point, top first: " + ", ".join(x["surface"] for x in g["surfaces"]) if g.get("surfaces") else ""))
        if a.get("note"):
            self.books[i].note(i, t0, str(a["note"]), frame if a.get("keep_frame") else None)
        return out

    def reflect(self):
        if self.reflecting is not None:
            if not self.reflecting[0].done():
                return
            fut, rows, seen, book = self.reflecting
            self.reflecting = None
            try:
                a = fut.result()
            except Exception:
                a = None
            if isinstance(a, dict) and isinstance(a.get("notebook"), str) and a["notebook"].strip() and len(a["notebook"].split()) <= 1400:
                book.rewrite(a["notebook"], [k for k in (a.get("keep") or []) if isinstance(k, int)], rows, seen, [str(x)[:160] for x in (a.get("assign") or [])][:self.n])
                self.reflections += 1
            return
        books = list(dict.fromkeys(self.books))
        ready = [b for b in books if (not b.assign and time.time() - self.t0 > 60)
                 or (b.recent() and (time.time() - self.reflected.get(b, self.t0) >= self.reflect_every or len(b.recent()) >= 60))]
        if not ready:
            return
        book = min(ready, key=lambda b: self.reflected.get(b, 0))
        self.reflected[book] = time.time()
        fresh = book.recent()
        sheet, rows = book.sheet()
        notes = "".join(f"- body {r['env']}, {round(r['t'] / self.hz)} s: {r['note']}\n" for r in fresh[-80:])
        recent = "".join(f"- body {i}, at {w}: {a}; expected: {e}; controller: {o or 'running'}\n" for i in range(self.n) if self.books[i] is book for _, w, a, e, o in list(self.last[i])[-2:])
        book.ledger.save()
        tried = book.ledger.text(30)
        text = (f"{self.brief}\n\nCURRENT NOTEBOOK:\n{book.text or '(empty)'}\n\nNEW NOTES SINCE THE LAST REWRITE:\n{notes}\nRECENT DECISIONS AND OUTCOMES:\n{recent or '- none\n'}\n"
                + (f"YOUR ATTEMPTS SO FAR (all bodies; tries and outcomes of each intent; let FAILED, WORKED and the assignments follow them):\n{tried}\n" if tried else "")
                + (f"KEPT FRAMES: {len(rows)} on the sheet, numbered.\n\n" if rows else "KEPT FRAMES: none.\n\n") + REFLECT.replace("{n}", str(self.n)))
        if getattr(self, "concrete_intents", False):
            text += "\nYour hands learn from verified outcomes of your own attempts. Assign practice on unresolved obstacles from your own play that block the game's objective; repeat informative attempts and move on when they work. You choose what to practise from the evidence above."
        model, cap = self.reflector or self.models[min(self.tier, len(self.models) - 1)]
        self.reflecting = ((self.writer or self.s2).ask(text, [sheet] if sheet is not None else [], schema=REFLECTED, effort="high", key=f"reflect:{self.reflections}:{model}", scale=1, model=model, cap=cap), rows, len(fresh), book)

    def stats(self):
        books = list(dict.fromkeys(self.books))
        return {"play_calls": self.calls, "play_failed": self.failed, "reflex": self.reflex, "lat": self.lat, "tier": self.models[self.tier][0] if self.tier < len(self.models) else "reflex", "notes": sum(len(b.recent()) for b in books), "places": sum(len(b.places) for b in books), "reflections": self.reflections} | self.s2.stats()


GOAL = ("You are playing this game yourself, for the first time, the way a person does on a couch: you watch the screen, you remember what you saw and what "
        "happened, you work out what the game wants and you go and do it. Several of your bodies play the same game in parallel; they all share the NOTEBOOK "
        "above, your own memory of this game, written by you from your own play. Use everything you already know about games like this. Your hands are a "
        "learned controller that plays every tick by itself and learns from its own experience, including how to reach what you show it; you never press "
        "buttons. You give a body a GOAL: one frame from the KEYFRAMES sheet (the last image; each tile has its id above it) that the hands then try to reach, "
        "making the body's screen look like that frame, within a deadline in ticks of 0.1 s (at most {limit}). A body without a goal explores on its own, and "
        "at most half of your bodies have goals at any time, so give a goal when it is worth practising. You are shown 4 frames of THIS body in time order: 15 s "
        "ago, 10 s ago, 5 s ago and NOW, each upscaled 2x, then the KEYFRAMES sheet. HINDSIGHT lists your recent goals and how each ended: reached (the hands' own "
        "goal sense fired; it can be wrong), deadline (not reached in time) or death. Prefer goals a few seconds to a minute of play ahead of where a body is, on "
        "the way to the game's objective; repeat a goal the hands nearly reach and change one that keeps failing. worked: whether your last goal for this body "
        "worked (yes, no, partly, unclear). goal: a keyframe id exactly as written on the sheet, or none to let this body explore. for: body (this body) or all "
        "(every exploring body, up to the cap). deadline: ticks. name: a few words naming the goal place or thing as it looks on the screen. expect: what the "
        "screen shows when it is reached. note: a sentence ONLY when you learned something durable about this game worth keeping in the NOTEBOOK, else an empty "
        "string. keep_frame: true when the NOW frame shows a place or thing worth remembering with the note. try: an experiment for the body to run while it holds "
        "the goal, or null: ordered segments, each a stick (none; toward the point you mark on the goal frame; or angle, in degrees relative to the camera, 0 away "
        "from the camera, 90 right), a tilt, the buttons held during the segment and a duration range in ticks; point: [x, y] on the goal frame in 0-1000, or null. The "
        "body samples the durations and starts attempts more often the closer it is to the goal (about one every 6 s at the goal, one every 60 s far from it); "
        "every attempt is filmed for you. Answer JSON only.")
GOALS = {"type": "object", "properties": {"worked": {"type": "string", "enum": ["yes", "no", "partly", "unclear"]}, "where": {"type": "string"}, "goal": {"type": "string"}, "for": {"type": "string", "enum": ["body", "all"]},
                                         "deadline": {"type": "integer"}, "name": {"type": "string"}, "expect": {"type": "string"}, "note": {"type": "string"}, "keep_frame": {"type": "boolean"}},
         "required": ["worked", "where", "goal", "for", "deadline", "name", "expect", "note", "keep_frame"], "additionalProperties": False}


def goals_schema(buttons):
    seg = {"type": "object", "properties": {"stick": {"type": "string", "enum": ["none", "toward", "angle"]}, "angle": {"type": "number"}, "tilt": {"type": "string", "enum": list(TILTS)},
                                           "buttons": {"type": "array", "items": {"type": "string", "enum": list(buttons)}}, "ticks_min": {"type": "integer"}, "ticks_max": {"type": "integer"}},
           "required": ["stick", "angle", "tilt", "buttons", "ticks_min", "ticks_max"], "additionalProperties": False}
    fam = {"type": ["object", "null"], "properties": {"segments": {"type": "array", "items": seg, "minItems": 1, "maxItems": 8}, "point": {"type": ["array", "null"], "items": {"type": "integer"}, "minItems": 2, "maxItems": 2}},
           "required": ["segments", "point"], "additionalProperties": False}
    return GOALS | {"properties": GOALS["properties"] | {"try": fam}, "required": GOALS["required"] + ["try"]}


def family(t):
    if not isinstance(t, dict) or not t.get("segments"):
        return None
    segs = [{"stick": float(s.get("angle", 0)) if s.get("stick") == "angle" else s.get("stick", "none"), "tilt": s.get("tilt", "full"), "buttons": list(s.get("buttons") or []),
             "ticks": [max(1, int(s.get("ticks_min", 1))), max(1, int(s.get("ticks_max", s.get("ticks_min", 1))))]} for s in t["segments"][:8]]
    return {"segments": segs, "point": t.get("point") if isinstance(t.get("point"), list) and len(t["point"]) == 2 else None}


def hindsight(record, t, hz=10.0):
    return "".join(f"- body {i}, {round((t - u) / hz)} s ago: goal {g} ('{nm}', deadline {dl / hz:.0f} s): {why}" + (f" after {k / hz:.0f} s" if why in ("reached", "death") else "") + "\n"
                   for u, i, g, nm, why, k, dl in record) or "- none yet\n"


class Commander(Player):
    def __init__(self, s2, brief, n, notebook, library, hw=(240, 320), every=300, gap=50, effort="low", reflect=600.0, hz=10.0, models=(("gpt-6.1-sol", 95), ("gpt-6-luna", 99)), reflector=None, writer=None, lanes=(), limit=600, buttons=()):
        super().__init__(s2, brief, n, (), [1], notebook, hw, every=every, gap=gap, effort=effort, reflect=reflect, hz=hz, models=models, reflector=reflector, writer=writer, lanes=lanes)
        self.lib, self.limit, self.schema = library, limit, goals_schema(buttons)
        self.ring, self.shown, self.record = [collections.deque(maxlen=16) for _ in range(n)], [()] * n, collections.deque(maxlen=12)
        self.commands, self.invalid = 0, 0

    def ended(self, i, gid, name, why, ticks, t, deadline=0):
        self.record.append((t, i, gid, name, why, ticks, deadline))
        self.books[i].ledger.event(name, {"reached": "reached", "deadline": "gave_up", "replaced": "replaced"}.get(why, "died"), ticks / self.hz)
        if self.last[i] and gid and f"goal {gid} " in self.last[i][-1][2]:
            self.last[i][-1][4] = f"{why} after {ticks / self.hz:.0f} s"

    def text(self, i, t, ids=()):
        book = self.books[i]
        notes = "".join(f"- body {r['env']}, {round((t - r['t']) / self.hz)} s ago: {r['note']}\n" for r in book.recent()[-15:]) or "- none yet\n"
        tried = book.ledger.text()
        last = "".join(f"- {round((t - u) / self.hz)} s ago, at {w}: {a}; expected: {e}; outcome: {o or 'running'}\n" for u, w, a, e, o in self.last[i]) or "- none yet\n"
        goal = book.assign[i] if i < len(book.assign) and book.assign[i] else "none assigned yet: follow the notebook's OBJECTIVES"
        return (f"{self.brief}\n\nNOTEBOOK (your own, shared by all your bodies):\n{book.text or '(empty: you have just started this game)'}\n\nRECENT NOTES from your bodies, not yet merged into the notebook (oldest first):\n{notes}\n"
                + (f"YOUR GOALS SO FAR (all bodies; tries and outcomes by name):\n{tried}\n" if tried else "") + f"HINDSIGHT (your recent goals, all bodies, oldest first):\n{hindsight(self.record, t, self.hz)}\n"
                + f"LAST DECISIONS for this body (oldest first):\n{last}\nYou are body {i} of {self.n}. Game time for this body: {round(t / self.hz)} s. OBJECTIVE FOR THIS BODY (from your last notebook rewrite): {goal}\n\n"
                + GOAL.format(limit=self.limit) + f"\n\nKEYFRAMES on the sheet ({len(ids)}): {', '.join(ids)}")

    def ask(self, i, t):
        r = self.ring[i]
        if not len(r) or self.fut[i] is not None:
            return
        ids, sheet = self.lib.show(i)
        if not ids or sheet is None:
            return
        if self.last[i] and not self.last[i][-1][4]:
            self.last[i][-1][4] = self.settled(i, t)
        frames = [cv2.imdecode(np.frombuffer(r[max(0, len(r) - 1 - j)], np.uint8), cv2.IMREAD_COLOR)[..., ::-1] for j in (15, 10, 5, 0)]
        model, cap = self.models[self.tier]
        model = self.lanes[i % len(self.lanes)] if self.lanes and self.tier == 0 else model
        text, key = self.text(i, t, ids), f"goal:{i}:{t}:{model}"
        if getattr(self.s2, "log", None):
            with open(Path(self.s2.log).with_name("prompts.jsonl"), "a") as fh:
                fh.write(json.dumps({"key": key, "text": text, "ids": list(ids)}) + "\n")
        pics = [cv2.resize(f, (f.shape[1] * 2, f.shape[0] * 2), interpolation=cv2.INTER_NEAREST) for f in frames] + [sheet]
        self.shown[i] = tuple(ids)
        self.fut[i], self.asked[i] = (t, frames[-1], self.s2.ask(text, pics, schema=self.schema, effort=self.effort, key=key, scale=1, model=model, cap=cap, timeout=self.wait)), t
        self.calls += 1

    def offer(self, jpgs):
        for i, j in enumerate(jpgs):
            if j is not None:
                self.ring[i].append(j)

    def decide(self, i, t0, t, frame, a):
        if not isinstance(a, dict):
            raise ValueError("no answer")
        g, name = str(a.get("goal", "none")).strip(), str(a.get("name", "")).strip()[:80]
        dl = int(min(self.limit, max(10, int(a.get("deadline") or self.limit))))
        if self.last[i] and not self.last[i][-1][4]:
            self.last[i][-1][4] = self.settled(i, t)
        self.last[i].append([t0, str(a.get("where", "")), f"goal {g} ('{name}') for {a.get('for', 'body')}, deadline {dl / self.hz:.0f} s" if g.lower() != "none" else "explore", str(a.get("expect", "")), ""])
        self.outcome[i] = ""
        if a.get("note"):
            self.books[i].note(i, t0, str(a["note"]), frame if a.get("keep_frame") else None)
        if g.lower() == "none":
            self.asked[i] = t + self.every - self.gap
            return None
        if g not in self.shown[i]:
            self.invalid += 1
            self.report(i, f"'{g}' is not an id on the sheet, so no goal was set")
            return None
        self.commands += 1
        self.books[i].ledger.event(name, "tries")
        return {"body": i if a.get("for") != "all" else "all", "goal": g, "deadline": dl, "name": name, "source": "thinker", "asked": int(t0), "from": i} | ({"try": f} if (f := family(a.get("try"))) else {})

    def __call__(self, t, has, room):
        out = []
        for i in range(self.n):
            f = self.fut[i]
            if f is None or not f[2].done():
                continue
            t0, frame, fut = f
            self.fut[i] = None
            try:
                a = fut.result()
            except Exception:
                a = None
            try:
                c = self.decide(i, t0, t, frame, a)
            except (KeyError, TypeError, ValueError, AttributeError, IndexError):
                c, a = None, None
            self.answers.append({"env": i, "asked": int(t0), "t": int(t), "answer": a})
            if a is None:
                self.failed += 1
                self.asked[i] = t + 300 - self.gap
            if c is not None:
                out.append(c)
        if time.time() - self.metered > 600:
            self.metered = time.time()
            self.s2.meter()
            self.tier = next((k for k, (_, cap) in enumerate(self.models) if (self.s2.weekly or 0) < cap), len(self.models))
        free = room - sum(f is not None for f in self.fut) - len(out)
        if self.tier >= len(self.models) or (self.s2.weekly or 0) >= self.models[self.tier][1]:
            return out
        for i in np.roll(np.arange(self.n), -(t % self.n)):
            lane = self.lanes[i % len(self.lanes)] if self.lanes and self.tier == 0 else self.models[self.tier][0]
            if free > 0 and not has[i] and self.fut[i] is None and t - self.asked[i] >= self.gap and t >= 15 * i and not getattr(self.s2, "cooling", lambda m=None: False)(lane):
                self.ask(i, t)
                free -= self.fut[i] is not None
        self.reflect()
        return out

    def stats(self):
        return super().stats() | {"goal_commands": self.commands, "goal_invalid": self.invalid}
