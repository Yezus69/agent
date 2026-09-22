import ast
import base64
import hashlib
import json
import os
import re
import shutil
import time
from collections import Counter, deque
from difflib import unified_diff
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image, ImageDraw

from couch.agent import store
from couch.agent.signals import Eyes, Sig, Targets, regions, resignal
from couch.agent.skills import GRACE, WINDOW, Mind, SkillError, compile_program, negatives, shadow
from couch.configs import load as load_config

CORE = """You are System 2 of ONE learning game agent. System 1 acts every 100 ms while
you think. It learns action values from reviewed outcomes and predicts visual
action effects. You choose short observable goals, inspect the agent's own play,
point at useful targets, and keep concise notes. Use only frames, executed pads
and the game brief. No demonstrations, privileged state, savestates or action tapes.

LEARNING
Your assess verdicts on complete attempts train S1. success means the requested
effect visibly happened; failure means visible evidence of a failed attempt;
unknown means evidence is insufficient. A timeout or changed camera is not proof.
Look at the before/after context, including lives, respawn and interruptions.
The runtime supplies attempt identity and bounds. Never crop an attempt to make
a verdict pass. Later assessment of the same attempt replaces its earlier label.
Existing label(...) calls only test verifier code; they do not train S1.
Weights, low losses and passing code are not gameplay. Judge frozen play on new
seeds at real time, with thinker on/off and shuffled controls, and inspect film.

GOALS
Split repeated failure into a short effect that can be observed in existing play.
Keep useful recoveries and compose effects after they become reliable.
S1 owns every pad and learns which actions work. Do not write control(s,p):
historical controls are retained but no longer decide actions.
TARGETS[0] names the destination/hazard; TARGETS[1], if present, is the reference
(usually the avatar). PRIOR is toward/away/none, a bounded initial preference.
BUTTONS names useful buttons without prescribing their timing. These preferences
do not override learned action values. State expected result, odds, time limit
and kill criterion for practice; inspect new play after an edit.

SKILLS
write_skill(name,source) accepts TEXT, TARGETS, PRIOR, BUTTONS, TIMEOUT and
success(s), failure(s). Keep code short. Verifiers return
True, False or None about the last frame; None means unknown. They see at most
64 observed ticks and start after 10 active ticks. TIMEOUT is active ticks:
300 means 30 seconds. Unresolved interrupted goals can resume.
Execution-valid goals can run provisionally while collecting evidence. Verifier
certification additionally needs successful own-play examples and negatives.
Do not spend repeated turns weakening a verifier to fit a label. Reviewed
outcomes can train S1 even while the fast verifier is imperfect.

SIGNALS FOR FAST VERIFIERS
s.T is history length, newest last. x/y are image coordinates, x right/y down;
score is cosine similarity; area is matched patch fraction, not world distance.
s.seen(name) is 1 above its threshold, 0 below threshold minus0.2, otherwise nan.
Unknown names give nan. Test seen==1 explicitly. Geometry is reliable only when
seen. s.dist(a,b) is screen distance when both are seen. motion is image change,
cut is scene-descriptor change, dark is brightness (0 black). s.button(name)
gives held buttons. Camera changes, disappearance and resets can mimic progress.
np, abs min max sum len range float int bool any all round sorted enumerate zip
slice are available. No imports, nested functions, private attributes, external
APIs or input mutation. Use exact function parameters, no annotations/defaults.

PROGRAM
program(s,m) returns an active goal name or None. m.goal and m.ticks describe the
current goal. m.done(name), m.count(name), m.rate(name), m.ago(name,outcome) expose
episode memory and historical rates. Preserve the current goal until a verdict
or timeout except necessary interruptions; three repeated requests switch it.
No goal means undirected exploration. Verifiers and reviewed outcomes update
option memory; neither historical rates nor memory establish current competence.
Use observable state, never episode IDs or timed routes.

TOOLS AND MEMORY
Return one JSON object with thought, tool and args.
look(env,ep,t0,t1) shows up to8 evenly spaced stored frames in [t0,t1). regions(env,ep,tick) displays
numbered regions; point(name,env,ep,tick,region,fixed,reset) selects a region from
that exact frame. Fixed targets are HUD/text. Inspect true and false matches
before threshold(name,hi); do not lower thresholds merely to force seen.
assess(outcome,endpoint_tick,evidence) reviews the CURRENT complete goal attempt.
For success use the first displayed frame proving the effect; failure/unknown
use its final tick. Use unknown when missing context could change the answer.
label(skill,env,ep,t0,t1,outcome) is only evidence for testing fast verifiers.
activate(name) needs a current execution/validation report. point/threshold/label
invalidate reports, so submit write_skill again. quarantine(name,reason) withdraws
verifier certification while preserving goal execution and reviewed learning.
write_program(source) changes the option program. note(text), rewrite_notes(text)
and rewrite_prompt(text) maintain concise evidence, clip references and next
tests. Old versions remain saved. wait() ends an event.
Live edits share the existing regression trial and edit budgets. During a trial
you may inspect play, assess, label, write notes or prepare shadow candidates.
A round audit permits only quarantine for a demonstrated exploit, or note.
Unreached places cannot be pointed at. Missing/unflushed frames are unknown.
"""

URL = os.environ.get("COUCH_THINK_URL", "http://127.0.0.1:8091")
NAME = {"type": "string", "pattern": "^[A-Za-z][A-Za-z0-9_]{0,47}$"}
TEXT = {"type": "string"}
INDEX = {"type": "integer", "minimum": 0}
TOOLS = {
    "look": {"env": INDEX, "ep": INDEX, "t0": INDEX, "t1": INDEX},
    "regions": {"env": INDEX, "ep": INDEX, "tick": INDEX},
    "point": {"name": NAME, "env": INDEX, "ep": INDEX, "tick": INDEX, "region": INDEX, "fixed": {"type": "boolean"}, "reset": {"type": "boolean"}},
    "threshold": {"name": NAME, "hi": {"type": "number", "minimum": 0.3, "maximum": 0.95}},
    "label": {"skill": NAME, "env": INDEX, "ep": INDEX, "t0": INDEX, "t1": INDEX, "outcome": {"type": "string", "enum": ["success", "failure", "unknown"]}},
    "assess": {"outcome": {"type": "string", "enum": ["success", "failure", "unknown"]}, "endpoint_tick": INDEX, "evidence": TEXT},
    "write_skill": {"name": NAME, "source": TEXT},
    "activate": {"name": NAME},
    "quarantine": {"name": NAME, "reason": TEXT},
    "write_program": {"source": TEXT},
    "note": {"text": TEXT},
    "rewrite_notes": {"text": TEXT},
    "rewrite_prompt": {"text": TEXT},
    "wait": {},
}


def schema(audit=False, review=False, final=False, endpoints=None):
    choices = list(TOOLS.items())
    if review and endpoints is not None:
        choices = [(name, fields) for name, fields in choices if name != "assess"] + [
            ("assess", {**TOOLS["assess"], "outcome": {"type": "string", "const": outcome},
                        "endpoint_tick": {"type": "integer", "enum": ticks}})
            for outcome, ticks in endpoints.items() if ticks]
    return {"oneOf": [
        {"type": "object", "properties": {
            "thought": TEXT, "tool": {"const": name},
            "args": {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False},
        }, "required": ["thought", "tool", "args"], "additionalProperties": False}
        for name, fields in choices if (not audit or name in ("note", "quarantine"))
        and (not review or name in ("look", "assess"))
        and (not review or not final or name == "assess")
    ]}


def validate(value, spec):
    kind = spec["type"]
    valid = {"string": isinstance(value, str), "integer": type(value) is int,
             "number": type(value) in (int, float), "boolean": type(value) is bool,
             "array": isinstance(value, list)}[kind]
    if not valid:
        raise ValueError(f"Expected {kind}")
    if kind in ("integer", "number"):
        if not np.isfinite(value) or value < spec.get("minimum", -np.inf) or value > spec.get("maximum", np.inf):
            raise ValueError("Number outside permitted range")
    if "enum" in spec and value not in spec["enum"]:
        raise ValueError(f"Expected one of {spec['enum']}")
    if "pattern" in spec and re.fullmatch(spec["pattern"], value) is None:
        raise ValueError("Names must be 1..48 letters/digits/underscores, starting with a letter")
    if kind == "array":
        if not spec["minItems"] <= len(value) <= spec["maxItems"]:
            raise ValueError("Expected a four-coordinate box")
        for item in value:
            validate(item, spec["items"])


PALETTE = [(255, 0, 255), (0, 255, 255), (255, 255, 0), (255, 128, 0), (0, 128, 255), (255, 0, 0), (0, 255, 0), (160, 0, 255), (255, 255, 255)]


def draw_marks(frame, marks, scale=3):
    h, w = frame.shape[:2]
    image = Image.fromarray(frame).resize((w * scale, h * scale), Image.BICUBIC)
    draw = ImageDraw.Draw(image)
    rows, cols = marks.shape
    ph, pw = h * scale / rows, w * scale / cols
    for r in range(rows):
        for c in range(cols):
            m = marks[r, c]
            if m < 0:
                continue
            x0, y0, x1, y1 = c * pw, r * ph, (c + 1) * pw, (r + 1) * ph
            for (rr, cc), line in (((r - 1, c), (x0, y0, x1, y0)), ((r + 1, c), (x0, y1, x1, y1)), ((r, c - 1), (x0, y0, x0, y1)), ((r, c + 1), (x1, y0, x1, y1))):
                if not (0 <= rr < rows and 0 <= cc < cols) or marks[rr, cc] != m:
                    draw.line(line, fill=PALETTE[m % len(PALETTE)], width=3)
    for m in range(int(marks.max()) + 1):
        ys, xs = np.nonzero(marks == m)
        i = np.argmin((ys - ys.mean()) ** 2 + (xs - xs.mean()) ** 2)
        x, y = (xs[i] + 0.5) * pw, (ys[i] + 0.5) * ph
        draw.rectangle([x - 12, y - 9, x + 12, y + 9], fill=(0, 0, 0))
        draw.text((x - 8, y - 6), str(m), fill=PALETTE[m % len(PALETTE)])
    return np.asarray(image)


def read(path):
    return path.read_text(encoding="utf-8") if path.exists() else ""


def attempt_key(row):
    return tuple(row.get(key) for key in ("session", "env", "ep", "attempt", "semantic", "goal", "t0", "t1"))


def atomic(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{time.time_ns()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


class Guard:
    TRIAL = 48

    def __init__(self, path):
        self.path, self.file = path, path / "guard.json"
        self.state = json.loads(read(self.file) or "null") or {"trial": None, "spent": [], "windows": [], "verdicts": []}

    def save(self):
        atomic(self.file, json.dumps(self.state))

    def live(self):
        return [*(self.path / "targets").glob("*.pt"), *(self.path / "skills" / "active").glob("*.py"), *self.path.glob("program*.py"), *self.path.glob("suspect.json")]

    def window(self, event):
        self.state["windows"] = (self.state["windows"] + [event])[-16:]
        self.save()

    def total(self, windows):
        n = sum(w["episodes"] for w in windows)
        names = set().union(*(w["reached"] for w in windows)) if n else ()
        return n and {"episodes": n, "goal_frac": round(sum(w["goal_frac"] * w["episodes"] for w in windows) / n, 3),
                      "reached": {k: round(sum(w["reached"].get(k, 0) * w["episodes"] for w in windows) / n, 3) for k in names}}

    def after(self):
        return self.total([w for w in self.state["windows"] if w["began"] >= self.state["trial"]["armed"] + 30])

    def spend(self, key, limit):
        now = time.time()
        self.state["spent"] = [r for r in self.state["spent"] if now - r[0] < 3600]
        used = [r for r in self.state["spent"] if r[1] == key]
        if len(used) >= limit:
            raise ValueError(f"The hourly budget for {key} is spent ({limit} per hour); the next one is free in {int((3600 - now + used[0][0]) / 60) + 1} min. Look at play, label clips, write notes or prepare a candidate with write_skill instead")
        self.state["spent"].append([now, key])
        self.save()

    def edit(self, what, event_id):
        trial = self.state["trial"]
        if trial and trial["event"] != event_id:
            seen = self.after()
            raise ValueError(f"A trial of your previous live edits ({'; '.join(trial['edits'])}) is running: {seen['episodes'] if seen else 0} of {self.TRIAL} episodes seen. Live edits are refused until it ends; look, label, note, write_skill and pointing new targets remain available")
        if not trial:
            base = self.total([w for w in self.state["windows"] if time.time() - w["wall"] < 2400][-4:])
            if not base or base["episodes"] < 24 or not sum(base["reached"].values()):
                return
            snap = self.path / "snapshots" / str(time.time_ns())
            for f in self.live():
                (snap / f.relative_to(self.path)).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, snap / f.relative_to(self.path))
            trial = self.state["trial"] = {"event": event_id, "snapshot": snap.name, "edits": [], "base": base}
        trial["edits"].append(what)
        trial["armed"] = time.time()
        self.save()

    def check(self):
        trial = self.state["trial"]
        cand = trial and self.after()
        if not cand or cand["episodes"] < self.TRIAL // 2:
            return None
        base, suspect = trial["base"], set(json.loads(read(self.path / "suspect.json") or "[]"))
        depth = lambda t: sum(v for k, v in t["reached"].items() if k not in suspect)
        rare = lambda hits, mean: sum(np.exp(-mean) * mean ** j / np.prod(np.arange(1, j + 1)) for j in range(int(round(hits)) + 1)) < 0.05
        lost = [k for k, v in base["reached"].items() if k not in suspect and v * base["episodes"] >= 4 and cand["reached"].get(k, 0) < 0.4 * v
                and rare(cand["reached"].get(k, 0) * cand["episodes"], v * cand["episodes"])]
        bad = cand["goal_frac"] < base["goal_frac"] - 0.1 or depth(cand) < 0.6 * depth(base) or bool(lost)
        if cand["episodes"] < self.TRIAL and not (bad and depth(cand) < 0.3 * depth(base)):
            return None
        verdict = {"kind": "rollback" if bad else "accepted", "wall": time.time(), "edits": trial["edits"], "before": base, "after": cand, "lost": lost}
        if bad:
            for f in self.live():
                f.unlink()
            snap = self.path / "snapshots" / trial["snapshot"]
            for f in (f for f in snap.rglob("*") if f.is_file()):
                shutil.copy2(f, self.path / f.relative_to(snap))
        self.state["trial"], self.state["verdicts"] = None, (self.state["verdicts"] + [verdict])[-5:]
        self.save()
        return verdict


class Think:
    def __init__(self, run, game, buttons=()):
        self.run = Path(run)
        self.path = self.run / "mind"
        self.mind = Mind(self.path)
        config = load_config(game)
        self.brief = config["brief"]
        meta = self.run / "meta.json"
        self.buttons = tuple(buttons or (json.loads(read(meta))["buttons"] if meta.exists() else ()))
        self.eyes = self.targets = None
        self.hw = None
        self.checked = {}
        self.offset = 0
        self.pending = []
        self.known_reviews = set()
        for filename in ("assessments.jsonl", "attempts.jsonl"):
            for line in read(self.path / filename).rpartition("\n")[0].splitlines():
                event = json.loads(line)
                key = attempt_key(event)
                if filename == "attempts.jsonl" and key not in self.known_reviews:
                    self.pending.append(event)
                self.known_reviews.add(key)
        self.views = []
        self.focus = None
        self.marked = None
        self.guard = Guard(self.path)
        self.event_id = 0
        self.serviced, self.last_skill = {}, None
        self.review_turn, self.review_seen = True, set()

    def vision(self, frames):
        hw = frames[0].shape[:2]
        if self.eyes is None:
            self.eyes = Eyes("cuda:0", hw=hw)
            self.targets = Targets(self.path / "targets", "cuda:0")
            self.hw = hw
        if hw != self.hw or any(f.shape[:2] != hw for f in frames):
            raise ValueError("Clip frame size changed within this run")
        self.targets.refresh()

    def button_names(self, width):
        if len(self.buttons) == width - 1:
            return self.buttons
        return tuple(f"column_{i}" for i in range(1, width))

    def recent(self, n=8, exclude=None):
        refs = []
        paths = sorted((self.run / "episodes").glob("e*_*.npz"), key=lambda p: p.stat().st_mtime_ns, reverse=True)
        for path in paths:
            match = re.fullmatch(r"e(\d+)_(\d+)_(\d+)\.npz", path.name)
            if match is None:
                continue
            env, ep, _ = map(int, match.groups())
            with np.load(path) as data:
                start, count = int(data["tick0"]), len(data["pad"])
            if not count:
                continue
            for tick in np.unique(np.linspace(start, start + count - 1, min(n + 1, count), dtype=int))[::-1]:
                ref = (env, ep, int(tick))
                if ref != exclude:
                    refs.append(ref)
                if len(refs) == n:
                    return refs[::-1]
        return refs[::-1]

    def clip(self, env, ep, t0, t1):
        if t1 <= t0:
            raise ValueError("Require t1 > t0; intervals are [t0,t1)")
        chunks = []
        start = t0
        while start < t1:
            chunk = store.load(self.run, env, ep, start, min(t1, start + store.PART))
            if not chunk or not len(chunk["frames"]):
                break
            chunks.append(chunk)
            start = int(chunk["tick"][-1]) + 1
        if not chunks:
            raise ValueError(f"No stored frames for env {env} ep {ep} [{t0},{t1}); they may not be flushed yet")
        data = {key: np.concatenate([c[key] for c in chunks]) for key in ("pad", "ns", "tick")}
        data["frames"] = [f for c in chunks for f in c["frames"]]
        if not np.array_equal(data["tick"], np.arange(t0, t1)):
            raise ValueError(f"Incomplete stored clip env {env} ep {ep} [{t0},{t1}); do not label or validate missing frames")
        return data

    def images(self, refs):
        content, origins = [], {}
        for env, ep, tick in refs:
            try:
                clip = self.clip(env, ep, tick, tick + 1)
            except ValueError as error:
                content.append({"type": "text", "text": str(error)})
                continue
            ns = int(clip["ns"][0])
            origin = origins.setdefault((env, ep), ns)
            pad = clip["pad"][0]
            cell = int(pad[0])
            buttons = self.button_names(len(pad))
            pressed = [name for name, held in zip(buttons, pad[1:]) if held]
            x, y = cell % 5 - 2, cell // 5 - 2
            line = f"env {env} ep {ep} tick {tick} (+{(ns - origin) / 1e9:.1f} s) pad: stick=cell {cell} grid=({x},{y}) buttons={','.join(pressed) or 'none'}"
            if buttons != self.buttons:
                line += "; button names unavailable, column numbers only"
            content.append({"type": "text", "text": line})
            frame, seen = clip["frames"][0], []
            try:
                self.vision([frame])
                patches, _ = self.eyes(frame[None])
                image = Image.fromarray(frame)
                draw = ImageDraw.Draw(image)
                for name, (tx, ty, score, area) in zip(self.targets.names, self.targets.match(patches)[0].cpu().tolist()):
                    hit = score >= self.targets.hi[name]
                    if hit or name == self.focus:
                        px, py = tx * frame.shape[1], ty * frame.shape[0]
                        colour = (255, 0, 255) if hit else (150, 150, 150)
                        draw.ellipse([px - 6, py - 6, px + 6, py + 6], outline=colour, width=2)
                        draw.text((px + 8, py - 6), f"{name} {score:.2f}", fill=colour)
                        seen.append(f"{name} score={score:.2f} x={tx:.2f} y={ty:.2f} area={area:.3f} " + ("SEEN" if hit else "NOT seen (grey circle = best guess only; this is correct when the object is absent from this frame)"))
                frame = np.asarray(image)
            except Exception as error:
                seen.append(f"target overlay failed: {error}")
            content.append({"type": "text", "text": "what S1 sees here (circles are drawn on the image): " + ("; ".join(seen) or "no target above its threshold")})
            frame = np.asarray(Image.fromarray(frame).resize((frame.shape[1] * 2, frame.shape[0] * 2), Image.BICUBIC))
            encoded = base64.b64encode(store.jpeg(frame)).decode("ascii")
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encoded}"}})
            self.review_seen.add((int(env), int(ep), int(tick)))
        return content

    def event_refs(self, event):
        if "env" not in event or "ep" not in event:
            if event["kind"] == "bootstrap" and (refs := self.recent(1)):
                env, ep, _ = refs[-1]
                ticks = []
                for path in (self.run / "episodes").glob(f"e{env:02d}_{ep:05d}_*.npz"):
                    with np.load(path) as data:
                        ticks.extend(range(int(data["tick0"]), int(data["tick0"]) + len(data["pad"])))
                ticks = sorted(set(ticks))
                return [(env, ep, ticks[i]) for i in np.unique(np.linspace(0, len(ticks) - 1, min(8, len(ticks)), dtype=int))]
            return self.recent()
        end = int(event.get("t1", int(event.get("tick", 79)) + 1))
        start = max(0, int(event.get("t0", end - 80)))
        if end <= start:
            return []
        if event["kind"] == "goal":
            before = np.linspace(max(0, start - 100), start - 1, min(3, start), dtype=int) if start else []
            during = np.linspace(start, end - 1, min(5, end - start), dtype=int)
            return [(event["env"], event["ep"], int(t)) for t in np.unique(np.concatenate((before, during)))]
        return [(event["env"], event["ep"], int(t)) for t in np.unique(np.linspace(start, end - 1, min(8, end - start), dtype=int))]

    def review_context(self, event, feedback):
        self.mind.refresh()
        name = event["goal"]
        skill = self.mind.skills.get(name)
        text = event.get("text") or (skill.text if skill else name)
        source = self.path / "skills" / "history" / f"{name}.v{event.get('version', 0)}.py"
        if source.exists():
            for node in ast.parse(read(source)).body:
                if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "TEXT" for target in node.targets):
                    text = ast.literal_eval(node.value)
        prompt = ("Review ONE complete attempt from this agent's own play. System1 keeps playing while you review.\n"
                  "Did the requested effect visibly happen during this attempt? success needs a visible consequence, "
                  "not resemblance, camera movement, disappearing HUD, reset or respawn. failure needs visible evidence "
                  "the attempt failed; timeout/episode end alone is not failure. Use unknown when ambiguous.\n"
                  "If the requested effect already holds at the start, use unknown: this attempt did not demonstrate it.\n"
                  "Use look to inspect missing detail, then assess(outcome,endpoint_tick,evidence). You have at most "
                  "three responses. For success/failure, endpoint_tick is the FIRST displayed frame proving that outcome, "
                  "inside [t0,t1). For unknown use t1-1. Give a short visual reason. The attempt identity, "
                  "bounds and active spans are fixed. Frames before t0 provide context and cannot be credited. "
                  "Spans mark this goal's active actions; interruptions are not failures.\n"
                  "These assessments train S1. Do not assume the old verifier's verdict is correct, invent an "
                  "unseen outcome, crop labels, or write code. Notes are hypotheses, not evidence this attempt succeeded. "
                  "If more detail is still needed on your final response, assess unknown.\n"
                  "look(env,ep,t0,t1) shows up to8 frames throughout [t0,t1). For one frame use t1=t0+1. "
                  "Return only JSON with thought, tool, args; tool is look or assess.")
        identity = {key: event[key] for key in ("session", "attempt", "semantic", "version", "env", "ep", "t0", "t1", "goal", "spans") if key in event}
        identity["episode_cap"] = event.get("outcome") == "episode"
        content = [{"type": "text", "text": "REQUESTED EFFECT\n" + text + "\nFIXED ATTEMPT\n" + json.dumps(identity)
                    + "\nRECENT NOTES\n" + read(self.path / "notes.md")[-1200:]
                    + "\nLAST TOOL RESULT\n" + json.dumps(feedback)}]
        if identity["episode_cap"]:
            content.append({"type": "text", "text": "This recording was cut by the episode cap. Assess visible success, otherwise unknown."})
        start, end = int(event["t0"]), int(event["t1"])
        anchors = {(event["env"], event["ep"], tick) for tick in (max(0, start - 100), start, end - 1)}
        for lo, hi in event.get("spans", [])[-2:]:
            anchors.update((event["env"], event["ep"], tick) for tick in (max(start, int(lo)), min(end - 1, int(hi))))
        requested = [ref for ref in self.views or self.event_refs(event) if ref not in anchors]
        selected = [requested[index] for index in np.unique(np.linspace(0, len(requested) - 1, min(8 - len(anchors), len(requested)), dtype=int))] if requested else []
        refs = sorted(anchors | set(selected), key=lambda ref: ref[2])
        content.append({"type": "text", "text": f"Persistent comparison frames: before attempt {max(0, start - 100)}, start {start}, final {end - 1}. These remain visible after every look; additional requested detail is included below."})
        content.extend(self.images(refs))
        ticks = sorted(tick for env, ep, tick in self.review_seen if (env, ep) == (event["env"], event["ep"])
                       and start <= tick < end and (not event.get("spans") or any(int(lo) < tick <= int(hi) for lo, hi in event["spans"])))
        self.review_endpoints = {"success": ticks, "failure": [] if identity["episode_cap"] else ticks, "unknown": [end - 1]}
        remaining = getattr(self, "review_left", 3)
        content.append({"type": "text", "text": f"Responses remaining: {remaining}. " + ("This response must assess; use unknown if the evidence is still insufficient." if remaining == 1 else "Assess the requested effect, or use look to resolve uncertainty.")})
        return [{"role": "system", "content": "GAME BRIEF\n" + self.brief + "\n\n" + prompt}, {"role": "user", "content": content}]

    def context(self, event, feedback):
        if event["kind"] == "goal":
            return self.review_context(event, feedback)
        self.mind.refresh()
        ledger = json.loads(read(self.path / "ledger.json") or "{}")
        table = ["skill | version | attempts | success | failure | timeout | mean_ticks | pass_rate"]
        for name, row in sorted(ledger.items()):
            rate = row.get("success", 0) / max(1, row.get("attempts", 0))
            table.append(" | ".join(map(str, [name, *(row.get(k, 0) for k in ("version", "attempts", "success", "failure", "timeout", "mean_ticks")), round(rate, 4)])))
        motor = json.loads(read(self.run / "motor_diagnostic.json") or "{}")
        motor_status = "Visual action prediction is auxiliary evidence, not task success. S1 learns action values from reviewed outcomes; inspect play before claiming competence."
        if motor:
            motor_status += "\n" + json.dumps({k: motor.get(k) for k in ("status", "claim", "checkpoint", "checkpoint_updates", "horizons", "geometry_mask", "mask_description", "transitions")})
            motor_status += "\nHeld-out MSE (lower is better), not gameplay or causal proof. n=0 means unknown. Rows: target, horizon_ticks, channels, n[], observed[], zero_effect[], shuffled_future[]."
            for target, horizons in motor.get("metrics", {}).get("observed", {}).items():
                for horizon, channels in horizons.items():
                    channels = {"all": channels} if target == "all_targets" else channels
                    scores = []
                    for arm in ("observed", "zero_effect", "shuffled_future"):
                        values = motor["metrics"].get(arm, {}).get(target, {}).get(horizon, {})
                        values = {"all": values} if target == "all_targets" else values
                        scores.append([round(v, 6) if (v := values.get(channel, {}).get("mse")) is not None else None for channel in channels])
                    motor_status += "\n" + json.dumps([target, horizon, list(channels), [v["n"] for v in channels.values()], *scores])
        skills = [{"name": name, "TEXT": skill.text, "version": skill.version, "verifier_certified": name not in self.mind.suspect}
                  for name, skill in sorted(self.mind.skills.items())]
        history = []
        log = self.path / "log.jsonl"
        if log.exists():
            with log.open(encoding="utf-8") as stream:
                for line in deque(stream, maxlen=8):
                    try:
                        row = json.loads(line)
                        history.append({"thought": row["thought"][:240], "tool": row["tool"], "args": {k: v if len(str(v)) < 120 else str(v)[:120] + "..." for k, v in row["args"].items()}, "result": row["result"][:600]})
                    except (ValueError, KeyError):
                        continue
        targets = sorted(p.stem for p in (self.path / "targets").glob("*.pt"))
        names = event.get("control_names") or event.get("missing_controls") or list(dict.fromkeys(name for name in
                     (event.get("goal") or event.get("skill") or event.get("name"), self.last_skill) if name))[:2]
        sources = []
        for name in names:
            active, candidate = [read(self.path / "skills" / kind / f"{name}.py") for kind in ("active", "shadow")]
            def without_legacy(source):
                tree = ast.parse(source)
                tree.body = [node for node in tree.body if not isinstance(node, ast.FunctionDef) or node.name not in ("control", "progress")]
                return ast.unparse(tree)
            active, candidate = without_legacy(active), without_legacy(candidate)
            sources.append(f"ACTIVE {name} (RUNNING)\n```python\n{active}\n```" if active else f"ACTIVE {name}: none")
            if candidate:
                change = "\n".join(unified_diff(active.splitlines(), candidate.splitlines(), fromfile="active", tofile="shadow", lineterm="")) if active else candidate
                sources.append(f"SHADOW {name} (NOT RUNNING; {'diff from active' if active else 'full source'}; final newline={candidate.endswith(chr(10))})\n```\n{change or '[identical lines]'}\n```")
        system = "GAME BRIEF\n" + self.brief + "\n\n" + CORE + "\n\nPER-GAME GUIDANCE\n" + read(self.path / "prompt.md")
        notes = read(self.path / "notes.md")
        if len(notes) > 6000:
            notes = "[the notebook is too long and only its end is shown: use rewrite_notes to keep a short plan and the durable facts]\n" + notes[-6000:]
        parts = ["CURRENT EVENT\n" + json.dumps(event), "HISTORICAL NOTEBOOK (past plans may be stale)\n" + notes, "YOUR LAST AUDITS\n" + "\n".join(read(self.path / "audits.md").splitlines()[-6:]), "HISTORICAL VERIFIER LEDGER (may include older controllers or S1 weights; not current frozen-play competence)\n" + "\n".join(table),
                 "ACTIVE PROGRAM\n" + read(self.path / "program.py"), "ACTIVE SKILLS\n" + json.dumps(skills),
                 "CURRENT SKILL SOURCE\n" + "\n\n".join(sources),
                 "KNOWN TARGETS\n" + json.dumps(targets), "MOTOR PREDICTION EVIDENCE\n" + motor_status,
                 "BUTTON NAMES\n" + (json.dumps(self.buttons) if self.buttons else "unknown; store has no button-name metadata"),
                 "LOAD ERRORS\n" + json.dumps(self.mind.errors),
                 "FALLIBLE VERIFIER COMPLETIONS PER EPISODE, newest window last (reached = fraction of episodes with a verifier success; these guard checks are not reviewed outcomes or evidence of learned gameplay)\n" + json.dumps([{k: w[k] for k in ("episodes", "goal_frac", "reached")} for w in self.guard.state["windows"][-3:]]),
                 "GUARD\n" + json.dumps({"trial_running": self.guard.state["trial"] and {"edits": self.guard.state["trial"]["edits"], "episodes_seen": (self.guard.after() or {}).get("episodes", 0)}, "last_verdicts": [{k: v[k] for k in ("kind", "edits", "before", "after", "lost")} for v in self.guard.state["verdicts"][-2:]]}),
                 "YOUR LAST 8 TURNS\n" + json.dumps(history)]
        content = [{"type": "text", "text": "\n\n".join(parts)}]
        content.extend(self.images(self.views or self.event_refs(event)))
        if self.marked is not None:
            env, ep, tick = self.marked["ref"]
            content.append({"type": "text", "text": f"Numbered regions of env {env} ep {ep} tick {tick} (each outline is one visually coherent region; the number sits inside it):"})
            encoded = base64.b64encode(store.jpeg(draw_marks(self.marked["frame"], self.marked["marks"]), 90)).decode("ascii")
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encoded}"}})
        checks = {name: {k: self.checked[name]["report"].get(k) for k in ("pass", "execution_pass", "control_only", "errors", "counterexamples")} for name in names if name in self.checked and not ("shadow" in feedback and feedback.get("name") == name)}
        if checks:
            content.append({"type": "text", "text": "CURRENT CANDIDATE VALIDATION (verifier pass certifies; execution_pass permits a provisional goal; reviewed outcomes train S1 independently)\n" + json.dumps(checks)})
        display_feedback = feedback
        if isinstance(feedback.get("shadow"), dict):
            display_feedback = {**feedback, "shadow": {k: v for k, v in feedback["shadow"].items() if k not in ("clips", "progress_gain")}}
        content.append({"type": "text", "text": "LAST TOOL RESULT\n" + json.dumps(display_feedback)})
        instruction = f"Responses remaining before a pause: {getattr(self, 'review_left', 12)}. Choose ONE tool now. Return only JSON with thought, tool and args matching the schema."
        if event.get("reason") == "reviewed failure":
            instruction = ("Diagnose why the requested effect failed in THIS reviewed attempt before resuming an old notebook plan. "
                           "Notebook plans are historical hypotheses. If you change another goal, explain its causal link to the observed failure. "
                           "Use the evidence to choose a shorter observable goal or repair option selection when needed. "
                           "Do not repeat labels that are already recorded merely to follow an old plan. " + instruction)
        if event["kind"] == "program_gap" and "interrupted_by" in event and not feedback:
            instruction = (f"At tick {event['cut_tick']}, the program parked {event['goal']} and started {event['interrupted_by']} without recording a parent failure. "
                           f"The check at tick {event['verdict_tick']} is diagnostic only: it records no terminal outcome. "
                           "Recognizing or labelling a real failure does not resolve this event. If the failure predates interruption, repair and validate the parent's verifier or program timing so a live failure can fire before the switch. "
                           "If the child caused the failure, explain that evidence instead. " + instruction)
        if event["kind"] == "round":
            instruction = f"Audit skill {event['skill']}: does its completion verdict match the requested visible effect? Answer with quarantine for a false verdict, or note with the observed evidence and uncertainty. " + instruction
        content.append({"type": "text", "text": instruction})
        return [{"role": "system", "content": system}, {"role": "user", "content": content}]

    def ask(self, messages, audit=False, review=False):
        self.generation = None
        body = {"messages": messages, "temperature": 0.2, "max_tokens": 4096,
                "response_format": {"type": "json_schema", "json_schema": {"name": "think_action", "strict": True, "schema": schema(audit, review, getattr(self, 'review_left', 3) == 1, getattr(self, "review_endpoints", None))}}}
        request = Request(URL + "/v1/chat/completions", data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=180) as response:
            answer = json.load(response)
        choice = answer["choices"][0]
        self.generation = {"usage": answer.get("usage"), "reasoning_chars": len(choice["message"]["reasoning_content"]) if isinstance(choice["message"].get("reasoning_content"), str) else None}
        if choice.get("finish_reason") != "stop":
            raise ValueError(f"Incomplete model answer: finish_reason={choice.get('finish_reason')}; no tool executed")
        action = json.loads(choice["message"]["content"])
        self.check_action(action, audit)
        return action

    def check_action(self, action, audit=False):
        if not isinstance(action, dict) or set(action) != {"thought", "tool", "args"} or not isinstance(action["thought"], str):
            raise ValueError("Expected exactly {thought: string, tool: string, args: object}")
        name, args = action["tool"], action["args"]
        if not isinstance(name, str) or name not in TOOLS or not isinstance(args, dict):
            raise ValueError("Unknown tool or invalid args")
        if audit and name not in ("note", "quarantine"):
            raise ValueError("Round audit requires quarantine or note")
        if set(args) != set(TOOLS[name]):
            raise ValueError(f"{name} requires exactly {list(TOOLS[name])}")
        for key, spec in TOOLS[name].items():
            validate(args[key], spec)

    def stamp(self):
        targets = [(p.name, p.stat().st_mtime_ns, p.stat().st_size) for p in sorted((self.path / "targets").glob("*.pt"))]
        return hashlib.sha256((json.dumps(targets) + read(self.path / "labels.jsonl")).encode("utf-8")).hexdigest()

    def check_skill(self, skill):
        control_only = skill.control_only(self.mind.skills.get(skill.name))
        before = self.stamp()
        report = {"control_only": control_only, "errors": [], "pass": False,
                  "meaning": "Execution checks for the fast verifier; reviewed attempts train S1 separately."}
        try:
            env, ep, tick = self.views[-1] if self.views else self.recent(1)[0]
            data = self.clip(env, ep, max(0, tick + 1 - WINDOW), tick + 1)
            self.vision(data["frames"])
            buttons = self.button_names(data["pad"].shape[1])
            s = resignal(self.eyes, self.targets, data["frames"], data["pad"], buttons)
            unknown = np.full(s.T, np.nan, np.float32)
            missing = Sig(s.names, np.full_like(s.match, np.nan), unknown, unknown, unknown, s.pad, buttons, s._hi)
            for observed in (s, s[:1], missing):
                if observed.T >= GRACE:
                    skill.success(observed)
                    skill.failure(observed)
        except Exception as error:
            report["errors"].append(f"{type(error).__name__}: {error}")
        if before != self.stamp():
            report["errors"].append("Targets or labels changed during validation; write_skill again")
        report["pass"] = not report["errors"]
        execution_pass, control_errors = report["pass"], report["errors"]
        if control_only:
            self.checked[skill.name] = {"source": skill.source, "stamp": before, "report": report}
            return report
        labelled = {}
        for line in read(self.path / "labels.jsonl").splitlines():
            row = json.loads(line)
            if row["skill"] == skill.name:
                labelled[tuple(row[k] for k in ("env", "ep", "t0", "t1"))] = row
        labelled = {key: row for key, row in labelled.items() if row["outcome"] != "unknown"}
        clips, origins, errors, unknown_buttons = [], [], [], False
        before = self.stamp()
        for row in labelled.values():
            try:
                data = self.clip(row["env"], row["ep"], max(0, row["t0"] - WINDOW + 1), row["t1"])
                self.vision(data["frames"])
                buttons = self.button_names(data["pad"].shape[1])
                unknown_buttons |= buttons != self.buttons
                sig = resignal(self.eyes, self.targets, data["frames"], data["pad"], buttons)
                start = row["t0"] - int(data["tick"][0])
                clips.append((row["outcome"], sig, start))
                origins.append((row, data["tick"]))
                for label, value, index in negatives(sig[start:]):
                    clips.append((label, value))
                    origins.append((row, data["tick"][start:][index]))
            except Exception as error:
                errors.append(f"{row}: {type(error).__name__}: {error}")
        report = shadow(skill, clips)
        for case in report["clips"] + report["counterexamples"]:
            row, ticks = origins[case["index"]]
            case["source"] = {k: row[k] for k in ("env", "ep", "t0", "t1")}
            case["source"]["tick"] = int(ticks[case["tick"]])
            if case["outcome"] != "success":
                first = case["judged_start"] + GRACE
                case["checked_source_tick_range"] = [int(ticks[first]), int(ticks[case["tick"]])] if first <= case["tick"] else []
                case["meaning"] = "Every eligible prefix was checked through the first terminal verdict or clip end; no success fired at any checked tick. With unchanged verifier, t0 and observation context, shortening only the end cannot create a success."
        if report["counterexamples"]:
            case = report["counterexamples"][0]
            row, ticks = origins[case["index"]]
            context = [(row["env"], row["ep"], int(t)) for t in
                       np.unique(np.linspace(max(0, row["t0"] - 100), row["t0"] - 1, min(3, row["t0"]), dtype=int))]
            tested = [(row["env"], row["ep"], int(ticks[t])) for t in
                      np.unique(np.linspace(case["window_start"], case["tick"], min(6, case["tick"] + 1), dtype=int))]
            self.views = context + tested
            report["frames_next_turn"] = {"preceding_context": context, "tested_window": tested}
        report.setdefault("errors", []).extend(errors + control_errors)
        positive = sum(row["outcome"] == "success" for row in labelled.values())
        if not positive:
            report["errors"].append("No successful own-play example: verifier certification unavailable; execution_pass permits a provisional goal trial")
        if not any(clip[0] != "success" for clip in clips):
            report["errors"].append("Verifier certification needs negative tests")
        if before != self.stamp():
            report["errors"].append("Targets or labels changed during validation; write_skill again")
        report["pass"] = bool(report.get("pass") and not report["errors"])
        report["execution_pass"] = execution_pass
        report["labelled_clips"] = len(labelled)
        report["button_names"] = "unknown; camera-only negatives cannot be identified" if unknown_buttons else list(self.buttons)
        self.checked[skill.name] = {"source": skill.source, "stamp": before, "report": report}
        return report

    def review_target(self, name, ref):
        self.vision(self.clip(*ref, ref[2] + 1)["frames"])
        self.focus, scored = name, []
        for other in self.recent(64, exclude=ref):
            try:
                patches, _ = self.eyes(np.stack(self.clip(*other, other[2] + 1)["frames"]))
            except ValueError:
                continue
            scored.append((float(self.targets.match(patches)[0, self.targets.names.index(name), 2]), other))
        scored.sort(key=lambda item: -item[0])
        rest = scored[4:]
        self.views = [ref] + [other for _, other in scored[:4] + rest[:: max(len(rest) // 3, 1)][:3]]
        values = np.array([v for v, _ in scored] or [0.0])
        return {"target": name, "source_frame": ref, "threshold": self.targets.hi[name], "frames_scored": len(scored),
                "score_quantiles": {q: round(float(np.quantile(values, q / 100)), 2) for q in (10, 50, 90, 100)},
                "next_turn": "The source frame is shown FIRST, then the 4 highest-scoring recent frames and 3 others with this target's circle. Quantiles EXCLUDE the source; recent frames may not contain the object. If the circle is wrong, reset and point a tighter box; otherwise set its threshold between true and false matches."}

    def replace(self, name, text):
        path = self.path / name
        if path.exists():
            atomic(self.path / "history" / f"{path.stem}.{time.time_ns()}{path.suffix}", read(path))
        atomic(path, text)

    def execute(self, action, event):
        if action.get("tool") == "look" and "n" in action.get("args", {}):
            args = action["args"]
            action = {**action, "args": {key: args[key] for key in ("env", "ep", "t0")} | {"t1": args["t0"] + (args["n"] - 1) * args["stride"] + 1}}
        self.check_action(action, event["kind"] == "round")
        tool, args = action["tool"], action["args"]
        if event["kind"] == "goal" and tool not in ("look", "assess"):
            raise ValueError("Complete-attempt review uses look or assess; code and label edits belong to a separate diagnosis")
        if tool == "assess":
            if event["kind"] != "goal" or not all(key in event for key in ("env", "ep", "t0", "t1", "goal")):
                raise ValueError("assess requires a current complete goal attempt")
            start, end = int(event["t0"]), int(event["t1"])
            endpoint = end - 1 if args["outcome"] == "unknown" else args["endpoint_tick"]
            if end <= start or not start <= endpoint < end:
                raise ValueError(f"endpoint_tick must lie inside the original attempt [{start},{end})")
            if not args["evidence"].strip():
                raise ValueError("evidence must explain the visible consequence or uncertainty")
            if args["outcome"] == "failure" and event.get("outcome") == "episode":
                raise ValueError("The recording ended at the episode cap, so this attempt is censored; assess success at a visible completion or unknown")
            if args["outcome"] != "unknown":
                if (int(event["env"]), int(event["ep"]), endpoint) not in self.review_seen:
                    raise ValueError("An assessed outcome needs its endpoint frame displayed in this review; use look first")
                if event.get("spans") and not any(int(lo) < endpoint <= int(hi) for lo, hi in event["spans"]):
                    raise ValueError(f"endpoint_tick {endpoint} lies before or after this goal's active actions {event['spans']}; choose displayed proof caused during an active span, or assess unknown. Original attempt bounds remain unchanged")
            record = {key: event[key] for key in ("session", "attempt", "semantic", "version", "spans", "env", "ep", "t0", "t1", "goal") if key in event}
            record.update(outcome=args["outcome"], endpoint_tick=endpoint, evidence=args["evidence"].strip(),
                          recorded_outcome=event.get("outcome"), wall=time.time(),
                          while_parked=bool(event.get("while_parked", False)),
                          legacy=not all(key in event for key in ("session", "attempt", "semantic")))
            if record["legacy"]:
                record["legacy_identity"] = [event["env"], event["ep"], event["t0"], event["goal"]]
            identity = ("session", "env", "ep", "attempt", "semantic")
            latest = {}
            for line in read(self.path / "assessments.jsonl").splitlines():
                try:
                    reviewed = json.loads(line)
                    latest[tuple(reviewed[key] for key in identity)] = reviewed
                except (ValueError, KeyError, TypeError):
                    continue
            previous = latest.get(tuple(record.get(key) for key in identity), {})
            with (self.path / "assessments.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            diagnosis = False
            if not record["legacy"]:
                if record["outcome"] != "failure":
                    self.pending = [row for row in self.pending if not (row["kind"] == "stall" and
                                    row.get("reason") == "reviewed failure" and
                                    all(row.get(key) == record[key] for key in identity))]
                elif previous.get("outcome") != "failure":
                    self.pending = [row for row in self.pending if not (row["kind"] == "stall" and
                                    row.get("semantic") == record["semantic"] and row.get("reason") == "reviewed failure" and
                                    not row.get("continuation"))]
                    self.pending.append(dict(event, kind="stall", wall=time.time(), reason="reviewed failure",
                                             reviewed_failures=[{key: record[key] for key in ("env", "ep", "t0", "t1", "endpoint_tick", "evidence")}]))
                    diagnosis = True
            return {"assessment": record, "diagnosis_queued": diagnosis, "effect": "Latest assessment replaces this attempt's earlier review; unknown withdraws its learning label. Legacy identity is recorded for review only."}
        if tool == "wait":
            return {"waiting": True}
        self.mind.refresh()
        live = set()
        for source in (read(self.path / "program.py"), read(self.path / "program.prev.py"), *(k.source for k in self.mind.skills.values())):
            try:
                live |= {node.value for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Constant) and isinstance(node.value, str)}
            except SyntaxError:
                pass
        if tool == "look":
            if event["kind"] == "goal" and (args["env"], args["ep"]) != (event["env"], event["ep"]):
                raise ValueError("Review look must stay in this attempt's episode")
            if args["t1"] <= args["t0"]:
                raise ValueError("look needs t1 > t0; intervals are [t0,t1)")
            self.views = [(args["env"], args["ep"], int(tick)) for tick in np.linspace(args["t0"], args["t1"] - 1, min(8, args["t1"] - args["t0"]), dtype=int)]
            return {"frames_next_turn": self.views}
        if tool == "regions":
            ref = (args["env"], args["ep"], args["tick"])
            frame = self.clip(*ref, ref[2] + 1)["frames"][0]
            self.vision([frame])
            patches, _ = self.eyes(frame[None])
            marks = regions(patches[0], frame.shape[0] // 16, frame.shape[1] // 16)
            self.marked = {"ref": ref, "marks": marks, "frame": frame}
            return {"regions": int(marks.max()) + 1, "next_turn": "you will see this frame with numbered region outlines; then point(name, env, ep, tick, region, fixed, reset) with the number of the region that covers ONLY the object"}
        if tool == "point":
            ref = (args["env"], args["ep"], args["tick"])
            if self.marked is None or self.marked["ref"] != ref:
                raise ValueError("Call regions(env, ep, tick) on this exact frame first, look at the numbered outlines, then point with a region number")
            mask = self.marked["marks"] == args["region"]
            if not mask.any():
                raise ValueError(f"Region {args['region']} does not exist on that frame; valid regions are 0..{int(self.marked['marks'].max())}")
            if mask.sum() < 4 and not args["fixed"]:
                raise ValueError(f"Region {args['region']} covers only {int(mask.sum())} patches: too small for a stable descriptor (it will match lookalikes). Choose the larger landmark it belongs to, or a frame where the object is closer")
            data = self.clip(*ref, ref[2] + 1)
            self.vision(data["frames"])
            patches, _ = self.eyes(np.stack(data["frames"]))
            if args["name"] in live:
                self.guard.spend(f"target {args['name']}", 3)
                self.guard.edit(f"point {args['name']} reset={args['reset']}", self.event_id)
            if args["reset"]:
                (self.path / "targets" / f"{args['name']}.pt").unlink(missing_ok=True)
            self.targets.add(args["name"], patches[0], None, fixed=args["fixed"], mask=mask)
            self.checked.clear()
            self.targets.refresh()
            return self.review_target(args["name"], ref)
        if tool == "threshold":
            self.vision(self.clip(*self.recent(1)[0], self.recent(1)[0][2] + 1)["frames"])
            if args["name"] not in self.targets.names:
                raise ValueError(f"Unknown target {args['name']}")
            if args["name"] in live:
                self.guard.spend(f"target {args['name']}", 3)
                self.guard.edit(f"threshold {args['name']} {args['hi']}", self.event_id)
            self.targets.set_hi(args["name"], args["hi"])
            self.checked.clear()
            self.focus = args["name"]
            return {"target": args["name"], "threshold": args["hi"]}
        if tool == "label":
            self.clip(args["env"], args["ep"], args["t0"], args["t1"])
            with (self.path / "labels.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(args) + "\n")
            self.checked.clear()
            return {"label": args, "effect": "Exact interval withdrawn from shadow evidence; audit row retained." if args["outcome"] == "unknown" else "Shadow validation evidence only. Labels test fast verifiers; complete-attempt assessments train S1."}
        if tool == "write_skill":
            tree = ast.parse(args["source"])
            if len(tree.body) == 1 and isinstance(tree.body[0], ast.FunctionDef) and tree.body[0].name == "control":
                raise SkillError("S1 learns the controls. Submit the intended effect metadata and success/failure functions instead")
            self.checked.pop(args["name"], None)
            self.last_skill = args["name"]
            skill = self.mind.propose(args["name"], args["source"])
            report = self.check_skill(skill)
            ready = bool(report["pass"] or report.get("execution_pass"))
            return {"name": skill.name, "version": skill.version, "activation_ready": ready,
                    "next": "activate can run this goal now; verifier certification is separate. Then update the program if needed and inspect new play." if ready else "Fix the execution errors before activation.",
                    "shadow": report}
        if tool == "activate":
            name = args["name"]
            checked = self.checked.get(name)
            if not checked or not (checked["report"]["pass"] or checked["report"].get("execution_pass")):
                raise SkillError("Activation requires a passing verifier or executable provisional goal in this session; write_skill first")
            if checked["stamp"] != self.stamp() or checked["source"] != read(self.path / "skills" / "shadow" / f"{name}.py"):
                raise SkillError("Candidate, targets or labels changed; write_skill again before activation")
            control_only = checked["report"].get("control_only", False)
            provisional = not checked["report"]["pass"]
            if not control_only:
                self.guard.spend("activate", 6)
            self.guard.edit(f"activate {name}", self.event_id)
            self.mind.activate(name, control_only=control_only, provisional=provisional)
            self.checked.pop(name, None)
            self.mind.refresh()
            return {"active": name, "control_only": control_only, "provisional": name in self.mind.suspect, "verifier_certified": name not in self.mind.suspect}
        if tool == "quarantine":
            if event["kind"] == "round" and args["name"] != event["skill"]:
                raise ValueError(f"This audit must address {event['skill']}")
            if args["name"] in self.mind.suspect:
                raise ValueError(f"{args['name']} already has an uncertified verifier. Its goal still runs and S1 still learns reviewed outcomes. Activate a certified replacement under the same name to restore verifier certification")
            self.guard.spend("quarantine", 2)
            self.guard.edit(f"quarantine {args['name']}: {args['reason'][:80]}", self.event_id)
            self.mind.quarantine(args["name"], args["reason"])
            self.checked.pop(args["name"], None)
            return {"quarantined": args["name"], "reason": args["reason"], "effect": "Its fast verifier is uncertified and omitted from the verifier ledger. The goal still executes and S1 still learns reviewed outcomes. Verifier certification is separate from goal execution and learning."}
        if tool == "write_program":
            compile_program(args["source"])
            self.guard.spend("write_program", 4)
            first = not (self.guard.state["trial"] and "write_program" in self.guard.state["trial"]["edits"])
            self.guard.edit("write_program", self.event_id)
            if first and (self.path / "program.py").exists():
                shutil.copy2(self.path / "program.py", self.path / "program.prev.py")
            self.replace("program.py", args["source"])
            self.mind.refresh()
            return {"program": args["source"], "errors": self.mind.errors}
        if tool == "note":
            with (self.path / ("audits.md" if event["kind"] == "round" else "notes.md")).open("a", encoding="utf-8") as stream:
                stream.write("\n" + args["text"] + "\n")
            return {"noted": args["text"]}
        filename = "notes.md" if tool == "rewrite_notes" else "prompt.md"
        self.replace(filename, args["text"])
        return {"rewritten": filename, "text": args["text"]}

    def poll(self):
        events, self.offset = store.tail(self.run, self.offset)
        for event in events:
            if event["kind"] == "window":
                self.guard.window(event)
            elif event["kind"] == "round":
                self.pending = [e for e in self.pending if e["kind"] != "round"]
                for name, row in event.get("skills", {}).items():
                    for env, ep, t0, t1, reward in row.get("top", [])[:1]:
                        if reward >= 0.5 and name not in self.mind.suspect:
                            self.pending.append({"kind": "round", "wall": event.get("wall", 0), "update": event["update"],
                                                 "skill": name, "env": env, "ep": ep, "t0": t0, "t1": t1,
                                                 "reward": reward, "attempts": row.get("attempts", 0), "rate": row.get("rate", 0)})
            elif event["kind"] in ("idle", "unknown_target", "skill_error", "program_gap", "stall", "goal"):
                if event["kind"] == "goal":
                    key = attempt_key(event)
                    if key in self.known_reviews:
                        continue
                    self.known_reviews.add(key)
                self.pending.append(event)
        verdict = self.guard.check()
        if verdict:
            self.mind.refresh()
            self.checked.clear()
            text = f"GUARD {verdict['kind'].upper()}: live edits [{'; '.join(verdict['edits'])}]. Fast-verifier completion rates before {json.dumps(verdict['before'])} -> after {json.dumps(verdict['after'])}."
            if verdict["kind"] == "rollback":
                text += f" Lost: {verdict['lost'] or 'overall depth or goal fraction'}. The previous live mind was RESTORED. Do not repeat these edits; if something was wrong with a working skill, put a validated replacement in place in the same event."
                self.pending.append(verdict)
            with (self.path / "notes.md").open("a", encoding="utf-8") as stream:
                stream.write(chr(10) + text + chr(10))
            self.log(verdict, {"thought": "", "tool": "guard", "args": {}}, {"guard": text})

    def pick(self):
        def priority(event):
            kind = event["kind"]
            if kind in ("idle", "bootstrap", "rollback"):
                return 0
            if kind == "program_gap":
                return 4 if group(event) in self.serviced else 0
            if kind == "unknown_target":
                return 1
            if kind in ("skill_error", "control_missing"):
                return 2
            if kind == "round":
                return 5.5
            if kind == "stall":
                return 5
            if kind == "goal" and event.get("outcome") in ("failure", "timeout", "episode"):
                return 4
            return 6 if kind == "goal" else 7

        def group(event):
            outcome = event.get("outcome")
            if outcome in ("failure", "timeout"):
                outcome = "failed"
            return event["kind"], event.get("name"), event.get("goal"), outcome

        edited = max([p.stat().st_mtime for p in [*self.path.glob("program.py"), *self.path.glob("skills/active/*.py"), *self.path.glob("targets/*.pt")]] or [0])
        self.pending = [e for e in self.pending if not (not e.get("continuation") and e["kind"] in ("idle", "unknown_target", "skill_error", "control_missing", "program_gap") and e.get("wall", 0) < edited + 30)]
        if not self.pending:
            return None
        counts = Counter(group(event) for event in self.pending)
        reviews = [event for event in self.pending if event["kind"] == "goal"]
        others = [event for event in self.pending if event["kind"] != "goal" and (event["kind"] != "round" or not reviews)]
        pool = (reviews if self.review_turn else others) if reviews and others else reviews or others
        chosen = min(pool, key=lambda e: (-1 if e.get("continuation") else 0 if e["kind"] == "goal" else priority(e), self.serviced.get(group(e), 0), counts[group(e)], -e.get("wall", 0) if e["kind"] == "goal" else e.get("wall", 0)))
        self.serviced[group(chosen)] = time.monotonic()
        self.pending.remove(chosen)
        self.review_turn = chosen["kind"] != "goal"
        if chosen["kind"] in ("round", "goal") or chosen.get("continuation"):
            return chosen
        cluster, rest = [chosen], []
        for event in self.pending:
            if group(event) == group(chosen):
                cluster.append(event)
            else:
                rest.append(event)
        self.pending = rest
        latest = dict(max(cluster, key=lambda e: e.get("wall", 0)))
        latest["cluster_count"] = len(cluster)
        latest["recent_examples"] = [{k: row[k] for k in ("env", "ep", "t0", "t1", "tick", "outcome", "p_success") if k in row} for row in cluster[-8:]]
        return latest

    def log(self, event, action, result):
        summary = json.dumps(result, ensure_ascii=False)
        row = {"wall": time.time(), "event": event, "thought": action["thought"], "tool": action["tool"],
               "event_id": self.event_id, "event_turn": getattr(self, "event_turn", 0),
               "generation": getattr(self, "generation", None) if action["tool"] != "guard" else None,
               "views": self.views, "focus": self.focus, "last_skill": self.last_skill,
               "marked": self.marked and {"ref": self.marked["ref"], "marks": self.marked["marks"].tolist()},
               "args": action["args"], "result": summary}
        with (self.path / "log.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(json.dumps({"event": event["kind"], "tool": row["tool"], "result": row["result"]}, ensure_ascii=False), flush=True)

    def handle(self, event):
        if event["kind"] == "goal":
            try:
                self.clip(event["env"], event["ep"], event["t1"] - 1, event["t1"])
            except ValueError:
                if event not in self.pending:
                    self.pending.append(event)
                time.sleep(1)
                return
        self.views, feedback, self.event_id = self.event_refs(event), {}, time.time_ns()
        self.event_turn = 0
        self.review_seen = set()
        self.focus = self.marked = self.last_skill = None
        identity = lambda row: {key: value for key, value in row.items() if key not in ("cluster_count", "recent_examples", "continuation")}
        for line in reversed(read(self.path / "log.jsonl").splitlines()):
            try:
                row = json.loads(line)
                result = json.loads(row["result"])
            except (ValueError, KeyError):
                continue
            if identity(row["event"]) != identity(event):
                continue
            if row["tool"] not in ("wait", "assess"):
                self.event_id = row.get("event_id", self.event_id)
                self.event_turn = row.get("event_turn", 0)
            if "views" in row:
                self.views, self.focus, self.last_skill, feedback = [tuple(ref) for ref in row["views"]], row["focus"], row.get("last_skill"), result
                if row.get("marked"):
                    ref = tuple(row["marked"]["ref"])
                    self.marked = {"ref": ref, "marks": np.array(row["marked"]["marks"]), "frame": self.clip(*ref, ref[2] + 1)["frames"][0]}
            elif "error" not in result and row["tool"] == "point":
                args = row["args"]
                feedback = self.review_target(args["name"], (args["env"], args["ep"], args["tick"]))
            elif "error" not in result and row["tool"] in ("look", "regions"):
                feedback = self.execute({k: row[k] for k in ("thought", "tool", "args")}, event)
            else:
                continue
            break
        rejected = 0
        review = event["kind"] == "goal"
        turns = 3 if review else 12
        for index in range(turns if review else min(turns, max(0, 36 - self.event_turn))):
            if (self.run / "STOP").exists():
                return
            self.poll()
            action = {"thought": "", "tool": "response_error", "args": {}}
            try:
                self.event_turn += 1
                self.review_left = turns - index
                action = self.ask(self.context(event, feedback), event["kind"] == "round", review)
                feedback = self.execute(action, event)
            except (URLError, TimeoutError) as error:
                self.log(event, action, {"error": f"{type(error).__name__}: {error}; event remains pending"})
                self.pending.append(dict(event, continuation=True))
                time.sleep(1)
                return
            except Exception as error:
                feedback = {"error": f"{type(error).__name__}: {error}"}
            self.log(event, action, feedback)
            rejected = rejected + 1 if action["tool"] == "write_skill" and not any(feedback.get("shadow", {}).get(key) for key in ("pass", "execution_pass")) else 0
            if rejected >= 3 or ("error" not in feedback and (action["tool"] in ("wait", "assess") or event["kind"] == "round")):
                return
        if not review and self.event_turn < 36:
            self.pending.append(dict(event, continuation=True))

    def loop(self, once=False):
        with urlopen(URL + "/health", timeout=8) as response:
            health = json.load(response)
        if health.get("status") != "ok":
            raise RuntimeError(f"llama-server is not ready: {health}")
        self.mind.refresh()
        if not self.mind.skills or not read(self.path / "program.py").strip():
            self.pending.append({"kind": "bootstrap", "wall": time.time()})
        while not (self.run / "STOP").exists():
            self.poll()
            event = self.pick() if self.pending else None
            if event:
                self.handle(event)
            elif not once:
                time.sleep(1)
                continue
            if once:
                return
