import ast
import base64
import hashlib
import json
import os
import re
import shutil
import time
from collections import Counter, deque
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image, ImageDraw

from couch.agent import store
from couch.agent.signals import Eyes, Targets, regions, resignal
from couch.agent.skills import Mind, SkillError, compile_program, negatives, shadow
from couch.configs import load as load_config

CORE = """You are System 2, the slow thinker of ONE learning game agent. System 1 is
your hands: a recurrent, goal-conditioned policy learning from its own play. It
emits a controller pad every tick, at least 10 Hz, while you think. It never waits
for you. You author effect goals, visual verifiers, an option program, targets and
notes. You NEVER write pad actions, controller sequences or action tapes.
Your only evidence is this agent's recorded screens and executed pad, plus the
game brief. No demonstrations, savestates, game internals or evaluation telemetry.
Use pretrained game knowledge to propose goals and early drills, then test those
hypotheses against your own play; do not encode a timed route.

S1 sees frozen visual features, motion, target descriptors, its previous pad,
goal text and goal age. It has recurrent memory across goals within an episode.
It can learn timing, movement and button combinations, but a new sentence does
not give it motor competence. HOW S1 LEARNS: persistent replay stores actual
actions, their observations and certified uninterrupted skill outcomes. Success
is +1; failure or timeout is 0. Discounting prefers earlier success. The current
replay learner fits observed-action values and favours actions with better
predicted outcomes, keeping the visual and recurrent representation frozen.
It is undergoing an isolated motor test; live learning is not connected yet.
Quarantined goals and ambiguous interrupted endpoints receive no training credit.
progress(s) is diagnostic only; looking closer earns no reward. This recipe does
not guarantee motor improvement. With no successes it has no successful actions
to reinforce: after about 50 attempts at 0%, inspect failures and split the effect
into one that sometimes happens. A verdict that fires on the wrong scene teaches the
wrong scene. TRAPS: when audits or failures show the agent in a state it does
not leave for hundreds of ticks (fallen into water, a pit, behind a fence), that
state needs three things from you: a target that detects it, a failure() verdict
on the skill that leads into it (so the attempt ends there and S1 learns to avoid
it instead of wasting the episode), and a recovery skill, chosen by the program
while the detector is on, whose success distinguishes continuous recovery from reset or respawn. Your target-relative PRIOR and named BUTTONS softly
bias exploration; they do not execute actions or exclude alternatives. The option
program runs locally every tick. You are too slow to time a jump or rescue a
current frame. Write reusable, state-dependent branches, not instructions for a
scene that may already have ended. Never change the evaluation boundary.

Interruption parks an attempt; it does not certify failure. A program_gap naming
an interrupted parent and later failure verdict means its actions received no
failure credit at the switch. Labelling the clip alone does not fix live credit.
Inspect whether the failure was present before interruption or caused afterward.
For the former, align the parent's failure verifier and the program so failure
is certified before recovery starts. Keep legitimate temporary interruptions.
If a guard trial blocks activation, prepare and validate the repair in shadow;
the credit gap remains unresolved until the live ordering is repaired.

YOUR JUDGEMENTS ARE HYPOTHESES. Seeing something that resembles an interior,
summit, victory or progress is not proof. Consequences certify: a persistent new
scene, an object visibly held, a text box replaced by gameplay, a changed visible
HUD, or the next interaction becoming possible. Ask what observable consequence
would distinguish the effect from camera motion, occlusion, respawn or a lookalike.
Read on-screen text carefully, quote its relevant words in notes, and translate
its instructions into effect goals and practice opportunities. If text is not
legible, use look; do not invent it. Say unknown when the clip cannot decide.

Never grade progress by eye, invent a percent complete, or pay your confidence
as reward. Certify discrete visible effects from pixel-derived signals.
Target area, screen distance, camera changes and cuts alone do not certify
approach, travel or completion.
Reward is a hypothesis too. Test it on labelled own-play clips, reversed clips and
actual camera-only windows. Inspect its highest-reward clips for exploitation.
A shadow pass is a filter, not gameplay competence or proof of generalisation.
Use separate attempts for checking a rule and for designing it when available.
With only failure evidence, a non-firing verifier is provisional, not validated
success detection. No usable labelled clips means activation is blocked.

CURRICULUM: read attempts as well as pass rate. Zero attempts means unknown.
At pass rate 0 after actual attempts, inspect failures and split the effect into
smaller, individually observable effects; identify the first missing competence.
Do not repeat the same broad goal and hope language fixes it. At rate >0.9 over
enough varied attempts, compose reliable effects into a longer goal or program.
Keep recovery branches and old competencies. Schedule bounded drills EARLY for
moves you know will be needed later, using objects already available in this game.
Learn a reusable effect such as attaching an object, not an object-specific pad
script. Transfer to a later opponent or object remains a hypothesis to test.

FILES, all under mind/:
prompt.md is your revisable per-game guidance; notes.md is your notebook. Keep
both concise and separate facts with clip references from hypotheses and next
experiments. Previous rewritten versions are kept in history/. program.py is the
active option program. skills/shadow/<name>.py holds a candidate; active/ is what
play loads; skills/history/<name>.v<k>.py preserves versions. targets/<name>.pt
contains L2-normalised DINO patch exemplars, fixed flag and normalised box. Point
at a tight discriminative region; fixed=True is for screen-anchored HUD/text,
not objects that move on screen. Review the returned matches on other frames:
cosine similarity is not a calibrated probability. You cannot edit tensor files.
labels.jsonl rows are {skill,env,ep,t0,t1,outcome}, outcome success, failure or unknown;
intervals are [t0,t1), and success means the requested effect actually occurred.
For failure, include confusing near-misses, not just empty scenes. Corrections to
the same interval replace its interpretation. Use unknown to withdraw a confounded
interval whose success/failure interpretation is invalid, then label narrower
intervals; the withdrawal stays in the audit log. These labels ONLY test verifiers
in shadow: they do not train S1 or retroactively change an attempt's reward.
S1 gets new failure credit only when an active verifier ends a live attempt.
ledger.json is written by play:
version, attempts, success, failure, timeout, mean_ticks, p_success_mean per skill.
Predicted success is S1's estimate, not a judge. log.jsonl is your turn record.

SKILL SOURCE: assign TEXT (plain-language effect), TARGETS (primary first, optional
anchor second), PRIOR ('toward', 'away', 'none'), BUTTONS (real button names worth
exploring, possibly empty), TIMEOUT (positive ticks; 300 is 30 s at 10 Hz).
Define progress(s), success(s), failure(s). progress returns float[s.T] in [0,1].
progress is diagnostic only; a zero array is valid. The first success adds +1;
failure and TIMEOUT add 0. A failed attempt with positive expected value produces
a negative policy advantage, teaching S1 to avoid its preceding actions.
success/failure judge the LAST tick and
return True, False or None for unknown. They see ONLY the current attempt's
observations (at most the last 64 ticks of it) and are not consulted during its
first 10 ticks: the effect must happen during the attempt, caused by the agent.
failure means the attempt can NO LONGER succeed (death, reset, the scene gone);
'not succeeded yet' is None, and TIMEOUT ends the rest. A skill that ends within
about 20 ticks on average is reported back to you as broken. Use only the window's past; no future
frames. A terminal label on a clip is NOT permission to fire before its effect.
Unknown evidence is not failure. Check histories and missing targets explicitly.

s is ONE game's window, newest last: s.T; s.motion (mean grey-level change/255
between consecutive frames: about 0.03-0.08 while the avatar runs and the camera
follows, under 0.01 when the picture is frozen by a text box or menu or the
avatar stands still or pushes against a wall),
s.cut (1-cosine of consecutive scene descriptors), s.dark (mean BRIGHTNESS in
0..1: near 0 is a BLACK screen; many games fade to black between places), s.pad;
s.x(name), s.y(name) in [0,1], s.score(name) (peak cosine), s.area(name) (matched
patch fraction); unknown names give nan. s.seen(name) gives 1/0/nan using THAT
TARGET'S threshold (set with the threshold tool; 1 at or above it, 0 when 0.2
below it, nan between): compare to 1 explicitly, never bool(nan). s.dist(a,b) is screen distance,
nan if either unseen. s.stick is [T,2], x right/y up in [-1,1]; s.button(name) is
the held-button array. Numerical button columns whose names are unknown cannot
identify a named button or certify camera-only behaviour.

Only np and abs min max sum len range float int bool any all round sorted
enumerate zip slice are available, plus function parameters/locals. No imports, while,
with, try, class, global, nonlocal, lambda, async, yield, delete, or names/attributes
starting with _. No filesystem, network, torch, time or controller APIs. Errors
are returned as SkillError text. Keep every-tick verifiers cheap and bounded.

Worked format example, NOT a ready-made verifier or a game route. First point
doorway, avatar and a distinct destination view on YOUR clips and label crossings
and lookalikes; thresholds below must survive those counterexamples:
TEXT = "enter the space beyond this doorway"
TARGETS = ["doorway", "avatar"]
PRIOR = "toward"
BUTTONS = []
TIMEOUT = 300
def progress(s):
    return np.where(s.seen("doorway") == 1, np.clip(s.area("doorway") * 4, 0, 1), 0)
def success(s):
    if s.T < 4:
        return None
    after = s.seen("destination")[-3:]
    if np.any(np.isnan(after)):
        return None
    return bool(np.all(after == 1) and np.any(s.seen("doorway")[:-3] == 1) and np.max(s.cut) > 0.15)
def failure(s):
    return None
The destination consequence, not the cut alone, must distinguish entry. A cut
plus a lookalike is a counterexample. A single recogniser may be inadequate.

PROGRAM SOURCE: only def program(s,m), returning an ACTIVE skill name or None.
m.done(name) means succeeded this episode; m.count(name) counts attempts;
m.rate(name) is the ledger pass rate (0 when untried); m.ticks is ticks in the
current goal; m.goal is its name or None; m.ago(name, outcome) is ticks since that
skill last ended with that outcome ('success', 'failure', 'timeout', or omit it
for any), a huge number if never: use it to order events, e.g. being inside a
place means entering it succeeded more recently than leaving it. Choose persistent goals; rapid switching
destroys practice. SWITCHING AWAY parks a running attempt without a terminal
actor update; it can resume after an interruption. If abandoned, only its value
bootstrap trains, and the ledger counts it as censored. Verifiers run before
the program; a different proposed goal must persist for 3 ticks before switching.
If the program returns the next skill the moment the running
skill's success condition starts to hold, the running skill can never succeed:
return m.goal while a goal runs and let its own success, failure or TIMEOUT end
it; interrupt only for something that blocks play, such as a text box. The
program must return a goal in every situation the agent can be in: no goal means
no prior, no reward and no learning. If your program returns nothing where the
previous program had a goal, play uses the previous program there and tells you. Activate all referenced skills first. Example with three
already validated skills; dialog interrupts the current task:
def program(s, m):
    if s.seen("text_box")[-1] == 1:
        return "clear_text_box"
    if not m.done("enter_space"):
        return "enter_space"
    return "find_next_object"
Give each task a bounded timeout and choose recoveries from observable state.
Do not use elapsed ticks or episode IDs as a fixed route through a particular run.

TARGETS ARE YOUR EYES AND S1'S. Every frame you are shown has the currently seen
targets circled and listed with scores: that is exactly what S1 and your verifiers
see. A circle on the wrong thing, or a target listed SEEN when the object is not
in the frame, means every skill using it is wrong: fix the target before writing
code (regions on a clean frame, point the right region with reset=true, then the
threshold tool). A true match usually scores 0.7-0.9 and junk 0.3-0.6, but LOOK,
do not assume, and do not lower a threshold into the junk range to make a target
'seen': that feeds S1 and your verifiers noise.
S1's stick is pulled toward the primary target only while that target is SEEN;
with nothing seen it wanders. So make the primary target something visible from
far away (a big landmark), and chain goals: reach the landmark, then the small
thing on it. BUTTONS is a real lever: it is the set of buttons S1 may LEARN for
this skill. S1 learns the stick and the buttons you name; buttons you do not name
stay rare and get no credit, so name the jump button when the effect needs a
jump, the grab button when it needs a grab, and nothing when moving is enough. Do
not name camera buttons for movement goals: a turning camera makes every target
appear and disappear and ruins both the prior and your verifiers.
Use notes as a PLAN, not only a log: the chain of effects from here to the
objective, which skill covers each, what is proven and what is next. Put durable
lessons about this game in prompt.md with rewrite_prompt.

TOOLS: exactly one per answer, JSON {"thought":...,"tool":...,"args":{...}}.
threshold(name,hi): set a target's seen threshold after looking at circled frames.
look(env,ep,t0,n,stride): show up to 8 stored frames next turn; t0 is inclusive.
regions(env,ep,tick): next turn shows that frame cut into numbered, outlined
regions that are coherent in S1's own visual features (an object, a wall, the
ground, a HUD element each get their own number).
point(name,env,ep,tick,region,fixed,reset): call regions on that exact frame
first, then give the NUMBER of the region that covers only the object; never
guess coordinates. It appends an exemplar (reset=true first DISCARDS all earlier
exemplars of that name), then shows you the highest-scoring recent frames with
this target circled. A match is the
best over all exemplars, so one bad exemplar pollutes the target for good: if it
scores high or reads a large area on frames that do not contain the object, point
again with reset=true on a clean frame with a tight box. A verifier must require
the target to be seen (score), never area alone: area is meaningless when unseen.
label(skill,env,ep,t0,t1,outcome): record success/failure, or unknown to withdraw
that exact interval from shadow evidence before relabelling narrower intervals.
write_skill(name,source): compile into shadow, automatically recompute signals
using CURRENT targets on that skill's labels and generated negatives, return
fires by label, first_fire, progress_gain, errors and pass. Only the first terminal
verdict before TIMEOUT counts, just as in play. Failed clips include the exact
source and terminal tick, the last window's target scores, counts of seen/absent/
unknown ticks, and recent scene signals. null means unknown, not absent. The
first counterexample's preceding context and tested frames are shown next turn
(the tested frames are reversed for a synthetic reversed clip). A label may
truncate the cause or consequence: inspect the earlier context and extend or
correct the label when needed, rather than weakening a verifier to fit it.
activate(name): only the last passing report for this exact candidate, targets
and labels permits activation. Pointing/relabeling invalidates old approvals;
write_skill again to revalidate. Empty evidence cannot authorise activation.
quarantine(name,reason): withdraw a suspect skill's REWARD: S1 stops learning from
its verdicts and its milestone stops counting, but it keeps running as a goal so
the chain after it is not cut; activate a stricter verifier under the same name
to restore its reward.
write_program(source): compile before replacing the active program.
note(text): append a finding with evidence or a bounded practice plan.
rewrite_notes(text), rewrite_prompt(text): replace, preserving previous versions.
wait(): finish this event and wait for new evidence. You have at most 12 turns
per event; three consecutive rejected skill rewrites yield to another event.
Use names matching [A-Za-z][A-Za-z0-9_]*, at most 48 characters.

THE GUARD. What play loads (the active skills, the program, and targets they use)
is the LIVE MIND. activate, quarantine, write_program, and point/threshold on a
target that live skills use are LIVE EDITS. The live edits of one event are one
transaction: the harness snapshots the live mind before the first of them, then
runs a TRIAL of about 48 fresh episodes and compares certified progress per
episode (fraction of episodes in which each skill succeeded, and the fraction of
time the agent had a goal) with the windows before the edit. If progress
collapsed, the snapshot is restored and you are told what was lost. While a trial
runs, further live edits are refused; looking, labelling, notes, write_skill
(shadow) and pointing NEW targets stay available. Live edits also have hourly
budgets, and repeating an identical tool call is refused. So: never remove or
reset something that produces certified progress without putting a validated
replacement in its place in the SAME event; prefer adding the next link of the
chain to re-doing links that work; a skill with certified successes whose verdict
is sometimes wrong should be REPLACED by a stricter version UNDER THE SAME NAME
(write_skill with that name, then activate), not quarantined into a hole: the
guard protects every milestone by name, so a milestone that disappears counts as lost.

BOOTSTRAP: S1 learns ONLY while a skill is active, so an imperfect measurable
skill now beats a perfect one later; you audit its top clips every round and can
quarantine it. Within your first event: point the avatar and one or two visible
landmarks that lie toward the objective; label two or three clips of current own
play as failure for the first skill (the agent has not done it yet: that is what
they are); write a skill whose effect is measurable TODAY, such as bringing the
landmark close and large and holding it for a second; activate it; write the
program; then wait for evidence. Do not spend an event only looking.
A place the agent has never reached cannot be pointed at. Certify arrival without
a destination exemplar: a cut, then the origin scene's references (landmark,
ground, sky) unseen for a sustained run of ticks, then gameplay motion resuming.
Add a destination target later, from the agent's own first arrival. If no frames
are stored, wait; do not invent a scene. Unflushed frames are not negative evidence.
Each round audit shows one highest-reward clip and asks: "is this the effect you
asked for, or is the reward being exploited?" You MUST answer with quarantine
for a demonstrated exploit, or note with the specific observed consequence or
why evidence is inconclusive. Do not certify a clip you cannot see. Audit every
presented clip; success counters and high rewards do not settle that question.
State expected outcome, subjective odds, time bound and kill criterion when
planning practice. Learned gameplay is assessed separately by frozen-weights
real-time play on fresh seeds, thinker on/off and shuffled controls, with frames
inspected. Losses, gradients and agreement with you are not learned gameplay.
"""

URL = "http://127.0.0.1:8091"
NAME = {"type": "string", "pattern": "^[A-Za-z][A-Za-z0-9_]{0,47}$"}
TEXT = {"type": "string"}
INDEX = {"type": "integer", "minimum": 0}
TOOLS = {
    "look": {"env": INDEX, "ep": INDEX, "t0": INDEX, "n": {"type": "integer", "minimum": 1, "maximum": 8}, "stride": {"type": "integer", "minimum": 1}},
    "regions": {"env": INDEX, "ep": INDEX, "tick": INDEX},
    "point": {"name": NAME, "env": INDEX, "ep": INDEX, "tick": INDEX, "region": INDEX, "fixed": {"type": "boolean"}, "reset": {"type": "boolean"}},
    "threshold": {"name": NAME, "hi": {"type": "number", "minimum": 0.3, "maximum": 0.95}},
    "label": {"skill": NAME, "env": INDEX, "ep": INDEX, "t0": INDEX, "t1": INDEX, "outcome": {"type": "string", "enum": ["success", "failure", "unknown"]}},
    "write_skill": {"name": NAME, "source": TEXT},
    "activate": {"name": NAME},
    "quarantine": {"name": NAME, "reason": TEXT},
    "write_program": {"source": TEXT},
    "note": {"text": TEXT},
    "rewrite_notes": {"text": TEXT},
    "rewrite_prompt": {"text": TEXT},
    "wait": {},
}


def schema(audit=False):
    return {"oneOf": [
        {"type": "object", "properties": {
            "thought": TEXT, "tool": {"const": name},
            "args": {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False},
        }, "required": ["thought", "tool", "args"], "additionalProperties": False}
        for name, fields in TOOLS.items() if not audit or name in ("note", "quarantine")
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
        self.views = []
        self.focus = None
        self.marked = None
        self.guard = Guard(self.path)
        self.event_id = 0
        self.calls = deque(maxlen=8)
        self.turn = True
        self.serviced, self.last_skill = {}, None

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
        for start in range(t0 // store.PART * store.PART, t1, store.PART):
            chunk = store.load(self.run, env, ep, max(t0, start), min(t1, start + store.PART))
            if chunk and len(chunk["frames"]):
                chunks.append(chunk)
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
        return content

    def event_refs(self, event):
        if "env" not in event or "ep" not in event:
            return self.recent()
        end = int(event.get("t1", int(event.get("tick", 79)) + 1))
        start = max(0, int(event.get("t0", end - 80)))
        if end <= start:
            return []
        return [(event["env"], event["ep"], int(t)) for t in np.unique(np.linspace(start, end - 1, min(8, end - start), dtype=int))]

    def context(self, event, feedback):
        self.mind.refresh()
        ledger = json.loads(read(self.path / "ledger.json") or "{}")
        table = ["skill | version | attempts | success | failure | timeout | mean_ticks | p_success_mean | pass_rate"]
        for name, row in sorted(ledger.items()):
            rate = row.get("success", 0) / max(1, row.get("attempts", 0))
            table.append(" | ".join(map(str, [name, *(row.get(k, 0) for k in ("version", "attempts", "success", "failure", "timeout", "mean_ticks", "p_success_mean")), round(rate, 4)])))
        skills = [{"name": name, "TEXT": skill.text, "version": skill.version, "reward_withdrawn": name in self.mind.suspect,
                   "pass_rate": ledger.get(name, {}).get("success", 0) / max(1, ledger.get(name, {}).get("attempts", 0))}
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
        names = list(dict.fromkeys(name for name in
                     (event.get("goal") or event.get("skill") or event.get("name"), self.last_skill) if name))[:2]
        sources = {name: {kind: read(self.path / "skills" / kind / f"{name}.py")
                         for kind in ("active", "shadow")} for name in names}
        system = "GAME BRIEF\n" + self.brief + "\n\n" + CORE + "\n\nPER-GAME GUIDANCE\n" + read(self.path / "prompt.md")
        notes = read(self.path / "notes.md")
        if len(notes) > 6000:
            notes = "[the notebook is too long and only its end is shown: use rewrite_notes to keep a short plan and the durable facts]\n" + notes[-6000:]
        parts = ["NOTEBOOK\n" + notes, "YOUR LAST AUDITS\n" + "\n".join(read(self.path / "audits.md").splitlines()[-6:]), "LEDGER\n" + "\n".join(table),
                 "ACTIVE PROGRAM\n" + read(self.path / "program.py"), "ACTIVE SKILLS\n" + json.dumps(skills),
                 "CURRENT SKILL SOURCE (active runs; shadow is the candidate being tested)\n" + json.dumps(sources),
                 "KNOWN TARGETS\n" + json.dumps(targets), "BUTTON NAMES\n" + (json.dumps(self.buttons) if self.buttons else "unknown; store has no button-name metadata"),
                 "LOAD ERRORS\n" + json.dumps(self.mind.errors),
                 "CERTIFIED PROGRESS PER EPISODE, newest window last (reached = fraction of episodes in which the skill succeeded; this is what the guard protects and what you are here to raise)\n" + json.dumps([{k: w[k] for k in ("episodes", "goal_frac", "reached")} for w in self.guard.state["windows"][-3:]]),
                 "GUARD\n" + json.dumps({"trial_running": self.guard.state["trial"] and {"edits": self.guard.state["trial"]["edits"], "episodes_seen": (self.guard.after() or {}).get("episodes", 0)}, "last_verdicts": [{k: v[k] for k in ("kind", "edits", "before", "after", "lost")} for v in self.guard.state["verdicts"][-2:]]}),
                 "YOUR LAST 8 TURNS\n" + json.dumps(history),
                 "EVENT\n" + json.dumps(event)]
        content = [{"type": "text", "text": "\n\n".join(parts)}]
        content.extend(self.images(self.views or self.event_refs(event)))
        if self.marked is not None:
            env, ep, tick = self.marked["ref"]
            content.append({"type": "text", "text": f"Numbered regions of env {env} ep {ep} tick {tick} (each outline is one visually coherent region; the number sits inside it):"})
            encoded = base64.b64encode(store.jpeg(draw_marks(self.marked["frame"], self.marked["marks"]), 90)).decode("ascii")
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encoded}"}})
        checks = {name: {k: self.checked[name]["report"].get(k) for k in ("pass", "errors", "counterexamples")} for name in names if name in self.checked}
        if checks:
            content.append({"type": "text", "text": "CURRENT CANDIDATE VALIDATION (a failed report still blocks activation after other tool calls)\n" + json.dumps(checks)})
        content.append({"type": "text", "text": "LAST TOOL RESULT\n" + json.dumps(feedback)})
        instruction = "Choose ONE tool now. Return only JSON with thought, tool and args matching the schema."
        if event["kind"] == "program_gap" and "interrupted_by" in event and not feedback:
            instruction = (f"At tick {event['cut_tick']}, the program parked {event['goal']} and started {event['interrupted_by']} without recording a parent failure. "
                           f"The check at tick {event['verdict_tick']} is diagnostic only: it records no terminal outcome and assigns no failure credit. "
                           "Recognizing or labelling a real failure does not resolve this event. If the failure predates interruption, repair and validate the parent's verifier or program timing so a live failure can fire before the switch. "
                           "If the child caused the failure, explain that evidence instead. " + instruction)
        if event["kind"] == "round":
            instruction = f"Audit skill {event['skill']}: is this the effect you asked for, or is the reward being exploited? Answer with quarantine for this skill, or note with the observed evidence and uncertainty. " + instruction
        content.append({"type": "text", "text": instruction})
        return [{"role": "system", "content": system}, {"role": "user", "content": content}]

    def ask(self, messages, audit=False):
        self.generation = None
        body = {"messages": messages, "temperature": 0.2, "max_tokens": 4096,
                "response_format": {"type": "json_schema", "json_schema": {"name": "think_action", "strict": True, "schema": schema(audit)}}}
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
                data = self.clip(row["env"], row["ep"], row["t0"], row["t1"])
                self.vision(data["frames"])
                buttons = self.button_names(data["pad"].shape[1])
                unknown_buttons |= buttons != self.buttons
                sig = resignal(self.eyes, self.targets, data["frames"], data["pad"], buttons)
                for label, value, index in [(row["outcome"], sig, slice(None)), *negatives(sig)]:
                    clips.append((label, value))
                    origins.append((row, data["tick"][index]))
            except Exception as error:
                errors.append(f"{row}: {type(error).__name__}: {error}")
        report = shadow(skill, clips)
        for case in report["clips"] + report["counterexamples"]:
            row, ticks = origins[case["index"]]
            case["source"] = {k: row[k] for k in ("env", "ep", "t0", "t1")}
            case["source"]["tick"] = int(ticks[case["tick"]])
        if report["counterexamples"]:
            case = report["counterexamples"][0]
            row, ticks = origins[case["index"]]
            context = [(row["env"], row["ep"], int(t)) for t in
                       np.unique(np.linspace(max(0, row["t0"] - 100), row["t0"] - 1, min(3, row["t0"]), dtype=int))]
            tested = [(row["env"], row["ep"], int(ticks[t])) for t in
                      np.unique(np.linspace(case["window_start"], case["tick"], min(6, case["tick"] + 1), dtype=int))]
            self.views = context + tested
            report["frames_next_turn"] = {"preceding_context": context, "tested_window": tested}
        report.setdefault("errors", []).extend(errors)
        if not labelled:
            report["errors"].append("No labelled own-play clips; an empty shadow pass cannot authorise activation")
        if before != self.stamp():
            report["errors"].append("Targets or labels changed during validation; write_skill again")
        report["pass"] = bool(report.get("pass") and not report["errors"])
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
        self.check_action(action, event["kind"] == "round")
        tool, args = action["tool"], action["args"]
        if tool == "wait":
            return {"waiting": True}
        call = json.dumps([tool, args], sort_keys=True)
        if tool != "write_skill" and call in self.calls:
            raise ValueError("You made exactly this call within your last 8 turns; its result is in YOUR LAST 8 TURNS. Repeating it changes nothing: do something else, or wait")
        self.calls.append(call)
        self.mind.refresh()
        live = set()
        for source in (read(self.path / "program.py"), read(self.path / "program.prev.py"), *(k.source for k in self.mind.skills.values())):
            try:
                live |= {node.value for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Constant) and isinstance(node.value, str)}
            except SyntaxError:
                pass
        if tool == "look":
            self.views = [(args["env"], args["ep"], args["t0"] + i * args["stride"]) for i in range(args["n"])]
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
            return {"label": args, "effect": "Exact interval withdrawn from shadow evidence; audit row retained." if args["outcome"] == "unknown" else "Shadow validation evidence only; labeling does not assign S1 reward or train its policy. Activate a verified rule to change live outcomes."}
        if tool == "write_skill":
            self.checked.pop(args["name"], None)
            self.last_skill = args["name"]
            skill = self.mind.propose(args["name"], args["source"])
            return {"name": skill.name, "version": skill.version, "shadow": self.check_skill(skill)}
        if tool == "activate":
            name = args["name"]
            checked = self.checked.get(name)
            if not checked or not checked["report"]["pass"]:
                raise SkillError("Activation requires a passing shadow report in this session; write_skill first")
            if checked["stamp"] != self.stamp() or checked["source"] != read(self.path / "skills" / "shadow" / f"{name}.py"):
                raise SkillError("Candidate, targets or labels changed; write_skill again before activation")
            self.guard.spend("activate", 6)
            self.guard.edit(f"activate {name}", self.event_id)
            self.mind.activate(name)
            self.checked.pop(name, None)
            self.mind.refresh()
            return {"active": name}
        if tool == "quarantine":
            if event["kind"] == "round" and args["name"] != event["skill"]:
                raise ValueError(f"This audit must address {event['skill']}")
            if args["name"] in self.mind.suspect:
                raise ValueError(f"{args['name']} is already quarantined: its reward is withdrawn and it runs as a goal only. Activate a validated replacement under the same name to restore its reward")
            self.guard.spend("quarantine", 2)
            self.guard.edit(f"quarantine {args['name']}: {args['reason'][:80]}", self.event_id)
            self.mind.quarantine(args["name"], args["reason"])
            self.checked.pop(args["name"], None)
            return {"quarantined": args["name"], "reason": args["reason"], "effect": "its reward, ledger and milestone are withdrawn; it keeps running as a goal WITHOUT reward so the chain after it is not cut. Write a stricter verifier under the same name with write_skill and activate it to restore its reward"}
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
            elif event["kind"] in ("idle", "unknown_target", "skill_error", "program_gap", "stall", "goal", "cut"):
                self.pending.append(event)
        verdict = self.guard.check()
        if verdict:
            self.mind.refresh()
            self.checked.clear()
            text = f"GUARD {verdict['kind'].upper()}: live edits [{'; '.join(verdict['edits'])}]. Certified progress per episode before {json.dumps(verdict['before'])} -> after {json.dumps(verdict['after'])}."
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
            if kind == "skill_error":
                return 2
            if kind == "round":
                return 3 if self.turn else 5.5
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
        self.pending = [e for e in self.pending if not (e["kind"] in ("idle", "unknown_target", "skill_error", "program_gap") and e.get("wall", 0) < edited + 30)]
        if not self.pending:
            return None
        counts = Counter(group(event) for event in self.pending)
        chosen = min(self.pending, key=lambda e: (priority(e), self.serviced.get(group(e), 0), counts[group(e)], e.get("wall", 0)))
        self.serviced[group(chosen)] = time.monotonic()
        self.pending.remove(chosen)
        self.turn = chosen["kind"] != "round"
        if chosen["kind"] == "round":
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
               "generation": getattr(self, "generation", None) if action["tool"] != "guard" else None,
               "views": self.views, "focus": self.focus, "last_skill": self.last_skill,
               "marked": self.marked and {"ref": self.marked["ref"], "marks": self.marked["marks"].tolist()},
               "args": action["args"], "result": summary}
        with (self.path / "log.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(json.dumps({"event": event["kind"], "tool": row["tool"], "result": row["result"]}, ensure_ascii=False), flush=True)

    def handle(self, event):
        self.views, feedback, self.event_id = [], {}, time.time_ns()
        self.focus = self.marked = self.last_skill = None
        for line in reversed(read(self.path / "log.jsonl").splitlines()):
            try:
                row = json.loads(line)
                result = json.loads(row["result"])
            except (ValueError, KeyError):
                continue
            if row["event"] != event:
                continue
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
        for _ in range(12):
            if (self.run / "STOP").exists():
                return
            self.poll()
            action = {"thought": "", "tool": "response_error", "args": {}}
            try:
                action = self.ask(self.context(event, feedback), event["kind"] == "round")
                feedback = self.execute(action, event)
            except (URLError, TimeoutError) as error:
                self.log(event, action, {"error": f"{type(error).__name__}: {error}; event remains pending"})
                self.pending.append(event)
                time.sleep(1)
                return
            except Exception as error:
                feedback = {"error": f"{type(error).__name__}: {error}"}
            self.log(event, action, feedback)
            rejected = rejected + 1 if action["tool"] == "write_skill" and not feedback.get("shadow", {}).get("pass") else 0
            if rejected >= 3 or ("error" not in feedback and (action["tool"] == "wait" or event["kind"] == "round")):
                return
        if event["kind"] == "round":
            self.pending.append(event)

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
