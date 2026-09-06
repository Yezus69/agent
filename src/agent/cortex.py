"""The cortex: the slow mind that labels, ranks and hypothesises; it never acts.

A local VLM (Gemma-4-26B via llama-server, OpenAI-compatible) is called at
most once every ``min_interval_s`` seconds on the second GPU. Everything it
says is a LABEL or a PREFERENCE that the mechanical arbiter reads next step:
it never presses a button and never produces a reward (the previous stacks
showed that a 2-5 s model cannot do motor control and that coach-written
rewards over telemetry Goodhart). Its four jobs, each one chat call with
images and one fenced-json reply parsed by ``llm.extract_tool_call``:

* ``label_event``          an event filmstrip -> name, kind, valence, objective flag
* ``rank_frontiers``       a contact sheet of frontier nodes -> up to 3 picks
* ``propose_experiment``   at a node, which buttons to babble toward and for how long
* ``notebook_update``      rewrite the short markdown notebook of beliefs

Every pick is scored: the arbiter reports how many new nodes each pick
yielded, a fruitless pick loses its bonus after 3 visits, and the cortex's
weight halves when its last picks under-perform the mechanical frontier
(v4 coaches mined a courtyard for hours because nobody checked). Nothing
here reads telemetry or savestates: the inputs are frames, thumbnails and
graph statistics the caller already has from pixels.

Prompts are module constants so they can be reviewed in one place.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from agent.llm import extract_tool_call

EVENT_KINDS = ("progress", "setback", "neutral", "objective", "death", "scene_change", "dialog")
VALENCES = (-1.0, -0.5, 0.0, 0.5, 1.0)
NOTEBOOK_SECTIONS = ("Game", "Controls", "Map", "Objectives", "Lessons")
MAX_PICKS = 3
MAX_EXPERIMENT_STEPS = 60

# ----------------------------------------------------------------------------- prompts
# Every user prompt starts with "JOB: <name>" so the MockLLM (and a reviewer reading
# the transcript) can tell the jobs apart. Nothing below names a game, a route or a
# button sequence: the cortex is told what it is looking at and what shape to answer in.

SYSTEM_PROMPT = """You are the slow, careful mind of an agent that is learning an unfamiliar 3D game from the screen alone.
You never control the character. You look at frames and answer questions with ONE fenced json block, exactly:
```json
{"tool": "<job name>", "args": {...}}
```
Be literal about what the pixels show. When unsure, say so in the evidence field and choose the neutral option."""

LABEL_PROMPT = """JOB: label_event
The agent's fast mind detected an event. Image 1 is a filmstrip: the top row is the frames BEFORE the event (left to
right in time), the bottom row the frames AFTER. Image 2, if present, is a crop of the screen region that changed
(part of the heads-up display). Context from the fast mind: {context}

Name what happened and judge it. Reply with:
```json
{{"tool": "label_event", "args": {{
  "name": "<a few words naming the event, e.g. what counter or scene changed>",
  "kind": "<one of: progress, setback, neutral, objective, death, scene_change, dialog>",
  "valence": <one of -1, -0.5, 0, 0.5, 1: how good this is for making progress in the game>,
  "objective": <true only if this looks like the game's main goal being achieved or advanced>,
  "evidence": "<one sentence pointing at what in the images supports your judgement>"
}}}}
```
Rules: a non-zero valence needs concrete visual evidence. A loading screen, a fade or a new area is scene_change.
A text box or a frozen picture with writing is dialog. Losing a life, restarting at the start, or a game-over screen
is death (valence -1). A counter going up that the game clearly rewards is progress (0.5) or objective (1)."""

LABEL_SHORT = """JOB: label_event
Filmstrip: top row before, bottom row after. Context: {context}
Reply with ONLY this fenced json block, no prose:
```json
{{"tool": "label_event", "args": {{"name": "...", "kind": "progress|setback|neutral|objective|death|scene_change|dialog", "valence": 0, "objective": false, "evidence": "..."}}}}
```"""

RANK_PROMPT = """JOB: rank_frontiers
The agent keeps a map of places it has seen. The image is a contact sheet of places at the edge of the map (frontier
nodes); each tile is labelled with its node id (#id). For each node the fast mind knows:
{listing}
(hops = distance from the current area's entry in the map; visits = how often the agent babbled there;
danger = fraction of visits that ended badly.)
Goal hint from the arbiter: {goal_hint}
{notebook}
Which up to {k} tiles most likely lead ONWARD - toward somewhere new, upward, through an opening, toward something
that looks like a goal - rather than back into explored ground or into danger? Prefer places that show a way to
continue. Also name the tiles where exploring is WASTED: open water, a void, sky, a blank wall, featureless ground
the agent cannot progress through (the map will avoid places that look like them). Reply with:
```json
{{"tool": "rank_frontiers", "args": {{"picks": [<node id>, <node id>, <node id>], "wasted": [<node id>, ...], "hypothesis": "<one sentence: what you think lies beyond and why>"}}}}
```
Use only node ids from the tiles, best first."""

RANK_SHORT = """JOB: rank_frontiers
Contact sheet of frontier places, each tile labelled #id. Candidates:
{listing}
Goal hint: {goal_hint}
Reply with ONLY this fenced json block, picking up to {k} node ids that lead onward and naming the tiles where exploring
is wasted (water, void, sky, walls):
```json
{{"tool": "rank_frontiers", "args": {{"picks": [<node id>], "wasted": [<node id>], "hypothesis": "..."}}}}
```"""

EXPERIMENT_PROMPT = """JOB: propose_experiment
The agent is standing at map node #{node}; the image is what it sees there. The controller has these input heads:
{heads}. The fast mind will babble (random inputs) here for a short while; you may bias which heads it favours,
for example to press a button when facing a large object, or to hold a direction toward an opening.
Recent events near here: {recent_events}
Notes: {notes}
{notebook}
Propose one short experiment. Reply with:
```json
{{"tool": "propose_experiment", "args": {{
  "node": {node},
  "button_bias": {{"<head name>": <probability 0..1 of pressing/using that head each decision>}},
  "steps": <number of decisions to babble, at most {max_steps}>,
  "why": "<one sentence: what you expect to learn or trigger>"
}}}}
```
Only use head names from the list. Leave out heads you have no opinion about."""

EXPERIMENT_SHORT = """JOB: propose_experiment
At node #{node} (image attached). Heads: {heads}. Recent events: {recent_events}
Reply with ONLY this fenced json block:
```json
{{"tool": "propose_experiment", "args": {{"node": {node}, "button_bias": {{"<head>": 0.5}}, "steps": 40, "why": "..."}}}}
```"""

NOTEBOOK_PROMPT = """JOB: notebook_update
You keep a short markdown notebook of what the agent believes about the game. Rewrite it from the current notebook
and the new structured summary below. Keep each section under 12 lines, keep facts that still hold, drop ones the
summary contradicts, and write only what the evidence supports (counts, events, what the controls were seen to do).
Sections: Game (what kind of game and what the screen shows), Controls (what each input does, from the summary's
control statistics), Map (areas known and how they connect), Objectives (what seems to count as progress and where
it was seen), Lessons (what failed and what to avoid).

CURRENT NOTEBOOK:
{notebook}

NEW SUMMARY:
{summary}

Reply with:
```json
{{"tool": "notebook_update", "args": {{"Game": "<markdown>", "Controls": "<markdown>", "Map": "<markdown>", "Objectives": "<markdown>", "Lessons": "<markdown>"}}}}
```"""

NOTEBOOK_SHORT = """JOB: notebook_update
Rewrite the notebook sections from this summary (short plain text per section, facts only):
{summary}
Reply with ONLY this fenced json block:
```json
{{"tool": "notebook_update", "args": {{"Game": "...", "Controls": "...", "Map": "...", "Objectives": "...", "Lessons": "..."}}}}
```"""


# ----------------------------------------------------------------------------- images
def _font(size: int):
    from PIL import ImageFont
    try:
        return ImageFont.load_default(size=size)
    except TypeError:                       # older Pillow: fixed-size bitmap font
        return ImageFont.load_default()


def _upscale(frame: np.ndarray, factor: int):
    """Nearest-neighbour upscale: the VLM sees 160x90 frames far better at x3,
    and nearest keeps the pixels honest (no invented detail)."""
    from PIL import Image
    im = Image.fromarray(np.ascontiguousarray(np.asarray(frame, dtype=np.uint8)))
    if im.mode != "RGB":
        im = im.convert("RGB")
    return im.resize((im.width * factor, im.height * factor), Image.NEAREST)


def filmstrip(before: Sequence[np.ndarray], after: Sequence[np.ndarray], *, factor: int = 3, gutter: int = 6):
    """One image: the BEFORE frames in a row above the AFTER frames, labelled,
    so the model sees the whole event in a single glance."""
    from PIL import Image, ImageDraw
    rows = [("BEFORE", [_upscale(f, factor) for f in before]), ("AFTER", [_upscale(f, factor) for f in after])]
    rows = [(lab, ims) for lab, ims in rows if ims]
    if not rows:
        raise ValueError("filmstrip needs at least one frame")
    label_w = 90
    tile_w = max(im.width for _, ims in rows for im in ims)
    tile_h = max(im.height for _, ims in rows for im in ims)
    n_cols = max(len(ims) for _, ims in rows)
    W = label_w + n_cols * (tile_w + gutter) + gutter
    H = len(rows) * (tile_h + gutter) + gutter
    sheet = Image.new("RGB", (W, H), (24, 24, 24))
    draw = ImageDraw.Draw(sheet)
    font = _font(22)
    for r, (lab, ims) in enumerate(rows):
        y = gutter + r * (tile_h + gutter)
        draw.text((8, y + tile_h // 2 - 12), lab, fill=(240, 240, 240), font=font)
        for c, im in enumerate(ims):
            sheet.paste(im, (label_w + gutter + c * (tile_w + gutter), y))
    return sheet


def contact_sheet(tiles: Sequence[tuple[int, np.ndarray]], *, factor: int = 3, cols: int = 4, gutter: int = 8):
    """Numbered thumbnails on a grid. The node id is drawn on each tile so the
    model's picks are unambiguous (ids, not positions)."""
    from PIL import Image, ImageDraw
    if not tiles:
        raise ValueError("contact sheet needs at least one tile")
    ims = [(nid, _upscale(t, factor)) for nid, t in tiles]
    tile_w = max(im.width for _, im in ims)
    tile_h = max(im.height for _, im in ims)
    cols = max(1, min(cols, len(ims)))
    rows = (len(ims) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * (tile_w + gutter) + gutter, rows * (tile_h + gutter) + gutter), (24, 24, 24))
    draw = ImageDraw.Draw(sheet)
    font = _font(26)
    for i, (nid, im) in enumerate(ims):
        x = gutter + (i % cols) * (tile_w + gutter)
        y = gutter + (i // cols) * (tile_h + gutter)
        sheet.paste(im, (x, y))
        text = f"#{nid}"
        tw = int(draw.textlength(text, font=font)) + 10
        draw.rectangle((x, y, x + tw, y + 32), fill=(0, 0, 0))
        draw.text((x + 5, y + 2), text, fill=(255, 230, 80), font=font)
    return sheet


def _safe_name(key: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(key))[:80]


# ----------------------------------------------------------------------------- the cortex
class Cortex:
    """Synchronous jobs plus ``run_pending`` for a queue. A job called sooner than
    ``min_interval_s`` after the last model call returns None without calling the
    model; the caller keeps it queued. Cache hits (an event key already labelled)
    are free and never rate limited."""

    WEIGHT_FLOOR = 0.125
    WEIGHT_CAP = 1.0
    FRUITLESS_VISITS = 3           # a pick with 0 new nodes after this many visits loses its bonus
    SCORE_WINDOW = 10              # picks per weight decision
    SCORE_STRIDE = 5               # new resolved picks needed before the weight is judged again

    def __init__(self, llm, out_dir: str | Path, *, log=print, min_interval_s: float = 20.0,
                 heads: Sequence[str] | None = None, clock: Callable[[], float] | None = None) -> None:
        self.llm = llm
        self.out = Path(out_dir)
        (self.out / "sheets").mkdir(parents=True, exist_ok=True)
        self.log = log or (lambda *_: None)
        self.min_interval_s = float(min_interval_s)
        self.heads = tuple(heads) if heads is not None else None
        self.clock = clock or time.monotonic
        self._last_call = -1e18
        self.calls = 0
        self.failures = 0
        self.rate_limited = 0
        self.labels_path = self.out / "labels.json"
        self.picks_path = self.out / "picks.json"
        self.notebook_path = self.out / "notebook.md"
        self.transcript_path = self.out / "transcript.jsonl"
        self.labels: dict[str, dict] = json.loads(self.labels_path.read_text(encoding="utf-8")) \
            if self.labels_path.exists() else {}
        self.picks: list[dict] = []
        self.weight = 1.0
        self._scored_n = 0             # resolved picks counted at the last weight decision
        self._sheet_n = 0
        if self.picks_path.exists():
            d = json.loads(self.picks_path.read_text(encoding="utf-8"))
            self.picks = list(d.get("picks", []))
            self.weight = float(d.get("weight", 1.0))
            self._scored_n = int(d.get("scored_n", 0))
            self._sheet_n = int(d.get("sheet_n", 0))
        if not self.notebook_path.exists():
            self.notebook_path.write_text("".join(f"## {s}\n\n" for s in NOTEBOOK_SECTIONS), encoding="utf-8")

    # ------------------------------------------------------------------ rate limit + queue
    def ready(self) -> bool:
        return self.clock() - self._last_call >= self.min_interval_s

    def seconds_until_ready(self) -> float:
        return max(0.0, self.min_interval_s - (self.clock() - self._last_call))

    def run_pending(self, pending: list) -> int:
        """Drain ``pending`` (a list of (job name, args, callback)) front to back
        while the interval allows; returns how many jobs ran. ``args`` is a dict
        of keyword arguments (or a tuple of positionals); ``callback(result)``
        is called with the job's return value (None on failure). With a 20 s
        interval this runs at most one model job per call; cached labels do not
        consume the interval so several of those can drain at once."""
        ran = 0
        while pending and (self.ready() or self._is_free(*pending[0][:2])):
            name, args, cb = pending.pop(0)
            fn = getattr(self, name)
            res = fn(**args) if isinstance(args, dict) else fn(*args)
            if cb is not None:
                cb(res)
            ran += 1
        return ran

    def _is_free(self, name: str, args) -> bool:
        """A queued job that will not call the model (a cached label)."""
        if name != "label_event":
            return False
        key = args.get("key") if isinstance(args, dict) else (args[0] if args else None)
        return str(key) in self.labels

    # ------------------------------------------------------------------ one model call
    def _ask(self, job: str, prompt: str, short_prompt: str, images: list, validate) -> dict | None:
        """One job = one chat call, retried once with a shorter prompt when the reply
        has no usable tool call. Any exception (server down, timeout) is logged and
        returns None: the cortex must never take the fast loop down with it."""
        if not self.ready():
            self.rate_limited += 1
            return None
        self._last_call = self.clock()
        self.calls += 1
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        for attempt, text in enumerate((prompt, short_prompt)):
            # a model that thinks by default can spend the whole budget thinking and return nothing;
            # the retry asks it not to think (faster, a little less careful)
            extra = {"chat_template_kwargs": {"enable_thinking": False}} if attempt == 1 else None
            try:
                reply = self.llm.chat(messages + [{"role": "user", "content": text}], images, extra=extra)
            except Exception as e:  # noqa: BLE001
                self.log(f"cortex: {job} call failed: {e}")
                self._transcript(job, attempt, text, f"<error: {e}>", None)
                self.failures += 1
                return None
            call = extract_tool_call(reply)
            out = None
            if isinstance(call, dict) and isinstance(call.get("args"), dict):
                if call.get("tool") != job:
                    self.log(f"cortex: {job} reply named tool {call.get('tool')!r}; validating its args anyway")
                out = validate(call["args"])
            self._transcript(job, attempt, text, reply, out)
            if out is not None:
                return out
            self.log(f"cortex: {job} reply unusable (attempt {attempt + 1}): {reply[:160]!r}")
        self.failures += 1
        return None

    def _transcript(self, job: str, attempt: int, prompt: str, reply: str, parsed) -> None:
        rec = {"t": time.time(), "job": job, "attempt": attempt, "prompt": prompt, "reply": reply, "parsed": parsed}
        with open(self.transcript_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

    def _notebook_context(self, limit: int = 1500) -> str:
        """Objectives and Lessons, trimmed, so ranking and experiments remember
        what has already been learned; empty when the notebook is still blank."""
        secs = self.notebook_sections()
        text = "".join(f"{s}: {secs[s].strip()}\n" for s in ("Objectives", "Lessons") if secs.get(s, "").strip())
        return ("Notebook so far:\n" + text[:limit]) if text else ""

    # ------------------------------------------------------------------ job a: label an event
    def label_event(self, key: str, before: list, after: list, hud_crop: np.ndarray | None, context: str) -> dict | None:
        """Label one event key once; later events with the same key inherit the
        label from labels.json without a model call."""
        key = str(key)
        if key in self.labels:
            return self.labels[key]
        strip = filmstrip(before, after)
        strip_path = self.out / "sheets" / f"event_{_safe_name(key)}.png"
        strip.save(strip_path)
        images: list = [np.asarray(strip)]
        if hud_crop is not None and np.asarray(hud_crop).size:
            images.append(np.asarray(_upscale(hud_crop, 4)))
        ctx = str(context or "")[:600]
        label = self._ask("label_event", LABEL_PROMPT.format(context=ctx), LABEL_SHORT.format(context=ctx), images,
                          self._validate_label)
        if label is not None:
            label["key"] = key
            label["sheet"] = str(strip_path)
            self.labels[key] = label
            self.labels_path.write_text(json.dumps(self.labels, indent=1), encoding="utf-8")
        return label

    @staticmethod
    def _validate_label(args: dict) -> dict | None:
        name = str(args.get("name", "")).strip()
        if not name:
            return None
        kind = str(args.get("kind", "neutral")).strip().lower().replace(" ", "_")
        if kind not in EVENT_KINDS:
            kind = "neutral"
        try:
            v = float(args.get("valence", 0.0))
        except (TypeError, ValueError):
            v = 0.0
        valence = min(VALENCES, key=lambda x: abs(x - v))       # snap to the five allowed values
        evidence = str(args.get("evidence", "")).strip()
        if valence != 0.0 and not evidence:
            # A valence without stated evidence is a guess; the arbiter must not act on it.
            valence = 0.0
            evidence = "(valence withheld: no evidence given)"
        obj = args.get("objective", False)
        objective = obj if isinstance(obj, bool) else str(obj).strip().lower() in ("true", "yes", "1")
        return {"name": name[:80], "kind": kind, "valence": valence, "objective": bool(objective), "evidence": evidence[:300]}

    # ------------------------------------------------------------------ job b: rank frontiers
    def rank_frontiers(self, cands: list[dict], goal_hint: str) -> dict | None:
        """cands: [{node, thumb, hops, visits, danger, context}]. Returns
        {picks: [node ids, best first, <= 3], hypothesis} and records each pick
        for scoring; picks that are not candidate ids are dropped."""
        if not cands:
            return None
        ids = [int(c["node"]) for c in cands]
        sheet = contact_sheet([(int(c["node"]), c["thumb"]) for c in cands])
        self._sheet_n += 1
        sheet_path = self.out / "sheets" / f"frontiers_{self._sheet_n:05d}.png"
        sheet.save(sheet_path)
        listing = "\n".join(
            f"#{int(c['node'])} hops={int(c.get('hops', 0))} visits={int(c.get('visits', 0))} "
            f"danger={float(c.get('danger', 0.0)):.2f} :: {str(c.get('context', ''))[:120]}" for c in cands)
        k = min(MAX_PICKS, len(cands))
        hint = str(goal_hint or "none")[:300]
        out = self._ask("rank_frontiers",
                        RANK_PROMPT.format(listing=listing, goal_hint=hint, k=k, notebook=self._notebook_context()),
                        RANK_SHORT.format(listing=listing, goal_hint=hint, k=k),
                        [np.asarray(sheet)], lambda a: self._validate_picks(a, ids))
        if out is not None:
            out["sheet"] = str(sheet_path)
            t = time.time()
            for n in out["picks"]:
                self.picks.append({"id": len(self.picks), "node": int(n), "t": t, "visits": 0, "new_nodes": 0,
                                   "bonus": True, "sheet": self._sheet_n})
            self._save_picks()
        return out

    @staticmethod
    def _validate_picks(args: dict, ids: list[int]) -> dict | None:
        raw = args.get("picks", [])
        if not isinstance(raw, (list, tuple)):
            raw = [raw]
        picks: list[int] = []
        for p in raw:
            try:
                n = int(str(p).lstrip("#"))
            except (TypeError, ValueError):
                continue
            if n in ids and n not in picks:
                picks.append(n)
        if not picks:
            return None
        wasted: list[int] = []
        raw_w = args.get("wasted", [])
        if not isinstance(raw_w, (list, tuple)):
            raw_w = [raw_w]
        for p in raw_w:
            try:
                n = int(str(p).lstrip("#"))
            except (TypeError, ValueError):
                continue
            if n in ids and n not in picks and n not in wasted:
                wasted.append(n)
        return {"picks": picks[:MAX_PICKS], "wasted": wasted, "hypothesis": str(args.get("hypothesis", "")).strip()[:300]}

    # ------------------------------------------------------------------ job c: an experiment
    def propose_experiment(self, node: int, thumb: np.ndarray, recent_events: str, notes: str, *,
                           heads: Sequence[str] | None = None) -> dict | None:
        """{node, button_bias: {head: prob}, steps <= 60, why} or None. ``heads``
        are the game's ActionSpace head names (constructor default, or per call)."""
        names = tuple(heads) if heads is not None else self.heads
        if not names:
            raise ValueError("propose_experiment needs the action heads' names (Cortex(heads=...) or heads=...)")
        node = int(node)
        img = np.asarray(_upscale(thumb, 3))
        ev = str(recent_events or "none")[:600]
        nt = str(notes or "none")[:600]
        heads_txt = ", ".join(names)
        out = self._ask("propose_experiment",
                        EXPERIMENT_PROMPT.format(node=node, heads=heads_txt, recent_events=ev, notes=nt,
                                                 max_steps=MAX_EXPERIMENT_STEPS, notebook=self._notebook_context()),
                        EXPERIMENT_SHORT.format(node=node, heads=heads_txt, recent_events=ev),
                        [img], lambda a: self._validate_experiment(a, names))
        if out is not None:
            out["node"] = node          # the experiment is where the agent stands, whatever the model wrote
        return out

    @staticmethod
    def _validate_experiment(args: dict, names: Sequence[str]) -> dict | None:
        bias_in = args.get("button_bias", {})
        if not isinstance(bias_in, dict):
            return None
        bias: dict[str, float] = {}
        for k, v in bias_in.items():
            if k not in names:
                continue
            try:
                bias[str(k)] = float(min(1.0, max(0.0, float(v))))
            except (TypeError, ValueError):
                continue
        if not bias:
            return None
        try:
            steps = int(args.get("steps", 40))
        except (TypeError, ValueError):
            steps = 40
        steps = int(min(MAX_EXPERIMENT_STEPS, max(1, steps)))
        return {"button_bias": bias, "steps": steps, "why": str(args.get("why", "")).strip()[:300]}

    # ------------------------------------------------------------------ job d: the notebook
    def notebook(self) -> str:
        return self.notebook_path.read_text(encoding="utf-8")

    def notebook_sections(self) -> dict[str, str]:
        out: dict[str, str] = {}
        cur = None
        for line in self.notebook().splitlines():
            m = re.match(r"^## (\w+)\s*$", line)
            if m:
                cur = m.group(1)
                out[cur] = ""
            elif cur is not None:
                out[cur] += line + "\n"
        return out

    def notebook_update(self, summary: str) -> str | None:
        """Rewrite the notebook from a structured summary. The model returns one
        string per section (short strings survive local models' JSON far better
        than one long markdown blob); sections it omits keep their old text.
        Returns the new notebook text, or None when the model gave nothing usable."""
        current = self.notebook()[:4000]
        summ = str(summary or "")[:4000]
        out = self._ask("notebook_update", NOTEBOOK_PROMPT.format(notebook=current, summary=summ),
                        NOTEBOOK_SHORT.format(summary=summ[:2000]), [], self._validate_notebook)
        if out is None:
            return None
        secs = self.notebook_sections()
        secs.update(out)
        order = list(NOTEBOOK_SECTIONS) + [s for s in secs if s not in NOTEBOOK_SECTIONS]
        text = "".join(f"## {s}\n{secs.get(s, '').strip()}\n\n" for s in order)
        self.notebook_path.write_text(text, encoding="utf-8")
        return text

    @staticmethod
    def _validate_notebook(args: dict) -> dict | None:
        out = {s: str(args[s]).strip()[:2000] for s in NOTEBOOK_SECTIONS if isinstance(args.get(s), str)}
        return out or None

    # ------------------------------------------------------------------ scoring the cortex
    def report_pick(self, node: int, new_nodes: int) -> None:
        """The arbiter reports one visit to a picked frontier and how many new
        nodes the visit minted. Three fruitless visits and the pick's bonus is gone."""
        node = int(node)
        for p in reversed(self.picks):
            if p["node"] == node:
                p["visits"] += 1
                p["new_nodes"] += int(new_nodes)
                if p["visits"] >= self.FRUITLESS_VISITS and p["new_nodes"] == 0:
                    p["bonus"] = False
                break
        self._save_picks()

    def pick_bonus(self, node: int) -> float:
        """The frontier bonus the arbiter adds for this node: the cortex weight
        while the latest pick of the node still has its bonus, else 0."""
        node = int(node)
        for p in reversed(self.picks):
            if p["node"] == node:
                return self.weight if p["bonus"] else 0.0
        return 0.0

    def active_picks(self) -> list[int]:
        seen: set[int] = set()
        out: list[int] = []
        for p in reversed(self.picks):
            if p["node"] in seen:
                continue
            seen.add(p["node"])
            if p["bonus"]:
                out.append(p["node"])
        return out[::-1]

    def pick_yield(self, window: int = SCORE_WINDOW) -> float | None:
        """Mean new nodes per visit over the last ``window`` visited picks; None
        until that many picks have been followed up."""
        resolved = [p for p in self.picks if p["visits"] > 0][-window:]
        if len(resolved) < window:
            return None
        return float(np.mean([p["new_nodes"] / p["visits"] for p in resolved]))

    def update_weight(self, baseline_yield: float) -> float:
        """Judge the cortex against the mechanical frontier: ``baseline_yield`` is
        the arbiter's new-nodes-per-visit for its own (unpicked) frontier visits.
        Below it the weight halves (floor 0.125); above it the weight recovers x1.5
        (cap 1.0). Judged again only after SCORE_STRIDE further picks have been
        followed up, so one bad window is not halved ten times."""
        resolved = [p for p in self.picks if p["visits"] > 0]
        if len(resolved) < self.SCORE_WINDOW or len(resolved) - self._scored_n < \
                (self.SCORE_STRIDE if self._scored_n else self.SCORE_WINDOW):
            return self.weight
        y = self.pick_yield()
        self._scored_n = len(resolved)
        if y < baseline_yield:
            self.weight = max(self.WEIGHT_FLOOR, self.weight / 2)
        elif y > baseline_yield:
            self.weight = min(self.WEIGHT_CAP, self.weight * 1.5)
        self.log(f"cortex: pick yield {y:.2f} vs baseline {baseline_yield:.2f} -> weight {self.weight:.3f}")
        self._save_picks()
        return self.weight

    def _save_picks(self) -> None:
        self.picks_path.write_text(json.dumps({"weight": self.weight, "scored_n": self._scored_n,
                                               "sheet_n": self._sheet_n, "picks": self.picks}), encoding="utf-8")


# ----------------------------------------------------------------------------- mock
class MockLLM:
    """Scripted stand-in for ``llm.LLM`` so the cortex runs offline in tests. The
    job is read from the "JOB: <name>" line of the last user message. ``replies``
    maps a job name to a string, a list of strings (consumed in order, the last
    one repeated) or a callable(prompt_text) -> string. Without a script each job
    gets a valid default; rank_frontiers picks the candidate whose context
    mentions 'door' or 'up', else the first."""

    def __init__(self, replies: dict | None = None) -> None:
        self.replies = dict(replies or {})
        self.calls: list[dict] = []
        self.calls_by_job: dict[str, int] = {}

    @staticmethod
    def _text(msg: dict) -> str:
        c = msg.get("content", "")
        if isinstance(c, list):
            return "\n".join(p.get("text", "") for p in c if p.get("type") == "text")
        return str(c)

    def chat(self, messages: list[dict], images: list | None = None, **_) -> str:
        text = self._text(messages[-1])
        m = re.match(r"JOB:\s*(\w+)", text)
        job = m.group(1) if m else "unknown"
        self.calls.append({"job": job, "prompt": text, "n_images": len(images or [])})
        self.calls_by_job[job] = self.calls_by_job.get(job, 0) + 1
        scripted = self.replies.get(job)
        if callable(scripted):
            return scripted(text)
        if isinstance(scripted, list):
            reply = scripted.pop(0) if len(scripted) > 1 else scripted[0]
            return reply
        if isinstance(scripted, str):
            return scripted
        return self._default(job, text)

    @staticmethod
    def _fenced(tool: str, args: dict) -> str:
        return f"Looking at the images, here is my judgement.\n```json\n{json.dumps({'tool': tool, 'args': args})}\n```"

    def _default(self, job: str, text: str) -> str:
        if job == "label_event":
            return self._fenced(job, {"name": "counter went up", "kind": "progress", "valence": 0.5, "objective": False,
                                      "evidence": "the digit in the crop changed"})
        if job == "rank_frontiers":
            cands = re.findall(r"^#(\d+) .*?:: (.*)$", text, re.MULTILINE)
            pick = next((int(n) for n, ctx in cands if "door" in ctx.lower() or "up" in ctx.lower()),
                        int(cands[0][0]) if cands else 0)
            return self._fenced(job, {"picks": [pick], "hypothesis": "that tile shows a way onward"})
        if job == "propose_experiment":
            m = re.search(r"node #(\d+)", text)
            heads = re.search(r"[Hh]eads:?\s*(.*?)\.", text)
            names = [h.strip() for h in heads.group(1).split(",")] if heads else ["A"]
            bias = {names[-1]: 0.5}
            return self._fenced(job, {"node": int(m.group(1)) if m else 0, "button_bias": bias, "steps": 40,
                                      "why": "see what that button does here"})
        if job == "notebook_update":
            m = re.search(r"NEW SUMMARY:\n(.*?)\n\nReply", text, re.DOTALL) or re.search(r"summary[^:]*:\n(.*?)\nReply", text, re.DOTALL)
            summ = (m.group(1) if m else text).strip()[:400]
            return self._fenced(job, {"Game": "a 3D game seen from behind the character", "Controls": "unknown so far",
                                      "Map": "one area", "Objectives": "none seen", "Lessons": summ})
        return "I do not know this job."


__all__ = ["Cortex", "MockLLM", "EVENT_KINDS", "VALENCES", "NOTEBOOK_SECTIONS", "filmstrip", "contact_sheet"]
