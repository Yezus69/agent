"""The coach: a local LLM/VLM that runs the agent's learning loop with tools.

It looks at the game, explores the archive, defines practices as code,
launches them, reads curves and clips, evaluates skills, keeps a notebook
and a skill library. It never touches the pad at 10 Hz - the body does.
Everything it decides is written down so a human can read the run.
"""

from __future__ import annotations

import json
import re
import time
import traceback
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from agent.archive import Archive
from agent.body import Body
from agent.explore import Explorer
from agent.llm import LLM, extract_tool_call
from agent.ppo import PPO, PPOConfig
from agent.practice import Practice, PracticeSpec, ladder_from_cells, stalled_minutes
from agent.programs import TEMPLATE_HISTORY, TEMPLATE_PROGRESS, ProgramError, Programs

SYSTEM_PROMPT = """You are the MIND of an agent learning to play a video game from its own experience, on its own computer.
You do not press buttons. A small neural network (the BODY) acts at 10-20 Hz from pixels only; it learns by
practice (PPO) from archived starts. You direct the practice: what to learn, from where, with which reward, and you
judge whether it worked. The game's measurements (see MEASURE below: scene, place, progress counters, death) go to
YOU and to the reward programs you write, never to the body.

Rules you must follow:
- No external gameplay data: no walkthroughs, no human recordings. Your general knowledge of games is fine.
- Never try to script a route or a button sequence. Competence comes from practice; you define WHAT, not HOW.
- Every state we start from must be one the agent reached itself (the archive guarantees this).
- Be empirical: numbers and clips over hopes. If a practice stalls, change the program, ladder, or horizon.
- Write important facts, plans, and lessons to the notebook. Future turns only see the notebook and the last few results.

How learning works here:
1. explore: Go-Explore. The archive holds savestates of every distinct place reached (cells). Exploring branches from
   archived cells with random pad babble and mints new cells; entering a new scene mints a 'first' cell. Random
   babble is blind: when a scene has been mapped but the way onward (a door, a painting, a pipe, a climb) has not
   been found, use survey to LOOK at frontier cells and then explore near_cell the ones that show the way onward.
2. define_practice: pick a goal cell (e.g. the first cell of a new scene, or a high place). The ladder is a list of
   archived cells from far (hard) to near (easy) the goal, built from the archive chain root->goal. Pass program=null
   to use the reference program below, or write your own with the same three functions. Measures are dicts with
   the keys listed under MEASURE below. Use the helpers pos(m) (a tuple of the game's place coordinates, or a
   one-element place code when the game has none), dist(a,b), at_goal(m, goal) (within 250 units, or the same place
   label when places are labels), PROGRESS (the progress counter names; the reference success requires the goal's counters), SCENE (the scene field name), scene_name(id),
   progress_along(points, pos, last_index), code_progress(codes, code, last_index), math, np.
   ctx has: step, start, goal, chain (list of measures root->goal), state (a scratch dict that persists within an
   episode), frame_change. Keep rewards dense but small; success ends the episode with +success_bonus. Put a long
   program in a separate ```python fenced block and set "program": "python" in the json; it will be attached.
   Reference program (this is what program=null uses):
```python
""" + TEMPLATE_PROGRESS.strip() + """
```
3. run_practice: reverse curriculum starts at the easiest rung and promotes when the success rate clears 0.7.
   Read stage_rates (per rung success), entropy (ent), and the clips (8-frame strips of recent episodes).
4. evaluate: measure a skill from a given rung without learning. Stage 0 is the full skill.
5. play: chain skills from the root to see how far the body gets on its own.

Default policy (deviate only with a reason you write down):
- A newly discovered scene gets a skill: when a scene has a first cell and no skill targets it yet, define_practice
  the way INTO it (goal = its first cell) and run it. That is about reaching it, not about where objectives are.
- Objectives (progress counters) are found by height and frontier, not by recency: SUGGESTED NEXT names the scene and
  the explore call (a height band on the tallest scene, or the least explored scene while it still yields). Follow it
  rather than returning to the newest or smallest scene; a scene that has been surveyed twice without showing a way
  onward is not where the next objective is.
- A progress counter going up (a star collected, a boss held, a counter your detector reads) is an OBJECTIVE. When
  the archive holds a cell where one first increased and no skill targets it, define_practice the way to that cell
  (the ladder runs through whatever the agent did to get there). To find objectives inside a course, explore it with
  prefer high or frontier and survey what the frontier shows.
- A flag objective (a counter that only goes 0/1, like holding something) is usually a step of a longer act; once
  the skill to reach it is learned, write a program that pays each rise of the flag inside an episode (count them in
  ctx['state']) and succeeds when a higher counter rises (stars, score), from that skill's handover states.
- Give a practice real time: run_practice 20-40 minutes per check-in, then read stage_rates. Promote your attention
  only when the full skill (stage 0) is learned or the curve is flat across two check-ins.
- After a skill reaches stage 0, evaluate it, play it from the root, write the result in the notebook, and move on
  to the next scene or objective (stars, high places, doors).
- Until an objective exists in the archive, alternate: one practice check-in, then one exploration of the newest
  scene for objectives (prefer high, then frontier). Finishing every scene entry first does not scale to a large game;
  objectives decide which scenes matter. Once an objective cell exists, its practice comes first.

Reply format: first a few sentences of reasoning (what you see, what you conclude, why this action), then EXACTLY ONE
tool call as a fenced json block:
```json
{"tool": "<name>", "args": {...}}
```
"""

TOOLS_DOC = """Tools:
- look(n:int=4): screenshots + telemetry of the live instances right now.
- archive_summary(): cells per scene, firsts, extremes; thumbnails of the first cell of each scene.
- survey(k:int=12, level:int|null, y_min:number|null): labelled thumbnails of spread-out frontier cells. Look for doors, entrances, paths, objectives; then explore near the promising ones.
- show_cells(ids:[int]): thumbnails and measures of specific cells.
- chain(cell:int): the archive chain root->cell (ids, scenes, positions, depth).
- explore(minutes:number, focus:{"levels":{"<scene id>":weight}, "prefer":"none|high|far|new|frontier", "near_cell":int, "near":[x,y,z], "near_level":int, "exclude_levels":[int], "y_min":number, "y_max":number}|null). JSON: every key is a quoted string, including scene ids: run discovery. "frontier" favours cells with few explored neighbours (the boundary of the known world); near_cell concentrates starts around one cell; y_min/y_max exclude cells outside a height band (e.g. water).
- define_practice(name:str, goal_cell:int, program:str|null, rungs:int=8, horizon:int=300, curriculum:"reverse|uniform|fixed", success_bonus:number=10, notes:str, start_skill:str|null, start_cell:int|null): compile the program (null = default progress template), build the ladder, register the skill. Rungs are spaced by distance along the chain root->goal (at least `rungs`). Skills compose: pass start_skill=<a complete skill> and this skill's hardest rung becomes the states that skill actually ends in (its handover states, collected by evaluate/play), so play() can run them in sequence. start_cell=<a chain cell> is the manual form. One skill per scene-to-scene leg learns far faster than one skill for a whole journey.
- run_practice(name:str, minutes:number): train that skill for a while; returns curve, stage_rates, clips.
- evaluate(name:str, stage:int=0, episodes:int=16): success rate from that rung, no learning.
- play(skills:[str], minutes:number=3): from the root state, run the skills in order on all instances; report where each got.
- define_detector(name:str, program:str, notes:str): compile a pixel detector `def detect(frame): ...` (frame is the body's HxWx3 uint8 image; numpy/cv2/math available; return a number) into a measure field m[name] on every sighted step, e.g. a HUD counter read from a crop. Use it when the game does not expose a quantity you need for a reward or a cell key.
- (define_practice also takes fresh:bool - start the skill's body from scratch instead of warm-starting from the latest body; use it when the warm start's habits are the problem, e.g. the body keeps running off instead of engaging.)
- retire_skill(name:str, reason:str): stop suggesting/practising a skill (e.g. one superseded by a composed pair).
- notebook_read(): the whole notebook.
- notebook_write(section:str, text:str): replace one section of the notebook (sections: Game, Map, Skills, Lessons, Plan, Log).
- done(reason:str): stop the session.
"""


class Notebook:
    SECTIONS = ("Game", "Map", "Skills", "Lessons", "Plan", "Log")

    def __init__(self, path: Path) -> None:
        self.path = path
        if not path.exists():
            path.write_text("".join(f"## {s}\n\n" for s in self.SECTIONS), encoding="utf-8")

    def read(self) -> str:
        return self.path.read_text(encoding="utf-8")

    def sections(self) -> dict[str, str]:
        out: dict[str, str] = {}
        cur = None
        for line in self.read().splitlines():
            m = re.match(r"^## (\w+)\s*$", line)
            if m:
                cur = m.group(1)
                out[cur] = ""
            elif cur is not None:
                out[cur] += line + "\n"
        return out

    def write(self, section: str, text: str) -> None:
        secs = self.sections()
        secs[section] = text.strip() + "\n"
        order = [s for s in self.SECTIONS] + [s for s in secs if s not in self.SECTIONS]
        self.path.write_text("".join(f"## {s}\n{secs.get(s, '')}\n" for s in order), encoding="utf-8")

    def log(self, line: str) -> None:
        secs = self.sections()
        secs["Log"] = (secs.get("Log", "") + f"- {time.strftime('%m-%d %H:%M')} {line}\n")
        self.write("Log", secs["Log"])


class Coach:
    def __init__(self, llm: LLM, fleet, archive: Archive, out_dir: str | Path, device, *, log=print,
                 body: Body | None = None, max_transcript: int = 6, encoder: str = "cnn") -> None:
        self.llm = llm
        self.fleet = fleet
        self.archive = archive
        self.out = Path(out_dir)
        (self.out / "coach").mkdir(parents=True, exist_ok=True)
        self.device = device
        self.log = log
        self.notebook = Notebook(self.out / "coach" / "notebook.md")
        from agent.detectors import DetectedFleet, Detectors
        self.detectors = Detectors()
        self.encoder = str(encoder)          # body encoder for NEW skills; checkpoints keep their own
        self.last_tool: str | None = None
        self.fresh_bodies: set[str] = set()
        self.explore_log_path = None      # set once out is known; per-scene (minutes, cells gained) history
        self.fleet = fleet = DetectedFleet(fleet, self.detectors)   # coach-written detectors ride every sighted step
        self.spec = fleet.spec
        self.schema = fleet.spec.measure
        self.body = body or Body(self.spec.actions, frame_stack=2, encoder=self.encoder).to(device)     # the latest trained body: warm-start source
        self.bodies: dict[str, Body] = {}                        # one body per skill
        self.explorer = Explorer(fleet, archive, self.out / "explore", log=log)
        self.practices: dict[str, Practice] = {}
        self.specs: dict[str, PracticeSpec] = {}
        self.skills_path = self.out / "coach" / "skills.json"
        self.explore_log_path = self.out / "coach" / "explore_log.json"
        try:
            self.explore_log = json.loads(self.explore_log_path.read_text()) if self.explore_log_path.exists() else []
        except Exception:  # noqa: BLE001
            self.explore_log = []
        self.skills: dict[str, dict] = json.loads(self.skills_path.read_text()) if self.skills_path.exists() else {}
        for _n in list(self.skills):          # a rung flat for 30 min in the persisted curve parks the skill at load
            self._check_stall(_n)
        # practices defined with an older reference program follow the current one
        old = {t.strip() for t in TEMPLATE_HISTORY}
        for name, sk in self.skills.items():
            if sk.get("program_is_template") or sk.get("program", "").strip() in old:
                sk["program"] = TEMPLATE_PROGRESS
                sk["program_is_template"] = True
            self._rebuild_ladder(name, sk)
        self.transcript: list[dict] = []
        self.max_transcript = max_transcript
        self.turn = 0
        self.finished = False
        self._tf = open(self.out / "coach" / "transcript.jsonl", "a", encoding="utf-8")
        ck = self.out / "coach" / "body.pt"
        if not ck.exists() and (self.out / "practice").exists():
            # a body trained by the standalone practice command is worth keeping
            cands = sorted((self.out / "practice").glob("*/body.pt"), key=lambda p: p.stat().st_mtime)
            if cands:
                ck = cands[-1]
        if ck.exists():
            saved = torch.load(ck, map_location=device)
            kind = str(saved.get("encoder", "cnn"))
            if kind != self.body.encoder:      # the latest body keeps its own encoder; new skills use --encoder
                self.body = Body(self.spec.actions, frame_stack=2, encoder=kind).to(device)
            self.body.load_state_dict(saved["body"])
            log(f"coach: resumed body from {ck} ({kind} encoder)")

    def _rebuild_ladder(self, name: str, sk: dict, force: bool = False) -> None:
        """Re-space a stored skill's ladder with the current rule and keep
        the curriculum at an equivalent (never harder) rung."""
        goal = self.archive.by_id.get(sk.get("goal_cell"))
        if goal is None or not sk.get("ladder"):
            return
        if sk.get("status") in ("complete", "retired"):
            return      # a learned skill keeps the ladder it was learned on
        if int(sk.get("ladder_rule", 0) or 0) >= self.LADDER_RULE and not force:
            return      # already built by the current rule: the archive growing must not restart a curriculum
        chain = self.archive.chain(goal)
        ids = [c.id for c in chain]
        start_cell = sk.get("start_cell")
        if start_cell is None and sk.get("start_skill") in self.skills:
            start_cell = self.skills[sk["start_skill"]].get("goal_cell")      # a composed leg starts where that skill ends
        if start_cell is not None and int(start_cell) in ids:
            chain = chain[ids.index(int(start_cell)):]
        old = list(sk["ladder"])
        # rebuild with the rung count the coach asked for, not the count the
        # rule produced, or every relaunch would re-space (and restart) the ladder
        requested = sk.get("rungs_requested") or len(old)
        new = ladder_from_cells(chain, min_rungs=max(1, min(int(requested), 24)), schema=self.schema, archive=self.archive)
        if new == old:
            sk["ladder_rule"] = self.LADDER_RULE
            return
        # the rungs changed: restart the climb from the easiest rung. Rungs the
        # body already masters clear in one window (16 episodes) each, so
        # this costs minutes, while resuming mid-ladder would leave the new
        # easier rungs unpractised behind the current one.
        if sk.get("start_skill") is not None and isinstance(old[0], list):
            new[0] = old[0]                   # keep the handover rung of a composed skill
        sk["ladder"] = new
        sk["ladder_rule"] = self.LADDER_RULE
        sk["ladder_changed_at"] = time.time()
        sk["cur_stage"] = len(new) - 1 if sk.get("cur_stage") is not None else None
        sk["stage_rates"] = None
        if sk.get("status") == "stalled":
            sk["status"] = "training"          # a new ladder is a new attempt; the stall rule may park it again later
            sk.pop("stalled", None)
        self.log(f"coach: rebuilt ladder for '{name}': {len(new)} rungs (was {len(old)}); "
                 f"curriculum restarts at the easiest rung {sk.get('cur_stage')}")
        self._save_skills()

    # -- tools ---------------------------------------------------------
    def t_look(self, n: int = 4) -> tuple[str, list]:
        res = self.fleet.observe()
        n = max(1, min(int(n), self.fleet.n))
        det = list(self.detectors.items)
        lines = [f"instance {i}: {self.schema.summarize(m)}" + (" | " + ", ".join(f"{k}={m.get(k)}" for k in det) if det else "")
                 for i, m in enumerate(res.measures[:n])]
        images = [res.hi0 if res.hi0 is not None else res.frames[0]]
        if n > 1:
            rest = res.frames[1:n]
            cols = min(3, len(rest))
            rows = [np.concatenate(list(rest[k:k + cols]) + [np.zeros_like(rest[0])] * (cols - len(rest[k:k + cols])), axis=1)
                    for k in range(0, len(rest), cols)]
            images.append(np.concatenate(rows, axis=0))
        return "\n".join(lines) + f"\n(image 1: instance 0; image 2: instances 1..{n - 1} as a grid)", images

    def t_archive_summary(self) -> tuple[str, list]:
        s = self.archive.summary()
        lines = [f"cells: {s['cells']}"]
        images = []
        for lv, d in sorted(s["levels"].items()):
            lines.append(f"- scene {lv} {d['name']}: {d['cells']} cells, y in [{d['y_min']:.0f}, {d['y_max']:.0f}], "
                         f"max depth {d['max_depth']}, first cell {d['first_cell']}")
        for field, base, val, c in self.archive.progress_firsts(list(self.detectors.items)):
            lines.append(f"- OBJECTIVE {field} {base}->{val}: first at cell {c.id} ({self.schema.scene_name(c.level)}, depth {c.depth})")
        firsts = sorted(self.archive.firsts(), key=lambda c: c.id)
        for c in firsts[:4]:
            p = self.archive.thumb_path(c)
            if p and p.exists():
                images.append(p)
                lines.append(f"  (image: first cell {c.id} of {self.schema.scene_name(c.level)}, {self.schema.summarize(c.measure)})")
        # extremes: highest cell per scene
        hf = self.schema.height_field
        for lv in sorted(s["levels"]):
            cells = self.archive.cells_in_level(lv)
            if not cells:
                continue
            deep = max(cells, key=lambda c: c.depth)
            if hf and all(hf in c.measure for c in cells):
                hi = max(cells, key=lambda c: float(c.measure[hf]))
                lines.append(f"  scene {lv}: highest cell {hi.id} {hf}={float(hi.measure[hf]):.0f}; deepest cell {deep.id} depth {deep.depth}")
            else:
                lines.append(f"  scene {lv}: deepest cell {deep.id} depth {deep.depth} (no height measure on this platform)")
        if s["events"]:
            lines.append("recent events: " + "; ".join(f"{e['event']} {e.get('name', '')} cell {e.get('cell')}" for e in s["events"][-6:]))
        return "\n".join(lines), images

    def t_survey(self, k: int = 12, level: int | None = None, y_min: float | None = None) -> tuple[str, list]:
        if level is not None:
            msg = self._check_scene_ids([int(level)])
            if msg:
                return "survey not run: " + msg, []
        """Labelled thumbnails of spread-out frontier cells, so the coach can
        point exploration at what it sees (a door, a building, a path)."""
        from PIL import Image, ImageDraw
        k = max(4, min(int(k), 12))
        focus = {"level": level, "y_min": y_min}
        cands = self.archive.survey_candidates(np.random.default_rng(self.turn), k, focus)
        if not cands:
            return "no cells to survey", []
        tiles, lines = [], [f"survey of {len(cands)} frontier cells (tile label = cell id):"]
        for c in cands:
            p = self.archive.thumb_path(c)
            if p is None or not p.exists():
                try:
                    self.fleet.load(0, self.archive.blob(c))
                    self.archive.set_thumb(c, self.fleet.snapshot(0))
                    p = self.archive.thumb_path(c)
                except Exception as e:  # noqa: BLE001
                    lines.append(f"  cell {c.id}: thumbnail failed ({e})")
                    continue
            im = Image.open(p).convert("RGB").resize((320, 180), Image.NEAREST)
            dr = ImageDraw.Draw(im)
            dr.rectangle([0, 0, 92, 22], fill=(0, 0, 0))
            dr.text((4, 4), f"cell {c.id}", fill=(255, 255, 0))
            tiles.append(np.array(im))
            lines.append(f"  cell {c.id}: {self.schema.summarize(c.measure)} depth {c.depth} chosen {c.chosen}")
        if not tiles:
            return "\n".join(lines), []
        cols = 3
        while len(tiles) % cols:
            tiles.append(np.zeros_like(tiles[0]))
        rows = [np.concatenate(tiles[i:i + cols], axis=1) for i in range(0, len(tiles), cols)]
        sheet = np.concatenate(rows, axis=0)
        out = self.out / "coach" / f"survey_{self.turn}.png"
        Image.fromarray(sheet).save(out)
        lines.append("Use explore(focus={\"near_cell\": <id>}) to concentrate discovery around a cell you find promising.")
        lines.append(self._next_footer())
        return "\n".join(lines), [out]

    def t_show_cells(self, ids: list[int]) -> tuple[str, list]:
        lines, images = [], []
        for cid in list(ids)[:4]:
            c = self.archive.by_id.get(int(cid))
            if c is None:
                lines.append(f"cell {cid}: unknown")
                continue
            lines.append(f"cell {c.id}: {self.schema.summarize(c.measure)} depth {c.depth} parent {c.parent} visits {c.visits}")
            p = self.archive.thumb_path(c)
            if p is None or not p.exists():
                try:
                    self.fleet.load(0, self.archive.blob(c))
                    self.archive.set_thumb(c, self.fleet.snapshot(0))
                    p = self.archive.thumb_path(c)
                except Exception as e:  # noqa: BLE001
                    lines.append(f"  (thumbnail failed: {e})")
            if p and p.exists():
                images.append(p)
        return "\n".join(lines), images

    def t_chain(self, cell: int) -> tuple[str, list]:
        chain = self.archive.chain(int(cell))
        lines = [f"chain root->{cell}: {len(chain)} cells"]
        for c in chain:
            lines.append(f"  {c.id}: {self.schema.summarize(c.measure)} (+{c.steps_from_parent} steps)")
        return "\n".join(lines[:60]), []

    SATURATED_MIN = 15.0      # minutes of targeted exploration considered
    SATURATED_RATE = 3.0      # cells per minute below which a scene is saturated

    def _saturated(self, targets) -> str:
        """A scene that the last 15+ targeted minutes of exploration barely grew is
        saturated: refuse to keep mining it (the exploration analogue of a stalled
        practice). Returns a message, or ''."""
        for lv in targets:
            hist = [e for e in self.explore_log if int(e.get("scene", -1)) == int(lv) and e.get("targeted")][-6:]
            mins = sum(float(e["minutes"]) for e in hist)
            gained = sum(int(e["gained"]) for e in hist)
            if mins >= self.SATURATED_MIN and gained / max(mins, 1e-6) < self.SATURATED_RATE:
                return (f"scene {lv}={self.schema.scene_name(lv)} is SATURATED: the last {mins:.0f} targeted minutes gained "
                        f"{gained} cells ({gained / mins:.1f}/min). Do not explore it again unless a new skill reaches a new "
                        f"part of it. Pick another target (see SUGGESTED NEXT), or define/run a practice.")
        return ""

    def _next_footer(self) -> str:
        """Appended to explore/survey results while no objective exists: the model
        reads results closely, the header less so."""
        try:
            if self.archive.progress_firsts(list(self.detectors.items)):
                return ""
            firsts = sorted(self.archive.firsts(), key=lambda c: c.id)
            root_level = firsts[0].level if firsts else None
            facts, recipe = self._scene_facts(root_level)
            return f"NEXT (no objective yet): {recipe}." if recipe else ""
        except Exception:  # noqa: BLE001
            return ""

    def _check_scene_ids(self, ids) -> str:
        known = sorted(self.archive.levels_seen)
        bad = [i for i in ids if i not in known]
        if bad:
            return (f"unknown scene id(s) {bad}: the archive has reached only "
                    + ", ".join(f"{l}={self.schema.scene_name(l)}" for l in known) + ". Use one of those ids.")
        return ""

    def t_explore(self, minutes: float = 5.0, focus: dict | None = None, **extra) -> tuple[str, list]:
        if extra:                                   # focus keys given at the top level: fold them in
            focus = dict(focus or {})
            for k in ("levels", "prefer", "near_cell", "near", "near_level", "exclude_levels", "y_min", "y_max"):
                if k in extra:
                    focus[k] = extra[k]
        targets: list[int] = []
        if focus and focus.get("levels"):
            try:
                ids = [int(k) for k in dict(focus["levels"]).keys()]
            except Exception:  # noqa: BLE001
                return 'focus.levels must map scene ids (strings) to weights, e.g. {"levels": {"9": 5}}', []
            msg = self._check_scene_ids(ids)
            if msg:
                return "explore not run: " + msg, []
            targets = ids
        elif focus and focus.get("near_cell") is not None and int(focus["near_cell"]) in self.archive.by_id:
            targets = [self.archive.by_id[int(focus["near_cell"])].level]
        sat = self._saturated(targets)
        if sat:
            return "explore not run: " + sat, []
        before = {lv: d["cells"] for lv, d in self.archive.summary()["levels"].items()}
        minutes = max(0.5, min(float(minutes), 60.0))
        rep = self.explorer.run(minutes * 60.0, focus=focus)
        after = {lv: d["cells"] for lv, d in self.archive.summary()["levels"].items()}
        for lv in (targets or sorted(after)):
            self.explore_log.append({"t": time.time(), "scene": int(lv), "minutes": float(minutes),
                                     "gained": int(after.get(lv, 0) - before.get(lv, 0)), "targeted": bool(targets),
                                     "near_cell": int(focus["near_cell"]) if focus and focus.get("near_cell") is not None else None,
                                     "routes": True})     # cells minted by this explore carry their babble (replayable)
        self.explore_log = self.explore_log[-200:]
        try:
            self.explore_log_path.write_text(json.dumps(self.explore_log))
        except Exception:  # noqa: BLE001
            pass
        lines = [f"explored {rep['elapsed_s']}s: {rep['decisions']} decisions ({rep['decisions_per_s']}/s), "
                 f"{rep['cells_new']} new cells (total {rep['cells_total']}), new scenes: {rep['levels_new']}"]
        images = []
        for ev in rep["new_level_events"][:3]:
            c = self.archive.by_id[ev["cell"]]
            p = self.archive.thumb_path(c)
            lines.append(f"  NEW SCENE {ev['name']}: cell {c.id} {self.schema.summarize(c.measure)} depth {c.depth}")
            if p and p.exists():
                images.append(p)
        s = rep["summary"]
        for lv, d in sorted(s["levels"].items()):
            lines.append(f"- scene {lv} {d['name']}: {d['cells']} cells, y [{d['y_min']:.0f},{d['y_max']:.0f}], first cell {d['first_cell']}")
        lines.append(self._next_footer())
        return "\n".join(lines), images

    def t_define_practice(self, name: str, goal_cell: int, program: str | None = None, rungs: int = 8,
                          horizon: int = 300, curriculum: str = "reverse", success_bonus: float = 10.0,
                          notes: str = "", start_cell: int | None = None, replace: bool = False, fresh: bool = False,
                          start_skill: str | None = None) -> tuple[str, list]:
        name = re.sub(r"[^a-zA-Z0-9_-]", "_", str(name))[:48]
        existing = self.skills.get(name)
        if existing is not None and existing.get("status") in ("complete", "training") and not replace:
            return (f"skill '{name}' already exists with status {existing['status']} (stage {existing.get('cur_stage')}, "
                    f"rates {existing.get('stage_rates')}). Use run_practice/evaluate/play on it, pick a new name, or pass "
                    f"replace=true to redefine it deliberately."), []
        goal = self.archive.by_id.get(int(goal_cell))
        if goal is None:
            return f"unknown goal cell {goal_cell}", []
        src = program or TEMPLATE_PROGRESS
        chain = self.archive.chain(goal)
        handover: list[int] = []
        if start_skill is not None:
            # compose: this skill starts where a complete skill delivers the body -
            # its handover states (end states of its successful episodes), or its
            # goal cell until handover states exist
            prev = self.skills.get(str(start_skill))
            if prev is None or prev.get("status") != "complete":
                return f"start_skill {start_skill} is unknown or not complete", []
            prev_goal = self.archive.by_id.get(prev.get("goal_cell"))
            if prev_goal is None:
                return f"start_skill {start_skill} has no goal cell", []
            handover = [c.id for c in self.archive.tagged(f"handover:{start_skill}")][-16:]
            start_cell = prev_goal.id
            k = next((j for j, c in enumerate(chain) if c.level == prev_goal.level), None)
            if k is None:
                return (f"the chain to {goal.id} never passes through scene {self.schema.scene_name(prev_goal.level)}, "
                        f"which is where '{start_skill}' ends"), []
            chain = [prev_goal] + chain[k:]
        elif start_cell is not None:
            ids = [c.id for c in chain]
            if int(start_cell) not in ids:
                return (f"start_cell {start_cell} is not on the chain root->{goal.id}; chain cells: "
                        f"{ids[:5]}...{ids[-5:]}"), []
            chain = chain[ids.index(int(start_cell)):]
        try:
            Programs(src, self.schema).dry_run([dict(c.measure) for c in chain], {"goal": dict(goal.measure),
                                                                      "chain": [dict(c.measure) for c in chain], "state": {}})
        except ProgramError as e:
            return (f"program rejected: {e}\nMeasures have keys x, y, z (no 'pos'). Reference program:\n"
                    f"```python\n{TEMPLATE_PROGRESS.strip()}\n```"), []
        # rungs are spaced by distance travelled along the chain (and babble
        # time), never coarser than the coach asked for
        ladder = ladder_from_cells(chain, min_rungs=max(1, min(int(rungs), 24)), schema=self.schema, archive=self.archive)
        if not ladder:
            return "goal cell has no chain to build a ladder from", []
        if start_skill is not None and len(handover) >= 4:
            ladder[0] = handover      # rung 0 samples the previous skill's real end states
        skill_id = self.skills.get(name, {}).get("skill_id") or (1 + len(self.skills))
        spec = PracticeSpec(name=name, skill_id=int(skill_id), program=src, ladder=ladder, goal_cell=goal.id,
                            horizon=int(horizon), curriculum=str(curriculum), success_bonus=float(success_bonus),
                            notes=str(notes))
        self.specs[name] = spec
        if name in self.practices:
            self.practices[name].close()
            del self.practices[name]
        if fresh:
            ck = self.out / "practice" / name / "body.pt"
            if ck.exists():
                ck.rename(ck.with_suffix(".pt.replaced"))
            self.fresh_bodies.add(name)     # the next body for this skill starts from scratch, not from the latest body
        self.skills[name] = {"skill_id": spec.skill_id, "goal_cell": goal.id, "ladder": ladder, "status": "defined",
                             "ladder_changed_at": time.time(),
                             "notes": notes, "program": src, "horizon": horizon, "defined_at": time.time(),
                             "program_is_template": program is None, "ladder_rule": self.LADDER_RULE,
                             "start_cell": int(start_cell) if start_cell is not None else None,
                             "start_skill": str(start_skill) if start_skill is not None else None,
                             "rungs_requested": max(1, min(int(rungs), 24))}
        self._save_skills()
        lines = [f"practice '{name}' defined (skill {spec.skill_id}); ladder from hard to easy:"]
        for s, cid in enumerate(ladder):
            if isinstance(cid, list):
                lines.append(f"  stage {s}: {len(cid)} handover states of '{start_skill}' (sampled)")
                continue
            c = self.archive.by_id[cid]
            lines.append(f"  stage {s}: cell {cid} {self.schema.summarize(c.measure)}")
        lines.append(f"goal: cell {goal.id} {self.schema.summarize(goal.measure)}")
        return "\n".join(lines), []

    def _body_for(self, name: str) -> Body:
        """One body per skill. A skill's body is its own checkpoint if it has
        one, else a warm-started copy of the latest trained body: transfer
        helps a new skill start fast, and a finished skill can no longer be
        forgotten by training the next one (live: castle entry went from
        12/16 to 0/16 while one shared body trained the Bob-omb skills)."""
        if name in self.bodies:
            return self.bodies[name]
        ck = self.out / "practice" / name / "body.pt"
        kind = self.encoder
        if ck.exists():
            kind = str(torch.load(ck, map_location="cpu").get("encoder", "cnn"))
        body = Body(self.spec.actions, frame_stack=2, encoder=kind).to(self.device)
        if ck.exists():
            body.load_state_dict(torch.load(ck, map_location=self.device)["body"])
            self.log(f"coach: body for '{name}' loaded from its checkpoint")
        else:
            if name in self.fresh_bodies:
                self.fresh_bodies.discard(name)
                self.log(f"coach: body for '{name}' starts from scratch (fresh=true)")
            elif getattr(self.body, "encoder", "cnn") == kind:
                body.load_state_dict(self.body.state_dict())
                self.log(f"coach: body for '{name}' warm-started from the latest body")
            else:
                self.log(f"coach: body for '{name}' starts fresh ({kind} encoder; latest body is {self.body.encoder})")
        self.bodies[name] = body
        return body

    def _practice(self, name: str) -> Practice:
        if name not in self.practices:
            spec = self.specs.get(name)
            if spec is None:
                sk = self.skills.get(name)
                if sk is None:
                    raise KeyError(f"unknown practice {name}")
                spec = PracticeSpec(name=name, skill_id=sk["skill_id"], program=sk["program"], ladder=sk["ladder"],
                                    goal_cell=sk["goal_cell"], horizon=sk.get("horizon", 300))
                self.specs[name] = spec
            body = self._body_for(name)
            if not hasattr(self.fleet, "load"):
                spec.starts = "approach"       # tier C2: no restore on this platform - play there from the restart
            pr = Practice(self.fleet, self.archive, body, spec,
                          self.out / "practice" / name, self.device, log=self.log)
            if spec.starts == "approach":
                pr.approach = self._approach_for(name)
            saved = self.skills.get(name, {}).get("cur_stage")
            if saved is not None and 0 <= int(saved) < pr.n_stages:
                pr.cur_stage = int(saved)      # resume the curriculum where it was
            self.practices[name] = pr
        return self.practices[name]

    def _approach_for(self, name: str):
        """The learned skills that lead to this skill's start, played live from
        the game's restart (start_skill chain, innermost last). No start_skill:
        the leg begins at the restart itself."""
        from agent.approach import SkillChainApproach
        legs = []
        chain_names = []
        cur = self.skills.get(name, {}).get("start_skill")
        while cur and cur not in chain_names and cur in self.skills:
            chain_names.append(cur)
            cur = self.skills[cur].get("start_skill")
        for nm in reversed(chain_names):
            sk = self.skills[nm]
            prog = Programs(sk["program"], self.schema)
            goal = self.archive.by_id[sk["goal_cell"]].measure if sk.get("goal_cell") in self.archive.by_id else None
            chain = [dict(c.measure) for c in self.archive.chain(sk["goal_cell"])] if goal is not None else []
            legs.append((self._body_for(nm), prog, goal, chain, int(sk.get("horizon", 300)), int(sk["skill_id"])))
        self.log(f"coach: practice '{name}' starts by approach through {chain_names[::-1] or 'nothing (the restart)'}")
        return SkillChainApproach(self.fleet, legs, self.device, self.spec.actions)

    def _stale_objective_skill(self, name: str) -> str:
        """A skill whose goal cell carries a progress counter but whose reference
        program was compiled before success required the goal's counters would be
        'learned' by standing at the spot. Returns the redefine instruction, or ''."""
        sk = self.skills.get(name) or {}
        if not (sk.get("program_is_template") and "PROGRESS" not in str(sk.get("program", ""))):
            return ""
        goal = self.archive.by_id.get(sk.get("goal_cell"))
        if goal is None:
            return ""
        objective = any(goal.id == c.id for _, _, _, c in self.archive.progress_firsts(list(self.detectors.items)))
        if not objective:
            return ""
        compose = f", start_skill='{sk['start_skill']}'" if sk.get("start_skill") else ""
        return (f"skill '{name}' targets an objective cell ({goal.id}) but its program predates the rule that success requires "
                f"the goal's counters: standing at the spot would count. Redefine it first: define_practice(name='{name}', "
                f"goal_cell={goal.id}, program=null, replace=true{compose}); the body checkpoint is kept.")

    def t_run_practice(self, name: str, minutes: float) -> tuple[str, list]:
        stale = self._stale_objective_skill(str(name))
        if stale:
            return "practice not run: " + stale, []
        pr = self._practice(str(name))
        minutes = max(1.0, min(float(minutes), 120.0))
        rep = pr.run(max_seconds=minutes * 60.0)
        self.skills[name].update({"status": "complete" if rep["complete"] else "training",
                                  "stage_rates": rep["stage_rates"], "cur_stage": rep["cur_stage"]})
        stall = self._check_stall(name)
        self._save_skills()
        # the skill's own checkpoint is written by the practice; the latest body
        # (warm-start source for new skills) follows whatever trained last
        self.body.load_state_dict(pr.body.state_dict())
        torch.save({"body": self.body.state_dict(), "encoder": self.body.encoder}, self.out / "coach" / "body.pt")
        lines = [f"practice '{name}': {rep['decisions']} decisions in {rep['elapsed_s']}s ({rep['decisions_per_s']}/s), "
                 f"{rep['episodes']} episodes, overall success {rep['success_rate']}, "
                 f"current stage {rep['cur_stage']} of 0..{rep['n_stages'] - 1} (0 = full skill), complete={rep['complete']}",
                 f"stage success rates (last {pr.spec.window} episodes per rung): {rep['stage_rates']}",
                 f"best rate ever per rung: {rep.get('best_rates')}",
                 f"episodes per stage: {rep['stage_episodes']}",
                 f"self-demonstrations: {rep.get('demo_routes', 0)} rung cells with a recorded route to the goal, "
                 f"{rep.get('demo_episodes', 0)} replayed episodes ({rep.get('demo_successes', 0)} succeeded); "
                 f"babble episodes {rep.get('babble_episodes', 0)} ({rep.get('babble_successes', 0)} succeeded)"]
        if stall:
            lines.append(stall)
        if rep.get("regressions"):
            lines.append(f"REGRESSIONS (rung: best -> now): {rep['regressions']} - easier rungs are being forgotten while "
                         f"the hard one trains; the curriculum is already replaying them more.")
        if rep.get("entry_points_learned"):
            lines.append(f"transition points learned from successes (scene -> where the change was triggered): "
                         f"{rep['entry_points_learned']}")
        for p in rep["curve_tail"]:
            lines.append(f"  t={p['t']}s dec={p['decisions']} ent={p['ent']} kl={p['kl']} stage={p['cur_stage']} rates={p['stage_rates']}")
        images = [Path(p) for p in rep["clips"][-3:] if Path(p).exists()]
        if images:
            lines.append(f"clips (8 frames left->right, newest last): {[Path(p).name for p in images]}")
        return "\n".join(lines), images

    def _mint_handover(self, skill: str, i: int, measure: dict) -> None:
        """Save the end state of a successful episode as a handover state of
        ``skill``: where the skill delivers the body, for the next skill to
        practise from. Capped at 16 per skill."""
        have = self.archive.tagged(f"handover:{skill}")
        if len(have) >= 16:
            return
        goal = self.skills.get(skill, {}).get("goal_cell")
        c = self.archive.add(self.fleet.save(i), measure, parent=goal, tags=[f"handover:{skill}"], force=True)
        if c is not None and len(have) + 1 in (1, 4, 16):
            self.log(f"coach: {len(have) + 1} handover states minted for '{skill}'")

    def t_evaluate(self, name: str, stage: int = 0, episodes: int = 16) -> tuple[str, list]:
        pr = self._practice(str(name))
        stage = max(0, min(int(stage), pr.n_stages - 1))
        if stage == 0 and self.skills.get(name, {}).get("status") == "complete":
            pr.on_success = lambda i, m, _n=str(name): self._mint_handover(_n, i, m)
        rep = pr.evaluate(stage, int(episodes))
        pr.on_success = None
        self.archive.save()
        self.skills[name].setdefault("evaluations", []).append({"t": time.time(), **rep, "clips": None})
        self._save_skills()
        images = [Path(p) for p in rep["clips"][-2:] if Path(p).exists()]
        return (f"evaluate '{name}' from stage {stage}: success {rep['success_rate']} over {rep['episodes']} episodes",
                images)

    def t_play(self, skills: list[str], minutes: float = 3.0) -> tuple[str, list]:
        """Chain skills from the root state on every instance, no learning."""
        names = [str(s) for s in skills]
        for nm in names:
            if nm not in self.skills:
                return f"unknown skill {nm}", []
        fleet, N = self.fleet, self.fleet.n
        deadline = time.time() + max(0.5, float(minutes)) * 60.0
        if hasattr(fleet, "load_many"):
            fleet.load_many([(i, fleet.boot_blob) for i in range(N)])
        else:
            fleet.restart(list(range(N)))      # no restore on this platform: the game's own restart
        report = []
        frames = np.stack([fleet.current(i)[0] for i in range(N)])
        measures = [fleet.current(i)[1] for i in range(N)]
        strips = [[frames[0]]]
        keep_prev = np.ones(N, dtype=bool)
        for nm in names:
            pr = self._practice(nm)
            spec = pr.spec
            body = pr.body            # each skill plays with its own body
            prog = Programs(spec.program, self.schema)
            goal = self.archive.by_id[spec.goal_cell].measure if spec.goal_cell is not None else None
            chain = [dict(c.measure) for c in self.archive.chain(spec.goal_cell)] if spec.goal_cell is not None else []
            ctx = [{"step": 0, "start": dict(measures[i]), "goal": goal, "chain": chain, "state": {}, "frame_change": 0.0}
                   for i in range(N)]
            active = keep_prev.copy()      # only instances the previous skill delivered
            success = np.zeros(N, dtype=bool)
            h = body.initial_state(N, self.device)
            prev_act = np.zeros((N, self.spec.actions.n_heads), dtype=np.int64)
            prev_frames = frames.copy()
            skill = torch.full((N,), spec.skill_id, dtype=torch.long, device=self.device)
            horizon = pr._horizon(0)
            body.eval()
            for step in range(horizon):
                if time.time() > deadline:
                    break
                obs = torch.as_tensor(np.concatenate([prev_frames, frames], axis=-1), device=self.device)
                prev_oh = torch.as_tensor(self.spec.actions.onehot(prev_act), device=self.device)
                acts, _, _, h = body.act(obs, prev_oh, skill, h)
                acts_np = acts.cpu().numpy()
                acts_np[~active] = 0
                res = fleet.step(acts_np, spec.frames_per_decision)
                for i in range(N):
                    if not active[i]:
                        continue
                    ctx[i]["step"] = step + 1
                    try:
                        if prog.success(measures[i], res.measures[i], ctx[i]):
                            success[i] = True
                            active[i] = False
                            if self.skills.get(nm, {}).get("status") == "complete":
                                self._mint_handover(nm, i, res.measures[i])
                        elif prog.failure(measures[i], res.measures[i], ctx[i]):
                            active[i] = False
                    except Exception:  # noqa: BLE001
                        active[i] = False
                prev_frames, frames = frames, res.frames
                measures = res.measures
                prev_act = acts_np
                if step % 25 == 0:
                    strips[-1].append(frames[0])
                if not active.any():
                    break
            attempted = int(N) if nm == names[0] else int(keep_prev.sum())
            report.append(f"skill '{nm}': {int(success.sum())}/{attempted} instances succeeded; "
                          f"ends: {[self.schema.summarize(m) for m in measures[:3]]}")
            if nm in self.skills:
                self.skills[nm]["play_rate"] = round(float(success.sum()) / max(1, attempted), 2)
                self.skills[nm]["play_prev"] = names[names.index(nm) - 1] if names.index(nm) > 0 else None
            # instances that failed stop here; successful ones continue into the next skill
            keep_prev = success
            if not keep_prev.any():
                break
            strips.append([frames[0]])
        for nm in names:
            if nm in self.skills:
                self.skills[nm]["played_chain"] = list(names)
        self._save_skills()
        self.archive.save()
        from PIL import Image
        sheet = None
        rows = []
        for s in strips:
            if not s:
                continue
            tiles = list(s[:8])
            while len(tiles) < 8:             # pad short strips so every row has equal width
                tiles.append(np.zeros_like(tiles[0]))
            rows.append(np.concatenate(tiles, axis=1))
        if rows:
            sheet = np.concatenate(rows, axis=0)
        images = []
        if sheet is not None:
            p = self.out / "coach" / f"play_{int(time.time()) % 100000}.png"
            Image.fromarray(sheet).save(p)
            images.append(p)
        return "\n".join(report), images

    def t_retire_skill(self, name: str, reason: str = "") -> tuple[str, list]:
        """Mark a skill retired: it is no longer suggested or practised (its
        body checkpoint stays on disk)."""
        sk = self.skills.get(str(name))
        if sk is None:
            return f"unknown skill {name}", []
        sk["status"] = "retired"
        sk["retired_reason"] = str(reason)
        self._save_skills()
        return f"skill '{name}' retired ({reason})", []

    def _composed_chain(self) -> list[str]:
        """Complete skills ordered into a chain from the root: a skill whose
        start_cell lies in the scene another complete skill reaches follows it."""
        complete = {n: s for n, s in self.skills.items() if s.get("status") == "complete"}
        if not complete:
            return []
        def scene_of_goal(s):
            g = self.archive.by_id.get(s.get("goal_cell"))
            return g.level if g else None
        def scene_of_start(s):
            if s.get("start_cell") is None:
                return None
            c = self.archive.by_id.get(s["start_cell"])
            return c.level if c else None
        roots = [n for n, s in complete.items() if s.get("start_cell") is None and s.get("start_skill") is None]
        chain: list[str] = []
        if not roots:
            return list(complete)[:1]
        cur = roots[0]
        chain.append(cur)
        seen = {cur}
        while True:
            reach = scene_of_goal(complete[cur])
            nxt = next((n for n, s in complete.items() if n not in seen and scene_of_start(s) == reach), None)
            if nxt is None:
                break
            chain.append(nxt)
            seen.add(nxt)
            cur = nxt
        return chain

    def _superseded(self, name: str, sk: dict) -> str | None:
        """A training skill is superseded when a complete skill with a start_cell
        has the same goal and another complete skill reaches that start scene."""
        if sk.get("start_cell") is not None:
            return None
        for other, o in self.skills.items():
            if other == name or o.get("status") != "complete" or o.get("start_cell") is None:
                continue
            if o.get("goal_cell") != sk.get("goal_cell"):
                continue
            start = self.archive.by_id.get(o["start_cell"])
            if start is None:
                continue
            for third, t in self.skills.items():
                g = self.archive.by_id.get(t.get("goal_cell")) if t.get("status") == "complete" else None
                if g is not None and g.level == start.level and third != other:
                    return other
        return None

    def t_define_detector(self, name: str, program: str, notes: str = "") -> tuple[str, list]:
        """Compile a pixel detector detect(frame)->number; it becomes a measure
        field on every sighted step (reward programs may use it; the coach can
        read it via look). Validated on the live instances' current frames."""
        from agent.detectors import DetectorError
        res = self.fleet.observe()
        try:
            d = self.detectors.define(name, program, sample_frames=list(res.frames[:4]), notes=notes)
        except DetectorError as e:
            return f"detector rejected: {e}", []
        vals = [d.fn(f) for f in res.frames[:min(4, len(res.frames))]]
        return (f"detector '{d.name}' defined; on the current frames it reads {vals}. It now appears in every "
                f"measure as m['{d.name}'] and in look()."), []

    def t_notebook_read(self) -> tuple[str, list]:
        return self.notebook.read(), []

    def t_notebook_write(self, section: str, text: str) -> tuple[str, list]:
        self.notebook.write(str(section), str(text))
        return f"notebook section '{section}' updated", []

    def t_done(self, reason: str = "") -> tuple[str, list]:
        self.finished = True
        return f"session finished: {reason}", []

    LADDER_RULE = 6           # ...; 5 easiest rung = set near the goal; 6 only the last chain passes (phase) + routed starts.
    STALL_MINUTES = 30.0

    def _check_stall(self, name: str) -> str:
        """Park a training skill whose current rung has been flat for
        STALL_MINUTES (from its persisted curve). Returns a line for the
        coach, or ''. A stalled skill is not retired: run_practice on it
        again (after changing something) makes it training again."""
        s = self.skills.get(name)
        if not s or s.get("status") not in ("training", "stalled"):
            return ""
        if s.get("ladder_changed_at") is None:
            # first sight of this skill under the since-rule: its history predates the stamp - start the count now
            s["ladder_changed_at"] = time.time()
            if s.get("status") == "stalled":
                s["status"] = "training"
                s.pop("stalled", None)
            return ""
        mins, stage, best = stalled_minutes(self.out / "practice" / name, since=s.get("ladder_changed_at"))
        if mins >= self.STALL_MINUTES:
            s["status"] = "stalled"
            s["stalled"] = {"stage": stage, "minutes": round(mins), "best_rate": best}
            return (f"STALLED: '{name}' has sat on rung {stage} for {mins:.0f} minutes with a success rate never above "
                    f"{best:.2f}; it is parked (status stalled). Do not simply run it again: redefine it with a different "
                    f"ladder (more rungs, or start_cell nearer), program, or horizon - or move to another objective.")
        if s.get("status") == "stalled":
            s["status"] = "training"
            s.pop("stalled", None)
        return ""

    def _save_skills(self) -> None:
        self.skills_path.write_text(json.dumps(self.skills, indent=2, default=str))

    # -- the loop ------------------------------------------------------
    def dispatch(self, call: dict) -> tuple[str, list]:
        tool = str(call.get("tool", ""))
        args = call.get("args") or {}
        self.last_tool = tool
        fn = getattr(self, f"t_{tool}", None)
        if fn is None:
            return f"unknown tool '{tool}'. {TOOLS_DOC}", []
        try:
            return fn(**args)
        except TypeError as e:
            return f"bad arguments for {tool}: {e}\n{TOOLS_DOC}", []
        except Exception as e:  # noqa: BLE001
            self.log(f"coach: tool {tool} failed: {e}\n{traceback.format_exc()}")
            return f"tool {tool} failed: {type(e).__name__}: {e}", []

    def _measure_doc(self) -> str:
        """What this game's measures contain, from the schema: the prompt names
        nothing game-specific itself."""
        s = self.schema
        fields = [f"{s.scene_field} (scene id; names: "
                  + ", ".join(f"{k}={v}" for k, v in list(s.scene_names.items())[:12]) + (", ..." if len(s.scene_names) > 12 else "") + ")"]
        if s.place_fields:
            fields.append("place coordinates " + "/".join(s.place_fields) + (f" (height: {s.height_field})" if s.height_field else ""))
        else:
            fields.append(f"{s.place_code_field}: a discrete place code from a learned visual embedding (a label, not a coordinate)")
        if s.progress_fields:
            fields.append("progress counters/flags: " + ", ".join(s.progress_fields))
        if s.death_field:
            fields.append(f"{s.death_field}: the avatar is dying")
        if s.pause_field:
            fields.append(f"{s.pause_field}: a menu is open")
        acts = ", ".join(f"{h.name}x{h.size}" for h in self.spec.actions.heads)
        return (f"MEASURE ({self.spec.name}): " + "; ".join(fields) + f".\nBODY ACTIONS: {acts} at {self.spec.frames_per_decision} frames per decision. "
                f"State control tier {self.spec.tier} (A: savestates; B: checkpoints; C: none).")

    def _messages(self) -> tuple[list[dict], list]:
        msgs = [{"role": "system", "content": SYSTEM_PROMPT + "\n" + self._measure_doc() + "\n" + TOOLS_DOC}]
        nb = self.notebook.read()
        skills = "\n".join(f"- {n}: status {s.get('status')}, stage {s.get('cur_stage')}, rates {s.get('stage_rates')}"
                           for n, s in self.skills.items()) or "(none yet)"
        seen = ", ".join(f"{l}={self.schema.scene_name(l)}" for l in sorted(self.archive.levels_seen))
        header = (f"Turn {self.turn}. Elapsed {(time.time() - self.t0) / 60:.0f} min. Archive: {self.archive.active} places, "
                  f"scenes reached (id=name; only these ids exist for explore/survey): {seen}.\n\nNOTEBOOK:\n{nb}\n\nSKILLS:\n{skills}\n"
                  f"\nSUGGESTED NEXT (mechanical, from the default policy): {self._advice()}\n")
        images: list = []
        recent = self.transcript[-self.max_transcript:]
        for k, tr in enumerate(recent):
            msgs.append({"role": "assistant", "content": tr["reply"][:1500]})
            content = f"RESULT of {tr['call'].get('tool')}:\n{tr['result'][:3000]}"
            if k == len(recent) - 1 and tr.get("images"):
                images = tr["images"][:4]
                content += f"\n({len(images)} image(s) attached)"
            msgs.append({"role": "user", "content": content})
        if not recent:
            msgs.append({"role": "user", "content": header + "\nThis is the start of the session. Begin by looking at the game."})
        else:
            msgs[-1]["content"] = header + "\n" + msgs[-1]["content"] + "\n\nWhat next? Reason briefly, then one tool call."
        return msgs, images

    def _scene_facts(self, root_level) -> tuple[str, str]:
        """Per-scene facts beyond the root (cells, height range, cells minted in the
        last 20 minutes) and a concrete hunt recipe: climb the tallest scene inside a
        height band first (objectives tend to be up and far), else open the least
        explored scene that is still yielding. Numbers from the archive, no route
        knowledge."""
        summ = self.archive.summary()["levels"]
        hf = self.schema.height_field
        now = time.time()
        recent = {}
        for cell in self.archive.by_id.values():
            if not cell.retired and now - float(getattr(cell, "created_at", 0.0) or 0.0) < 1200.0:
                recent[cell.level] = recent.get(cell.level, 0) + 1
        rows = []
        for lv, d in sorted(summ.items()):
            if lv == root_level:
                continue
            rng = f", {hf} {d['y_min']:.0f}..{d['y_max']:.0f}" if hf and d.get("y_max", -1e9) > -1e8 else ""
            rows.append((lv, d["name"], d["cells"], d.get("y_max", 0.0) if hf else 0.0, rng, recent.get(lv, 0)))
        if not rows:
            return "", ""
        facts = "; ".join(f"{lv}={name} ({cells} cells{rng}, +{rec} in the last 20 min)" for lv, name, cells, _, rng, rec in rows)
        excl = f'"exclude_levels": [{root_level}]' if root_level is not None else '"exclude_levels": []'
        parts = []
        if hf:
            tallest = max(rows, key=lambda r: r[3])
            band = tallest[3] - 700.0
            parts.append(f'explore(minutes=15, focus={{"levels": {{"{tallest[0]}": 5}}, {excl}, "y_min": {band:.0f}, '
                         f'"prefer": "high"}}) climbs {tallest[1]} from its highest known cells (a rising {hf} means a way up '
                         f"is being found; raise y_min as it rises)")
        least = min(rows, key=lambda r: r[2])
        parts.append(f'explore(minutes=15, focus={{"levels": {{"{least[0]}": 5}}, {excl}, "prefer": "frontier"}}) opens the '
                     f"least explored scene ({least[1]}) - only worth it while it still yields new cells")
        return facts, "; or ".join(parts)

    def _advice(self) -> str:
        """A one-line mechanical suggestion derived from the archive and skill
        library. Not route knowledge: it only reads what the run has found."""
        targeted = {s.get("goal_cell") for s in self.skills.values() if s.get("status") != "retired"}
        firsts = sorted(self.archive.firsts(), key=lambda c: c.id)
        root_level = firsts[0].level if firsts else None
        # 0. a skill that cannot be learned as defined comes before everything else
        for n, sk in self.skills.items():
            if sk.get("status") in ("training", "stalled"):
                stale = self._stale_objective_skill(n)
                if stale:
                    return "REDEFINE FIRST: " + stale
        # 1. a training skill made redundant by a complete composed pair: retire it
        for n, s in self.skills.items():
            if s.get("status") == "training":
                by = self._superseded(n, s)
                if by:
                    return (f"skill '{n}' is superseded: '{by}' (complete) covers the same goal from a scene another "
                            f"complete skill reaches. retire_skill(name='{n}') and do not practise it again.")
        # 1b. a skill that fails when handed over from the previous one in play:
        #     it was practised from the wrong states - re-derive it from the
        #     previous skill's handover states
        for n, s in self.skills.items():
            prev = s.get("play_prev")
            if s.get("status") == "complete" and prev and s.get("play_rate") is not None and s["play_rate"] < 0.25 \
                    and self.skills.get(prev, {}).get("play_rate", 0) >= 0.5 and s.get("start_skill") != prev:
                return (f"skill '{n}' succeeds in its own practice but only {s['play_rate']} of the time when '{prev}' hands "
                        f"over to it in play: it was practised from other start states. define_practice(name='{n}_v2', "
                        f"goal_cell={s.get('goal_cell')}, start_skill='{prev}') and run it (fast: warm start), then "
                        f"retire_skill('{n}').")
        # 2. a composed chain of complete skills that has not been played since it formed
        chain = self._composed_chain()
        if len(chain) >= 2 and not self.skills.get(chain[-1], {}).get("played_chain"):
            return (f"complete skills form a chain from the root: play(skills={json.dumps(chain)}) to see how far the body "
                    f"gets on its own; then explore the newest scene (focus={{\"levels\": {{\"<its id>\": 5}}}}) for the next objective.")
        if not self.schema.progress_fields and not self.detectors.items and self.archive.active > 50:
            return ("this platform exposes no progress counter and no detector is defined yet: look() at the HUD, then "
                    "define_detector(name, program) for the readout that tracks the game's objective (a score, a star or "
                    "kill count, a bar). Its value rides every measure; the first cell where it rises becomes the goal.")
        for field, base, val, c in self.archive.progress_firsts(list(self.detectors.items)):
            if c.id not in targeted:
                # compose: a complete skill that already reaches the objective's scene makes the ladder cover
                # only the leg inside it (its handover states become the hardest rung)
                reach = next((n for n, sk in self.skills.items() if sk.get("status") == "complete"
                              and self.archive.by_id.get(sk.get("goal_cell")) is not None
                              and self.archive.by_id[sk["goal_cell"]].level == c.level), None)
                compose = f", start_skill='{reach}'" if reach else ""
                return (f"OBJECTIVE reached: {field} went {base}->{val} first at cell {c.id} (scene "
                        f"{self.schema.scene_name(c.level)}, chain depth {c.depth}) and no skill targets it: "
                        f"define_practice(name='reach_{field}', goal_cell={c.id}{compose}) then run_practice - this is "
                        f"what the game is about." + (f" '{reach}' already reaches that scene, so the new skill learns only "
                                                      f"the leg from where it ends." if reach else ""))
        for c in firsts:
            if c.level == root_level:
                continue
            if c.id not in targeted:
                return (f"scene {self.schema.scene_name(c.level)} (first cell {c.id}, chain depth {c.depth}) has no skill yet: "
                        f"define_practice(goal_cell={c.id}) then run_practice; also explore with focus={{\"levels\": {{\"{c.level}\": 5}}}}.")
        objective_cells_for_stall = {oc.id for _, _, _, oc in self.archive.progress_firsts(list(self.detectors.items))}
        for n, s in self.skills.items():
            st = s.get("stalled") if s.get("status") == "stalled" else None
            if st and st.get("stage") is not None and s.get("goal_cell") in self.archive.by_id and s.get("ladder"):
                ladder = list(s["ladder"])
                k = int(st["stage"])
                cur_id = ladder[k] if 0 <= k < len(ladder) else None
                nxt_id = ladder[k + 1] if 0 <= k + 1 < len(ladder) else s["goal_cell"]
                members = cur_id if isinstance(cur_id, list) else [cur_id]
                # judge and record from the member nearest the objective (the latest pass of the chain)
                try:
                    gcell = self.archive.by_id[s["goal_cell"]]
                    rep_id = min((mm for mm in members if isinstance(mm, int) and mm in self.archive.by_id),
                                 key=lambda mm: self.schema.dist(self.archive.by_id[mm].measure, gcell.measure))
                except Exception:  # noqa: BLE001
                    rep_id = members[0] if members else None
                nxt_rep = nxt_id[0] if isinstance(nxt_id, list) and nxt_id else nxt_id
                if isinstance(rep_id, int) and isinstance(nxt_rep, int) and rep_id in self.archive.by_id and nxt_rep in self.archive.by_id:
                    a, b = self.archive.by_id[rep_id], self.archive.by_id[nxt_rep]
                    gap = self.schema.dist(a.measure, b.measure) if self.schema.has_place(a.measure) and self.schema.has_place(b.measure) else 0.0
                    redefine = (f"define_practice(name='{n}', goal_cell={s['goal_cell']}, program=null, replace=true"
                                + (f", start_skill='{s['start_skill']}'" if s.get("start_skill") else "") + ")")
                    densified = sum(float(e.get("minutes", 0)) for e in self.explore_log
                                    if e.get("near_cell") in (cur_id, nxt_id, s["goal_cell"]))
                    if gap > 800.0 and densified < 10.0:
                        return (f"skill '{n}' stalled on rung {k}: its start (cell {cur_id}) is {gap:.0f} units from the next rung "
                                f"(cell {nxt_id}) with nothing in between. Mint states along that stretch ONCE: "
                                f"explore(minutes=10, focus={{\"near_cell\": {cur_id}, \"prefer\": \"frontier\"}}); the next "
                                f"step after that is {redefine} and run_practice (the ladder then takes archived cells near "
                                f"that stretch as rungs; the body checkpoint is kept).")
                    if gap <= 800.0 and s.get("goal_cell") in objective_cells_for_stall:
                        # the start is close but the objective is not being reproduced: record routes (cells minted from
                        # now on carry their babble) so practice can replay the agent's own successes
                        routes = 0
                        try:
                            routes = sum(1 for mid in members if isinstance(mid, int)
                                         and self.archive.demo_route(int(mid), s["goal_cell"], self.schema)[0])
                        except Exception:  # noqa: BLE001
                            pass
                        recorded = sum(float(e.get("minutes", 0)) for e in self.explore_log
                                       if e.get("routes") and e.get("near_cell") in set(members) | {s["goal_cell"]})
                        # routes may also start from archived cells near the goal that are not rungs yet
                        if routes == 0:
                            try:
                                g = self.archive.by_id[s["goal_cell"]]
                                routes = sum(1 for cc in self.archive.cells_in_level(g.level)
                                             if self.schema.has_place(cc.measure) and self.schema.dist(cc.measure, g.measure) <= 700.0
                                             and self.archive.demo_route(cc.id, g.id, self.schema)[0])
                            except Exception:  # noqa: BLE001
                                pass
                        if routes > 0:
                            s["status"] = "training"          # routes exist now: the practice can replay them
                            s.pop("stalled", None)
                            self._rebuild_ladder(n, s, force=True)   # the routed starts join the easiest rung
                            s["ladder_changed_at"] = time.time()
                            self._save_skills()
                            return (f"skill '{n}' now has {routes} recorded route(s) to its objective from starts near it: "
                                    f"run_practice(name='{n}', minutes=30) - practice replays them as self-demonstrations.")
                        if recorded >= 20.0:
                            # enough recording: practice itself records every success as a route now (with the boost on)
                            s["status"] = "training"
                            s.pop("stalled", None)
                            s["ladder_changed_at"] = time.time()
                            self._save_skills()
                            return (f"skill '{n}': {recorded:.0f} minutes of route recording near its objective yielded no route "
                                    f"from a start; practice now records its own successes as routes and replays them, with the "
                                    f"exploration boost on. run_practice(name='{n}', minutes=30).")
                        if recorded < 20.0:
                            return (f"skill '{n}' stalled on rung {k} right next to its objective (cell {s['goal_cell']}) and no "
                                    f"recorded route to it exists from its start cells. Record one: explore(minutes=10, "
                                    f"focus={{\"near_cell\": {rep_id}, \"prefer\": \"frontier\"}}) - cells minted now keep the "
                                    f"babble that reached them - then run_practice(name='{n}', minutes=30): practice replays "
                                    f"those routes as self-demonstrations.")
                    if gap > 800.0:
                        return (f"skill '{n}' stalled on rung {k}; {densified:.0f} minutes of exploration near that stretch are "
                                f"done - do NOT explore it again. Rebuild the ladder and continue now: {redefine}, then "
                                f"run_practice(name='{n}', minutes=40). If it stalls again, redefine with fresh=true "
                                f"(a body without the warm start's habits) or write a program that pays the counter's rise.")
        training = [(n, s) for n, s in self.skills.items() if s.get("status") == "training"]
        # an objective's skill comes before any other training skill (coach 33 practised a courtyard entry
        # for 30 minutes while the held-boss skill waited)
        objective_cells = {oc.id for _, _, _, oc in self.archive.progress_firsts(list(self.detectors.items))}
        training.sort(key=lambda ns: 0 if ns[1].get("goal_cell") in objective_cells else 1)
        if training and self.last_tool == "run_practice" and not self.archive.progress_firsts(list(self.detectors.items)):
            # no objective anywhere yet: alternate one practice check-in with one hunt for objectives, so time is
            # not sunk into finishing every scene entry (unbounded in a large game) before the game's point is found
            facts, recipe = self._scene_facts(root_level)
            if facts:
                return (f"alternate: you just practised; no objective (a progress counter going up) exists in the archive yet. "
                        f"Scenes beyond the root: {facts}. Hunt for one now: {recipe}; then survey the scene and explore "
                        f"near_cell what shows a way up or onward. Come back to '{training[0][0]}' after.")
        if training:
            n, s = training[0]
            hint = ""
            # a training skill whose ladder starts in a scene another skill already
            # reaches: suggest composing instead of re-learning the whole journey
            goal = self.archive.by_id.get(s.get("goal_cell"))
            if goal is not None and s.get("start_cell") is None:
                chain = self.archive.chain(goal)
                done_levels = set()
                for t in self.skills.values():
                    g = self.archive.by_id.get(t.get("goal_cell")) if t.get("status") == "complete" else None
                    if g is not None:
                        done_levels.add(g.level)
                for k, c in enumerate(chain):
                    if c.level in done_levels and k > 0 and chain[k - 1].level != c.level:
                        prev_name = next((t_n for t_n, t in self.skills.items() if t.get("status") == "complete"
                                          and (self.archive.by_id.get(t.get("goal_cell")) or c).level == c.level), None)
                        hint = (f" A complete skill ('{prev_name}') already reaches scene {self.schema.scene_name(c.level)}; consider "
                                f"define_practice(name='{n}_from_{self.schema.scene_name(c.level)}', goal_cell={goal.id}, "
                                f"start_skill='{prev_name}') so this skill learns only the leg from where that skill ends, "
                                f"and play() the two in sequence.")
                        break
            return f"skill '{n}' is at stage {s.get('cur_stage')} with rates {s.get('stage_rates')}: run_practice it for 20-40 minutes.{hint}"
        complete = [n for n, s in self.skills.items() if s.get("status") == "complete"]
        if complete:
            facts, recipe = self._scene_facts(root_level)
            where = (f"scenes beyond the root: {facts}. {recipe}; then survey the scene and explore near_cell what shows a "
                     f"way up or onward") if facts else "explore the newest scene"
            return (f"skills complete: {complete}; no objective (a progress counter going up) has been reached yet: "
                    f"{where}. The first cell where a counter rises becomes the next practice goal.")
        return "no scene beyond the root yet: survey, then explore near cells that show a way onward."

    def step(self) -> dict:
        self.turn += 1
        msgs, images = self._messages()
        reply = self.llm.chat(msgs, images=images)
        call = extract_tool_call(reply)
        if call is None:
            tail = reply[-600:].replace("\n", " ")
            why = ""
            for blk in re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", reply, flags=re.S)[-1:]:
                try:
                    json.loads(blk, strict=False)
                except Exception as e:  # noqa: BLE001
                    why = (" Your json block failed to parse (" + str(e) + "). JSON needs double quotes and string keys,"
                           " e.g. {\"levels\": {\"26\": 5}}.")
            result, imgs = ("No tool call was executed." + why + " Reply with reasoning, then ONE fenced json tool call "
                            "like ```json\\n{\"tool\": \"look\", \"args\": {}}\\n```. Your reply ended with: " + tail), []
            call = {"tool": "(none)", "args": {}}
        else:
            self.log(f"coach[{self.turn}]: {call.get('tool')} {json.dumps(call.get('args', {}))[:200]}")
            result, imgs = self.dispatch(call)
        entry = {"turn": self.turn, "t": time.time(), "reply": reply, "call": call, "result": result,
                 "images": [str(p) if isinstance(p, Path) else "<array>" for p in imgs]}
        self._tf.write(json.dumps(entry) + "\n")
        self._tf.flush()
        entry["images"] = imgs
        self.transcript.append(entry)
        self.notebook.log(f"turn {self.turn}: {call.get('tool')} -> {result.splitlines()[0][:120] if result else ''}")
        return entry

    def run(self, *, max_turns: int = 50, max_minutes: float = 600.0) -> None:
        self.t0 = time.time()
        stop_file = self.out / "STOP"
        while not self.finished and self.turn < max_turns and time.time() - self.t0 < max_minutes * 60.0:
            if stop_file.exists():
                self.log("coach: STOP file found; finishing")
                break
            try:
                self.step()
            except Exception as e:  # noqa: BLE001
                self.log(f"coach: turn failed: {type(e).__name__}: {e}\n{traceback.format_exc()}")
                time.sleep(5.0)
        self.close()

    def close(self) -> None:
        for p in self.practices.values():
            p.close()
        self.explorer.close()
        self._tf.close()
        torch.save({"body": self.body.state_dict(), "encoder": self.body.encoder}, self.out / "coach" / "body.pt")
        for name, b in self.bodies.items():
            d = self.out / "practice" / name
            d.mkdir(parents=True, exist_ok=True)
            if not (d / "body.pt").exists():
                torch.save({"body": b.state_dict(), "encoder": b.encoder}, d / "body.pt")


class MockLLM:
    """Scripted coach for tests: look -> explore -> summary -> define -> run -> evaluate -> notebook -> done."""

    def __init__(self, practice_minutes: float = 2.0) -> None:
        self.i = 0
        self.goal: int | None = None
        self.practice_minutes = practice_minutes
        self.calls = 0

    def health(self) -> bool:
        return True

    def chat(self, messages: list[dict], images=None, **_: object) -> str:
        self.calls += 1
        last = messages[-1]["content"] if messages else ""
        m = re.search(r"first cell (\d+) of (?!castle_grounds)", last) or re.search(r"NEW SCENE \w+: cell (\d+)", last)
        if m and self.goal is None:
            self.goal = int(m.group(1))
        script = [
            {"tool": "look", "args": {"n": 4}},
            {"tool": "explore", "args": {"minutes": 0.4, "focus": None}},
            {"tool": "archive_summary", "args": {}},
        ]
        if self.i < len(script):
            call = script[self.i]
        elif self.goal is None:
            call = {"tool": "explore", "args": {"minutes": 0.4, "focus": {"prefer": "new"}}}
            self.i -= 1
        else:
            rest = [
                {"tool": "define_practice", "args": {"name": "enter_scene", "goal_cell": self.goal, "program": None,
                                                     "rungs": 4, "horizon": 120, "notes": "first new scene"}},
                {"tool": "run_practice", "args": {"name": "enter_scene", "minutes": self.practice_minutes}},
                {"tool": "evaluate", "args": {"name": "enter_scene", "stage": 3, "episodes": 8}},
                {"tool": "play", "args": {"skills": ["enter_scene"], "minutes": 0.5}},
                {"tool": "notebook_write", "args": {"section": "Lessons", "text": "mock lesson"}},
                {"tool": "done", "args": {"reason": "script complete"}},
            ]
            call = rest[min(self.i - len(script), len(rest) - 1)]
        self.i += 1
        return f"Mock reasoning for step {self.i}.\n```json\n{json.dumps(call)}\n```"


__all__ = ["Coach", "Notebook", "MockLLM", "SYSTEM_PROMPT", "TOOLS_DOC"]
