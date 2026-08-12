"""THE GOAL SETTER: the reasoner's permanent job, which is to hand over a
PICTURE.

Read rl/bridge.py's header first, then this one. This module replaces
that module's LAST STAGE, and the replacement is exactly one step wide.

WHAT WAS REFUTED, PRECISELY. Asked what to head for, the reasoner named
a real structure, correctly, and all four admitted frames genuinely
showed it -- from across the open ground. A frame's telemetry position
is WHERE THE AGENT STOOD WHILE LOOKING at the thing, so binding
nominated four places the agent had already been, and the run it drove
was worth zero progress. Downstream of that: per-frame scores are
POSE-DOMINATED (R^2 .014-.067, permutation p .03-1.00), marginalising
the pose out by spatial binning never beats the null (p .087-.87), and
the distilled potential built on those scores moved its own construct
and not the objective (scene advances 0 vs 0; exploration HALVED). One
operation died in all of that: TURNING THE REASONER'S WORDS INTO A
COORDINATE.

WHAT SURVIVED, MEASURED. Recognition -- 6/6 rounds, from the agent's own
frames, under a template that names no game. Naming. And BINDING, at
~0.9 precision, which is what makes GROUNDING THE FILTER: ask for
objectives, bind each against the agent's own frames, and a hallucinated
objective binds to nothing and leaves. Nothing in this stack ever has to
judge whether the reasoner was RIGHT -- only whether the world contains
what it named. What is AT CHANCE is ranking: open-ended "which of these
shows the way onward" picked 6/4/4/1/8 over five draws of one eight-image
deck. NOTHING IN THIS MODULE RANKS.

WHY THE SAME REASONER IS LOAD-BEARING NOW. A goal-conditioned policy does
not need a coordinate. IT NEEDS A PICTURE -- and a picture is the one
thing this model produces reliably, by LOOKING. So the pipeline stops one
step before the step that failed:

  ELICIT  the agent's own frames -> the reasoner names, from its own
          priors, physical things an experienced player would go to.
  GROUND  each named thing is bound against a farthest-point deck of the
          agent's own frames by repeated yes/no votes, then by the
          inverse question. What binds to nothing is dropped.
  BOX     for what survives, ask WHERE it is in the frames that bound.
          A box is LOCALISATION -- binding with coordinates -- not a
          preference judgement. A box that fills the frame, or that does
          not parse, is a refusal to localise and is dropped.
  EMIT    an `rl.goals.Goal`: the frame's own pixels, downscaled by the
          SAME transform the policy's observation goes through, beside
          the ring-2 state that frame was captured at. source="reasoner".

NOBODY CHOOSES AMONG THE SURVIVORS HERE. Every grounded objective becomes
a goal, every goal becomes a Director task, and the DIRECTOR allocates
between them on measured Beta posteriors -- 4p(1-p) to the frontier,
spot-checks for the mastered, shelving for whatever stops getting closer.
That is the honest selector, it is already built, and it is the reason
this module is allowed to have no opinion.

THE PIXELS ARE THE WHOLE FRAME, NOT THE CROP; THE BOX IS SPENT ON
SELECTION AND EVIDENCE. Three reasons, heaviest first:
  1. ~80% of the goals this policy trains against are HINDSIGHT goals,
     and a hindsight goal is an observation the agent stored -- a whole
     view. ONE encoder reads both kinds. A crop is a second image
     distribution for the same input, and the reasoner's goals would be
     the rare half of it: precisely where a learned encoder generalises
     worst.
  2. A goal's pixels and its position must describe the SAME state. The
     frame's position is where the CAMERA was. Crop it and the picture
     says "the thing, close up" while the state still says "standing
     back here" -- the two halves of the goal disagree, which is the
     refuted failure wearing a new hat.
  3. The box is not wasted by being unspent on pixels. Box AREA measures
     apparent size, apparent size goes as 1/distance (the prominence
     result, used the one way it survives: for a referent already
     close), so among the frames that bound, the LARGEST box was taken
     CLOSEST to the thing. That picks the nearest of the places the
     agent has stood while looking instead of an arbitrary one -- a
     direct repair of the measured failure. Area is also invariant to
     whichever axis order the model answered in, and a crop is not.
  `emit_crop` exists and defaults False, so the alternative costs a flag
  rather than a rewrite.

UNMEASURED, SAID OUT LOUD: this model's BOXES have never been scored in
this repo. Every box path degrades to the binding vote alone when no box
parses, so a useless box model costs a few hundred async calls and
changes nothing else. The A/B against `NoveltyGoalSetter` is what
measures whether any of it was worth the calls.

COLD START -- tick 0, empty everything. The deck is empty, so all three
setters propose nothing and the run is goal-free until the experience log
has frames. That is not a hole: hindsight (rl.goals) manufactures goals
out of the agent's own windows from the first stored sequence, and this
module only ever ADDS goals nobody would otherwise have. A run whose
reasoner never answers is a run with hindsight goals only, which is the
control arm, which is a valid run.
"""

from __future__ import annotations

import math
import re
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from rl.bridge import (
    BIND_TEMPLATE, INVERSE_TEMPLATE, RELEVANCE_TEMPLATE, VoteClient, digest,
    normalise)
from rl.experience import ExperienceDeck, ExperienceRow
from rl.goals import Goal

# ---------------------------------------------------------------------
# Templates. Like the bridge's, these name no game, no object, no goal.
# The whole of the human contribution to the agent's game knowledge is
# the shape of these three questions.
# ---------------------------------------------------------------------

# ELICIT. Deliberately NOT "what should the player head for" (the
# bridge's PLAN_TEMPLATE, kept for the control arm): a goal image can
# show something to enter, touch or climb, not only something to walk
# at. The two hard constraints are that the answer be PHYSICAL and
# VISIBLE, because the next stage has to find it in a picture and the
# stage after that has to draw a box round it.
OBJECTIVE_TEMPLATE = (
    "The attached {n} images are places a player has actually stood in "
    "one video game. If you recognise the game, name it. Then, from your "
    "own knowledge of that game, list what an experienced player would DO "
    "NEXT from here -- most immediate first. Every item must be a "
    "physical thing in the 3D world that would be visible on screen and "
    "that a player could stand at, enter, climb or touch. Never an "
    "interface element, never an abstract instruction, never a button "
    "press. Reply as:\n"
    "GAME: <name or unknown>\n"
    "1. <thing to reach>\n2. <thing>\n3. <thing>\n4. <thing>"
)

# BOX. Localisation, in a resolution-free coordinate system so the
# answer does not depend on the frame size the log happened to store.
BOX_TEMPLATE = (
    "Where is {statement} in this image? Reply with exactly four "
    "integers separated by spaces -- left top right bottom -- as a box "
    "in a 0 to 1000 coordinate system, where 0 0 is the top left corner "
    "and 1000 1000 is the bottom right corner. If it is not visible in "
    "this image, reply with exactly NONE."
)

BOX_SCALE = 1000.0

_NUMBERED = re.compile(r"^\s*(\d{1,2})[.)]\s*(.+)$")
_BOX = re.compile(r"(\d{1,4})\D+(\d{1,4})\D+(\d{1,4})\D+(\d{1,4})")


def parse_box(reply: str) -> tuple[float, float, float, float] | None:
    """Four integers in [0, 1000] -> a box in FRACTIONS, or None.

    None is a first-class answer, not a failure: "not visible" is what
    the template asks for when the thing is absent, and an unparseable
    reply is treated the same way. The caller must degrade, never guess.
    """

    match = _BOX.search(reply or "")
    if match is None:
        return None
    values = [int(v) for v in match.groups()]
    if max(values) > BOX_SCALE:
        return None
    x0, y0, x1, y1 = (v / BOX_SCALE for v in values)
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1, y1)


def consensus_box(boxes: Sequence) -> tuple[float, float, float, float] | None:
    """Coordinatewise MEDIAN over votes.

    Temperature 1.0 is mandatory for this model (greedy degenerates), so
    one box is a draw and not an answer -- the same reason the bridge
    votes its yes/no questions. The median, not the mean: one wild box
    out of three must not drag the consensus with it.
    """

    kept = [b for b in boxes if b is not None]
    if not kept:
        return None
    return tuple(float(v) for v in np.median(
        np.asarray(kept, dtype=np.float64), axis=0))


def box_area(box) -> float:
    return 0.0 if box is None else float((box[2] - box[0]) * (box[3] - box[1]))


def frontier_scene(deck: ExperienceDeck, minimum: int = 1) -> tuple | None:
    """The most recently discovered scene the deck knows enough about.

    Deepest-first is the only ordering available without game knowledge,
    and it is the right one: the newest scene is the frontier of the
    scene graph.
    """

    counts = deck.scenes()
    for scene in reversed(deck.discovery_order()):
        if counts.get(scene, 0) >= minimum:
            return scene
    return None


def goal_pixels(frame: Path, size: int, box=None) -> np.ndarray:
    """A stored frame, as an image of exactly the policy's own shape.

    The transform is IMPORTED, not re-implemented: a goal image that went
    through a different resize than the observation would hand one
    encoder two image distributions, and the difference would be
    invisible until it showed up as a goal the policy cannot recognise.
    The import is local so this module stays importable without the
    native substrate on the path.
    """

    from PIL import Image

    from rl.vecenv import downscale

    image = Image.open(frame).convert("RGB")
    if box is not None:
        # Square crop about the box centre, clamped: the observation is
        # square, so cropping a rectangle would change the aspect
        # squashing and make the goal image a different kind of picture
        # again. Off by default -- see the header.
        width, height = image.size
        cx = 0.5 * (box[0] + box[2]) * width
        cy = 0.5 * (box[1] + box[3]) * height
        half = 0.5 * max((box[2] - box[0]) * width, (box[3] - box[1]) * height)
        half = max(half, 8.0)
        left = int(max(0, min(width - 2 * half, cx - half)))
        top = int(max(0, min(height - 2 * half, cy - half)))
        side = int(min(2 * half, width, height))
        image = image.crop((left, top, left + side, top + side))
    return downscale(np.asarray(image, dtype=np.uint8), int(size))


# ---------------------------------------------------------------------
# The interface. Three implementations, one signature: `config.goal_selector`
# switches between them and NOTHING ELSE in the run differs. That is the
# whole point of the A/B, so the signature is the contract.
# ---------------------------------------------------------------------

class GoalSetter:
    """Proposes goals from the agent's own experience. Never ranks them.

    Subclasses implement `propose`. Everything shared lives here so the
    two arms cannot drift apart in the parts that are supposed to be
    identical: the image transform, the separation rule, and the report.
    """

    name = "setter"

    def __init__(self, obs_size: int = 0, min_separation: float = 400.0,
                 log=None) -> None:
        self.obs_size = int(obs_size)
        self.min_separation = float(min_separation)
        self.log = log or (lambda message: None)
        self.last_report: dict = {}

    # -- the one method the run calls -----------------------------------
    def propose(self, deck: ExperienceDeck, scene: tuple | None = None,
                existing: Sequence[Goal] = (), seed: int = 0) -> list[Goal]:
        raise NotImplementedError

    # -- shared machinery -------------------------------------------------
    def _goal(self, row: ExperienceRow, source: str, label: str,
              box=None) -> Goal:
        return Goal(pixels=goal_pixels(row.frame, self.obs_size, box),
                    position=row.position, scene=row.scene, source=source,
                    label=label, tick=int(row.tick))

    #: Which goals a proposal has to differ from. SOURCE-SCOPED, and the
    #: reason is measured: on 2026-08-12 the reasoner ran beside the
    #: novelty minter, named four physical things, GROUND two of them to
    #: six and three of the agent's own frames respectively, and emitted
    #: NONE of them -- every one was inside 400 units of a goal the minter
    #: had already banked from the same stretch of play. A reasoner that
    #: binds successfully and proposes nothing is
    #: indistinguishable, in the summary, from a reasoner that binds
    #: nothing, and an A/B on the reasoner would have silently become two
    #: control arms. A goal named by a reasoner and a goal minted from a
    #: visit count are different objects and do not crowd each other out.
    source_scoped_separation = True

    def _far_enough(self, row: ExperienceRow, kept: Sequence[Goal],
                    source: str = "") -> bool:
        """A new goal must differ from every goal already held LIKE IT.

        Without this a refresh re-proposes the goal it proposed last
        time -- the reasoner is stable, so it names the same thing --
        and the Director ends up allocating between duplicates, which
        splits one posterior into several and slows every estimate down.
        """

        for other in kept:
            if (self.source_scoped_separation and source
                    and other.source != source):
                continue
            if tuple(other.scene) != tuple(row.scene):
                continue
            if len(other.position) != len(row.position):
                continue
            if math.dist(other.position, row.position) < self.min_separation:
                return False
        return True

    def report(self) -> dict:
        return dict(self.last_report)


class NullGoalSetter(GoalSetter):
    """Proposes nothing, ever.

    The honest "this run's goals come from hindsight alone" setting, and
    the control for any comparison whose variable is not the setter.
    """

    name = "none"

    def propose(self, deck: ExperienceDeck, scene=None,
                existing: Sequence[Goal] = (), seed: int = 0) -> list[Goal]:
        self.last_report = {"setter": self.name, "proposed": 0}
        return []


class NoveltyGoalSetter(GoalSetter):
    """THE A/B CONTROL: goals from the agent's own least-visited experience.

    No reasoner anywhere in this path. It draws from the SAME deck, emits
    the SAME type, at the SAME cap, through the SAME image transform and
    the SAME separation rule as the reasoner arm -- the only thing that
    differs is the rule that picks the rows, which is the thing under
    test.

    "Least visited" is counted over the deck itself, in cells of the same
    size the reward's count-based novelty uses, rather than off the live
    NoveltyCounts: both arms then see exactly one pool of experience, and
    a difference in outcome cannot come from one arm having been shown
    more of the run than the other.
    """

    name = "novelty"

    def __init__(self, obs_size: int, cell: float = 200.0, count: int = 4,
                 min_separation: float = 400.0, log=None) -> None:
        super().__init__(obs_size, min_separation, log)
        if not (cell > 0):
            raise ValueError("novelty cell size must be positive")
        self.cell = float(cell)
        self.count = int(count)

    def _cell(self, row: ExperienceRow) -> tuple:
        return (row.scene,) + tuple(int(math.floor(v / self.cell))
                                    for v in row.position)

    def propose(self, deck: ExperienceDeck, scene=None,
                existing: Sequence[Goal] = (), seed: int = 0) -> list[Goal]:
        started = time.perf_counter()
        scene = tuple(scene) if scene is not None else frontier_scene(deck, 1)
        self.last_report = {"setter": self.name,
                            "scene": None if scene is None else list(scene)}
        if scene is None:
            return []
        rows = deck.in_scene(scene).rows
        if not rows:
            self.last_report["reason"] = "no_frames"
            return []
        counts: dict[tuple, int] = {}
        for row in rows:
            key = self._cell(row)
            counts[key] = counts.get(key, 0) + 1
        # Least-visited cell first. The shuffle before the sort is the
        # tie-break: whole runs of rows share a cell count, and taking
        # them in log order would return one contiguous stretch of one
        # trajectory instead of a spread over the thin parts of the map.
        rng = np.random.default_rng(seed)
        order = list(rng.permutation(len(rows)))
        order.sort(key=lambda i: counts[self._cell(rows[i])])
        kept: list[Goal] = list(existing)
        goals: list[Goal] = []
        visits: list[int] = []
        for index in order:
            row = rows[int(index)]
            if not self._far_enough(row, kept, "novelty"):
                continue
            goal = self._goal(row, "novelty",
                              "a place this run has hardly ever been")
            goals.append(goal)
            kept.append(goal)
            visits.append(counts[self._cell(row)])
            if len(goals) >= self.count:
                break
        self.last_report.update({
            "frames": len(rows), "cells": len(counts),
            "proposed": len(goals), "visits": visits,
            "wall_s": round(time.perf_counter() - started, 2)})
        self.log(f"goals: {len(goals)} from {len(counts)} cells "
                 f"over {len(rows)} frames (novelty)")
        return goals


@dataclass
class GoalSetterSettings:
    """Call budget and admission thresholds for the reasoner arm.

    Throughput is not a constraint (0.5-1.8 s/call with 12 images,
    ~170 ms/frame batched), so the defaults spend ~300 calls per refresh
    and the reasoner stays off the control loop regardless.
    """

    min_frames: int = 8
    elicit_rounds: int = 4
    elicit_deck: int = 8
    max_objectives: int = 4
    candidates: int = 16
    coarse_votes: int = 3
    bind_p: float = 0.6
    box_frames: int = 4
    box_votes: int = 3
    box_min_area: float = 0.002       # ~14x14 px of a 320x240 frame
    box_max_area: float = 0.9         # a whole-frame box is not a location
    admit_inverse: float = 0.5
    # OFF by default, and that is a decision, not an oversight. The
    # bridge spent votes asking whether reaching a bound thing was a step
    # toward progress -- an unmeasured judgement adjacent to ranking. The
    # goal stack has a MEASURED filter downstream that the bridge did not
    # have: a goal nobody ever reaches accumulates a Beta posterior near
    # zero and the Director defunds and then shelves it. Pay for the
    # measurement instead of the opinion.
    admit_relevance: float = 0.0
    goals_per_objective: int = 1
    emit_crop: bool = False


class GemmaGoalSetter(GoalSetter):
    """ELICIT -> GROUND -> BOX -> EMIT, entirely from generic templates.

    The reasoner is asked to NAME things, to say whether a named thing is
    in a picture, and to say WHERE in the picture it is. Those are the
    operations the record says it can do. It is never asked to choose, to
    rank, or to judge progress.
    """

    name = "reasoner"

    def __init__(self, client: VoteClient, obs_size: int,
                 settings: GoalSetterSettings | None = None,
                 min_separation: float = 400.0, log=None) -> None:
        super().__init__(obs_size, min_separation, log)
        self.client = client
        self.settings = settings or GoalSetterSettings()

    # -- stage 1: the reasoner's own objectives ---------------------------
    def elicit(self, deck: ExperienceDeck, seed: int) -> list[str]:
        """What an experienced player would do next, in its own words."""

        settings = self.settings
        pool = deck.spread(settings.elicit_deck * settings.elicit_rounds,
                           seed=seed)
        if not pool:
            return []
        weights: dict[str, float] = {}
        surface: dict[str, str] = {}
        games: list[str] = []
        for index in range(settings.elicit_rounds):
            frames = [row.frame for row in pool[index::settings.elicit_rounds]
                      ][:settings.elicit_deck]
            if not frames:
                continue
            reply = self.client.ask(
                frames, OBJECTIVE_TEMPLATE.format(n=len(frames)), 256,
                salt=f"elicit-{seed}-{index}")
            for line in reply.splitlines():
                if line.strip().upper().startswith("GAME:"):
                    games.append(line.split(":", 1)[1].strip())
                    continue
                match = _NUMBERED.match(line)
                if not match:
                    continue
                text = match.group(2).strip().rstrip(".")
                if len(text) < 4 or len(text) > 120:
                    continue
                key = normalise(text)
                if not key:
                    continue
                # The reasoner's own ordering CAPS THE CALL BUDGET and
                # decides nothing else: grounding decides which
                # objectives survive, and the Director decides which
                # survivor gets practised. Ranking is at chance and is
                # never allowed to select here.
                weights[key] = weights.get(key, 0.0) + \
                    1.0 / float(max(1, int(match.group(1))))
                surface.setdefault(key, text)
        self.last_report["games"] = games
        ranked = sorted(weights.items(), key=lambda kv: -kv[1])
        return [surface[key] for key, _w in ranked[:settings.max_objectives]]

    # -- stages 2-4: ground, box, emit --------------------------------------
    def propose(self, deck: ExperienceDeck, scene=None,
                existing: Sequence[Goal] = (), seed: int = 0) -> list[Goal]:
        settings = self.settings
        started = time.perf_counter()
        calls_before = self.client.calls
        scene = tuple(scene) if scene is not None \
            else frontier_scene(deck, settings.min_frames)
        self.last_report = {"setter": self.name,
                            "scene": None if scene is None else list(scene)}
        if scene is None:
            return []
        in_scene = deck.in_scene(scene)
        self.last_report["n_frames"] = len(in_scene)
        if len(in_scene) < settings.min_frames:
            self.log(f"goals: only {len(in_scene)} frames in scene {scene}")
            self.last_report["reason"] = "too_few_frames"
            return []

        objectives = self.elicit(in_scene, seed)
        self.last_report["objectives"] = list(objectives)
        if not objectives:
            self.log("goals: the reasoner named nothing")
            self.last_report["reason"] = "nothing_named"
            return []
        self.log(f"goals: {len(objectives)} objectives; "
                 f"game={self.last_report.get('games', [])[:1]}")

        candidates = in_scene.spread(settings.candidates, seed=seed + 2)
        kept: list[Goal] = list(existing)
        goals: list[Goal] = []
        rows: list[dict] = []
        for text in objectives:
            record = self._one_objective(text, candidates, seed)
            rows.append(record)
            for entry in record["frames"][:settings.goals_per_objective]:
                row = entry.pop("row")
                if not self._far_enough(row, kept, "reasoner"):
                    entry["emitted"] = "too_close_to_a_goal_already_held"
                    continue
                goal = self._goal(
                    row, "reasoner", text,
                    box=entry["box"] if settings.emit_crop else None)
                goals.append(goal)
                kept.append(goal)
                entry["emitted"] = True
            for entry in record["frames"]:
                entry.pop("row", None)
        self.last_report.update({
            "grounded": rows, "proposed": len(goals),
            "calls": self.client.calls - calls_before,
            "wall_s": round(time.perf_counter() - started, 1)})
        self.log(f"goals: proposed {len(goals)} "
                 f"in {self.last_report['calls']} calls, "
                 f"{self.last_report['wall_s']}s")
        return goals

    def _one_objective(self, text: str, candidates: list[ExperienceRow],
                       seed: int) -> dict:
        """Ground one named thing, then localise it. No comparison to any
        other objective happens here or anywhere else in this module."""

        settings = self.settings
        tag = digest(text)
        prompt = BIND_TEMPLATE.format(statement=text)
        scored = [(self.client.fraction(row.frame, prompt,
                                        settings.coarse_votes,
                                        f"bind-{seed}-{tag}-{index}"), row)
                  for index, row in enumerate(candidates)]
        scored.sort(key=lambda item: -item[0])
        bound = [(p, row) for p, row in scored if p >= settings.bind_p]
        record: dict = {"objective": text,
                        "top": round(scored[0][0], 3) if scored else 0.0,
                        "bound": len(bound), "frames": []}
        if not bound:
            # GROUNDING IS THE FILTER. A hallucinated objective binds to
            # nothing in the agent's own frames and leaves without any
            # judgement of whether the reasoner was right.
            self.log(f"  '{text[:52]}' bound to nothing (top "
                     f"{record['top']:.2f})")
            record["reason"] = "no_binding"
            return record
        for index, (p, row) in enumerate(bound[:settings.box_frames]):
            inverse = 1.0 - self.client.fraction(
                row.frame, INVERSE_TEMPLATE.format(statement=text),
                settings.coarse_votes, f"inv-{seed}-{tag}-{index}")
            if inverse < settings.admit_inverse:
                continue
            relevance = None
            if settings.admit_relevance > 0.0:
                relevance = self.client.fraction(
                    row.frame, RELEVANCE_TEMPLATE.format(statement=text),
                    settings.coarse_votes, f"rel-{seed}-{tag}-{index}")
                if relevance < settings.admit_relevance:
                    continue
            box = consensus_box([
                parse_box(self.client.ask(
                    [row.frame], BOX_TEMPLATE.format(statement=text), 24,
                    f"box-{seed}-{tag}-{index}-{vote}"))
                for vote in range(settings.box_votes)])
            area = box_area(box)
            if box is not None and not (settings.box_min_area <= area
                                        <= settings.box_max_area):
                # Too small to be the thing, or so large it is a refusal
                # to localise. Keep the frame -- it bound -- and drop the
                # box, which only costs it the closeness ordering.
                box, area = None, 0.0
            record["frames"].append({
                "frame": row.frame.name, "tick": int(row.tick),
                "p": round(p, 3), "inverse": round(inverse, 3),
                "relevance": (None if relevance is None
                              else round(relevance, 3)),
                "box": None if box is None else [round(v, 3) for v in box],
                "area": round(area, 4), "row": row})
        # CLOSEST FIRST, and closeness is apparent SIZE. Frames whose box
        # parsed outrank frames whose box did not; among those, the
        # binding vote breaks the tie. This is a measurement of the
        # reasoner's localisation output, never a preference it stated.
        record["frames"].sort(key=lambda entry: (-entry["area"], -entry["p"]))
        best = record["frames"][0]["area"] if record["frames"] else 0.0
        self.log(f"  '{text[:52]}' bound {len(bound)}/{len(candidates)}, "
                 f"kept {len(record['frames'])}, best area {best}")
        return record


# ---------------------------------------------------------------------
# THE FRONTIER SETTER, and the A/B that isolates the chooser
# ---------------------------------------------------------------------
# The 2026-08-12 A/B varied the CANDIDATE SET and the CHOOSER at once:
# the control ranked every row of the deck by visit count, the reasoner
# bound objectives against a farthest-point spread of the same deck. Both
# could select BACKWARD -- into the middle of the region already covered
# -- and the reasoner arm's coverage fell 29%. Nothing in that design
# could tell "the reasoner chooses badly" from "the reasoner was handed a
# different menu".
#
# Here the menu is one object (rl.frontier), computed ONCE per refresh
# and handed to whichever chooser the run configures. A chooser sees only
# edge-of-experience states, so selecting backward is not available to
# either arm, and the only thing that varies is which edge state gets
# picked. That is the comparison this program has owed itself.


class GoalChooser:
    """Picks `count` of the frontier's candidates. Reports why."""

    name = "chooser"

    def __init__(self, log=None) -> None:
        self.log = log or (lambda message: None)
        self.last_report: dict = {}

    def choose(self, candidates, deck: ExperienceDeck, count: int,
               seed: int) -> list[tuple]:
        """-> [(candidate, label)], most wanted first."""

        raise NotImplementedError


class NoveltyChooser(GoalChooser):
    """THE CONTROL: least-visited first, over the frontier set.

    The frontier already ordered its candidates OUTWARD by depth, so a
    control that simply took the head of that list would be a depth
    chooser wearing a control's name and the A/B would measure nothing.
    This re-sorts by the agent's own visit counts -- the exact rule the
    deck-wide control used -- so the two arms differ in the rule and not
    in the pool.
    """

    name = "novelty"

    def choose(self, candidates, deck: ExperienceDeck, count: int,
               seed: int) -> list[tuple]:
        rng = np.random.default_rng(seed)
        order = list(rng.permutation(len(candidates)))
        order.sort(key=lambda i: candidates[i].visits)
        picked = [(candidates[i],
                   "a place on the edge of what this run has seen")
                  for i in order[:count]]
        self.last_report = {
            "chooser": self.name, "offered": len(candidates),
            "picked": len(picked),
            "visits": [c.visits for c, _ in picked],
            "depth": [round(c.depth, 1) for c, _ in picked]}
        return picked


class BindingChooser(GoalChooser):
    """THE TREATMENT: the reasoner's knowledge, spent on the one operation
    it measurably does -- BINDING (~0.9 precision) -- and never on ranking
    (measured at chance, 6/4/4/1/8 over five draws of one deck).

    ELICIT an objective from the agent's own frames, then ask, of each
    FRONTIER frame and nothing else, "is this thing in this picture". A
    frontier frame that shows the objective is a place on the edge of
    experience FROM WHICH THE OBJECTIVE IS VISIBLE, and heading there is
    the knowledge picking a direction.

    WHEN THE OBJECTIVE IS VISIBLE NOWHERE ON THE FRONTIER the chooser
    DEFERS: it returns the control's own picks over the same candidates
    and counts the deferral. Hindsight expansion then continues until the
    frontier reaches somewhere the objective can be seen from, and the
    reasoner is asked again. This is deliberate and it is the honest
    shape of the claim: the reasoner may only ever choose AMONG places
    the agent can already reach, and it is refuted (findings.md) at
    naming a place it cannot. `reasoner_fraction` in the report is how
    much of the arm was actually treated; a run where it is near zero is
    two control arms and must be read as one.
    """

    name = "reasoner"

    def __init__(self, client: VoteClient, settings=None, log=None) -> None:
        super().__init__(log)
        self.client = client
        self.settings = settings or GoalSetterSettings()
        self.fallback = NoveltyChooser(log)

    def elicit(self, deck: ExperienceDeck, seed: int) -> list[str]:
        """Reuses GemmaGoalSetter's stage 1 verbatim -- same template,
        same votes, same weighting -- so the two reasoner paths cannot
        drift apart in the stage that is not under test."""

        proxy = GemmaGoalSetter(self.client, 1, self.settings, log=self.log)
        proxy.last_report = {}
        objectives = proxy.elicit(deck, seed)
        self.last_report["games"] = proxy.last_report.get("games", [])
        return objectives

    def choose(self, candidates, deck: ExperienceDeck, count: int,
               seed: int) -> list[tuple]:
        settings = self.settings
        started = time.perf_counter()
        calls_before = self.client.calls
        self.last_report = {"chooser": self.name, "offered": len(candidates)}
        if not candidates:
            return []
        objectives = self.elicit(deck, seed)
        self.last_report["objectives"] = list(objectives)
        bound: list[tuple] = []
        rows: list[dict] = []
        seen: set[int] = set()
        for text in objectives:
            tag = digest(text)
            prompt = BIND_TEMPLATE.format(statement=text)
            scored = [
                (self.client.fraction(c.row.frame, prompt,
                                      settings.coarse_votes,
                                      f"fbind-{seed}-{tag}-{i}"), i)
                for i, c in enumerate(candidates)]
            scored.sort(key=lambda item: -item[0])
            hits = [(p, i) for p, i in scored if p >= settings.bind_p]
            rows.append({"objective": text,
                         "top": round(scored[0][0], 3) if scored else 0.0,
                         "bound": len(hits)})
            if not hits:
                self.log(f"  '{text[:52]}' is visible from no frontier state "
                         f"(top {rows[-1]['top']:.2f})")
                continue
            for p, i in hits:
                if i in seen:
                    continue
                inverse = 1.0 - self.client.fraction(
                    candidates[i].row.frame,
                    INVERSE_TEMPLATE.format(statement=text),
                    settings.coarse_votes, f"finv-{seed}-{tag}-{i}")
                if inverse < settings.admit_inverse:
                    continue
                seen.add(i)
                bound.append((p, candidates[i], text))
                break
            if len(bound) >= count:
                break
        # DEPTH BREAKS THE TIE, NOT THE VOTE. Two frontier states that
        # both show the objective are both legal directions; the deeper
        # one is further out, and preferring it is the only ordering in
        # this module that is not a preference the reasoner stated.
        bound.sort(key=lambda item: -item[1].depth)
        picked = [(candidate, text) for _p, candidate, text in bound[:count]]
        deferred = 0
        if len(picked) < count:
            already = {id(c) for c, _ in picked}
            for candidate, label in self.fallback.choose(
                    candidates, deck, count, seed):
                if id(candidate) in already:
                    continue
                picked.append((candidate, label))
                deferred += 1
                if len(picked) >= count:
                    break
        self.last_report.update({
            "grounded": rows, "picked": len(picked),
            "by_reasoner": len(picked) - deferred, "deferred": deferred,
            "reasoner_fraction": (round((len(picked) - deferred)
                                        / max(1, len(picked)), 3)),
            "depth": [round(c.depth, 1) for c, _ in picked],
            "calls": self.client.calls - calls_before,
            "wall_s": round(time.perf_counter() - started, 1)})
        self.log(f"goals: {len(picked) - deferred} chosen by binding, "
                 f"{deferred} deferred to the control rule, "
                 f"{self.last_report['calls']} calls")
        return picked


class FrontierGoalSetter(GoalSetter):
    """Goals from the EDGE of experience, chosen by a pluggable chooser.

    One object owns the candidate set so both arms provably see the same
    one: `frontier_candidates` is called here, once, and the chooser is
    handed the result. Swapping the chooser is the A/B and swapping the
    supply is not something a run can do by accident.
    """

    name = "frontier"

    def __init__(self, chooser: GoalChooser, obs_size: int,
                 cell: float = 200.0, count: int = 4,
                 candidates: int = 24, min_exposure: int = 1,
                 min_separation: float = 400.0, metric_provider=None,
                 anchor_provider=None, log=None) -> None:
        super().__init__(obs_size, min_separation, log)
        self.chooser = chooser
        self.cell = float(cell)
        self.count = int(count)
        self.n_candidates = int(candidates)
        self.min_exposure = int(min_exposure)
        # Injected, never imported: the setter must work with no metric
        # and no anchor, which is the cold-start configuration.
        self.metric_provider = metric_provider or (lambda: None)
        self.anchor_provider = anchor_provider or (lambda scene: None)

    @property
    def chooser_name(self) -> str:
        return self.chooser.name

    @property
    def goal_source(self) -> str:
        """The provenance stamped on this setter's goals.

        NOT the bare chooser name, and the reason is measured. The
        separation rule is SOURCE-SCOPED, and `GoalMinter` emits its own
        cold-start provenance "novelty" continuously (rings.py). A
        chooser called "novelty" therefore had every one of its picks
        checked against the minter's whole bank and refused, while a
        chooser called "reasoner" -- a string the minter never emits --
        was checked only against its own and never refused. Measured on
        the first long arm: `refused_too_close: 4, proposed: 0` at EVERY
        refresh, 0 frontier goals in 31 minutes, while the reasoner arm
        would have run with a working supply. That is an A/B whose two
        arms differ in whether the mechanism under test is switched on,
        which is the exact failure findings.md records for the previous
        session, inverted onto the control. Namespacing makes the two
        arms symmetric by construction.
        """

        return f"frontier-{self.chooser.name}"

    def propose(self, deck: ExperienceDeck, scene=None,
                existing: Sequence[Goal] = (), seed: int = 0) -> list[Goal]:
        from rl.frontier import frontier_candidates, frontier_report

        started = time.perf_counter()
        scene = tuple(scene) if scene is not None else frontier_scene(deck, 1)
        self.last_report = {"setter": self.name, "chooser": self.chooser.name,
                            "scene": None if scene is None else list(scene)}
        if scene is None:
            self.last_report["reason"] = "no_scene"
            return []
        candidates = frontier_candidates(
            deck, scene, cell=self.cell, count=self.n_candidates,
            anchor=self.anchor_provider(scene), metric=self.metric_provider(),
            min_exposure=self.min_exposure, seed=seed)
        self.last_report["frontier"] = frontier_report(candidates)
        if not candidates:
            self.last_report["reason"] = "no_frontier"
            return []
        picked = self.chooser.choose(candidates, deck, self.count, seed)
        self.last_report["chooser_report"] = dict(
            getattr(self.chooser, "last_report", {}))
        kept: list[Goal] = list(existing)
        goals: list[Goal] = []
        refused = 0
        for candidate, label in picked:
            if not self._far_enough(candidate.row, kept, self.goal_source):
                refused += 1
                continue
            goal = self._goal(candidate.row, self.goal_source, label)
            goals.append(goal)
            kept.append(goal)
        self.last_report.update({
            "goal_source": self.goal_source,
            "proposed": len(goals), "refused_too_close": refused,
            "chosen_depth": [round(c.depth, 1) for c, _ in picked],
            "wall_s": round(time.perf_counter() - started, 2)})
        self.log(f"goals: {len(goals)} from a {len(candidates)}-state "
                 f"frontier ({self.chooser.name}), depth "
                 f"{self.last_report['frontier'].get('depth_mean')}")
        return goals


def load_goal_setter(name: str, obs_size: int, min_separation: float = 400.0,
                     cell: float = 200.0, count: int = 4,
                     settings: GoalSetterSettings | None = None, log=None,
                     supply: str = "deck", candidates: int = 24,
                     min_exposure: int = 1, metric_provider=None,
                     anchor_provider=None) -> GoalSetter:
    """Resolve a goal setter. `config.goal_selector` picks the CHOOSER and
    `config.goal_supply` picks the CANDIDATE SET -- two switches, because
    the previous A/B moved both at once and could not attribute either."""

    if name in ("none", "null"):
        return NullGoalSetter(log=log)
    if supply not in ("deck", "frontier"):
        raise KeyError(f"no goal supply named {supply!r}")
    if supply == "frontier":
        if name == "novelty":
            chooser: GoalChooser = NoveltyChooser(log=log)
        elif name in ("reasoner", "gemma"):
            from vlm import LlamaVLM

            chooser = BindingChooser(VoteClient(LlamaVLM(thinking=False)),
                                     settings=settings, log=log)
        else:
            raise KeyError(f"no goal chooser named {name!r}")
        return FrontierGoalSetter(
            chooser, obs_size, cell=cell, count=count, candidates=candidates,
            min_exposure=min_exposure, min_separation=min_separation,
            metric_provider=metric_provider, anchor_provider=anchor_provider,
            log=log)
    if name == "novelty":
        return NoveltyGoalSetter(obs_size, cell=cell, count=count,
                                 min_separation=min_separation, log=log)
    if name in ("reasoner", "gemma"):
        from vlm import LlamaVLM

        return GemmaGoalSetter(VoteClient(LlamaVLM(thinking=False)), obs_size,
                               settings=settings,
                               min_separation=min_separation, log=log)
    raise KeyError(f"no goal setter named {name!r}")


class AsyncGoalSetter:
    """Runs a goal setter off the control loop. The reasoner never blocks.

    Same shape as rl.bridge.AsyncNominator, with one difference that
    matters: `collect` returns a LIST, and an EMPTY LIST IS AN ANSWER --
    "the reasoner replied and nothing survived grounding" is a real
    outcome and must not read as "not finished yet". None means nothing
    has landed.

    `existing` is snapshotted on the CALLER's thread at request time: the
    goal bank keeps changing while the reasoner thinks, and the worker
    must not read a container the run is still writing to.
    """

    def __init__(self, setter: GoalSetter, log=None) -> None:
        self.setter = setter
        self.log = log or (lambda message: None)
        self._thread: threading.Thread | None = None
        self._result: list[Goal] | None = None
        self._error: str | None = None
        self._lock = threading.Lock()
        self.requests = 0
        self.completions = 0
        self.proposed = 0
        self.failures = 0
        self.reports: list[dict] = []

    @property
    def name(self) -> str:
        return self.setter.name

    @property
    def busy(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def request(self, deck: ExperienceDeck, scene, existing: Sequence[Goal],
                seed: int) -> bool:
        if self.busy:
            return False
        self.requests += 1
        frozen = tuple(existing)

        def work() -> None:
            try:
                goals = self.setter.propose(deck, scene, frozen, seed)
                with self._lock:
                    self._result = list(goals)
                    report = dict(getattr(self.setter, "last_report", {}))
                    if report:
                        self.reports.append(report)
            except Exception as error:      # keep practice alive
                with self._lock:
                    self._error = f"{type(error).__name__}: {error}"

        self._thread = threading.Thread(target=work, daemon=True,
                                        name="goalsetter")
        self._thread.start()
        return True

    def collect(self) -> list[Goal] | None:
        with self._lock:
            goals, self._result = self._result, None
            error, self._error = self._error, None
        if error is not None:
            self.failures += 1
            self.log(f"goals: proposal failed: {error}")
        if goals is not None:
            self.completions += 1
            self.proposed += len(goals)
        return goals

    def meta(self) -> dict:
        return {"setter": self.setter.name, "requests": self.requests,
                "completions": self.completions, "proposed": self.proposed,
                "failures": self.failures, "reports": self.reports}


__all__ = [
    "AsyncGoalSetter",
    "BOX_TEMPLATE",
    "BindingChooser",
    "FrontierGoalSetter",
    "GemmaGoalSetter",
    "GoalChooser",
    "NoveltyChooser",
    "GoalSetter",
    "GoalSetterSettings",
    "NoveltyGoalSetter",
    "NullGoalSetter",
    "OBJECTIVE_TEMPLATE",
    "box_area",
    "consensus_box",
    "frontier_scene",
    "goal_pixels",
    "load_goal_setter",
    "parse_box",
]
