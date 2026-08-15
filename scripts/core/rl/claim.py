"""Ring-1 claim runs (architecture v3 §1, §5, §8, rule 5).

Fresh power-on -> reset script -> the policy acts FROM PIXELS ONLY ->
scored. One result row per boot. No savestate is ever loaded here and
no reward is computed: the policy's only input is the downscaled frame
(rl.ring2.PolicyObservation), and every number in the score is produced
on the evaluator side.

Scoring is deliberately double-entry:
  telemetry   ground truth (ring-2, evaluator-side and disclosed):
              stars banked, deaths, levels visited, distance travelled;
  pixels      the retained instruments -- StarRead (E3v3: 0 false
              positives over 48.6k reads) and EyeLive death (E1: .994)
              -- which keep us honest about what is actually visible.

Arms:
  checkpoint  the learned policy from a saved checkpoint
  random      uniform factored actions -- the ring-1 random baseline
  babble      the arm-B babble distribution (the scripted BASELINE's
              own menu-clearing draw). NOT the full scripted castle-
              entry chain; that chain's fresh-boot rate is cited in the
              summary from findings.md, not re-run here.

  .venv/Scripts/python.exe scripts/core/rl/claim.py --arm random --boots 4
  .venv/Scripts/python.exe scripts/core/rl/claim.py \
      --checkpoint runs/v3/m1/checkpoints/latest.pt --boots 20 \
      --goals runs/v3/m1/checkpoints/goals
Out: runs/v3/<run>/claims/claim-<arm>-<stamp>.json

======================================================================
THE GOAL PATH AT CLAIM TIME (2026-08-12)
======================================================================
The policy is now conditioned on (pixels, goal) and BOTH ARE IMAGES
(rl.ring2). On a fresh boot there is no Director, no reasoner, no
reward and no telemetry, so the question this half of the file answers
is: where does the goal come from, and what makes that honest?

WHAT IT IS. A GOAL BANK saved during practice rides with the
checkpoint, exactly the way the weights do. A goal image is
PIXELS-DERIVED DATA -- the agent's own stored frame, or a crop a
reasoner drew a box on -- and handing a policy a picture is the same
class of act as handing it the convolutional filters it learned from
pictures. That is why it is legal in ring 1, and it is the ONLY reason.

WHAT WOULD BE CHEATING. Named here so it cannot happen by accident:

  1. HANDING THE POLICY A TELEMETRY COORDINATE. A goal's position and
     scene are ring 2. `GoalDeck` copies the bank's IMAGES and its
     provenance strings and nothing else, so the claim-time selector
     holds no coordinate it could leak even if a future edit tried:
     the ring-2 half of the bank is not readable from it at all.
  2. CHOOSING the goal from telemetry at claim time. The selector's
     only inputs are a PolicyObservation (pixels) and a count of
     decisions. This file opens the ring-2 channel exactly once, as
     the declared consumer "claim_scorer", and those samples go into
     the score and are never fed back into the selector or the policy.
  3. A REASONER IN THE LOOP. Nothing here calls a VLM, and the deck is
     fixed before the first power-on. A reasoner may have PRODUCED a
     goal image during practice; it may not be consulted during a
     claim, and a run whose deck contains reasoner-sourced goals says
     so in its report (GOAL_DISCLOSURE).
  4. A HAND-AUTHORED SEQUENCE. An ordered list of places typed by a
     human is a route (rule 3). The attempt order therefore comes from
     DATA: the bank's own insertion order -- which is the order the
     agent's experience produced the goals in -- or an `order.json`
     written beside the bank by a MEASUREMENT during practice, whose
     `source` string is reported.

WHEN TO ADVANCE, HONESTLY. Two modes, and today only one of them is
real:
  * `claim_goal_hold_ticks > 0`: a fixed decision budget per goal.
    Crude, needs no perception, and cannot lie about what it knows.
  * `claim_goal_hold_ticks == 0`: advance when the goal is ACHIEVED
    according to a pixels-only judgement. THERE IS NO HONEST PIXELS-
    ONLY ACHIEVEMENT TEST IN THIS REPO TODAY. The obvious candidate --
    "the current frame looks like the goal frame" in DINO space -- is
    the place-identity question this program already measured and
    refuted: place AUC 0.64 at any resolution (findings.md, 2026-08-07),
    i.e. a near-blind instrument, and a blind instrument wired to an
    advance rule silently hands the policy the wrong picture. The
    learned reachability metric (rl.reach) is not a candidate either:
    it consumes POSITIONS, which are ring 2. So the fixed budget is
    what runs, the budget defaults to an even split of the episode
    across the deck (a number derived from the deck, not typed), and
    the hook for the missing instrument is here and injected:

        ClaimGoalCourse(deck, n_envs, judge=my_head)
        # judge(observation: PolicyObservation) -> bool

    A latent reach head that answers that question from pixels drops
    in there without touching this file. Until one exists the report
    says `advance_rule: "fixed_budget"`, `achievement_measured: false`
    and `goals_achieved: null` -- unknown reported as unknown, never as
    a zero a reader would take for a measured failure.

COLD START. With no bank on disk (a fresh game, an untrained stack)
`--goals` resolves to nothing, every observation carries goal=None, and
the policy's learned "absent" token handles it -- the claim run is
exactly the run it was before goals existed. A checkpoint that is not
goal-conditioned refuses the deck outright rather than reporting goals
it structurally cannot see.
"""

from __future__ import annotations

import dataclasses
import json
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from rl.actions import N64_ACTION_SPEC, indices_to_factored  # noqa: E402
from rl.adapter import load_adapter  # noqa: E402
from rl.config import Config, parse_set_args  # noqa: E402
from rl.games.sm64 import NEUTRAL_ACTION, random_action  # noqa: E402
from rl.goals import GoalBank  # noqa: E402
from rl.reward import distance  # noqa: E402
from rl.ring2 import PolicyObservation  # noqa: E402
from rl.vecenv import PHASE_DEAD, PHASE_DONE, PHASE_PLAY, VecEnv  # noqa: E402

# The standing scripted BASELINE, cited not re-run (findings.md,
# 2026-08-08): the frozen Phase-2 castle-entry chain reached the castle
# interior on 16/20 fresh boots, vs .111 for a budget-matched decoy.
SCRIPTED_BASELINE = {
    "what": "frozen scripted castle-entry chain (attempt2 + entrychain "
            "+ MenuPolicy + servo2 + point_live)",
    "fresh_boot_entry_rate": 0.800,
    "n_boots": 20,
    "null_rate": 0.111,
    "measured": "2026-08-08",
    "note": "cited from findings.md; not re-run by this runner",
}

# Goal provenances the agent produced OUT OF ITS OWN PLAY. Everything
# else in rl.goals.GOAL_SOURCES arrived from somewhere it did not earn.
# "portal" is deliberately NOT here: a portal memory may have been
# seeded from logs the frozen scripted BASELINE produced
# (rl/seed_portals.py) and this runner cannot tell a seeded record from
# one the agent minted, so it declines to credit either.
AGENT_MINTED_GOAL_SOURCES = ("hindsight", "novelty", "ring", "frontier",
                             "claim")

GOAL_DISCLOSURE = (
    "A goal image is pixels-derived data and rides with the checkpoint "
    "exactly as the weights do, which is why it is legal in ring 1. It "
    "is NOT competence. A goal the agent did not mint from its own play "
    "-- a reasoner's crop, a bank seeded from a corpus the frozen "
    "scripted BASELINE produced -- is DATA, and no capability claim may "
    "credit it: the headline may credit only the component that varied. "
    "goal_sources below reports the provenance of every goal handed out "
    "and given_goal_sources names the ones that carry this caveat.")


def log(message: str) -> None:
    print(f"[claim {time.strftime('%H:%M:%S')}] {message}", flush=True)


class BootScore:
    """Evaluator-side scoring of one ring-1 boot."""

    def __init__(self, boot_id: str, arm: str) -> None:
        self.boot_id = boot_id
        self.arm = arm
        self.reached_world = False
        self.reset_ticks: int | None = None
        self.ticks = 0
        self.start_position: tuple[float, ...] | None = None
        self.max_displacement = 0.0
        self.path_length = 0.0
        self.previous_position: tuple[float, ...] | None = None
        self.scenes: list[list[int]] = []
        self.start_stars = 0
        self.max_stars = 0
        self.telemetry_deaths = 0
        self.was_dead = False
        self.pixel_star_events = 0
        self.pixel_death_events = 0
        self.pixel_instruments = False
        self.final_scene: tuple[int, ...] = ()
        self.last_death_tick = -10 ** 9
        self.last_scene_change_tick = -10 ** 9
        self.in_world_now = False

    def star_read_allowed(self) -> bool:
        """StarRead's documented gating: in-world keyframe cadence only,
        clear of a recent death or scene transition (eye.StarRead)."""

        return (self.in_world_now
                and self.ticks % 20 == 0
                and self.ticks - self.last_death_tick > 240
                and self.ticks - self.last_scene_change_tick > 60)

    def observe(self, state) -> None:
        if not state.valid:
            return
        self.ticks += 1
        self.in_world_now = bool(state.in_world)
        scene = list(state.scene)
        if not self.scenes or self.scenes[-1] != scene:
            if self.scenes:
                self.last_scene_change_tick = self.ticks
            self.scenes.append(scene)
        self.final_scene = state.scene
        if state.counters:
            if not self.reached_world:
                self.start_stars = int(state.counters[0])
            self.max_stars = max(self.max_stars, int(state.counters[0]))
        if state.in_world and not self.reached_world:
            self.reached_world = True
            self.start_position = state.position
        if state.in_world and self.start_position is not None:
            self.max_displacement = max(
                self.max_displacement,
                distance(state.position, self.start_position))
            if self.previous_position is not None:
                self.path_length += distance(state.position,
                                             self.previous_position)
            self.previous_position = state.position
        if not state.alive and not self.was_dead:
            self.telemetry_deaths += 1
            self.last_death_tick = self.ticks
        self.was_dead = not state.alive

    def row(self) -> dict:
        return {
            "boot_id": self.boot_id, "arm": self.arm,
            "reached_world": self.reached_world,
            "reset_ticks": self.reset_ticks,
            "play_ticks": self.ticks,
            "stars_start": self.start_stars,
            "stars_max": self.max_stars,
            "stars_gained": max(0, self.max_stars - self.start_stars),
            "success": bool(self.max_stars > self.start_stars),
            "telemetry_deaths": self.telemetry_deaths,
            "max_displacement": round(self.max_displacement, 1),
            "path_length": round(self.path_length, 1),
            "scenes": self.scenes,
            "final_scene": list(self.final_scene),
            "n_scene_changes": max(0, len(self.scenes) - 1),
            "pixel_instruments": self.pixel_instruments,
            "pixel_star_events": self.pixel_star_events,
            "pixel_death_events": self.pixel_death_events,
        }


# --------------------------------------------------------------------------
# the goal deck: the pixels-side half of a saved goal bank
# --------------------------------------------------------------------------
class GoalDeck:
    """Goal IMAGES in a data-derived order. The ring-2 half stays behind.

    Built once, before the first power-on, by copying out of a
    `rl.goals.GoalBank`: the pixels, the provenance string, the label,
    and nothing else. A `Goal`'s position and scene are ring-2 training
    labels and they are deliberately NOT copied -- the claim-time
    selector cannot read a coordinate because it does not hold one.

    The ORDER is data, never a human's sequence (rule 3). By default it
    is the bank's own insertion order, which is the order the agent's
    experience produced the goals in. A practice run that MEASURED an
    ordering writes `order.json` beside the bank:

        {"order": [7, 0, 3, ...], "source": "reach_from_boot_anchor"}

    and this reads it, validates every index, and reports `source`.
    """

    __slots__ = ("images", "sources", "labels", "banks", "order_source",
                 "path", "obs_size")

    def __init__(self, images, sources, labels, banks, order_source: str,
                 path: Path | None = None) -> None:
        self.images = list(images)
        self.sources = list(sources)
        self.labels = list(labels)
        self.banks = list(banks)
        self.order_source = str(order_source)
        self.path = None if path is None else Path(path)
        self.obs_size = int(self.images[0].shape[0]) if self.images else 0

    def __len__(self) -> int:
        return len(self.images)

    @classmethod
    def from_bank(cls, bank: GoalBank, order: list[int] | None = None,
                  order_source: str = "bank_order",
                  path: Path | None = None) -> "GoalDeck":
        if order is None:
            order = list(range(len(bank)))
            order_source = "bank_order"
        seen: set[int] = set()
        clean: list[int] = []
        for raw in order:
            index = int(raw)
            if 0 <= index < len(bank) and index not in seen:
                seen.add(index)
                clean.append(index)
        images, sources, labels = [], [], []
        for index in clean:
            goal = bank.get(index)
            # ONE attribute of the ring-2 half is read here and it is
            # the provenance string, because the disclosure is built
            # from it. Position and scene are never touched.
            images.append(np.ascontiguousarray(bank.image(index),
                                               dtype=np.uint8))
            sources.append(str(goal.source))
            labels.append(str(goal.label))
        return cls(images, sources, labels, clean, order_source, path)

    def image(self, position: int) -> np.ndarray | None:
        if 0 <= position < len(self.images):
            return self.images[position]
        return None

    def describe(self, position: int) -> dict:
        return {"deck_index": int(position),
                "bank_index": int(self.banks[position]),
                "source": self.sources[position],
                "label": self.labels[position]}

    def source_counts(self) -> dict:
        counts: dict[str, int] = {}
        for source in self.sources:
            counts[source] = counts.get(source, 0) + 1
        return dict(sorted(counts.items()))

    def given_sources(self) -> list[str]:
        """Provenances in this deck that no claim may credit."""

        return sorted({source for source in self.sources
                       if source not in AGENT_MINTED_GOAL_SOURCES})


def read_order(directory: Path, count: int) -> tuple[list[int] | None, str]:
    """A measured attempt order saved beside the bank, or the bank's own.

    Refuses anything that is not a list of in-range integers: a bad
    order file is a silently different experiment, and the bank's own
    order is always a valid fallback.
    """

    path = Path(directory) / "order.json"
    if not path.exists():
        return None, "bank_order"
    try:
        blob = json.loads(path.read_text(encoding="ascii"))
        order = [int(v) for v in blob["order"]]
        source = str(blob.get("source", "order.json"))
    except Exception as error:
        log(f"ignoring {path} ({type(error).__name__}: {error})")
        return None, "bank_order"
    if not order or any(not 0 <= v < count for v in order):
        log(f"ignoring {path}: indices outside the bank of {count}")
        return None, "bank_order"
    return order, source


def resolve_goal_dir(config: Config, checkpoint: Path | None,
                     explicit: str | None) -> tuple[Path | None, str]:
    """Where the deck comes from. Explicit path, config, then the
    checkpoint's own neighbourhood -- goals ride WITH the weights."""

    def usable(candidate: Path) -> bool:
        candidate = Path(candidate)
        return ((candidate / "goals.npz").exists()
                and (candidate / "goals.jsonl").exists())

    named = explicit if explicit else (config.claim_goals or "")
    if named:
        path = Path(named)
        if not usable(path):
            raise FileNotFoundError(
                f"no goal bank at {path} (goals.npz + goals.jsonl); a claim "
                f"run asked for goals and must not silently run without one")
        return path, "explicit"
    if checkpoint is not None:
        for candidate, why in ((Path(checkpoint).parent / "goals",
                                "beside the checkpoint"),
                               (Path(checkpoint).parent.parent / "goals",
                                "run directory")):
            if usable(candidate):
                return candidate, why
    return None, "none"


class ClaimGoalCourse:
    """Which goal image each instance is holding, and when it changes.

    PIXELS-SIDE ONLY. Its inputs are the deck (images), a
    PolicyObservation, and a decision count. It never opens the ring-2
    channel, and there is nothing in `deck` for it to open.

    `judge(observation) -> bool` is the injected pixels-only achievement
    test. None -- today's state -- means the fixed decision budget is
    the whole rule; see the module header for why nothing in this repo
    is honest enough to fill that slot yet. When a judge IS injected the
    budget stays on as a backstop, because a judge that never fires
    would otherwise pin the fleet to goal 0 for the whole episode.
    """

    __slots__ = ("deck", "n_envs", "judge", "hold_ticks", "budget_default",
                 "cursor", "ticks", "achieved", "handed", "advances",
                 "judge_failures", "judge_calls")

    def __init__(self, deck: GoalDeck, n_envs: int, hold_ticks: int = 0,
                 episode_ticks: int = 3000, judge=None) -> None:
        self.deck = deck
        self.n_envs = int(n_envs)
        self.judge = judge
        requested = int(hold_ticks)
        # A budget nobody typed: the episode split evenly over the deck,
        # so the whole deck is attempted inside one claim episode.
        self.hold_ticks = (requested if requested > 0 else
                           max(1, int(episode_ticks) // max(1, len(deck))))
        self.budget_default = requested <= 0
        self.cursor = [0] * self.n_envs
        self.ticks = [0] * self.n_envs
        self.achieved = [0] * self.n_envs
        self.handed: list[list[int]] = [[] for _ in range(self.n_envs)]
        self.advances: list[list[str]] = [[] for _ in range(self.n_envs)]
        self.judge_failures = 0
        self.judge_calls = 0

    @property
    def rule(self) -> str:
        return "pixels_judge+budget" if self.judge is not None \
            else "fixed_budget"

    @property
    def achievement_measured(self) -> bool:
        """Is there an instrument here that could SAY a goal was reached?

        Without one the achieved count is not zero, it is UNMEASURED,
        and the report writes null rather than a 0 a reader would take
        for a measured failure.
        """

        return self.judge is not None

    def reset(self, index: int) -> None:
        self.cursor[index] = 0
        self.ticks[index] = 0
        self.achieved[index] = 0
        self.handed[index] = []
        self.advances[index] = []

    def _judged(self, observation) -> bool:
        if self.judge is None:
            return False
        self.judge_calls += 1
        try:
            return bool(self.judge(observation))
        except Exception:
            # A broken instrument must never take a claim run down, and
            # it must never quietly become the advance rule either: the
            # failure is counted and reported.
            self.judge_failures += 1
            return False

    def _advance(self, index: int, reason: str) -> None:
        self.advances[index].append(reason)
        self.cursor[index] += 1
        self.ticks[index] = 0

    def current(self, index: int, observation) -> np.ndarray | None:
        """The goal image this instance holds for THIS decision."""

        if self.cursor[index] >= len(self.deck):
            return None
        if self.ticks[index] > 0:
            if self._judged(observation):
                self.achieved[index] += 1
                self._advance(index, "achieved")
            elif self.ticks[index] >= self.hold_ticks:
                self._advance(index, "budget")
        position = self.cursor[index]
        if position >= len(self.deck):
            return None
        if self.ticks[index] == 0:
            self.handed[index].append(position)
        self.ticks[index] += 1
        return self.deck.image(position)

    def attach(self, batch):
        """Return the same batch with a goal image on every observation.

        The ONLY place a goal reaches the policy. `PolicyObservation`
        validates that the goal is a uint8 image of the observation's
        own shape, so a wrong-sized bank fails loudly here rather than
        being resized into something the policy never trained on.
        """

        obs = list(batch.obs)
        for index in range(min(self.n_envs, len(obs))):
            observation = obs[index]
            if observation is None:
                continue
            if bool(batch.is_first[index]):
                self.reset(index)
            image = self.current(index, observation)
            if image is None:
                continue
            obs[index] = PolicyObservation(pixels=observation.pixels,
                                           goal=image)
        return dataclasses.replace(batch, obs=tuple(obs))

    def row(self, index: int) -> dict:
        """One boot's goal record, merged into its score row."""

        return {
            "goals_handed": [self.deck.describe(p)
                             for p in self.handed[index]],
            "goals_handed_n": len(self.handed[index]),
            "goals_achieved": (self.achieved[index]
                               if self.achievement_measured else None),
            "goal_advances": list(self.advances[index]),
            "goals_exhausted": self.cursor[index] >= len(self.deck),
        }

    def report(self) -> dict:
        return {
            "loaded": True,
            "path": None if self.deck.path is None else str(self.deck.path),
            "n_goals": len(self.deck),
            "order_source": self.deck.order_source,
            "advance_rule": self.rule,
            "hold_ticks": self.hold_ticks,
            "hold_ticks_from_default": self.budget_default,
            "judge": (None if self.judge is None
                      else type(self.judge).__name__),
            "judge_calls": self.judge_calls,
            "judge_failures": self.judge_failures,
            "goals_handed_n": sum(len(h) for h in self.handed),
            "achievement_measured": self.achievement_measured,
            "goals_achieved": (sum(self.achieved)
                               if self.achievement_measured else None),
            "goals_achieved_note": (
                None if self.achievement_measured else
                "NOT MEASURED. No pixels-only achievement test exists in "
                "this repo (the DINO place-identity question it would be "
                "is refuted at AUC 0.64); goals advanced on a decision "
                "budget, so a 0 here would read as a measured failure it "
                "is not. Inject ClaimGoalCourse(judge=...) to measure it."),
            "goal_sources": self.deck.source_counts(),
            "given_goal_sources": self.deck.given_sources(),
            "disclosure": GOAL_DISCLOSURE,
        }


def merge_goal_reports(reports: list[dict]) -> dict:
    """One goal summary over every cycle of a claim run."""

    if not reports:
        return {"loaded": False, "n_goals": 0,
                "note": "no goal bank; every observation carried goal=None"}
    merged = dict(reports[0])
    for key in ("goals_handed_n", "judge_calls", "judge_failures"):
        merged[key] = sum(int(report.get(key, 0)) for report in reports)
    # Unmeasured stays unmeasured: one cycle without an achievement test
    # makes the whole run's count a null, not a smaller number.
    achieved = [report.get("goals_achieved") for report in reports]
    merged["goals_achieved"] = (None if any(v is None for v in achieved)
                                else sum(int(v) for v in achieved))
    merged["achievement_measured"] = all(
        bool(report.get("achievement_measured")) for report in reports)
    return merged


class PixelInstruments:
    """StarRead + EyeLive over native frames. Degrades to nothing."""

    def __init__(self, n_envs: int, device: str | None) -> None:
        self.available = False
        self.stars = None
        self.eyes = None
        self.encoder = None
        try:
            from eye import EyeLive, StarRead
            self.stars = [StarRead() for _ in range(n_envs)]
            self.eyes = [EyeLive(device) for _ in range(n_envs)]
            if any(eye.head is None for eye in self.eyes):
                self.eyes = None
            if self.eyes is not None:
                from features import FrozenEncoder
                self.encoder = FrozenEncoder(device)
            self.available = True
        except Exception as error:  # missing weights is not fatal
            log(f"pixel instruments unavailable ({type(error).__name__}: "
                f"{error}); scoring on telemetry only")
            self.available = False

    def reset(self, index: int) -> None:
        if self.stars is not None:
            self.stars[index].reset()
        if self.eyes is not None:
            self.eyes[index].reset()

    def update(self, entries: list) -> dict:
        """entries: [(index, tick, frame, star_ok)] -> {index: (stars, deaths)}.

        Batched on purpose: one DINO forward for the whole fleet rather
        than one per instance, which otherwise dominates a claim run.

        `star_ok` carries StarRead's own usage contract (its docstring:
        "feed only in-world keyframes", reset on transition or death).
        Feeding it every tick instead produced phantom star events on
        the first claim runs of 2026-08-11 -- an instrument whose job is
        to keep the score honest has to be used the way it was gated.
        """

        out: dict[int, tuple[int, int]] = {}
        if not self.available or not entries:
            return out
        for index, tick, frame, star_ok in entries:
            stars = 0
            if self.stars is not None and frame is not None and star_ok:
                stars = int(self.stars[index].update(
                    tick, np.asarray(frame)) is not None)
            out[index] = (stars, 0)
        if self.eyes is None or self.encoder is None:
            return out
        usable = [row for row in entries if row[2] is not None]
        if not usable:
            return out
        features = self.encoder.encode(
            np.stack([np.asarray(row[2]) for row in usable]))
        for (index, tick, _frame, _star_ok), feature in zip(usable, features):
            deaths = sum(1 for event in self.eyes[index].update(tick, feature)
                         if event["type"] == "DEATH")
            out[index] = (out[index][0], deaths)
        return out


class Arm:
    """One claim actor. Every arm sees pixels only."""

    def __init__(self, name: str, config: Config, checkpoint: Path | None,
                 seed: int) -> None:
        self.name = name
        self.config = config
        self.rng = np.random.default_rng(seed)
        self.agent = None
        self.babblers = None
        self.checkpoint = checkpoint
        if name == "checkpoint":
            from rl.learner.dreamer import DreamerAgent
            if checkpoint is None:
                raise ValueError("the checkpoint arm needs --checkpoint")
            # A claim run never learns, so it needs only enough replay to
            # exist -- not the practice session's multi-gigabyte ring.
            self.agent = DreamerAgent(
                config.replace(replay_capacity=config.n_envs * 8),
                N64_ACTION_SPEC, seed=seed)
            self.agent.load(Path(checkpoint), weights_only_ok=True)
        elif name == "babble":
            from harness import ArmBBabble
            self.babblers = [ArmBBabble(seed + 17 * i)
                             for i in range(config.n_envs)]
        elif name != "random":
            raise ValueError(f"unknown claim arm {name!r}")

    @property
    def goal_conditioned(self) -> bool:
        """Can this arm actually READ a goal image?

        A random draw cannot, and neither can a checkpoint trained
        before goals existed -- its heads are the narrow width. Handing
        either one a deck and then reporting the goals as "handed out"
        would be a report of something that did not happen.
        """

        return (self.agent is not None
                and self.agent.world_model.goal_context is not None)

    def reset(self, index: int) -> None:
        if self.babblers is not None:
            from harness import ArmBBabble
            self.babblers[index] = ArmBBabble(
                int(self.rng.integers(0, 2 ** 31)))

    def act(self, batch, n_envs: int) -> list:
        if self.agent is not None:
            indices = self.agent.act(batch.obs, batch.valid, batch.is_first)
            return [indices_to_factored(indices[i]) for i in range(n_envs)]
        actions = []
        for index in range(n_envs):
            if not batch.valid[index]:
                actions.append(NEUTRAL_ACTION)
            elif self.babblers is not None:
                actions.append(self.babblers[index].draw())
            else:
                actions.append(random_action(self.rng))
        return actions

    def provenance(self) -> dict:
        return {
            "arm": self.name,
            "checkpoint": (None if self.checkpoint is None
                           else str(self.checkpoint)),
            "policy_inputs": ("pixels only (rl.ring2.PolicyObservation: the "
                              "frame, and a goal IMAGE when one is handed)"),
            "goal_conditioned": self.goal_conditioned,
        }


def run_cycle(config: Config, adapter, arm: Arm, instruments, n_envs: int,
              root: Path, boot_prefix: str,
              deck: GoalDeck | None = None, judge=None,
              frames_dir: Path | None = None) -> tuple:
    """One pool of genuine power-on lineages, one claim episode each."""

    env = VecEnv(config, adapter, root=root, n_envs=n_envs,
                 episode_source="single",
                 max_episode_ticks=int(config.claim_episode_max_ticks),
                 seed=config.seed)
    if frames_dir is not None:
        # Evaluator-side record of what the run looked like, one native
        # frame per PLAY decision. The policy's inputs are unchanged.
        from PIL import Image
        for index in range(n_envs):
            (frames_dir / f"e{index:02d}").mkdir(parents=True, exist_ok=True)
    scores = [BootScore(f"{boot_prefix}s{i}", arm.name) for i in range(n_envs)]
    course = (None if deck is None else ClaimGoalCourse(
        deck, n_envs, hold_ticks=int(config.claim_goal_hold_ticks),
        episode_ticks=int(config.claim_episode_max_ticks), judge=judge))
    for index in range(n_envs):
        arm.reset(index)
        if instruments is not None:
            instruments.reset(index)
    env.start()
    batch = None
    budget = (int(config.reset_max_ticks) * 3
              + int(config.claim_episode_max_ticks) + 200)
    try:
        for _ in range(budget):
            if batch is None:
                batch = env.step(None)
            else:
                batch = env.step(arm.act(batch, n_envs))
            if course is not None:
                # The goal rides on the observation the policy is about
                # to act on, and nowhere else.
                batch = course.attach(batch)
            samples = batch.telemetry.open("claim_scorer")
            pending = []
            for index in range(n_envs):
                score = scores[index]
                if batch.phase[index] == PHASE_PLAY and batch.valid[index]:
                    score.observe(adapter.read(samples[index]))
                    pending.append((index, score.ticks,
                                    env.last_native_frame(index),
                                    score.star_read_allowed()))
                if "reset_report" in batch.info[index]:
                    score.reset_ticks = batch.info[index]["reset_report"].get(
                        "ticks")
            if frames_dir is not None:
                for index, ticks, frame, _ in pending:
                    if frame is not None:
                        Image.fromarray(frame).save(
                            frames_dir / f"e{index:02d}" / f"f{ticks:05d}.jpg",
                            quality=90)
            if instruments is not None and instruments.available and pending:
                for index, (stars, deaths) in instruments.update(
                        pending).items():
                    scores[index].pixel_instruments = True
                    scores[index].pixel_star_events += stars
                    scores[index].pixel_death_events += deaths
            if all(phase in (PHASE_DONE, PHASE_DEAD)
                   for phase in batch.phase):
                break
    finally:
        env.close()
    rows = []
    for index, score in enumerate(scores):
        row = score.row()
        if course is not None:
            row.update(course.row(index))
        rows.append(row)
    return rows, (None if course is None else course.report())


SHAPE_FIELDS = ("obs_size", "wm_deter", "wm_stoch", "wm_classes", "wm_units",
                "wm_cnn_depth",
                # The goal context widens every conditioned head, and
                # DreamerAgent.load refuses a mismatch outright -- so the
                # CHECKPOINT decides whether this run is goal-conditioned,
                # exactly as it decides the observation size.
                "goal_conditioned")


def _saved_checkpoint(path: Path) -> dict:
    import torch

    return torch.load(Path(path), map_location="cpu", weights_only=False)


def _shape_from(saved: dict) -> dict:
    saved_config = saved.get("config", {}) or {}
    return {field: saved_config[field] for field in SHAPE_FIELDS
            if field in saved_config}


def checkpoint_shape(path: Path) -> dict:
    """Adopt the checkpoint's network and observation geometry.

    A claim run must feed the policy exactly the observation it was
    trained on, so the checkpoint -- not the current defaults -- decides
    the observation size and model widths.
    """

    return _shape_from(_saved_checkpoint(path))


def checkpoint_geometry(path: Path) -> dict:
    """`checkpoint_shape` plus the goal flag a pre-goals checkpoint has
    only at the top level, so an old checkpoint still loads."""

    saved = _saved_checkpoint(path)
    shape = _shape_from(saved)
    shape.setdefault("goal_conditioned",
                     bool(saved.get("goal_conditioned", False)))
    return shape


def main(argv: list[str]) -> int:
    overrides = parse_set_args(argv)
    if "--run" in argv:
        overrides["run_name"] = argv[argv.index("--run") + 1]
    if "--arm" in argv:
        overrides["claim_policy"] = argv[argv.index("--arm") + 1]
    if "--boots" in argv:
        overrides["claim_boots"] = argv[argv.index("--boots") + 1]
    if "--goals" in argv:
        overrides["claim_goals"] = argv[argv.index("--goals") + 1]
    config = Config.from_overrides(overrides)
    checkpoint = (Path(argv[argv.index("--checkpoint") + 1])
                  if "--checkpoint" in argv else None)
    if checkpoint is not None and "--arm" not in argv:
        config = config.replace(claim_policy="checkpoint")
    if checkpoint is not None:
        config = config.replace(**checkpoint_geometry(checkpoint))
    # A claim episode runs to its tick budget: death, a level change and
    # a star are all things to SCORE, not reasons to stop the run.
    config = config.replace(terminate_on_death=False,
                            terminate_on_scene_change=False,
                            terminate_on_counter=False)

    adapter = load_adapter(config.game)
    arm = Arm(config.claim_policy, config, checkpoint, seed=config.seed)
    device = None
    if arm.agent is not None:
        device = str(arm.agent.device)
    else:
        from rl.learner.dreamer import resolve_device
        try:
            device = resolve_device(config.device)
        except RuntimeError:
            device = "cpu"
    instruments = (PixelInstruments(config.n_envs, device)
                   if config.claim_pixel_instruments else None)

    # -- the deck ------------------------------------------------------
    # Fixed before the first power-on. Nothing chooses, reorders or
    # extends it once the fleet is up.
    deck, skipped = None, None
    goal_dir, why = resolve_goal_dir(config, checkpoint, None)
    if goal_dir is not None:
        bank = GoalBank.load(goal_dir, capacity=int(config.goal_bank_capacity))
        if bank is None or len(bank) == 0:
            skipped = f"goal bank at {goal_dir} is empty"
        elif not arm.goal_conditioned:
            skipped = (f"arm {arm.name!r} cannot read a goal image "
                       f"(goal_conditioned=False); the deck at {goal_dir} "
                       f"was NOT handed out")
        elif int(bank.obs_size) != int(config.obs_size):
            raise ValueError(
                f"goal bank at {goal_dir} is {bank.obs_size}px and the "
                f"checkpoint's observation is {config.obs_size}px; a goal "
                f"the policy never trained on is a different experiment")
        else:
            order, order_source = read_order(goal_dir, len(bank))
            deck = GoalDeck.from_bank(bank, order, order_source, goal_dir)
            log(f"goal deck: {len(deck)} image(s) from {goal_dir} ({why}), "
                f"order={deck.order_source}, sources={deck.source_counts()}")
            if deck.given_sources():
                log(f"  DISCLOSURE: {deck.given_sources()} goals are DATA, "
                    f"not competence -- no claim may credit them")
    if skipped:
        log(skipped)
    if deck is None and not skipped:
        log("no goal bank found; every observation carries goal=None "
            "(the policy's learned absent token)")

    stamp = time.strftime("%Y%m%d-%H%M%S")
    out_dir = config.run_dir / "claims"
    out_dir.mkdir(parents=True, exist_ok=True)
    scratch = out_dir / f"pools-{stamp}"
    frames_root = (out_dir / f"frames-{arm.name}-{stamp}"
                   if "--frames" in argv else None)

    rows: list[dict] = []
    goal_reports: list[dict] = []
    cycle = 0
    started = time.time()
    while len(rows) < int(config.claim_boots):
        want = min(int(config.n_envs), int(config.claim_boots) - len(rows))
        log(f"cycle {cycle}: {want} fresh power-on(s), arm={arm.name}")
        cycle_rows, goal_report = run_cycle(
            config, adapter, arm, instruments, want,
            scratch / f"c{cycle:03d}", f"claim-{stamp}-c{cycle:02d}",
            deck=deck,
            frames_dir=(None if frames_root is None
                        else frames_root / f"c{cycle:03d}"))
        for row in cycle_rows:
            log(f"  {row['boot_id']}: world={row['reached_world']} "
                f"ticks={row['play_ticks']} stars+={row['stars_gained']} "
                f"deaths={row['telemetry_deaths']} "
                f"maxdisp={row['max_displacement']} "
                f"scenes={row['n_scene_changes']} "
                f"goals={row.get('goals_handed_n', 0)}")
        rows.extend(cycle_rows)
        if goal_report is not None:
            goal_reports.append(goal_report)
        cycle += 1

    reached = sum(1 for row in rows if row["reached_world"])
    successes = sum(1 for row in rows if row["success"])
    goals = merge_goal_reports(goal_reports)
    if skipped:
        goals["skipped"] = skipped
    goals["resolved_from"] = why
    report = {
        "module": "claim", "ring": 1, "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "wall_minutes": round((time.time() - started) / 60.0, 2),
        "arm": arm.provenance(),
        "config": config.to_dict(),
        "n_boots": len(rows),
        "reached_world": reached,
        "reached_world_rate": round(reached / len(rows), 4) if rows else 0.0,
        "star_boots": successes,
        "star_rate": round(successes / len(rows), 4) if rows else 0.0,
        "median_max_displacement": (
            round(float(np.median([r["max_displacement"] for r in rows])), 1)
            if rows else None),
        "median_path_length": (
            round(float(np.median([r["path_length"] for r in rows])), 1)
            if rows else None),
        "total_scene_changes": sum(r["n_scene_changes"] for r in rows),
        "total_telemetry_deaths": sum(r["telemetry_deaths"] for r in rows),
        "total_pixel_star_events": sum(r["pixel_star_events"] for r in rows),
        "total_pixel_death_events": sum(r["pixel_death_events"] for r in rows),
        "goals": goals,
        "scripted_baseline": SCRIPTED_BASELINE,
        "rows": rows,
    }
    path = out_dir / f"claim-{arm.name}-{stamp}.json"
    path.write_text(json.dumps(report, indent=1), encoding="ascii")
    print(json.dumps({k: v for k, v in report.items()
                      if k not in ("rows", "config")}, indent=1))
    log(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
