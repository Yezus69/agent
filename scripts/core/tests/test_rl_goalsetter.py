"""GOLDEN — rl.goalsetter: the reasoner's permanent job is a PICTURE.

The bridge asked a reasoner WHERE TO GO and the answer became a
coordinate; that operation is refuted (per-frame scores are
pose-dominated, R^2 .014-.067, p .03-1.00, and the potential built on
them moved its own construct and not the objective). This module stops
one step earlier and keeps only the operations the record says the model
can do: NAMING, and BINDING at ~.9 precision. What it froze here is the
narrow set of properties that keep it from drifting back:

  1. GENERALITY. The module may not contain a game, an object, or an
     objective. Checked statically, because "no per-scenario code" is a
     rule you can only keep by machine.
  2. GROUNDING IS THE FILTER, not a check. An objective the reasoner
     names FIRST and that binds to nothing is dropped, and nothing
     anywhere judges whether the reasoner was RIGHT -- only whether the
     agent's own frames contain what it named.
  3. NOTHING RANKS. Open-ended "which of these shows the way onward" was
     measured at chance: five draws on one eight-image deck picked
     6/4/4/1/8. So every objective that survives grounding is emitted as
     its own goal, the reasoner is never shown two of them at once, and
     allocation is left to the Director's measured posteriors.
  4. THE BOX SELECTS, IT DOES NOT CROP. Apparent size goes as
     1/distance, so among the frames that bound, the LARGEST box was
     taken CLOSEST to the thing. The goal's pixels are still the WHOLE
     frame through the policy's OWN transform -- a crop would be a
     second image distribution for one encoder, and its picture would
     disagree with its ring-2 state.
  5. A/B SYMMETRY. `config.goal_selector` is the ONLY difference between
     the two arms, so novelty / reasoner / none must share one
     signature, one image transform and one separation rule -- and an
     unknown name must raise rather than quietly become the control.
  6. COLD START. Empty deck, tick 0: every setter proposes nothing,
     nothing raises, and the reasoner is not asked about a world the
     agent has never stood in.
  7. ASYNC. The reasoner never blocks the control loop, and an EMPTY
     proposal is an ANSWER. `collect() == []` means "it replied and
     nothing survived grounding"; `None` means nothing has landed. A
     stack that confuses the two runs the reasoner arm as the control
     arm and reports it as the reasoner arm.
"""

from __future__ import annotations

import re
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
for entry in (REPO / "scripts" / "core", REPO / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import numpy as np  # noqa: E402

from rl.adapter import GameState  # noqa: E402
from rl.bridge import RELEVANCE_TEMPLATE, VoteClient  # noqa: E402
from rl.experience import ExperienceDeck, ExperienceLog  # noqa: E402
from rl.goals import Goal  # noqa: E402
from rl.goalsetter import (  # noqa: E402
    OBJECTIVE_TEMPLATE, AsyncGoalSetter, GemmaGoalSetter, GoalSetterSettings,
    NoveltyGoalSetter, NullGoalSetter, box_area, consensus_box, frontier_scene,
    goal_pixels, load_goal_setter, parse_box)

SCENE = (16, 1)
OTHER = (6, 1)
OBS = 16

# What the stub reasoner names, in its own order. The HALLUCINATION is
# named FIRST; the two things that are really in the frames come after.
GHOST = "a golden flagpole"
REAL = "a tall stone archway"
SECOND = "a wooden footbridge"

# Words that would mean the reasoner had been asked to compare. None of
# them may reach it about the agent's frames.
COMPARATIVE = re.compile(
    r"\b(which|rank|ranked|best|better|prefer|choose|choice|compare|"
    r"closest|nearest)\b", re.IGNORECASE)


def make_state(x, z=0.0, scene=SCENE) -> GameState:
    return GameState(valid=True, position=(x, 0.0, z), counters=(0,),
                     scene=scene, alive=True, frozen=False, in_world=True)


def build_log(directory: Path, n: int = 24) -> ExperienceDeck:
    """A run's worth of remembered frames, spread along one axis."""

    log = ExperienceLog(directory, run="test", every_ticks=1, cap=1000)
    for i in range(n):
        native = np.full((24, 32, 3), i * 8 % 255, dtype=np.uint8)
        log.record(native, make_state(float(i) * 100.0), tick=i, env=0)
    # A second scene, discovered later, with four frames crammed into one
    # novelty cell -- so "least visited" has something to prefer and the
    # frontier is unambiguous.
    for i in range(4):
        native = np.full((24, 32, 3), 200 + i, dtype=np.uint8)
        log.record(native, make_state(float(i), scene=OTHER), tick=100 + i,
                   env=1)
    log.close()
    return ExperienceDeck.load(directory)


class StubVLM:
    """A reasoner with priors, the first of which is a hallucination.

    GHOST is nowhere in the world. REAL is visible in two frames -- one
    NEAR (big box) and one FAR (small box), so the closeness rule has
    something to be right or wrong about. SECOND is visible in one, so
    two objectives can survive grounding at the same time.
    """

    def __init__(self, near: str = "", far: str = "", second: str = "",
                 boxes: bool = True, inverse: bool = True) -> None:
        self.near, self.far, self.second = near, far, second
        self.boxes, self.inverse = boxes, inverse
        self.calls = 0
        self.prompts: list[str] = []

    def _generate(self, images, prompt, max_new_tokens=None, salt=""):
        self.calls += 1
        self.prompts.append(prompt)
        if prompt.startswith("The attached"):
            return (f"GAME: some platformer\n1. {GHOST}\n2. {REAL}\n"
                    f"3. {SECOND}\n")
        name = Path(images[0]).name if images else ""
        if REAL in prompt:
            hit = name in (self.near, self.far)
        elif SECOND in prompt:
            hit = name == self.second
        else:
            hit = False                    # GHOST binds to nothing, anywhere
        if prompt.startswith("Where is"):                 # the box question
            if not (hit and self.boxes):
                return "NONE"
            return "100 100 900 900" if name == self.near \
                else "400 400 460 460"
        if prompt.startswith("Look at this image."):      # the inverse check
            if not self.inverse:
                return "YES"               # a yes-sayer: "nothing is there"
            return "NO" if hit else "YES"
        return "YES" if hit else "NO"


def setter(vlm, **kwargs) -> GemmaGoalSetter:
    settings = GoalSetterSettings(
        min_frames=4, elicit_rounds=2, elicit_deck=4, max_objectives=4,
        candidates=8, coarse_votes=1, box_frames=4, box_votes=1, **kwargs)
    return GemmaGoalSetter(VoteClient(vlm), OBS, settings=settings,
                           min_separation=50.0)


def bound_frames(deck: ExperienceDeck, seed: int = 2) -> tuple:
    """The frames the stub will admit: near, far, and SECOND's one frame.

    Drawn from the deck the setter itself grounds against -- the
    farthest-point spread of `candidates` at seed + 2 -- so the stub can
    only ever "see" a thing in frames the setter actually shows it.
    """

    rows = deck.in_scene(SCENE).spread(8, seed=seed + 2)
    return rows[3], rows[6], rows[1]


def stubbed(deck: ExperienceDeck, seed: int = 2, **kwargs):
    near, far, second = bound_frames(deck, seed)
    vlm = StubVLM(near=near.frame.name, far=far.frame.name,
                  second=second.frame.name, **kwargs)
    return setter(vlm), vlm, (near, far, second)


# ---------------------------------------------------------------------

def test_no_game_leaks_into_the_goal_setter() -> None:
    """Rule 7 by machine: the goal setter cannot learn what game it is in."""

    banned = re.compile(
        r"\b(sm64|mario|luigi|bowser|castle|painting|bob[- ]?omb|nintendo|"
        r"n64|coin|goomba|koopa)\b", re.IGNORECASE)
    source = (REPO / "scripts" / "core" / "rl" / "goalsetter.py").read_text(
        encoding="utf-8")
    hits = banned.findall(source)
    assert not hits, f"goalsetter.py names a game: {hits}"
    assert "rl.games" not in source, (
        "the goal setter reached for a game module; the whole point of an "
        "elicited objective is that no human typed one")


def test_cold_start_asks_nothing_and_proposes_nothing() -> None:
    """Tick 0, empty everything: three setters, zero goals, no exception."""

    empty = ExperienceDeck([])
    assert frontier_scene(empty) is None
    vlm = StubVLM()
    for arm in (NullGoalSetter(), NoveltyGoalSetter(OBS), setter(vlm)):
        assert arm.propose(empty, None, (), seed=0) == [], (
            f"{arm.name} invented a goal out of no experience; on frame one "
            f"there is nothing to have seen and hindsight is the only source")
    assert vlm.calls == 0, (
        "the reasoner was asked about a world the agent has never stood in; "
        "every stage downstream binds against frames that do not exist")


def test_grounding_drops_the_hallucination_the_reasoner_named_first() -> None:
    """The reasoner's own #1 binds to nothing and leaves, unjudged."""

    with tempfile.TemporaryDirectory() as tmp:
        deck = build_log(Path(tmp) / "experience")
        made, vlm, _rows = stubbed(deck)
        goals = made.propose(deck, SCENE, (), seed=2)
        assert GHOST not in [g.label for g in goals], (
            "a hallucinated objective became a goal: grounding is the FILTER, "
            "and an objective that is nowhere in the agent's own frames names "
            "a place the agent can never be shown a picture of")
        grounded = {row["objective"]: row
                    for row in made.last_report["grounded"]}
        assert grounded[GHOST]["bound"] == 0
        assert grounded[GHOST]["reason"] == "no_binding", (
            "the ghost was dropped for some reason other than binding to "
            "nothing -- if anything else can drop an objective, something in "
            "this stack is judging whether the reasoner was RIGHT")
        # ... and nothing asked whether reaching it would be PROGRESS. That
        # judgement is unmeasured and adjacent to ranking; the Director's
        # Beta posterior measures it instead, off the agent's own arrivals.
        assert GoalSetterSettings().admit_relevance == 0.0
        head = RELEVANCE_TEMPLATE[:24]
        assert not any(p.startswith(head) for p in vlm.prompts), (
            "the reasoner was asked to judge progress; that opinion is "
            "unmeasured and the run has a measured filter downstream")


def test_nothing_ranks_and_every_survivor_becomes_a_goal() -> None:
    """Open-ended ranking was at chance (6/4/4/1/8 over five draws).

    So the reasoner's numbering caps the call budget and decides nothing:
    the objective it ranked LAST is emitted beside the one it ranked
    second, and it is never shown two candidates in one prompt.
    """

    with tempfile.TemporaryDirectory() as tmp:
        deck = build_log(Path(tmp) / "experience")
        made, vlm, (near, _far, second) = stubbed(deck)
        goals = made.propose(deck, SCENE, (), seed=2)
        assert [g.label for g in goals] == [REAL, SECOND], (
            f"{[g.label for g in goals]}: a grounded objective was discarded "
            f"in favour of another one. Choosing between goals is the "
            f"Director's job and it does it on measured posteriors")
        assert goals[0].position == near.position
        assert goals[1].position == second.position, (
            "the second objective's goal did not come from its OWN bound "
            "frame; the two objectives were mixed and one of them lost")
        for prompt in vlm.prompts:
            if prompt.startswith(OBJECTIVE_TEMPLATE[:12]):
                continue                   # the elicit deck names nothing
            named = [text for text in (GHOST, REAL, SECOND) if text in prompt]
            assert len(named) <= 1, (
                f"two objectives were put in front of the reasoner at once: "
                f"{named}. That is the comparison that measured at chance")
            assert not COMPARATIVE.search(prompt), (
                f"the reasoner was asked to compare: {prompt[:70]!r}")


def test_the_goal_is_the_whole_frame_at_the_policy_s_own_shape() -> None:
    """A goal is a legal picture, in the observation's own distribution."""

    with tempfile.TemporaryDirectory() as tmp:
        deck = build_log(Path(tmp) / "experience")
        made, _vlm, (near, _far, _second) = stubbed(deck)
        goal = made.propose(deck, SCENE, (), seed=2)[0]
        assert isinstance(goal, Goal)
        assert goal.pixels.shape == (OBS, OBS, 3) and \
            goal.pixels.dtype == np.uint8, (
            f"{goal.pixels.shape}/{goal.pixels.dtype}: a goal image that is "
            f"not an observation cannot be fed to the policy's own encoder")
        assert np.array_equal(goal.pixels, goal_pixels(near.frame, OBS)), (
            "the goal's pixels are not the whole frame through the SAME "
            "transform the observation goes through -- one encoder is being "
            "handed two image distributions, and the reasoner's goals are the "
            "rare half of it")
        # source must be EXACTLY "reasoner": GoalBank's eviction rule
        # protects a proposed goal by comparing this string, and every
        # A/B report separates arms by it.
        assert goal.source == "reasoner", goal.source
        assert goal.label == REAL, (
            "the goal did not carry the objective's own words; a goal nobody "
            "can name cannot be reported, compared, or reproduced")
        # Rule 3: the state beside the picture is the FRAME's, never typed.
        assert goal.position == near.position and goal.scene == SCENE
        assert goal.tick == near.tick


def test_the_box_picks_the_closest_frame_that_bound() -> None:
    """Apparent size ~ 1/distance, so the biggest box is the nearest stand.

    This is the direct repair of the measured failure: binding alone
    nominated an ARBITRARY one of the places the agent had stood while
    looking at the thing, and the run that drove was worth zero.
    """

    with tempfile.TemporaryDirectory() as tmp:
        deck = build_log(Path(tmp) / "experience")
        made, _vlm, (near, far, _second) = stubbed(deck)
        goal = made.propose(deck, SCENE, (), seed=2)[0]
        frames = made.last_report["grounded"][1]["frames"]
        assert frames[0]["frame"] == near.frame.name and \
            frames[0]["area"] > frames[1]["area"], (
            "the frame with the LARGEST box did not come first; the box is "
            "spent on selection and this is the only thing it buys")
        assert goal.position == near.position != far.position, (
            "the goal was taken from the far stand: the picture then shows "
            "the thing at a distance and its state says 'standing way back "
            "here', which is the refuted failure wearing a new hat")
        # Hand the big box to the OTHER frame -- the one the candidate deck
        # offers second. The goal must follow the box, not the deck order.
        swapped = setter(StubVLM(near=far.frame.name, far=near.frame.name))
        assert swapped.propose(deck, SCENE, (), seed=2)[0].position == \
            far.position, (
            "the goal ignored the box and took whichever bound frame came "
            "first; binding alone is exactly the arbitrary choice that "
            "nominated four places the agent had already been")


def test_a_reasoner_that_cannot_box_still_produces_a_goal() -> None:
    """Boxes are UNMEASURED for this model, so the path must degrade."""

    with tempfile.TemporaryDirectory() as tmp:
        deck = build_log(Path(tmp) / "experience")
        made, _vlm, _rows = stubbed(deck, boxes=False)
        goals = made.propose(deck, SCENE, (), seed=2)
        assert [g.label for g in goals] == [REAL, SECOND], (
            "a useless box model cost the run its goals; localisation is an "
            "ordering over frames that already bound, never an admission test")
        assert all(f["box"] is None
                   for f in made.last_report["grounded"][1]["frames"])


def test_the_inverse_check_blocks_a_yes_sayer() -> None:
    """Binding at ~.9 precision is precision against a model that also
    says NO. A model that agrees with everything must ground nothing."""

    with tempfile.TemporaryDirectory() as tmp:
        deck = build_log(Path(tmp) / "experience")
        made, _vlm, _rows = stubbed(deck, inverse=False)
        assert made.propose(deck, SCENE, (), seed=2) == [], (
            "a reasoner that answers YES to both a question and its negation "
            "produced goals; every frame in the deck would bind")


def _held(rows, source: str) -> tuple:
    return tuple(
        Goal(pixels=np.zeros((OBS, OBS, 3), dtype=np.uint8),
             position=row.position, scene=SCENE, source=source)
        for row in rows)


def test_a_goal_already_held_is_not_proposed_again() -> None:
    """The reasoner is stable and names the same thing every refresh.

    Without the separation rule the Director allocates between duplicates,
    which splits one posterior into several and slows every estimate down.
    """

    with tempfile.TemporaryDirectory() as tmp:
        deck = build_log(Path(tmp) / "experience")
        made, _vlm, (near, _far, second) = stubbed(deck)
        assert made.propose(deck, SCENE, _held((near, second), "reasoner"),
                            seed=2) == []


def test_separation_is_source_scoped() -> None:
    """MEASURED 2026-08-12, in the first live run of the reasoner arm.

    The reasoner ran beside the novelty minter. It recognised the game
    unprompted, named four physical things, and GROUNDED two of them --
    to six and to three of the agent's own frames. It emitted NONE of
    them, because every one was inside the separation radius of a goal
    the minter had already banked from the same stretch of play. Every
    report said `too_close_to_a_goal_already_held`, `proposed: 0`.

    A reasoner that binds successfully and proposes nothing is
    indistinguishable, in a summary, from a reasoner that binds nothing.
    The A/B on the reasoner would have quietly become two control arms and
    reported a null. Goals of different kinds do not crowd each other out.
    """

    with tempfile.TemporaryDirectory() as tmp:
        deck = build_log(Path(tmp) / "experience")
        made, _vlm, (near, _far, second) = stubbed(deck)
        blocked = made.propose(deck, SCENE, _held((near, second), "novelty"),
                               seed=2)
        assert blocked, (
            "goals minted by the agent's own visit counts suppressed every "
            "goal the reasoner grounded; the reasoner arm is now a control "
            "arm and nothing in the summary would say so")
        assert all(goal.source == "reasoner" for goal in blocked)


def test_novelty_is_the_control_and_shares_every_other_rule() -> None:
    """The A/B's other arm: the agent's own least-visited experience."""

    with tempfile.TemporaryDirectory() as tmp:
        deck = build_log(Path(tmp) / "experience")
        control = NoveltyGoalSetter(OBS, cell=200.0, count=3,
                                    min_separation=50.0)
        goals = control.propose(deck, SCENE, (), seed=1)
        assert len(goals) == 3 and {g.source for g in goals} == {"novelty"}
        assert all(g.pixels.shape == (OBS, OBS, 3) and g.scene == SCENE
                   for g in goals), (
            "the control arm emits a different kind of picture from the "
            "reasoner arm; the A/B would then be measuring the transform")
        again = control.propose(deck, SCENE, goals, seed=1)
        assert all(g.position != goals[0].position for g in again), (
            "the control arm re-proposed a goal already held: the separation "
            "rule must be the SAME rule in both arms or the arms differ in "
            "something other than config.goal_selector")
        assert not hasattr(control, "client"), (
            "the control arm acquired a reasoner; there is then nothing left "
            "that the comparison isolates")


def test_novelty_prefers_the_least_visited_cell() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp) / "experience"
        log = ExperienceLog(directory, run="t", every_ticks=1, cap=1000)
        for i in range(20):                 # twenty frames in ONE cell
            log.record(np.zeros((24, 32, 3), dtype=np.uint8),
                       make_state(float(i)), tick=i, env=0)
        log.record(np.zeros((24, 32, 3), dtype=np.uint8),   # one frame alone
                   make_state(5000.0), tick=99, env=0)
        log.close()
        goal = NoveltyGoalSetter(OBS, cell=200.0, count=1).propose(
            ExperienceDeck.load(directory), SCENE, (), seed=0)[0]
        assert goal.position == (5000.0, 0.0, 0.0), (
            f"{goal.position}: the control drew from the crowded cell. Its "
            f"whole claim is that a goal nobody has visited is worth as much "
            f"as one a reasoner named")


def test_the_arms_are_interchangeable_and_a_typo_is_not() -> None:
    """`config.goal_selector` IS the switch, so it must be exact."""

    with tempfile.TemporaryDirectory() as tmp:
        deck = build_log(Path(tmp) / "experience")
        made = load_goal_setter("none", OBS, min_separation=50.0, count=2)
        assert made.propose(deck, None, (), seed=3) == [], (
            "the null setter proposed something; it is the honest 'this run's "
            "goals come from hindsight alone' setting")
        made = load_goal_setter("novelty", OBS, min_separation=50.0, count=2)
        goals = made.propose(deck, None, (), seed=3)    # None = the frontier
        assert goals and all(isinstance(g, Goal) for g in goals), (
            "the control arm produced nothing through the same call the null "
            "arm answered; swapping one setter for another must not need a "
            "second call site, or the two arms differ in the harness too")
        assert frontier_scene(deck) == OTHER
    try:
        load_goal_setter("resoner", OBS)
    except KeyError:
        return
    raise AssertionError(
        "a misspelt goal selector resolved to something: a reasoner arm that "
        "silently falls back to the control is reported as the reasoner arm")


def test_boxes_are_parsed_voted_and_sanity_checked() -> None:
    """A box is localisation; a box that does not parse is a refusal."""

    assert parse_box("100 200 300 400") == (0.1, 0.2, 0.3, 0.4)
    for refusal in ("NONE", "300 400 100 200", "100 200 3000 400", ""):
        assert parse_box(refusal) is None, (
            f"{refusal!r} parsed as a location: an inverted, out-of-range or "
            f"absent box must degrade to the binding vote, never be guessed")
    # Median, not mean: temperature 1.0 is mandatory for this model, so one
    # box is a draw, and one wild draw out of three must not drag the rest.
    boxes = [(0.1, 0.1, 0.5, 0.5), (0.12, 0.1, 0.52, 0.5),
             (0.9, 0.9, 0.95, 0.95)]
    assert consensus_box(boxes)[0] == 0.12, consensus_box(boxes)
    assert consensus_box([None, None]) is None
    assert abs(box_area((0.0, 0.0, 0.5, 0.5)) - 0.25) < 1e-9
    assert box_area(None) == 0.0, (
        "a missing box scored as area: it would then outrank a frame the "
        "reasoner actually localised in")


def test_an_empty_proposal_is_an_answer_not_a_pending_request() -> None:
    """The reasoner is never on the control loop, and silence is typed.

    `[]` means it replied and nothing survived grounding; `None` means
    nothing has landed. A stack that reads the first as the second waits
    forever on an answer it already has.
    """

    class Slow:
        name = "slow"
        last_report = {"setter": "slow"}

        def propose(self, deck, scene=None, existing=(), seed=0):
            time.sleep(0.25)
            return []

    async_setter = AsyncGoalSetter(Slow())
    with tempfile.TemporaryDirectory() as tmp:
        deck = build_log(Path(tmp) / "experience")
        started = time.perf_counter()
        assert async_setter.request(deck, SCENE, (), seed=0)
        assert time.perf_counter() - started < 0.1, (
            "requesting goals cost the control loop wall time; the whole "
            "point is that practice keeps stepping while the reasoner thinks")
        assert not async_setter.request(deck, SCENE, (), seed=0)
        assert async_setter.collect() is None, (
            "collect() answered before the worker finished; the run would "
            "install a proposal nobody made")
        deadline = time.time() + 5.0
        result = None
        while result is None and time.time() < deadline:
            result = async_setter.collect()
        assert result == [] and result is not None, (
            "an empty proposal did not land as an empty LIST: 'it replied and "
            "nothing bound' is a real outcome of the reasoner arm and must "
            "never read as 'not finished yet'")
        assert async_setter.completions == 1, (
            "an empty answer was not counted as a completion; the arm would "
            "report itself as never having been asked")
        assert async_setter.reports[0]["setter"] == "slow"


def test_a_failing_setter_does_not_kill_practice() -> None:
    class Broken:
        name = "broken"

        def propose(self, deck, scene=None, existing=(), seed=0):
            raise RuntimeError("server down")

    async_setter = AsyncGoalSetter(Broken())
    with tempfile.TemporaryDirectory() as tmp:
        deck = build_log(Path(tmp) / "experience")
        async_setter.request(deck, SCENE, (), seed=0)
        deadline = time.time() + 5.0
        while async_setter.failures == 0 and time.time() < deadline:
            async_setter.collect()
        assert async_setter.failures == 1, (
            "a dead reasoner took the run with it; a run whose setter never "
            "answers is a run with hindsight goals only, which is a valid run")
        assert async_setter.meta()["failures"] == 1


if __name__ == "__main__":
    for name, function in sorted(list(globals().items())):
        if name.startswith("test_"):
            function()
    print("PASS test_rl_goalsetter")
