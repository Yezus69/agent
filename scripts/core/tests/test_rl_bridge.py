"""GOLDEN — rl.bridge + rl.experience: the reasoner-to-policy bridge.

The properties worth freezing are the ones the mission constrains:

  1. GENERALITY. Neither module may contain a game, an object, or an
     objective. Checked statically against the source, because "no
     per-scenario code" is a rule you can only keep by machine.
  2. GROUNDING IS THE FILTER. A named thing that exists in the agent's
     frames wins over a named thing that does not, even when the
     reasoner ranked the hallucination first. Nothing in the stack ever
     has to judge whether the reasoner was RIGHT -- only whether the
     world contains what it named.
  3. ADMISSION IS REAL. Absolute score, margin, inverse check and
     relevance check each individually block a nomination.
  4. RULE 3. A rung's coordinates are always read off a frame the agent
     itself produced; there is no path by which a number typed by a
     human becomes a target.
  5. ASYNC. The reasoner is never on the control loop: a nomination is
     requested, practice keeps stepping, the rung lands later.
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
from rl.bridge import (  # noqa: E402
    AsyncNominator, FrontierNominator, GemmaNominator, Ladder,
    NominatorSettings, Rung, VoteClient, normalise)
from rl.experience import ExperienceDeck, ExperienceLog  # noqa: E402
from rl.reward import SceneCounts  # noqa: E402

SCENE = (16, 1)
OTHER = (6, 1)

# The thing the stub reasoner names AND that exists in the world.
REAL = "a tall stone archway"
# The thing it names first but that is nowhere in the frames.
GHOST = "a golden flagpole"


def make_state(x, z=0.0, scene=SCENE) -> GameState:
    return GameState(valid=True, position=(x, 0.0, z), counters=(0,),
                     scene=scene, alive=True, frozen=False, in_world=True)


def build_log(directory: Path, n: int = 24) -> ExperienceDeck:
    """A run's worth of remembered frames, spread along one axis."""

    log = ExperienceLog(directory, run="test", every_ticks=1, cap=1000)
    for i in range(n):
        native = np.full((24, 32, 3), i * 8 % 255, dtype=np.uint8)
        log.record(native, make_state(float(i) * 100.0), tick=i, env=0)
    for i in range(4):
        native = np.full((24, 32, 3), 200 + i, dtype=np.uint8)
        log.record(native, make_state(float(i), scene=OTHER), tick=100 + i,
                   env=1)
    log.close()
    return ExperienceDeck.load(directory)


class StubVLM:
    """A reasoner with priors, one of which is a hallucination.

    It names GHOST first (its own ranking) and REAL second, and it can
    see REAL in exactly one frame. Grounding, not ranking, must decide.
    """

    def __init__(self, truth_frame: str, flaky: float = 0.0,
                 relevance: bool = True, decoy: str | None = None) -> None:
        self.truth_frame = truth_frame
        self.decoy = decoy
        self.relevance = relevance
        self.flaky = flaky
        self.calls = 0
        self.seen_prompts: list[str] = []

    def _generate(self, images, prompt, max_new_tokens=None, salt=""):
        self.calls += 1
        self.seen_prompts.append(prompt)
        if prompt.startswith("The attached"):
            return (f"GAME: some platformer\n1. {GHOST}\n2. {REAL}\n"
                    "3. \n")
        name = Path(images[0]).name if images else ""
        hit = name in (self.truth_frame, self.decoy)
        if REAL not in prompt:
            return "NO"          # GHOST binds to nothing, anywhere
        if prompt.startswith("Look at this image."):      # inverse check
            return "NO" if hit else "YES"
        if prompt.startswith("This image is a place"):    # relevance check
            return "YES" if (hit and self.relevance) else "NO"
        if name == self.decoy and self.flaky:
            return "YES" if (self.calls % 2) else "NO"
        return "YES" if hit else "NO"


def nominator(vlm, **kwargs) -> GemmaNominator:
    settings = NominatorSettings(
        plan_rounds=2, plan_deck=4, max_statements=4, probe_frames=6,
        probe_votes=1, candidates=12, coarse_votes=3, finalists=3,
        fine_votes=3, **kwargs)
    return GemmaNominator(VoteClient(vlm), settings=settings)


# ---------------------------------------------------------------------

def test_no_game_leaks_into_the_bridge() -> None:
    """Rule 7 by machine: the bridge cannot learn what game it is in."""

    banned = re.compile(
        r"\b(sm64|mario|luigi|bowser|castle|painting|bob[- ]?omb|nintendo|"
        r"n64|coin|goomba|koopa)\b", re.IGNORECASE)
    for name in ("bridge.py", "experience.py"):
        source = (REPO / "scripts" / "core" / "rl" / name).read_text(
            encoding="utf-8")
        hits = banned.findall(source)
        assert not hits, f"{name} names a game: {hits}"
    # ... and it must not reach for an adapter or a game module either.
    for name in ("bridge.py", "experience.py"):
        source = (REPO / "scripts" / "core" / "rl" / name).read_text(
            encoding="utf-8")
        assert "rl.games" not in source, name


def test_experience_deck_spreads_over_the_state_space() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        deck = build_log(Path(tmp) / "experience")
        assert len(deck) == 28
        assert deck.scenes() == {SCENE: 24, OTHER: 4}
        assert len(deck.in_scene(OTHER)) == 4

        picked = deck.in_scene(SCENE).spread(4, seed=1)
        xs = sorted(row.position[0] for row in picked)
        # farthest-point sampling must reach both ends of the world, not
        # spend four calls on one corner of it
        assert xs[0] == 0.0 and xs[-1] == 2300.0
        assert min(b - a for a, b in zip(xs, xs[1:])) >= 500.0

        near = deck.nearest((1000.0, 0.0, 0.0), SCENE, limit=3)
        assert [row.position[0] for row in near] == [1000.0, 900.0, 1100.0]


def test_grounding_beats_the_reasoner_s_own_ranking() -> None:
    """The hallucination is named FIRST and still loses to the real thing."""

    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp) / "experience"
        deck = build_log(directory)
        rows = deck.in_scene(SCENE).spread(12, seed=2)
        truth = rows[5]
        vlm = StubVLM(truth_frame=truth.frame.name)
        rung = nominator(vlm).nominate(deck, SCENE, origin=(0.0, 0.0, 0.0),
                                       seed=2)
        assert rung is not None
        assert rung.label == REAL, rung.label
        # Rule 3: the coordinates ARE the frame's, never anything else.
        assert rung.position == truth.position
        assert rung.scene == SCENE
        assert truth.frame.name in rung.source
        assert rung.evidence["p"] == 1.0
        assert rung.as_target().source == rung.source


def test_admission_blocks_a_binding_that_is_not_relevant() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        deck = build_log(Path(tmp) / "experience")
        truth = deck.in_scene(SCENE).spread(12, seed=2)[5]
        vlm = StubVLM(truth_frame=truth.frame.name, relevance=False)
        assert nominator(vlm).nominate(deck, SCENE, (0.0, 0.0, 0.0),
                                       seed=2) is None


def test_admission_blocks_when_nothing_binds() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        deck = build_log(Path(tmp) / "experience")
        vlm = StubVLM(truth_frame="__no_such_frame__")
        nom = nominator(vlm)
        assert nom.nominate(deck, SCENE, (0.0, 0.0, 0.0), seed=2) is None
        assert nom.last_report["reason"] == "no_binding"


def test_a_scene_with_too_little_experience_is_not_asked_about() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        deck = build_log(Path(tmp) / "experience")
        vlm = StubVLM(truth_frame="x")
        assert nominator(vlm).nominate(deck, (99, 9), None, seed=1) is None
        assert vlm.calls == 0, "asked the reasoner about an unseen scene"


def test_frontier_nominator_is_the_control_arm() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        deck = build_log(Path(tmp) / "experience")
        rung = FrontierNominator().nominate(deck, SCENE, (0.0, 0.0, 0.0))
        assert rung is not None and rung.position[0] == 2300.0
        assert rung.source.startswith("frontier:")
        # same signature, same output type: the A/B swaps one object
        assert set(rung.meta()) == {"scene", "position", "label", "source",
                                    "evidence"}


def test_ladder_shares_one_scene_counter_with_the_reward() -> None:
    counts = SceneCounts()
    ladder = Ladder(counts)
    assert ladder.rung_for(SCENE) is None and ladder.target_for(SCENE) is None
    assert counts.enter(SCENE) == 1 and counts.enter(SCENE) == 2
    assert ladder.visits[SCENE] == 2 and ladder.known_scene(SCENE)
    assert not ladder.known_scene(OTHER)

    rung = Rung(scene=SCENE, position=(1.0, 2.0, 3.0), label="a thing",
                source="gemma:abc:f.jpg")
    ladder.set_rung(rung)
    assert ladder.target_for(SCENE).position == (1.0, 2.0, 3.0)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "ladder.json"
        ladder.save(path)
        again = Ladder.load(path)
    assert again.rung_for(SCENE).source == "gemma:abc:f.jpg"
    assert again.visits[SCENE] == 2


def test_the_reasoner_never_blocks_the_control_loop() -> None:
    class Slow:
        name = "slow"
        last_report = {"probe": "x"}

        def nominate(self, deck, scene, origin, seed=0):
            time.sleep(0.25)
            return Rung(scene=scene, position=(7.0,), label="late",
                        source="slow:1")

    async_nom = AsyncNominator(Slow())
    with tempfile.TemporaryDirectory() as tmp:
        deck = build_log(Path(tmp) / "experience")
        started = time.perf_counter()
        assert async_nom.request(deck, SCENE, None, seed=0)
        # the request itself must not cost the loop anything
        assert time.perf_counter() - started < 0.1
        assert not async_nom.request(deck, SCENE, None, seed=0)  # one at a time
        assert async_nom.collect() is None                       # not yet
        deadline = time.time() + 5.0
        rung = None
        while rung is None and time.time() < deadline:
            rung = async_nom.collect()
        assert rung is not None and rung.source == "slow:1"
        assert async_nom.completions == 1 and async_nom.failures == 0
        assert async_nom.reports and async_nom.reports[0]["probe"] == "x"


def test_a_failing_reasoner_does_not_kill_practice() -> None:
    class Broken:
        name = "broken"

        def nominate(self, deck, scene, origin, seed=0):
            raise RuntimeError("server down")

    async_nom = AsyncNominator(Broken())
    with tempfile.TemporaryDirectory() as tmp:
        deck = build_log(Path(tmp) / "experience")
        async_nom.request(deck, SCENE, None, seed=0)
        deadline = time.time() + 5.0
        while async_nom.failures == 0 and time.time() < deadline:
            async_nom.collect()
        assert async_nom.failures == 1


def test_normalise_dedupes_the_reasoner_s_phrasing() -> None:
    assert normalise("The Tall Stone Archway.") == "tall stone archway"
    assert normalise("a tall  stone archway") == "tall stone archway"


if __name__ == "__main__":
    for name, function in sorted(dict(globals()).items()):
        if name.startswith("test_") and callable(function):
            function()
    print("PASS test_rl_bridge")
