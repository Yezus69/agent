"""GOLDEN — rl.frontier + the frontier A/B: a chooser CANNOT SELECT BACKWARD.

THE MEASUREMENT THIS FREEZES. Two arms of the 2026-08-12 goal A/B were
allowed to pick any row of the deck, and the deck is dominated by where
the agent spends its time -- the middle of what it already covers. The
reasoner arm's coverage fell 29% (novelty cells 917 -> 651, median radius
327 -> 201), replicating the 2026-08-11 prominence arm's signature
(-54% / -48%). The A/B also varied the CANDIDATE SET and the CHOOSER at
once, so it could not attribute either.

What this suite proves, and what it would catch:

  1. THE HARD FILTER IS STRUCTURAL. Interior states are not in the
     candidate set at all. If someone widens the supply back to the whole
     deck, the coverage-shrink failure becomes available again and this
     test fails first.
  2. THE FRONTIER MOVES. Cover the edge and the old edge stops being
     offered; the new one is further out. Nothing schedules this.
  3. DEPTH IS THE ORDERING, and it is measured from where episodes
     START. A candidate set that is not ordered outward is a fringe, not
     a direction.
  4. THE A/B IS MATCHED. Both choosers are handed the IDENTICAL candidate
     list, and the control's rule is not secretly the frontier's own
     order -- otherwise the "control" would be a depth chooser wearing a
     control's name and the comparison would measure nothing.
  5. THE REASONER DEFERS RATHER THAN INVENTS. An objective visible from
     no frontier state does not produce a goal; the arm falls back to the
     control rule over the same candidates and COUNTS it. A run whose
     `reasoner_fraction` is near zero is two control arms and must be
     readable as one.
  6. COLD START. Empty deck, no metric, no anchor: no candidates, no
     crash, no goals. The frontier needs no corpus and no reasoner.
  7. AN EMPTY FRONTIER MEANS NO EXPERIENCE, NEVER "FULLY EXPLORED". A
     supply that silently stops proposing is the blind instrument this
     program has already paid for twice.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
for entry in (REPO / "scripts" / "core", REPO / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import numpy as np  # noqa: E402

from rl.adapter import GameState  # noqa: E402
from rl.experience import ExperienceDeck, ExperienceLog  # noqa: E402
from rl.frontier import (  # noqa: E402
    FrontierIndex, cell_of, frontier_candidates, frontier_report)
from rl.goalsetter import (  # noqa: E402
    BindingChooser, FrontierGoalSetter, GoalSetterSettings, NoveltyChooser,
    load_goal_setter)

SCENE = (16, 1)
CELL = 100.0
OBS = 16


def state(x, y=0.0, z=0.0, scene=SCENE) -> GameState:
    return GameState(valid=True, position=(x, y, z), counters=(0,),
                     scene=scene, alive=True, frozen=False, in_world=True)


def build_deck(directory: Path, xs, ticks=None, scene=SCENE) -> ExperienceDeck:
    """Frames at the given x positions, one per position."""

    log = ExperienceLog(directory, run="t", every_ticks=1, cap=10_000)
    for i, x in enumerate(xs):
        native = np.full((24, 32, 3), (i * 7) % 255, dtype=np.uint8)
        log.record(native, state(float(x), scene=scene),
                   tick=int(i if ticks is None else ticks[i]), env=0)
    log.close()
    return ExperienceDeck.load(directory)


# ---------------------------------------------------------------- 1, 3
def test_only_boundary_states_are_offered_and_they_are_ordered_outward():
    with tempfile.TemporaryDirectory() as tmp:
        # A solid line of cells 0..9 along x. Cells 0 and 9 are the only
        # ones with an empty axis-neighbour along x -- but every cell is
        # exposed along y and z, so the filter must be about the WHOLE
        # neighbourhood, and the interior cells must still lose.
        xs = [i * CELL + 10.0 for i in range(10)]
        deck = build_deck(Path(tmp) / "e", xs)
        index = FrontierIndex(deck.rows, CELL)
        assert len(index) == 10
        assert index.exposure(cell_of((10.0, 0.0, 0.0), CELL)) == 5
        assert index.exposure(cell_of((410.0, 0.0, 0.0), CELL)) == 4, (
            "an interior cell must have one fewer empty neighbour than an "
            "end cell; the exposure count is what makes selecting backward "
            "structurally unavailable")

        got = frontier_candidates(deck, SCENE, cell=CELL, count=8,
                                  anchor=(10.0, 0.0, 0.0), min_exposure=5)
        assert [c.cell for c in got] == [
            cell_of((xs[-1], 0.0, 0.0), CELL),
            cell_of((xs[0], 0.0, 0.0), CELL)], (
            "only the two end cells are boundary cells at exposure 5, and "
            "the FAR one must come first: depth from where episodes start "
            "is the ordering, or the frontier is a fringe not a direction")
        assert got[0].depth > got[1].depth
        assert got[0].depth_units == "state"

        report = frontier_report(got)
        assert report["candidates"] == 2
        assert report["depth_mean"] > 0


# ------------------------------------------------------------------- 2
def test_the_frontier_moves_when_the_agent_covers_it():
    with tempfile.TemporaryDirectory() as tmp:
        near = build_deck(Path(tmp) / "a", [i * CELL + 10.0 for i in range(5)])
        far = build_deck(Path(tmp) / "b", [i * CELL + 10.0 for i in range(9)])
        before = frontier_candidates(near, SCENE, cell=CELL, count=1,
                                     anchor=(10.0, 0.0, 0.0), min_exposure=5)
        after = frontier_candidates(far, SCENE, cell=CELL, count=1,
                                    anchor=(10.0, 0.0, 0.0), min_exposure=5)
        assert before and after
        assert after[0].depth > before[0].depth, (
            "the frontier did not move outward when the agent covered more "
            "ground; a goal supply that does not expand with the agent "
            "cannot ever name somewhere new")
        assert after[0].cell != before[0].cell


# ------------------------------------------------------------------- 4
def test_both_arms_are_handed_the_identical_candidate_list():
    """The A/B's whole validity. The setter computes the frontier ONCE and
    passes it to the chooser, so an arm cannot see a different menu."""

    seen: list[list] = []

    class Recorder(NoveltyChooser):
        def choose(self, candidates, deck, count, seed):
            seen.append([c.cell for c in candidates])
            return super().choose(candidates, deck, count, seed)

    with tempfile.TemporaryDirectory() as tmp:
        deck = build_deck(Path(tmp) / "e",
                          [i * CELL + 10.0 for i in range(12)])
        for _ in range(2):
            setter = FrontierGoalSetter(
                Recorder(), OBS, cell=CELL, count=2, candidates=6,
                min_exposure=1, anchor_provider=lambda s: (10.0, 0.0, 0.0))
            setter.propose(deck, SCENE, (), seed=7)
        assert seen[0] == seen[1] and seen[0], (
            "the candidate list was not reproducible; two arms could then "
            "differ in the pool as well as the chooser, which is exactly "
            "what the previous A/B could not separate")


def test_the_control_rule_is_not_the_frontiers_own_order():
    """A control that just took the head of an outward-ordered list would
    be a depth chooser, and the A/B would measure nothing."""

    with tempfile.TemporaryDirectory() as tmp:
        # Deep cells are visited often; a shallow edge cell is visited
        # once. Depth order and visit order therefore disagree.
        xs = [10.0] + [900.0, 910.0, 920.0, 930.0]
        deck = build_deck(Path(tmp) / "e", xs)
        candidates = frontier_candidates(
            deck, SCENE, cell=CELL, count=8, anchor=(0.0, 0.0, 0.0),
            min_exposure=1)
        assert len(candidates) >= 2
        assert candidates[0].visits > candidates[-1].visits
        picked = NoveltyChooser().choose(candidates, deck, 1, seed=0)
        assert picked[0][0].cell == candidates[-1].cell, (
            "the control picked the frontier's own first candidate; it must "
            "re-sort by the agent's visit counts or the two arms differ in "
            "nothing measurable")


# ------------------------------------------------------------------- 5
class _Stub:
    """A reasoner that names one thing and can see it nowhere."""

    def __init__(self, visible_frame: str = "") -> None:
        self.visible = visible_frame
        self.calls = 0

    def _generate(self, images, prompt, max_new_tokens=None, salt=""):
        self.calls += 1
        if prompt.startswith("The attached"):
            return "GAME: unknown\n1. a tall stone archway\n"
        name = Path(images[0]).name if images else ""
        hit = bool(self.visible) and name == self.visible
        if prompt.startswith("Where is"):
            return "100 100 900 900" if hit else "NONE"
        if "there is no" in prompt:              # the INVERSE question
            return "NO" if hit else "YES"
        return "YES" if hit else "NO"


def _client(stub):
    from rl.bridge import VoteClient

    return VoteClient(stub)


def test_the_reasoner_defers_when_its_objective_is_visible_nowhere():
    with tempfile.TemporaryDirectory() as tmp:
        deck = build_deck(Path(tmp) / "e",
                          [i * CELL + 10.0 for i in range(8)])
        candidates = frontier_candidates(deck, SCENE, cell=CELL, count=6,
                                         anchor=(10.0, 0.0, 0.0),
                                         min_exposure=1)
        blind = BindingChooser(_client(_Stub("")),
                               settings=GoalSetterSettings(coarse_votes=1))
        picked = blind.choose(candidates, deck, 2, seed=0)
        assert len(picked) == 2, (
            "an objective nobody can see must not stop the run: hindsight "
            "expansion continues until the frontier reaches somewhere it "
            "IS visible")
        assert blind.last_report["by_reasoner"] == 0
        assert blind.last_report["deferred"] == 2
        assert blind.last_report["reasoner_fraction"] == 0.0, (
            "a run that is silently two control arms must say so; the last "
            "A/B nearly became that and nothing in the summary would have "
            "shown it")


def test_the_reasoner_picks_the_frontier_state_its_objective_binds_to():
    with tempfile.TemporaryDirectory() as tmp:
        deck = build_deck(Path(tmp) / "e",
                          [i * CELL + 10.0 for i in range(8)])
        candidates = frontier_candidates(deck, SCENE, cell=CELL, count=6,
                                         anchor=(10.0, 0.0, 0.0),
                                         min_exposure=1)
        target = candidates[-1]
        seeing = BindingChooser(_client(_Stub(target.row.frame.name)),
                                settings=GoalSetterSettings(coarse_votes=1))
        picked = seeing.choose(candidates, deck, 2, seed=0)
        assert picked[0][0].cell == target.cell, (
            "binding is the ~0.9 operation and it must be what selects; "
            "nothing here may rank, which is measured at chance")
        assert seeing.last_report["by_reasoner"] == 1
        assert 0.0 < seeing.last_report["reasoner_fraction"] <= 1.0
        assert all(c.cell in {x.cell for x in candidates}
                   for c, _ in picked), (
            "the reasoner emitted a state that was not on the frontier; a "
            "chooser may choose, never invent")


# ---------------------------------------------------------------- 6, 7
def test_cold_start_proposes_nothing_and_raises_nothing():
    with tempfile.TemporaryDirectory() as tmp:
        empty = ExperienceDeck([])
        assert frontier_candidates(empty, SCENE, cell=CELL, count=8) == []
        setter = load_goal_setter("novelty", OBS, supply="frontier",
                                  cell=CELL, count=4)
        assert setter.propose(empty, None, (), seed=0) == []
        assert setter.last_report["reason"] == "no_scene"
        # With frames but no metric and no anchor the depth falls back to
        # the deck's own centroid rather than going missing.
        deck = build_deck(Path(tmp) / "e", [0.0, 500.0])
        got = frontier_candidates(deck, SCENE, cell=CELL, count=4)
        assert len(got) == 2 and got[0].depth_units == "state"


def test_an_exhausted_map_relaxes_the_filter_instead_of_going_silent():
    with tempfile.TemporaryDirectory() as tmp:
        deck = build_deck(Path(tmp) / "e", [i * CELL + 10.0 for i in range(3)])
        # Nothing has six empty neighbours here, so the filter must relax
        # by ONE step -- to five -- and return the two end cells, rather
        # than return nothing or collapse straight to "every cell".
        got = frontier_candidates(deck, SCENE, cell=CELL, count=4,
                                  min_exposure=6)
        assert len(got) == 2 and all(c.exposure == 5 for c in got), (
            "no cell has six empty neighbours, and the supply went silent "
            "or over-relaxed instead of stepping down by one; an empty "
            "frontier must mean 'no experience', never 'fully explored'")


def test_an_unknown_supply_raises_rather_than_becoming_the_control():
    for bad in ("everything", "deck2", ""):
        try:
            load_goal_setter("novelty", OBS, supply=bad)
        except KeyError:
            continue
        raise AssertionError(
            f"supply {bad!r} was silently accepted; a typo in a config "
            "would run the control arm and report it as the treatment")


# ---------------------------------------------------------------------
# THE COLLISION THAT VOIDED THE FIRST LONG A/B. Measured 2026-08-12 on a
# live 31-minute arm: `refused_too_close: 4, proposed: 0` at EVERY
# refresh, 0 frontier goals banked, because the separation rule is
# SOURCE-SCOPED and `GoalMinter` emits its own provenance "novelty"
# continuously. A chooser named "novelty" had every pick checked against
# the minter's whole bank; a chooser named "reasoner" was checked only
# against its own and was never refused. The two arms would have
# differed in WHETHER THE MECHANISM UNDER TEST WAS SWITCHED ON.
# ---------------------------------------------------------------------
def test_the_setters_provenance_cannot_collide_with_the_minters():
    from rl.rings import _GOAL_LABELS

    novelty = FrontierGoalSetter(NoveltyChooser(), OBS)
    assert novelty.goal_source == "frontier-novelty"
    assert novelty.goal_source not in _GOAL_LABELS, (
        "the frontier setter stamps a provenance the goal MINTER also "
        "emits; the source-scoped separation rule then refuses every "
        "frontier pick, and an arm whose chooser happens to be named "
        "differently silently keeps its supply")
    for minted in _GOAL_LABELS:
        assert not novelty.goal_source == minted


def test_both_arms_are_separation_scoped_the_same_way():
    """Symmetry, not just avoidance. Whatever the chooser is called, the
    setter's provenance must be built the same way in both arms, or the
    fix for one arm becomes the confound for the other."""

    class Fake(NoveltyChooser):
        name = "reasoner"

    a = FrontierGoalSetter(NoveltyChooser(), OBS)
    b = FrontierGoalSetter(Fake(), OBS)
    assert a.goal_source == "frontier-novelty"
    assert b.goal_source == "frontier-reasoner"
    assert a.goal_source.split("-")[0] == b.goal_source.split("-")[0]

    with tempfile.TemporaryDirectory() as tmp:
        # A bank full of MINTER goals sitting on the same cells. Neither
        # arm may be silenced by it, and both must behave identically.
        from rl.goals import Goal

        deck = build_deck(Path(tmp) / "e",
                          [i * CELL + 10.0 for i in range(8)])
        minted = [Goal(pixels=np.zeros((OBS, OBS, 3), dtype=np.uint8),
                       position=r.position, scene=r.scene, source="novelty")
                  for r in deck.rows]
        counts = []
        for setter in (a, b):
            setter.anchor_provider = lambda s: (10.0, 0.0, 0.0)
            counts.append(len(setter.propose(deck, SCENE, minted, seed=3)))
        assert counts[0] == counts[1] > 0, (
            f"arms proposed {counts} against the same minter-filled bank; "
            "that difference is not the chooser, it is the separation key")


def test_a_replayed_goal_is_not_the_first_thing_evicted():
    """The seeded goals are a run's only objectives ahead of experience,
    and the minter emits hundreds an hour. Measured: 215 minted in 31
    minutes against a 512 bank holding 96 replayed goals."""

    from rl.goals import Goal, GoalBank

    bank = GoalBank(OBS, 4)
    def g(source, x):
        return Goal(pixels=np.zeros((OBS, OBS, 3), dtype=np.uint8),
                    position=(x, 0.0, 0.0), scene=SCENE, source=source)
    bank.add(g("replay", 0.0))
    bank.add(g("reasoner", 1.0))
    for i in range(6):
        bank.add(g("novelty", 10.0 + i))
    sources = [x.source for x in bank.goals]
    assert "replay" in sources and "reasoner" in sources, (
        f"eviction spent the GIVEN goals first ({sources}); a long run "
        "would throw away every seeded objective within the hour")


def test_the_module_names_no_game():
    import re

    banned = re.compile(
        r"\b(sm64|mario|luigi|bowser|castle|painting|bob[- ]?omb|nintendo|"
        r"n64|coin|goomba|koopa|stars?)\b", re.IGNORECASE)
    source = (REPO / "scripts" / "core" / "rl" / "frontier.py").read_text(
        encoding="utf-8")
    hits = banned.findall(source)
    assert not hits, (
        f"rl/frontier.py names a game: {hits}; the frontier must port to a "
        "second game with the adapter and nothing else")
    assert "rl.games" not in source


if __name__ == "__main__":
    for name, function in sorted(list(globals().items())):
        if name.startswith("test_"):
            function()
    print("PASS test_rl_frontier")
