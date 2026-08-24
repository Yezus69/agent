"""GOLDEN — rl.goals: a goal is a picture, and hindsight makes the data.

L-79 form (2026-08-22): every measurement in this module is over VIEW
vectors (rl.view, the 192-dim pooled-gray frame state) and DECKS of
views of one place. Telemetry position rides on Goal and GameState as
record metadata only; nothing here is allowed to measure with it.
RETIRED under L-79, tests deleted with the mechanisms: the Euclidean
coordinate fallback in GoalPotential (shaping is FLAT without a trained
metric now), coordinate-radius arrival (arrival is a same-scene deck
match at a fixed view tolerance), and every position-array assertion.

Two properties are load-bearing here.

TELESCOPING. The goal term is potential-based with a shaping discount
of 1, so a window that wanders out and comes back must be worth exactly
the per-decision step cost and nothing else. Every dense signal this
program built before was farmable in some direction (standing still
paid, aiming paid, falling paid), and each one cost a night of GPU time
to find out. With no trained metric the potential goes FLAT rather
than inventing a number (the honest cold start).

HINDSIGHT NEEDS NO HISTORY. `test_cold_start_needs_no_history` builds a
relabeller with an empty bank, no reachability metric, and one window of
made-up view states, and requires a usable goal and a dense reward out
of it. On a fresh game that is the whole situation, and a component
that silently requires a corpus is rejected in review.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
for entry in (REPO / "scripts" / "core", REPO / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import numpy as np  # noqa: E402

from rl.adapter import GameState  # noqa: E402
from rl.goals import (  # noqa: E402
    DECK_MAX, Goal, GoalBank, GoalPotential, HINDSIGHT_DECK_SPAN,
    HindsightRelabeler)
from rl.view import VIEW_DIM, deck_distance, view_vec  # noqa: E402

SIZE = 16

# The relabeler tolerances every test below is calibrated against.
GOAL_TAU = 0.9
MIN_SEPARATION = max(1.8, 2.0 * GOAL_TAU)   # the relabeler's own rule


def _image(value: int) -> np.ndarray:
    return np.full((SIZE, SIZE, 3), value % 256, dtype=np.uint8)


def _bump(center: float, width: float = 6.0) -> np.ndarray:
    """A smooth 192-dim bump: a STRUCTURED view fixture.

    Pixel noise pools flat, so noise images make indistinguishable
    views; sliding a bump along the vector gives a deterministic
    "walk" whose distances are known: adjacent centers 10 apart are
    ~3.26 apart in view units, saturating near ~4.6 when far.
    """

    idx = np.arange(VIEW_DIM, dtype=np.float32)
    return np.exp(-0.5 * ((idx - float(center)) / float(width)) ** 2
                  ).astype(np.float32)


def _vstate(view, scene=(16, 1), position=()) -> GameState:
    return GameState(valid=True, position=tuple(position), counters=(0,),
                     scene=tuple(scene), alive=True, frozen=False,
                     in_world=True,
                     view=np.asarray(view, dtype=np.float32))


def _goal(value: int, scene=(16, 1), source: str = "novelty",
          **kwargs) -> Goal:
    return Goal(pixels=_image(value), scene=tuple(scene), source=source,
                position=(float(value), 0.0, 0.0), **kwargs)


def _relabeler(fraction: float = 1.0, capacity: int = 32,
               metric=None, **kwargs) -> HindsightRelabeler:
    return HindsightRelabeler(
        n_envs=2, capacity=capacity,
        potential=GoalPotential(metric=metric),
        bank=GoalBank(SIZE, capacity=8), goal_bonus=10.0,
        goal_tau=GOAL_TAU, progress_weight=1.0, step_cost=0.002,
        clip=20.0, fraction=fraction, seed=0, **kwargs)


def _window(length: int):
    rows = np.arange(length, dtype=np.int64)[None, :]
    is_first = np.zeros((1, length), dtype=bool)
    is_first[0, 0] = True
    return rows, is_first


class _FakeScenes:
    """SceneVocab stand-in: opaque tuples -> dense ids."""

    def __init__(self) -> None:
        self._ids: dict[tuple, int] = {}

    def lookup(self, scene) -> int:
        key = tuple(int(v) for v in scene)
        if key not in self._ids:
            self._ids[key] = len(self._ids)
        return self._ids[key]


class _FakeMetric:
    """rl.reach stand-in: READY, d(a, b) = ||a - b|| * 10 decisions,
    NaN across scenes. Deterministic, so shaping is checkable exactly."""

    ready = True

    def __init__(self) -> None:
        self.scenes = _FakeScenes()

    def distance(self, views, scene_ids, goal_views, goal_scene_ids
                 ) -> np.ndarray:
        views = np.atleast_2d(np.asarray(views, dtype=np.float32))
        goal = np.asarray(goal_views[0], dtype=np.float32).reshape(-1)
        out = (np.linalg.norm(views - goal[None, :], axis=1)
               * 10.0).astype(np.float64)
        scene_ids = np.asarray(scene_ids, dtype=np.int64).reshape(-1)
        goal_id = int(np.asarray(goal_scene_ids).reshape(-1)[0])
        out[scene_ids != goal_id] = np.nan
        return out


def test_goal_rejects_anything_that_is_not_an_image() -> None:
    for bad in (np.zeros((SIZE, SIZE, 3), dtype=np.float32),
                np.zeros((SIZE, SIZE), dtype=np.uint8),
                [[0]]):
        try:
            Goal(pixels=bad, scene=(1,), source="novelty")
        except (TypeError, ValueError):
            continue
        raise AssertionError(f"accepted a non-image goal: {type(bad)}")
    try:
        Goal(pixels=_image(1), scene=(1,), source="")
    except ValueError:
        pass
    else:
        raise AssertionError("accepted a goal with no provenance")
    # A malformed view or deck is a corrupt goal, not a quiet default.
    for bad_kwargs in ({"view": np.zeros(5, dtype=np.float32)},
                       {"deck": np.zeros((2, 5), dtype=np.float32)}):
        try:
            Goal(pixels=_image(1), scene=(1,), source="novelty",
                 **bad_kwargs)
        except ValueError:
            continue
        raise AssertionError(f"accepted a malformed {list(bad_kwargs)}")
    print("PASS goal validation (pixels, provenance, view, deck)")


def test_goal_view_is_a_fixed_function_of_pixels() -> None:
    """A Goal built from pixels alone is view-bearing by construction,
    and the view is EXACTLY view_vec(pixels) — the fixed-function rule
    that makes old pixel-only banks upgradeable without approximation.
    Position is record metadata: absent is fine, present roundtrips."""

    blocks = (np.arange(16, dtype=np.uint8).reshape(4, 4) * 15)
    pixels = np.repeat(np.kron(blocks, np.ones((4, 4), dtype=np.uint8)
                               )[:, :, None], 3, axis=2)
    goal = Goal(pixels=pixels, scene=(16, 1), source="novelty")
    assert goal.view is not None and goal.view.shape == (VIEW_DIM,)
    assert np.array_equal(goal.view, view_vec(pixels)), (
        "a goal built without view= must compute EXACTLY view_vec(pixels)")
    assert goal.deck.shape == (1, VIEW_DIM)
    assert np.array_equal(goal.deck[0], goal.view), (
        "the default deck is the goal's own view")

    # An explicit view/deck is honored, and the deck is bounded.
    explicit = Goal(pixels=pixels, scene=(16, 1), source="novelty",
                    view=_bump(50),
                    deck=np.stack([_bump(50), _bump(90)]))
    assert np.array_equal(explicit.view, _bump(50))
    assert explicit.deck.shape == (2, VIEW_DIM)
    album = np.stack([_bump(10.0 * k) for k in range(DECK_MAX + 3)])
    capped = Goal(pixels=pixels, scene=(16, 1), source="novelty",
                  deck=album)
    assert capped.deck.shape[0] == DECK_MAX, (
        "a deck is poses of ONE place, not an album")

    # Record/no-position honesty: () constructs, meta roundtrips.
    assert goal.position == ()
    rich = Goal(pixels=pixels, scene=(16, 1), source="reasoner",
                position=(1.0, 2.0, 3.0), label="door", tick=7)
    assert rich.meta() == {"position": [1.0, 2.0, 3.0],
                           "scene": [16, 1], "source": "reasoner",
                           "label": "door", "tick": 7}
    print("PASS goal view is view_vec(pixels); position is record-only")


def test_goal_bank_round_trip_and_eviction() -> None:
    """L-59: a REF names one picture for as long as it is banked.

    The bank used to hand out positional indices and evict by shifting
    the list, so ONE eviction re-pointed every reference above the drop:
    replay's stored goal_ref, the hindsight mirror's, and the mission's
    bindings alike. run4 saturated its bank 43% of the way through an
    hour, and every goal image served after that was a coin flip.
    L-79 addition: views and decks are agent state too and must survive
    the checkpoint exactly.
    """

    bank = GoalBank(SIZE, capacity=3)
    refs = [bank.add(_goal(value)) for value in (10, 60, 110)]
    assert refs == [0, 1, 2] and len(bank) == 3
    pictures = {ref: np.array(bank.image(ref)) for ref in refs}
    # Full: the oldest NON-reasoner goal goes, because a proposed goal is
    # scarcer than one the agent minted for itself.
    bank.goals[1] = Goal(pixels=bank.image(refs[1]),
                         position=(60.0, 0.0, 0.0),
                         scene=(16, 1), source="reasoner")
    fresh = bank.add(_goal(210))
    assert len(bank) == 3
    assert any(g.source == "reasoner" for g in bank.goals), \
        "eviction threw away the reasoner's goal first"
    assert fresh not in refs, "a retired ref was handed out again"
    retired = [r for r in refs if bank.get(r) is None]
    assert len(retired) == 1, "exactly one ref should have been retired"
    for ref in refs:
        if ref in retired:
            assert not bank.image(ref).any(), \
                "a retired ref must serve BLACK, never another place"
            continue
        assert np.array_equal(bank.image(ref), pictures[ref]), \
            "a live ref changed which picture it names"
    # Every banked goal is view-bearing, and the view is the fixed
    # function of its own picture (nothing here was given a view=).
    for ref in refs + [fresh]:
        goal = bank.get(ref)
        if goal is not None:
            assert np.array_equal(goal.view, view_vec(bank.image(ref)))

    # Grow one deck before the roundtrip so the roundtrip has a deck of
    # more than one view to preserve. Growth is ANCHORED (review,
    # 2026-08-22): a nearby pose (within DECK_ANCHOR_GAP of the LEAD
    # view) is admitted; a far view is refused, however it arrived —
    # without the anchor, arrival evidence could creep away from the
    # pictured place one goal_tau hop at a time.
    lead = bank.get(fresh).view
    pose = lead.copy()
    pose[:8] += 0.2                       # ~0.57 from the lead: a pose
    assert bank.extend_deck(fresh, pose) is True
    assert bank.get(fresh).deck.shape[0] == 2
    assert bank.extend_deck(fresh, _bump(40)) is False, (
        "a view beyond DECK_ANCHOR_GAP of the lead must not join the "
        "deck (arrival-region creep)")
    assert bank.get(fresh).deck.shape[0] == 2

    with tempfile.TemporaryDirectory() as directory:
        bank.save(Path(directory))
        restored = GoalBank.load(Path(directory))
    assert restored is not None and len(restored) == len(bank)
    for ref in refs + [fresh]:
        here, there = bank.get(ref), restored.get(ref)
        assert (here is None) == (there is None), ref
        if here is not None:
            assert here.position == there.position
            assert here.scene == there.scene
            assert np.array_equal(bank.image(ref), restored.image(ref))
            assert np.array_equal(here.view, there.view), (
                "a goal's VIEW changed across the checkpoint")
            assert here.deck.shape == there.deck.shape
            assert np.array_equal(here.deck, there.deck), (
                "a goal's DECK changed across the checkpoint")
    assert restored.add(_goal(1)) > fresh, \
        "a reloaded bank must not re-issue refs it has already spent"
    print("PASS bank refs, eviction, and view/deck roundtrip (L-59)")


def test_potential_is_flat_without_a_metric() -> None:
    """L-79: no trained metric, no number. The old Euclidean fallback
    measured telemetry coordinates the next game will not supply; the
    honest cold start is a FLAT potential — zero everywhere, near or
    far, same scene or not — never an invented distance."""

    potential = GoalPotential(metric=None)
    assert potential.learned is False
    goal = Goal(pixels=_image(3), scene=(16, 1), source="novelty",
                view=_bump(100))
    near = _vstate(_bump(101))
    far = _vstate(_bump(20))
    elsewhere = _vstate(_bump(100), scene=(6, 1))
    for state in (near, far, elsewhere):
        assert potential.value(state, goal) == 0.0, (
            "a metricless potential invented a distance")
    viewless = GameState(valid=True, position=(0.0,), counters=(0,),
                         scene=(16, 1), alive=True, frozen=False,
                         in_world=True)
    assert potential.value(viewless, goal) == 0.0, (
        "a viewless state is unmeasurable, not at distance zero")

    # An UNTRAINED metric is the same situation as no metric.
    class _Unready:
        ready = False
    assert GoalPotential(metric=_Unready()).learned is False
    print("PASS potential is flat without a ready metric (L-79)")


def test_reached_is_a_same_scene_deck_match() -> None:
    """L-24's null and its recorded fix: one view is a pose, a deck is a
    place. Arrival is a same-scene deck match at a FIXED view
    tolerance; coordinates play no part; extend_deck grows what the
    goal recognizes as itself."""

    potential = GoalPotential(metric=None)
    view_a = _bump(60)
    # view_b: a POSE of the same place — outside the arrival tolerance
    # (so it fails reached() until the deck holds it) but inside
    # DECK_ANCHOR_GAP (so arrival evidence may admit it; a farther view
    # is creep and is refused — pinned in the bank roundtrip test).
    view_b = view_a.copy()
    view_b[:36] += 0.2                     # L2 = 1.2: in the (0.9, 2.0] band
    bank = GoalBank(SIZE, capacity=4)
    ref = bank.add(Goal(pixels=_image(9), scene=(16, 1), source="novelty",
                        view=view_a, position=(500.0, 0.0, 0.0)))
    goal = bank.get(ref)

    assert potential.reached(_vstate(view_a), goal, GOAL_TAU) is True
    assert potential.reached(_vstate(view_a + 0.01), goal, GOAL_TAU) is True
    # Standing at the goal's recorded COORDINATES with a different view
    # is not arrival: nothing measures with position any more.
    impostor = _vstate(view_b, position=(500.0, 0.0, 0.0))
    assert potential.reached(impostor, goal, GOAL_TAU) is False
    # Same view, other scene: two scenes are not two views of one frame.
    assert potential.reached(_vstate(view_a, scene=(6, 1)), goal,
                             GOAL_TAU) is False
    viewless = GameState(valid=True, position=(500.0, 0.0, 0.0),
                         counters=(0,), scene=(16, 1), alive=True,
                         frozen=False, in_world=True)
    assert potential.reached(viewless, goal, GOAL_TAU) is False

    # extend_deck GROWS recognition: the view that failed above succeeds
    # once the bank has pixel-grade evidence it shows the same place.
    assert bank.extend_deck(ref, view_b) is True
    assert potential.reached(impostor, bank.get(ref), GOAL_TAU) is True
    assert bank.get(ref).deck.shape[0] == 2
    # A near-duplicate pose earns no slot, and a retired/unknown ref
    # cannot grow anything.
    assert bank.extend_deck(ref, view_b + 1e-4) is False
    assert bank.extend_deck(9999, view_a) is False
    print("PASS arrival is a same-scene deck match; decks grow (L-24)")


def test_hindsight_picks_a_goal_the_window_actually_reached() -> None:
    relabeler = _relabeler()
    length = 16
    # Bump views sliding 10 slots per step: adjacent views sit ~3.26
    # apart, so the ONLY rows within the 0.9 arrival tolerance of the
    # pick's deck are rows whose own view IS a deck member -- otherwise
    # arrival is legitimately paid early and the assertion below is
    # wrong about the mechanism rather than about the code.
    views = [_bump(20.0 + 10.0 * t) for t in range(length)]
    for slot, view in enumerate(views):
        relabeler.record(0, slot, _vstate(view), base_reward=-0.002)
    rows, is_first = _window(length)
    answer = relabeler.relabel(np.array([0]), rows, is_first)

    goal_row = int(answer["goal_row"][0])
    assert goal_row >= length // 2, (
        "a hindsight goal must come from the BACK of the window, or most of "
        "the window is not 'before' it and the shaping term shapes nothing")
    assert bool(answer["relabelled"][0]) is True
    bonus_rows = np.flatnonzero(answer["reward"][0] > 9.0)
    assert bonus_rows.size == 1, (
        f"the arrival bonus must be paid ONCE, got rows {bonus_rows}")
    bonus_row = int(bonus_rows[0])
    assert goal_row - HINDSIGHT_DECK_SPAN <= bonus_row <= goal_row, (
        "arrival paid outside the pick's own neighborhood deck")
    assert int(answer["terminal"][0].sum()) == 0, (
        "L-61: hindsight FORGED a termination. A goal drawn from a "
        "window's own future is reached in 100% of relabelled windows by "
        "construction; calling that arrival terminal taught the "
        "continuation head an episode-end rate of 1.25% against a true "
        "0.048%, and since the imagination discount is gamma * cont, an "
        "advertised 33.3 s horizon was delivered as 1.4 s")
    print("PASS hindsight picks a reached view, pays arrival once")


def test_hindsight_goals_are_at_act_time_distance() -> None:
    """L-70: train on the distribution you deploy on; L-58 mirrored: no
    goal under the agent's own feet, measured in VIEW units against the
    window's start deck now that coordinates are record-only.

    Measured at HEAD 96fc95c (coordinate era): hindsight goals sat a
    median 715 world units away with 26-32% ALREADY INSIDE the arrival
    radius at t=0, while acted goals sat a median 5,871 away -- 8x
    apart. The goal-image mechanism had never been trained on a goal
    further off than the agent's own next few seconds, and it reached 5
    of 1,127 acted goals.
    """

    relabeler = _relabeler()
    length = 16
    views = np.stack([_bump(20.0 + 10.0 * t) for t in range(length)])
    start_deck = views[:3]                # the relabeler's own start deck
    for slot in range(length):
        relabeler.record(0, slot, _vstate(views[slot]), base_reward=-0.002)
    rows, is_first = _window(length)
    for _ in range(25):
        answer = relabeler.relabel(np.array([0]), rows, is_first)
        row = int(answer["goal_row"][0])
        assert row >= 0
        gap = deck_distance(views[row], start_deck)
        assert gap >= MIN_SEPARATION, (
            f"drew a goal {gap:.2f} view units from the start deck: the "
            f"director refuses a goal it is standing on (L-58) and the "
            f"relabeler must too")

    # A window that never leaves the start's tolerance has NO honest
    # goal: relabelling it would be an arrival farm with the agent
    # standing still. It still trains -- on the no-goal distribution,
    # with the environment's own payments and terminals untouched.
    hover_views = np.stack([_bump(30.0 + 0.1 * t) for t in range(length)])
    assert max(deck_distance(v, hover_views[:3])
               for v in hover_views) <= GOAL_TAU, "fixture drifted too far"
    hover = _relabeler()
    for slot in range(length):
        base, terminated = -0.002, False
        if slot == 4:
            base, terminated = -1.002, True     # a death, mid-hover
        hover.record(1, slot, _vstate(hover_views[slot]),
                     base_reward=base, terminated=terminated)
    answer = hover.relabel(np.array([1]), rows, is_first)
    assert int(answer["goal_row"][0]) == -1
    assert int(answer["goal_bank"][0]) == -1
    assert not bool(answer["relabelled"][0])
    expected = np.full(length, -0.002, dtype=np.float32)
    expected[4] = -1.002
    assert np.allclose(answer["reward"][0], expected, atol=1e-6), (
        "a goalless window must still carry exactly what the environment "
        "paid it")
    assert bool(answer["terminal"][0, 4]) and \
        int(answer["terminal"][0].sum()) == 1, (
            "L-61 on the no-goal path: the environment's own terminal "
            "must pass through, and no other may appear")
    assert hover.report()["skipped"] == 1
    print("PASS hindsight goals sit at act-time distance (L-70)")


def test_a_loop_pays_no_shaping_without_a_metric() -> None:
    """The telescoping golden, translated to the flat cold start: with
    metric=None there is NO shaping term at all, so any window -- loop
    or line -- is worth its base rewards plus at most ONE arrival bonus
    where its views first re-enter the goal's deck."""

    relabeler = _relabeler(fraction=0.0)
    bank = relabeler.bank
    walk = [_bump(20.0 + 10.0 * t) for t in range(8)]
    walk = walk + walk[::-1]              # out and back; ends where it began
    length = len(walk)
    rows, is_first = _window(length)

    # A goal the walk never sees: the loop is worth EXACTLY its base.
    far_ref = bank.add(Goal(pixels=_image(5), scene=(16, 1),
                            source="novelty", view=_bump(180)))
    for slot, view in enumerate(walk):
        relabeler.record(0, slot, _vstate(view), goal_ref=far_ref,
                         base_reward=-0.002)
    answer = relabeler.relabel(np.array([0]), rows, is_first)
    assert int(answer["goal_row"][0]) == -1, "kept the stored goal, as asked"
    assert int(answer["goal_bank"][0]) == far_ref
    assert np.allclose(answer["reward"][0],
                       np.full(length, -0.002, dtype=np.float32),
                       atol=1e-6), (
        "a metricless loop earned shaping: the goal term is farmable by "
        "pacing before the metric is even trained")
    assert int(answer["terminal"][0].sum()) == 0

    # A goal whose deck the walk re-enters TWICE pays once, at the
    # first match (rows 4 and 11 both hold the deck's view).
    seen_ref = bank.add(Goal(pixels=_image(6), scene=(16, 1),
                             source="novelty", view=_bump(60.0)))
    for slot, view in enumerate(walk):
        relabeler.record(1, slot, _vstate(view), goal_ref=seen_ref,
                         base_reward=-0.002)
    answer = relabeler.relabel(np.array([1]), rows, is_first)
    reward = answer["reward"][0]
    bonus_rows = np.flatnonzero(reward > 9.0)
    assert list(bonus_rows) == [4], (
        f"arrival must be paid once at the FIRST deck match (row 4), "
        f"got rows {list(bonus_rows)}")
    assert abs(float(reward[4]) - (10.0 - 0.002)) < 1e-5
    assert abs(float(reward[11]) + 0.002) < 1e-6, (
        "re-entering the deck later in the same window was paid again")
    print("PASS a metricless window pays base + one arrival, no shaping")


def test_shaping_telescopes_under_a_ready_metric() -> None:
    """With a ready metric, reward is base + goal_bonus at the first
    deck match + progress_weight * (phi_t - phi_{t-1}) per step, so the
    shaping SUM is phi_last - phi_first and a closed loop nets exactly
    zero. This is the whole reason the shaping discount is 1.0 (see
    rl.reward's measurement)."""

    metric = _FakeMetric()
    relabeler = _relabeler(fraction=0.0, metric=metric)
    assert relabeler.potential.learned is True
    bank = relabeler.bank
    scale = relabeler.potential.reach_scale

    def expected_series(views, goal_view, base):
        phi = -np.linalg.norm(
            np.stack(views).astype(np.float64)
            - np.asarray(goal_view, dtype=np.float64)[None, :],
            axis=1) * 10.0 / scale
        series = np.array(base, dtype=np.float64)
        series[1:] += phi[1:] - phi[:-1]
        return series, phi

    # One-way approach: goal is the window's own last view.
    length = 12
    line = [_bump(20.0 + 10.0 * t) for t in range(length)]
    rows, is_first = _window(length)
    ref = bank.add(Goal(pixels=_image(7), scene=(16, 1), source="novelty",
                        view=line[-1]))
    for slot, view in enumerate(line):
        relabeler.record(0, slot, _vstate(view), goal_ref=ref,
                         base_reward=-0.002)
    answer = relabeler.relabel(np.array([0]), rows, is_first)
    base = np.full(length, -0.002)
    expected, phi = expected_series(line, line[-1], base)
    expected[length - 1] += 10.0          # first (only) deck match
    assert np.allclose(answer["reward"][0], expected, atol=1e-4), (
        "reward must be base + arrival + per-step potential differences")
    total = float(answer["reward"][0].sum())
    assert abs(total - (base.sum() + 10.0 + (phi[-1] - phi[0]))) < 1e-3, (
        "the shaping sum must telescope to phi_last - phi_first")
    assert phi[-1] > phi[0], "approach must be NET positive shaping"

    # Closed loop: same start and end view nets ZERO shaping.
    walk = [_bump(20.0 + 10.0 * t) for t in range(8)]
    walk = walk + walk[::-1]
    lrows, lfirst = _window(len(walk))
    far_ref = bank.add(Goal(pixels=_image(8), scene=(16, 1),
                            source="novelty", view=_bump(180)))
    for slot, view in enumerate(walk):
        relabeler.record(1, slot, _vstate(view), goal_ref=far_ref,
                         base_reward=-0.002)
    answer = relabeler.relabel(np.array([1]), lrows, lfirst)
    lbase = np.full(len(walk), -0.002)
    lexpected, _ = expected_series(walk, _bump(180), lbase)
    assert np.allclose(answer["reward"][0], lexpected, atol=1e-4)
    net_shaping = float(answer["reward"][0].sum() - lbase.sum())
    assert abs(net_shaping) < 1e-3, (
        f"a closed loop netted {net_shaping:.5f} of shaping, not zero: "
        f"the goal term is farmable by pacing")
    print("PASS shaping telescopes; a closed loop nets zero")


def test_relabelling_keeps_what_the_environment_paid() -> None:
    """THE STAR MUST SURVIVE HINDSIGHT. Measured 2026-08-12, adversarial
    review of the goal stack, reproduced end to end.

    `_reward_series` composed a reward out of three terms -- the step
    cost, goal shaping, and the arrival bonus -- and the learner used it
    for EVERY sampled sequence, not only the relabelled ones. Everything
    else the environment paid was stored in replay and then thrown away:
    the progress counter (on this game's adapter that is the STAR, the
    only channel the mission's objective ever fires), the death penalty,
    the scene-discovery bonus, novelty. `is_terminal` was overwritten too,
    so a death was neither costly nor absorbing.

    An episode that took a star at step 5 (+10) and died at step 7 (-1)
    reached the learner as eight copies of the step cost, with no
    terminal anywhere. The cheapest behaviour under the reward it
    actually optimised was to die immediately.

    Relabelling changes what the agent was TRYING to do. It must not
    change what happened to it (L-61).
    """

    length, star_at, death_at = 12, 5, 7
    rows, is_first = _window(length)
    views = [_bump(20.0 + 10.0 * t) for t in range(length)]

    def series(with_events: bool):
        # Two relabellers at the SAME seed draw the same hindsight goal,
        # so the difference between the two series is exactly the events.
        relabeler = _relabeler(fraction=1.0)
        for slot in range(length):
            base, terminated = -0.002, False
            if with_events and slot == star_at:
                base += 10.0                   # a progress counter moved
            if with_events and slot == death_at:
                base -= 1.0                    # and then it died
                terminated = True
            relabeler.record(0, slot, _vstate(views[slot]), goal_ref=-1,
                             base_reward=base, terminated=terminated)
        answer = relabeler.relabel(np.array([0]), rows, is_first)
        assert bool(answer["relabelled"][0]), "hindsight did not fire"
        return answer

    lived, happened = series(False), series(True)
    difference = happened["reward"][0] - lived["reward"][0]

    assert abs(float(difference[star_at]) - 10.0) < 1e-4, (
        f"the star reached the learner as {float(difference[star_at]):.3f} "
        f"instead of +10: hindsight discarded the only channel this game's "
        f"objective ever fires")
    assert abs(float(difference[death_at]) + 1.0) < 1e-4, (
        f"dying reached the learner as {float(difference[death_at]):.3f} "
        f"instead of -1: the cheapest behaviour under a reward that does "
        f"not charge for death is to die immediately")
    assert bool(happened["terminal"][0, death_at]), (
        "a death is not terminal after relabelling, so the learner "
        "bootstraps straight through it")
    assert int(happened["terminal"][0].sum()) == 1, (
        "L-61: a terminal appeared that the environment never produced")
    assert not bool(lived["terminal"][0].any()), (
        "the control window has a terminal; the test is not measuring "
        "what it claims to")
    print("PASS relabelling keeps events and terminals (L-61)")


def test_cold_start_needs_no_history() -> None:
    """An empty bank, no metric, one window: still a goal and a gradient."""

    relabeler = _relabeler()
    assert len(relabeler.bank) == 0
    assert relabeler.potential.learned is False
    length = 12
    for slot in range(length):
        relabeler.record(0, slot, _vstate(_bump(20.0 + 10.0 * slot)),
                         base_reward=-0.002)
    rows, is_first = _window(length)
    answer = relabeler.relabel(np.array([0]), rows, is_first)
    assert int(answer["goal_row"][0]) >= 0
    reward = answer["reward"][0]
    assert float(reward.sum()) > 0.0, (
        "hindsight produced no gradient from the agent's own trajectory; on "
        "a fresh game that is the only data there is")
    assert relabeler.report()["relabels"] == 1
    print("PASS cold start needs no history")


def test_invalid_steps_are_skipped_not_scored() -> None:
    relabeler = _relabeler()
    length = 10
    for slot in range(length):
        relabeler.record(0, slot, GameState.invalid())
    rows, is_first = _window(length)
    answer = relabeler.relabel(np.array([0]), rows, is_first)
    assert int(answer["goal_row"][0]) == -1
    assert float(np.abs(answer["reward"]).sum()) == 0.0
    assert not bool(answer["terminal"].any())
    print("PASS invalid steps are skipped, not scored")


def test_hindsight_deck_never_crosses_a_leg_seam() -> None:
    """The adversarial review's reproduction (2026-08-22), as a golden:
    a window straddling a leg boundary, both legs launched from ONE
    anchor. Without the seam/separation guards the pick's neighborhood
    deck absorbs the restored leg's anchor views and the +10 arrival
    bonus is paid for STANDING AT THE SPAWN — the L-58 farm rebuilt
    inside hindsight. The bonus must land on the genuine approach."""

    length = 16
    relabeler = _relabeler(min_separation_tau=1.8)
    anchor = _bump(20)
    for t in range(length):
        if t <= 2 or t >= 11:
            view = anchor                     # the anchor, both legs
        else:
            view = _bump(20 + 14.0 * (t - 2))   # walking away, leg one
        relabeler.record(0, t, _vstate(view), goal_ref=-1,
                         base_reward=-0.002, terminated=(t == 10))
    rows, is_first = _window(length)
    is_first[0, 11] = True                    # the restore: a new leg
    out = relabeler.relabel(np.array([0]), rows, is_first)
    assert int(out["goal_row"][0]) >= 8, "a back-half pick was expected"
    bonus_rows = np.flatnonzero(out["reward"][0] > 5.0)
    assert bonus_rows.size == 1, out["reward"][0]
    assert int(bonus_rows[0]) >= 3, (
        "the arrival bonus fired at the anchor/spawn rows: the deck "
        "crossed the leg seam or ignored the start separation")
    assert out["terminal"][0].tolist() == [t == 10 for t in range(length)], \
        "terminals must stay the environment's own (L-61)"
    print("PASS a hindsight deck never crosses a leg seam")


def test_hindsight_separation_band_is_refused_for_the_draw() -> None:
    """The 0.9..1.8 band is the load-bearing zone of min_separation:
    a candidate there is outside arrival but NOT separated. With a
    genuinely separated candidate available, every draw must take it."""

    length = 16
    relabeler = _relabeler(min_separation_tau=1.8)
    start = _bump(60)
    band = start.copy()
    band[:36] += 0.2                          # L2 1.2: in the band
    clear = _bump(160)                        # ~4.6: separated
    for t in range(length):
        view = start if t <= 7 else (band if t <= 11 else clear)
        relabeler.record(0, t, _vstate(view), goal_ref=-1,
                         base_reward=-0.002)
    rows, is_first = _window(length)
    picks = set()
    for _ in range(25):
        out = relabeler.relabel(np.array([0]), rows, is_first)
        picks.add(int(out["goal_row"][0]))
    assert picks and all(p >= 12 for p in picks), (
        f"a band candidate (1.2 < min_separation 1.8) was drawn while "
        f"a separated one existed: picks {sorted(picks)}")
    print("PASS the separation band is refused while a separated "
          "candidate exists")


def test_old_format_bank_upgrades_to_views() -> None:
    """Banks written before the L-79 rebuild hold pixels only (no
    views/decks in the npz, no refs in the jsonl). Loading one must
    recompute views from the pictures exactly and issue fresh refs."""

    bank = GoalBank(SIZE, capacity=4)
    for k in range(2):
        bank.add(Goal(pixels=_image(30 + 40 * k), scene=(16, 1),
                      source="novelty", position=(float(k), 0.0, 0.0)))
    with tempfile.TemporaryDirectory() as directory:
        bank.save(Path(directory))
        # strip the rebuild-era fields, leaving a pre-L-79 bank
        stored = dict(np.load(Path(directory) / "goals.npz"))
        np.savez_compressed(Path(directory) / "goals.npz",
                            pixels=stored["pixels"])
        lines = (Path(directory) / "goals.jsonl").read_text(
            encoding="ascii").splitlines()
        (Path(directory) / "goals.jsonl").write_text(
            "".join(json.dumps({k: v for k, v in json.loads(line).items()
                                if k != "ref"}, sort_keys=True) + "\n"
                    for line in lines), encoding="ascii")
        restored = GoalBank.load(Path(directory))
    assert restored is not None and len(restored) == 2
    for slot in range(2):
        goal = restored.goals[slot]
        assert np.array_equal(goal.view, view_vec(goal.pixels)), (
            "an upgraded goal's view must be the fixed function of its "
            "own picture")
        assert goal.deck.shape == (1, goal.view.shape[0])
    assert sorted(restored.refs) == [0, 1], "fresh refs were expected"
    print("PASS a pre-L-79 bank upgrades to views on load")


if __name__ == "__main__":
    for name, function in sorted(list(globals().items())):
        if name.startswith("test_"):
            function()
    print("ALL PASS test_rl_goals")
