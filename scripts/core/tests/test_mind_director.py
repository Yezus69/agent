"""GOLDEN -- mind.director under L-79: leg starts honor L-54/L-6, goals
pair with the frontier in VIEW space, L-58 refusal and L-59 refs hold in
view currency, arrival grows the goal's deck, annotations key on bank
REFS, eval mints nothing, and the ledger survives save/load. CPU-only,
no emulator.

L-79 RETIREMENT NOTE. The old suite's approach-ratchet assertions (the
"approach" savestate provenance fed by the assigned goal's target) and
the RingMinter watch/displacement tests are DELETED, not translated:
both mechanisms ranked states by coordinate distance and were retired
with the rebuild (rl.rings module header). Nothing here may reintroduce
a coordinate into a curriculum decision; `position` appears only as
record metadata riding on entries (L-41).
"""
from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
for entry in (REPO / "scripts" / "core", REPO / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import numpy as np                     # noqa: E402

from mind.config import MindConfig     # noqa: E402
from mind.director import Director     # noqa: E402
from rl.adapter import GameState       # noqa: E402
from rl.goals import Goal, GoalBank    # noqa: E402
from rl.reward import SceneCounts      # noqa: E402
from rl.rings import (                 # noqa: E402
    GoalMinter, RingEntry, RingMinter, SavestateRing)
from rl.view import VIEW_DIM, deck_distance  # noqa: E402

OBS = 16


class FakeGraph:
    """Canned frontier nodes; records begin_episode calls."""

    def __init__(self, nodes=()):
        self.nodes = list(nodes)
        self.began = []

    def begin_episode(self, env):
        self.began.append(int(env))

    def frontier(self, top, scenes):
        return self.nodes[: int(top)]


def pview(place: int, jitter: float = 0.0) -> np.ndarray:
    """A structured float32[192] view for test place `place`.

    Distinct places occupy disjoint 4-dim unit blocks, so any two sit
    sqrt(8) ~ 2.83 apart -- clear of goal_pair_tau (2.0) and of the
    pre-satisfaction tau (1.8). `jitter` moves one shared trailing dim,
    so near views of ONE place differ by exactly |jitter| (0.05 for
    "same pose-ish", 0.5 for "new angle of the same place"). Structured
    on purpose: flat noise would put every pair at the same distance.
    """

    view = np.zeros(VIEW_DIM, dtype=np.float32)
    view[4 * place: 4 * place + 4] = 1.0
    view[VIEW_DIM - 1] = np.float32(jitter)
    return view


def gs(view=None, scene=(16, 1), counters=(0,), position=(0.0, 0.0, 0.0)):
    return GameState(valid=True,
                     position=tuple(float(v) for v in position),
                     counters=tuple(int(v) for v in counters),
                     scene=tuple(int(v) for v in scene),
                     alive=True, frozen=False, in_world=True, view=view)


def make_goal(view, scene=(16, 1), source="novelty", tick=0):
    return Goal(pixels=np.zeros((OBS, OBS, 3), dtype=np.uint8),
                scene=tuple(int(v) for v in scene), source=source,
                view=np.asarray(view, dtype=np.float32), tick=int(tick))


def ring_entry(scene, i, view=None):
    return RingEntry(payload=b"x", scene=tuple(int(v) for v in scene),
                     counters=(0,), source="novel", minted_at=int(i),
                     view=view)


def build(cfg=None, nodes=(), ring_entries=(), goals=(), scene_entries=(),
          bank_capacity=64, eval_mode=False, seed=0):
    cfg = cfg or MindConfig()
    bank = GoalBank(obs_size=OBS, capacity=bank_capacity)
    for goal in goals:
        bank.add(goal)
    ring = SavestateRing("test", capacity=64)
    for entry in ring_entries:
        ring.add(entry)
    scenes = SceneCounts()
    for scene, count in scene_entries:
        for _ in range(count):
            scenes.enter(scene)
    return Director(cfg, bank, ring,
                    GoalMinter(bank, min_separation_tau=1.8),
                    RingMinter(every_ticks=400),
                    FakeGraph(nodes), scenes,
                    np.random.default_rng(seed), eval_mode=eval_mode)


def test_spawn_fraction() -> None:
    director = build(ring_entries=[ring_entry((16, 1), i) for i in range(12)])
    draws = 2000
    spawns = sum(1 for _ in range(draws)
                 if director.begin_leg(0)["kind"] == "spawn")
    fraction = spawns / draws
    assert abs(fraction - 0.35) <= 0.05, fraction
    # collaborators primed every leg
    assert len(director.graph.began) == draws
    # an empty ring always spawns
    empty = build()
    assert all(empty.begin_leg(0)["kind"] == "spawn" for _ in range(20))
    print("PASS spawn_fraction", round(fraction, 3))


def test_scarce_scene_weighting() -> None:
    # L-6, logic unchanged by the rebuild: 2 old entries in scene B,
    # 16 newer in scene A (recency window all A).
    cfg = MindConfig().replace(spawn_start_fraction=0.0)
    entries = [ring_entry((5, 1), i, view=pview(9)) for i in range(2)] \
        + [ring_entry((16, 1), 10 + i, view=pview(1)) for i in range(16)]
    director = build(cfg=cfg, ring_entries=entries)
    draws = 4000
    hits = 0
    for _ in range(draws):
        leg = director.begin_leg(0)
        assert leg["kind"] == "ring"
        if leg["entry"].scene == (5, 1):
            hits += 1
    fraction = hits / draws
    # expected 0.75 * (2/sqrt(2)) / (16/4 + 2/sqrt(2)) ~= 0.196;
    # an unweighted draw would give 0.75 * 2/18 ~= 0.083.
    assert 0.14 < fraction < 0.26, fraction
    print("PASS scarce_scene_weighting", round(fraction, 3))


def test_goal_near_frontier() -> None:
    # A frontier node carries its leader VIEW; it pairs with the banked
    # same-scene goal whose view is nearest, within goal_pair_tau.
    goals = [make_goal(pview(1), tick=1), make_goal(pview(2), tick=2),
             make_goal(pview(3), scene=(5, 1), tick=3)]
    nodes = [{"key": (16, 1, 5), "scene": (16, 1),
              "view": pview(1, 0.05), "score": 3.0}]
    director = build(nodes=nodes, goals=goals)
    index, goal = director.choose_goal(0, gs(view=pview(0)))
    assert index >= 0 and goal is goals[0]        # nearest view to the node
    assert director.bank.get(index) is goal
    assert director.ledger["novelty"]["assigned"] == 1
    assert director.current_goal(0) == (index, goal)
    # NEAREST means nearest: with two same-scene goals under one node,
    # the smaller view gap wins regardless of bank order.
    near_a, near_b = make_goal(pview(1), tick=1), \
        make_goal(pview(1, 0.4), tick=2)
    paired = build(nodes=[{"key": 0, "scene": (16, 1),
                           "view": pview(1, 0.35), "score": 3.0}],
                   goals=[near_a, near_b])
    _, chosen = paired.choose_goal(0, gs(view=pview(0)))
    assert chosen is near_b
    # A node with no view proposes nothing, and a node whose view sits
    # on the (5, 1) goal must not pair CROSS-SCENE -- with no (16, 1)
    # picture within tau either, both fall through and the scarcity
    # fallback still answers (never the cross-scene pairing, which
    # would be deterministic at score 99).
    blind = [{"key": 7, "scene": (16, 1), "position": (0.0, 0.0, 0.0),
              "score": 99.0},
             {"key": 8, "scene": (16, 1), "view": pview(3, 0.05),
              "score": 99.0}]
    fallback = build(nodes=blind, goals=goals)
    picks = [fallback.choose_goal(0, gs(view=pview(0)))[1]
             for _ in range(30)]
    assert all(goal is not None for goal in picks)
    assert any(goal is not goals[2] for goal in picks)
    # an empty bank -> (-1, None)
    empty = build()
    assert empty.choose_goal(0, gs(view=pview(0))) == (-1, None)
    print("PASS goal_near_frontier")


def test_fallback_scarcity() -> None:
    # no frontier nodes: fall back to banked goals weighted by scene rarity
    goals = [make_goal(pview(1), scene=(16, 1), tick=1),
             make_goal(pview(2), scene=(5, 1), tick=2)]
    director = build(goals=goals,
                     scene_entries=[((16, 1), 100), ((5, 1), 1)])
    draws = 400
    hits = sum(1 for _ in range(draws)
               if director.choose_goal(0, gs(view=pview(0)))[1].scene
               == (5, 1))
    fraction = hits / draws
    # weights 1/sqrt(1) vs 1/sqrt(100): expected ~0.909
    assert fraction > 0.75, fraction
    print("PASS fallback_scarcity", round(fraction, 3))


def test_refuses_pre_satisfied_goals() -> None:
    """L-58 in view currency: a goal whose DECK matches the agent's
    current view is an arrival farm.

    run1 (2026-08-18): legs restore to ring anchors, ring goals are
    minted at those anchors, and the un-refused director paid 2,169
    instant arrivals against 4 misses while fresh-boot displacement
    halved. A goal must be a real walk away, or it is not a goal.
    """

    at_feet = make_goal(pview(0, 0.05), source="ring", tick=1)
    far = make_goal(pview(1), tick=2)
    # The frontier points AT the at-feet goal with a huge score: without
    # the refusal it would win outright.
    nodes = [{"key": (16, 1, 0), "scene": (16, 1),
              "view": pview(0, 0.1), "score": 99.0}]
    director = build(nodes=nodes, goals=[at_feet, far])
    for _ in range(20):
        index, goal = director.choose_goal(0, gs(view=pview(0)))
        assert goal is far, goal
    # Standing at a different place, the same picture becomes a
    # legitimate goal again.
    index, goal = director.choose_goal(0, gs(view=pview(5)))
    assert goal is at_feet
    # Every banked deck under the agent's feet: no goal beats a free one.
    only_here = build(goals=[at_feet])
    assert only_here.choose_goal(0, gs(view=pview(0))) == (-1, None)
    print("PASS refuses_pre_satisfied_goals")


def test_hold_expiry_rotation() -> None:
    goals = [make_goal(pview(1), tick=1), make_goal(pview(2), tick=2)]
    director = build(goals=goals)
    director.choose_goal(0, gs(view=pview(0)))
    assert director.maybe_switch_goal(0, gs(view=pview(0)), False, 10) is None
    switched = director.maybe_switch_goal(
        0, gs(view=pview(0)), False, director.cfg.goal_hold_ticks)
    assert switched is not None
    new_index, new_goal = switched
    assert new_index >= 0 and new_goal is not None
    assert director.ledger["novelty"]["missed"] == 1
    assert director.ledger["novelty"]["assigned"] == 2
    assert director.counters["switch_expired"] == 1
    # with nothing assigned there is nothing to rotate
    assert director.maybe_switch_goal(
        1, gs(view=pview(0)), False, 10 ** 6) is None
    print("PASS hold_expiry_rotation")


def test_ledger_weights_move_with_outcomes() -> None:
    goals = [make_goal(pview(1), tick=1), make_goal(pview(2), tick=2)]
    nodes = [{"key": 0, "scene": (16, 1), "view": pview(1, 0.05),
              "score": 5.0}]
    director = build(nodes=nodes, goals=goals)
    w0 = director.ledger_weight("novelty")
    assert math.isclose(w0, 0.5)                      # no evidence
    director.choose_goal(0, gs(view=pview(0)))
    w1 = director.ledger_weight("novelty")            # (0+1)/(1+2)
    assert math.isclose(w1, 1.0 / 3.0) and w1 < w0
    # arrival at the goal place, seen from a new angle
    assert director.maybe_switch_goal(
        0, gs(view=pview(1, 0.5)), True, 0) is not None
    w2 = director.ledger_weight("novelty")            # (1+1)/(2+2)
    assert math.isclose(w2, 0.5) and w2 > w1
    assert director.maybe_switch_goal(
        0, gs(view=pview(1, 0.5)), False,
        director.cfg.goal_hold_ticks) is not None
    w3 = director.ledger_weight("novelty")            # (1+1)/(3+2)
    assert math.isclose(w3, 0.4) and w3 < w2
    assert director.counters["switch_reached"] == 1
    print("PASS ledger_weights_move_with_outcomes")


def test_deck_grows_on_arrival() -> None:
    """NEW (L-24's fix through the director): arrival is deck evidence.

    The one moment the stack knows this view shows that place is the
    moment the success bit fires, so maybe_switch_goal(reached=True)
    grows the banked goal's deck with the arrival view before rotating.
    """

    goal = make_goal(pview(1), tick=1)
    director = build(goals=[goal])
    ref, chosen = director.choose_goal(0, gs(view=pview(0)))
    assert chosen is goal
    assert director.bank.get(ref).deck.shape[0] == 1
    arrival = gs(view=pview(1, 0.5))       # same place, ~0.5 off the view
    result = director.maybe_switch_goal(0, arrival, True, 0)
    grown = director.bank.get(ref)
    assert grown.deck.shape[0] == 2, "the deck must grow on arrival"
    assert deck_distance(arrival.view, grown.deck) < 1e-6
    assert np.array_equal(grown.view, goal.view)      # the lead view holds
    assert director.counters["switch_reached"] == 1
    # ...and the grown deck immediately feeds L-58: standing in it, the
    # only banked goal is pre-satisfied, so the rotation finds nothing.
    assert result == (-1, None)
    print("PASS deck_grows_on_arrival")


def test_annotation_bonus() -> None:
    # Annotations key on the bank REF (L-59 identity), not a position.
    goals = [make_goal(pview(1), tick=1), make_goal(pview(2), tick=2)]
    director = build(goals=goals)
    assert director.annotation_bonus(0) == 0.0            # unlabelled
    assert director.annotate_goal(0, "star door")
    assert director.annotate_goal(0, "star door")         # dedup, still True
    assert math.isclose(director.annotation_bonus(0), 1.0)  # 2 * 0.5
    assert director.annotation_bonus(1) == 0.0
    assert not director.annotate_goal(99, "nope")         # no such ref
    # assigning the annotated goal moves the pseudo-source ledger
    director.graph.nodes = [{"key": 0, "scene": (16, 1),
                             "view": pview(1, 0.05), "score": 5.0}]
    index, goal = director.choose_goal(0, gs(view=pview(0)))
    assert goal is goals[0] and index == 0
    assert director.ledger["annotated"]["assigned"] == 1
    assert math.isclose(director.annotation_bonus(0),
                        2.0 * (0 + 1) / (1 + 2))
    print("PASS annotation_bonus")


def test_mint_plumbing() -> None:
    # on_step plumbs place_key/deck to the minters; filed_savestate
    # wraps the payload with the state's own view. (The approach
    # ratchet the old suite pinned here is retired -- header note.)
    director = build()
    frame = np.full((OBS, OBS, 3), 7, dtype=np.uint8)
    state1 = gs(view=pview(1), position=(500.0, 0.0, 0.0))
    out = director.on_step(0, state1, None, frame, None, tick=100,
                           place_key=(16, 1, 0))
    assert out["mint_savestate"] == "new_scene"           # first scene ever
    assert len(director.bank) == 1                        # goal minted too
    assert director.bank.goals[0].source == "ring"
    assert np.array_equal(director.bank.goals[0].view, state1.view)
    filed = director.filed_savestate(0, b"payload", state1,
                                     out["mint_savestate"], 100)
    assert len(director.ring) == 1 and filed is not None
    assert filed.payload == b"payload" and filed.source == "new_scene"
    assert filed.minted_at == 100 and filed.scene == (16, 1)
    assert filed.view is state1.view          # the state's view, verbatim
    assert director.counters["savestates_filed"] == 1
    # a novel place inside the rate limit mints NO savestate but the
    # novelty goal trigger still fires (goals are cheap, savestates not)
    out = director.on_step(0, gs(view=pview(2)), state1, frame, None,
                           tick=150, place_key=(16, 1, 7))
    assert out["mint_savestate"] is None
    assert len(director.bank) == 2
    assert director.bank.goals[1].source == "novelty"
    # past the rate limit the novel place mints again
    out = director.on_step(0, gs(view=pview(3)), state1, frame, None,
                           tick=600, place_key=(16, 1, 8))
    assert out["mint_savestate"] == "novel"
    assert len(director.bank) == 3
    assert director.goal_minter.by_source == {"ring": 2, "novelty": 1}
    print("PASS mint_plumbing")


def test_eval_mode_mints_nothing() -> None:
    director = build(eval_mode=True,
                     ring_entries=[ring_entry((16, 1), i) for i in range(9)],
                     goals=[make_goal(pview(1), tick=1)])
    frame = np.full((OBS, OBS, 3), 7, dtype=np.uint8)
    out = director.on_step(0, gs(view=pview(2)), None, frame, None,
                           tick=100, place_key=(16, 1, 0))
    assert out == {"mint_savestate": None}
    assert len(director.bank) == 1                        # nothing minted
    assert director.goal_minter.considered == 0
    assert director.filed_savestate(
        0, b"p", gs(view=pview(0)), "novel", 1) is None
    assert len(director.ring) == 9
    # eval legs always spawn; choose_goal answers but writes no ledger
    assert all(director.begin_leg(0)["kind"] == "spawn" for _ in range(20))
    index, goal = director.choose_goal(0, gs(view=pview(0)))
    assert index == 0 and goal is not None
    # arrival in eval grows no deck: every write path is inert
    # SUSPECTED MODULE BUG: maybe_switch_goal bumps the switch_reached/
    # switch_expired counters even in eval mode (every other counter and
    # ledger write is eval-guarded); harmless to sampling, but the eval
    # counter report is not clean. Not asserted either way here.
    director.maybe_switch_goal(0, gs(view=pview(1, 0.5)), True, 0)
    assert director.bank.goals[0].deck.shape[0] == 1
    director.on_leg_end(0, "timeout", False, "novelty")
    assert director.ledger == {}
    assert director.counters["goals_assigned"] == 0
    print("PASS eval_mode_mints_nothing")


def test_refs_survive_eviction() -> None:
    """L-59: a bank ref names one picture for as long as it is banked.

    The old bank handed out POSITIONAL indices and evicted by shifting,
    so one eviction silently re-pointed EVERY reference above the drop
    -- in the replay's stored goal_ref, in the hindsight mirror and in
    the mission's bindings alike. run4 saturated its bank 43% of the way
    through an hour, and every goal image served after that was a
    coin-flip.
    """

    goals = [make_goal(pview(i + 1), tick=i + 1) for i in range(4)]
    director = build(goals=goals, bank_capacity=4,
                     nodes=[{"key": 0, "scene": (16, 1),
                             "view": pview(4, 0.05), "score": 1.0}])
    ref, goal = director.choose_goal(0, gs(view=pview(0)))
    assert goal is goals[3]
    before = {r: director.bank.get(r) for r in director.bank.refs}
    # a fifth goal evicts the OLDEST self-minted goal, in place
    fresh = director.bank.add(make_goal(pview(6), tick=9))
    for old_ref, old_goal in before.items():
        now = director.bank.get(old_ref)
        assert now is old_goal or now is None, \
            "a live ref changed which picture it names"
    assert director.bank.get(0) is None, "the evicted ref must RETIRE"
    assert director.bank.get(fresh) is not None and fresh not in before
    # the leg's own assignment still resolves to the goal it was given
    same_ref, same_goal = director.current_goal(0)
    assert same_goal is goals[3] and same_ref == ref
    assert director.bank.get(same_ref) is goals[3]
    print("PASS refs_survive_eviction")


def test_save_load_roundtrip() -> None:
    goals = [make_goal(pview(1), tick=1), make_goal(pview(2), tick=2)]
    director = build(goals=goals)
    director.choose_goal(0, gs(view=pview(0)))
    director.maybe_switch_goal(0, gs(view=pview(1, 0.5)), True, 0)
    director.annotate_goal(0, "door")
    director.on_leg_end(0, "timeout", False, "novelty")
    director.begin_leg(0)
    before = director.state()
    assert before["schema"] == 2
    assert {"ref": 0, "labels": ["door"]} in before["annotations"]
    with tempfile.TemporaryDirectory() as tmp:
        director.save(tmp)
        fresh = build(goals=goals)
        assert fresh.load(tmp)
        assert fresh.state() == before
        assert math.isclose(fresh.ledger_weight("novelty"),
                            director.ledger_weight("novelty"))
        # annotations survive by REF: the bonus is restored too
        assert fresh.annotation_bonus(0) > 0.0
        assert math.isclose(fresh.annotation_bonus(0),
                            director.annotation_bonus(0))
        # schema-1 rows carried a position key (a coordinate identity
        # this rebuild retired); they are skipped without error
        path = Path(tmp) / "director.json"
        blob = json.loads(path.read_text(encoding="ascii"))
        blob["schema"] = 1
        blob["annotations"] = [
            {"key": [1, "novelty", 1000.0, 0.0, 0.0], "labels": ["door"]}]
        path.write_text(json.dumps(blob), encoding="ascii")
        old = build(goals=goals)
        assert old.load(tmp)
        assert old.state()["annotations"] == []
        assert old.annotation_bonus(0) == 0.0
    with tempfile.TemporaryDirectory() as tmp:
        assert not build().load(tmp)                  # nothing there
    print("PASS save_load_roundtrip")


def test_ring_persistence_roundtrips_views_and_decks() -> None:
    """SavestateRing.save/load: per-slot views, concatenated deck rows
    with offset arithmetic, and the missing-entry-file path. The trap
    this pins (review, 2026-08-22): a skipped slot must still advance
    the deck offset, or every later entry silently inherits an earlier
    entry's deck."""

    rng = np.random.default_rng(4)
    views = [rng.random(VIEW_DIM).astype(np.float32) for _ in range(3)]
    decks = [None,
             np.stack([views[1], views[1] + 0.5]),
             np.stack([views[2], views[2] + 0.3, views[2] + 0.6])]
    ring = SavestateRing("t", capacity=8)
    for k in range(3):
        ring.add(RingEntry(payload=bytes([k]) * 4, scene=(16, 1),
                           counters=(0,), source="novel", minted_at=k,
                           view=views[k], deck=decks[k],
                           position=(float(k),)))
    with tempfile.TemporaryDirectory() as tmp:
        ring.save(Path(tmp))
        (Path(tmp) / "entry-001.state").unlink()   # a lost savestate
        loaded = SavestateRing.load(Path(tmp), capacity=8)
    assert loaded is not None and len(loaded) == 2
    first, third = loaded.entries[0], loaded.entries[1]
    assert first.payload == bytes([0]) * 4
    assert third.payload == bytes([2]) * 4
    assert np.array_equal(first.view, views[0])
    assert first.deck is None
    assert np.array_equal(third.view, views[2])
    assert third.deck is not None and third.deck.shape[0] == 3, (
        "the missing slot's deck rows leaked into a later entry: the "
        "offset did not advance over the skipped file")
    assert np.array_equal(third.deck, decks[2])
    # a pre-rebuild ring (no views.npz) still loads, viewless
    with tempfile.TemporaryDirectory() as tmp:
        ring.save(Path(tmp))
        (Path(tmp) / "views.npz").unlink()
        old = SavestateRing.load(Path(tmp), capacity=8)
    assert old is not None and len(old) == 3
    assert all(e.view is None and e.deck is None for e in old.entries)
    print("PASS ring persistence roundtrips views and decks")


if __name__ == "__main__":
    test_ring_persistence_roundtrips_views_and_decks()
    test_spawn_fraction()
    test_scarce_scene_weighting()
    test_goal_near_frontier()
    test_fallback_scarcity()
    test_refuses_pre_satisfied_goals()
    test_hold_expiry_rotation()
    test_ledger_weights_move_with_outcomes()
    test_deck_grows_on_arrival()
    test_annotation_bonus()
    test_mint_plumbing()
    test_eval_mode_mints_nothing()
    test_refs_survive_eviction()
    test_save_load_roundtrip()
    print("ALL PASS mind director")
