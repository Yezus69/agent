"""The director selects visual goals, manages legs, and persists its ledger."""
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

    def star_nodes(self):
        return []

    def node_of(self, view, scene):
        return None

    def route_map(self, targets):
        return {}

    def observation_count(self):
        return 0

    def place_count(self):
        return 0

    def stream_speed(self, env):
        return 0.0                       # calm unless a test says otherwise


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


def test_probe_legs_and_spawn_bias() -> None:
    """A probe leg always plays from the anchor; probe failures raise
    the spawn share of ordinary legs."""

    director = build(ring_entries=[ring_entry((16, 1), i) for i in range(12)])
    before = len(director.graph.began)
    leg = director.begin_leg(0, probe=True)
    assert leg["kind"] == "probe"
    assert director.counters["probe_legs"] == 1
    assert director.counters["legs"] == 1
    # A probe clears per-env state like any leg start.
    assert len(director.graph.began) == before + 1

    # The bias feeds straight into the spawn probability of normal legs.
    director.spawn_bias = 0.4
    draws = 2000
    spawns = sum(1 for _ in range(draws)
                 if director.begin_leg(0)["kind"] == "spawn")
    fraction = spawns / draws
    assert abs(fraction - 0.75) <= 0.05, fraction
    # Eval mode ignores probes entirely: the sealed protocol only spawns.
    sealed = build(eval_mode=True,
                   ring_entries=[ring_entry((16, 1), 0)])
    assert sealed.begin_leg(0, probe=True)["kind"] == "spawn"
    assert sealed.counters["probe_legs"] == 0
    print("PASS probe legs and spawn bias", round(fraction, 3))


def test_scarce_scene_weighting() -> None:
    # Scene B has 2 older entries; scene A has 16 recent entries.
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
    """Goals matching the agent's current view are not assigned."""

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
    """A successful arrival adds its view to the banked goal's deck."""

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
    # The expanded deck makes the only goal pre-satisfied.
    assert result == (-1, None)
    print("PASS deck_grows_on_arrival")


def test_annotation_bonus() -> None:
    # Annotations identify a stable bank reference, not a position.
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
    # on_step passes place data to minters; filed savestates keep the view.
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
    # A FIRST sighting mints nothing — unconfirmed keys are churn.
    out = director.on_step(0, gs(view=pview(2)), state1, frame, None,
                           tick=150, place_key=(16, 1, 7))
    assert out["mint_savestate"] is None
    assert len(director.bank) == 1
    # Its re-identification inside the rate limit mints NO savestate but
    # the novelty goal trigger fires (goals are cheap, savestates not).
    out = director.on_step(0, gs(view=pview(2)), state1, frame, None,
                           tick=200, place_key=(16, 1, 7))
    assert out["mint_savestate"] is None
    assert len(director.bank) == 2
    assert director.bank.goals[1].source == "novelty"
    # A calm CONFIRMED place far from every anchored start banks a
    # COVERAGE rung; its unconfirmed first sighting is filtered as
    # possible churn.
    out = director.on_step(0, gs(view=pview(3)), state1, frame, None,
                           tick=550, place_key=(16, 1, 8))
    assert out["mint_savestate"] is None
    out = director.on_step(0, gs(view=pview(3)), state1, frame, None,
                           tick=600, place_key=(16, 1, 8))
    assert out["mint_savestate"] == "outpost"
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
    # Arrivals do not modify goal decks during evaluation.
    director.maybe_switch_goal(0, gs(view=pview(1, 0.5)), True, 0)
    assert director.bank.goals[0].deck.shape[0] == 1
    director.on_leg_end(0, "timeout", False, "novelty")
    assert director.ledger == {}
    assert director.counters["goals_assigned"] == 0
    print("PASS eval_mode_mints_nothing")


def test_refs_survive_eviction() -> None:
    """Eviction never changes the goal identified by a live reference."""

    goals = [make_goal(pview(i + 1), tick=i + 1) for i in range(4)]
    director = build(goals=goals, bank_capacity=4,
                     nodes=[{"key": 0, "scene": (16, 1),
                             "view": pview(4, 0.05), "score": 1.0}])
    ref, goal = director.choose_goal(0, gs(view=pview(0)))
    assert goal is goals[3]
    before = {r: director.bank.get(r) for r in director.bank.refs}
    # A fifth goal evicts the oldest self-minted goal in place.
    fresh = director.bank.add(make_goal(pview(6), tick=9))
    for old_ref, old_goal in before.items():
        now = director.bank.get(old_ref)
        assert now is old_goal or now is None, \
            "a live ref changed which picture it names"
    assert director.bank.get(0) is None, "the evicted ref must be unavailable"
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
        # Schema-1 coordinate annotations are ignored safely.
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


def test_ring_eviction_drains_the_crowded_scene_first() -> None:
    """A busy frontier's mint flood must never evict the few deep rungs
    from rarer scenes (observed: every in-course anchor churned out by
    lobby-door arrivals)."""

    ring = SavestateRing("t", capacity=4)

    def entry(scene, k):
        return RingEntry(payload=bytes([k]), scene=scene, counters=(0,),
                         source="arrival", minted_at=k)

    ring.add(entry((9, 1), 0))          # the one deep rung
    for k in range(1, 8):               # a flood from the busy scene
        ring.add(entry((6, 1), k))
    assert len(ring) == 4
    assert sum(1 for e in ring.entries if e.scene == (9, 1)) == 1, \
        "the rare scene's rung was evicted by the crowded scene's flood"
    # Within the crowded scene, the oldest goes first.
    lobby = [e.minted_at for e in ring.entries if e.scene == (6, 1)]
    assert lobby == [5, 6, 7], lobby
    # Distinctness outranks age: a rung with a view unlike any other
    # outlives a flood of clustered mints (retention is coverage, not
    # hop-rank — hop-rank favored long flat loops over short ascents).
    deep = SavestateRing("t", capacity=3)
    deep.add(RingEntry(payload=b"d", scene=(9, 1), counters=(0,),
                       source="stall", minted_at=0, view=pview(5)))
    for k in range(1, 9):
        deep.add(RingEntry(payload=bytes([k]), scene=(9, 1), counters=(0,),
                           source="arrival", minted_at=k,
                           view=pview(1, 0.01 * k)))
    assert any(np.array_equal(e.view, pview(5)) for e in deep.entries), \
        "the distinct rung was evicted by clustered churn"
    # Scarce sources stay protected ahead of scene balance — and
    # frontier rungs are scarce: the summit anchor must never churn out
    # under mint pressure.
    scarce = SavestateRing("t", capacity=2)
    scarce.add(RingEntry(payload=b"a", scene=(6, 1), counters=(0,),
                         source="frontier", minted_at=0))
    scarce.add(entry((6, 1), 1))
    scarce.add(entry((6, 1), 2))
    assert [e.source for e in scarce.entries] == ["frontier", "arrival"]
    print("PASS ring eviction drains the crowded scene first")


def test_uncovered_scene_crossings_rearm_a_rung() -> None:
    """A crossing into a KNOWN scene the ring no longer holds a start
    for mints immediately: coverage, not novelty, keeps the ladder's
    top rung alive."""

    minter = RingMinter(every_ticks=400)
    state = GameState(valid=True, position=(0.0, 0.0, 0.0), counters=(0,),
                      scene=(9, 1), alive=True, frozen=False, in_world=True)
    assert minter.consider(0, state, tick=0) == "new_scene"
    # Known scene, no trigger, rate limit active: silent.
    assert minter.consider(0, state, tick=1) is None
    # The ring lost its (9, 1) rung; the next crossing re-arms one,
    # rate limit notwithstanding.
    assert minter.consider(0, state, tick=2, uncovered=True) == "coverage"
    print("PASS uncovered scene crossings re-arm a rung")


def test_coverage_holes_mint_outposts_and_redundant_anchors_evict() -> None:
    """The ring is a coverage net: a calm place far from every anchor
    banks a rung, and eviction removes the most redundant view, never
    the isolated outpost."""

    # Outpost trigger end to end through the director.
    entries = [ring_entry((16, 1), 0, view=pview(1))]
    director = build(ring_entries=entries)
    director.ring_minter.scenes.add((16, 1))
    frame = np.zeros((OBS, OBS, 3), dtype=np.uint8)
    near = director.on_step(0, gs(view=pview(1, 0.4)), None, frame, None,
                            1000, place_key=(16, 1, 1))
    assert near["mint_savestate"] is None, near         # covered: no mint
    first_sight = director.on_step(0, gs(view=pview(7)), None, frame, None,
                                   2000, place_key=(16, 1, 7))
    assert first_sight["mint_savestate"] is None        # churn filter
    far = director.on_step(0, gs(view=pview(7)), None, frame, None,
                           2100, place_key=(16, 1, 7))
    assert far["mint_savestate"] == "outpost", far      # a hole in the net
    # Redundancy eviction: two clustered anchors and one isolated one;
    # the flood victim must come from the cluster.
    ring = SavestateRing("t", capacity=3)
    ring.add(RingEntry(payload=b"a", scene=(9, 1), counters=(0,),
                       source="stall", minted_at=0, view=pview(2)))
    ring.add(RingEntry(payload=b"b", scene=(9, 1), counters=(0,),
                       source="stall", minted_at=1, view=pview(2, 0.05)))
    ring.add(RingEntry(payload=b"c", scene=(9, 1), counters=(0,),
                       source="stall", minted_at=2, view=pview(8)))
    ring.add(RingEntry(payload=b"d", scene=(9, 1), counters=(0,),
                       source="stall", minted_at=3, view=pview(9)))
    kept = sorted(int(np.argmax(e.view[: VIEW_DIM - 1]) // 4)
                  for e in ring.entries)
    assert 8 in kept and 9 in kept, (
        f"an isolated outpost was evicted before the cluster: {kept}")
    print("PASS coverage holes mint outposts; redundant anchors evict")


def test_ring_persistence_roundtrips_views_and_decks() -> None:
    """Missing entries do not shift concatenated deck rows on load."""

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
    # A ring without views.npz still loads with viewless entries.
    with tempfile.TemporaryDirectory() as tmp:
        ring.save(Path(tmp))
        (Path(tmp) / "views.npz").unlink()
        old = SavestateRing.load(Path(tmp), capacity=8)
    assert old is not None and len(old) == 3
    assert all(e.view is None and e.deck is None for e in old.entries)
    print("PASS ring persistence roundtrips views and decks")


class FakeRouteGraph(FakeGraph):
    """FakeGraph plus the planner surface: canned node ids and hops.

    node_of maps a pview to its place number via the view's unit block;
    route_map returns the canned hop table regardless of targets."""

    def __init__(self, nodes=(), hops=None, stars=(), maps_by_target=None):
        super().__init__(nodes)
        self.hops = dict(hops or {})
        self.stars = list(stars)
        self.maps_by_target = dict(maps_by_target or {})
        self.routed_targets = None

    def node_of(self, view, scene):
        view = np.asarray(view)
        block = int(np.argmax(view[: VIEW_DIM - 1]) // 4)
        return tuple(int(v) for v in scene) + (block,)

    def route_map(self, targets):
        self.routed_targets = list(targets)
        if len(targets) == 1 and tuple(targets[0]) in self.maps_by_target:
            return dict(self.maps_by_target[tuple(targets[0])])
        return dict(self.hops)

    def star_nodes(self):
        return list(self.stars)

    def observation_count(self):
        return 0

    def place_count(self):
        return 0


def _mission_with_aim(aim_view, scene=(16, 1)):
    from mind.mission import Mission
    mission = Mission()
    mission.load_plan("1. reach the far pillar.\n")
    mission.ground("pillar", aim_view, scene, 0)
    return mission


def test_route_orders_goal_choice_toward_the_aim() -> None:
    """Between equally-scored frontier goals, the one fewer graph hops
    from the mission's aim must win: chaining stepping stones along
    experienced routes IS the long-horizon plan."""

    nodes = [{"key": (16, 1, 2), "scene": (16, 1), "view": pview(2),
              "score": 1.0},
             {"key": (16, 1, 3), "scene": (16, 1), "view": pview(3),
              "score": 1.0}]
    goals = [make_goal(pview(2)), make_goal(pview(3))]
    picks = {2: 0, 3: 0}
    for seed in range(40):
        director = build(nodes=nodes, goals=goals, seed=seed)
        director.graph = FakeRouteGraph(
            nodes, hops={(16, 1, 5): 0, (16, 1, 3): 3, (16, 1, 2): 9,
                         (16, 1, 1): 12})
        director.mission = _mission_with_aim(pview(5))
        ref, goal = director.choose_goal(0, gs(view=pview(1)))
        assert goal is not None
        picks[int(np.argmax(goal.view[: VIEW_DIM - 1]) // 4)] += 1
    assert picks[3] > picks[2] * 2, (
        f"the stepping stone closer to the aim must dominate: {picks}")
    print("PASS route orders goal choice toward the aim", picks)


def test_ring_draws_climb_the_ladder_toward_the_aim() -> None:
    """Rungs at lower route cost to the aim draw more practice: the
    savestate ladder walks its starts toward the objective."""

    cfg = MindConfig().replace(spawn_start_fraction=0.0)
    entries = [ring_entry((16, 1), 0, view=pview(2)),
               ring_entry((16, 1), 1, view=pview(3))]
    director = build(cfg=cfg, ring_entries=entries)
    director.graph = FakeRouteGraph(
        [], hops={(16, 1, 5): 0, (16, 1, 3): 3, (16, 1, 2): 9})
    director.mission = _mission_with_aim(pview(5))
    draws = 4000
    deep = 0
    for _ in range(draws):
        leg = director.begin_leg(0)
        assert leg["kind"] == "ring"
        if np.array_equal(leg["entry"].view, pview(3)):
            deep += 1
    fraction = deep / draws
    # Weighted draws favor the deep rung 5.2:1.6 at _LADDER_WEIGHT=6
    # (costs 3 vs 9, span 10); with the 25% uniform recency slice:
    # ~0.25*0.5 + 0.75*(5.2/6.8) = 0.699.
    assert 0.66 < fraction < 0.74, fraction
    print("PASS ring draws climb the ladder", round(fraction, 3))


def test_route_progress_banks_a_frontier_rung() -> None:
    """Reaching a place strictly closer to the aim than every anchored
    start mints immediately: the ratchet that decomposes a long ascent
    inside one scene into one-time discoveries."""

    entries = [ring_entry((16, 1), 0, view=pview(2))]      # cost 9
    director = build(ring_entries=entries)
    director.graph = FakeRouteGraph(
        [], hops={(16, 1, 5): 0, (16, 1, 3): 3, (16, 1, 2): 9})
    director.mission = _mission_with_aim(pview(5))
    frame = np.zeros((OBS, OBS, 3), dtype=np.uint8)
    deeper = director.on_step(0, gs(view=pview(3)), None, frame, None,
                              1000, place_key=(16, 1, 3))
    assert deeper["mint_savestate"] == "frontier", deeper
    # The per-env cooldown spaces the fleet stalls of SAVEB.
    again = director.on_step(0, gs(view=pview(3)), None, frame, None,
                             1010, place_key=(16, 1, 3))
    assert again["mint_savestate"] is None, again
    # No progress past the anchors: nothing to bank.
    shallow = director.on_step(1, gs(view=pview(2)), None, frame, None,
                               2000, place_key=(16, 1, 2))
    assert shallow["mint_savestate"] is None, shallow
    print("PASS route progress banks a frontier rung")


def test_depth_from_spawn_ratchets_past_the_aims() -> None:
    """With no mission at all, going farther from the spawn node than
    every anchored start banks a rung: the depth ratchet keeps working
    where aim-based cost has topped out (or never existed)."""

    cfg = MindConfig().replace(spawn_start_fraction=1.0)
    entries = [ring_entry((16, 1), 0, view=pview(2)),      # depth 4
               ring_entry((16, 1), 1, view=pview(1))]      # covers home
    director = build(cfg=cfg, ring_entries=entries)
    director.graph = FakeRouteGraph(
        [], maps_by_target={(16, 1, 1): {(16, 1, 1): 0, (16, 1, 2): 4,
                                         (16, 1, 3): 8}})
    frame = np.zeros((OBS, OBS, 3), dtype=np.uint8)
    director.ring_minter.scenes.add((16, 1))   # a long-known scene
    assert director.begin_leg(0)["kind"] == "spawn"
    # First decision records the spawn node; depth 0 banks nothing.
    home = director.on_step(0, gs(view=pview(1)), None, frame, None,
                            500, place_key=(16, 1, 1))
    assert home["mint_savestate"] is None, home
    # Deeper than every anchored start: banked, no mission required.
    deep = director.on_step(0, gs(view=pview(3)), None, frame, None,
                            1000, place_key=(16, 1, 3))
    assert deep["mint_savestate"] == "frontier", deep
    print("PASS depth from spawn ratchets past the aims")


def test_unstable_states_never_become_rungs() -> None:
    """A savestate of a slide resumes the slide: frontier, stall, and
    novelty mints all require a calm state; true scene discoveries stay
    exempt (they are too rare to lose)."""

    minter = RingMinter(every_ticks=0)
    state = gs(view=pview(1))
    minter.scenes.add((16, 1))
    key = (16, 1, 1)
    minter.consider(0, state, 0, place_key=key, quiet=False)
    # Second sighting would normally mint 'novel'; sliding blocks it.
    assert minter.consider(0, state, 1, place_key=key,
                           quiet=False) is None
    assert minter.consider(0, state, 2, place_key=key,
                           frontier=True, quiet=False) is None
    assert minter.consider(0, state, 3, place_key=key,
                           stalled=True, quiet=False) is None
    # Calm again: the same triggers fire.
    assert minter.consider(0, state, 4, place_key=key,
                           frontier=True, quiet=True) == "frontier"
    # A genuinely new scene banks even mid-flight.
    flying = gs(view=pview(2), scene=(9, 1))
    assert minter.consider(0, flying, 5, quiet=False) == "new_scene"
    print("PASS unstable states never become rungs")


def test_frontier_legs_are_marked_for_exploration() -> None:
    """Legs drawn from the deepest-ranked rungs carry the frontier flag
    (Go-Explore phase two); shallow draws do not."""

    cfg = MindConfig().replace(spawn_start_fraction=0.0)
    entries = [ring_entry((16, 1), 0, view=pview(2)),
               ring_entry((16, 1), 1, view=pview(3))]
    director = build(cfg=cfg, ring_entries=entries)
    director.graph = FakeRouteGraph(
        [], maps_by_target={(16, 1, 1): {(16, 1, 1): 0, (16, 1, 2): 2,
                                         (16, 1, 3): 9}})
    director._spawn_node = (16, 1, 1)
    # Rank the held entries the way filed_savestate would.
    object.__setattr__(director.ring.entries[0], 'rank', 2.0)
    object.__setattr__(director.ring.entries[1], 'rank', 9.0)
    seen = {True: 0, False: 0}
    for _ in range(300):
        leg = director.begin_leg(0)
        deep = bool(np.array_equal(leg["entry"].view, pview(3)))
        if deep:
            assert leg["frontier"], "deepest rung must mark a frontier leg"
        seen[deep] += 1
    assert seen[True] > 0 and seen[False] > 0
    print("PASS frontier legs are marked for exploration")


def test_ring_draws_return_to_the_deepest_rung() -> None:
    """With no mission, rungs farther from spawn draw more practice:
    the return half of the depth ratchet, so banked frontier progress
    actually gets attempted."""

    cfg = MindConfig().replace(spawn_start_fraction=0.0)
    entries = [ring_entry((16, 1), 0, view=pview(2)),      # depth 2
               ring_entry((16, 1), 1, view=pview(3))]      # depth 9
    director = build(cfg=cfg, ring_entries=entries)
    director.graph = FakeRouteGraph(
        [], maps_by_target={(16, 1, 1): {(16, 1, 1): 0, (16, 1, 2): 2,
                                         (16, 1, 3): 9}})
    director._spawn_node = (16, 1, 1)
    draws = 4000
    deep = sum(1 for _ in range(draws)
               if np.array_equal(director.begin_leg(0)["entry"].view,
                                 pview(3)))
    fraction = deep / draws
    # Weighted draws favor depth 9 over depth 2 at (1+6*.9):(1+6*.2)
    # = 6.4:2.2; with the 25% uniform recency slice: ~0.683.
    assert 0.64 < fraction < 0.72, fraction
    print("PASS ring draws return to the deepest rung", round(fraction, 3))


def test_star_nodes_are_route_beacons_without_any_mission() -> None:
    """One observed star makes its node a permanent aim: goal choice
    descends the cost map toward it even with no mission bound, and the
    star-backed route outranks what a plain aim-backed route pays."""

    nodes = [{"key": (16, 1, 2), "scene": (16, 1), "view": pview(2),
              "score": 1.0},
             {"key": (16, 1, 3), "scene": (16, 1), "view": pview(3),
              "score": 1.0}]
    goals = [make_goal(pview(2)), make_goal(pview(3))]
    star = (16, 1, 5)
    picks = {2: 0, 3: 0}
    for seed in range(40):
        director = build(nodes=nodes, goals=goals, seed=seed)
        director.graph = FakeRouteGraph(
            nodes, hops={star: 0, (16, 1, 3): 3, (16, 1, 2): 9,
                         (16, 1, 1): 12}, stars=[star])
        assert director.mission is None
        ref, goal = director.choose_goal(0, gs(view=pview(1)))
        assert goal is not None
        assert director.graph.routed_targets[0] == star, \
            "the star node must be a route target"
        picks[int(np.argmax(goal.view[: VIEW_DIM - 1]) // 4)] += 1
    assert picks[3] > picks[2] * 2, (
        f"the stepping stone closer to the star must dominate: {picks}")

    # The star-backed map doubles the route weight: located > novel.
    director = build(nodes=nodes, goals=goals)
    director.graph = FakeRouteGraph(nodes, hops={star: 0, (16, 1, 3): 3},
                                    stars=[star])
    route = director._route_map()
    starred = director._route_bonus(0, goals[1], route, 11.0)
    director._route["starred"] = False
    plain = director._route_bonus(0, goals[1], route, 11.0)
    assert abs(starred - 2.0 * plain) < 1e-9, (starred, plain)
    print("PASS star nodes beacon the route without a mission", picks)


def test_stall_detection_and_recovery_minting() -> None:
    """Consecutive goal expiries mark a stall; the stall mints ONE
    recovery savestate and summons nothing once cleared by a reach."""

    cfg = MindConfig()
    director = build(cfg=cfg, goals=[make_goal(pview(7))])
    env = 0
    director.begin_leg(env)
    assert not director.stalled(env)
    state = gs(view=pview(1))
    director.choose_goal(env, state)
    # Two unreached holds in a row: the competence boundary.
    director.maybe_switch_goal(env, state, reached=False,
                               ticks_held=cfg.goal_hold_ticks)
    assert not director.stalled(env)
    director.maybe_switch_goal(env, state, reached=False,
                               ticks_held=cfg.goal_hold_ticks)
    assert director.stalled(env)
    # First on_step in the stall mints a recovery savestate... (pre-seed
    # the place to confirmed so the stall path, not novelty, is tested)
    frame = np.zeros((OBS, OBS, 3), dtype=np.uint8)
    director.ring_minter.consider(env, state, 0, place_key=(16, 1, 1))
    director.ring_minter.consider(env, state, 0, place_key=(16, 1, 1))
    out = director.on_step(env, state, None, frame, None, tick=500,
                           place_key=(16, 1, 1))
    assert out["mint_savestate"] == "stall"
    # ...and only one per stall episode, though the stall stands.
    out = director.on_step(env, state, None, frame, None, tick=999,
                           place_key=(16, 1, 1))
    assert out["mint_savestate"] is None
    assert director.stalled(env)
    # Reaching a goal clears the stall and re-arms the detector.
    director.maybe_switch_goal(env, state, reached=True, ticks_held=10)
    assert not director.stalled(env)
    # A new leg clears it too.
    director.maybe_switch_goal(env, state, reached=False,
                               ticks_held=cfg.goal_hold_ticks)
    director.maybe_switch_goal(env, state, reached=False,
                               ticks_held=cfg.goal_hold_ticks)
    assert director.stalled(env)
    director.begin_leg(env)
    assert not director.stalled(env)
    print("PASS stall detection and recovery minting")


if __name__ == "__main__":
    test_route_orders_goal_choice_toward_the_aim()
    test_ring_draws_climb_the_ladder_toward_the_aim()
    test_route_progress_banks_a_frontier_rung()
    test_depth_from_spawn_ratchets_past_the_aims()
    test_unstable_states_never_become_rungs()
    test_coverage_holes_mint_outposts_and_redundant_anchors_evict()
    test_frontier_legs_are_marked_for_exploration()
    test_ring_draws_return_to_the_deepest_rung()
    test_star_nodes_are_route_beacons_without_any_mission()
    test_stall_detection_and_recovery_minting()
    test_ring_eviction_drains_the_crowded_scene_first()
    test_uncovered_scene_crossings_rearm_a_rung()
    test_ring_persistence_roundtrips_views_and_decks()
    test_spawn_fraction()
    test_probe_legs_and_spawn_bias()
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
