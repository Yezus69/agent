"""GOLDEN -- mind.director: leg starts honor L-54/L-6, goals track the
frontier, the outcome ledger earns annotation weight, eval mints nothing,
and the ledger survives save/load. CPU-only, no emulator."""
from __future__ import annotations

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


def gs(position, scene=(16, 1), counters=(0,)):
    return GameState(valid=True,
                     position=tuple(float(v) for v in position),
                     counters=tuple(int(v) for v in counters),
                     scene=tuple(int(v) for v in scene),
                     alive=True, frozen=False, in_world=True)


def make_goal(position, scene=(16, 1), source="novelty", tick=0):
    return Goal(pixels=np.zeros((OBS, OBS, 3), dtype=np.uint8),
                position=tuple(float(v) for v in position),
                scene=tuple(int(v) for v in scene), source=source,
                tick=int(tick))


def ring_entry(scene, i):
    return RingEntry(payload=b"x", position=(float(i), 0.0, 0.0),
                     scene=tuple(int(v) for v in scene), counters=(0,),
                     source="novel", minted_at=int(i))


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
                    GoalMinter(bank, cell=200.0, min_separation=400.0),
                    RingMinter(cell=200.0, every_ticks=400),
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
    assert director.ring_minter.episode_best[0] == 0.0
    # an empty ring always spawns
    empty = build()
    assert all(empty.begin_leg(0)["kind"] == "spawn" for _ in range(20))
    print("PASS spawn_fraction", round(fraction, 3))


def test_scarce_scene_weighting() -> None:
    # 2 old entries in scene B, 16 newer in scene A (recency window all A).
    cfg = MindConfig().replace(spawn_start_fraction=0.0)
    entries = [ring_entry((5, 1), i) for i in range(2)] \
        + [ring_entry((16, 1), 10 + i) for i in range(16)]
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
    goals = [make_goal((1000, 0, 0), tick=1), make_goal((5000, 0, 0), tick=2),
             make_goal((100, 0, 0), scene=(5, 1), tick=3)]
    nodes = [{"key": (16, 1, 5, 0, 0), "position": (1100.0, 0.0, 0.0),
              "scene": (16, 1), "score": 3.0}]
    director = build(nodes=nodes, goals=goals)
    index, goal = director.choose_goal(0, gs((0, 0, 0)))
    assert index >= 0 and goal is not None
    assert goal.position == (1000.0, 0.0, 0.0)   # nearest to the frontier
    assert director.bank.get(index) is goal
    assert director.ledger["novelty"]["assigned"] == 1
    assert director.current_goal(0) == (index, goal)
    # a node too far from every banked goal proposes nothing -> fallback
    # still answers; an empty bank -> (-1, None)
    empty = build()
    assert empty.choose_goal(0, gs((0, 0, 0))) == (-1, None)
    print("PASS goal_near_frontier")


def test_fallback_scarcity() -> None:
    # no frontier nodes: fall back to banked goals weighted by scene rarity
    goals = [make_goal((1000, 0, 0), scene=(16, 1), tick=1),
             make_goal((100, 0, 0), scene=(5, 1), tick=2)]
    director = build(goals=goals,
                     scene_entries=[((16, 1), 100), ((5, 1), 1)])
    draws = 400
    hits = sum(1 for _ in range(draws)
               if director.choose_goal(0, gs((0, 0, 0)))[1].scene == (5, 1))
    fraction = hits / draws
    # weights 1/sqrt(1) vs 1/sqrt(100): expected ~0.909
    assert fraction > 0.75, fraction
    print("PASS fallback_scarcity", round(fraction, 3))


def test_hold_expiry_rotation() -> None:
    goals = [make_goal((1000, 0, 0), tick=1), make_goal((2000, 0, 0), tick=2)]
    director = build(goals=goals)
    director.choose_goal(0, gs((0, 0, 0)))
    assert director.maybe_switch_goal(0, gs((0, 0, 0)), False, 10) is None
    switched = director.maybe_switch_goal(
        0, gs((0, 0, 0)), False, director.cfg.goal_hold_ticks)
    assert switched is not None
    new_index, new_goal = switched
    assert new_index >= 0 and new_goal is not None
    assert director.ledger["novelty"]["missed"] == 1
    assert director.ledger["novelty"]["assigned"] == 2
    assert director.counters["switch_expired"] == 1
    # with nothing assigned there is nothing to rotate
    assert director.maybe_switch_goal(1, gs((0, 0, 0)), False, 10 ** 6) is None
    print("PASS hold_expiry_rotation")


def test_ledger_weights_move_with_outcomes() -> None:
    director = build(goals=[make_goal((1000, 0, 0), tick=1)])
    w0 = director.ledger_weight("novelty")
    assert math.isclose(w0, 0.5)                      # no evidence
    director.choose_goal(0, gs((0, 0, 0)))
    w1 = director.ledger_weight("novelty")            # (0+1)/(1+2)
    assert math.isclose(w1, 1.0 / 3.0) and w1 < w0
    assert director.maybe_switch_goal(0, gs((0, 0, 0)), True, 0) is not None
    w2 = director.ledger_weight("novelty")            # (1+1)/(2+2)
    assert math.isclose(w2, 0.5) and w2 > w1
    assert director.maybe_switch_goal(
        0, gs((0, 0, 0)), False, director.cfg.goal_hold_ticks) is not None
    w3 = director.ledger_weight("novelty")            # (1+1)/(3+2)
    assert math.isclose(w3, 0.4) and w3 < w2
    assert director.counters["switch_reached"] == 1
    print("PASS ledger_weights_move_with_outcomes")


def test_annotation_bonus() -> None:
    goals = [make_goal((1000, 0, 0), tick=1), make_goal((2000, 0, 0), tick=2)]
    director = build(goals=goals)
    assert director.annotation_bonus(goals[0]) == 0.0     # unlabelled
    assert director.annotate_goal(0, "star door")
    assert director.annotate_goal(0, "star door")         # dedup, still True
    assert math.isclose(director.annotation_bonus(goals[0]), 1.0)  # 2 * 0.5
    assert director.annotation_bonus(goals[1]) == 0.0
    assert not director.annotate_goal(99, "nope")          # no such index
    # assigning the annotated goal moves the pseudo-source ledger
    director.graph.nodes = [{"key": 0, "position": (1000.0, 0.0, 0.0),
                             "scene": (16, 1), "score": 5.0}]
    index, goal = director.choose_goal(0, gs((0, 0, 0)))
    assert goal is goals[0]
    assert director.ledger["annotated"]["assigned"] == 1
    assert math.isclose(director.annotation_bonus(goals[0]),
                        2.0 * (0 + 1) / (1 + 2))
    print("PASS annotation_bonus")


def test_mint_plumbing() -> None:
    director = build()
    state = gs((500, 0, 0))
    frame = np.full((OBS, OBS, 3), 7, dtype=np.uint8)
    out = director.on_step(0, state, None, frame, None, tick=100)
    assert out["mint_savestate"] == "new_scene"           # first scene ever
    assert len(director.bank) == 1                        # goal minted too
    assert director.bank.goals[0].source == "ring"
    filed = director.filed_savestate(0, b"payload", state,
                                     out["mint_savestate"], 100)
    assert len(director.ring) == 1 and filed is not None
    assert filed.payload == b"payload" and filed.source == "new_scene"
    assert filed.minted_at == 100 and filed.position == (500.0, 0.0, 0.0)
    assert director.counters["savestates_filed"] == 1
    # the assigned goal's target feeds the approach ratchet
    index, goal = director.choose_goal(0, gs((0, 0, 0)))
    assert goal is director.bank.goals[0]
    out = director.on_step(0, gs((900, 0, 0)), state, frame, None, tick=200)
    assert out["mint_savestate"] == "approach"
    print("PASS mint_plumbing")


def test_eval_mode_mints_nothing() -> None:
    director = build(eval_mode=True,
                     ring_entries=[ring_entry((16, 1), i) for i in range(9)],
                     goals=[make_goal((1000, 0, 0), tick=1)])
    frame = np.full((OBS, OBS, 3), 7, dtype=np.uint8)
    out = director.on_step(0, gs((500, 0, 0)), None, frame, None, tick=100)
    assert out == {"mint_savestate": None}
    assert len(director.bank) == 1                        # nothing minted
    assert director.goal_minter.considered == 0
    assert director.filed_savestate(0, b"p", gs((0, 0, 0)), "novel", 1) is None
    assert len(director.ring) == 9
    # eval legs always spawn; choose_goal answers but writes no ledger
    assert all(director.begin_leg(0)["kind"] == "spawn" for _ in range(20))
    index, goal = director.choose_goal(0, gs((0, 0, 0)))
    assert index == 0 and goal is not None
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

    goals = [make_goal((1000.0 * i + 1000.0, 0, 0), tick=i + 1)
             for i in range(4)]
    director = build(goals=goals, bank_capacity=4,
                     nodes=[{"key": 0, "position": (4000.0, 0.0, 0.0),
                             "scene": (16, 1), "score": 1.0}])
    ref, goal = director.choose_goal(0, gs((0, 0, 0)))
    assert goal is goals[3]
    before = {r: director.bank.get(r) for r in director.bank.refs}
    # a fifth goal evicts the OLDEST self-minted goal, in place
    fresh = director.bank.add(make_goal((9000, 0, 0), tick=9))
    for old_ref, old_goal in before.items():
        now = director.bank.get(old_ref)
        assert now is old_goal or now is None, \
            "a live ref changed which picture it names"
    assert sum(1 for g in before.values()
               if director.bank.get(0) is g) <= 1
    assert director.bank.get(0) is None, "the evicted ref must RETIRE"
    assert director.bank.get(fresh) is not None and fresh not in before
    # the leg's own assignment still resolves to the goal it was given
    same_ref, same_goal = director.current_goal(0)
    assert same_goal is goals[3] and same_ref == ref
    assert director.bank.get(same_ref) is goals[3]
    print("PASS refs_survive_eviction")


def test_save_load_roundtrip() -> None:
    goals = [make_goal((1000, 0, 0), tick=1), make_goal((2000, 0, 0), tick=2)]
    director = build(goals=goals)
    director.choose_goal(0, gs((0, 0, 0)))
    director.maybe_switch_goal(0, gs((0, 0, 0)), True, 0)
    director.annotate_goal(0, "door")
    director.on_leg_end(0, "timeout", False, "novelty")
    director.begin_leg(0)
    before = director.state()
    with tempfile.TemporaryDirectory() as tmp:
        director.save(tmp)
        fresh = build(goals=goals)
        assert fresh.load(tmp)
        assert fresh.state() == before
        assert math.isclose(fresh.ledger_weight("novelty"),
                            director.ledger_weight("novelty"))
        # annotations survive by identity: the bonus is restored too
        assert math.isclose(fresh.annotation_bonus(goals[0]),
                            director.annotation_bonus(goals[0]))
    with tempfile.TemporaryDirectory() as tmp:
        assert not build().load(tmp)                  # nothing there
    print("PASS save_load_roundtrip")


def test_refuses_pre_satisfied_goals() -> None:
    """L-58: a goal assigned where the agent stands is an arrival farm.

    run1 (2026-08-18): legs restore to ring anchors, ring goals are
    minted at those anchors, and the un-refused director paid 2,169
    instant arrivals against 4 misses while fresh-boot displacement
    halved. A goal must be a real walk away, or it is not a goal.
    """

    at_feet = make_goal((50, 0, 0), source="ring", tick=1)
    far = make_goal((2000, 0, 0), tick=2)
    # The frontier points AT the at-feet goal with a huge score: without
    # the refusal it would win outright.
    nodes = [{"key": (16, 1, 0, 0, 0), "position": (60.0, 0.0, 0.0),
              "scene": (16, 1), "score": 99.0}]
    director = build(nodes=nodes, goals=[at_feet, far])
    for _ in range(20):
        index, goal = director.choose_goal(0, gs((0, 0, 0)))
        assert goal is not None
        assert goal.position == (2000.0, 0.0, 0.0), goal.position
    # Standing far away, the same picture becomes a legitimate goal.
    index, goal = director.choose_goal(0, gs((3000, 0, 0)))
    assert goal is not None and goal.position == (50.0, 0.0, 0.0)
    # Every banked goal under the agent's feet: no goal beats a free one.
    only_here = build(goals=[at_feet])
    assert only_here.choose_goal(0, gs((0, 0, 0))) == (-1, None)
    print("PASS refuses_pre_satisfied_goals")


if __name__ == "__main__":
    test_spawn_fraction()
    test_scarce_scene_weighting()
    test_goal_near_frontier()
    test_fallback_scarcity()
    test_refuses_pre_satisfied_goals()
    test_hold_expiry_rotation()
    test_ledger_weights_move_with_outcomes()
    test_annotation_bonus()
    test_mint_plumbing()
    test_eval_mode_mints_nothing()
    test_refs_survive_eviction()
    test_save_load_roundtrip()
    print("ALL PASS mind director")
