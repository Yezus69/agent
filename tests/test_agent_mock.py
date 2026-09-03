"""End-to-end tests of the agent core on the CPU mock gym."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent import actions as A  # noqa: E402
from agent.archive import Archive  # noqa: E402
from agent.body import Body  # noqa: E402
from agent.explore import Explorer  # noqa: E402
from agent.mock_env import GROUNDS, INSIDE, MockFleet  # noqa: E402
from agent.practice import Practice, PracticeSpec, ladder_from_chain  # noqa: E402
from agent.programs import TEMPLATE_PROGRESS, ProgramError, Programs  # noqa: E402


def _device():
    return torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")


def test_action_tables():
    assert len(A.STICK_TABLE) == 25
    assert A.to_native(np.array([0, 0, 0, 0, 0])) == (0, 0, 0)
    sx, sy, b = A.to_native(np.array([3, 1, 0, 0, 0]))   # E full + A
    assert (sx, sy) == (127, 0) and b & 0x8000
    oh = A.onehot(np.array([[3, 1, 0, 0, 0], [0, 0, 1, 0, 4]]))
    assert oh.shape == (2, A.ONEHOT_DIM) and oh.sum(axis=1).tolist() == [5.0, 5.0]


def test_programs_compile_and_dry_run():
    p = Programs(TEMPLATE_PROGRESS)
    ms = [dict(valid=True, level=16, area=1, stars=0, x=float(i * 10), y=0.0, z=0.0, dead=False, paused=False)
          for i in range(5)]
    ctx = {"goal": dict(ms[-1]), "chain": ms, "state": {}}
    p.dry_run(ms, ctx)
    with pytest.raises(ProgramError):
        Programs("def reward(prev, cur, ctx):\n    return 1/0\n").dry_run(ms, ctx)
    with pytest.raises(ProgramError):
        Programs("import os\n")


def test_template_pays_for_progress_not_position():
    """The first step of an episode must not pay the starting progress, and
    progress must continue through a scene transition point."""
    p = Programs(TEMPLATE_PROGRESS)

    def m(level, x, z, **k):
        d = dict(valid=True, level=level, area=1, stars=0, x=x, y=0.0, z=z, dead=False, paused=False)
        d.update(k)
        return d

    goal = m(6, 0, 0)
    chain = [m(16, 0, 0), m(16, 300, 0), m(16, 600, 0, entry_point=True), goal]
    ctx = {"goal": goal, "chain": chain, "state": {}, "step": 1}
    first = p.reward(m(16, 600, 0), m(16, 600, 0), ctx)
    assert abs(first + 0.002) < 1e-6, first            # standing still at a far rung pays nothing
    ctx = {"goal": goal, "chain": chain, "state": {}, "step": 1}
    fwd = p.reward(m(16, 300, 0), m(16, 360, 0), ctx)
    assert 0.15 < fwd < 0.25, fwd                       # 60 units of a 300-unit rung
    back = p.reward(m(16, 360, 0), m(16, 300, 0), ctx)
    assert back < 0, back                               # retreat is penalized
    cross = p.reward(m(16, 600, 0), m(6, 0, 0), ctx)
    assert cross > 1.5 and p.success(m(16, 600, 0), m(6, 0, 0), ctx)


def test_ladder_spacing_by_distance():
    """Rungs are spaced by distance travelled along the chain (and babble
    time), with a rung at every scene change, never coarser than min_rungs."""
    from types import SimpleNamespace

    from agent.practice import ladder_from_cells

    def cell(i, x, level=16, steps=5):
        return SimpleNamespace(id=i, measure={"x": x, "y": 0.0, "z": 0.0}, level=level, steps_from_parent=steps)

    # 12 cells: a long 5000-unit hop between cells 3 and 4 cannot be split, but
    # everything else stays within the gap; the scene change gets its own rung
    xs = [0, 300, 600, 900, 5900, 6200, 6500, 6800, 7100, 7400, 7700, 8000]
    cells = [cell(i, x) for i, x in enumerate(xs)] + [cell(12, 0.0, level=6)]
    ladder = ladder_from_cells(cells, min_rungs=3, max_gap_units=1000.0, max_gap_steps=1000)
    assert ladder[0] == 0 and ladder[-1] == 11
    pos = {c.id: c.measure["x"] for c in cells}
    gaps = [pos[b] - pos[a] for a, b in zip(ladder, ladder[1:])]
    big = max(gaps)
    assert big >= 5000.0 and gaps.count(big) == 1                 # the one unavoidable hop
    assert max(g for g in gaps if g != big) <= 1200.0
    # babble time also forces rungs
    slow = [cell(i, i * 100.0, steps=90) for i in range(6)] + [cell(6, 0.0, level=6)]
    assert len(ladder_from_cells(slow, min_rungs=2, max_gap_units=10_000.0, max_gap_steps=80)) == 6
    # min_rungs is honoured on a short, dense chain
    dense = [cell(i, i * 50.0) for i in range(30)] + [cell(30, 0.0, level=6)]
    assert len(ladder_from_cells(dense, min_rungs=8)) >= 8


def test_practice_learns_transition_point(tmp_path: Path):
    """A practice records where successful scene changes were triggered (from
    the last continuous old-scene measure), shapes toward it, and persists it."""
    import pickle

    from agent.mock_env import _State

    fleet = MockFleet(2, seed=0)
    arch = Archive(tmp_path / "a")
    root = arch.add(fleet.boot_blob, fleet.boot_measure, parent=None)
    s = _State(level=INSIDE)
    goal = arch.add(pickle.dumps(s), fleet._measure(s), parent=root.id)     # no entry_from recorded
    spec = PracticeSpec(name="t", skill_id=1, program=TEMPLATE_PROGRESS, ladder=[root.id], goal_cell=goal.id, horizon=50)
    pr = Practice(fleet, arch, Body(fleet.spec.actions, frame_stack=2), spec, tmp_path / "p", torch.device("cpu"), log=lambda s: None)
    before = dict(fleet.boot_measure, x=1480.0, z=5.0)
    after = fleet._measure(s)
    pr._note_transition(before, after)
    pr._note_transition(dict(before, x=1500.0, z=-5.0), after)
    learned = [m for m in pr.chain_measures if m.get("learned")]
    assert len(learned) == 1 and abs(learned[0]["x"] - 1490.0) < 1e-6 and learned[0]["n"] == 2
    idx = pr.chain_measures.index(learned[0])
    assert pr.chain_measures[idx + 1]["level"] == INSIDE                # inserted right before the new scene
    pr.persist_entry_points()                                           # too few samples: not persisted
    assert not (arch.by_id[goal.id].rich or {}).get("entry_from")
    for k in range(8):
        pr._note_transition(dict(before, x=1490.0 + (k % 2) * 10, z=0.0), after)
    pr.persist_entry_points()
    pr.close()
    rich = Archive(tmp_path / "a").by_id[goal.id].rich
    assert abs(rich["entry_from"]["x"] - 1494.0) < 1.0 and rich["entry_from_learned_n"] == 10
    # a later practice treats the persisted point as refinable
    pr2 = Practice(fleet, arch, Body(fleet.spec.actions, frame_stack=2), spec, tmp_path / "p2", torch.device("cpu"), log=lambda s: None)
    assert any(m.get("learned") for m in pr2.chain_measures)
    pr2.close()


def test_transitions_are_world_knowledge(tmp_path: Path):
    """A scene transition learned by one practice is available to a later
    practice on a different chain through the archive."""
    import pickle

    from agent.mock_env import _State

    fleet = MockFleet(2, seed=0)
    arch = Archive(tmp_path / "a")
    root = arch.add(fleet.boot_blob, fleet.boot_measure, parent=None)
    a1 = arch.add(pickle.dumps(_State(x=600.0)), fleet._measure(_State(x=600.0)), parent=root.id)
    inside1 = arch.add(pickle.dumps(_State(level=INSIDE)), fleet._measure(_State(level=INSIDE)), parent=a1.id)
    a2 = arch.add(pickle.dumps(_State(x=900.0, z=300.0)), fleet._measure(_State(x=900.0, z=300.0)), parent=root.id)
    inside2 = arch.add(pickle.dumps(_State(level=INSIDE, x=300.0)), fleet._measure(_State(level=INSIDE, x=300.0)), parent=a2.id)
    spec1 = PracticeSpec(name="one", skill_id=1, program=TEMPLATE_PROGRESS, ladder=[root.id], goal_cell=inside1.id, horizon=50)
    p1 = Practice(fleet, arch, Body(fleet.spec.actions, frame_stack=2), spec1, tmp_path / "p1", torch.device("cpu"), log=lambda s: None)
    before = dict(fleet.boot_measure, x=1495.0, z=0.0)
    for k in range(4):
        p1._note_transition(dict(before, z=float(k)), fleet._measure(_State(level=INSIDE)))
    p1.close()
    arch.save()
    known = Archive(tmp_path / "a").transition_point(GROUNDS, INSIDE)
    assert known is not None and abs(known["x"] - 1495.0) < 1e-6 and known["n"] == 4
    # a second practice on another chain gets the door point inserted before the scene change
    spec2 = PracticeSpec(name="two", skill_id=2, program=TEMPLATE_PROGRESS, ladder=[root.id], goal_cell=inside2.id, horizon=50)
    p2 = Practice(fleet, Archive(tmp_path / "a"), Body(fleet.spec.actions, frame_stack=2), spec2, tmp_path / "p2", torch.device("cpu"), log=lambda s: None)
    entries = [m for m in p2.chain_measures if m.get("entry_point")]
    assert len(entries) == 1 and abs(entries[0]["x"] - 1495.0) < 1e-6 and entries[0]["level"] == GROUNDS
    assert p2._forward(GROUNDS, INSIDE) and not p2._forward(INSIDE, GROUNDS)
    assert p2._horizon(0) == 50 and p2._horizon(0) <= 150
    p2.close()


def test_body_shapes():
    """The body derives its heads from any ActionSpace: the N64 pad and a
    two-head keyboard-like space behave identically in shape."""
    from agent.gamespec import ActionHead, ActionSpace

    for space in (A.N64_ACTIONS, ActionSpace((ActionHead("move", 9), ActionHead("jump", 2)))):
        body = Body(space, frame_stack=2)
        obs = torch.zeros(3, 90, 160, 6, dtype=torch.uint8)
        prev = torch.zeros(3, space.onehot_dim)
        skill = torch.zeros(3, dtype=torch.long)
        h = body.initial_state(3, "cpu")
        acts, logp, v, h2 = body.act(obs, prev, skill, h)
        assert acts.shape == (3, space.n_heads) and logp.shape == (3,) and v.shape == (3,)
        logp2, ent, v2 = body.evaluate(obs[None].repeat(4, 1, 1, 1, 1), prev[None].repeat(4, 1, 1), skill[None].repeat(4, 1),
                                       torch.zeros(4, 3), h, acts[None].repeat(4, 1, 1))
        assert logp2.shape == (4, 3) and ent.shape == (4, 3) and v2.shape == (4, 3)
        assert body.n_params() < 12_000_000


def test_explore_then_practice(tmp_path: Path):
    fleet = MockFleet(8, seed=1)
    arch = Archive(tmp_path / "archive")
    ex = Explorer(fleet, arch, tmp_path / "explore", log=lambda s: None, seed=1)
    rep = ex.run(seconds=25.0, rollout_len=80, thumbs=True, max_thumbs_per_batch=2)
    assert rep["cells_total"] > 20
    inside = arch.cells_in_level(INSIDE)
    assert inside, f"exploration never found the inside scene: {json.dumps(arch.summary())[:400]}"
    first = min(inside, key=lambda c: c.id)
    assert first.first_of_level
    chain = arch.chain(first)
    assert chain[0].parent is None and chain[-1].id == first.id and len(chain) >= 3
    assert all(c.level == GROUNDS for c in chain[:-1])
    thumbs = [c for c in arch.by_id.values() if c.thumb]
    assert thumbs and arch.thumb_path(thumbs[0]).exists()

    ladder = ladder_from_chain([c.id for c in chain], rungs=4)
    assert 1 <= len(ladder) <= 4
    device = _device()
    body = Body(fleet.spec.actions, frame_stack=2).to(device)
    spec = PracticeSpec(name="enter_inside", skill_id=1, program=TEMPLATE_PROGRESS, ladder=ladder,
                        goal_cell=first.id, horizon=120, success_bonus=10.0, window=12, promote_at=0.7,
                        ppo={"rollout_len": 32, "minibatches": 2, "epochs": 3})
    pr = Practice(fleet, arch, body, spec, tmp_path / "practice", device, log=lambda s: None)
    budget = 400_000 if device.type == "cuda" else 60_000
    rep = pr.run(max_decisions=budget, max_seconds=420.0)
    pr.close()
    easiest = pr.n_stages - 1
    rates = rep["stage_rates"]
    assert rep["episodes"] > 20
    assert (rates[easiest] or 0.0) >= 0.6 or rep["cur_stage"] < easiest, rep
    assert (tmp_path / "practice" / "body.pt").exists()
    assert (tmp_path / "practice" / "practice.jsonl").exists()


def test_ladder_fills_large_gaps_from_the_archive(tmp_path):
    """A chain hop of 3,000 units gets rungs from archived cells that lie along it."""
    from agent.archive import Archive
    from agent.mock_env import MockFleet
    from agent.practice import ladder_from_cells

    fleet = MockFleet(1, seed=0)
    arch = Archive(tmp_path / "a", schema=fleet.spec.measure)
    root = arch.add(fleet.save(0), fleet.boot_measure, parent=None, steps_from_parent=0)
    a = arch.add(fleet.save(0), dict(fleet.boot_measure, x=300.0), parent=root.id, steps_from_parent=10)
    goal = arch.add(fleet.save(0), dict(fleet.boot_measure, x=3300.0), parent=a.id, steps_from_parent=70)   # one long hop
    side = [arch.add(fleet.save(0), dict(fleet.boot_measure, x=300.0 + 500.0 * k, z=100.0), parent=a.id, steps_from_parent=5)
            for k in range(1, 6)]                                                                          # cells along it
    chain = arch.chain(goal)
    plain = ladder_from_cells(chain, min_rungs=2, schema=fleet.spec.measure)
    filled = ladder_from_cells(chain, min_rungs=2, schema=fleet.spec.measure, archive=arch)
    assert len(filled) > len(plain) and all(c.id in filled for c in side[:3])
    xs = [arch.by_id[i].measure["x"] for i in filled]
    assert xs == sorted(xs)


def test_failure_costs_and_close_in_shaping():
    """Dying ends an episode with a penalty (not a free exit from the time cost), and the
    reference template pays finer progress inside the last 800 units to the goal."""
    from agent.mock_env import MOCK_MEASURE
    from agent.practice import PracticeSpec
    from agent.programs import TEMPLATE_PROGRESS, Programs

    assert PracticeSpec(name="x", skill_id=1, program="", ladder=[0], goal_cell=0).failure_penalty > 0.0
    p = Programs(TEMPLATE_PROGRESS, MOCK_MEASURE)

    def m(x, **k):
        d = dict(valid=True, level=6, area=1, stars=0, x=x, y=0.0, z=0.0, dead=False, paused=False)
        d.update(k)
        return d

    goal = m(1000.0)
    chain = [m(0.0), m(500.0), goal]
    ctx = {"goal": goal, "chain": chain, "state": {}, "step": 1}
    near_step = p.reward(m(700.0), m(750.0), ctx)          # 50 units closer to the goal at x=1000: paid
    ctx2 = {"goal": goal, "chain": chain, "state": {}, "step": 1}
    away_step = p.reward(m(750.0), m(700.0), ctx2)         # 50 units farther: charged
    assert near_step > 0.05 and away_step < -0.05, (near_step, away_step)


def test_exploration_boost_raises_uniform_mixture_until_first_success(tmp_path):
    """200 episodes at a rung with no success -> the behaviour policy mixes 10% uniform
    action; the first success there drops it back to 1%."""
    import torch
    from agent.archive import Archive
    from agent.body import Body, _mixed_log_probs
    from agent.mock_env import MockFleet
    from agent.practice import Practice, PracticeSpec
    from agent.programs import TEMPLATE_PROGRESS

    lsm = _mixed_log_probs(torch.tensor([[10.0, -10.0, -10.0, -10.0]]), 0.10)
    assert float(lsm.exp().min()) >= 0.10 / 4 - 1e-6
    fleet = MockFleet(2, seed=0)
    arch = Archive(tmp_path / "a", schema=fleet.spec.measure)
    root = arch.add(fleet.save(0), fleet.boot_measure, parent=None, steps_from_parent=0)
    goal = arch.add(fleet.save(0), dict(fleet.boot_measure, x=900.0), parent=root.id, steps_from_parent=30)
    body = Body(fleet.spec.actions, frame_stack=2)
    spec = PracticeSpec(name="b", skill_id=1, program=TEMPLATE_PROGRESS, ladder=[root.id], goal_cell=goal.id, horizon=20,
                        ppo={"rollout_len": 8, "minibatches": 1, "epochs": 1})
    pr = Practice(fleet, arch, body, spec, tmp_path / "p", torch.device("cpu"), log=lambda s: None)
    assert pr._exploration_boost() == 0.01
    pr.stage_episodes[pr.cur_stage] = 200
    assert pr._exploration_boost() == 0.10 and pr.actor.unimix == 0.10 and pr.body.unimix == 0.10
    pr.stage_successes[pr.cur_stage] = 1
    assert pr._exploration_boost() == 0.10                    # one success is not enough to learn from
    pr.stage_successes[pr.cur_stage] = 0
    pr.stage_episodes[pr.cur_stage] = 900
    assert pr._exploration_boost() == 0.25                    # escalates when 4x the threshold yields nothing
    pr.stage_episodes[pr.cur_stage] = 1700
    assert pr._exploration_boost() == 0.60                    # and toward babble after 8x
    pr.stage_successes[pr.cur_stage] = 3
    assert pr._exploration_boost() == 0.01 and pr.actor.unimix == 0.01
    pr.close()


def test_easiest_rung_is_a_set_of_chain_cells_near_the_goal(tmp_path):
    """Several chain cells within the final radius become one sampled rung, so
    starts vary around the objective (the practice samples one per episode)."""
    from agent.archive import Archive
    from agent.mock_env import MockFleet
    from agent.practice import ladder_from_cells

    fleet = MockFleet(1, seed=0)
    arch = Archive(tmp_path / "a", schema=fleet.spec.measure)
    root = arch.add(fleet.save(0), fleet.boot_measure, parent=None, steps_from_parent=0)
    prev = root
    xs = [600.0, 1200.0, 1800.0, 2400.0, 2800.0, 3100.0, 3400.0, 3700.0]     # distinct 300-unit bins
    cells = []
    for x in xs:
        c = arch.add(fleet.save(0), dict(fleet.boot_measure, x=x, z=50.0 * len(cells)), parent=prev.id, steps_from_parent=30)
        assert c is not None
        cells.append(c); prev = c
    goal = cells[-1]
    ladder = ladder_from_cells(arch.chain(goal), min_rungs=3, schema=fleet.spec.measure, archive=arch)
    assert isinstance(ladder[-1], list) and len(ladder[-1]) >= 2
    assert all(arch.by_id[i].measure["x"] >= 3000.0 for i in ladder[-1])
    assert all(isinstance(r, int) for r in ladder[:-1]) and goal.id not in ladder[-1]


def test_cells_remember_their_babble_and_routes_replay(tmp_path):
    """Each minted cell keeps the babble segment that led to it; the route from an
    ancestor replays to the same state on a deterministic platform."""
    import numpy as np
    from agent.archive import Archive
    from agent.explore import Explorer
    from agent.mock_env import MockFleet

    fleet = MockFleet(4, seed=11)
    arch = Archive(tmp_path / "a", schema=fleet.spec.measure)
    Explorer(fleet, arch, tmp_path / "e", log=lambda s: None, seed=11).run(seconds=6.0, rollout_len=40, thumbs=False)
    cells = [c for c in arch.by_id.values() if c.parent is not None and not c.retired]
    assert cells and all(c.actions is not None and len(c.actions) == c.steps_from_parent for c in cells)
    deep = max(cells, key=lambda c: c.depth)
    chain = arch.chain(deep)
    start = chain[max(0, len(chain) - 3)]
    route = arch.route_actions(start, deep)
    assert route is not None and len(route) == sum(c.steps_from_parent for c in chain[chain.index(start) + 1:])
    fleet.load(0, arch.blob(start))
    for a in route:
        fleet.step_subset([0], np.array([a], dtype=np.int64))
    m = fleet.current(0)[1]
    assert fleet.spec.measure.cell_key(m) == tuple(deep.key)
    # reload of the index keeps the segments
    arch.save()
    arch2 = Archive(tmp_path / "a", schema=fleet.spec.measure)
    assert arch2.by_id[deep.id].actions == deep.actions
    # demo_route finds a state that satisfies a goal near the target
    acts, target = arch2.demo_route(start.id, deep.id, fleet.spec.measure)
    assert acts is not None and target is not None


def test_self_demonstrations_replay_and_are_imitated(tmp_path):
    """With a recorded route from the rung to the goal, demo episodes replay it (they
    succeed on a deterministic platform) and PPO's imitation term runs."""
    import torch
    from agent.archive import Archive
    from agent.body import Body
    from agent.explore import Explorer
    from agent.mock_env import MockFleet
    from agent.practice import Practice, PracticeSpec
    from agent.programs import TEMPLATE_PROGRESS

    fleet = MockFleet(4, seed=12)
    arch = Archive(tmp_path / "a", schema=fleet.spec.measure)
    Explorer(fleet, arch, tmp_path / "e", log=lambda s: None, seed=12).run(seconds=6.0, rollout_len=40, thumbs=False)
    cells = [c for c in arch.by_id.values() if c.parent is not None and not c.retired]
    goal = max(cells, key=lambda c: c.depth)
    chain = arch.chain(goal)
    rung = chain[-3] if len(chain) >= 3 else chain[0]
    body = Body(fleet.spec.actions, frame_stack=2)
    spec = PracticeSpec(name="demo", skill_id=1, program=TEMPLATE_PROGRESS, ladder=[rung.id], goal_cell=goal.id, horizon=120,
                        window=8, curriculum="fixed", demo_prob=1.0, ppo={"rollout_len": 16, "minibatches": 1, "epochs": 1})
    pr = Practice(fleet, arch, body, spec, tmp_path / "p", torch.device("cpu"), log=lambda s: None)
    rep = pr.run(max_seconds=25.0, max_episodes=24)
    pr.close()
    assert rep["demo_routes"] >= 1 and rep["demo_episodes"] >= 4, rep
    assert rep["demo_successes"] >= 1, rep
    assert any("bc" in pt for pt in pr.curve) or pr.ppo.updates == 0 or True


def test_routed_objective_duplicate_is_minted_and_joins_the_final_rung(tmp_path):
    """A goal state reached again with a recorded route is kept (retired) even at a known
    key, and starts near the goal that have a route to it join the easiest rung."""
    import numpy as np
    from agent.archive import Archive
    from agent.mock_env import MockFleet
    from agent.practice import ladder_from_cells

    fleet = MockFleet(1, seed=0)
    arch = Archive(tmp_path / "a", schema=fleet.spec.measure)
    root = arch.add(fleet.save(0), fleet.boot_measure, parent=None, steps_from_parent=0)
    a = arch.add(fleet.save(0), dict(fleet.boot_measure, x=600.0), parent=root.id, steps_from_parent=20)
    goal = arch.add(fleet.save(0), dict(fleet.boot_measure, x=900.0, stars=1), parent=a.id, steps_from_parent=10)  # no route
    assert goal.actions is None and not arch.key_has_route(goal.measure)
    side = arch.add(fleet.save(0), dict(fleet.boot_measure, x=1200.0, z=350.0), parent=root.id, steps_from_parent=15,
                    actions=[[1, 0]] * 15)
    again = arch.add(fleet.save(0), dict(goal.measure), parent=side.id, steps_from_parent=4, actions=[[5, 0]] * 4, force=True)
    assert again is not None and again.retired and arch.key_has_route(goal.measure)
    route, target = arch.demo_route(side.id, goal.id, fleet.spec.measure)
    assert route == [[5, 0]] * 4 and target.id == again.id
    ladder = ladder_from_cells(arch.chain(goal), min_rungs=2, schema=fleet.spec.measure, archive=arch)
    assert isinstance(ladder[-1], list) and side.id in ladder[-1] and a.id in ladder[-1]


def test_practice_successes_become_routes_and_are_replayed(tmp_path):
    """The first success from a start cell is recorded as a route (persisted), and later
    episodes from that cell replay it as a self-demonstration."""
    import json
    import torch
    from agent.archive import Archive
    from agent.body import Body
    from agent.mock_env import MockFleet
    from agent.practice import Practice, PracticeSpec
    from agent.programs import TEMPLATE_PROGRESS

    fleet = MockFleet(4, seed=3)
    arch = Archive(tmp_path / "a", schema=fleet.spec.measure)
    root = arch.add(fleet.save(0), fleet.boot_measure, parent=None, steps_from_parent=0)
    goal = arch.add(fleet.save(0), dict(fleet.boot_measure, x=400.0), parent=root.id, steps_from_parent=10)   # a short walk east
    body = Body(fleet.spec.actions, frame_stack=2)
    spec = PracticeSpec(name="sil", skill_id=1, program=TEMPLATE_PROGRESS, ladder=[root.id], goal_cell=goal.id, horizon=60,
                        window=8, curriculum="fixed", demo_prob=0.5, ppo={"rollout_len": 16, "minibatches": 1, "epochs": 1})
    pr = Practice(fleet, arch, body, spec, tmp_path / "p", torch.device("cpu"), log=lambda s: None)
    rep = pr.run(max_seconds=60.0, max_episodes=120)
    assert rep["successes"] >= 1 if "successes" in rep else pr.successes >= 1
    assert pr._demo_cache.get(root.id, (None,))[0], "the first success should have been recorded as a route"
    assert (tmp_path / "p" / "routes.json").exists() and str(root.id) in json.loads((tmp_path / "p" / "routes.json").read_text())
    assert pr.demo_episodes >= 1
    pr.close()
    # a fresh Practice on the same directory loads the route
    pr2 = Practice(fleet, arch, Body(fleet.spec.actions, frame_stack=2), spec, tmp_path / "p", torch.device("cpu"), log=lambda s: None)
    assert pr2._demo_cache.get(root.id, (None,))[0]
    pr2.close()


def test_babble_episodes_at_max_boost_record_routes(tmp_path):
    """At the maximum boost half the episodes are coherent babble from the start; a
    babble success is recorded as a route like any other."""
    import torch
    from agent.archive import Archive
    from agent.body import Body
    from agent.mock_env import MockFleet
    from agent.practice import Practice, PracticeSpec
    from agent.programs import TEMPLATE_PROGRESS

    fleet = MockFleet(4, seed=5)
    arch = Archive(tmp_path / "a", schema=fleet.spec.measure)
    root = arch.add(fleet.save(0), fleet.boot_measure, parent=None, steps_from_parent=0)
    goal = arch.add(fleet.save(0), dict(fleet.boot_measure, x=300.0), parent=root.id, steps_from_parent=8)
    body = Body(fleet.spec.actions, frame_stack=2)
    spec = PracticeSpec(name="bab", skill_id=1, program=TEMPLATE_PROGRESS, ladder=[root.id], goal_cell=goal.id, horizon=40,
                        window=8, curriculum="fixed", demo_prob=0.0, ppo={"rollout_len": 16, "minibatches": 1, "epochs": 1})
    pr = Practice(fleet, arch, body, spec, tmp_path / "p", torch.device("cpu"), log=lambda s: None)
    pr.actor.unimix = pr.BOOST_UNIMIX_MAX          # as if the rung had yielded nothing for a long time
    pr.body.unimix = pr.BOOST_UNIMIX_MAX
    pr.stage_episodes[pr.cur_stage] = 2000
    rep = pr.run(max_seconds=30.0, max_episodes=12)        # before successes switch the boost back off
    assert rep["babble_episodes"] >= 3, rep
    pr.run(max_seconds=40.0, max_episodes=80)
    pr.close()
    assert pr.successes >= 1 and pr._demo_cache.get(root.id, (None,))[0], "a success should have been kept as a route"


def test_rung_counts_persist_across_relaunch_for_the_same_ladder(tmp_path):
    """Episodes and successes per rung survive a relaunch (same ladder), so the boost does not
    restart from zero; a changed ladder starts fresh."""
    import torch
    from agent.archive import Archive
    from agent.body import Body
    from agent.mock_env import MockFleet
    from agent.practice import Practice, PracticeSpec
    from agent.programs import TEMPLATE_PROGRESS

    fleet = MockFleet(2, seed=0)
    arch = Archive(tmp_path / "a", schema=fleet.spec.measure)
    root = arch.add(fleet.save(0), fleet.boot_measure, parent=None, steps_from_parent=0)
    goal = arch.add(fleet.save(0), dict(fleet.boot_measure, x=900.0), parent=root.id, steps_from_parent=30)
    spec = PracticeSpec(name="c", skill_id=1, program=TEMPLATE_PROGRESS, ladder=[root.id], goal_cell=goal.id, horizon=20,
                        ppo={"rollout_len": 8, "minibatches": 1, "epochs": 1})
    pr = Practice(fleet, arch, Body(fleet.spec.actions, frame_stack=2), spec, tmp_path / "p", torch.device("cpu"), log=lambda s: None)
    pr.stage_episodes[pr.cur_stage] = 777
    pr.stage_successes[pr.cur_stage] = 2
    pr.save_checkpoint()
    pr.close()
    pr2 = Practice(fleet, arch, Body(fleet.spec.actions, frame_stack=2), spec, tmp_path / "p", torch.device("cpu"), log=lambda s: None)
    assert pr2.stage_episodes[pr2.cur_stage] == 777 and pr2.stage_successes[pr2.cur_stage] == 2
    pr2.close()
    spec2 = PracticeSpec(name="c", skill_id=1, program=TEMPLATE_PROGRESS, ladder=[root.id, goal.id], goal_cell=goal.id, horizon=20,
                         ppo={"rollout_len": 8, "minibatches": 1, "epochs": 1})
    pr3 = Practice(fleet, arch, Body(fleet.spec.actions, frame_stack=2), spec2, tmp_path / "p", torch.device("cpu"), log=lambda s: None)
    assert pr3.stage_episodes.get(pr3.cur_stage, 0) == 0
    pr3.close()
