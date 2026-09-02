"""The couch setup: pixels only (TV mode) and no savestates (restore by
replaying inputs from the restart). The loop must still discover the second
room and learn to enter it, on the mock."""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent.archive import Archive  # noqa: E402
from agent.mock_env import INSIDE, MockFleet, _State  # noqa: E402
from agent.restore import ReplayFleet  # noqa: E402


def test_replay_restore_returns_to_the_same_state():
    fleet = ReplayFleet(MockFleet(3, seed=5), log=lambda s: None)
    rng = np.random.default_rng(0)
    for _ in range(40):
        fleet.step(np.stack([[int(rng.integers(0, 9)), int(rng.integers(0, 2))] for _ in range(3)]))
    states = [pickle.dumps(s) for s in fleet._fleet.states]
    blobs = [fleet.save(i) for i in range(3)]
    assert fleet.route_len(0) == 40
    # go somewhere else, then come back by replay
    for _ in range(15):
        fleet.step(np.zeros((3, 2), dtype=np.int64) + [4, 1])
    fleet.load_many([(0, blobs[0]), (2, blobs[2])])
    assert pickle.dumps(fleet._fleet.states[0]) == states[0] and pickle.dumps(fleet._fleet.states[2]) == states[2]
    assert fleet.route_len(0) == 40 and fleet.route_len(1) == 55
    # the root is an empty route
    fleet.load(1, fleet.boot_blob)
    assert fleet._fleet.states[1] == _State() and fleet.route_len(1) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="place embedding needs the GPU to be quick")
def test_couch_setup_discovers_and_learns_the_room(tmp_path: Path):
    from agent.body import Body
    from agent.explore import Explorer
    from agent.practice import Practice, PracticeSpec, ladder_from_cells
    from agent.programs import TEMPLATE_PROGRESS
    from agent.tv import TVFleet

    fleet = TVFleet(ReplayFleet(MockFleet(8, seed=4), log=lambda s: None),
                    codebook_path=tmp_path / "place" / "codebook.json", log=lambda s: None, place_threshold=0.95)
    arch = Archive(tmp_path / "archive", schema=fleet.spec.measure)
    ex = Explorer(fleet, arch, tmp_path / "explore", log=lambda s: None, seed=4)
    rep = ex.run(seconds=120.0, rollout_len=60, thumbs=False)
    inner = fleet._fleet                       # the ReplayFleet
    inside = []
    for c in arch.by_id.values():
        if c.retired:
            continue
        inner.load(0, arch.blob(c))            # the only way to know where a cell is: go there
        if inner._fleet.states[0].level == INSIDE:
            inside.append(c)
            break
    assert rep["cells_total"] > 10 and inside, rep["summary"]
    goal = inside[0]
    ladder = ladder_from_cells(arch.chain(goal), min_rungs=3, schema=fleet.spec.measure)
    assert len(ladder) >= 2
    device = torch.device("cuda:0")
    body = Body(fleet.spec.actions, frame_stack=2).to(device)
    spec = PracticeSpec(name="enter_room_couch", skill_id=1, program=TEMPLATE_PROGRESS, ladder=ladder, goal_cell=goal.id,
                        horizon=120, window=12, promote_at=0.7, ppo={"rollout_len": 32, "minibatches": 2, "epochs": 3})
    pr = Practice(fleet, arch, body, spec, tmp_path / "practice", device, log=lambda s: None)
    rep = pr.run(max_decisions=250_000, max_seconds=480.0)
    pr.close()
    easiest = pr.n_stages - 1
    assert rep["episodes"] > 20, rep
    # real practice, not instant successes from a rung that already sits at the goal's place
    assert rep["decisions"] > 5000 and rep["decisions"] / rep["episodes"] > 3, (rep["decisions"], rep["episodes"])
    assert (rep["stage_rates"][easiest] or 0.0) >= 0.6 or rep["cur_stage"] < easiest, rep
    print("replayed decisions:", inner.replayed, "practice decisions:", rep["decisions"])
    fleet.close()


class _NoRestore:
    """A platform with no restore at all: only the game's own restart."""

    def __init__(self, fleet):
        self._fleet = fleet
        self.n = fleet.n
        self.spec = fleet.spec
        self.boot_measure = fleet.boot_measure

    def __getattr__(self, name):
        if name in ("load", "load_many", "save", "step_blind", "boot_blob"):
            raise AttributeError(f"no {name} on this platform")
        return getattr(self._fleet, name)

    def restart(self, ids):
        self._fleet.restart(ids)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="practice needs the GPU to be quick")
def test_practice_without_any_restore_via_approach(tmp_path: Path):
    """No savestates, no replay: each episode starts from the game's restart and
    an approach (here scripted: walk east until near the door) plays the agent
    to the start of the leg. The body must still learn the leg (entering the
    room) while approach steps are masked out of PPO."""
    from agent.approach import ScriptedApproach
    from agent.body import Body
    from agent.explore import Explorer
    from agent.mock_env import DOOR
    from agent.practice import Practice, PracticeSpec
    from agent.programs import TEMPLATE_PROGRESS

    base = MockFleet(8, seed=6)
    arch = Archive(tmp_path / "archive", schema=base.spec.measure)     # discovery may use the mock's savestates
    Explorer(base, arch, tmp_path / "explore", log=lambda s: None, seed=6).run(seconds=25.0, rollout_len=80, thumbs=False)
    inside = arch.cells_in_level(INSIDE)
    assert inside
    goal = min(inside, key=lambda c: c.id)
    fleet = _NoRestore(base)
    east = 1          # the mock's move index that increases x (see mock_env._MOVE_DIRS)

    def walk(i, step, m):
        return None if m.get("x", 0.0) >= DOOR[0] - 350.0 else np.array([east, 0], dtype=np.int64)

    device = torch.device("cuda:0")
    body = Body(fleet.spec.actions, frame_stack=2).to(device)
    spec = PracticeSpec(name="enter_room_no_restore", skill_id=1, program=TEMPLATE_PROGRESS, ladder=[goal.id],
                        goal_cell=goal.id, horizon=160, window=12, promote_at=0.7, curriculum="fixed", starts="approach",
                        ppo={"rollout_len": 32, "minibatches": 2, "epochs": 3})
    pr = Practice(fleet, arch, body, spec, tmp_path / "practice", device, log=lambda s: None)
    pr.approach = ScriptedApproach(fleet, walk, max_steps=300)
    rep = pr.run(max_decisions=300_000, max_seconds=360.0)
    pr.close()
    assert rep["episodes"] > 20 and rep["decisions"] > 5000, rep
    assert pr.approach.restarts >= rep["episodes"]
    assert (rep["stage_rates"][0] or 0.0) >= 0.5, rep["stage_rates"]


def test_discovery_without_any_restore_via_approach(tmp_path: Path):
    """No restore: discovery restarts, lets the approach play to the edge of the
    known world, and babbles from there. Cells are places (empty blobs), not
    starts; the second room is still found beyond the approach point."""
    from agent.approach import ScriptedApproach
    from agent.explore import Explorer
    from agent.mock_env import DOOR

    base = MockFleet(8, seed=7)
    fleet = _NoRestore(base)
    arch = Archive(tmp_path / "archive", schema=fleet.spec.measure)

    def walk(i, step, m):
        return None if m.get("x", 0.0) >= DOOR[0] - 400.0 else np.array([1, 0], dtype=np.int64)

    ex = Explorer(fleet, arch, tmp_path / "explore", log=lambda s: None, seed=7,
                  approach=ScriptedApproach(fleet, walk, max_steps=300))
    rep = ex.run(seconds=45.0, rollout_len=60, thumbs=False)
    cells = [c for c in arch.by_id.values() if not c.retired]
    far = [c for c in cells if c.measure.get("x", 0.0) >= DOOR[0] - 400.0]
    assert rep["cells_total"] > 10 and far, rep["summary"]
    assert arch.cells_in_level(INSIDE), "the room beyond the approach point was not found"
    assert all(len(arch.blob(c)) == 0 for c in far[:5])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="practice needs the GPU to be quick")
def test_skill_chain_is_the_way_back(tmp_path: Path):
    """Two legs, no restore for the second: leg 1 (enter the room) is learned
    with archive starts; leg 2 (go deeper into the room) is practised on a
    platform with no restore, where the only way to its start is to play leg 1
    from the game's restart (SkillChainApproach with leg 1's own body)."""
    from agent.approach import SkillChainApproach
    from agent.body import Body
    from agent.explore import Explorer
    from agent.practice import Practice, PracticeSpec, ladder_from_cells
    from agent.programs import TEMPLATE_PROGRESS, Programs

    base = MockFleet(8, seed=8)
    arch = Archive(tmp_path / "archive", schema=base.spec.measure)
    Explorer(base, arch, tmp_path / "explore", log=lambda s: None, seed=8).run(seconds=40.0, rollout_len=80, thumbs=False)
    inside = sorted(arch.cells_in_level(INSIDE), key=lambda c: c.id)
    assert len(inside) >= 2
    goal1 = inside[0]
    goal2 = max(inside, key=lambda c: c.measure.get("x", 0.0))
    assert goal2.measure["x"] > goal1.measure["x"] + 200
    device = torch.device("cuda:0")
    # leg 1, with restore
    body1 = Body(base.spec.actions, frame_stack=2).to(device)
    spec1 = PracticeSpec(name="leg1_enter", skill_id=1, program=TEMPLATE_PROGRESS,
                         ladder=ladder_from_cells(arch.chain(goal1), min_rungs=3, schema=base.spec.measure),
                         goal_cell=goal1.id, horizon=120, window=12, promote_at=0.7,
                         ppo={"rollout_len": 32, "minibatches": 2, "epochs": 3})
    pr1 = Practice(base, arch, body1, spec1, tmp_path / "leg1", device, log=lambda s: None)
    rep1 = pr1.run(max_seconds=240.0)
    pr1.close()
    assert rep1["complete"] or (rep1["stage_rates"][0] or 0.0) >= 0.5, rep1["stage_rates"]
    # leg 2, no restore: leg 1's body is the way back
    fleet = _NoRestore(base)
    legs = [(body1, Programs(TEMPLATE_PROGRESS, base.spec.measure), dict(goal1.measure),
             [dict(c.measure) for c in arch.chain(goal1)], 160, 1)]
    body2 = Body(fleet.spec.actions, frame_stack=2).to(device)
    spec2 = PracticeSpec(name="leg2_deeper", skill_id=2, program=TEMPLATE_PROGRESS, ladder=[goal2.id], goal_cell=goal2.id,
                         horizon=160, window=12, promote_at=0.7, curriculum="fixed", starts="approach",
                         ppo={"rollout_len": 32, "minibatches": 2, "epochs": 3})
    pr2 = Practice(fleet, arch, body2, spec2, tmp_path / "leg2", device, log=lambda s: None)
    pr2.approach = SkillChainApproach(fleet, legs, device, fleet.spec.actions)
    rep2 = pr2.run(max_seconds=300.0)
    pr2.close()
    ap = pr2.approach
    print("leg1 as approach: restarts", ap.restarts, "arrivals", ap.arrivals, "| leg2 episodes", rep2["episodes"],
          "decisions", rep2["decisions"], "rate", rep2["stage_rates"])
    assert ap.arrivals >= 10 and rep2["episodes"] >= 10, (ap.restarts, ap.arrivals, rep2["episodes"])
    assert (rep2["stage_rates"][0] or 0.0) >= 0.4, rep2["stage_rates"]
