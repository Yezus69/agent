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
                    codebook_path=tmp_path / "place" / "codebook.json", log=lambda s: None)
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
