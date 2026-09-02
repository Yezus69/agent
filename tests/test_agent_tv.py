"""TV mode: any fleet, measured from pixels only. The mock gym exposes
coordinates and a scene id; the wrapper hides all of it and the loop still
discovers the second room and learns to enter it."""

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
from agent.mock_env import INSIDE, MockFleet  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="place embedding needs the GPU to be quick")


def _tv(n: int, tmp_path: Path, seed: int = 3):
    from agent.tv import TVFleet
    return TVFleet(MockFleet(n, seed=seed), codebook_path=tmp_path / "place" / "codebook.json", log=lambda s: None, place_threshold=0.95)


def test_tv_measures_are_pixels_only(tmp_path: Path):
    fleet = _tv(2, tmp_path)
    assert fleet.spec.name == "mock_tv" and not fleet.spec.measure.place_fields
    assert set(fleet.boot_measure) == {"valid", "scene", "place", "dead", "paused"}
    res = fleet.step(np.zeros((2, fleet.spec.actions.n_heads), dtype=np.int64))
    assert all(set(m) == {"valid", "scene", "place", "dead", "paused"} for m in res.measures)
    assert not hasattr(fleet, "step_blind")
    # codes are stable across a relaunch: the codebook is persisted with the run
    code0 = fleet.current(0)[1]["place"]
    fleet.close()
    fleet2 = _tv(2, tmp_path)
    assert fleet2.current(0)[1]["place"] == code0
    fleet2.close()


def test_tv_discovers_and_learns_the_room(tmp_path: Path):
    from agent.body import Body
    from agent.explore import Explorer
    from agent.practice import Practice, PracticeSpec, ladder_from_cells
    from agent.programs import TEMPLATE_PROGRESS

    fleet = _tv(8, tmp_path)
    arch = Archive(tmp_path / "archive", schema=fleet.spec.measure)
    ex = Explorer(fleet, arch, tmp_path / "explore", log=lambda s: None, seed=3)
    rep = ex.run(seconds=90.0, rollout_len=80, thumbs=False)
    # the archive knows nothing about rooms; the test peeks into the mock's savestates to find one inside
    inside = [c for c in arch.by_id.values() if not c.retired and pickle.loads(arch.blob(c)).level == INSIDE]
    assert rep["cells_total"] > 10 and inside, rep["summary"]
    goal = min(inside, key=lambda c: c.id)
    ladder = ladder_from_cells(arch.chain(goal), min_rungs=3, schema=fleet.spec.measure)
    assert len(ladder) >= 2
    device = torch.device("cuda:0")
    body = Body(fleet.spec.actions, frame_stack=2).to(device)
    spec = PracticeSpec(name="enter_room_tv", skill_id=1, program=TEMPLATE_PROGRESS, ladder=ladder, goal_cell=goal.id,
                        horizon=120, window=12, promote_at=0.7, ppo={"rollout_len": 32, "minibatches": 2, "epochs": 3})
    pr = Practice(fleet, arch, body, spec, tmp_path / "practice", device, log=lambda s: None)
    rep = pr.run(max_decisions=250_000, max_seconds=420.0)
    pr.close()
    easiest = pr.n_stages - 1
    assert rep["episodes"] > 20
    assert rep["decisions"] > 5000 and rep["decisions"] / rep["episodes"] > 3, (rep["decisions"], rep["episodes"])
    assert (rep["stage_rates"][easiest] or 0.0) >= 0.6 or rep["cur_stage"] < easiest, rep
    fleet.close()
