"""Generality tests: the loop with no coordinates at all (place from pixels)
and with an action space that is not the N64 pad."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent.archive import Archive  # noqa: E402
from agent.body import Body  # noqa: E402
from agent.explore import Explorer  # noqa: E402
from agent.mock_env import INSIDE, MockFleet  # noqa: E402
from agent.practice import Practice, PracticeSpec, ladder_from_cells  # noqa: E402
from agent.programs import TEMPLATE_PROGRESS, Programs  # noqa: E402


def _device():
    return torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")


def test_template_runs_on_place_codes():
    """The reference program shapes progress along a chain of place labels."""
    from agent.mock_env import MOCK_MEASURE_PIXELS
    p = Programs(TEMPLATE_PROGRESS, MOCK_MEASURE_PIXELS)

    def m(level, place, **k):
        d = dict(valid=True, level=level, area=1, stars=0, place=place, dead=False, paused=False)
        d.update(k)
        return d

    goal = m(6, 40)
    chain = [m(16, 1), m(16, 2), m(16, 3, entry_point=True), goal]
    ctx = {"goal": goal, "chain": chain, "state": {}, "step": 1}
    assert abs(p.reward(m(16, 1), m(16, 1), ctx) + 0.002) < 1e-6      # standing still pays nothing
    assert p.reward(m(16, 1), m(16, 2), ctx) > 0.9                     # one rung of progress
    assert p.reward(m(16, 2), m(16, 2), ctx) < 0                       # nothing new: time penalty only
    assert p.reward(m(16, 3), m(6, 40), ctx) > 1.5 and p.success(m(16, 3), m(6, 40), ctx)
    assert not p.success(m(6, 39), m(6, 41), ctx)      # same scene, another label: not there yet
    # the goal is a state: at the star's spot without the star is not success
    star_goal = m(6, 40, stars=1)
    ctx2 = {"goal": star_goal, "chain": chain[:-1] + [star_goal], "state": {}, "step": 1}
    assert not p.success(m(6, 3), m(6, 40), ctx2) and p.success(m(6, 3), m(6, 40, stars=1), ctx2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="place embedding needs the GPU to be quick")
def test_discovery_and_practice_without_coordinates(tmp_path: Path):
    """Positions hidden: cells are keyed by a visual place code, the ladder is
    spaced by babble time, progress is chain-index based. Discovery must still
    find the second scene and practice must still learn to enter it."""
    from agent.place import PlaceCodebook, PlaceCoder, PlaceEmbedder

    coder = PlaceCoder(PlaceEmbedder(), PlaceCodebook(threshold=0.95))
    fleet = MockFleet(8, seed=2, hide_position=True, place_coder=coder)
    assert not fleet.spec.measure.place_fields and "x" not in fleet.boot_measure and "place" in fleet.boot_measure
    arch = Archive(tmp_path / "archive", schema=fleet.spec.measure)
    ex = Explorer(fleet, arch, tmp_path / "explore", log=lambda s: None, seed=2)
    rep = ex.run(seconds=90.0, rollout_len=80, thumbs=False)
    inside = arch.cells_in_level(INSIDE)
    assert rep["cells_total"] > 10 and inside, rep["summary"]
    first = min(inside, key=lambda c: c.id)
    chain = arch.chain(first)
    ladder = ladder_from_cells(chain, min_rungs=3, schema=fleet.spec.measure)
    assert len(ladder) >= 2
    device = _device()
    body = Body(fleet.spec.actions, frame_stack=2).to(device)
    spec = PracticeSpec(name="enter_inside_pixels", skill_id=1, program=TEMPLATE_PROGRESS, ladder=ladder,
                        goal_cell=first.id, horizon=120, window=12, promote_at=0.7,
                        ppo={"rollout_len": 32, "minibatches": 2, "epochs": 3})
    pr = Practice(fleet, arch, body, spec, tmp_path / "practice", device, log=lambda s: None)
    rep = pr.run(max_decisions=250_000, max_seconds=420.0)
    pr.close()
    easiest = pr.n_stages - 1
    assert rep["episodes"] > 20
    assert (rep["stage_rates"][easiest] or 0.0) >= 0.6 or rep["cur_stage"] < easiest, rep


def test_coach_detector_reads_hud(tmp_path: Path):
    """A coach-written pixel detector becomes a measure field on every sighted
    step and shows up in look(); imports outside the allowlist are rejected;
    array methods (which route through numpy's C import path) work."""
    import numpy as np
    from agent.coach import Coach, MockLLM
    from agent.mock_env import _State

    fleet = MockFleet(2, seed=0)
    coach = Coach(MockLLM(), fleet, Archive(tmp_path / "a", schema=fleet.spec.measure), tmp_path, torch.device("cpu"),
                  log=lambda s: None)
    coach.t0 = 0.0
    prog = "def detect(frame):\n    row = frame[2:6, 2:62].mean(axis=(0, 2))\n    return int((row > 250).sum() // 4)\n"
    text, _ = coach.t_define_detector("hud_stars", prog, "white star blocks in the HUD")
    assert "defined" in text
    fleet.states[1] = _State(level=INSIDE, x=600.0, stars=1, star_taken=True)
    res = coach.fleet.step(np.zeros((2, 2), dtype=np.int64))
    assert [m["hud_stars"] for m in res.measures] == [m["stars"] for m in res.measures] == [0, 1]
    assert "hud_stars=1" in coach.t_look(2)[0]
    text, _ = coach.t_define_detector("evil", "import os\ndef detect(frame):\n    return 1\n")
    assert "rejected" in text and "os" in text
    coach.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="pretrained encoder needs the GPU")
def test_pretrained_body_percepts():
    """The frozen-encoder body: percepts are cached features, act/evaluate agree
    on shapes with the CNN body, the frozen model is shared (not deep-copied),
    and checkpoints hold only the trainable part."""
    import copy
    from agent.body import Body, _FROZEN
    from agent.mock_env import MOCK_ACTIONS
    dev = torch.device("cuda:0")
    b = Body(MOCK_ACTIONS, frame_stack=2, encoder="dino").to(dev)
    obs = torch.randint(0, 255, (4, 90, 160, 6), dtype=torch.uint8, device=dev)
    p = b.perceive(obs)
    assert p.shape == (4, 4608) and p.dtype == torch.float16 and b.percept_shape == (4608,)
    h = b.initial_state(4, dev)
    prev = torch.zeros(4, MOCK_ACTIONS.onehot_dim, device=dev)
    skill = torch.ones(4, dtype=torch.long, device=dev)
    a1, lp1, v1, _ = b.act(obs, prev, skill, h)            # from frames
    a2, lp2, v2, _ = b.act(p, prev, skill, h)              # from cached percepts
    assert a1.shape == (4, 2) and lp1.shape == (4,) and v1.shape == (4,)
    logp, ent, v = b.evaluate(p[None].repeat(3, 1, 1), prev[None].repeat(3, 1, 1), skill[None].repeat(3, 1),
                              torch.zeros(3, 4, device=dev), h, a1[None].repeat(3, 1, 1))
    assert logp.shape == ent.shape == v.shape == (3, 4)
    n_frozen = len(_FROZEN)
    actor = copy.deepcopy(b)
    assert len(_FROZEN) == n_frozen and actor.perceive(obs).shape == (4, 4608)
    assert all(not k.startswith("cnn") for k in b.state_dict()) and sum(t.numel() for t in b.state_dict().values()) < 6_000_000


def test_detector_counts_as_an_objective(tmp_path):
    """On a platform with no progress counter, the advice asks for a detector;
    once a coach-written detector's value rises in some cell, that cell is an
    objective like a star would be."""
    from agent.coach import Coach, MockLLM
    from agent.mock_env import MOCK_MEASURE_PIXELS, MockFleet
    import dataclasses

    fleet = MockFleet(2, seed=0)
    schema = dataclasses.replace(MOCK_MEASURE_PIXELS, progress_fields=())
    fleet.spec = dataclasses.replace(fleet.spec, measure=schema)
    arch = Archive(tmp_path / "a", schema=schema)
    coach = Coach(MockLLM(), fleet, arch, tmp_path, torch.device("cpu"), log=lambda s: None)
    coach.t0 = 0.0
    root = next(iter(arch.by_id.values()))
    for k in range(60):
        arch.add(fleet.save(0), dict(fleet.boot_measure, place=k + 1), parent=root.id, steps_from_parent=3)
    assert "define_detector" in coach._advice()
    coach.t_define_detector("hud_stars", "def detect(frame):\n    return 0\n", "stars in the HUD")
    m = dict(fleet.boot_measure, place=99, hud_stars=1)
    cell = arch.add(fleet.save(0), m, parent=root.id, steps_from_parent=7)
    assert cell is not None
    pf = arch.progress_firsts(["hud_stars"])
    assert [(f, a, b, c.id) for f, a, b, c in pf] == [("hud_stars", 0, 1, cell.id)]
    assert "OBJECTIVE" in coach._advice() and f"goal_cell={cell.id}" in coach._advice()
    coach.close()
