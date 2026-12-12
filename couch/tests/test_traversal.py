from types import SimpleNamespace

import numpy as np
import pytest
import torch

from couch.adapter.base import STICK
from couch.brain.skills import SkillNet
from scripts.learn_continuations import examples
from scripts.physical_motion import Reference, identify_controls, measure, opportunities
from scripts.practice_vision import contrast


def test_displacement_ignores_world_origin_orientation_and_scale():
    n, h, w = 2, 32, 32
    masks = np.zeros((1, n, h, w), bool)
    masks[:, :, 14:23, 12:20] = True
    depth = np.broadcast_to(20 / np.maximum(np.arange(h)[:, None] - 8., 1), masks.shape).copy()
    depth[masks] = 10
    k = np.tile([[20., 0, 16], [0, 20, 8], [0, 0, 1]], (1, n, 1, 1))
    pose = np.tile(np.eye(3, 4), (1, n, 1, 1))
    pose[0, 1, 0, 3] = -2
    first = measure(masks, depth, k, pose)
    gauge = np.array([[0., -1, 0, 7], [1, 0, 0, 3], [0, 0, 1, 10], [0, 0, 0, 1]])
    alternate = pose @ gauge
    alternate[..., 3] *= 4
    second = measure(masks, depth * 4, k, alternate)
    assert first["displacement"][0, 1, 0] > 0
    np.testing.assert_allclose(first["normal"], [0, 1, 0], atol=1e-5)
    np.testing.assert_allclose(first["displacement"], second["displacement"], atol=1e-5)


def test_untracked_player_cannot_be_promoted():
    masks = np.zeros((1, 2, 12, 12), bool)
    with pytest.raises(ValueError, match="absent"):
        measure(masks, np.ones_like(masks, dtype=float), None, None)


def test_controller_calibration_removes_coasting_and_recovers_swapped_axes():
    controls = np.array([STICK[k] for k in ("forward", "left", "back", "right", "center")])
    response = np.array([[1, 0], [0, -1], [-1, 0], [0, 1], [0, 0]])
    points = np.zeros((5, 2, 3))
    points[:, 1, :2] = [3, -4] + response
    camera = np.tile([0., 1.], (5, 2, 1))
    result, confidence = identify_controls(controls, points, camera, np.ones(5, bool), controls == STICK["center"])
    np.testing.assert_allclose(result, response, atol=1e-6)
    assert confidence == pytest.approx(1)


def test_movement_before_a_fall_can_beat_the_longest_outcome():
    state = Reference.start(np.array([0., 1., 0.]))
    track = dict(displacement=np.array([[[0, 0, 0], [0, 0, 3], [0, 7, 12]],
                                        [[0, 0, 0], [0, 0, 1], [0, 0, 2]],
                                        [[0, 0, 0], [0, 0, 30], [0, 0, 40]]]),
                 camera=np.tile(np.eye(3), (3, 3, 1, 1)))
    sticks = np.full(3, STICK["forward"])
    depth = np.zeros((3, 3, 10, 10))
    result = opportunities(track, depth, {"vertical": 1}, state, sticks, [0, 4, 8], np.array([True, True, False]))
    assert result[0]["index"] == 0 and result[0]["tick"] == 4
    assert all(item["index"] != 2 for item in result)
    next_state = state.visit(track, 0, 1)
    np.testing.assert_allclose(next_state.trail[-1], [0, 3, 0])
    assert len(state.trail) == 1


def test_revisiting_already_swept_ground_adds_no_coverage():
    state = Reference.start(np.array([0., 1., 0.]))
    track = dict(displacement=np.array([[[0., 0., 0.], [0., 0., 1.]]]), camera=np.tile(np.eye(3), (1, 2, 1, 1)))
    seen = state.visit(track, 0, 1)
    track["displacement"] *= -1
    options = opportunities(track, np.zeros((1, 2, 2, 2)), {}, seen,
                            np.array([STICK["back"]]), [0, 1], np.ones(1, bool))
    assert not options


def test_contrast_rejects_tied_or_unchanged_views():
    x = torch.eye(3)[:, None, :].expand(3, 3, 3)
    matched, _ = contrast(torch.cat((x, x)), 3, 2)
    assert matched.tolist() == [False, False, True]
    ambiguous, _ = contrast(torch.cat((x[:1], x, x)), 4, 0)
    assert not ambiguous.any()


def test_next_intervention_never_leaks_into_visual_return(tmp_path):
    shape = (12, 1, 8)
    policy = SkillNet(*shape)
    with torch.no_grad():
        policy.read[-1].weight.zero_()
        policy.read[-1].bias[-1] = 1
    parent = dict(shape=shape, weights=policy.state_dict(), goals=["alpha"], stride=1, embeddings=torch.randn(1, 8))
    pack = dict(skills=parent, access=dict(span=2), buttons=["second"])
    frames = np.arange(9*12, dtype=np.uint8).reshape(9, 1, 2, 2, 3)
    actions = np.zeros((9, 1, 3), np.uint8)
    actions[:, 0, 0] = np.arange(9)
    actions[2:5, 0, 2] = 1
    actions[5:] = 240
    np.savez(tmp_path / "experience.npz", frames=frames, actions=actions)
    trial = SimpleNamespace(meta=dict(task="alpha", buttons=["first", "second"], stride=1),
                            gate=np.array([5]), folder=tmp_path, frames=frames[5:8])
    sample, = examples(pack, trial, [0], until_arrival=True)
    assert sample.pads.tolist() == [[2, 1], [3, 1], [4, 1], [STICK["center"], 0]]
    assert sample.done.tolist() == [False, False, False, True]
    torch.testing.assert_close(sample.target, sample.views[-1])
    torch.testing.assert_close(sample.previous[1:], sample.views[:-1])
    trial.gate[0] = -1
    with pytest.raises(ValueError, match="missing"):
        examples(pack, trial, [0])


def test_support_separates_known_starts_from_other_views():
    from scripts.learn_continuations import support_region

    starts = torch.tensor([[1., 0.], [.96, .28]])
    other = torch.tensor([[.28, .96], [-1., 0.]])
    axis, radius = support_region(starts, other)
    assert (1 - starts @ axis <= radius).all()
    assert (1 - other @ axis > radius).all()
    with pytest.raises(ValueError):
        support_region(starts[:1], starts[:1])


def test_registration_is_independent_of_repeated_language_guesses():
    from scripts.traverse import visual_identifier

    used = {"Visual outcome 1", "An earlier name", "Visual outcome 3"}
    new = visual_identifier(used)
    assert new not in used
    assert visual_identifier(used | {new}) != new


def test_intervention_has_an_unmodified_control_and_stops_on_time():
    from scripts.repair_motion import assign

    base = np.tile([STICK["left"], 1, 0], (8, 1)).astype(np.uint8)
    x, groups = assign(base, ["x", "y"], ["x", "y"], 3, 5, np.random.default_rng(4))
    assert np.bincount(groups).tolist() == [5, 5, 5]
    assert (x[:, groups == 0] == base[:, None]).all()
    assert (x[3:] == base[3:, None]).all()
    assert (x[:3, groups == 1, 1] == 0).all()
    assert (x[:3, groups == 2, 2] == 1).all()
