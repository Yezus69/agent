import numpy as np
import pytest
import torch

from couch.adapter.base import STICK
from couch.brain.skills import SkillNet
from scripts.learn_skills import arrival_labels
from scripts.skill_geometry import agreement, bracket, refine
from scripts.skill_trials import UNCHANGED, measure_response, request_button, response_test


def test_only_the_final_contiguous_still_is_merged():
    views = torch.tensor([[1], [2], [1], [1], [1]])
    assert arrival_labels(views, 2).tolist() == [False, False, True, True, True]


def test_embedded_target_needs_no_recording_at_runtime():
    net = SkillNet(12, 3, width=8)
    views, before = torch.randn(7, 12), torch.randn(7, 12)
    targets = torch.randn(2, 12)
    rows = torch.arange(7) % 2
    train = net(views, before, targets, rows)
    deploy = net(views, before, net.view(targets)[rows])
    torch.testing.assert_close(train, deploy)


def test_subsequent_commands_are_matched_across_interventions():
    rng = np.random.default_rng(29)
    buttons = ["a", "b"]
    bank, groups = request_button(buttons, "b", 4, 7, rng)
    assert (bank[:, groups[0], 0] == UNCHANGED).all()
    assert (bank[:, groups[1], 2].sum(0) == 1).all()
    stimuli, order = response_test(bank[:, groups[2, 0]], 4, rng)
    assert (stimuli[:-8, order[1], 0] == UNCHANGED).all()
    assert (stimuli[-8:, :, 1:] == 0).all()
    for row in order.reshape(-1, 6):
        np.testing.assert_array_equal(stimuli[-8:, row], stimuli[-8:, order[0, 0]])


def test_control_signal_ignores_common_change_and_requires_repeatability():
    views = np.zeros((4, 24, 1, 1, 3), np.uint8)
    order = np.arange(24).reshape(2, 2, 6)
    views[-1, order[0]] = 250
    assert measure_response(views, 1, 1, order)["p"] == 1
    for replicate in order[0]:
        views[-1, replicate] = np.eye(3, dtype=np.uint8)[np.arange(6) % 3, None, None] * 200
    score = measure_response(views, 1, 1, order)
    assert score["effect"] > 0 and score["p"] <= .05
    views[-1, order[0, 1]] = 0
    assert measure_response(views, 1, 1, order)["p"] == 1


def test_reflection_requires_overlapping_grounded_views():
    left = {"target": [50, 90, 150, 170]}
    right = {"target": [850, 90, 950, 170]}
    box, center = agreement([left, right], (200, 300, 3))
    np.testing.assert_allclose(box, [15, 18, 45, 34])
    assert center == 150
    assert agreement([left, left], (200, 300, 3)) is None


def test_bracketing_uses_opposite_sides_not_lost_objects():
    x = np.zeros((6, 3, 4), np.float32)
    x[:, :, 0] = [80, 120, 160]
    x[:, :, 2] = [2, 1, 20]
    x[:, :, 3] = [16, 16, 1]
    probes = np.zeros((5, 3, 2), np.uint8)
    probes[:, :, 0] = [STICK["forward"], STICK["left"], STICK["right"]]
    model = bracket(probes, x, 100, span=1)
    assert model["correction"] == STICK["left"]
    moves = refine(model, ["b"], "b", np.random.default_rng(8), 4)
    assert ((moves[:, :, 0] == STICK["left"]).sum(0) == 2).all()
    assert bracket(probes, x, 200, span=1) is None


def test_unconfirmed_arms_count_no_evidence():
    pytest.importorskip("scipy")
    from scripts.acquire import advantage

    assert advantage([True]*7, [None]*7) == 1
    assert advantage([True]*7, [False]*7) == 1/128
