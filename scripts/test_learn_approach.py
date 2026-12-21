import pytest
import torch

from couch.brain.approach import object_query
from scripts.learn_approach import parse, train


def test_alignment_and_abstention():
    points, outcomes = parse("TRACE A 159 119 1 +1 ? 0 -1 -3\nTRACE B -1 -1 ? 0 2 0 0 0", 2)
    assert torch.isnan(points[1]).all() and torch.isnan(outcomes[0, 2])
    assert outcomes[1, 2] == 2 and outcomes[0, -1] == -3
    for fields in (
        "TRACE B 10 20 2 1 0 ? 2 0",
        "TRACE A 321 0 ? ? ? ? ? ?",
        "TRACE A 45 5 ? ? 1",
        "TRACE A 1 2 -4 -1 -1 0 0 0",
    ):
        with pytest.raises(ValueError):
            parse(fields, 1)


def test_reflection_depth_and_reversing_evidence():
    patches = torch.tensor([[[[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]]]]).repeat(1, 6, 1, 1, 1)
    disp = torch.ones(1, 6, 3)
    points = torch.tensor([[-2 / 3, 0.0]])
    vectors = torch.tensor([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    ids = torch.tensor([[0, 1, 0, 1, 0, 1]])
    scores = torch.tensor([[2.0, -1.0, 2.0, -1.0, 2.0, -1.0]])

    def fit(y):
        return train(patches, disp, ids, vectors, points, y)

    learned = fit(scores)
    value, xyz, _ = learned(patches[0], disp[0])
    mirror, other, _ = learned(patches[0].flip(2), disp[0])
    opposite, _, _ = fit(-scores)(patches[0], disp[0])
    assert (value[:, 0] > value[:, 1]).all()
    torch.testing.assert_close(mirror, value[:, [1, 0, 2]])
    torch.testing.assert_close(opposite, -value)
    torch.testing.assert_close(xyz[:, 0], -other[:, 0])
    disp[:, :, 0] = 2.0
    near = learned.locate(patches[0], disp[0])[0]
    assert (near[:, 2] < xyz[:, 2]).all()
    with pytest.raises(ValueError):
        object_query(patches[:, 0], torch.full_like(points, torch.nan))
    with pytest.raises(ValueError):
        fit(torch.zeros_like(scores))


def test_update_is_active_only_and_uses_alignment():
    patches = torch.tensor([[[[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]]]]).repeat(1, 6, 1, 1, 1)
    depth = torch.ones(1, 6, 3)
    points = torch.tensor([[-2 / 3, 0.0]])
    vectors = torch.tensor([[-1.0, 0.0], [1.0, 0.0]])
    actions = torch.tensor([[0, 1, 0, 1, 0, 1]])
    y = torch.tensor([[1.0, -2.0, 2.0, -1.0, 1.0, -2.0]])
    model = train(patches, depth, actions, vectors, points, y)
    scores = torch.zeros(6, 2)
    active = torch.arange(6) < 3
    new, _, _ = model.adjust(scores, patches[0], depth[0], active)
    assert torch.equal(new[3:], scores[3:]) and (new[:3, 0] > new[:3, 1]).all()
    with pytest.raises(ValueError):
        train(patches, depth, actions + 2, vectors, points, y)
    with pytest.raises(ValueError):
        train(patches, depth, actions, vectors, points, y[:, :3])


def test_invalid_depth_has_no_leverage_on_bearing():
    from couch.brain.approach import Approach

    model = Approach(torch.tensor([1.0, 0.0]), torch.eye(2))
    patches = torch.tensor([[[[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]]]])
    for missing in (float("inf"), float("nan"), 0.0, -2.0):
        depth = torch.tensor([[1.0, 1.0, missing]])
        xyz, mass = model.locate(patches, depth)
        torch.testing.assert_close(xyz, torch.tensor([[-1 / 3, 0.0, 1.0]]))
        assert 0 < mass < 1
        xyz, mass = model.locate(patches, depth.fill_(missing))
        assert torch.equal(xyz, torch.zeros_like(xyz)) and mass.item() == 0
