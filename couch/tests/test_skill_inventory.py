import pytest
import torch

from couch.brain.skill_inventory import SkillInventory


def transitions(repeats=1):
    x = torch.tensor([[0.0, 1.0]] * 3 + [[0.0, -1.0]] * 3).repeat(repeats, 1)
    delta = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.0, 0.0], [-1.0, 0.0], [1.0, 0.0], [0.0, 0.0]]).repeat(repeats, 1)
    return x, (x + delta)[:, None].expand(-1, 3, -1), torch.arange(3).repeat(repeats * 2)


def test_discover_without_teacher_and_reuse_at_new_starts():
    inventory = SkillInventory.fit(*transitions(10), n_actions=4, n_skills=2)
    x, y, a = transitions(2)
    x = x + 0.1
    y = y + 0.1
    codes = inventory.assign(x, y)
    right, left, none = codes[:3].tolist()
    assert none == 0 and len({right, left, none}) == 3
    assert codes[3:6].tolist() == [left, right, none]
    p, prior, support = inventory.evidence(x)
    assert p.shape == (12, 4, 3)
    torch.testing.assert_close(p.sum(-1), torch.ones(12, 4))
    assert p[:, 0].argmax(1).tolist() == [right] * 3 + [left] * 3 + [right] * 3 + [left] * 3
    assert inventory.attempts.tolist() == [20, 20, 20, 0]
    assert inventory.events[2, 0] == 20
    assert support[0].tolist() == [10, 10, 10, 0]
    torch.testing.assert_close(p[:, 3], prior)
    result = inventory.evaluate(x, y, a)
    assert result["brier"] < result["state_only_brier"]
    assert result["brier"] < result["action_only_brier"]
    assert result["preferred_hits"] == result["preferred_attempts"] == [0, 4, 4]
    assert result["expected_hits_other_actions"] == [0.0, 0.0, 0.0]


def test_no_credit_for_transient_or_opposing_changes():
    inventory = SkillInventory.fit(*transitions(4), n_actions=3, n_skills=2)
    x, y, _ = transitions()
    y = y.clone()
    y[0, -1] = x[0]
    y[1, 0] = x[1]
    y[3, 1] = 2 * x[3] - y[3, 1]
    assert inventory.assign(x, y).tolist()[:4] == [0] * 4
    # No observed effect, even when there are more slots than data.
    x, y, a = transitions()
    same = x[:, None].expand(-1, 3, -1)
    no_effect = SkillInventory.fit(x, same, a, n_actions=3)
    assert no_effect.centers.count_nonzero() == 0
    assert (no_effect.predict(x)[:, :, 0] == 1).all()


def test_held_out_reversal_and_unobserved_alternatives():
    inventory = SkillInventory.fit(*transitions(10), n_actions=3, n_skills=2)
    x, y, a = transitions()
    counts = inventory.counts.clone()
    wrong = inventory.evaluate(x, y, torch.tensor([1, 0, 2, 1, 0, 2]))
    assert wrong["brier"] > wrong["state_only_brier"]
    assert sum(wrong["preferred_hits"]) == 0
    assert sum(wrong["expected_hits_other_actions"]) > 0
    unmatched = inventory.evaluate(x[:1], y[:1], a[:1])
    assert sum(unmatched["preferred_attempts"]) == 0
    torch.testing.assert_close(inventory.counts, counts)


def test_rare_success_and_uncontrollable_change_are_not_competence():
    x = torch.zeros(21, 2)
    y = torch.zeros(21, 3, 2)
    y[-1, :, 0] = 1
    a = torch.zeros(21, dtype=torch.long)
    a[-1] = 1
    inventory = SkillInventory.fit(x, y, a, n_actions=3, n_skills=2)
    p, prior, support = inventory.evidence(x[:1])
    assert support[0].tolist() == [20, 1, 0]
    assert prior[0, 1] < p[0, 1, 1] < 0.5
    assert p[0, 2, 1] == prior[0, 1]
    everyone = y[-1:].expand(len(x), -1, -1)
    spontaneous = SkillInventory.fit(x, everyone, a, n_actions=3, n_skills=2)
    result = spontaneous.evaluate(x, everyone, a)
    assert sum(result["preferred_attempts"]) == 0


def test_checkpoint_contains_no_trajectory(tmp_path):
    inventory = SkillInventory.fit(*transitions(42), n_actions=4, n_skills=2)
    assert set(inventory.state_dict()) == {"centers", "contexts", "counts"}
    path = tmp_path / "inventory.pt"
    inventory.save(path)
    with pytest.raises(FileExistsError):
        inventory.save(path)
    restored = SkillInventory.load(path)
    x, _, _ = transitions()
    torch.testing.assert_close(inventory.predict(x), restored.predict(x))


def test_rejects_invalid_windows():
    x, y, a = transitions()
    for before, after, actions in (
        (x, y[:, :1], a),
        (x, y, a[:, None]),
        (x, y, -a),
        (x, y, a.float()),
        (x * torch.nan, y, a),
    ):
        with pytest.raises(ValueError):
            SkillInventory.fit(before, after, actions, n_actions=3, n_skills=2)
