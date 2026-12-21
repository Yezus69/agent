import pytest
import torch

from couch.brain.discovery import (
    SituationMemory,
    bracket_change,
    discover_predecessors,
    discoveries,
    recognition,
    recurring_change,
)


def test_change_is_recurrent_across_time_and_absent_from_history():
    bank = torch.eye(5)[:2]
    new = torch.eye(5)[2]
    x = bank[0].expand(3, 16, -1).clone()
    x[0, 8:] = new
    x[1, 8:] = bank[1]
    x[2, 8] = torch.eye(5)[3]
    t, w, gain = recurring_change(x, bank)
    assert (t[0], w[0]) == (8, 8)
    assert (gain > 0).tolist() == [True, False, False]
    (model,) = SituationMemory.fit(x, bank)
    assert set(model.state_dict()) == {"archive", "witnesses"}
    test = new + torch.eye(5)[4] / 2
    assert model(torch.stack([test, test * 3, bank[0]])).sign().tolist() == [1, 1, -1]
    assert torch.equal(model(x), recognition(x, model.witnesses, model.archive))
    assert torch.equal(model(x.flip(0)), model(x).flip(0))


def test_no_change_between_episodes_or_static_archive():
    bank = torch.eye(3)
    x = bank[:, None, :].expand(-1, 11, -1)
    assert not list(SituationMemory.fit(x, bank))
    assert not discoveries(x, bank)[2].any()
    with pytest.raises(ValueError):
        discoveries(x[:, :2], bank)
    with pytest.raises(ValueError):
        discoveries(x, bank[:0])
    with pytest.raises(ValueError):
        discoveries(x, torch.full_like(bank, torch.nan))


def test_never_copy_commands_or_source_references():
    x = torch.eye(2).repeat_interleave(4, 0).unsqueeze(0)
    bank = torch.eye(2)[:1]
    (memory,) = SituationMemory.fit(x, bank)
    x.zero_()
    bank.zero_()
    assert torch.allclose(memory(torch.eye(2)), torch.tensor([-1.0, 1.0]))


def test_gap_proposes_an_observation_pair_without_attributing_an_action():
    before, after, interruption = torch.eye(3)
    x = torch.stack([before] * 7 + [interruption] * 2 + [after] * 7)[None]
    visible = torch.ones((1, 16), dtype=torch.bool)
    visible[:, 7:9] = False
    assert list(discover_predecessors(x, before[None], visible)) == [(0, 6, 9)]
    visible[:, :9] = False
    assert not list(discover_predecessors(x, before[None], visible))


def test_no_boundary_without_evidence_in_both_directions():
    ok = torch.ones(5, dtype=torch.bool)
    for m in [torch.zeros(5), torch.ones(5), -torch.ones(5), torch.tensor([1.0, 1.0, 1.0, -1.0, -1.0])]:
        assert bracket_change(m, ok) is None
    # An early noisy match should not preempt the subsequent sustained transition.
    assert bracket_change(torch.tensor([-1.0, 0.2, -1.0, 0.7, 0.8]), ok) == (2, 3)
    with pytest.raises(ValueError):
        bracket_change(torch.ones(5), ok.float())
