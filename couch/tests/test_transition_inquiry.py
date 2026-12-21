import pytest
import torch

from couch.brain.transition_inquiry import choose_inquiry, information


def test_more_reliable_evidence_reduces_information():
    n = torch.arange(10)
    scores = information(n, n)
    assert (scores[1:] < scores[:-1]).all()
    assert scores[0].item() == pytest.approx(0.193147, abs=1e-6)


def test_change_request_or_evidence_without_inventing_a_transition():
    v = torch.tensor([[0.0, 1.0, 2.0], [0.0, 2.0, 1.0]])
    pairs = torch.tensor([[0, 1], [1, 2]])
    reach = torch.ones(2, 2)
    z = torch.zeros_like(reach)
    result = choose_inquiry(v, pairs, reach, z, z, z)
    assert result.index.tolist() == [1, 0]
    perm = torch.tensor([1, 2, 0])
    renamed = choose_inquiry(v[:, perm], perm.argsort()[pairs], reach, z, z, z)
    torch.testing.assert_close(renamed.scores, result.scores)
    misses = z.clone()
    misses[0, 1] = 5
    assert choose_inquiry(v, pairs, reach, misses, z, z).index.tolist() == [0, 0]
    assert choose_inquiry(v, pairs, reach, z, z, misses * 10).index.tolist() == [0, 0]
    assert not z.any()


def test_abstain_on_ties_or_unavailable_evidence():
    v = torch.tensor([[0.0, 1.0, 1.0]])
    pairs = torch.tensor([[0, 1], [0, 2]])
    r = torch.ones(1, 2)
    z = torch.zeros_like(r)
    for u, q in [(v, r), (v, z), (torch.ones_like(v), r)]:
        assert choose_inquiry(u, pairs, q, z, z, z).index.item() == -1
    assert choose_inquiry(v, pairs[:0], *[z[:, :0]] * 4).index.item() == -1
    with pytest.raises(ValueError):
        choose_inquiry(v, pairs + 1, r, z, z, z)
