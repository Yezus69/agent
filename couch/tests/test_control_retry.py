import pytest
import torch

from couch.agent.control_retry import best_retry, fit_retry, retry_bias
from couch.agent.one import NB, STICK


def test_untrained_or_uncertain_retry_preserves_native_choices():
    h = torch.zeros(2, 4)
    a = torch.zeros(2, NB + 1, dtype=torch.long)
    a[:, 0] = 12
    a[0, 1] = 1
    assert torch.equal(retry_bias(h, a), torch.zeros(2, STICK + NB))
    width = STICK + NB
    state = dict(projection=torch.zeros(4 + width + 1, 6), weights=torch.zeros(7, width),
                 covariance=torch.zeros(7, width, 7, width), stick_support=torch.zeros(STICK, STICK, dtype=torch.bool),
                 button_support=torch.zeros(NB, 2, 2, dtype=torch.bool), control_support=torch.zeros(STICK, dtype=torch.bool),
                 noise=torch.tensor(1.))
    state["weights"][0, [2, 5, 7]] = 2.
    state["weights"][0, STICK] = -1.
    state["control_support"][12] = True
    state["stick_support"][12, [2, 7]] = True
    state["button_support"][0, 1, 0] = True
    state["covariance"][0, 7, 0, 7] = 2.
    expected = torch.zeros(2, width)
    expected[:, 2] = 2.
    expected[0, STICK] = -1.
    torch.testing.assert_close(retry_bias(h, a, state), expected)
    picked = best_retry(expected, a)
    assert picked[:, 0].tolist() == [2, 2] and torch.equal(picked[:, 1:], a[:, 1:])
    expected[:, 2] = .5
    picked = best_retry(expected, a)
    assert picked[:, 0].tolist() == [12, 2] and picked[:, 1].tolist() == [0, 0]
    assert torch.equal(best_retry(torch.zeros_like(expected), a), a)
    expected[:, 2] = 2.
    half = {k: (v.half() if v.is_floating_point() else v) for k, v in state.items()}
    torch.testing.assert_close(retry_bias(h[None].half(), a[None], half), expected[None].half())
    a[1, 0] = 5
    assert not retry_bias(h, a, state)[1].any()


def test_empty_and_unverified_receipts_cannot_activate_retry():
    h = torch.zeros(0, 4)
    pad = torch.zeros(0, NB + 1, dtype=torch.long)
    group = torch.empty(0, dtype=torch.long)
    empty, report = fit_retry(h, pad, pad, group.float(), group.float(), group)
    assert empty == {} and report["assigned"] == 0 and not report["armed"]
    h = torch.zeros(1, 4)
    pad = torch.zeros(1, NB + 1, dtype=torch.long)
    group = torch.tensor([4])
    bad = torch.tensor([float("nan")])
    empty, report = fit_retry(h, pad, pad, bad, bad, group, randomized=torch.tensor([False]))
    assert not empty and report["assigned"] == 0
    with pytest.raises(ValueError, match="finite"):
        fit_retry(h, pad, pad, bad, bad, group, randomized=torch.tensor([True]))
    with pytest.raises(ValueError, match="randomized"):
        fit_retry(h, pad, pad, bad, bad, group, randomized=torch.tensor([1]))
