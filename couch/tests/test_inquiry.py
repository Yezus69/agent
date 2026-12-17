import numpy as np
import torch

from couch.brain.inquiry import Inquiry, distances, reveal, sample
from couch.brain.retry import RetryArm


def test_context_and_final_choices_are_disjoint():
    ids = torch.arange(16).float()
    d = torch.abs(ids[:, None] - ids)
    a, b, c, h, p, q = sample(d[None], ids[None], torch.Generator().manual_seed(1), 32, 2, 6)
    torch.testing.assert_close(torch.cat((h, p, q), 1).sort(1).values, ids.expand(32, -1))
    torch.testing.assert_close(a, (p[:, :, None] - h[:, None, :]).abs())
    torch.testing.assert_close(b, (q[:, :, None] - h[:, None, :]).abs())
    torch.testing.assert_close(c, (p[:, :, None] - q[:, None, :]).abs())


def test_reveal_uses_only_one_additional_observation():
    net = Inquiry()
    a, b, c = torch.rand(4, 6, 2), torch.rand(4, 8, 2), torch.rand(4, 6, 8)
    h, p = torch.rand(4, 2), torch.rand(4, 6)
    choices = reveal(net, a, b, c, h, p)
    for i in range(6):
        known = torch.cat((b, c[:, i, :, None]), -1)
        values = torch.cat((h, p[:, i:i + 1]), -1)
        torch.testing.assert_close(choices[:, i], net.predict(known, values))
    gain = net.probe(a, b, c, h)
    torch.testing.assert_close(gain, net.probe(a.flip(2), b.flip(2), c, h.flip(1)))
    torch.testing.assert_close(gain.flip(1), net.probe(a.flip(1), b.flip(1), c.flip((1, 2)), h))
    assert not net.predict(b, torch.ones_like(h)).any()


def test_intervention_tracks_button_edges_and_preserves_other_controls():
    arm = RetryArm.__new__(RetryArm)
    arm.current = np.array([0, 1, 2])
    arm.cells, arm.button = np.array([3, 21]), 1
    arm.switch = np.array([True, False])
    pads = np.array([[[12, 0, 1], [12, 1, 0], [12, 0, 1]]]*3, dtype=np.uint8)
    expected = pads.copy()
    expected[1, :, 0], expected[2, :, 0] = arm.cells
    expected[1, :, 1] = [1, 0, 1]
    for tick in range(pads.shape[1]):
        arm.intervene(pads[:, tick], arm.current > 0)
    np.testing.assert_array_equal(pads, expected)
    torch.testing.assert_close(distances(torch.tensor(pads)[None]), distances(torch.tensor(expected)[None]))


def test_variant_encoding_handles_initial_button_down():
    from scripts.fit_retry import variations

    base = torch.tensor([[12, 1, 0], [12, 0, 0], [12, 1, 1]], dtype=torch.uint8)
    plans = base.repeat(16, 1, 1)
    plans[1:, :, 0] = torch.arange(15)[:, None]
    plans[8:, :, 1] ^= 1
    info = variations(plans, ["left", "right"])
    assert info["switch"].tolist() == [False] * 7 + [True] * 8
    assert info["button"] == "left"


def test_reject_indistinguishable_context():
    import pytest

    from scripts.fit_retry import context_gate

    x = np.zeros((1, 2, 12, 16, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        context_gate([x], x, 1)


def test_future_trial_scores_do_not_enter_selection():
    from couch.brain.inquiry import train

    ids = torch.arange(16).float()
    d = torch.abs(ids[:, None] - ids)[None]
    net = Inquiry()
    seed = torch.Generator().manual_seed(27)
    y = torch.randn(1, 16, generator=seed)
    train(net, d, y, seed, steps=2, batch=8)
    rng = torch.Generator().manual_seed(32)
    a, b, c, h, p, q = sample(d, ids[None], rng, 1, 2, 6)
    y2 = ids.clone()
    y2[p.long()] = -100
    y2[q.long()] = 100
    a2, b2, c2, h2, _, _ = sample(d, y2[None], rng.manual_seed(32), 1, 2, 6)
    torch.testing.assert_close(net.probe(a, b, c, h), net.probe(a2, b2, c2, h2))
