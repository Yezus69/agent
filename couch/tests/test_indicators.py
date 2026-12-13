import numpy as np
import torch

from couch.brain.indicators import Indicators, changes, strength, tokens
from scripts.discover_indicators import fixed_patches, temporal_order


def test_color_tokens_preserve_orientation_and_ignore_low_bits():
    x = torch.zeros((1, 2, 2, 3), dtype=torch.uint8)
    x[0, 1, 0, 0] = 16
    x[0, 0, 1, 0] = 32
    assert int(tokens(x).item()) == (1 << 24) + (2 << 12)
    assert torch.equal(tokens(x), tokens(x + 6))
    assert not torch.equal(tokens(x), tokens(x.transpose(1, 2)))


def test_event_at_first_visible_position_not_at_end_of_animation():
    x = torch.zeros((5, 1, 9, 8, 3), dtype=torch.uint8)
    for t, y in enumerate((5, 4, 3, 2), 1):
        x[t, 0, y:y+2, 2:4, 0] = 240
    signature = tokens(x[-1])[0, 2, 2]
    meter = dict(coords=torch.tensor([[2, 2]]), signature=signature[None],
                 offsets=torch.tensor([[i, 0] for i in range(4)]), role="health", threshold=.5,
                 centers=torch.tensor([1.]), order=torch.tensor([0]), change="appears")
    value, at = strength(tokens(x[:, 0]), meter)
    assert value.tolist() == [0, 1, 1, 1, 1]
    assert at[1:].tolist() == [3, 2, 1, 0]
    reader = Indicators(dict(size=(9, 8, 3), markers=[meter]), "cpu")
    assert reader.read(x.numpy())[1].flatten().tolist() == [True, False, False, False]
    start = np.zeros((5, 1), bool)
    start[1] = True
    assert not reader.read(x.numpy(), start)[1].any()


def test_order_is_learned_from_transitions_even_with_scrambled_symbol_ids():
    seq = np.array([[2], [1], [1], [3], [3], [0]] * 4)
    seq = np.tile(seq[:6], (1, 8))
    rank = temporal_order(seq, np.ones_like(seq, bool), 4, np.array([1., 0., -1., 0.]))
    assert rank.tolist() == [3, 1, 0, 2]
    assert temporal_order(seq, np.zeros_like(seq, bool), 4, np.zeros(4)) is None


def test_meter_reports_further_losses_without_retriggering_on_a_recovery():
    config = dict(role="health", centers=torch.tensor([.6, .8, 1.]), order=torch.tensor([0, 2, 1]),
                  change="appears", threshold=.5)
    curve = torch.tensor([0., .8, 1., .6, 1., 0.])
    assert changes(curve, config).tolist() == [True, True, True, False, False]


def test_discovery_recovers_a_fixed_marking_without_its_location():
    rng = np.random.default_rng(52)
    frames = rng.integers(256, size=(200, 24, 32, 3), dtype=np.uint8)
    frames[:, 10:15, 5:13] = frames[0, 10:15, 5:13]
    active, boxes = fixed_patches(frames)
    assert active[10:14, 5:12].all()
    assert len(boxes) == 1
