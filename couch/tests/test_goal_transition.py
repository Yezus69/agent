from pathlib import Path

import numpy as np
import pytest
import torch

from couch.agent.goal_transition import apply, fit
from couch.agent.one import NB, STICK


ARCHIVE = Path(__file__).resolve().parents[2] / "runs/lab/Astra/20261117/plan/announcements/transitions"


@pytest.fixture(scope="module")
def real():
    if not (ARCHIVE / "native_assembly.npz").is_file():
        pytest.skip("native controller development recordings are not installed")
    rows = np.load(ARCHIVE / "native_fit_inputs.npz")
    bank = np.load(ARCHIVE / "native_assembly.npz")
    return bank, [rows[k] for k in ("start_gid", "end_gid", "previous_pad", "drawn_pad")], rows["stick_vectors"]


def test_real_draw_fit_and_shuffled_rows(real):
    bank, rows, axes = real
    for prefix in ("", "sham_"):
        fitted = fit(*rows, body=bank["train_body"], stick_vectors=axes, shuffle=bool(prefix), seed=48216)
        for key, result in zip(("edges", "stick", "buttons"), fitted, strict=True):
            torch.testing.assert_close(result, torch.from_numpy(bank[prefix + key]), atol=1e-6, rtol=1e-6)
    assert not np.array_equal(bank["stick"], bank["sham_stick"])
    start, end, before, drawn = rows
    edges, sticks, buttons = fit(start, end, before, drawn, body=np.zeros_like(start), stick_vectors=axes)
    assert (edges.shape, sticks.shape, buttons.shape) == ((0, 2), (0, STICK, STICK), (0, NB, 2, 2))


def test_native_lookup_respects_unknown_current_and_missing_edges():
    read = torch.tensor([[0., 0., .5], [1., 0., 0.], [0., 1., 0.]])
    h = torch.tensor([[0., 0.], [1., 0.], [0., 1.], [1., 0.]])
    gid = torch.tensor([1, 0, 0, 1])
    edges = torch.tensor([[0, 1]])
    stick = torch.arange(STICK * STICK).reshape(1, STICK, STICK).float()
    buttons = torch.zeros(1, NB, 2, 2)
    buttons[0, 0] = torch.tensor([[.3, 1.1], [1.7, -.1]])
    buttons[0, 1] = torch.tensor([[1., 0.], [-1., 3.]])
    previous = torch.zeros(4, NB + 1, dtype=torch.long)
    previous[-1, :2] = torch.tensor([17, 1])
    logits = torch.linspace(-1, 1, 4 * (STICK + NB)).reshape(4, -1)
    changed, recognized = apply(logits, h, previous, gid, read, edges, stick, buttons)
    assert recognized.tolist() == [False, True, False, True]
    assert torch.equal(changed[:3], logits[:3])
    torch.testing.assert_close(changed[3, :STICK], logits[3, :STICK] + stick[0, 17])
    torch.testing.assert_close(changed[3, STICK:] - logits[3, STICK:], torch.tensor([-1.8, -1., 0., 0., 0., 0., 0.]))
    plain, mask = apply(logits, h, previous, 1, read, edges[:0], stick[:0], buttons[:0])
    assert torch.equal(plain, logits) and mask.tolist() == [False, False, True, False]
    with pytest.raises(ValueError):
        apply(logits, h, previous, gid[:, None], read, edges, stick, buttons)
