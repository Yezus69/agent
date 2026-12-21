import numpy as np
import pytest
import torch
from torch import nn

from scripts.distill_scenes import agreement, distill


def test_unresolved_does_not_default_to_physical_credit():
    a = "00 IPSU B activity\n01 PPPP V view\nDEBRIEF\n00 PPPP V example"
    b = "01 PPSP V view\n00 IPSU N stationary"
    assert agreement([a, b], 2).tolist() == [[1, 0, 2, -1, -1], [0, 0, -1, 0, 1]]
    for answers in ([a], [a, b[16:]], [a, b + "\n" + b]):
        with pytest.raises(ValueError):
            agreement(answers, 2)


def test_training_preserves_shared_features_and_mixed_windows_abstain(tmp_path):
    encoder = nn.Conv2d(3, 3, 1, bias=False).eval()
    nn.init.dirac_(encoder.weight)
    before = encoder.weight.detach().clone()
    clips = torch.eye(3, dtype=torch.uint8)[:, None, None, None, :].repeat(1, 4, 2, 2, 1) * 255
    review = "00 PPPP B\n01 IIII M\n02 SSSS A"
    labels = agreement([review, review], 3)
    rng = torch.get_rng_state()
    reader = distill(encoder, clips, labels)
    rows = list(clips.numpy())
    rows.append(np.stack([rows[1][0], *rows[0][1:]]))
    result = reader.read(rows, [""] * 4)
    assert [r.context for r in result] == ["playable", "interface", "scripted", "uncertain"]
    assert result[1].observed == "interface"
    assert torch.equal(encoder.weight, before) and encoder.weight.grad is None
    path = tmp_path / "student.pt"
    torch.save(reader.state_dict(), path)
    loaded = reader.from_weights(encoder, path)
    assert loaded.read(rows, [""] * 4) == result
    assert loaded.encoder is encoder and torch.equal(rng, torch.get_rng_state())
    other = nn.Conv2d(3, 3, 1, bias=False)
    with pytest.raises(ValueError, match="different visual encoder"):
        reader.from_weights(other, path)
    with pytest.raises(ValueError):
        distill(encoder, clips, labels.fill_(-1))
