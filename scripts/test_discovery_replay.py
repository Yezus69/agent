import numpy as np
import pytest

from scripts import discovery_replay as replay
from scripts.prepare_effects import PRACTICE


def test_repeated_draws_are_evaluation_only(tmp_path, monkeypatch):
    seeds = [PRACTICE[0], PRACTICE[0], *PRACTICE[1:8]]
    monkeypatch.setattr(replay, "verified_frames", lambda directory: (None, seeds))
    out = tmp_path / "bad.pt"
    with pytest.raises(ValueError, match="eight discovery starts"):
        replay.fit(tmp_path, tmp_path, out, "cpu")
    assert not out.exists()


def test_readout_preserves_repeated_policy_draws_and_denominator(tmp_path, monkeypatch):
    import torch

    from couch.brain.discovery import SituationMemory

    features = torch.eye(2).repeat_interleave(3, 0).reshape(2, 3, 2)
    model = tmp_path / "frozen.pt"
    out = tmp_path / "scores.npz"
    m = SituationMemory(torch.eye(2)[:1], torch.eye(2)[1:])
    torch.save(dict(prior=replay.PRIOR, memories=[m.state_dict()]), model)
    monkeypatch.setattr(replay, "verified_frames", lambda directory: (None, [PRACTICE[8]] * 2))
    monkeypatch.setattr(replay, "encode", lambda rgb, device: features)
    replay.score(model, tmp_path, out, "cpu")
    with np.load(out) as data:
        assert data["seeds"].tolist() == [PRACTICE[8]] * 2
        assert data["margins"].shape == (1, 2, 3)
        assert (data["margins"] > 0).sum(-1).tolist() == [[0, 3]]
    with pytest.raises(FileExistsError):
        replay.score(model, tmp_path, out, "cpu")
