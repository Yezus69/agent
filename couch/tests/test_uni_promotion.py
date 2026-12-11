import numpy as np
import pytest

from couch.brain.uni import UniTrainer
from scripts.falsify_balltoss import PixelScoreBarReader, _draw_bar


def test_only_pixel_scores_promote(tmp_path):
    trainer = object.__new__(UniTrainer)
    trainer.out_dir = tmp_path
    saved = []
    trainer.save_ckpt = saved.append
    with pytest.raises(KeyError, match="px_score"):
        trainer._promote({"score": 999}, 10)
    assert trainer._promote({"score": 999, "px_score": 8}, 10) == 10
    assert not saved
    assert trainer._promote({"px_score": 11}, 10) == 11
    assert saved == [tmp_path / "best.pt"]


@pytest.mark.parametrize("stacked", [False, True])
def test_score_bar_pixels_and_deltas(stacked):
    frames = np.zeros((2, 240, 320, 3), dtype=np.uint8)
    reader = PixelScoreBarReader(2, stacked_hud=stacked)
    for frame, score in zip(frames, [100, 200], strict=True):
        _draw_bar(frame[6:18, 20:300], score, stacked)
    np.testing.assert_array_equal(reader.pixels(frames), [220, 440 if stacked else 280])
    if not stacked:
        np.testing.assert_array_equal(frames[0, 6:18, 20:240], np.full((12, 220, 3), (60, 235, 90)))
    reader(frames, {}, np.ones(2, dtype=bool))
    _draw_bar(frames[1, 6:18, 20:300], 1000, stacked)
    result = reader(frames, {}, np.zeros(2, dtype=bool))
    np.testing.assert_array_equal(result["obj_pos"], [0, 176 if stacked else 0])
