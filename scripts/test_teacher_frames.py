import json

import numpy as np
import pytest
import teacher_frames as frames
import teacher_request as request
from PIL import Image


@pytest.fixture
def batch(tmp_path, monkeypatch):
    x = np.zeros((1, 16, 240, 320, 3), dtype=np.uint8)
    x[0, :, :, :, 0] = np.arange(16)[:, None, None]
    x[0, :, 0, 0] = 241
    x[0, :, -1, -1] = 113
    pads = np.zeros((1, 16, len(frames.BUTTONS) + 1), dtype=np.uint8)
    pads[0, 2:4, 1] = 1
    pads[0, 15, 2] = 1
    sent = np.zeros((1, 16, 4), dtype=np.int64)
    monkeypatch.setattr(frames, "_training_batch", lambda p: (x, pads, sent))
    out = tmp_path / "pages"
    frames.prepare(out, [frames.Clip(tmp_path, 0, 2, 14), frames.Clip(tmp_path, 0, 0, 3)])
    return out, x[0]


def test_native_order_and_pad_phase(batch):
    out, x = batch
    files, order, commands = request.packets(out)
    assert order.splitlines() == ["page 00 = A 00..11", "page 01 = A 12..13", "page 02 = B 00..02"]
    assert commands.splitlines() == [
        "Clip A, observations 00..13",
        "00..01 (0,0) A",
        "02..12 (0,0) none",
        "Clip B, observations 00..02",
        "00..01 (0,0) none",
    ]
    for path, start, count in zip(files, (2, 14, 0), (12, 2, 3), strict=True):
        page = np.array(Image.open(path))
        for j in range(count):
            y, left = (j // 4) * 264 + 24, j % 4 * 320
            assert np.array_equal(page[y : y + 240, left : left + 320], x[start + j])


@pytest.mark.parametrize("target", ["0001.png", "manifest.json"])
def test_modified_evidence_blocked_before_call(batch, target):
    out, _ = batch
    with (out / target).open("ab") as f:
        f.write(b" ")
    with pytest.raises(ValueError):
        request.packets(out)


@pytest.mark.parametrize("step,seed", [(2, frames.PRACTICE[0]), (1, frames.PRACTICE[8])])
def test_refuse_sparse_and_reserved_starts(tmp_path, step, seed):
    for name in ("verification", "run"):
        (tmp_path / (name + ".json")).write_text(json.dumps({}))
    np.savez(tmp_path / "actions.npz", start=0, step=step, seeds=[seed])
    with pytest.raises(ValueError):
        frames._training_batch(tmp_path)


@pytest.mark.parametrize("provider", ["sonnet", "helium"])
def test_both_receive_full_question(batch, monkeypatch, provider):
    out, _ = batch

    def ask(folder, prompt, paths):
        assert folder == out / provider and paths == [out / f"{i:04}.png" for i in range(3)]
        assert all(
            term in prompt for term in ("complete task", "did it last?", "manual rules", "sent AFTER", "00..01 (0,0) A")
        )
        return "PAGE 00 A 00..11\nPAGE 01 — Clip A, 12..13\nPAGE 02 B 00..02"

    monkeypatch.setattr(("paid_vision" if provider == "sonnet" else "helium_vision") + ".review", ask)
    assert request.review(
        out, provider, "complete task", "did it last?", "manual rules", activity="uninstructed random probe"
    ).endswith("B 00..02")
    with pytest.raises(ValueError):
        request.review(
            out, provider, "complete task", "new question", "manual rules", activity="uninstructed random probe"
        )


def test_review_without_complete_coverage_is_preserved_for_inspection(batch):
    _, index, _ = request.packets(batch[0])
    with pytest.raises(ValueError, match="coverage"):
        request.check_citations("PAGE 00 A 00..11\nPAGE 02 B 00..02", index)
