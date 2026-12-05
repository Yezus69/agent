import numpy as np
import pytest
import torch

from couch.brain.tri_eye import GRID_H, GRID_W, TriEye


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for TriEye")
def test_tri_eye_shapes_reset_and_motion_sensitivity():
    eye = TriEye(device="cuda:0", batch_size=2, use_vjepa=True, use_cudagraph=True)
    f0 = np.full((2, 240, 320, 3), 60, dtype=np.uint8)
    f0[:, 40:180, 30:110] = [210, 40, 40]
    f0[:, 50:190, 150:230] = [40, 200, 70]
    f0[:, 30:150, 240:300] = [50, 80, 220]
    o0 = eye.step(f0, first=np.array([True, True]))

    assert o0["p"].shape == (2, GRID_H * GRID_W, 768)
    assert o0["dp"].shape == (2, GRID_H * GRID_W, 768)
    assert o0["cls"].shape == (2, 768)
    assert o0["depth_map"].shape == (2, 4, GRID_H, GRID_W)
    assert o0["vj_grid"].shape == (2, 1024, 8, 8)
    assert o0["vj_pool"].shape == (2, 1024)
    assert float(o0["dp"].abs().max()) == 0.0
    assert bool(o0["is_fade"].any()) is False

    # Body 0 stays completely static (stalled), Body 1 moves sharply
    f1 = f0.copy()
    f1[1] = np.roll(f0[1], shift=24, axis=1)
    for _ in range(4):
        o = eye.step(f1, first=np.array([False, False]))
        f1[1] = np.roll(f1[1], shift=24, axis=1)

    assert o["sim4"][0] > 0.98
    assert o["sim4"][1] < o["sim4"][0] - 0.05
    assert o["vj_dyn"][1] > o["vj_dyn"][0]

    # Black & solid-white fade detection vs bright-white high-contrast menu screen
    black = np.zeros_like(f0)
    ob = eye.step(black, first=np.array([False, False]))
    assert bool(ob["is_fade"].all()) is True

    white_fade = np.full_like(f0, 250)
    ow = eye.step(white_fade, first=np.array([False, False]))
    assert bool(ow["is_fade"].all()) is True

    white_menu = np.full_like(f0, 252)
    white_menu[:, 80:160, 110:210] = [60, 40, 20]  # bright white background with dark emblem/text (lum > 235, std > 25)
    om = eye.step(white_menu, first=np.array([False, False]))
    assert bool(om["is_fade"].any()) is False

    # Reset zeroes dp and sim4 for the reset body only
    orst = eye.step(f0, first=np.array([True, False]))
    assert float(orst["dp"][0].abs().max()) == 0.0
    assert float(orst["dp"][1].abs().max()) > 0.0
    assert orst["sim4"][0] == 0.0
