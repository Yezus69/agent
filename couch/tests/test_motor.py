import time

import numpy as np
import pytest
import torch

from couch.adapter.sm64_senses import BUTTONS
from couch.brain.motor import MODE_ID, MotorArm, MotorNet, VisualTargetTracker
from couch.brain.tri_eye import GRID_H, GRID_W


def test_motor_net_forward_and_all_gradients_nonzero():
    B, T, nb = 3, 5, len(BUTTONS)
    net = MotorNet(nb=nb)
    net.fit_pca(torch.randn(128, 768))
    assert bool(net.pca_ready) is True

    z = torch.randn(B, T, net.dino_dim, GRID_H, GRID_W)
    d = torch.randn(B, T, 4, GRID_H, GRID_W)
    tm = torch.randn(B, T, 6, GRID_H, GRID_W)
    sv = torch.randn(B, T, net.s_dim)
    st_gt = torch.randint(0, 41, (B, T))
    bt_gt = torch.randint(0, 2, (B, T, nb)).float()

    out = net.forward_seq(z, d, tm, sv, stick_cond=st_gt)
    assert out["stick_logits"].shape == (B, T, 41)
    assert out["btn_logits"].shape == (B, T, nb)
    assert out["value"].shape == (B, T)
    assert out["arrive_logit"].shape == (B, T)

    loss = (
        torch.nn.functional.cross_entropy(out["stick_logits"].reshape(-1, 41), st_gt.reshape(-1))
        + torch.nn.functional.binary_cross_entropy_with_logits(out["btn_logits"], bt_gt)
        + out["value"].pow(2).mean()
        + out["arrive_logit"].pow(2).mean()
    )
    loss.backward()
    for name, p in net.named_parameters():
        assert p.grad is not None and float(p.grad.abs().sum()) > 0.0, f"zero grad on {name}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for MotorArm RT check")
def test_motor_arm_all_intents_reset_and_rt_latency():
    arm = MotorArm(ckpt=None, buttons=BUTTONS, device="cuda:0", seed=7)
    arm.reset(2)
    f = np.full((2, 240, 320, 3), 70, dtype=np.uint8)
    f[:, 60:180, 40:120] = [180, 60, 40]
    f[:, 80:200, 140:260] = [40, 170, 60]
    arm.warm(f)

    # Test every intent mode cleanly
    for mode, kw in [
        ("goto", {"uv": np.array([[0.3, 0.45], [0.7, 0.4]], np.float32)}),
        ("look", {"param": np.array([1.0, -1.0], np.float32)}),
        ("orbit", {"uv": np.array([[0.4, 0.5], [0.6, 0.5]], np.float32), "param": np.array([1.0, -1.0], np.float32)}),
        ("home", {"goal_frame": f}),
        ("recover", {}),
    ]:
        arm.set_intent(mode, **kw)
        pad = arm.act(f, first=np.array([True, True]))
        assert pad.shape == (2, 1 + len(BUTTONS)) and pad.dtype == np.uint8
        pad2 = arm.act(f, first=np.array([False, False]))
        assert pad2.shape == (2, 1 + len(BUTTONS))

    # Measure B=1 real-time latency (must be well below 100 ms H5 budget)
    arm.reset(1)
    f1 = f[:1]
    arm.set_intent("goto", uv=np.array([[0.35, 0.45]], np.float32))
    arm.act(f1, first=np.array([True]))
    torch.cuda.synchronize()
    times = []
    for _ in range(25):
        t0 = time.perf_counter()
        arm.act(f1, first=np.array([False]))
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    p95 = float(np.percentile(times, 95))
    assert p95 < 20.0, f"MotorArm B=1 p95 latency too high: {p95:.2f} ms"
