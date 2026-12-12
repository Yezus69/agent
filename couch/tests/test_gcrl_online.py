"""Unit tests for SpatialGoalValueNet, Asymmetric-Mask PPO grads, and OnlineGoalArm."""

from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from couch.brain.gcrl_online import OnlineGoalArm, SpatialGoalValueNet


CKPT = Path("/home/yezus/agent/runs/lab/G1-gcrl/20261212/gcbc_r3/best_nocfg.pt")


def test_load_and_grads():
    dev = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
    data = torch.load(CKPT, map_location="cpu", weights_only=True)
    cfg = data["gcrl"]
    net = SpatialGoalValueNet(cfg["patch_dim"], len(data["buttons"]), hidden=cfg["hidden"]).to(dev)
    net.load_base_weights(cfg["weights"])
    net.train()

    b, t = 8, 8
    p_seq = F.normalize(torch.randn(b, t, 300, cfg["patch_dim"], device=dev), dim=-1)
    d_seq = torch.randn(b, t, 3, 15, 20, device=dev)
    dd_seq = torch.randn(b, t, 1, 15, 20, device=dev)
    c_seq = F.normalize(torch.randn(b, t, 768, device=dev), dim=-1)
    gp = F.normalize(torch.randn(b, 300, cfg["patch_dim"], device=dev), dim=-1)
    gd = torch.randn(b, 3, 15, 20, device=dev)
    gc = F.normalize(torch.randn(b, 768, device=dev), dim=-1)

    z = net.encode_seq(p_seq, d_seq, dd_seq, c_seq)[:, -1]
    psi = net.encode_goal(gp, gd, gc)
    s_log, b_log, v_log, _ = net.act_and_value(z, p_seq[:, -1], d_seq[:, -1], dd_seq[:, -1], gp, gd, psi)

    r_t = torch.tensor([1, 0, 1, 0, 1, 0, 0, 0], dtype=torch.float32, device=dev)
    l_v = F.binary_cross_entropy_with_logits(v_log, r_t)
    adv = (r_t - torch.sigmoid(v_log.detach()))
    stick = torch.randint(0, 41, (b,), device=dev)
    btns = torch.zeros(b, len(data["buttons"]), device=dev)
    btns[0, 0] = 1.0
    btns[1, 1] = 1.0

    lps = F.log_softmax(s_log / 0.7, dim=-1).gather(1, stick.unsqueeze(1)).squeeze(1)
    lpb = -F.binary_cross_entropy_with_logits(b_log, btns, reduction="none")
    mask_b = (btns > 0.5) | (adv.unsqueeze(1) > 0)
    loss = l_v - (lps * adv).mean() - (lpb * adv.unsqueeze(1))[mask_b].mean()
    loss.backward()

    # Every actor + trunk + goal + v_head param (except unused q_head/stick_emb/btn_enc/log_scale/q_bias) must have grad
    unused_q = ("q_head.", "stick_emb.", "btn_enc.", "log_scale", "q_bias")
    zero_grads = [
        name for name, p in net.named_parameters()
        if p.requires_grad and not name.startswith(unused_q) and (p.grad is None or p.grad.abs().sum().item() == 0.0)
    ]
    assert not zero_grads, f"Zero-grad params: {zero_grads}"
    print("test_load_and_grads PASSED (0 zero-grad actor/v params)")


def test_online_arm_warm_and_act():
    dev = "cuda:1" if torch.cuda.is_available() else "cpu"
    buttons = ("A", "B", "Z", "C_LEFT", "C_RIGHT", "C_DOWN", "R", "START")
    arm = OnlineGoalArm(str(CKPT), buttons, [True] * len(buttons), dev, seed=42)
    arm.set_task("Read the Sign")
    frames = np.zeros((4, 240, 320, 3), dtype=np.uint8)
    arm.warm(frames)
    arm.reset(4)
    out = arm.act(frames, np.ones(4, dtype=bool))
    assert out.shape == (4, 1 + len(buttons))
    assert arm.motion_ready.shape == (4,)
    print("test_online_arm_warm_and_act PASSED")


if __name__ == "__main__":
    test_load_and_grads()
    test_online_arm_warm_and_act()
