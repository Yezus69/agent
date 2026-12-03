import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

from couch.adapter.base import STICK
from couch.brain.jac_servo import (
    GRID_H,
    GRID_W,
    STILL,
    UNIT,
    JacServoArm,
    JacServoNet,
    apply_button_hygiene,
    button_swap_indices,
    loss_jacobian,
    loss_target,
    measure_visual_flow,
    steer_to_cells,
)
from couch.brain.vlm_coach import build_system_prompt, parse_vlm_json
from couch.configs import load as load_cfg
from scripts.train_jac_servo import select_candidates


def test_every_trainable_param_gets_real_finite_nonzero_grad():
    torch.manual_seed(0)
    nb = 8
    net = JacServoNet(n_buttons=nb)
    net.train()
    allowed = torch.tensor([1, 1, 1, 1, 1, 0, 0, 0], dtype=torch.bool)

    u = torch.randn(16, 2)
    flow = torch.randn(16, 2)
    l_jac = loss_jacobian(net, u, flow)
    assert torch.isfinite(l_jac)

    p = torch.randn(8, GRID_H * GRID_W, 768)
    dp = torch.randn(8, GRID_H * GRID_W, 768)
    cls = torch.randn(8, 768)
    tgt_xy = torch.empty(8, 2).uniform_(-0.9, 0.9)
    tgt_f = torch.empty(8).uniform_(-1.0, 1.0)
    tgt_b = torch.randint(0, 2, (8, nb)).float()
    l_tgt, parts = loss_target(net, p, dp, cls, tgt_xy, tgt_f, tgt_b, allowed)
    assert torch.isfinite(l_tgt)
    assert parts["map"] >= -1e-5
    assert all(np.isfinite(v) for v in parts.values())

    (l_jac + l_tgt).backward()

    zero_grad = []
    for name, param in net.named_parameters():
        assert param.requires_grad
        assert param.grad is not None, f"None grad on {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite grad on {name}"
        if float(param.grad.abs().max()) == 0.0:
            zero_grad.append(name)
    assert zero_grad == [], f"Zero-gradient parameters: {zero_grad}"
    w_head_grad = net.head[-1].weight.grad
    assert float(w_head_grad[0].abs().max()) > 0.0
    assert float(w_head_grad[1:6].abs().max()) > 0.0
    assert float(w_head_grad[6:].abs().max()) == 0.0


def test_polar_jacobian_inversion_rotations_and_flips():
    cases = [
        ("identity", np.eye(2, dtype=np.float32), (1.0, 0.0), (1.0, 0.0)),
        ("identity_fwd", np.eye(2, dtype=np.float32), (0.0, 1.0), (0.0, 1.0)),
        ("flip_x", np.array([[-1.0, 0.0], [0.0, 1.0]], np.float32), (1.0, 0.0), (-1.0, 0.0)),
        ("flip_y", np.array([[1.0, 0.0], [0.0, -1.0]], np.float32), (0.0, 1.0), (0.0, -1.0)),
        ("rot90_ccw", np.array([[0.0, -1.0], [1.0, 0.0]], np.float32), (0.0, 1.0), (1.0, 0.0)),
        ("rot90_cw", np.array([[0.0, 1.0], [-1.0, 0.0]], np.float32), (0.0, 1.0), (-1.0, 0.0)),
    ]
    for name, J, v_des, u_exp in cases:
        net = JacServoNet(n_buttons=3)
        with torch.no_grad():
            net.J.copy_(torch.from_numpy(J * 2.5))
        R = net.polar_R().detach().cpu().numpy()
        cells = steer_to_cells(R, np.array([v_des[0]]), np.array([v_des[1]]), gain_x=1.0)
        got = UNIT[cells[0]]
        cos = float(np.dot(got, np.asarray(u_exp, np.float32)))
        assert cos > 0.99, f"{name}: got {got}, expected {u_exp}"

    R = np.eye(2, dtype=np.float32)
    c_btn = steer_to_cells(R, np.array([0.0]), np.array([0.0]), btn_any=np.array([True]))
    c_nobtn = steer_to_cells(R, np.array([0.0]), np.array([0.0]), btn_any=np.array([False]))
    c_turn = steer_to_cells(
        R, np.array([0.0, 0.0]), np.array([0.0, 0.0]), btn_any=np.array([False, False]), fallback_x=np.array([1.0, -1.0])
    )
    assert int(c_btn[0]) == STILL
    assert int(c_nobtn[0]) == STICK["forward"]
    assert int(c_turn[0]) == STICK["right"]
    assert int(c_turn[1]) == STICK["left"]


def test_measure_visual_flow_synthetic_shift_and_depth():
    torch.manual_seed(1)
    p0 = torch.randn(2, GRID_H, GRID_W, 64)
    p1 = torch.zeros_like(p0)
    p1[0, :, :-2] = p0[0, :, 2:]
    p1[0, :, -2:] = torch.randn(GRID_H, 2, 64)
    p1[1, :, 1:] = p0[1, :, :-1]
    p1[1, :, :1] = torch.randn(GRID_H, 1, 64)

    d0 = torch.ones(2, GRID_H, GRID_W)
    d1 = torch.ones(2, GRID_H, GRID_W)
    d1[0] = 1.45
    d1[1] = 0.70

    flow, valid = measure_visual_flow(p0.reshape(2, 300, 64), p1.reshape(2, 300, 64), d0, d1)
    assert valid.all()
    assert abs(float(flow[0, 0]) - 0.10) < 0.015
    assert abs(float(flow[0, 1]) - 0.45) < 0.02
    assert abs(float(flow[1, 0]) - (-0.05)) < 0.015
    assert abs(float(flow[1, 1]) - (-0.30)) < 0.02


def test_button_hygiene_mutual_exclusion_and_rising_edge():
    buttons = ("A", "B", "Z", "C_LEFT", "C_RIGHT", "C_UP", "C_DOWN")
    allowed = np.ones(len(buttons), dtype=bool)
    hold_len = np.zeros((2, len(buttons)), dtype=np.int32)

    probs = np.array(
        [
            [0.9, 0.1, 0.1, 0.8, 0.6, 0.7, 0.9],
            [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1],
        ],
        dtype=np.float32,
    )
    a_seq = []
    for _ in range(6):
        out = apply_button_hygiene(probs, allowed, buttons, hold_len, thr=0.5, max_hold=4)
        assert not (out[0, 3] and out[0, 4])
        assert out[0, 3] == 1 and out[0, 4] == 0
        assert not (out[0, 5] and out[0, 6])
        assert out[0, 5] == 0 and out[0, 6] == 1
        assert (out[1] == 0).all()
        a_seq.append(int(out[0, 0]))
    assert a_seq == [1, 1, 1, 1, 0, 1]
    assert button_swap_indices(buttons) == [(3, 4)]


def test_parse_vlm_json_and_prompt_h6_generality():
    btns = ["A", "B", "Z", "C_LEFT", "C_RIGHT", "C_UP", "C_DOWN"]
    r1 = parse_vlm_json(
        'note {ignored} ```json\n{"s":"enemy ahead","x":1.5,"y":-0.2,"f":1.0,"b":["A","C_LEFT","C_RIGHT","C_UP","C_DOWN","BOGUS"]}\n```',
        btns,
    )
    assert r1["ok"] is True
    assert r1["x"] == 1.0 and r1["y"] == 0.0 and r1["f"] == 1.0
    assert r1["b"] == ["A", "C_LEFT", "C_UP"]

    assert parse_vlm_json("not json at all", btns)["ok"] is False
    assert parse_vlm_json('{"s":"bad","x":NaN,"y":0.5,"f":1.0,"b":[]}', btns)["ok"] is False
    assert parse_vlm_json('{"s":"bad","x":0.5,"y":Infinity,"f":1.0,"b":[]}', btns)["ok"] is False

    # Same builder works purely from yaml with zero game-specific leaks outside cfg["brief"]
    for game in ("sm64", "doom"):
        brief = load_cfg(game)["brief"].strip()
        prompt = build_system_prompt(game)
        assert brief in prompt
        shared_only = prompt.replace(brief, "").lower()
        for leaked in ("castle", "painting", "bridge", "underwater", "mario", "fists", "blank ammo", "gun", "doom", "rocket", "exit door"):
            assert leaked not in shared_only, f"Game-specific term {leaked!r} leaked into shared VLM prompt"


def test_arm_interface_no_vllm_and_missing_ckpt_raises():
    assert "vllm" not in sys.modules
    buttons = ("A", "B", "Z", "C_LEFT", "C_RIGHT")
    allowed = np.array([True, True, False, True, False])

    with pytest.raises(FileNotFoundError):
        JacServoArm(ckpt="/nonexistent/path/to/missing.pt", buttons=buttons, allowed=allowed, device="cpu", seed=0)

    # Save a checkpoint with custom stall_thr and verify load restores it
    net = JacServoNet(n_buttons=len(buttons))
    net.stall_thr.fill_(0.941)
    with tempfile.TemporaryDirectory() as td:
        p_ckpt = Path(td) / "ckpt.pt"
        torch.save({"model": net.state_dict(), "buttons": buttons, "ch": 96}, p_ckpt)
        arm = JacServoArm(ckpt=p_ckpt, buttons=buttons, allowed=allowed, device="cpu", seed=0)
    assert abs(arm.stall_thr - 0.941) < 1e-4

    class StubEyes:
        def __call__(self, frames):
            b = len(frames)
            return torch.randn(b, GRID_H * GRID_W, 768), torch.randn(b, 768)

    arm.eyes = StubEyes()
    arm.eyes_bs = 4
    arm.reset(4)
    frames = np.zeros((4, 240, 320, 3), dtype=np.uint8)
    arm.warm(frames)
    pad = arm.act(frames, np.ones(4, dtype=bool))
    assert pad.shape == (4, 1 + len(buttons))
    assert pad.dtype == np.uint8
    assert (pad[:, 1 + 2] == 0).all()
    assert (pad[:, 1 + 4] == 0).all()
    arm.observe(pad)
    assert "vllm" not in sys.modules


def test_arm_stall_escape_persistent_turn_in_corner():
    buttons = ("A", "B", "Z")
    allowed = np.array([True, True, True])
    arm = JacServoArm(ckpt=None, buttons=buttons, allowed=allowed, device="cpu", seed=0)
    arm.stall_thr = 0.96

    base_p = torch.randn(1, GRID_H * GRID_W, 768)
    base_c = torch.randn(1, 768)
    step_i = [0]

    class StallEyes:
        def __call__(self, frames):
            step_i[0] += 1
            torch.manual_seed(step_i[0])
            noise = 0.14 * torch.randn_like(base_p)
            return base_p + noise, base_c

    arm.eyes = StallEyes()
    arm.eyes_bs = 1
    arm.reset(1)
    frames = np.zeros((1, 240, 320, 3), dtype=np.uint8)
    signs = []
    for t in range(35):
        was_esc = arm.escape_left[0] > 0
        arm.act(frames, np.array([t == 0], dtype=bool))
        if not was_esc and arm.escape_left[0] > 0:
            signs.append(float(arm.escape_sign[0]))
    assert len(signs) >= 2, f"Expected >=2 stall triggers, got {signs}"
    # Consecutive corner stalls within free_ticks < 25 keep turning the SAME direction (no corner ping-pong)
    assert signs[0] == signs[1], f"Consecutive corner stalls flipped sign: {signs}"


def test_select_candidates_deduplicates_stalled_frames():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    stuck_cls = torch.randn(768)
    cands = []
    # 30 near-identical stuck frames with high sim4 + 30 diverse frames
    for _ in range(30):
        cands.append({"cls": stuck_cls + 1e-3 * torch.randn(768), "dp_norm": 0.1, "sim4": 0.99})
    for _ in range(30):
        cands.append({"cls": torch.randn(768), "dp_norm": 1.0, "sim4": 0.85})
    picks = select_candidates(cands, None, 20, rng, stall_thr=0.95)
    assert len(picks) == 20
    n_stuck = sum(1 for i in picks if i < 30)
    # Uniform 15% (3) + deduplicated frontier (1) -> should NOT fill frontier with 4+ identical stuck frames
    assert n_stuck <= 5, f"Too many duplicate stuck frames picked: {n_stuck}/20"
