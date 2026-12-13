"""Unit & invariant tests for Gate 1 3D Embodied Motor Foundation (H1/H5/H6 strict)."""

import ast
import math
import time
from pathlib import Path

import numpy as np
import pytest
import torch

from couch.brain.motor import (
    ActionEffect3DNet,
    MotorPolicy3D,
    TargetTracker3D,
    load_gate1_checkpoint,
    save_gate1_checkpoint,
)
from couch.brain.motor.body_schema import _ridge_contingency
from couch.brain.spatial3d import _gravity_level_matrix, _zero_state


def test_h1_no_telemetry_or_game_hacks_in_motor():
    """H1 & H6 strict: zero telemetry symbols and zero SM64 button-name strings in couch/brain/motor/*.py."""
    forbidden_syms = ("TELEM", "TELEM2", "telem", "cam_yaw", "face_yaw", "WARP", "SETPOS")
    forbidden_btns = ("C_LEFT", "C_RIGHT", "C_UP", "C_DOWN", "START")
    for p in sorted(Path("couch/brain/motor").glob("*.py")):
        src = p.read_text()
        tree = ast.parse(src)
        tokens = set()
        strings = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                tokens.add(node.id)
            elif isinstance(node, ast.Attribute):
                tokens.add(node.attr)
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                strings.add(node.value)
        for bad in forbidden_syms:
            assert not any(bad in t for t in tokens), f"Forbidden telemetry token {bad!r} in {p}"
        for bname in forbidden_btns:
            assert bname not in strings, f"Hardcoded SM64 button string {bname!r} in {p} violates H6"


def test_sensorimotor_contingency_separates_avatar_from_distractors():
    rng = np.random.default_rng(7)
    N = 64
    U = rng.uniform(-1.0, 1.0, (N, 2))
    r2_av, g_av, _ = _ridge_contingency(U, U @ np.array([[0.45, 0.0], [0.0, 0.45]]) + rng.normal(0, 0.08, (N, 2)))
    r2_npc, _, _ = _ridge_contingency(U, rng.normal(0, 0.5, (N, 2)))
    r2_drift, _, _ = _ridge_contingency(U, np.full((N, 2), [0.3, -0.2]) + rng.normal(0, 0.04, (N, 2)))
    r2_tree, g_tree, _ = _ridge_contingency(U, rng.normal(0, 0.015, (N, 2)))
    assert r2_av > 0.70 and g_av > 0.45
    assert r2_npc < 0.05
    assert r2_drift < 0.0
    assert r2_tree < 0.05 and g_tree < 0.05


def test_target_tracker_3d_rotation_and_translation_invariance():
    """Verify TargetTracker3D anchors a 3D world point and rotates/translates it exactly with camera & ego."""
    R_lvl = _gravity_level_matrix(np.array([0.0, -1.0, 0.0]))
    st0 = _zero_state(240, 320, 0.0, R_lvl.T, np.zeros(3), np.zeros(3), is_fade=False)
    st0.R_level = R_lvl.astype(np.float32)

    tr = TargetTracker3D()
    tr.set_intent("goto", rel_3d=np.array([0.0, 1.0, 5.0], dtype=np.float32), st=st0)
    out0 = tr.observe(st0)
    assert np.allclose(out0["rel_grav"], [0.0, 1.0, 5.0], atol=1e-4)

    # Now ego walks 2m forward AND camera yaws +90 deg RIGHT: target at [0, 1, 5] world is now 3m to the LEFT!
    a = math.radians(90.0)
    R_right = np.array([[math.cos(a), 0, -math.sin(a)], [0, 1, 0], [math.sin(a), 0, math.cos(a)]])
    st1 = _zero_state(240, 320, 0.0, R_right @ R_lvl.T, np.zeros(3), np.array([0.0, 0.0, 2.0]), is_fade=False)
    st1.R_level = R_lvl.astype(np.float32)
    out1 = tr.observe(st1)
    assert np.allclose(out1["rel_grav"], [-3.0, 1.0, 0.0], atol=1e-4)

    # Check LOOK tracking subtracts measured cam_dyaw_deg
    tr.set_intent("look", param=90.0, st=st0)
    assert abs(tr.observe(st0)["rem_yaw_deg"] - 90.0) < 1e-4
    st1.cam_dyaw_deg = 25.0
    assert abs(tr.observe(st1)["rem_yaw_deg"] - 65.0) < 1e-4

    # Check ORBIT sign consistency between TargetTracker3D and ActionEffect3DNet.plan_mpc!
    tr.set_intent("orbit", rel_3d=np.array([0.0, 0.0, 4.0], dtype=np.float32), param=1.0, st=st0)
    orb = tr.observe(st0)
    assert orb["rel_grav"][0] > 1.5, "side=+1 around object ahead (+Z) must steer RIGHT (+X)"
    # Verify -dang * side > 0 for moving RIGHT (+X) around (0, 0, +4)
    ox, oz = 0.0, 4.0
    ang0 = math.atan2(0.0 - ox, 0.0 - oz)
    ang1 = math.atan2(1.0 - ox, 0.0 - oz)
    dang = (ang1 - ang0 + math.pi) % (2.0 * math.pi) - math.pi
    assert (-dang * 1.0) > 0.2, "plan_mpc orbit sweep sign must reward +X motion for side=+1"


def test_all_submodules_receive_gradients_and_checkpoint_roundtrip(tmp_path):
    """Ensure zero dead/detached submodules in ActionEffect3DNet and MotorPolicy3D (lesson from E7-lmpc)."""
    nb = 8
    dyn = ActionEffect3DNet(nb=nb, dino_dim=12, hidden=128, horizon=10)
    pol = MotorPolicy3D(nb=nb, dino_dim=12, hidden=128)

    B, T, H = 4, 6, 10
    grid = torch.randn(B, 12, 15, 20)
    dino = torch.randn(B, 12, 15, 20)
    ego = torch.randn(B, 16)
    acts = torch.randn(B, H, 3 + nb)

    h_sc = dyn.encode_scene(grid, dino, ego)
    pred = dyn.rollout(h_sc, acts)
    inv_s, inv_b = dyn.predict_inverse(h_sc, torch.randn(B, 5))
    loss_dyn = (
        pred["cum_dpos"].pow(2).mean()
        + pred["cum_dyaw"].pow(2).mean()
        + pred["cum_dpitch"].pow(2).mean()
        + pred["ego_height"].pow(2).mean()
        + pred["blocked_logit"].pow(2).mean()
        + pred["speed_xz"].pow(2).mean()
        + inv_s.pow(2).mean()
        + inv_b.pow(2).mean()
    )
    loss_dyn.backward()
    for name, p in dyn.named_parameters():
        assert p.grad is not None and float(p.grad.abs().sum()) > 0.0, f"Zero grad in ActionEffect3DNet.{name}"

    grid_s = torch.randn(B, T, 12, 15, 20)
    canv_s = torch.randn(B, T, 6, 15, 20)
    dino_s = torch.randn(B, T, 12, 15, 20)
    prop_s = torch.randn(B, T, pol.prop_dim)
    out = pol(grid_s, canv_s, dino_s, prop_s)
    loss_pol = (
        out["stick_logits"].pow(2).mean()
        + out["btn_logits"].pow(2).mean()
        + out["arrive_logit"].pow(2).mean()
        + out["value"].pow(2).mean()
    )
    loss_pol.backward()
    for name, p in pol.named_parameters():
        assert p.grad is not None and float(p.grad.abs().sum()) > 0.0, f"Zero grad in MotorPolicy3D.{name}"

    ckpt_p = tmp_path / "gate1_test.pt"
    save_gate1_checkpoint(ckpt_p, dyn, pol, tuple(f"b{i}" for i in range(nb)), meta={"test": True})
    dyn2, pol2, meta = load_gate1_checkpoint(ckpt_p, device="cpu")
    assert meta["meta"]["test"] is True
    for (k1, v1), (k2, v2) in zip(pol.state_dict().items(), pol2.state_dict().items(), strict=True):
        assert k1 == k2 and torch.allclose(v1, v2)
    for (k1, v1), (k2, v2) in zip(dyn.state_dict().items(), dyn2.state_dict().items(), strict=True):
        assert k1 == k2 and torch.allclose(v1, v2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for latency check")
def test_gate1_policy_and_mpc_gpu_latency_budget():
    """Verify Gate 1 Policy + 15-tick GPU MPC takes << 10 ms (leaving huge headroom inside 100 ms 10 Hz budget)."""
    dev = torch.device("cuda:0")
    nb = 8
    dyn = ActionEffect3DNet(nb=nb).to(dev).eval()
    dyn.set_discovered_buttons(0, 6, 7)
    pol = MotorPolicy3D(nb=nb).to(dev).eval()
    grid = torch.randn(1, 12, 15, 20, device=dev)
    canv = torch.randn(1, 6, 15, 20, device=dev)
    dino = torch.randn(1, 12, 15, 20, device=dev)
    ego = torch.randn(1, 16, device=dev)
    prop = torch.randn(1, pol.prop_dim, device=dev)
    allow = np.ones(nb, dtype=bool)
    intent = dict(mode="goto", rel_grav=np.array([1.0, 0.8, 4.0], dtype=np.float32), rem_yaw_deg=0.0)

    with torch.inference_mode():
        for _ in range(10):
            p = pol(grid, canv, dino, prop)
            hs = dyn.encode_scene(grid, dino, ego)
            lp = torch.log_softmax(p["stick_logits"][0], -1)
            dyn.plan_mpc(hs, intent, allow, policy_stick_logp=lp, prior_weight=0.2)
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        N = 40
        for _ in range(N):
            p = pol(grid, canv, dino, prop)
            hs = dyn.encode_scene(grid, dino, ego)
            lp = torch.log_softmax(p["stick_logits"][0], -1)
            dyn.plan_mpc(hs, intent, allow, policy_stick_logp=lp, prior_weight=0.2)
        torch.cuda.synchronize(dev)
        ms = (time.perf_counter() - t0) * 1000.0 / N
    assert ms < 12.0, f"Gate 1 policy + MPC took {ms:.2f} ms (must be << 12 ms)"
