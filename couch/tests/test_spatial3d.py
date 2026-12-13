"""Unit & invariant tests for Gate 0 SpatialEye3D (H1/H5/H6 strict)."""

from pathlib import Path

import numpy as np
import pytest
import torch

from couch.brain.spatial3d import (
    SpatialEye3D,
    _classify_scene_3d,
    _detect_avatar_3d,
    _estimate_gravity_up_cam,
    _gravity_level_matrix,
    _rel_yaw_pitch_deg,
)


def test_h1_no_telemetry_imports():
    import ast
    src = Path("couch/brain/spatial3d.py").read_text()
    tree = ast.parse(src)
    # Strip docstrings & check identifiers/imports/strings in executable code
    code_lines = [ln.split("#", 1)[0] for ln in src.splitlines()]
    # Check AST names, attributes, and import names (H1 strict: zero telemetry access anywhere in code)
    tokens = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            tokens.add(node.id)
        elif isinstance(node, ast.Attribute):
            tokens.add(node.attr)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                tokens.add(alias.name)
            if isinstance(node, ast.ImportFrom) and node.module:
                tokens.add(node.module)
    for forbidden in ("TELEM2", "telem", "cam_yaw", "face_yaw", "WARP", "SETPOS"):
        assert not any(forbidden in t for t in tokens), f"Forbidden telemetry symbol {forbidden!r} in spatial3d.py"


def test_gravity_level_matrix_is_orthonormal():
    for g in ([0.0, -1.0, 0.0], [0.1, -0.95, 0.28], [-0.2, -0.9, -0.35], [0.0, -0.2, 0.98]):
        g_vec = np.array(g, dtype=np.float64)
        g_vec /= np.linalg.norm(g_vec)
        R = _gravity_level_matrix(g_vec)
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-6)
        # Maps right-handed OpenCV (right, down, fwd) -> orthonormal gravity-up (right, up, fwd): |det| == 1
        assert abs(abs(np.linalg.det(R)) - 1.0) < 1e-6
        # Gravity-up in camera maps exactly to +Y = [0, 1, 0]
        mapped = R @ g_vec
        assert np.allclose(mapped, [0.0, 1.0, 0.0], atol=1e-6)


def test_rel_yaw_pitch_sign_convention():
    # Rotating camera RIGHT by +20 deg around OpenCV +Y (down): R_y(+20) maps cam0 -> cam1?
    # Check: a world point straight ahead [0,0,1] in cam0 moves LEFT (-x) in cam1 when cam turns RIGHT:
    # f1_in_c0 = [sin(20), 0, cos(20)] => R_rel[2,:] = [sin(20), 0, cos(20)]!
    a = np.deg2rad(20.0)
    R_right = np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]])
    yaw, pitch = _rel_yaw_pitch_deg(R_right)
    assert abs(yaw - 20.0) < 1e-4
    assert abs(pitch) < 1e-4

    # Pitching camera UP by +15 deg: f1_in_c0 has y_down = -sin(15)
    b = np.deg2rad(15.0)
    R_up = np.array([[1, 0, 0], [0, np.cos(b), np.sin(b)], [0, -np.sin(b), np.cos(b)]])
    yaw2, pitch2 = _rel_yaw_pitch_deg(R_up)
    assert abs(yaw2) < 1e-4
    assert abs(pitch2 - 15.0) < 1e-4


def test_pure_first_person_zero_avatar_reduction():
    """On a clean 1st-person 3D scene (flat floor + far vertical wall, NO foreground avatar),
    _detect_avatar_3d must cleanly return has_avatar=False, is_first_person=True!"""
    H, W = 240, 320
    # Synthetic corridor: lower half flat floor (z=2..10m, n_up=1.0), upper half vertical wall (z=10m, n_up=0)
    ys = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None]
    xs = np.linspace(-1.0, 1.0, W, dtype=np.float32)[None, :]
    depth = np.where(ys > 0.5, 1.5 / np.maximum(ys - 0.35, 0.15), 10.0).astype(np.float32)
    depth = np.broadcast_to(depth, (H, W)).copy()
    normals_g = np.zeros((H, W, 3), dtype=np.float32)
    normals_g[H // 2 :, :, 1] = 1.0   # flat horizontal floor
    normals_g[: H // 2, :, 2] = -1.0  # vertical wall facing camera
    valid = np.ones((H, W), dtype=bool)
    K_norm = np.array([[0.9, 0.0, 0.5], [0.0, 1.2, 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    pts_c = np.stack([xs * depth / 0.9, (ys - 0.5) * depth / 1.2, depth], axis=-1).astype(np.float32)
    R_lvl = _gravity_level_matrix(np.array([0.0, -1.0, 0.0]))
    pts_g = np.einsum("ij,hwj->hwi", R_lvl, pts_c).astype(np.float32)

    av = _detect_avatar_3d(depth, pts_c, pts_g, normals_g, valid, K_norm, R_lvl)
    assert av["has_avatar"] is False
    assert av["is_first_person"] is True
    assert not av["mask_full"].any()

    # Check scene geometry classification recovers floor + wall + doorway cleanly
    walk, wall, ledge, cliff, door = _classify_scene_3d(depth, pts_g, normals_g, valid, av["mask_full"], -1.5)
    assert walk[H // 2 + 20 :, :].mean() > 0.95
    assert wall[: H // 2 - 5, :].mean() > 0.95


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for SpatialEye3D")
def test_spatial_eye_3d_gpu_streaming_reset_and_1p_identity():
    eye = SpatialEye3D(profile="fast", device="cuda:0", motion_mode="da3")

    # 1. Zero-avatar blank/gradient frames -> algebraic 1st-person reduction (ego_dpos == cam_dtrans)
    eye.reset()
    blank = np.zeros((240, 320, 3), dtype=np.uint8)
    blank[120:, :, 1] = 160  # flat green lower half
    blank[:120, :, 2] = 200  # sky upper half
    st0 = eye.step(blank, time_gpu=True)
    st1 = eye.step(blank, time_gpu=True)
    assert st1.has_avatar is False
    assert st1.is_first_person is True
    assert np.allclose(st1.avatar_pos_cam, 0.0, atol=1e-6)
    assert np.allclose(st1.ego_dpos_grav, st1.cam_dtrans_grav, atol=1e-5)
    assert st1.grid_15x20.shape == (12, 15, 20)
    assert np.isfinite(st1.grid_15x20).all()

    # 2. Real SM64 frames (if dataset present): check 3rd-person avatar detection, reset determinism, and RT speed
    clip_p = Path("runs/lab/G0-3d/20261213/dataset_v2/pure_cam_pan.npz")
    if clip_p.exists():
        frs = np.load(clip_p)["frames"]
        eye.reset()
        a0 = eye.step(frs[0], time_gpu=True)
        a1 = eye.step(frs[1], time_gpu=True)
        eye.reset()
        b0 = eye.step(frs[0], time_gpu=True)
        b1 = eye.step(frs[1], time_gpu=True)
        assert a1.has_avatar is True
        assert a1.walkable_mask.any() and a1.wall_mask.any()
        assert np.allclose(a1.depth_m, b1.depth_m, atol=1e-4)
        assert np.allclose(a1.ego_dpos_grav, b1.ego_dpos_grav, atol=1e-4)
        assert a1.step_ms < 50.0  # fast profile must be << 100ms (10 Hz H5)
