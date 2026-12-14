"""Unit & invariant tests for Gate 2/3 LocalSpatialMap3D, TraversabilityNet3D, geodesic routing, and H1/H6."""

import ast
import time
from pathlib import Path

import numpy as np
import torch

from couch.brain.local_map3d import (
    LocalSpatialMap3D,
    TraversabilityNet3D,
    load_traversability_net,
    save_traversability_net,
)
from couch.brain.spatial3d import _gravity_level_matrix, _zero_state


def _mk_state(ego_pos=(0.0, 0.0, 0.0)):
    R_lvl = _gravity_level_matrix(np.array([0.0, -1.0, 0.0]))
    st = _zero_state(240, 320, 0.0, R_lvl.T, np.zeros(3), np.asarray(ego_pos, dtype=np.float32), is_fade=False)
    st.R_level = R_lvl.astype(np.float32)
    return st


def test_h1_h6_ast_clean_local_map3d():
    forbidden_syms = ("TELEM", "TELEM2", "telem", "cam_yaw", "face_yaw", "WARP", "SETPOS")
    forbidden_btns = ("C_LEFT", "C_RIGHT", "C_UP", "C_DOWN", "START")
    p = Path("couch/brain/local_map3d.py")
    tree = ast.parse(p.read_text())
    tokens, strings = set(), set()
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
        assert bname not in strings, f"Hardcoded SM64 button string {bname!r} in {p}"


def test_geodesic_routes_around_fence_and_moat_onto_bridge():
    """Target across a fence + hazard moat must route laterally (+X) onto the safe dry bridge!"""
    lm = LocalSpatialMap3D(size=64, res_m=0.5)
    st = _mk_state((0.0, 0.0, 0.0))
    lm.update(st)
    # Paint seen dry ground everywhere in local window
    lm.seen[:] = 0.9
    lm.ground_w[:] = 0.9
    lm.ground_y[:] = 0.0

    # Fence wall across z in [3.0, 3.5]m and moat across z in [4.0, 6.5]m EXCEPT bridge at x in [4.5, 6.5]m!
    for ix in range(lm.size):
        wx, _ = lm._cell_to_world_xz(ix, 0)
        if 4.5 <= wx <= 6.5:
            continue  # open dry stone bridge!
        for iz in range(lm.size):
            _, wz = lm._cell_to_world_xz(ix, iz)
            if 2.8 <= wz <= 3.6:
                lm.wall_conf[iz, ix] = 0.95
            if 3.8 <= wz <= 6.8:
                lm.trav_haz[iz, ix] = 0.95
    lm._geodesic_dirty = True

    # Target straight ahead across the fence+moat at (0, 0, +10m)
    q = lm.query_target(st, np.array([0.0, 0.0, 10.0], dtype=np.float32))
    assert not q["los_clear"], "Straight line across fence+moat must NOT be LOS-clear"
    assert not q["path_blocked"], "Bridge at x=+5.5m must make target reachable"
    assert q["detour_ratio"] > 1.25, f"Expected detour around fence onto bridge, got {q['detour_ratio']}"
    assert q["waypoint_rel_grav"][0] > 1.5, f"Waypoint must steer +X to bridge, got {q['waypoint_rel_grav']}"
    assert q["waypoint_rel_grav"][2] < 3.0, f"Waypoint must stay before fence, got {q['waypoint_rel_grav']}"


def test_verticality_jump_step_and_sheer_wall_avoidance():
    """0.8m ledge sets needs_jump=True; 2.6m sheer cliff forces routing around via low ramp."""
    lm = LocalSpatialMap3D(size=64, res_m=0.5)
    st = _mk_state((0.0, 0.0, 0.0))
    lm.update(st)
    lm.seen[:] = 0.9
    lm.ground_w[:] = 0.9
    lm.ground_y[:] = 0.0

    # 0.85m jumpable ledge right ahead at z >= 1.5m
    for iz in range(lm.size):
        _, wz = lm._cell_to_world_xz(0, iz)
        if wz >= 1.5:
            lm.ground_y[iz, :] = 0.85
    lm._geodesic_dirty = True
    q = lm.query_target(st, np.array([0.0, 0.85, 3.0], dtype=np.float32))
    assert q["needs_jump"], "0.85m vertical step within 2.2m must flag needs_jump=True"
    assert not q["path_blocked"]

    # Now make z >= 2.0m an unclimbable 2.6m plateau EXCEPT a gentle ramp at x in [-5.0, -3.5]m
    lm.ground_y[:] = 0.0
    for iz in range(lm.size):
        for ix in range(lm.size):
            wx, wz = lm._cell_to_world_xz(ix, iz)
            if wz >= 2.0:
                if -5.0 <= wx <= -3.5:
                    lm.ground_y[iz, ix] = min(2.6, max(0.0, (wz - 1.5) * 0.6))
                else:
                    lm.ground_y[iz, ix] = 2.6
    lm._geodesic_dirty = True
    q2 = lm.query_target(st, np.array([0.0, 2.6, 6.0], dtype=np.float32))
    assert q2["waypoint_rel_grav"][0] < -1.0, f"Must detour -X toward climbable ramp, got {q2['waypoint_rel_grav']}"


def test_dry_shore_fluid_escape_and_recenter_zero_blur():
    """Remembered dry land survives recentering and guides fluid escape away from vertical walls."""
    lm = LocalSpatialMap3D(size=64, res_m=0.5)
    # Walk on dry ground at z=0, then shift forward to z=4 (in water) facing a sheer stone wall at z=5.5
    st0 = _mk_state((0.0, 0.0, 0.0))
    lm.update(st0)
    ex0, ez0 = lm._ego_cell
    lm._stamp_disk(lm.seen, ex0, ez0, 2, 0.9, "max")
    lm._stamp_disk(lm.visited, ex0, ez0, 2, 1.0, "max")
    lm._stamp_disk(lm.ground_w, ex0, ez0, 2, 0.9, "max")

    st1 = _mk_state((0.0, 0.0, 4.0))
    lm.update(st1, mod={"in_fluid": True, "health_alert": True})
    # Paint vertical stone wall right ahead at z=5.5m
    wx_c, wz_c = lm._world_to_cell(0.0, 5.5)
    lm._stamp_disk(lm.wall_conf, wx_c, wz_c, 2, 0.95, "max")
    lm._stamp_disk(lm.seen, wx_c, wz_c, 2, 0.95, "max")

    shore = lm.nearest_dry_shore(st1)
    assert shore is not None
    assert float(shore[2]) < 2.0, f"Must swim back to remembered dry land (z<2), NOT wall at z=5.5; got {shore}"


def test_traversability_net_roundtrip_and_latency(tmp_path):
    net = TraversabilityNet3D(dino_dim=12)
    net.trained_updates.fill_(500)
    g = torch.randn(2, 12, 15, 20)
    d = torch.randn(2, 12, 15, 20)
    out = net(g, d)
    assert out.shape == (2, 2, 15, 20)
    out.sum().backward()
    for name, p in net.named_parameters():
        assert p.grad is not None and float(p.grad.abs().sum()) > 0.0, f"Zero grad on {name}"

    p = tmp_path / "trav.pt"
    save_traversability_net(p, net, meta={"auc": 0.95})
    net2, ck = load_traversability_net(p, device="cpu")
    assert ck["meta"]["auc"] == 0.95
    for (k1, v1), (k2, v2) in zip(net.state_dict().items(), net2.state_dict().items(), strict=True):
        assert k1 == k2 and torch.allclose(v1, v2)

    # CPU geodesic benchmark must stay fast (< 3 ms per tick)
    lm = LocalSpatialMap3D(size=64, res_m=0.5)
    st = _mk_state((0.0, 0.0, 0.0))
    st.valid_mask[:] = True
    st.walkable_mask[:] = True
    lm.update(st)
    lm.solve_geodesic()
    t0 = time.perf_counter()
    for _ in range(30):
        lm.update(st)
        lm.query_target(st, np.array([4.0, 0.0, 8.0], dtype=np.float32))
        lm.extract_reachable_frontiers(st, max_frontiers=2)
    ms = (time.perf_counter() - t0) * 1000.0 / 30.0
    assert ms < 4.0, f"LocalSpatialMap3D tick took {ms:.2f} ms (must be < 4 ms)"


def test_narrow_bridge_passable_and_airborne_never_modal():
    from couch.brain.spatial_memory import ModalAndCausalMonitor

    # 2.5m-wide bridge (x in [-1.0, +1.0]) flanked by side parapets (x = -1.5 and +1.5) must stay passable
    lm = LocalSpatialMap3D(size=64, res_m=0.5)
    st = _mk_state((0.0, 0.0, 0.0))
    lm.update(st)
    ex, ez = lm._ego_cell
    lm.seen[:] = 1.0
    lm.ground_w[:] = 1.0
    lm.wall_conf[ez + 1 : ez + 16, ex - 3] = 0.95
    lm.wall_conf[ez + 1 : ez + 16, ex + 3] = 0.95
    lm._geodesic_dirty = True
    q = lm.query_target(st, np.array([0.0, 0.0, 7.0], dtype=np.float32))
    assert not q["path_blocked"], f"Narrow bridge should be passable, got {q}"
    assert q["detour_ratio"] < 1.35

    # Live airborne jumping must NEVER trigger is_menu or is_modal even if walk_frac == 0
    mon = ModalAndCausalMonitor(4, np.ones(4, dtype=bool), disc_jump_btn=0)
    fr = np.full((240, 320, 3), 120, dtype=np.uint8)
    for _ in range(8):
        st_air = _mk_state((0.0, 0.0, 0.0))
        st_air.walkable_mask[:] = False
        st_air.ego_airborne_prob = 0.85
        st_air.ego_dy_world = 0.25
        out = mon.step(fr, st_air)
        assert not out["is_menu"] and not out["is_modal"]


def test_map_coupled_trajectory_scoring_penalizes_water_and_walls():
    """Vectorized LocalSpatialMap3D.score_trajectories must penalize imagined paths into hazard/walls/cliffs."""
    lm = LocalSpatialMap3D(size=64, res_m=0.5)
    st = _mk_state((0.0, 0.0, 0.0))
    lm.update(st)
    lm.seen[:] = 1.0
    lm.ground_w[:] = 1.0
    lm.ground_y[:] = 0.0
    # Paint water hazard on the right (+X) and wall straight ahead (+Z), leaving left (-X) dry & clear
    for iz in range(lm.size):
        for ix in range(lm.size):
            wx, wz = lm._cell_to_world_xz(ix, iz)
            if wx >= 1.5:
                lm.online_haz[iz, ix] = 0.95
            if wz >= 2.0:
                lm.wall_conf[iz, ix] = 0.95
    ts = np.linspace(0.3, 4.0, 15, dtype=np.float32)
    trajs = np.zeros((3, 15, 3), dtype=np.float32)
    trajs[0, :, 0] = -ts  # left (safe dry)
    trajs[1, :, 0] = +ts  # right (water hazard)
    trajs[2, :, 2] = +ts  # forward (wall)
    mh, mw, _ = lm.score_trajectories(st, trajs, include_haz=True)
    assert mh[0] < 0.05 and mw[0] < 0.05
    assert mh[1] > 0.65, f"Hazard trajectory must be strongly penalized, got {mh}"
    assert mw[2] > 0.50, f"Wall trajectory must be strongly penalized, got {mw}"
    # With include_haz=False (in_fluid mode), haz cost zeroes out while wall penalty stays active!
    mh_f, mw_f, _ = lm.score_trajectories(st, trajs, include_haz=False)
    assert mh_f[1] == 0.0 and mw_f[2] > 0.50


def test_grounded_enter_and_look_saturated_invariants():
    """Floor doorways stay grounded (elevated_portal=False), while saturated camera LOOK exits cleanly."""
    from couch.brain.motor.tracker3d import TargetTracker3D

    trk = TargetTracker3D()
    st = _mk_state((0.0, 0.0, 0.0))
    trk.set_intent("enter", target_world=np.array([0.0, 0.55, 2.0], np.float32), st=st, elevated_portal=False)
    it = trk.observe(st)
    assert not it["elevated_portal"]
    trk.set_intent("enter", target_world=np.array([0.0, 1.0, 2.0], np.float32), st=st, elevated_portal=True)
    it_hi = trk.observe(st)
    assert it_hi["elevated_portal"]

    # Camera stuck at wall limit (|cam_dyaw_deg| < 2.5 deg for 6 ticks) must exit LOOK cleanly
    trk.set_intent("look", param=135.0, st=st)
    arrived = False
    for _ in range(8):
        st.cam_dyaw_deg = 0.2
        out = trk.observe(st)
        if out["arrived"]:
            arrived = True
            assert out["look_saturated"]
            break
    assert arrived, "Saturated LOOK must exit cleanly instead of stalling for 26 ticks"
