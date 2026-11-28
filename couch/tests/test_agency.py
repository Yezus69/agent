"""Unit, contract, and adversarial falsifier tests for Breakthrough C Part 1 (`couch/agent/agency.py`).

Tests enforce:
- H1: Static AST + runtime zero-telemetry guarantees (zero telemetry symbols anywhere in `agency.py`).
- H5: Real-time GPU latency `< 1.0 ms` for `N=24` bodies with `max_diff == 0.0` CUDA Graph parity on
      both `cuda:0` and non-zero `cuda:1`.
- H6: Dynamic `(stick_n, n_buttons, still_cell)` controllers (SM64 41x9, Doom 41x8, custom 17x4, 9x0)
      and arbitrary `(H, W)` DINOv3 patch grid resolutions; zero hardcoded HUD coords or button names.
- Adversarial falsifiers: exact 2D-FFT pan recovery & translational derotation separation,
  self-calibrated static-HUD downweighting, static-obstacle vs open-motion & deliberate-STILL/dark-reset
  separation, localized dynamic-entity bearing & slot-surprise falsifiers, and self-supervised gradient flow.
"""

from __future__ import annotations

import ast
import time
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from couch.agent.agency import (
    AgencyConfig,
    AgencyOutput,
    AgencyState,
    CausalAgency,
    CausalAgencyRTGraph,
    build_stick_lut,
)

REPO = Path(__file__).resolve().parents[2]
AGENCY_SRC = REPO / "couch" / "agent" / "agency.py"


# ---------------------------------------------------------------------------
# 1. H1 / H6 Static AST Audit (Zero Telemetry & Zero Game-Specific Constants)
# ---------------------------------------------------------------------------


def test_h1_h6_static_ast_audit_agency():
    """AST audit: `couch/agent/agency.py` must NEVER reference telemetry or game-specific button names."""
    src = AGENCY_SRC.read_text()
    tree = ast.parse(src)

    forbidden_names = {
        "telem",
        "TELEM",
        "KING_POS",
        "game_variables",
        "is_player_dead",
        "foes",
        "pos0",
        "pos16",
        "vel",
        "level_id",
        "course_id",
        "star_count",
    }
    forbidden_literals = {
        "START",
        "C_LEFT",
        "C_RIGHT",
        "C_UP",
        "C_DOWN",
        "ATTACK",
        "USE",
        "SPEED",
        "sm64",
        "vizdoom",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in forbidden_names:
            pytest.fail(f"Forbidden telemetry symbol `{node.id}` in agency.py (H1 violation)")
        if isinstance(node, ast.Attribute) and node.attr in forbidden_names:
            pytest.fail(f"Forbidden telemetry attribute `.{node.attr}` in agency.py (H1 violation)")
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in forbidden_literals:
            pytest.fail(f"Forbidden game-specific literal `{node.value}` in agency.py (H6 violation)")


# ---------------------------------------------------------------------------
# 2. H6 Dynamic Controllers & Arbitrary Patch Grid Resolutions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "stick_n,n_buttons,still_cell,grid_hw",
    [
        (41, 9, 12, (15, 20)),  # SM64
        (41, 8, 12, (15, 20)),  # ViZDoom
        (17, 4, 8, (12, 16)),   # Custom game & resolution
        (9, 0, 0, (8, 8)),      # Stick-only game & small grid
    ],
)
def test_h6_dynamic_controller_and_resolution_invariance(stick_n, n_buttons, still_cell, grid_hw):
    torch.manual_seed(0)
    H, W = grid_hw
    N, M, D, K = 4, 16, 128, 64
    agency = CausalAgency(stick_n=stick_n, n_buttons=n_buttons, still_cell=still_cell, grid_hw=(15, 20)).eval()
    assert agency.stick_lut.shape == (stick_n, 3)
    assert float(agency.stick_lut[still_cell, 2]) == 0.0

    # Test both full (tok + attn + wm_surp) AND slot-only (tok=None) paths across streaming ticks
    for use_tok in (True, False):
        st = AgencyState.zeros(N, M, D)
        for t in range(4):
            tokens = torch.randn(N, M, D)
            coords = torch.randn(N, M, 2).tanh()
            spread = torch.rand(N, M, 2) * 0.3
            pad = torch.zeros(N, 1 + n_buttons, dtype=torch.uint8)
            pad[:, 0] = (still_cell + 1) % stick_n
            tok = torch.randint(-64, 64, (N, H, W, K), dtype=torch.int8) if use_tok else None
            attn = F.softmax(torch.randn(N, M, H * W), dim=-1) if use_tok else None
            wm = torch.rand(N) * 0.3 if use_tok else None
            out, st = agency.step(
                st, tokens, coords, spread, pad,
                tok=tok, attn=attn, wm_surp=wm,
                lit=torch.ones(N, dtype=torch.bool),
                first=torch.full((N,), t == 0, dtype=torch.bool),
            )
            assert isinstance(out, AgencyOutput)
            assert out.obstacle_score.shape == (N,) and torch.isfinite(out.obstacle_score).all()
            assert ((out.obstacle_score >= 0.0) & (out.obstacle_score <= 1.0)).all()
            assert out.dynamic_entity_score.shape == (N,) and ((out.dynamic_entity_score >= 0.0) & (out.dynamic_entity_score <= 1.0)).all()
            assert out.entity_u_bearing.shape == (N,) and ((out.entity_u_bearing >= -1.0) & (out.entity_u_bearing <= 1.0)).all()
            assert out.blocked_dir.shape == (N, 2) and (out.blocked_dir.norm(dim=-1) <= 1.0 + 1e-5).all()
            assert out.slot_interaction_surprise.shape == (N, M)
            assert out.slot_flow.shape == (N, M)
            assert out.ego_pan.shape == (N, 2)


# ---------------------------------------------------------------------------
# 3. Exact 2D-FFT Pan Registration, Derotation & Self-Calibrated HUD Mask Falsifier
# ---------------------------------------------------------------------------


def test_fft_pan_registration_exact_shift_derotation_and_hud_mask():
    """Falsifiers:
    (a) Pure global camera pan `(du=+3, dv=-1)` is recovered accurately by 2D-FFT cross-correlation
        with near-zero derotated translational flow `l2_trans`;
    (b) True interior structural translation produces high `l2_trans` (>5x turning-only);
    (c) Frozen static HUD rows are automatically downweighted by `calibrate_from_unlabeled` with zero
        hardcoded row indices."""
    torch.manual_seed(42)
    N, H, W, K = 4, 15, 20, 64
    agency = CausalAgency(stick_n=41, n_buttons=8, still_cell=12, grid_hw=(H, W)).eval()

    # Build rich non-repeating random visual canvas larger than (H, W) so exact integer shift is clean
    canvas = torch.randn(N, H + 8, W + 12, K)
    f_prev = canvas[:, 4 : 4 + H, 6 : 6 + W, :]
    # Pure pan by (du=+3, dv=-1): pixel (y, x) in f_prev moves to (y + dv, x + du) in f_turn,
    # so f_turn(y, x) = canvas(4 + y - dv, 6 + x - du) = canvas(5 + y, 3 + x)
    du_true, dv_true = 3, -1
    f_turn = canvas[:, 4 - dv_true : 4 - dv_true + H, 6 - du_true : 6 - du_true + W, :]
    # Structural translational / parallax change (unexplained by any global rigid pan!)
    f_trans = f_turn + 0.9 * torch.randn_like(f_turn)

    fl_turn = agency._compute_patch_flow(f_prev, f_turn)
    fl_trans = agency._compute_patch_flow(f_prev, f_trans)

    assert (fl_turn["pan_u"] - du_true).abs().max().item() < 0.15, f"pan_u mismatch: {fl_turn['pan_u']}"
    assert (fl_turn["pan_v"] - dv_true).abs().max().item() < 0.15, f"pan_v mismatch: {fl_turn['pan_v']}"
    assert float(fl_turn["l2_trans"].mean()) < 0.05, f"Pure pan leaked into l2_trans: {fl_turn['l2_trans']}"
    assert float(fl_trans["l2_trans"].mean()) > 5.0 * float(fl_turn["l2_trans"].mean())

    # Self-calibrated static HUD falsifier (rows 13..14 frozen, rows 0..12 actively changing; zero hardcoded coords!)
    B_cal, T_cal = 6, 16
    tok_seq = torch.randn(B_cal, T_cal, H, W, K)
    static_hud = torch.randn(1, 1, 2, W, K)
    tok_seq[:, :, 13:15, :, :] = static_hud.expand(B_cal, T_cal, 2, W, K)
    pad_seq = torch.zeros(B_cal, T_cal, 9, dtype=torch.uint8)
    pad_seq[..., 0] = torch.randint(0, 41, (B_cal, T_cal))
    stats = agency.calibrate_from_unlabeled(tok_seq, pad_seq)
    assert stats["valid_transitions"] == float(B_cal * (T_cal - 1))
    hud_w = agency.hud_w_buf[0]  # [H, W]
    assert float(hud_w[13:15].mean()) < 0.15, f"Frozen HUD rows not auto-downweighted: {hud_w[13:15].mean():.3f}"
    assert float(hud_w[:13].mean()) > 0.70, f"Active world rows wrongly suppressed: {hud_w[:13].mean():.3f}"


# ---------------------------------------------------------------------------
# 4. Static-Obstacle vs Open-Motion, Deliberate STILL & Discontinuity Falsifier
# ---------------------------------------------------------------------------


def test_static_obstacle_vs_open_motion_still_and_discontinuity_falsifiers():
    """Falsifiers:
    - Body 0 pushing stick into static wall (stalled frames & slots) -> high `obstacle_score > 0.75`,
      accurate `blocked_dir`, `blocked_streak >= 4`;
    - Body 1 pushing stick in open motion -> low `obstacle_score < 0.35`, `blocked_streak == 0`;
    - Body 2 deliberately STILL (same static frames, `stick == still_cell`) -> EXACT `obstacle_score == 0.0`;
    - Body 3 dark fade / restart / paused -> EXACT `obstacle_score == 0.0` & `has_dynamic_entity == False`."""
    torch.manual_seed(7)
    H, W, K = 15, 20, 64
    N, M, D = 4, 16, 128
    agency = CausalAgency(stick_n=41, n_buttons=9, still_cell=12, grid_hw=(H, W)).eval()

    # Calibrate on unlabeled freely-moving frames (both pan + translational change, zero telemetry!)
    B_cal, T_cal = 6, 12
    cal_tok = torch.randn(B_cal, T_cal, H, W, K)
    cal_pad = torch.zeros(B_cal, T_cal, 10, dtype=torch.uint8)
    # Pick a full-deflection forward stick cell dynamically from stick_lut
    lut = build_stick_lut(41, 12)
    push_cell = int((lut[:, 1] * lut[:, 2]).argmax().item())
    assert float(lut[push_cell, 2]) > 0.5
    cal_pad[..., 0] = push_cell
    cal_st = torch.randn(B_cal, T_cal, M, D)
    cal_sc = torch.randn(B_cal, T_cal, M, 2).tanh() * 0.5
    agency.calibrate_from_unlabeled(cal_tok, cal_pad, slot_tokens_seq=cal_st, slot_coords_seq=cal_sc)

    # Set calibrated flow stats cleanly (testing both patch-flow mode and pure slot-only mode)
    for use_tok in (True, False):
        st = AgencyState.zeros(N, M, D)
        wall_tok = torch.randn(1, H, W, K)
        wall_st = torch.randn(1, M, D)
        wall_sc = torch.zeros(1, M, 2)
        wall_sp = torch.full((1, M, 2), 0.15)
        last_out = None
        for t in range(14):
            tokens = torch.randn(N, M, D)
            coords = torch.randn(N, M, 2).tanh() * 0.5
            spread = torch.full((N, M, 2), 0.15)
            tok = torch.randn(N, H, W, K) if use_tok else None
            # Body 0 (wall-stuck), Body 2 (deliberate STILL), Body 3 (dark/paused): frozen visuals & slots!
            for bi in (0, 2, 3):
                tokens[bi] = wall_st[0]
                coords[bi] = wall_sc[0]
                spread[bi] = wall_sp[0]
                if tok is not None:
                    tok[bi] = wall_tok[0]
            pad = torch.zeros(N, 10, dtype=torch.uint8)
            pad[0, 0] = push_cell  # pushing wall
            pad[1, 0] = push_cell  # pushing open
            pad[2, 0] = 12         # deliberate STILL
            pad[3, 0] = push_cell  # dark/paused
            lit = torch.tensor([True, True, True, t < 6], dtype=torch.bool)
            first = torch.full((N,), t == 0, dtype=torch.bool)
            paused = torch.tensor([False, False, False, t >= 10], dtype=torch.bool)
            last_out, st = agency.step(
                st, tokens, coords, spread, pad, tok=tok, lit=lit, first=first, paused=paused,
            )

        assert last_out is not None
        assert float(last_out.obstacle_score[0]) > 0.75, f"Wall-stuck body missed (use_tok={use_tok}): {last_out.obstacle_score[0]:.3f}"
        assert float(last_out.obstacle_score[1]) < 0.35, f"Open-motion body false-flagged (use_tok={use_tok}): {last_out.obstacle_score[1]:.3f}"
        assert float(last_out.obstacle_score[2]) == 0.0, "Deliberate STILL must NEVER flag obstacle_score > 0!"
        assert float(last_out.obstacle_z[2]) == 0.0
        assert float(last_out.obstacle_score[3]) == 0.0, "Unlit/paused body must NEVER flag obstacle_score > 0!"
        assert int(st.blocked_streak[0]) >= 4 and int(st.blocked_streak[1]) == 0
        # blocked_dir of stuck body must match pushed stick unit direction
        expected_dir = lut[push_cell, :2]
        assert torch.allclose(last_out.blocked_dir[0], expected_dir, atol=1e-5)
        assert torch.allclose(last_out.blocked_dir[2], torch.zeros(2), atol=1e-6)


# ---------------------------------------------------------------------------
# 5. Dynamic Interactive-Entity & Screen-Bearing Falsifier
# ---------------------------------------------------------------------------


def test_dynamic_entity_bearing_and_slot_surprise_falsifier():
    """Perturbing a single localized slot at u=+0.75 (right) vs u=-0.75 (left) MUST:
    - spike `dynamic_entity_score` and `has_dynamic_entity` above calm background;
    - point `entity_u_bearing` strictly right (> +0.5) vs strictly left (< -0.5);
    - peak `slot_interaction_surprise` on the exact perturbed slot."""
    torch.manual_seed(11)
    N, M, D = 3, 16, 128
    agency = CausalAgency(stick_n=41, n_buttons=9, still_cell=12).eval()
    with torch.no_grad():
        agency.wm_surp_mean.fill_(0.15)
        agency.wm_surp_var.fill_(0.05 ** 2)
        agency.slot_surp_mean.fill_(0.10)
        agency.slot_surp_var.fill_(0.05 ** 2)

    u_grid = torch.linspace(-0.9, 0.9, M)
    right_slot = int((u_grid - 0.75).abs().argmin().item())
    left_slot = int((u_grid + 0.75).abs().argmin().item())

    base_tokens = torch.zeros(N, M, D)
    base_coords = torch.stack([u_grid, torch.zeros(M)], dim=-1).unsqueeze(0).expand(N, M, 2).clone()
    base_spread = torch.full((N, M, 2), 0.1)
    pad = torch.zeros(N, 10, dtype=torch.uint8)
    pad[:, 0] = 12

    st = AgencyState.zeros(N, M, D)
    # Prime tick 0
    _, st = agency.step(st, base_tokens, base_coords, base_spread, pad, wm_surp=torch.full((N,), 0.15), first=torch.ones(N, dtype=torch.bool))

    # Run 6 ticks with autonomous dynamic entity on right (body 0), left (body 1), and calm empty scene (body 2)
    out = None
    for t in range(6):
        cur_t = base_tokens.clone()
        cur_c = base_coords.clone()
        # Body 0: localized autonomous jump on right_slot
        cur_t[0, right_slot] = 3.0 * ((-1) ** t)
        cur_c[0, right_slot, 1] = 0.25 * ((-1) ** t)
        # Body 1: localized autonomous jump on left_slot
        cur_t[1, left_slot] = 3.0 * ((-1) ** t)
        cur_c[1, left_slot, 1] = 0.25 * ((-1) ** t)
        # Body 2: calm zero perturbation
        wm = torch.tensor([0.55, 0.55, 0.12])
        out, st = agency.step(st, cur_t, cur_c, base_spread, pad, wm_surp=wm)

    assert out is not None
    assert float(out.dynamic_entity_score[0]) > float(out.dynamic_entity_score[2]) + 0.35
    assert float(out.dynamic_entity_score[1]) > float(out.dynamic_entity_score[2]) + 0.35
    assert bool(out.has_dynamic_entity[0]) and bool(out.has_dynamic_entity[1]) and not bool(out.has_dynamic_entity[2])
    assert float(out.entity_u_bearing[0]) > 0.5, f"Expected right bearing > 0.5, got {out.entity_u_bearing[0]:.3f}"
    assert float(out.entity_u_bearing[1]) < -0.5, f"Expected left bearing < -0.5, got {out.entity_u_bearing[1]:.3f}"
    assert int(out.slot_interaction_surprise[0].argmax().item()) == right_slot
    assert int(out.slot_interaction_surprise[1].argmax().item()) == left_slot


# ---------------------------------------------------------------------------
# 6. Self-Supervised Forward Slot Dynamics Loss (Gradient & Mask Check)
# ---------------------------------------------------------------------------


def test_self_supervised_slot_loss_gradients_and_valid_mask():
    torch.manual_seed(5)
    agency = CausalAgency(stick_n=41, n_buttons=9, still_cell=12)
    B, M, D = 8, 16, 128
    pt, pc, ps = torch.randn(B, M, D), torch.randn(B, M, 2).tanh(), torch.rand(B, M, 2) * 0.2
    ct, cc, cs = pt + 0.2 * torch.randn(B, M, D), pc + 0.05 * torch.randn(B, M, 2), ps + 0.02 * torch.randn(B, M, 2)
    pad = torch.zeros(B, 10, dtype=torch.uint8)
    pad[:, 0] = torch.randint(0, 41, (B,))

    # Zero valid_mask -> zero loss & zero grad
    loss_z, _ = agency.self_supervised_loss(pt, pc, ps, ct, cc, cs, pad, valid_mask=torch.zeros(B, dtype=torch.bool))
    assert float(loss_z.item()) == 0.0

    # Active valid_mask -> finite positive loss & non-zero gradients across all trainable slot dynamics layers
    loss, stats = agency.self_supervised_loss(pt, pc, ps, ct, cc, cs, pad, valid_mask=torch.ones(B, dtype=torch.bool))
    assert torch.isfinite(loss) and float(loss.item()) > 0.0 and stats["agency_loss"] > 0.0
    loss.backward()
    assert agency.slot_fwd[-1].weight.grad is not None and agency.slot_fwd[-1].weight.grad.abs().sum() > 0
    assert agency.act_in.weight.grad is not None and agency.act_in.weight.grad.abs().sum() > 0


def test_first_tick_transition_0_to_1_not_dropped_falsifier():
    """Falsifier (Defect 1): tick 0 (`first=True, lit=True, paused=False`) MUST store `has_prev=True`
    so transition `0 -> 1` on tick 1 computes non-zero `slot_flow` (never dropped!), while a dark/paused
    frame sets `has_prev=False` so no bogus transition is computed across a fade."""
    torch.manual_seed(17)
    N, M, D, H, W, K = 3, 16, 128, 15, 20, 64
    ag = CausalAgency(stick_n=41, n_buttons=9, still_cell=12, grid_hw=(H, W)).eval()
    st = AgencyState.zeros(N, M, D)
    lut = build_stick_lut(41, 12)
    push_cell = int((lut[:, 1] * lut[:, 2]).argmax().item())
    pad = torch.zeros(N, 10, dtype=torch.uint8)
    pad[:, 0] = push_cell

    def _mk_frame():
        return (
            torch.randn(N, M, D),
            torch.randn(N, M, 2).tanh(),
            torch.rand(N, M, 2) * 0.25,
            torch.randint(-64, 64, (N, H, W, K), dtype=torch.int8),
            F.softmax(torch.randn(N, M, H * W), dim=-1),
        )

    # Tick 0: episode start (`first=True, lit=True`) -> tick-0 output is 0, but `has_prev` MUST be True!
    t0, c0, s0, x0, a0 = _mk_frame()
    o0, st = ag.step(st, t0, c0, s0, pad, tok=x0, attn=a0, lit=torch.ones(N, dtype=torch.bool), first=torch.ones(N, dtype=torch.bool))
    assert float(o0.slot_flow.abs().max()) == 0.0
    assert st.has_prev.all(), "Tick 0 (first=True, lit=True) must set has_prev=True for transition 0 -> 1!"

    # Tick 1: first real transition `0 -> 1` -> MUST be valid & produce non-zero slot_flow!
    t1, c1, s1, x1, a1 = _mk_frame()
    o1, st = ag.step(st, t1, c1, s1, pad, tok=x1, attn=a1, lit=torch.ones(N, dtype=torch.bool), first=torch.zeros(N, dtype=torch.bool))
    assert float(o1.slot_flow.abs().max()) > 0.05, f"Transition 0 -> 1 was dropped! slot_flow={o1.slot_flow.abs().max():.6f}"
    assert float(o1.obstacle_score.abs().max()) > 0.0

    # Tick 2: dark fade (`lit=False`) -> resets `has_prev=False` and outputs 0
    t2, c2, s2, x2, a2 = _mk_frame()
    o2, st = ag.step(st, t2, c2, s2, pad, tok=x2, attn=a2, lit=torch.zeros(N, dtype=torch.bool), first=torch.zeros(N, dtype=torch.bool))
    assert not st.has_prev.any() and float(o2.slot_flow.abs().max()) == 0.0

    # Tick 3: first lit frame after fade -> no cross-fade transition (flow==0), primes `has_prev=True`
    t3, c3, s3, x3, a3 = _mk_frame()
    o3, st = ag.step(st, t3, c3, s3, pad, tok=x3, attn=a3, lit=torch.ones(N, dtype=torch.bool), first=torch.zeros(N, dtype=torch.bool))
    assert float(o3.slot_flow.abs().max()) == 0.0 and st.has_prev.all()

    # Tick 4: second lit frame after fade -> real transition resumes (`slot_flow > 0`)!
    t4, c4, s4, x4, a4 = _mk_frame()
    o4, st = ag.step(st, t4, c4, s4, pad, tok=x4, attn=a4, lit=torch.ones(N, dtype=torch.bool), first=torch.zeros(N, dtype=torch.bool))
    assert float(o4.slot_flow.abs().max()) > 0.05


def test_log_flow_breaks_right_skew_pan_ceiling_and_legacy_strict_false_compat():
    """Regression falsifiers for Bug 1 (One-v7 Leg 1):
    (a) Right-skewed `pan_r_mag` (CV ~ 1.8, `pan_mean / pan_std < 0.6`) with low 3rd-person `r2_pan`
        must NOT cap `obs_z` below `obstacle_z_thr` (0.90) during static wall pushes — log-flow +
        `w_t = 0.55 + 0.45 * w_rot` pushes wall-stall `obs_z` cleanly above +1.2 while open motion stays low.
    (b) Loading a legacy checkpoint state dict (raw buffers only, missing `log_*` & `has_log_stats`)
        with `strict=False` works immediately in frozen/eval mode via moment-matched log fallback without
        mutating `stat_seen`, and lazily calibrates `log_*` on first online/learner calibration."""
    torch.manual_seed(29)
    N, M, D, H, W, K = 4, 16, 128, 15, 20, 64
    lut = build_stick_lut(41, 12)
    push_cell = int((lut[:, 1] * lut[:, 2]).argmax().item())

    # (a) Load exact SM64 Leg 1 skewed raw buffers (`pan_mean=0.289, pan_var=0.277` -> raw max_z_pan=0.549!)
    # missing log_* keys to test BOTH right-skew ceiling fix AND strict=False backward-compat simultaneously!
    ag = CausalAgency(stick_n=41, n_buttons=9, still_cell=12, grid_hw=(H, W)).eval()
    legacy_sd = {k: v.clone() for k, v in ag.state_dict().items() if not k.startswith(("log_", "has_log"))}
    legacy_sd["r2_pan"] = torch.tensor(0.0516)
    legacy_sd["trans_mean"] = torch.tensor(0.5165)
    legacy_sd["trans_var"] = torch.tensor(0.0327)
    legacy_sd["pan_mean"] = torch.tensor(0.2891)
    legacy_sd["pan_var"] = torch.tensor(0.2771)
    legacy_sd["slot_flow_mean"] = torch.tensor(0.8273)
    legacy_sd["slot_flow_var"] = torch.tensor(0.0535)
    legacy_sd["stat_seen"] = torch.tensor(194755, dtype=torch.long)
    missing, unexpected = ag.load_state_dict(legacy_sd, strict=False)
    assert "has_log_stats" in missing and len(unexpected) == 0
    assert float(ag.has_log_stats.item()) == 0.0

    # Run frozen streaming step (update_stats=False): body 0 stuck on wall (tiny jitter), body 1 moving freely
    st = AgencyState.zeros(N, M, D)
    wall_tok = torch.randn(1, H, W, K)
    pad = torch.zeros(N, 10, dtype=torch.uint8)
    pad[:, 0] = push_cell
    out = None
    for t in range(12):
        tok = torch.randn(N, H, W, K)
        # Body 0: static wall push with realistic small animation noise (l2_trans ~ 0.12, pan ~ 0.0)
        tok[0] = wall_tok[0] + 0.08 * torch.randn(H, W, K)
        out, st = ag.step(
            st, torch.randn(N, M, D), torch.zeros(N, M, 2), torch.full((N, M, 2), 0.15), pad,
            tok=tok, lit=torch.ones(N, dtype=torch.bool), first=torch.full((N,), t == 0, dtype=torch.bool),
            update_stats=False,
        )
    assert out is not None
    assert int(ag.stat_seen.item()) == 194755 and float(ag.has_log_stats.item()) == 0.0, "Frozen mode must not mutate buffers!"
    assert float(out.obstacle_z[0].item()) > 1.20, f"Log-flow fallback failed to break ceiling: obs_z={out.obstacle_z[0]:.3f}"
    assert float(out.obstacle_z[1].item()) < 0.30, f"Open motion falsely flagged: obs_z={out.obstacle_z[1]:.3f}"

    # (b) First online update lazily initializes log_* stats cleanly and flips has_log_stats -> 1.0
    tok_live = torch.randn(N, H, W, K)
    _, st = ag.step(
        st, torch.randn(N, M, D), torch.zeros(N, M, 2), torch.full((N, M, 2), 0.15), pad,
        tok=tok_live, lit=torch.ones(N, dtype=torch.bool), first=torch.zeros(N, dtype=torch.bool),
        update_stats=True,
    )
    assert float(ag.has_log_stats.item()) == 1.0
    assert torch.isfinite(ag.log_trans_mean) and torch.isfinite(ag.log_pan_mean) and torch.isfinite(ag.log_slot_flow_mean)


def test_localized_foreground_no_wm_veto_and_uniform_indoor_rejection_falsifier():
    """Bug-injection-ready falsifier (Leg 11 WM-veto & whole-scene shift fix, 100% H6 universal):
    (a) A strong localized foreground slot anomaly MUST fire `has_dynamic_entity=True` even when `z_wm <= 0`
        (familiar boss/enemy predicted well by the world model — proves old `0.70*z_wm + 0.30*z_slot` veto is gone!).
    (b) A uniform whole-scene indoor darkness/lighting shift (ALL 16 slots shifted equally upward, `z_slot_s >> 2`,
        with `z_wm <= 0`) MUST NOT false-trigger `has_dynamic_entity` (remains `False`, `dyn_z < 0.5`).
    (c) High `z_wm` alone on calm familiar navigation (`z_slot_s <= 0, z_loc <= 0`) MUST NOT false-trigger.
    (d) Simultaneous positive `z_wm > 0.25` AND high visual anomaly `z_slot_s > 0.25` (close-up autonomous encounter)
        fires `has_dynamic_entity=True`.
    (e) Legacy checkpoints missing `loc_surp_*`/`has_loc_surp_stats` load cleanly with `strict=False`, do NOT mutate
        buffers in frozen mode, and snap `has_loc_surp_stats -> 1.0` on first online/unlabeled calibration."""
    torch.manual_seed(37)
    N, M, D, H, W, K = 4, 16, 128, 15, 20, 64
    ag = CausalAgency(stick_n=41, n_buttons=9, still_cell=12, grid_hw=(H, W)).eval()

    # Build clean non-overlapping slot attention maps over the (H, W) patch grid (each slot owns distinct patches)
    n_p = H * W
    attn_base = torch.zeros(1, M, n_p)
    p_per = n_p // M
    for mi in range(M):
        attn_base[0, mi, mi * p_per : (mi + 1) * p_per] = 1.0 / p_per

    # Calibrate on unlabeled calm outdoor-like frames (unit Gaussian patches + slots)
    B_cal, T_cal = 6, 12
    cal_tok = torch.randn(B_cal, T_cal, H, W, K)
    cal_st = torch.randn(B_cal, T_cal, M, D)
    cal_sc = torch.zeros(B_cal, T_cal, M, 2)
    cal_sp = torch.full((B_cal, T_cal, M, 2), 0.15)
    cal_att = attn_base.unsqueeze(0).expand(B_cal, T_cal, M, n_p).clone()
    cal_pad = torch.zeros(B_cal, T_cal, 10, dtype=torch.uint8)
    cal_pad[..., 0] = 12
    cal_wm = torch.full((B_cal, T_cal), 0.20) + 0.05 * torch.randn(B_cal, T_cal)
    ag.calibrate_from_unlabeled(
        cal_tok, cal_pad, wm_surp_seq=cal_wm,
        slot_tokens_seq=cal_st, slot_coords_seq=cal_sc, slot_spread_seq=cal_sp, slot_attn_seq=cal_att,
    )
    assert float(ag.has_loc_surp_stats.item()) == 1.0

    # Prepare 4 adversarial bodies sharing the same calibrated agency module:
    #   Body 0: Localized foreground entity (2 slots strongly anomalous) + familiar WM (`z_wm = -1.5 <= 0`) -> MUST FIRE!
    #   Body 1: Uniform whole-scene indoor shift (ALL 16 slots shifted equally by +4.0) + static room (`z_wm = -1.0 <= 0`) -> MUST NOT FIRE!
    #   Body 2: Familiar fast navigation (`z_wm = +3.0`, calm normal visual scene) -> MUST NOT FIRE!
    #   Body 3: Close-up autonomous encounter (all slots visually novel + high `z_wm = +2.8`) -> MUST FIRE!
    pad = torch.zeros(N, 10, dtype=torch.uint8)
    pad[:, 0] = 12
    coords = torch.zeros(N, M, 2)
    spread = torch.full((N, M, 2), 0.15)
    attn = attn_base.expand(N, M, n_p).clone()
    st = AgencyState.zeros(N, M, D)

    wm_m = float(ag.wm_surp_mean.item())
    wm_sd = float(ag.wm_surp_var.clamp(min=1e-4).sqrt().item())
    wm_vec = torch.tensor([
        wm_m - 1.5 * wm_sd,  # Body 0: familiar WM (would have been VETOED by 0.70*z_wm!)
        wm_m - 1.0 * wm_sd,  # Body 1: static indoor room
        wm_m + 3.0 * wm_sd,  # Body 2: fast camera/terrain nav (high WM surprise alone)
        wm_m + 2.8 * wm_sd,  # Body 3: close-up autonomous boss/demon
    ])

    out = None
    for t in range(12):
        tok_f = torch.randn(N, H, W, K) * 0.5
        slot_f = torch.randn(N, M, D) * 0.5
        # Body 0: localized 2-slot foreground entity (patches belonging to slots 0 & 1 sharply anomalous)
        tok_f[0].reshape(n_p, K)[: 2 * p_per] += 5.0
        slot_f[0, :2] += 5.0
        # Body 1: uniform whole-scene shift across ALL patches & ALL 16 slots (zero foreground contrast!)
        tok_f[1] += 4.5
        slot_f[1] += 4.5
        # Body 2: calm normal scene (already ~0.5 std around mean -> z_slot_s <= 0, z_loc <= 0)
        # Body 3: close-up screen-filling novel boss/enemy
        tok_f[3] += 4.5
        slot_f[3] += 4.5

        out, st = ag.step(
            st, slot_f, coords, spread, pad,
            tok=tok_f, attn=attn, wm_surp=wm_vec,
            lit=torch.ones(N, dtype=torch.bool),
            first=torch.full((N,), t == 0, dtype=torch.bool),
            update_stats=False,
        )

    assert out is not None
    assert bool(out.has_dynamic_entity[0]), (
        f"Localized foreground entity with z_wm=-1.5 was VETOED! dyn_z={out.dynamic_entity_z[0]:.3f}"
    )
    assert not bool(out.has_dynamic_entity[1]) and float(out.dynamic_entity_z[1]) < 0.5, (
        f"Uniform whole-scene indoor shift false-triggered! dyn_z={out.dynamic_entity_z[1]:.3f}"
    )
    assert not bool(out.has_dynamic_entity[2]), (
        f"Familiar high-WM navigation false-triggered! dyn_z={out.dynamic_entity_z[2]:.3f}"
    )
    assert bool(out.has_dynamic_entity[3]), (
        f"Close-up autonomous encounter (z_wm>0 & z_slot>0) missed! dyn_z={out.dynamic_entity_z[3]:.3f}"
    )

    # (e) Legacy checkpoint strict=False compatibility (missing loc_surp_* & has_loc_surp_stats)
    ag_leg = CausalAgency(stick_n=41, n_buttons=9, still_cell=12, grid_hw=(H, W)).eval()
    leg_sd = {k: v.clone() for k, v in ag.state_dict().items() if "loc_surp" not in k}
    missing, unexpected = ag_leg.load_state_dict(leg_sd, strict=False)
    assert "has_loc_surp_stats" in missing and len(unexpected) == 0
    assert float(ag_leg.has_loc_surp_stats.item()) == 0.0
    st_leg = AgencyState.zeros(N, M, D)
    for t in range(3):
        out_leg, st_leg = ag_leg.step(
            st_leg, torch.randn(N, M, D), coords, spread, pad,
            tok=torch.randn(N, H, W, K), attn=attn, wm_surp=wm_vec,
            lit=torch.ones(N, dtype=torch.bool), first=torch.full((N,), t == 0, dtype=torch.bool),
            update_stats=False,
        )
    assert float(ag_leg.has_loc_surp_stats.item()) == 0.0 and torch.isfinite(out_leg.dynamic_entity_z).all()
    _, st_leg = ag_leg.step(
        st_leg, torch.randn(N, M, D), coords, spread, pad,
        tok=torch.randn(N, H, W, K), attn=attn, wm_surp=wm_vec,
        lit=torch.ones(N, dtype=torch.bool), first=torch.zeros(N, dtype=torch.bool),
        update_stats=True,
    )
    assert float(ag_leg.has_loc_surp_stats.item()) == 1.0 and torch.isfinite(ag_leg.loc_surp_mean) and torch.isfinite(ag_leg.loc_surp_var)


# ---------------------------------------------------------------------------
# 7. Real-Time CUDA Graph Zero-Diff Parity & < 1.0 ms Latency (cuda:0 & cuda:1)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA GPU")
def test_causal_agency_rt_graph_zero_diff_and_under_1ms_multi_gpu():
    """H5 Gate: `CausalAgencyRTGraph` for N=24 bodies MUST match eager `CausalAgency.step()` with
    `max_diff == 0.0` AND run in `< 1.0 ms` on BOTH `cuda:0` and non-zero `cuda:1` (when present)."""
    devs = [torch.device("cuda:0")]
    for idx in range(1, torch.cuda.device_count()):
        free_b, _ = torch.cuda.mem_get_info(idx)
        if free_b >= 2 * 1024**3:
            devs.append(torch.device(f"cuda:{idx}"))
            break

    N, M, D, H, W, K = 24, 16, 128, 15, 20, 64
    for dev in devs:
        with torch.cuda.device(dev):
            torch.manual_seed(13)
            ag = CausalAgency(stick_n=41, n_buttons=9, still_cell=12, grid_hw=(H, W)).to(dev).eval()
            cg = CausalAgencyRTGraph(ag, N, grid_hw=(H, W), device=dev)
            st_e = AgencyState.zeros(N, M, D, device=dev)

            for t in range(6):
                tokens = torch.randn(N, M, D, device=dev)
                coords = torch.randn(N, M, 2, device=dev).tanh()
                spread = torch.rand(N, M, 2, device=dev) * 0.3
                pad = torch.zeros(N, 10, device=dev, dtype=torch.uint8)
                pad[:, 0] = torch.randint(0, 41, (N,), device=dev)
                tok = torch.randint(-64, 64, (N, H, W, K), device=dev, dtype=torch.int8)
                attn = F.softmax(torch.randn(N, M, H * W, device=dev), dim=-1)
                wm = torch.rand(N, device=dev) * 0.4
                lit = torch.ones(N, device=dev, dtype=torch.bool)
                first = torch.full((N,), t == 0, device=dev, dtype=torch.bool)
                if t == 3:
                    lit[0] = False

                o_e, st_e = ag.step(st_e, tokens, coords, spread, pad, tok=tok, attn=attn, wm_surp=wm, lit=lit, first=first)
                o_c = cg(tokens, coords, spread, pad, tok=tok, attn=attn, wm_surp=wm, lit=lit, first=first)
                if t >= 1:
                    # Non-vacuous check: tick 1+ MUST carry real non-zero signals (never all-zero parity!)
                    assert float(o_c.slot_flow.abs().max().item()) > 0.0, f"[{dev}] tick {t} slot_flow vacuous 0.0!"
                for field_name in AgencyOutput._fields:
                    te, tc = getattr(o_e, field_name), getattr(o_c, field_name)
                    if te.dtype == torch.bool:
                        assert torch.equal(te, tc), f"[{dev}] tick {t} bool mismatch in {field_name}"
                    else:
                        md = float((te - tc).abs().max().item())
                        assert md == 0.0, f"[{dev}] tick {t} max_diff={md} in {field_name}"

            # Latency benchmark (200 iterations)
            for _ in range(25):
                cg(tokens, coords, spread, pad, tok=tok, attn=attn, wm_surp=wm, lit=lit, first=first)
            torch.cuda.synchronize(dev)
            ts = []
            for _ in range(200):
                t0 = time.perf_counter()
                cg(tokens, coords, spread, pad, tok=tok, attn=attn, wm_surp=wm, lit=lit, first=first)
                torch.cuda.synchronize(dev)
                ts.append((time.perf_counter() - t0) * 1000.0)
            p50 = float(np.median(ts))
            p95 = float(np.percentile(ts, 95))
            if dev.index in (0, 1):
                assert p50 < 1.0, f"[{dev}] CausalAgencyRTGraph p50={p50:.3f} ms >= 1.0 ms"
                assert p95 < 1.0, f"[{dev}] CausalAgencyRTGraph p95={p95:.3f} ms >= 1.0 ms"
