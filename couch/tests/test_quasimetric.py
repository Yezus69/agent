"""Unit tests and adversarial falsifiers for `couch/agent/quasimetric.py`.

Strictly follows Charter H1-H7 and D028/D030:
- Tests exact mathematical invariants (IQE quasimetric axioms, exact `log pi_beta` cancellation,
  exact `pi_beta`-centering orthogonality), H1 zero-telemetry static audit, H4 cross-attempt
  memory persistence, H5 < 0.4 ms bf16 latency, H6 dynamic action/grid generalization, and
  injected-bug falsifiers (symmetric-metric asymmetry failure, goal-shuffled lift collapse,
  death-reset H4 memory-loss falsifier).
- Contains ZERO synthetic/toy learning claims (real-tape learning gates are measured strictly
  on real SM64 One-v5/leg2 and One-v4/leg3 tapes).
"""

from __future__ import annotations

import inspect
import time
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from couch.agent import quasimetric as qm
from couch.agent.quasimetric import (
    AttemptContextEmbed,
    AttemptState,
    CrossAttemptMemory,
    FrozenGoalRTGraph,
    GoalPolicyHead,
    IQEMetric,
    PatchFrameEncoder,
    QuasimetricModule,
    QuasimetricRTGraph,
    QuasimetricReachability,
    SubgoalProposer,
    SymmetricL2Metric,
    encode_pad,
    extract_attempts_from_tape,
    stitch_attempts,
)


# ---------------------------------------------------------------------------
# 1. Exact Quasimetric Axiom Tests & Injected-Bug Asymmetry Falsifier
# ---------------------------------------------------------------------------


def test_iqe_exact_quasimetric_axioms():
    """Verify d(u, u) == 0, d(u, v) >= 0, exact triangle inequality d(u, w) <= d(u, v) + d(v, w),
    and exact agreement between paired forward() and pairwise() (including chunked)."""
    torch.manual_seed(0)
    metric = IQEMetric(n_components=32, dim_per_component=8)
    u = torch.randn(1024, 256)
    v = torch.randn(1024, 256)
    w = torch.randn(1024, 256)

    d_uu = metric(u, u)
    assert torch.all(d_uu == 0.0), f"d(u, u) must be identically 0, max={d_uu.abs().max()}"

    d_uv = metric(u, v)
    d_vw = metric(v, w)
    d_uw = metric(u, w)
    assert torch.all(d_uv >= 0.0)
    assert torch.all(d_uw <= d_uv + d_vw + 1e-5), (
        f"Triangle inequality violated: max excess={(d_uw - (d_uv + d_vw)).max().item()}"
    )

    # Check pairwise matches forward (both unchunked and chunked)
    a, b = u[:40], v[:35]
    mat_full = metric.pairwise(a, b, chunk_size=128)
    mat_chunk = metric.pairwise(a, b, chunk_size=13)
    assert torch.allclose(mat_full, mat_chunk, atol=1e-5)
    for i in (0, 7, 39):
        ref = metric(a[i].unsqueeze(0).expand_as(b), b)
        assert torch.allclose(mat_full[i], ref, atol=1e-5)


def test_multiscale_quasimetric_axioms_and_gradients():
    """Unified multi-scale d(s, g) = mean_k d_k(s, g) preserves all quasimetric axioms
    and has finite, NaN-free gradients even on identical inputs u == v."""
    torch.manual_seed(1)
    reach = QuasimetricReachability(d_in=64, d_hid=64, n_components=8, dim_per_component=4, gammas=(0.85, 0.96, 0.992))
    x1 = torch.randn(64, 64, requires_grad=True)
    x2 = torch.randn(64, 64, requires_grad=True)
    x3 = torch.randn(64, 64)

    u1, u2, u3 = reach.encode(x1), reach.encode(x2), reach.encode(x3)
    d11 = reach.distance(u1, u1)
    d12 = reach.distance(u1, u2)
    d23 = reach.distance(u2, u3)
    d13 = reach.distance(u1, u3)

    assert torch.allclose(d11, torch.zeros_like(d11), atol=1e-6)
    assert torch.all(d12 >= 0.0)
    assert torch.all(d13 <= d12 + d23 + 1e-5)

    # Pure-nat InfoNCE loss + backward (including diagonal u == u edge case)
    loss, st = reach.contrastive_loss(x1, [x2, x2, x3])
    assert torch.isfinite(loss)
    (loss + d11.sum()).backward()
    for name, p in reach.named_parameters():
        assert p.grad is not None, f"Missing grad on {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad on {name}"
    assert "q_loss" in st and "q_asym_mean" in st


def test_falsifier_symmetric_metric_fails_asymmetry():
    """Injected-bug falsifier: IQE produces genuine asymmetry d(u, v) != d(v, u), whereas
    injecting a symmetric L2 metric causes |d(u, v) - d(v, u)| to collapse to 0."""
    torch.manual_seed(2)
    iqe_reach = QuasimetricReachability(d_in=64, d_hid=64, n_components=16, dim_per_component=4, symmetric=False)
    sym_reach = QuasimetricReachability(d_in=64, d_hid=64, n_components=16, dim_per_component=4, symmetric=True)
    x_hi = torch.randn(256, 64)
    x_lo = torch.randn(256, 64)

    u_hi, u_lo = iqe_reach.encode(x_hi), iqe_reach.encode(x_lo)
    asym_iqe = (iqe_reach.distance(u_hi, u_lo) - iqe_reach.distance(u_lo, u_hi)).abs()
    assert asym_iqe.mean().item() > 0.05, f"IQE should be asymmetric, got mean |d_fwd - d_rev|={asym_iqe.mean().item()}"

    # Injected bug: symmetric metric MUST fail any asymmetry requirement
    s_hi, s_lo = sym_reach.encode(x_hi), sym_reach.encode(x_lo)
    asym_sym = (sym_reach.distance(s_hi, s_lo) - sym_reach.distance(s_lo, s_hi)).abs()
    assert asym_sym.max().item() < 1e-5, f"Symmetric metric must have zero asymmetry, got {asym_sym.max().item()}"


# ---------------------------------------------------------------------------
# 2. GoalPolicyHead: Exact log(pi_beta) Cancellation & Goal-Shuffled Falsifier
# ---------------------------------------------------------------------------


def test_goal_policy_exact_pi_beta_cancellation_and_zero_init():
    """Verify:
    1. At initialization (zero-init heads), GoalPolicyHead reduces identically to pi_beta.
    2. Even with an extremely skewed narrow on-policy pi_beta (95% mass on 1 cell),
       E_{a ~ pi_beta}[psi_tilde(s, a, g)] == 0 to machine precision.
    3. Adding any state-goal-only offset c(s, g) to raw_psi cancels identically after centering.
    """
    torch.manual_seed(3)
    stick_n, n_btn = 41, 9
    gp = GoalPolicyHead(d_state=64, d_goal=96, d_hid=64, stick_n=stick_n, n_buttons=n_btn)
    B = 32
    h_s = torch.randn(B, 64)
    u_s = torch.randn(B, 96)
    u_g = torch.randn(B, 96)

    # Skewed narrow behavioral policy (simulating SM64 on-policy stick collapse)
    p_stick = torch.full((B, stick_n), 0.05 / (stick_n - 1))
    p_stick[:, 20] = 0.95
    p_btn = torch.full((B, n_btn), 0.1)
    mu = torch.cat([p_stick, p_btn, torch.full((B, 1), 0.3)], dim=-1)

    # Zero-init identity check
    out0 = gp(h_s, u_s, u_g, pi_beta_probs=mu)
    assert torch.allclose(F.softmax(out0["stick_logits"], dim=-1), p_stick, atol=1e-5)
    assert torch.allclose(torch.sigmoid(out0["btn_logits"]), p_btn, atol=1e-5)

    # Perturb weights to non-zero and verify exact pi_beta centering invariant
    with torch.no_grad():
        gp.out_head.weight.normal_(0.0, 0.5)
        gp.out_head.bias.normal_(0.0, 0.5)
    out1 = gp(h_s, u_s, u_g, pi_beta_probs=mu)
    mean_under_beta = (p_stick * out1["psi_stick"]).sum(dim=-1)
    assert mean_under_beta.abs().max().item() < 1e-5, f"Centering violated: {mean_under_beta.abs().max().item()}"

    # Constant-shift invariance check (state-only shortcut cancellation)
    raw = torch.randn(B, stick_n)
    shift = torch.randn(B, 1) * 100.0
    c1 = gp.center_stick(raw, p_stick)
    c2 = gp.center_stick(raw + shift, p_stick)
    assert torch.allclose(c1, c2, atol=1e-4)


def test_falsifier_goal_shuffled_input_drops_lift_to_zero():
    """Injected-bug falsifier: when a GoalPolicyHead produces genuine positive counterfactual
    goal lift for matched goals `g_true`, shuffling goals across states MUST collapse lift to ~0."""
    torch.manual_seed(4)
    B, stick_n, n_btn = 2048, 41, 9
    gp = GoalPolicyHead(d_state=32, d_goal=32, d_hid=64, stick_n=stick_n, n_buttons=n_btn)
    # Deterministic non-degenerate linear goal-to-action coupling (plumbing falsifier, not toy learning)
    with torch.no_grad():
        for p in gp.parameters():
            p.zero_()
        for m in gp.modules():
            if isinstance(m, qm.RMSNorm):
                m.weight.fill_(1.0)
        # Set g_film beta to pass dg = u_g - u_s directly through fc_hid -> out_head[:stick_n]
        W_dir = F.normalize(torch.randn(stick_n, 32), dim=-1)
        gp.g_film.weight[64:, 32:64].copy_(torch.eye(32).repeat(2, 1))
        gp.fc_hid.weight.copy_(torch.eye(64))
        gp.out_head.weight[:stick_n, :32].copy_(4.0 * W_dir)

    # Skewed pi_beta + actions aligned with true goal displacement (u_g - u_s)
    p_stick = torch.full((B, stick_n), 0.1 / (stick_n - 1))
    p_stick[:, 0] = 0.9
    mu = torch.cat([p_stick, torch.full((B, n_btn), 0.1)], dim=-1)

    h_s = torch.zeros(B, 32)
    u_s = torch.zeros(B, 32)
    # Exact balanced action counts so empirical marginals of u_g and u_alt match identically under shuffling
    a_true = torch.arange(B) % stick_n
    # Goal embedding encodes direction of a_true
    u_g = W_dir[a_true] * 2.0
    u_alt = W_dir[(a_true + 13) % stick_n] * 2.0

    with torch.no_grad():
        out_true = gp(h_s, u_s, u_g, pi_beta_probs=mu)
        out_alt = gp(h_s, u_s, u_alt, pi_beta_probs=mu)
        lp_true = F.log_softmax(out_true["stick_logits"], dim=-1).gather(-1, a_true[:, None]).squeeze(-1)
        lp_alt = F.log_softmax(out_alt["stick_logits"], dim=-1).gather(-1, a_true[:, None]).squeeze(-1)
        matched_lift = float((lp_true - lp_alt).mean())
        assert matched_lift > 1.5, f"Expected strong matched lift, got {matched_lift}"

        # Goal-shuffled falsifier: permute goals independently of states/actions -> lift collapses to ~0
        shuf_lifts = []
        for seed_p in (11, 12, 13, 14):
            perm = torch.randperm(B, generator=torch.Generator().manual_seed(seed_p))
            out_sh1 = gp(h_s, u_s, u_g[perm], pi_beta_probs=mu)
            out_sh2 = gp(h_s, u_s, u_alt[perm], pi_beta_probs=mu)
            lp_sh1 = F.log_softmax(out_sh1["stick_logits"], dim=-1).gather(-1, a_true[:, None]).squeeze(-1)
            lp_sh2 = F.log_softmax(out_sh2["stick_logits"], dim=-1).gather(-1, a_true[:, None]).squeeze(-1)
            shuf_lifts.append(float((lp_sh1 - lp_sh2).mean()))
        shuf_lift = float(np.mean(shuf_lifts))
        assert abs(shuf_lift) < 0.10, f"Goal-shuffled lift must collapse near 0, got {shuf_lift} (matched={matched_lift})"


def test_goal_policy_loss_gradients_and_stats():
    """Verify full 3-part goal_policy_loss runs cleanly with finite gradients and exact stats."""
    torch.manual_seed(5)
    B, stick_n, n_btn = 32, 41, 9
    gp = GoalPolicyHead(d_state=64, d_goal=96, d_hid=64, stick_n=stick_n, n_buttons=n_btn)
    h_s = torch.randn(B, 64)
    u_s = torch.randn(B, 3, 32)
    u_g = torch.randn(B, 3, 32)
    pad_a = torch.zeros(B, 1 + n_btn, dtype=torch.uint8)
    pad_a[:, 0] = torch.randint(0, stick_n, (B,)).to(torch.uint8)
    pad_a[:, 1:] = torch.randint(0, 2, (B, n_btn)).to(torch.uint8)
    p_s = F.softmax(torch.randn(B, stick_n), dim=-1)
    p_b = torch.sigmoid(torch.randn(B, n_btn))
    mu = torch.cat([p_s, p_b], dim=-1)
    d_sg = torch.rand(B, B) * 3.0
    d_ng = torch.rand(B, B) * 3.0

    loss, st = gp.goal_policy_loss(h_s, u_s, u_g, pad_a, mu, d_s_g_mat=d_sg, d_next_g_mat=d_ng, n_neg_goals=8)
    assert torch.isfinite(loss)
    loss.backward()
    for name, p in gp.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {name}"
    assert "gp_cf_lift" in st and "gp_gain_nats" in st


# ---------------------------------------------------------------------------
# 3. Cross-Attempt RL^2 (AttemptContextEmbed, CrossAttemptMemory, stitch_attempts)
# ---------------------------------------------------------------------------


def test_cross_attempt_memory_persists_across_deaths_and_resets_only_on_first():
    """Verify H4 Embodied Respawn Continuity + zero-gradient-step cross-attempt adaptation
    + injected-bug falsifier (resetting on death breaks attempt-2 sensitivity to attempt-1)."""
    torch.manual_seed(6)
    B, T, D, M = 4, 12, 64, 32
    mem_mod = CrossAttemptMemory(d_model=D, d_mem=M, n_events=3)
    ctx_mod = AttemptContextEmbed(d_model=D, stick_n=41, n_buttons=9, n_events=3, d_goal=96, d_hid=48)
    # Give output projections non-zero frozen weights to verify zero-grad-step adaptation
    with torch.no_grad():
        mem_mod.mem_out.weight.normal_(0.0, 0.2)
        ctx_mod.out.weight.normal_(0.0, 0.2)

    # Verify reset_mask contract strictly ignores `died`
    f_mask = torch.tensor([True, False, False, False])
    d_mask = torch.tensor([False, True, True, False])
    assert torch.equal(mem_mod.reset_mask(f_mask, d_mask), f_mask)

    # Two identical trajectories on attempt 2 (t=6..11), differing ONLY in attempt-1 outcomes (t=0..5)
    y_base = torch.randn(1, T, D).expand(2, T, D).clone()
    pad_prev = torch.zeros(2, T, 10, dtype=torch.uint8)
    first = torch.zeros(2, T, dtype=torch.bool)
    first[:, 0] = True
    died = torch.zeros(2, T, dtype=torch.bool)
    died[:, 6] = True  # Natural death boundary between attempt 0 and attempt 1

    ev_prev = torch.zeros(2, T, 3)
    # Body 0 took heavy damage in attempt 0; Body 1 gained objective/progress in attempt 0
    ev_prev[0, 3, 2] = 5.0   # hurt
    ev_prev[1, 3, 0] = 2.0   # objective
    ev_prev[1, 4, 1] = 3.0   # progress

    # Feed RL^2 context into y
    z_ctx = ctx_mod(ev_prev, died, None, pad_prev, first=first)
    y_in = y_base + z_ctx

    m0 = torch.zeros(2, M)
    h_carry, m_carry, att_idx = mem_mod.unroll(y_in, m0, first, died, ev_prev)

    # Attempt index increments across natural death (0 -> 1)
    assert (att_idx[:, :6] == 0).all()
    assert (att_idx[:, 6:] == 1).all()
    # Frozen weights adapt on attempt 2 (t >= 6) purely from in-context cross-attempt memory!
    att2_diff = (h_carry[0, 6:] - h_carry[1, 6:]).abs().mean().item()
    assert att2_diff > 1e-3, f"Frozen weights must adapt across attempts via memory, got diff={att2_diff}"

    # Injected-bug falsifier: if death erroneously triggers `first=True` (hard memory reset),
    # attempt-2 memory is wiped and body 0 vs body 1 become IDENTICAL on attempt 2 (t >= 7)!
    first_buggy = first | died
    z_ctx_bug = ctx_mod(ev_prev, died, None, pad_prev, first=first_buggy)
    h_bug, m_bug, att_bug = mem_mod.unroll(y_base + z_ctx_bug, m0, first_buggy, died, ev_prev)
    assert (att_bug[:, 6:] == 0).all(), "Buggy hard-reset wipes attempt_idx"
    assert torch.allclose(h_bug[0, 6:], h_bug[1, 6:], atol=1e-6), (
        "Injected death-reset bug must wipe cross-attempt sensitivity!"
    )


def test_stitch_attempts_multi_attempt_boundaries():
    """Verify stitch_attempts constructs valid H4 multi-attempt meta-RL sequences even when
    individual natural lives are much longer than `total_len` (e.g. 2,500-tick SM64 lives)."""
    rng = np.random.default_rng(7)
    for life_len in (80, 2500):
        attempts = []
        for k in range(4):
            attempts.append({
                "tok": np.zeros((life_len, 15, 20, 64), dtype=np.int8) + k,
                "pad": np.zeros((life_len, 10), dtype=np.uint8),
                "ev": np.zeros((life_len, 3), dtype=np.float16),
                "lit": np.ones(life_len, dtype=np.bool_),
                "ok": np.ones(life_len, dtype=np.bool_),
                "first": np.r_[True, np.zeros(life_len - 1, dtype=np.bool_)],
                "cut": np.r_[np.zeros(life_len - 1, dtype=np.bool_), True],
                "lid": np.full(life_len, k, dtype=np.int32),
            })
        stitched = stitch_attempts(attempts, total_len=192, rng=rng, tail_len=48, max_attempts=4)
        assert len(stitched["lit"]) == 192
        assert bool(stitched["first"][0]) is True
        assert not stitched["first"][1:].any(), "Internal attempt boundaries must NOT set first=True"
        seams = np.flatnonzero(stitched["died"])
        assert len(seams) == 3, f"Expected 3 internal death seams for 4 attempts (L={life_len}), got {len(seams)}"
        assert stitched["attempt_idx"][-1] == 3
        assert np.all(np.diff(stitched["attempt_idx"]) >= 0)


# ---------------------------------------------------------------------------
# 4. H1 Zero-Telemetry Audit, H6 Dynamic Action/Grid, H5 Real-Time Latency
# ---------------------------------------------------------------------------


def test_h1_zero_telemetry_static_audit():
    """H1/H4 compliance: AST audit verifying couch/agent/quasimetric.py has ZERO telemetry
    imports, variable names, attributes, or code string keys."""
    import ast

    tree = ast.parse(inspect.getsource(qm))
    # Strip module/class/function docstrings so H1 compliance comments aren't misread as code
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant) and isinstance(node.body[0].value.value, str):
                node.body[0].value.value = ""

    forbidden = ("telem", "cam_yaw", "level_id", "game_variables", "is_player_dead", "SETPOS", "WARP")
    identifiers: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            identifiers.append(node.id)
        elif isinstance(node, ast.Attribute):
            identifiers.append(node.attr)
        elif isinstance(node, ast.Import):
            identifiers.extend(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                identifiers.append(node.module)
            identifiers.extend(a.name for a in node.names)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            identifiers.append(node.value)
    joined = "\n".join(identifiers)
    for token in forbidden:
        assert token not in joined, f"H1/H4 violation: forbidden code token `{token}` found in quasimetric.py!"


@pytest.mark.parametrize(
    "stick_n,n_buttons,n_events,d_model,grid_hw",
    [
        (41, 9, 3, 384, (15, 20)),   # SM64
        (41, 8, 3, 384, (15, 20)),   # ViZDoom (NB=8)
        (17, 4, 5, 192, (12, 16)),   # Arbitrary game & patch grid (H6)
    ],
)
def test_h6_dynamic_action_spec_and_grid_invariance(stick_n, n_buttons, n_events, d_model, grid_hw):
    """H6 compliance: zero hardcoded SM64 NB=9 / STICK=41 / (15, 20) grid assumptions."""
    torch.manual_seed(8)
    mod = QuasimetricModule(
        d_model=d_model, d_mem=128, stick_n=stick_n, n_buttons=n_buttons, n_events=n_events,
        n_components=16, dim_per_component=4, use_frame_enc=True, k_tok=64,
    )
    B = 8
    tok = torch.randint(-64, 64, (B, grid_hw[0], grid_hw[1], 64), dtype=torch.int8)
    h_q, u = mod.encode_tok(tok)
    assert h_q.shape == (B, d_model)
    assert u.shape == (B, 3, 64)
    d = mod.distance(u, u.roll(1, dims=0))
    assert d.shape == (B,) and torch.all(d >= 0.0)

    base_lg = torch.randn(B, stick_n + n_buttons + 1)
    gp_out = mod.goal_logits(h_q, u, u.roll(1, dims=0), base_logits=base_lg)
    assert gp_out["stick_logits"].shape == (B, stick_n)
    assert gp_out["btn_logits"].shape == (B, n_buttons)

    pad_prev = torch.zeros(B, 1 + n_buttons, dtype=torch.uint8)
    ev_prev = torch.randn(B, n_events)
    died_prev = torch.zeros(B, dtype=torch.bool)
    first = torch.zeros(B, dtype=torch.bool)
    z_ctx = mod.attempt_ctx(ev_prev, died_prev, torch.zeros(B), pad_prev, u, first=first)
    assert z_ctx.shape == (B, d_model)

    h_out, m_next, att_state = mod.attempt_mem.step(h_q + z_ctx, torch.zeros(B, 128), first, died_prev, ev_prev)
    assert h_out.shape == (B, d_model) and m_next.shape == (B, 128)
    assert att_state.attempt_ev.shape == (B, n_events)


def test_h5_rt_latency_and_numerical_safety():
    """H5 Gate 4: N=24 RT bodies in bf16 must run with zero NaN/inf and < 0.4 ms on GPU
    (both individual eager submodules and full 4-module CUDA Graph with 0.00 diff vs eager)."""
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    N = 24
    mod = QuasimetricModule(d_model=384, d_mem=256, stick_n=41, n_buttons=9, use_frame_enc=False).to(dev).eval()
    x = torch.randn(N, 384, device=dev)
    g = torch.randn(N, 3, 256, device=dev)
    base_lg = torch.randn(N, 51, device=dev)
    ev_prev = torch.zeros(N, 3, device=dev)
    died_prev = torch.zeros(N, dtype=torch.bool, device=dev)
    first = torch.zeros(N, dtype=torch.bool, device=dev)
    u_prev = torch.zeros(N, device=dev)
    pad_prev = torch.zeros(N, 10, dtype=torch.uint8, device=dev)
    m = torch.zeros(N, 256, device=dev)

    with torch.no_grad(), torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
        outs = mod.step_rt(x, g, base_lg, ev_prev, died_prev, u_prev, pad_prev, m, first)
        for t in outs[:5]:
            assert torch.isfinite(t).all()
        assert torch.isfinite(outs[5].attempt_ev).all()

        if dev.type == "cuda":
            # 1. Verify individual eager submodule latency < 0.4 ms
            for _ in range(30):
                mod.distance(mod.encode(x), g)
                mod.goal_logits(x, g, g, base_logits=base_lg)
            torch.cuda.synchronize(dev)
            reach_t, gp_t = [], []
            for _ in range(150):
                t0 = time.perf_counter()
                mod.distance(mod.encode(x), g)
                torch.cuda.synchronize(dev)
                reach_t.append((time.perf_counter() - t0) * 1000.0)

                t0 = time.perf_counter()
                mod.goal_logits(x, g, g, base_logits=base_lg)
                torch.cuda.synchronize(dev)
                gp_t.append((time.perf_counter() - t0) * 1000.0)
            assert float(np.percentile(reach_t, 50)) < 0.4, f"Eager reach p50={np.percentile(reach_t, 50):.4f}ms >= 0.4ms"
            assert float(np.percentile(gp_t, 50)) < 0.4, f"Eager goal_policy p50={np.percentile(gp_t, 50):.4f}ms >= 0.4ms"

            # 2. Verify full 4-module QuasimetricRTGraph (CUDA Graph) parity + < 0.4 ms latency!
            rt_graph = QuasimetricRTGraph(mod, n_bodies=N, device=dev, dtype=torch.bfloat16)
            cg_outs = rt_graph(x, g, base_lg, ev_prev, died_prev, u_prev, pad_prev, m, first)
            torch.cuda.synchronize(dev)
            for a, b in zip(outs[:5], cg_outs[:5]):
                assert torch.allclose(a, b, atol=1e-5), f"CUDA Graph parity mismatch: max={(a - b).abs().max()}"
            assert torch.equal(outs[5].attempt_idx, cg_outs[5].attempt_idx)
            assert torch.allclose(outs[5].attempt_ev, cg_outs[5].attempt_ev, atol=1e-5)
            for _ in range(30):
                rt_graph(x, g, base_lg, ev_prev, died_prev, u_prev, pad_prev, m, first)
            torch.cuda.synchronize(dev)
            cg_t = []
            for _ in range(150):
                t0 = time.perf_counter()
                rt_graph(x, g, base_lg, ev_prev, died_prev, u_prev, pad_prev, m, first)
                torch.cuda.synchronize(dev)
                cg_t.append((time.perf_counter() - t0) * 1000.0)
            p50_cg = float(np.percentile(cg_t, 50))
            assert p50_cg < 0.4, f"H5 CUDA-Graph all-4 latency failed: p50={p50_cg:.4f}ms >= 0.4ms"


def test_step_rt_and_cudagraph_multi_tick_attempt_state_parity():
    """Verify multi-tick parity (< 1e-5) between stateful `attempt_ctx + attempt_mem.unroll`,
    `QuasimetricModule.step_rt`, and `QuasimetricRTGraph` across event accumulation, natural
    death boundaries (`died=True, first=False`), and session hard resets (`first=True`)."""
    torch.manual_seed(17)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    prev_tf32 = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32) if dev.type == "cuda" else None
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    try:
        _run_step_rt_and_cudagraph_parity(dev)
    finally:
        if prev_tf32 is not None:
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = prev_tf32


def _run_step_rt_and_cudagraph_parity(dev):
    N, T = 8, 7
    mod = QuasimetricModule(d_model=384, d_mem=256, stick_n=41, n_buttons=9, n_events=3, use_frame_enc=False).to(dev).eval()
    # Non-zero frozen weights on context/memory projections so any AttemptState drop causes large divergence
    with torch.no_grad():
        mod.attempt_ctx.out.weight.normal_(0.0, 0.25)
        mod.attempt_mem.mem_out.weight.normal_(0.0, 0.25)
        mod.attempt_mem.death_proj.bias[:256].fill_(0.5)

    h_seq = torch.randn(N, T, 384, device=dev)
    g_seq = torch.randn(N, T, 3, 256, device=dev)
    base_lg_seq = torch.randn(N, T, 51, device=dev)
    ev_seq = torch.zeros(N, T, 3, device=dev)
    ev_seq[:, 1, 1] = 2.5   # progress in attempt 0
    ev_seq[:, 2, 2] = 4.0   # hurt in attempt 0 (accumulates before death at t=3)
    ev_seq[:, 3, 2] = 1.5   # hurt on death tick
    ev_seq[:, 4, 0] = 3.0   # objective on attempt 1
    u_seq = torch.randn(N, T, device=dev) * 0.5
    pad_seq = torch.zeros(N, T, 10, dtype=torch.uint8, device=dev)
    pad_seq[:, :, 0] = 20
    first_seq = torch.zeros(N, T, dtype=torch.bool, device=dev)
    first_seq[:, 0] = True
    first_seq[0::2, 5] = True  # half the bodies hit a session hard-reset at t=5
    died_seq = torch.zeros(N, T, dtype=torch.bool, device=dev)
    died_seq[:, 3] = True      # all bodies die naturally at t=3 (attempt 0 -> 1)
    died_seq[1::2, 5] = True   # remaining bodies die naturally again at t=5 (attempt 1 -> 2)

    # 1. Reference: compute exact attempt_idx sequence, feed into attempt_ctx, then unroll attempt_mem
    att_idx_ref = torch.zeros(N, T, dtype=torch.long, device=dev)
    cur_idx = torch.zeros(N, dtype=torch.long, device=dev)
    for t in range(T):
        f_t = first_seq[:, t]
        d_t = died_seq[:, t] & ~f_t
        cur_idx = torch.where(f_t, torch.zeros_like(cur_idx), cur_idx + d_t.long())
        att_idx_ref[:, t] = cur_idx

    with torch.no_grad():
        z_ctx_ref = mod.attempt_ctx(ev_seq, died_seq, u_seq, pad_seq, g_seq, attempt_idx=att_idx_ref, first=first_seq)
        h_ref, m_ref, idx_unroll = mod.attempt_mem.unroll(h_seq + z_ctx_ref, torch.zeros(N, 256, device=dev), first_seq, died_seq, ev_seq)
        assert torch.equal(idx_unroll, att_idx_ref)

        # 2. Eager `step_rt` loop threading `AttemptState`
        m_rt = torch.zeros(N, 256, device=dev)
        st_rt = AttemptState.zeros(N, 3, device=dev)
        h_rt_list, m_rt_list, idx_rt_list = [], [], []
        for t in range(T):
            _, _, _, h_t, m_rt, st_rt = mod.step_rt(
                h_seq[:, t], g_seq[:, t], base_lg_seq[:, t],
                ev_seq[:, t], died_seq[:, t], u_seq[:, t], pad_seq[:, t],
                m_rt, first_seq[:, t], attempt_state=st_rt,
            )
            h_rt_list.append(h_t)
            m_rt_list.append(m_rt)
            idx_rt_list.append(st_rt.attempt_idx.clone())
        h_rt = torch.stack(h_rt_list, dim=1)
        m_rt_all = torch.stack(m_rt_list, dim=1)
        idx_rt = torch.stack(idx_rt_list, dim=1)

        assert torch.equal(idx_rt, att_idx_ref), "step_rt attempt_idx mismatch"
        assert torch.allclose(h_rt, h_ref, atol=1e-5), f"step_rt h mismatch: {(h_rt - h_ref).abs().max()}"
        assert torch.allclose(m_rt_all, m_ref, atol=1e-5), f"step_rt m mismatch: {(m_rt_all - m_ref).abs().max()}"

        # Verify expected attempt_idx transitions: 0 -> 1 at t=3; even resets to 0 at t=5, odd increments to 2 at t=5
        assert (idx_rt[:, 3] == 1).all()
        assert (idx_rt[0::2, 5] == 0).all()
        assert (idx_rt[1::2, 5] == 2).all()

        # 3. CUDA Graph `QuasimetricRTGraph` implicit stateful carry parity (fp32 exact + bf16 tight)
        if dev.type == "cuda":
            rt_graph = QuasimetricRTGraph(mod, n_bodies=N, device=dev, dtype=torch.float32)
            m_cg = torch.zeros(N, 256, device=dev)
            h_cg_list, m_cg_list, idx_cg_list = [], [], []
            for t in range(T):
                _, _, _, h_t, m_next, st_cg = rt_graph(
                    h_seq[:, t], g_seq[:, t], base_lg_seq[:, t],
                    ev_seq[:, t], died_seq[:, t], u_seq[:, t], pad_seq[:, t],
                    m_cg, first_seq[:, t],
                )
                h_cg_list.append(h_t.clone())
                m_cg = m_next.clone()
                m_cg_list.append(m_cg)
                idx_cg_list.append(st_cg.attempt_idx.clone())
            h_cg = torch.stack(h_cg_list, dim=1)
            m_cg_all = torch.stack(m_cg_list, dim=1)
            idx_cg = torch.stack(idx_cg_list, dim=1)
            assert torch.equal(idx_cg, att_idx_ref), "QuasimetricRTGraph attempt_idx mismatch"
            assert torch.allclose(h_cg, h_ref, atol=1e-5), f"QuasimetricRTGraph h mismatch: {(h_cg - h_ref).abs().max()}"
            assert torch.allclose(m_cg_all, m_ref, atol=1e-5), f"QuasimetricRTGraph m mismatch: {(m_cg_all - m_ref).abs().max()}"

            # Also check bf16 CUDA Graph matches bf16 eager step_rt to < 1e-5 across all 7 ticks!
            rt_graph_bf = QuasimetricRTGraph(mod, n_bodies=N, device=dev, dtype=torch.bfloat16)
            m_eb, m_cb = torch.zeros(N, 256, device=dev), torch.zeros(N, 256, device=dev)
            st_eb = AttemptState.zeros(N, 3, device=dev)
            with torch.autocast("cuda", torch.bfloat16):
                for t in range(T):
                    oe = mod.step_rt(
                        h_seq[:, t], g_seq[:, t], base_lg_seq[:, t],
                        ev_seq[:, t], died_seq[:, t], u_seq[:, t], pad_seq[:, t],
                        m_eb, first_seq[:, t], attempt_state=st_eb,
                    )
                    oc = rt_graph_bf(
                        h_seq[:, t], g_seq[:, t], base_lg_seq[:, t],
                        ev_seq[:, t], died_seq[:, t], u_seq[:, t], pad_seq[:, t],
                        m_cb, first_seq[:, t],
                    )
                    torch.cuda.synchronize(dev)
                    for a, b in zip(oe[:5], oc[:5]):
                        assert torch.allclose(a, b, atol=1e-5), f"bf16 CG parity mismatch at t={t}: {(a - b).abs().max()}"
                    assert torch.equal(oe[5].attempt_idx, oc[5].attempt_idx)
                    assert torch.allclose(oe[5].attempt_ev, oc[5].attempt_ev, atol=1e-5)
                    m_eb, st_eb = oe[4], oe[5]
                    m_cb = oc[4].clone()


def test_real_tape_attempt_extraction_plumbing():
    """Plumbing check on real One-v5/leg2 tape if present on disk (strictly H1 pixel-sensed)."""
    tape_dir = Path("/home/yezus/agent/runs/lab/One-v5/20261126/leg2/pool/A1-dd70a923")
    if not tape_dir.exists():
        pytest.skip("Real tape not present on this host")
    from couch.agent.one import Tape

    tp = Tape(str(tape_dir))
    multi = None
    for b in range(min(tp.n, 32)):
        atts = extract_attempts_from_tape(tp, body=b, fields=("pad", "ev", "lit", "ok", "first", "cut", "lid"), min_len=16)
        if len(atts) >= 3:
            multi = atts
            break
    assert multi is not None, "Expected at least one body with >=3 natural attempts on real leg2 tape"
    stitched = stitch_attempts(multi, total_len=192, rng=np.random.default_rng(0), tail_len=48, max_attempts=3)
    assert len(stitched["lit"]) == 192
    assert bool(stitched["first"][0]) is True
    assert not stitched["first"][1:].any()
    assert int(stitched["died"].sum()) == 2, f"Expected 2 internal death seams for 3 stitched attempts, got {int(stitched['died'].sum())}"
    assert int(stitched["attempt_idx"].max()) == 2


# ---------------------------------------------------------------------------
# 5. One-v7 Breakthrough B: SubgoalProposer (H7), goal_progress, Multi-Horizon GP, RT Latency
# ---------------------------------------------------------------------------


def test_subgoal_proposer_loss_gradients_sc_conditioning_and_h7_frozen_enforcement():
    """Verify:
    1. SubgoalProposer predicts K_prop=4 on-manifold subgoal candidates + logits with finite gradients.
    2. Changing pixel-sensed HUD counters `sc` (e.g. Star 1 vs Star 2) shifts proposed subgoals.
    3. H7 Enforcement: `QuasimetricModule.resolve_goal(..., frozen=True)` and `step_rt(..., frozen=True)`
       STRICTLY IGNORE any external archive goal and use ONLY internal `SubgoalProposer` weights!
    """
    torch.manual_seed(21)
    mod = QuasimetricModule(d_model=64, d_mem=32, stick_n=41, n_buttons=9, n_sc=8, k_prop=4, n_components=8, dim_per_component=4)
    B = 24
    h_s = torch.randn(B, 64)
    sc_1 = torch.zeros(B, 8)
    sc_2 = torch.zeros(B, 8)
    sc_2[:, 0] = 2.0  # e.g. different star/objective count in HUD!
    u_now = mod.encode(h_s).detach()
    u_tgt = mod.encode(torch.randn(B, 64)).detach()
    u_stalled = u_now + torch.randn_like(u_now) * 0.02

    loss, st = mod.subgoal_proposer.proposer_loss(
        mod.reach, h_s, sc_1, u_tgt, u_now=u_now, u_stalled=u_stalled, sample_weight=torch.rand(B) + 0.5,
    )
    assert torch.isfinite(loss)
    loss.backward()
    for name, p in mod.subgoal_proposer.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on subgoal_proposer.{name}"
    assert "sp_gap" in st and "sp_acc" in st and "sp_mode_ent" in st and "sp_rad" in st and "sp_beat_id" in st

    # Guard against Defect 1 shortcut: w_steer > 0 MUST refuse pi_beta_probs=None or missing pad_a!
    p_stick = F.softmax(torch.randn(B, 41), dim=-1)
    p_btn = torch.sigmoid(torch.randn(B, 9))
    pi_beta = torch.cat([p_stick, p_btn], dim=-1)
    pad_a = torch.zeros(B, 10, dtype=torch.uint8)
    pad_a[:, 0] = torch.randint(0, 41, (B,), dtype=torch.uint8)
    u_next = mod.encode(torch.randn(B, 64)).detach()
    with pytest.raises(ValueError, match="pi_beta_probs"):
        mod.subgoal_proposer.proposer_loss(
            mod.reach, h_s, sc_1, u_tgt, u_now=u_now, goal_policy=mod.goal_policy, pad_a=pad_a, pi_beta_probs=None, w_steer=1.0,
        )
    with pytest.raises(ValueError, match="pad_a"):
        mod.subgoal_proposer.proposer_loss(
            mod.reach, h_s, sc_1, u_tgt, u_now=u_now, goal_policy=mod.goal_policy, pad_a=None, pi_beta_probs=pi_beta, w_steer=1.0,
        )

    # Verify live-path (+pi_beta) optional w_steer locally freezes goal_policy (zero gp grad, preserves gp.training)
    mod.zero_grad()
    mod.goal_policy.train()
    with torch.no_grad():
        mod.goal_policy.out_head.weight.normal_(0.0, 0.05)
    loss_st, st2 = mod.subgoal_proposer.proposer_loss(
        mod.reach, h_s, sc_1, u_tgt, u_now=u_now, u_next=u_next, u_rad_tgt=u_next,
        goal_policy=mod.goal_policy, pad_a=pad_a, pi_beta_probs=pi_beta, w_rad=1.0, w_steer=1.0,
    )
    assert torch.isfinite(loss_st) and st2["sp_steer"] > 0.0 and st2["sp_rad"] >= 0.0
    loss_st.backward()
    assert mod.goal_policy.training is True, "proposer_loss must restore goal_policy.training flag"
    for name, p in mod.goal_policy.named_parameters():
        assert p.grad is None, f"Locally frozen goal_policy.{name} must receive ZERO gradient from proposer_loss!"
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in mod.subgoal_proposer.parameters())

    # HUD counter sensitivity check (Star 1 vs Star 2 selects different subgoal features)
    mod.eval()
    with torch.no_grad():
        o1 = mod.propose_subgoal(h_s, sc_1)
        o2 = mod.propose_subgoal(h_s, sc_2)
        assert o1["z_cands"].shape == (B, 4, 3, 32)
        assert o1["z_g"].shape == (B, 3, 32)
        assert (o1["z_cands"] - o2["z_cands"]).abs().mean().item() > 1e-4

        # H7 Falsifier: pass poisoned external archive goal -> frozen=True MUST strictly ignore it!
        poison_ext = torch.full((B, 3, 32), 777.0)
        z_frozen, src_frozen = mod.resolve_goal(h_s, sc_1, external_goal=poison_ext, frozen=True)
        assert src_frozen == "internal_proposer"
        assert torch.allclose(z_frozen, o1["z_g"], atol=1e-6), "frozen=True leaked external archive goal!"

        # Training mode (frozen=False) uses external frontier goal where has_external=True
        has_ext = torch.arange(B) % 2 == 0
        z_hyb, src_hyb = mod.resolve_goal(h_s, sc_1, external_goal=poison_ext, has_external=has_ext, frozen=False)
        assert src_hyb == "hybrid_frontier_proposer"
        assert torch.allclose(z_hyb[has_ext], poison_ext[has_ext])
        assert torch.allclose(z_hyb[~has_ext], o1["z_g"][~has_ext])

        # step_rt(..., frozen=True) must also completely ignore poison_ext
        base_lg = torch.randn(B, 51)
        ev = torch.zeros(B, 3)
        died = torch.zeros(B, dtype=torch.bool)
        u_prev = torch.zeros(B)
        pad_prev = torch.zeros(B, 10, dtype=torch.uint8)
        m = torch.zeros(B, 32)
        first = torch.zeros(B, dtype=torch.bool)
        out_f1 = mod.step_rt(h_s, poison_ext, base_lg, ev, died, u_prev, pad_prev, m, first, sc=sc_1, frozen=True)
        out_f2 = mod.step_rt(h_s, None, base_lg, ev, died, u_prev, pad_prev, m, first, sc=sc_1, frozen=True)
        for a, b in zip(out_f1[:5], out_f2[:5]):
            assert torch.allclose(a, b, atol=1e-6), "step_rt(frozen=True) must ignore external g_emb!"


def test_goal_progress_axioms_broadcast_and_planner_latency():
    """Verify exact `goal_progress(u_now, u_next, u_g) = d(u_now, u_g) - d(u_next, u_g)` for both
    paired and `[N, K_cand, S, D_q]` GumbelPlanner branch shapes, and `< 0.1 ms` GPU latency."""
    torch.manual_seed(22)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    mod = QuasimetricModule(d_model=384, d_mem=256, stick_n=41, n_buttons=9).to(dev).eval()
    N, K_cand = 24, 16
    u_now = mod.encode(torch.randn(N, 384, device=dev))
    u_next = mod.encode(torch.randn(N, K_cand, 384, device=dev))
    u_g = mod.encode(torch.randn(N, 384, device=dev))

    with torch.no_grad():
        # Exact identity checks
        p_zero = mod.goal_progress(u_now, u_now, u_g)
        assert torch.allclose(p_zero, torch.zeros_like(p_zero), atol=1e-6)
        p_arrived = mod.goal_progress(u_now, u_g, u_g)
        assert torch.allclose(p_arrived, mod.distance(u_now, u_g), atol=1e-5)

        # Exact match against manual d(u_now, u_g) - d(u_next, u_g) across K_cand branches
        prog = mod.goal_progress(u_now, u_next, u_g)
        assert prog.shape == (N, K_cand)
        ref = mod.distance(u_now, u_g).unsqueeze(-1) - mod.distance(u_next, u_g.unsqueeze(1).expand_as(u_next))
        assert torch.allclose(prog, ref, atol=1e-5)

        # Flat embedding compatibility
        prog_flat = mod.goal_progress(u_now.reshape(N, -1), u_next.reshape(N, K_cand, -1), u_g.reshape(N, -1))
        assert torch.allclose(prog, prog_flat, atol=1e-5)

        if dev.type == "cuda":
            # Measure CUDA-graphed goal_progress inside GumbelPlanner-style hot path (< 0.1 ms for K=8, <= 0.15 ms for K=16)
            u_n_buf = u_now.clone()
            u_x_buf = u_next[:, :8].clone()
            u_g_buf = u_g.clone()
            with torch.cuda.device(dev):
                s = torch.cuda.Stream(device=dev)
                s.wait_stream(torch.cuda.current_stream(dev))
                with torch.cuda.stream(s), torch.autocast("cuda", torch.bfloat16):
                    for _ in range(3):
                        mod.goal_progress(u_n_buf, u_x_buf, u_g_buf)
                torch.cuda.current_stream(dev).wait_stream(s)
                g_prog = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g_prog), torch.autocast("cuda", torch.bfloat16):
                    prog_cg = mod.goal_progress(u_n_buf, u_x_buf, u_g_buf)
                for _ in range(30):
                    g_prog.replay()
                torch.cuda.synchronize(dev)
                assert torch.allclose(prog_cg, prog[:, :8], atol=1e-4)
                ts_cg = []
                for _ in range(200):
                    t0 = time.perf_counter()
                    g_prog.replay()
                    torch.cuda.synchronize(dev)
                    ts_cg.append((time.perf_counter() - t0) * 1000.0)
            p50_cg = float(np.percentile(ts_cg, 50))
            assert p50_cg < 0.10, f"goal_progress CG (N=24, K=8) p50={p50_cg:.4f}ms >= 0.10ms!"


def test_multi_horizon_goal_loss_excludes_forced_and_trains_0p5s_to_10s():
    """Verify multi_horizon_goal_loss covers 0.5s-10s horizons, excludes forced exploration draws,
    and produces finite gradients with exact pi_beta cancellation."""
    torch.manual_seed(23)
    mod = QuasimetricModule(d_model=64, d_mem=32, stick_n=41, n_buttons=8, n_sc=8, n_components=8, dim_per_component=4)
    B, L = 8, 128
    h_seq = torch.randn(B, L, 64)
    pad_seq = torch.zeros(B, L, 9, dtype=torch.uint8)
    pad_seq[..., 0] = torch.randint(0, 41, (B, L), dtype=torch.uint8)
    pad_seq[..., 1:] = torch.randint(0, 2, (B, L, 8), dtype=torch.uint8)
    p_s = F.softmax(torch.randn(B, L, 41), dim=-1)
    p_b = torch.sigmoid(torch.randn(B, L, 8))
    p_sw = torch.full((B, L, 1), 0.35)
    # Mark first half of batch as forced draws (DRAWN=0.995) -> must be excluded cleanly!
    p_sw[:4] = 0.995
    mu_seq = torch.cat([p_s, p_b, p_sw], dim=-1)
    lit_seq = torch.ones(B, L, dtype=torch.bool)
    fresh_seq = torch.ones(B, L, dtype=torch.bool)
    seam_seq = torch.zeros(B, L, dtype=torch.long)

    loss, st = mod.goal_policy.multi_horizon_goal_loss(
        mod.reach, h_seq, pad_seq, mu_seq, lit_seq, fresh_seq, seam_seq,
        horizons_ticks=(5, 15, 35, 70, 100), max_anchors=64,
    )
    assert torch.isfinite(loss)
    assert st["gp_mh_n"] > 0 and st["gp_mh_delta_mean"] > 15.0
    loss.backward()
    for name, p in mod.goal_policy.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {name}"


def test_falsifier_subgoal_proposer_shuffled_collapses_steering_lift_to_zero():
    """Adversarial falsifier: when SubgoalProposer -> GoalPolicyHead steers matched actions with
    strong positive log-prob & cosine lift, shuffling z_g across states MUST collapse lift to ~0."""
    torch.manual_seed(24)
    from couch.adapter.base import stick_dir

    B, stick_n, n_btn = 1024, 41, 9
    mod = QuasimetricModule(d_model=32, d_mem=16, stick_n=stick_n, n_buttons=n_btn, n_sc=8, k_prop=4, n_components=8, dim_per_component=4)
    d_goal = mod.reach.flat_dim  # 3 * 32 = 96
    with torch.no_grad():
        for p in mod.goal_policy.parameters():
            p.zero_()
        for m in mod.goal_policy.modules():
            if isinstance(m, qm.RMSNorm):
                m.weight.fill_(1.0)
        # Exact orthogonal one-hot goal directions per stick cell (survives GELU cleanly without saturation)
        W_dir = torch.eye(stick_n, d_goal)
        mod.goal_policy.g_film.weight[256:256 + d_goal, d_goal:2 * d_goal].copy_(torch.eye(d_goal))
        mod.goal_policy.fc_hid.weight[:d_goal, :d_goal].copy_(torch.eye(d_goal))
        mod.goal_policy.out_head.weight[:stick_n, :d_goal].copy_(4.0 * W_dir)

    p_stick = torch.full((B, stick_n), 0.2 / (stick_n - 1))
    p_stick[:, 12] = 0.8
    mu = torch.cat([p_stick, torch.full((B, n_btn), 0.1)], dim=-1)
    h_s = torch.zeros(B, 32)
    u_s = torch.zeros(B, 3, 32)
    a_true = torch.arange(B) % stick_n
    z_g = (W_dir[a_true] * 2.0).view(B, 3, 32)

    xy = torch.tensor([[stick_dir(c)[0] if stick_dir(c)[2] else 0.0, stick_dir(c)[1] if stick_dir(c)[2] else 0.0] for c in range(stick_n)])
    moving = a_true != 12

    with torch.no_grad():
        o_match = mod.goal_logits(h_s, u_s, z_g, pi_beta_probs=mu)
        lp_m = F.log_softmax(o_match["stick_logits"], dim=-1).gather(-1, a_true[:, None]).squeeze(-1)
        p_m = F.softmax(o_match["stick_logits"], dim=-1)
        cos_m = (F.normalize(p_m @ xy, dim=-1, eps=1e-6) * xy[a_true]).sum(-1)

        shuf_lps, shuf_coss = [], []
        for s_p in (1, 2, 3, 4):
            perm = torch.randperm(B, generator=torch.Generator().manual_seed(s_p))
            o_sh = mod.goal_logits(h_s, u_s, z_g[perm], pi_beta_probs=mu)
            lp_s = F.log_softmax(o_sh["stick_logits"], dim=-1).gather(-1, a_true[:, None]).squeeze(-1)
            p_s = F.softmax(o_sh["stick_logits"], dim=-1)
            cos_s = (F.normalize(p_s @ xy, dim=-1, eps=1e-6) * xy[a_true]).sum(-1)
            shuf_lps.append(lp_s)
            shuf_coss.append(cos_s)
        lp_sh = torch.stack(shuf_lps).mean(0)
        cos_sh = torch.stack(shuf_coss).mean(0)

        assert float((lp_m - lp_sh).mean()) > 1.5
        assert float((cos_m[moving] - cos_sh[moving]).mean()) > 0.35

        # Shuffling matched goal too -> lift between two independent shuffles collapses to ~0!
        perm_a = torch.randperm(B, generator=torch.Generator().manual_seed(99))
        o_sh_a = mod.goal_logits(h_s, u_s, z_g[perm_a], pi_beta_probs=mu)
        lp_sh_a = F.log_softmax(o_sh_a["stick_logits"], dim=-1).gather(-1, a_true[:, None]).squeeze(-1)
        assert abs(float((lp_sh_a - lp_sh).mean())) < 0.08


def test_h5_frozen_subgoal_goal_policy_progress_under_0p5ms_and_cudagraph():
    """H5 Gate 3: `SubgoalProposer + GoalPolicyHead + goal_progress` for N=24 RT bodies in bf16
    MUST run in `< 0.5 ms` on GPU with bit-exact CUDA Graph parity (including non-zero cuda:1 if present)."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for H5 GPU latency benchmark")

    devices = [torch.device("cuda:0")]
    if torch.cuda.device_count() > 1:
        devices.append(torch.device("cuda:1"))

    N = 24
    for dev in devices:
        mod = QuasimetricModule(d_model=384, d_mem=256, stick_n=41, n_buttons=9, n_sc=8, k_prop=4).to(dev).eval()
        h = torch.randn(N, 384, device=dev)
        sc = torch.randn(N, 8, device=dev)
        base_lg = torch.randn(N, 51, device=dev)
        u_next = torch.randn(N, 3, 256, device=dev)

        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            ref = mod.step_goal_rt(h, sc, base_lg, u_next, beta_g=1.0)
            for t in ref:
                assert torch.isfinite(t).all()

            fg = FrozenGoalRTGraph(mod, n_bodies=N, n_candidates=1, device=dev, dtype=torch.bfloat16, beta_g=1.0)
            cg = fg(h, sc, base_lg, u_next)
            torch.cuda.synchronize(dev)
            for a, b in zip(ref, cg):
                assert torch.allclose(a, b, atol=1e-5), f"FrozenGoalRTGraph mismatch on {dev}: {(a - b).abs().max()}"

            # Verify default clone=True prevents consecutive calls from aliasing static CUDA Graph buffers!
            h2 = torch.randn_like(h)
            cg_first_snap = tuple(t.clone() for t in cg)
            cg2 = fg(h2, sc, base_lg, u_next)
            torch.cuda.synchronize(dev)
            for s0, c0 in zip(cg_first_snap, cg):
                assert torch.equal(s0, c0), "FrozenGoalRTGraph default call aliased previous output buffers!"
            assert not torch.allclose(cg[0], cg2[0]), "Distinct inputs should produce distinct subgoals"

            # Benchmark CUDA Graph latency (default clone=True MUST STILL be << 0.5 ms!)
            for _ in range(30):
                fg(h, sc, base_lg, u_next)
            torch.cuda.synchronize(dev)
            cg_t = []
            for _ in range(150):
                t0 = time.perf_counter()
                fg(h, sc, base_lg, u_next)
                torch.cuda.synchronize(dev)
                cg_t.append((time.perf_counter() - t0) * 1000.0)
            p50_cg = float(np.percentile(cg_t, 50))
            assert p50_cg < 0.5, f"FrozenGoalRTGraph p50={p50_cg:.4f}ms >= 0.5ms on {dev}"

            # Also check frozen QuasimetricRTGraph on dev (with internal SubgoalProposer + non-aliasing!)
            ev = torch.zeros(N, 3, device=dev)
            died = torch.zeros(N, dtype=torch.bool, device=dev)
            u_prev = torch.zeros(N, device=dev)
            pad_prev = torch.zeros(N, 10, dtype=torch.uint8, device=dev)
            m = torch.zeros(N, 256, device=dev)
            first = torch.zeros(N, dtype=torch.bool, device=dev)
            ref_rt = mod.step_rt(h, None, base_lg, ev, died, u_prev, pad_prev, m, first, sc=sc, frozen=True)
            rt_g = QuasimetricRTGraph(mod, n_bodies=N, device=dev, dtype=torch.bfloat16, frozen=True)
            cg_rt = rt_g(h, None, base_lg, ev, died, u_prev, pad_prev, m, first, sc=sc)
            torch.cuda.synchronize(dev)
            for a, b in zip(ref_rt[:5], cg_rt[:5]):
                assert torch.allclose(a, b, atol=1e-5), f"Frozen QuasimetricRTGraph mismatch on {dev}: {(a - b).abs().max()}"
            rt_snap = cg_rt[3].clone()
            _ = rt_g(h2, None, base_lg, ev, died, u_prev, pad_prev, m, first, sc=sc)
            torch.cuda.synchronize(dev)
            assert torch.equal(rt_snap, cg_rt[3]), "QuasimetricRTGraph default call aliased previous output buffers!"
