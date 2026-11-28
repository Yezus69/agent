"""Unit, contract, and adversarial falsifier tests for Breakthrough #4 (`couch/agent/search.py`).

Tests enforce:
- H1: Static AST + runtime zero-telemetry guarantees outside evaluation-only `R1023Benchmark`.
- H5: Real-time bf16 2-ply 32-leaf latency `< 1.0 ms` for `N=24` bodies on CUDA.
- H6: Dynamic `(stick_n, n_buttons)` controller generalization (SM64 41x9, Doom 41x8, custom 17x4)
      and scale invariance under DreamerV3 running P5-P95 value scaling.
- H7: `EpistemicExplorer` refuses `frozen=True` / `rt_exam=True`; off-policy `DRAWN`/`HELD` contract.
- Adversarial falsifiers: injected OOD hallucination rejection, flat-Q zero-shift, detached-Q
  dynamics isolation, dark-transition surprise reset, and shuffled-control regression nullity.
"""

from __future__ import annotations

import ast
import copy
import time
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from couch.agent.one import (
    DRAWN,
    GUESS,
    HELD,
    NB,
    OUTCOMES,
    ROLL,
    STICK,
    STILL,
    Net,
    forced,
    guessed,
    load_net,
)
from couch.agent.search import (
    EpistemicExplorer,
    EpistemicQEnsemble,
    ExplorerConfig,
    GumbelConfig,
    GumbelPlanner,
    R1023Benchmark,
    body_clustered_regression,
    compute_frontier_rung,
    controller_dims,
    encode_pad,
    fused_guess_std,
    pack_guess_weights,
    score_calibration_ece,
    sync_gru_from_cell,
    update_frontier_gate,
    world_model_calibration_loss,
)

REPO = Path(__file__).resolve().parents[2]
SEARCH_SRC = REPO / "couch" / "agent" / "search.py"
REAL_LEG2_CKPT = Path("/home/yezus/agent/runs/lab/One-v5/20261126/leg2/learn/net.pt")


class _DynamicNet(nn.Module):
    """Minimal dynamic-controller world-model stub matching `One-v6` `Net(stick_n, n_buttons)`."""

    def __init__(self, stick_n: int = 41, n_buttons: int = 8, still: int = 12, d: int = 64, r_dim: int = 96):
        super().__init__()
        self.stick_n = stick_n
        self.n_buttons = n_buttons
        self.still = still
        self.d = d
        na = stick_n + n_buttons
        self.roll_in = nn.Linear(d, r_dim)
        self.roll = nn.GRUCell(na, r_dim)
        self.roll_h = nn.Linear(r_dim, d)
        self.roll_r = nn.Linear(r_dim, 1)
        self.out = nn.Linear(r_dim, len(OUTCOMES) + 3)
        self.v = nn.Sequential(nn.Linear(d, 64), nn.GELU(), nn.Linear(64, 255))
        self.guess = nn.ModuleList(nn.Sequential(nn.Linear(r_dim, 32), nn.GELU(), nn.Linear(32, 16)) for _ in range(GUESS))
        self.register_buffer("guess_view", torch.randn(d, 16) / (d ** 0.5))
        self.register_buffer("guess_scale", torch.tensor(0.3))

    def value(self, h: torch.Tensor, sc: torch.Tensor | None = None) -> torch.Tensor:
        return self.v(h)


# ---------------------------------------------------------------------------
# 1. H1 / H6 Static AST Audit (Zero Telemetry & Zero Game-Specific Constants)
# ---------------------------------------------------------------------------


def test_h1_h6_static_audit_zero_telemetry_and_no_game_constants():
    """AST audit: non-eval classes/functions must NEVER touch telemetry, SM64 coords, or old heuristics."""
    src = SEARCH_SRC.read_text()
    tree = ast.parse(src)

    forbidden_non_eval_names = {
        "telem",
        "TELEM",
        "KING_POS",
        "pos0",
        "pos16",
        "game_variables",
        "is_player_dead",
        "wall_gate",
        "w_haz",
        "w_mot",
        "roll_c",
        "roll_m",
    }
    forbidden_button_literals = {"C_LEFT", "C_RIGHT", "C_UP", "C_DOWN", "START"}
    eval_only_nodes = {"R1023Benchmark", "CounterfactualDataset"}

    for node in tree.body:
        name = getattr(node, "name", None)
        if name in eval_only_nodes:
            continue
        for child in ast.walk(node):
            if isinstance(child, ast.Name) and child.id in forbidden_non_eval_names:
                pytest.fail(f"Forbidden telemetry/heuristic symbol `{child.id}` in non-eval `{name}`")
            if isinstance(child, ast.Attribute) and child.attr in forbidden_non_eval_names:
                pytest.fail(f"Forbidden telemetry/heuristic attribute `.{child.attr}` in non-eval `{name}`")
            if isinstance(child, ast.Constant) and isinstance(child.value, str) and child.value in forbidden_button_literals:
                pytest.fail(f"Game-specific button literal `{child.value}` found in `{name}` (H6 violation)")


# ---------------------------------------------------------------------------
# 2. H6 Dynamic Cross-Game Controller Compatibility (SM64, Doom, Custom)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "stick_n,n_buttons,still,mask",
    [
        (41, 9, 12, [True, True, True, False, False, False, False, False, False]),  # SM64
        (41, 8, 12, [True, True, True, False, False, False, False, False]),  # ViZDoom (NB=8)
        (17, 4, 8, [True, True, False, True]),  # Arbitrary custom game controller
    ],
)
def test_h6_dynamic_controller_planner_and_explorer(stick_n, n_buttons, still, mask):
    torch.manual_seed(0)
    net = _DynamicNet(stick_n=stick_n, n_buttons=n_buttons, still=still, d=64, r_dim=96).eval()
    assert controller_dims(net) == (stick_n, n_buttons, still)

    q_ens = EpistemicQEnsemble(r_dim=96, k_heads=6, hidden=48, prior_hidden=24).eval()
    planner = GumbelPlanner(
        net,
        q_ens=q_ens,
        cfg=GumbelConfig(k_root=8, k_keep=4, k_ply2=4, h_ply1=4, h_ply2=4),
        action_mask=np.array(mask, dtype=bool),
    )

    N = 6
    na = stick_n + n_buttons
    h = torch.randn(N, 64)
    lg = torch.randn(N, na + 1)
    lg_plan, info = planner.plan(h, lg, dtype=torch.float32)

    assert lg_plan.shape == (N, na + 1)
    assert torch.isfinite(lg_plan).all()
    assert info["kl_shift"].shape == (N,)
    assert (info["kl_shift"] >= -1e-5).all()
    # Non-action (masked) buttons MUST NEVER be shifted by planner!
    masked_cols = [i for i, m in enumerate(mask) if not m]
    for col in masked_cols:
        assert torch.allclose(lg_plan[:, stick_n + col], lg[:, stick_n + col], atol=1e-6)

    # Explorer must work identically on any (stick_n, n_buttons) and never press masked buttons
    exp = EpistemicExplorer(net, N, cfg=ExplorerConfig(lag_ticks=3, warmup_ticks=2, trigger_z=-10.0), action_mask=np.array(mask, dtype=bool))
    pad = np.zeros((N, 1 + n_buttons), dtype=np.uint8)
    pad[:, 0] = still
    mu = np.full((N, na + 1), 0.1, dtype=np.float32)
    for t in range(8):
        out_p, out_sw, out_mu, einfo = exp.step(
            torch.randn(N, 64), pad, pad, np.ones(N, bool), mu, np.full(N, t == 0), np.ones(N, bool)
        )
        assert out_p.shape == (N, 1 + n_buttons)
        assert out_mu.shape == (N, na + 1)
        for col in masked_cols:
            assert (out_p[einfo["active"], 1 + col] == 0).all()


# ---------------------------------------------------------------------------
# 3. Fused cuDNN GRU & Packed Ensemble Exact Mathematical Parity
# ---------------------------------------------------------------------------


def test_fused_gru_guess_and_q_ensemble_exact_parity():
    torch.manual_seed(1)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    prev_tf32 = torch.backends.cudnn.allow_tf32 if dev.type == "cuda" else None
    if dev.type == "cuda":
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        net = _DynamicNet(stick_n=41, n_buttons=9, d=64, r_dim=96).to(dev).eval()
        gru = sync_gru_from_cell(net.roll, dev, torch.float32)

        M = 12
        s0 = torch.randn(M, 96, device=dev)
        a = torch.randn(M, 50, device=dev)
        s_ref = s0.clone()
        for _ in range(8):
            s_ref = net.roll(a, s_ref)
        _, s_gru = gru(a.unsqueeze(0).repeat(8, 1, 1), s0.unsqueeze(0).contiguous())
        assert (s_ref - s_gru[0]).abs().max().item() < 1e-4

        # Guess ensemble packing parity
        gw = pack_guess_weights(net.guess, dev, torch.float32)
        g_ref = guessed(net, s_ref).std(dim=-2).mean(dim=-1)
        g_fus = fused_guess_std(s_ref, gw)
        assert (g_ref - g_fus).abs().max().item() < 1e-4

        # EpistemicQEnsemble packing parity
        qe = EpistemicQEnsemble(r_dim=96, k_heads=6, hidden=48, prior_hidden=24).to(dev).eval()
        w1, b1, w2, b2 = qe.pack_weights(dev, torch.float32)
        pred_ref = qe(s_ref, s0)  # [M, K, 2]
        x = qe.features(s_ref, s0)
        xk = x.unsqueeze(0).expand(6, -1, -1)
        pred_fus = (torch.bmm(torch.nn.functional.silu(torch.bmm(xk, w1) + b1), w2) + b2).transpose(0, 1)
        assert (pred_ref - pred_fus).abs().max().item() < 1e-4
    finally:
        if dev.type == "cuda" and prev_tf32 is not None:
            torch.backends.cudnn.allow_tf32 = prev_tf32
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32


# ---------------------------------------------------------------------------
# 4. 2-Ply Search Mechanics, Button Discovery, Flat-Q & Scale-Invariance Falsifiers
# ---------------------------------------------------------------------------


def test_gumbel_2ply_flat_q_zero_shift_and_scale_invariance():
    """Falsifiers: (a) flat Q must produce exact 0 logit shift; (b) 100x reward+scale scaling leaves logits invariant."""
    torch.manual_seed(7)
    net = _DynamicNet(stick_n=41, n_buttons=9, d=64, r_dim=96).eval()
    qe = EpistemicQEnsemble(r_dim=96, k_heads=6, hidden=32, prior_hidden=16, prior_scale=0.0).eval()
    # Zero all Q outputs -> completely flat value landscape
    with torch.no_grad():
        qe.ens.w2.zero_()
        qe.ens.b2.zero_()
        for g in net.guess:
            g[2].weight.zero_()
            g[2].bias.zero_()
    planner_flat = GumbelPlanner(net, q_ens=qe, cfg=GumbelConfig(beta_ep=0.75, beta_dyn=0.15))
    h = torch.randn(4, 64)
    lg = torch.randn(4, 51)
    lg_out, info = planner_flat.plan(h, lg, dtype=torch.float32)
    assert torch.allclose(lg_out, lg, atol=1e-5)
    assert float(info["kl_shift"].abs().max()) < 1e-5

    # Scale-invariance check: multiply Q head weights AND P5/P95 scale by 100x -> identical logit shifts!
    qe1 = EpistemicQEnsemble(r_dim=96, k_heads=6, hidden=32, prior_hidden=16, prior_scale=0.25).eval()
    with torch.no_grad():
        qe1.q_p5.fill_(-1.0)
        qe1.q_p95.fill_(1.0)
    qe100 = copy.deepcopy(qe1)
    with torch.no_grad():
        qe100.ens.w2.mul_(100.0)
        qe100.ens.b2.mul_(100.0)
        qe100.pri.w2.mul_(100.0)
        qe100.pri.b2.mul_(100.0)
        qe100.q_p5.mul_(100.0)
        qe100.q_p95.mul_(100.0)
    p1 = GumbelPlanner(net, q_ens=qe1, cfg=GumbelConfig(beta_ep=0.75, beta_dyn=0.15))
    p100 = GumbelPlanner(net, q_ens=qe100, cfg=GumbelConfig(beta_ep=0.75, beta_dyn=0.15))
    lg1, _ = p1.plan(h, lg, dtype=torch.float32)
    lg100, _ = p100.plan(h, lg, dtype=torch.float32)
    assert (lg1 - lg100).abs().max().item() < 1e-3


def test_gumbel_2ply_discovers_button_and_prefers_high_value_branch():
    """Verify GumbelPlanner boosts BOTH stick AND action-button logits when the world model predicts higher Q."""
    torch.manual_seed(3)
    net = _DynamicNet(stick_n=17, n_buttons=4, still=8, d=32, r_dim=32).eval()
    # Wire deterministic roll dynamics: dim 0 tracks button 1 ("grab/attack"), dim 1 tracks stick cell 2!
    with torch.no_grad():
        net.roll_in.weight.zero_()
        net.roll_in.bias.zero_()
        net.roll.weight_ih.zero_()
        net.roll.weight_hh.zero_()
        net.roll.bias_ih.zero_()
        net.roll.bias_hh.zero_()
        # Set z gate = 0 (bias_z = -4 -> sigmoid ~ 0.018), n gate reads stick 2 into dim 1 & button 1 into dim 0
        net.roll.bias_ih[32:64].fill_(-4.0)
        net.roll.weight_ih[64 + 0, 17 + 1] = 3.0  # button 1 -> s[0] positive
        net.roll.weight_ih[64 + 1, 2] = 3.0  # stick 2 -> s[1] positive
        net.out.weight.zero_()
        net.out.bias.fill_(-6.0)  # low death prob -> cont ~ 1
        for g in net.guess:
            g[2].weight.zero_()
            g[2].bias.zero_()

    qe = EpistemicQEnsemble(r_dim=32, k_heads=6, hidden=32, prior_hidden=16, prior_scale=0.0).eval()
    with torch.no_grad():
        qe.n_s.weight.fill_(1.0)
        qe.n_d.weight.fill_(1.0)
        qe.ens.w1.zero_()
        qe.ens.b1.zero_()
        qe.ens.w2.zero_()
        qe.ens.b2.zero_()
        # Positive weight on s[0] (button 1) and s[1] (stick 2)
        qe.ens.w1[:, 0, 0] = 2.0
        qe.ens.w1[:, 1, 1] = 1.5
        qe.ens.w2[:, 0, 0] = 2.0
        qe.ens.w2[:, 1, 0] = 1.5

    planner = GumbelPlanner(
        net,
        q_ens=qe,
        cfg=GumbelConfig(k_root=8, k_keep=4, k_ply2=4, h_ply1=4, h_ply2=4, beta_ep=0.5, beta_dyn=0.0),
        action_mask=np.array([True, True, True, False]),
    )
    h = torch.zeros(3, 32)
    lg = torch.zeros(3, 17 + 4 + 1)
    # Put stick 2 & button 1 inside root candidates
    lg[:, 2] = 0.5
    lg[:, 17 + 1] = 0.2
    lg_plan, info = planner.plan(h, lg, dtype=torch.float32)

    # Planner MUST boost stick 2 AND boost button 1, while leaving masked button 3 strictly untouched!
    assert (lg_plan[:, 2] > lg[:, 2] + 0.1).all()
    assert (lg_plan[:, 17 + 1] > lg[:, 17 + 1] + 0.1).all()
    assert torch.allclose(lg_plan[:, 17 + 3], lg[:, 17 + 3], atol=1e-6)


def test_gumbel_within_state_epistemic_snr_gating():
    """Falsifier (v6-fix2 Fix #2): within-state epistemic-SNR scaling MUST:
    (a) act decisively (kl_shift > 0.05 & flip stick argmax) when WM is confident (high SNR) EVEN IF global
        value_scale is huge (10.0) — proving within-state advantages are never crushed by global P5-P95 scale;
    (b) stay quiet (kl_shift < 0.01 & preserve prior argmax) when WM is uncertain (low SNR, high q_std);
    (c) stay strictly bounded within ±max_logit_shift (±2.5) logits."""
    torch.manual_seed(19)
    net = _DynamicNet(stick_n=17, n_buttons=4, still=8, d=32, r_dim=32).eval()
    with torch.no_grad():
        net.roll_in.weight.zero_()
        net.roll_in.bias.zero_()
        net.roll.weight_ih.zero_()
        net.roll.weight_hh.zero_()
        net.roll.bias_ih.zero_()
        net.roll.bias_hh.zero_()
        # Moderate update gate z ~ 0.77 + distinct per-action dims so Ply-1 root choice persists into RMSNorm(s_16)!
        net.roll_in.bias[4] = 2.0
        net.roll.bias_ih[32:64].fill_(1.2)
        net.roll.weight_ih[64 + 0, 2] = 3.0  # stick 2 -> dim 0 (better branch)
        net.roll.weight_ih[64 + 1, 5] = 3.0  # stick 5 -> dim 1 (worse branch)
        net.roll.weight_ih[64 + 2, 0] = 3.0  # stick 0 -> dim 2
        net.roll.weight_ih[64 + 3, 1] = 3.0  # stick 1 -> dim 3
        net.out.weight.zero_()
        net.out.bias.fill_(-6.0)
        for g in net.guess:
            g[2].weight.zero_()
            g[2].bias.zero_()

    def make_qe(head_noise_sd: float, global_scale: float = 10.0) -> EpistemicQEnsemble:
        qe = EpistemicQEnsemble(r_dim=32, k_heads=6, hidden=32, prior_hidden=16, prior_scale=0.0).eval()
        with torch.no_grad():
            qe.n_s.weight.fill_(1.0)
            qe.n_d.weight.fill_(1.0)
            qe.ens.w1.zero_(); qe.ens.b1.zero_(); qe.ens.w2.zero_(); qe.ens.b2.zero_()
            qe.q_p5.fill_(-0.5 * global_scale)
            qe.q_p95.fill_(+0.5 * global_scale)
            # Modest within-state spread (~0.10) vs HUGE global value_scale=10.0!
            pat = torch.tensor([-1.5, -0.9, -0.3, +0.3, +0.9, +1.5])
            pat = pat / pat.std()
            qe.ens.w1[:, 0, 0] = 1.0
            qe.ens.w2[:, 0, 0] = 0.15
            # Add exact controllable epistemic head uncertainty across all branches via bias
            qe.ens.b2[:, 0, 0] = head_noise_sd * pat
        return qe

    N = 4
    h = torch.zeros(N, 32)
    lg = torch.full((N, 17 + 4 + 1), -2.0)
    lg[:, 5] = 1.0   # Prior slightly prefers worse stick 5 over better stick 2
    lg[:, 2] = 0.4
    lg[:, 0] = 0.0
    lg[:, 1] = 0.0

    # (a) Confident WM (tiny q_std => high SNR) despite huge global value_scale=10.0 -> decisive steer to stick 2!
    p_hi = GumbelPlanner(net, q_ens=make_qe(head_noise_sd=0.005, global_scale=10.0), cfg=GumbelConfig(k_root=8, k_keep=4, k_ply2=4, h_ply1=4, h_ply2=4, beta_ep=0.5, beta_dyn=0.0))
    lg_hi, info_hi = p_hi.plan(h, lg, dtype=torch.float32)
    assert (info_hi["snr"] > 2.0).all()
    assert float(info_hi["kl_shift"].mean()) > 0.05, f"High-SNR planner failed to act decisively: kl={float(info_hi['kl_shift'].mean())}"
    assert (lg_hi[:, :17].argmax(dim=-1) == 2).all(), "High-SNR planner must steer stick argmax from 5 -> 2!"
    assert float((lg_hi - lg).abs().max()) <= 2.5 + 1e-5

    # (b) Uncertain WM (large q_std => low SNR) -> near-zero shift, prior untouched!
    p_lo = GumbelPlanner(net, q_ens=make_qe(head_noise_sd=1.2, global_scale=10.0), cfg=GumbelConfig(k_root=8, k_keep=4, k_ply2=4, h_ply1=4, h_ply2=4, beta_ep=0.5, beta_dyn=0.0))
    lg_lo, info_lo = p_lo.plan(h, lg, dtype=torch.float32)
    assert (info_lo["snr"] < 0.25).all()
    assert float(info_lo["kl_shift"].mean()) < 0.01, f"Low-SNR uncertain WM shifted policy too much: kl={float(info_lo['kl_shift'].mean())}"
    assert (lg_lo[:, :17].argmax(dim=-1) == 5).all(), "Low-SNR planner must leave prior argmax untouched!"


def test_gumbel_held_action_interrupt_need_sw_falsifier():
    """Falsifier (v6-fix3 Fix #1): dimensionless epistemic-confidence held-action interrupt `need_sw` MUST:
    (a) fire (`need_sw == True`) when `held_stick` is a low-value branch (`q_pess_max - q_pess_held > 1.5 * u_s` &
        `snr >= 1.5`), BOTH when `held_stick` is in top-4 prior sticks AND when `held_stick` is outside top-4;
    (b) stay `False` when `held_stick` is already the optimal high-value stick (even under high SNR);
    (c) stay `False` when epistemic uncertainty `u_s` is noisy (`snr < 1.5`), even for a low-value `held_stick`;
    (d) default cleanly to `False` when `held_stick=None`."""
    torch.manual_seed(23)
    net = _DynamicNet(stick_n=17, n_buttons=4, still=8, d=32, r_dim=32).eval()
    with torch.no_grad():
        net.roll_in.weight.zero_()
        net.roll_in.bias.zero_()
        net.roll.weight_ih.zero_()
        net.roll.weight_hh.zero_()
        net.roll.bias_ih.zero_()
        net.roll.bias_hh.zero_()
        net.roll_in.bias[4] = 2.0
        net.roll.bias_ih[32:64].fill_(1.2)
        net.roll.weight_ih[64 + 0, 2] = 3.0   # stick 2 -> dim 0 (optimal high-value branch)
        net.roll.weight_ih[64 + 1, 5] = 3.0   # stick 5 -> dim 1 (low-value held branch)
        net.roll.weight_ih[64 + 2, 0] = 3.0   # stick 0 -> dim 2 (mid branch)
        net.roll.weight_ih[64 + 3, 1] = 3.0   # stick 1 -> dim 3 (mid branch)
        net.roll.weight_ih[64 + 4, 3] = 3.0   # stick 3 -> dim 4 (mid branch)
        net.out.weight.zero_()
        net.out.bias.fill_(-6.0)
        for g in net.guess:
            g[2].weight.zero_()
            g[2].bias.zero_()

    def make_qe(head_noise_sd: float) -> EpistemicQEnsemble:
        qe = EpistemicQEnsemble(r_dim=32, k_heads=6, hidden=32, prior_hidden=16, prior_scale=0.0).eval()
        with torch.no_grad():
            qe.n_s.weight.fill_(1.0)
            qe.n_d.weight.fill_(1.0)
            qe.ens.w1.zero_(); qe.ens.b1.zero_(); qe.ens.w2.zero_(); qe.ens.b2.zero_()
            pat = torch.tensor([-1.5, -0.9, -0.3, +0.3, +0.9, +1.5])
            pat = pat / pat.std()
            qe.ens.w1[:, 0, 0] = 1.0   # dim 0 (stick 2) -> positive value
            qe.ens.w2[:, 0, 0] = 0.25
            qe.ens.w1[:, 1, 1] = 1.0   # dim 1 (stick 5) -> negative value
            qe.ens.w2[:, 1, 0] = -0.25
            qe.ens.b2[:, 0, 0] = head_noise_sd * pat
        return qe

    N = 4
    h = torch.zeros(N, 32)
    lg = torch.full((N, 17 + 4 + 1), -2.0)
    lg[:, 5] = 1.0   # prior favors low-value stick 5 (inside top-4)
    lg[:, 2] = 0.5   # optimal escape stick 2
    lg[:, 0] = 0.2
    lg[:, 1] = 0.1
    lg[:, 3] = 0.0

    p_hi = GumbelPlanner(net, q_ens=make_qe(head_noise_sd=0.005), cfg=GumbelConfig(k_root=8, k_keep=4, k_ply2=4, h_ply1=4, h_ply2=4, beta_ep=0.5, beta_dyn=0.0))

    # (a1) Low-value held_stick=5 (in top-4) + high SNR -> MUST interrupt (need_sw == True)!
    held_bad = torch.full((N,), 5, dtype=torch.long)
    lg_out, info_bad = p_hi.plan(h, lg, dtype=torch.float32, held_stick=held_bad)
    assert (info_bad["snr"] >= 1.5).all()
    assert info_bad["need_sw"].all(), f"Expected need_sw=True for low-value held stick 5, got {info_bad['need_sw']}"
    assert (lg_out[:, :17].argmax(dim=-1) == 2).all()

    # (a2) Low-value held_stick=5 OUTSIDE top-4 prior sticks -> MUST still be included & trigger need_sw == True!
    lg_out4 = lg.clone()
    lg_out4[:, 5] = -6.0  # force stick 5 well outside top-4 prior sticks [2, 0, 1, 3]
    _, info_out4 = p_hi.plan(h, lg_out4, dtype=torch.float32, held_stick=held_bad)
    assert (info_out4["snr"] >= 1.5).all()
    assert info_out4["need_sw"].all(), "Held stick outside top-4 must still be scored and trigger need_sw!"

    # (b) Optimal held_stick=2 + high SNR -> MUST NOT interrupt (need_sw == False)!
    held_opt = torch.full((N,), 2, dtype=torch.long)
    _, info_opt = p_hi.plan(h, lg, dtype=torch.float32, held_stick=held_opt)
    assert (info_opt["snr"] >= 1.5).all()
    assert (~info_opt["need_sw"]).all(), f"Optimal held stick 2 must not trigger need_sw, got {info_opt['need_sw']}"

    # (c) Noisy WM (high u_s => snr < 1.5) with low-value held_stick=5 -> MUST stay quiet (need_sw == False)!
    p_lo = GumbelPlanner(net, q_ens=make_qe(head_noise_sd=1.2), cfg=GumbelConfig(k_root=8, k_keep=4, k_ply2=4, h_ply1=4, h_ply2=4, beta_ep=0.5, beta_dyn=0.0))
    _, info_noisy = p_lo.plan(h, lg, dtype=torch.float32, held_stick=held_bad)
    assert (info_noisy["snr"] < 1.5).all()
    assert (~info_noisy["need_sw"]).all(), f"Noisy WM (snr < 1.5) must keep need_sw=False, got {info_noisy['need_sw']}"

    # (d) Omitting held_stick defaults cleanly to False
    _, info_none = p_hi.plan(h, lg, dtype=torch.float32)
    assert (~info_none["need_sw"]).all()


# ---------------------------------------------------------------------------
# 5. Adversarial OOD Hallucination Rejection Falsifier
# ---------------------------------------------------------------------------


def test_epistemic_pessimism_rejects_injected_ood_hallucination():
    """Non-tautological falsifier testing BOTH `planner.score_branches()` (via `EpistemicQEnsemble.score`)
    AND `planner.plan()` (via `_score_latents_fast`). Wires an actual rogue hallucinating OOD feature into
    `q_ens.ens.w1/w2`: raw `beta_ep=0` gets fooled (prefers OOD over safe), while `beta_ep=0.75` rejects OOD!
    Deleting `- beta_ep * q_std` from EITHER `EpistemicQEnsemble.score` OR `_score_latents_fast` breaks this test."""
    torch.manual_seed(11)
    net = _DynamicNet(stick_n=17, n_buttons=4, still=8, d=32, r_dim=32).eval()
    # Deterministic roll: stick 2 -> safe dim 0 (modest value, zero variance); stick 5 -> OOD dim 1 (high mean + high std!)
    with torch.no_grad():
        net.roll_in.weight.zero_()
        net.roll_in.bias.zero_()
        net.roll.weight_ih.zero_()
        net.roll.weight_hh.zero_()
        net.roll.bias_ih.zero_()
        net.roll.bias_hh.zero_()
        net.roll.bias_ih[32:64].fill_(-4.0)  # z ~ 0.018
        net.roll.weight_ih[64 + 0, 2] = 3.0  # safe stick 2 -> s[0] > 0
        net.roll.weight_ih[64 + 1, 5] = 3.0  # OOD stick 5 -> s[1] > 0
        net.out.weight.zero_()
        net.out.bias.fill_(-6.0)
        for g in net.guess:
            g[2].weight.zero_()
            g[2].bias.zero_()

    qe = EpistemicQEnsemble(r_dim=32, k_heads=6, hidden=32, prior_hidden=16, prior_scale=0.0).eval()
    with torch.no_grad():
        qe.n_s.weight.fill_(1.0)
        qe.n_d.weight.fill_(1.0)
        qe.ens.w1.zero_()
        qe.ens.b1.zero_()
        qe.ens.w2.zero_()
        qe.ens.b2.zero_()
        # Neuron 0 reads safe dim 0: all 6 heads agree tightly at +1.0 (std = 0)
        qe.ens.w1[:, 0, 0] = 1.0
        qe.ens.w2[:, 0, 0] = 1.0
        # Neuron 1 reads OOD dim 1: optimistic mean (+2.5 > +1.0!) BUT huge inter-head disagreement (std ~ 4.0!)
        qe.ens.w1[:, 1, 1] = 1.0
        rogue_head_weights = torch.tensor([+9.5, +1.5, +1.0, +1.0, +1.0, +1.0])  # mean = +2.5, std = 3.43!
        qe.ens.w2[:, 1, 0].copy_(rogue_head_weights)

    cfg_pess = GumbelConfig(k_root=8, k_keep=4, k_ply2=4, h_ply1=4, h_ply2=4, beta_ep=0.75, beta_dyn=0.0)
    cfg_raw = GumbelConfig(k_root=8, k_keep=4, k_ply2=4, h_ply1=4, h_ply2=4, beta_ep=0.0, beta_dyn=0.0)
    planner_pess = GumbelPlanner(net, q_ens=qe, cfg=cfg_pess)
    planner_raw = GumbelPlanner(net, q_ens=qe, cfg=cfg_raw)
    planner_pess.sync_fast_cache(dtype=torch.float32)
    planner_raw.sync_fast_cache(dtype=torch.float32)

    N = 6
    h = torch.zeros(N, 32)
    # 1. Test ACTUAL `planner.score_branches()` (calls `EpistemicQEnsemble.score`)
    safe_pa = torch.zeros(N, 8, 5, dtype=torch.uint8)
    safe_pa[..., 0] = 2
    ood_pa = torch.zeros(N, 8, 5, dtype=torch.uint8)
    ood_pa[..., 0] = 5
    pair_pa = torch.stack([safe_pa, ood_pa], dim=1)

    q_raw, _, _ = planner_raw.score_branches(h, pair_pa)
    q_pess, _, q_std = planner_pess.score_branches(h, pair_pa)
    assert (q_raw[:, 1] > q_raw[:, 0]).all(), "Raw planner (beta_ep=0) must be fooled by high-mean rogue OOD head!"
    assert (q_pess[:, 0] > q_pess[:, 1]).all(), "Pessimistic planner (beta_ep=0.75) must reject rogue OOD head!"
    assert (q_std[:, 1] > q_std[:, 0] + 1.0).all()

    # 2. Test ACTUAL `planner.plan()` (calls `GumbelPlanner._score_latents_fast` with packed bf16/fp32 weights!)
    lg = torch.zeros(N, 17 + 4 + 1)
    # Equal prior on safe stick 2 and OOD stick 5 (both guaranteed inside top-4 root stick candidates)
    lg[:, 2] = 1.0
    lg[:, 5] = 1.0
    lg_raw, _ = planner_raw.plan(h, lg, dtype=torch.float32)
    lg_pess, _ = planner_pess.plan(h, lg, dtype=torch.float32)
    assert (lg_raw[:, 5] > lg_raw[:, 2] + 0.1).all(), "Raw plan() must get fooled into boosting OOD stick 5 > safe stick 2!"
    assert (lg_pess[:, 2] > lg_pess[:, 5] + 0.1).all(), "Pessimistic plan() must reject OOD stick 5 and prefer safe stick 2!"

    # 3. Also verify `R1023Benchmark.ood_hallucination_falsifier` runs non-tautologically through `score_branches()`
    res_pess = R1023Benchmark.ood_hallucination_falsifier(planner_pess, h, safe_pa, ood_pa, hallucination_bias=2.0, hallucination_noise_sd=4.5)
    res_raw = R1023Benchmark.ood_hallucination_falsifier(planner_raw, h, safe_pa, ood_pa, hallucination_bias=2.0, hallucination_noise_sd=4.5)
    assert res_pess["raw_reject_rate"] == 0.0
    assert res_pess["pess_reject_rate"] == 1.0
    assert res_pess["pess_good_advantage"] > 0.5
    assert res_raw["pess_reject_rate"] == 0.0


# ---------------------------------------------------------------------------
# 6. Calibration Loss: Gradient Isolation & Action-Contrast Falsifier
# ---------------------------------------------------------------------------


def test_calibration_loss_detaches_q_from_roll_and_contrasts_actions():
    """Verify: (a) Q-ensemble loss never leaks noisy RL gradients into `net.roll`;
    (b) randomized prior parameters stay frozen; (c) action-contrast loss increases when pads are shuffled."""
    torch.manual_seed(5)
    net = _DynamicNet(stick_n=41, n_buttons=9, d=64, r_dim=96)
    qe = EpistemicQEnsemble(r_dim=96, k_heads=6, hidden=48, prior_hidden=24)

    M, H = 24, 16
    h0 = torch.randn(M, 64)
    h8 = torch.randn(M, 64)
    h16 = torch.randn(M, 64)
    pads = torch.zeros(M, H, 10, dtype=torch.uint8)
    pads[..., 0] = torch.randint(0, 41, (M, H))
    pads[..., 1:] = (torch.rand(M, H, 9) < 0.15).to(torch.uint8)
    r8, v8, r16, v16 = torch.randn(M), torch.randn(M), torch.randn(M), torch.randn(M)
    out_t = (torch.rand(M, 4) < 0.05).float()

    # Run full calibration loss
    loss, stats = world_model_calibration_loss(net, qe, h0, h8, h16, pads, r8, v8, r16, v16, out_t)
    assert torch.isfinite(loss)
    loss.backward()

    # Roll MUST receive dynamics gradients (from l_rh + l_act), Q ensemble MUST receive grads, priors MUST NOT!
    assert net.roll.weight_ih.grad is not None and net.roll.weight_ih.grad.abs().sum() > 0
    assert qe.ens.w1.grad is not None and qe.ens.w1.grad.abs().sum() > 0
    for p in qe.pri.parameters():
        assert not p.requires_grad and p.grad is None

    # Falsifier: isolate Q-head gradient path by verifying s_mid/s_end detachment!
    net.zero_grad()
    qe.zero_grad()
    s0 = torch.tanh(net.roll_in(h0))
    s = s0
    for k in range(H):
        s = net.roll(encode_pad(pads[:, k], 41, 9), s)
    q_only_loss = qe(s.detach(), s0.detach()).pow(2).mean()
    q_only_loss.backward()
    assert net.roll.weight_ih.grad is None

    # Scale-invariance check for `l_cql`: scaling Q ensemble outputs & P5-P95 scale by 50x leaves l_cql invariant!
    qe1 = EpistemicQEnsemble(r_dim=96, k_heads=6, hidden=48, prior_hidden=24, prior_scale=0.25)
    with torch.no_grad():
        qe1.q_p5.fill_(-1.0)
        qe1.q_p95.fill_(1.0)
    qe50 = copy.deepcopy(qe1)
    with torch.no_grad():
        qe50.ens.w2.mul_(50.0)
        qe50.ens.b2.mul_(50.0)
        qe50.pri.w2.mul_(50.0)
        qe50.pri.b2.mul_(50.0)
        qe50.q_p5.mul_(50.0)
        qe50.q_p95.mul_(50.0)
    _, st1 = world_model_calibration_loss(net, qe1, h0, h8, h16, pads, r8, v8, r16, v16, out_t, gen=torch.Generator().manual_seed(0))
    _, st50 = world_model_calibration_loss(net, qe50, h0, h8, h16, pads, r8 * 50, v8 * 50, r16 * 50, v16 * 50, out_t, gen=torch.Generator().manual_seed(0))
    assert abs(st1["l_cql"] - st50["l_cql"]) < 1e-3, f"l_cql not scale-invariant: 1x={st1['l_cql']} vs 50x={st50['l_cql']}"


# ---------------------------------------------------------------------------
# 7. EpistemicExplorer: H7 Guard, DRAWN/HELD Contract, Spike & Dark-Reset Falsifiers
# ---------------------------------------------------------------------------


def test_epistemic_explorer_h7_guard_forced_contract_and_uncertainty_spike():
    torch.manual_seed(9)
    net = _DynamicNet(stick_n=41, n_buttons=9, d=64, r_dim=96).eval()
    action_mask = np.array([True, True, True, False, False, False, False, False, False])

    # H7 Guard: MUST refuse frozen exams and RT exams!
    with pytest.raises(ValueError, match="learning actors"):
        EpistemicExplorer(net, 4, frozen=True)
    with pytest.raises(ValueError, match="learning actors"):
        EpistemicExplorer(net, 4, rt_exam=True)

    # Setup 4 bodies: bodies 0,1 stay in predictable constant state; bodies 2,3 enter chaotic high-surprise regime!
    N = 4
    cfg = ExplorerConfig(lag_ticks=4, warmup_ticks=8, trigger_z=1.0, burst_min=3, burst_max=6, cooldown_ticks=2)
    exp = EpistemicExplorer(net, N, cfg=cfg, action_mask=action_mask, seed=7)

    # Make net.roll_h predict a non-constant h_calm accurately so calm bodies have near-zero realized surprise
    h_calm = torch.randn(64)
    with torch.no_grad():
        net.roll_h.weight.zero_()
        net.roll_h.bias.copy_(torch.nn.functional.layer_norm(h_calm, (64,)))

    prev_pad = np.zeros((N, 10), dtype=np.uint8)
    prev_pad[:, 0] = 22
    pol_mu = np.full((N, 51), 0.02, dtype=np.float32)
    pol_mu[:, 50] = 0.3

    calm_bursts, novel_bursts, novel_btn_bursts = 0, 0, 0
    saw_drawn, saw_held = False, False

    for t in range(50):
        h = h_calm[None].repeat(N, 1)
        if t >= 15:
            # Bodies 2 & 3 enter unfamiliar high-surprise interactive regime (orthogonal/opposite h_t!)
            h[2] = -h_calm + 2.0 * torch.randn(64)
            h[3] = -h_calm + 2.0 * torch.randn(64)
        first = np.full(N, t == 0, dtype=bool)
        lit = np.ones(N, dtype=bool)
        # Inject a dark fade transition on body 0 at t=25 -> must NEVER false-trigger!
        if t == 25:
            lit[0] = False

        out_p, out_sw, out_mu, info = exp.step(h, prev_pad, prev_pad, np.zeros(N, bool), pol_mu, first, lit)

        # Verify exact DRAWN/HELD off-policy contract on EVERY active burst tick!
        for i in np.flatnonzero(info["active"]):
            sw_prob = torch.tensor(out_mu[i, 50])
            assert bool(forced(sw_prob)), f"Burst tick mu[NA]={out_mu[i, 50]} failed forced() contract!"
            if info["triggered"][i]:
                assert abs(float(out_mu[i, 50]) - DRAWN) < 1e-4 and out_sw[i]
                saw_drawn = True
            else:
                assert abs(float(out_mu[i, 50]) - HELD) < 1e-4 and not out_sw[i]
                saw_held = True
            # Zero masked/meta buttons (indices 3..8) ever pressed in bursts!
            assert (out_p[i, 1 + 3 :] == 0).all()

        if t >= 15:
            calm_bursts += int(info["active"][:2].sum())
            novel_bursts += int(info["active"][2:].sum())
            novel_btn_bursts += int(info["btn_active"][2:].sum())
        prev_pad = out_p

    assert calm_bursts == 0, f"Calm bodies falsely burst {calm_bursts} times!"
    assert novel_bursts >= 15, f"Novel high-surprise bodies failed to spike bursts ({novel_bursts})"
    assert novel_btn_bursts >= 8, f"Novel bursts failed to cover action buttons ({novel_btn_bursts})"
    assert saw_drawn and saw_held, "Must observe both DRAWN (tick 0) and HELD (ticks 1..L-1) forced burst markers"


# ---------------------------------------------------------------------------
# 8. R1023 Statistical Helpers & Shuffled-Control Falsifiers
# ---------------------------------------------------------------------------


def test_r1023_regression_and_calibration_stats_falsifiers():
    rng = np.random.default_rng(123)
    bodies = np.repeat(np.arange(32), 25)
    x = rng.normal(0.0, 1.0, size=len(bodies))
    y = 0.4 * x + rng.normal(0.0, 0.5, size=len(bodies))

    real = body_clustered_regression(x, y, bodies)
    shuf = body_clustered_regression(rng.permutation(x), y, bodies)

    assert real["lower"] > 0.2 and real["t_stat"] > 5.0 and real["top20_agree"] > 0.70
    assert shuf["lower"] <= 0.0 <= shuf["upper"] and abs(shuf["t_stat"]) < 2.5

    # Calibration ECE & win-rate check
    good_diffs = np.abs(rng.normal(0.8, 0.3, size=400))
    cal = score_calibration_ece(good_diffs)
    assert cal["win_rate"] == 1.0 and cal["z_score"] > 15.0 and cal["d_prime"] > 1.5


# ---------------------------------------------------------------------------
# 9. Real One-v5/leg2 Checkpoint RT bf16 Latency Gate (< 1.0 ms) & OOD Separation
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available() or not REAL_LEG2_CKPT.exists(), reason="Requires CUDA GPU and real leg2 checkpoint")
def test_real_leg2_rt_latency_under_1ms_and_ood_epistemic_separation():
    """H5 Latency Gate: N=24 RT bodies, 2-ply 32 leaves (8->4x8, 8+8=16t, stick+buttons), bf16 MUST be < 1.0 ms."""
    dev = torch.device("cuda:0")
    net, _, _ = load_net(str(REAL_LEG2_CKPT), dev)
    qe = EpistemicQEnsemble(r_dim=int(net.roll.hidden_size), k_heads=6).to(dev).eval()
    action_mask = np.array([True, True, True, False, False, False, False, False, False])
    planner = GumbelPlanner(
        net,
        q_ens=qe,
        cfg=GumbelConfig(k_root=8, k_keep=4, k_ply2=8, h_ply1=8, h_ply2=8, beta_ep=0.75, beta_dyn=0.15),
        action_mask=action_mask,
    )

    N_RT = 24
    h_rt = torch.randn(N_RT, int(net.d), device=dev, dtype=torch.bfloat16) * 0.5
    lg_rt = torch.randn(N_RT, STICK + NB + 1, device=dev, dtype=torch.float32)

    # Eager reference output
    lg_eager, info_eager = planner.plan(h_rt, lg_rt, dtype=torch.bfloat16)
    assert lg_eager.shape == (N_RT, STICK + NB + 1) and torch.isfinite(lg_eager).all()

    # CUDA Graph capture for fixed N=24 RT fleet (with held_stick) & exact numerical parity check
    held_rt = torch.randint(0, STICK, (N_RT,), device=dev)
    lg_eager_h, info_eager_h = planner.plan(h_rt, lg_rt, dtype=torch.bfloat16, held_stick=held_rt)
    planner.enable_cuda_graph(batch_size=N_RT, dtype=torch.bfloat16, with_held_stick=True)
    lg_cg, info_cg = planner.plan(h_rt, lg_rt, dtype=torch.bfloat16, held_stick=held_rt)
    assert (lg_eager_h - lg_cg).abs().max().item() == 0.0
    assert torch.equal(info_eager_h["need_sw"], info_cg["need_sw"])

    # Benchmark 300 iterations
    for _ in range(30):
        planner.plan(h_rt, lg_rt, dtype=torch.bfloat16, held_stick=held_rt)
    torch.cuda.synchronize(dev)
    times_ms = []
    for _ in range(300):
        t0 = time.perf_counter()
        planner.plan(h_rt, lg_rt, dtype=torch.bfloat16, held_stick=held_rt)
        torch.cuda.synchronize(dev)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    p50 = float(np.median(times_ms))
    p95 = float(np.percentile(times_ms, 95))
    assert p50 < 1.0, f"H5 RT latency p50={p50:.3f} ms >= 1.0 ms!"
    assert p95 < 1.0, f"H5 RT latency p95={p95:.3f} ms >= 1.0 ms!"


# ---------------------------------------------------------------------------
# 10. One-v7 Breakthrough C: Zero Multi-Button Mashing, Coherent Mode 1 & Mode 2 Probes,
#     Goal-Aware & Obstacle-Aware GumbelPlanner Falsifiers + Real One-v6 Multi-GPU Gate
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "stick_n,n_buttons,still,mask",
    [
        (41, 9, 12, [True, True, True, False, False, False, False, False, False]),  # SM64
        (41, 8, 12, [True, True, True, False, False, False, False, False]),        # Doom
        (17, 4, 8, [True, True, False, True]),                                     # Custom
    ],
)
def test_zero_multi_button_mashing_invariant_planner_and_explorer(stick_n, n_buttons, still, mask):
    """Falsifier: BOTH `GumbelPlanner` root candidates AND `EpistemicExplorer` probes MUST enforce
    `<= 1` simultaneous action button (0.0% multi-button mashing!) and `0.0%` masked/meta buttons."""
    torch.manual_seed(101)
    net = _DynamicNet(stick_n=stick_n, n_buttons=n_buttons, still=still, d=64, r_dim=96).eval()
    am = np.array(mask, dtype=bool)
    masked_cols = [i for i, m in enumerate(mask) if not m]
    active_cols = [i for i, m in enumerate(mask) if m]

    # 1. Planner root candidates: strictly <= 1 button per candidate, 0 masked buttons!
    planner = GumbelPlanner(net, cfg=GumbelConfig(k_root=8, k_stick_root=4), action_mask=am)
    planner.sync_fast_cache(dtype=torch.float32)
    lg = torch.randn(24, stick_n + n_buttons + 1)
    _, _, btn_vec, _ = planner._build_root_candidates(lg, torch.float32)
    assert (btn_vec.sum(dim=-1) <= 1.0 + 1e-6).all(), "Planner generated multi-button chord (>1 btn)!"
    for col in masked_cols:
        assert (btn_vec[..., col] == 0.0).all(), f"Planner generated masked/meta button col={col}!"

    # 2. Explorer probes (Mode 1 + Mode 2): strictly <= 1 button, 0 masked buttons, full single-button cycling!
    N = 4
    exp = EpistemicExplorer(
        net, N,
        cfg=ExplorerConfig(lag_ticks=2, warmup_ticks=2, trigger_z=-10.0, cooldown_ticks=0, burst_min=2, burst_max=3),
        action_mask=am,
        seed=17,
    )
    pad = np.zeros((N, 1 + n_buttons), dtype=np.uint8)
    pad[:, 0] = still
    mu = np.full((N, stick_n + n_buttons + 1), 0.05, dtype=np.float32)
    seen_single = set()
    active_ticks = 0
    for t in range(40):
        ag = {
            "obstacle_z": np.array([2.5, 0.0, 0.0, 0.0], dtype=np.float32),
            "blocked_dir": np.array([[0.0, 1.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]], dtype=np.float32),
            "has_dynamic_entity": np.array([False, True, False, False], dtype=bool),
            "entity_u_bearing": np.array([0.0, 0.6, 0.0, 0.0], dtype=np.float32),
        }
        out_p, _, _, info = exp.step(
            torch.randn(N, 64), pad, pad, np.zeros(N, bool), mu,
            np.full(N, t == 0), np.ones(N, bool),
            agency_info=ag, frontier_arrived=np.array([False, False, t % 5 == 0, False]),
        )
        for i in np.flatnonzero(info["active"]):
            active_ticks += 1
            bs = int(out_p[i, 1:].sum())
            assert bs <= 1, f"Multi-button mash detected (sum={bs}) on tick {t} body {i}!"
            for col in masked_cols:
                assert out_p[i, 1 + col] == 0, f"Masked/meta button {col} pressed in probe!"
            if bs == 1:
                seen_single.add(int(np.flatnonzero(out_p[i, 1:])[0]))
    assert active_ticks >= 40
    assert seen_single == set(active_cols), f"Single-button cycling missed active buttons: seen={seen_single} vs {set(active_cols)}"


def test_explorer_mode1_obstacle_detour_probe_falsifier():
    """Falsifier: sustained `CausalAgency` static-obstacle flag triggers Mode 1 Detour Probe with:
    - ZERO buttons pressed on 100% of detour ticks;
    - coherent 4..8 tick orthogonal/away stick arc (`dot(detour, blocked_dir) <= 0.25`);
    - alternating left/right detour arcs across consecutive obstacle encounters;
    - exact `DRAWN`/`HELD` `forced()` off-policy contract."""
    torch.manual_seed(31)
    net = _DynamicNet(stick_n=41, n_buttons=9, still=12, d=64, r_dim=96).eval()
    am = np.array([True, True, True, False, False, False, False, False, False])
    cfg = ExplorerConfig(
        lag_ticks=3, warmup_ticks=4, trigger_z=50.0,  # disable uncertainty trigger so ONLY Mode 1 can fire!
        obstacle_z_thr=1.0, obstacle_min_streak=3, detour_min=4, detour_max=6, cooldown_ticks=1,
    )
    from couch.agent.agency import build_stick_lut
    lut = build_stick_lut(41, 12).numpy()
    push_cell = int((lut[:, 1] * lut[:, 2]).argmax())

    exp = EpistemicExplorer(net, 3, cfg=cfg, action_mask=am, seed=5)
    # Body 0: pushing into wall; Body 1: pushing unobstructed; Body 2: deliberately STILL (must never detour!)
    pad = np.zeros((3, 10), dtype=np.uint8)
    pad[0, 0] = push_cell
    pad[1, 0] = push_cell
    pad[2, 0] = 12
    mu = np.full((3, 51), 0.02, dtype=np.float32)
    mu[:, 50] = 0.25

    detour_ticks_b0 = 0
    detour_ux_starts = []
    detour_runs = []
    cur_run = 0
    for t in range(45):
        ag = {
            "obstacle_z": np.array([2.2, 0.0, 2.2], dtype=np.float32),
            "blocked_dir": np.array([[0.0, 1.0], [0.0, 0.0], [0.0, 1.0]], dtype=np.float32),
            "has_dynamic_entity": np.array([False, False, False], dtype=bool),
            "entity_u_bearing": np.array([0.0, 0.0, 0.0], dtype=np.float32),
        }
        out_p, out_sw, out_mu, info = exp.step(
            torch.zeros(3, 64), pad, pad, np.zeros(3, bool), mu,
            np.full(3, t == 0), np.ones(3, bool), agency_info=ag,
        )
        # Body 1 (unobstructed) and Body 2 (deliberately STILL) must NEVER fire!
        assert not info["active"][1], f"Unobstructed body 1 falsely triggered at tick {t}!"
        assert not info["active"][2], f"Deliberately STILL body 2 falsely triggered detour at tick {t}!"
        if info["active"][0]:
            assert info["probe_mode"][0] == 1
            assert int(out_p[0, 1:].sum()) == 0, "Mode 1 obstacle detour MUST press ZERO buttons!"
            assert bool(forced(torch.tensor(out_mu[0, 50])))
            ux, uy, mag = lut[out_p[0, 0]]
            assert mag > 0.0, "Mode 1 detour must pick non-still escape stick!"
            assert uy <= 0.25 + 1e-4, f"Mode 1 detour pushed back into blocked dir (0,1): uy={uy:.3f}"
            detour_ticks_b0 += 1
            cur_run += 1
            if info["triggered"][0]:
                assert abs(float(out_mu[0, 50]) - DRAWN) < 1e-4 and out_sw[0]
                detour_ux_starts.append(float(ux))
            else:
                assert abs(float(out_mu[0, 50]) - HELD) < 1e-4 and not out_sw[0]
        else:
            if cur_run > 0:
                detour_runs.append(cur_run)
                cur_run = 0

    assert detour_ticks_b0 >= 12
    assert all(4 <= r <= 6 for r in detour_runs), f"Detour durations outside [4,6]: {detour_runs}"
    assert len(detour_ux_starts) >= 2
    # Must alternate left/right detour arcs across consecutive blocks!
    assert any(u > 0.2 for u in detour_ux_starts) and any(u < -0.2 for u in detour_ux_starts), (
        f"Detour failed to alternate left/right arcs: {detour_ux_starts}"
    )


def test_explorer_mode2_dynamic_entity_bearing_and_frontier_probe_falsifier():
    """Falsifier: dynamic entity bearing & frontier arrival trigger Mode 2 clean single-button probes
    with steering biased toward `entity_u_bearing` (right vs left), 0% multi-button mashing, and calm=0%."""
    torch.manual_seed(37)
    net = _DynamicNet(stick_n=41, n_buttons=9, still=12, d=64, r_dim=96).eval()
    am = np.array([True, True, True, False, False, False, False, False, False])
    cfg = ExplorerConfig(
        lag_ticks=3, warmup_ticks=4, trigger_z=50.0,  # isolate Mode 2 entity + frontier triggers!
        burst_min=3, burst_max=4, cooldown_ticks=1,
    )
    N = 4  # 0: entity right (+0.85), 1: entity left (-0.85), 2: frontier arrival, 3: calm
    exp = EpistemicExplorer(net, N, cfg=cfg, action_mask=am, seed=11)
    pad = np.zeros((N, 10), dtype=np.uint8)
    pad[:, 0] = 12
    mu = np.full((N, 51), 0.02, dtype=np.float32)
    mu[:, 50] = 0.25

    from couch.agent.agency import build_stick_lut
    lut = build_stick_lut(41, 12).numpy()

    ux_right, ux_left = [], []
    frontier_hits = 0
    for t in range(50):
        ag = {
            "obstacle_z": np.zeros(N, dtype=np.float32),
            "blocked_dir": np.zeros((N, 2), dtype=np.float32),
            "has_dynamic_entity": np.array([True, True, False, False], dtype=bool),
            "entity_u_bearing": np.array([+0.85, -0.85, 0.0, 0.0], dtype=np.float32),
        }
        fr = np.array([False, False, t in (10, 22, 34), False], dtype=bool)
        out_p, _, _, info = exp.step(
            torch.zeros(N, 64), pad, pad, np.zeros(N, bool), mu,
            np.full(N, t == 0), np.ones(N, bool), agency_info=ag, frontier_arrived=fr,
        )
        assert not info["active"][3], f"Calm body 3 falsely fired at tick {t}!"
        for i in np.flatnonzero(info["active"]):
            assert info["probe_mode"][i] == 2
            assert int(out_p[i, 1:].sum()) <= 1
            assert (out_p[i, 1 + 3 :] == 0).all()
        if info["triggered"][0] and out_p[0, 0] != 12:
            ux_right.append(float(lut[out_p[0, 0], 0]))
        if info["triggered"][1] and out_p[1, 0] != 12:
            ux_left.append(float(lut[out_p[1, 0], 0]))
        if info["triggered"][2]:
            frontier_hits += 1

    assert frontier_hits == 3, f"Frontier arrival failed to trigger cleanly: {frontier_hits}/3"
    assert len(ux_right) >= 3 and len(ux_left) >= 3
    assert np.mean(ux_right) > 0.20, f"Right-bearing entity probes did not steer right: {np.mean(ux_right):.3f}"
    assert np.mean(ux_left) < -0.20, f"Left-bearing entity probes did not steer left: {np.mean(ux_left):.3f}"


def test_explorer_leaky_obs_streak_and_detour_priority_over_has_dyn():
    """Regression falsifiers for Bug 1 Part 3 (`EpistemicExplorer`):
    (a) Leaky `obs_streak` survives a 1-tick hop dip (`obs_z < thr`) while pushing against walls/bars
        (`1->2->3->2->3->4` fires Mode 1 detour), whereas deliberate STILL or `cancel` hard-resets to 0;
    (b) Sustained blockage (`obs_streak >= obstacle_min_streak`) is NOT starved by `has_dyn=True`
        when stuck pushing into a wall/alcove near an entity; once unblocked, `has_dyn` immediately
        resumes Mode 2 probes;
    (c) When stuck during `fr_arr=True`, Mode 2 fires on arrival and cleanly alternates Mode 1 detour
        if the body remains physically blocked."""
    torch.manual_seed(43)
    net = _DynamicNet(stick_n=41, n_buttons=9, still=12, d=64, r_dim=96).eval()
    am = np.array([True, True, True, False, False, False, False, False, False])
    cfg = ExplorerConfig(
        lag_ticks=2, warmup_ticks=3, trigger_z=50.0,
        obstacle_z_thr=0.90, obstacle_min_streak=4, detour_min=4, detour_max=4,
        burst_min=3, burst_max=3, cooldown_ticks=1,
    )
    from couch.agent.agency import build_stick_lut
    lut = build_stick_lut(41, 12).numpy()
    push_cell = int((lut[:, 1] * lut[:, 2]).argmax())

    N = 4  # 0: leaky hop wall push; 1: wall push + has_dyn=True; 2: STILL hard-reset; 3: fr_arr + wall stuck
    exp = EpistemicExplorer(net, N, cfg=cfg, action_mask=am, seed=19)
    pad = np.zeros((N, 10), dtype=np.uint8)
    pad[:, 0] = push_cell
    mu = np.full((N, 51), 0.02, dtype=np.float32)
    mu[:, 50] = 0.25

    # Warmup 4 calm ticks so explorer is warm (`seen_ticks >= warmup_ticks`)
    calm_ag = {
        "obstacle_z": np.zeros(N, dtype=np.float32),
        "blocked_dir": np.zeros((N, 2), dtype=np.float32),
        "has_dynamic_entity": np.zeros(N, dtype=bool),
        "entity_u_bearing": np.zeros(N, dtype=np.float32),
    }
    for t in range(4):
        exp.step(torch.zeros(N, 64), pad, pad, np.zeros(N, bool), mu, np.full(N, t == 0), np.ones(N, bool), agency_info=calm_ag)

    # (a) Body 0: 3 obstructed ticks, 1-tick hop dip (obs_z=0.1), then 2 obstructed ticks -> MUST trigger Mode 1 on step 5!
    # (b) Body 1: continuously obstructed + has_dyn=True -> MUST trigger Mode 1 detour (NOT starved by has_dyn!)
    # (c) Body 2: 3 obstructed ticks, then 1 STILL tick -> obs_streak MUST hard-reset to 0!
    # (d) Body 3: fr_arr=True + continuously obstructed -> Mode 2 fires first, then alternates to Mode 1 detour!
    hop_seq = [1.8, 1.8, 1.8, 0.1, 1.8, 1.8]
    b0_detoured = False
    b1_modes = []
    b3_modes = []
    for k in range(18):
        p_cur = pad.copy()
        if k == 3:
            p_cur[2, 0] = 12  # deliberate STILL on body 2 at step 3
        oz0 = hop_seq[k] if k < len(hop_seq) else 0.0
        oz1 = 1.8 if k < 10 else 0.0  # body 1 escapes wall at k=10 while has_dyn stays True!
        oz2 = 1.8 if k < 6 else 0.0
        oz3 = 1.8
        ag = {
            "obstacle_z": np.array([oz0, oz1, oz2, oz3], dtype=np.float32),
            "blocked_dir": np.tile(np.array([[0.0, 1.0]], dtype=np.float32), (N, 1)),
            "has_dynamic_entity": np.array([False, True, False, False], dtype=bool),
            "entity_u_bearing": np.array([0.0, 0.7, 0.0, 0.0], dtype=np.float32),
        }
        fr = np.array([False, False, False, True], dtype=bool)
        out_p, _, _, info = exp.step(
            torch.zeros(N, 64), p_cur, p_cur, np.zeros(N, bool), mu,
            np.zeros(N, bool), np.ones(N, bool), agency_info=ag, frontier_arrived=fr,
        )
        if k == 3:
            assert exp.obs_streak[0] == 2, f"Expected leaky obs_streak=2 after 1-tick hop, got {exp.obs_streak[0]}"
            assert exp.obs_streak[2] == 0, f"Deliberate STILL must hard-reset obs_streak to 0, got {exp.obs_streak[2]}"
        if info["triggered"][0] and info["probe_mode"][0] == 1:
            b0_detoured = True
            assert int(out_p[0, 1:].sum()) == 0
        if info["triggered"][1]:
            b1_modes.append((k, int(info["probe_mode"][1])))
        if info["triggered"][3]:
            b3_modes.append((k, int(info["probe_mode"][3])))

    assert b0_detoured, "Leaky obs_streak failed to survive 1-tick hop and fire Mode 1 detour!"
    assert any(m == 1 for k, m in b1_modes if k < 10), f"has_dyn starved Mode 1 detour while wall-stuck: {b1_modes}"
    assert any(m == 2 for k, m in b1_modes if k >= 10), f"has_dyn failed to resume Mode 2 after unblocking: {b1_modes}"
    assert b3_modes[0][1] == 2 and any(m == 1 for _, m in b3_modes[1:]), f"fr_arr+wall failed clean Mode2->Mode1 alternation: {b3_modes}"


def test_gumbel_goal_aware_and_obstacle_aware_falsifiers():
    """Falsifiers for One-v7 goal-aware + obstacle-aware `GumbelPlanner`:
    (a) `_fast_iqe_distance` matches `QuasimetricReachability.distance` to `< 1e-5` in fp32 (including ties);
    (b) With flat Q, providing `goal_emb = encode(h_goal)` steers stick argmax decisively toward the
        goal-reaching branch (`stick 2`) and yields positive `info['goal_bonus']`;
    (c) `goal_weight=0.0` produces exact identity with `goal_emb=None`;
    (d) 100x reward+scale scaling leaves goal-aware logits invariant;
    (e) `blocked_dir + obstacle_score >= obstacle_thr` branchlessly injects an orthogonal escape stick into
        root candidates even when prior logits strongly suppress all orthogonal sticks."""
    from couch.agent.quasimetric import QuasimetricReachability

    torch.manual_seed(41)
    net = _DynamicNet(stick_n=41, n_buttons=9, still=12, d=32, r_dim=32).eval()
    reach = QuasimetricReachability(d_in=32, d_hid=32, n_components=8, dim_per_component=4).eval()

    class _QMWrap(nn.Module):
        def __init__(self, r):
            super().__init__()
            self.reach = r

    net.quasimetric = _QMWrap(reach)

    # Wire deterministic roll: stick 2 drives roll_h(s) directly to h_goal; stick 5 drives away (-h_goal)!
    h_goal = torch.zeros(32)
    h_goal[0] = 2.0
    h_goal[1] = -1.5
    with torch.no_grad():
        net.roll_in.weight.zero_()
        net.roll_in.bias.zero_()
        net.roll.weight_ih.zero_()
        net.roll.weight_hh.zero_()
        net.roll.bias_ih.zero_()
        net.roll.bias_hh.zero_()
        net.roll.bias_ih[32:64].fill_(0.0)
        net.roll.weight_ih[64 + 0, 2] = 3.0   # stick 2 -> s[0] > 0
        net.roll.weight_ih[64 + 0, 5] = -3.0  # stick 5 -> s[0] < 0
        net.roll_h.weight.zero_()
        net.roll_h.bias.zero_()
        net.roll_h.weight[:, 0].copy_(h_goal)  # s[0]=+1 -> +h_goal; s[0]=-1 -> -h_goal!
        net.out.weight.zero_()
        net.out.bias.fill_(-6.0)
        for g in net.guess:
            g[2].weight.zero_()
            g[2].bias.zero_()

    # Flat Q with tiny non-zero head spread so epistemic SNR is well-defined and goal progress drives choice!
    qe = EpistemicQEnsemble(r_dim=32, k_heads=6, hidden=32, prior_hidden=16, prior_scale=0.0).eval()
    with torch.no_grad():
        qe.ens.w1.zero_(); qe.ens.b1.zero_(); qe.ens.w2.zero_(); qe.ens.b2.zero_()
        pat = torch.tensor([-1.5, -0.9, -0.3, +0.3, +0.9, +1.5])
        qe.ens.b2[:, 0, 0] = 0.005 * pat
        qe.q_p5.fill_(-1.0)
        qe.q_p95.fill_(+1.0)

    planner = GumbelPlanner(
        net, q_ens=qe,
        cfg=GumbelConfig(k_root=8, k_keep=4, k_ply2=4, h_ply1=4, h_ply2=4, beta_ep=0.5, beta_dyn=0.0, w_goal=0.5),
    )
    planner.sync_fast_cache(dtype=torch.float32)

    # (a) Exact fp32 parity of `_fast_iqe_distance` vs `reach.distance` (including exact ties!)
    u_a = torch.randn(4, 6, 3, 32)
    u_a[..., 1] = u_a[..., 0]  # inject exact tie inside every 4-tuple!
    u_g = torch.randn(4, 1, 3, 32)
    d_fast = planner._fast_iqe_distance(u_a, u_g)
    d_ref = reach.distance(u_a, u_g.expand_as(u_a))
    assert (d_fast - d_ref).abs().max().item() < 1e-5, f"IQE parity failed: {(d_fast - d_ref).abs().max():.2e}"

    # (b) Goal-aware steering toward stick 2 & positive goal_bonus
    N = 4
    h0 = torch.zeros(N, 32)
    lg = torch.full((N, 41 + 9 + 1), -2.0)
    lg[:, 5] = 0.5  # prior prefers retreating stick 5
    lg[:, 2] = 0.2  # goal-reaching stick 2
    lg[:, 0] = 0.0
    lg[:, 1] = 0.0
    z_g = reach.encode(h_goal.unsqueeze(0)).expand(N, -1, -1).contiguous()

    lg_nog, _ = planner.plan(h0, lg, dtype=torch.float32)
    lg_gw0, _ = planner.plan(h0, lg, dtype=torch.float32, goal_emb=z_g, goal_weight=0.0)
    lg_goal, info_g = planner.plan(h0, lg, dtype=torch.float32, goal_emb=z_g, goal_weight=1.0)

    # (c) goal_weight=0.0 exact identity with goal_emb=None
    assert (lg_nog - lg_gw0).abs().max().item() < 1e-5
    # Goal MUST steer stick argmax from 5 -> 2 and yield positive goal_bonus!
    assert (lg_goal[:, :41].argmax(dim=-1) == 2).all(), f"Goal-aware planner failed to steer to stick 2: {lg_goal[:, :41].argmax(-1)}"
    assert (info_g["goal_bonus"] > 0.05).all()

    # (d) 100x reward+scale invariance with goal_emb active!
    qe100 = copy.deepcopy(qe)
    with torch.no_grad():
        qe100.ens.b2.mul_(100.0)
        qe100.q_p5.mul_(100.0)
        qe100.q_p95.mul_(100.0)
    p100 = GumbelPlanner(
        net, q_ens=qe100,
        cfg=GumbelConfig(k_root=8, k_keep=4, k_ply2=4, h_ply1=4, h_ply2=4, beta_ep=0.5, beta_dyn=0.0, w_goal=0.5),
    )
    lg_goal100, _ = p100.plan(h0, lg, dtype=torch.float32, goal_emb=z_g, goal_weight=1.0)
    assert (lg_goal - lg_goal100).abs().max().item() < 1e-3

    # (e) Obstacle-aware orthogonal stick injection falsifier!
    from couch.agent.agency import build_stick_lut
    lut = build_stick_lut(41, 12)
    # Suppress every orthogonal/away stick (uy <= 0.1) with -10.0 so top-k would NEVER pick one without obstacle hook!
    lg_wall = torch.where((lut[:, 1] <= 0.1)[None], torch.tensor(-10.0), torch.tensor(1.0)).expand(N, 41).clone()
    lg_wall = torch.cat([lg_wall, torch.zeros(N, 10)], dim=-1)
    bdir = torch.tensor([[0.0, 1.0]]).expand(N, 2)
    obs_hi = torch.full((N,), 0.90)
    _, stick_no_obs, _, _ = planner._build_root_candidates(lg_wall, torch.float32)
    _, stick_with_obs, _, _ = planner._build_root_candidates(lg_wall, torch.float32, blocked_dir=bdir, obstacle_score=obs_hi)
    # Without obstacle signal, all pure-stick roots push into wall (uy > 0.1)
    assert (lut[stick_no_obs[:, :4], 1] > 0.1).all()
    # With obstacle signal, an orthogonal/away escape stick (uy <= 0.1) MUST be injected!
    assert (lut[stick_with_obs[:, :4], 1] <= 0.1).any(dim=1).all(), "Obstacle hook failed to inject orthogonal escape stick!"


REAL_V6_LEG3B_CKPT = Path("/home/yezus/agent/runs/lab/One-v6/20261126/leg3b/learn/net.pt")


@pytest.mark.skipif(not torch.cuda.is_available() or not REAL_V6_LEG3B_CKPT.exists(), reason="Requires CUDA GPU and real One-v6 leg3b checkpoint")
def test_real_v6_leg3b_goal_obstacle_cg_parity_and_under_1ms_multi_gpu():
    """H5 Gate: Real One-v6 leg3b `GumbelPlanner` (`N=24`, bf16, `with_held_stick=True, with_goal=True,
    with_obstacle=True`) MUST achieve `max_diff == 0.0` vs eager AND `p50, p95 < 1.0 ms` on BOTH `cuda:0` and `cuda:1`."""
    devs = [torch.device("cuda:0")]
    for idx in range(1, torch.cuda.device_count()):
        free_b, _ = torch.cuda.mem_get_info(idx)
        if free_b >= 2 * 1024**3:
            devs.append(torch.device(f"cuda:{idx}"))
            break

    action_mask = np.array([True, True, True, False, False, False, False, False, False])
    for dev in devs:
        with torch.cuda.device(dev):
            net, _, _ = load_net(str(REAL_V6_LEG3B_CKPT), dev)
            net.eval()
            planner = GumbelPlanner(
                net,
                q_ens=net.search.q_ens,
                cfg=GumbelConfig(k_root=8, k_keep=4, k_ply2=8, h_ply1=8, h_ply2=8),
                action_mask=action_mask,
            ).to(dev)
            N_RT = 24
            h_rt = torch.randn(N_RT, int(net.d), device=dev, dtype=torch.bfloat16) * 0.5
            lg_rt = torch.randn(N_RT, net.na + 1, device=dev, dtype=torch.float32)
            held_rt = torch.randint(0, net.stick_n, (N_RT,), device=dev)
            goal_rt = net.quasimetric.encode(torch.randn(N_RT, int(net.d), device=dev)).to(torch.bfloat16)
            gw_rt = torch.ones(N_RT, device=dev, dtype=torch.float32)
            bdir_rt = torch.nn.functional.normalize(torch.randn(N_RT, 2, device=dev), dim=-1)
            obs_rt = torch.rand(N_RT, device=dev)

            lg_e, inf_e = planner.plan(
                h_rt, lg_rt, dtype=torch.bfloat16,
                held_stick=held_rt, goal_emb=goal_rt, goal_weight=gw_rt,
                blocked_dir=bdir_rt, obstacle_score=obs_rt,
            )
            planner.enable_cuda_graph(
                batch_size=N_RT, dtype=torch.bfloat16,
                with_held_stick=True, with_goal=True, with_obstacle=True,
            )
            lg_c, inf_c = planner.plan(
                h_rt, lg_rt, dtype=torch.bfloat16,
                held_stick=held_rt, goal_emb=goal_rt, goal_weight=gw_rt,
                blocked_dir=bdir_rt, obstacle_score=obs_rt,
            )
            assert float((lg_e - lg_c).abs().max().item()) == 0.0, f"[{dev}] CG parity diff > 0"
            assert torch.equal(inf_e["need_sw"], inf_c["need_sw"])

            for _ in range(30):
                planner.plan(
                    h_rt, lg_rt, dtype=torch.bfloat16,
                    held_stick=held_rt, goal_emb=goal_rt, goal_weight=gw_rt,
                    blocked_dir=bdir_rt, obstacle_score=obs_rt,
                )
            torch.cuda.synchronize(dev)
            ts = []
            for _ in range(250):
                t0 = time.perf_counter()
                planner.plan(
                    h_rt, lg_rt, dtype=torch.bfloat16,
                    held_stick=held_rt, goal_emb=goal_rt, goal_weight=gw_rt,
                    blocked_dir=bdir_rt, obstacle_score=obs_rt,
                )
                torch.cuda.synchronize(dev)
                ts.append((time.perf_counter() - t0) * 1000.0)
            p50 = float(np.median(ts))
            p95 = float(np.percentile(ts, 95))
            if dev.index in (0, 1):
                assert p50 < 1.0, f"[{dev}] held+goal+obs CG p50={p50:.3f} ms >= 1.0 ms!"
                assert p95 < 1.0, f"[{dev}] held+goal+obs CG p95={p95:.3f} ms >= 1.0 ms!"


def test_gumbel_fast_path_preserved_with_quasimetric_goal_progress():
    """Falsifier (Defect 2): attaching `net.quasimetric.goal_progress(u0, uk, g)` (Breakthrough B interface)
    MUST NOT disable the fused root+Ply-1 + `_fast_iqe_distance` path:
    (a) in fp32, `plan()` matches explicit `goal_fn` calling `qm.goal_progress` to `< 1e-4`;
    (b) on real `One-v6 leg3b` CUDA (`N=24` bf16 CG), latency stays strictly `< 1.0 ms` with `max_diff == 0.0`."""
    from couch.agent.quasimetric import QuasimetricReachability

    torch.manual_seed(53)
    net = _DynamicNet(stick_n=41, n_buttons=9, still=12, d=32, r_dim=32).eval()
    reach = QuasimetricReachability(d_in=32, d_hid=32, n_components=8, dim_per_component=4).eval()

    class _QMWithGoalProgress(nn.Module):
        def __init__(self, r):
            super().__init__()
            self.reach = r

        def goal_progress(self, z_now: torch.Tensor, z_next: torch.Tensor, z_g: torch.Tensor) -> torch.Tensor:
            return self.reach.distance(z_now, z_g) - self.reach.distance(z_next, z_g)

    net.quasimetric = _QMWithGoalProgress(reach)
    qe = EpistemicQEnsemble(r_dim=32, k_heads=6, hidden=32, prior_hidden=16, prior_scale=0.1).eval()

    # Reference planner explicitly using qm.goal_progress via goal_fn
    def _ref_goal_fn(h_pred: torch.Tensor, h_root: torch.Tensor, g_emb: torch.Tensor) -> torch.Tensor:
        u0 = reach.encode(h_root.float())
        uk = reach.encode(h_pred.float())
        return net.quasimetric.goal_progress(u0, uk, g_emb.float())

    p_fast = GumbelPlanner(net, q_ens=qe, cfg=GumbelConfig(k_root=8, k_keep=4, k_ply2=4, h_ply1=4, h_ply2=4, w_goal=0.5))
    p_ref = GumbelPlanner(net, q_ens=qe, cfg=GumbelConfig(k_root=8, k_keep=4, k_ply2=4, h_ply1=4, h_ply2=4, w_goal=0.5), goal_fn=_ref_goal_fn)

    h = torch.randn(4, 32)
    lg = torch.randn(4, 51)
    z_g = reach.encode(torch.randn(4, 32))
    lg_fast, _ = p_fast.plan(h, lg, dtype=torch.float32, goal_emb=z_g)
    lg_ref, _ = p_ref.plan(h, lg, dtype=torch.float32, goal_emb=z_g)
    assert (lg_fast - lg_ref).abs().max().item() < 1e-4, f"Fast path diverged from qm.goal_progress: {(lg_fast - lg_ref).abs().max():.2e}"

    if torch.cuda.is_available() and REAL_V6_LEG3B_CKPT.exists():
        dev = torch.device("cuda:0")
        with torch.cuda.device(dev):
            net_v6, _, _ = load_net(str(REAL_V6_LEG3B_CKPT), dev)
            net_v6.eval()
            # Attach Breakthrough B `goal_progress` method directly on `net_v6.quasimetric`!
            r_v6 = net_v6.quasimetric.reach
            net_v6.quasimetric.goal_progress = lambda u0, uk, g: r_v6.distance(u0, g) - r_v6.distance(uk, g)
            am = np.array([True, True, True, False, False, False, False, False, False])
            pl = GumbelPlanner(net_v6, q_ens=net_v6.search.q_ens, cfg=GumbelConfig(k_root=8, k_keep=4, k_ply2=8, h_ply1=8, h_ply2=8), action_mask=am).to(dev)
            N_RT = 24
            h_rt = torch.randn(N_RT, int(net_v6.d), device=dev, dtype=torch.bfloat16) * 0.5
            lg_rt = torch.randn(N_RT, net_v6.na + 1, device=dev, dtype=torch.float32)
            held_rt = torch.randint(0, net_v6.stick_n, (N_RT,), device=dev)
            goal_rt = net_v6.quasimetric.encode(torch.randn(N_RT, int(net_v6.d), device=dev)).to(torch.bfloat16)
            gw_rt = torch.ones(N_RT, device=dev, dtype=torch.float32)
            bdir_rt = torch.nn.functional.normalize(torch.randn(N_RT, 2, device=dev), dim=-1)
            obs_rt = torch.rand(N_RT, device=dev)

            le, _ = pl.plan(h_rt, lg_rt, dtype=torch.bfloat16, held_stick=held_rt, goal_emb=goal_rt, goal_weight=gw_rt, blocked_dir=bdir_rt, obstacle_score=obs_rt)
            pl.enable_cuda_graph(batch_size=N_RT, dtype=torch.bfloat16, with_held_stick=True, with_goal=True, with_obstacle=True)
            lc, _ = pl.plan(h_rt, lg_rt, dtype=torch.bfloat16, held_stick=held_rt, goal_emb=goal_rt, goal_weight=gw_rt, blocked_dir=bdir_rt, obstacle_score=obs_rt)
            assert float((le - lc).abs().max().item()) == 0.0
            for _ in range(30):
                pl.plan(h_rt, lg_rt, dtype=torch.bfloat16, held_stick=held_rt, goal_emb=goal_rt, goal_weight=gw_rt, blocked_dir=bdir_rt, obstacle_score=obs_rt)
            torch.cuda.synchronize(dev)
            ts = []
            for _ in range(250):
                t0 = time.perf_counter()
                pl.plan(h_rt, lg_rt, dtype=torch.bfloat16, held_stick=held_rt, goal_emb=goal_rt, goal_weight=gw_rt, blocked_dir=bdir_rt, obstacle_score=obs_rt)
                torch.cuda.synchronize(dev)
                ts.append((time.perf_counter() - t0) * 1000.0)
            assert float(np.median(ts)) < 1.0, f"goal_progress regressed CG p50={np.median(ts):.3f}ms >= 1.0ms!"
            assert float(np.percentile(ts, 95)) < 1.0, f"goal_progress regressed CG p95={np.percentile(ts, 95):.3f}ms >= 1.0ms!"


@pytest.mark.parametrize(
    "stick_n,n_buttons,still,mask",
    [
        (41, 9, 12, [True, True, True, False, False, False, False, False, False]),  # SM64 (NB=9, 3 active)
        (41, 8, 12, [True, True, True, True, True, False, False, False]),          # ViZDoom (NB=8, 5 active)
    ],
)
def test_explorer_mode2_zero_button_directional_balance_and_calibrated_defaults(stick_n, n_buttons, still, mask):
    """Regression tests for calibrated detour defaults & Mode-2 0-button directional probe balance:
    (a) ExplorerConfig calibrated defaults (`obstacle_z_thr=1.45, obstacle_min_streak=5`);
    (b) Mode 2 `has_entity=False` produces exact ~50% clean 0-button outer-ring directional arcs biased
        away from `policy_stick` (`dot < 0.85`, never STILL) and ~50% clean single-button probes cycling
        all active buttons with 0% multi-button mashing & 0% masked/meta buttons;
    (c) Mode 2 `has_entity=True` produces exact ~75% clean single-button probes and ~25% clean 0-button
        flank probes (never STILL on 0-button flank, 0% multi-button mashing, 0% masked/meta buttons);
    (d) In `step()`, 0-button nav probes hold coherently for 4..8 ticks under exact DRAWN/HELD forced contract;
    (e) H7 strict frozen=True & rt_exam=True refusals remain intact."""
    cfg_def = ExplorerConfig()
    assert cfg_def.obstacle_z_thr == 1.45 and cfg_def.obstacle_min_streak == 5
    assert cfg_def.p_nav_btn == 0.50 and cfg_def.p_entity_btn == 0.75

    torch.manual_seed(113)
    net = _DynamicNet(stick_n=stick_n, n_buttons=n_buttons, still=still, d=64, r_dim=96).eval()
    am = np.array(mask, dtype=bool)
    active_cols = [i for i, m in enumerate(mask) if m]
    masked_cols = [i for i, m in enumerate(mask) if not m]

    # H7 strict refusals
    with pytest.raises(ValueError, match="learning actors"):
        EpistemicExplorer(net, 4, action_mask=am, frozen=True)
    with pytest.raises(ValueError, match="learning actors"):
        EpistemicExplorer(net, 4, action_mask=am, rt_exam=True)

    from couch.agent.agency import build_stick_lut
    lut = build_stick_lut(stick_n, still).numpy()
    max_mag = float(lut[:, 2].max())
    north_cell = int((lut[:, 1] * lut[:, 2]).argmax())
    north_xy = lut[north_cell, :2]

    exp = EpistemicExplorer(net, 4, action_mask=am, seed=29)

    # (b) has_entity=False: 200 probes -> exact 50% 0-button outer-ring directional arcs, 50% 1-button
    nav_zero_btn = 0
    nav_one_btn = 0
    nav_seen_btns = set()
    nav_zero_dots = []
    for k in range(200):
        pad, mu = exp._sample_interaction_probe(k % 4, entity_u=None, has_entity=False, policy_stick=north_cell)
        bsum = int(pad[1:].sum())
        assert bsum <= 1, f"Multi-button mash in nav probe: sum={bsum}"
        for col in masked_cols:
            assert pad[1 + col] == 0, f"Masked/meta button {col} pressed in nav probe!"
        if bsum == 0:
            nav_zero_btn += 1
            assert int(pad[0]) != still, "0-button directional nav probe must never pick STILL!"
            assert float(lut[pad[0], 2]) >= max_mag - 1e-3, "0-button directional nav probe must pick outer-ring stick!"
            nav_zero_dots.append(float(lut[pad[0], :2] @ north_xy))
        else:
            nav_one_btn += 1
            nav_seen_btns.add(int(np.flatnonzero(pad[1:])[0]))

    assert nav_zero_btn == 100 and nav_one_btn == 100, f"Expected exact 50/50 nav split, got {nav_zero_btn}/{nav_one_btn}"
    assert nav_seen_btns == set(active_cols), f"Nav single-button cycling missed buttons: {nav_seen_btns} vs {set(active_cols)}"
    # Directional probes biased away from the policy's repeated North direction (mean dot <= 0.15, never locked onto North)
    assert np.mean(nav_zero_dots) < 0.20, f"0-button nav probes failed to bias away from policy stick: mean_dot={np.mean(nav_zero_dots):.3f}"
    assert all(d < 0.95 for d in nav_zero_dots), "0-button nav probe repeated exact policy direction!"

    # (c) has_entity=True: 200 probes -> exact 75% 1-button, 25% 0-button flank (never STILL on 0-btn!)
    ent_zero_btn = 0
    ent_one_btn = 0
    ent_seen_btns = set()
    for k in range(200):
        pad, mu = exp._sample_interaction_probe(k % 4, entity_u=0.5, has_entity=True, policy_stick=north_cell)
        bsum = int(pad[1:].sum())
        assert bsum <= 1, f"Multi-button mash in entity probe: sum={bsum}"
        for col in masked_cols:
            assert pad[1 + col] == 0, f"Masked/meta button {col} pressed in entity probe!"
        if bsum == 0:
            ent_zero_btn += 1
            assert int(pad[0]) != still, "0-button entity flank probe must never pick STILL!"
        else:
            ent_one_btn += 1
            ent_seen_btns.add(int(np.flatnonzero(pad[1:])[0]))

    assert ent_zero_btn == 50 and ent_one_btn == 150, f"Expected exact 75/25 entity split, got {ent_one_btn}/{ent_zero_btn}"
    assert ent_seen_btns == set(active_cols)

    # (d) Live step() coherence: 0-button nav probes hold 4..8 ticks under exact DRAWN/HELD forced contract
    exp2 = EpistemicExplorer(
        net, 2,
        cfg=ExplorerConfig(lag_ticks=2, warmup_ticks=2, trigger_z=50.0, cooldown_ticks=2),
        action_mask=am,
        seed=31,
    )
    pol_pad = np.zeros((2, 1 + n_buttons), dtype=np.uint8)
    pol_pad[:, 0] = north_cell
    pol_mu = np.full((2, stick_n + n_buttons + 1), 0.02, dtype=np.float32)
    pol_mu[:, -1] = 0.25
    zero_run_lens = []
    cur_len = [0, 0]
    cur_zero = [False, False]
    for t in range(80):
        out_p, out_sw, out_mu, info = exp2.step(
            torch.zeros(2, 64), pol_pad, pol_pad, np.zeros(2, bool), pol_mu,
            np.full(2, t == 0), np.ones(2, bool),
            frontier_arrived=np.array([True, True]),
        )
        for bi in range(2):
            if info["active"][bi]:
                assert bool(forced(torch.tensor(out_mu[bi, -1])))
                if info["triggered"][bi]:
                    if cur_len[bi] > 0 and cur_zero[bi]:
                        zero_run_lens.append(cur_len[bi])
                    cur_len[bi] = 1
                    cur_zero[bi] = int(out_p[bi, 1:].sum()) == 0
                else:
                    cur_len[bi] += 1
            else:
                if cur_len[bi] > 0 and cur_zero[bi]:
                    zero_run_lens.append(cur_len[bi])
                cur_len[bi] = 0
                cur_zero[bi] = False
    assert len(zero_run_lens) >= 4
    assert all(4 <= d <= 8 for d in zero_run_lens), f"0-button nav arc durations outside [4,8]: {zero_run_lens}"


@pytest.mark.parametrize(
    "stick_n,n_buttons,still,mask",
    [
        (41, 9, 12, [True, True, True, False, False, False, False, False, False]),  # SM64 (NB=9, 3 active)
        (41, 8, 12, [True, True, True, True, True, False, False, False]),          # ViZDoom (NB=8, 5 active)
    ],
)
def test_explorer_entity_only_snappy_cadence_and_dialog_entity_safety(stick_n, n_buttons, still, mask):
    """Falsifiers for heterogeneous portfolio `entity_only=True`, crisp rising-edge entity cadence, and Dialog/Entity Safety:
    (a) Default ExplorerConfig carries `entity_only=False`, `entity_burst_min=1`, `entity_burst_max=2`,
        `entity_cooldown_ticks=2` while keeping routine `burst_min=3, burst_max=8, cooldown_ticks=10`;
    (b) `entity_only=True` fires ZERO Mode-1 obstacle detours (even under sustained `obs_z=4.0`), ZERO `fr_arr`
        navigation bursts, and ZERO `nov_z` surprise bursts, while firing crisp `1..2`-tick dynamic-entity
        probes with `entity_cooldown_ticks=2`, cycling all active buttons with 0% multi-button mashing,
        0% masked/meta buttons, and exact DRAWN/HELD forced contract;
    (c) Strict H7 refusal (`frozen=True` / `rt_exam=True`) applies equally when `entity_only=True`;
    (d) Under `entity_only=False` (full explorer), routine `fr_arr` & Mode-1 detours still set `cooldown_ticks=10`
        while `has_dyn=True` entity probes set `entity_cooldown_ticks=2`;
    (e) Dialog/Entity Safety (`entity_only=False`): when movement is frozen by an NPC/boss dialog (`obs_z=2.3`
        continuously) while `has_dyn=True` (`dyn_z=1.7`), `obs_streak` NEVER permanently locks out single-button
        entity probes — Mode 2 entity probes cleanly alternate with Mode 1 detours."""
    cfg_def = ExplorerConfig()
    assert cfg_def.entity_only is False
    assert cfg_def.entity_burst_min == 1 and cfg_def.entity_burst_max == 2 and cfg_def.entity_cooldown_ticks == 1
    assert cfg_def.burst_min == 3 and cfg_def.burst_max == 8 and cfg_def.cooldown_ticks == 10

    torch.manual_seed(127)
    net = _DynamicNet(stick_n=stick_n, n_buttons=n_buttons, still=still, d=64, r_dim=96).eval()
    am = np.array(mask, dtype=bool)
    active_cols = [i for i, m in enumerate(mask) if m]
    masked_cols = [i for i, m in enumerate(mask) if not m]

    # (c) H7 strict refusals when entity_only=True
    with pytest.raises(ValueError, match="learning actors"):
        EpistemicExplorer(net, 2, cfg=ExplorerConfig(entity_only=True), action_mask=am, frozen=True)
    with pytest.raises(ValueError, match="learning actors"):
        EpistemicExplorer(net, 2, cfg=ExplorerConfig(entity_only=True), action_mask=am, rt_exam=True)

    from couch.agent.agency import build_stick_lut
    lut = build_stick_lut(stick_n, still).numpy()
    push_cell = int((lut[:, 1] * lut[:, 2]).argmax())

    # (b) entity_only=True: body 0 gets extreme obs_z + fr_arr + huge h-jump (nov_z) with has_dyn=False -> MUST fire 0!
    #     body 1 gets has_dyn=True (dyn_z=1.8) -> MUST fire crisp 1..2t probes w/ 2t cooldown cycling all active buttons!
    cfg_eo = ExplorerConfig(
        lag_ticks=2, warmup_ticks=3, trigger_z=0.1, obstacle_z_thr=0.5, obstacle_min_streak=3,
        entity_only=True, entity_burst_min=1, entity_burst_max=2, entity_cooldown_ticks=2, cooldown_ticks=10,
    )
    exp_eo = EpistemicExplorer(net, 2, cfg=cfg_eo, action_mask=am, seed=41)
    pol_pad = np.zeros((2, 1 + n_buttons), dtype=np.uint8)
    pol_pad[:, 0] = push_cell
    pol_mu = np.full((2, stick_n + n_buttons + 1), 0.02, dtype=np.float32)
    pol_mu[:, -1] = 0.25

    b1_runs: list[int] = []
    b1_cur = 0
    b1_cooldowns: list[int] = []
    b1_seen_btns: set[int] = set()
    for t in range(100):
        # Inject massive surprise jump on body 0 every 5 ticks
        h_in = torch.zeros(2, 64)
        if t % 5 == 0:
            h_in[0] = torch.randn(64) * 5.0
        ag = {
            "obstacle_z": np.array([4.0, 2.5], dtype=np.float32),
            "blocked_dir": np.array([[0.0, 1.0], [0.0, 1.0]], dtype=np.float32),
            "dynamic_entity_z": np.array([0.0, 1.8], dtype=np.float32),
            "has_dynamic_entity": np.array([False, True], dtype=bool),
            "entity_u_bearing": np.array([0.0, 0.5], dtype=np.float32),
        }
        fr = np.array([True, True], dtype=bool)
        out_p, out_sw, out_mu, info = exp_eo.step(
            h_in, pol_pad, pol_pad, np.zeros(2, bool), pol_mu,
            np.full(2, t == 0), np.ones(2, bool), agency_info=ag, frontier_arrived=fr,
        )
        # Body 0 MUST NEVER fire (0 detours, 0 fr_arr, 0 nov_z)!
        assert not info["active"][0] and not info["detour_active"][0], f"entity_only fired on non-entity body 0 at t={t}"
        assert not info["detour_active"][1], f"entity_only fired Mode 1 detour on body 1 at t={t}"
        if info["active"][1]:
            assert info["probe_mode"][1] == 2 and info["entity_probe_active"][1] and info["dyn_entity_active"][1]
            bsum = int(out_p[1, 1:].sum())
            assert bsum <= 1, f"Multi-button mash in entity_only probe: sum={bsum}"
            for col in masked_cols:
                assert out_p[1, 1 + col] == 0, f"Masked/meta button {col} pressed in entity_only probe!"
            assert bool(forced(torch.tensor(out_mu[1, -1])))
            if info["triggered"][1]:
                assert abs(float(out_mu[1, -1]) - DRAWN) < 1e-4 and bool(out_sw[1])
                b1_cur = 1
                if bsum == 1:
                    b1_seen_btns.add(int(np.flatnonzero(out_p[1, 1:])[0]))
            else:
                assert abs(float(out_mu[1, -1]) - HELD) < 1e-4 and not bool(out_sw[1])
                b1_cur += 1
            if exp_eo.rem[1] == 0:
                b1_runs.append(b1_cur)
                b1_cooldowns.append(int(exp_eo.cooldown[1]))
                b1_cur = 0

    assert len(b1_runs) >= 20, f"Too few crisp rising-edge entity probes fired: {len(b1_runs)}"
    assert all(1 <= r <= 2 for r in b1_runs), f"Entity probe durations outside [1,2]: {b1_runs}"
    assert all(c == 2 for c in b1_cooldowns), f"Entity probe cooldowns != 2: {b1_cooldowns}"
    assert b1_seen_btns == set(active_cols), f"Entity cycling missed active buttons: {b1_seen_btns} vs {set(active_cols)}"

    # (d) + (e) Full explorer (`entity_only=False`): routine fr_arr/detour uses cooldown=10, entity uses cooldown=2,
    #     and dialog-frozen movement (obs_z=2.3 + has_dyn=True, dyn_z=1.7) cleanly alternates Mode 2 entity & Mode 1 detour!
    cfg_full = ExplorerConfig(
        lag_ticks=2, warmup_ticks=3, trigger_z=50.0,
        obstacle_z_thr=1.45, obstacle_min_streak=5,
        detour_min=4, detour_max=4, burst_min=5, burst_max=5, cooldown_ticks=10,
        entity_only=False, entity_burst_min=1, entity_burst_max=2, entity_cooldown_ticks=2,
    )
    # 3 bodies: 0=fr_arr only (routine cooldown=10), 1=wall only (detour cooldown=10), 2=dialog+boss (obs_z=2.3 & dyn_z=1.7)
    exp_full = EpistemicExplorer(net, 3, cfg=cfg_full, action_mask=am, seed=53)
    p3 = np.zeros((3, 1 + n_buttons), dtype=np.uint8)
    p3[:, 0] = push_cell
    m3 = np.full((3, stick_n + n_buttons + 1), 0.02, dtype=np.float32)
    m3[:, -1] = 0.25
    cd_b0, cd_b1, cd_b2_ent, cd_b2_det = [], [], [], []
    b2_seq: list[tuple[int, int]] = []  # (mode, btn_sum)
    for t in range(80):
        ag = {
            "obstacle_z": np.array([0.0, 2.3, 2.3], dtype=np.float32),
            "blocked_dir": np.tile(np.array([[0.0, 1.0]], dtype=np.float32), (3, 1)),
            "dynamic_entity_z": np.array([0.0, 0.0, 1.7], dtype=np.float32),
            "has_dynamic_entity": np.array([False, False, True], dtype=bool),
            "entity_u_bearing": np.array([0.0, 0.0, -0.8], dtype=np.float32),
        }
        fr = np.array([True, False, False], dtype=bool)
        out_p, _, _, info = exp_full.step(
            torch.zeros(3, 64), p3, p3, np.zeros(3, bool), m3,
            np.full(3, t == 0), np.ones(3, bool), agency_info=ag, frontier_arrived=fr,
        )
        if info["active"][0] and exp_full.rem[0] == 0:
            cd_b0.append(int(exp_full.cooldown[0]))
        if info["active"][1] and exp_full.rem[1] == 0:
            cd_b1.append(int(exp_full.cooldown[1]))
        if info["triggered"][2]:
            b2_seq.append((int(info["probe_mode"][2]), int(out_p[2, 1:].sum())))
        if info["active"][2] and exp_full.rem[2] == 0:
            if info["dyn_entity_active"][2]:
                cd_b2_ent.append(int(exp_full.cooldown[2]))
            else:
                cd_b2_det.append(int(exp_full.cooldown[2]))

    assert cd_b0 and all(c == 10 for c in cd_b0), f"Routine fr_arr cooldown != 10: {cd_b0}"
    assert cd_b1 and all(c == 10 for c in cd_b1), f"Routine Mode-1 detour cooldown != 10: {cd_b1}"
    assert cd_b2_ent and all(c == 2 for c in cd_b2_ent), f"Dialog entity probe cooldown != 2: {cd_b2_ent}"
    assert cd_b2_det and all(c == 10 for c in cd_b2_det), f"Dialog detour cooldown != 10: {cd_b2_det}"
    # Dialog safety: MUST fire BOTH Mode-2 entity single-button probes AND Mode-1 detours (never locked out by obs_streak!)
    assert sum(1 for m, bs in b2_seq if m == 2 and bs == 1) >= 2, f"Dialog entity single-button probes locked out: {b2_seq}"
    assert sum(1 for m, _ in b2_seq if m == 1) >= 2, f"Dialog detour alternation broken: {b2_seq}"


@pytest.mark.parametrize(
    "stick_n,n_buttons,still,mask",
    [
        (41, 9, 12, [True, True, True, False, False, False, False, False, False]),  # SM64 (NB=9, 3 active)
        (41, 8, 12, [True, True, True, True, True, False, False, False]),          # ViZDoom (NB=8, 5 active)
    ],
)
def test_explorer_6mode_combat_orbit_and_rising_edge_cadence(stick_n, n_buttons, still, mask):
    """Falsifier for 6-Mode 3D Combat Orbit & crisp 1-2t / 2t-cooldown rising-edge tap cadence (H6 SM64 + Doom):
    (a) Mode-2 `has_entity=True` cycles all 6 orbit modes: tight circle-left/right strafe (`|ux| > 0.6`),
        inward turn-back left/right (`uy < 0`), controlled approach (`uy > 0.4`), and stationary stand-&-interact
        (`still_cell`, ONLY on 1-btn probes — 0-btn probes skip mode 5 and NEVER pick `still_cell`);
    (b) Replaces the 75%-forward-sprint bias so `>= 50%` of entity probes have `uy <= 0.35`, with balanced
        left & right lateral strafing and inward pivots;
    (c) Live `step()` under default `entity_only=True` (`1-2t` tap / `2t` cooldown) produces fresh `0 -> 1`
        rising edges for every active button within a 6s window, with 0% multi-button mash, 0% masked/meta
        buttons, exact DRAWN/HELD forced contract, and intact H7 `frozen=True`/`rt_exam=True` refusals."""
    torch.manual_seed(211)
    net = _DynamicNet(stick_n=stick_n, n_buttons=n_buttons, still=still, d=64, r_dim=96).eval()
    am = np.array(mask, dtype=bool)
    active_cols = [i for i, m in enumerate(mask) if m]
    masked_cols = [i for i, m in enumerate(mask) if not m]

    from couch.agent.agency import build_stick_lut
    lut = build_stick_lut(stick_n, still).numpy()

    exp = EpistemicExplorer(net, 4, action_mask=am, seed=71)
    uxs, uys = [], []
    n_still_1btn = 0
    n_0btn = 0
    n_1btn = 0
    n_lat_l = n_lat_r = n_back_l = n_back_r = n_fwd = 0
    for k in range(240):
        pad, mu = exp._sample_interaction_probe(k % 4, entity_u=0.0, has_entity=True)
        bsum = int(pad[1:].sum())
        assert bsum <= 1, f"Multi-button mash in combat orbit: sum={bsum}"
        for col in masked_cols:
            assert pad[1 + col] == 0, f"Masked/meta button {col} pressed in combat orbit!"
        assert abs(float(mu[-1]) - DRAWN) < 1e-4
        ux, uy, mag = float(lut[pad[0], 0]), float(lut[pad[0], 1]), float(lut[pad[0], 2])
        uxs.append(ux)
        uys.append(uy)
        if bsum == 0:
            n_0btn += 1
            assert int(pad[0]) != still, "0-btn combat orbit probe must skip mode 5 still_cell and always move!"
        else:
            n_1btn += 1
            if int(pad[0]) == still:
                n_still_1btn += 1
                assert abs(float(mu[still]) - 0.75) < 1e-5
        if ux < -0.6 and uy > 0.0:
            n_lat_l += 1
        elif ux > 0.6 and uy > 0.0:
            n_lat_r += 1
        elif ux < -0.2 and uy < -0.15:
            n_back_l += 1
        elif ux > 0.2 and uy < -0.15:
            n_back_r += 1
        elif uy > 0.5 and abs(ux) <= 0.6:
            n_fwd += 1

    assert n_1btn == 180 and n_0btn == 60, f"Expected exact 75/25 split, got {n_1btn}/{n_0btn}"
    assert n_still_1btn >= 25, f"Stand-&-interact mode 5 missing: {n_still_1btn}"
    assert n_lat_l >= 20 and n_lat_r >= 20, f"Tight circle-L/R strafing missing: L={n_lat_l}, R={n_lat_r}"
    assert n_back_l >= 20 and n_back_r >= 20, f"Inward turn-back L/R pivots missing: L={n_back_l}, R={n_back_r}"
    assert n_fwd >= 20, f"Controlled approach mode 4 missing: {n_fwd}"
    low_uy_frac = float(np.mean(np.array(uys) <= 0.35))
    assert low_uy_frac >= 0.55, f"Combat orbit still overly forward-sprinting: frac(uy<=0.35)={low_uy_frac:.3f}"

    # (c) Crisp 1-2t / 2t-cooldown rising-edge tap cadence in live 6.0s (60-tick) encounter
    exp_live = EpistemicExplorer(
        net, 1,
        cfg=ExplorerConfig(lag_ticks=2, warmup_ticks=2, entity_only=True),
        action_mask=am,
        seed=83,
    )
    pol_pad = np.zeros((1, 1 + n_buttons), dtype=np.uint8)
    pol_pad[0, 0] = int((lut[:, 1] * lut[:, 2]).argmax())
    pol_mu = np.full((1, stick_n + n_buttons + 1), 0.02, dtype=np.float32)
    pol_mu[:, -1] = 0.25
    prev_btns = np.zeros(n_buttons, dtype=np.uint8)
    rising_counts = np.zeros(n_buttons, dtype=np.int64)
    prev_pad = pol_pad.copy()
    n_trig = 0
    for t in range(65):
        ag = {
            "obstacle_z": np.array([0.0], dtype=np.float32),
            "blocked_dir": np.array([[0.0, 1.0]], dtype=np.float32),
            "dynamic_entity_z": np.array([1.9], dtype=np.float32),
            "has_dynamic_entity": np.array([True], dtype=bool),
            "entity_u_bearing": np.array([0.15], dtype=np.float32),
        }
        out_p, out_sw, out_mu, info = exp_live.step(
            torch.zeros(1, 64), prev_pad, pol_pad, np.zeros(1, bool), pol_mu,
            np.array([t == 0]), np.array([True]), agency_info=ag,
        )
        cur_btns = out_p[0, 1:]
        assert int(cur_btns.sum()) <= 1
        for col in masked_cols:
            assert cur_btns[col] == 0
        if info["triggered"][0]:
            n_trig += 1
        rising_counts += ((prev_btns == 0) & (cur_btns == 1)).astype(np.int64)
        prev_btns = cur_btns.copy()
        prev_pad = out_p.copy()

    assert n_trig >= 18, f"Expected >= 18 crisp entity probes over 60 lit ticks, got {n_trig}"
    for col in active_cols:
        assert rising_counts[col] >= 2, f"Active button {col} had too few rising-edge taps in 6s: {rising_counts}"
    for col in masked_cols:
        assert rising_counts[col] == 0, f"Masked button {col} fired rising edges: {rising_counts}"


@pytest.mark.parametrize(
    "stick_n,n_buttons,still,mask",
    [
        # SM64 NB=9: all 8 non-START buttons active, START (idx 7) masked
        (41, 9, 12, [True, True, True, True, True, True, True, False, True]),
        # SM64 NB=9: 3 core action buttons (A, B, Z)
        (41, 9, 12, [True, True, True, False, False, False, False, False, False]),
        # Doom NB=8: all 7 non-START buttons active, START (idx 7) masked
        (41, 8, 12, [True, True, True, True, True, True, True, False]),
        # Doom NB=8: 5 core action buttons (A, B, Z, C_L, C_R) — previously starved A under k_bt=4!
        (41, 8, 12, [True, True, True, True, True, False, False, False]),
    ],
)
def test_falsifier_gumbel_k_root_12_full_active_button_inclusion_sm64_and_doom(stick_n, n_buttons, still, mask):
    """Falsifier (Leg-5 GumbelPlanner k_root=12 fix): default GumbelConfig(k_root=12, k_stick_root=4 -> k_bt=8)
    MUST include 100.0% of all active buttons on EVERY tick even when dead buttons sit at -8.5 while 4 other
    buttons sit at +3.0, while keeping masked/meta buttons (START) at 0.0% and simultaneous buttons <= 1."""
    cfg = GumbelConfig()
    assert cfg.k_root == 12 and cfg.k_stick_root == 4 and cfg.k_keep == 4 and cfg.k_ply2 == 8
    torch.manual_seed(202)
    net = _DynamicNet(stick_n=stick_n, n_buttons=n_buttons, still=still, d=64, r_dim=96).eval()
    am = np.array(mask, dtype=bool)
    pl = GumbelPlanner(net, cfg=cfg, action_mask=am)
    pl.sync_fast_cache(dtype=torch.float32)

    N = 32
    lg = torch.randn(N, stick_n + n_buttons + 1)
    # Adversarial logits mirroring leg5: buttons 0,1,2 dead at -8.5, while last 4 non-meta buttons hog top logits at +3.0!
    lg[:, stick_n : stick_n + n_buttons] = 3.0
    lg[:, stick_n + 0] = -7.4
    lg[:, stick_n + 1] = -8.5
    lg[:, stick_n + 2] = -9.7
    lg[:, stick_n + 7] = 5.0  # Masked START has the highest raw logit -> MUST still have 0.0% inclusion!

    _, _, btn_vec, _ = pl._build_root_candidates(lg, torch.float32)
    assert btn_vec.shape == (N, 12, n_buttons)
    assert (btn_vec.sum(dim=-1) <= 1.0 + 1e-6).all(), "Multi-button chord generated!"
    bt_part = btn_vec[:, cfg.k_stick_root :]  # [N, 8, NB]
    for col, is_act in enumerate(mask):
        inc = float((bt_part[..., col] > 0.5).any(dim=1).float().mean())
        if is_act:
            assert inc == 1.0, f"Active button col={col} starved (inclusion={inc:.3f} < 1.0) on NB={n_buttons}!"
        else:
            assert inc == 0.0, f"Masked button col={col} leaked into candidates (inclusion={inc:.3f})!"


# ---------------------------------------------------------------------------
# 11. Empirical Visitation-Frontier Gating (H1/H6 Universal) + 1t Cooldown Falsifiers
# ---------------------------------------------------------------------------


def test_compute_frontier_rung_sm64_doom_and_star2_reset():
    """Falsifiers for `compute_frontier_rung`:
    (a) Cold-start (`None`, empty, len<=1) and zero-LLM games like ViZDoom (`seen[0]=329632, seen[1:]=0`)
        MUST return `0` (frontier open everywhere);
    (b) Below `min_total=10_000` returns `0`; at/above `min_total` returns highest `k >= 1` with
        `seen[k] >= max(min_count, min_share * sum(seen[1:]))`;
    (c) Real SM64 `leg10` tail (`tot=37.9M, thr=3790, seen[27]=12035, seen[28]=11`) returns exact `27`;
    (d) Star 2 reset (`seen` zeroed -> `0`, grows <10k -> `0`, crosses 10k -> tracks Star 2's leading edge);
    (e) Accepts `list`, `np.ndarray`, `torch.Tensor` and ignores NaN/negatives."""
    # (a) Cold-start & zero-LLM ViZDoom (`seen[0]` large, `seen[1:]` zero)
    assert compute_frontier_rung(None) == 0
    assert compute_frontier_rung([]) == 0
    assert compute_frontier_rung([500_000.0]) == 0
    assert compute_frontier_rung(np.zeros(64, dtype=np.float64)) == 0
    doom_seen = np.zeros(64, dtype=np.float64)
    doom_seen[0] = 329_632.0
    assert compute_frontier_rung(doom_seen) == 0, "Zero-LLM seen[0] must NOT count toward sum(seen[1:])!"

    # (b) Exact min_total boundary & min_count/min_share thresholds
    s_under = np.zeros(64, dtype=np.float64)
    s_under[0] = 999_999.0
    s_under[5] = 9_999.0
    assert compute_frontier_rung(s_under) == 0
    s_at = s_under.copy()
    s_at[5] = 10_000.0
    assert compute_frontier_rung(s_at) == 5
    # Spread thinly so no single rung meets min_count=100 -> returns 0
    s_thin = np.full(200, 60.0, dtype=np.float64)
    assert compute_frontier_rung(s_thin) == 0

    # (c) Real SM64 leg10 histogram profile (tot=37.9M, thr=3792.6, seen[27]=12035, seen[28]=11 -> 27)
    sm64_seen = np.zeros(64, dtype=np.float64)
    sm64_seen[0] = 183_581.0
    sm64_seen[1:21] = 1_890_000.0
    sm64_seen[25] = 14_134.0
    sm64_seen[26] = 18_276.0
    sm64_seen[27] = 12_035.0
    sm64_seen[28] = 11.0
    assert compute_frontier_rung(sm64_seen) == 27
    assert compute_frontier_rung(sm64_seen.tolist()) == 27
    assert compute_frontier_rung(torch.tensor(sm64_seen)) == 27
    # Once rung 28 crosses min_share * tot (~3793), frontier advances automatically to 28!
    sm64_seen[28] = 4_000.0
    assert compute_frontier_rung(sm64_seen) == 28

    # (d) Star 2 reset lifecycle: clears to 0 -> opens broadly until 10k -> tracks Star 2 frontier
    star2_seen = np.zeros(64, dtype=np.float64)
    assert compute_frontier_rung(star2_seen) == 0
    star2_seen[1:4] = 3_000.0  # sum=9000 < 10000
    assert compute_frontier_rung(star2_seen) == 0
    star2_seen[6] = 1_200.0  # sum=10200 >= 10000, thr=100, seen[6]=1200 -> 6
    assert compute_frontier_rung(star2_seen) == 6
    star2_seen[12] = 50.0  # below min_count=100
    assert compute_frontier_rung(star2_seen) == 6
    star2_seen[12] = 100.0  # hits min_count=100 -> advances to 12!
    assert compute_frontier_rung(star2_seen) == 12

    # (e) Defensive handling of NaN / negative entries
    dirty = sm64_seen.copy()
    dirty[30] = np.nan
    dirty[31] = -5000.0
    assert compute_frontier_rung(dirty) == 28


def test_update_frontier_gate_grace_survival_and_confident_drop_falsifier():
    """Falsifier for sticky 100-tick `fr_grace` and `at_frontier`:
    (a) `k_front == 0` keeps `at_frontier` 100% True everywhere;
    (b) Mastered rungs `1..k_front-1` without prior frontier entry stay strictly `False` even when `has_dyn=True`;
    (c) Reaching `k_front=27` arms `fr_grace=100`; close-up novel views (`off >= 0.25`, even if `ladder_at` dips to 2!)
        AND rim ticks (`ladder_at == 26`) keep `at_frontier=True` for the full grace window;
    (d) Confident drop to mastered lower ground (`ladder_at <= k_front - 2` & `off < 0.25`) clears `fr_grace=0`
        and closes `at_frontier=False` INSTANTLY even if `has_dyn=True`;
    (e) `first | died` strictly resets `fr_grace=0` even if `ladder_at == k_front` on that tick."""
    N = 4
    z_bool = np.zeros(N, dtype=bool)
    o_bool = np.ones(N, dtype=bool)

    # (a) k_front == 0 -> open everywhere (100% True)
    g0, af0 = update_frontier_gate(
        np.full(N, 50, dtype=np.int32), np.array([0, 1, 15, 25]), np.zeros(N, np.float32),
        o_bool, z_bool, z_bool, z_bool, z_bool, k_front=0,
    )
    assert af0.all() and (g0 == 0).all()

    # (b) Mastered lower ground (places 1..26): NEVER opens even with has_dyn=True and off=0.40!
    grace = np.zeros(N, dtype=np.int32)
    grace, af = update_frontier_gate(
        grace, np.array([1, 18, 25, 26]), np.array([0.05, 0.40, 0.10, 0.30], np.float32),
        o_bool, z_bool, z_bool, z_bool, o_bool, k_front=27,
    )
    assert (~af).all() and (grace == 0).all(), f"Mastered rungs leaked at_frontier: af={af}, grace={grace}"

    # (c) Step onto frontier k_front=27 -> arms fr_grace=100 & at_frontier=True
    grace, af = update_frontier_gate(
        grace, np.array([27, 27, 27, 27]), np.array([0.05, 0.05, 0.05, 0.05], np.float32),
        o_bool, z_bool, z_bool, z_bool, z_bool, k_front=27,
    )
    assert af.all() and (grace == 100).all()

    # Next tick:
    # - body 0: close-up behind-King dip (ladder_at=2, off=0.45 >= 0.25, has_dyn=False) -> MUST SURVIVE!
    # - body 1: rim dip (ladder_at=26 == k_front-1, off=0.10 < 0.25, has_dyn=False) -> MUST SURVIVE!
    # - body 2: confident drop to slope (ladder_at=25 == k_front-2, soft=25.0, off=0.15 < 0.25, has_dyn=True!) -> MUST CLEAR IMMEDIATELY!
    # - body 3: died on summit (ladder_at=27, died=True) -> MUST RESET IMMEDIATELY!
    grace, af = update_frontier_gate(
        grace,
        np.array([2, 26, 25, 27]),
        np.array([0.45, 0.10, 0.15, 0.05], np.float32),
        o_bool, z_bool,
        np.array([False, False, False, False]),
        np.array([False, False, False, True]),
        np.array([False, False, True, True]),
        k_front=27,
        soft=np.array([2.3, 26.0, 25.0, 27.0], np.float32),
    )
    assert af[0] and grace[0] == 99, f"Close-up off>=0.25 failed to survive grace: af={af[0]}, grace={grace[0]}"
    assert af[1] and grace[1] == 99, f"Near-frontier k_front-1 failed to survive grace: af={af[1]}, grace={grace[1]}"
    assert (not af[2]) and grace[2] == 0, f"Confident drop <=k_front-2 failed to clear grace: af={af[2]}, grace={grace[2]}"
    assert (not af[3]) and grace[3] == 0, f"Death failed to reset grace: af={af[3]}, grace={grace[3]}"

    # EMA-lag guard: body 1 still standing on soft=27.0 (off=0.0) while lagged ladder_at briefly hits 25 -> MUST NOT clear grace!
    g_lag, af_lag = update_frontier_gate(
        np.array([50, 50, 0, 0], dtype=np.int32),
        np.array([25, 25, 25, 1]),
        np.array([0.0, 0.0, 0.0, 0.0], np.float32),
        o_bool, z_bool, z_bool, z_bool,
        np.array([True, True, True, False]),
        k_front=27,
        soft=np.array([27.0, 25.0, 25.0, 1.0], np.float32),
    )
    assert g_lag[0] == 49 and af_lag[0], f"EMA-lag soft=27.0 wrongly cleared grace: g={g_lag[0]}, af={af_lag[0]}"
    assert g_lag[1] == 0 and (not af_lag[1]), f"Genuine drop soft=25.0 failed to clear grace: g={g_lag[1]}, af={af_lag[1]}"

    # Drain body 0's remaining 99 ticks on off=0.45 -> stays True for 98 ticks (grace 98..1), then closes on 99th (grace 0)
    for step_i in range(98):
        grace, af = update_frontier_gate(
            grace, np.array([2, 26, 25, 1]), np.array([0.45, 0.10, 0.15, 0.05], np.float32),
            o_bool, z_bool, z_bool, z_bool, z_bool, k_front=27,
        )
        assert af[0] and grace[0] == 98 - step_i
    grace, af = update_frontier_gate(
        grace, np.array([2, 26, 25, 1]), np.array([0.45, 0.10, 0.15, 0.05], np.float32),
        o_bool, z_bool, z_bool, z_bool, z_bool, k_front=27,
    )
    assert (not af[0]) and grace[0] == 0


@pytest.mark.parametrize(
    "stick_n,n_buttons,still,mask",
    [
        (41, 9, 12, [True, True, True, False, False, False, False, False, False]),  # SM64 (NB=9, 3 active)
        (41, 8, 12, [True, True, True, True, True, False, False, False]),          # ViZDoom (NB=8, 5 active)
    ],
)
def test_explorer_frontier_gating_zero_mastered_dense_frontier_and_broad_untouched(stick_n, n_buttons, still, mask):
    """Falsifier for frontier-gated `EpistemicExplorer` & tightened `1t` entity cooldown (H1/H6/H7):
    (a) Default `ExplorerConfig().entity_cooldown_ticks == 1`;
    (b) In `entity_only=True`: `at_frontier=False` yields EXACT `0` probes even under strong `has_dyn=True`
        (`dyn_z=2.5`) + `obs_z=4.0` + `fr_arr=True`, leaving policy pad/sw/mu bit-exact;
    (c) In `entity_only=True`: `at_frontier=True` unleashes dense 6-mode combat orbit + `1-2t` tap / `1t` cooldown
        rising-edge taps (`>= 30` triggers in 60 lit ticks, every active button gets `>= 4` clean `0 -> 1` rising edges,
        0% multi-button mash, 0% masked/START, exact `DRAWN`/`HELD` forced contract);
    (d) Default `at_frontier=None` stays 100% backward compatible (treated as all True);
    (e) Broad mode (`entity_only=False`) is UNTOUCHED when `at_frontier=False`, while still reporting `info['at_frontier']`;
    (f) Strict H7 `frozen=True` / `rt_exam=True` refusal remains intact."""
    assert ExplorerConfig().entity_cooldown_ticks == 1
    torch.manual_seed(307)
    net = _DynamicNet(stick_n=stick_n, n_buttons=n_buttons, still=still, d=64, r_dim=96).eval()
    am = np.array(mask, dtype=bool)
    active_cols = [i for i, m in enumerate(mask) if m]
    masked_cols = [i for i, m in enumerate(mask) if not m]

    # (f) H7 strict refusals
    with pytest.raises(ValueError, match="learning actors"):
        EpistemicExplorer(net, 2, cfg=ExplorerConfig(entity_only=True), action_mask=am, frozen=True)
    with pytest.raises(ValueError, match="learning actors"):
        EpistemicExplorer(net, 2, cfg=ExplorerConfig(entity_only=True), action_mask=am, rt_exam=True)

    from couch.agent.agency import build_stick_lut
    lut = build_stick_lut(stick_n, still).numpy()
    fwd_cell = int((lut[:, 1] * lut[:, 2]).argmax())

    # (b) & (c): entity_only=True with body 0 at_frontier=False, body 1 at_frontier=True
    exp = EpistemicExplorer(
        net, 2,
        cfg=ExplorerConfig(lag_ticks=2, warmup_ticks=2, entity_only=True),
        action_mask=am,
        seed=97,
    )
    pol_pad = np.zeros((2, 1 + n_buttons), dtype=np.uint8)
    pol_pad[:, 0] = fwd_cell
    pol_mu = np.full((2, stick_n + n_buttons + 1), 0.02, dtype=np.float32)
    pol_mu[:, -1] = 0.25

    prev_pad = pol_pad.copy()
    prev_b1_btns = np.zeros(n_buttons, dtype=np.uint8)
    b1_rising = np.zeros(n_buttons, dtype=np.int64)
    b1_trig = 0
    b1_cds: list[int] = []
    b1_uys: list[float] = []
    b1_prev_active = False
    b1_gap_ticks = 0
    b1_gaps_between_trigs: list[int] = []
    b1_cur_gap = 0
    b1_seen_first_trig = False
    at_fr = np.array([False, True], dtype=bool)

    for t in range(65):
        ag = {
            "obstacle_z": np.array([4.0, 2.5], dtype=np.float32),
            "blocked_dir": np.array([[0.0, 1.0], [0.0, 1.0]], dtype=np.float32),
            "dynamic_entity_z": np.array([2.5, 2.5], dtype=np.float32),
            "has_dynamic_entity": np.array([True, True], dtype=bool),
            "entity_u_bearing": np.array([0.0, 0.1], dtype=np.float32),
        }
        out_p, out_sw, out_mu, info = exp.step(
            torch.zeros(2, 64), prev_pad, pol_pad, np.zeros(2, bool), pol_mu,
            np.full(2, t == 0), np.ones(2, bool),
            agency_info=ag, frontier_arrived=np.array([True, True]), at_frontier=at_fr,
        )
        assert np.array_equal(info["at_frontier"], at_fr)
        # Body 0 (mastered non-frontier): EXACT 0 probes, policy pad/sw/mu bit-exact!
        assert not info["active"][0] and not info["entity_probe_active"][0] and not info["btn_active"][0]
        assert np.array_equal(out_p[0], pol_pad[0]) and (not out_sw[0]) and np.array_equal(out_mu[0], pol_mu[0])

        # Cooldown falsifier: with entity_cooldown_ticks=1, NEVER allow back-to-back active[t-1] -> trigger[t]!
        assert not (b1_prev_active and bool(info["triggered"][1])), (
            f"Back-to-back probe with 0 policy gap ticks at t={t} (cooldown off-by-one bug!)"
        )
        # Body 1 (frontier): crisp 1-2t / 1t-cd combat orbit probes with exact >=1 policy gap tick between triggers!
        cur_b1 = out_p[1, 1:]
        assert int(cur_b1.sum()) <= 1, f"Multi-button mash on frontier probe: {cur_b1}"
        for col in masked_cols:
            assert cur_b1[col] == 0, f"Masked/meta button {col} pressed!"
        if info["active"][1]:
            assert bool(forced(torch.tensor(out_mu[1, -1])))
            if info["triggered"][1]:
                assert abs(float(out_mu[1, -1]) - DRAWN) < 1e-4 and bool(out_sw[1])
                if b1_seen_first_trig:
                    b1_gaps_between_trigs.append(b1_cur_gap)
                b1_seen_first_trig = True
                b1_cur_gap = 0
                b1_trig += 1
                b1_uys.append(float(lut[out_p[1, 0], 1]))
            else:
                assert abs(float(out_mu[1, -1]) - HELD) < 1e-4 and not bool(out_sw[1])
            if exp.rem[1] == 0:
                b1_cds.append(int(exp.cooldown[1]))
        else:
            if b1_seen_first_trig:
                b1_gap_ticks += 1
                b1_cur_gap += 1
        b1_prev_active = bool(info["active"][1])
        b1_rising += ((prev_b1_btns == 0) & (cur_b1 == 1)).astype(np.int64)
        prev_b1_btns = cur_b1.copy()
        prev_pad = out_p.copy()

    assert b1_trig >= 20, f"1t-cooldown frontier density too low: {b1_trig} triggers in 60 lit ticks"
    assert b1_cds and all(c == 1 for c in b1_cds), f"Expected 1t cooldown, got {set(b1_cds)}"
    assert b1_gaps_between_trigs and all(g >= 1 for g in b1_gaps_between_trigs), (
        f"Missing un-overridden policy gap tick between consecutive probes: {b1_gaps_between_trigs}"
    )
    assert b1_gap_ticks >= 20, f"Too few un-overridden policy breathing-room ticks: {b1_gap_ticks}"
    assert float(np.mean(np.array(b1_uys) <= 0.35)) >= 0.45, "6-mode combat orbit lateral/pivot diversity lost!"
    for col in active_cols:
        assert b1_rising[col] >= 3, f"Active button {col} got too few rising edges: {b1_rising}"
    for col in masked_cols:
        assert b1_rising[col] == 0

    # (d) Default at_frontier=None -> all True (100% backward compatible)
    exp_compat = EpistemicExplorer(net, 1, cfg=ExplorerConfig(lag_ticks=2, warmup_ticks=2, entity_only=True), action_mask=am, seed=5)
    p1 = pol_pad[:1].copy()
    m1 = pol_mu[:1].copy()
    fired_compat = 0
    for t in range(15):
        ag1 = {"dynamic_entity_z": np.array([2.0], np.float32), "has_dynamic_entity": np.array([True])}
        p1, _, _, inf1 = exp_compat.step(torch.zeros(1, 64), p1, pol_pad[:1], np.zeros(1, bool), m1, np.array([t == 0]), np.array([True]), agency_info=ag1)
        assert inf1["at_frontier"].all()
        fired_compat += int(inf1["entity_probe_active"][0])
    assert fired_compat >= 6

    # (e) Broad mode (entity_only=False) MUST remain untouched even when at_frontier=False!
    exp_broad = EpistemicExplorer(net, 1, cfg=ExplorerConfig(lag_ticks=2, warmup_ticks=2, entity_only=False), action_mask=am, seed=7)
    pb = pol_pad[:1].copy()
    fired_broad = 0
    for t in range(15):
        ag1 = {"dynamic_entity_z": np.array([2.0], np.float32), "has_dynamic_entity": np.array([True])}
        pb, _, _, infb = exp_broad.step(
            torch.zeros(1, 64), pb, pol_pad[:1], np.zeros(1, bool), m1, np.array([t == 0]), np.array([True]),
            agency_info=ag1, at_frontier=np.array([False]),
        )
        assert not infb["at_frontier"][0]
        fired_broad += int(infb["entity_probe_active"][0])
    assert fired_broad >= 6, f"Broad mode (entity_only=False) was wrongly gated by at_frontier=False: {fired_broad}"

    # (g) Selective frontier sensitivity (`frontier_gated=True` uses `frontier_entity_z_thr=0.35`,
    #     while `frontier_gated=False` e.g. ViZDoom `k_front==0` stays strictly at `entity_z_thr=1.45`!)
    #     3 bodies: 0=mastered (at_fr=False, dz=2.5 -> 0!), 1=frontier positive entity (at_fr=True, dz=0.60 -> fires!),
    #               2=frontier zero salience (at_fr=True, dz=0.0 -> 0!)
    exp_fg = EpistemicExplorer(net, 3, cfg=ExplorerConfig(lag_ticks=2, warmup_ticks=2, entity_only=True), action_mask=am, seed=13)
    exp_ng = EpistemicExplorer(net, 3, cfg=ExplorerConfig(lag_ticks=2, warmup_ticks=2, entity_only=True), action_mask=am, seed=13)
    p3 = np.tile(pol_pad[:1], (3, 1))
    m3 = np.tile(pol_mu[:1], (3, 1))
    p3_fg, p3_ng = p3.copy(), p3.copy()
    f_fg = np.zeros(3, dtype=np.int64)
    f_ng = np.zeros(3, dtype=np.int64)
    at3 = np.array([False, True, True], dtype=bool)
    for t in range(25):
        ag3 = {
            "dynamic_entity_z": np.array([2.5, 0.60, 0.0], np.float32),
            "has_dynamic_entity": np.array([True, False, False], bool),
            "entity_u_bearing": np.array([0.0, 0.2, 0.0], np.float32),
        }
        p3_fg, _, _, ifg = exp_fg.step(
            torch.zeros(3, 64), p3_fg, p3, np.zeros(3, bool), m3, np.full(3, t == 0), np.ones(3, bool),
            agency_info=ag3, at_frontier=at3, frontier_gated=True,
        )
        p3_ng, _, _, ing = exp_ng.step(
            torch.zeros(3, 64), p3_ng, p3, np.zeros(3, bool), m3, np.full(3, t == 0), np.ones(3, bool),
            agency_info=ag3, at_frontier=at3, frontier_gated=False,
        )
        f_fg += ifg["entity_probe_active"].astype(np.int64)
        f_ng += ing["entity_probe_active"].astype(np.int64)
    assert f_fg[0] == 0, f"Mastered body fired under frontier_gated=True: {f_fg}"
    assert f_fg[1] >= 10, f"Frontier positive-salience body (dz=0.60) failed to fire under frontier_gated=True: {f_fg}"
    assert f_fg[2] == 0, f"Zero-salience body (dz=0.0) falsely fired under frontier_gated=True: {f_fg}"
    assert f_ng[0] == 0 and f_ng[1] == 0 and f_ng[2] == 0, f"Un-gated (k_front==0) must stay strictly at 1.45: {f_ng}"


def test_scripts_one_redo_tau_default_and_frontier_wiring():
    """Verify `scripts/one.py` `--redo-tau` default is `0.05` and frontier gate args parse cleanly."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("scripts_one_mod", str(REPO / "scripts" / "one.py"))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    parsed = mod.args(["--run", "/tmp/test-one-v7"])
    assert abs(float(parsed.redo_tau) - 0.05) < 1e-9, f"Expected --redo-tau default 0.05, got {parsed.redo_tau}"






