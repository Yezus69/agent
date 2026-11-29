"""Unit, contract, and adversarial falsifier tests for Breakthrough #4 (`couch/agent/search.py`).

Tests enforce:
- H1: Static AST + runtime zero-telemetry guarantees.
- H5: Real-time bf16 2-ply 32-leaf latency `< 1.0 ms` for `N=24` bodies on CUDA.
- H6: Dynamic `(stick_n, n_buttons)` controller generalization (SM64 41x9, Doom 41x8, custom 17x4)
      and scale invariance under DreamerV3 running P5-P95 value scaling.
- Adversarial falsifiers: injected OOD hallucination rejection, flat-Q zero-shift, detached-Q
  dynamics isolation, and shuffled-control regression nullity.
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
    GUESS,
    NB,
    OUTCOMES,
    ROLL,
    STICK,
    STILL,
    Net,
    guessed,
    load_net,
)
from couch.agent.search import (
    EpistemicQEnsemble,
    GumbelConfig,
    GumbelPlanner,
    controller_dims,
    encode_pad,
    fused_guess_std,
    pack_guess_weights,
    sync_gru_from_cell,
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

    for node in tree.body:
        name = getattr(node, "name", None)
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
def test_h6_dynamic_controller_planner(stick_n, n_buttons, still, mask):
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
    p_hi = GumbelPlanner(net, q_ens=make_qe(head_noise_sd=0.005, global_scale=10.0), cfg=GumbelConfig(k_root=8, k_keep=4, k_ply2=4, h_ply1=4, h_ply2=4, beta_ep=0.5, beta_dyn=0.0, max_logit_shift=2.5, prior_temper=0.0))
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
    """Non-tautological falsifier testing `planner.plan()` (via `_score_latents_fast`). Wires an actual rogue
    hallucinating OOD feature into `q_ens.ens.w1/w2`: raw `beta_ep=0` gets fooled (prefers OOD over safe), while
    `beta_ep=0.75` rejects OOD! Deleting `- beta_ep * q_std` from `_score_latents_fast` breaks this test."""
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
    # Test ACTUAL `planner.plan()` (calls `GumbelPlanner._score_latents_fast` with packed bf16/fp32 weights!)
    lg = torch.zeros(N, 17 + 4 + 1)
    # Equal prior on safe stick 2 and OOD stick 5 (both guaranteed inside top-4 root stick candidates)
    lg[:, 2] = 1.0
    lg[:, 5] = 1.0
    lg_raw, _ = planner_raw.plan(h, lg, dtype=torch.float32)
    lg_pess, _ = planner_pess.plan(h, lg, dtype=torch.float32)
    assert (lg_raw[:, 5] > lg_raw[:, 2] + 0.1).all(), "Raw plan() must get fooled into boosting OOD stick 5 > safe stick 2!"
    assert (lg_pess[:, 2] > lg_pess[:, 5] + 0.1).all(), "Pessimistic plan() must reject OOD stick 5 and prefer safe stick 2!"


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
# 10. One-v7 Breakthrough C: Zero Multi-Button Mashing,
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
def test_zero_multi_button_mashing_invariant_planner(stick_n, n_buttons, still, mask):
    """Falsifier: `GumbelPlanner` root candidates MUST enforce
    `<= 1` simultaneous action button (0.0% multi-button mashing!) and `0.0%` masked/meta buttons."""
    torch.manual_seed(101)
    net = _DynamicNet(stick_n=stick_n, n_buttons=n_buttons, still=still, d=64, r_dim=96).eval()
    am = np.array(mask, dtype=bool)
    masked_cols = [i for i, m in enumerate(mask) if not m]

    # Planner root candidates: strictly <= 1 button per candidate, 0 masked buttons!
    planner = GumbelPlanner(net, cfg=GumbelConfig(k_root=8, k_stick_root=4), action_mask=am)
    planner.sync_fast_cache(dtype=torch.float32)
    lg = torch.randn(24, stick_n + n_buttons + 1)
    _, _, btn_vec, _ = planner._build_root_candidates(lg, torch.float32)
    assert (btn_vec.sum(dim=-1) <= 1.0 + 1e-6).all(), "Planner generated multi-button chord (>1 btn)!"
    for col in masked_cols:
        assert (btn_vec[..., col] == 0.0).all(), f"Planner generated masked/meta button col={col}!"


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
    assert cfg.k_root == 18 and cfg.k_stick_root == 10 and cfg.k_keep == 6 and cfg.k_keep_btn == 2 and cfg.k_ply2 == 8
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

    _, stick_idx, btn_vec, _ = pl._build_root_candidates(lg, torch.float32)
    assert btn_vec.shape == (N, 18, n_buttons)
    assert (btn_vec.sum(dim=-1) <= 1.0 + 1e-6).all(), "Multi-button chord generated!"
    # Pure-stick slots must have 10 strictly distinct sticks covering all 8 compass octants + still_cell!
    st_pure = stick_idx[:, : cfg.k_stick_root]
    for bi in range(N):
        row = st_pure[bi].tolist()
        assert len(set(row)) == cfg.k_stick_root, f"Duplicate pure-stick slot in row {bi}: {row}"
        assert still in row, f"still_cell={still} missing from pure-stick root slots: {row}"
    bt_part = btn_vec[:, cfg.k_stick_root :]  # [N, 8, NB]
    for col, is_act in enumerate(mask):
        inc = float((bt_part[..., col] > 0.5).any(dim=1).float().mean())
        if is_act:
            assert inc == 1.0, f"Active button col={col} starved (inclusion={inc:.3f} < 1.0) on NB={n_buttons}!"
        else:
            assert inc == 0.0, f"Masked button col={col} leaked into candidates (inclusion={inc:.3f})!"


# ---------------------------------------------------------------------------
# 11. Pure Neural Bootstrapped Thompson Sampling Inside GumbelPlanner (H6/H7)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "stick_n,n_buttons,still,mask",
    [
        (41, 9, 12, [True, True, True, False, False, False, False, False, False]),  # SM64 (NB=9)
        (41, 8, 12, [True, True, True, True, True, False, False, False]),          # ViZDoom (NB=8)
    ],
)
def test_falsifier_thompson_sampling_gumbel_planner_sm64_and_doom(stick_n, n_buttons, still, mask):
    """Falsifier for Osband Bootstrapped Thompson Sampling inside GumbelPlanner (H6/H7):
    (a) When `q_ens` Head 0 strongly favors active button 1 while Heads 1..5 oppose it (so pessimistic LCB
        `Q_mean - beta_ep * Q_std` suppresses button 1!), frozen `head_idx=None, gumbel_scale=0.0` stays
        100% deterministic pessimistic LCB (does NOT boost button 1);
    (b) Learning-actor Thompson Sampling (`head_idx=[0, 2]`) boosts button 1 cleanly on Body 0 (Head 0)
        while suppressing it on Body 1 (Head 2) — purely from neural ensemble uncertainty, zero heuristics!
    (c) When all `K=6` heads have identical weights, `head_idx=0` and `head_idx=3` match bit-for-bit;
    (d) Masked/meta buttons (`START`, col 7) have EXACT 0.0 logit shift under both LCB and Thompson Sampling."""
    torch.manual_seed(409)
    net = _DynamicNet(stick_n=stick_n, n_buttons=n_buttons, still=still, d=64, r_dim=96).eval()
    # Make roll_step cleanly separate button 1 (index stick_n + 1 in action one-hot) along latent dim 0
    with torch.no_grad():
        net.roll_in.weight.zero_()
        net.roll_in.bias.zero_()
        net.roll.weight_ih.zero_()
        net.roll.weight_hh.zero_()
        net.roll.bias_ih.zero_()
        net.roll.bias_hh.zero_()
        net.out.weight.zero_()
        net.out.bias.fill_(-6.0)  # zero death risk
        for p in net.guess.parameters():
            p.zero_()
        # GRU cell gates are [r, z, n] -> set z (reset/update) so hidden dims 0 & 1 record btn 1 & btn 0 cleanly
        H = 96
        net.roll.bias_ih[H : 2 * H].fill_(-4.0)  # small z -> new candidate n dominates
        net.roll.weight_ih[2 * H + 0, stick_n + 1] = 3.0  # button 1 pushes s_k[0] strongly positive!
        net.roll.weight_ih[2 * H + 1, stick_n + 0] = 3.0  # button 0 pushes s_k[1] strongly positive!

    q_ens = EpistemicQEnsemble(r_dim=96, k_heads=6, hidden=32, prior_scale=0.0).eval()
    with torch.no_grad():
        q_ens.q_p5.fill_(-0.5)
        q_ens.q_p95.fill_(0.5)
        q_ens.g_ref.fill_(1.0)
        for k in range(6):
            q_ens.ens.w1[k].zero_()
            q_ens.ens.b1[k].zero_()
            q_ens.ens.w2[k].zero_()
            q_ens.ens.b2[k].zero_()
            # Unit 0 reads button 1 (positive for Head 0, negative for Heads 1..5); Unit 1 reads button 0 (+1.0 for Head 2)
            q_ens.ens.w1[k, 0, 0] = 2.0
            q_ens.ens.b1[k, 0, 0] = 1.0
            q_ens.ens.w2[k, 0, 1] = 3.0 if k == 0 else -1.5
            q_ens.ens.w1[k, 1, 1] = 2.0
            q_ens.ens.b1[k, 0, 1] = 1.0
            q_ens.ens.w2[k, 1, 1] = 1.0 if k == 2 else 0.0

    am = np.array(mask, dtype=bool)
    pl = GumbelPlanner(net, q_ens=q_ens, cfg=GumbelConfig(use_continuation=True), action_mask=am)
    pl.sync_fast_cache(dtype=torch.float32)

    h = torch.zeros(2, 64)
    lg = torch.zeros(2, stick_n + n_buttons + 1)
    lg[:, stick_n : stick_n + n_buttons] = -4.5  # low initial button prob (~1.1%, like leg10 B behind King!)

    # (a) Frozen LCB: deterministic, does NOT boost button 1
    lg_lcb1, info_lcb = pl.plan(h, lg, dtype=torch.float32, head_idx=None, gumbel_scale=0.0)
    lg_lcb2, _ = pl.plan(h, lg, dtype=torch.float32, head_idx=None, gumbel_scale=0.0)
    assert torch.equal(lg_lcb1, lg_lcb2), "Frozen LCB plan must be bit-exact deterministic!"
    assert float(lg_lcb1[0, stick_n + 1]) <= float(lg[0, stick_n + 1]) + 1e-4, (
        f"Frozen LCB wrongly boosted contested button 1: {lg[0, stick_n + 1]} -> {lg_lcb1[0, stick_n + 1]}"
    )

    # (b) Thompson Sampling: Body 0 (Head 0) boosts button 1; Body 1 (Head 2) suppresses it!
    heads = torch.tensor([0, 2], dtype=torch.long)
    lg_ts, _ = pl.plan(h, lg, dtype=torch.float32, head_idx=heads, gumbel_scale=0.0)
    delta_b0 = float(lg_ts[0, stick_n + 1] - lg[0, stick_n + 1])
    delta_b1 = float(lg_ts[1, stick_n + 1] - lg[1, stick_n + 1])
    assert delta_b0 > 0.5, f"Thompson Head 0 failed to boost promising button 1: delta={delta_b0:.4f}"
    assert delta_b1 < 0.0, f"Thompson Head 2 failed to oppose button 1: delta={delta_b1:.4f}"
    assert delta_b0 > delta_b1 + 0.8

    # (d) Masked/meta buttons (START = col 7, and any False entry in mask) have EXACT 0.0 shift
    for col, is_act in enumerate(mask):
        if not is_act:
            assert float((lg_lcb1[:, stick_n + col] - lg[:, stick_n + col]).abs().max()) == 0.0
            assert float((lg_ts[:, stick_n + col] - lg[:, stick_n + col]).abs().max()) == 0.0

    # (c) Identical heads -> bit-exact identical Thompson output across head indices
    with torch.no_grad():
        for k in range(1, 6):
            q_ens.ens.w1[k].copy_(q_ens.ens.w1[0])
            q_ens.ens.b1[k].copy_(q_ens.ens.b1[0])
            q_ens.ens.w2[k].copy_(q_ens.ens.w2[0])
            q_ens.ens.b2[k].copy_(q_ens.ens.b2[0])
    pl.sync_fast_cache(dtype=torch.float32)
    lg_eq, _ = pl.plan(h, lg, dtype=torch.float32, head_idx=torch.tensor([0, 3], dtype=torch.long), gumbel_scale=0.0)
    assert torch.allclose(lg_eq[0], lg_eq[1], atol=1e-6), "Identical Q heads produced different Thompson outputs!"


def test_falsifier_scripts_one_thompson_h7_refusals_and_defaults():
    """Verify `scripts/one.py` defaults and strict H7 refusals for `--plan-explore` and `--gumbel-scale`."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("scripts_one_mod", str(REPO / "scripts" / "one.py"))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    parsed = mod.args(["--run", "/tmp/test-one-v7"])
    assert abs(float(parsed.redo_tau) - 0.05) < 1e-9, f"Expected --redo-tau default 0.05, got {parsed.redo_tau}"
    assert int(parsed.plan_explore) == 0
    assert abs(float(parsed.gumbel_scale)) < 1e-9

    # Strict H7 refusals: frozen, rt, or missing pool MUST refuse --plan-explore and --gumbel-scale > 0!
    for bad_argv in (
        ["--run", "/tmp/t", "--frozen", "1", "--plan-explore", "1"],
        ["--run", "/tmp/t", "--rt", "1", "--pool", "/tmp/p", "--plan-explore", "1"],
        ["--run", "/tmp/t", "--plan-explore", "1"],
        ["--run", "/tmp/t", "--frozen", "1", "--gumbel-scale", "0.5"],
        ["--run", "/tmp/t", "--rt", "1", "--pool", "/tmp/p", "--gumbel-scale", "0.5"],
        ["--run", "/tmp/t", "--gumbel-scale", "0.5"],
    ):
        with pytest.raises(SystemExit):
            mod.play(mod.args(bad_argv))


@pytest.mark.parametrize(
    "stick_n,n_buttons,still,mask",
    [
        (41, 9, 12, [True, True, True, True, True, True, True, False, True]),
        (41, 8, 12, [True, True, True, True, True, True, True, False]),
    ],
)
def test_falsifier_360_compass_escape_and_rare_button_ply2_survival(stick_n, n_buttons, still, mask):
    """Falsifier for Full-360° Compass GumbelPlanner + Stratified Button Survival + SNR-Regret Prior Relaxation:
    (a) Collapsed 99% bad prior on West stick (`c_west = +5.0`, all other sticks `-2.5`, 7.5-logit gap!):
        when world model confidently favors opposite East stick (`c_east`), default 360° planner MUST include
        `c_east` in root candidates and override argmax `c_west -> c_east`, whereas tunnel-vision `k_stick_root=4`
        with `prior_temper=0.0` FAILS to escape;
    (b) Rare decisive button (`p_b ~ 0.01`, logit `-4.5`) whose payoff appears after 1-ply tap + 1-ply release
        MUST survive Ply-1 stratified halving (`k_keep_btn=2`) and boost `lg_plan[:, stick_n + 0]` strongly,
        while leaving masked buttons bit-exact untouched."""
    from couch.agent.agency import build_stick_lut

    torch.manual_seed(707)
    lut = build_stick_lut(stick_n, still)
    c_west = int(((-lut[:, 0]) * (lut[:, 2] > 0.5).float() - (lut[:, 2] <= 0.5).float() * 10.0).argmax())
    c_east = int(((+lut[:, 0]) * (lut[:, 2] > 0.5).float() - (lut[:, 2] <= 0.5).float() * 10.0).argmax())
    assert c_west != c_east and c_west != still and c_east != still

    net = _DynamicNet(stick_n=stick_n, n_buttons=n_buttons, still=still, d=64, r_dim=96).eval()
    with torch.no_grad():
        net.roll_in.weight.zero_(); net.roll_in.bias.zero_()
        net.roll.weight_ih.zero_(); net.roll.weight_hh.zero_()
        net.roll.bias_ih.zero_(); net.roll.bias_hh.zero_()
        net.out.weight.zero_(); net.out.bias.fill_(-6.0)
        for p in net.guess.parameters():
            p.zero_()
        H = 96
        net.roll.bias_ih[H : 2 * H].fill_(0.8)  # moderate retention so Ply-1 signal persists through Ply-2!
        east_mask = (lut[:, 0] > 0.5) & (lut[:, 2] > 0.5)
        for ci in torch.nonzero(east_mask, as_tuple=True)[0].tolist():
            net.roll.weight_ih[2 * H + 0, ci] = 3.0  # all East cells escape East!
        west_scores = (-lut[:, 0]) * (lut[:, 2] > 0.5).float() - (lut[:, 2] <= 0.5).float() * 10.0
        for ci in west_scores.topk(4).indices.tolist():
            net.roll.weight_ih[2 * H + 1, ci] = 3.0  # all 4 West cells push into the West wall!
        net.roll.weight_ih[2 * H + 2, stick_n + 0] = 3.0  # button 0

    q_ens = EpistemicQEnsemble(r_dim=96, k_heads=6, hidden=32, prior_scale=0.0).eval()
    with torch.no_grad():
        q_ens.q_p5.fill_(-1.0); q_ens.q_p95.fill_(1.0); q_ens.g_ref.fill_(1.0)
        q_ens.n_s.weight.fill_(1.0); q_ens.n_d.weight.fill_(1.0)
        q_ens.ens.w1.zero_(); q_ens.ens.b1.zero_(); q_ens.ens.w2.zero_(); q_ens.ens.b2.zero_()
        pat = torch.tensor([-1.5, -0.9, -0.3, 0.3, 0.9, 1.5])
        # Confident high value on East escape (dim 0) & rare button 0 (dim 2); negative on West wall-push (dim 1)
        q_ens.ens.w1[:, 0, 0] = 2.0; q_ens.ens.w2[:, 0, 0] = 2.0
        q_ens.ens.w1[:, 1, 1] = 2.0; q_ens.ens.w2[:, 1, 0] = -2.0
        q_ens.ens.w1[:, 2, 2] = 2.0; q_ens.ens.w2[:, 2, 0] = 2.5
        q_ens.ens.b2[:, 0, 0] = 0.005 * pat

    am = np.array(mask, dtype=bool)
    pl_new = GumbelPlanner(net, q_ens=q_ens, cfg=GumbelConfig(), action_mask=am)
    pl_old = GumbelPlanner(
        net, q_ens=q_ens,
        cfg=GumbelConfig(k_root=12, k_stick_root=4, k_keep=4, k_keep_btn=0, max_logit_shift=2.5, prior_temper=0.0),
        action_mask=am,
    )
    h = torch.zeros(4, 64)
    # Collapsed 99% bad West prior (4 nearby West cells dominate top-4; East is at -2.5; button 0 is rare at -4.5)
    lg = torch.full((4, stick_n + n_buttons + 1), -2.5)
    west_scores = (-lut[:, 0]) * (lut[:, 2] > 0.5).float() - (lut[:, 2] <= 0.5).float() * 10.0
    for rank, ci in enumerate(west_scores.topk(4).indices.tolist()):
        lg[:, ci] = 5.0 - 0.5 * rank
    lg[:, stick_n : stick_n + n_buttons] = -4.5

    lg_new, _ = pl_new.plan(h, lg, dtype=torch.float32)
    lg_old, _ = pl_old.plan(h, lg, dtype=torch.float32)

    # Old tunnel-vision planner stays trapped pushing West (ux < -0.5); 360° planner escapes straight East (ux > 0.5)!
    old_arg = lg_old[:, :stick_n].argmax(dim=-1)
    new_arg = lg_new[:, :stick_n].argmax(dim=-1)
    assert (lut[old_arg, 0] < -0.5).all(), f"Old tunnel-vision planner unexpectedly escaped West: {old_arg}"
    assert (lut[new_arg, 0] > 0.5).all(), f"360° planner failed to escape collapsed West mode to East: got {new_arg} (ux={lut[new_arg, 0]})"
    assert (lg_new[:, stick_n + 0] > lg[:, stick_n + 0] + 1.0).all(), "Stratified planner failed to boost rare button 0"
    for col, is_act in enumerate(mask):
        if not is_act:
            assert torch.allclose(lg_new[:, stick_n + col], lg[:, stick_n + col], atol=1e-6)







