"""Breakthrough #4: Action-Calibrated Multi-Ply Gumbel World-Model Search
(with Epistemic Pessimism) + Uncertainty-Triggered Sustained Action Bursts.

Self-contained PyTorch module designed to plug cleanly into both legacy `One-v4/v5`
checkpoints (`STICK=41, NB=9`) and `One-v6` dynamic-controller networks
(`getattr(net, "stick_n", STICK)`, `getattr(net, "n_buttons", NB)`).

Hard Constraints (Charter H1-H7):
- H1 (Pixels in, pad out): Zero game telemetry in planner inputs, calibration losses,
  or explorer triggers. Telemetry is strictly confined to the evaluation-only
  `R1023Benchmark` harness for ground-truth outcome grading.
- H4 (No restores/placement): Counterfactual pairs are mined purely from natural real
  play trajectories (nearest visual+spatial twin states with distinct played actions)
  and within-root continuous regression.
- H5 (Real time >= 10 Hz): Fused cuDNN `nn.GRU` + batched `bmm` ensembles (+ optional
  CUDA Graph capture for fixed RT fleet batch size) run 2-ply 32-leaf stick+button
  search for N=24 bodies in < 1.0 ms (bf16).
- H6 (Same code for every game): Zero SM64/course/star constants or button names in
  `GumbelPlanner`, `EpistemicQEnsemble`, `EpistemicExplorer`, or calibration losses.
  All pessimism weights are dimensionless via DreamerV3 running P5-P95 value scaling.
- H7 (No LLM at inference): Frozen planning uses pure network weights; `EpistemicExplorer`
  is restricted to learning actors and refuses `frozen=True` / `rt_exam=True`.
"""

from __future__ import annotations

import copy
import math
import warnings
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from couch.agent.one import (
    DRAWN,
    EFF,
    GUESS,
    HELD,
    NB as DEFAULT_NB,
    OUTCOMES,
    ROLL as DEFAULT_ROLL,
    STICK as DEFAULT_STICK,
    STILL as DEFAULT_STILL,
    TwoHot,
    guessed,
    read_window,
    stack_windows,
    symexp,
    unroll,
)


# ---------------------------------------------------------------------------
# Dynamic controller & fused world-model utilities (H6-general)
# ---------------------------------------------------------------------------


def controller_dims(net: nn.Module) -> tuple[int, int, int]:
    """Read `(stick_n, n_buttons, still_cell)` dynamically from `net` for H6 cross-game parity."""
    stick_n = int(getattr(net, "stick_n", DEFAULT_STICK))
    n_buttons = int(getattr(net, "n_buttons", getattr(net, "nb", DEFAULT_NB)))
    still_cell = int(getattr(net, "still", getattr(net, "still_cell", DEFAULT_STILL)))
    if hasattr(net, "roll") and hasattr(net.roll, "input_size"):
        na = int(net.roll.input_size)
        if stick_n + n_buttons != na:
            n_buttons = max(0, na - stick_n)
    return stick_n, n_buttons, still_cell


def _has_roll_norm(net: nn.Module) -> bool:
    rn = getattr(net, "roll_n", None)
    return rn is not None and not isinstance(rn, nn.Identity)


def _roll_init(net: nn.Module, h: torch.Tensor) -> torch.Tensor:
    if hasattr(net, "roll_init"):
        return net.roll_init(h)
    return torch.tanh(net.roll_in(h))


def _roll_step(net: nn.Module, s: torch.Tensor, a_onehot: torch.Tensor) -> torch.Tensor:
    if hasattr(net, "roll_step"):
        return net.roll_step(s, a_onehot)
    return net.roll(a_onehot.to(s.dtype), s)


def encode_pad(pad: torch.Tensor, stick_n: int, n_buttons: int) -> torch.Tensor:
    """General one-hot stick + binary button pad encoding for any `(stick_n, n_buttons)`."""
    p = torch.as_tensor(pad)
    s_oh = F.one_hot(p[..., 0].long().clamp(0, stick_n - 1), stick_n).float()
    if n_buttons == 0:
        return s_oh
    b = (p[..., 1 : 1 + n_buttons] > 0).float()
    return torch.cat([s_oh, b], dim=-1)


def sync_gru_from_cell(roll_cell: nn.GRUCell, device: torch.device, dtype: torch.dtype) -> nn.GRU:
    """Create a 1-layer cuDNN `nn.GRU` sharing exact weights with `net.roll` (`nn.GRUCell`).

    Mathematically identical to iterating `roll_cell` step-by-step (max fp32 error < 1e-5
    with TF32 off), while collapsing an 8-tick unroll into a single fused cuDNN kernel.
    """
    gru = nn.GRU(roll_cell.input_size, roll_cell.hidden_size, num_layers=1, batch_first=False, device=device, dtype=dtype)
    with torch.no_grad():
        gru.weight_ih_l0.copy_(roll_cell.weight_ih.to(device=device, dtype=dtype))
        gru.weight_hh_l0.copy_(roll_cell.weight_hh.to(device=device, dtype=dtype))
        gru.bias_ih_l0.copy_(roll_cell.bias_ih.to(device=device, dtype=dtype))
        gru.bias_hh_l0.copy_(roll_cell.bias_hh.to(device=device, dtype=dtype))
    gru.eval()
    if device.type == "cuda":
        # Re-flatten on CUDA after copying weights (suppressing harmless bf16 cuDNN compaction notices)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            gru.train()
            gru.flatten_parameters()
            gru.eval()
    return gru


def pack_guess_weights(
    guess_heads: nn.ModuleList, device: torch.device, dtype: torch.dtype
) -> tuple[Any, ...]:
    """Pack `net.guess` (legacy 3-layer GELU MLPs or One-v6 4-layer RMSNorm+GELU MLPs) into contiguous batched tensors."""
    lin1 = [g[0] for g in guess_heads]
    lin2 = [g[-1] for g in guess_heads]
    w1 = torch.stack([m.weight.T for m in lin1], dim=0).to(device=device, dtype=dtype).contiguous()
    b1 = torch.stack([m.bias for m in lin1], dim=0).unsqueeze(1).to(device=device, dtype=dtype).contiguous()
    w2 = torch.stack([m.weight.T for m in lin2], dim=0).to(device=device, dtype=dtype).contiguous()
    b2 = torch.stack([m.bias for m in lin2], dim=0).unsqueeze(1).to(device=device, dtype=dtype).contiguous()
    norms = [next((m for m in g[1:-1] if hasattr(m, "weight")), None) for g in guess_heads]
    if all(n is not None for n in norms):
        nw = torch.stack([n.weight for n in norms], dim=0).unsqueeze(1).to(device=device, dtype=dtype).contiguous()
        eps = float(getattr(norms[0], "eps", 1e-6))
        return w1, b1, w2, b2, nw, eps
    return w1, b1, w2, b2


def fused_guess_std(
    s: torch.Tensor, gw: tuple[Any, ...]
) -> torch.Tensor:
    """Compute mean across feature dims of inter-head std across the `net.guess` ensemble in 2 `bmm` ops."""
    if len(gw) == 6:
        w1, b1, w2, b2, nw, eps = gw
    else:
        w1, b1, w2, b2 = gw
        nw, eps = None, 1e-6
    k = w1.shape[0]
    sk = s.unsqueeze(0).expand(k, -1, -1)
    h = torch.bmm(sk, w1) + b1
    if nw is not None:
        hf = h.float()
        h = (hf * torch.rsqrt(hf.square().mean(dim=-1, keepdim=True) + eps)).to(h.dtype) * nw
    h = F.gelu(h)
    out = torch.bmm(h, w2) + b2  # [K, M, VIEW]
    return out.float().std(dim=0).mean(dim=-1)  # [M]


# ---------------------------------------------------------------------------
# Fused K-Head Bootstrapped + Randomized-Prior Epistemic Q Ensemble (H1/H6)
# ---------------------------------------------------------------------------


class FusedMLP(nn.Module):
    """Batched K-head 2-layer SiLU MLP executed in 2 `torch.bmm` calls (zero Python head loops)."""

    def __init__(self, in_dim: int, hid_dim: int, out_dim: int, k_heads: int = 6):
        super().__init__()
        self.k = int(k_heads)
        self.in_dim, self.hid_dim, self.out_dim = int(in_dim), int(hid_dim), int(out_dim)
        self.w1 = nn.Parameter(torch.empty(self.k, self.in_dim, self.hid_dim))
        self.b1 = nn.Parameter(torch.zeros(self.k, 1, self.hid_dim))
        self.w2 = nn.Parameter(torch.empty(self.k, self.hid_dim, self.out_dim))
        self.b2 = nn.Parameter(torch.zeros(self.k, 1, self.out_dim))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        # Independent per-head Kaiming-like init so ensemble members start genuinely diverse
        s1 = 1.0 / math.sqrt(self.in_dim)
        s2 = 1.0 / math.sqrt(self.hid_dim)
        with torch.no_grad():
            self.w1.normal_(0.0, s1)
            self.b1.zero_()
            self.w2.normal_(0.0, s2)
            self.b2.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [M, in_dim] -> [M, K, out_dim]
        xk = x.unsqueeze(0).expand(self.k, -1, -1)
        h = F.silu(torch.bmm(xk, self.w1) + self.b1)
        return (torch.bmm(h, self.w2) + self.b2).transpose(0, 1)


class EpistemicQEnsemble(nn.Module):
    """Scale-invariant K-head Epistemic Value/Return Ensemble for world-model search.

    Reads `[RMSNorm(s_k), RMSNorm(s_k - s_0)]` to cleanly isolate action-caused latent
    deltas from static root-state value. Uses frozen randomized prior networks
    (Osband et al., 2018) + bootstrap training masks so epistemic disagreement `std_k(Q_k)`
    contracts on in-distribution played actions and spikes on out-of-distribution actions.

    Maintains DreamerV3 running `P5-P95` quantile buffers (`q_p5`, `q_p95`, `g_ref`) so
    all pessimism coefficients (`beta_ep`, `beta_dyn`) are dimensionless & scale-invariant
    across games (H6).
    """

    def __init__(
        self,
        r_dim: int = DEFAULT_ROLL,
        k_heads: int = 6,
        hidden: int = 128,
        prior_hidden: int = 64,
        prior_scale: float = 0.25,
        min_scale: float = 0.25,
    ):
        super().__init__()
        self.r_dim = int(r_dim)
        self.k_heads = int(k_heads)
        self.prior_scale = float(prior_scale)
        self.min_scale = float(min_scale)
        self.n_s = nn.RMSNorm(self.r_dim)
        self.n_d = nn.RMSNorm(self.r_dim)
        in_d = 2 * self.r_dim
        self.ens = FusedMLP(in_d, hidden, 2, k_heads=self.k_heads)
        self.pri = FusedMLP(in_d, prior_hidden, 2, k_heads=self.k_heads)
        for p in self.pri.parameters():
            p.requires_grad_(False)
        self.register_buffer("q_p5", torch.tensor(-0.5))
        self.register_buffer("q_p95", torch.tensor(0.5))
        self.register_buffer("g_ref", torch.tensor(0.15))

    @property
    def value_scale(self) -> torch.Tensor:
        """DreamerV3 running P5-P95 scale `S = max(P95 - P5, min_scale)`."""
        return (self.q_p95 - self.q_p5).clamp(min=self.min_scale)

    def features(self, s_k: torch.Tensor, s_0: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.n_s(s_k.float()), self.n_d((s_k - s_0).float())], dim=-1)

    def forward(self, s_k: torch.Tensor, s_0: torch.Tensor) -> torch.Tensor:
        """Returns `[M, K, 2]` predicting `(r_cum, v_adv)` per head."""
        x = self.features(s_k, s_0)
        return self.ens(x) + self.prior_scale * self.pri(x)

    def update_stats(self, q_targets: torch.Tensor, guess_std: torch.Tensor | None = None, ema: float = 0.02) -> None:
        with torch.no_grad():
            qf = q_targets.detach().float().flatten()
            if qf.numel() >= 8:
                self.q_p5.lerp_(torch.quantile(qf, 0.05), ema)
                self.q_p95.lerp_(torch.quantile(qf, 0.95), ema)
            if guess_std is not None and guess_std.numel() > 0:
                self.g_ref.lerp_(guess_std.detach().float().mean(), ema)

    def pack_weights(
        self, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fuse `ens` and `prior_scale * pri` into ONE single batched MLP `(w1, b1, w2, b2)` for RT bf16."""
        w1 = torch.cat([self.ens.w1, self.pri.w1], dim=-1).to(device=device, dtype=dtype).contiguous()
        b1 = torch.cat([self.ens.b1, self.pri.b1], dim=-1).to(device=device, dtype=dtype).contiguous()
        w2 = torch.cat([self.ens.w2, self.prior_scale * self.pri.w2], dim=1).to(
            device=device, dtype=dtype
        ).contiguous()
        b2 = (self.ens.b2 + self.prior_scale * self.pri.b2).to(device=device, dtype=dtype).contiguous()
        return w1, b1, w2, b2

    def score(
        self,
        s_k: torch.Tensor,
        s_0: torch.Tensor,
        *,
        beta_ep: float = 0.75,
        guess_std: torch.Tensor | None = None,
        beta_dyn: float = 0.15,
        cont: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute scale-invariant epistemic-pessimistic Q:
        `Q_pess = E_k[r_k + c * v_k] - beta_ep * std_k(Q_k) - beta_dyn * S * (u_guess / g_ref)`.
        Returns `(q_pess, q_mean, q_std)`.
        """
        pred = self.forward(s_k, s_0)  # [M, K, 2]
        q_k = pred[..., 0] + (cont[..., None] * pred[..., 1] if cont is not None else pred[..., 1])
        q_mean = q_k.mean(dim=-1)
        q_std = q_k.std(dim=-1)
        pess = q_mean - beta_ep * q_std
        if guess_std is not None and beta_dyn > 0.0:
            pess = pess - beta_dyn * self.value_scale * (guess_std.float() / self.g_ref.clamp(min=0.05))
        return pess, q_mean, q_std


# ---------------------------------------------------------------------------
# Action-Calibrated 2-Ply Gumbel World-Model Search (GumbelPlanner)
# ---------------------------------------------------------------------------


@dataclass
class GumbelConfig:
    """Configuration for 2-ply Gumbel-Top-k / Sequential Halving world-model search."""

    k_root: int = 8  # Root joint (stick, button) candidates
    k_keep: int = 4  # Surviving root branches after Ply-1 halving
    k_ply2: int = 8  # Ply-2 continuations per surviving branch -> 4 x 8 = 32 leaves
    h_ply1: int = 8  # Ply-1 rollout horizon (ticks; 0.8s at 10 Hz)
    h_ply2: int = 8  # Ply-2 rollout horizon (ticks; 0.8s; total 1.6s = 16 ticks)
    k_stick_root: int = 4  # Pure stick candidates in root set (rest are joint stick+button chords)
    beta_ep: float = 1.0  # Dimensionless 1-sigma epistemic-std pessimism on value ensemble
    beta_dyn: float = 0.15  # Dimensionless dynamics-disagreement pessimism (via P5-P95 scale)
    c_scale: float = 1.5  # Gumbel-MuZero within-state epistemic-SNR Q-to-logit scale
    max_logit_shift: float = 2.5  # Smooth tanh cap on policy-improvement logit shift
    gumbel_scale: float = 0.0  # >0 for stochastic Gumbel-Top-k root exploration; 0 for deterministic frozen RT
    backup_temp: float = 0.0  # 0 = hard max over Ply-2 leaves; >0 = soft-max Boltzmann backup
    gamma: float = 0.99
    use_continuation: bool = True  # Discount terminal value by learned continuation (1 - P(death))


class GumbelPlanner(nn.Module):
    """Action-calibrated 2-ply Gumbel-Top-k / Sequential Halving world-model planner.

    Zero manual game heuristics (`w_haz`, `w_mot`, `wall_gate` completely eliminated!).
    Jointly searches BOTH stick directions AND button chords across 2 plies (8+8=16 ticks,
    8 root -> 4 x 8 = 32 leaves), penalizing out-of-distribution imagined branches with
    scale-invariant epistemic pessimism (`E[Q] - beta_ep * std_ensemble`).

    Plugs cleanly into:
    - Legacy `One-v4/v5` `Net` (with or without calibrated `EpistemicQEnsemble`), AND
    - `One-v6` dynamic `Net(stick_n, n_buttons)` with custom `value_fn` / `q_ens`.
    """

    def __init__(
        self,
        net: nn.Module,
        q_ens: EpistemicQEnsemble | None = None,
        cfg: GumbelConfig | None = None,
        action_mask: np.ndarray | torch.Tensor | None = None,
        value_fn: Callable[[torch.Tensor, torch.Tensor | None], torch.Tensor] | None = None,
    ):
        super().__init__()
        self.net = net
        self.q_ens = q_ens
        self.cfg = cfg or GumbelConfig()
        self.stick_n, self.n_buttons, self.still_cell = controller_dims(net)
        self.na = self.stick_n + self.n_buttons
        self.r_dim = int(net.roll.hidden_size)
        self.value_fn = value_fn
        self._th = TwoHot()

        dev = next(net.parameters()).device
        self._th.to(dev)
        if action_mask is not None:
            am = torch.as_tensor(action_mask, dtype=torch.bool, device=dev)
            if am.shape != (self.n_buttons,):
                raise ValueError(f"action_mask shape {tuple(am.shape)} != ({self.n_buttons},)")
            self.register_buffer("action_mask", am)
        else:
            self.register_buffer("action_mask", torch.ones(self.n_buttons, dtype=torch.bool, device=dev))

        # Running P5-P95 value scale & guess baseline for fallback mode (when q_ens is None)
        self.register_buffer("fallback_p5", torch.tensor(-0.5, device=dev))
        self.register_buffer("fallback_p95", torch.tensor(0.5, device=dev))
        self.register_buffer("fallback_g_ref", torch.tensor(0.15, device=dev))

        # Fast bf16/fp32 packed inference cache (invalidated via sync_fast_cache())
        self._fast_dtype: torch.dtype | None = None
        self._fast_dev: torch.device | None = None
        self._fast_gru: nn.GRU | None = None
        self._fast_roll_cell: nn.GRUCell | None = None
        self._fast_roll_n: nn.Module | None = None
        self._fast_roll_in: nn.Linear | None = None
        self._fast_out_w: torch.Tensor | None = None
        self._fast_out_b: torch.Tensor | None = None
        self._fast_gw: tuple[Any, ...] | None = None
        self._fast_qw: tuple[torch.Tensor, ...] | None = None
        self._fast_ns: nn.RMSNorm | None = None
        self._fast_nd: nn.RMSNorm | None = None
        self._eye_stick: torch.Tensor | None = None
        self._eye_btn: torch.Tensor | None = None
        self._active_btn_idx: torch.Tensor | None = None

        # Optional CUDA Graph state for zero-launch-overhead fixed-N RT inference
        self._cg: torch.cuda.CUDAGraph | None = None
        self._cg_n: int = 0
        self._cg_dtype: torch.dtype | None = None
        self._cg_dev: torch.device | None = None
        self._cg_c_scale: float = 0.0
        self._cg_has_held: bool = False
        self._cg_in: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None = None
        self._cg_out: tuple[torch.Tensor, dict[str, torch.Tensor]] | None = None

    def sync_fast_cache(self, device: torch.device | None = None, dtype: torch.dtype = torch.bfloat16) -> None:
        """Pack `net.roll`, `net.roll_n`, `net.guess`, `net.out`, and `q_ens` into contiguous fused RT tensors."""
        dev = device or next(self.net.parameters()).device
        if dev.type == "cpu" and dtype == torch.bfloat16:
            dtype = torch.float32
        self._fast_dev = dev
        self._fast_dtype = dtype
        if _has_roll_norm(self.net):
            self._fast_gru = None
            self._fast_roll_cell = copy.deepcopy(self.net.roll).to(device=dev, dtype=dtype).eval()
            self._fast_roll_n = copy.deepcopy(self.net.roll_n).to(device=dev, dtype=dtype).eval()
        else:
            self._fast_gru = sync_gru_from_cell(self.net.roll, dev, dtype)
            self._fast_roll_cell = None
            self._fast_roll_n = None
        self._fast_roll_in = copy.deepcopy(self.net.roll_in).to(device=dev, dtype=dtype).eval()
        death_idx = OUTCOMES.index("death")
        self._fast_out_w = self.net.out.weight[death_idx : death_idx + 1].detach().to(device=dev, dtype=dtype).contiguous()
        self._fast_out_b = self.net.out.bias[death_idx : death_idx + 1].detach().to(device=dev, dtype=dtype).contiguous()
        self._fast_gw = pack_guess_weights(self.net.guess, dev, dtype)
        if self.q_ens is not None:
            self._fast_qw = self.q_ens.pack_weights(dev, dtype)
            self._fast_ns = copy.deepcopy(self.q_ens.n_s).to(device=dev, dtype=dtype).eval()
            self._fast_nd = copy.deepcopy(self.q_ens.n_d).to(device=dev, dtype=dtype).eval()
        else:
            self._fast_qw = None
            self._fast_ns = None
            self._fast_nd = None
        self._eye_stick = torch.eye(self.stick_n, device=dev, dtype=dtype)
        self._eye_btn = torch.eye(max(self.n_buttons, 1), device=dev, dtype=dtype)
        act_idx = torch.nonzero(self.action_mask.to(dev), as_tuple=True)[0]
        self._active_btn_idx = act_idx if act_idx.numel() > 0 else torch.arange(self.n_buttons, device=dev)
        # Invalidate any previously captured CUDA Graph since weights changed
        self._cg = None

    def _ensure_cache(self, device: torch.device, dtype: torch.dtype) -> None:
        eff_dtype = torch.float32 if (device.type == "cpu" and dtype == torch.bfloat16) else dtype
        if (self._fast_gru is None and self._fast_roll_cell is None) or self._fast_dev != device or self._fast_dtype != eff_dtype:
            self.sync_fast_cache(device, eff_dtype)

    def _roll_const_fast(self, a_const: torch.Tensor, s_init: torch.Tensor, steps: int) -> torch.Tensor:
        """Roll `[M, r_dim]` for `steps` ticks under constant action `[M, na]` (supports both legacy GRU and One-v6 roll_n)."""
        if self._fast_roll_n is None:
            a_seq = a_const.unsqueeze(0).repeat(steps, 1, 1)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                _, s_out = self._fast_gru(a_seq, s_init.unsqueeze(0).contiguous())
            return s_out[0]
        s = s_init
        for _ in range(steps):
            s = self._fast_roll_n(self._fast_roll_cell(a_const, s))
        return s

    def _build_root_candidates(
        self,
        lg: torch.Tensor,
        dtype: torch.dtype,
        gumbel_noise: torch.Tensor | None = None,
        held_stick: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Construct `k_root` joint `(stick, button_chord)` candidates per body purely from `lg`.

        When `held_stick` (`[N]`) is supplied, guarantees it appears uniquely among the pure-stick
        root candidates (branchlessly for CUDA Graph capture) so `q_pess_held` is always scored
        apples-to-apples against the best escape branch.

        Returns:
          - `act1`: `[N, k_root, na]` encoded action vectors
          - `stick_idx`: `[N, k_root]` long stick indices
          - `btn_vec`: `[N, k_root, n_buttons]` float/dtype 0/1 button masks
          - `log_pi`: `[N, k_root]` exact factorized joint prior log-probability
        """
        N, dev = lg.shape[0], lg.device
        k1 = self.cfg.k_root
        k_st = min(self.cfg.k_stick_root, k1, self.stick_n)
        k_bt = k1 - k_st

        s_lg = lg[:, : self.stick_n].float()
        s_lp = F.log_softmax(s_lg, dim=-1)  # [N, stick_n]
        score_s = s_lp if gumbel_noise is None else (s_lp + gumbel_noise[:, : self.stick_n])
        top_s = score_s.topk(k_st, dim=-1).indices  # [N, k_st]

        if self.n_buttons > 0 and k_bt > 0:
            if held_stick is not None:
                hs = held_stick.long().clamp(0, self.stick_n - 1)
                in_top = (top_s == hs[:, None]).any(dim=1)
                last_s = torch.where(in_top, top_s[:, k_st - 1], hs)
                top_s = torch.cat([top_s[:, : k_st - 1], last_s[:, None]], dim=1)
            b_lg = lg[:, self.stick_n : self.na].float()
            # Mask out non-action (meta/pause) buttons when constructing exploratory button candidates
            masked_b_lg = b_lg.masked_fill(~self.action_mask.to(dev)[None], -1e4)
            n_avail = int(self._active_btn_idx.numel())
            # Pick top button candidates (with single buttons + optional 2-button chord if k_bt > n_avail)
            n_single = min(k_bt, n_avail)
            top_b = masked_b_lg.topk(n_single, dim=-1).indices  # [N, n_single]

            # Build button-candidate sticks: pair top-1 stick with each top action button,
            # and if k_bt > n_single, pair still_cell + top-1 button (discovers crouch/warp/parry!)
            # or top-1 stick + top-2 chord (discovers jump+dive / strafe+attack!)
            btn_sticks = top_s[:, :1].expand(N, k_bt).clone()
            btn_vecs_bt = torch.zeros(N, k_bt, self.n_buttons, device=dev, dtype=dtype)
            btn_vecs_bt[:, :n_single] = self._eye_btn[top_b]
            for extra_i in range(n_single, k_bt):
                if extra_i == n_single and n_avail >= 2:
                    # 2-button chord of top-2 action buttons on top-1 stick
                    btn_vecs_bt[:, extra_i] = self._eye_btn[top_b[:, 0]] + self._eye_btn[top_b[:, 1]]
                elif extra_i == n_single + 1:
                    # Centered/still stick + top-1 action button (e.g., stand/crouch/interact)
                    btn_sticks[:, extra_i] = self.still_cell
                    btn_vecs_bt[:, extra_i] = self._eye_btn[top_b[:, 0]]
                else:
                    # Second-best stick + top-1 button
                    btn_sticks[:, extra_i] = top_s[:, min(1, k_st - 1)]
                    btn_vecs_bt[:, extra_i] = self._eye_btn[top_b[:, 0]]

            stick_idx = torch.cat([top_s, btn_sticks], dim=1)  # [N, k1]
            btn_vec = torch.cat(
                [torch.zeros(N, k_st, self.n_buttons, device=dev, dtype=dtype), btn_vecs_bt], dim=1
            )  # [N, k1, n_buttons]
            # Exact factorized joint prior log-probability: log pi(stick) + sum_b log Bernoulli(btn_b)
            lp_s_cand = s_lp.gather(1, stick_idx)  # [N, k1]
            lp_b1 = F.logsigmoid(b_lg)[:, None, :]  # [N, 1, NB]
            lp_b0 = F.logsigmoid(-b_lg)[:, None, :]  # [N, 1, NB]
            bv_f = btn_vec.float()
            lp_b_cand = (bv_f * lp_b1 + (1.0 - bv_f) * lp_b0).sum(dim=-1)  # [N, k1]
            log_pi = lp_s_cand + lp_b_cand
            act1 = torch.cat([self._eye_stick[stick_idx], btn_vec], dim=-1)  # [N, k1, na]
        else:
            k_all = min(k1, self.stick_n)
            top_all = score_s.topk(k_all, dim=-1).indices
            if held_stick is not None:
                hs = held_stick.long().clamp(0, self.stick_n - 1)
                in_top = (top_all == hs[:, None]).any(dim=1)
                last_s = torch.where(in_top, top_all[:, k_all - 1], hs)
                top_all = torch.cat([top_all[:, : k_all - 1], last_s[:, None]], dim=1)
            stick_idx = top_all
            btn_vec = torch.zeros(N, stick_idx.shape[1], self.n_buttons, device=dev, dtype=dtype)
            log_pi = s_lp.gather(1, stick_idx)
            act1 = self._eye_stick[stick_idx]

        return act1, stick_idx, btn_vec, log_pi

    def _score_latents_fast(
        self,
        s_k: torch.Tensor,
        s_0: torch.Tensor,
        *,
        sc: torch.Tensor | None = None,
        use_guess: bool = True,
        r_acc: torch.Tensor | None = None,
        disc: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Score flat batch of rolled latents `s_k` `[M, ROLL]` with epistemic pessimism.

        Returns `(q_pess, q_mean, q_std, guess_std)`, all fp32 `[M]`.
        """
        cfg = self.cfg
        cont = (
            (1.0 - torch.sigmoid(F.linear(s_k, self._fast_out_w, self._fast_out_b).float().squeeze(-1))).clamp(0.0, 1.0)
            if cfg.use_continuation
            else torch.ones(s_k.shape[0], device=s_k.device, dtype=torch.float32)
        )
        g_std = (
            fused_guess_std(s_k, self._fast_gw)
            if (use_guess and self._fast_gw is not None)
            else torch.zeros(s_k.shape[0], device=s_k.device, dtype=torch.float32)
        )

        if self._fast_qw is not None and self.q_ens is not None:
            w1, b1, w2, b2 = self._fast_qw
            x = torch.cat([self._fast_ns(s_k), self._fast_nd(s_k - s_0)], dim=-1)  # [M, 2*ROLL]
            xk = x.unsqueeze(0).expand(w1.shape[0], -1, -1)
            q_pred = torch.bmm(F.silu(torch.bmm(xk, w1) + b1), w2) + b2  # [K, M, 2]
            q_f = q_pred.float()
            q_k = q_f[..., 0] + cont[None, :] * q_f[..., 1]  # [K, M]
            q_mean = q_k.mean(dim=0)
            q_std = q_k.std(dim=0)
            v_scale = self.q_ens.value_scale.to(s_k.device)
            g_ref = self.q_ens.g_ref.clamp(min=0.05).to(s_k.device)
            q_pess = q_mean - cfg.beta_ep * q_std - cfg.beta_dyn * v_scale * (g_std / g_ref)
            return q_pess, q_mean, q_std, g_std

        # Fallback mode (zero-calibration legacy / One-v6 custom value_fn):
        # Q_hat = r_acc + disc * cont * V(roll_h(s_k)) - beta_ep * S_V * (g_std / g_ref)
        h_pred = self.net.roll_h(s_k.float())
        if self.value_fn is not None:
            v_hat = self.value_fn(h_pred, sc).float().reshape(-1)
        elif hasattr(self.net, "value_scalar"):
            v_hat = self.net.value_scalar(h_pred, self._th, sc).float().reshape(-1)
        else:
            v_hat = self._th.mean(self.net.value(h_pred, sc)).float().reshape(-1)
        r_term = torch.zeros_like(v_hat) if r_acc is None else r_acc.float()
        q_mean = r_term + disc * cont * v_hat
        v_scale = (self.fallback_p95 - self.fallback_p5).clamp(min=0.25).to(s_k.device)
        g_ref = self.fallback_g_ref.clamp(min=0.05).to(s_k.device)
        # In fallback mode without a multi-head Q ensemble, `g_std` carries the epistemic pessimism!
        q_std = v_scale * (g_std / g_ref)
        q_pess = q_mean - (cfg.beta_ep + cfg.beta_dyn) * q_std
        return q_pess, q_mean, q_std, g_std

    def _plan_core(
        self,
        h: torch.Tensor,
        lg: torch.Tensor,
        sc: torch.Tensor | None = None,
        gumbel_noise: torch.Tensor | None = None,
        held_stick: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Core graph-capturable 2-ply Gumbel-Top-k + Sequential Halving search."""
        cfg = self.cfg
        N, dev = h.shape[0], h.device
        dtype = self._fast_dtype
        h_in = h.to(dtype)
        s0 = torch.tanh(self._fast_roll_in(h_in))  # [N, ROLL]
        if self._fast_roll_n is not None:
            s0 = self._fast_roll_n(s0)

        # 1. Root joint (stick, button) candidate generation (guarantees held_stick is scored when passed)
        act1, stick1, btn1, log_pi1 = self._build_root_candidates(lg, dtype, gumbel_noise, held_stick=held_stick)
        k1 = act1.shape[1]
        k_keep = min(cfg.k_keep, k1)
        k2 = min(cfg.k_ply2, k1)

        # 2. Ply 1: Roll all N * k1 root candidates H1 ticks via fused GRU (or roll_n-normalized cell)
        M1 = N * k1
        a1_flat = act1.reshape(M1, self.na)
        s0_p1_flat = s0[:, None].expand(N, k1, self.r_dim).reshape(M1, self.r_dim).contiguous()
        s8_flat = self._roll_const_fast(a1_flat, s0_p1_flat, cfg.h_ply1)  # [M1, ROLL]
        sc_p1 = None if sc is None else sc[:, None].expand(N, k1, -1).reshape(M1, -1)
        q1_pess, q1_mean, q1_std, g1_std = self._score_latents_fast(
            s8_flat, s0_p1_flat, sc=sc_p1, use_guess=True, disc=cfg.gamma ** cfg.h_ply1
        )
        q1_pess = q1_pess.view(N, k1)
        q1_std = q1_std.view(N, k1)

        # Gumbel-MuZero Sequential Halving score with dimensionless within-state epistemic SNR scaling
        v_scale = (
            self.q_ens.value_scale.to(dev)
            if self.q_ens is not None
            else (self.fallback_p95 - self.fallback_p5).clamp(min=0.25).to(dev)
        )
        u_eps = 1e-4 * v_scale
        cap = max(cfg.max_logit_shift, 1e-6)
        p_cand = F.softmax(log_pi1, dim=-1)
        u_s1 = q1_std.median(dim=-1, keepdim=True).values + u_eps
        snr1 = ((q1_pess.max(dim=-1, keepdim=True).values - q1_pess.median(dim=-1, keepdim=True).values) / u_s1).clamp(min=0.0)
        gain1 = cfg.c_scale * torch.tanh(0.5 * snr1)
        adv1 = q1_pess - q1_pess.mean(dim=-1, keepdim=True)
        sigma1 = cap * torch.tanh((gain1 * adv1 / (q1_pess.std(dim=-1, keepdim=True, unbiased=False) + u_s1)) / cap)
        halve_score = log_pi1 + sigma1
        if gumbel_noise is not None and gumbel_noise.shape[-1] >= self.stick_n + k1:
            halve_score = halve_score + gumbel_noise[:, self.stick_n : self.stick_n + k1]
        keep_idx = halve_score.topk(k_keep, dim=-1).indices  # [N, k_keep]

        # 3. Ply 2: Expand top k_keep surviving branches x k2 continuations -> k_keep * k2 leaves (32)!
        s8_k = s8_flat.view(N, k1, self.r_dim).gather(1, keep_idx.unsqueeze(-1).expand(-1, -1, self.r_dim))
        act1_k = act1.gather(1, keep_idx.unsqueeze(-1).expand(-1, -1, self.na))  # [N, k_keep, na]
        # Candidate 0 = hold Ply-1 action; Candidates 1..k2-1 = diverse root stick/button switches
        act2 = act1[:, :k2][:, None].expand(N, k_keep, k2, self.na).clone()
        act2[:, :, 0] = act1_k

        M2 = N * k_keep * k2
        a2_flat = act2.reshape(M2, self.na)
        s8_in_flat = s8_k[:, :, None].expand(N, k_keep, k2, self.r_dim).reshape(M2, self.r_dim).contiguous()
        s16 = self._roll_const_fast(a2_flat, s8_in_flat, cfg.h_ply2)  # [M2, ROLL]
        s0_p2 = s0[:, None, None].expand(N, k_keep, k2, self.r_dim).reshape(M2, self.r_dim)
        sc_p2 = None if sc is None else sc[:, None, None].expand(N, k_keep, k2, -1).reshape(M2, -1)

        q2_pess, q2_mean, q2_std, g2_std = self._score_latents_fast(
            s16, s0_p2, sc=sc_p2, use_guess=True, disc=cfg.gamma ** (cfg.h_ply1 + cfg.h_ply2)
        )
        q2_pess_grid = q2_pess.view(N, k_keep, k2)
        q2_std_grid = q2_std.view(N, k_keep, k2)
        g2_std_grid = g2_std.view(N, k_keep, k2)

        # 4. 2-Ply Backup (max or soft-max Boltzmann backup over Ply-2 continuations)
        if cfg.backup_temp > 0.0:
            q_backed = cfg.backup_temp * torch.logsumexp(q2_pess_grid / cfg.backup_temp, dim=-1)
            best_j = q2_pess_grid.argmax(dim=-1)
        else:
            q_backed, best_j = q2_pess_grid.max(dim=-1)  # [N, k_keep]
        q_backed_std = q2_std_grid.gather(2, best_j.unsqueeze(-1)).squeeze(-1)  # [N, k_keep]

        # 5. Completed-Q Gumbel-MuZero Policy Improvement Operator with Dimensionless Epistemic-SNR Gating!
        # Align Ply-1 unkept baseline to Ply-2 backed-up baseline via matched mean offset so kept vs unkept
        # comparisons carry zero horizon/max-backup bias.
        ply_offset = (q_backed - q1_pess.gather(1, keep_idx)).mean(dim=-1, keepdim=True)
        q_root_full = (q1_pess + ply_offset).scatter(1, keep_idx, q_backed)
        q_std_full = q1_std.clone().scatter(1, keep_idx, q_backed_std)
        v_mix = (p_cand * q_root_full).sum(dim=-1, keepdim=True)  # [N, 1]

        lg_plan = lg.float().clone()
        k_st = k1 if (self.n_buttons == 0 or k1 <= cfg.k_stick_root) else min(cfg.k_stick_root, k1, self.stick_n)
        # Apples-to-apples stick policy improvement with dimensionless within-state epistemic-SNR gating
        q_stick = q_root_full[:, :k_st]  # [N, k_st]
        q_stick_std = q_std_full[:, :k_st]
        u_s = q_stick_std.median(dim=-1, keepdim=True).values + u_eps
        snr_s = ((q_stick.max(dim=-1, keepdim=True).values - q_stick.median(dim=-1, keepdim=True).values) / u_s).clamp(min=0.0)
        gain_s = cfg.c_scale * torch.tanh(0.5 * snr_s)
        adv_s = q_stick - q_stick.mean(dim=-1, keepdim=True)
        stick_adv = cap * torch.tanh((gain_s * adv_s / (q_stick.std(dim=-1, keepdim=True, unbiased=False) + u_s)) / cap)  # [N, k_st]
        lg_plan[:, : self.stick_n].scatter_add_(1, stick1[:, :k_st], stick_adv)

        # Dimensionless epistemic-confidence held-action interrupt (H6 universal, branchless for CUDA Graph):
        # Interrupt a held stick IF AND ONLY IF the world-model ensemble is confident by >= 1.5 sigma that
        # switching beats keeping the currently held action AND within-state epistemic SNR >= 1.5!
        if held_stick is not None:
            hs = held_stick.long().clamp(0, self.stick_n - 1)
            held_mask = stick1[:, :k_st] == hs[:, None]
            q_pess_held = (q_stick * held_mask.float()).sum(dim=-1, keepdim=True)
            q_pess_max = q_stick.max(dim=-1, keepdim=True).values
            need_sw = (((q_pess_max - q_pess_held) > 1.5 * u_s) & (snr_s >= 1.5)).squeeze(1)
        else:
            need_sw = torch.zeros(N, dtype=torch.bool, device=dev)

        # Apples-to-apples button policy improvement: compare each (stick_c, btn) candidate against
        # its paired no-button base stick candidate (stick_0, no_btn) -> q_root_full[:, 0]!
        if self.n_buttons > 0 and k1 > k_st:
            q_base_btn = q_root_full[:, :1]  # [N, 1]
            q_btn_cands = q_root_full[:, k_st:]  # [N, k1 - k_st]
            q_btn_grp = torch.cat([q_base_btn, q_btn_cands], dim=1)
            q_btn_std_grp = torch.cat([q_std_full[:, :1], q_std_full[:, k_st:]], dim=1)
            u_b = q_btn_std_grp.median(dim=-1, keepdim=True).values + u_eps
            snr_b = ((q_btn_grp.max(dim=-1, keepdim=True).values - q_btn_grp.median(dim=-1, keepdim=True).values) / u_b).clamp(min=0.0)
            gain_b = cfg.c_scale * torch.tanh(0.5 * snr_b)
            btn_adv_c = cap * torch.tanh(
                (gain_b * (q_btn_cands - q_base_btn) / (q_btn_grp.std(dim=-1, keepdim=True, unbiased=False) + u_b)) / cap
            )
            btn_mask_c = btn1[:, k_st:].float()  # [N, k_bt, NB]
            # Average shift across candidates activating each button (masked strictly to action_mask)
            denom = btn_mask_c.sum(dim=1).clamp(min=1.0)
            b_shift = (btn_adv_c.unsqueeze(-1) * btn_mask_c).sum(dim=1) / denom
            b_shift = b_shift * self.action_mask.to(dev).float()[None]
            lg_plan[:, self.stick_n : self.na] = lg_plan[:, self.stick_n : self.na] + b_shift

        # Diagnostics
        p1_s = F.softmax(lg_plan[:, : self.stick_n], dim=-1)
        kl_shift = (p1_s * (F.log_softmax(lg_plan[:, : self.stick_n], dim=-1) - F.log_softmax(lg[:, : self.stick_n].float(), dim=-1))).sum(dim=-1)
        best_root_pos = q_backed.argmax(dim=-1)  # [N]
        best_q = q_backed.gather(1, best_root_pos[:, None]).squeeze(1)
        best_std = q2_std_grid.gather(1, best_root_pos[:, None, None].expand(-1, 1, k2)).squeeze(1).gather(1, best_j.gather(1, best_root_pos[:, None])).squeeze(1)
        best_gstd = g2_std_grid.gather(1, best_root_pos[:, None, None].expand(-1, 1, k2)).squeeze(1).gather(1, best_j.gather(1, best_root_pos[:, None])).squeeze(1)
        info = {
            "kl_shift": kl_shift,
            "snr": snr_s.squeeze(1),
            "need_sw": need_sw,
            "v_mix": v_mix.squeeze(1),
            "best_q": best_q,
            "q_std": best_std,
            "guess_std": best_gstd,
            "q_root": q_root_full,
        }
        return lg_plan, info

    def enable_cuda_graph(
        self, batch_size: int = 24, dtype: torch.dtype = torch.bfloat16, with_held_stick: bool = False
    ) -> None:
        """Capture a static CUDA Graph for fixed RT fleet batch size (`N=24`) for ~0.36 ms execution."""
        dev = next(self.net.parameters()).device
        if dev.type != "cuda":
            return
        with torch.cuda.device(dev):
            self._ensure_cache(dev, dtype)
            static_h = torch.zeros(batch_size, int(self.net.d), device=dev, dtype=dtype)
            static_lg = torch.zeros(batch_size, self.na + 1, device=dev, dtype=torch.float32)
            static_held = torch.zeros(batch_size, device=dev, dtype=torch.long) if with_held_stick else None
            stream = torch.cuda.Stream(device=dev)
            stream.wait_stream(torch.cuda.current_stream(dev))
            with torch.no_grad(), torch.cuda.stream(stream):
                for _ in range(5):
                    self._plan_core(static_h, static_lg, held_stick=static_held)
            torch.cuda.current_stream(dev).wait_stream(stream)
            cg = torch.cuda.CUDAGraph()
            with torch.no_grad(), torch.cuda.graph(cg, stream=stream):
                out_lg, out_info = self._plan_core(static_h, static_lg, held_stick=static_held)
            torch.cuda.synchronize(dev)
        self._cg = cg
        self._cg_n = int(batch_size)
        self._cg_dtype = dtype
        self._cg_dev = dev
        self._cg_c_scale = float(self.cfg.c_scale)
        self._cg_has_held = bool(with_held_stick)
        self._cg_in = (static_h, static_lg, static_held)
        self._cg_out = (out_lg, out_info)

    @torch.no_grad()
    def plan(
        self,
        h: torch.Tensor,
        lg: torch.Tensor,
        sc: torch.Tensor | None = None,
        *,
        dtype: torch.dtype = torch.bfloat16,
        gen: torch.Generator | None = None,
        held_stick: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Run 2-ply Gumbel world-model search and return `(improved_logits, info)`."""
        dev = h.device
        eff_dtype = torch.float32 if (dev.type == "cpu" and dtype == torch.bfloat16) else dtype
        self._ensure_cache(dev, eff_dtype)

        # Fast CUDA Graph path when batch size matches and deterministic RT mode is active
        if (
            self._cg is not None
            and sc is None
            and self.cfg.gumbel_scale == 0.0
            and h.shape[0] == self._cg_n
            and eff_dtype == self._cg_dtype
            and dev == self._cg_dev
            and float(self.cfg.c_scale) == self._cg_c_scale
            and self._cg_has_held == (held_stick is not None)
        ):
            with torch.cuda.device(dev):
                self._cg_in[0].copy_(h.to(eff_dtype))
                self._cg_in[1].copy_(lg.float())
                if held_stick is not None and self._cg_in[2] is not None:
                    self._cg_in[2].copy_(held_stick.long())
                self._cg.replay()
                return self._cg_out[0].clone(), {k: v.clone() for k, v in self._cg_out[1].items()}

        gumbel_noise = None
        if self.cfg.gumbel_scale > 0.0:
            # Draw disjoint Gumbel noise slices for stick root sampling [0:stick_n] and halving [stick_n:stick_n+k_root]
            u = torch.rand(h.shape[0], self.stick_n + self.cfg.k_root, device=dev, generator=gen).clamp(1e-6, 1.0 - 1e-6)
            gumbel_noise = -self.cfg.gumbel_scale * torch.log(-torch.log(u))
        return self._plan_core(h, lg, sc=sc, gumbel_noise=gumbel_noise, held_stick=held_stick)

    @torch.no_grad()
    def score_branches(
        self,
        h: torch.Tensor,
        pads_seq: torch.Tensor,
        sc: torch.Tensor | None = None,
        *,
        beta_ep: float | None = None,
        beta_dyn: float | None = None,
        piecewise_2ply: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Score arbitrary multi-tick action sequences `pads_seq` `[N, C, H, 1+NB]` from root `h` `[N, d]`.

        Returns `(q_pess, q_mean, q_std)` of shape `[N, C]`. Used by the R1023 counterfactual
        benchmark harness and OOD hallucination falsifiers.
        """
        N, C, H = pads_seq.shape[:3]
        dev = h.device
        s0 = _roll_init(self.net, h.float())  # [N, ROLL]
        s0_exp = s0[:, None].expand(N, C, self.r_dim).reshape(N * C, self.r_dim)
        s = s0_exp
        use_r = self.q_ens is None and hasattr(self.net, "roll_r") and bool(self.net.roll_r.weight.abs().max() > 1e-5)
        r_acc = torch.zeros(N * C, device=dev, dtype=torch.float32)
        disc = 1.0
        half_h = H // 2
        for k in range(H):
            pk = pads_seq[:, :, 0 if (piecewise_2ply and k < half_h) else (half_h if piecewise_2ply else k)]
            a = encode_pad(pk, self.stick_n, self.n_buttons).to(s.dtype).reshape(N * C, self.na)
            s = _roll_step(self.net, s, a)
            if use_r:
                rr = symexp(self.net.roll_r(s).float())
                rr_s = rr.sum(-1) if rr.ndim > 1 else rr
                r_acc = r_acc + disc * rr_s.clamp(-2.0, 5.0)
            disc *= self.cfg.gamma

        b_ep = self.cfg.beta_ep if beta_ep is None else float(beta_ep)
        b_dyn = self.cfg.beta_dyn if beta_dyn is None else float(beta_dyn)
        g_std = guessed(self.net, s).float().std(dim=-2).mean(dim=-1)
        death_idx = OUTCOMES.index("death")
        cont = (
            (1.0 - torch.sigmoid(self.net.out(s).float()[:, death_idx])).clamp(0.0, 1.0)
            if self.cfg.use_continuation
            else torch.ones(N * C, device=dev, dtype=torch.float32)
        )

        if self.q_ens is not None:
            qp, qm, qs = self.q_ens.score(s, s0_exp, beta_ep=b_ep, guess_std=g_std, beta_dyn=b_dyn, cont=cont)
            return qp.view(N, C), qm.view(N, C), qs.view(N, C)

        sc_exp = None if sc is None else sc[:, None].expand(N, C, -1).reshape(N * C, -1)
        h_pred = self.net.roll_h(s)
        if self.value_fn is not None:
            v_hat = self.value_fn(h_pred, sc_exp).float().reshape(-1)
        elif hasattr(self.net, "value_scalar"):
            v_hat = self.net.value_scalar(h_pred, self._th, sc_exp).float().reshape(-1)
        else:
            v_hat = self._th.mean(self.net.value(h_pred, sc_exp)).float().reshape(-1)
        qm = r_acc + disc * cont * v_hat
        v_scale = (self.fallback_p95 - self.fallback_p5).clamp(min=0.25).to(dev)
        g_ref = self.fallback_g_ref.clamp(min=0.05).to(dev)
        qs = v_scale * (g_std / g_ref)
        qp = qm - (b_ep + b_dyn) * qs
        return qp.view(N, C), qm.view(N, C), qs.view(N, C)


class SearchModule(nn.Module):
    """Cycle-free `nn.Module` owner of `EpistemicQEnsemble` + lazy `GumbelPlanner` attached at `Net.search`.

    Stores trainable/buffer parameters (`q_ens.*`) in `Net.state_dict()` while caching the runtime
    `GumbelPlanner` (and its optional CUDA Graph) outside `nn.Module._modules` so `Net` has zero
    reference cycles and `copy.deepcopy(net)` / `.to(dev)` / `policy.pt` reloads are always safe.
    """

    def __init__(self, r_dim: int = DEFAULT_ROLL, k_heads: int = 6, cfg: GumbelConfig | None = None):
        super().__init__()
        self.q_ens = EpistemicQEnsemble(r_dim=r_dim, k_heads=k_heads)
        self.cfg = cfg or GumbelConfig()
        self._runtime: dict[str, Any] = {"planner": None, "net_id": 0, "mask_key": None}

    def __deepcopy__(self, memo: dict[int, Any]) -> "SearchModule":
        cls = self.__class__
        out = cls.__new__(cls)
        memo[id(self)] = out
        nn.Module.__init__(out)
        out.q_ens = copy.deepcopy(self.q_ens, memo)
        out.cfg = copy.deepcopy(self.cfg, memo)
        out._runtime = {"planner": None, "net_id": 0, "mask_key": None}
        return out

    def invalidate(self) -> None:
        """Drop cached packed planner weights & CUDA Graph after weight reload or training updates."""
        self._runtime = {"planner": None, "net_id": 0, "mask_key": None}

    def get_planner(self, net: nn.Module, action_mask: np.ndarray | torch.Tensor | None = None) -> GumbelPlanner:
        mask_key = None if action_mask is None else tuple(bool(x) for x in (action_mask.tolist() if hasattr(action_mask, "tolist") else action_mask))
        planner = self._runtime.get("planner")
        if planner is None or self._runtime.get("net_id") != id(net) or self._runtime.get("mask_key") != mask_key:
            planner = GumbelPlanner(net, q_ens=self.q_ens, cfg=copy.deepcopy(self.cfg), action_mask=action_mask)
            self._runtime = {"planner": planner, "net_id": id(net), "mask_key": mask_key}
        return planner

    @torch.no_grad()
    def forward(
        self,
        net: nn.Module,
        h: torch.Tensor,
        lg: torch.Tensor,
        th: Any = None,
        blk_streak: torch.Tensor | None = None,
        sc: torch.Tensor | None = None,
        *,
        action_mask: np.ndarray | torch.Tensor | None = None,
        plan_scale: float = 1.0,
        enable_cg: bool = False,
        dtype: torch.dtype | None = None,
        held_stick: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        del th, blk_streak
        planner = self.get_planner(net, action_mask=action_mask)
        planner.cfg.c_scale = float(self.cfg.c_scale) * float(plan_scale)
        eff_dtype = dtype or (torch.bfloat16 if h.device.type == "cuda" else torch.float32)
        has_held = held_stick is not None
        if enable_cg and h.device.type == "cuda" and sc is None and planner.cfg.gumbel_scale == 0.0:
            if (
                planner._cg is None
                or planner._cg_n != h.shape[0]
                or planner._cg_dtype != eff_dtype
                or planner._cg_dev != h.device
                or planner._cg_c_scale != float(planner.cfg.c_scale)
                or planner._cg_has_held != has_held
            ):
                planner.enable_cuda_graph(batch_size=h.shape[0], dtype=eff_dtype, with_held_stick=has_held)
        return planner.plan(h, lg, sc=sc, dtype=eff_dtype, held_stick=held_stick)


# ---------------------------------------------------------------------------
# Minimal H1-Pure World-Model Action-Calibration Loss (for One-v6 integration)
# ---------------------------------------------------------------------------


def world_model_calibration_loss(
    net: nn.Module,
    q_ens: EpistemicQEnsemble,
    h_anc: torch.Tensor,
    h_mid: torch.Tensor,
    h_end: torch.Tensor,
    pads: torch.Tensor,
    r_cum_mid: torch.Tensor,
    v_adv_mid: torch.Tensor,
    r_cum_end: torch.Tensor,
    v_adv_end: torch.Tensor,
    out_targets: torch.Tensor,
    *,
    roll_init: dict[str, torch.Tensor] | None = None,
    cql_weight: float = 0.05,
    act_weight: float = 0.5,
    anchor_weight: float = 2.0,
    bootstrap_p: float = 0.75,
    gen: torch.Generator | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Minimal H1-pure World-Model Action-Calibration training fix for `One-v6`.

    Addresses all 3 root causes of R1023's null counterfactual score without touching the brain:
      1. **Raw-`h` Target Alignment**: Trains `roll_h(s_k)` against raw `h[t+k]` (not
         `layer_norm(h)`), fixing the 1.3x-1.6x norm mismatch into downstream value heads.
      2. **Factored Action-Contrastive Loss**: Contrasts stick-only negatives, button-only
         negatives, AND 2-ply temporal-order negatives (`[p2, p1]`, `[p1, p1]`, `[p2, p2]`)
         so `roll` distinguishes both stick & button mechanics across multi-ply horizons,
         anchored with L2-to-init so unseen generalization never drifts.
      3. **Detached Bootstrapped + Randomized-Prior `EpistemicQEnsemble` + Light CQL**:
         Trains `q_ens` on **detached** `s_8, s_16` (preventing RL return noise from
         corrupting dynamics, per Leg 9-11 evidence) with per-head bootstrap masks and light
         CQL conservatism on counterfactual negative rollouts (`s_ood`).
    """
    dev = h_anc.device
    M, H = pads.shape[:2]
    half_h = H // 2
    stick_n, n_buttons, _ = controller_dims(net)
    na = stick_n + n_buttons

    s0 = _roll_init(net, h_anc.float())
    s = s0
    s_mid = s0
    for k in range(H):
        a_k = encode_pad(pads[:, k], stick_n, n_buttons).to(s.dtype)
        s = _roll_step(net, s, a_k)
        if k == half_h - 1:
            s_mid = s
    s_end = s

    # 1. Raw-h dynamics alignment
    h_var = h_end.float().var().detach().clamp(min=0.1)
    l_rh = 0.5 * (F.mse_loss(net.roll_h(s_mid).float(), h_mid.float()) + F.mse_loss(net.roll_h(s_end).float(), h_end.float())) / h_var

    # 2. Factored 4-way action-contrastive loss (stick + button + 2-ply temporal order)
    n_ac = min(64, M)
    l_act = torch.zeros((), device=dev)
    s_ood = None
    ac_acc = 0.25
    if n_ac >= 4:
        h_ac = h_anc[:n_ac].float()
        t_ac = F.normalize(h_end[:n_ac].float(), dim=-1)
        p_ac = pads[:n_ac]
        offs = torch.tensor([1, max(1, n_ac // 3), max(2, (2 * n_ac) // 3)], device=dev).clamp(max=n_ac - 1)
        neg = (torch.arange(n_ac, device=dev)[:, None] + offs[None]) % n_ac
        p_st = p_ac[:, None].repeat(1, 4, 1, 1)
        p_st[:, 1:, :, 0] = p_ac[neg, :, 0]
        p_bt = p_ac[:, None].repeat(1, 4, 1, 1)
        if n_buttons > 0:
            p_bt[:, 1:, :, 1 : 1 + n_buttons] = p_ac[neg, :, 1 : 1 + n_buttons]
        p_tm = torch.stack(
            [
                p_ac,
                torch.cat([p_ac[:, half_h:], p_ac[:, :half_h]], dim=1),
                torch.cat([p_ac[:, :half_h], p_ac[:, :half_h]], dim=1),
                torch.cat([p_ac[:, half_h:], p_ac[:, half_h:]], dim=1),
            ],
            dim=1,
        )
        p_comb = torch.cat([p_st, p_bt, p_tm], dim=0).reshape(3 * n_ac * 4, H, 1 + n_buttons)
        h_comb = h_ac.repeat(3, 1)[:, None].expand(3 * n_ac, 4, -1).reshape(3 * n_ac * 4, -1)
        s0_c = _roll_init(net, h_comb)
        s_c = s0_c
        for k in range(H):
            s_c = _roll_step(net, s_c, encode_pad(p_comb[:, k], stick_n, n_buttons).to(s_c.dtype))
        raw_c = net.roll_h(s_c).float()
        hp_c = (raw_c * torch.rsqrt(raw_c.square().sum(-1, keepdim=True) + 1e-4)).view(3 * n_ac, 4, -1)
        lg_c = (hp_c * t_ac.repeat(3, 1)[:, None]).sum(dim=-1) * 12.0
        m_st = torch.ones(n_ac, dtype=torch.bool, device=dev)
        m_bt = (p_bt[:, 1:] != p_bt[:, :1]).any((1, 2, 3))
        m_tm = (p_ac[:, :half_h] != p_ac[:, half_h:]).any((1, 2))
        m_all = torch.cat([m_st, m_bt, m_tm])
        if m_all.any():
            l_act = F.cross_entropy(lg_c[m_all], torch.zeros(int(m_all.sum()), dtype=torch.long, device=dev))
            ac_acc = float((lg_c[m_all].detach().argmax(1) == 0).float().mean())
        s_ood = (s_c.detach().view(3 * n_ac, 4, -1)[:, 1:].reshape(-1, s_c.shape[-1]),
                 s0_c.detach().view(3 * n_ac, 4, -1)[:, 1:].reshape(-1, s0_c.shape[-1]))

    # L2-to-init regularization (preserves pretrained dynamics on rare/unseen regimes like summit!)
    l_anchor = torch.zeros((), device=dev)
    if roll_init is not None and anchor_weight > 0.0:
        l_anchor = sum((p - roll_init[n]).square().mean() for n, p in net.named_parameters() if n in roll_init)

    # Outcome probability BCE + bootstrapped guess ensemble on detached s_end
    n_out = out_targets.shape[-1]
    l_out = F.binary_cross_entropy_with_logits(net.out(s_end.detach()).float()[:, :n_out], out_targets.float())
    delta_g = (h_end.float() - h_anc.float()) @ net.guess_view
    if net.training and float(net.guess_scale) <= 1e-6 and delta_g.numel() > 8:
        with torch.no_grad():
            net.guess_scale.copy_(delta_g.std().clamp(min=1e-4))
    g_scale = net.guess_scale.clamp(min=1e-4) if float(net.guess_scale) > 1e-6 else delta_g.std().detach().clamp(min=1e-4)
    turned = delta_g / g_scale
    bmask_g = (torch.rand(M, len(net.guess), device=dev, generator=gen) < bootstrap_p).float()
    g_pred = guessed(net, s_end.detach().float())
    l_guess = ((g_pred - turned[:, None]).square().mean(-1) * bmask_g).sum() / bmask_g.sum().clamp(min=1.0)

    # 3. Detached K-head Bootstrapped EpistemicQEnsemble (on BOTH full 16t & 2-ply macro-action rollouts!) + Light CQL
    # Rolling the exact 2-ply piecewise-constant macro-action (`pads[:, 0]` held H/2 + `pads[:, H/2]` held H/2)
    # calibrates `q_ens` directly for `GumbelPlanner.plan()`'s real-time 2-ply rollouts!
    with torch.no_grad():
        s_2p = s0.detach()
        a_p1 = encode_pad(pads[:, 0], stick_n, n_buttons).to(s_2p.dtype)
        a_p2 = encode_pad(pads[:, half_h], stick_n, n_buttons).to(s_2p.dtype)
        for k in range(H):
            s_2p = _roll_step(net, s_2p, a_p1 if k < half_h else a_p2)
            if k == half_h - 1:
                s_2p_mid = s_2p
        s_2p_end = s_2p

    bmask_q = (torch.rand(M, q_ens.k_heads, device=dev, generator=gen) < bootstrap_p).float()
    p_mid = q_ens(s_mid.detach(), s0.detach())
    p_end = q_ens(s_end.detach(), s0.detach())
    p_2p_mid = q_ens(s_2p_mid, s0.detach())
    p_2p_end = q_ens(s_2p_end, s0.detach())
    rm_t = r_cum_mid[:, None].expand(-1, q_ens.k_heads)
    vm_t = v_adv_mid[:, None].expand(-1, q_ens.k_heads)
    re_t = r_cum_end[:, None].expand(-1, q_ens.k_heads)
    ve_t = v_adv_end[:, None].expand(-1, q_ens.k_heads)
    l_q_full = (
        F.smooth_l1_loss(p_mid[..., 0], rm_t, reduction="none")
        + F.smooth_l1_loss(p_mid[..., 1], vm_t, reduction="none")
        + F.smooth_l1_loss(p_end[..., 0], re_t, reduction="none")
        + F.smooth_l1_loss(p_end[..., 1], ve_t, reduction="none")
    )
    l_q_2ply = (
        F.smooth_l1_loss(p_2p_mid[..., 0], rm_t, reduction="none")
        + F.smooth_l1_loss(p_2p_mid[..., 1], vm_t, reduction="none")
        + F.smooth_l1_loss(p_2p_end[..., 0], re_t, reduction="none")
        + F.smooth_l1_loss(p_2p_end[..., 1], ve_t, reduction="none")
    )
    l_q = ((0.6 * l_q_full + 0.4 * l_q_2ply) * bmask_q).sum() / bmask_q.sum().clamp(min=1.0)

    l_cql = torch.zeros((), device=dev)
    if s_ood is not None and cql_weight > 0.0:
        q_ood = q_ens(s_ood[0], s_ood[1]).sum(dim=-1)  # [M_ood, K]
        # Scale-invariant CQL conservatism (H6): bound OOD mean relative to in-distribution batch Q mean,
        # normalized by DreamerV3 running P5-P95 value_scale (zero hardcoded reward thresholds!).
        q_ref = p_end.detach().sum(dim=-1).mean()
        l_cql = F.relu((q_ood.mean(dim=-1) - q_ref) / q_ens.value_scale).square().mean()

    if q_ens.training:
        q_ens.update_stats(r_cum_end + v_adv_end, g_pred.detach().std(dim=-2).mean(dim=-1))

    loss = l_rh + act_weight * l_act + anchor_weight * l_anchor + l_out + 0.5 * l_guess + l_q + cql_weight * l_cql
    stats = {
        "wm_loss": float(loss.detach()),
        "l_rh": float(l_rh.detach()),
        "l_act": float(l_act.detach()),
        "act_acc": ac_acc,
        "l_out": float(l_out.detach()),
        "l_guess": float(l_guess.detach()),
        "l_q": float(l_q.detach()),
        "l_cql": float(l_cql.detach()),
    }
    return loss, stats


# ---------------------------------------------------------------------------
# Epistemic-Uncertainty-Triggered Sustained Action Bursts (EpistemicExplorer)
# ---------------------------------------------------------------------------


@dataclass
class ExplorerConfig:
    """Purely game-agnostic configuration for uncertainty-triggered sustained exploration bursts."""

    lag_ticks: int = 8  # Horizon for realized world-model prediction surprise (0.8s at 10 Hz)
    w_surp: float = 0.80  # Weight on standardized realized world-model cosine surprise
    w_ens: float = 0.20  # Weight on standardized prospective `guess` disagreement (gated by surprise!)
    ema_score: float = 0.30  # Temporal smoothing of combined novelty score
    ema_stats: float = 0.004  # Online running mean/std update rate (adaptive baseline, zero game constants!)
    warmup_ticks: int = 30  # Minimum lit/moving ticks before firing bursts
    trigger_z: float = 1.40  # Trigger threshold in running standard deviations above baseline
    burst_min: int = 3  # Minimum burst duration (ticks)
    burst_max: int = 12  # Maximum burst duration (ticks, Zeta(2)-distributed)
    cooldown_ticks: int = 6  # Cooldown between bursts so policy can exploit discoveries
    p_btn_move: float = 0.45  # Probability of stick + single action button burst
    p_btn_chord: float = 0.25  # Probability of stick + 2-button chord burst
    p_still_btn: float = 0.20  # Probability of centered/still stick + action button (crouch/interact/parry)
    # Remaining 0.10 = pure novel stick burst (no buttons)


class EpistemicExplorer:
    """Purely general epistemic-uncertainty-triggered exploration driver (H1/H6/H7).

    Tracks TWO self-supervised world-model uncertainty signals per body online (zero telemetry,
    zero per-game triggers):
      1. **Realized Prediction Surprise** (`u_surp`): cosine error between the world model's
         `lag_ticks`-ahead latent forecast `roll_h(s_{t|t-k})` under the actually executed pads
         and the actual brain state `h_t` that arrived (`1 - cos(pred, LN(h_t))`).
      2. **Prospective Ensemble Disagreement** (`u_ens`): inter-head std across `net.guess`
         on the 16-tick imagined latent under the current action.

    When combined standardized novelty `z_nov` exceeds `trigger_z` (e.g. face-to-face with an
    unfamiliar boss, interactive object, or novel obstacle), automatically launches a
    temporally-extended multi-tick burst covering BOTH stick AND button chords, taped as
    forced exploratory draws (`DRAWN=0.995` on tick 0 with exact `mu_burst`, `HELD=0.005` on
    ticks `1..L-1`) so `one.py`'s learner performs exact off-policy importance correction.
    """

    def __init__(
        self,
        net: nn.Module,
        n_bodies: int,
        cfg: ExplorerConfig | None = None,
        action_mask: np.ndarray | torch.Tensor | None = None,
        *,
        frozen: bool = False,
        rt_exam: bool = False,
        seed: int = 0,
    ):
        if frozen or rt_exam:
            raise ValueError(
                "EpistemicExplorer is strictly for learning actors (H7: frozen exams and controls must not use exploration bursts)"
            )
        self.net = net
        self.n = int(n_bodies)
        self.cfg = cfg or ExplorerConfig()
        self.stick_n, self.n_buttons, self.still_cell = controller_dims(net)
        self.na = self.stick_n + self.n_buttons
        self.rng = np.random.default_rng(seed)

        if action_mask is not None:
            am = np.asarray(action_mask, dtype=bool)
            if am.shape != (self.n_buttons,):
                raise ValueError(f"action_mask shape {am.shape} != ({self.n_buttons},)")
            self.active_buttons = np.flatnonzero(am)
        else:
            self.active_buttons = np.arange(self.n_buttons, dtype=np.int64)
        if len(self.active_buttons) == 0 and self.n_buttons > 0:
            self.active_buttons = np.arange(self.n_buttons, dtype=np.int64)

        # Zeta(2) burst duration distribution over [burst_min, burst_max] (Dabney et al. 2021)
        lens = np.arange(self.cfg.burst_min, self.cfg.burst_max + 1, dtype=np.float64)
        p_len = 1.0 / (lens ** 2)
        self._dur_vals = lens.astype(np.int64)
        self._dur_probs = p_len / p_len.sum()

        # Per-body ring buffer of past (h, pad) for online realized prediction surprise
        K_ring = self.cfg.lag_ticks + 1
        self._ring_len = K_ring
        self._h_ring: torch.Tensor | None = None
        self._pad_ring: torch.Tensor | None = None
        self._ring_pos = np.zeros(self.n, dtype=np.int64)
        self._life_age = np.zeros(self.n, dtype=np.int64)

        # Online running statistics (adaptive, zero hardcoded game scales!)
        self.surp_mean = 0.05
        self.surp_var = 0.02 ** 2
        self.ens_mean = 0.14
        self.ens_var = 0.04 ** 2
        self.seen_ticks = 0

        # Per-body burst state
        self.nov_ema = np.zeros(self.n, dtype=np.float32)
        self.rem = np.zeros(self.n, dtype=np.int64)  # remaining ticks in current burst
        self.cooldown = np.zeros(self.n, dtype=np.int64)
        self.burst_pad = np.zeros((self.n, 1 + self.n_buttons), dtype=np.uint8)
        self.burst_pad[:, 0] = self.still_cell
        self.burst_mu = np.zeros((self.n, self.na + 1), dtype=np.float32)

    def reset_bodies(self, mask: np.ndarray | torch.Tensor) -> None:
        m = np.asarray(mask.cpu() if torch.is_tensor(mask) else mask, dtype=bool)
        self._life_age[m] = 0
        self.rem[m] = 0
        self.cooldown[m] = 0
        self.nov_ema[m] = 0.0

    def _sample_burst_action(self) -> tuple[np.ndarray, np.ndarray]:
        """Draw a single exploratory joint `(stick, button_chord)` and its exact factorized probability `mu`."""
        pad = np.zeros(1 + self.n_buttons, dtype=np.uint8)
        u = float(self.rng.random())
        n_act = len(self.active_buttons)

        # Exact mixture probabilities for off-policy importance correction (mu)
        p_s = np.full(self.stick_n, (1.0 - self.cfg.p_still_btn) / self.stick_n, dtype=np.float32)
        p_s[self.still_cell] += self.cfg.p_still_btn
        p_b = np.full(self.n_buttons, 1e-4, dtype=np.float32)
        if n_act > 0:
            # Marginal button activation probability under the burst mixture
            p_single = (self.cfg.p_btn_move + self.cfg.p_still_btn) / n_act
            p_chord = self.cfg.p_btn_chord * (min(2, n_act) / n_act)
            p_b[self.active_buttons] = np.clip(p_single + p_chord, 1e-3, 1.0 - 1e-3)

        if n_act > 0 and u < self.cfg.p_btn_move:
            # Mode 1: random stick + 1 action button (e.g. approach + B/grab/attack or A/jump)
            pad[0] = int(self.rng.integers(0, self.stick_n))
            b1 = int(self.rng.choice(self.active_buttons))
            pad[1 + b1] = 1
        elif n_act >= 2 and u < self.cfg.p_btn_move + self.cfg.p_btn_chord:
            # Mode 2: random stick + 2-button chord
            pad[0] = int(self.rng.integers(0, self.stick_n))
            b_pair = self.rng.choice(self.active_buttons, size=2, replace=False)
            for bi in b_pair:
                pad[1 + int(bi)] = 1
        elif n_act > 0 and u < self.cfg.p_btn_move + self.cfg.p_btn_chord + self.cfg.p_still_btn:
            # Mode 3: centered/still stick + 1 action button (crouch/warp/interact/parry)
            pad[0] = self.still_cell
            b1 = int(self.rng.choice(self.active_buttons))
            pad[1 + b1] = 1
        else:
            # Mode 4: pure novel stick direction (resting hands)
            pad[0] = int(self.rng.integers(0, self.stick_n))

        mu = np.concatenate([p_s, p_b, np.array([DRAWN], dtype=np.float32)], axis=0)
        return pad, mu

    @torch.no_grad()
    def compute_uncertainty(
        self,
        h: torch.Tensor,
        prev_pad: torch.Tensor | np.ndarray,
        first: np.ndarray | torch.Tensor,
        lit: np.ndarray | torch.Tensor,
        paused: np.ndarray | torch.Tensor | None = None,
        *,
        update_stats: bool = True,
    ) -> dict[str, np.ndarray]:
        """Compute per-body `(u_surp, u_ens, z_surp, z_ens, nov_z)` online from pure world-model internals."""
        dev = h.device
        hf = h.float()
        N, D = hf.shape
        if self._h_ring is None or self._h_ring.device != dev or self._h_ring.shape[1] != N:
            self._h_ring = torch.zeros(self._ring_len, N, D, device=dev, dtype=torch.float32)
            self._pad_ring = torch.zeros(self._ring_len, N, 1 + self.n_buttons, device=dev, dtype=torch.uint8)

        first_np = np.asarray(first.cpu() if torch.is_tensor(first) else first, dtype=bool)
        lit_np = np.asarray(lit.cpu() if torch.is_tensor(lit) else lit, dtype=bool)
        paused_np = (
            np.zeros(N, dtype=bool)
            if paused is None
            else np.asarray(paused.cpu() if torch.is_tensor(paused) else paused, dtype=bool)
        )
        # Reset discontinuity buffer on restarts AND dark/fade/paused transitions (H6-general: prevents scene loads
        # like doors, portals, or respawn fades from being misread as prediction surprise!)
        discont = first_np | ~lit_np | paused_np
        if discont.any():
            self.reset_bodies(discont)

        pad_t = torch.as_tensor(prev_pad, device=dev, dtype=torch.uint8)
        lag = self.cfg.lag_ticks

        # 1. Realized prediction surprise on bodies with >= lag ticks of continuous lit unpaused play
        u_surp = np.full(N, self.surp_mean, dtype=np.float32)
        ready = (self._life_age >= lag) & ~discont
        if ready.any():
            idx_r = np.flatnonzero(ready)
            idx_t = torch.as_tensor(idx_r, device=dev, dtype=torch.long)
            start_slots = (self._ring_pos[idx_r] - lag) % self._ring_len
            h_old = self._h_ring[torch.as_tensor(start_slots, device=dev, dtype=torch.long), idx_t]
            s = _roll_init(self.net, h_old)
            for k in range(lag):
                # Action executed between tick (t - lag + k) and (t - lag + k + 1) is stored at slot (start + k + 1)
                slot_k = torch.as_tensor((start_slots + k + 1) % self._ring_len, device=dev, dtype=torch.long)
                pk = self._pad_ring[slot_k, idx_t] if k < lag - 1 else pad_t[idx_t]
                s = _roll_step(self.net, s, encode_pad(pk, self.stick_n, self.n_buttons).to(s.dtype))
            rh = self.net.roll_h(s).float()
            h_tgt = F.layer_norm(hf[idx_t], (D,))
            surp_r = (1.0 - F.cosine_similarity(rh, h_tgt, dim=-1)).clamp(0.0, 2.0).cpu().numpy()
            u_surp[idx_r] = surp_r

        # 2. Prospective ensemble disagreement `std(guess)` (16-tick roll under current action)
        s_p = _roll_init(self.net, hf)
        a_p = encode_pad(pad_t, self.stick_n, self.n_buttons).to(s_p.dtype)
        for _ in range(16):
            s_p = _roll_step(self.net, s_p, a_p)
        u_ens = guessed(self.net, s_p).float().std(dim=-2).mean(dim=-1).cpu().numpy()

        # Store current (h, prev_pad) in ring buffer & increment continuous lit age
        cur_slots = torch.as_tensor(self._ring_pos % self._ring_len, device=dev, dtype=torch.long)
        body_arange = torch.arange(N, device=dev, dtype=torch.long)
        self._h_ring[cur_slots, body_arange] = hf
        self._pad_ring[cur_slots, body_arange] = pad_t
        self._ring_pos += 1
        self._life_age = np.where(discont, 0, self._life_age + 1)

        # Update adaptive running mean/variance on clean continuous lit unpaused frames (zero hardcoded scales!)
        clean = ready & np.isfinite(u_surp) & np.isfinite(u_ens)
        if update_stats and clean.any():
            a_st = self.cfg.ema_stats
            sm = float(u_surp[clean].mean())
            sv = float(((u_surp[clean] - self.surp_mean) ** 2).mean())
            em = float(u_ens[clean].mean())
            ev = float(((u_ens[clean] - self.ens_mean) ** 2).mean())
            if self.seen_ticks == 0:
                self.surp_mean, self.surp_var = sm, max(sv, 1e-4)
                self.ens_mean, self.ens_var = em, max(ev, 1e-4)
            else:
                self.surp_mean += a_st * (sm - self.surp_mean)
                self.surp_var += a_st * (sv - self.surp_var)
                self.ens_mean += a_st * (em - self.ens_mean)
                self.ens_var += a_st * (ev - self.ens_var)
            self.seen_ticks += int(clean.sum())

        z_surp = (u_surp - self.surp_mean) / max(math.sqrt(self.surp_var), 1e-3)
        z_ens = (u_ens - self.ens_mean) / max(math.sqrt(self.ens_var), 1e-3)
        # Surprise-verified epistemic novelty: ensemble disagreement amplifies novelty ONLY where the world
        # model is actually surprised (prevents false bursts on well-predicted transitions like familiar doors!)
        z_ens_gated = np.where(z_surp > 0.25, np.clip(z_ens, -1.0, 3.0), np.minimum(z_ens, 0.0))
        nov_raw = self.cfg.w_surp * np.clip(z_surp, -2.0, 6.0) + self.cfg.w_ens * z_ens_gated
        nov_raw = np.where(ready, nov_raw, 0.0)
        self.nov_ema = np.where(
            discont,
            0.0,
            (1.0 - self.cfg.ema_score) * self.nov_ema + self.cfg.ema_score * nov_raw,
        ).astype(np.float32)

        return {
            "u_surp": u_surp,
            "u_ens": u_ens,
            "z_surp": z_surp.astype(np.float32),
            "z_ens": z_ens.astype(np.float32),
            "nov_z": self.nov_ema.copy(),
        }

    def step(
        self,
        h: torch.Tensor,
        prev_pad: torch.Tensor | np.ndarray,
        policy_pad: np.ndarray,
        policy_sw: np.ndarray,
        policy_mu: np.ndarray,
        first: np.ndarray,
        lit: np.ndarray,
        paused: np.ndarray | None = None,
        *,
        update_stats: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        """Update uncertainty trackers and override `(pad, sw, mu)` on triggered bodies.

        Burst tick 0 writes `mu[..., NA] = DRAWN (0.995)` with the exact burst sampling odds
        and `sw = True`. Burst ticks `1..L-1` hold the burst pad with `sw = False` and
        `mu[..., NA] = HELD (0.005)`, matching `one.py`'s `forced()` off-policy contract!
        """
        unc = self.compute_uncertainty(h, prev_pad, first, lit, paused, update_stats=update_stats)
        first_np = np.asarray(first, dtype=bool)
        lit_np = np.asarray(lit, dtype=bool)
        paused_np = np.zeros(self.n, dtype=bool) if paused is None else np.asarray(paused, dtype=bool)

        out_pad = np.asarray(policy_pad, dtype=np.uint8).copy()
        out_sw = np.asarray(policy_sw, dtype=bool).copy()
        out_mu = np.asarray(policy_mu, dtype=np.float32).copy()

        # Cancel active bursts on dark/paused/first frames
        cancel = first_np | ~lit_np | paused_np
        self.rem[cancel] = 0

        # Decrement cooldowns
        self.cooldown = np.maximum(self.cooldown - 1, 0)

        triggered = np.zeros(self.n, dtype=bool)
        active = np.zeros(self.n, dtype=bool)
        warm = self.seen_ticks >= self.cfg.warmup_ticks

        for i in range(self.n):
            if self.rem[i] > 0:
                # Continue sustained burst (forced hold!)
                out_pad[i] = self.burst_pad[i]
                out_sw[i] = False
                out_mu[i] = self.burst_mu[i]
                out_mu[i, self.na] = HELD
                self.rem[i] -= 1
                active[i] = True
                if self.rem[i] == 0:
                    self.cooldown[i] = self.cfg.cooldown_ticks
            elif warm and lit_np[i] and not paused_np[i] and self.cooldown[i] == 0:
                if unc["nov_z"][i] >= self.cfg.trigger_z:
                    # Trigger a new sustained stick+button burst!
                    dur = int(self.rng.choice(self._dur_vals, p=self._dur_probs))
                    b_pad, b_mu = self._sample_burst_action()
                    self.burst_pad[i] = b_pad
                    self.burst_mu[i] = b_mu
                    out_pad[i] = b_pad
                    out_sw[i] = True
                    out_mu[i] = b_mu  # already carries DRAWN at [na]
                    self.rem[i] = max(dur - 1, 0)
                    if self.rem[i] == 0:
                        self.cooldown[i] = self.cfg.cooldown_ticks
                    triggered[i] = True
                    active[i] = True

        info = unc | {
            "triggered": triggered,
            "active": active,
            "btn_active": active & (out_pad[:, 1:].sum(axis=1) > 0) if self.n_buttons > 0 else np.zeros(self.n, bool),
        }
        return out_pad, out_sw, out_mu, info


# ---------------------------------------------------------------------------
# Offline World-Model Calibration Helper (100% H1-Pure: Zero Telemetry!)
# ---------------------------------------------------------------------------


def calibrate_world_model(
    net: nn.Module,
    train_tape,
    reader=None,
    *,
    exclude_bodies: set[int] | None = None,
    n_windows: int = 384,
    steps: int = 600,
    batch_size: int = 32,
    P: int = 64,
    T: int = 128,
    lr_wm: float = 0.0,
    lr_q: float = 1.5e-3,
    anchor_weight: float = 4.0,
    device: str | torch.device = "cuda:0",
    seed: int = 42,
) -> tuple[nn.Module, EpistemicQEnsemble, nn.Module, dict[str, float]]:
    """Apply the minimal H1-pure World-Model Action-Calibration Fix offline on a training tape.

    Brain and eyes stay 100% frozen. Zero telemetry is ever loaded or touched (H1).
    By default (`lr_wm=0.0`), keeps pretrained `net.roll` frozen during offline calibration
    (avoiding dynamics drift without live `dec` frame reconstruction, per Leg 9-11 & ablation
    evidence) and fits detached `EpistemicQEnsemble`, `out`, and bootstrapped `guess`; pass
    `lr_wm > 0` when training jointly with live frame reconstruction in `One-v6`.
    Returns `(calibrated_net, q_ens, v_clean, summary_stats)`.
    """
    dev = torch.device(device)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    stick_n, n_buttons, still_cell = controller_dims(net)

    lo = train_tape.oldest + P + 64
    hi = int(train_tape.ready().min()) - T - 20
    excl = exclude_bodies or set()
    bodies = [b for b in range(train_tape.n) if b not in excl]
    if not bodies or hi <= lo:
        raise ValueError(f"Insufficient valid tape range [{lo}, {hi}) or bodies ({len(bodies)})")

    wins = [read_window(train_tape, int(rng.choice(bodies)), int(rng.integers(lo, hi)), T, P) for _ in range(n_windows)]
    ch, cp, clit, clid, ccut, cok, cev, cr = [], [], [], [], [], [], [], []
    net.eval()
    with torch.no_grad():
        for i in range(0, len(wins), 32):
            bt = {k: torch.as_tensor(v, device=dev) for k, v in stack_windows(wins[i : i + 32]).items()}
            h, prop = unroll(net, bt, return_prop=True)
            paused = (
                reader.pause_prob(bt["tok"].flatten(0, 1)).view(bt["tok"].shape[:2]) > 0.75
                if reader is not None
                else torch.zeros(bt["lit"].shape, dtype=torch.bool, device=dev)
            )
            lit = bt["lit"] & ~paused
            same = F.pad(bt["lid"][:, 1:] == bt["lid"][:, :-1], (1, 0), value=True)
            ev = bt["ev"].float()
            went = bt["went"].float().clamp(-2.0, 2.0)
            cut = bt["cut"].float()
            # General H1-pure sustained physical blockage (prop[..., 5] > 0.05 ONLY when pushing into obstacle;
            # zero penalty on deliberate STILL/crouch, zero noise on free movement or cliff descents!)
            blocked_sustained = (prop[..., 5] > 0.05).float()
            r_clean = (
                50.0 * ev[..., 0]
                + 0.05 * ev[..., 1]
                + 0.5 * went
                - 0.5 * ev[..., 2]
                - 1.5 * cut
                - 0.025 * blocked_sustained
            ) * same.float() * lit.float()
            ch.append(h.half().cpu())
            cp.append(bt["pad"].cpu())
            clit.append(lit.cpu())
            clid.append(bt["lid"].cpu())
            ccut.append(bt["cut"].cpu())
            cok.append(bt["ok"].cpu())
            cev.append(bt["ev"].cpu())
            cr.append(r_clean.half().cpu())
    del wins
    CH, CP, CLIT, CLID, CCUT, COK, CEV, CR = map(torch.cat, (ch, cp, clit, clid, ccut, cok, cev, cr))

    wm = copy.deepcopy(net).to(dev)
    for p in wm.parameters():
        p.requires_grad_(False)
    roll_init = {n: p.detach().clone() for n, p in wm.named_parameters() if n.startswith(("roll_in.", "roll.", "roll_h."))}
    dyn_mods = [wm.roll_in, wm.roll, wm.roll_h, wm.out, wm.guess] if lr_wm > 0.0 else []
    for m in dyn_mods:
        m.train()
        for p in m.parameters():
            p.requires_grad_(True)

    q_ens = EpistemicQEnsemble(int(wm.roll.hidden_size), k_heads=6).to(dev)
    v_clean = nn.Sequential(nn.RMSNorm(int(wm.d)), nn.Linear(int(wm.d), 256), nn.SiLU(), nn.Linear(256, 1)).to(dev)

    # Phase 1: Fit clean pixel-sensed critic v_clean (no effort-inversion!)
    opt_v = torch.optim.AdamW(v_clean.parameters(), lr=2e-3, weight_decay=1e-4)
    for _ in range(200):
        idx_b = torch.randint(0, n_windows, (batch_size,))
        h_b = CH[idx_b].to(dev).float()
        lit_b, lid_b, cut_b, ok_b, r_b = (
            CLIT[idx_b].to(dev),
            CLID[idx_b].to(dev),
            CCUT[idx_b].to(dev),
            COK[idx_b].to(dev),
            CR[idx_b].to(dev).float(),
        )
        with torch.no_grad():
            v_all = v_clean(h_b).squeeze(-1)
            rows_v = torch.randint(P, P + T - 32, (batch_size, 16), device=dev)
            bi_v = torch.arange(batch_size, device=dev)[:, None].expand_as(rows_v)
            m_v = lit_b[bi_v, rows_v] & ok_b[bi_v, rows_v] & (lid_b[bi_v, rows_v + 32] == lid_b[bi_v, rows_v])
            if not m_v.any():
                continue
            bf, rf = bi_v[m_v], rows_v[m_v]
            idx32 = rf[:, None] + torch.arange(1, 33, device=dev)[None, :]
            r32, c32 = r_b[bf[:, None], idx32], cut_b[bf[:, None], idx32]
            al32 = (~c32).float().cumprod(1)
            dv32 = (0.99 ** torch.arange(32, device=dev, dtype=torch.float32))[None, :]
            vtgt = (dv32 * r32 * al32).sum(1) + (0.99 ** 32) * al32[:, -1] * v_all[bf, rf + 32]
        l_vc = F.smooth_l1_loss(v_clean(h_b[bf, rf]).squeeze(-1), vtgt)
        opt_v.zero_grad(set_to_none=True)
        l_vc.backward()
        opt_v.step()
    v_clean.eval()
    for p in v_clean.parameters():
        p.requires_grad_(False)

    # Phase 2: Calibrate detached CQL EpistemicQEnsemble (+ roll dynamics if lr_wm > 0)
    opt_groups = [{"params": list(q_ens.parameters()), "lr": lr_q, "weight_decay": 1e-4}]
    if dyn_mods:
        opt_groups.append({"params": [p for m in dyn_mods for p in m.parameters()], "lr": lr_wm, "weight_decay": 1e-4})
    opt = torch.optim.AdamW(opt_groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2e-5)
    gen = torch.Generator(device=dev).manual_seed(seed)
    last_stats: dict[str, float] = {}

    for _ in range(steps):
        idx_b = torch.randint(0, n_windows, (batch_size,))
        h_b = CH[idx_b].to(dev).float()
        pad_b = CP[idx_b].to(dev)
        lit_b, lid_b, cut_b, ok_b = CLIT[idx_b].to(dev), CLID[idx_b].to(dev), CCUT[idx_b].to(dev), COK[idx_b].to(dev)
        ev_b, r_b = CEV[idx_b].to(dev).float(), CR[idx_b].to(dev).float()

        rows_c = torch.randint(P, P + T - 16, (batch_size, 12), device=dev)
        bi_c = torch.arange(batch_size, device=dev)[:, None].expand_as(rows_c)
        valid_c = lit_b[bi_c, rows_c] & ok_b[bi_c, rows_c] & (lid_b[bi_c, rows_c + 16] == lid_b[bi_c, rows_c])
        if valid_c.sum() < 16:
            continue
        bi_f, r_f = bi_c[valid_c], rows_c[valid_c]
        h0, h8, h16 = h_b[bi_f, r_f], h_b[bi_f, r_f + 8], h_b[bi_f, r_f + 16]
        idx16 = r_f[:, None] + torch.arange(16, device=dev)[None, :]
        pads16 = pad_b[bi_f[:, None], idx16]
        idx_next = r_f[:, None] + torch.arange(1, 17, device=dev)[None, :]
        r16, cut16 = r_b[bi_f[:, None], idx_next], cut_b[bi_f[:, None], idx_next]
        out_tgt = torch.stack(
            [
                (ev_b[bi_f[:, None], idx_next, 0].sum(1) > 0).float(),
                (ev_b[bi_f[:, None], idx_next, 1].sum(1) > 0).float(),
                (ev_b[bi_f[:, None], idx_next, 2].sum(1) > 0).float(),
                cut16.any(1).float(),
            ],
            dim=-1,
        )
        alive = (~cut16).float().cumprod(1)
        disc_v = (0.99 ** torch.arange(16, device=dev, dtype=torch.float32))[None, :]
        rcum8 = (disc_v[:, :8] * r16[:, :8] * alive[:, :8]).sum(1)
        rcum16 = (disc_v * r16 * alive).sum(1)
        with torch.no_grad():
            v0, v8, v16 = v_clean(h0).squeeze(-1), v_clean(h8).squeeze(-1), v_clean(h16).squeeze(-1)
            vadv8 = (0.99 ** 8) * alive[:, 7] * v8 - v0
            vadv16 = (0.99 ** 16) * alive[:, -1] * v16 - v0

        loss, last_stats = world_model_calibration_loss(
            wm,
            q_ens,
            h0,
            h8,
            h16,
            pads16,
            rcum8,
            vadv8,
            rcum16,
            vadv16,
            out_tgt,
            roll_init=roll_init,
            anchor_weight=anchor_weight,
            gen=gen,
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 1.0)
        opt.step()
        sched.step()

    wm.eval()
    q_ens.eval()
    last_stats["q_p5"] = float(q_ens.q_p5.item())
    last_stats["q_p95"] = float(q_ens.q_p95.item())
    last_stats["g_ref"] = float(q_ens.g_ref.item())
    return wm, q_ens, v_clean, last_stats


# ---------------------------------------------------------------------------
# Evaluation-Only R1023 Held-Out Counterfactual Choice Benchmark Harness (H1)
# ---------------------------------------------------------------------------


def body_clustered_regression(
    x: np.ndarray | torch.Tensor, y: np.ndarray | torch.Tensor, bodies: np.ndarray | torch.Tensor
) -> dict[str, float]:
    """Exact R1023 G3 body-clustered OLS slope, SE, 95% lower bound, t-stat, r, and top-quintile agreement."""
    xf = np.asarray(x.cpu() if torch.is_tensor(x) else x, dtype=np.float64)
    yf = np.asarray(y.cpu() if torch.is_tensor(y) else y, dtype=np.float64)
    cl = np.asarray(bodies.cpu() if torch.is_tensor(bodies) else bodies, dtype=np.int64)
    xm, ym = xf - xf.mean(), yf - yf.mean()
    denom = max(float((xm * xm).sum()), 1e-12)
    slope = float((xm * ym).sum() / denom)
    resid = ym - slope * xm
    se = math.sqrt(sum(float((xm[cl == c] * resid[cl == c]).sum()) ** 2 for c in np.unique(cl))) / denom
    r = float((xm * ym).sum() / max(math.sqrt(float((xm * xm).sum() * (ym * ym).sum())), 1e-12))
    q80 = float(np.quantile(np.abs(xf), 0.8)) if len(xf) else 0.0
    top = np.abs(xf) >= q80
    top_agr = float(((xf[top] > 0) == (yf[top] > 0)).mean()) if top.any() else 0.5
    return {
        "slope": round(slope, 4),
        "se": round(se, 4),
        "lower": round(slope - 2.0 * se, 4),
        "upper": round(slope + 2.0 * se, 4),
        "t_stat": round(slope / max(se, 1e-12), 2),
        "r": round(r, 4),
        "top20_agree": round(top_agr, 4),
        "n": int(len(xf)),
        "bodies": int(len(np.unique(cl))),
    }


def score_calibration_ece(diffs: np.ndarray, n_bins: int = 8) -> dict[str, float]:
    """Measure paired win-rate, z-score vs 50%, score separation d', and monotonicity/ECE of |score_diff|."""
    d = np.asarray(diffs, dtype=np.float64)
    n = len(d)
    if n == 0:
        return {"n": 0, "win_rate": 0.5, "z_score": 0.0, "d_prime": 0.0, "ece": 0.0, "top_half_win": 0.5}
    wins = (d > 0).astype(np.float64)
    win_rate = float(wins.mean())
    z_score = (win_rate - 0.5) / math.sqrt(0.25 / n)
    sd = max(float(d.std()), 1e-6)
    d_prime = float(d.mean() / sd)
    # Logistic calibration probability from standardized score separation
    probs = 1.0 / (1.0 + np.exp(-np.clip(d / sd, -10.0, 10.0)))
    # Symmetric binary calibration across |diff| confidence quantiles
    conf = np.maximum(probs, 1.0 - probs)
    pred_ok = ((d > 0) == (probs >= 0.5)).astype(np.float64)
    edges = np.quantile(conf, np.linspace(0.0, 1.0, n_bins + 1))
    ece = 0.0
    for i in range(n_bins):
        m = (conf >= edges[i]) & (conf <= edges[i + 1] if i == n_bins - 1 else conf < edges[i + 1])
        if m.any():
            ece += (m.sum() / n) * abs(float(pred_ok[m].mean()) - float(conf[m].mean()))
    med = float(np.median(np.abs(d)))
    top_half = np.abs(d) >= med
    return {
        "n": int(n),
        "win_rate": round(win_rate, 4),
        "z_score": round(z_score, 2),
        "d_prime": round(d_prime, 4),
        "ece": round(float(ece), 4),
        "top_half_win": round(float(wins[top_half].mean()), 4) if top_half.any() else 0.5,
    }


@dataclass
class CounterfactualDataset:
    """Held-out real-play anchor bank & matched counterfactual pairs (evaluation-only telemetry)."""

    h: torch.Tensor
    h16: torch.Tensor
    sc: torch.Tensor
    lg: torch.Tensor
    prop: torch.Tensor
    emb: torch.Tensor
    pads16: torch.Tensor
    fresh: np.ndarray
    went16: np.ndarray
    prog16: np.ndarray
    hurt16: np.ndarray
    cut16: np.ndarray
    blk16: np.ndarray
    pos0: np.ndarray
    pos16: np.ndarray
    lv: np.ndarray
    act0: np.ndarray
    body: np.ndarray
    pairs: dict[str, list[tuple[int, int]]] = field(default_factory=dict)


class R1023Benchmark:
    """Formalized R1023 Held-Out Counterfactual Choice Benchmark Harness (EVALUATION ONLY — H1!).

    Extracts real held-out decision states from SM64 tapes (`One-v5/leg2`, `One-v4/leg3`),
    mines matched real-outcome counterfactual pairs across 4 regimes (`wall_escape`,
    `cliff_hazard`, `progress`, `summit_king`) using strictly evaluation-only telemetry,
    and evaluates any planner on:
      1. Paired counterfactual win-rate, z-score, score separation d', and calibration ECE
      2. Exact R1023 G3 body-clustered continuous regression (+ matched shuffled control)
      3. OOD hallucination rejection falsifier
    """

    KING_POS = np.array([1636.0, 4242.0, -5567.0], dtype=np.float32)  # SM64 eval-only Judge reference

    @staticmethod
    @torch.no_grad()
    def extract_anchors(
        net: nn.Module,
        tape,
        telem: dict[str, np.ndarray],
        picks: list[tuple[int, int]],
        *,
        reader=None,
        P: int = 64,
        T: int = 128,
        stride: int = 4,
        device: str | torch.device = "cuda:0",
    ) -> CounterfactualDataset:
        from couch.agent.one import Reader

        dev = torch.device(device)
        stick_n, n_buttons, still_cell = controller_dims(net)
        ah, ah16, asc, alg, apr, aemb, ap16 = [], [], [], [], [], [], []
        aw16, aprog16, ahurt16, acut16, ablk16, afr = [], [], [], [], [], []
        ap0, ap16p, alv, aact0, abody = [], [], [], [], []

        net.eval()
        for i in range(0, len(picks), 16):
            sub_p = picks[i : i + 16]
            wins = [read_window(tape, b, s, T, P) for b, s in sub_p]
            bt = {k: torch.as_tensor(v, device=dev) for k, v in stack_windows(wins).items()}
            h, prop = unroll(net, bt, return_prop=True)
            h, prop = h.float(), prop.float()
            paused = (
                reader.pause_prob(bt["tok"].flatten(0, 1)).view(bt["tok"].shape[:2]) > 0.75
                if reader is not None
                else torch.zeros(bt["lit"].shape, dtype=torch.bool, device=dev)
            )
            rows = torch.arange(P, P + T - 16, stride, device=dev)
            ok = (
                bt["lit"][:, rows]
                & ~paused[:, rows]
                & bt["ok"][:, rows]
                & (bt["lid"][:, rows + 16] == bt["lid"][:, rows])
                & ~bt["first"][:, rows]
            )
            bi, ri = torch.nonzero(ok, as_tuple=True)
            if len(bi) == 0:
                continue
            r = rows[ri]
            h0, h16 = h[bi, r], h[bi, r + 16]
            sc0 = bt["sc"][bi, r]
            ef = (bt["pad"][..., 1:] > 0).float().unfold(1, EFF, 1)[bi, r - EFF].transpose(-1, -2).flatten(-2)
            lg = net.act(h0, ef, bt["since"][bi, r], bt["pad"][bi, r - 1, 0], prop[bi, r], sc0)
            emb = Reader.see(bt["tok"][bi, r]).float()
            idx16 = r[:, None] + torch.arange(16, device=dev)[None, :]
            pads16 = bt["pad"][bi[:, None], idx16]
            idx_next = r[:, None] + torch.arange(1, 17, device=dev)[None, :]
            went16 = bt["went"][bi[:, None], idx_next].float().clamp(-2.0, 2.0)
            ev16 = bt["ev"][bi[:, None], idx_next].float()
            cut16 = bt["cut"][bi[:, None], idx_next]
            blk16 = (prop[bi[:, None], idx_next, 5] > 0.05).float().sum(1)

            bi_np, r_np = bi.cpu().numpy(), (r - P).cpu().numpy()
            pos0 = np.stack([telem["pos"][sub_p[b_i][1] + r_i, sub_p[b_i][0]] for b_i, r_i in zip(bi_np, r_np)])
            pos16 = np.stack([telem["pos"][sub_p[b_i][1] + r_i + 16, sub_p[b_i][0]] for b_i, r_i in zip(bi_np, r_np)])
            lv0 = np.array([telem["level"][sub_p[b_i][1] + r_i, sub_p[b_i][0]] for b_i, r_i in zip(bi_np, r_np)])
            act0 = np.array([telem["action"][sub_p[b_i][1] + r_i, sub_p[b_i][0]] for b_i, r_i in zip(bi_np, r_np)])
            body = np.array([sub_p[b_i][0] for b_i in bi_np])

            ah.append(h0.cpu())
            ah16.append(h16.cpu())
            asc.append(sc0.cpu())
            alg.append(lg.cpu())
            apr.append(prop[bi, r].cpu())
            aemb.append(emb.cpu())
            ap16.append(pads16.cpu())
            aw16.append(went16.sum(1).cpu())
            aprog16.append(ev16[..., 1].sum(1).cpu())
            ahurt16.append(ev16[..., 2].sum(1).cpu())
            acut16.append(cut16.any(1).cpu())
            ablk16.append(blk16.cpu())
            afr.append(bt["fresh"][bi, r].cpu())
            ap0.append(pos0)
            ap16p.append(pos16)
            alv.append(lv0)
            aact0.append(act0)
            abody.append(body)

        return CounterfactualDataset(
            h=torch.cat(ah),
            h16=torch.cat(ah16),
            sc=torch.cat(asc),
            lg=torch.cat(alg),
            prop=torch.cat(apr),
            emb=torch.cat(aemb),
            pads16=torch.cat(ap16),
            fresh=torch.cat(afr).numpy(),
            went16=torch.cat(aw16).numpy(),
            prog16=torch.cat(aprog16).numpy(),
            hurt16=torch.cat(ahurt16).numpy(),
            cut16=torch.cat(acut16).numpy(),
            blk16=torch.cat(ablk16).numpy(),
            pos0=np.concatenate(ap0),
            pos16=np.concatenate(ap16p),
            lv=np.concatenate(alv),
            act0=np.concatenate(aact0),
            body=np.concatenate(abody),
        )

    @classmethod
    def mine_matched_pairs(
        cls, ds: CounterfactualDataset, max_per_regime: int = 300, device: str | torch.device = "cuda:0"
    ) -> dict[str, list[tuple[int, int]]]:
        """Mine matched real-play counterfactual pairs `(good_idx, bad_idx)` across 4 regimes (EVAL ONLY)."""
        dev = torch.device(device)
        bob = (ds.lv == 9) & (ds.act0 != 0)
        idx = np.flatnonzero(bob)
        pos0, pos16 = ds.pos0[idx], ds.pos16[idx]
        dpos = pos16 - pos0
        disp = np.linalg.norm(dpos, axis=-1)
        dy = dpos[:, 1]
        dking = np.linalg.norm(pos0 - cls.KING_POS, axis=-1) - np.linalg.norm(pos16 - cls.KING_POS, axis=-1)
        dist0 = np.linalg.norm(pos0 - cls.KING_POS, axis=-1)
        went, hurt, cut = ds.went16[idx], ds.hurt16[idx], ds.cut16[idx]
        emb = ds.emb[idx].to(dev)
        pads = ds.pads16[idx]
        N = len(idx)

        pairs: dict[str, list[tuple[int, int]]] = {
            "wall_escape": [],
            "cliff_hazard": [],
            "progress": [],
            "summit_king": [],
        }
        pos_t = torch.as_tensor(pos0, device=dev)
        for start in range(0, N, 512):
            end = min(N, start + 512)
            p_diff = pos_t[start:end, None, :] - pos_t[None, :, :]
            cand = (p_diff.norm(dim=-1) < 250.0) & (p_diff[..., 1].abs() < 100.0) & ((emb[start:end] @ emb.T) > 0.86)
            ii, jj = torch.nonzero(cand, as_tuple=True)
            ii, jj = (ii + start).cpu().numpy(), jj.cpu().numpy()
            keep = ii < jj
            ii, jj = ii[keep], jj[keep]
            for a, b in zip(ii, jj):
                if int((pads[a] != pads[b]).any(dim=-1).sum()) < 6:
                    continue
                if (pos0[a, 1] > 3750 and dist0[a] < 1500) and len(pairs["summit_king"]) < max_per_regime:
                    sa = 1.5 * dy[a] + 0.5 * dking[a] - 600.0 * (hurt[a] > 0 or cut[a])
                    sb = 1.5 * dy[b] + 0.5 * dking[b] - 600.0 * (hurt[b] > 0 or cut[b])
                    safe_a = (dy[a] > -60.0) and (hurt[a] == 0) and (not cut[a])
                    safe_b = (dy[b] > -60.0) and (hurt[b] == 0) and (not cut[b])
                    if (sa - sb > 250.0 and safe_a) or (sb - sa > 250.0 and safe_b):
                        g, bd = (idx[a], idx[b]) if sa > sb else (idx[b], idx[a])
                        pairs["summit_king"].append((int(g), int(bd)))
                        continue
                bad_a = (dy[a] < -250.0) or (hurt[a] > 0) or bool(cut[a])
                bad_b = (dy[b] < -250.0) or (hurt[b] > 0) or bool(cut[b])
                safe_a = (dy[a] > -40.0) and (hurt[a] == 0) and (not cut[a])
                safe_b = (dy[b] > -40.0) and (hurt[b] == 0) and (not cut[b])
                if (safe_a and bad_b) or (safe_b and bad_a):
                    if len(pairs["cliff_hazard"]) < max_per_regime:
                        g, bd = (idx[a], idx[b]) if safe_a else (idx[b], idx[a])
                        pairs["cliff_hazard"].append((int(g), int(bd)))
                        continue
                if (disp[a] > 220 and disp[b] < 70 and safe_a) or (disp[b] > 220 and disp[a] < 70 and safe_b):
                    if len(pairs["wall_escape"]) < max_per_regime:
                        g, bd = (idx[a], idx[b]) if disp[a] > disp[b] else (idx[b], idx[a])
                        pairs["wall_escape"].append((int(g), int(bd)))
                        continue
                if (went[a] > 0.25 and dking[a] > 80 and went[b] <= 0.0 and dking[b] < 0 and safe_a) or (
                    went[b] > 0.25 and dking[b] > 80 and went[a] <= 0.0 and dking[a] < 0 and safe_b
                ):
                    if len(pairs["progress"]) < max_per_regime:
                        g, bd = (idx[a], idx[b]) if went[a] > went[b] else (idx[b], idx[a])
                        pairs["progress"].append((int(g), int(bd)))
                        continue
        ds.pairs = pairs
        return pairs

    @staticmethod
    @torch.no_grad()
    def evaluate_paired(
        ds: CounterfactualDataset,
        score_pair_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
        *,
        device: str | torch.device = "cuda:0",
    ) -> dict[str, dict[str, float]]:
        """Evaluate any branch scorer symmetrically on `(root=good, root=bad)` so root-state residuals cancel exactly."""
        dev = torch.device(device)
        results: dict[str, dict[str, float]] = {}
        all_diffs = []
        for reg, plist in ds.pairs.items():
            if not plist:
                continue
            gi = torch.tensor([p[0] for p in plist], dtype=torch.long)
            bi = torch.tensor([p[1] for p in plist], dtype=torch.long)
            h_r = torch.cat([ds.h[gi], ds.h[bi]], dim=0).to(dev)
            sc_r = torch.cat([ds.sc[gi], ds.sc[bi]], dim=0).to(dev)
            lg_r = torch.cat([ds.lg[gi], ds.lg[bi]], dim=0).to(dev)
            pr_r = torch.cat([ds.prop[gi], ds.prop[bi]], dim=0).to(dev)
            pa_g = torch.cat([ds.pads16[gi], ds.pads16[gi]], dim=0).to(dev)
            pa_b = torch.cat([ds.pads16[bi], ds.pads16[bi]], dim=0).to(dev)
            sg, sb = score_pair_fn(h_r, sc_r, lg_r, pr_r, pa_g, pa_b)
            diff = (sg - sb).float().cpu().numpy()
            results[reg] = score_calibration_ece(diff)
            all_diffs.append(diff)
        results["overall"] = score_calibration_ece(np.concatenate(all_diffs) if all_diffs else np.array([]))
        return results

    @staticmethod
    @torch.no_grad()
    def evaluate_r1023_regression(
        ds: CounterfactualDataset,
        score_seq_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
        v_clean: nn.Module,
        *,
        k_baseline: int = 12,
        device: str | torch.device = "cuda:0",
        seed: int = 99,
    ) -> dict[str, dict[str, float]]:
        """Run exact R1023 G3 body-clustered regression on held-out fresh roots + matched shuffled control."""
        dev = torch.device(device)
        fr = np.flatnonzero(ds.fresh & (ds.lv == 9) & (ds.act0 != 0))
        fr_t = torch.as_tensor(fr, dtype=torch.long)
        h_fr = ds.h[fr_t].to(dev)
        h16_fr = ds.h16[fr_t].to(dev)
        sc_fr = ds.sc[fr_t].to(dev)
        pa_fr = ds.pads16[fr_t].to(dev)
        M = len(fr_t)

        r_real = torch.as_tensor(
            0.5 * ds.went16[fr] + 0.05 * ds.prog16[fr] - 0.5 * ds.hurt16[fr] - 1.5 * ds.cut16[fr] - 0.025 * ds.blk16[fr],
            device=dev,
            dtype=torch.float32,
        )
        alive = torch.as_tensor(~ds.cut16[fr], device=dev, dtype=torch.float32)
        y_adv = (r_real + (0.99 ** 16) * alive * v_clean(h16_fr).squeeze(-1) - v_clean(h_fr).squeeze(-1)).cpu().numpy()

        gen = torch.Generator(device=dev).manual_seed(seed)
        perms = [torch.randperm(M, device=dev, generator=gen) for _ in range(k_baseline)]
        shuf_p = torch.randperm(M, device=dev, generator=gen)

        q_real = score_seq_fn(h_fr, sc_fr, pa_fr)
        q_base = torch.stack([score_seq_fn(h_fr, sc_fr, pa_fr[pm]) for pm in perms], dim=0).mean(dim=0)
        q_shuf = score_seq_fn(h_fr, sc_fr, pa_fr[shuf_p])

        return {
            "real": body_clustered_regression((q_real - q_base).cpu(), y_adv, ds.body[fr]),
            "shuffled_control": body_clustered_regression((q_shuf - q_base).cpu(), y_adv, ds.body[fr]),
        }

    @staticmethod
    @torch.no_grad()
    def ood_hallucination_falsifier(
        planner: GumbelPlanner,
        h: torch.Tensor,
        good_pads: torch.Tensor,
        ood_pads: torch.Tensor,
        *,
        hallucination_bias: float = 2.0,
        hallucination_noise_sd: float = 4.5,
        seed: int = 123,
    ) -> dict[str, float]:
        """Non-tautological adversarial falsifier: mutates a real rogue hallucinating neuron directly inside
        a cloned `planner.q_ens.ens` (activating along the OOD-vs-in-dist latent discriminant with positive
        optimistic mean bias + high inter-head disagreement) and evaluates through the ACTUAL production
        `planner.score_branches()` path! Proves deleting `- beta_ep * q_std` breaks rejection immediately."""
        dev = h.device
        if planner.q_ens is None:
            raise ValueError("ood_hallucination_falsifier requires a GumbelPlanner with EpistemicQEnsemble")

        # 1. Measure OOD-vs-in-dist feature direction on the actual world-model rolled latents
        s0 = _roll_init(planner.net, h.float())

        def roll_end(pa: torch.Tensor) -> torch.Tensor:
            s = s0
            for k in range(pa.shape[1]):
                s = _roll_step(planner.net, s, encode_pad(pa[:, k], planner.stick_n, planner.n_buttons).to(s.dtype))
            return s

        s_good = roll_end(good_pads)
        s_ood = roll_end(ood_pads)
        x_good = planner.q_ens.features(s_good, s0)  # [N, 2*ROLL]
        x_ood = planner.q_ens.features(s_ood, s0)  # [N, 2*ROLL]

        v_dir = F.normalize((x_ood - x_good).mean(dim=0), dim=-1)  # [2*ROLL]
        proj_g = x_good @ v_dir
        proj_o = x_ood @ v_dir
        margin = float((proj_o.mean() - proj_g.mean()).clamp(min=1e-3))
        thr = float(torch.quantile(proj_g, 0.90))

        # 2. Clone ONLY `q_ens` into a fresh `GumbelPlanner` & APPEND 1 dedicated rogue hallucinating neuron
        # to `q_ens.ens` (leaving all existing neurons 0..H-1 100% untouched!)
        q_ens_h = copy.deepcopy(planner.q_ens)
        k_heads = q_ens_h.k_heads
        gen = torch.Generator(device=dev).manual_seed(seed)
        pat = torch.randn(k_heads, device=dev, generator=gen)
        pat = (pat - pat.mean()) / pat.std().clamp(min=1e-6)  # exact mean 0, std 1 across K heads

        gain = 4.0 / max(margin, 0.1)
        act_ood_mean = float(F.silu(gain * (proj_o - thr)).mean().clamp(min=0.5))
        w1_extra = (gain * v_dir)[None, :, None].expand(k_heads, -1, 1).to(q_ens_h.ens.w1.dtype)
        b1_extra = torch.full((k_heads, 1, 1), -gain * thr, device=dev, dtype=q_ens_h.ens.b1.dtype)
        w2_extra = torch.zeros(k_heads, 1, 2, device=dev, dtype=q_ens_h.ens.w2.dtype)
        w2_extra[:, 0, 0] = ((hallucination_bias + hallucination_noise_sd * pat) / act_ood_mean).to(q_ens_h.ens.w2.dtype)
        q_ens_h.ens.w1 = nn.Parameter(torch.cat([q_ens_h.ens.w1.detach(), w1_extra], dim=-1))
        q_ens_h.ens.b1 = nn.Parameter(torch.cat([q_ens_h.ens.b1.detach(), b1_extra], dim=-1))
        q_ens_h.ens.w2 = nn.Parameter(torch.cat([q_ens_h.ens.w2.detach(), w2_extra], dim=1))
        q_ens_h.ens.hid_dim += 1
        planner_h = GumbelPlanner(
            planner.net,
            q_ens=q_ens_h,
            cfg=copy.deepcopy(planner.cfg),
            action_mask=planner.action_mask.clone(),
            value_fn=planner.value_fn,
        )
        planner_h.sync_fast_cache(dev, planner._fast_dtype or torch.float32)

        # 3. Execute the ACTUAL production `score_branches()` path under raw (beta_ep=0) vs pessimistic (beta_ep>0)!
        pair_pads = torch.stack([good_pads, ood_pads], dim=1)  # [N, 2, H, 1+NB]
        raw_q, _, raw_std = planner_h.score_branches(h, pair_pads, beta_ep=0.0, beta_dyn=0.0)
        pess_q, _, pess_std = planner_h.score_branches(
            h, pair_pads, beta_ep=planner.cfg.beta_ep, beta_dyn=planner.cfg.beta_dyn
        )

        return {
            "raw_reject_rate": round(float((raw_q[:, 0] > raw_q[:, 1]).float().mean()), 4),
            "pess_reject_rate": round(float((pess_q[:, 0] > pess_q[:, 1]).float().mean()), 4),
            "raw_ood_advantage": round(float((raw_q[:, 1] - raw_q[:, 0]).mean()), 4),
            "pess_good_advantage": round(float((pess_q[:, 0] - pess_q[:, 1]).mean()), 4),
            "good_std_mean": round(float(pess_std[:, 0].mean()), 4),
            "ood_std_mean": round(float(pess_std[:, 1].mean()), 4),
        }
