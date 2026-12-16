from __future__ import annotations

import copy
from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from couch.brain.nitrogen_s1 import (
    ACTION_DIM,
    ACTION_HORIZON,
    ADV_OPT,
    ConditionedNitroGenS1,
)


class FlowNoiseHead(nn.Module):
    """ReinFlow learnable per-step noise injection network sigma_theta'(h_k, t_k) -> (B, H, A).

    Converts deterministic K-step Flow Matching ODE into an exact K-step Gaussian Markov chain
    with exact analytical joint log-probability for clipped PPO/GRPO online RL, and is discarded
    at deployment for clean deterministic 62 Hz ODE execution.
    """

    def __init__(
        self,
        hidden_dim: int = 1024,
        action_dim: int = ACTION_DIM,
        sigma_min: float = 0.03,
        sigma_max: float = 0.20,
    ) -> None:
        super().__init__()
        self.sigma_min = float(sigma_min)
        self.sigma_max = float(sigma_max)
        self.time_emb = nn.Sequential(nn.Linear(1, 64), nn.SiLU(), nn.Linear(64, 64))
        self.net = nn.Sequential(
            nn.LayerNorm(hidden_dim + 64),
            nn.Linear(hidden_dim + 64, 256),
            nn.SiLU(),
            nn.Linear(256, action_dim),
        )
        # Initialize near moderate exploration std (~0.08)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, -0.8)

    def forward(self, dit_hidden: torch.Tensor, t_norm: torch.Tensor) -> torch.Tensor:
        """
        dit_hidden: (B, T_act, 1024)
        t_norm: (B,) in [0, 1]
        returns: sigma (B, T_act, 25) in [sigma_min, sigma_max]
        """
        b, t_act, _ = dit_hidden.shape
        te = self.time_emb(t_norm.float().view(b, 1)).unsqueeze(1).expand(b, t_act, -1)
        raw = self.net(torch.cat([dit_hidden.float(), te], dim=-1))
        return self.sigma_min + (self.sigma_max - self.sigma_min) * torch.sigmoid(raw)


def _gaussian_logprob_masked(
    x: torch.Tensor,
    mean: torch.Tensor,
    sigma: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Exact diagonal Gaussian log-density summed over active (masked) dimensions."""
    var = sigma.float().pow(2).clamp(min=1e-8)
    lp = -0.5 * ((x.float() - mean.float()).pow(2) / var + torch.log(2.0 * math.pi * var))
    return (lp * mask.float()).sum(dim=(1, 2))


@dataclass
class ReinFlowStepSample:
    chain: torch.Tensor  # (B, K+1, H, A) full denoising chain a_0..a_K
    log_prob: torch.Tensor  # (B,) exact joint log pi(a_0..a_K | o, g)
    entropy: torch.Tensor  # (B,) mean per-dim Gaussian entropy


@dataclass
class ReinFlowConfig:
    ode_steps: int = 4
    clip_eps: float = 0.20
    kl_beta: float = 0.08
    ent_beta: float = 0.005
    lr: float = 1.5e-5
    noise_lr: float = 5e-5
    ppo_epochs: int = 2
    minibatch_size: int = 32
    grad_clip: float = 1.0
    sigma_min: float = 0.03
    sigma_max: float = 0.20
    target_clip: float = 0.14
    target_approx_kl: float = 0.03


class ReinFlowPolicyOptimizer:
    """Exact Flow-SDE Online PPO/GRPO optimizer for ConditionedNitroGenS1 with RECAP prior KL anchor."""

    def __init__(
        self,
        s1_model: ConditionedNitroGenS1,
        cfg: ReinFlowConfig | None = None,
    ) -> None:
        self.s1 = s1_model
        self.cfg = cfg or ReinFlowConfig()
        self.device = s1_model.device_obj
        self.noise_head = FlowNoiseHead(
            hidden_dim=s1_model.d_model,
            action_dim=ACTION_DIM,
            sigma_min=self.cfg.sigma_min,
            sigma_max=self.cfg.sigma_max,
        ).to(self.device)
        # Frozen reference snapshot of trainable adapter params for KL trust-region regularization
        self.ref_params: dict[str, torch.Tensor] = {
            k: v.detach().clone()
            for k, v in self.s1.named_parameters()
            if v.requires_grad
        }
        self.opt = torch.optim.AdamW(
            [
                {"params": self.s1.trainable_parameters(), "lr": self.cfg.lr},
                {"params": list(self.noise_head.parameters()), "lr": self.cfg.noise_lr},
            ],
            weight_decay=1e-4,
        )

    def refresh_kl_anchor(self) -> None:
        self.ref_params = {
            k: v.detach().clone()
            for k, v in self.s1.named_parameters()
            if v.requires_grad
        }

    @torch.inference_mode()
    def sample_sde(
        self,
        vis_tokens: torch.Tensor,
        goal_emb: torch.Tensor,
        action_mask: torch.Tensor,
        vis_delta: torch.Tensor | None = None,
        prev_action: torch.Tensor | None = None,
        vis_hist: torch.Tensor | None = None,
    ) -> ReinFlowStepSample:
        """Roll out K-step stochastic Flow-SDE and return full chain a_0..a_K + exact log-prob."""
        b = vis_tokens.shape[0]
        k_steps = self.cfg.ode_steps
        dt = 1.0 / float(k_steps)
        device = vis_tokens.device
        mask3 = action_mask.view(b, 1, ACTION_DIM).expand(b, ACTION_HORIZON, ACTION_DIM).float()
        adv_t = torch.full((b,), ADV_OPT, device=device, dtype=torch.long)

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            vl_ctx = self.s1.build_vl_context(vis_tokens, goal_emb=goal_emb, adv_id=adv_t, vis_delta=vis_delta, prev_action=prev_action)
            cond_vec = self.s1.build_cond_vec(vis_tokens, goal_emb=goal_emb, adv_id=adv_t, vis_delta=vis_delta, prev_action=prev_action, vis_hist=vis_hist)

        a = torch.randn((b, ACTION_HORIZON, ACTION_DIM), device=device, dtype=torch.float32)
        chain = [a.clone()]
        logp = _gaussian_logprob_masked(a, torch.zeros_like(a), torch.ones_like(a), mask3)
        ent_acc = torch.zeros(b, device=device, dtype=torch.float32)

        for k in range(k_steps):
            t_val = k / float(k_steps)
            t_norm = torch.full((b,), t_val, device=device, dtype=torch.float32)
            t_disc = torch.full((b,), int(t_val * self.s1.base.num_timestep_buckets), device=device, dtype=torch.long)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                vel, hidden = self.s1.predict_velocity(a.to(torch.bfloat16), t_disc, vl_ctx, cond_vec=cond_vec, return_hidden=True)
            mean = a + dt * vel.float()
            sigma = self.noise_head(hidden.float(), t_norm)
            eps = torch.randn_like(a)
            a_next = mean + sigma * eps
            logp = logp + _gaussian_logprob_masked(a_next, mean, sigma, mask3)
            ent_acc = ent_acc + (0.5 * torch.log(2.0 * math.pi * math.e * sigma.pow(2)) * mask3).sum(dim=(1, 2)) / mask3.sum(dim=(1, 2)).clamp(min=1.0)
            a = a_next
            chain.append(a.clone())

        return ReinFlowStepSample(
            chain=torch.stack(chain, dim=1),
            log_prob=logp,
            entropy=ent_acc / float(k_steps),
        )

    def evaluate_chain_logprob(
        self,
        chain: torch.Tensor,
        vis_tokens: torch.Tensor,
        goal_emb: torch.Tensor,
        action_mask: torch.Tensor,
        vis_delta: torch.Tensor | None = None,
        prev_action: torch.Tensor | None = None,
        vis_hist: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact differentiable log pi(a_0..a_K | o, g) + entropy for PPO ratio computation."""
        b = chain.shape[0]
        k_steps = chain.shape[1] - 1
        dt = 1.0 / float(k_steps)
        device = chain.device
        mask3 = action_mask.view(b, 1, ACTION_DIM).expand(b, ACTION_HORIZON, ACTION_DIM).float()
        adv_t = torch.full((b,), ADV_OPT, device=device, dtype=torch.long)

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            vl_ctx = self.s1.build_vl_context(vis_tokens, goal_emb=goal_emb, adv_id=adv_t, vis_delta=vis_delta, prev_action=prev_action)
            cond_vec = self.s1.build_cond_vec(vis_tokens, goal_emb=goal_emb, adv_id=adv_t, vis_delta=vis_delta, prev_action=prev_action, vis_hist=vis_hist)

        a0 = chain[:, 0]
        logp = _gaussian_logprob_masked(a0, torch.zeros_like(a0), torch.ones_like(a0), mask3)
        ent_acc = torch.zeros(b, device=device, dtype=torch.float32)

        for k in range(k_steps):
            t_val = k / float(k_steps)
            t_norm = torch.full((b,), t_val, device=device, dtype=torch.float32)
            t_disc = torch.full((b,), int(t_val * self.s1.base.num_timestep_buckets), device=device, dtype=torch.long)
            a_k = chain[:, k]
            a_next = chain[:, k + 1]
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                vel, hidden = self.s1.predict_velocity(a_k.to(torch.bfloat16), t_disc, vl_ctx, cond_vec=cond_vec, return_hidden=True)
            mean = a_k + dt * vel.float()
            sigma = self.noise_head(hidden.float(), t_norm)
            logp = logp + _gaussian_logprob_masked(a_next, mean, sigma, mask3)
            ent_acc = ent_acc + (0.5 * torch.log(2.0 * math.pi * math.e * sigma.pow(2)) * mask3).sum(dim=(1, 2)) / mask3.sum(dim=(1, 2)).clamp(min=1.0)

        return logp, ent_acc / float(k_steps)

    def _prior_anchor_loss(self) -> torch.Tensor:
        loss = torch.zeros((), device=self.device, dtype=torch.float32)
        for k, p in self.s1.named_parameters():
            if p.requires_grad and k in self.ref_params:
                loss = loss + F.mse_loss(p.float(), self.ref_params[k].float(), reduction="sum")
        return loss

    def update(
        self,
        chains: torch.Tensor,
        old_logprobs: torch.Tensor,
        advantages: torch.Tensor,
        vis_tokens: torch.Tensor,
        goal_embs: torch.Tensor,
        action_masks: torch.Tensor,
        vis_deltas: torch.Tensor | None = None,
        prev_actions: torch.Tensor | None = None,
        vis_hists: torch.Tensor | None = None,
    ) -> dict[str, float]:
        """Run clipped ReinFlow PPO/GRPO epochs with KL/L2 trust-region anchor to RECAP prior."""
        n = int(chains.shape[0])
        if n == 0:
            return {"pg_loss": 0.0, "kl_anchor": 0.0, "entropy": 0.0, "clip_frac": 0.0}
        adv_norm = (advantages.float() - advantages.float().mean()) / advantages.float().std().clamp(min=1e-5)

        self.s1.train()
        self.s1.base.eval()
        self.noise_head.train()
        pg_losses, kl_losses, ents, clips = [], [], [], []
        early_stopped = False

        for _ in range(self.cfg.ppo_epochs):
            epoch_clips, epoch_kls = [], []
            perm = torch.randperm(n, device=self.device)
            for s in range(0, n, self.cfg.minibatch_size):
                idx = perm[s : s + self.cfg.minibatch_size]
                if len(idx) == 0:
                    continue
                new_lp, ent = self.evaluate_chain_logprob(
                    chains[idx],
                    vis_tokens[idx],
                    goal_embs[idx],
                    action_masks[idx],
                    vis_delta=None if vis_deltas is None else vis_deltas[idx],
                    prev_action=None if prev_actions is None else prev_actions[idx],
                    vis_hist=None if vis_hists is None else vis_hists[idx],
                )
                # Normalize log-ratio by active dims*K so PPO clip threshold is invariant to action dimensionality
                denom = (action_masks[idx].sum(dim=-1).clamp(min=1.0) * ACTION_HORIZON * self.cfg.ode_steps).float()
                log_ratio = ((new_lp - old_logprobs[idx].float()) / denom).clamp(-5.0, 5.0)
                ratio = torch.exp(log_ratio)
                a_mb = adv_norm[idx]
                surr1 = ratio * a_mb
                surr2 = torch.clamp(ratio, 1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps) * a_mb
                pg_loss = -torch.min(surr1, surr2).mean()
                kl_loss = self._prior_anchor_loss()
                ent_mean = ent.mean()
                loss = pg_loss + self.cfg.kl_beta * kl_loss - self.cfg.ent_beta * ent_mean

                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.s1.trainable_parameters() + list(self.noise_head.parameters()),
                    self.cfg.grad_clip,
                )
                self.opt.step()

                c_val = float(((ratio - 1.0).abs() > self.cfg.clip_eps).float().mean().item())
                approx_kl = float(((ratio - 1.0) - log_ratio).mean().item())
                pg_losses.append(float(pg_loss.item()))
                kl_losses.append(float(kl_loss.item()))
                ents.append(float(ent_mean.item()))
                clips.append(c_val)
                epoch_clips.append(c_val)
                epoch_kls.append(approx_kl)
                if approx_kl > self.cfg.target_approx_kl:
                    early_stopped = True
                    break
            if early_stopped or (epoch_clips and float(np.mean(epoch_clips)) > self.cfg.target_clip):
                early_stopped = True
                break

        self.s1.eval()
        self.noise_head.eval()
        return {
            "pg_loss": float(np.mean(pg_losses)) if pg_losses else 0.0,
            "kl_anchor": float(np.mean(kl_losses)) if kl_losses else 0.0,
            "entropy": float(np.mean(ents)) if ents else 0.0,
            "clip_frac": float(np.mean(clips)) if clips else 0.0,
            "early_stopped": 1.0 if early_stopped else 0.0,
        }

    def imagine_frontier_update(
        self,
        ens_wm: nn.Module,
        vnet: nn.Module,
        vis_tokens: torch.Tensor,
        vis_hists: torch.Tensor,
        goal_embs: torch.Tensor,
        action_masks: torch.Tensor,
        *,
        vis_deltas: torch.Tensor | None = None,
        prev_actions: torch.Tensor | None = None,
        lcb_beta: float = 1.5,
        group_size: int = 4,
    ) -> dict[str, float]:
        """Timescale-3 Within-State Group-Relative (GRPO) offline imagination inside V-JEPA 2 Ensemble WM (H3/H4 strict).

        Samples G candidate Flow-SDE actions per remembered frontier state s_i so state-baseline uncertainty
        cancels out exactly and only genuinely superior actions at the SAME state receive positive advantage.
        """
        n_states = int(vis_tokens.shape[0])
        g = max(2, int(group_size))
        if n_states < 2:
            return {"imag_pg_loss": 0.0, "imag_ep_std": 0.0, "imag_group_std": 0.0, "imag_clip_frac": 0.0}
        ens_wm.eval()
        vnet.eval()

        vt_rep = vis_tokens.repeat_interleave(g, dim=0)
        vh_rep = vis_hists.repeat_interleave(g, dim=0)
        ge_rep = goal_embs.repeat_interleave(g, dim=0)
        am_rep = action_masks.repeat_interleave(g, dim=0)
        vd_rep = None if vis_deltas is None else vis_deltas.repeat_interleave(g, dim=0)
        pa_rep = None if prev_actions is None else prev_actions.repeat_interleave(g, dim=0)

        sample = self.sample_sde(
            vt_rep,
            ge_rep,
            am_rep,
            vis_delta=vd_rep,
            prev_action=pa_rep,
            vis_hist=vh_rep,
        )
        with torch.inference_mode():
            v_cur = vnet.expected_value(vh_rep.float(), ge_rep.float())
            pred_nv, ep_std, pred_adv = ens_wm.predict_with_uncertainty(
                vh_rep.float(), sample.chain[:, -1].float(), ge_rep.float()
            )
            next_hist = torch.cat([vh_rep[:, 1:].float(), pred_nv.unsqueeze(1)], dim=1)
            v_next = vnet.expected_value(next_hist, ge_rep.float())
            raw_score = ((v_next - v_cur) + 0.35 * pred_adv - float(lcb_beta) * ep_std).view(n_states, g)
            grp_mean = raw_score.mean(dim=1, keepdim=True)
            grp_std = raw_score.std(dim=1, keepdim=True)
            mean_grp_std = float(grp_std.mean().item())
            if mean_grp_std < 0.01:
                return {
                    "imag_pg_loss": 0.0,
                    "imag_ep_std": float(ep_std.mean().item()),
                    "imag_group_std": mean_grp_std,
                    "imag_clip_frac": 0.0,
                    "imag_skipped": 1.0,
                }
            # Within-state GRPO advantage: cancels state-baseline V(s) and ep_std(s) cleanly!
            imag_adv = ((raw_score - grp_mean) / (grp_std + 0.05)).reshape(n_states * g)

        saved_epochs = self.cfg.ppo_epochs
        saved_kl_beta = self.cfg.kl_beta
        saved_clip = self.cfg.target_clip
        try:
            self.cfg.ppo_epochs = 1
            self.cfg.kl_beta = max(self.cfg.kl_beta, 0.20)
            self.cfg.target_clip = min(self.cfg.target_clip, 0.08)
            st = self.update(
                sample.chain,
                sample.log_prob,
                imag_adv,
                vt_rep,
                ge_rep,
                am_rep,
                vis_deltas=vd_rep,
                prev_actions=pa_rep,
                vis_hists=vh_rep,
            )
        finally:
            self.cfg.ppo_epochs = saved_epochs
            self.cfg.kl_beta = saved_kl_beta
            self.cfg.target_clip = saved_clip
        return {
            "imag_pg_loss": st["pg_loss"],
            "imag_ep_std": float(ep_std.mean().item()),
            "imag_group_std": mean_grp_std,
            "imag_adv_mean": float(raw_score.mean().item()),
            "imag_clip_frac": st["clip_frac"],
        }
