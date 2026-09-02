"""Recurrent PPO over the body, for a vectorized fleet.

Boring on purpose: clipped objective, GAE, entropy bonus, truncated BPTT
over full rollouts, minibatches of whole env sequences, running return
normalization. The practice loop fills a Rollout; this file updates.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from agent.body import Body


@dataclass
class PPOConfig:
    # Live clip fractions of ~0.44 (healthy: 0.1-0.2) came from 512-sample
    # rollouts cut into 128-sample minibatches at 2.5e-4: the policy churned
    # instead of sharpening. Larger rollouts, larger minibatches, smaller lr.
    lr: float = 1.5e-4
    clip: float = 0.2
    epochs: int = 3
    minibatches: int = 2
    gamma: float = 0.99
    lam: float = 0.95
    ent_coef: float = 0.004   # five factored heads: their entropies add, so this is ~0.02 per single-head Atari convention
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    rollout_len: int = 128
    norm_returns: bool = True
    # entropy controller: the coefficient rises when policy entropy falls
    # below the band and decays when it rises above it (max entropy of the
    # five heads is ~6.9). A collapsed policy cannot explore; a uniform one
    # cannot act. Live: 0.01 sat at ~6.0 forever, 0.004 collapsed to 0.12.
    ent_target_low: float = 2.5
    ent_target_high: float = 4.5
    ent_coef_min: float = 0.001
    ent_coef_max: float = 0.05
    bc_coef: float = 0.5      # weight of the self-imitation term on replayed demonstration steps


class Rollout:
    """Fixed-size (T, N) storage on the training device."""

    def __init__(self, T: int, N: int, percept_shape: tuple[int, ...], gru_dim: int, device,
                 n_heads: int = 5, onehot_dim: int = 36, percept_dtype=torch.uint8) -> None:
        """percept_shape/dtype come from the body (raw frames for the CNN body,
        frozen features for a pretrained one)."""
        self.T, self.N = int(T), int(N)
        self.device = device
        self.obs = torch.zeros(T, N, *percept_shape, dtype=percept_dtype, device=device)
        self.prev_onehot = torch.zeros(T, N, int(onehot_dim), device=device)
        self.skill = torch.zeros(T, N, dtype=torch.long, device=device)
        self.first = torch.zeros(T, N, device=device)   # 1: reset hidden before t
        self.done = torch.zeros(T, N, device=device)    # 1: episode ended after t
        self.actions = torch.zeros(T, N, int(n_heads), dtype=torch.long, device=device)
        self.logp = torch.zeros(T, N, device=device)
        self.value = torch.zeros(T, N, device=device)
        self.reward = torch.zeros(T, N, device=device)
        self.valid = torch.ones(T, N, device=device)    # 0: an approach step (another skill drove; no learning)
        self.demo = torch.zeros(T, N, device=device)    # 1: a replayed self-demonstration step (imitated, not on-policy)
        self.unimix = 0.01
        self.h0 = torch.zeros(1, N, gru_dim, device=device)
        self.t = 0

    def add(self, obs, prev_onehot, skill, first, actions, logp, value, valid=None, demo=None) -> None:
        t = self.t
        self.obs[t] = obs
        self.valid[t] = 1.0 if valid is None else torch.as_tensor(valid, dtype=torch.float32, device=self.device)
        self.demo[t] = 0.0 if demo is None else torch.as_tensor(demo, dtype=torch.float32, device=self.device)
        self.prev_onehot[t] = prev_onehot
        self.skill[t] = skill
        self.first[t] = first
        self.actions[t] = actions
        self.logp[t] = logp
        self.value[t] = value
        self.t += 1

    def set_outcome(self, reward, done) -> None:
        t = self.t - 1
        self.reward[t] = torch.as_tensor(reward, dtype=torch.float32, device=self.device)
        self.done[t] = torch.as_tensor(done, dtype=torch.float32, device=self.device)

    @property
    def full(self) -> bool:
        return self.t >= self.T

    def reset(self, h0: torch.Tensor, unimix: float = 0.01) -> None:
        self.unimix = float(unimix)
        self.valid.fill_(1.0)
        self.demo.fill_(0.0)
        self.t = 0
        self.h0.copy_(h0)


class ReturnNormalizer:
    """Scale rewards by the running std of discounted returns (per env)."""

    def __init__(self, N: int, gamma: float, eps: float = 1e-8) -> None:
        self.ret = np.zeros(N)
        self.gamma = gamma
        self.eps = eps
        self.mean = 0.0
        self.var = 1.0
        self.count = 1e-4

    def __call__(self, reward: np.ndarray, done: np.ndarray) -> np.ndarray:
        self.ret = self.ret * self.gamma + reward
        b_mean, b_var, b_n = self.ret.mean(), self.ret.var(), len(self.ret)
        delta = b_mean - self.mean
        tot = self.count + b_n
        self.mean += delta * b_n / tot
        m_a = self.var * self.count
        m_b = b_var * b_n
        self.var = (m_a + m_b + delta ** 2 * self.count * b_n / tot) / tot
        self.count = tot
        self.ret[done.astype(bool)] = 0.0
        return np.clip(reward / (np.sqrt(self.var) + self.eps), -10.0, 10.0)


class PPO:
    def __init__(self, body: Body, cfg: PPOConfig, device) -> None:
        self.body = body
        self.cfg = cfg
        self.device = device
        self.opt = torch.optim.Adam(body.parameters(), lr=cfg.lr, eps=1e-5)
        self.updates = 0
        self.ent_coef = float(cfg.ent_coef)

    @torch.no_grad()
    def _gae(self, ro: Rollout, last_value: torch.Tensor):
        T = ro.T
        adv = torch.zeros(T, ro.N, device=self.device)
        lastgaelam = torch.zeros(ro.N, device=self.device)
        for t in reversed(range(T)):
            nv = last_value if t == T - 1 else ro.value[t + 1]
            nonterminal = 1.0 - ro.done[t]
            if t < T - 1:
                nonterminal = nonterminal * ro.valid[t + 1]     # the next step was not ours: nothing to bootstrap from
            delta = ro.reward[t] + self.cfg.gamma * nv * nonterminal - ro.value[t]
            lastgaelam = (delta + self.cfg.gamma * self.cfg.lam * nonterminal * lastgaelam) * ro.valid[t]
            adv[t] = lastgaelam
        return adv, adv + ro.value

    def update(self, ro: Rollout, last_value: torch.Tensor) -> dict:
        cfg = self.cfg
        adv, ret = self._gae(ro, last_value)
        N = ro.N
        mb = max(1, min(cfg.minibatches, N))
        env_idx = np.arange(N)
        stats = {"pg": 0.0, "vf": 0.0, "ent": 0.0, "kl": 0.0, "clipfrac": 0.0}
        n_mb = 0
        for _ in range(cfg.epochs):
            np.random.shuffle(env_idx)
            for chunk in np.array_split(env_idx, mb):
                idx = torch.as_tensor(chunk, device=self.device)
                logp, ent, v = self.body.evaluate(
                    ro.obs[:, idx], ro.prev_onehot[:, idx], ro.skill[:, idx],
                    ro.first[:, idx], ro.h0[:, idx], ro.actions[:, idx], unimix=ro.unimix)
                w = ro.valid[:, idx]
                wsum = w.sum().clamp_min(1.0)
                a = adv[:, idx]
                a_mean = (a * w).sum() / wsum
                a_std = torch.sqrt(((a - a_mean) ** 2 * w).sum() / wsum)
                a = (a - a_mean) / (a_std + 1e-8)
                ratio = torch.exp(logp - ro.logp[:, idx])
                pg = -(torch.min(ratio * a, torch.clamp(ratio, 1 - cfg.clip, 1 + cfg.clip) * a) * w).sum() / wsum
                vf = 0.5 * (((v - ret[:, idx]) ** 2) * w).sum() / wsum
                ent_m = (ent * w).sum() / wsum
                loss = pg + cfg.vf_coef * vf - self.ent_coef * ent_m
                d = ro.demo[:, idx]
                dsum = d.sum()
                if float(dsum) > 0:
                    bc = -(logp * d).sum() / dsum          # imitate the agent's own successful babble
                    loss = loss + cfg.bc_coef * bc
                    stats["bc"] = stats.get("bc", 0.0) + bc.item()
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.body.parameters(), cfg.max_grad_norm)
                self.opt.step()
                with torch.no_grad():
                    stats["pg"] += pg.item()
                    stats["vf"] += vf.item()
                    stats["ent"] += ent_m.item()
                    stats["kl"] += (((ro.logp[:, idx] - logp) * w).sum() / wsum).item()
                    stats["clipfrac"] += ((((ratio - 1).abs() > cfg.clip).float() * w).sum() / wsum).item()
                n_mb += 1
        self.updates += 1
        out = {k: v / max(1, n_mb) for k, v in stats.items()}
        # entropy controller: multiplicative steps, bounded
        if out["ent"] < cfg.ent_target_low:
            self.ent_coef = min(cfg.ent_coef_max, self.ent_coef * 1.1)
        elif out["ent"] > cfg.ent_target_high:
            self.ent_coef = max(cfg.ent_coef_min, self.ent_coef * 0.95)
        out["ent_coef"] = self.ent_coef
        return out | {"updates": self.updates}


__all__ = ["PPO", "PPOConfig", "Rollout", "ReturnNormalizer"]
