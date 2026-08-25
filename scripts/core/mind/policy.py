"""Learn actions and values from trajectories imagined by the world model.

The factored actor optimizes lambda-returns with normalized advantages,
per-head exploration safeguards, optional outcome-gated clone terms, and
an imagination-only RND bonus. A slow critic and persistent return
statistics stabilize continual learning.
"""

from __future__ import annotations

import copy
import math

import torch
from torch import nn
from torch.nn import functional as F

from mind.obs import ACTION_DIM, POLICY_HEAD_NAMES, POLICY_HEAD_SIZES
from mind.worldmodel import TWOHOT_BINS, TwoHot

_UNIMIX = 0.01              # probability floor per category (DreamerV3)
_MASK_LOGIT = -1e9          # kills a category before sampling AND entropy
_RETURN_EMA_RATE = 0.01     # percentile tracker rate
_CRITIC_BINS = TWOHOT_BINS  # the critic speaks the reward head's scale

_OFFSETS = tuple(sum(POLICY_HEAD_SIZES[:i])
                 for i in range(len(POLICY_HEAD_SIZES)))
_HEAD_SLICES = tuple(slice(off, off + size)
                     for off, size in zip(_OFFSETS, POLICY_HEAD_SIZES))
#: 1/log(size): every head's entropy is worth the same to the bonus.
_ENTROPY_NORM = tuple(1.0 / math.log(size) for size in POLICY_HEAD_SIZES)


def lambda_returns(reward: torch.Tensor, discount: torch.Tensor,
                   value: torch.Tensor, lam: float) -> torch.Tensor:
    """TD-lambda returns over an imagined trajectory.

    reward, discount: [H, N]; value: [H+1, N]. R_H = value_H (bootstrap);
    R_t = reward_t + discount_t * ((1-lam) * value_{t+1} + lam * R_{t+1}).
    Returns [H, N]; the bootstrap row is the caller's own value input.
    """

    horizon = reward.shape[0]
    if value.shape[0] != horizon + 1:
        raise ValueError("value must cover H+1 states")
    nxt = value[-1]
    out: list[torch.Tensor] = []
    for t in range(horizon - 1, -1, -1):
        nxt = reward[t] + discount[t] * (
            (1.0 - lam) * value[t + 1] + lam * nxt)
        out.append(nxt)
    out.reverse()
    return torch.stack(out)


def _mlp(in_dim: int, units: int, out_dim: int) -> nn.Sequential:
    """2x(Linear, LayerNorm, SiLU) trunk with a ZERO-INIT output layer:
    the untrained actor is exactly uniform and the untrained value is
    exactly 0, so the first gradients are baseline-quiet."""

    head = nn.Linear(units, out_dim)
    nn.init.zeros_(head.weight)
    nn.init.zeros_(head.bias)
    return nn.Sequential(
        nn.Linear(in_dim, units), nn.LayerNorm(units), nn.SiLU(),
        nn.Linear(units, units), nn.LayerNorm(units), nn.SiLU(),
        head)


def _field(traj: dict, *names: str) -> torch.Tensor:
    """Return the first available trajectory-field alias."""

    for name in names:
        if name in traj:
            return traj[name]
    raise KeyError(f"imagined trajectory is missing all of {names}")


def _hn(x: torch.Tensor) -> torch.Tensor:
    """Normalize an imagined per-step scalar to [H, N] float, detached."""

    x = x.detach().float()
    if x.dim() >= 3 and x.shape[-1] == 1:
        x = x.squeeze(-1)
    return x


class ActorCritic(nn.Module):
    """Actor over the five policy heads + twohot critic (+ slow critic)."""

    def __init__(self, cfg, feat_dim: int) -> None:
        super().__init__()
        self._cfg = cfg
        self.actor = _mlp(int(feat_dim), int(cfg.wm_units), ACTION_DIM)
        self.critic = _mlp(int(feat_dim), int(cfg.wm_units), _CRITIC_BINS)
        self.slow_critic = copy.deepcopy(self.critic)
        for param in self.slow_critic.parameters():
            param.requires_grad_(False)
        # Raw-space codec: encode() symlogs inside, decode() symexps back
        # (mind.worldmodel.TwoHot), shared with the reward head.
        self._twohot = TwoHot()
        # Return-range statistics persist through the module state dict.
        self.register_buffer("_ret_low", torch.zeros(()))
        self.register_buffer("_ret_high", torch.zeros(()))
        self.register_buffer("_ret_inited", torch.zeros(()))

    # ---- distributions --------------------------------------------------
    def _head_logits(self, feats: torch.Tensor, temp: float) -> list:
        """Per-head logits after temperature, 1% unimix, and the C mask.

        The mask follows unimix so category zero receives all probability and
        the masked head contributes no sampling variation or entropy."""

        raw = self.actor(feats)
        heads = []
        for name, sl in zip(POLICY_HEAD_NAMES, _HEAD_SLICES):
            logits = raw[..., sl] / float(temp)
            probs = torch.softmax(logits, dim=-1)
            probs = (1.0 - _UNIMIX) * probs + _UNIMIX / probs.shape[-1]
            logits = torch.log(probs)
            if name == "C" and not self._cfg.mind_allow_c:
                mask = torch.zeros_like(logits)
                mask[..., 1:] = _MASK_LOGIT
                logits = logits + mask
            heads.append(logits)
        return heads

    # ---- acting -----------------------------------------------------------
    def act(self, feats: torch.Tensor, rng=None, temp: float = 1.0):
        """Sample one action per row.

        `rng` is accepted for the duck type but sampling uses torch's
        global generator, which the caller seeds.
        Returns (indices [..., 5] long, onehot [..., 36] float32,
        per-head entropy dict) for all five heads.
        """

        del rng
        with torch.no_grad():
            heads = self._head_logits(feats, temp)
            indices, onehots, entropy = [], [], {}
            for name, size, logits in zip(POLICY_HEAD_NAMES,
                                          POLICY_HEAD_SIZES, heads):
                if not torch.isfinite(logits).all():
                    # Fall back to a uniform distribution and expose the fault
                    # count instead of terminating the live run.
                    self.act_nan_count = getattr(
                        self, "act_nan_count", 0) + 1
                    logits = torch.zeros_like(logits)
                dist = torch.distributions.Categorical(logits=logits)
                idx = dist.sample()
                indices.append(idx)
                onehots.append(F.one_hot(idx, num_classes=size).to(
                    torch.float32))
                entropy[name] = dist.entropy()
        return (torch.stack(indices, dim=-1).to(torch.long),
                torch.cat(onehots, dim=-1), entropy)

    def _actor_fn(self, feats: torch.Tensor):
        """The imagination policy: sample at temp 1, return the 36-onehot.

        Matches worldmodel.imagine's contract: actor_fn(feats) ->
        (action onehot [N, 36], extras); the extras are discarded there.
        """

        _, onehot, _ = self.act(feats, None, 1.0)
        return onehot, None

    def policy_probs(self, feats: torch.Tensor, temp: float = 1.0) -> dict:
        """Return the post-unimix, post-mask probabilities used for acting."""

        with torch.no_grad():
            heads = self._head_logits(feats, temp)
            return {name: torch.softmax(logits, dim=-1)
                    for name, logits in zip(POLICY_HEAD_NAMES, heads)}

    # ---- values ------------------------------------------------------------
    def value(self, feats: torch.Tensor) -> torch.Tensor:
        """Decoded (raw-scale) value of the ONLINE critic; no grad."""

        with torch.no_grad():
            return self._twohot.decode(self.critic(feats))

    # ---- normalizer / slow critic ------------------------------------------
    @torch.no_grad()
    def _update_return_scale(self, returns: torch.Tensor) -> torch.Tensor:
        """EMA (rate 0.01) of the return percentiles; scale = max(1, hi-lo).

        The floor of one prevents constant-return batches from being amplified.
        """

        flat = returns.detach().float().flatten()
        low = torch.quantile(flat, self._cfg.ac_return_pct_low / 100.0)
        high = torch.quantile(flat, self._cfg.ac_return_pct_high / 100.0)
        if not bool(self._ret_inited):
            self._ret_low.copy_(low)
            self._ret_high.copy_(high)
            self._ret_inited.fill_(1.0)
        else:
            self._ret_low.lerp_(low, _RETURN_EMA_RATE)
            self._ret_high.lerp_(high, _RETURN_EMA_RATE)
        return torch.clamp(self._ret_high - self._ret_low, min=1.0)

    @torch.no_grad()
    def _update_slow_critic(self) -> None:
        """Polyak: slow <- (1-rate)*slow + rate*online, every train step."""

        rate = float(self._cfg.ac_slow_rate)
        for slow, online in zip(self.slow_critic.parameters(),
                                self.critic.parameters()):
            slow.lerp_(online, rate)

    # ---- learning -------------------------------------------------------------
    def train_step(self, wm, start_states, opt_actor, opt_critic,
                   cfg=None, bc=None) -> dict:
        """One imagination rollout -> one actor update + one critic update.

        `cfg` defaults to the constructor's config.

        `bc` holds optional clone terms folded into THIS actor loss so
        one clip and one Adam step govern every objective: a dict or a
        list of dicts, each {"feats" [N,F] detached, "actions" long
        [N,5], "heads" (indices actually chosen), "weight" float,
        "name" (metric prefix, default "bc"), "row_weight" (optional
        [N] float tensor: per-row importance, weighted-mean normalized)}.
        Heads the demonstrator did not choose are never cloned.
        """

        cfg = self._cfg if cfg is None else cfg
        traj = wm.imagine(self._actor_fn, start_states, cfg.wm_horizon)
        # REINFORCE needs no gradient through the dynamics: detach the
        # trajectory so only actor/critic parameters receive gradients.
        feats = traj["feats"].detach()                     # [H+1, N, F]
        action = traj["action"].detach()                   # [H, N, 36]
        reward_pred = _hn(_field(traj, "reward", "reward_pred"))
        cont = _hn(_field(traj, "cont", "cont_pred"))
        novelty = _hn(_field(traj, "novelty", "disagreement"))

        # Curiosity contributes only to imagined returns.
        reward = reward_pred + cfg.expl_beta * novelty
        discount = cfg.gamma * cont

        with torch.no_grad():
            value_all = self._twohot.decode(self.critic(feats))  # [H+1, N]
        returns = lambda_returns(reward, discount, value_all, cfg.ac_lambda)

        # DreamerV3 trajectory weights: w_0 = 1, w_t = prod_{k<t} disc_k;
        # an imagined death stops paying for what follows it.
        weight = torch.cumprod(
            torch.cat([torch.ones_like(discount[:1]), discount[:-1]], 0),
            dim=0).detach()

        scale = self._update_return_scale(returns)
        baseline = value_all[:-1]
        advantage = ((returns - baseline) / scale).detach()

        # ---- actor: REINFORCE over the five heads ----------------------
        head_logits = self._head_logits(feats[:-1], 1.0)
        logp = torch.zeros_like(advantage)
        entropy_sum = torch.zeros_like(advantage)
        anchor_sum = torch.zeros_like(advantage)
        entropy_by_head: dict[str, torch.Tensor] = {}
        for name, sl, norm, logits in zip(POLICY_HEAD_NAMES, _HEAD_SLICES,
                                          _ENTROPY_NORM, head_logits):
            dist = torch.distributions.Categorical(logits=logits)
            taken = action[..., sl].argmax(-1)
            logp = logp + dist.log_prob(taken)
            entropy = dist.entropy()
            entropy_sum = entropy_sum + norm * entropy
            entropy_by_head[name] = entropy.detach()
            # Clamp reverse KL because it is unbounded when policy support
            # vanishes. Skip a deliberately masked head entirely.
            if not (name == "C" and not cfg.mind_allow_c):
                kl = -logits.mean(-1) - math.log(logits.shape[-1])
                anchor_sum = anchor_sum + norm * kl.clamp(
                    max=cfg.ac_kl_clip)
        actor_loss = (-(weight * advantage * logp).mean()
                      - cfg.ac_entropy * (weight * entropy_sum).mean()
                      + cfg.ac_kl_anchor * (weight * anchor_sum).mean())

        # Fold optional cloning terms into the actor loss.
        bc_metrics: dict = {}
        for term in (bc if isinstance(bc, (list, tuple)) else [bc]):
            if term is None or float(term.get("weight", 0.0)) <= 0.0 \
                    or term["feats"].shape[0] == 0:
                continue
            name = str(term.get("name", "bc"))
            bc_logits = self.actor(term["feats"])
            bc_actions = term["actions"]
            per_row = 0.0
            for head in term.get("heads", range(len(POLICY_HEAD_SIZES))):
                per_row = per_row + F.cross_entropy(
                    bc_logits[:, _HEAD_SLICES[head]], bc_actions[:, head],
                    reduction="none")
            row_w = term.get("row_weight")
            bc_loss = (per_row.mean() if row_w is None
                       else (row_w * per_row).sum()
                       / row_w.sum().clamp(min=1e-6))
            actor_loss = actor_loss + float(term["weight"]) * bc_loss
            bc_metrics.update({
                f"{name}_loss": float(bc_loss.detach()),
                f"{name}_rows": int(bc_actions.shape[0]),
                f"{name}_weight_now": float(term["weight"]),
                f"{name}_agreement": float(
                    (bc_logits[:, _HEAD_SLICES[0]].argmax(-1)
                     == bc_actions[:, 0]).float().mean()),
            })

        opt_actor.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), cfg.ac_clip)
        opt_actor.step()

        # ---- critic: twohot CE to sg(returns) + slow regularizer -------
        critic_logits = self.critic(feats[:-1])
        log_pred = F.log_softmax(critic_logits, dim=-1)
        target = self._twohot.encode(returns.detach())
        ce_returns = -(target * log_pred).sum(-1)
        with torch.no_grad():
            slow_probs = torch.softmax(self.slow_critic(feats[:-1]), dim=-1)
        ce_slow = -(slow_probs * log_pred).sum(-1)
        critic_loss = (weight * (ce_returns + 1.0 * ce_slow)).mean()
        opt_critic.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), cfg.ac_clip)
        opt_critic.step()
        self._update_slow_critic()

        metrics = {f"entropy_{name}": float(entropy.mean())
                   for name, entropy in entropy_by_head.items()}
        metrics.update(
            return_mean=float(returns.mean()),
            value_mean=float(baseline.mean()),
            return_scale=float(scale),
            actor_loss=float(actor_loss.detach()),
            critic_loss=float(critic_loss.detach()),
            kl_anchor=float(anchor_sum.mean()),
            novelty_mean=float(novelty.mean()),
            novelty_max=float(novelty.max()),
            # Report the horizon implied by gamma and learned continuation.
            cont_mean=float(cont.mean()),
            horizon_decisions=float(
                1.0 / max(1e-6, 1.0 - float(discount.mean()))))
        metrics.update(bc_metrics)
        return metrics


__all__ = ["ActorCritic", "lambda_returns"]
