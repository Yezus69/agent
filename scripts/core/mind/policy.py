"""The imagination actor-critic: choices and values learned INSIDE the
world model (design section 8; DreamerV3-style, cfg ac_*).

The policy never trains on real frames: the world model imagines
cfg.wm_horizon steps under the current actor, and REINFORCE over five
independent categorical heads (stick 25, A 2, B 2, Z 2, C 5 - Start does
not exist in this action space at all, L-18) moves the actor toward
imagined lambda-returns. The laws that shaped this file:

* L-21 (paid for by the arm whose cloning amplified silence): advantages
  are CENTERED by the critic's value and divided by a 5th/95th-percentile
  RANGE with a hard floor of 1 - never std-normalized. A batch of
  near-identical returns therefore produces a near-zero policy gradient
  instead of noise amplified to unit size. The replay feeding imagination
  contains only the policy's own executed actions (scaffolding never
  enters the gradient).
* L-25/L-49 (the economy): curiosity - the world model's NORMALIZED RND
  novelty times cfg.expl_beta - is added to the reward HERE, inside
  imagination, and nowhere else. It never touches the environment reward
  or the replay buffer, so it is not a farmable currency. (The old
  ensemble-disagreement channel measured 4.4e-05 against a 0.002 step
  cost and could not recover: four heads trained on identical inputs,
  targets and loss are one head. L-66.)
* L-77 (2026-08-21, measured on run7): AN ENTROPY BONUS CANNOT HOLD A
  BUTTON OPEN, BECAUSE ITS GRADIENT VANISHES EXACTLY WHERE IT IS
  NEEDED. Over an hour B fell to 0.065 nats and Z to 0.138 against a
  hard unimix floor of 0.0315 -- B is the GRAB the first star's boss
  requires. The clone was not the cause (L-60 masked it; Z sat at
  maximum entropy at minute 7 before RL pulled it down): plain RL
  learns those buttons do not pay on the castle grounds, which is
  locally correct and globally fatal. dH/dq ~ -ln q while
  d KL(uniform||pi)/dq ~ -1/(n q): at q = 0.008 the anchor pushes ~13x
  harder than entropy and the ratio GROWS as q -> 0, which is the
  property L-21 already paid for ("an entropy bonus's gradient vanishes
  exactly at saturation; KL never does"). The reference is the frozen
  INIT, and this actor's init IS uniform (zero-init head + unimix), so
  the anchor needs no snapshot. Clamped per sample, per L-21's other
  half.
* L-67 (2026-08-21): the entropy bonus is PER HEAD, normalized by
  log(head_size), so a 2-way button head feels the same restoring force
  as the 25-way stick. Summed raw, the stick's ~3.2 nats own the term
  and a collapsed A/B/Z head contributes nothing to the gradient: B and
  Z were measured pinned within 18% of the hard unimix floor, single
  argmax on 100% of states, with the entropy gradient's restoring force
  at 1.68e-06 against a behavior-clone's 5.97e-04.
* L-60: the teacher's clone is an OPTIONAL TERM OF THIS ACTOR LOSS, not
  a second Adam step. Run separately it carried a gradient norm 33x the
  RL gradient's and near-orthogonal to it - the clone was the policy and
  RL was the noise.
* L-18: the C head is forced to category 0 (additive -1e9 mask applied
  before sampling AND before entropy) unless cfg.mind_allow_c; a masked
  head contributes ~zero entropy and ~zero gradient.
* L-30: per-head entropies are instruments in their own columns. act()
  and train_step() both report all five heads every call, so a collapsed
  or frozen head is visible the tick it happens.

The slow critic (polyak, cfg.ac_slow_rate) regularizes the online
critic's twohot distribution - value stability without target-network
staleness. The return normalizer's percentiles persist as state_dict
buffers because continual learning must not reset its own normalizer
(a reset would re-amplify whatever the first post-resume batch says).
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
_RETURN_EMA_RATE = 0.01     # percentile tracker rate (pinned)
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
    """First present key wins (worldmodel.imagine says reward/cont; the
    design-6 text says reward_pred/cont_pred - accept both spellings)."""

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
        # Return-range percentiles are agent state: they survive
        # checkpoints via state_dict (continual learning, design 8).
        self.register_buffer("_ret_low", torch.zeros(()))
        self.register_buffer("_ret_high", torch.zeros(()))
        self.register_buffer("_ret_inited", torch.zeros(()))

    # ---- distributions --------------------------------------------------
    def _head_logits(self, feats: torch.Tensor, temp: float) -> list:
        """Per-head logits after temperature, 1% unimix, and the C mask.

        The mask lands AFTER unimix so the masked head's category 0 holds
        probability ~1 exactly: sampling is forced to 0 and entropy is ~0
        (pinned: mask before sampling AND before entropy)."""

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
        global generator - the caller seeds torch (determinism rule).
        Returns (indices [..., 5] long, onehot [..., 36] float32,
        per-head entropy dict) - all five heads, every call (L-30).
        """

        del rng
        with torch.no_grad():
            heads = self._head_logits(feats, temp)
            indices, onehots, entropy = [], [], {}
            for name, size, logits in zip(POLICY_HEAD_NAMES,
                                          POLICY_HEAD_SIZES, heads):
                if not torch.isfinite(logits).all():
                    # A transient MPS fault must not kill a live run
                    # (run9-smoke1 died exactly here); the fallback is
                    # uniform and the COUNTER is the instrument — a
                    # counter that climbs continuously means the
                    # weights themselves are poisoned, and the fleet's
                    # operator stops the run instead of the crash
                    # doing it blind (L-30).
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
        """Instrument (L-30): per-head ACTING probabilities (post unimix
        and mask) - what the sampler actually draws from."""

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

        The floor of 1 is the L-21 guarantee: a silent batch (constant
        returns) divides by 1 and stays silent instead of being amplified.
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

        `cfg` defaults to the constructor's config (the design-8 signature
        omits it; the pinned one passes it - both call shapes work).

        `bc` is the teacher's optional clone term, folded into THIS
        actor loss so one clip and one Adam step govern both objectives
        (L-60): {"feats" [N,F] detached, "actions" long [N,5],
        "heads" (indices the teacher actually chose), "weight" float}.
        Heads the teacher did not choose are never cloned - a row is
        tagged 'taught' because its STICK was overridden, and cloning
        the harness-forced Z head off such a row is how Z reached
        exactly 0.00% pressed across 77,147 'demonstrations'.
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

        # Curiosity is spent INSIDE imagination only (L-25/L-49).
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
        advantage = ((returns - baseline) / scale).detach()  # CENTERED, L-21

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
            entropy_sum = entropy_sum + norm * entropy   # L-67
            entropy_by_head[name] = entropy.detach()
            # L-77: KL(uniform || pi) per head, normalized like the
            # entropy term and CLAMPED per sample (L-21: the reverse KL
            # is unbounded the moment pi zeroes the reference's
            # support). A DELIBERATELY masked head is skipped outright
            # rather than left to clamp: it carries no gradient either
            # way, and pinned at the clamp it contributed 5/log(5) =
            # 3.107 of a 3.143 reading, so the instrument reported a
            # constant instead of the heads it exists to watch (L-30).
            if not (name == "C" and not cfg.mind_allow_c):
                kl = -logits.mean(-1) - math.log(logits.shape[-1])
                anchor_sum = anchor_sum + norm * kl.clamp(
                    max=cfg.ac_kl_clip)
        actor_loss = (-(weight * advantage * logp).mean()
                      - cfg.ac_entropy * (weight * entropy_sum).mean()
                      + cfg.ac_kl_anchor * (weight * anchor_sum).mean())

        # THE TEACHER'S CLONE, inside this loss (L-60).
        bc_metrics: dict = {}
        if bc is not None and float(bc.get("weight", 0.0)) > 0.0 \
                and bc["feats"].shape[0] > 0:
            bc_logits = self.actor(bc["feats"])
            bc_actions = bc["actions"]
            bc_loss = 0.0
            for head in bc.get("heads", range(len(POLICY_HEAD_SIZES))):
                bc_loss = bc_loss + F.cross_entropy(
                    bc_logits[:, _HEAD_SLICES[head]], bc_actions[:, head])
            actor_loss = actor_loss + float(bc["weight"]) * bc_loss
            bc_metrics = {
                "bc_loss": float(bc_loss.detach()),
                "bc_rows": int(bc_actions.shape[0]),
                "bc_weight_now": float(bc["weight"]),
                "bc_agreement": float(
                    (bc_logits[:, _HEAD_SLICES[0]].argmax(-1)
                     == bc_actions[:, 0]).float().mean()),
            }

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
            # THE HORIZON THE AGENT ACTUALLY PLANS OVER (L-61's
            # instrument): gamma is a config constant and cont is a
            # learned output, and nothing here ever multiplied them --
            # so a discount collapsed to 0.9306 (1.4 s) under an
            # advertised 0.997 (33.3 s) was invisible in every log.
            cont_mean=float(cont.mean()),
            horizon_decisions=float(
                1.0 / max(1e-6, 1.0 - float(discount.mean()))))
        metrics.update(bc_metrics)
        return metrics


__all__ = ["ActorCritic", "lambda_returns"]
