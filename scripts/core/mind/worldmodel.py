"""The learned world model (RSSM): latent dynamics, reward, continuation.

The 2026-08-18 audit's mandate: the agent must learn action ->
consequence -> changed choice, which requires a model that can be asked
about consequences it has never executed. This is DreamerV3's recipe
(Hafner et al. 2023), kept because each part answers a failure this
program has already paid for:

  * SYMLOG TWO-HOT reward codec -- the economy spans -5 (death) to +50
    (star) with dense terms at 0.002; a raw-scale regression head either
    ignores the small currencies or explodes on the large ones. Two-hot
    over symlog-spaced bins represents both without per-game tuning, and
    the codec is exported (TwoHot, symlog_t, symexp_t) so the critic
    speaks the same scale as the reward head.
  * CATEGORICAL latents with UNIMIX 1% -- a softmax allowed to reach
    zero probability makes the KL unbounded and sampling brittle; the 1%
    uniform mix bounds both (straight-through keeps the sample crisp).
  * FREE BITS + KL BALANCE -- without a floor the posterior collapses
    into the prior early and the model stops reading its observations;
    without the dyn/rep split the prior chases a moving posterior.
  * ENSEMBLE DISAGREEMENT (Plan2Explore) -- purposeful exploration is an
    audit mandate, but L-25/L-49 price every farmable currency: the
    disagreement bonus therefore exists ONLY inside imagine() and never
    enters env reward or replay. The ensemble trains on STOP-GRAD
    features, so curiosity cannot warp the representation it measures.
  * PER-STEP WEIGHTS -- L-42: telemetry-invalid or settle steps arrive
    with weight 0 and are masked out of every loss term, never trained
    on; the golden test proves a weight-0 step's reward cannot move the
    loss.

The goal image enters the encoder channelwise beside the observation
(rl.ring2's insight: a new objective is a new PICTURE, not new code), so
the latent -- and therefore imagination -- is goal-conditioned for free.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from mind.obs import ACTION_DIM, VEC_DIM

UNIMIX = 0.01          # uniform mixture weight on every categorical
EMBED_DIM = 1024       # encoder output width (pinned by the contract)
VEC_HIDDEN = 128       # vec branch width (pinned by the contract)
TWOHOT_BINS = 255


def symlog_t(x: torch.Tensor) -> torch.Tensor:
    """sign(x) * log(1 + |x|) -- compresses heavy-tailed magnitudes."""

    return torch.sign(x) * torch.log1p(torch.abs(x))


def symexp_t(x: torch.Tensor) -> torch.Tensor:
    """Inverse of symlog_t: sign(x) * (exp(|x|) - 1)."""

    return torch.sign(x) * torch.expm1(torch.abs(x))


class TwoHot:
    """Two-hot scalar codec over evenly spaced bins in SYMLOG space.

    encode(y) places linear-interpolation mass on the two bins bracketing
    symlog(y), so decode(log(encode(y))) recovers y exactly (up to float
    noise) for |symlog(y)| <= high -- the invertibility the golden test
    asserts. decode(logits) is the softmax expectation mapped back
    through symexp. Shared by the reward head here and the critic in
    mind.policy.
    """

    def __init__(self, bins: int = TWOHOT_BINS, low: float = -20.0,
                 high: float = 20.0) -> None:
        self.bins = int(bins)
        self.low = float(low)
        self.high = float(high)
        self.values = torch.linspace(self.low, self.high, self.bins)

    def encode(self, y: torch.Tensor) -> torch.Tensor:
        """Raw-space scalars [...] -> probs [..., bins]."""

        x = symlog_t(y.float()).clamp(self.low, self.high)
        step = (self.high - self.low) / (self.bins - 1)
        pos = (x - self.low) / step
        lo = pos.floor().long().clamp(0, self.bins - 2)
        frac = (pos - lo.float()).clamp(0.0, 1.0)
        probs = torch.zeros(x.shape + (self.bins,), dtype=torch.float32,
                            device=x.device)
        probs.scatter_(-1, lo.unsqueeze(-1), (1.0 - frac).unsqueeze(-1))
        probs.scatter_add_(-1, (lo + 1).unsqueeze(-1), frac.unsqueeze(-1))
        return probs

    def decode(self, logits: torch.Tensor) -> torch.Tensor:
        """Logits [..., bins] -> raw-space scalar expectation [...]."""

        probs = torch.softmax(logits.float(), -1)
        values = self.values.to(logits.device)
        return symexp_t((probs * values).sum(-1))


class _MLP(nn.Module):
    """Linear -> SiLU -> Linear; the contract's 'MLP' everywhere here."""

    def __init__(self, inp: int, hidden: int, out: int) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(inp, hidden), nn.SiLU(),
                                 nn.Linear(hidden, out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class WorldModel(nn.Module):
    """RSSM world model + reward/cont heads + Plan2Explore ensemble.

    Everything is float32. All randomness draws from torch's global RNG
    (the trainer seeds it); numpy never enters this module.
    """

    def __init__(self, cfg) -> None:
        super().__init__()
        if int(cfg.obs_size) % 16 != 0:
            raise ValueError("obs_size must be divisible by 16 "
                             "(four stride-2 convs)")
        self.cfg = cfg
        d = int(cfg.wm_cnn_depth)
        units = int(cfg.wm_units)
        self._depth = d
        self._spatial = int(cfg.obs_size) // 16
        self._deter_dim = int(cfg.wm_deter)
        self._stoch = int(cfg.wm_stoch)
        self._classes = int(cfg.wm_classes)
        stoch_flat = self._stoch * self._classes
        self.feat_dim = self._deter_dim + stoch_flat

        # -- encoder: (pixels 3ch + goal 3ch) stacked -> 6ch conv stack;
        #    normalization (/127.5 - 1) happens INSIDE embed().
        self.enc_conv = nn.Sequential(
            nn.Conv2d(6, d, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(d, 2 * d, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(2 * d, 4 * d, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(4 * d, 8 * d, 4, 2, 1), nn.SiLU())
        conv_flat = 8 * d * self._spatial * self._spatial
        self.enc_vec = nn.Sequential(nn.Linear(VEC_DIM, VEC_HIDDEN),
                                     nn.SiLU())
        self.enc_out = nn.Sequential(
            nn.Linear(conv_flat + VEC_HIDDEN, EMBED_DIM),
            nn.LayerNorm(EMBED_DIM))

        # -- RSSM core.
        self.gru_in = nn.Sequential(
            nn.Linear(stoch_flat + ACTION_DIM, units), nn.SiLU())
        self.gru = nn.GRUCell(units, self._deter_dim)
        self.prior_mlp = _MLP(self._deter_dim, units, stoch_flat)
        self.post_mlp = _MLP(self._deter_dim + EMBED_DIM, units, stoch_flat)

        # -- heads on feats = [deter, stoch_flat].
        self.dec_in = nn.Linear(self.feat_dim, conv_flat)
        self.dec_conv = nn.Sequential(
            nn.ConvTranspose2d(8 * d, 4 * d, 4, 2, 1), nn.SiLU(),
            nn.ConvTranspose2d(4 * d, 2 * d, 4, 2, 1), nn.SiLU(),
            nn.ConvTranspose2d(2 * d, d, 4, 2, 1), nn.SiLU(),
            nn.ConvTranspose2d(d, 3, 4, 2, 1))
        self.reward_head = _MLP(self.feat_dim, units, TWOHOT_BINS)
        self.cont_head = _MLP(self.feat_dim, units, 1)
        self.twohot = TwoHot()

        # -- dynamics ensemble: [feats, action] -> next stoch logits.
        self.ensemble = nn.ModuleList(
            _MLP(self.feat_dim + ACTION_DIM, units, stoch_flat)
            for _ in range(int(cfg.wm_ensemble)))

    # ------------------------------------------------------------------
    # state plumbing
    # ------------------------------------------------------------------
    def initial(self, batch_size: int, device) -> dict:
        """Zeros deter; stoch = the sample-free zeros-logits distribution
        (uniform probs), so episode starts are deterministic."""

        deter = torch.zeros(int(batch_size), self._deter_dim, device=device)
        stoch = torch.full((int(batch_size), self._stoch, self._classes),
                           1.0 / self._classes, device=device)
        return {"deter": deter, "stoch": stoch}

    def _feat(self, state: dict) -> torch.Tensor:
        return torch.cat(
            [state["deter"], state["stoch"].reshape(state["stoch"].shape[0], -1)],
            -1)

    def _dist_probs(self, flat_logits: torch.Tensor) -> torch.Tensor:
        """Flat logits [..., S*C] -> unimixed probs [..., S, C]."""

        logits = flat_logits.reshape(
            flat_logits.shape[:-1] + (self._stoch, self._classes))
        return ((1.0 - UNIMIX) * torch.softmax(logits, -1)
                + UNIMIX / self._classes)

    def _sample(self, probs: torch.Tensor) -> torch.Tensor:
        """Straight-through one-hot sample of [..., S, C] probs."""

        flat = probs.reshape(-1, self._classes)
        idx = torch.multinomial(flat, 1).squeeze(-1)
        onehot = F.one_hot(idx, self._classes).float().reshape(probs.shape)
        return onehot + probs - probs.detach()

    def _kl(self, lhs_flat_logits: torch.Tensor,
            rhs_flat_logits: torch.Tensor) -> torch.Tensor:
        """KL(lhs || rhs) summed over classes and stoch groups -> [...]."""

        p = self._dist_probs(lhs_flat_logits)
        q = self._dist_probs(rhs_flat_logits)
        return (p * (p.log() - q.log())).sum(-1).sum(-1)

    def _entropy(self, flat_logits: torch.Tensor) -> torch.Tensor:
        p = self._dist_probs(flat_logits)
        return -(p * p.log()).sum(-1).mean(-1)

    # ------------------------------------------------------------------
    # encoder / dynamics steps
    # ------------------------------------------------------------------
    def embed(self, pixels_u8: torch.Tensor, goal_u8: torch.Tensor,
              vec: torch.Tensor) -> torch.Tensor:
        """(..., S, S, 3) u8 obs + goal, (..., VEC_DIM) f32 -> (..., 1024)."""

        lead = pixels_u8.shape[:-3]
        img = torch.cat([
            pixels_u8.reshape((-1,) + pixels_u8.shape[-3:]).float(),
            goal_u8.reshape((-1,) + goal_u8.shape[-3:]).float()], -1)
        img = img.permute(0, 3, 1, 2) / 127.5 - 1.0
        conv = self.enc_conv(img).reshape(img.shape[0], -1)
        v = self.enc_vec(vec.reshape(-1, VEC_DIM).float())
        out = self.enc_out(torch.cat([conv, v], -1))
        return out.reshape(lead + (EMBED_DIM,))

    def _core(self, deter: torch.Tensor, stoch: torch.Tensor,
              action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """One deterministic step; returns (prior flat logits, new deter)."""

        x = self.gru_in(torch.cat([stoch.reshape(stoch.shape[0], -1),
                                   action], -1))
        deter = self.gru(x, deter)
        return self.prior_mlp(deter), deter

    def _obs_step(self, state: dict, prev_action: torch.Tensor,
                  embed: torch.Tensor, is_first: torch.Tensor):
        """Posterior step; is_first resets state and zeroes prev action."""

        keep = (1.0 - is_first.float()).unsqueeze(-1)
        init = self.initial(embed.shape[0], embed.device)
        deter = state["deter"] * keep
        stoch = (state["stoch"] * keep.unsqueeze(-1)
                 + init["stoch"] * (1.0 - keep).unsqueeze(-1))
        prior_logits, deter = self._core(deter, stoch, prev_action * keep)
        post_logits = self.post_mlp(torch.cat([deter, embed], -1))
        post = {"deter": deter,
                "stoch": self._sample(self._dist_probs(post_logits))}
        return post, prior_logits, post_logits

    def obs_step(self, state: dict, prev_action_onehot: torch.Tensor,
                 embed: torch.Tensor, is_first: torch.Tensor) -> dict:
        post, _, _ = self._obs_step(state, prev_action_onehot, embed,
                                    is_first)
        return post

    def _img_step(self, state: dict, action: torch.Tensor) -> dict:
        prior_logits, deter = self._core(state["deter"], state["stoch"],
                                         action)
        return {"deter": deter,
                "stoch": self._sample(self._dist_probs(prior_logits))}

    def _decode(self, feats: torch.Tensor) -> torch.Tensor:
        """Feats [B, T, F] -> reconstructed pixels [B, T, 3, S, S]."""

        b, t = feats.shape[0], feats.shape[1]
        h = self.dec_in(feats.reshape(b * t, -1))
        h = h.reshape(b * t, 8 * self._depth, self._spatial, self._spatial)
        img = self.dec_conv(h)
        return img.reshape(b, t, 3, img.shape[-2], img.shape[-1])

    # ------------------------------------------------------------------
    # training
    # ------------------------------------------------------------------
    def observe(self, batch: dict, rewards: torch.Tensor,
                terminals: torch.Tensor, weight: torch.Tensor):
        """One world-model loss over a [B, T] batch.

        batch: pixels/goal u8 [B,T,S,S,3], vec f32 [B,T,VEC_DIM], action
        onehot f32 [B,T,36], is_first bool [B,T]. rewards/terminals/weight
        are [B,T]; weight 0 masks a step out of every loss term (L-42).
        Returns (loss tensor, metrics dict of floats, post_states dict
        with deter/stoch flattened to [B*T, ...] and detached).
        """

        action = batch["action"].float()
        is_first = batch["is_first"]
        b, t = action.shape[0], action.shape[1]
        device = action.device
        w = weight.float()
        denom = w.sum().clamp(min=1.0)

        # ACTION ALIGNMENT (adversarial review, 2026-08-18): replay row t
        # stores the action CHOSEN AT obs t (executed on the next fleet
        # step). The posterior at obs t must be conditioned on the action
        # that PRODUCED obs t — row t-1's — exactly as act time feeds
        # _prev_action. Feeding action[:, i] here leaked each
        # observation's own action into the prior that predicts it and
        # trained imagination dynamics one step out of phase with acting.
        prev_action = torch.cat(
            [torch.zeros_like(action[:, :1]), action[:, :-1]], dim=1)

        emb = self.embed(batch["pixels"], batch["goal"], batch["vec"])
        state = self.initial(b, device)
        deters, stochs, prior_ls, post_ls = [], [], [], []
        for i in range(t):
            state, prior_l, post_l = self._obs_step(
                state, prev_action[:, i], emb[:, i], is_first[:, i])
            deters.append(state["deter"])
            stochs.append(state["stoch"])
            prior_ls.append(prior_l)
            post_ls.append(post_l)
        deter = torch.stack(deters, 1)                    # [B,T,D]
        stoch = torch.stack(stochs, 1)                    # [B,T,S,C]
        prior_logits = torch.stack(prior_ls, 1)           # [B,T,S*C]
        post_logits = torch.stack(post_ls, 1)
        feats = torch.cat([deter, stoch.reshape(b, t, -1)], -1)

        # decoder: MSE on the normalized OBS image only (goal is input,
        # not target -- the model must not spend capacity re-drawing it).
        recon = self._decode(feats)
        target = (batch["pixels"].float() / 127.5 - 1.0).permute(0, 1, 4, 2, 3)
        recon_loss = ((recon - target) ** 2).sum((-3, -2, -1))

        # Magnitude-weighted CE: the rows that carry the mission (a star,
        # a death, a scene entry) are 1-in-1e2..1e5; an unweighted head
        # fits the zero-reward marginal and treats them as noise
        # (measured 2026-08-18: constant ~0 predictions, corr 0.08 after
        # 1k updates). Weighting each row by 1 + 2|symlog r| makes rare
        # magnitudes worth fitting while leaving the dense rows' scale
        # intact (mean weight ~1 on ordinary batches).
        rew_logits = self.reward_head(feats)
        rew_target = self.twohot.encode(rewards.float())
        rew_weight = 1.0 + 2.0 * symlog_t(rewards.float()).abs()
        reward_loss = rew_weight * -(rew_target
                                     * torch.log_softmax(rew_logits, -1)
                                     ).sum(-1)

        # Same imbalance, same cure: a terminal row is the one the
        # continuation head exists for.
        cont_logits = self.cont_head(feats).squeeze(-1)
        cont_weight = 1.0 + 9.0 * terminals.float()
        cont_loss = cont_weight * F.binary_cross_entropy_with_logits(
            cont_logits, 1.0 - terminals.float(), reduction="none")

        # KL balance with per-step free bits (clamp == max(free, kl):
        # zero gradient inside the floor, which is the point).
        free = float(self.cfg.wm_kl_free)
        l_dyn = self._kl(post_logits.detach(), prior_logits).clamp(min=free)
        l_rep = self._kl(post_logits, prior_logits.detach()).clamp(min=free)
        kl_loss = (float(self.cfg.wm_kl_dyn_scale) * l_dyn
                   + float(self.cfg.wm_kl_rep_scale) * l_rep)

        # Head scales: the recon term is a SUM over 3*S*S pixels (~1e2)
        # while reward/cont are single CE terms, and the events that
        # matter (a star, a death) are 1-in-1e3..1e5 rows. Unscaled, the
        # gradient budget starves exactly the heads the mission is about
        # (measured 2026-08-18: reward-head death separation 0.01 after
        # 1.5k updates; the Dreamer lineage's own remedy is head scales).
        reward_scale = float(getattr(self.cfg, "wm_reward_scale", 1.0))
        cont_scale = float(getattr(self.cfg, "wm_cont_scale", 1.0))
        step_loss = (recon_loss + reward_scale * reward_loss
                     + cont_scale * cont_loss + kl_loss)
        model_loss = (step_loss * w).sum() / denom

        # ensemble: predict the NEXT posterior sample from stop-grad
        # feats + the action taken FROM step i (row i's stored action is
        # the transition o_i -> o_{i+1}). Episode boundaries excluded.
        if t > 1 and len(self.ensemble) > 0:
            ens_in = torch.cat([feats[:, :-1].detach(),
                                action[:, :-1]], -1)
            ens_target = stoch[:, 1:].detach()            # one-hot sample
            ens_mask = (w[:, :-1] * w[:, 1:]
                        * (1.0 - is_first[:, 1:].float()))
            ens_denom = ens_mask.sum().clamp(min=1.0)
            per_head = []
            for head in self.ensemble:
                logits = head(ens_in).reshape(
                    b, t - 1, self._stoch, self._classes)
                ce = -(ens_target
                       * torch.log_softmax(logits, -1)).sum(-1).sum(-1)
                per_head.append((ce * ens_mask).sum() / ens_denom)
            ensemble_loss = torch.stack(per_head).mean()
        else:
            ensemble_loss = torch.zeros((), device=device)

        loss = model_loss + ensemble_loss

        def _wmean(x: torch.Tensor) -> float:
            return float(((x * w).sum() / denom).detach())

        metrics = {
            "loss": float(loss.detach()),
            "loss_recon": _wmean(recon_loss),
            "loss_reward": _wmean(reward_loss),
            "loss_cont": _wmean(cont_loss),
            "loss_kl": _wmean(kl_loss),
            "loss_ensemble": float(ensemble_loss.detach()),
            "kl_dyn": _wmean(l_dyn),
            "kl_rep": _wmean(l_rep),
            "prior_entropy": _wmean(self._entropy(prior_logits)),
            "post_entropy": _wmean(self._entropy(post_logits)),
        }
        post_states = {
            "deter": deter.reshape(b * t, -1).detach(),
            "stoch": stoch.reshape(b * t, self._stoch,
                                   self._classes).detach(),
        }
        return loss, metrics, post_states

    # ------------------------------------------------------------------
    # imagination
    # ------------------------------------------------------------------
    def disagreement(self, feats: torch.Tensor,
                     action: torch.Tensor) -> torch.Tensor:
        """Mean over class-dims of the across-ensemble variance of the
        predicted next-stoch probs -> [...] (>0 for distinct heads)."""

        x = torch.cat([feats, action], -1)
        probs = torch.stack([
            torch.softmax(head(x).reshape(
                x.shape[:-1] + (self._stoch, self._classes)), -1)
            for head in self.ensemble])
        return probs.var(0, unbiased=False).mean((-2, -1))

    def imagine(self, actor_fn, start_states: dict, horizon: int) -> dict:
        """Roll the PRIOR for `horizon` steps from detached start states.

        actor_fn(feats [N,F]) -> (action onehot [N,36], extras). Returns
        {feats [H+1,N,F], action [H,N,36], reward [H,N] decoded,
        cont [H,N] probs, disagreement [H,N]}. The disagreement channel
        lives here and ONLY here (L-25: intrinsic reward in imagination,
        never in the environment economy).
        """

        stoch = start_states["stoch"].detach()
        if stoch.dim() == 2:
            stoch = stoch.reshape(-1, self._stoch, self._classes)
        state = {"deter": start_states["deter"].detach(), "stoch": stoch}
        feats_seq = [self._feat(state)]
        actions, disagreements = [], []
        for _ in range(int(horizon)):
            feat = feats_seq[-1]
            action, _extras = actor_fn(feat)
            disagreements.append(
                self.disagreement(feat.detach(), action.detach()))
            state = self._img_step(state, action)
            feats_seq.append(self._feat(state))
            actions.append(action)
        feats = torch.stack(feats_seq)                    # [H+1,N,F]
        tail = feats[1:]
        return {
            "feats": feats,
            "action": torch.stack(actions),              # [H,N,36]
            "reward": self.twohot.decode(self.reward_head(tail)),
            "cont": torch.sigmoid(self.cont_head(tail).squeeze(-1)),
            "disagreement": torch.stack(disagreements),  # [H,N]
        }


__all__ = ["TWOHOT_BINS", "TwoHot", "WorldModel", "symexp_t", "symlog_t"]
