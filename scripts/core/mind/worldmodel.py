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
  * ACTION-CONDITIONED OUTCOME HEADS (L-62, 2026-08-21) -- reward and
    continuation are predicted from (latent_t, action_t) and trained
    against step t+1's outcome. Two diseases die at once. (a) THE LABEL
    LEAK: the observation vector carries the reward that just arrived,
    so a head reading feats_t and predicting reward_t was reading its
    own training label off an input channel (measured at HEAD 96fc95c:
    exact identity on 100% of 155,508 stored rows, and ~90% of the
    model's death signal rode on two scalars that do not exist in
    imagination). (b) PLAN-TIME AVAILABILITY: the actor must ask "what
    does THIS action cost me", and the only features that exist at plan
    time are the current latent and the candidate action.
  * VEC RECONSTRUCTION (L-56, in force) -- the posterior drops what
    recon does not price. The 65-dim self-knowledge block (executed
    action, reward, events, goal meta, place memory) measured 0.02-0.16
    linear-probe separability in the latent against 0.64-0.88 in the
    encoder embedding: the policy could not see anything the agent knew
    about itself. It is now a reconstruction TARGET, so KL cannot
    discard it for free.
  * L-75: THE BONUS IS A RATIO TO THE RUNNING MEAN, NOT A Z-SCORE. The
    first cut centered the RND error on its own EMA and clamped below at
    zero -- and a predictor that is LEARNING has a monotonically falling
    error, so a trailing mean sits permanently ABOVE the live value and
    the clamp annihilated the whole channel. Measured: running mean
    0.260 against a live error of 0.145, novelty exactly 0.0000 on
    100% of transitions, real and imagined alike. A bonus normalized
    against a lagging baseline of itself is not small, it is zero.
    err / mean is dimensionless, strictly positive, ~1 on ordinary
    transitions (a constant offset cancels in a centered advantage) and
    large exactly where the agent is surprised.
  * RND NOVELTY, NOT ENSEMBLE DISAGREEMENT (L-66) -- four MLPs trained
    on identical inputs, identical targets and identical loss are
    ALEATORIC by construction; measured disagreement 4.4e-05 against a
    0.002 step cost (1:455), with a 4-head hard ceiling of 0.0234. RND's
    target network is frozen and random, so its error is EPISTEMIC by
    construction and falls only where the agent has actually been. The
    bonus is normalized by its own running statistics and lives ONLY
    inside imagine() (L-25/L-49: never a farmable env currency).
  * LAYER NORM EVERYWHERE (conv stacks, MLP trunks, the recurrent
    output) -- DreamerV3 attributes its cross-domain robustness to
    exactly this, and none of it was present here.
  * L-76 WAS REFUTED BY ITS OWN RUN, AND THE ATTEMPT IS THE LESSON.
    Masking the continuation loss to unbiased rows -- to keep the
    reservoir's covariate shift off the discount -- made calibration
    WORSE at every reservoir size above 8. Measured as the fraction of
    a perfectly-calibrated horizon achieved, controlling for each run's
    own true terminal rate: run7 (prior-shift calibration) ~100 / 99 /
    94 / 85% across prot bands 1-8 / 9-16 / 17-24 / 25-33, run8
    (masking) ~99 / 83 / 73 / 49%. Removing the reservoir's terminal
    examples removed the only REPEATED examples of what an
    episode-ending state looks like, and the head lost state-conditional
    structure faster than it gained calibration: a measurable bias
    traded for an unmeasurable variance. The masking is reverted. The
    open cure is IMPORTANCE WEIGHTING -- keep the reservoir rows and
    weight each by its true-to-sampled frequency ratio, which corrects
    the shift AND retains the examples -- and it is deliberately NOT
    implemented blind, because this channel has now failed live twice.
  * A WEIGHTED HEAD IS A MISCALIBRATED HEAD, AND cont IS THE DISCOUNT
    (L-72). L-55 upweights terminal rows 10x so the rare event is worth
    fitting -- correct for LEARNING, and exactly wrong for USE: weighted
    logistic regression minimizes at odds_trained = odds_true / w, so a
    10x weight shortens the agent's planning horizon by ~10x on the
    death probability. cont is not an ordinary head; it IS the discount
    (gamma * cont). The weighting stays and the LOGIT IS CORRECTED BY
    log(w) wherever the probability is consumed (`cont_prob`, and so
    imagine()); the raw logits remain the training signal, so the
    separation a probe measures is untouched.
  * PER-STEP WEIGHTS -- L-42: telemetry-invalid or settle steps arrive
    with weight 0 and are masked out of every loss term, never trained
    on; the golden test proves a weight-0 step's reward cannot move the
    loss.

The goal image enters the encoder channelwise beside the observation
(rl.ring2's insight: a new objective is a new PICTURE, not new code), so
the latent -- and therefore imagination -- is goal-conditioned for free.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from mind.obs import ACTION_DIM, VEC_DIM

UNIMIX = 0.01          # uniform mixture weight on every categorical
EMBED_DIM = 1024       # encoder output width (pinned by the contract)
VEC_HIDDEN = 128       # vec branch width (pinned by the contract)
TWOHOT_BINS = 255
RND_DIM = 128          # width of the frozen random projection
RND_EMA = 0.01         # running-statistics rate for the novelty bonus
RND_CLIP = 5.0         # bonus ceiling, in standard deviations
RND_FLOOR = 1e-8       # the running mean is a divisor; it is never 0
TERM_EMA = 0.01        # rate for the terminal-rate trackers (L-72)
TERM_FLOOR = 1e-6      # a rate of exactly 0 has no odds
CONT_BIAS_MAX = 12.0   # nats; a calibration may correct, never invent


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
    """Linear -> LayerNorm -> SiLU -> Linear: the contract's 'MLP'.

    The LayerNorm is not decoration. DreamerV3 credits normalization on
    every trunk for its cross-domain robustness, and this stack had none
    of it while its reward loss sat flat (1.998 -> 1.685 over an hour)
    under a recon term owning 97.7% of the shared gradient.
    """

    def __init__(self, inp: int, hidden: int, out: int) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(inp, hidden),
                                 nn.LayerNorm(hidden), nn.SiLU(),
                                 nn.Linear(hidden, out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class WorldModel(nn.Module):
    """RSSM world model + action-conditioned outcome heads + RND.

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
            nn.Conv2d(6, d, 4, 2, 1), nn.GroupNorm(1, d), nn.SiLU(),
            nn.Conv2d(d, 2 * d, 4, 2, 1), nn.GroupNorm(1, 2 * d), nn.SiLU(),
            nn.Conv2d(2 * d, 4 * d, 4, 2, 1), nn.GroupNorm(1, 4 * d),
            nn.SiLU(),
            nn.Conv2d(4 * d, 8 * d, 4, 2, 1), nn.GroupNorm(1, 8 * d),
            nn.SiLU())
        conv_flat = 8 * d * self._spatial * self._spatial
        self.enc_vec = nn.Sequential(nn.Linear(VEC_DIM, VEC_HIDDEN),
                                     nn.LayerNorm(VEC_HIDDEN), nn.SiLU())
        self.enc_out = nn.Sequential(
            nn.Linear(conv_flat + VEC_HIDDEN, EMBED_DIM),
            nn.LayerNorm(EMBED_DIM))

        # -- RSSM core.
        self.gru_in = nn.Sequential(
            nn.Linear(stoch_flat + ACTION_DIM, units), nn.SiLU())
        self.gru = nn.GRUCell(units, self._deter_dim)
        self.deter_norm = nn.LayerNorm(self._deter_dim)
        self.prior_mlp = _MLP(self._deter_dim, units, stoch_flat)
        self.post_mlp = _MLP(self._deter_dim + EMBED_DIM, units, stoch_flat)

        # -- heads on feats = [deter, stoch_flat].
        self.dec_in = nn.Linear(self.feat_dim, conv_flat)
        self.dec_conv = nn.Sequential(
            nn.ConvTranspose2d(8 * d, 4 * d, 4, 2, 1),
            nn.GroupNorm(1, 4 * d), nn.SiLU(),
            nn.ConvTranspose2d(4 * d, 2 * d, 4, 2, 1),
            nn.GroupNorm(1, 2 * d), nn.SiLU(),
            nn.ConvTranspose2d(2 * d, d, 4, 2, 1), nn.GroupNorm(1, d),
            nn.SiLU(),
            nn.ConvTranspose2d(d, 3, 4, 2, 1))
        # OUTCOME HEADS read (latent, action) and speak about the NEXT
        # step -- the only features that exist at plan time (L-62).
        self.reward_head = _MLP(self.feat_dim + ACTION_DIM, units,
                                TWOHOT_BINS)
        self.cont_head = _MLP(self.feat_dim + ACTION_DIM, units, 1)
        # L-72: the exact inverse of the terminal upweighting, applied
        # to the LOGIT wherever a probability is consumed.
        self._cont_weight = 1.0 + float(getattr(
            cfg, "wm_cont_terminal_weight", 9.0))
        # INSTRUMENTS (L-76): the terminal rate the continuation head
        # actually trains on. Reported beside `term_all` (the whole
        # batch's rate) so the reservoir's over-sampling stays VISIBLE
        # even though it no longer reaches the discount.
        self.register_buffer("_term_env", torch.zeros(()))
        self.register_buffer("_term_batch", torch.zeros(()))
        self.register_buffer("_term_inited", torch.zeros(()))
        # The latent must PAY for the agent's self-knowledge (L-56).
        self.vec_head = _MLP(self.feat_dim, units, VEC_DIM)
        self.twohot = TwoHot()

        # -- RND: a frozen random projection of (latent, action) and a
        #    predictor chasing it. The error is high where the pair is
        #    new and falls only with real visitation.
        self.rnd_target = _MLP(self.feat_dim + ACTION_DIM, units, RND_DIM)
        for param in self.rnd_target.parameters():
            param.requires_grad_(False)
        self.rnd_pred = _MLP(self.feat_dim + ACTION_DIM, units, RND_DIM)
        self.register_buffer("_rnd_mean", torch.zeros(()))
        self.register_buffer("_rnd_var", torch.ones(()))
        self.register_buffer("_rnd_inited", torch.zeros(()))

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
        deter = self.deter_norm(self.gru(x, deter))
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
    def cont_bias(self) -> torch.Tensor:
        """The calibration for the continuation logit (L-72).

        log(w) undoes the terminal upweighting; log(odds_env/odds_batch)
        undoes the PRIOR half of the protected reservoir's shift.
        Clamped: a calibration may CORRECT a known reweighting, never
        invent confidence the data has not earned.

        This corrects the prior and NOT the covariate shift, and it is
        knowingly incomplete -- the horizon still degrades over an hour.
        The alternative of removing the reservoir from this head's loss
        entirely was tried (L-76) and measured WORSE at every reservoir
        size above 8. The open cure is importance weighting.
        """

        bias = torch.log(torch.tensor(
            self._cont_weight, device=self._term_env.device))
        if bool(self._term_inited):
            p_env = self._term_env.clamp(TERM_FLOOR, 0.5)
            p_batch = self._term_batch.clamp(TERM_FLOOR, 0.5)
            bias = bias + (torch.log((1.0 - p_env) / p_env)
                           - torch.log((1.0 - p_batch) / p_batch))
        return bias.clamp(0.0, CONT_BIAS_MAX)

    def observe(self, batch: dict, rewards: torch.Tensor,
                terminals: torch.Tensor, weight: torch.Tensor,
                unbiased: torch.Tensor | None = None):
        """One world-model loss over a [B, T] batch.

        batch: pixels/goal u8 [B,T,S,S,3], vec f32 [B,T,VEC_DIM], action
        onehot f32 [B,T,36], is_first bool [B,T]. rewards/terminals/weight
        are [B,T]; weight 0 masks a step out of every loss term (L-42).
        `unbiased` [B,T] marks rows drawn WITHOUT the protected
        reservoir's over-sampling; they are what the world's terminal
        rate is estimated from (L-72). Defaults to `weight`.
        Returns (loss tensor, metrics dict of floats, post_states dict
        with deter/stoch flattened to [B*T, ...] and detached).
        """

        # A read-only probe must not move the agent's running statistics
        # (L-30: an instrument that perturbs its subject is a bug). The
        # flag has to be read HERE: inside `with torch.no_grad()` it is
        # false by construction, which silently froze both trackers.
        learning = torch.is_grad_enabled()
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

        # SELF-KNOWLEDGE IS A RECONSTRUCTION TARGET (L-56). Without a
        # term that prices it, the only thing the latent must carry is
        # pixels, and KL drops the rest: measured 0.02-0.16 probe
        # separability in the latent for death / place memory / goal /
        # previous action against 0.64-0.88 in the embedding. The policy
        # reads the LATENT, so this is the channel that decides whether
        # the agent can see anything it knows about itself.
        vec_target = batch["vec"].float()
        vec_loss = ((self.vec_head(feats) - vec_target) ** 2).sum(-1)

        # THE OUTCOME HEADS (L-62): (latent_t, action_t) -> step t+1.
        # Row t stores the action CHOSEN at obs t; the reward and the
        # terminal it causes arrive at row t+1. Predicting t from t is
        # what let the head read its own label off vec[36] (exact
        # identity on 100% of stored rows) and what made imagination
        # fiction: imagine() never calls embed(), so the two scalars
        # carrying ~90% of the death signal did not exist at plan time.
        # A window seam (row t+1 begins a new episode) is not a
        # transition and pays nothing.
        head_in = torch.cat([feats, action], -1)
        reward_scale = float(getattr(self.cfg, "wm_reward_scale", 1.0))
        cont_scale = float(getattr(self.cfg, "wm_cont_scale", 1.0))
        if t > 1:
            r_next = rewards.float()[:, 1:]
            term_next = terminals.float()[:, 1:]
            w_out = (w[:, :-1] * w[:, 1:]
                     * (1.0 - is_first[:, 1:].float()))
            out_denom = w_out.sum().clamp(min=1.0)
            # L-76 REVERTED: both heads train on the whole batch. The
            # reservoir's terminal examples are worth more to this head
            # than the covariate shift costs it (measured, run7 vs
            # run8). `w_cont` stays as the UNBIASED subset used only to
            # estimate the world's terminal rate for L-72's correction.
            w_cont = w_out * (unbiased[:, 1:].float()
                              if unbiased is not None else 1.0)
            cont_denom = w_cont.sum().clamp(min=1.0)
            out_in = head_in[:, :-1]
            # Magnitude-weighted CE: the rows that carry the mission (a
            # star, a death, a scene entry) are 1-in-1e2..1e5; an
            # unweighted head fits the zero-reward marginal and treats
            # them as noise (measured 2026-08-18: constant ~0
            # predictions, corr 0.08 after 1k updates).
            rew_target = self.twohot.encode(r_next)
            rew_weight = 1.0 + 2.0 * symlog_t(r_next).abs()
            reward_loss = rew_weight * -(
                rew_target
                * torch.log_softmax(self.reward_head(out_in), -1)).sum(-1)
            # Same imbalance, same cure: a terminal row is the one the
            # continuation head exists for.
            cont_weight = 1.0 + (self._cont_weight - 1.0) * term_next
            # the two priors this head must be calibrated against
            with torch.no_grad():
                if learning:
                    u_denom = w_cont.sum()
                    if u_denom > 0:
                        # the WORLD's rate (unbiased rows only) and the
                        # rate the cont head actually trains on (the
                        # whole batch). The gap is the reservoir's
                        # over-sampling; L-72 corrects the prior part of
                        # it on the logit, which is measurably better
                        # than removing the rows (L-76, refuted).
                        p_env = (term_next * w_cont).sum() / u_denom
                        p_batch = (term_next * w_out).sum() / out_denom
                        if not bool(self._term_inited):
                            self._term_env.copy_(p_env)
                            self._term_batch.copy_(p_batch)
                            self._term_inited.fill_(1.0)
                        else:
                            self._term_env.lerp_(p_env, TERM_EMA)
                            self._term_batch.lerp_(p_batch, TERM_EMA)
            cont_loss = cont_weight * F.binary_cross_entropy_with_logits(
                self.cont_head(out_in).squeeze(-1), 1.0 - term_next,
                reduction="none")
            outcome_loss = ((reward_scale * reward_loss
                             + cont_scale * cont_loss)
                            * w_out).sum() / out_denom
        else:
            zero = torch.zeros_like(w[:, :0])
            reward_loss = cont_loss = w_out = w_cont = zero
            out_denom = cont_denom = torch.ones((), device=device)
            outcome_loss = torch.zeros((), device=device)

        # KL balance with per-step free bits (clamp == max(free, kl):
        # zero gradient inside the floor, which is the point).
        free = float(self.cfg.wm_kl_free)
        l_dyn = self._kl(post_logits.detach(), prior_logits).clamp(min=free)
        l_rep = self._kl(post_logits, prior_logits.detach()).clamp(min=free)
        kl_loss = (float(self.cfg.wm_kl_dyn_scale) * l_dyn
                   + float(self.cfg.wm_kl_rep_scale) * l_rep)

        # HEAD SCALES, the whole reason they exist: recon is a SUM over
        # 3*S*S pixels while every other term is a handful of scalars on
        # rows that are 1-in-1e3..1e5. Unscaled, the gradient budget
        # starves exactly the channels the mission is about -- measured
        # at HEAD 96fc95c on the shared trunk: recon 97.7%, reward 1.5%,
        # continuation 0.2%, and over run4's hour wm_loss_recon fell
        # 13,494 -> 983 while wm_loss_reward sat flat (1.998 -> 1.685).
        # The only thing that trained was the pixel decoder.
        vec_scale = float(getattr(self.cfg, "wm_vec_scale", 10.0))
        step_loss = recon_loss + vec_scale * vec_loss + kl_loss
        model_loss = (step_loss * w).sum() / denom + outcome_loss

        # RND: a predictor chasing a FROZEN random projection of the
        # same (latent, action) pair the outcome heads read. Trained on
        # DETACHED features (L-25: curiosity may not warp the
        # representation it measures) and normalized by its own running
        # statistics, so the bonus has a defined size against the step
        # cost instead of the measured 1:455.
        rnd_in = head_in.detach()
        with torch.no_grad():
            rnd_target = self.rnd_target(rnd_in)
        rnd_err = ((self.rnd_pred(rnd_in) - rnd_target) ** 2).mean(-1)
        rnd_loss = (rnd_err * w).sum() / denom
        with torch.no_grad():
            live = rnd_err.detach()[w > 0] if learning else rnd_err[:0]
            if live.numel() > 1:
                mean = live.mean()
                var = live.var(unbiased=False).clamp(min=1e-12)
                if not bool(self._rnd_inited):
                    self._rnd_mean.copy_(mean)
                    self._rnd_var.copy_(var)
                    self._rnd_inited.fill_(1.0)
                else:
                    self._rnd_mean.lerp_(mean, RND_EMA)
                    self._rnd_var.lerp_(var, RND_EMA)

        loss = model_loss + rnd_loss

        def _wmean(x: torch.Tensor) -> float:
            return float(((x * w).sum() / denom).detach())

        def _omean(x: torch.Tensor) -> float:
            if x.numel() == 0:
                return 0.0
            return float(((x * w_out).sum() / out_denom).detach())

        def _cmean(x: torch.Tensor) -> float:
            if x.numel() == 0:
                return 0.0
            return float(((x * w_cont).sum() / cont_denom).detach())

        metrics = {
            "loss": float(loss.detach()),
            "loss_recon": _wmean(recon_loss),
            "loss_vec": _wmean(vec_loss),
            "loss_reward": _omean(reward_loss),
            "loss_cont": _omean(cont_loss),
            "loss_kl": _wmean(kl_loss),
            "loss_rnd": float(rnd_loss.detach()),
            "term_env": float(self._term_env),
            "term_batch": float(self._term_batch),
            # INSTRUMENT (L-76): the whole batch's terminal rate against
            # the rate the cont head trains on. The gap IS the
            # reservoir's over-sampling, and it must no longer reach the
            # discount.
            "term_all": (float((terminals.float()[:, 1:] * w_out).sum()
                               / out_denom) if t > 1 else 0.0),
            "cont_bias": float(self.cont_bias()),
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
    def cont_prob(self, feats: torch.Tensor,
                  action: torch.Tensor) -> torch.Tensor:
        """P(the episode continues after `action` in `feats`) -> [...].

        THE CALIBRATION (L-72): the head trains with terminal rows
        upweighted w-fold (L-55: a 1-in-1e3..1e5 event is otherwise
        noise to it), and weighted logistic regression minimizes at
        odds_trained = odds_true / w. Consuming the raw sigmoid would
        shorten every plan by that factor -- in the same channel that
        already cost this program a 33.3 s horizon delivered as 1.4 s.
        """

        x = torch.cat([feats, action], -1)
        return torch.sigmoid(self.cont_head(x).squeeze(-1)
                             + self.cont_bias())

    def novelty(self, feats: torch.Tensor,
                action: torch.Tensor) -> torch.Tensor:
        """RND error as a RATIO to its running mean -> [...] in [0, 5].

        ~1 on an ordinary transition, large where the agent is
        surprised. This is the agent's ONLY directed-exploration signal
        and it is epistemic: the target network never trains, so the
        error can only fall where the predictor has actually seen data.

        L-75 -- NOT A Z-SCORE. Centering on the running mean and
        clamping below at zero looks like the obvious normalization and
        is fatal here: the predictor LEARNS, so its error falls
        monotonically and a trailing mean sits permanently above the
        live value. Measured on the mock world: mean 0.260 against a
        live error of 0.145, bonus exactly 0.0000 on 100% of
        transitions. A ratio cannot be annihilated that way, and a
        constant ~1 offset cancels in a centered advantage anyway, so
        only the DIFFERENTIAL steers.
        """

        x = torch.cat([feats, action], -1)
        err = ((self.rnd_pred(x) - self.rnd_target(x)) ** 2).mean(-1)
        if not bool(self._rnd_inited):
            return torch.zeros_like(err)
        return (err / self._rnd_mean.clamp(min=RND_FLOOR)).clamp(
            0.0, RND_CLIP)

    def imagine(self, actor_fn, start_states: dict, horizon: int) -> dict:
        """Roll the PRIOR for `horizon` steps from detached start states.

        actor_fn(feats [N,F]) -> (action onehot [N,36], extras). Returns
        {feats [H+1,N,F], action [H,N,36], reward [H,N] decoded,
        cont [H,N] probs, novelty [H,N]}. reward[h] and cont[h] are the
        OUTCOME OF ACTION h, read off (feats[h], action[h]) -- the same
        pair the heads trained on, so imagination and training speak one
        language. The novelty channel lives here and ONLY here (L-25:
        intrinsic reward in imagination, never in the environment
        economy).
        """

        stoch = start_states["stoch"].detach()
        if stoch.dim() == 2:
            stoch = stoch.reshape(-1, self._stoch, self._classes)
        state = {"deter": start_states["deter"].detach(), "stoch": stoch}
        feats_seq = [self._feat(state)]
        actions, novelties = [], []
        for _ in range(int(horizon)):
            feat = feats_seq[-1]
            action, _extras = actor_fn(feat)
            novelties.append(self.novelty(feat.detach(), action.detach()))
            state = self._img_step(state, action)
            feats_seq.append(self._feat(state))
            actions.append(action)
        feats = torch.stack(feats_seq)                    # [H+1,N,F]
        act = torch.stack(actions)                        # [H,N,36]
        head_in = torch.cat([feats[:-1], act], -1)
        return {
            "feats": feats,
            "action": act,
            "reward": self.twohot.decode(self.reward_head(head_in)),
            "cont": torch.sigmoid(self.cont_head(head_in).squeeze(-1)
                                  + self.cont_bias()),
            "novelty": torch.stack(novelties),           # [H,N]
        }


__all__ = ["RND_CLIP", "TWOHOT_BINS", "TwoHot", "WorldModel",
           "symexp_t", "symlog_t"]
