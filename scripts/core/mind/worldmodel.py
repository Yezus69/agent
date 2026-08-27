"""Goal-conditioned latent dynamics used to learn and imagine consequences.

The RSSM encodes pixels and agent state, predicts action-conditioned reward and
continuation, reconstructs observations, and rolls forward categorical latent
states. Symlog two-hot heads handle the reward scale, while RND supplies an
imagination-only novelty signal.
"""

from __future__ import annotations


import torch
import torch.nn.functional as F
from torch import nn

from mind.obs import ACTION_DIM, VEC_DIM

UNIMIX = 0.01          # uniform mixture weight on every categorical
EMBED_DIM = 1024       # encoder output width
VEC_HIDDEN = 128       # vector branch width
TWOHOT_BINS = 255
RND_DIM = 128          # width of the frozen random projection
RND_EMA = 0.01         # running-statistics rate for the novelty bonus
RND_CLIP = 5.0         # bonus ceiling, in standard deviations
RND_FLOOR = 1e-8       # the running mean is a divisor; it is never 0
TERM_EMA = 0.01        # rate for the terminal-rate trackers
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
    symlog(y). Decoding takes the softmax expectation and maps it back through
    symexp. The reward head and policy critic share this codec.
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

    def decode_expected(self, logits: torch.Tensor) -> torch.Tensor:
        """Logits [..., bins] -> E[symexp(bin)]: the raw-space mean.

        `decode` returns symexp(E[symlog]) — by Jensen a systematic
        UNDERestimate whenever the head is uncertain about a sparse
        spike (10% mass on +15 decodes to 0.32 instead of 1.5). The
        reward stream that imagination plans by must keep raw-space
        expectations, or rare payoffs are crushed against dense noise.
        """

        probs = torch.softmax(logits.float(), -1)
        values = symexp_t(self.values.to(logits.device))
        return (probs * values).sum(-1)


class _MLP(nn.Module):
    """Linear -> LayerNorm -> SiLU -> Linear prediction block."""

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
        # Outcome heads predict the next step from the current latent/action.
        self.reward_head = _MLP(self.feat_dim + ACTION_DIM, units,
                                TWOHOT_BINS)
        self.cont_head = _MLP(self.feat_dim + ACTION_DIM, units, 1)
        # Correct terminal upweighting whenever continuation is consumed.
        self._cont_weight = 1.0 + float(getattr(
            cfg, "wm_cont_terminal_weight", 9.0))
        # Track unbiased and sampled terminal rates to expose replay skew.
        self.register_buffer("_term_env", torch.zeros(()))
        self.register_buffer("_term_batch", torch.zeros(()))
        self.register_buffer("_term_inited", torch.zeros(()))
        # Reconstruct agent state so the latent retains nonvisual information.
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
        """Return the continuation-logit correction for sampling bias.

        log(w) undoes the terminal upweighting; log(odds_env/odds_batch)
        corrects the prior shift introduced by protected replay sampling. The
        clamp prevents the calibration from adding unbounded confidence. It
        does not correct covariate shift.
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
        are [B,T]; weight 0 masks a step out of every loss term.
        `unbiased` [B,T] marks rows drawn WITHOUT the protected
        reservoir's over-sampling; they are what the world's terminal
        rate is estimated from. Defaults to `weight`.
        Returns (loss tensor, metrics dict of floats, post_states dict
        with deter/stoch flattened to [B*T, ...] and detached).
        """

        # Read-only probes must not update running statistics. Capture the
        # gradient state before entering any no-grad blocks below.
        learning = torch.is_grad_enabled()
        action = batch["action"].float()
        is_first = batch["is_first"]
        b, t = action.shape[0], action.shape[1]
        device = action.device
        w = weight.float()
        denom = w.sum().clamp(min=1.0)

        # Replay row t stores the action chosen at observation t. Condition
        # each posterior on row t-1's action, which produced observation t.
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

        # The vector reconstruction target keeps agent state available to the
        # policy after the encoder embedding is compressed into the latent.
        vec_target = batch["vec"].float()
        vec_loss = ((self.vec_head(feats) - vec_target) ** 2).sum(-1)

        # Predict row t+1 outcomes from (latent_t, action_t). A new-episode
        # seam is not a transition and contributes no outcome loss.
        head_in = torch.cat([feats, action], -1)
        reward_scale = float(getattr(self.cfg, "wm_reward_scale", 1.0))
        cont_scale = float(getattr(self.cfg, "wm_cont_scale", 1.0))
        if t > 1:
            r_next = rewards.float()[:, 1:]
            term_next = terminals.float()[:, 1:]
            w_out = (w[:, :-1] * w[:, 1:]
                     * (1.0 - is_first[:, 1:].float()))
            out_denom = w_out.sum().clamp(min=1.0)
            # Train both heads on the full batch. Use the unbiased subset only
            # to estimate the environment's terminal rate for calibration.
            w_cont = w_out * (unbiased[:, 1:].float()
                              if unbiased is not None else 1.0)
            cont_denom = w_cont.sum().clamp(min=1.0)
            out_in = head_in[:, :-1]
            # No magnitude upweighting: a CE weighted by |target| shifts
            # the head's implied distribution toward large rewards with
            # no de-bias at decode time, and that optimism flows straight
            # into imagined returns (the continuation head's upweighting
            # keeps its explicit cont_bias correction; the reward head
            # had none). Symlog two-hot already handles the scale.
            rew_target = self.twohot.encode(r_next)
            reward_loss = -(
                rew_target
                * torch.log_softmax(self.reward_head(out_in), -1)).sum(-1)
            # Upweight rare terminal rows for the continuation head.
            cont_weight = 1.0 + (self._cont_weight - 1.0) * term_next
            # Estimate the two terminal priors used for calibration.
            with torch.no_grad():
                if learning:
                    u_denom = w_cont.sum()
                    if u_denom > 0:
                        # Compare the unbiased environment rate with the full
                        # batch rate seen by the continuation head.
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

        # Pixel reconstruction sums over many values, so scale the compact
        # vector target explicitly to keep it represented in shared gradients.
        vec_scale = float(getattr(self.cfg, "wm_vec_scale", 10.0))
        step_loss = recon_loss + vec_scale * vec_loss + kl_loss
        model_loss = (step_loss * w).sum() / denom + outcome_loss

        # RND predicts a frozen projection of detached latent/action pairs, so
        # curiosity measures rather than reshapes the representation.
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
            # Full-batch terminal rate makes protected-sampling skew visible.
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

        Terminal rows are upweighted during training, so `cont_bias` restores
        their prior odds before the probability is consumed.
        """

        x = torch.cat([feats, action], -1)
        return torch.sigmoid(self.cont_head(x).squeeze(-1)
                             + self.cont_bias())

    def novelty(self, feats: torch.Tensor,
                action: torch.Tensor) -> torch.Tensor:
        """Excess RND error over its running mean, in mean units, [0, 5].

        CENTERED deliberately: the previous ratio form paid every
        familiar transition ~0.3-1.0 forever (the mean of err/mean is 1
        by construction), a per-step existence subsidy ~25x the step
        cost that made any safe repetitive behavior — wall pushing
        included — a stable optimum of imagination. Only above-average
        surprise pays now; mastered transitions pay zero, and the bonus
        anneals itself as the predictor's error distribution tightens.
        The collapse the old comment feared is the intended end state —
        directed exploration now lives in the frontier-leg bursts, not
        in a permanent bath.
        """

        x = torch.cat([feats, action], -1)
        err = ((self.rnd_pred(x) - self.rnd_target(x)) ** 2).mean(-1)
        if not bool(self._rnd_inited):
            return torch.zeros_like(err)
        mean = self._rnd_mean.clamp(min=RND_FLOOR)
        return ((err - mean) / mean).clamp(0.0, RND_CLIP)

    def imagine(self, actor_fn, start_states: dict, horizon: int) -> dict:
        """Roll the PRIOR for `horizon` steps from detached start states.

        actor_fn(feats [N,F]) -> (action onehot [N,36], extras). Returns
        {feats [H+1,N,F], action [H,N,36], reward [H,N] decoded,
        cont [H,N] probs, novelty [H,N]}. reward[h] and cont[h] are the
        OUTCOME OF ACTION h, read off (feats[h], action[h]) -- the same
        pair the heads trained on, so imagination and training speak one
        language. Novelty is used only during imagination and never enters the
        environment reward.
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
            # Expectation-correct decode: imagination plans by raw-space
            # expected reward, so sparse spikes keep their true weight.
            "reward": self.twohot.decode_expected(self.reward_head(head_in)),
            "cont": torch.sigmoid(self.cont_head(head_in).squeeze(-1)
                                  + self.cont_bias()),
            "novelty": torch.stack(novelties),           # [H,N]
        }


__all__ = ["RND_CLIP", "TWOHOT_BINS", "TwoHot", "WorldModel",
           "symexp_t", "symlog_t"]
