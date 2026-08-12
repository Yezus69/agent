"""DreamerV3 agent: world model + actor-critic in imagination.

Architecture v3 §5's default learner. Pixels in, factored controller
actions out. Nothing here touches telemetry, savestates, or a game
adapter -- the environment hands it observations and a scalar reward
and takes back action indices.

Shapes: sequences are [B, T, ...] on the way in and get flattened to
[B*T, ...] once inside the world model. Imagination rolls H steps from
every posterior state in the batch.

GOAL CONDITIONING (2026-08-12). An observation may carry a SECOND IMAGE:
the goal. The world model is deliberately not told about it -- dynamics
do not depend on what the agent wants -- so the RSSM and decoder are
unchanged and one world model serves every goal. The goal is embedded by
the shared encoder into a small context vector (nets.GoalContext) and
concatenated onto the features that the reward head, the continue head,
the critic and the actor read. It is held constant through an
imagination rollout, because an imagined trajectory is a trajectory
toward one goal.

HINDSIGHT arrives through an INJECTED RELABELLER, the same way VecEnv is
handed a pool factory. This module cannot compute a goal-conditioned
reward -- that needs the environment's own state, which is on the other
side of the ring boundary (v3 rule 4). So it hands the relabeller the
ADDRESSES it sampled and gets back arrays: which frame of the window is
the goal, what each step's reward was for that goal, and where the goal
was reached. It never learns what any of those numbers mean, and
tests/test_rl_ring2.py proves statically that it never imports anything
that could tell it.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from rl.learner.nets import (
    RSSM,
    Actor,
    BinaryHead,
    ConvDecoder,
    ConvEncoder,
    GoalContext,
    ReturnNormalizer,
    TwoHotHead,
    categorical_kl,
    preprocess_images,
)
from rl.learner.replay import SequenceReplay


def enable_fast_matmul() -> None:
    """TF32 + cudnn autotuning. Standard, and worth ~1.3x on the 4090."""

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True


def resolve_device(request: str) -> str:
    """Pick a device. "auto" selects a 4090 BY NAME (findings.md trap:
    the 2080 Ti is the monitor GPU and must never be trained on)."""

    if request != "auto":
        return request
    if not torch.cuda.is_available():
        return "cpu"
    best: tuple[int, int] | None = None
    for ordinal in range(torch.cuda.device_count()):
        if "4090" not in torch.cuda.get_device_name(ordinal):
            continue
        free, _total = torch.cuda.mem_get_info(ordinal)
        if best is None or free > best[0]:
            best = (free, ordinal)
    if best is None:
        raise RuntimeError(
            "no RTX 4090 visible to torch; refusing to train on the "
            "monitor GPU (set device explicitly to override)")
    return f"cuda:{best[1]}"


class WorldModel(nn.Module):
    def __init__(self, config, action_dim: int):
        super().__init__()
        size = int(config.obs_size)
        self.encoder = ConvEncoder(size, depth=int(config.wm_cnn_depth))
        self.rssm = RSSM(
            embed_dim=self.encoder.out_dim,
            action_dim=action_dim,
            deter=int(config.wm_deter),
            stoch=int(config.wm_stoch),
            classes=int(config.wm_classes),
            units=int(config.wm_units),
        )
        feature_dim = self.rssm.feature_dim
        self.decoder = ConvDecoder(
            feature_dim, size, depth=int(config.wm_cnn_depth),
            stages=self.encoder.stages,
            out_resolution=self.encoder.out_resolution)
        # The goal conditions only what depends on it. `context_dim` is 0
        # when the run is not goal-conditioned, and every head below then
        # has exactly the width it had before goals existed -- so an old
        # checkpoint still loads.
        self.goal_context = (GoalContext(self.encoder.out_dim,
                                         int(config.wm_units))
                             if bool(getattr(config, "goal_conditioned", False))
                             else None)
        self.context_dim = 0 if self.goal_context is None \
            else int(self.goal_context.dim)
        head_dim = feature_dim + self.context_dim
        self.head_dim = head_dim
        self.reward_head = TwoHotHead(head_dim, int(config.wm_units))
        self.continue_head = BinaryHead(head_dim, int(config.wm_units))
        self.kl_free = float(config.wm_kl_free)
        self.kl_dyn_scale = float(config.wm_kl_dyn_scale)
        self.kl_rep_scale = float(config.wm_kl_rep_scale)

    # -- the goal side ---------------------------------------------------
    def context(self, goal_images: torch.Tensor,
                has_goal: torch.Tensor) -> torch.Tensor | None:
        """Embed a batch of goal images into the heads' context vector."""

        if self.goal_context is None:
            return None
        embed = self.encoder(preprocess_images(goal_images))
        return self.goal_context(embed, has_goal)

    @staticmethod
    def conditioned(features: torch.Tensor,
                    context: torch.Tensor | None) -> torch.Tensor:
        """Features the goal-dependent heads read. Identity without a goal."""

        if context is None:
            return features
        return torch.cat([features, context.to(features.dtype)], dim=-1)

    def observe(self, images: torch.Tensor, actions: torch.Tensor,
                is_first: torch.Tensor) -> tuple:
        """Roll the posterior over a [B, T] batch. Returns (post, prior)."""

        batch, length = images.shape[0], images.shape[1]
        flat = preprocess_images(images.reshape(batch * length,
                                                *images.shape[2:]))
        embed = self.encoder(flat).reshape(batch, length, -1)
        state = self.rssm.initial(batch, images.device)
        posts, priors = [], []
        for step in range(length):
            state, prior = self.rssm.obs_step(
                state, actions[:, step], embed[:, step], is_first[:, step])
            posts.append(state)
            priors.append(prior)
        stack = lambda rows, key: torch.stack(  # noqa: E731
            [row[key] for row in rows], dim=1)
        post = {key: stack(posts, key) for key in ("deter", "stoch", "logits")}
        prior = {key: stack(priors, key) for key in ("deter", "stoch", "logits")}
        return post, prior

    def loss(self, batch: dict) -> tuple:
        images = batch["obs"]
        b, t = images.shape[0], images.shape[1]
        post, prior = self.observe(images, batch["action"], batch["is_first"])
        features = self.rssm.features(
            {"deter": post["deter"].reshape(b * t, -1),
             "stoch": post["stoch"].reshape(b * t, -1)})

        # ONE goal per sampled sequence, broadcast over its steps. Per-step
        # goals would multiply the encoder's work by the sequence length
        # for no gain: a window is a stretch of pursuing one thing.
        context = self.context(batch["goal"], batch["has_goal"]) \
            if "goal" in batch else None
        flat_context = None if context is None else \
            context.unsqueeze(1).expand(b, t, -1).reshape(b * t, -1)
        conditioned = self.conditioned(features, flat_context)

        recon = self.decoder(features)
        target = preprocess_images(images.reshape(b * t, *images.shape[2:]))
        image_loss = 0.5 * ((recon.float() - target.float()) ** 2) \
            .flatten(1).sum(-1)

        reward_loss = self.reward_head.loss(conditioned,
                                            batch["reward"].reshape(b * t))
        continue_target = 1.0 - batch["is_terminal"].float().reshape(b * t)
        continue_loss = self.continue_head.loss(conditioned, continue_target)

        post_logits = post["logits"].reshape(b * t, -1, self.rssm.classes)
        prior_logits = prior["logits"].reshape(b * t, -1, self.rssm.classes)
        dyn = categorical_kl(post_logits.detach(), prior_logits)
        rep = categorical_kl(post_logits, prior_logits.detach())
        dyn_loss = torch.clamp(dyn, min=self.kl_free)
        rep_loss = torch.clamp(rep, min=self.kl_free)

        total = (image_loss + reward_loss + continue_loss
                 + self.kl_dyn_scale * dyn_loss
                 + self.kl_rep_scale * rep_loss).mean()
        metrics = {
            "wm_loss": float(total.detach()),
            "wm_image": float(image_loss.mean().detach()),
            "wm_reward": float(reward_loss.mean().detach()),
            "wm_continue": float(continue_loss.mean().detach()),
            "wm_kl_dyn": float(dyn.mean().detach()),
            "wm_kl_rep": float(rep.mean().detach()),
        }
        # Imagination runs in fp32 outside the autocast region, so the
        # start states leave the world model as fp32. The goal context
        # rides along and stays FIXED for the whole rollout.
        start = {"deter": post["deter"].reshape(b * t, -1).detach().float(),
                 "stoch": post["stoch"].reshape(b * t, -1).detach().float()}
        if flat_context is not None:
            start["context"] = flat_context.detach().float()
        return total, start, metrics


class DreamerAgent:
    """The learner the practice runner and the claim runner both drive."""

    def __init__(self, config, action_spec, device: str | None = None,
                 seed: int = 0, relabeler=None, goal_images=None):
        self.config = config
        self.action_spec = action_spec
        self.device = torch.device(device or resolve_device(config.device))
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        if self.device.type == "cuda":
            enable_fast_matmul()

        action_dim = action_spec.onehot_dim
        self.world_model = WorldModel(config, action_dim).to(self.device)
        feature_dim = self.world_model.head_dim
        self.actor = Actor(feature_dim, action_spec.cardinalities,
                           units=int(config.wm_units)).to(self.device)
        self.critic = TwoHotHead(feature_dim, int(config.wm_units)) \
            .to(self.device)
        self.slow_critic = TwoHotHead(feature_dim, int(config.wm_units)) \
            .to(self.device)
        self.slow_critic.load_state_dict(self.critic.state_dict())
        for parameter in self.slow_critic.parameters():
            parameter.requires_grad_(False)
        self.return_norm = ReturnNormalizer(
            low=float(config.ac_return_pct_low),
            high=float(config.ac_return_pct_high)).to(self.device)

        self.wm_optimizer = torch.optim.Adam(
            self.world_model.parameters(), lr=float(config.wm_lr),
            eps=float(config.wm_eps))
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=float(config.ac_lr),
            eps=float(config.ac_eps))
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(), lr=float(config.ac_lr),
            eps=float(config.ac_eps))

        self.replay = SequenceReplay(
            n_envs=int(config.n_envs),
            capacity=max(int(config.batch_length) * 4,
                         int(config.replay_capacity) // int(config.n_envs)),
            obs_shape=(int(config.obs_size), int(config.obs_size), 3),
            n_heads=action_spec.n_heads)

        self.state = self.world_model.rssm.initial(int(config.n_envs),
                                                   self.device)
        self.prev_action = torch.zeros(int(config.n_envs), action_dim,
                                       device=self.device)
        self.env_steps = 0
        self.train_steps = 0
        self.autocast = (self.device.type == "cuda")
        # INJECTED, never imported. `relabeler.relabel(envs, rows,
        # is_first)` answers "for these exact stored steps, what is the
        # goal and what were the rewards?" -- the only question this
        # module cannot answer for itself without crossing the ring
        # boundary. None means "train on the rewards as they were stored".
        self.relabeler = relabeler
        # A plain uint8 image array the owner keeps: goals that did not
        # come from the sampled window itself are an index into it.
        self.goal_images = goal_images
        self.relabels = 0

    # -- acting ---------------------------------------------------------
    @torch.no_grad()
    def act(self, observations, valid: np.ndarray, is_first: np.ndarray,
            greedy: bool = False) -> np.ndarray:
        """-> [n_envs, n_heads] action indices. Invalid envs get neutral."""

        n_envs = len(observations)
        self._ensure_state(n_envs)
        actions = np.zeros((n_envs, self.action_spec.n_heads), dtype=np.int64)
        indices = [i for i in range(n_envs) if valid[i] and observations[i]
                   is not None]
        if not indices:
            return actions
        pixels = np.stack([observations[i].pixels for i in indices])
        images = torch.from_numpy(pixels).to(self.device)
        goal_pixels, has_goal = self._goal_batch(
            [observations[i] for i in indices], pixels.shape)
        with torch.autocast("cuda", dtype=torch.bfloat16,
                            enabled=self.autocast):
            embed = self.world_model.encoder(preprocess_images(images))
            select = torch.as_tensor(indices, device=self.device)
            sub_state = {key: value[select]
                         for key, value in self.state.items()}
            first = torch.as_tensor(is_first[indices], device=self.device)
            post, _prior = self.world_model.rssm.obs_step(
                sub_state, self.prev_action[select], embed, first)
            features = self.world_model.rssm.features(post)
            context = self.world_model.context(goal_pixels, has_goal) \
                if goal_pixels is not None else None
            onehot, chosen, _logprob, _entropy = self.actor.sample(
                self.world_model.conditioned(features, context).float(),
                greedy=greedy)
        for key in ("deter", "stoch", "logits"):
            self.state[key][select] = post[key].to(self.state[key].dtype)
        self.prev_action[select] = onehot.to(self.prev_action.dtype)
        actions[indices] = chosen.cpu().numpy()
        return actions

    def _goal_batch(self, observations, shape) -> tuple:
        """Goal images for a list of observations, plus a present/absent mask.

        An observation with no goal contributes a zero image and a False
        flag, and the context module substitutes its learned "no goal"
        token -- so an unconditioned episode is an ordinary input rather
        than a branch in the caller.
        """

        if self.world_model.goal_context is None:
            return None, None
        goals = np.zeros(shape, dtype=np.uint8)
        present = np.zeros(shape[0], dtype=bool)
        for row, observation in enumerate(observations):
            goal = getattr(observation, "goal", None)
            if goal is not None:
                goals[row] = goal
                present[row] = True
        return (torch.from_numpy(goals).to(self.device),
                torch.from_numpy(present).to(self.device))

    def _ensure_state(self, n_envs: int) -> None:
        """Size the per-env latent buffers to whoever is calling act()."""

        if self.state["deter"].shape[0] == n_envs:
            return
        self.state = self.world_model.rssm.initial(n_envs, self.device)
        self.prev_action = torch.zeros(
            n_envs, self.action_spec.onehot_dim, device=self.device)

    def reset_latent(self, env_index: int) -> None:
        for key, value in self.state.items():
            value[env_index] = 0.0
        self.prev_action[env_index] = 0.0

    # -- learning ---------------------------------------------------------
    def observe(self, env_index: int, obs, action_indices: np.ndarray,
                reward: float, is_first: bool, is_terminal: bool,
                goal_ref: int = -1) -> int:
        """Store one step. Returns the slot, so an owner can mirror it."""

        slot = self.replay.add(env_index, obs.pixels, action_indices, reward,
                               is_first, is_terminal, goal_ref)
        self.env_steps += 1
        return slot

    def ready(self) -> bool:
        """True when replay holds at least one sampleable sequence.

        The prefill schedule belongs to the practice runner, which is
        the thing that counts vec-steps.
        """

        return self.replay.can_sample(int(self.config.batch_length))

    def _goals_for(self, raw: dict) -> tuple:
        """Resolve this batch's goals, relabelling in hindsight if asked.

        Returns (goal_images [B,H,W,3] uint8, has_goal [B] bool, reward
        [B,T], is_terminal [B,T], relabelled [B]). A hindsight goal is a
        frame from the sampled window itself, so it is gathered straight
        out of `raw["obs"]` and costs no memory anywhere.
        """

        obs = raw["obs"]
        batch = obs.shape[0]
        goals = np.zeros((batch,) + obs.shape[2:], dtype=np.uint8)
        present = np.zeros(batch, dtype=bool)
        reward, terminal = raw["reward"], raw["is_terminal"]
        relabelled = np.zeros(batch, dtype=bool)
        if self.world_model.goal_context is None:
            return None, None, reward, terminal, relabelled

        if self.relabeler is not None:
            answer = self.relabeler.relabel(raw["envs"], raw["rows"],
                                            raw["is_first"])
            reward = answer["reward"]
            terminal = answer["terminal"]
            relabelled = answer["relabelled"]
            for row in range(batch):
                inside = int(answer["goal_row"][row])
                if inside >= 0:
                    goals[row] = obs[row, inside]
                    present[row] = True
                    continue
                stored = int(answer["goal_bank"][row])
                if stored >= 0 and self.goal_images is not None \
                        and stored < len(self.goal_images):
                    goals[row] = self.goal_images[stored]
                    present[row] = True
        else:
            # No relabeller: honour whatever goal each step was stored
            # with, using the rewards exactly as they were recorded.
            stored_refs = raw["goal_ref"][:, 0]
            for row in range(batch):
                stored = int(stored_refs[row])
                if stored >= 0 and self.goal_images is not None \
                        and stored < len(self.goal_images):
                    goals[row] = self.goal_images[stored]
                    present[row] = True
        self.relabels += int(relabelled.sum())
        return goals, present, reward, terminal, relabelled

    def train_step(self) -> dict:
        started = time.perf_counter()
        raw = self.replay.sample(int(self.config.batch_size),
                                 int(self.config.batch_length), self.rng)
        goals, has_goal, reward, is_terminal, relabelled = self._goals_for(raw)
        batch = {
            "obs": torch.from_numpy(raw["obs"]).to(self.device),
            "action": torch.from_numpy(
                self.action_spec.onehot(raw["action"])).to(self.device),
            "reward": torch.from_numpy(reward).to(self.device),
            "is_first": torch.from_numpy(raw["is_first"]).to(self.device),
            "is_terminal": torch.from_numpy(is_terminal).to(self.device),
        }
        if goals is not None:
            batch["goal"] = torch.from_numpy(goals).to(self.device)
            batch["has_goal"] = torch.from_numpy(has_goal).to(self.device)
        metrics: dict = {}

        with torch.autocast("cuda", dtype=torch.bfloat16,
                            enabled=self.autocast):
            wm_loss, start, wm_metrics = self.world_model.loss(batch)
        self.wm_optimizer.zero_grad(set_to_none=True)
        wm_loss.backward()
        wm_norm = nn.utils.clip_grad_norm_(self.world_model.parameters(),
                                           float(self.config.wm_clip))
        self.wm_optimizer.step()
        metrics.update(wm_metrics)
        metrics["wm_grad_norm"] = float(wm_norm)

        metrics.update(self._train_actor_critic(start))
        self._update_slow_critic()
        self.train_steps += 1
        metrics["train_s"] = round(time.perf_counter() - started, 4)
        metrics["train_steps"] = self.train_steps
        metrics["env_steps"] = self.env_steps
        metrics["replay_size"] = len(self.replay)
        if has_goal is not None:
            metrics["goal_fraction"] = float(has_goal.mean())
            metrics["relabelled_fraction"] = float(relabelled.mean())
            metrics["batch_reward"] = float(reward.mean())
        return metrics

    def _imagine(self, start: dict, horizon: int) -> tuple:
        state = {"deter": start["deter"], "stoch": start["stoch"]}
        # ONE goal for the whole imagined trajectory. Nothing the actor
        # does inside a rollout can change what it is trying to bring
        # about, so the context is a constant here by construction.
        context = start.get("context")
        states = [state]
        logprobs, entropies = [], []
        for _ in range(horizon):
            features = self.world_model.conditioned(
                self.world_model.rssm.features(state).float(), context)
            onehot, _indices, logprob, entropy = self.actor.sample(features)
            logprobs.append(logprob)
            entropies.append(entropy)
            state = self.world_model.rssm.img_step(
                {"deter": state["deter"], "stoch": state["stoch"],
                 "logits": None}, onehot.to(state["deter"].dtype))
            state = {"deter": state["deter"].detach(),
                     "stoch": state["stoch"].detach()}
            states.append(state)
        features = torch.stack(
            [self.world_model.conditioned(
                self.world_model.rssm.features(s).float(), context)
             for s in states], dim=0)
        return features, torch.stack(logprobs, 0), torch.stack(entropies, 0)

    def _train_actor_critic(self, start: dict) -> dict:
        config = self.config
        horizon = int(config.wm_horizon)
        gamma = float(config.gamma)
        lam = float(config.ac_lambda)

        features, logprobs, entropies = self._imagine(start, horizon)
        with torch.no_grad():
            reward = self.world_model.reward_head.mean(features)
            cont = self.world_model.continue_head.probs(features)
        value = self.critic.mean(features)

        # lambda-returns over the imagined rollout, computed on detached
        # values: these are TARGETS, never a gradient path into the critic.
        value_target = value.detach()
        discount = cont[1:] * gamma
        rows = []
        running = value_target[-1]
        for step in reversed(range(horizon)):
            running = reward[step + 1] + discount[step] * (
                (1.0 - lam) * value_target[step + 1] + lam * running)
            rows.append(running)
        returns = torch.stack(list(reversed(rows)), dim=0)

        # DreamerV3's trajectory weight: discounted survival probability.
        weight = (torch.cumprod(gamma * cont, dim=0) / gamma).detach()[:-1]

        offset, scale = self.return_norm.update(returns)
        advantage = ((returns - value[:-1].detach()) / scale).detach()
        actor_loss = -(logprobs * advantage * weight).mean() \
            - float(config.ac_entropy) * (entropies * weight).mean()
        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        actor_norm = nn.utils.clip_grad_norm_(self.actor.parameters(),
                                              float(config.ac_clip))
        self.actor_optimizer.step()

        critic_features = features[:-1].detach()
        critic_loss = self.critic.loss(critic_features, returns)
        with torch.no_grad():
            slow_logits = self.slow_critic.logits(critic_features)
        critic_loss = critic_loss + self.critic.loss_against(
            critic_features, slow_logits)
        critic_loss = (critic_loss * weight).mean()
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        critic_norm = nn.utils.clip_grad_norm_(self.critic.parameters(),
                                               float(config.ac_clip))
        self.critic_optimizer.step()

        return {
            "actor_loss": float(actor_loss.detach()),
            "critic_loss": float(critic_loss.detach()),
            "actor_entropy": float(entropies.mean().detach()),
            "imag_reward": float(reward.mean()),
            "imag_return": float(returns.mean()),
            "imag_value": float(value.mean().detach()),
            "return_scale": float(scale),
            "return_offset": float(offset),
            "actor_grad_norm": float(actor_norm),
            "critic_grad_norm": float(critic_norm),
        }

    @torch.no_grad()
    def _update_slow_critic(self) -> None:
        rate = float(self.config.ac_slow_rate)
        for slow, fast in zip(self.slow_critic.parameters(),
                              self.critic.parameters()):
            slow.mul_(1.0 - rate).add_(rate * fast)

    # -- persistence -------------------------------------------------------
    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "config": self.config.to_dict(),
            "goal_conditioned": bool(
                self.world_model.goal_context is not None),
            "action_spec": {"head_names": self.action_spec.head_names,
                            "cardinalities": self.action_spec.cardinalities},
            "world_model": self.world_model.state_dict(),
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "slow_critic": self.slow_critic.state_dict(),
            "return_norm": self.return_norm.state_dict(),
            "wm_optimizer": self.wm_optimizer.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "env_steps": self.env_steps,
            "train_steps": self.train_steps,
        }, path)
        return path

    def load(self, path: Path, *, weights_only_ok: bool = False) -> dict:
        checkpoint = torch.load(Path(path), map_location=self.device,
                                weights_only=False)
        spec = checkpoint.get("action_spec", {})
        if tuple(spec.get("cardinalities", ())) != \
                tuple(self.action_spec.cardinalities):
            raise ValueError(
                "checkpoint action space differs from this agent's")
        stored_goal = bool(checkpoint.get("goal_conditioned", False))
        if stored_goal != (self.world_model.goal_context is not None):
            raise ValueError(
                f"checkpoint has goal_conditioned={stored_goal} and this "
                f"agent has goal_conditioned={not stored_goal}; the heads "
                f"are different widths, so set the config to match")
        self.world_model.load_state_dict(checkpoint["world_model"])
        self.actor.load_state_dict(checkpoint["actor"])
        self.critic.load_state_dict(checkpoint["critic"])
        self.slow_critic.load_state_dict(checkpoint["slow_critic"])
        self.return_norm.load_state_dict(checkpoint["return_norm"])
        if not weights_only_ok:
            self.wm_optimizer.load_state_dict(checkpoint["wm_optimizer"])
            self.actor_optimizer.load_state_dict(
                checkpoint["actor_optimizer"])
            self.critic_optimizer.load_state_dict(
                checkpoint["critic_optimizer"])
        self.env_steps = int(checkpoint.get("env_steps", 0))
        self.train_steps = int(checkpoint.get("train_steps", 0))
        return checkpoint


__all__ = ["DreamerAgent", "WorldModel", "resolve_device"]
