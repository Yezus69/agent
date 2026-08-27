"""The single action path shared by training and evaluation.

Each decision scores the last transition, updates place memory and the current
goal, builds the policy observation, advances the world-model belief, and
samples an action. Training may manage savestate legs around this path;
evaluation calls the same path from fresh boots.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace

import numpy as np
import torch

from mind.obs import (
    ACTION_DIM,
    EVENTS_DIM,
    MindObs,
    build_vec,
    downscale,
    goal_meta,
    indices_to_action,
    onehot_action,
)
from rl.adapter import GameState
from rl.reward import RewardEngine, RewardSpec
from rl.view import deck_extend, view_vec
from sm64rl.env.actions import FactoredAction

#: Recent same-scene views kept per env — the deck evidence a minted
#: goal or savestate starts from (~2 s at 10 Hz).
_RECENT_VIEWS = 20


@dataclass
class StepRecord:
    """Everything the trainer stores about one acted decision."""

    pixels: np.ndarray
    goal_ref: int
    vec: np.ndarray
    action: np.ndarray            # 5 head indices, int16
    is_first: bool
    reward: float
    base: float                   # reward minus its goal terms (for HER)
    terminated: bool
    truncated: bool
    reason: str
    components: dict
    scene: tuple
    place_key: tuple | None = None  # the graph's visual place identity
    state: GameState = field(repr=False, default=None)
    prev_view: np.ndarray | None = field(repr=False, default=None)
    prev_scene: tuple | None = None


class MindAgent:
    """The whole agent behind one act() call."""

    def __init__(self, cfg, wm, ac, graph, director, adapter, device,
                 novelty, scenes, goal_potential, managed: bool) -> None:
        self.cfg = cfg
        self.wm = wm
        self.ac = ac
        self.graph = graph
        self.director = director
        self.adapter = adapter
        self.device = device
        self.managed = bool(managed)
        n = int(cfg.n_envs)
        self.n_envs = n
        spec = RewardSpec.from_config(cfg)
        self.engines = [RewardEngine(spec, novelty=novelty, scenes=scenes,
                                     goal_potential=goal_potential)
                        for _ in range(n)]
        self.rssm = wm.initial(n, device)
        self._zero_goal = np.zeros((cfg.obs_size, cfg.obs_size, 3),
                                   dtype=np.uint8)
        self._prev_action: list[np.ndarray | None] = [None] * n
        self._prev_state: list[GameState | None] = [None] * n
        self._recent_views: list[deque] = [deque(maxlen=_RECENT_VIEWS)
                                           for _ in range(n)]
        self._pending_novelty: list[float | None] = [None] * n
        self._burst: list[tuple[int, int]] = [(0, 0)] * n   # (stick, left)
        self._rngs = [np.random.default_rng(cfg.seed * 577 + i)
                      for i in range(n)]
        self._probe = [False] * n
        self._frontier = [False] * n
        self._is_first = [True] * n
        self._pending_restart = [False] * n
        self.goal_ref = [-1] * n
        self.goal = [None] * n
        self.goal_ticks = [0] * n
        self.records: list[StepRecord | None] = [None] * n
        self.tick = 0

    # -- lifecycle -------------------------------------------------------
    def reset_env(self, env: int) -> None:
        """A teleport has no history: zero the belief, forget the leg."""

        fresh = self.wm.initial(1, self.device)
        for key in self.rssm:
            self.rssm[key][env:env + 1] = fresh[key]
        self._prev_action[env] = None
        self._prev_state[env] = None
        self._recent_views[env].clear()
        self._pending_novelty[env] = None
        self._burst[env] = (0, 0)        # a teleport ends any launched burst
        self._is_first[env] = True
        self._pending_restart[env] = False
        self.records[env] = None

    def begin_episode(self, env: int, state: GameState,
                      frame: np.ndarray | None = None) -> None:
        # Derive the initial view when possible so goal selection can reject an
        # already-satisfied goal.
        if frame is not None and state.view is None:
            pixels = (frame if frame.shape[:2]
                      == (self.cfg.obs_size, self.cfg.obs_size)
                      else downscale(frame, self.cfg.obs_size))
            state = replace(state, view=view_vec(pixels))
        self._burst[env] = (0, 0)     # a respawn ends any launched burst
        self.graph.begin_episode(env)
        goal_ref, goal = (-1, None)
        if self.director is not None:
            goal_ref, goal = self.director.choose_goal(env, state)
        self.goal_ref[env], self.goal[env] = goal_ref, goal
        self.goal_ticks[env] = 0
        self.engines[env].begin(state, goal=goal)
        self._prev_state[env] = state
        self._prev_action[env] = None
        self._is_first[env] = True
        self._pending_restart[env] = False

    def set_probe(self, env: int, on: bool) -> None:
        """A probe leg measures the student alone: no practice bursts."""

        self._probe[int(env)] = bool(on)

    def set_spawn_leg(self, env: int, on: bool) -> None:
        """Whether this leg plays from the game's canonical start."""

        self.engines[int(env)].spawn_leg = bool(on)

    def set_frontier_leg(self, env: int, on: bool) -> None:
        """A frontier leg starts at the deepest known rungs and explores
        harder: ordinary policy exploration never cracks the terrain
        past them."""

        self._frontier[int(env)] = bool(on)

    # -- the one act path --------------------------------------------------
    def act(self, env: int, frame_raw: np.ndarray, sample,
            rng=None, override: dict | None = None) -> FactoredAction:
        """`override` ({'stick'|'A'|'B': value|None}) lands on the
        EXECUTED stream — the teacher's hands, like the bursts: recorded
        as what happened, invisible to the imagination gradient. Eval
        never passes one."""
        cfg = self.cfg
        state = self.adapter.read(sample)
        pixels = (frame_raw if frame_raw.shape[:2] ==
                  (cfg.obs_size, cfg.obs_size)
                  else downscale(frame_raw, cfg.obs_size))
        # Derive visual state from the same frame the policy sees.
        if state.valid:
            state = replace(state, view=view_vec(pixels))
        if not self.managed and self._pending_restart[env]:
            self.begin_episode(env, state)

        is_first = self._is_first[env]

        # Assign place identity once and share it across memory and reward.
        place_key = self.graph.key(state)

        # 2. the agent's own reward sense (same engine at train and eval)
        step = self.engines[env].step(state, place_key=place_key)
        components = step.components
        died = "death" in components
        events = np.array([float(died),
                           float("scene" in components),
                           float(components.get("counter", 0.0) > 0.0),
                           float(is_first)], dtype=np.float32)
        assert events.shape == (EVENTS_DIM,)

        # 3. memory: observe, then retrieve
        self.graph.observe(env, self._prev_state[env], state, died,
                           int(components.get("counter", 0.0) > 0.0),
                           self._pending_novelty[env], self.tick,
                           key=place_key)
        memory = self.graph.features(env, state, key=place_key)
        if state.view is not None:
            self._recent_views[env].append(
                (tuple(state.scene), state.view))

        # 3. goal rotation (reached once per goal, or hold expired)
        reached = "goal" in components
        self.goal_ticks[env] += 1
        if self.director is not None and self.goal[env] is not None:
            switched = self.director.maybe_switch_goal(
                env, state, reached, self.goal_ticks[env])
            if switched is not None:
                self.goal_ref[env], self.goal[env] = switched
                self.goal_ticks[env] = 0
                self.engines[env].set_goal(self.goal[env])
        elif self.director is not None and self.goal[env] is None:
            self.goal_ref[env], self.goal[env] = \
                self.director.choose_goal(env, state)
            if self.goal[env] is not None:
                self.goal_ticks[env] = 0
                self.engines[env].set_goal(self.goal[env])

        goal = self.goal[env]
        goal_image = (self.director.bank.image(self.goal_ref[env])
                      if goal is not None and self.director is not None
                      else self._zero_goal)
        meta = goal_meta(goal is not None, self.goal_ticks[env])

        # 4. policy observation
        vec = build_vec(self._prev_action[env], step.reward, events, meta,
                        memory)
        obs = MindObs(pixels=np.ascontiguousarray(pixels),
                      goal=np.ascontiguousarray(goal_image), vec=vec)

        # 5. Treat the full device forward pass as one fault boundary. On a
        # transient runtime error, keep the old belief and execute a random
        # fallback action while incrementing `act_fault_count`.
        feats = None
        try:
            with torch.no_grad():
                pix_t = torch.from_numpy(obs.pixels[None]).to(self.device)
                goal_t = torch.from_numpy(obs.goal[None]).to(self.device)
                vec_t = torch.from_numpy(obs.vec[None]).to(self.device)
                embed = self.wm.embed(pix_t, goal_t, vec_t)
                prev = self._prev_action[env]
                prev_onehot = torch.from_numpy(
                    onehot_action(prev)[None] if prev is not None
                    else np.zeros((1, ACTION_DIM), dtype=np.float32)
                ).to(self.device)
                first_t = torch.tensor([is_first], device=self.device)
                slice_state = {k: v[env:env + 1]
                               for k, v in self.rssm.items()}
                new_state = self.wm.obs_step(slice_state, prev_onehot,
                                             embed, first_t)
                for key in self.rssm:
                    self.rssm[key][env:env + 1] = new_state[key]
                feats = torch.cat(
                    [new_state["deter"],
                     new_state["stoch"].reshape(1, -1)], dim=-1)
                indices, _onehot, _ent = self.ac.act(
                    feats, temp=cfg.actor_temp)
            idx = indices.reshape(-1).cpu().numpy().astype(np.int16)
        except RuntimeError:
            self.act_fault_count = getattr(self, "act_fault_count", 0) + 1
            fallback = self._rngs[env]
            idx = np.array(
                [int(fallback.integers(0, size))
                 for size in (25, 2, 2, 2, 5)], dtype=np.int16)
            idx[4] = 0 if not cfg.mind_allow_c else idx[4]

        # A practice-only burst holds a heading on the executed stream. Replay
        # records the resulting action; evaluation and probe legs disable
        # this assistance.
        eps = float(getattr(cfg, "expl_burst_eps", 0.0)) \
            if self.managed and not self._probe[env] else 0.0
        if eps > 0.0 and self._frontier[env]:
            eps = min(1.0, eps * float(
                getattr(cfg, "expl_frontier_scale", 5.0)))
        if eps > 0.0:
            burst_rng = rng if rng is not None else self._rngs[env]
            stick_held, left = self._burst[env]
            if left > 0:
                idx[0] = stick_held
                self._burst[env] = (stick_held, left - 1)
            elif float(burst_rng.random()) < eps:
                direction = int(burst_rng.integers(0, 8))
                stick_held = 1 + direction * 3 + 2      # full magnitude
                hold = int(burst_rng.integers(
                    getattr(cfg, "expl_burst_min", 4),
                    getattr(cfg, "expl_burst_max", 16) + 1))
                idx[0] = stick_held
                self._burst[env] = (stick_held, hold - 1)

        if override is not None:
            if override.get("stick") is not None:
                idx[0] = int(override["stick"])
                idx[3] = 0                  # no stray Z under steering
                self._burst[env] = (0, 0)
            if override.get("A") is not None:
                idx[1] = int(override["A"])
            if override.get("B") is not None:
                idx[2] = int(override["B"])

        # Measure novelty for the executed action, including any teacher
        # override. A faulted forward pass contributes no novelty.
        try:
            if feats is None:
                raise RuntimeError("no feats: act forward faulted")
            with torch.no_grad():
                executed = torch.from_numpy(
                    onehot_action(idx)[None]).to(self.device)
                self._pending_novelty[env] = float(
                    self.wm.novelty(feats, executed).reshape(-1)[0])
        except RuntimeError:
            self._pending_novelty[env] = None

        action = indices_to_action(idx, allow_c=cfg.mind_allow_c)

        # 6. the record the trainer persists (one honest transition)
        self.records[env] = StepRecord(
            pixels=obs.pixels, goal_ref=self.goal_ref[env], vec=vec,
            action=idx, is_first=is_first, reward=float(step.reward),
            base=float(step.reward
                       - components.get("goal", 0.0)
                       - components.get("goal_progress", 0.0)
                       - components.get("goal_carry", 0.0)),
            terminated=bool(step.terminated), truncated=bool(step.truncated),
            reason=step.reason, components=dict(components),
            scene=tuple(state.scene),
            place_key=place_key, state=state,
            prev_view=(self._prev_state[env].view
                       if self._prev_state[env] is not None else None),
            prev_scene=(tuple(self._prev_state[env].scene)
                        if self._prev_state[env] is not None else None))
        self._prev_action[env] = idx
        self._prev_state[env] = state
        self._is_first[env] = False
        self.tick += 1
        if not self.managed and (step.terminated or step.truncated):
            self._pending_restart[env] = True
        return action

    def recent_deck(self, env: int, scene) -> np.ndarray | None:
        """Return a spread-filtered deck of recent same-scene views."""

        scene = tuple(int(v) for v in scene)
        deck = None
        for held_scene, view in reversed(self._recent_views[int(env)]):
            if held_scene != scene:
                continue
            deck = (view[None, :].copy() if deck is None
                    else deck_extend(deck, view, min_gap=0.25, cap=4))
        return deck

    # -- the critic prices candidate goals (the director's value_fn) -----
    def goal_values(self, env: int, goal_images: list) -> np.ndarray | None:
        """V(current belief | each candidate goal), from the live RSSM
        state — learned environment value arbitrating the reasoner's
        proposals at act time. Pure function: the acting state is copied,
        never advanced."""

        record = self.records[env]
        if record is None or not goal_images:
            return None
        count = len(goal_images)
        with torch.no_grad():
            pixels = torch.from_numpy(
                np.repeat(record.pixels[None], count, 0)).to(self.device)
            goals = torch.from_numpy(
                np.stack([np.asarray(g, dtype=np.uint8)
                          for g in goal_images])).to(self.device)
            vec = torch.from_numpy(
                np.repeat(record.vec[None], count, 0)).to(self.device)
            embed = self.wm.embed(pixels, goals, vec)
            prev = self._prev_action[env]
            onehot = (onehot_action(prev) if prev is not None
                      else np.zeros(ACTION_DIM, dtype=np.float32))
            prev_t = torch.from_numpy(
                np.repeat(onehot[None], count, 0)).to(self.device)
            state = {key: value[env:env + 1].repeat(
                count, *([1] * (value.dim() - 1)))
                for key, value in self.rssm.items()}
            post = self.wm.obs_step(
                state, prev_t, embed,
                torch.zeros(count, dtype=torch.bool, device=self.device))
            feats = torch.cat(
                [post["deter"], post["stoch"].reshape(count, -1)], -1)
            return self.ac.value(feats).detach().cpu().numpy()


__all__ = ["MindAgent", "StepRecord"]
