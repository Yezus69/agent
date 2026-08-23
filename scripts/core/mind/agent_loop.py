"""The ONE act path. Practice and evaluation call exactly this code.

The audit's deepest finding was a train/eval contract violation: the
teacher saw mission text, plans, retries and memory; the student saw
pixels and a coarse command; evaluation ran the student alone. Here the
whole agent — world model, actor, reward sense, goal, place memory —
acts through one object, so nothing available in practice can silently
vanish at fresh boot. Anything MindAgent.act reads, it reads in both.

Per decision:
  1. project telemetry through the adapter (GameState),
  2. score the transition with the agent's OWN RewardEngine (reward is
     the agent-environment interface; the same engine runs at eval, so
     the reward input in the observation is honest),
  3. update the place graph and retrieve memory features,
  4. rotate the goal through the Director (reached / hold expired),
  5. build the contract observation (pixels, goal image, vec),
  6. advance the recurrent belief (RSSM posterior) and sample actions,
  7. measure the world model's NOVELTY (normalized RND error) on the
     taken action and bank it into the place graph at the next step (the
     map remembers where the model is surprised — frontier food).

The trainer manages legs (savestate restores) itself (`managed=True`);
the evaluator runs unmanaged: when the environment ends an episode
(death, first scene entry, star), the agent re-begins bookkeeping in
place — the world went on, and so does it.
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
    position: tuple               # telemetry, RECORD ONLY (L-79)
    scene: tuple
    place_key: tuple | None = None  # the graph's visual place identity
    state: GameState = field(repr=False, default=None)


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
        # The leg-start state carries its VIEW when the caller has a
        # frame: L-58's refusal (a goal under the agent's feet is an
        # arrival farm) is judged on it, so a viewless leg start would
        # disarm the refusal exactly where run1 measured the farm.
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
        self.engines[env].begin(state, target=None, goal=goal)
        self._prev_state[env] = state
        self._prev_action[env] = None
        self._is_first[env] = True
        self._pending_restart[env] = False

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
        # THE VIEW (L-79): the one state vector the goal/ring/graph
        # machinery may measure with — a fixed function of the frame the
        # policy also sees. Attached here, on the one act path, so
        # practice and eval carry it identically.
        if state.valid:
            state = replace(state, view=view_vec(pixels))
        if not self.managed and self._pending_restart[env]:
            self.begin_episode(env, state)

        is_first = self._is_first[env]

        # 1. place identity, assigned ONCE per decision and shared by
        # the novelty term, the map, and the minters (rl.view tolerant
        # clustering, L-52).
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
        meta = goal_meta(goal is not None,
                         goal.source if goal is not None else "",
                         self.goal_ticks[env])

        # 4. the contract observation
        vec = build_vec(self._prev_action[env], step.reward, events, meta,
                        memory)
        obs = MindObs(pixels=np.ascontiguousarray(pixels),
                      goal=np.ascontiguousarray(goal_image), vec=vec)

        # 5. belief update + action. The WHOLE torch block is a fault
        # boundary: on this M1 Max a Metal command-buffer fault under
        # full load surfaces as AcceleratorError from WHATEVER op syncs
        # next (run9-smoke1/2 both died here — smoke2 inside the very
        # isfinite() check meant to guard it). The device recovers on
        # later ops, so one faulted decision costs one uniform action
        # and a stale belief, never the run. act_fault_count is the
        # instrument (L-30): climbing continuously = stop the run.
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

        # Commitment burst (L-4): hold a launched heading on the EXECUTED
        # stream. Recorded as executed — the model learns what happened;
        # the actor's imagination gradient never sees it. PRACTICE ONLY:
        # at eval a burst is displacement the policy did not earn (review
        # finding — a neutral actor still scored on bursts alone).
        eps = float(getattr(cfg, "expl_burst_eps", 0.0)) \
            if self.managed else 0.0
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

        if override is not None:            # the teacher's hands win
            if override.get("stick") is not None:
                idx[0] = int(override["stick"])
                idx[3] = 0                  # no stray Z under steering
                self._burst[env] = (0, 0)
            if override.get("A") is not None:
                idx[1] = int(override["A"])
            if override.get("B") is not None:
                idx[2] = int(override["B"])

        # curiosity is banked for the EXECUTED action, not the sampled
        # hypothetical (review finding: teacher-driven envs were mapping
        # novelty for actions that never happened). Same fault boundary
        # as the belief update; a faulted decision banks no novelty.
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
            position=tuple(state.position), scene=tuple(state.scene),
            place_key=place_key, state=state)
        self._prev_action[env] = idx
        self._prev_state[env] = state
        self._is_first[env] = False
        self.tick += 1
        if not self.managed and (step.terminated or step.truncated):
            self._pending_restart[env] = True
        return action

    def recent_deck(self, env: int, scene) -> np.ndarray | None:
        """The env's last ~2 s of same-scene views, spread-filtered — the
        deck evidence a goal or savestate minted NOW starts from (L-24:
        one view is a pose; the recent stream is the coordinate-free
        source of more of them)."""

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
