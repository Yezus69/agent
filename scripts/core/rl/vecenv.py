"""The vectorized environment -- the seam everything else plugs into.

Boringly solid on purpose. It owns exactly four things:

  1. the native fleet (sm64rl EnvironmentPool with savestates),
  2. one per-instance phase machine: ANCHOR (the reset script drives) ->
     LOAD (restore an episode start state) -> PLAY (the policy drives),
  3. the pixels the policy sees, downscaled once, here,
  4. the reward, computed from ring-2 telemetry inside this module.

Everything above it -- learner, practice runner, Director, claim runner
-- sees `StepBatch`: pixel observations, scalar rewards, episode flags,
and a SEPARATE named telemetry channel that a policy has no type-level
way to reach (rl.ring2).

An episode may also carry a GOAL (rl.goals): a picture of what it is
meant to bring about, plus the ring-2 state that picture was taken at.
The two halves go opposite ways at this seam and never meet again -- the
PIXELS ride inside `PolicyObservation` beside the frame, which is the
only reason a goal is legal in ring 1 at all, and the STATE goes to the
reward engine, which is the only thing that can measure progress toward
it. This module is where they are separated, so it is the module that
has to keep them consistent: the observation, the reward and the
`goal_ref` reported for one decision all describe ONE goal.

Two episode sources:
  "savestate"  practice (ring 3): episodes restart from savestates and
               the instance never leaves the fleet.
  "single"     claim (ring 1): one episode per power-on lineage, no
               savestate ever loaded, then the instance is finished.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from rl import REPO
from rl.adapter import GameAdapter, GameState
from rl.goals import Goal
from rl.reward import (
    NoveltyCounts, RewardEngine, RewardSpec, SceneCounts, Target)
from rl.ring2 import PolicyObservation, Ring2Batch, Ring2Sample
from sm64rl.env.actions import FactoredAction
from sm64rl.env.env_pool import ControllerState, EnvironmentPoolError
from sm64rl.env.eval_process_factory import (
    EvalSavestateEnvironmentPool,
    EvalSavestateSm64ProcessFactory,
)
from sm64rl.env.process_factory import BootLineageLedger
from sm64rl.env.telemetry import parse_telem_v1

NEUTRAL_CONTROL = ControllerState(0, 0, 0)
NEUTRAL_ACTION = FactoredAction(
    stick_index=0, a=False, b=False, z=False, start=False, c_index=0)

PHASE_ANCHOR = "ANCHOR"
PHASE_LOAD = "LOAD"
PHASE_STARTING = "STARTING"
PHASE_PLAY = "PLAY"
PHASE_DONE = "DONE"
PHASE_DEAD = "DEAD"

RESET_FAILURE_LIMIT = 3


class VecEnvError(RuntimeError):
    """The vectorized environment cannot continue."""


def native_pool_factory(*, root: Path, size: int, telemetry_callback,
                        config) -> EvalSavestateEnvironmentPool:
    """Build the real native fleet. Swapped out only by golden tests."""

    factory = EvalSavestateSm64ProcessFactory(
        REPO, connect_timeout_seconds=float(config.connect_timeout_s))
    ledger = BootLineageLedger(root.parent / "boot-lineages.jsonl")
    return EvalSavestateEnvironmentPool.for_size(
        root,
        size=size,
        process_factory=factory,
        lineage_factory=ledger.mint,
        receive_timeout_seconds=float(config.transport_watchdog_s),
        sealed_telemetry_callback=telemetry_callback,
    )


@dataclass(frozen=True, slots=True)
class EpisodeStart:
    """What one episode starts from and what it is practising toward.

    `target` is a coordinate the reward side chases. `goal` is a PICTURE
    the policy is shown as well, and `goal_ref` is that picture's index
    in whatever bank the caller keeps -- it rides through the batch into
    the learner's replay so a sampled sequence can be relabelled against
    the goal it was actually stored under (rl.goals.HindsightRelabeler).
    -1 means "this goal is not in a bank"; nothing downstream may treat
    it as a valid index.
    """

    payload: bytes | None = None      # savestate; None = the boot anchor
    target: Target | None = None
    task_id: str = "default"
    ring_id: str = "boot"
    goal: Goal | None = None
    goal_ref: int = -1


@dataclass(frozen=True, slots=True)
class StepBatch:
    """One decision across the fleet."""

    obs: tuple
    action: tuple
    reward: np.ndarray
    is_first: np.ndarray
    is_terminal: np.ndarray
    is_last: np.ndarray
    valid: np.ndarray
    phase: tuple
    episode_id: np.ndarray
    telemetry: Ring2Batch
    info: tuple
    # True where THIS decision was played by the policy. `phase` is the
    # phase AFTER the step, so an episode's last decision already reads
    # LOAD there -- which silently made the terminal state unmintable,
    # and a terminal state is exactly the one worth a savestate.
    played: np.ndarray = None  # type: ignore[assignment]
    # The goal bank index in force for THIS decision, -1 for none. The
    # runner hands it straight to `agent.observe(..., goal_ref=...)`; it
    # is captured BEFORE any mid-episode goal swap, so it always names
    # the goal that `obs` shows and `reward` was earned against.
    goal_ref: np.ndarray = None  # type: ignore[assignment]
    # THE GOAL'S OWN SHARE of this decision's reward. Hindsight recomputes
    # the goal terms for a different goal, and to do that without throwing
    # away everything else the environment paid -- the star, the death,
    # the scene bonus, novelty -- it has to be able to SUBTRACT the old
    # goal terms and add the new ones. Splitting the scalar here is the
    # only place that knows the split.
    goal_reward: np.ndarray = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.played is None:
            object.__setattr__(self, "played",
                               np.zeros(len(self.obs), dtype=bool))
        if self.goal_ref is None:
            object.__setattr__(self, "goal_ref",
                               np.full(len(self.obs), -1, dtype=np.int64))
        if self.goal_reward is None:
            object.__setattr__(self, "goal_reward",
                               np.zeros(len(self.obs), dtype=np.float32))

    @property
    def n(self) -> int:
        return len(self.obs)


@dataclass
class _Instance:
    index: int
    phase: str = PHASE_ANCHOR
    episode_id: int = -1
    episode_ticks: int = 0
    episode_limit: int = 0
    episodes_played: int = 0
    reset_failures: int = 0
    generation: int | None = None
    anchor: bytes | None = None
    start: EpisodeStart = field(default_factory=EpisodeStart)
    last_state: GameState = field(
        default_factory=lambda: GameState.invalid())
    last_episode: dict | None = None
    # The goal in force, its bank index, and its pixels already sized to
    # the observation. Held here rather than re-derived per decision
    # because a goal can be swapped mid-episode and `inst.start` would
    # then be stale -- and because resizing an image 60 times a second
    # per instance to hand over an array that never changes is waste.
    goal: Goal | None = None
    goal_ref: int = -1
    goal_pixels: np.ndarray | None = None
    # Goal refs this EPISODE has already been paid for. Measured
    # 2026-08-12 in the first live smoke: without it, the provider offers
    # a goal the agent is already standing on, the arrival bonus fires on
    # the same decision, the provider is asked again, and the episode
    # farms +10 per decision. 1409 arrivals in 1508 decisions, mean
    # episode return 1691. A goal is worth its bonus ONCE per episode.
    goals_done: set = field(default_factory=set)
    # Full-resolution capture, kept for EVALUATOR-side pixel instruments
    # (Eye, HUD readers). Never handed to the policy: PolicyObservation
    # is the only thing a policy is given, and it holds the downscaled
    # square. See rl.ring2.
    last_native: np.ndarray | None = None


class _TelemetryTap:
    """Sealed-telemetry sink. One sample per instance per decision."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pending: dict[int, object] = {}

    def __call__(self, instance_id: int, boot_lineage_id: object,
                 payload: bytes) -> None:
        parsed = parse_telem_v1(payload)
        with self._lock:
            self._pending[instance_id] = parsed

    def drain(self) -> dict[int, object]:
        with self._lock:
            pending, self._pending = self._pending, {}
        return pending


def downscale(frame: np.ndarray, size: int) -> np.ndarray:
    """Native 240x320 RGB capture -> a square uint8 observation."""

    from PIL import Image

    if frame.shape[0] == size and frame.shape[1] == size:
        return np.ascontiguousarray(frame, dtype=np.uint8)
    image = Image.fromarray(np.asarray(frame, dtype=np.uint8), mode="RGB")
    resized = image.resize((size, size), Image.BILINEAR)
    return np.asarray(resized, dtype=np.uint8)


class VecEnv:
    """`n_envs` native instances behind one lockstep step() call."""

    def __init__(
        self,
        config,
        adapter: GameAdapter,
        *,
        root: Path,
        n_envs: int | None = None,
        episode_source: str = "savestate",
        start_provider: Callable[[int], EpisodeStart] | None = None,
        retarget_provider: Callable[[tuple], Target | None] | None = None,
        goal_provider: Callable[[tuple], object] | None = None,
        novelty: NoveltyCounts | None = None,
        scenes: SceneCounts | None = None,
        potential=None,
        goal_potential=None,
        max_episode_ticks: int | None = None,
        seed: int = 0,
        pool_factory=native_pool_factory,
    ) -> None:
        if episode_source not in ("savestate", "single"):
            raise ValueError("episode_source must be 'savestate' or 'single'")
        self.config = config
        self.adapter = adapter
        self.root = Path(root)
        self.n = int(n_envs if n_envs is not None else config.n_envs)
        self.episode_source = episode_source
        self.start_provider = start_provider or (lambda index: EpisodeStart())
        # Called when an episode walks into a scene it has been in before
        # and keeps playing: the target it was chasing belongs to the room
        # behind it. Returning None simply leaves the episode unshaped.
        self.retarget_provider = retarget_provider
        # The same seam for GOALS: `goal_provider(scene)` is asked for the
        # next thing to chase when an episode starts without one, when it
        # arrives at the one it had, and when it walks unconditioned into
        # a new scene. It may return a Goal, a (Goal, bank index) pair, or
        # None. Note what it is NOT asked on: a goal is not cancelled by
        # crossing a threshold the way a target is, because a goal in the
        # next room is exactly what a learned reachability metric exists
        # to measure. Returning None leaves the episode unconditioned,
        # which is the ordinary pre-goal arm and must keep working.
        self.goal_provider = goal_provider
        self.max_episode_ticks = int(
            max_episode_ticks if max_episode_ticks is not None
            else config.episode_max_ticks)
        self.obs_size = int(config.obs_size)
        self.seed = int(seed)
        self.pool_factory = pool_factory

        self._spec = RewardSpec.from_config(config)
        self.novelty = novelty
        self.scenes = scenes if scenes is not None else SceneCounts()
        # The bridge's dense half (rl.field), or None for the control
        # arm. Pixels in, scalar out; it never touches an observation.
        self.potential = potential
        self.field_sum = 0.0
        self.field_steps = 0
        self.field_failures = 0
        # The goal side's distance (rl.goals.GoalPotential). None leaves
        # the goal term off entirely -- a goal image would still reach the
        # policy, but nothing would be paid for approaching it, which is
        # the honest configuration for an arm that varies only the input.
        self.goal_potential = goal_potential
        self.goals_set = 0
        self.goals_reached = 0
        self.goal_scene_mismatches = 0
        # The two refusal counters. If `goals_refused_satisfied` dominates
        # `goals_set`, the goal source is proposing places the agent is
        # already standing and the run has no objectives, however busy the
        # queue looks.
        self.goals_refused_satisfied = 0
        self.goals_refused_done = 0
        self.goal_retry_ticks = int(getattr(config, "goal_retry_ticks", 60))
        self.rewards = [RewardEngine(self._spec, novelty, self.scenes,
                                     goal_potential=goal_potential)
                        for _ in range(self.n)]
        self.scripts = [adapter.new_reset_script(config) for _ in range(self.n)]
        for index, script in enumerate(self.scripts):
            script.seed = self.seed * 131 + index
            script.reset()
        self.instances = [_Instance(index=i) for i in range(self.n)]

        # Heads the policy may not vary (rl.adapter.policy_action_mask).
        # Off by `mask_policy_actions=false`, which is the control arm
        # for the measurement that put it here.
        self._action_mask = dict(
            getattr(adapter, "policy_action_mask", {}) or {}) \
            if bool(getattr(config, "mask_policy_actions", True)) else {}
        self.actions_masked = 0

        self._tap = _TelemetryTap()
        self._pool: EvalSavestateEnvironmentPool | None = None
        self._next_episode_id = 0
        self.steps = 0
        self.savestate_saves = 0
        self.savestate_loads = 0
        self.savestate_save_s = 0.0
        self.savestate_load_s = 0.0
        self.restarts = 0

    # -- lifecycle ---------------------------------------------------
    def start(self) -> "VecEnv":
        if self._pool is not None:
            raise VecEnvError("vec env is already started")
        self.root.mkdir(parents=True, exist_ok=True)
        pool = self.pool_factory(
            root=self.root / "instances", size=self.n,
            telemetry_callback=self._tap, config=self.config)
        pool.start()
        if pool.size != self.n:
            pool.close()
            raise VecEnvError(
                f"requested {self.n} instances, pool started {pool.size}")
        self._pool = pool
        return self

    def close(self) -> None:
        pool, self._pool = self._pool, None
        if pool is not None:
            pool.close()

    def __enter__(self) -> "VecEnv":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.close()

    @property
    def started(self) -> bool:
        return self._pool is not None

    def phases(self) -> tuple:
        return tuple(inst.phase for inst in self.instances)

    def last_native_frame(self, index: int) -> np.ndarray | None:
        """The last native 240x320 capture, for EVALUATOR instruments.

        Claim scoring reads pixels at full resolution (Eye, HUD glyph
        readers are calibrated there). This is not an observation and
        never reaches a policy.
        """

        return self.instances[index].last_native

    def playing(self) -> int:
        return sum(1 for inst in self.instances if inst.phase == PHASE_PLAY)

    # -- savestates ---------------------------------------------------
    def capture(self, index: int) -> bytes:
        """SAVEB one instance (ring minting; between decisions only)."""

        pool = self._require_pool()
        started = time.perf_counter()
        payload = pool.capture_slot(index)
        self.savestate_save_s += time.perf_counter() - started
        self.savestate_saves += 1
        return payload

    def _restore(self, index: int, payload: bytes) -> None:
        pool = self._require_pool()
        started = time.perf_counter()
        pool.restore_slot(index, payload)
        self.savestate_load_s += time.perf_counter() - started
        self.savestate_loads += 1

    def _require_pool(self):
        if self._pool is None:
            raise VecEnvError("vec env is not started")
        return self._pool

    # -- the step ------------------------------------------------------
    def step(self, actions: Sequence[FactoredAction] | None = None) -> StepBatch:
        pool = self._require_pool()
        applied: list[FactoredAction] = []
        for inst in self.instances:
            applied.append(self._pre_step_action(inst, actions))
        controls = [
            ControllerState.from_factored_action(action.as_dict())
            for action in applied
        ]
        results = pool.step(controls)
        telemetry = self._tap.drain()
        self.steps += 1
        return self._post_step(results, telemetry, applied)

    def _pre_step_action(
        self,
        inst: _Instance,
        actions: Sequence[FactoredAction] | None,
    ) -> FactoredAction:
        if inst.phase == PHASE_ANCHOR:
            return self.scripts[inst.index].act(inst.last_state)
        if inst.phase == PHASE_LOAD:
            start = self.start_provider(inst.index)
            inst.start = start
            payload = start.payload if start.payload is not None else inst.anchor
            if payload is None:
                # Nothing to restore from: re-anchor from power-on.
                inst.phase = PHASE_ANCHOR
                self.scripts[inst.index].reset()
                return self.scripts[inst.index].act(inst.last_state)
            # A failed restore is NOT swallowed. The substrate halts the
            # fleet on LOADB failure, and continuing would silently start
            # the episode from the wrong state -- exactly the class of
            # bug that costs weeks of GPU time. The caller shuts down.
            self._restore(inst.index, payload)
            inst.phase = PHASE_STARTING
            return NEUTRAL_ACTION
        if inst.phase == PHASE_PLAY and actions is not None:
            action = actions[inst.index]
            if not isinstance(action, FactoredAction):
                raise TypeError("actions must be FactoredAction values")
            return self._mask_policy_action(action)
        return NEUTRAL_ACTION

    def _mask_policy_action(self, action: FactoredAction) -> FactoredAction:
        """Pin the heads the adapter says a POLICY may not vary.

        Applied HERE, at the ring seam, and nowhere else. Two reasons it
        cannot live on either side of this line: the learner is
        statically forbidden from knowing anything about the game, and
        the RESET SCRIPT genuinely needs the masked heads -- its whole
        job is menus. Masking here also means the batch reports the
        action that was APPLIED, so the world model is trained on what
        actually happened rather than on a button whose effect was
        silently removed.
        """

        if not self._action_mask:
            return action
        row = action.as_dict()
        changed = False
        for head, value in self._action_mask.items():
            if row.get(head) != value:
                row[head] = value
                changed = True
        if not changed:
            return action
        self.actions_masked += 1
        return FactoredAction(
            stick_index=int(row["stick"]), a=bool(row["A"]), b=bool(row["B"]),
            z=bool(row["Z"]), start=bool(row["Start"]),
            c_index=int(row["C"]))

    def _post_step(self, results, telemetry, applied) -> StepBatch:
        n = self.n
        obs: list = [None] * n
        reward = np.zeros(n, dtype=np.float32)
        is_first = np.zeros(n, dtype=bool)
        is_terminal = np.zeros(n, dtype=bool)
        is_last = np.zeros(n, dtype=bool)
        valid = np.zeros(n, dtype=bool)
        played = np.zeros(n, dtype=bool)
        goal_ref = np.full(n, -1, dtype=np.int64)
        goal_reward = np.zeros(n, dtype=np.float32)
        samples: list[Ring2Sample] = []
        info: list[dict] = [dict() for _ in range(n)]

        states: list[GameState] = []
        frames: list = [None] * n
        for index, result in enumerate(results):
            inst = self.instances[index]
            parsed = telemetry.get(result.instance_id)
            has_frame = result.loss_mask == 1.0 and result.pixels is not None
            sample = (Ring2Sample.from_telem_v1(parsed)
                      if (has_frame and parsed is not None)
                      else Ring2Sample.missing())
            samples.append(sample)
            state = self.adapter.read(sample)
            states.append(state)
            if has_frame:
                frames[index] = downscale(result.pixels, self.obs_size)

        # One batched pass for the distilled referent potential, before
        # anything is dispatched: eight separate forward passes would
        # cost more than the emulator step they are attached to.
        field = self._field_values(frames)

        for index, result in enumerate(results):
            inst = self.instances[index]
            state = states[index]
            has_frame = frames[index] is not None

            if result.restarted or (
                    inst.generation is not None
                    and result.generation != inst.generation):
                self.restarts += 1
                if inst.phase == PHASE_PLAY:
                    # The lineage this episode lived in is gone. The
                    # episode is CENSORED, not a terminal: it is reported
                    # in info and never scored as an outcome.
                    info[index]["episode_censored"] = self._episode_summary(
                        inst, "restart", terminated=False,
                        engine=self.rewards[index])
                inst.phase = PHASE_ANCHOR
                inst.anchor = None
                inst.generation = None
                inst.episode_id = -1
                self.scripts[index].reset()
                inst.last_state = GameState.invalid()
                continue
            inst.generation = result.generation

            if not has_frame:
                inst.last_state = state
                continue

            frame = frames[index]
            inst.last_state = state
            inst.last_native = result.pixels

            if inst.phase == PHASE_ANCHOR:
                self._advance_anchor(inst, index, frame, obs, is_first, valid,
                                     info)
                # A claim run begins its one episode straight out of the
                # anchor, so the goal it was handed is already in force.
                goal_ref[index] = inst.goal_ref
                continue
            if inst.phase == PHASE_STARTING:
                self._begin_episode(inst, index, frame, obs, is_first, valid,
                                    state, info)
                goal_ref[index] = inst.goal_ref
                played[index] = True
                continue
            if inst.phase == PHASE_PLAY:
                # BEFORE the step: arriving at a goal can hand the episode
                # the next one, and this decision's observation and reward
                # belong to the goal that was in force while it happened.
                goal_ref[index] = inst.goal_ref
                self._advance_play(inst, index, frame, state, obs, reward,
                                   is_first, is_terminal, is_last, valid, info,
                                   field[index], goal_reward)
                played[index] = True
                continue
            # DONE / DEAD: the instance idles at neutral.

        return StepBatch(
            obs=tuple(obs),
            action=tuple(applied),
            reward=reward,
            is_first=is_first,
            is_terminal=is_terminal,
            is_last=is_last,
            valid=valid,
            phase=self.phases(),
            episode_id=np.array([i.episode_id for i in self.instances],
                                dtype=np.int64),
            telemetry=Ring2Batch(tuple(samples)),
            info=tuple(info),
            played=played,
            goal_ref=goal_ref,
            goal_reward=goal_reward,
        )

    # -- phase transitions ----------------------------------------------
    def _advance_anchor(self, inst, index, frame, obs, is_first, valid,
                        info) -> None:
        script = self.scripts[index]
        if script.failed:
            inst.reset_failures += 1
            info[index]["reset_failed"] = inst.reset_failures
            if inst.reset_failures >= RESET_FAILURE_LIMIT:
                inst.phase = PHASE_DEAD
                return
            script.reset()
            return
        if not script.done:
            return
        info[index]["reset_report"] = script.report()
        try:
            inst.anchor = self.capture(index)
        except Exception as error:
            info[index]["anchor_capture_failed"] = str(error)
            inst.anchor = None
        if self.episode_source == "single":
            self._begin_episode(inst, index, frame, obs, is_first, valid,
                                inst.last_state, info)
        else:
            inst.phase = PHASE_LOAD

    # -- goals ------------------------------------------------------------
    @staticmethod
    def _split_goal(answer) -> tuple:
        """(goal, bank index) out of whatever a goal provider returned."""

        if answer is None:
            return None, -1
        if isinstance(answer, tuple):
            goal = answer[0] if answer else None
            return goal, (int(answer[1]) if len(answer) > 1 else -1)
        return answer, -1

    def _goal_image(self, goal) -> np.ndarray | None:
        """A goal's pixels at THIS env's observation size.

        The bank is built at `config.obs_size`, so the shapes normally
        already agree and this is one comparison. A goal that arrived
        from a differently sized corpus is RESIZED here rather than
        allowed to raise inside PolicyObservation, where a shape
        mismatch would take the whole fleet down one decision into an
        episode -- a fatal error for something a resize answers.
        """

        if goal is None:
            return None
        pixels = getattr(goal, "pixels", None)
        if pixels is None:
            return None
        pixels = np.asarray(pixels, dtype=np.uint8)
        if pixels.shape[:2] != (self.obs_size, self.obs_size):
            pixels = downscale(pixels, self.obs_size)
        return np.ascontiguousarray(pixels, dtype=np.uint8)

    def _admit(self, inst, goal, goal_ref: int, state) -> tuple:
        """Filter a proposed goal. A goal must be something still to DO.

        Two refusals, and the first live smoke of the goal loop produced
        both in its first minute:

          ALREADY THERE. A goal the agent is standing inside the arrival
          radius of is not an objective, it is a description of the
          present. Handed one, the reward engine pays the arrival bonus
          on the same decision it is set.
          ALREADY PAID. The same goal offered twice inside one episode
          would re-arm a bonus this episode has already collected, and
          walking 150 units out and back would be worth +10 a lap.

        Refusing leaves the episode unconditioned, which is honest: the
        policy is shown no goal and the goal term pays nothing until
        something worth doing turns up.
        """

        if goal is None:
            return None, -1
        if int(goal_ref) >= 0 and int(goal_ref) in inst.goals_done:
            self.goals_refused_done += 1
            return None, -1
        if (self.goal_potential is not None and state is not None
                and state.valid and self.goal_potential.reached(
                    state, goal, float(self._spec.goal_radius))):
            self.goals_refused_satisfied += 1
            return None, -1
        return goal, int(goal_ref)

    def _set_goal(self, inst, goal, goal_ref: int, state=None) -> None:
        """Put a goal in force on one instance, pixels and state together."""

        goal, goal_ref = self._admit(inst, goal, goal_ref, state)
        inst.goal = goal
        inst.goal_ref = int(goal_ref)
        inst.goal_pixels = self._goal_image(goal)
        self.rewards[inst.index].set_goal(goal)
        if goal is not None:
            self.goals_set += 1

    def _goal_meta(self, inst, state) -> dict:
        """What the runner is told about the goal now in force."""

        goal = inst.goal
        if goal is None:
            return {"goal": None, "goal_ref": -1}
        mismatch = bool(state is not None and state.valid
                        and tuple(goal.scene) != tuple(state.scene))
        return {
            "goal": goal.source,
            "goal_ref": int(inst.goal_ref),
            "goal_label": goal.label,
            "goal_scene": [int(v) for v in goal.scene],
            # The goal is KEPT when it is in another room -- it is a
            # picture the policy is asked to bring about, not a coordinate
            # the shaping term needs, and a learned reachability metric
            # measures across scenes on purpose. What is not kept is the
            # silence: an unshapeable goal is reported, so a run that
            # spends an hour on flat potential can be seen doing it.
            "goal_scene_mismatch": mismatch,
            "goal_shapeable": bool(
                self.goal_potential is not None
                and (not mismatch
                     or bool(getattr(self.goal_potential, "learned", False)))),
        }

    def _begin_episode(self, inst, index, frame, obs, is_first, valid, state,
                       info) -> None:
        inst.phase = PHASE_PLAY
        inst.episode_id = self._next_episode_id
        self._next_episode_id += 1
        inst.episode_ticks = 0
        # STAGGER the fleet. Every instance resets in lockstep otherwise:
        # eight episodes start together, time out together, and stall the
        # whole fleet on eight simultaneous LOADBs -- and every sequence
        # in the replay buffer is drawn from the same slice of the run,
        # which is the worst possible correlation structure for a
        # sequence learner. Only the FIRST episode of each instance is
        # shortened, and after that the phases never re-align.
        inst.episode_limit = self.max_episode_ticks
        if inst.episodes_played == 0 and self.n > 1:
            inst.episode_limit = max(
                16, (self.max_episode_ticks * (inst.index + 1)) // self.n)
        inst.episodes_played += 1
        # A target belongs to a scene. A start state drawn for one scene
        # can land in another (the boot anchor, a savestate minted
        # elsewhere), and shaping toward a coordinate in a room you are
        # not in is meaningless -- the potential already returns 0, but
        # carrying the target would also mis-report `closest_distance`.
        target = inst.start.target
        if (target is not None and state.valid
                and tuple(target.scene) != tuple(state.scene)):
            target = (self.retarget_provider(state.scene)
                      if self.retarget_provider is not None else None)
        # The goal the start carried, or -- if it carried none -- whatever
        # the provider offers for the scene this episode actually landed
        # in. Same shape as the target fallback one line above.
        goal, goal_ref = inst.start.goal, int(inst.start.goal_ref)
        if goal is None and self.goal_provider is not None and state.valid:
            goal, goal_ref = self._split_goal(self.goal_provider(state.scene))
        inst.goals_done = set()
        offered, goal_ref = goal, int(goal_ref)
        goal, goal_ref = self._admit(inst, goal, goal_ref, state)
        if offered is not None and goal is None and target is not None \
                and inst.start.goal is offered:
            # THE GOAL WAS REFUSED, SO ITS TARGET GOES WITH IT. A goal
            # task hands the episode both halves of one objective -- the
            # picture and the coordinate. Refusing the picture for being
            # somewhere the agent already stands and keeping the
            # coordinate leaves an episode shaped toward, and paid +10 for
            # arriving at, a place it never left -- and the Director banks
            # a SUCCESS for a goal that was never in force.
            target = None
            info[index]["goal_refused"] = {
                "episode_id": inst.episode_id,
                "task_id": inst.start.task_id,
                "reason": "already_satisfied_at_start",
            }
        inst.goal = goal
        inst.goal_ref = int(goal_ref)
        inst.goal_pixels = self._goal_image(goal)
        if goal is not None:
            self.goals_set += 1
        self.rewards[index].begin(state, target, goal)
        obs[index] = PolicyObservation(frame, inst.goal_pixels)
        is_first[index] = True
        valid[index] = True
        meta = self._goal_meta(inst, state)
        if meta.get("goal_scene_mismatch"):
            self.goal_scene_mismatches += 1
            info[index]["goal_scene_mismatch"] = {
                "episode_id": inst.episode_id,
                "goal_scene": meta["goal_scene"],
                "scene": ([int(v) for v in state.scene]
                          if state.valid else None),
                "shapeable": meta["goal_shapeable"],
            }
        info[index]["episode_begin"] = {
            "episode_id": inst.episode_id,
            "task_id": inst.start.task_id,
            "ring_id": inst.start.ring_id,
            "target": None if target is None else target.source,
            **meta,
        }

    def _field_values(self, frames) -> list:
        """The distilled potential for every instance that has a frame."""

        if self.potential is None:
            return [None] * len(frames)
        indices = [i for i, frame in enumerate(frames) if frame is not None]
        values: list = [None] * len(frames)
        if not indices:
            return values
        try:
            scored = self.potential([frames[i] for i in indices])
        except Exception:
            # A broken reward component must never take the fleet down;
            # the arm degrades to the control arm and the run says so.
            self.field_failures += 1
            return values
        for slot, index in enumerate(indices):
            values[index] = float(scored[slot])
        return values

    def _advance_play(self, inst, index, frame, state, obs, reward, is_first,
                      is_terminal, is_last, valid, info,
                      field: float | None = None, goal_reward=None) -> None:
        engine = self.rewards[index]
        previous = engine.previous
        outcome = engine.step(state, field)
        # Split out the goal's own share, so hindsight can swap the goal
        # terms without discarding the star, the death, the scene bonus
        # and the novelty the environment paid for this same decision.
        if goal_reward is not None:
            goal_reward[index] = sum(
                float(outcome.components.get(name, 0.0))
                for name in ("goal_progress", "goal", "goal_carry"))
        crossed = (previous is not None and previous.valid and state.valid
                   and previous.scene != state.scene)
        # Counted HERE, not beside the goal swap below: arrival can land
        # on the same decision as the timeout or the death that ends the
        # episode, and the swap is unreachable from there.
        reached_goal = "goal" in outcome.components
        if reached_goal:
            self.goals_reached += 1
            if inst.goal_ref >= 0:
                inst.goals_done.add(int(inst.goal_ref))
        if field is not None:
            self.field_sum += field
            self.field_steps += 1
        inst.episode_ticks += 1
        obs[index] = PolicyObservation(frame, inst.goal_pixels)
        reward[index] = outcome.reward
        valid[index] = True
        truncated = outcome.truncated
        reason = outcome.reason
        if (not outcome.terminated and not truncated
                and inst.episode_ticks >= (inst.episode_limit
                                           or self.max_episode_ticks)):
            truncated = True
            reason = "timeout"
        if outcome.terminated or truncated:
            is_last[index] = True
            is_terminal[index] = bool(outcome.terminated)
            summary = self._episode_summary(
                inst, reason or "end", terminated=bool(outcome.terminated),
                engine=engine)
            inst.last_episode = summary
            info[index]["episode_end"] = summary
            inst.phase = (PHASE_DONE if self.episode_source == "single"
                          else PHASE_LOAD)
            return
        if reached_goal and self.goal_provider is not None:
            # Arrived, and the episode is still running. The picture the
            # policy is holding is now a picture of where it is standing,
            # so ask for the next one -- but only AFTER the observation
            # above was built, because obs, reward and goal_ref for this
            # decision have to describe one goal. Swapping first would
            # store "here is goal B" beside "you were paid for arriving at
            # A", which is the learner being told a straight lie.
            goal, goal_ref = self._split_goal(self.goal_provider(state.scene))
            self._set_goal(inst, goal, goal_ref, state)
            info[index]["goal_set"] = {
                "reason": "reached", **self._goal_meta(inst, state)}
        if crossed and self.retarget_provider is not None:
            # Played on into a known scene. Give the episode whatever the
            # new scene is chasing, so a run can climb a scene graph
            # inside ONE episode instead of one room per episode.
            target = self.retarget_provider(state.scene)
            engine.retarget(target)
            info[index]["retarget"] = {
                "scene": [int(v) for v in state.scene],
                "target": None if target is None else target.source}
        if (inst.goal is None and self.goal_provider is not None
                and state.valid
                and (crossed or (self.goal_retry_ticks > 0
                                 and inst.episode_ticks
                                 % self.goal_retry_ticks == 0))):
            # An UNCONDITIONED episode gets asked again, on two triggers.
            # CROSSED: it walked into a new room and may be offered
            # something to do in it. RETRY: it was refused a goal earlier
            # for standing on it, and it has since moved -- without this
            # the whole remainder of the episode runs unshaped, which is
            # the portal-1 failure mode in miniature. An episode that
            # already HAS a goal is left alone: crossing a threshold does
            # not cancel a goal, it is usually how one gets reached.
            goal, goal_ref = self._split_goal(self.goal_provider(state.scene))
            self._set_goal(inst, goal, goal_ref, state)
            if inst.goal is not None:
                info[index]["goal_set"] = {
                    "reason": "scene" if crossed else "retry",
                    **self._goal_meta(inst, state)}

    @staticmethod
    def _episode_summary(inst, reason: str, *, terminated: bool,
                         engine: RewardEngine | None = None) -> dict:
        closest = engine.closest_distance if engine is not None else float("inf")
        reached = bool(engine.reached_target) if engine is not None else False
        goal = getattr(engine, "goal", None) if engine is not None else None
        # THE SUCCESS BIT MUST SURVIVE A GOAL SWAP. Measured 2026-08-12:
        # `env.goals_reached` read 6 while every one of 14 episode
        # summaries reported `reached_goal: false`, because arriving hands
        # the episode the next picture and `set_goal` resets the engine's
        # bit -- so the summary only ever describes the LAST goal, which
        # by construction is the one that was NOT reached. The Director
        # forms its posteriors on this bit, so every arrival was invisible
        # to allocation. `inst.goals_done` is the episode's own record and
        # does not reset.
        reached_in_episode = len(getattr(inst, "goals_done", ()) or ())
        reached_goal = bool(getattr(engine, "reached_goal", False)) \
            if engine is not None else False
        goal_closest = float(getattr(engine, "closest_goal_distance",
                                     float("inf"))) if engine is not None \
            else float("inf")
        return {
            "episode_id": inst.episode_id,
            "task_id": inst.start.task_id,
            "ring_id": inst.start.ring_id,
            "ticks": inst.episode_ticks,
            "reason": reason,
            "terminated": bool(terminated),
            "return": float(engine.episode_return) if engine else 0.0,
            "closest_distance": (float(closest) if np.isfinite(closest)
                                 else None),
            # A task succeeds when it does the thing it was set: reach
            # its target or its GOAL (at any point in the episode, since
            # arriving no longer ends it), move a progress counter, or
            # climb into a scene it has hardly been in.
            "success": reached or reached_goal or reached_in_episode > 0
            or reason in ("target", "goal", "counter", "scene_advance"),
            "reached_target": reached,
            "scene_advance": reason == "scene_advance",
            # The goal in force AT THE END -- which is not necessarily the
            # one the episode started with, since arriving at one hands
            # the episode the next.
            "goal_source": None if goal is None else goal.source,
            "goal_ref": int(inst.goal_ref),
            "reached_goal": reached_goal or reached_in_episode > 0,
            # HOW MANY goals this episode reached, not whether the last
            # one was. Sums to `env.goals_reached` across a run.
            "goals_reached": reached_in_episode,
            # In the adapter's STATE space, like closest_distance, so the
            # two numbers are comparable and neither depends on a learned
            # metric being right.
            "closest_goal_distance": (float(goal_closest)
                                      if np.isfinite(goal_closest) else None),
        }

    # -- convenience ----------------------------------------------------
    def anchor_all(self, max_steps: int = 20_000,
                   on_step: Callable[[StepBatch], None] | None = None) -> StepBatch:
        """Step until every instance has finished its reset script.

        Returns the last StepBatch. Raises when an instance cannot be
        brought into the world inside `max_steps` decisions.
        """

        batch = None
        for _ in range(max_steps):
            batch = self.step(None)
            if on_step is not None:
                on_step(batch)
            if all(inst.phase not in (PHASE_ANCHOR, PHASE_LOAD, PHASE_STARTING)
                   for inst in self.instances):
                return batch
            if all(inst.phase == PHASE_DEAD for inst in self.instances):
                raise VecEnvError("every instance failed its reset script")
        raise VecEnvError(
            f"reset script did not finish within {max_steps} decisions")


__all__ = [
    "EpisodeStart",
    "NEUTRAL_ACTION",
    "PHASE_ANCHOR",
    "PHASE_DEAD",
    "PHASE_DONE",
    "PHASE_LOAD",
    "PHASE_PLAY",
    "PHASE_STARTING",
    "StepBatch",
    "VecEnv",
    "VecEnvError",
    "downscale",
]
