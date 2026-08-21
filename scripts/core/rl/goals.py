"""GOALS: the data type that replaces every hand-written reward mechanism.

Read this before touching anything below it.

THE FAILURE THIS EXISTS TO END. Three dense progress mechanisms were
built in this repo, each aimed at the obstacle in front of the agent at
the time: visual prominence for the lawn (refuted at range), a
displacement ratchet for locomotion (satisfied by falling in the moat),
and scene-transition portals for doorways (works, and carries exactly
zero information about anything inside a scene). They kept coming
because THE POLICY HAD NO GOAL INPUT: nothing about the agent's inputs
distinguished "get to the door" from "climb the mountain", so every new
objective needed new reward code. The acceptance test for this module is
one sentence: A NEW OBJECTIVE MUST COST DATA, NOT CODE.

WHAT A GOAL IS. Pixels, plus the ring-2 state those pixels were captured
at, plus where it came from. The pixel half is the only half the policy
ever sees -- it is an ordinary image, exactly the kind of thing a
reasoner can produce BY LOOKING (a frame, a boxed crop), so a new
objective is a new picture. The state half never crosses into the
policy; it exists so the reward side can measure progress toward the
goal, and rl/learner/ is statically forbidden from importing this module
(tests/test_rl_ring2.py proves it).

HINDSIGHT IS WHAT MAKES THE DATA. The measured law in findings.md is
that goal-conditioned behaviour never emerges without goal-dependent
data, five separate times, because a near-deterministic corpus carries
no goal-conditional information. Hindsight MANUFACTURES that data: every
window of every trajectory is relabelled with a state the agent actually
reached inside it, so a run that failed at what it was told to do is a
perfect demonstration of reaching what it did do. Nothing is thrown away
and no goal ever needs its own reward function.

THE RING BOUNDARY, EXACTLY. The learner samples sequences and must get
back per-step rewards for a goal chosen in hindsight. It cannot compute
them: reward needs telemetry. So the learner is handed a RELABELLER --
this module's `HindsightRelabeler` -- as a plain injected callable, the
same way `VecEnv` is handed a `pool_factory`. The learner passes the
(env, slot) indices it sampled and gets back arrays. It never sees a
position, and it never learns what the numbers mean.

  learner  ---- (envs, rows, goal_refs) ---->  relabeller  (ring 2)
           <--- (goal_row, reward, terminal) --

COLD START. On a fresh game there is no history and no metric. The
relabeller works from the first window the agent stores, because
hindsight only needs the agent's own states; the potential falls back to
plain Euclidean distance in the adapter's state space until a reachability
metric is trained (rl.reach), and Euclidean shaping is exactly the
mechanism this program already had -- so an untrained stack degrades to
the previous state of the art, never to nothing.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from rl.adapter import GameState
from rl.reward import Target, distance

# Provenance strings. A goal must say where it came from, so a run can
# always report which of its goals it was given and which it invented.
GOAL_SOURCES = ("hindsight", "reasoner", "novelty", "portal", "ring",
                "frontier", "frontier-novelty", "frontier-reasoner",
                "replay", "claim")


#: Provenances the FIFO must not spend first: everything that was GIVEN
#: rather than minted from the agent's own play.
_SCARCE_GOAL_SOURCES = frozenset(
    {"reasoner", "frontier-reasoner", "replay"})


@dataclass(frozen=True, slots=True)
class Goal:
    """One goal: an image, the state it was seen from, and its provenance.

    `pixels` is the ONLY field the policy is ever given, and it is handed
    over as a bare array (see `rl.ring2.PolicyObservation`), never as
    this object.
    """

    pixels: np.ndarray
    position: tuple[float, ...]
    scene: tuple[int, ...]
    source: str
    label: str = ""
    tick: int = 0

    def __post_init__(self) -> None:
        pixels = self.pixels
        if not isinstance(pixels, np.ndarray) or pixels.dtype != np.uint8:
            raise TypeError("a goal's pixels must be a uint8 array")
        if pixels.ndim != 3 or pixels.shape[2] != 3:
            raise ValueError(f"goal pixels must be [H, W, 3], got {pixels.shape}")
        if not self.position:
            raise ValueError("a goal needs a position in the state space")
        if not self.source:
            raise ValueError("a goal must record its provenance")

    def as_target(self) -> Target:
        """The reward side's view: what the old mechanisms called a target."""

        return Target(position=self.position, scene=self.scene,
                      source=self.source)

    def meta(self) -> dict:
        return {"position": [float(v) for v in self.position],
                "scene": [int(v) for v in self.scene],
                "source": self.source, "label": self.label,
                "tick": int(self.tick)}


class GoalBank:
    """Goal images addressable by a STABLE REFERENCE, states beside.

    The pixel array is kept CONTIGUOUS and separate so the learner can be
    handed it whole, as images and nothing else. The states live in a
    parallel list that never leaves this module's side of the boundary.

    L-59, PAID FOR AND NOW STRUCTURAL (2026-08-21). This bank used to
    hand out POSITIONAL indices and evict by shifting the list, so every
    reference above the dropped slot silently started naming a different
    picture the moment the bank saturated (run4 saturated 43% of the way
    through an hour, and every stored goal_ref in replay, in the
    hindsight mirror and in the mission's bindings had been aliasing
    since). References are now monotone REF ids that never change
    meaning: eviction reuses one slot in place and RETIRES that slot's
    ref, so a stale reference resolves to None instead of to a lie.

    A bank saves and loads, which is how goals ride with a checkpoint
    into a ring-1 claim run: at claim time a goal image is pixels-derived
    data the policy is allowed to see, and there is no reasoner and no
    telemetry anywhere in that path.
    """

    __slots__ = ("obs_size", "capacity", "pixels", "goals", "refs",
                 "_slot_of", "_next_ref")

    def __init__(self, obs_size: int, capacity: int = 512) -> None:
        self.obs_size = int(obs_size)
        self.capacity = int(capacity)
        self.pixels = np.zeros(
            (self.capacity, self.obs_size, self.obs_size, 3), dtype=np.uint8)
        self.goals: list[Goal] = []
        self.refs: list[int] = []            # slot -> ref (parallel)
        self._slot_of: dict[int, int] = {}   # ref -> slot
        self._next_ref = 0

    def __len__(self) -> int:
        return len(self.goals)

    def add(self, goal: Goal) -> int:
        """File a goal; -> its REF (stable for as long as it is banked)."""

        if goal.pixels.shape[0] != self.obs_size:
            raise ValueError(
                f"goal image is {goal.pixels.shape[0]}px, bank is "
                f"{self.obs_size}px")
        if len(self.goals) < self.capacity:
            slot = len(self.goals)
            self.goals.append(goal)
            self.refs.append(-1)
        else:
            # Evict the oldest goal the agent MINTED FOR ITSELF. A goal
            # somebody proposed, or one replayed out of a corpus, is
            # scarce: the minter emits hundreds per hour and will
            # otherwise evict every seeded goal in the bank within about
            # an hour of a long run -- measured 2026-08-12, 215 minted in
            # 31 minutes against a 512 bank holding 96 replayed goals
            # that were the run's only objectives ahead of experience.
            slot, oldest = -1, None
            for i, banked in enumerate(self.goals):
                if banked.source in _SCARCE_GOAL_SOURCES:
                    continue
                if oldest is None or int(banked.tick) < oldest:
                    slot, oldest = i, int(banked.tick)
            if slot < 0:                     # every slot is scarce
                slot = 0
            self._slot_of.pop(self.refs[slot], None)
            self.goals[slot] = goal
        ref = self._next_ref
        self._next_ref += 1
        self.refs[slot] = ref
        self._slot_of[ref] = slot
        self.pixels[slot] = goal.pixels
        return ref

    def slot_of(self, ref: int) -> int:
        """-> the pixel row `ref` lives in, or -1 once it is retired."""

        return int(self._slot_of.get(int(ref), -1))

    def get(self, ref: int) -> Goal | None:
        slot = self.slot_of(ref)
        return self.goals[slot] if slot >= 0 else None

    def image(self, ref: int) -> np.ndarray:
        """The goal's picture, or a black frame once its ref is retired.

        Black is the contract's "no goal" image, so a stale reference
        degrades to no-goal instead of to somebody else's place.
        """

        slot = self.slot_of(ref)
        if slot < 0:
            return np.zeros((self.obs_size, self.obs_size, 3),
                            dtype=np.uint8)
        return self.pixels[slot]

    def refs_by_slot(self):
        """(ref, goal) for every banked goal, in slot order."""

        return list(zip(self.refs, self.goals))

    def adopt(self, other: "GoalBank") -> None:
        """Take another bank's contents WHOLE, refs included.

        A loader builds a detached bank; the live stack has one already
        wired into the director, the minter and the relabeler. Copying
        only goals+pixels (what the trainer and the evaluator used to
        do) would leave the refs behind, and every stored goal_ref in
        replay would then name a picture at random.
        """

        count = len(other.goals)
        if count > self.capacity:
            raise ValueError(f"bank of {count} into capacity {self.capacity}")
        self.goals = list(other.goals)
        self.refs = list(other.refs)
        self.pixels[:count] = other.pixels[:count]
        self._slot_of = {int(ref): slot
                         for slot, ref in enumerate(self.refs)}
        self._next_ref = max([self._next_ref]
                             + [int(r) + 1 for r in self.refs])

    def positions(self) -> np.ndarray:
        return np.array([g.position for g in self.goals], dtype=np.float64) \
            if self.goals else np.zeros((0, 0))

    def by_source(self, source: str) -> list[int]:
        return [ref for ref, g in zip(self.refs, self.goals)
                if g.source == source]

    def save(self, directory: Path) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(directory / "goals.npz",
                            pixels=self.pixels[:len(self.goals)])
        (directory / "goals.jsonl").write_text(
            "".join(json.dumps({**g.meta(), "ref": int(ref)},
                               sort_keys=True) + "\n"
                    for ref, g in zip(self.refs, self.goals)),
            encoding="ascii")
        return directory

    @classmethod
    def load(cls, directory: Path, capacity: int = 512) -> "GoalBank | None":
        directory = Path(directory)
        blob = directory / "goals.npz"
        index = directory / "goals.jsonl"
        if not (blob.exists() and index.exists()):
            return None
        pixels = np.load(blob)["pixels"]
        if pixels.shape[0] == 0:
            return None
        bank = cls(int(pixels.shape[1]), max(capacity, int(pixels.shape[0])))
        for row, line in zip(pixels, index.read_text(
                encoding="ascii").splitlines()):
            meta = json.loads(line)
            slot = len(bank.goals)
            bank.add(Goal(pixels=np.asarray(row, dtype=np.uint8),
                          position=tuple(float(v) for v in meta["position"]),
                          scene=tuple(int(v) for v in meta["scene"]),
                          source=str(meta["source"]),
                          label=str(meta.get("label", "")),
                          tick=int(meta.get("tick", 0))))
            # REFS ARE AGENT STATE: a resumed run's stored goal_refs (in
            # replay, in the hindsight mirror, in the mission bindings)
            # must keep naming the same picture across the checkpoint.
            ref = meta.get("ref")
            if ref is not None:
                bank._slot_of.pop(bank.refs[slot], None)
                bank.refs[slot] = int(ref)
                bank._slot_of[int(ref)] = slot
                bank._next_ref = max(bank._next_ref, int(ref) + 1)
        return bank


# --------------------------------------------------------------------------
# the potential
# --------------------------------------------------------------------------
class GoalPotential:
    """Phi(s | g) = -d(s, g) / scale, in whatever units d speaks.

    With a trained reachability metric d is EXPECTED DECISIONS, which
    respects traversability: the moat is temporally far from the door it
    sits under. Without one it is Euclidean distance in the adapter's
    state space -- the portal potential, exactly -- so the fallback is
    the previous state of the art and not a hole.

    Potential-based by construction, and the shaping discount is 1 (see
    rl.reward.RewardSpec.shaping_gamma for the measurement that made it
    1): the sum telescopes, a loop is worth zero, standing still is worth
    zero, and only net approach pays.
    """

    __slots__ = ("metric", "scale", "reach_scale", "fallback_scale")

    def __init__(self, metric=None, reach_scale: float = 60.0,
                 fallback_scale: float = 100.0) -> None:
        self.metric = metric
        self.reach_scale = float(reach_scale)
        self.fallback_scale = float(fallback_scale)

    @property
    def learned(self) -> bool:
        return self.metric is not None and getattr(self.metric, "ready", False)

    def raw_distance(self, positions, scenes, goal_position,
                     goal_scene) -> np.ndarray:
        """Distance from many states to ONE goal, in the active units."""

        positions = np.atleast_2d(np.asarray(positions, dtype=np.float64))
        if self.learned:
            metric = self.metric
            return metric.distance(
                positions, np.array([metric.scenes.lookup(s) for s in scenes],
                                    dtype=np.int64),
                [goal_position], [metric.scenes.lookup(goal_scene)])
        goal = np.asarray(goal_position, dtype=np.float64)[None, :]
        far = np.linalg.norm(positions - goal, axis=1)
        # Different scenes have different coordinate frames; without a
        # learned metric there is no honest cross-scene number, so the
        # potential goes flat rather than lying.
        same = np.array([tuple(s) == tuple(goal_scene) for s in scenes])
        return np.where(same, far, np.nan)

    def value(self, state: GameState, goal: Goal) -> float:
        """Phi for one state. NaN-safe: an unmeasurable pair returns 0."""

        if not state.valid or goal is None:
            return 0.0
        raw = self.raw_distance([state.position], [state.scene],
                                goal.position, goal.scene)[0]
        if not np.isfinite(raw):
            return 0.0
        scale = self.reach_scale if self.learned else self.fallback_scale
        return -float(raw) / scale

    def reached(self, state: GameState, goal: Goal, radius: float) -> bool:
        """Is the goal achieved? Always measured in the STATE space.

        Deliberately NOT measured in the learned metric: a metric with a
        bug could declare arrival anywhere, and the success bit is what
        every posterior in the Director is built on.
        """

        if not state.valid or goal is None:
            return False
        if tuple(state.scene) != tuple(goal.scene):
            return False
        return distance(state.position, goal.position) <= float(radius)


# --------------------------------------------------------------------------
# hindsight
# --------------------------------------------------------------------------
class HindsightRelabeler:
    """Ring-2 mirror of the learner's replay, and the relabelling callback.

    The learner stores pixels, actions and flags in its own ring. This
    holds ONE parallel array -- the adapter's state at each stored step --
    with exactly the same (env, slot) addressing, and answers the only
    question the learner asks: given the sequence you just sampled, what
    is the goal and what were the rewards?

    Nothing here is game-specific: positions are the adapter's declared
    channels and scenes are its opaque ids.
    """

    __slots__ = ("n_envs", "capacity", "channels", "position", "scene",
                 "valid", "goal_ref", "base", "terminated", "potential",
                 "spec", "bank", "fraction", "rng", "relabels", "calls",
                 "skipped", "_scene_ids", "_scene_next")

    def __init__(self, n_envs: int, capacity: int, channels: int,
                 potential: GoalPotential, bank: GoalBank,
                 goal_bonus: float = 10.0, goal_radius: float = 150.0,
                 progress_weight: float = 1.0, step_cost: float = 0.002,
                 clip: float = 20.0, fraction: float = 0.8,
                 min_separation: float = 400.0,
                 seed: int = 0) -> None:
        self.n_envs = int(n_envs)
        self.capacity = int(capacity)
        self.channels = int(channels)
        shape = (self.n_envs, self.capacity)
        self.position = np.zeros(shape + (self.channels,), dtype=np.float32)
        self.scene = np.zeros(shape, dtype=np.int64)
        self.valid = np.zeros(shape, dtype=bool)
        self.goal_ref = np.full(shape, -1, dtype=np.int64)
        # WHAT THE ENVIRONMENT PAID THAT HAS NOTHING TO DO WITH THE GOAL:
        # the progress counter (the STAR, the only channel this game's
        # objective ever fires), the death penalty, the scene-discovery
        # bonus, novelty, the step cost. Relabelling swaps the GOAL terms
        # and must leave these alone. Measured 2026-08-12: without this
        # the learner trained on a three-term goal series and a star was
        # worth exactly zero to its reward head, while dying cost nothing
        # and was not even terminal -- so the cheapest behaviour under the
        # reward it actually optimised was to die immediately.
        self.base = np.zeros(shape, dtype=np.float32)
        self.terminated = np.zeros(shape, dtype=bool)
        self.potential = potential
        self.bank = bank
        self.spec = {"goal_bonus": float(goal_bonus),
                     "goal_radius": float(goal_radius),
                     "progress_weight": float(progress_weight),
                     "step_cost": float(step_cost),
                     "clip": float(clip),
                     # L-58 MIRRORED INTO HINDSIGHT (L-70): the director
                     # refuses a goal it is standing on; the relabeler
                     # did not, and drew from the window's own back half
                     # -- median 715 world units against a median 5,871
                     # at act time, with 26-32% already inside the
                     # arrival radius at t=0. The goal channel was
                     # trained on one distribution and deployed on
                     # another 8x apart.
                     "min_separation": max(float(min_separation),
                                           2.0 * float(goal_radius))}
        self.fraction = float(fraction)
        self.rng = np.random.default_rng(seed)
        self.relabels = 0
        self.calls = 0
        self.skipped = 0
        # Opaque scene tuples <-> dense ids, so the mirror can be a plain
        # integer array. Growing, never typed.
        self._scene_ids: dict[tuple, int] = {}
        self._scene_next: list[tuple] = []

    # -- writing ---------------------------------------------------------
    def scene_id(self, scene) -> int:
        key = tuple(int(v) for v in scene)
        known = self._scene_ids.get(key)
        if known is None:
            known = len(self._scene_next)
            self._scene_ids[key] = known
            self._scene_next.append(key)
        return known

    def scene_tuple(self, scene_id: int) -> tuple:
        scene_id = int(scene_id)
        if 0 <= scene_id < len(self._scene_next):
            return self._scene_next[scene_id]
        return ()

    def record(self, env_index: int, slot: int, state: GameState,
               goal_ref: int = -1, base_reward: float = 0.0,
               terminated: bool = False) -> None:
        """Mirror one stored step. Called with the learner's own slot.

        `base_reward` is this decision's reward MINUS its goal terms, and
        `terminated` is whether the environment ended the episode here for
        a reason that has nothing to do with a goal. Both are what
        relabelling must preserve.
        """

        env_index, slot = int(env_index), int(slot)
        if state.valid:
            self.position[env_index, slot] = np.asarray(
                state.position, dtype=np.float32)[:self.channels]
            self.scene[env_index, slot] = self.scene_id(state.scene)
        self.valid[env_index, slot] = bool(state.valid)
        self.goal_ref[env_index, slot] = int(goal_ref)
        self.base[env_index, slot] = float(base_reward)
        self.terminated[env_index, slot] = bool(terminated)

    # -- reading ----------------------------------------------------------
    def _reward_series(self, positions, scene_ids, goal_position, goal_scene,
                       is_first, base=None, terminated=None,
                       goal_terminal: bool = False) -> tuple:
        """Per-step reward and terminal for one window against one goal.

        Starts from what the environment ALREADY PAID minus its goal
        terms, and adds this goal's. Anything that is not about a goal --
        a progress counter, a death, a scene discovery, novelty, the step
        cost -- passes through untouched, because relabelling changes what
        the agent was TRYING to do and not what happened to it.
        """

        length = positions.shape[0]
        scenes = [self.scene_tuple(int(s)) for s in scene_ids]
        raw = self.potential.raw_distance(positions, scenes, goal_position,
                                          goal_scene)
        scale = (self.potential.reach_scale if self.potential.learned
                 else self.potential.fallback_scale)
        phi = np.where(np.isfinite(raw), -raw / scale, np.nan)
        reward = (np.array(base, dtype=np.float32).copy() if base is not None
                  else np.full(length, -self.spec["step_cost"],
                               dtype=np.float32))
        terminal = (np.array(terminated, dtype=bool).copy()
                    if terminated is not None
                    else np.zeros(length, dtype=bool))
        # Shaping telescopes: F_t = Phi_t - Phi_{t-1}. An episode boundary
        # inside the window is NOT a transition, so it pays nothing.
        for t in range(1, length):
            if is_first[t]:
                continue
            before, after = phi[t - 1], phi[t]
            if np.isfinite(before) and np.isfinite(after):
                reward[t] += self.spec["progress_weight"] * float(
                    after - before)
        # Arrival: measured in the STATE space, once, at the first step
        # that is inside the radius.
        gaps = np.linalg.norm(
            positions - np.asarray(goal_position, dtype=np.float32)[None, :],
            axis=1)
        same_scene = np.array([tuple(s) == tuple(goal_scene) for s in scenes])
        near = np.flatnonzero(same_scene & (gaps <= self.spec["goal_radius"]))
        if near.size:
            first = int(near[0])
            reward[first] += self.spec["goal_bonus"]
            # L-61, THE MOST EXPENSIVE DEFECT THIS PROGRAM HAS MEASURED
            # (2026-08-21). Hindsight relabels what the agent was TRYING
            # to do; it may not invent what HAPPENED to it. A goal drawn
            # from a window's own future is reached in 100% of relabelled
            # windows BY CONSTRUCTION, so marking that arrival terminal
            # taught the continuation head an episode-end rate of 1.25%
            # against a true 0.048% -- 138x miscalibrated, upweighted a
            # further 10x by cont_weight. Since the imagination discount
            # is gamma * cont, an advertised 33.3 s horizon was delivered
            # as 1.4 s and a star three minutes away was discounted by
            # 6.0e-57. Arrival is a REWARD; only the environment ends an
            # episode.
            if goal_terminal:
                terminal[first] = True
        clip = self.spec["clip"]
        return np.clip(reward, -clip, clip), terminal

    def relabel(self, envs: np.ndarray, rows: np.ndarray,
                is_first: np.ndarray) -> dict:
        """The learner's one question, answered.

        `envs` is [B], `rows` is [B, T] of slot indices into the learner's
        ring, `is_first` is [B, T]. Returns, for each sequence:

          goal_row   index inside the window whose frame IS the goal, or
                     -1 when the stored goal is kept (or none is honest)
          goal_bank  bank REF when goal_row is -1, else -1
          reward     [B, T] recomputed for whichever goal was chosen
          terminal   [B, T] the ENVIRONMENT'S OWN terminals, untouched --
                     hindsight relabels what the agent was trying to do,
                     never what happened to it (L-61)
          relabelled [B] bool

        The learner gathers the goal PIXELS itself: for goal_row >= 0 it
        is that step's own stored observation, which is why hindsight
        costs no extra memory at all.
        """

        self.calls += 1
        batch, length = rows.shape
        goal_row = np.full(batch, -1, dtype=np.int64)
        goal_bank = np.full(batch, -1, dtype=np.int64)
        reward = np.zeros((batch, length), dtype=np.float32)
        terminal = np.zeros((batch, length), dtype=bool)
        relabelled = np.zeros(batch, dtype=bool)

        for b in range(batch):
            env = int(envs[b])
            slots = rows[b]
            positions = self.position[env, slots]
            scene_ids = self.scene[env, slots]
            valid = self.valid[env, slots]
            if not valid.any():
                continue
            # HINDSIGHT: a state this window actually reached. Drawn from
            # the back half so most of the window is genuinely "before"
            # the goal and the shaping term has something to shape.
            use_hindsight = self.rng.random() < self.fraction
            stored = int(self.goal_ref[env, slots[0]])
            banked = self.bank.get(stored)
            if not use_hindsight and banked is not None:
                goal_bank[b] = stored
                goal_position = np.asarray(banked.position, dtype=np.float32)
                goal_scene = banked.scene
            else:
                pick = self._draw_hindsight(positions, scene_ids, valid,
                                            length)
                if pick < 0:
                    # Every state this window reached is under the
                    # agent's own feet: no goal beats a free one
                    # (L-25 / L-58 / L-70). The window still trains --
                    # on the no-goal distribution, which is exactly
                    # what a fresh boot with an empty bank looks like.
                    self.skipped += 1
                    if banked is not None:
                        goal_bank[b] = stored
                        goal_position = np.asarray(banked.position,
                                                   dtype=np.float32)
                        goal_scene = banked.scene
                    else:
                        reward[b] = np.clip(
                            self.base[env, slots], -self.spec["clip"],
                            self.spec["clip"])
                        terminal[b] = self.terminated[env, slots]
                        continue
                else:
                    goal_row[b] = pick
                    relabelled[b] = True
                    self.relabels += 1
                    goal_position = positions[pick]
                    goal_scene = self.scene_tuple(int(scene_ids[pick]))
            reward[b], terminal[b] = self._reward_series(
                positions, scene_ids, goal_position, goal_scene, is_first[b],
                base=self.base[env, slots],
                terminated=self.terminated[env, slots])
        return {"goal_row": goal_row, "goal_bank": goal_bank,
                "reward": reward, "terminal": terminal,
                "relabelled": relabelled}

    def _draw_hindsight(self, positions, scene_ids, valid,
                        length: int) -> int:
        """A hindsight goal at ACT-TIME DISTANCE, or -1 (L-70).

        Candidates are states this window actually reached, in the
        window's OWN starting scene (a cross-scene Euclidean gap is not
        a statement about anything, so such a goal can never be
        approached OR arrived at), from the back half so most of the
        window is genuinely "before" the goal, and at least
        `min_separation` of real walking away from where the window
        started. With nothing that far, the FARTHEST candidate is taken
        provided it is outside the arrival radius; otherwise there is no
        honest goal in this window at all.
        """

        live = np.flatnonzero(valid)
        if live.size == 0:
            return -1
        start = int(live[0])
        origin = positions[start]
        origin_scene = int(scene_ids[start])
        half = max(1, length // 2)
        same = valid & (scene_ids == origin_scene)
        pool = np.flatnonzero(same)
        pool = pool[pool >= half]
        if pool.size == 0:
            pool = np.flatnonzero(same)
            pool = pool[pool > start]
        if pool.size == 0:
            return -1
        gaps = np.linalg.norm(positions[pool] - origin[None, :], axis=1)
        far = pool[gaps >= self.spec["min_separation"]]
        if far.size:
            return int(far[self.rng.integers(0, far.size)])
        best = int(np.argmax(gaps))
        if float(gaps[best]) <= self.spec["goal_radius"]:
            return -1
        return int(pool[best])

    def report(self) -> dict:
        return {"calls": self.calls, "relabels": self.relabels,
                "skipped": self.skipped,
                "fraction": self.fraction,
                "learned_metric": bool(self.potential.learned),
                "bank": len(self.bank),
                "scenes": len(self._scene_next)}


__all__ = [
    "GOAL_SOURCES",
    "Goal",
    "GoalBank",
    "GoalPotential",
    "HindsightRelabeler",
]
