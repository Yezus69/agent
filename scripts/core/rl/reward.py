"""Game-generic reward primitives (architecture v3 §6).

Nothing here knows a game. The adapter supplies `GameState`; these
primitives compose the practice reward from it:

  * TARGET PROGRESS -- potential-based shaping on distance to a target
    in the adapter's state space, F = gamma*Phi(s') - Phi(s) with
    Phi(s) = -||pos(s) - pos(target)|| / scale. Potential-based shaping
    is policy-invariant at the optimum (Ng, Harada & Russell 1999), so
    the shaping term cannot be farmed for its own sake. The target is
    always a state the agent itself visited (see rl.rings); a
    hand-typed coordinate is a rule-3 violation, not a shortcut.
  * GOAL PROGRESS -- the SAME shaping, against a goal the policy can
    SEE (rl.goals). This is the general case the three mechanisms above
    it are instances of, and it exists because the policy had no goal
    input: nothing in the agent's observation distinguished "get to the
    door" from "climb the mountain", so every new objective needed new
    reward code here. A goal carries a picture for the policy and a
    ring-2 state for this side, the distance is measured by an injected
    `rl.goals.GoalPotential` -- expected DECISIONS once a reachability
    metric is trained, Euclidean until then, which is the portal
    potential exactly -- and a new objective therefore costs DATA, not
    code. The term is off unless BOTH a potential and a goal are handed
    in, so every existing arm reproduces line for line.
  * EVENT BONUS / PENALTY -- monotone counter increments, death, and a
    per-decision timeout cost.
  * DISPLACEMENT -- a RATCHET on how far the agent has got from where
    this episode started, paid once for each new record. This is the
    term the previous session's negative result asked for in writing: a
    visual potential at distance is an ORIENTATION signal and an agent
    satisfies it by aiming, so a mechanism that wants travelling has to
    pay for travelling. Being a one-way ratchet within an episode it
    cannot be farmed by pacing, and being reset at every episode
    boundary it stays an exploration bonus rather than a score.
  * NOVELTY -- count-based intrinsic bonus over a coarse grid of the
    same abstract state vector; adapter-independent.
  * SCENE DISCOVERY -- the same count-based bonus applied to the
    adapter's DISCRETE scene channel. A game's scene graph is a set of
    opaque ids with no ordering in it; entering one the agent has
    hardly ever seen is the single most informative thing that can
    happen in a practice episode, and before this existed the stack
    paid exactly zero for it (measured: 0 scene changes in 30 minutes
    of practice and 24k claim decisions). Decaying as 1/sqrt(entries)
    is what stops an agent farming a doorway.

Terminal semantics handed to the learner:
  terminated -- absorbing: death, or the practice goal reached. Value
                after it is zero and the learner must NOT bootstrap.
  truncated  -- the episode was cut (timeout, scene change) but the
                world went on. The learner bootstraps.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from rl.adapter import GameState
from rl.view import deck_distance as _deck_gap


@dataclass(frozen=True, slots=True)
class Target:
    """A practice target: a state the agent itself reached.

    `source` records HOW it was selected (max-progress frame, novel
    cell, ...) so a run's targets are auditable back to experience.
    """

    position: tuple[float, ...]
    scene: tuple[int, ...]
    source: str

    def __post_init__(self) -> None:
        if not self.position:
            raise ValueError("a target needs a position in the state space")
        if not self.source:
            raise ValueError("a target must record its provenance")


def distance(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    if len(a) != len(b):
        raise ValueError("state channels differ in width")
    return math.sqrt(sum((x - y) * (x - y) for x, y in zip(a, b)))


class NoveltyCounts:
    """Count-based visit counts over PLACE keys, shared across a campaign.

    L-79 (2026-08-22): the key used to be floor(position / cell) — a
    coordinate grid the next game cannot supply. The caller now supplies
    the key itself, and in the mind stack that key is the place graph's
    visual place identity ((scene..., place_id) from tolerant view
    clustering, rl.view.PlaceIndex). This class only counts; it no
    longer knows how places are defined — which is exactly what makes it
    portable.

    Not reset per episode, so the bonus decays as the agent re-treads
    ground.
    """

    __slots__ = ("counts",)

    def __init__(self, cell: float | None = None) -> None:
        # `cell` accepted and ignored for one transition: the coordinate
        # grid it sized is gone (L-79).
        del cell
        self.counts: dict[tuple, int] = {}

    def visit(self, key) -> float:
        """Record a visit to `key`; return 1/sqrt(count) after it."""

        key = tuple(key)
        count = self.counts.get(key, 0) + 1
        self.counts[key] = count
        return 1.0 / math.sqrt(count)

    @property
    def cells(self) -> int:
        return len(self.counts)


class SceneCounts:
    """Entry counts per discrete scene, shared across the fleet.

    The scene channel is whatever the adapter declares it to be -- a
    (level, area) pair here, a room id elsewhere. Nothing in this class
    knows which.
    """

    __slots__ = ("counts", "order")

    def __init__(self) -> None:
        self.counts: dict[tuple, int] = {}
        self.order: list[tuple] = []

    def enter(self, scene: tuple) -> int:
        """Record an entry into `scene`; return the count after it."""

        scene = tuple(scene)
        if scene not in self.counts:
            self.order.append(scene)
        count = self.counts.get(scene, 0) + 1
        self.counts[scene] = count
        return count

    def seen(self, scene: tuple) -> bool:
        return tuple(scene) in self.counts

    @property
    def scenes(self) -> int:
        return len(self.counts)

    def meta(self) -> dict:
        return {"order": [list(s) for s in self.order],
                "counts": [{"scene": list(s), "count": c}
                           for s, c in self.counts.items()]}


@dataclass(frozen=True, slots=True)
class RewardStep:
    reward: float
    terminated: bool
    truncated: bool
    reason: str
    components: dict = field(default_factory=dict)


def potential_shaping(gamma: float, previous: float, current: float) -> float:
    """F = gamma*Phi(s') - Phi(s). Telescopes, so loops earn nothing."""

    return gamma * current - previous


@dataclass(frozen=True, slots=True)
class RewardSpec:
    """Every knob the engine reads, lifted out of Config once."""

    gamma: float
    # The discount used INSIDE potential-based shaping, which is not the
    # learner's gamma and should not be.
    #
    # F = g*Phi(s') - Phi(s) with g < 1 and Phi = -d/scale carries a term
    # (g-1)*Phi = +(1-g)*d/scale: a standing bonus PROPORTIONAL TO HOW FAR
    # THE AGENT IS FROM THE TARGET. Ng, Harada & Russell's invariance
    # theorem still holds for an optimal agent in the discounted MDP, but
    # a learner whose critic is still wrong -- and whose imagination
    # horizon is 15 steps -- sees "being far away pays". At the previous
    # settings (gamma .997, scale 500, an 8080-unit target) that offset
    # was 0.049 per decision, the same size as the whole novelty bonus.
    # At g = 1 the term telescopes EXACTLY: a loop earns zero, an
    # approach earns the change in potential, standing still earns
    # nothing, and nothing is farmable.
    shaping_gamma: float
    step_cost: float
    death_penalty: float
    counter_bonus: float
    progress_scale: float
    progress_weight: float
    novelty_weight: float
    clip: float
    terminate_on_counter: bool
    terminate_on_scene_change: bool
    terminate_on_death: bool = True
    target_bonus: float = 10.0
    target_radius: float = 150.0
    terminate_on_target: bool = True
    scene_bonus: float = 15.0
    # Pay for LOCOMOTION. Weight on the ratchet over the episode's
    # furthest reach from its own start, in the same units as target
    # progress (world units / progress_scale). Zero is off.
    displacement_weight: float = 0.0
    # Discovering a scene is a SUCCESS worth ending an episode on; the
    # tenth entry through the same door is not, and ending there would
    # stop the agent one stride inside every room it ever reaches. With
    # this on, only a scene entered for the FIRST time terminates.
    terminate_on_new_scene_only: bool = True
    # Weight on the DISTILLED referent potential (rl.field). Zero is the
    # control arm: identical machinery, no reasoner in it anywhere.
    field_weight: float = 0.0
    # OFF by default: the potential is already bounded to [0, 1], so the
    # term is bounded by the weight, and any clip that binds needs the
    # carry below to stay non-farmable. Set it only to tame a noisy
    # predictor, never as a matter of course.
    field_clip: float = 1e9
    # THE GOAL TERM (rl.goals). Weight on shaping toward the goal the
    # policy is currently being shown, its arrival bonus, and the VIEW
    # tolerance -- against the goal's deck at a fixed tau, never in the
    # learned metric -- within which the goal counts as achieved (L-79:
    # the old 150-unit coordinate radius is gone; arrival is judged on
    # the screen because the screen is what every game supplies). These
    # are live numbers rather than a default-off knob because the term
    # gates on the GOAL, not on the weight: with no goal and no
    # potential nothing here runs.
    goal_weight: float = 1.0
    goal_bonus: float = 10.0
    goal_tau: float = 0.9
    # A learned metric is a NETWORK, and a network can step. It is also
    # retrained live (config.reach_train_every_ticks), so d(s, g) moves
    # under a standing agent in a way a Euclidean distance never did.
    # The clip bounds one decision's shaping; the carry below keeps the
    # sum telescoping so the bound cannot be farmed by provoking a jump.
    # Defaults to the engine's own reward clip -- a term that alone
    # saturates the whole per-decision budget is already pathological.
    goal_clip: float = 20.0

    @classmethod
    def from_config(cls, config) -> "RewardSpec":
        return cls(
            gamma=float(config.gamma),
            shaping_gamma=float(getattr(config, "reward_shaping_gamma", 1.0)),
            step_cost=float(config.reward_step_cost),
            death_penalty=float(config.reward_death_penalty),
            counter_bonus=float(config.reward_counter_bonus),
            progress_scale=float(config.reward_progress_scale),
            progress_weight=float(config.reward_progress_weight),
            novelty_weight=float(config.reward_novelty_weight),
            clip=float(config.reward_clip),
            terminate_on_counter=bool(config.terminate_on_counter),
            terminate_on_scene_change=bool(config.terminate_on_scene_change),
            terminate_on_death=bool(
                getattr(config, "terminate_on_death", True)),
            target_bonus=float(getattr(config, "reward_target_bonus", 10.0)),
            target_radius=float(
                getattr(config, "target_reached_radius", 150.0)),
            terminate_on_target=bool(
                getattr(config, "terminate_on_target", True)),
            scene_bonus=float(getattr(config, "reward_scene_bonus", 15.0)),
            displacement_weight=float(
                getattr(config, "reward_displacement_weight", 0.0)),
            terminate_on_new_scene_only=bool(
                getattr(config, "terminate_on_new_scene_only", True)),
            field_weight=float(getattr(config, "reward_field_weight", 0.0)),
            field_clip=float(getattr(config, "reward_field_clip", 1.0)),
            goal_weight=float(getattr(config, "reward_goal_weight", 1.0)),
            goal_bonus=float(getattr(config, "reward_goal_bonus", 10.0)),
            goal_tau=float(getattr(config, "goal_reached_tau", 0.9)),
            goal_clip=float(getattr(config, "reward_goal_clip",
                                    getattr(config, "reward_clip", 20.0))),
        )


class RewardEngine:
    """One instance's practice reward. Constructed once, reset per episode."""

    def __init__(self, spec: RewardSpec, novelty: NoveltyCounts | None = None,
                 scenes: SceneCounts | None = None, goal_potential=None):
        self.spec = spec
        self.novelty = novelty
        self.scenes = scenes
        self.target: Target | None = None
        self.previous: GameState | None = None
        self.episode_return = 0.0
        self.episode_ticks = 0
        self.closest_distance = float("inf")   # closest approach to target
        self.reached_target = False
        self.field: float | None = None
        self.field_carry = 0.0
        # The goal side. `goal_potential` is an `rl.goals.GoalPotential`,
        # INJECTED and never imported: rl.goals imports this module for
        # Target and distance, so an import here would be a cycle, and
        # the engine needs nothing from it but `.value`, `.reached` and
        # `.learned`. None = the whole goal term is off.
        self.goal_potential = goal_potential
        self.goal = None
        self.external_bonus = 0.0
        self.goal_phi: float | None = None
        # Which units `goal_phi` was measured in. A metric that finishes
        # training MID-EPISODE (reach_online is on by default, and it
        # retrains every 20 vec-steps) silently swaps world units for
        # decisions; the difference of two potentials across that swap is
        # not progress, it is a change of ruler, and it would be paid out
        # in one decision the size of the whole episode.
        self.goal_learned = False
        self.goal_carry = 0.0
        self.closest_goal_distance = float("inf")
        self.reached_goal = False
        # The displacement ratchet's state: where this leg of the episode
        # began, and the furthest the agent has got from it so far.
        self.origin: tuple[float, ...] | None = None
        self.origin_scene: tuple[int, ...] | None = None
        self.max_reach = 0.0
        self.scene_legs = 0
        # L-73: (from_scene, to_scene) pairs already paid THIS EPISODE.
        self.scene_pairs_paid: set = set()

    # -- potential ----------------------------------------------------
    def potential(self, state: GameState) -> float:
        if self.target is None or not state.valid:
            return 0.0
        if state.scene != self.target.scene:
            return 0.0
        return -distance(state.position, self.target.position) \
            / self.spec.progress_scale

    def goal_phi_at(self, state: GameState) -> float | None:
        """Phi(state | goal), or None when there is nothing to measure.

        None and 0.0 are different answers and must not be confused: the
        potential returns 0.0 both AT the goal and when the pair is
        unmeasurable (different scenes, no learned metric), and treating
        the second as the first would pay a full potential's worth of
        reward the moment a goal became measurable.
        """

        if self.goal is None or self.goal_potential is None or not state.valid:
            return None
        return float(self.goal_potential.value(state, self.goal))

    def _goal_regime(self) -> bool:
        return bool(getattr(self.goal_potential, "learned", False))

    def set_goal(self, goal) -> None:
        """Hand this episode a goal (may be None), and re-anchor on it.

        The success bit and the closest approach reset with it, so the
        arrival bonus is payable once per GOAL rather than once per
        episode -- the same rule `retarget` follows for targets, for the
        same reason: an episode that is handed a second objective has
        done two things, not one.
        """

        self.goal = goal
        self.reached_goal = False
        self.closest_goal_distance = float("inf")
        self.goal_carry = 0.0
        self.goal_learned = self._goal_regime()
        self.goal_phi = None
        previous = self.previous
        if goal is None or previous is None or not previous.valid:
            return
        self.goal_phi = self.goal_phi_at(previous)
        if previous.view is not None \
                and tuple(previous.scene) == tuple(goal.scene):
            self.closest_goal_distance = _deck_gap(previous.view, goal.deck)

    def begin(self, state: GameState, target: Target | None,
              goal=None) -> None:
        """Start an episode at `state`, chasing `target` and/or `goal`.

        Both may be None. They are not alternatives: a target is a
        coordinate the reward side picked, a goal is a PICTURE the policy
        is also shown, and a run may carry either, both, or neither.
        """

        self.target = target
        self.previous = state if state.valid else None
        self.episode_return = 0.0
        self.episode_ticks = 0
        self.external_bonus = 0.0     # an event bonus never crosses legs
        self.closest_distance = float("inf")
        self.reached_target = False
        self.field = None
        self.field_carry = 0.0
        self.scene_legs = 0
        self.scene_pairs_paid = set()      # L-73, reset per EPISODE
        self.set_goal(goal)
        self._begin_leg(state)
        # An episode STARTING in a scene is familiarity with it, exactly
        # like entering it. Without this the scene an agent lives in has
        # a visit count of zero, so walking back out of a door and in
        # again would pay the full discovery bonus both ways -- the
        # doorway farm the decay exists to prevent.
        if self.scenes is not None and state.valid and state.in_world:
            self.scenes.enter(state.scene)
        if target is not None and state.valid and state.scene == target.scene:
            self.closest_distance = distance(state.position, target.position)

    def _begin_leg(self, state: GameState) -> None:
        """Anchor the displacement ratchet at `state`.

        A "leg" is a stretch of one episode inside one scene. Distances
        are only meaningful within a scene -- two rooms are not two
        views of one coordinate frame -- so crossing a scene boundary
        starts a fresh leg rather than crediting the jump as travel.
        """

        if state is not None and state.valid and state.in_world:
            self.origin = tuple(state.position)
            self.origin_scene = tuple(state.scene)
        else:
            self.origin = None
            self.origin_scene = None
        self.max_reach = 0.0

    def retarget(self, target: Target | None) -> None:
        """Hand this episode a new target mid-flight.

        Called when an episode crosses into a scene it has been in
        before and keeps playing: the target it was chasing belongs to
        the room it just left. The success bit resets with it, so the
        arrival bonus is payable once per target, not once per episode.
        """

        self.target = target
        self.reached_target = False
        self.closest_distance = float("inf")
        if (target is not None and self.previous is not None
                and self.previous.valid
                and self.previous.scene == target.scene):
            self.closest_distance = distance(self.previous.position,
                                             target.position)

    # -- one decision --------------------------------------------------
    def step(self, state: GameState, field: float | None = None,
             place_key=None) -> RewardStep:
        """Score one transition. `place_key` is the caller's place
        identity for `state` (the graph's visual key); the novelty term
        counts on it and pays nothing without one."""

        spec = self.spec
        if not state.valid:
            # No frame this decision: the instance contributes nothing.
            return RewardStep(0.0, False, False, "invalid", {})
        previous = self.previous
        previous_field, self.field = self.field, field
        self.previous = state
        if previous is None or not previous.valid:
            # First valid sample of an episode: no transition to score.
            return RewardStep(0.0, False, False, "first", {})

        components: dict[str, float] = {}
        reward = -spec.step_cost
        components["step_cost"] = -spec.step_cost
        terminated = False
        truncated = False
        reason = ""

        # EXTERNAL EVENT BONUS: a semantic event the game itself does not
        # announce, injected by the practice loop (2026-08-18: a mission
        # step's first grounded confirmation — progress inferred from the
        # interaction, per the owner's sparse-reward directive). Read
        # once, cleared, non-terminal; the injector owns the anti-farm
        # discipline (milestones are once-ever by construction).
        if self.external_bonus:
            reward += self.external_bonus
            components["external"] = self.external_bonus
            self.external_bonus = 0.0

        scene_changed = previous.scene != state.scene
        played_on = False        # crossed into a known scene and kept going
        died = previous.alive and not state.alive

        gained = 0
        if len(previous.counters) == len(state.counters):
            gained = sum(max(0, b - a)
                         for a, b in zip(previous.counters, state.counters))
        if gained > 0:
            bonus = spec.counter_bonus * gained
            reward += bonus
            components["counter"] = bonus
            reason = "counter"
            if spec.terminate_on_counter:
                terminated = True

        # Reaching the target is the reach task's SUCCESS BIT, so it is a
        # bonus in its own right; shaping alone would leave the Director
        # with nothing to form a posterior over. It is paid ONCE per
        # episode, and by default it does NOT end the episode: a
        # nominated target is usually a place to act FROM, and a terminal
        # there would stop the agent a stride short of the thing it was
        # sent to do.
        if (self.target is not None and not scene_changed
                and not self.reached_target
                and state.scene == self.target.scene):
            reach = distance(state.position, self.target.position)
            if reach <= spec.target_radius:
                self.reached_target = True
                reward += spec.target_bonus
                components["target"] = spec.target_bonus
                reason = "target"
                if spec.terminate_on_target:
                    terminated = True

        # Arriving at the GOAL. Judged against the goal's view DECK at a
        # FIXED tolerance (rl.goals.GoalPotential.reached) -- a learned
        # metric with a bug could declare arrival anywhere, and this bit
        # is what the Director's posteriors and every hindsight relabel
        # are built on. Paid once per goal, and it terminates or not by
        # the same rule the target term follows.
        if (self.goal is not None and self.goal_potential is not None
                and not self.reached_goal and not scene_changed
                and self.goal_potential.reached(state, self.goal,
                                                spec.goal_tau)):
            self.reached_goal = True
            reward += spec.goal_bonus
            components["goal"] = spec.goal_bonus
            reason = "goal"
            if spec.terminate_on_target:
                terminated = True

        # A scene change is the coarsest progress a game emits, and the
        # only channel that says "you are somewhere structurally new".
        # Paying for it (decayed by familiarity) is what makes a scene
        # graph climbable; SCENE_ADVANCE terminates as a SUCCESS so the
        # Director can form a posterior over it.
        if scene_changed and state.in_world:
            count = self.scenes.enter(state.scene) if self.scenes is not None \
                else 1
            # L-73 -- A DOORWAY PAYS ONCE PER LEG (L-37's rule, scene
            # edition; L-25's sixth conviction). Measured live on run5
            # (2026-08-21): with re-entries non-terminal, two envs
            # shuttled across the castle threshold every 2-4 seconds and
            # took scene_entries from 1 to 13 in ninety seconds. The
            # 1/sqrt(entries) decay bounds the SCORE (economy_report
            # certified it) and does nothing about the RATE: at the 13th
            # entry a crossing still paid 4.2 against a step cost of
            # 0.002, every two seconds, while the agent stood in the
            # doorway going nowhere. A crossing is progress the first
            # time a leg makes it and a tic thereafter.
            pair = (tuple(previous.scene), tuple(state.scene))
            reason = "scene_advance"
            if pair in self.scene_pairs_paid:
                components["scene_repeat"] = 1.0
                components["scene_entries"] = float(count)
            else:
                self.scene_pairs_paid.add(pair)
                bonus = spec.scene_bonus / math.sqrt(count)
                reward += bonus
                components["scene"] = bonus
                components["scene_entries"] = float(count)
            first_ever = count <= 1
            if spec.terminate_on_scene_change and (
                    first_ever or not spec.terminate_on_new_scene_only):
                terminated = True
            else:
                # Playing on into a known room: the ratchet's origin and
                # the shaping target both belonged to the room behind.
                played_on = True
                self.scene_legs += 1
                self._begin_leg(state)
                self.retarget(None)

        if died:
            reward -= spec.death_penalty
            components["death"] = -spec.death_penalty
            reason = "death"
            if spec.terminate_on_death:
                terminated = True

        if not scene_changed and self.target is not None:
            shaping = spec.progress_weight * potential_shaping(
                spec.shaping_gamma, self.potential(previous),
                self.potential(state))
            reward += shaping
            components["progress"] = shaping
            if state.scene == self.target.scene:
                self.closest_distance = min(
                    self.closest_distance,
                    distance(state.position, self.target.position))

        # The distilled referent potential: the bridge's dense half. It
        # is a function of PIXELS, so it keeps working where the abstract
        # position says nothing -- and being potential-based, swinging
        # the camera to and fro telescopes to zero. Suppressed across a
        # scene change, where the two frames are not comparable views of
        # anything.
        if (spec.field_weight != 0.0 and field is not None
                and previous_field is not None and not scene_changed):
            # A distilled predictor is not noiseless, so the term is
            # clipped -- but a naive clip is FARMABLE: gain slowly under
            # the clip, then snap the camera away and have the loss
            # clipped. Carrying the clipped remainder forward keeps the
            # sum telescoping exactly, so the exploit pays back what it
            # took on the next decision.
            raw = spec.field_weight * potential_shaping(
                spec.shaping_gamma, previous_field, field) + self.field_carry
            shaped = max(-spec.field_clip, min(spec.field_clip, raw))
            self.field_carry = raw - shaped
            reward += shaped
            components["field"] = shaped

        # THE GOAL TERM. Identical machinery to the target term above --
        # potential-based, shaping_gamma, telescoping -- over a distance
        # that is EXPECTED DECISIONS once rl.reach is trained and plain
        # Euclidean until then. Two suppressions, and both are measured
        # rather than defensive:
        #   * across a scene change, exactly as the field term is: two
        #     rooms are not two views of one coordinate frame, and the
        #     Euclidean fallback says so by returning NaN;
        #   * across a change of RULER, when the metric goes from
        #     untrained to trained mid-episode. Phi is -d/scale in both
        #     regimes but d means different things, and the difference
        #     across the swap is not travel.
        # `goal_phi` is re-anchored either way, so a suppressed decision
        # costs one decision of shaping and never leaves a debt behind.
        goal_phi = self.goal_phi_at(state)
        goal_learned = self._goal_regime()
        if (spec.goal_weight != 0.0 and goal_phi is not None
                and self.goal_phi is not None and not scene_changed
                and goal_learned == self.goal_learned):
            # Same CARRY trick as the field term, and the same reason: a
            # naive clip is farmable -- take the gain under the clip, then
            # provoke a jump and have the loss clipped away. Carrying the
            # remainder forward makes the exploit pay itself back on the
            # next decision.
            raw = spec.goal_weight * potential_shaping(
                spec.shaping_gamma, self.goal_phi, goal_phi) + self.goal_carry
            shaped = max(-spec.goal_clip, min(spec.goal_clip, raw))
            self.goal_carry = raw - shaped
            reward += shaped
            components["goal_progress"] = shaped
        self.goal_phi = goal_phi
        self.goal_learned = goal_learned
        if (self.goal is not None and state.view is not None
                and tuple(state.scene) == tuple(self.goal.scene)):
            self.closest_goal_distance = min(
                self.closest_goal_distance,
                _deck_gap(state.view, self.goal.deck))

        # PAY FOR LOCOMOTION -- BUT ONLY WHEN THERE IS NOTHING TO WALK
        # TOWARD. A one-way ratchet on the furthest the agent has got
        # from where this leg began. It cannot be farmed by pacing, and
        # it is how an agent finds its FIRST portal in a game whose scene
        # graph is still empty.
        #
        # It must not run beside a target, and the reason is measured.
        # It pays the same for travel in EVERY direction; a target pays
        # for one. Running 8000 units the wrong way was worth 30% of
        # walking 8000 units to the door -- and there are many wrong
        # directions and one right one. Left on beside the shaping term
        # for five hours, it taught the agent to fall in the moat: the
        # twelve closest states it ever reached were all 964 units BELOW
        # the door, in the water, because falling is the cheapest travel
        # a 3D game sells. Undirected locomotion is satisfied by the
        # cheapest locomotion available, exactly as an orientation signal
        # is satisfied by aiming. A GOAL stands it down for the same
        # reason a target does: the moat is undirected travel winning
        # against a directed signal, and which of the two directed
        # signals is running makes no difference to that argument.
        if (spec.displacement_weight != 0.0 and self.target is None
                and self.goal is None
                and self.origin is not None
                and not scene_changed and state.in_world
                and tuple(state.scene) == self.origin_scene
                and len(state.position) == len(self.origin)):
            reach = distance(state.position, self.origin)
            if reach > self.max_reach:
                gain = spec.displacement_weight * (reach - self.max_reach) \
                    / spec.progress_scale
                self.max_reach = reach
                reward += gain
                components["displacement"] = gain

        if self.novelty is not None and spec.novelty_weight > 0.0 \
                and place_key is not None:
            intrinsic = spec.novelty_weight * self.novelty.visit(place_key)
            reward += intrinsic
            components["novelty"] = intrinsic

        # Leaving the world entirely (a game-over back to a menu) is not
        # progress and is not scored: the episode is simply cut.
        if (scene_changed and not terminated and not played_on
                and spec.terminate_on_scene_change):
            truncated = True
            reason = reason or "scene_exit"

        # Settle any clipped remainder before the episode closes, or an
        # agent could bank the unpaid half by provoking a jump and ending
        # on the debt. Below the scene_exit truncation above, not over it:
        # a cut episode closes too, and the debt has to die with it.
        # With the defaults (no field clip, a goal clip that only a
        # pathological metric step reaches) this is a no-op.
        if terminated or truncated:
            if self.field_carry:
                reward += self.field_carry
                components["field_carry"] = self.field_carry
                self.field_carry = 0.0
            if self.goal_carry:
                reward += self.goal_carry
                components["goal_carry"] = self.goal_carry
                self.goal_carry = 0.0

        reward = max(-spec.clip, min(spec.clip, reward))
        self.episode_return += reward
        self.episode_ticks += 1
        return RewardStep(reward, terminated, truncated, reason, components)


__all__ = [
    "NoveltyCounts",
    "potential_shaping",
    "RewardEngine",
    "RewardSpec",
    "RewardStep",
    "SceneCounts",
    "Target",
    "distance",
]
