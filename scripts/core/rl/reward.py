"""Compose portable rewards from events, visual novelty, and goal progress."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from rl.adapter import GameState
from rl.view import deck_distance


class NoveltyCounts:
    """Campaign-wide visit counts over caller-defined visual place keys."""

    __slots__ = ("counts",)

    def __init__(self) -> None:
        self.counts: dict[tuple, int] = {}

    def visit(self, key) -> float:
        key = tuple(key)
        count = self.counts.get(key, 0) + 1
        self.counts[key] = count
        if count == 1:
            # A place seen once is not yet a place. Representational
            # churn (water, particles, animated texture) mints endless
            # one-off keys; paying first sightings makes noise the
            # best-paying region of the world. Real places re-identify
            # within seconds and start earning then.
            return 0.0
        return 1 / math.sqrt(count)

class SceneCounts:
    """Campaign-wide entry counts and residence over opaque scene ids."""

    __slots__ = ("counts", "order", "dwell")

    def __init__(self) -> None:
        self.counts: dict[tuple, int] = {}
        self.order: list[tuple] = []
        # decisions spent inside each scene, fleet-wide: the residence
        # record that tells a regression from a discovery.
        self.dwell: dict[tuple, int] = {}

    def known(self, scene: tuple) -> bool:
        return tuple(scene) in self.counts

    def enter(self, scene: tuple) -> int:
        scene = tuple(scene)
        if scene not in self.counts:
            self.order.append(scene)
        count = self.counts.get(scene, 0) + 1
        self.counts[scene] = count
        return count

    def note(self, scene: tuple) -> None:
        """Register a scene as known without counting an entry.

        Leg starts call this: a savestate restored inside a scene is not a
        crossing, and counting it would devalue the real doorway bonus.
        """

        scene = tuple(scene)
        if scene not in self.counts:
            self.order.append(scene)
            self.counts[scene] = 0

    def tick(self, scene: tuple) -> None:
        scene = tuple(scene)
        self.dwell[scene] = self.dwell.get(scene, 0) + 1

    def discovered_after(self, scene: tuple, other: tuple) -> bool:
        """Whether `scene` was first seen LATER in the campaign than
        `other` — a stable, monotone depth ordering (residence ratios
        invert once practice concentrates in deep scenes)."""

        order = self.order
        if tuple(scene) not in self.counts or tuple(other) not in self.counts:
            return False
        return order.index(tuple(scene)) > order.index(tuple(other))

    @property
    def scenes(self) -> int:
        return len(self.counts)

    def meta(self) -> dict:
        return {
            "order": [list(scene) for scene in self.order],
            "counts": [
                {"scene": list(scene), "count": count}
                for scene, count in self.counts.items()
            ],
            "dwell": [
                {"scene": list(scene), "ticks": ticks}
                for scene, ticks in self.dwell.items()
            ],
        }


@dataclass(frozen=True, slots=True)
class RewardStep:
    reward: float
    terminated: bool
    truncated: bool
    reason: str
    components: dict[str, float] = field(default_factory=dict)


def potential_shaping(previous: float, current: float) -> float:
    """Exact telescoping progress: a loop and standing still earn zero."""

    return current - previous


@dataclass(frozen=True, slots=True)
class RewardSpec:
    step_cost: float
    death_penalty: float
    counter_bonus: float
    scene_bonus: float
    goal_bonus: float
    novelty_weight: float
    goal_weight: float
    goal_tau: float
    clip: float
    terminate_on_counter: bool
    terminate_on_scene_change: bool
    terminate_on_new_scene_only: bool
    terminate_on_death: bool
    terminate_on_goal: bool

    @classmethod
    def from_config(cls, config) -> "RewardSpec":
        return cls(
            step_cost=float(config.reward_step_cost),
            death_penalty=float(config.reward_death_penalty),
            counter_bonus=float(config.reward_counter_bonus),
            scene_bonus=float(config.reward_scene_bonus),
            goal_bonus=float(config.reward_goal_bonus),
            novelty_weight=float(config.reward_novelty_weight),
            goal_weight=float(config.reward_goal_weight),
            goal_tau=float(config.goal_reached_tau),
            clip=float(config.reward_clip),
            terminate_on_counter=bool(config.terminate_on_counter),
            terminate_on_scene_change=bool(config.terminate_on_scene_change),
            terminate_on_new_scene_only=bool(
                config.terminate_on_new_scene_only
            ),
            terminate_on_death=bool(config.terminate_on_death),
            terminate_on_goal=bool(config.terminate_on_goal),
        )


class RewardEngine:
    """Score one environment's transitions; reset state at each leg."""

    def __init__(
        self,
        spec: RewardSpec,
        novelty: NoveltyCounts | None = None,
        scenes: SceneCounts | None = None,
        goal_potential=None,
    ) -> None:
        self.spec = spec
        self.novelty = novelty
        self.scenes = scenes
        self.goal_potential = goal_potential
        self.previous: GameState | None = None
        self.goal = None
        self.goal_phi: float | None = None
        self.goal_learned = False
        self.goal_carry = 0.0
        self.reached_goal = False
        self.closest_goal_distance = float("inf")
        self.scene_pairs_paid: set[tuple[tuple, tuple]] = set()
        self.external_bonus = 0.0
        # The leg started from the game's canonical start (the exam's
        # configuration): its first crossing is route progress by
        # definition and stays paid past the dwell gate. True by default
        # so evaluation, which always plays from fresh boots, matches.
        self.spawn_leg = True

    def _goal_phi_at(self, state: GameState) -> float | None:
        if self.goal is None or self.goal_potential is None or not state.valid:
            return None
        return float(self.goal_potential.value(state, self.goal))

    def _goal_regime(self) -> bool:
        return bool(getattr(self.goal_potential, "learned", False))

    def set_goal(self, goal) -> None:
        """Select a new visual goal and anchor its shaping potential."""

        self.goal = goal
        self.goal_phi = None
        self.goal_learned = self._goal_regime()
        self.goal_carry = 0.0
        self.reached_goal = False
        self.closest_goal_distance = float("inf")
        if goal is None or self.previous is None or not self.previous.valid:
            return
        self.goal_phi = self._goal_phi_at(self.previous)
        if (
            self.previous.view is not None
            and tuple(self.previous.scene) == tuple(goal.scene)
        ):
            self.closest_goal_distance = deck_distance(
                self.previous.view, goal.deck
            )

    def begin(self, state: GameState, goal=None) -> None:
        """Start a leg at ``state`` with an optional visual goal."""

        self.previous = state if state.valid else None
        self.external_bonus = 0.0
        self.scene_pairs_paid.clear()
        self.set_goal(goal)
        if self.scenes is not None and state.valid and state.in_world:
            self.scenes.note(state.scene)

    def add_external_bonus(self, amount: float) -> None:
        """Queue one non-terminal semantic bonus for the next transition."""

        self.external_bonus += float(amount)

    def step(self, state: GameState, place_key=None) -> RewardStep:
        if not state.valid:
            return RewardStep(0.0, False, False, "invalid")

        previous = self.previous
        self.previous = state
        if previous is None or not previous.valid:
            return RewardStep(0.0, False, False, "first")

        spec = self.spec
        components = {"step_cost": -spec.step_cost}
        reward = -spec.step_cost
        terminated = False
        truncated = False
        reason = ""

        if self.external_bonus:
            reward += self.external_bonus
            components["external"] = self.external_bonus
            self.external_bonus = 0.0

        scene_changed = previous.scene != state.scene
        died = previous.alive and not state.alive
        played_on = False

        if len(previous.counters) == len(state.counters):
            gained = sum(
                max(0, current - old)
                for old, current in zip(previous.counters, state.counters)
            )
            if gained:
                bonus = spec.counter_bonus * gained
                reward += bonus
                components["counter"] = bonus
                reason = "counter"
                terminated = spec.terminate_on_counter

        if (
            self.goal is not None
            and self.goal_potential is not None
            and not self.reached_goal
            and not scene_changed
            and self.goal_potential.reached(state, self.goal, spec.goal_tau)
        ):
            self.reached_goal = True
            reward += spec.goal_bonus
            components["goal"] = spec.goal_bonus
            reason = "goal"
            terminated = terminated or spec.terminate_on_goal

        if scene_changed and state.in_world:
            # Discovery-directional pay: a crossing earns its bonus only
            # into a scene the campaign has clearly lived in LESS than the
            # one being left (a never-known scene trivially qualifies).
            # Leaving the frontier back toward home pays nothing, so a
            # doorway cannot be farmed by oscillating through it — the
            # observed failure mode that trained an agent to walk OUT of
            # the castle as diligently as in.
            first_ever = self.scenes is None \
                or not self.scenes.known(state.scene)
            # A spawn-origin leg's FIRST crossing is exam-route progress
            # even into a well-lived scene, and it pays UNDECAYED: the
            # spawn-to-frontier demonstration is the transfer target and
            # must keep cloning at full strength long after the scene is
            # old news. The pair set still blocks within-leg oscillation.
            spawn_first = self.spawn_leg and not self.scene_pairs_paid
            # "Deeper" is DISCOVERY ORDER, not residence: a scene first
            # seen later in the campaign lies farther along the route,
            # and this ordering never inverts (audit-confirmed: dwell
            # ratios flip once practice concentrates in deep scenes, and
            # exiting the course started paying like discovery again).
            if self.scenes is not None:
                deeper = (first_ever or spawn_first
                          or self.scenes.discovered_after(
                              state.scene, previous.scene))
            else:
                deeper = True
            count = self.scenes.enter(state.scene) if self.scenes else 1
            pair = (tuple(previous.scene), tuple(state.scene))
            reason = "scene_advance"
            if pair in self.scene_pairs_paid or not deeper:
                components["scene_repeat"] = 1.0
            else:
                self.scene_pairs_paid.add(pair)
                bonus = (spec.scene_bonus if spawn_first
                         else spec.scene_bonus / math.sqrt(count))
                reward += bonus
                components["scene"] = bonus
            components["scene_entries"] = float(count)
            if first_ever:
                components["scene_new"] = 1.0
            if spec.terminate_on_scene_change and (
                first_ever or not spec.terminate_on_new_scene_only
            ):
                terminated = True
            else:
                played_on = True

        if died:
            reward -= spec.death_penalty
            components["death"] = -spec.death_penalty
            reason = "death"
            terminated = terminated or spec.terminate_on_death

        goal_phi = self._goal_phi_at(state)
        goal_learned = self._goal_regime()
        if (
            spec.goal_weight
            and goal_phi is not None
            and self.goal_phi is not None
            and not scene_changed
            and goal_learned == self.goal_learned
        ):
            raw = (
                spec.goal_weight * potential_shaping(self.goal_phi, goal_phi)
                + self.goal_carry
            )
            shaped = max(-spec.clip, min(spec.clip, raw))
            self.goal_carry = raw - shaped
            reward += shaped
            components["goal_progress"] = shaped
        self.goal_phi = goal_phi
        self.goal_learned = goal_learned

        if (
            self.goal is not None
            and state.view is not None
            and tuple(state.scene) == tuple(self.goal.scene)
        ):
            self.closest_goal_distance = min(
                self.closest_goal_distance,
                deck_distance(state.view, self.goal.deck),
            )

        if (
            self.novelty is not None
            and spec.novelty_weight > 0
            and place_key is not None
        ):
            intrinsic = spec.novelty_weight * self.novelty.visit(place_key)
            reward += intrinsic
            components["novelty"] = intrinsic

        if self.scenes is not None and state.in_world:
            # Residence accrues after the crossing test, so an arrival
            # tick never counts against its own discovery.
            self.scenes.tick(state.scene)

        if scene_changed and not terminated and not played_on:
            # Leaving the world (menus, transitions) always ends the leg;
            # in-world crossings either terminated or played on above.
            truncated = True
            reason = reason or "scene_exit"

        if terminated or truncated:
            if self.goal_carry:
                reward += self.goal_carry
                components["goal_carry"] = self.goal_carry
                self.goal_carry = 0.0

        reward = max(-spec.clip, min(spec.clip, reward))
        return RewardStep(reward, terminated, truncated, reason, components)


__all__ = [
    "NoveltyCounts",
    "potential_shaping",
    "RewardEngine",
    "RewardSpec",
    "RewardStep",
    "SceneCounts",
]
