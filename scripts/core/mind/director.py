"""Choose what each training leg starts from and tries to reach.

The director selects starts and visual goals from learned banks and place
memory, records outcomes, and coordinates banking. It defines neither reward
nor game-specific routes, and its write paths are disabled during evaluation.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np

from rl.adapter import GameState
from rl.goals import Goal, GoalBank
from rl.reward import SceneCounts
from rl.rings import GoalMinter, RingEntry, RingMinter, SavestateRing
from rl.view import deck_distance, view_distance

#: One ledger row per goal source. Assignment and outcome counts determine
#: the source weight; stars and scenes remain separate diagnostics.
_LEDGER_KEYS = ("assigned", "reached", "missed", "stars", "scenes")

#: The pseudo-source every VLM-labelled goal ALSO reports under, so the
#: annotation bonus has one earned weight instead of trusting labels.
_ANNOTATED = "annotated"
_ANNOTATION_SCALE = 2.0

#: Ring-draw strata: a quarter of ring legs start from the newest
#: entries so a just-minted rung is practised before scene weighting
#: (which favours old scarce scenes) can bury it.
_RECENCY_FRACTION = 0.25
_RECENCY_WINDOW = 8

#: Softmax pool for goal choice (temp 1 over the top-scored candidates).
_TOP_CANDIDATES = 3

#: Ladder pressure on ring draws: the rung at the LOWEST route cost to
#: the current aims draws up to (1 + this) times its base weight, so
#: practice starts climb toward the objective as deep rungs appear.
#: Raised from 2 once the aims reached the objective itself: at 2 the
#: summit-band rungs drew ~1-2 legs/hour against 128 anchors — the
#: fight was starved of attempts, not of skill.
_LADDER_WEIGHT = 6.0


class Director:
    """Goals, leg starts, banking, and the outcome ledger for one fleet."""

    def __init__(self, cfg, bank: GoalBank, ring: SavestateRing,
                 goal_minter: GoalMinter, ring_minter: RingMinter,
                 graph, scenes: SceneCounts, rng: np.random.Generator,
                 eval_mode: bool = False) -> None:
        self.cfg = cfg
        self.bank = bank
        self.ring = ring
        self.goal_minter = goal_minter
        self.ring_minter = ring_minter
        self.graph = graph
        self.scenes = scenes
        self.rng = rng
        self.eval_mode = bool(eval_mode)
        # source -> {assigned, reached, missed, stars, scenes}
        self.ledger: dict[str, dict[str, int]] = {}
        self.end_reasons: dict[str, int] = {}
        self.counters: dict[str, int] = {
            "legs": 0, "spawn_legs": 0, "ring_legs": 0, "probe_legs": 0,
            "goals_assigned": 0, "switch_reached": 0, "switch_expired": 0,
            "legs_ended": 0, "savestates_filed": 0,
        }
        # The trainer's transfer probes raise this when the student fails
        # alone from spawn: practice then starts from spawn more often.
        self.spawn_bias = 0.0
        # Bank reference -> VLM labels bound to that goal.
        self._annotations: dict[int, list[str]] = {}
        # env -> the live assignment {index, goal, source, annotated}.
        # Runtime state, deliberately NOT persisted: legs restart on load.
        self._current: dict[int, dict] = {}
        # env -> consecutive goal expiries this leg. Sustained failure to
        # reach goals marks a stall basin: the competence boundary. The
        # stall stands until a goal is reached or the leg ends; the mint
        # set keeps each stall episode to one recovery savestate.
        self._expiries: dict[int, int] = {}
        self._stall_minted: set[int] = set()
        # Route-map cache: BFS hop distances from the mission's aims.
        self._route: dict = {"sig": None, "obs": -1, "hops": None}
        # Cheapest route cost over anchored nodes, cached against ring
        # growth and route rebuilds: the bar a frontier mint must beat.
        self._ring_cost: dict = {"sig": None, "best": None}
        # Depth ratchet: the campaign's spawn node and a cached cost map
        # FROM it. Aim-based cost tops out once an anchor sits on the
        # aim node itself; depth-from-spawn is monotone along any route
        # and needs no mission at all.
        self._spawn_node: tuple | None = None
        self._await_start: dict[int, str] = {}   # env -> pending leg kind
        self._depth: dict = {"node": None, "obs": -1, "map": None}
        self._ring_depth: dict = {"sig": None, "best": None}
        # The ring's anchor views, stacked for the coverage test.
        self._anchor_cache: dict = {"minted": -1, "views": None}
        # Goal ref -> (node key, place count at compute). A goal's view is
        # static; its nearest node moves only as the place index grows, and
        # an uncached lookup scans every centroid in the goal's scene.
        self._goal_nodes: dict[int, tuple] = {}
        # id(RingEntry) -> (node key, place count at compute): the ladder
        # weighting needs one node per rung, not one leader scan per rung
        # per leg start.
        self._entry_nodes: dict[int, tuple] = {}
        # Optional hooks attached by the trainer. The mission favors goals and
        # starts relevant to its current step. The value function ranks goal
        # images from the live belief state.
        self.mission = None
        self.value_fn = None

    def _ledger_entry(self, source: str) -> dict[str, int]:
        entry = self.ledger.get(source)
        if entry is None:
            entry = {key: 0 for key in _LEDGER_KEYS}
            self.ledger[source] = entry
        return entry

    def ledger_weight(self, source: str) -> float:
        """(reached+1)/(assigned+2): a Beta-ish posterior over advice.

        Starts at 0.5 with no evidence, falls with unreached assignments,
        rises with reached ones, so outcomes determine which advice gains
        influence.
        """

        entry = self.ledger.get(source, {})
        return (entry.get("reached", 0) + 1.0) / (entry.get("assigned", 0) + 2.0)

    def _credit(self, current: dict, kind: str) -> None:
        if self.eval_mode:
            return
        self._ledger_entry(current["source"])[kind] += 1
        if current["annotated"]:
            self._ledger_entry(_ANNOTATED)[kind] += 1

    # -- leg starts -------------------------------------------------------
    def begin_leg(self, env: int, state: GameState | None = None,
                  probe: bool = False) -> dict:
        """-> {"kind": "spawn"|"probe"} or {"kind": "ring", "entry": ...}.

        Spawn with probability `spawn_start_fraction` plus the probe-fed
        `spawn_bias`, or when the ring is empty. Otherwise choose from
        recent entries 25% of the time and weight the remaining draws by
        inverse square root of scene frequency. A `probe` leg clears
        per-env state like any leg but always plays from the fresh-boot
        anchor. Eval mode always spawns because the sealed protocol has
        no savestates.
        """

        env = int(env)
        self.graph.begin_episode(env)
        self.ring_minter.begin_episode(
            env, state if state is not None else GameState.invalid())
        self._expiries.pop(env, None)
        self._stall_minted.discard(env)
        if self.eval_mode:
            return {"kind": "spawn"}
        self.counters["legs"] += 1
        if probe:
            self.counters["probe_legs"] += 1
            self._await_start[env] = "probe"
            return {"kind": "probe"}
        spawn_p = min(0.95, float(self.cfg.spawn_start_fraction)
                      + max(0.0, float(self.spawn_bias)))
        if not len(self.ring) or float(self.rng.random()) < spawn_p:
            self.counters["spawn_legs"] += 1
            self._await_start[env] = "spawn"
            return {"kind": "spawn"}
        entries = list(self.ring.entries)
        if float(self.rng.random()) < _RECENCY_FRACTION:
            recent = entries[-_RECENCY_WINDOW:]
            entry = recent[int(self.rng.integers(0, len(recent)))]
        else:
            shares: dict[tuple, int] = {}
            for candidate in entries:
                shares[candidate.scene] = shares.get(candidate.scene, 0) + 1
            weights = np.array(
                [1.0 / math.sqrt(shares[candidate.scene])
                 for candidate in entries], dtype=np.float64)
            # Favor starts near the mission's aim places.
            aims = [view for view, _ in self._aim_places()]
            near_tau = float(getattr(self.cfg, "mission_near_tau", 1.5))
            if aims:
                for i, candidate in enumerate(entries):
                    if candidate.view is None:
                        continue
                    for aim in aims:
                        if deck_distance(candidate.view, aim) <= near_tau:
                            weights[i] *= 3.0
                            break
            # The ladder climbs: rungs whose nodes sit at lower cost to
            # the current aims (grounded mission steps, observed stars)
            # draw more practice. This is the optimization pressure that
            # walks practice starts toward the boss — no coordinates,
            # only experienced routes.
            route = self._route_map()
            if route:
                costs = [route.get(self._entry_node(c)) for c in entries]
                known = [c for c in costs if c is not None]
                if known:
                    span = max(known) + 1.0
                    for i, cost in enumerate(costs):
                        if cost is not None:
                            weights[i] *= 1.0 + _LADDER_WEIGHT * (
                                1.0 - cost / span)
            # And the RETURN half of the ratchet: the deepest rungs from
            # spawn draw extra practice. Aim-cost tops out at the aim
            # node, so without this the rungs banked PAST it get
            # ordinary draws and the frontier starves of attempts.
            depth = self._depth_map()
            if depth:
                fars = [depth.get(self._entry_node(c)) for c in entries]
                known = [f for f in fars if f is not None]
                if known:
                    span = max(known) + 1.0
                    for i, far in enumerate(fars):
                        if far is not None:
                            weights[i] *= 1.0 + _LADDER_WEIGHT * (
                                far / span)
            weights /= weights.sum()
            entry = entries[int(self.rng.choice(len(entries), p=weights))]
        self.counters["ring_legs"] += 1
        # Go-Explore's second phase: a leg starting from one of the
        # frontier rungs explores harder (the trainer raises its burst
        # rate). The frontier is the K rungs CLOSEST to the mission's
        # aims when a route exists — once the aims sit on the objective
        # itself, that is the objective's doorstep — else the K deepest
        # from spawn (hop-depth alone favored long flat loops).
        frontier_leg = False
        route = self._route_map()
        if route:
            costs = sorted(c for c in (route.get(self._entry_node(e))
                                       for e in self.ring.entries)
                           if c is not None)
            mine = route.get(self._entry_node(entry))
            frontier_leg = (bool(costs) and mine is not None
                            and mine <= costs[min(len(costs) - 1, 7)])
        else:
            ranks = sorted(e.rank for e in self.ring.entries if e.rank > 0)
            frontier_leg = bool(ranks) and entry.rank > 0 \
                and entry.rank >= ranks[max(0, len(ranks) - 8)]
        return {"kind": "ring", "entry": entry, "frontier": frontier_leg}

    def _entry_node(self, entry: RingEntry) -> tuple | None:
        """A ring entry's graph node, cached against index growth: the
        entry's view never changes, so the scan repeats only after the
        index has grown enough to plausibly move its nearest leader."""

        if entry.view is None:
            return None
        places = self.graph.place_count()
        # id() alone is unsafe: eviction frees entries and CPython
        # recycles their ids, so a fresh mint could inherit a dead
        # entry's cached node. minted_at breaks the recycled-id tie.
        key = (id(entry), entry.minted_at)
        cached = self._entry_nodes.get(key)
        if cached is not None and places - cached[1] < 2000:
            return cached[0]
        node = self.graph.node_of(entry.view, entry.scene)
        if len(self._entry_nodes) > 512:
            self._entry_nodes.clear()
        self._entry_nodes[key] = (node, places)
        return node

    # -- goal choice --------------------------------------------------------
    def choose_goal(self, env: int, state: GameState) -> tuple[int, Goal | None]:
        """-> (bank ref, Goal) for `env`, or (-1, None) on an empty bank.

        Candidates: for each frontier node, the banked goal in the
        node's scene whose VIEW sits nearest the node's leader view,
        within `goal_pair_tau` (a node with no nearby picture proposes
        nothing -- the policy can only be shown what the bank holds).
        Score = node score + annotation bonus; softmax at temp 1 over
        the top 3. Fallback with no candidates: any banked goal weighted
        1/sqrt(scene entries). The assignment is ledgered by goal source and
        by the `annotated` pseudo-source.
        """

        env = int(env)
        if not len(self.bank):
            self._current.pop(env, None)
            return -1, None
        pair_tau = float(getattr(self.cfg, "goal_pair_tau", 1.5))
        banked = self.bank.refs_by_slot()
        best_by_index: dict[int, float] = {}
        for node in self.graph.frontier(int(self.cfg.frontier_top),
                                        self.scenes):
            scene = tuple(int(v) for v in node["scene"])
            node_view = node.get("view")
            if node_view is None:
                continue
            nearest, nearest_d = -1, float("inf")
            for ref, goal in banked:
                if tuple(goal.scene) != scene:
                    continue
                if self._pre_satisfied(state, goal):
                    continue
                gap = view_distance(goal.view, node_view)
                if gap < nearest_d:
                    nearest, nearest_d = ref, gap
            if nearest < 0 or nearest_d > pair_tau:
                continue
            score = float(node["score"]) \
                + self.annotation_bonus(nearest)
            if score > best_by_index.get(nearest, float("-inf")):
                best_by_index[nearest] = score
        route = self._route_map()
        here_hops = None
        if route and state.valid and state.view is not None:
            here = self.graph.node_of(state.view, state.scene)
            if here is not None:
                here_hops = route.get(here)
        if best_by_index:
            # Add mission relevance before truncation so it can rescue an
            # otherwise low-ranked frontier candidate.
            for idx in best_by_index:
                best_by_index[idx] += self._mission_bonus(
                    idx, self.bank.get(idx))
                best_by_index[idx] += self._route_bonus(
                    idx, self.bank.get(idx), route, here_hops)
            ranked = sorted(best_by_index.items(),
                            key=lambda kv: -kv[1])[:6]
            scores = np.array([s for _, s in ranked], dtype=np.float64)
            # Blend learned value with the structural candidate score.
            if self.value_fn is not None and len(ranked) > 1:
                try:
                    values = np.asarray(self.value_fn(
                        env, [self.bank.image(idx) for idx, _ in ranked]),
                        dtype=np.float64).reshape(-1)
                    if values.shape[0] == len(ranked):
                        spread = float(values.std())
                        if spread > 1e-6:
                            scores += float(getattr(
                                self.cfg, "goal_value_weight", 1.0)) \
                                * (values - values.mean()) / spread
                except Exception:
                    pass    # an unpriced choice beats a dead trainer
            order = np.argsort(-scores)[:_TOP_CANDIDATES]
            top = scores[order] - scores[order].max()
            probs = np.exp(top)
            probs /= probs.sum()
            pick = int(order[int(self.rng.choice(len(order), p=probs))])
            index = int(ranked[pick][0])
        else:
            weights = np.array(
                [0.0 if self._pre_satisfied(state, goal)
                 else (1.0 + 2.0 * (self._mission_bonus(ref, goal) > 0.0))
                 * math.exp(self._route_bonus(ref, goal, route, here_hops))
                 / math.sqrt(max(1, self.scenes.counts.get(
                     tuple(goal.scene), 0))) for ref, goal in banked],
                dtype=np.float64)
            if weights.sum() <= 0.0:
                # Every banked picture is already satisfied, so assign none.
                self._current.pop(env, None)
                return -1, None
            weights /= weights.sum()
            index = int(banked[int(self.rng.choice(len(banked),
                                                   p=weights))][0])
        goal = self.bank.get(index)
        if goal is None:
            self._current.pop(env, None)
            return -1, None
        self._assign(env, index, goal)
        return index, goal

    def _mission_bonus(self, ref: int, goal: Goal | None) -> float:
        """+2 when the goal's name/labels speak the current step's words;
        +3 more when its view sits at one of the mission's aim places."""

        if self.mission is None or goal is None:
            return 0.0
        step_tokens = self.mission.current_tokens()
        if not step_tokens:
            return 0.0
        from mind.mission import tokens as name_tokens
        # Match only names. Generic minted-goal descriptions contain common
        # words that would spuriously match many plan steps.
        words = (name_tokens(goal.label or "")
                 if goal.source == "reasoner" else set())
        for label in self._annotations.get(int(ref), []):
            words |= name_tokens(label)
        bonus = 2.0 if words & step_tokens else 0.0
        near_tau = float(getattr(self.cfg, "mission_near_tau", 1.5))
        for aim, _scene in self._aim_places():
            if deck_distance(goal.view, aim) <= near_tau:
                bonus += 3.0
                break
        return bonus

    # -- the route: the place graph consulted as a planner ---------------
    def _aim_places(self) -> list:
        if self.mission is None:
            return []
        return self.mission.aim_places()

    def _route_map(self) -> dict | None:
        """Risk-adjusted costs to the mission's aims AND to every node
        a star was actually observed at, cached.

        The graph built from experience is the geometric understanding
        this planner runs on: descending its cost toward the aims IS the
        long-horizon plan; the goal-conditioned policy only ever
        executes one stepping stone of it at a time. A star node is a
        permanent beacon — one observed collection, however achieved,
        gives the whole experienced map a gradient toward it."""

        aims = self._aim_places()
        stars = self.graph.star_nodes()
        if not aims and not stars:
            return None
        step = self.mission.current_step() if self.mission is not None \
            else None
        sig = (step["index"] if step else 0, len(aims), len(stars))
        obs = self.graph.observation_count()
        cached = self._route
        # The Dijkstra rebuild walks every edge; at a mature graph that
        # is hundreds of milliseconds, so it earns a long cache window —
        # route costs drift far slower than the fleet observes.
        if cached["hops"] is not None and cached["sig"] == sig \
                and obs - cached["obs"] < 5000:
            return cached["hops"]
        targets = stars + [self.graph.node_of(view, scene)
                           for view, scene in aims]
        hops = self.graph.route_map(targets)
        self._route = {"sig": sig, "obs": obs, "hops": hops or None,
                       "starred": bool(stars)}
        return self._route["hops"]

    def _goal_node(self, ref: int, goal: Goal) -> tuple | None:
        """The goal's graph node, cached against place-index growth.

        An uncached lookup scans every leader in the goal's scene, and a
        growth burst can expire the whole bank at once — the tolerance
        is wide because a slightly stale node costs a little route
        accuracy while a 512-ref rescan costs seconds of act time."""

        places = self.graph.place_count()
        cached = self._goal_nodes.get(int(ref))
        if cached is not None and places - cached[1] < 2000:
            return cached[0]
        node = self.graph.node_of(goal.view, goal.scene)
        if len(self._goal_nodes) > 4096:
            self._goal_nodes.clear()
        self._goal_nodes[int(ref)] = (node, places)
        return node

    def _ring_best_cost(self, route: dict) -> float | None:
        """Cheapest route cost over the ring's anchored nodes.

        Cached: it moves only when the ring gains an entry or the route
        map is rebuilt, and an uncached pass touches every entry."""

        sig = (self._route["sig"], self._route["obs"], self.ring.minted)
        if self._ring_cost["sig"] == sig:
            return self._ring_cost["best"]
        known = [c for c in (route.get(self._entry_node(entry))
                             for entry in self.ring.entries)
                 if c is not None]
        best = min(known) if known else None
        self._ring_cost = {"sig": sig, "best": best}
        return best

    def _anchor_views(self) -> "np.ndarray | None":
        """The ring's anchor views as one [N, VIEW_DIM] matrix, cached
        against ring growth (rebuilt when the mint counter moves)."""

        if self._anchor_cache["minted"] != self.ring.minted:
            rows = [np.asarray(entry.view, dtype=np.float32)
                    for entry in self.ring.entries
                    if entry.view is not None]
            self._anchor_cache = {
                "minted": self.ring.minted,
                "views": np.stack(rows) if rows else None}
        return self._anchor_cache["views"]

    def _depth_map(self) -> dict | None:
        """Route costs FROM the spawn node, cached like the aim map."""

        if self._spawn_node is None:
            return None
        obs = self.graph.observation_count()
        cached = self._depth
        if cached["map"] is not None and cached["node"] == self._spawn_node \
                and obs - cached["obs"] < 5000:
            return cached["map"]
        self._depth = {"node": self._spawn_node, "obs": obs,
                       "map": self.graph.route_map([self._spawn_node])
                       or None}
        return self._depth["map"]

    def _ring_best_depth(self, depth: dict) -> float | None:
        """The DEEPEST anchored node's distance from spawn, cached."""

        sig = (self._depth["node"], self._depth["obs"], self.ring.minted)
        if self._ring_depth["sig"] == sig:
            return self._ring_depth["best"]
        known = [c for c in (depth.get(self._entry_node(entry))
                             for entry in self.ring.entries)
                 if c is not None]
        best = max(known) if known else None
        self._ring_depth = {"sig": sig, "best": best}
        return best

    def _route_bonus(self, ref: int, goal: Goal | None, route: dict | None,
                     here_hops: float | None) -> float:
        """Score a goal by route progress: lower cost to the aim than the
        agent's own node is a stepping stone, higher is backtracking.
        Clamped so the route orders candidates without drowning the
        frontier and value terms — except on a STAR-BACKED map, where the
        objective is already located and following the route outranks
        exploring: novelty earns its keep only until the goal is found."""

        if goal is None or route is None or here_hops is None:
            return 0.0
        node = self._goal_node(ref, goal)
        goal_hops = route.get(node) if node is not None else None
        if goal_hops is None:
            return 0.0
        weight = float(getattr(self.cfg, "goal_route_weight", 3.0))
        if self._route.get("starred"):
            weight *= 2.0
        return weight * max(-1.0, min(1.0, (here_hops - goal_hops) / 8.0))

    def _pre_satisfied(self, state: GameState, goal: Goal) -> bool:
        """Return whether the agent is already within the goal's view deck.

        A valid assignment must start beyond both the configured separation
        threshold and twice the arrival tolerance. This prevents immediate
        success at a restored ring anchor.
        """

        if not state.valid or state.view is None:
            return False
        if tuple(state.scene) != tuple(goal.scene):
            return False
        tau = max(float(getattr(self.cfg, "goal_separation_tau", 1.8)),
                  2.0 * float(getattr(self.cfg, "goal_reached_tau", 0.9)))
        return deck_distance(state.view, goal.deck) <= tau

    def _assign(self, env: int, index: int, goal: Goal) -> None:
        annotated = bool(self._annotations.get(int(index)))
        if not self.eval_mode:
            self._ledger_entry(goal.source)["assigned"] += 1
            if annotated:
                self._ledger_entry(_ANNOTATED)["assigned"] += 1
            self.counters["goals_assigned"] += 1
        self._current[env] = {"index": int(index), "goal": goal,
                              "source": goal.source, "annotated": annotated}

    def current_goal(self, env: int) -> tuple[int, Goal | None]:
        """The env's live assignment: (ref, Goal), or (-1, goal) once the
        ref has been retired (the leg still chases the picture it was
        given; the bank simply no longer serves it)."""

        current = self._current.get(int(env))
        if current is None:
            return -1, None
        if self.bank.get(current["index"]) is not None:
            return current["index"], current["goal"]
        return -1, current["goal"]

    def maybe_switch_goal(self, env: int, state: GameState, reached: bool,
                          ticks_held: int) -> tuple[int, Goal | None] | None:
        """Rotate on reach (ledger: reached) or on hold expiry (miss).

        -> the new (index, Goal) assignment, or None when the current
        goal stands. A goal held `goal_hold_ticks` without being reached
        is stalled advice; rotating it out is what keeps one bad picture
        from eating a whole leg.
        """

        current = self._current.get(int(env))
        if current is None:
            return None
        if reached:
            self._credit(current, "reached")
            self._expiries[int(env)] = 0
            self._stall_minted.discard(int(env))
            if not self.eval_mode:
                self.counters["switch_reached"] += 1
            # A confirmed arrival proves that this view belongs in the goal's
            # deck, improving recognition from new approaches.
            if not self.eval_mode and state.view is not None:
                self.bank.extend_deck(current["index"], state.view)
            return self.choose_goal(env, state)
        if int(ticks_held) >= int(self.cfg.goal_hold_ticks):
            self._credit(current, "missed")
            self._expiries[int(env)] = self._expiries.get(int(env), 0) + 1
            if not self.eval_mode:
                self.counters["switch_expired"] += 1
            return self.choose_goal(env, state)
        return None

    def stalled(self, env: int) -> bool:
        """Whether this env sits at its competence boundary: goals keep
        expiring unreached in the current leg. The stall signal drives
        both recovery minting and teacher takeover — practice starts
        where skill fails, and the coach steps in exactly there."""

        return self._expiries.get(int(env), 0) >= \
            int(getattr(self.cfg, "stall_expiries", 2))

    # -- annotations (the VLM binds; the ledger earns) --------------------
    def annotate_goal(self, bank_index: int, label: str) -> bool:
        """Bind a label to the goal at REF `bank_index`.

        Labels use the stable bank reference and never rank a goal directly.
        They route outcomes through the `annotated` ledger row.
        """

        goal = self.bank.get(int(bank_index))
        if goal is None or not label:
            return False
        labels = self._annotations.setdefault(int(bank_index), [])
        if str(label) not in labels:
            labels.append(str(label))
        return True

    def annotation_bonus(self, ref: int) -> float:
        """2 * ledger_weight('annotated') for labelled goals, else 0."""

        if not self._annotations.get(int(ref)):
            return 0.0
        return _ANNOTATION_SCALE * self.ledger_weight(_ANNOTATED)

    # -- per-decision plumbing ---------------------------------------------
    def on_step(self, env: int, state: GameState, prev_state,
                frame_small, reward_step, tick: int,
                place_key=None, deck=None) -> dict:
        """Run the minters for one decision; graph hooks are the trainer's.

        `place_key` is the act path's place identity for this decision
        (computed once, shared with the graph and the novelty term);
        `deck` is the env's recent same-scene views — the evidence a
        minted goal starts its deck from. The trainer calls
        graph.observe itself; this method only plumbs RingMinter and
        GoalMinter, and credits semantic outcomes (stars, scene entries)
        to the source of the goal the env was chasing when they
        happened. -> {"mint_savestate": provenance|None}: the trainer
        does the SAVEB and calls `filed_savestate` with the payload.
        Eval mode is fully inert -- the sealed protocol mints nothing.
        """

        del prev_state
        if self.eval_mode:
            return {"mint_savestate": None}
        # Recovery starts season the ring; they must not become the diet
        # (cure6 flooded 56 of 64 slots with stall states and practice
        # became a swimming lesson). Cap their share of capacity.
        stall_cap = max(1, int(self.ring.capacity) // 4)
        stall_held = sum(1 for entry in self.ring.entries
                         if entry.source == "stall")
        want_stall = (self.stalled(env)
                      and int(env) not in self._stall_minted
                      and stall_held < stall_cap)
        # A crossing into a scene with no retained start re-arms a rung.
        components = getattr(reward_step, "components", None) or {}
        uncovered = ("scene_entries" in components and state.valid
                     and all(entry.scene != tuple(state.scene)
                             for entry in self.ring.entries))
        # Route progress past every anchored start banks a frontier
        # rung: the ratchet that turns one long ascent inside a scene
        # into a sequence of one-time discoveries. Two measures back it:
        # cost toward the mission's aims, and depth FROM the spawn node
        # (which keeps ratcheting after practice reaches the aims).
        if self._await_start.pop(int(env), None) in ("spawn", "probe") \
                and place_key is not None:
            self._spawn_node = tuple(place_key)
        frontier = False
        route = self._route_map()
        if route is not None and place_key is not None:
            cost = route.get(tuple(place_key))
            if cost is not None:
                best = self._ring_best_cost(route)
                frontier = best is None or cost < best - 1.0
        if not frontier and place_key is not None:
            depth = self._depth_map()
            if depth is not None:
                far = depth.get(tuple(place_key))
                if far is not None:
                    deepest = self._ring_best_depth(depth)
                    frontier = deepest is None or far > deepest + 1.0
        # Only calm states become rungs: a captured slide resumes the
        # slide, and unstable rungs throw their climbers back down.
        speed = self.graph.stream_speed(int(env))
        quiet = speed is not None and speed <= float(
            getattr(self.cfg, "ring_mint_max_speed", 0.45))
        # Coverage: standing far, in view space, from every anchored
        # start marks a hole in the ring's net worth banking.
        outpost = False
        if state.valid and state.view is not None:
            anchors = self._anchor_views()
            if anchors is not None and anchors.shape[0]:
                gap = float(np.min(np.linalg.norm(
                    anchors - np.asarray(state.view,
                                         dtype=np.float32)[None, :],
                    axis=1)))
                outpost = gap > float(
                    getattr(self.cfg, "ring_coverage_tau", 1.8))
        provenance = self.ring_minter.consider(int(env), state, int(tick),
                                               place_key=place_key,
                                               stalled=want_stall,
                                               uncovered=uncovered,
                                               frontier=frontier,
                                               quiet=quiet,
                                               outpost=outpost)
        if provenance == "stall":
            self._stall_minted.add(int(env))
        self.goal_minter.mint(state, frame_small, int(tick),
                              place_key=place_key,
                              ring_provenance=provenance, deck=deck)
        current = self._current.get(int(env))
        if current is not None and reward_step is not None:
            if "counter" in components:
                self._credit(current, "stars")
            if "scene" in components:
                self._credit(current, "scenes")
        return {"mint_savestate": provenance}

    def filed_savestate(self, env: int, payload: bytes, state: GameState,
                        provenance: str, tick: int,
                        deck=None) -> RingEntry | None:
        """Wrap a captured payload in a RingEntry and file it in the ring."""

        del env
        if self.eval_mode:
            return None
        # Retention rank = route depth from spawn at mint time: the deep
        # rungs of an ascent must outlive the churn at its base.
        rank = 0.0
        depth = self._depth_map()
        if depth is not None and state.view is not None:
            far = depth.get(self.graph.node_of(state.view, state.scene))
            if far is not None:
                rank = float(far)
        entry = RingEntry(
            payload=payload,
            scene=tuple(int(v) for v in state.scene),
            counters=tuple(int(v) for v in state.counters),
            source=str(provenance), minted_at=int(tick),
            view=(np.asarray(state.view, dtype=np.float32)
                  if state.view is not None else None),
            deck=deck,
            position=tuple(float(v) for v in state.position),
            rank=rank)
        self.ring.add(entry)
        self.counters["savestates_filed"] += 1
        return entry

    def on_leg_end(self, env: int, reason: str, reached_goal: bool,
                   goal_source: str | None) -> None:
        """Close the leg's ledger row and clear the env's assignment."""

        current = self._current.pop(int(env), None)
        if self.eval_mode:
            return
        self.counters["legs_ended"] += 1
        reason = str(reason) if reason else "unknown"
        self.end_reasons[reason] = self.end_reasons.get(reason, 0) + 1
        if goal_source:
            kind = "reached" if reached_goal else "missed"
            self._ledger_entry(str(goal_source))[kind] += 1
            if current is not None and current["annotated"]:
                self._ledger_entry(_ANNOTATED)[kind] += 1

    # -- persistence (bank and ring save THEMSELVES; not here) -------------
    def state(self) -> dict:
        # Drop labels for retired goals at the persistence boundary so the
        # state file does not grow indefinitely.
        self._annotations = {
            ref: labels for ref, labels in self._annotations.items()
            if self.bank.get(ref) is not None}
        return {
            "schema": 2,
            "ledger": {source: dict(entry)
                       for source, entry in sorted(self.ledger.items())},
            "end_reasons": dict(sorted(self.end_reasons.items())),
            "counters": dict(self.counters),
            "spawn_bias": round(float(self.spawn_bias), 6),
            "annotations": [
                {"ref": int(ref), "labels": list(labels)}
                for ref, labels in sorted(self._annotations.items())],
        }

    def save(self, directory) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "director.json"
        tmp = directory / "director.json.tmp"
        tmp.write_text(json.dumps(self.state(), indent=1, sort_keys=True),
                       encoding="ascii")
        os.replace(tmp, path)
        return path

    def load(self, directory) -> bool:
        path = Path(directory) / "director.json"
        if not path.exists():
            return False
        blob = json.loads(path.read_text(encoding="ascii"))
        self.ledger = {}
        for source, entry in blob.get("ledger", {}).items():
            row = self._ledger_entry(str(source))
            for key in _LEDGER_KEYS:
                row[key] = int(entry.get(key, 0))
        self.end_reasons = {str(k): int(v)
                            for k, v in blob.get("end_reasons", {}).items()}
        stored = blob.get("counters", {})
        for key in self.counters:
            self.counters[key] = int(stored.get(key, 0))
        self.spawn_bias = float(blob.get("spawn_bias", 0.0))
        self._annotations = {}
        for row in blob.get("annotations", []):
            # Legacy rows lack stable bank references and cannot be restored.
            if "ref" not in row:
                continue
            self._annotations[int(row["ref"])] = \
                [str(v) for v in row.get("labels", [])]
        self._current = {}
        return True


__all__ = ["Director"]
