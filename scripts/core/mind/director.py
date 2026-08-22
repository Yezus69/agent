"""The Director: what each leg practises -- its start, its goal, its bank.

Nothing here pays reward and nothing here knows a game (L-25: the
director adds no dense term; it only decides which of the already-priced
currencies an episode chases). Its three decisions, and the law or
measurement behind each:

  * LEG STARTS. A leg begins from the boot anchor with probability
    `spawn_start_fraction` (L-54: the bar measures fresh boots, so
    practice must keep visiting that distribution), else from a ring
    savestate. The ring draw weights every entry by 1/sqrt(entries
    sharing its scene) (L-6), with a 25% recency stratum over the newest
    8 entries, and CONCENTRATES 3:1 on entries whose views sit near the
    current mission step's bound places (L-43) — nearness judged in VIEW
    space (L-79: coordinates are gone from every curriculum decision).

  * GOALS. Candidates are banked goals whose VIEWS stand near the place
    graph's frontier nodes' leader views -- the map proposes WHERE, the
    bank supplies the PICTURE, and the policy is only ever shown the
    picture (rl.goals). A VLM label enters the score solely as an
    annotation bonus whose weight is EARNED, (reached+1)/(assigned+2)
    over the 'annotated' pseudo-source (L-7: the reasoner binds names
    and never ranks). A goal that stalls for `goal_hold_ticks` rotates
    out and is ledgered as a miss.

  * BANKING. RingMinter and GoalMinter own WHEN a state is worth
    keeping; the director only plumbs them: consider -> the trainer does
    the SAVEB -> `filed_savestate` wraps the bytes in a RingEntry. In
    eval mode every write path is inert (the sealed fresh-boot protocol
    forbids curriculum writes) and `choose_goal` alone still answers.

GoalBank REFS are stable for as long as a goal is banked and are
RETIRED (never reused) on eviction (L-59, structural since 2026-08-21),
so a stored ref either names the picture it always named or resolves to
None. Annotations are keyed by REF for the same reason (2026-08-22: the
old identity key was a 0.1-rounded telemetry position — a coordinate,
and not even a unique one; the ref is the identity the bank already
guarantees, and an annotation rightly dies with its goal's eviction).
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

#: One ledger row per goal provenance. `assigned`/`reached` carry the
#: posterior weight; `missed`/`stars`/`scenes` are instruments (L-30:
#: a frozen number is a bug, so outcomes get their own columns).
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
            "legs": 0, "spawn_legs": 0, "ring_legs": 0,
            "goals_assigned": 0, "switch_reached": 0, "switch_expired": 0,
            "legs_ended": 0, "savestates_filed": 0,
        }
        # bank REF -> VLM labels bound to it (L-7: bind only).
        self._annotations: dict[int, list[str]] = {}
        # env -> the live assignment {index, goal, source, annotated}.
        # Runtime state, deliberately NOT persisted: legs restart on load.
        self._current: dict[int, dict] = {}
        # THE FUSION HOOKS (owner's directive, 2026-08-18 evening), both
        # optional and set by the trainer after construction:
        #   mission  -- mind.mission.Mission: the reasoner's plan as
        #               grounded agent state; goals matching the CURRENT
        #               step score higher, and leg starts concentrate
        #               near its bound places (L-43).
        #   value_fn -- value_fn(env, [goal images]) -> np.float32[K]:
        #               the CRITIC prices each candidate goal from the
        #               live belief state. Learned environment value
        #               arbitrates the advice — RL decides, Gemma
        #               proposes (audit item 8, closed at act time).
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
        rises with reached ones -- outcomes determine which advice
        acquires value (audit item 8).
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
    def begin_leg(self, env: int, state: GameState | None = None) -> dict:
        """-> {"kind": "spawn"} or {"kind": "ring", "entry": RingEntry}.

        Spawn with probability `spawn_start_fraction` (L-54) or when the
        ring is empty; otherwise draw a ring entry: 25% uniformly from
        the newest 8, else weighted 1/sqrt(entries sharing the scene)
        (L-6). Eval mode always spawns -- the sealed protocol has no
        savestates to restore.
        """

        env = int(env)
        self.graph.begin_episode(env)
        self.ring_minter.begin_episode(
            env, state if state is not None else GameState.invalid())
        if self.eval_mode:
            return {"kind": "spawn"}
        self.counters["legs"] += 1
        if not len(self.ring) or float(self.rng.random()) \
                < float(self.cfg.spawn_start_fraction):
            self.counters["spawn_legs"] += 1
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
            # CONCENTRATION (L-43): starts near the current mission
            # step's bound places outweigh coverage 3:1. Nearness is a
            # VIEW-deck match now: a ring entry whose captured view sits
            # within `mission_near_tau` of any view bound to the step.
            aims = (self.mission.current_views()
                    if self.mission is not None else [])
            near_tau = float(getattr(self.cfg, "mission_near_tau", 1.5))
            if aims:
                for i, candidate in enumerate(entries):
                    if candidate.view is None:
                        continue
                    for aim in aims:
                        if deck_distance(candidate.view, aim) <= near_tau:
                            weights[i] *= 3.0
                            break
            weights /= weights.sum()
            entry = entries[int(self.rng.choice(len(entries), p=weights))]
        self.counters["ring_legs"] += 1
        return {"kind": "ring", "entry": entry}

    # -- goal choice --------------------------------------------------------
    def choose_goal(self, env: int, state: GameState) -> tuple[int, Goal | None]:
        """-> (bank ref, Goal) for `env`, or (-1, None) on an empty bank.

        Candidates: for each frontier node, the banked goal in the
        node's scene whose VIEW sits nearest the node's leader view,
        within `goal_pair_tau` (a node with no nearby picture proposes
        nothing -- the policy can only be shown what the bank holds).
        Score = node score + annotation bonus; softmax at temp 1 over
        the top 3. Fallback with no candidates: any banked goal weighted
        1/sqrt(scene entries) (L-6 again). The assignment is ledgered by
        goal.source and by the 'annotated' pseudo-source.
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
            nearest, nearest_d, nearest_goal = -1, float("inf"), None
            for ref, goal in banked:
                if tuple(goal.scene) != scene:
                    continue
                if self._pre_satisfied(state, goal):
                    continue
                gap = view_distance(goal.view, node_view)
                if gap < nearest_d:
                    nearest, nearest_d, nearest_goal = ref, gap, goal
            if nearest < 0 or nearest_d > pair_tau:
                continue
            score = float(node["score"]) \
                + self.annotation_bonus(nearest)
            if score > best_by_index.get(nearest, float("-inf")):
                best_by_index[nearest] = score
        if best_by_index:
            # THE MISSION'S PULL lands BEFORE truncation: a mission-
            # matched goal ranked 7th by frontier score must still be
            # reachable (review finding — the +2/+3 were applied after
            # the top-6 cut and could never rescue a candidate).
            for idx in best_by_index:
                best_by_index[idx] += self._mission_bonus(
                    idx, self.bank.get(idx))
            ranked = sorted(best_by_index.items(),
                            key=lambda kv: -kv[1])[:6]
            scores = np.array([s for _, s in ranked], dtype=np.float64)
            # THE CRITIC'S SAY: learned environment value prices each
            # candidate from the live belief. RL arbitrates the advice.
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
                 / math.sqrt(max(1, self.scenes.counts.get(
                     tuple(goal.scene), 0))) for ref, goal in banked],
                dtype=np.float64)
            if weights.sum() <= 0.0:
                # Every banked picture is under the agent's feet: no goal
                # beats a free one (L-25 / L-58).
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
        +3 more when its view sits at one of the step's bound places."""

        if self.mission is None or goal is None:
            return 0.0
        step_tokens = self.mission.current_tokens()
        if not step_tokens:
            return 0.0
        from mind.mission import tokens as name_tokens
        # Only NAMES count: reasoner goals carry Gemma's arrival names;
        # minted goals carry generic evidence sentences whose ordinary
        # words ('place', 'start', 'kept') would match half of any plan
        # (review finding). Annotations are always names.
        words = (name_tokens(goal.label or "")
                 if goal.source == "reasoner" else set())
        for label in self._annotations.get(int(ref), []):
            words |= name_tokens(label)
        bonus = 2.0 if words & step_tokens else 0.0
        near_tau = float(getattr(self.cfg, "mission_near_tau", 1.5))
        for aim in self.mission.current_views():
            if deck_distance(goal.view, aim) <= near_tau:
                bonus += 3.0
                break
        return bonus

    def _pre_satisfied(self, state: GameState, goal: Goal) -> bool:
        """A goal assigned where the agent stands is an arrival farm.

        Measured on run1 (2026-08-18, the mind's first hour): legs
        RESTORE to ring anchors, ring goals are minted AT those anchors,
        and the un-refused director paid 2,169 instant arrivals against
        4 misses -- 99.8% "reached" -- while fresh-boot displacement
        HALVED (the policy learned to hover where it wakes). The rule,
        in view currency now: the agent's current view must sit clear of
        the goal's DECK by the larger of the separation tau and twice
        the arrival tolerance, or it is not a goal.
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
            if not self.eval_mode:
                self.counters["switch_reached"] += 1
            # ARRIVAL IS DECK EVIDENCE (L-24's fix, closing the loop):
            # the one moment the stack knows this view shows that place
            # is the moment the success bit fires. The deck grows here,
            # so approach from a new angle keeps getting easier to
            # recognise.
            if not self.eval_mode and state.view is not None:
                self.bank.extend_deck(current["index"], state.view)
            return self.choose_goal(env, state)
        if int(ticks_held) >= int(self.cfg.goal_hold_ticks):
            self._credit(current, "missed")
            if not self.eval_mode:
                self.counters["switch_expired"] += 1
            return self.choose_goal(env, state)
        return None

    # -- annotations (the VLM binds; the ledger earns) --------------------
    def annotate_goal(self, bank_index: int, label: str) -> bool:
        """Bind a label to the goal at REF `bank_index`.

        Stored per REF (stable identity, L-59). Labels never rank
        anything by themselves (L-7): they only route the goal through
        the 'annotated' ledger row, whose weight is earned by outcomes.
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
        happened. -> {"mint_savestate": provenance|None}: the TRAINER
        does the SAVEB and calls `filed_savestate` with the payload.
        Eval mode is fully inert -- the sealed protocol mints nothing.
        """

        del prev_state
        if self.eval_mode:
            return {"mint_savestate": None}
        provenance = self.ring_minter.consider(int(env), state, int(tick),
                                               place_key=place_key)
        self.goal_minter.mint(state, frame_small, int(tick),
                              place_key=place_key,
                              ring_provenance=provenance, deck=deck)
        current = self._current.get(int(env))
        if current is not None and reward_step is not None:
            components = getattr(reward_step, "components", None) or {}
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
        entry = RingEntry(
            payload=payload,
            scene=tuple(int(v) for v in state.scene),
            counters=tuple(int(v) for v in state.counters),
            source=str(provenance), minted_at=int(tick),
            view=(np.asarray(state.view, dtype=np.float32)
                  if state.view is not None else None),
            deck=deck,
            position=tuple(float(v) for v in state.position))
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
        # A retired ref's labels die with its goal: persisting them
        # forever would grow director.json monotonically with every
        # goal ever annotated (review, 2026-08-22). Pruned here, at the
        # persistence boundary, so live lookups stay dict-cheap.
        self._annotations = {
            ref: labels for ref, labels in self._annotations.items()
            if self.bank.get(ref) is not None}
        return {
            "schema": 2,
            "ledger": {source: dict(entry)
                       for source, entry in sorted(self.ledger.items())},
            "end_reasons": dict(sorted(self.end_reasons.items())),
            "counters": dict(self.counters),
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
        self._annotations = {}
        for row in blob.get("annotations", []):
            # Schema-1 rows were keyed by (tick, source, rounded
            # position) — a coordinate identity this rebuild retired.
            # They are unrecoverable by design and skipped.
            if "ref" not in row:
                continue
            self._annotations[int(row["ref"])] = \
                [str(v) for v in row.get("labels", [])]
        self._current = {}
        return True


__all__ = ["Director"]
