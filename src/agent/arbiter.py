"""The arbiter: drives, intents and legs. Mechanical, fast, game-agnostic.

Neuromodulators, not thoughts: every decision each instance is in one
INTENT and the arbiter turns it into an action.

  BABBLE        coherent random pad play (control discovery; the data every
                other intent learns from). All instances babble for the first
                minutes of a life, and a small share keep doing so.
  FRONTIER      go to a place worth exploring (few visits, few known ways
                onward, recently found, valued, cheap to reach, preferred by
                the cortex), then babble there for a while. Go-Explore's
                "return, then explore" with the return done by skill.
  OBJECTIVE     go to a node where something good happened (an event with
                positive valence) and try again from there.
  REPLAY_ROUTE  at the start node of a valued window, press its actions
                again open-loop (the mushroom body's one-shot recall); three
                failures in a row demote the route to training data only.
  EXPERIMENT    a cortex proposal: at a node, babble with a button bias for
                a few dozen decisions (how a grab gets found).
  REHEARSE      revisit an old objective now and then so the pilot keeps it.

A LEG is a navigation to a target node: the atlas plans a path, the pilot
gets the next three waypoints' views as goals, the arbiter re-plans when
the node changes, declares arrival when localised at the target, and
aborts when the budget runs out or nothing changes for a while (the edge
gets a failure). Death (a reset cut) ends the leg and writes danger.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum

import time

import numpy as np
import torch

from agent.babble import Babble


class Intent(IntEnum):
    BABBLE = 0
    FRONTIER = 1
    OBJECTIVE = 2
    REPLAY_ROUTE = 3
    EXPERIMENT = 4
    REHEARSE = 5


@dataclass
class Leg:
    target: int
    path: list[int]
    budget: int
    start_step: int
    last_change: int
    hops_done: int = 0
    expected: int = -1          # the next node on the path
    final: int = -1             # the destination this leg is a stretch of (== target for a short trip)


@dataclass
class ArbiterConfig:
    discovery_steps: int = 6000      # fleet steps of all-instance babble at the start (10 min at 10 Hz)
    babble_share: float = 0.125      # share of instances kept babbling afterwards
    explore_steps: tuple = (40, 100)  # babble decisions after reaching a frontier
    leg_no_change: int = 60          # decisions without a node change before a leg is aborted
    leg_budget_mult: float = 5.0     # budget = mult * planned cost + 60 (edge durations come from babble: the pilot is slower)
    stuck_window: int = 30
    stuck_cos: float = 0.98
    stuck_babble: int = 20
    commit: int = 2                  # decisions executed from a chunk before re-querying
    temperature: float = 0.5           # legs decode sharply; babble supplies the variety
    quotas: tuple = (3, 3, 1, 1)     # OBJECTIVE, FRONTIER, REPLAY/EXPERIMENT/REHEARSE, BABBLE at N=8
    frontier_pool: int = 12
    rerank: bool = True              # score candidate chunks with the forward model against the next goal view
    n_policy_samples: int = 16       # policy proposals per decision (plus the held-stick primitives)
    rerank_margin: float = 0.15      # the model overrides the policy's own proposal only by this much cosine
    max_hops: int = 4                # a leg is at most this many hops; longer trips are chains of legs (8 compounded
                                     # a ~70% hop into ~2% legs)
    route_min_cos: float = 0.90      # a stored route is replayed only when the current view matches its start view
    far_after_fails: int = 3         # consecutive failed legs after which the instance targets far frontiers
    escape_after_fails: int = 6      # ... and after which it babbles its way out (escape_steps)
    rehearse_every: int = 3000
    futile_legs: int = 2             # after this many hop-less legs in a row the instance babbles its way out
    escape_steps: int = 250          # (a slow, self-similar region plans legs inside itself: live, an instance that
                                     # fell into the moat stayed there for the rest of the run, 62% of leg rows)
    use_heading: bool = True         # legs hold the movement axis where the pilot's heading head points


@dataclass
class _Inst:
    intent: Intent = Intent.BABBLE
    leg: Leg | None = None
    babble_left: int = 0
    stuck_left: int = 0
    goals: list = field(default_factory=lambda: [-1, -1, -1])
    goal_feats: np.ndarray | None = None
    chunk: np.ndarray | None = None
    chunk_i: int = 0
    prev_action: np.ndarray | None = None
    route: list | None = None        # actions being replayed
    route_i: int = 0
    route_slot: int | None = None
    minted_during: int = 0
    feat_hist: list = field(default_factory=list)
    node_hist: list = field(default_factory=list)
    experiment: dict | None = None
    frontier_target: int = -1
    last_death_step: int = -1
    futile: int = 0                  # consecutive legs that ended without a single hop
    hop_kind: int = 0                # how the current hop is planned: 1 along a recorded edge, 2 backwards, 3 same place
    hop_route: int = -1              # the agent's observed route being replayed for the current hop
    hop_owner: np.ndarray | None = None  # the original tape object; its storage slot may be reused
    hop_due: int = -1                # decision whose frame contains the final executed route action's outcome
    route_entry: np.ndarray | None = None  # unowned first-input proposal; suffix requires a fresh view match
    hop_target: int = -1
    hop_mode: int = 0                # 0 pilot, 1 observed route, 3 remembered controller experiment
    escaping: bool = False
    failed_run: int = 0              # consecutive failed legs


class Arbiter:
    def __init__(self, atlas, pilot_actor, space, N: int, device, rng: np.random.Generator, *, cfg: ArbiterConfig | None = None,
                 log=print, routes=None, experiments=None) -> None:
        self.atlas = atlas
        self.route_store = routes              # RouteStore: how the agent walked each hop (None = pilot only)
        self.experiments = experiments
        self.trial_ids = np.full(N, -1, dtype=np.int64)
        self.actor = pilot_actor
        self.space = space
        self.N = int(N)
        self.device = device
        self.rng = rng
        self.cfg = cfg or ArbiterConfig()
        self.log = log
        self.inst = [_Inst() for _ in range(self.N)]
        self.babble = Babble(self.N, rng, space)
        self.h = pilot_actor.initial_state(self.N, device)
        self.step = 0
        self.cortex_weights: dict = {}         # node -> multiplicative frontier weight (from the cortex)
        self.button_bias: dict = {}            # node -> {head: prob} (cortex experiments)
        self.objectives: list[int] = []        # nodes where positive events happened
        self.routes: dict[int, list] = {}      # start node -> [(slot, actions, fails)]
        self.pending_experiments: list[dict] = []
        self.legs_started = 0
        self.legs_arrived = 0
        self.legs_failed = 0
        self.frontier_visits: dict[int, int] = {}
        self.on_frontier_visit = None          # callable(node, new_nodes) set by the life loop (cortex pick scoring)
        self.on_leg_arrived = None             # callable(i, node): a leg arrived (the life loop pins the window)
        self._prims = self._primitives()       # (P,C,n) held-stick chunks, with and without the first button
        self.stats = {"babble": 0, "pilot": 0, "route": 0, "leg_nochange": 0, "leg_budget": 0, "leg_noplan": 0,
                      "leg_death": 0, "leg_hops": 0, "hop_routes": 0, "hop_pilot": 0, "far_legs": 0}
        for i in range(self.N):
            self.inst[i].prev_action = space.neutral()

    def _primitives(self) -> torch.Tensor:
        """Candidate chunks that do not come from the policy: hold each value of the first axis head for the
        whole chunk, with the first button head released or pressed on the first decision (a jump). Generic:
        every game has a movement axis; the model decides which candidate brings the goal closer."""
        space = self.space
        C, n = self.actor.chunk, space.n_heads
        axis = next((k for k, h in enumerate(space.heads) if h.kind == "axis"), 0)
        button = next((k for k, h in enumerate(space.heads) if h.kind != "axis" and h.size == 2), None)
        prims = []
        for v in range(1, space.heads[axis].size):
            for press in ((False, True) if button is not None else (False,)):
                c = np.zeros((C, n), dtype=np.int64)
                c[:, axis] = v
                if press:
                    c[0, button] = 1
                prims.append(c)
        return torch.from_numpy(np.stack(prims)).to(self.device)

    # -- intents ------------------------------------------------------------------------------
    def _quota_intent(self, i: int) -> Intent:
        """Which intent this instance should be in when it is free."""
        n_obj, n_fr, n_misc, n_bab = self.cfg.quotas
        counts = {k: 0 for k in Intent}
        for j, st in enumerate(self.inst):
            if j != i:
                counts[st.intent] += 1
        if self.step < self.cfg.discovery_steps:
            return Intent.BABBLE
        if counts[Intent.BABBLE] < n_bab:
            return Intent.BABBLE
        if self.objectives and counts[Intent.OBJECTIVE] < n_obj:
            return Intent.OBJECTIVE
        misc = counts[Intent.REPLAY_ROUTE] + counts[Intent.EXPERIMENT] + counts[Intent.REHEARSE]
        if misc < n_misc:
            if self.pending_experiments:
                return Intent.EXPERIMENT
            if self.routes:
                return Intent.REPLAY_ROUTE
            if self.objectives and self.step % self.cfg.rehearse_every < 300:
                return Intent.REHEARSE
        return Intent.FRONTIER

    def _start_leg(self, i: int, node: int, target: int) -> bool:
        """Plan node -> target. A long trip becomes a chain of legs of at most ``max_hops`` hops, each
        with its own budget, so a stall or a budget overrun costs one stretch, not the whole trip."""
        st = self.inst[i]
        if node < 0 or target < 0:
            return False
        path = self.atlas.plan(node, target)
        if not path or len(path) < 2:
            return False
        final = target
        if len(path) - 1 > self.cfg.max_hops:
            path = path[:self.cfg.max_hops + 1]
            target = path[-1]
        cost = self.atlas.path_cost(path)
        fresh = st.leg is None
        mult = self.cfg.leg_budget_mult * (2.0 if st.failed_run >= self.cfg.far_after_fails else 1.0)
        st.leg = Leg(target=target, path=path, budget=int(mult * cost + 60), start_step=self.step,
                     last_change=self.step, expected=path[1], final=final)
        if fresh:
            self.h[:, i].zero_()                # the pilot trains from a zero state over short windows; a state
                                                # carried through minutes of goal-less babble is nothing it has seen
        self._set_goals(i, node, path)
        self.legs_started += 1
        return True

    def _set_goals(self, i: int, node: int, path: list[int]) -> None:
        st = self.inst[i]
        wps = self.atlas.waypoints(path, 3)
        st.goals = list(wps)
        st.hop_kind = self.atlas.hop_kind(node, wps[0]) if wps else 0
        feat = st.feat_hist[-1] if st.feat_hist else None
        st.goal_feats = self.atlas.goal_views(wps, feat) if feat is not None else None
        st.chunk = None
        self._plan_hop(i, node, wps[0] if wps else -1, feat)

    def _plan_hop(self, i: int, node: int, target: int, feat, *, retry: bool = False) -> None:
        """Replay an observed route from a matching view; otherwise use learned control.

        A walk in the opposite direction is evidence of a possible destination, not
        evidence that reversing its inputs will reach that destination.
        """
        st = self.inst[i]
        st.hop_route, st.hop_target, st.hop_mode = -1, target, 0
        st.hop_owner = None
        st.hop_due, st.route_entry = -1, None
        if st.route is not None and st.route_slot is None:
            st.route = None                              # a previous hop's replay ends here
        if self.route_store is None or feat is None or node < 0 or target < 0:
            return
        kind = st.hop_kind = self.atlas.hop_kind(node, target)
        if kind != 2:
            lag = int(getattr(self.actor, "dynamics_lag", 0))
            rid, cos = self.route_store.best(node, target, feat, pending=st.prev_action if lag else None)
            if rid >= 0 and cos >= self.cfg.route_min_cos:
                st.route = self.route_store.actions[rid].copy()
                st.route_i = lag                 # the matching first input is already executing
                st.route_slot = None
                st.hop_route = rid
                st.hop_owner = self.route_store.actions[rid]
                st.hop_mode = 1
                self.stats["hop_routes"] += 1
                return
            if lag:
                rid, cos = self.route_store.best(node, target, feat)
                if rid >= 0 and cos >= self.cfg.route_min_cos and len(self.route_store.actions[rid]) > lag:
                    # Establish only the missing controller precondition. The next
                    # observed frame must independently match before the tape is attached.
                    st.route_entry = self.route_store.actions[rid][0].copy()
        if not retry:
            self.stats["hop_pilot"] += 1

    def _hop_done(self, i: int, success: bool | None) -> None:
        st = self.inst[i]
        if (success is not None and st.hop_route >= 0 and self.route_store is not None
                and self.route_store.actions[st.hop_route] is st.hop_owner):
            self.route_store.report(st.hop_route, success)
        st.hop_route, st.hop_mode = -1, 0
        st.hop_owner = None
        st.hop_due, st.route_entry = -1, None
        if st.route is not None and st.route_slot is None:
            st.route = None

    def _end_leg(self, i: int, success: bool, node: int) -> None:
        st = self.inst[i]
        leg = st.leg
        if leg is None:
            return
        if success:
            self.legs_arrived += 1
            st.futile = 0
            st.failed_run = 0
            if self.on_leg_arrived is not None:
                self.on_leg_arrived(i, node)
        else:
            self.legs_failed += 1
            if node >= 0 and leg.expected >= 0 and node != leg.expected:
                self.atlas.leg_result(node, leg.expected, False)
            st.futile = st.futile + 1 if leg.hops_done == 0 else 0
            st.failed_run += 1
            self._hop_done(i, None)           # a stopped attempt did not execute the canonical suffix
        st.leg = None
        st.goals = [-1, -1, -1]
        st.goal_feats = None
        st.chunk = None
        st.route_entry = None

    def _choose(self, i: int, node: int) -> None:
        """The instance is free: pick an intent and a target."""
        st = self.inst[i]
        if st.futile >= self.cfg.futile_legs or st.failed_run >= self.cfg.escape_after_fails:
            # nothing planned from here works: leave the region by play, not by plan
            st.futile = 0
            st.failed_run = 0
            st.intent = Intent.BABBLE
            st.babble_left = int(self.cfg.escape_steps)
            st.escaping = True
            self.babble.ballistic[i] = True         # commit to directions: a straight walk leaves a region, a jitter does not
            self.stats["escapes"] = self.stats.get("escapes", 0) + 1
            return
        intent = self._quota_intent(i)
        st.intent = intent
        if intent == Intent.BABBLE:
            st.babble_left = int(self.rng.integers(100, 300))
            return
        if node < 0:
            st.intent = Intent.BABBLE
            st.babble_left = 20
            return
        if intent == Intent.FRONTIER:
            cands = self.atlas.frontier(self.cfg.frontier_pool, node, weights=self.cortex_weights or None, rng=self.rng)
            cands = [c for c in cands if c != node]
            if not cands:
                st.intent = Intent.BABBLE
                st.babble_left = int(self.rng.integers(*self.cfg.explore_steps))
                return
            target = cands[0]
            if st.failed_run >= self.cfg.far_after_fails:
                # legs from here keep failing (a slow, self-similar region plans legs inside itself): aim far
                reach = self.atlas.reachable_from(node)
                far = [c for c in cands if np.isfinite(reach.get(c, np.inf))]
                if far:
                    target = max(far, key=lambda c: reach[c])
                    self.stats["far_legs"] += 1
            st.frontier_target = target
            if not self._start_leg(i, node, target):
                self.atlas.note_fruitless(target)
                st.intent = Intent.BABBLE
                st.babble_left = int(self.rng.integers(*self.cfg.explore_steps))
            return
        if intent in (Intent.OBJECTIVE, Intent.REHEARSE):
            target = int(self.rng.choice(self.objectives))
            if target == node or not self._start_leg(i, node, target):
                st.intent = Intent.BABBLE
                st.babble_left = int(self.rng.integers(*self.cfg.explore_steps))
            return
        if intent == Intent.REPLAY_ROUTE:
            starts = [n for n, rs in self.routes.items() if any(r[2] < 3 for r in rs)]
            if not starts:
                st.intent = Intent.FRONTIER
                self._choose(i, node)
                return
            target = node if node in starts else int(self.rng.choice(starts))
            if target == node:
                self._begin_route(i, node)
            elif not self._start_leg(i, node, target):
                st.intent = Intent.BABBLE
                st.babble_left = 40
            return
        if intent == Intent.EXPERIMENT:
            ex = self.pending_experiments.pop(0)
            st.experiment = ex
            target = int(ex.get("node", node))
            if target == node:
                self._begin_experiment(i)
            elif not self._start_leg(i, node, target):
                st.experiment = None
                st.intent = Intent.BABBLE
                st.babble_left = 40
            return

    def _begin_route(self, i: int, node: int) -> None:
        st = self.inst[i]
        lag = int(getattr(self.actor, "dynamics_lag", 0))
        rs = [r for r in self.routes.get(node, []) if r[2] < 3 and (not lag or
              (len(r[1]) > lag and np.array_equal(r[1][0], st.prev_action)))]
        if not rs:
            st.intent = Intent.BABBLE
            st.babble_left = 40
            return
        slot, actions, _ = rs[int(self.rng.integers(0, len(rs)))]
        st.route = actions
        st.route_i = lag
        st.route_slot = slot
        st.intent = Intent.REPLAY_ROUTE

    def _begin_experiment(self, i: int) -> None:
        st = self.inst[i]
        ex = st.experiment or {}
        st.babble_left = int(ex.get("steps", 40))
        st.intent = Intent.EXPERIMENT

    # -- what the events tell the arbiter ------------------------------------------------------------------
    def note_event(self, i: int, node: int, valence: float, key: str, slot: int | None, actions: list | None,
                   start_node: int) -> None:
        """A positive event happened at ``node`` for instance i; its valued window is ``slot``."""
        if valence > 0 and node >= 0 and node not in self.objectives:
            self.objectives.append(node)
        if slot is not None and actions is not None and start_node >= 0:
            self.routes.setdefault(start_node, []).append([slot, list(actions), 0])
        st = self.inst[i]
        if st.intent == Intent.REPLAY_ROUTE and st.route_slot is not None:
            for rs in self.routes.values():
                for r in rs:
                    if r[0] == st.route_slot:
                        r[2] = 0          # the route worked: reset its failure count

    def forget_route(self, slot: int) -> None:
        """The valued window behind a route was retracted (it preceded a death)."""
        for start, rs in list(self.routes.items()):
            rs[:] = [r for r in rs if r[0] != slot]
            if not rs:
                self.routes.pop(start, None)
        for st in self.inst:
            if st.route_slot == slot:
                st.route, st.route_slot = None, None

    def note_death(self, i: int, node: int) -> None:
        st = self.inst[i]
        if self.experiments is not None:
            self.experiments.note_death(i)
        st.last_death_step = self.step
        self.h[:, i].zero_()                    # the recurrent state belongs to a life that just ended
        self._hop_done(i, False)                # an observed death is a terminal outcome, even before the tape ends
        if st.leg is not None:
            self.stats["leg_death"] += 1
            self._end_leg(i, False, node)
        if st.intent == Intent.REPLAY_ROUTE and st.route_slot is not None:
            self._route_failed(st)
        st.route = None
        st.intent = Intent.BABBLE
        st.babble_left = 10
        st.chunk = None

    def _route_failed(self, st: _Inst) -> None:
        for rs in self.routes.values():
            for r in rs:
                if r[0] == st.route_slot:
                    r[2] += 1
        st.route = None
        st.route_slot = None

    def add_experiment(self, ex: dict) -> None:
        self.pending_experiments.append(dict(ex))

    # -- one decision for the whole fleet -------------------------------------------------------------------------
    def act(self, feats: np.ndarray, thumbs2: np.ndarray, nodes: np.ndarray, changed: np.ndarray, minted: np.ndarray,
            prev_feats: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """feats (N,D) current eye features; thumbs2 (N,45,80,6) prev+cur thumbnails; nodes (N,) localisation;
        changed/minted (N,) bools; prev_feats (N,D). Returns actions (N,n_heads), intents (N,), goal nodes (N,)."""
        cfg = self.cfg
        N = self.N
        self.step += 1
        # bookkeeping per instance
        for i in range(N):
            st = self.inst[i]
            st.route_entry = None
            receipt = None
            if st.hop_route >= 0 and st.hop_due >= 0 and self.step >= st.hop_due:
                receipt = (st.hop_route, st.hop_target, st.hop_owner)
                self._hop_done(i, None)         # detach before arrival/replanning can replace this route
            st.feat_hist.append(feats[i])
            if len(st.feat_hist) > cfg.stuck_window + 1:
                st.feat_hist.pop(0)
            if changed[i]:
                st.node_hist.append((int(nodes[i]), self.step))
                if len(st.node_hist) > 64:
                    st.node_hist.pop(0)
            if minted[i]:
                st.minted_during += 1
            observed_node = node = int(nodes[i])
            leg = st.leg
            if leg is not None:
                if changed[i]:
                    leg.last_change = self.step
                    if node >= 0 and st.hop_route >= 0 and self.atlas.same_place(node, st.hop_target):
                        self._hop_done(i, True)  # first passage can finish before the full tape
                    if node >= 0 and self.atlas.same_place(node, leg.target):
                        self.atlas.leg_result(leg.path[-2] if len(leg.path) >= 2 else node, leg.target, True)
                        final = leg.final
                        self._end_leg(i, True, node)
                        if final >= 0 and final != node and self._start_leg(i, node, final):
                            pass                                  # the next stretch of the same trip
                        else:
                            self._on_arrival(i, node)
                    elif node >= 0:
                        if node not in leg.path and leg.expected >= 0 and self.atlas.same_place(node, leg.expected):
                            node_on_path = leg.expected      # another heading of the expected place
                        else:
                            node_on_path = node
                        if node_on_path in leg.path:
                            node = node_on_path
                            # on the planned path: advance along it, no re-planning (a Dijkstra over a few thousand
                            # nodes per node change per instance was most of the arbiter's time)
                            k = leg.path.index(node)
                            if node == leg.expected and k >= 1:
                                self.atlas.leg_result(leg.path[k - 1], node, True)
                                leg.hops_done += 1
                                self.stats["leg_hops"] += 1
                            path = leg.path[k:]
                        else:
                            path = self.atlas.plan(node, leg.target)
                        if path and len(path) >= 2:
                            leg.path = path
                            leg.expected = path[1]
                            self._set_goals(i, node, path)
                        else:
                            self.stats["leg_noplan"] += 1
                            self._end_leg(i, False, node)
                            st.intent = Intent.BABBLE
                            st.babble_left = 20
                elif self.step - leg.last_change > cfg.leg_no_change or self.step - leg.start_step > leg.budget:
                    self.stats["leg_nochange" if self.step - leg.last_change > cfg.leg_no_change else "leg_budget"] += 1
                    self._end_leg(i, False, node)
                    st.intent = Intent.BABBLE
                    st.babble_left = 20
            # stuck detector: the view has not changed for a while although we act
            if st.stuck_left <= 0 and len(st.feat_hist) > cfg.stuck_window and st.intent != Intent.BABBLE:
                if float(np.dot(st.feat_hist[-1], st.feat_hist[0])) > cfg.stuck_cos:
                    st.stuck_left = cfg.stuck_babble
                    st.feat_hist = st.feat_hist[-1:]
            if (st.leg is None and st.intent in (Intent.FRONTIER, Intent.OBJECTIVE, Intent.REHEARSE)
                    and st.route is None and st.babble_left <= 0):
                self._choose(i, node)
            if st.intent == Intent.BABBLE and st.babble_left <= 0 and st.stuck_left <= 0:
                self._choose(i, node)
            if st.intent == Intent.EXPERIMENT and st.leg is None and st.babble_left <= 0 and st.experiment is None:
                self._choose(i, node)
            if receipt is not None and observed_node >= 0 and self.route_store is not None:
                rid, target, owner = receipt
                if self.route_store.actions[rid] is owner:
                    self.route_store.report(rid, self.atlas.same_place(observed_node, target))
            if (st.leg is not None and observed_node >= 0 and st.stuck_left <= 0
                    and st.hop_route < 0 and st.route is None and st.route_entry is None):
                self._plan_hop(i, observed_node, st.goals[0], feats[i], retry=True)
        # the pilot for everyone (cheap); only pilot-driven instances use it
        goals = np.zeros((N, 3, feats.shape[1]), dtype=np.float32)
        for i in range(N):
            gf = self.inst[i].goal_feats
            if gf is not None:
                goals[i] = gf
        prev_oh = self.space.onehot(np.stack([st.prev_action for st in self.inst]))
        t_pilot = time.perf_counter()
        with torch.no_grad():
            feats_t = torch.from_numpy(feats).to(self.device)
            prev_t = torch.from_numpy(prev_feats).to(self.device)
            goals_t = torch.from_numpy(goals).to(self.device)
            chunks, dist, self.h = self.actor.act(
                feats_t, prev_t, goals_t, torch.from_numpy(thumbs2).to(self.device),
                torch.from_numpy(prev_oh).to(self.device), self.h, temperature=cfg.temperature,
                n_samples=cfg.n_policy_samples if cfg.rerank else 1)
            heading = self.actor.head_direction(self.h[0]) if getattr(self.actor, "use_heading", False) else None
            has_goal = torch.from_numpy(np.array([st.goal_feats is not None for st in self.inst])).to(self.device)
            if heading is not None and cfg.use_heading:
                # The heading is a proposal, subject to the same outcome check as every other
                # chunk. Changing its axis AFTER scoring used to execute a different intervention
                # from the one the model evaluated, discarding its chosen direction.
                headed = chunks[:, 0].clone()
                ax = self.space.axis
                headed[:, :, ax] = torch.where(has_goal[:, None], heading[:, None], headed[:, :, ax])
                chunks = torch.cat([headed[:, None], chunks], dim=1)
            if cfg.rerank:
                # candidates = policy proposals + primitives; pick what the forward model says brings the first
                # goal view closest (instances without a goal keep the first proposal)
                cands = torch.cat([chunks, self._prims[None].expand(N, -1, -1, -1)], dim=1)        # (N,M,C,n)
                pending = torch.from_numpy(prev_oh).to(self.device) if self.actor.dynamics_lag else None
                score = self.actor.score_chunks(feats_t, prev_t, cands, goals_t[:, 0],
                                                pending_onehot=pending)                            # (N,M)
                best = score.argmax(1)
                # the policy's first proposal stands unless the model is clearly surer about another candidate
                gain = score.gather(1, best[:, None])[:, 0] - score[:, 0]
                use = has_goal & (gain > cfg.rerank_margin)
                best = torch.where(use, best, torch.zeros_like(best))
                chunk = cands[torch.arange(N, device=self.device), best]
                self.stats["rerank_prim"] = self.stats.get("rerank_prim", 0) + int(((best >= chunks.shape[1]) & use).sum())
                self.stats["rerank_used"] = self.stats.get("rerank_used", 0) + int(use.sum())
                self.stats["rerank_n"] = self.stats.get("rerank_n", 0) + int(has_goal.sum())
            else:
                chunk = chunks[:, 0]
        chunk = chunk.cpu().numpy()
        self.stats["pilot_ms"] = 0.98 * self.stats.get("pilot_ms", 0.0) + 0.02 * 1000.0 * (time.perf_counter() - t_pilot)
        babble_acts = self.babble.draw()
        actions = np.zeros((N, self.space.n_heads), dtype=np.int64)
        intents = np.zeros(N, dtype=np.int8)
        goal_nodes = np.full(N, -1, dtype=np.int32)
        self.hop_kinds = np.zeros(N, dtype=np.int8)      # how each instance's goal was planned (for the sealed probe)
        self.trial_ids.fill(-1)
        for i in range(N):
            st = self.inst[i]
            a = None
            exploring = False
            if st.stuck_left > 0:
                st.route_entry = None
                if st.route is not None or st.hop_route >= 0:
                    # Exploration changes the route's controller history. Its saved
                    # cursor cannot resume as the original observed intervention.
                    valued = st.route_slot is not None
                    st.route = None
                    st.route_slot, st.route_i = None, 0
                    self._hop_done(i, None)
                    if valued:
                        st.intent, st.babble_left = Intent.BABBLE, 0
                st.stuck_left -= 1
                a = babble_acts[i]
                exploring = True
                self.stats["babble"] += 1
            elif st.route is not None and st.route_i >= len(st.route) and st.route_slot is None:
                st.route = None                     # a hop replay ended: the plan continues
                a = None
            elif st.route is not None:
                if st.route_i < len(st.route):
                    a = np.asarray(st.route[st.route_i], dtype=np.int64)
                    st.route_i += 1
                    if st.hop_route >= 0 and st.route_i == len(st.route):
                        st.hop_due = self.step + 1 + int(getattr(self.actor, "dynamics_lag", 0))
                    self.stats["route"] += 1
                    if st.hop_route >= 0 and st.leg is not None:
                        goal_nodes[i] = st.goals[0]
                        self.hop_kinds[i] = st.hop_kind + 10 * st.hop_mode
                else:
                    self._route_failed(st)          # ran out without an event: counts as a failure until note_event resets it
                    st.intent = Intent.BABBLE
                    st.babble_left = 30
                    a = babble_acts[i]
                    exploring = True
            if a is None and st.route_entry is not None:
                a = st.route_entry.copy()
                st.route_entry = None
                goal_nodes[i] = st.goals[0]
                self.stats["route_primes"] = self.stats.get("route_primes", 0) + 1
            if a is None and st.leg is not None and st.goal_feats is not None:
                recall = self.experiments.toward(i, feats[i], prev_feats[i], st.prev_action, st.goal_feats[0]) \
                    if self.experiments is not None else None
                if recall is not None:
                    a, self.trial_ids[i] = recall
                    st.hop_mode = 3
                    st.chunk = None
                else:
                    st.hop_mode = 0
                    if st.chunk is None or st.chunk_i >= cfg.commit:
                        st.chunk = chunk[i]
                        st.chunk_i = 0
                    a = st.chunk[st.chunk_i].copy()
                    st.chunk_i += 1
                goal_nodes[i] = st.goals[0]
                self.hop_kinds[i] = st.hop_kind + 10 * st.hop_mode
                self.stats["pilot"] += 1
            elif a is None:
                a = babble_acts[i]
                exploring = st.intent != Intent.EXPERIMENT
                if st.intent == Intent.EXPERIMENT and st.experiment is not None:
                    a = self._bias(a, st.experiment.get("button_bias", {}))
                st.babble_left -= 1
                self.stats["babble"] += 1
                if st.babble_left <= 0:
                    if st.escaping:
                        st.escaping = False
                        self.babble.ballistic[i] = False
                    if st.intent == Intent.FRONTIER and st.frontier_target >= 0:
                        if st.minted_during == 0:
                            self.atlas.note_fruitless(st.frontier_target)
                        if self.on_frontier_visit is not None and st.frontier_target in self.cortex_weights:
                            self.on_frontier_visit(st.frontier_target, st.minted_during)
                        st.frontier_target = -1
                    if st.intent == Intent.EXPERIMENT:
                        st.experiment = None
                    st.intent = Intent.BABBLE if st.intent == Intent.BABBLE else st.intent
            if self.experiments is not None:
                if exploring:
                    a, self.trial_ids[i] = self.experiments.act(i, feats[i], prev_feats[i], st.prev_action, a)
                elif self.trial_ids[i] < 0:
                    self.experiments.interrupt(i)
            actions[i] = a
            intents[i] = int(st.intent)
            st.prev_action = actions[i].copy()
        return actions, intents, goal_nodes

    def _bias(self, a: np.ndarray, bias: dict) -> np.ndarray:
        a = a.copy()
        for h, head in enumerate(self.space.heads):
            p = bias.get(head.name)
            if p is not None and head.size == 2 and self.rng.random() < float(p):
                a[h] = 1
        return a

    def _on_arrival(self, i: int, node: int) -> None:
        """Reached the leg's target: what to do there depends on the intent."""
        st = self.inst[i]
        if st.intent == Intent.FRONTIER:
            self.frontier_visits[node] = self.frontier_visits.get(node, 0) + 1
            st.minted_during = 0
            st.babble_left = int(self.rng.integers(*self.cfg.explore_steps))
        elif st.intent in (Intent.OBJECTIVE, Intent.REHEARSE):
            bias = self.button_bias.get(node, {})
            st.experiment = {"node": node, "button_bias": bias, "steps": 60} if bias else None
            st.babble_left = 60
        elif st.intent == Intent.REPLAY_ROUTE:
            self._begin_route(i, node)
        elif st.intent == Intent.EXPERIMENT:
            self._begin_experiment(i)

    def summary(self) -> dict:
        counts = {k.name: 0 for k in Intent}
        for st in self.inst:
            counts[st.intent.name] += 1
        return {"step": self.step, "intents": counts, "legs": {"started": self.legs_started, "arrived": self.legs_arrived,
                "failed": self.legs_failed}, "objectives": list(self.objectives), "routes": sum(len(v) for v in self.routes.values()),
                "experiments_pending": len(self.pending_experiments), **self.stats}


__all__ = ["Arbiter", "ArbiterConfig", "Intent", "Leg"]
