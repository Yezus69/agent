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
from agent.odometry import Odometry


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
    route_preroll: int = 3           # decisions the route's first stick is held before the presses (the recorded walk
                                     # began already moving that way; the replay begins from whatever the avatar did)
    turn_max: int = 12               # a backwards hop holds "back" at most this long before replaying the walk reversed
    turn_still_cos: float = 0.985    # ... or until the picture has stopped rotating for two decisions
    far_after_fails: int = 3         # consecutive failed legs after which the instance targets far frontiers
    escape_after_fails: int = 6      # ... and after which it babbles its way out (escape_steps)
    rehearse_every: int = 3000
    look_around: int = 14            # decisions of standing still and tapping the camera on arrival (0 = off)
    futile_legs: int = 2             # after this many hop-less legs in a row the instance babbles its way out
    escape_steps: int = 250          # (a slow, self-similar region plans legs inside itself: live, an instance that
                                     # fell into the moat stayed there for the rest of the run, 62% of leg rows)
    use_heading: bool = True         # legs hold the movement axis where the pilot's heading head points
    reckon: bool = True              # hops with a recorded walk are steered by dead reckoning toward the walk's
                                     # end point (the odometry's frame links relate the camera headings)
    reckon_arrive: float = 0.6       # map units (full-stick decisions) within which the reckoned point counts as
                                     # reached: the instance looks around for the place, then the pilot continues
    reckon_overshoot: float = 1.6    # the reckoned walk gives up after this multiple of the recorded distance
    reckon_stuck: int = 4            # decisions of no movement evidence on a reckoned walk before a jump is tried
    reckon_stuck_abort: int = 14     # ... and before the walk is abandoned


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
    hop_route: int = -1              # the route being replayed (or steering backwards) for the current hop
    hop_target: int = -1
    forced_axis: int = -1            # a heading held for a backwards hop (from a recorded walk's stick sum)
    forced_left: int = 0
    turn_started: int = -1           # step the turn-around began (a backwards hop's first phase)
    after_turn: np.ndarray | None = None   # the recorded walk's sticks in reverse order, replayed once turned
    hop_mode: int = 0                # 0 pilot, 1 route replay, 2 backwards program, 3 reckoned walk (sealed probe)
    reckon: np.ndarray | None = None # the hop's target point in the instance's odometry frame (map coordinates)
    reckon_frame: int = -1
    reckon_dist0: float = 0.0        # the recorded distance (a budget: overshooting it ends the reckoning)
    reckon_walked: float = 0.0
    reckon_still: int = 0            # consecutive decisions the odometry saw no movement on this walk
    escaping: bool = False
    failed_run: int = 0              # consecutive failed legs


class Arbiter:
    def __init__(self, atlas, pilot_actor, space, N: int, device, rng: np.random.Generator, *, cfg: ArbiterConfig | None = None,
                 log=print, routes=None, odo=None) -> None:
        self.atlas = atlas
        self.route_store = routes              # RouteStore: how the agent walked each hop (None = pilot only)
        self.odo = odo                         # Odometry: the instance's heading and position by path integration
        self._axis_vec = space.axis_vectors()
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
        self.reckon_log: list | None = []      # every dead-reckoned plan (the sealed probes read it; the agent never does)
        self._prims = self._primitives()       # (P,C,n) held-stick chunks, with and without the first button
        self.stats = {"babble": 0, "pilot": 0, "route": 0, "leg_nochange": 0, "leg_budget": 0, "leg_noplan": 0,
                      "leg_death": 0, "leg_hops": 0, "hop_routes": 0, "hop_reverse": 0, "hop_pilot": 0, "far_legs": 0,
                      "hop_reckon": 0, "reckon_point": 0, "reckon_cut": 0, "reckon_over": 0}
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
        self._plan_hop(i, node, wps[0] if wps else -1, feat, path)

    def _quantise(self, way: np.ndarray) -> int:
        """A mean axis vector -> the nearest full-magnitude axis value (-1 when too short)."""
        v = self._axis_vec
        mag = np.linalg.norm(v, axis=1)
        n = float(np.linalg.norm(way))
        if n < 0.25 * mag.max():
            return -1
        cos = (v @ way) / (mag * n + 1e-6)
        cos[mag < 0.9 * mag.max()] = -2.0
        return int(np.argmax(cos))

    def _plan_hop(self, i: int, node: int, target: int, feat, path: list[int] | None = None) -> None:
        """The next hop node -> target: replay the agent's own walk when the current view matches its start view
        (the presses transfer exactly); else reckon toward the far end of the planned path by the composed walks;
        else steer a backwards hop by the recorded walk's stick sum when the arrival view matches; else the pilot."""
        st = self.inst[i]
        st.hop_route, st.hop_target, st.forced_left, st.forced_axis = -1, target, 0, -1
        st.reckon, st.reckon_frame, st.reckon_walked, st.reckon_still = None, -1, 0.0, 0
        if st.route is not None and st.route_slot is None:
            st.route = None                              # a previous hop's replay ends here
        if self.route_store is None or feat is None or node < 0 or target < 0:
            return
        kind = st.hop_kind
        st.hop_mode, st.after_turn, st.turn_started = 0, None, -1
        ax = self.space.axis
        if kind != 2:
            rid, cos = self.route_store.best(node, target, feat)
            if rid >= 0 and cos >= self.cfg.route_min_cos:
                acts = self.route_store.actions[rid]
                pre = np.zeros((self.cfg.route_preroll, acts.shape[1]), dtype=acts.dtype)
                pre[:, ax] = acts[0, ax]
                st.route = np.concatenate([pre, acts], axis=0)
                st.route_i = 0
                st.route_slot = None
                st.hop_route = rid
                st.hop_mode = 1
                self.stats["hop_routes"] += 1
                return
        if self.cfg.reckon and self.odo is not None:
            frame, x, z, psi = self.odo.pose(i)
            rk = self.route_store.reckon_path(path if path else [node, target], frame, psi, self.odo.links, feat, step=self.step)
            if rk is not None:
                rid, r_now, f_now, dist, hops = rk
                dx, dz = Odometry.to_map(r_now, f_now, psi)
                st.reckon = np.array([x + dx, z + dz])
                st.reckon_frame, st.reckon_dist0, st.hop_route, st.hop_mode = frame, dist, rid, 3
                self.stats["hop_reckon"] += 1
                self.stats["reckon_hops"] = self.stats.get("reckon_hops", 0) + hops
                if self.reckon_log is not None:
                    rs = self.route_store
                    sim = float(rs.start[rid].astype(np.float32) @ np.asarray(feat, dtype=np.float32))
                    self.reckon_log.append({"step": self.step, "inst": i, "node": node, "target": target, "rid": int(rid),
                                            "edge": [int(rs.edge[rid, 0]), int(rs.edge[rid, 1])], "born": int(rs.born[rid]),
                                            "len": int(len(rs.actions[rid])), "hops": hops, "start_sim": round(sim, 3),
                                            "r": round(r_now, 3), "f": round(f_now, 3), "dist": round(dist, 3),
                                            "frame": frame, "x": round(x, 3), "z": round(z, 3), "psi": round(psi, 4),
                                            "disp": [round(float(rs.disp[rid, 0]), 3), round(float(rs.disp[rid, 1]), 3)],
                                            "psi_dep": round(float(rs.psi[rid, 0]), 4), "psi_arr": round(float(rs.psi[rid, 1]), 4)})
                return
        rid, cos, way, k = self.route_store.best_reverse(node, target, feat)
        if rid >= 0 and cos >= self.cfg.route_min_cos and way is not None:
            a = self._quantise(way)
            if a >= 0:
                # phase 1: hold "back" until the picture stops rotating (the avatar turned, the follow camera
                # swung behind it); phase 2: the recorded walk's sticks in REVERSE order - with the camera now
                # facing the other way, camera-relative sticks read the same, so the way back is the walk
                # rewound (buttons released)
                acts = self.route_store.actions[rid]
                back = np.zeros_like(acts[::-1])
                back[:, ax] = acts[::-1][:, ax]
                st.forced_axis, st.forced_left, st.hop_route = a, int(self.cfg.turn_max), rid
                st.turn_started, st.after_turn, st.hop_mode = self.step, back, 2
                self.stats["hop_reverse"] += 1
                return
        self.stats["hop_pilot"] += 1

    def _hop_done(self, i: int, success: bool) -> None:
        st = self.inst[i]
        if st.hop_route >= 0 and self.route_store is not None:
            self.route_store.report(st.hop_route, success, reckoned=st.hop_mode == 3)
        st.hop_route, st.forced_left, st.forced_axis, st.after_turn, st.hop_mode = -1, 0, -1, None, 0
        st.reckon, st.reckon_frame = None, -1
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
            self._hop_done(i, False)
        st.leg = None
        st.goals = [-1, -1, -1]
        st.goal_feats = None
        st.chunk = None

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
        rs = [r for r in self.routes.get(node, []) if r[2] < 3]
        if not rs:
            st.intent = Intent.BABBLE
            st.babble_left = 40
            return
        slot, actions, _ = rs[int(self.rng.integers(0, len(rs)))]
        st.route = actions
        st.route_i = 0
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
        st.last_death_step = self.step
        self.h[:, i].zero_()                    # the recurrent state belongs to a life that just ended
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
            st.feat_hist.append(feats[i])
            if len(st.feat_hist) > cfg.stuck_window + 1:
                st.feat_hist.pop(0)
            if changed[i]:
                st.node_hist.append((int(nodes[i]), self.step))
                if len(st.node_hist) > 64:
                    st.node_hist.pop(0)
            if minted[i]:
                st.minted_during += 1
            node = int(nodes[i])
            leg = st.leg
            if leg is not None:
                if changed[i]:
                    leg.last_change = self.step
                    if node >= 0 and st.hop_route >= 0:
                        self._hop_done(i, self.atlas.same_place(node, st.hop_target))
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
            if st.leg is None and st.intent in (Intent.FRONTIER, Intent.OBJECTIVE, Intent.REHEARSE) and st.route is None:
                self._choose(i, node)
            if st.intent == Intent.BABBLE and st.babble_left <= 0 and st.stuck_left <= 0:
                self._choose(i, node)
            if st.intent == Intent.EXPERIMENT and st.leg is None and st.babble_left <= 0 and st.experiment is None:
                self._choose(i, node)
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
            if cfg.rerank:
                # candidates = policy proposals + primitives; pick what the forward model says brings the first
                # goal view closest (instances without a goal keep the first proposal)
                cands = torch.cat([chunks, self._prims[None].expand(N, -1, -1, -1)], dim=1)        # (N,M,C,n)
                score = self.actor.score_chunks(feats_t, prev_t, cands, goals_t[:, 0])              # (N,M)
                best = score.argmax(1)
                has_goal = torch.from_numpy(np.array([st.goal_feats is not None for st in self.inst])).to(self.device)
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
            if heading is not None and cfg.use_heading:
                # on a leg the movement axis follows the heading head for the whole chunk; buttons (jumps,
                # strokes) stay with the imitated chunk
                has_goal = torch.from_numpy(np.array([st.goal_feats is not None for st in self.inst])).to(self.device)
                ax = self.space.axis
                chunk = chunk.clone()
                chunk[:, :, ax] = torch.where(has_goal[:, None], heading[:, None].expand(-1, chunk.shape[1]), chunk[:, :, ax])
        chunk = chunk.cpu().numpy()
        self.stats["pilot_ms"] = 0.98 * self.stats.get("pilot_ms", 0.0) + 0.02 * 1000.0 * (time.perf_counter() - t_pilot)
        babble_acts = self.babble.draw()
        actions = np.zeros((N, self.space.n_heads), dtype=np.int64)
        intents = np.zeros(N, dtype=np.int8)
        goal_nodes = np.full(N, -1, dtype=np.int32)
        self.hop_kinds = np.zeros(N, dtype=np.int8)      # how each instance's goal was planned (for the sealed probe)
        for i in range(N):
            st = self.inst[i]
            a = None
            if st.stuck_left > 0:
                st.stuck_left -= 1
                a = babble_acts[i]
                self.stats["babble"] += 1
            elif st.route is not None and st.route_i >= len(st.route) and st.route_slot is None:
                st.route = None                     # a hop replay or a look-around ended: the plan continues
                a = None
            elif st.route is not None:
                if st.route_i < len(st.route):
                    a = np.asarray(st.route[st.route_i], dtype=np.int64)
                    st.route_i += 1
                    self.stats["route"] += 1
                    if st.hop_route >= 0 and st.leg is not None:
                        goal_nodes[i] = st.goals[0]
                        self.hop_kinds[i] = st.hop_kind + 10 * st.hop_mode
                else:
                    self._route_failed(st)          # ran out without an event: counts as a failure until note_event resets it
                    st.intent = Intent.BABBLE
                    st.babble_left = 30
                    a = babble_acts[i]
            if a is None and st.leg is not None and st.goal_feats is not None:
                if st.chunk is None or st.chunk_i >= cfg.commit:
                    st.chunk = chunk[i]
                    st.chunk_i = 0
                a = st.chunk[st.chunk_i].copy()
                st.chunk_i += 1
                if st.reckon is not None and self.odo is not None:
                    frame, x, z, psi = self.odo.pose(i)
                    if frame != st.reckon_frame:
                        # a cut since the hop was planned: the point is in a frame that no longer exists
                        st.reckon, st.hop_mode = None, 0
                        self.stats["reckon_cut"] += 1
                    else:
                        v, dist = self.odo.stick_toward(i, float(st.reckon[0]), float(st.reckon[1]))
                        st.reckon_walked += float(self.odo.speed[i])
                        if dist <= cfg.reckon_arrive:
                            # the walk says we are there; the place must still be recognised: look around.
                            # Mode 4 marks this decision for the sealed probe (how far is the place really?)
                            st.reckon, st.hop_mode = None, 4
                            self.stats["reckon_point"] += 1
                            if cfg.look_around > 0:
                                self._look_around(i)
                        elif st.reckon_walked > cfg.reckon_overshoot * st.reckon_dist0 + 2.0:
                            st.reckon, st.hop_mode = None, 0
                            self.stats["reckon_over"] += 1
                        else:
                            a[self.space.axis] = v
                            # a walk holds the stick and nothing else: the imitated chunk's buttons (a crouch, a
                            # punch, a camera tap) stop the avatar or spin the camera - live, reckoned walks were
                            # crawling in place under Z and C presses. Stuck (no movement evidence for a few
                            # decisions): one jump, then give the walk up.
                            a[[k for k in range(self.space.n_heads) if k != self.space.axis]] = 0
                            moved = bool(self.odo.last.moved[i]) if self.odo.last is not None else True
                            st.reckon_still = 0 if moved else st.reckon_still + 1
                            if st.reckon_still == cfg.reckon_stuck:
                                jump = next((k for k, h in enumerate(self.space.heads) if h.kind != "axis" and h.size == 2), None)
                                if jump is not None:
                                    a[jump] = 1
                                self.stats["reckon_jump"] = self.stats.get("reckon_jump", 0) + 1
                            elif st.reckon_still >= cfg.reckon_stuck_abort:
                                st.reckon, st.hop_mode = None, 0
                                self.stats["reckon_stuck"] = self.stats.get("reckon_stuck", 0) + 1
                            if st.reckon is not None and self.reckon_log is not None and len(self.reckon_log) < 200_000:
                                self.reckon_log.append({"walk": 1, "step": self.step, "inst": i, "v": int(v), "dist": round(dist, 3),
                                                        "x": round(x, 3), "z": round(z, 3), "psi": round(psi, 4),
                                                        "tx": round(float(st.reckon[0]), 3), "tz": round(float(st.reckon[1]), 3),
                                                        "buttons": [int(b) for b in a[1:]]})
                if st.forced_left > 0 and st.forced_axis >= 0:
                    a[self.space.axis] = st.forced_axis      # a backwards hop, phase 1: turn toward the way back
                    st.forced_left -= 1
                    fh = st.feat_hist
                    turned = (self.step - st.turn_started >= 3 and len(fh) >= 3
                              and float(np.dot(fh[-1], fh[-2])) > cfg.turn_still_cos
                              and float(np.dot(fh[-2], fh[-3])) > cfg.turn_still_cos)
                    if (turned or st.forced_left <= 0) and st.after_turn is not None:
                        st.route, st.route_i, st.route_slot = st.after_turn, 0, None   # phase 2 from next decision
                        st.after_turn, st.forced_left = None, 0
                # the sealed goal: the point the walk aims at (the leg's far end when reckoning), else the next waypoint
                goal_nodes[i] = st.leg.target if (st.hop_mode == 3 and st.leg is not None) else st.goals[0]
                self.hop_kinds[i] = st.hop_kind + 10 * st.hop_mode
                if st.hop_mode == 4:
                    st.hop_mode = 0
                self.stats["pilot"] += 1
            elif a is None:
                a = babble_acts[i]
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

    def _look_around(self, i: int) -> None:
        """A few decisions of standing still while tapping the camera group: the place gets seen from other
        angles and its bag of views grows (the atlas joins stationary views to the node). Generic: the axis
        head goes neutral, the button-group head is tapped."""
        st = self.inst[i]
        space = self.space
        group = next((k for k, h in enumerate(space.heads) if h.kind != "axis" and h.size > 2), None)
        seq = []
        for v in (range(1, space.heads[group].size) if group is not None else []):
            a = space.neutral()
            a[group] = v
            seq += [a.copy(), space.neutral(), space.neutral()]
        seq = [space.neutral()] * 3 + seq + [space.neutral()] * 2
        st.route = seq[:self.cfg.look_around]
        st.route_i = 0
        st.route_slot = None

    def _on_arrival(self, i: int, node: int) -> None:
        """Reached the leg's target: what to do there depends on the intent."""
        st = self.inst[i]
        if self.cfg.look_around > 0 and st.intent in (Intent.FRONTIER, Intent.OBJECTIVE, Intent.REHEARSE):
            self._look_around(i)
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
