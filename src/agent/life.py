"""A life: the continuous loop that is the agent.

Every fleet step: frames -> eyes (frozen features) -> events (cut, black,
HUD, freeze) -> atlas localisation and minting -> deaths and objectives ->
arbiter (intents, legs, pilot or babble) -> actions -> replay. A learner
thread trains the pilot from the replay while the fleet plays; a cortex
thread (optional) labels events, ranks frontiers and proposes experiments.
Nothing in this loop reads game telemetry or loads a state: the agent
watches the screen and holds the pad. The one exception is the
SCOREBOARD, which reads telemetry for the owner's milestones and for the
probes' ground truth and is never read by any module of the agent.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch

from agent.arbiter import Arbiter, ArbiterConfig
from agent.atlas import Atlas
from agent.events import EventDetector
from agent.experiments import ExperimentConfig, Experiments
from agent.pilot import GCSL, GCSLConfig, Pilot
from agent.replay import FLAG_BLACK, FLAG_CUT, FLAG_EVENT, FLAG_FREEZE, FLAG_HUD, FLAG_RESTART, Replay
from agent.routes import RouteStore

THUMB_HW = (45, 80)
RUN_PROVENANCE = {"observation_contract": "pixels-and-controller", "version": 1}


@dataclass
class LifeConfig:
    ring_steps: int = 50_000
    window_len: int = 48
    reservoir_windows: int = 3000
    valued_windows: int = 1000
    learner_warmup_steps: int = 1500         # fleet steps before the learner starts
    checkpoint_every_s: float = 600.0
    status_every_s: float = 30.0
    hud_provisional_valence: float = 0.25    # a HUD counter changing is provisionally mild progress
    new_scene_valence: float = 0.5           # a cut into a never-seen place is provisionally progress
    arrival_valence: float = 0.25            # a leg that arrived: a mild, permanent demonstration for the pilot
    death_lookback: int = 60
    reset_watch: int = 10                    # decisions after a cut in which landing on a start node = death
    reset_refractory: int = 40               # one respawn's black flicker is one death, not five (live: 5 resets in 4 s)
    event_span: int = 60                     # decisions credited before an event
    cortex_frontier_every_s: float = 60.0
    cortex_notebook_every_s: float = 600.0
    atlas_threshold: float = 0.94            # place size for DINO grid features on SM64 (0.92 gave a 700-unit median radius)
    atlas_new_margin: float = 0.02           # how far below the threshold the "elsewhere" hypothesis emits
    atlas_new_prior: float = 0.10            # prior mass of "elsewhere" each decision (0.05 never let a walk leave a node)
    atlas_temp: float = 0.015                # emission temperature: a 0.04 cosine deficit must beat the stay prior
    atlas_view_min_cent: float = 0.99        # views added to a node must be this close to its centroid: 0.5 let nodes
                                             # swallow the whole field (sealed probe: 1,040 units walked per stuck node)
    lag: int = 1                             # act one decision late so the eyes and pilot overlap the emulators
    arbiter: dict = field(default_factory=dict)
    gcsl: dict = field(default_factory=dict)
    experiments: dict = field(default_factory=dict)
    visible: dict = field(default_factory=dict)


class Scoreboard:
    """Privileged telemetry for the OWNER: milestones and probe ground truth. Never read by the agent."""

    def __init__(self, fleet, out: Path, log) -> None:
        self.fleet = fleet
        self.log = log
        self.path = out / "score.jsonl"
        self.f = open(self.path, "a", encoding="utf-8")
        self.levels: dict[int, dict] = {}
        self.stars = 0
        self.deaths = 0
        self.holds = 0
        self.prev: list[dict] = [{} for _ in range(fleet.n)]
        self.rows: list = []            # per-step (step, inst, node, level, x, y, z) for localisation probes
        self.have = hasattr(fleet, "measures")

    def update(self, step: int, nodes: np.ndarray, goals: np.ndarray | None = None, kinds: np.ndarray | None = None) -> None:
        """``goals``: the agent's own goal node per instance (-1 when not on a leg); joined with the sealed
        position here so scripts/probe_hops.py can score whether legs move toward their goals."""
        if not self.have:
            return
        try:
            ms = self.fleet.measures()
        except Exception:  # noqa: BLE001
            return
        names = getattr(getattr(self.fleet, "spec", None), "measure", None)
        for i, m in enumerate(ms):
            if not m.get("valid"):
                continue
            lv = int(m.get("level", -1))
            d = self.levels.setdefault(lv, {"name": names.scene_name(lv) if names else str(lv), "first_step": step,
                                             "y_max": -1e9, "visits": 0})
            d["visits"] += 1
            if float(m.get("y", -1e9)) > d["y_max"]:
                d["y_max"] = float(m.get("y", -1e9))
            if d["visits"] == 1:
                self.log(f"SCOREBOARD: instance {i} entered scene {lv} ({d['name']}) at step {step}")
            p = self.prev[i]
            if int(m.get("stars", 0)) > int(p.get("stars", 0)):
                self.stars += 1
                self.log(f"SCOREBOARD: *** STAR *** instance {i} stars={m.get('stars')} at step {step}")
            if m.get("dead") and not p.get("dead"):
                self.deaths += 1
            if m.get("holds_boss") and not p.get("holds_boss"):
                self.holds += 1
                self.log(f"SCOREBOARD: instance {i} holds a boss at step {step}")
            self.prev[i] = dict(m)
            g = int(goals[i]) if goals is not None else -1
            if step % 5 == 0 or g >= 0:
                self.rows.append((step, i, int(nodes[i]), lv, float(m.get("x", 0)), float(m.get("y", 0)), float(m.get("z", 0)), g,
                                  int(kinds[i]) if kinds is not None else 0))
        if step % 50 == 0:
            self.f.write(json.dumps({"step": step, "stars": self.stars, "deaths": self.deaths, "holds": self.holds,
                                     "levels": {str(k): v for k, v in self.levels.items()}}) + "\n")
            self.f.flush()

    def save_rows(self, out: Path) -> None:
        if self.rows:
            np.save(out / "score_rows.npy", np.array(self.rows, dtype=np.float64))

    def summary(self) -> dict:
        return {"stars": self.stars, "deaths": self.deaths, "holds": self.holds,
                "levels": {str(k): {"name": v["name"], "y_max": round(v["y_max"]), "visits": v["visits"]} for k, v in self.levels.items()}}


def thumbs_of(frames: np.ndarray) -> np.ndarray:
    return np.stack([cv2.resize(f, (THUMB_HW[1], THUMB_HW[0]), interpolation=cv2.INTER_AREA) for f in frames])


class Life:
    @staticmethod
    def prepare_output(out: str | Path) -> Path:
        """Refuse inherited learning state whose observation boundary is unknown."""
        out = Path(out)
        marker = out / "run_provenance.json"
        error = (f"Cannot resume {out}: learning artifacts lack the current pixel-only provenance. "
                 "Use a fresh output directory; existing artifacts have not been modified.")
        if marker.exists():
            try:
                provenance = json.loads(marker.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise RuntimeError(error) from exc
            if provenance != RUN_PROVENANCE:
                raise RuntimeError(error)
            return out
        learned = [out / name for name in ("pilot.pt", "state.json", "atlas", "routes", "cortex", "visible")]
        if any(path.exists() for path in learned) or any(out.glob("experiments*.npz")):
            raise RuntimeError(error)
        out.mkdir(parents=True, exist_ok=True)
        with marker.open("x", encoding="utf-8") as f:
            json.dump(RUN_PROVENANCE, f)
        return out

    def __init__(self, fleet, eyes, out: str | Path, device, *, cortex=None, cfg: LifeConfig | None = None, log=print,
                 seed: int = 0, visible_mind=None) -> None:
        self.fleet = fleet
        self.eyes = eyes                      # callable(frames uint8 (N,H,W,3)) -> (N,D) float32 unit vectors; .dim
        self.out = self.prepare_output(out)
        (self.out / "clips").mkdir(exist_ok=True)
        self.device = device
        self.cortex = cortex
        self.cfg = cfg or LifeConfig()
        self.log = log
        self.rng = np.random.default_rng(seed)
        self.N = fleet.n
        self.space = fleet.spec.actions
        self.visible = None
        if visible_mind is not None:
            from agent.visuomotor import VisibleControl
            if self.cfg.lag:
                raise ValueError('visible intervention learning requires synchronous control (lag=0)')
            self.visible = VisibleControl(self.space, self.N, visible_mind, self.out / 'visible',
                                          seed=seed, device=device, **self.cfg.visible)
        D = int(eyes.dim)
        self.D = D
        self.atlas = Atlas(D, device, threshold=self.cfg.atlas_threshold, path=self.out / "atlas")
        self.atlas.NEW_MARGIN = float(self.cfg.atlas_new_margin)
        self.atlas.NEW = float(self.cfg.atlas_new_prior)
        self.atlas.TEMP = float(self.cfg.atlas_temp)
        self.atlas.VIEW_MIN_CENT = float(self.cfg.atlas_view_min_cent)
        if self.cfg.lag not in (0, 1):
            raise ValueError("Life supports only synchronous control or a one-decision delay")
        self.lag = int(self.cfg.lag) if hasattr(fleet, "step_async") else 0
        gcfg = dict(self.cfg.gcsl)
        if "lag" in gcfg and gcfg["lag"] != self.lag:
            raise ValueError("GCSL lag must match the controller's actual execution delay")
        gcfg["lag"] = self.lag
        self.replay = Replay(self.N, D, self.space.n_heads, ring_steps=self.cfg.ring_steps, window_len=self.cfg.window_len,
                             reservoir_windows=self.cfg.reservoir_windows, valued_windows=self.cfg.valued_windows, seed=seed)
        # the learner trains on a second GPU when there is one (next to the VLM, which leaves a few GB), so the
        # eyes, atlas and actor on the first GPU never queue behind training kernels
        self.learner_device = self._learner_device(device)
        self.pilot = Pilot(self.space, feat_dim=D).to(self.learner_device)
        self.learner = GCSL(self.pilot, self.replay, self.learner_device, GCSLConfig(**gcfg), actor_device=device)
        log(f"life: acting on {device}, learning on {self.learner_device}")
        ck = self.out / "pilot.pt"
        if ck.exists():
            self.learner.load(torch.load(ck, map_location=self.learner_device))
            log(f"life: resumed pilot from {ck} ({self.learner.updates} updates)")
        self.routes = RouteStore(D)
        if (self.out / "routes" / "routes.npz").exists():
            self.routes.load(self.out / "routes")
        ecfg = ExperimentConfig(**self.cfg.experiments)
        self.experiments = Experiments(self.N, D, self.space, cfg=ecfg) if ecfg.enabled else None
        if self.experiments is not None and (self.out / "experiments.npz").exists():
            self.experiments.load(self.out / "experiments.npz")
        self.arbiter = Arbiter(self.atlas, self.learner.actor, self.space, self.N, device, self.rng,
                               cfg=ArbiterConfig(**self.cfg.arbiter), log=log, routes=self.routes, experiments=self.experiments)
        self.loc_step = [-1] * self.N          # fleet step at which each instance was last localised ...
        self.loc_node = [-1] * self.N          # ... and at which node (the start of the walk a route records)
        self.loc_broken = [False] * self.N     # a cut/black/restart since then: the walk is not a route
        if cortex is not None:
            self.arbiter.on_frontier_visit = lambda node, new_nodes: cortex.report_pick(node, new_nodes)
        self.arbiter.on_leg_arrived = self._pin_arrival
        self.events = EventDetector(self.N)
        self.trackers = [self.atlas.new_tracker() for _ in range(self.N)]
        self.scoreboard = Scoreboard(fleet, self.out, log)
        self.labels: dict[str, dict] = {}        # event key -> cortex label
        self.event_counts: dict[str, int] = {}
        self.pending_labels: list[dict] = []     # for the cortex
        self.cut_watch: list[int] = [0] * self.N  # decisions left to watch for a reset landing
        self.cut_from: list[int] = [-1] * self.N
        self.cut_black: list[bool] = [False] * self.N   # did the cut pass through a black frame (a load)?
        self.last_reset_step: list[int] = [-10**9] * self.N
        self.recent_frames: list[list] = [[] for _ in range(self.N)]   # short frame history for filmstrips
        self.step = 0
        self.t0 = time.time()
        self.stats = {"events": 0, "deaths": 0, "positive": 0, "cuts": 0, "hud": 0}
        self.timers: dict[str, float] = {}       # EMA seconds per loop stage (where the step time goes)
        self.film: list | None = None            # instance 0's current leg, filmed for the owner
        self.film_meta: dict = {}
        self.films = 0
        self.objective_keys: dict[int, str] = {}  # objective node -> the event key that created it
        self.recent_pins: list[list] = [[] for _ in range(self.N)]   # per instance: (step, slot, key, node, valence, hist)
        self.key_deaths: dict[str, int] = {}     # event key -> times a reset followed within death_lookback
        self._last_status = self.t0
        self._last_ckpt = self.t0
        self._last_frontier_rank = 0.0
        self._last_notebook = self.t0
        self._stop = False
        self.learner_started = False
        self.objective_visits: dict[int, int] = {}
        self._cortex_thread: threading.Thread | None = None
        self._cortex_lock = threading.Lock()
        self._cortex_jobs: list = []

    # -- events ---------------------------------------------------------------------------------------
    def _event_key(self, kind: str, i: int, detail: dict, node_from: int, node_to: int) -> str:
        if kind == "hud" and detail.get("hud"):
            y0, y1, x0, x1 = detail["hud"]
            return f"hud:{y0 // 4}:{x0 // 8}:{'+' if detail.get('hud_delta', 0) > 0 else '-'}"
        if kind == "cut":
            return f"cut:{node_from}>{node_to}"
        return kind

    def _valence_for(self, key: str, default: float) -> float:
        lab = self.labels.get(key)
        if lab is None:
            return default
        return float(lab.get("valence", 0.0))

    def _positive_event(self, i: int, node: int, key: str, valence: float, frames_before: list, frame_after: np.ndarray,
                        previous: bool = False) -> None:
        """``previous``: the event is a cut, so the rows that earned it are in the segment before the cut."""
        cfg = self.cfg
        rp = self.replay
        self.stats["positive"] += 1
        rp.mark_valence(i, valence, cfg.event_span, previous=previous)
        row = rp.row_of(i, 0, previous)
        if row is not None:
            rp.flags[row] |= FLAG_EVENT
        slot = rp.pin_valued(i, key, previous)
        actions, start_node = None, -1
        if slot is not None:
            rows = rp._slot_rows(slot)
            actions = rp.action[rows].astype(int).tolist()
            start_node = int(rp.node[rows.start])
        hist = [n for n, _ in getattr(self.trackers[i], "hist", [])]
        credited = hist[-20:] + ([node] if node >= 0 else [])
        self.atlas.credit(credited, valence)
        new_objective = node >= 0 and node not in self.arbiter.objectives
        self.arbiter.note_event(i, node, valence, key, slot, actions, start_node)
        if node >= 0:
            self.objective_keys[node] = key
        self.recent_pins[i].append((self.step, slot, key, node if new_objective else -1, valence, credited))
        if len(self.recent_pins[i]) > 16:
            self.recent_pins[i].pop(0)
        self._clip(f"event_{key.replace(':', '_').replace('>', '-')}_{self.step}", frames_before + [frame_after])

    def _pin_arrival(self, i: int, node: int) -> None:
        """A leg arrived: its last window is a demonstration of navigation that worked. It joins the valued store
        under one key (sampled by 1/sqrt(count), so arrivals never crowd out rarer events) with a mild valence:
        the pilot imitates its own successes, not only babble."""
        rp = self.replay
        slot = rp.pin_valued(i, "arrive")
        if slot is not None:
            rp.mark_valence(i, self.cfg.arrival_valence, 24)
            self.stats["arrivals_pinned"] = self.stats.get("arrivals_pinned", 0) + 1

    def _retract_before_death(self, i: int) -> None:
        """Valence by consequence: an event followed by a reset within death_lookback decisions was not
        progress, whatever it looked like (live: the fade to black before drowning was pinned 67 times as
        'moving to a new part of the level' and its nodes became objectives). Its window is unpinned, its
        node credit reversed, its objective withdrawn, and a key that keeps preceding deaths is relabelled."""
        cfg = self.cfg
        kept = []
        for step, slot, key, obj_node, valence, credited in self.recent_pins[i]:
            if self.step - step > cfg.death_lookback:
                kept.append((step, slot, key, obj_node, valence, credited))
                continue
            if slot is not None:
                self.replay.unpin_valued(slot)
                self.arbiter.forget_route(slot)
            self.atlas.credit(credited, -valence)
            if obj_node >= 0 and obj_node in self.arbiter.objectives:
                self.arbiter.objectives.remove(obj_node)
                self.objective_keys.pop(obj_node, None)
            self.key_deaths[key] = self.key_deaths.get(key, 0) + 1
            n = self.event_counts.get(key, 1)
            if self.key_deaths[key] >= 3 and self.key_deaths[key] >= 0.4 * n:
                lab = dict(self.labels.get(key, {}))
                if float(lab.get("valence", 1.0)) > 0:
                    lab.update({"valence": -0.5, "kind": "danger", "consequence": f"{self.key_deaths[key]}/{n} preceded a reset"})
                    self.labels[key] = lab
                    self.log(f"life: event {key} relabelled by consequence: {self.key_deaths[key]} of {n} preceded a reset")
        self.recent_pins[i] = kept

    def _record_routes(self, nodes: np.ndarray, feats: np.ndarray, flags: np.ndarray) -> None:
        """A walk from one place to another just ended for some instances: store how it was walked (the presses
        executed from the frame last seen at the start place up to this frame), with its start and end views."""
        rp = self.replay
        if self.visible is not None:
            for i, field in enumerate(self.visible.fields):
                while field.completed:
                    start, end = field.completed.popleft()
                    if end != self.step or not 2 <= end - start <= min(self.routes.max_len, rp.blocks):
                        continue
                    # Frame t owns the actual input executed from t to t+1.
                    # The certified endpoint is current; its input is not part of this episode.
                    steps = np.arange(start, end)
                    rows = (steps % rp.blocks) * rp.N + i
                    if not np.all(rp.step[rows] == steps) or np.any(rp.flags[rows] & (FLAG_CUT | FLAG_BLACK)):
                        continue
                    u, node = int(rp.node[rows[0]]), int(nodes[i])
                    if u >= 0 and node >= 0 and node != u and not self.atlas.same_place(u, node):
                        self.routes.add(u, node, rp.feat[rows[0]], feats[i], rp.action[rows], end)
            return
        for i in range(self.N):
            if flags[i] & (FLAG_CUT | FLAG_BLACK):
                self.loc_broken[i] = True
            node = int(nodes[i])
            if node < 0:
                continue
            u, s0 = self.loc_node[i], self.loc_step[i]
            if u >= 0 and node != u and not self.loc_broken[i] and not self.atlas.same_place(u, node):
                k = self.step - s0                        # frames s0 .. step-1 have rows; their actions walked u -> node
                if 2 <= k <= self.routes.max_len and self.step - s0 <= rp.blocks:
                    steps = np.arange(s0, self.step)
                    rows = (steps % rp.blocks) * rp.N + i
                    if np.all(rp.step[rows] == steps) and not np.any(rp.flags[rows] & (FLAG_CUT | FLAG_BLACK)):
                        self.routes.add(u, node, rp.feat[rows[0]], feats[i], rp.action[rows], self.step)
            self.loc_node[i], self.loc_step[i], self.loc_broken[i] = node, self.step, False

    def _clip(self, name: str, frames: list) -> None:
        try:
            strip = np.concatenate([np.asarray(f) for f in frames[-16:]], axis=1)
            cv2.imwrite(str(self.out / "clips" / f"{name}.png"), cv2.cvtColor(strip, cv2.COLOR_RGB2BGR))
        except Exception:  # noqa: BLE001
            pass

    def _handle_events(self, i: int, flags: int, detail: dict, node: int, prev_node: int, frames: np.ndarray) -> None:
        cfg = self.cfg
        rf = self.recent_frames[i]
        if flags & FLAG_CUT:
            self.stats["cuts"] += 1
            if self.cut_watch[i] <= 0:
                self.cut_from[i] = prev_node          # a load is cut -> black -> cut: keep the first cut's origin
                self.cut_black[i] = False
            self.cut_watch[i] = cfg.reset_watch
        if flags & FLAG_BLACK:
            self.cut_black[i] = True
        # reset cut = landing on a start node shortly after a cut: that is death (or a level exit), the game put us back
        if self.cut_watch[i] > 0:
            if not (flags & FLAG_BLACK):
                self.cut_watch[i] -= 1                 # loading frames do not count against the watch
            if node >= 0 and not (flags & FLAG_BLACK):
                src = self.cut_from[i]
                recent = self.step - self.last_reset_step[i] < cfg.reset_refractory
                if recent and self.atlas.near_start(node):
                    self.cut_watch[i] = 0             # the same respawn flickering black again is not another death
                elif self.atlas.near_start(node):
                    self.stats["deaths"] += 1
                    self.last_reset_step[i] = self.step
                    self.atlas.mark_death(self.trackers[i])
                    self._retract_before_death(i)
                    self.replay.mark_valence(i, -0.5, cfg.death_lookback, previous=True)
                    self.arbiter.note_death(i, node)
                    self.cut_watch[i] = 0
                    self._clip(f"death_{self.step}_i{i}", rf)
                    if self.stats["deaths"] <= 5:
                        self.log(f"life: instance {i} RESET (death/exit) from node {src} to start node {node}")
                elif src >= 0:
                    # a cut into somewhere else: a door, a load, a level entered
                    key = self._event_key("cut", i, detail, src, node)
                    novel = self.atlas.visits[node] <= 3 if node < self.atlas.n else True
                    # provisional progress only for a LOAD into somewhere new (a door, a painting); a cut without a
                    # black frame (surfacing from water, a camera snap) is not credited until the cortex says so
                    v = self._valence_for(key, cfg.new_scene_valence if (novel and self.cut_black[i]) else 0.0)
                    self._record_event(i, key, node, v, frames, rf, previous=True)
                    self.cut_watch[i] = 0
                else:
                    self.cut_watch[i] = 0  # a visible landing ends the cut even if its origin was unknown
        if flags & FLAG_HUD and detail.get("hud") is not None and not (flags & FLAG_CUT):
            self.stats["hud"] += 1
            key = self._event_key("hud", i, detail, prev_node, node)
            v = self._valence_for(key, cfg.hud_provisional_valence)
            self._record_event(i, key, node, v, frames, rf)

    def _record_event(self, i: int, key: str, node: int, valence: float, frames: np.ndarray, rf: list,
                      previous: bool = False) -> None:
        self.stats["events"] += 1
        self.event_counts[key] = self.event_counts.get(key, 0) + 1
        self.atlas.record_event({"key": key, "inst": i, "node": node, "valence": valence})
        if key not in self.labels and self.cortex is not None and len(self.pending_labels) < 32 \
                and not any(p["key"] == key for p in self.pending_labels):
            self.pending_labels.append({"key": key, "before": [f.copy() for f in rf[-3:]], "after": [frames[i].copy()],
                                        "node": node, "inst": i})
        if valence >= 0.5:
            self._positive_event(i, node, key, valence, rf, frames[i], previous)
        elif self.event_counts[key] <= 2:
            self._clip(f"event_{key.replace(':', '_').replace('>', '-')}_{self.step}", rf[-3:] + [frames[i]])
        if self.event_counts[key] <= 3:
            self.log(f"life: event {key} (x{self.event_counts[key]}) instance {i} node {node} valence {valence:+.2f}")

    # -- the cortex thread -----------------------------------------------------------------------------------
    def _cortex_loop(self) -> None:
        cx = self.cortex
        while not self._stop:
            try:
                did = False
                if self.pending_labels:
                    job = self.pending_labels.pop(0)
                    lab = cx.label_event(job["key"], job["before"], job["after"], None,
                                         f"node {job['node']}; events so far: {sorted(self.event_counts.items())[:12]}")
                    if lab is not None:
                        self.labels[job["key"]] = lab
                        if float(lab.get("valence", 0.0)) < 0.5:
                            for n_, k_ in list(self.objective_keys.items()):
                                if k_ == job["key"] and n_ in self.arbiter.objectives:
                                    self.arbiter.objectives.remove(n_)
                                    self.objective_keys.pop(n_, None)
                                    self.log(f"cortex: objective at node {n_} retracted ({job['key']} is not progress)")
                        self.log(f"cortex: {job['key']} -> {lab.get('name')} ({lab.get('kind')}, valence {lab.get('valence')})")
                        did = True
                now = time.time()
                if not did and now - self._last_frontier_rank > self.cfg.cortex_frontier_every_s and self.atlas.n > 8:
                    self._last_frontier_rank = now
                    src = next((t.node for t in self.trackers if t.node >= 0), -1)
                    cands = self.atlas.frontier(12, src if src >= 0 else None, rng=self.rng)
                    items = []
                    for c in cands:
                        th = self.atlas.thumbs[c]
                        if th is None:
                            continue
                        items.append({"node": c, "thumb": th, "hops": 0, "visits": int(self.atlas.visits[c]),
                                      "danger": float(self.atlas.danger[c]) if hasattr(self.atlas, "danger") else 0.0,
                                      "context": f"valence {self.atlas.valence[c]:+.1f}"})
                    if items:
                        res = cx.rank_frontiers(items, "places that lead onward or upward, doors, paths, objectives")
                        if res and res.get("picks"):
                            self.arbiter.cortex_weights = {int(p): 1.0 + 4.0 * cx.pick_bonus(int(p)) for p in res["picks"]}
                            hit = sum(self.atlas.discourage_like(int(w)) for w in res.get("wasted", []))
                            self.log(f"cortex: frontier picks {res['picks']}, wasted {res.get('wasted', [])} (-> {hit} nodes discouraged): "
                                     f"{str(res.get('hypothesis', ''))[:160]}")
                            did = True
                if not did and now - self._last_notebook > self.cfg.cortex_notebook_every_s:
                    self._last_notebook = now
                    cx.notebook_update(json.dumps(self.cortex_status(), default=str)[:4000])
                    did = True
                if not did:
                    time.sleep(2.0)
            except Exception as e:  # noqa: BLE001
                self.log(f"cortex thread: {e!r}")
                time.sleep(5.0)

    # -- the loop ---------------------------------------------------------------------------------------------------
    def cortex_status(self) -> dict:
        """An explicit allowlist of the agent's own evidence, never the owner's measurements."""
        return {"step": self.step, "atlas": self.atlas.summary(), "behavior": self.arbiter.summary(),
                "events_from_pixels": dict(self.stats), "event_labels": dict(self.labels),
                "controller_trials": self.experiments.summary() if self.experiments is not None else {}}

    def status(self) -> dict:
        el = time.time() - self.t0
        return {"step": self.step, "minutes": round(el / 60, 1), "dec_per_s": round(self.step * self.N / max(1e-6, el)),
                "atlas": self.atlas.summary(), "replay": self.replay.summary(), "arbiter": self.arbiter.summary(),
                "routes": self.routes.summary(),
                "experiments": self.experiments.summary() if self.experiments is not None else {},
                "visible": self.visible.summary() if self.visible is not None else {},
                "learner": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in self.learner.last.items()},
                "events": dict(self.stats), "event_keys": len(self.event_counts), "labels": len(self.labels),
                "timers_ms": {k: round(v * 1000, 1) for k, v in self.timers.items()},
                "scoreboard": self.scoreboard.summary()}

    def checkpoint(self) -> None:
        self.prepare_output(self.out)
        self.atlas.save()
        self.routes.save(self.out / "routes")
        if self.visible is not None:
            self.visible.save()
        if self.experiments is not None:
            self.experiments.save(self.out / "experiments.npz")
        torch.save(self.learner.state(), self.out / "pilot.pt")
        try:
            ev = self.events
            if ev.seen >= ev.warmup:
                mask = (ev.hud_mask.astype(np.uint8) * 255)
                cv2.imwrite(str(self.out / "hud_mask.png"), cv2.resize(mask, (320, 180), interpolation=cv2.INTER_NEAREST))
                cv2.imwrite(str(self.out / "hud_mean.png"), cv2.resize(np.clip(ev.mean, 0, 255).astype(np.uint8), (320, 180),
                                                                        interpolation=cv2.INTER_NEAREST))
        except Exception:  # noqa: BLE001
            pass
        (self.out / "state.json").write_text(json.dumps({
            "run_provenance": RUN_PROVENANCE,
            "labels": self.labels, "event_counts": self.event_counts, "objectives": self.arbiter.objectives,
            "cortex_weights": self.arbiter.cortex_weights, "step": self.step}, indent=1, default=str))
        self.scoreboard.save_rows(self.out)

    def _watchdog(self, stall_s: float = 45.0) -> None:
        """If the loop makes no progress for ``stall_s``, dump every thread's stack to stderr (and a file)
        so a hang is diagnosable from the log instead of from a guess."""
        import faulthandler
        import sys

        def loop():
            last, t_last = self.step, time.time()
            while not self._stop:
                time.sleep(5.0)
                if self.step != last:
                    last, t_last = self.step, time.time()
                elif time.time() - t_last > stall_s:
                    t_last = time.time()
                    self.log(f"life: WATCHDOG no progress for {stall_s:.0f}s at step {self.step}; dumping stacks")
                    try:
                        with open(self.out / "stall_stacks.txt", "a", encoding="utf-8") as f:
                            faulthandler.dump_traceback(file=f, all_threads=True)
                    except Exception:  # noqa: BLE001
                        pass
                    faulthandler.dump_traceback(file=sys.stderr, all_threads=True)

        threading.Thread(target=loop, name="watchdog", daemon=True).start()

    @staticmethod
    def _learner_device(act_device):
        """Another CUDA device with >= 3 GB free, else the acting device."""
        try:
            if act_device.type != "cuda" or torch.cuda.device_count() < 2:
                return act_device
            best, best_free = None, 0
            for i in range(torch.cuda.device_count()):
                if i == act_device.index or "4090" not in torch.cuda.get_device_name(i):
                    continue
                free, _ = torch.cuda.mem_get_info(i)
                if free > best_free:
                    best, best_free = i, free
            if best is not None and best_free >= 3 * 1024 ** 3:
                return torch.device(f"cuda:{best}")
        except Exception:  # noqa: BLE001
            pass
        return act_device

    def _film_leg(self, frame: np.ndarray, arrived_before: int) -> None:
        """Film instance 0's legs (every 3rd decision, up to 16 frames) so the owner can watch the pilot."""
        st = self.arbiter.inst[0]
        if self.film is None:
            if st.leg is not None and self.films < 400:
                self.film = [frame.copy()]
                self.film_meta = {"target": st.leg.target, "final": st.leg.final, "start": self.step, "node": int(self.trackers[0].node)}
            return
        if len(self.film) < 16 and (self.step - self.film_meta["start"]) % 3 == 0:
            self.film.append(frame.copy())
        if st.leg is None or st.leg.target != self.film_meta["target"]:
            ok = self.arbiter.legs_arrived > arrived_before
            m = self.film_meta
            self._clip(f"leg_{m['start']}_n{m['node']}_to{m['target']}_{'ok' if ok else 'fail'}_{self.step - m['start']}d", self.film)
            self.films += 1
            self.film = None

    def _tick(self, name: str, t0: float) -> float:
        now = time.perf_counter()
        self.timers[name] = 0.98 * self.timers.get(name, now - t0) + 0.02 * (now - t0)
        return now

    def run(self, max_minutes: float, *, max_steps: int | None = None) -> dict:
        try:
            self._run(max_minutes, max_steps=max_steps)
        finally:
            # A failed live connection ends play, but must not erase what was learned.
            self._stop = True
            self.learner.stop()
            if self.visible is not None:
                self.visible.close()
            self.checkpoint()
        return self.status()

    def _run(self, max_minutes: float, *, max_steps: int | None = None) -> None:
        """The loop. With lag 1 (a fleet that can step asynchronously): the action decided from frame t
        is sent when frame t+1 arrives and executes during t+1 -> t+2, so the eyes, atlas and pilot work
        on frame t while the emulators render t+1. Replay rows store the action EXECUTED from their frame."""
        cfg = self.cfg
        N = self.N
        fleet = self.fleet
        lag = self.lag
        if self.cortex is not None:
            self._cortex_thread = threading.Thread(target=self._cortex_loop, name="cortex", daemon=True)
            self._cortex_thread.start()
        res = fleet.observe()
        frames = res.frames
        visual_frames = getattr(res, 'full_frames', None)
        if visual_frames is None:
            visual_frames = frames
        feats = self.eyes(frames)
        if self.visible is not None:
            self.visible.observe(visual_frames, feats)
        prev_feats = feats.copy()
        th = thumbs_of(frames)
        prev_thumbs = th.copy()
        self.events.update(frames)
        nodes, changed, minted = self.atlas.observe_all(self.trackers, feats, frames, np.zeros(N, dtype=bool))
        pending_start = nodes < 0
        for j in nodes:
            if j >= 0 and not self.atlas.is_start(int(j)):
                self.atlas.start_flag(int(j))          # the boot place is where the game puts us
        (self.out / "life.jsonl").touch()
        self._watchdog()
        executing = np.zeros((N, self.space.n_heads), dtype=np.int64)      # the action running during t -> t+1
        executing_trials = np.full(N, -1, dtype=np.int64)
        axis = next((k for k, h in enumerate(self.space.heads) if h.kind == "axis"), 0)
        still = np.zeros(N, dtype=np.int64)                                 # decisions in a row with a neutral axis
        deadline = time.time() + max_minutes * 60.0
        while time.time() < deadline and not self._stop and not (self.out / "STOP").exists():
            if max_steps is not None and self.step >= max_steps:
                break
            if lag:
                fleet.step_async(executing)             # the emulators work on t+1 while we think about t
            thumbs2 = np.concatenate([prev_thumbs, th], axis=-1)
            t0 = time.perf_counter()
            arrived_before = self.arbiter.legs_arrived
            if self.visible is None:
                decided, intents, goal_nodes = self.arbiter.act(feats, thumbs2, nodes, changed, minted, prev_feats)
                decided_trials = self.arbiter.trial_ids.copy()
            else:
                decided = self.visible.act(visual_frames, feats)
                intents = np.full(N, 4, np.int64)
                goal_nodes = np.full(N, -1, np.int64)
                decided_trials = np.full(N, -1, np.int64)
            t0 = self._tick("arbiter", t0)
            self._film_leg(frames[0], arrived_before)
            if lag:
                stored = executing                      # the row for frame t holds the action executed from it
            else:
                stored = decided
                fleet.step_async(decided) if hasattr(fleet, "step_async") else None
            self.replay.add(feats, th, stored, nodes, np.zeros(N, dtype=np.uint8), goal_nodes, intents)
            t0 = self._tick("replay", t0)
            self.step += 1
            if self.step % self.replay.L == 0:
                for i in range(N):
                    self.replay.offer_reservoir(i)
            for i in range(N):
                rf = self.recent_frames[i]
                rf.append(frames[i])
                if len(rf) > 8:
                    rf.pop(0)
            t0 = time.perf_counter()
            res = fleet.step_wait() if hasattr(fleet, "step_async") else fleet.step(decided)
            t0 = self._tick("fleet_wait", t0)
            acted = executing if lag else decided           # the action executed during the transition just made
            acted_trials = executing_trials if lag else decided_trials
            executing = decided
            executing_trials = decided_trials
            prev_feats, prev_thumbs = feats, th
            frames = res.frames
            visual_frames = getattr(res, 'full_frames', None)
            if visual_frames is None:
                visual_frames = frames
            feats = self.eyes(frames)
            t0 = self._tick("eyes", t0)
            th = thumbs_of(frames)
            feat_cos = (feats * prev_feats).sum(axis=1)
            flags, details = self.events.update(frames, feat_cos)
            t0 = self._tick("events", t0)
            for i in range(N):
                if res.restarted[i]:
                    flags[i] |= FLAG_CUT | FLAG_RESTART
                    self.events.reset(i)
                if flags[i] & FLAG_CUT and self.replay.seg_len[i] >= 8:
                    # a load is cut -> black -> cut; the black stub is not a segment of its own, else the
                    # "previous segment" a door event credits would be the stub
                    self.replay.new_segment(i)
            if self.experiments is not None:
                self.experiments.observe(prev_feats, acted, feats, acted_trials, flags)
            if self.visible is not None:
                self.visible.observe(visual_frames, feats, acted, flags)
            prev_nodes = nodes.copy()
            still = np.where(acted[:, axis] == 0, still + 1, 0)
            nodes, changed, minted = self.atlas.observe_all(self.trackers, feats, frames, (flags & FLAG_CUT) > 0,
                                                            stationary=still >= 3)
            # A fresh atlas needs several observations before it can localise.
            # Keep the boot marking pending until then; a cut ends that evidence.
            for i in np.flatnonzero(pending_start):
                if flags[i] & FLAG_CUT:
                    pending_start[i] = False
                elif nodes[i] >= 0:
                    self.atlas.start_flag(int(nodes[i]))
                    pending_start[i] = False
            t0 = self._tick("atlas", t0)
            rows = self.replay._block_rows(self.step - 1)
            self.replay.flags[rows] |= flags                       # the flags describe the transition into this frame
            self._record_routes(nodes, feats, flags)
            for i in range(N):
                if flags[i] & (FLAG_CUT | FLAG_HUD | FLAG_FREEZE) or self.cut_watch[i] > 0:
                    self._handle_events(i, int(flags[i]), details[i], int(nodes[i]), int(prev_nodes[i]), frames)
            self.scoreboard.update(self.step, nodes, goal_nodes, getattr(self.arbiter, "hop_kinds", None))
            self._tick("events_score", t0)
            if self.visible is None and not self.learner_started and self.step >= cfg.learner_warmup_steps:
                self.learner.start()
                self.learner_started = True
                self.log("life: learner started")
            now = time.time()
            if now - self._last_status > cfg.status_every_s:
                self._last_status = now
                st = self.status()
                with open(self.out / "life.jsonl", "a", encoding="utf-8") as f:
                    f.write(json.dumps(st, default=str) + "\n")
                ln = st["learner"]
                ar = st["arbiter"]
                why = {k[4:]: ar[k] for k in ("leg_nochange", "leg_budget", "leg_noplan", "leg_death", "leg_hops") if k in ar}
                self.log(f"life: {st['minutes']} min, {st['dec_per_s']} dec/s {st['timers_ms']}, atlas {st['atlas']['nodes']} nodes/{st['atlas']['edges']} edges, "
                         f"legs {ar['legs']} {why}, hops routes/pilot {ar.get('hop_routes')}/{ar.get('hop_pilot')}, "
                         f"routes {st['routes']}, intents {ar['intents']}, events {st['events']}, "
                         f"learner upd {ln.get('updates', 0)} stick {ln.get('acc_stick', 0)} shuf {ln.get('acc_stick_shuffled_goal', 0)} "
                         f"idm {ln.get('acc_idm', 0)} | score {st['scoreboard']}")
            if now - self._last_ckpt > cfg.checkpoint_every_s:
                self._last_ckpt = now
                self.checkpoint()


__all__ = ["Life", "LifeConfig", "Scoreboard", "thumbs_of"]
