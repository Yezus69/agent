"""Practice: learn one skill from savestate starts with a coach-written program.

A practice is (ladder of start cells, program, horizon, budget). Reverse
curriculum starts from the rung nearest the goal and walks back toward
the hardest rung as the success rate clears ``promote_at``. Episodes end
on program success (+bonus), program failure, or the horizon. PPO learns
from every episode; the coach reads the curve and the clips.

Acting and learning overlap: the fleet is stepped with an actor copy of
the body while the previous rollout trains on a background thread; the
actor is refreshed after every update (one rollout stale at most).

Nothing here names a game: the action space and the measure schema come
from the fleet's GameSpec.
"""

from __future__ import annotations

import collections
import copy
import json
import threading
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from agent.archive import Archive
from agent.body import Body
from agent.ppo import PPO, PPOConfig, ReturnNormalizer, Rollout
from agent.programs import Programs


@dataclass
class PracticeSpec:
    name: str
    skill_id: int
    program: str
    ladder: list                         # archive cell ids (or lists of ids); [0] hardest ... [-1] nearest the goal
    goal_cell: int | None = None
    horizon: int = 300                   # decisions per episode (base; grows with distance from the goal)
    frames_per_decision: int = 3
    success_bonus: float = 10.0
    curriculum: str = "reverse"          # reverse | uniform | fixed
    promote_at: float = 0.7
    window: int = 16
    budget_decisions: int = 2_000_000
    frame_stack: int = 2
    notes: str = ""
    ppo: dict = field(default_factory=dict)
    starts: str = "archive"          # "archive": load the rung's savestate; "approach": play there from the restart
    failure_penalty: float = 1.0     # dying must cost more than the time it saves, or a hopeless episode ends itself
    demo_prob: float = 0.2          # share of episodes that replay a recorded route while the rung has few successes


def ladder_from_chain(chain_ids: list[int], rungs: int) -> list[int]:
    """Pick ``rungs`` evenly spaced cells from root->goal (goal excluded), by
    cell count. Prefer :func:`ladder_from_cells`, which spaces rungs by the
    distance actually travelled between them."""
    if len(chain_ids) <= 1:
        return list(chain_ids)
    body = chain_ids[:-1]
    if len(body) <= rungs:
        return list(body)
    idx = np.linspace(0, len(body) - 1, rungs).round().astype(int)
    return [body[i] for i in sorted(set(idx.tolist()))]


def ladder_from_cells(cells, min_rungs: int = 8, *, max_gap_units: float = 1200.0,
                      max_gap_steps: int = 80, max_rungs: int = 32, schema=None, archive=None,
                      final_radius: float = 700.0, final_recent: int = 3) -> list:
    """Rungs from root->goal spaced so that consecutive rungs are never more
    than ``max_gap_units`` apart along the chain, nor more than
    ``max_gap_steps`` babble decisions apart, and a rung sits at every
    scene change. Discovery chains wander: neighbouring cells can be a
    whole rollout apart, so spacing by cell count produced rungs 4,700
    units from the next one. At least ``min_rungs`` (evenly by path
    distance), at most ``max_rungs``. The goal itself is excluded."""
    body = list(cells[:-1]) if len(cells) > 1 else list(cells)
    if schema is not None and len(cells) > 1:
        body = [c for k, c in enumerate(body) if k == 0 or not _past_objective(c, cells[-1], schema)]
    if schema is not None and not schema.place_fields and len(cells) > 1:
        # place is a label: a rung that already carries the goal's label is the goal (instant success), skip it
        goal_code = cells[-1].measure.get(schema.place_code_field)
        kept = [c for c in body if c.measure.get(schema.place_code_field) != goal_code]
        body = kept if kept else body[:1]
    if len(body) <= 1:
        return [c.id for c in body]
    if schema is not None and schema.place_fields and all(schema.has_place(c.measure) for c in body):
        pos = np.array([list(schema.pos(c.measure)) for c in body])
    elif all(k in body[0].measure for k in ("x", "y", "z")):
        pos = np.array([[c.measure["x"], c.measure["y"], c.measure["z"]] for c in body])
    else:
        pos = np.zeros((len(body), 1))       # no continuous place: space by babble time only
    seg = np.r_[0.0, np.sqrt(((pos[1:] - pos[:-1]) ** 2).sum(axis=1))]
    steps = np.array([int(getattr(c, "steps_from_parent", 0) or 0) for c in body])
    levels = [c.level for c in body] + [cells[-1].level]
    chosen = {0}
    acc_d, acc_s = 0.0, 0
    for i in range(1, len(body)):
        acc_d += seg[i]
        acc_s += steps[i]
        if acc_d > max_gap_units or acc_s > max_gap_steps or levels[i] != levels[i - 1]:
            chosen.add(i)
            acc_d, acc_s = 0.0, 0
    chosen.add(len(body) - 1)
    cum = np.cumsum(seg)
    if len(chosen) < min_rungs and len(body) >= min_rungs:
        targets = np.linspace(0, cum[-1], min_rungs) if cum[-1] > 0 else np.linspace(0, len(body) - 1, min_rungs)
        for t in targets:
            chosen.add(int(np.argmin(np.abs(cum - t))) if cum[-1] > 0 else int(round(t)))
    idx = sorted(chosen)
    if len(idx) > max_rungs:
        keep = np.linspace(0, len(idx) - 1, max_rungs).round().astype(int)
        idx = [idx[k] for k in sorted(set(keep.tolist()))]
    rungs = [body[i].id for i in idx]
    chain_ids = {c.id for c in cells}
    if archive is not None and schema is not None and schema.place_fields:
        rungs = _fill_gaps_from_archive(rungs, cells[-1], archive, schema, max_gap_units)
    if len(rungs) > max_rungs:
        # filled rungs come from other branches of the archive and can sit in another phase of the game
        # (before a dialog, another state of a boss); the goal's own chain cells are the trustworthy starts,
        # so thinning removes filled rungs first and chain rungs only if it must
        rungs = _thin_by_smallest_gap(rungs, cells[-1], max_rungs, archive, schema, protected=chain_ids)
    if schema is not None and schema.place_fields and len(rungs) >= 1:
        # the easiest rung is a SET of the goal's own chain cells near the goal: varied positions and moments
        # around the objective (in front of a boss, behind it, mid-turn), so that whatever made the babble succeed
        # is among the starts. The practice samples one per episode.
        goal = cells[-1]
        # chain cells near the goal, but only the LAST few in chain order: earlier passes through the same place can
        # be in another phase of the game (before a dialog that the chain later triggered); recency is the proxy
        near_all = [c.id for c in cells[:-1] if schema.has_place(c.measure)
                    and schema.dist(c.measure, goal.measure) <= final_radius and not _past_objective(c, goal, schema)]
        near = near_all[-final_recent:] if len(near_all) > final_recent else near_all
        if archive is not None:
            # any archived start near the goal that has a recorded route to a state satisfying the goal is a
            # start worth practising from: its route is a self-demonstration
            for c in archive.cells_in_level(goal.level):
                if c.id in near or c.id == goal.id or not schema.has_place(c.measure):
                    continue
                if schema.dist(c.measure, goal.measure) > final_radius or _past_objective(c, goal, schema):
                    continue
                try:
                    if archive.demo_route(c.id, goal.id, schema)[0]:
                        near.append(c.id)
                except Exception:  # noqa: BLE001
                    continue
        if len(near) >= 2:
            drop = set(near) | set(near_all)          # earlier same-place chain cells are not separate rungs either
            rungs = [r for r in rungs if r not in drop] + [sorted(set(near))]
    return rungs


def _thin_by_smallest_gap(rungs: list[int], goal, max_rungs: int, archive, schema, protected=frozenset()) -> list[int]:
    """Drop rungs where they are densest until max_rungs remain, keeping both
    ends: even thinning would reopen exactly the long stretches the archive
    fill closed. Without positions, fall back to even thinning."""
    def pos(cid):
        c = archive.by_id.get(cid) if archive is not None else None
        if c is None or schema is None or not schema.place_fields or not schema.has_place(c.measure):
            return None
        return np.array(schema.pos(c.measure), dtype=float)
    pts = [pos(r) for r in rungs] + [np.array(schema.pos(goal.measure), dtype=float)
                                     if schema is not None and schema.place_fields and schema.has_place(goal.measure) else None]
    if any(q is None for q in pts):
        keep = sorted(set(np.linspace(0, len(rungs) - 1, max_rungs).round().astype(int).tolist()))
        return [rungs[i] for i in keep]
    idx = list(range(len(rungs)))          # candidates; the goal (last point) is fixed and never a rung
    goal_p = pts[-1]
    # chain cells near the goal are the starts that matter most and are in the goal's own phase of the game:
    # never thinned. Everything else (filled rungs, far chain rungs) competes by the gap its removal would open.
    undroppable = {i for i in idx if rungs[i] in protected and float(np.linalg.norm(pts[i] - goal_p)) <= 1500.0}
    while len(idx) > max_rungs:
        best, best_cost = None, None
        for k in range(1, len(idx) - 1):   # never drop rung 0 (the hardest start) nor the last rung (nearest the goal)
            if idx[k] in undroppable:
                continue
            prev_p = pts[idx[k - 1]]
            next_p = pts[idx[k + 1]]
            cost = float(np.linalg.norm(next_p - prev_p))   # the gap created by dropping idx[k]
            if best_cost is None or cost < best_cost:
                best, best_cost = k, cost
        if best is None:
            break
        idx.pop(best)
    # a filled rung trailing a chain rung that is nearly as close to the goal is dropped: the chain cell is the
    # trustworthy start (same branch, same phase)
    while len(idx) >= 2 and rungs[idx[-1]] not in protected:
        d_last = float(np.linalg.norm(pts[idx[-1]] - goal_p))
        chain_kept = [i for i in idx if rungs[i] in protected]
        if chain_kept and float(np.linalg.norm(pts[chain_kept[-1]] - goal_p)) <= 1.6 * d_last:
            idx.pop()
        else:
            break
    return [rungs[i] for i in idx]


def _past_objective(cell, goal, schema) -> bool:
    """True when the cell already satisfies every progress counter the goal raised
    above the root's zero (e.g. it is holding the boss the goal is about):
    starting there is not practice."""
    if schema is None or not schema.progress_fields:
        return False
    raised = [f for f in schema.progress_fields if float(goal.measure.get(f, 0) or 0) > 0]
    if not raised:
        return False
    return all(float(cell.measure.get(f, 0) or 0) >= float(goal.measure.get(f, 0) or 0) for f in raised)


def _fill_gaps_from_archive(rungs: list[int], goal, archive, schema, max_gap_units: float,
                            corridor: float = 350.0, spacing: float = 450.0) -> list[int]:
    """The chain is one babble path; when two consecutive rungs are far apart (a
    fall, a throw, a long run), the archive usually holds other cells along that
    stretch. Insert those that lie in a corridor around the straight segment,
    spaced along it, so the reverse curriculum has a rung there."""
    seq = [archive.by_id[r] for r in rungs if r in archive.by_id] + [goal]
    out: list[int] = []
    for a, b in zip(seq[:-1], seq[1:]):
        out.append(a.id)
        if a.level != b.level or not (schema.has_place(a.measure) and schema.has_place(b.measure)):
            continue
        pa = np.array(schema.pos(a.measure), dtype=float)
        pb = np.array(schema.pos(b.measure), dtype=float)
        seg = pb - pa
        length = float(np.linalg.norm(seg))
        final = b is goal
        if length <= (2 * 150.0 if final else max_gap_units):
            continue
        u = seg / length
        sp = 150.0 if final else spacing          # the last approach gets dense rungs: the easiest starts matter most
        cands = []
        for c in archive.cells_in_level(a.level):
            if c.id in (a.id, b.id) or not schema.has_place(c.measure) or _past_objective(c, goal, schema):
                continue
            pc = np.array(schema.pos(c.measure), dtype=float) - pa
            t = float(pc @ u)
            if t <= sp * 0.5 or t >= length - sp * 0.5:
                continue
            off = float(np.linalg.norm(pc - t * u))
            if off <= corridor:
                cands.append((t, off, c.id))
        cands.sort()
        last_t = 0.0
        for t, off, cid in cands:
            if t - last_t >= sp:
                out.append(cid)
                last_t = t
    return out


class _Env:
    def __init__(self) -> None:
        self.stage = 0
        self.step = 0
        self.ret = 0.0
        self.prev: dict | None = None
        self.stable: dict | None = None    # last measure spatially continuous with its predecessor
        self.start: dict | None = None
        self.ctx: dict = {}
        self.prev_frame: np.ndarray | None = None
        self.prev_action = None
        self.first = True
        self.ring: list[np.ndarray] = []
    approaching: bool = False
    approach_steps: int = 0
    demo: list | None = None        # a replayed self-demonstration in progress
    demo_i: int = 0
    demo_episode: bool = False
    start_cell: int | None = None
    taken: list = field(default_factory=list)   # actions executed this episode (a success becomes a route)
    babble: bool = False            # this episode is driven by coherent babble (off-policy; a success becomes a route)



def stalled_minutes(practice_dir: str | Path, *, max_rate: float = 0.2, since: float | None = None) -> tuple[float, int | None, float]:
    """How long a practice has sat on its current rung without learning it,
    from its persisted curve (practice.jsonl, appended across runs; ``t`` is
    per run). Returns (minutes at the current rung with that rung's success
    rate never above max_rate, rung, best rate seen there). A flat rung is
    the coach's cue to park the skill and change the ladder, the program, or
    the objective - the curve is the evidence, not the number of check-ins."""
    path = Path(practice_dir) / "practice.jsonl"
    if not path.exists():
        return 0.0, None, 0.0
    pts = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            pts.append(json.loads(line))
        except Exception:  # noqa: BLE001
            continue
    if since is not None:
        pts = [q for q in pts if float(q.get("wall", 0.0) or 0.0) >= float(since)]   # a rebuilt ladder starts a new count
    if not pts:
        return 0.0, None, 0.0
    stage = pts[-1].get("cur_stage")
    seconds = 0.0
    best = 0.0
    prev_t = None
    for q in reversed(pts):
        if q.get("cur_stage") != stage:
            break
        r = (q.get("stage_rates") or {}).get(str(stage))
        if r is None:
            r = (q.get("stage_rates") or {}).get(stage)
        if r is not None:
            best = max(best, float(r))
        if best > max_rate:
            return 0.0, stage, best
        t_q = float(q.get("t", 0.0))
        if prev_t is not None:
            seconds += (prev_t - t_q) if prev_t >= t_q else prev_t   # a run boundary: count the later run's time
        prev_t = t_q
    if prev_t is not None:
        seconds += prev_t
    return seconds / 60.0, stage, best


class Practice:
    def __init__(self, fleet, archive: Archive, body: Body, spec: PracticeSpec, out_dir: str | Path,
                 device, *, log=print, ppo: PPO | None = None) -> None:
        self.fleet = fleet
        self.archive = archive
        self.body = body
        self.spec = spec
        self.out = Path(out_dir)
        (self.out / "clips").mkdir(parents=True, exist_ok=True)
        self.device = device
        self.log = log
        self.space = fleet.spec.actions
        self.schema = fleet.spec.measure
        self.programs = Programs(spec.program, self.schema)
        cfg = PPOConfig(**spec.ppo) if spec.ppo else PPOConfig()
        self.cfg = cfg
        self.ppo = ppo or PPO(body, cfg, device)
        N = fleet.n
        self.N = N
        obs_ch = 3 * spec.frame_stack
        self.rollouts = [Rollout(cfg.rollout_len, N, body.percept_shape, body.gru_dim, device,
                                 n_heads=self.space.n_heads, onehot_dim=self.space.onehot_dim,
                                 percept_dtype=body.percept_dtype) for _ in range(2)]
        self.ro_idx = 0
        self.norm = ReturnNormalizer(N, cfg.gamma)
        self.envs = [_Env() for _ in range(N)]
        self.actor = copy.deepcopy(body).eval()
        self.h = body.initial_state(N, device)
        H, W = body.obs_hw
        pin = device.type == "cuda"
        self._obs_host = torch.empty((N, H, W, obs_ch), dtype=torch.uint8, pin_memory=pin)
        self._meta_host = torch.empty((N, self.space.n_heads + 1), dtype=torch.int64, pin_memory=pin)
        self._out_host = torch.empty((2, N), dtype=torch.float32, pin_memory=pin)
        self._learner = ThreadPoolExecutor(max_workers=1)
        self._pending: Future | None = None
        self._weights_lock = threading.Lock()
        self.rng = np.random.default_rng(int(time.time()) % 100000)
        self.n_stages = len(spec.ladder)
        self.cur_stage = self.n_stages - 1 if spec.curriculum == "reverse" else 0
        self.stage_hist: dict[int, deque] = {s: deque(maxlen=spec.window) for s in range(self.n_stages)}
        self.stage_episodes: dict[int, int] = {s: 0 for s in range(self.n_stages)}
        self.stage_successes: dict = collections.defaultdict(int)
        self.boosted = False           # exploration boost: raised uniform mixture while the current rung yields nothing
        from agent.explore import Babble
        self.babbler = Babble(N, self.rng, self.space)   # coherent random walks, the way discovery moves
        self.babble_episodes = 0
        self.babble_successes = 0
        self._demo_cache: dict = {}    # rung cell id -> (route, target cell) or (None, None)
        self._counts_path = self.out / "rung_counts.json"  # episodes/successes per rung, so a relaunch does not restart the boost
        try:
            if self._counts_path.exists():
                saved = json.loads(self._counts_path.read_text())
                if saved.get("ladder") == json.dumps(spec.ladder):
                    for k, n in saved.get("episodes", {}).items():
                        self.stage_episodes[int(k)] = int(n)
                    for k, n in saved.get("successes", {}).items():
                        self.stage_successes[int(k)] = int(n)
        except Exception:  # noqa: BLE001
            pass
        self._routes_path = self.out / "routes.json"      # successes recorded by practice itself, per start cell
        try:
            if self._routes_path.exists():
                for k, route in json.loads(self._routes_path.read_text()).items():
                    self._demo_cache[int(k)] = (route, None)
        except Exception:  # noqa: BLE001
            pass
        self.demo_episodes = 0
        self.demo_successes = 0
        self.best_rate: dict[int, float] = {s: 0.0 for s in range(self.n_stages)}
        self.decisions = 0
        self.episodes = 0
        self.successes = 0
        self.clip_times: dict[str, float] = {}
        self.clips: list[str] = []
        self.curve: list[dict] = []
        self.complete = False
        self.on_success = None      # optional callable(i, measure) - e.g. mint handover states
        self.approach = None        # tier C2: an approach provider (see approach.py) when spec.starts == 'approach'
        SC = self.schema.scene_field
        goal = archive.by_id.get(spec.goal_cell) if spec.goal_cell is not None else None
        self.goal_measure = dict(goal.measure) if goal else None
        first_rung = spec.ladder[0] if spec.ladder else None
        if isinstance(first_rung, (list, tuple)):
            first_rung = first_rung[0]
        chain = archive.chain(goal) if goal else [archive.by_id[int(c if not isinstance(c, (list, tuple)) else c[0])] for c in spec.ladder]
        if goal and first_rung is not None and int(first_rung) not in {c.id for c in chain}:
            # the ladder starts off this chain (a handover from another skill):
            # prepend the start cell and keep only the chain from its scene onward
            start = archive.by_id[int(first_rung)]
            k = next((j for j, c in enumerate(chain) if c.level == start.level), 0)
            chain = [start] + chain[k:]
        self.chain_measures: list[dict] = []
        # transition points learned from scene changes the body triggers (any
        # forward change along the chain's scene order): the last continuous
        # measure in the old scene
        self.entry_samples: dict[int, list[tuple]] = {}
        self.entry_learned: dict[int, dict] = {}
        prev_level: int | None = None
        for c in chain:
            rich = c.rich if isinstance(c.rich, dict) else {}
            entry = rich.get("entry_from")
            if entry:
                e = dict(entry)
                e["entry_point"] = True
                if rich.get("entry_from_learned_n") is not None:
                    e["learned"] = True
                    e["n"] = 0
                    self.entry_learned[int(e[SC])] = e
                self.chain_measures.append(e)
            elif prev_level is not None and c.level != prev_level:
                known = archive.transition_point(prev_level, c.level)
                if known is not None:
                    e = {"valid": True, "area": 1, "stars": 0, "dead": False, "paused": False,
                         "entry_point": True, "learned": True, "n": 0}
                    e.update({k: v for k, v in known.items() if k not in ("n", "spread")})
                    self.entry_learned[prev_level] = e
                    self.chain_measures.append(e)
            self.chain_measures.append(dict(c.measure))
            prev_level = c.level
        self.level_order: list[int] = []
        for c in chain:
            if not self.level_order or self.level_order[-1] != c.level:
                self.level_order.append(c.level)
        self._log_f = open(self.out / "practice.jsonl", "a", encoding="utf-8")
        self._ep_f = open(self.out / "episodes.jsonl", "a", encoding="utf-8")

    # -- curriculum ----------------------------------------------------
    def _pick_stage(self) -> int:
        s = self.spec.curriculum
        if s == "fixed" or self.n_stages == 1:
            return 0
        if s == "uniform":
            return int(self.rng.integers(0, self.n_stages))
        u = self.rng.random()
        cur = self.cur_stage
        easier = list(range(cur + 1, self.n_stages))
        worst = max((self._regression(s) for s in easier), default=0.0)
        easier_share = min(0.6, 0.3 + 0.5 * worst) if easier else 0.0
        harder_share = 0.15 if cur > 0 else 0.0
        if u < 1.0 - easier_share - harder_share:
            return cur
        if u < 1.0 - harder_share and easier:
            w = np.array([0.2 + self._regression(s) for s in easier])
            return int(self.rng.choice(easier, p=w / w.sum()))
        return max(0, cur - 1)

    def _rate(self, s: int) -> float | None:
        h = self.stage_hist[s]
        return float(np.mean(h)) if len(h) else None

    def _regression(self, s: int) -> float:
        r = self._rate(s)
        return 0.0 if r is None else max(0.0, self.best_rate[s] - r)

    def regressions(self, threshold: float = 0.3) -> dict[int, tuple[float, float]]:
        out = {}
        for s in range(self.n_stages):
            r = self._rate(s)
            if r is not None and self.best_rate[s] - r > threshold:
                out[s] = (round(self.best_rate[s], 2), round(r, 2))
        return out

    BOOST_AFTER = 200          # episodes at a rung with no success before the uniform mixture is raised
    BOOST_UNIMIX = 0.10
    BOOST_UNTIL = 3            # successes at the rung before the mixture drops back (one is too few to learn from)
    BOOST_UNIMIX_HIGH = 0.25   # after 4x BOOST_AFTER episodes still without successes
    BOOST_UNIMIX_MAX = 0.60    # after 8x: nearly babble, with every success kept as a route

    def _exploration_boost(self) -> float:
        """Go-Explore found the goal by babble; when the trained policy's own
        distribution never reaches it from a rung, mix in more uniform action
        (10% instead of 1%) until the first success there, then drop back. The
        mixture is part of the behaviour policy, so PPO's ratio stays exact."""
        cur = self.cur_stage
        eps, succ = self.stage_episodes.get(cur, 0), self.stage_successes.get(cur, 0)
        want = 0.01
        if eps >= self.BOOST_AFTER and succ < self.BOOST_UNTIL:
            # escalate toward babble while nothing works: babble is what found the objective in the first place,
            # and the first success is kept as a route and imitated
            want = self.BOOST_UNIMIX
            if eps >= 4 * self.BOOST_AFTER:
                want = self.BOOST_UNIMIX_HIGH
            if eps >= 8 * self.BOOST_AFTER:
                want = self.BOOST_UNIMIX_MAX
        if want != self.actor.unimix:
            self.actor.unimix = want
            self.body.unimix = want
            self.boosted = want > 0.01
            self.log(f"practice[{self.spec.name}]: exploration boost {'ON' if self.boosted else 'off'} at rung {cur} "
                     f"(uniform mixture {want:.2f}; {self.stage_episodes.get(cur, 0)} episodes, "
                     f"{self.stage_successes.get(cur, 0)} successes there)")
        return self.actor.unimix

    def _maybe_promote(self) -> None:
        hist = self.stage_hist[self.cur_stage]
        if len(hist) >= self.spec.window:
            self.best_rate[self.cur_stage] = max(self.best_rate[self.cur_stage], float(np.mean(hist)))
        if self.spec.curriculum != "reverse":
            return
        cleared = len(hist) >= self.spec.window and np.mean(hist) >= self.spec.promote_at
        harder = self.stage_hist.get(self.cur_stage - 1) if self.cur_stage > 0 else None
        skip = harder is not None and len(harder) >= self.spec.window and np.mean(harder) >= self.spec.promote_at
        if cleared or skip:
            if self.cur_stage == 0:
                self.complete = True
            else:
                self.cur_stage -= 1
                self.log(f"practice[{self.spec.name}]: promoted to stage {self.cur_stage} "
                         f"(rung {self._rung_label(self.cur_stage)})" + (" via the harder rung's probes" if skip and not cleared else ""))
                if skip and not cleared:
                    self.best_rate[self.cur_stage + 1] = max(self.best_rate[self.cur_stage + 1], float(np.mean(hist)) if len(hist) else 0.0)

    def _rung_label(self, stage: int) -> str:
        entry = self.spec.ladder[int(stage)]
        return f"{len(entry)} handover states" if isinstance(entry, (list, tuple)) else f"cell {entry}"

    def _rung_cell(self, stage: int):
        entry = self.spec.ladder[int(stage)]
        if isinstance(entry, (list, tuple)):
            entry = entry[int(self.rng.integers(0, len(entry)))]
        return self.archive.by_id[int(entry)]

    def _horizon(self, stage: int) -> int:
        base = int(self.spec.horizon)
        rungs_to_go = max(0, self.n_stages - 1 - int(stage))
        return int(min(3 * base, base + 60 * rungs_to_go))

    def _forward(self, from_level, to_level) -> bool:
        lo = self.level_order
        try:
            return lo.index(int(to_level)) > lo.index(int(from_level))
        except ValueError:
            return False

    # -- episodes ------------------------------------------------------
    def _reset_env(self, i: int, stage: int | None = None) -> None:
        e = self.envs[i]
        e.stage = self._pick_stage() if stage is None else int(stage)
        if self.spec.starts == "approach" and self.approach is not None:
            self.approach.begin(i)                 # the game's restart; learned skills play us to the start
            e.approaching = True
            e.approach_steps = 0
        else:
            cell = self._rung_cell(e.stage)
            self.fleet.load(i, self.archive.blob(cell))
            e.start_cell = int(cell.id)
            self._maybe_arm_demo(e, cell)
            e.babble = False
            if e.demo is None and self.actor.unimix >= self.BOOST_UNIMIX_MAX and self.rng.random() < 0.5:
                e.babble = True                # the policy cannot find it: babble from here, keep what works
                self.babbler.reset(i)
                self.babble_episodes += 1
        frame, m = self.fleet.current(i)
        e.step = 0
        e.ret = 0.0
        e.prev = dict(m)
        e.stable = dict(m)
        e.start = dict(m)
        e.ctx = {"step": 0, "start": e.start, "goal": self.goal_measure, "chain": self.chain_measures,
                 "state": {}, "rich": None, "frame_change": 0.0}
        e.prev_frame = frame
        e.prev_action = self.space.neutral()
        e.first = True
        e.ring = [frame]
        e.taken = []

    def _demo_for(self, cell_id: int):
        """A replayable route from this rung cell to a state satisfying the goal, if the archive recorded one."""
        if cell_id not in self._demo_cache:
            try:
                route, target = self.archive.demo_route(cell_id, self.spec.goal_cell, self.schema)
            except Exception:  # noqa: BLE001
                route, target = None, None
            self._demo_cache[cell_id] = (route, target)
            if route is not None:
                self.log(f"practice[{self.spec.name}]: self-demonstration available from cell {cell_id}: {len(route)} decisions to cell {target.id}")
        return self._demo_cache[cell_id][0]

    def _maybe_arm_demo(self, e, cell) -> None:
        """Decide whether this episode replays the recorded route from its start cell."""
        e.demo, e.demo_i, e.demo_episode = None, 0, False
        if cell is None or self.spec.demo_prob <= 0:
            return
        few = self.stage_successes.get(e.stage, 0) < self.BOOST_UNTIL
        prob = float(self.spec.demo_prob) if few else 0.02
        if self.rng.random() >= prob:
            return
        route = self._demo_for(int(cell.id))
        if route:
            e.demo, e.demo_i, e.demo_episode = list(route), 0, True
            self.demo_episodes += 1

    def _begin_episode(self, i: int, frame: np.ndarray, m: dict) -> None:
        """Start an episode here (after an approach arrived)."""
        e = self.envs[i]
        e.approaching = False
        e.step = 0
        e.ret = 0.0
        e.prev = dict(m)
        e.stable = None
        e.start = dict(m)
        e.ctx = {"step": 0, "start": e.start, "goal": self.goal_measure, "chain": self.chain_measures,
                 "state": {}, "rich": None, "frame_change": 0.0}
        e.prev_frame = frame
        e.prev_action = self.space.neutral()
        e.first = True
        e.ring = [frame]
        e.taken = []

    def _obs_batch(self, frames: np.ndarray) -> torch.Tensor:
        prev = np.stack([e.prev_frame if e.prev_frame is not None else frames[i] for i, e in enumerate(self.envs)])
        host = self._obs_host
        c = frames.shape[-1]
        host[..., :c].copy_(torch.from_numpy(prev))
        host[..., c:].copy_(torch.from_numpy(frames))
        return host.to(self.device, non_blocking=True)

    def _meta_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        nh = self.space.n_heads
        meta_np = np.empty((self.N, nh + 1), dtype=np.int64)
        for i, e in enumerate(self.envs):
            meta_np[i, :nh] = e.prev_action
            meta_np[i, nh] = 1 if e.first else 0
        self._meta_host.copy_(torch.from_numpy(meta_np))
        dev = self._meta_host.to(self.device, non_blocking=True)
        if not hasattr(self, "_head_offsets"):
            self._head_offsets = torch.as_tensor(list(self.space.offsets), device=self.device)
        idx = dev[:, :nh] + self._head_offsets
        onehot = torch.zeros((self.N, self.space.onehot_dim), device=self.device)
        onehot.scatter_(1, idx, 1.0)
        return onehot, dev[:, nh].float()

    def _note_transition(self, before: dict, after: dict) -> None:
        """A forward scene change: remember where it was triggered and keep
        the chain's entry point for that scene at the running mean, so shaping
        points at the real door even when discovery did not record it."""
        SC = self.schema.scene_field
        lvl = int(before[SC])
        if lvl == int(after[SC]):
            return
        samples = self.entry_samples.setdefault(lvl, [])
        vec = tuple(float(v) for v in self.schema.pos(before)) if self.schema.has_place(before) \
            else (float(before.get(self.schema.place_code_field, -1)),)
        samples.append(vec)
        if len(samples) > 40:
            del samples[:-40]
        self.archive.note_transition(lvl, int(after[SC]), before)
        if any(m.get("entry_point") and not m.get("learned") and int(m[SC]) == lvl for m in self.chain_measures):
            return
        xs = np.array(samples)
        mean = xs.mean(axis=0)
        self.entry_spread = float(np.sqrt(((xs - mean) ** 2).sum(axis=1).mean())) if len(xs) > 1 else 0.0
        entry = self.entry_learned.get(lvl)
        if entry is None:
            entry = dict(before)
            entry["entry_point"] = True
            entry["learned"] = True
            idx = next((k for k, m in enumerate(self.chain_measures) if int(m[SC]) != lvl
                        and k > 0 and int(self.chain_measures[k - 1][SC]) == lvl), len(self.chain_measures))
            self.chain_measures.insert(idx, entry)
            self.entry_learned[lvl] = entry
            self.log(f"practice[{self.spec.name}]: learned transition point out of scene {lvl} at ("
                     + ",".join(f"{v:.0f}" for v in mean) + ")")
        if self.schema.place_fields and len(mean) == len(self.schema.place_fields):
            for f, v in zip(self.schema.place_fields, mean):
                entry[f] = float(v)
        else:
            entry[self.schema.place_code_field] = int(round(float(mean[0])))
        entry["n"] = len(samples)

    def _end_episode(self, i: int, success: bool, reason: str) -> None:
        e = self.envs[i]
        self.episodes += 1
        self.successes += int(success)
        self.stage_hist[e.stage].append(1.0 if success else 0.0)
        self.stage_episodes[e.stage] += 1
        self.stage_successes[e.stage] += int(success)
        if success and e.start_cell is not None and e.taken and not e.demo_episode:
            have = self._demo_cache.get(e.start_cell, (None, None))[0]
            if not have or len(e.taken) < len(have):
                self._demo_cache[e.start_cell] = (list(e.taken), None)
                self.log(f"practice[{self.spec.name}]: success from cell {e.start_cell} recorded as a route ({len(e.taken)} decisions)")
                try:
                    self._routes_path.write_text(json.dumps({str(k): r for k, (r, _) in self._demo_cache.items() if r}))
                except Exception:  # noqa: BLE001
                    pass
        if e.babble:
            self.babble_successes += int(success)
            e.babble = False
        if e.demo_episode:
            self.demo_successes += int(success)
            e.demo_episode = False
            e.demo = None
        if e.stage != self.cur_stage and len(self.stage_hist[e.stage]) >= self.spec.window:
            self.best_rate[e.stage] = max(self.best_rate[e.stage], float(np.mean(self.stage_hist[e.stage])))
        self._ep_f.write(json.dumps({"t": time.time(), "stage": e.stage, "success": success, "steps": e.step,
                                     "ret": round(e.ret, 3), "reason": reason, "decisions": self.decisions}) + "\n")
        self._save_clip(i, "success" if success else reason)
        if e.stage == self.cur_stage:
            self._maybe_promote()

    def _save_clip(self, i: int, kind: str) -> None:
        e = self.envs[i]
        key = f"{kind}_s{e.stage}"
        now = time.time()
        if now - self.clip_times.get(key, 0.0) < 45.0 or len(e.ring) < 2:
            return
        self.clip_times[key] = now
        from PIL import Image
        idx = np.linspace(0, len(e.ring) - 1, min(8, len(e.ring))).round().astype(int)
        sheet = np.concatenate([e.ring[j] for j in idx], axis=1)
        p = self.out / "clips" / f"{key}_{int(now) % 100000}.png"
        Image.fromarray(sheet).save(p)
        self.clips.append(str(p))
        self.clips = self.clips[-24:]

    # -- learner hand-off ---------------------------------------------
    def _sync_actor(self) -> None:
        with self._weights_lock:
            self.actor.load_state_dict(self.body.state_dict())

    def _finish_pending(self, t_start: float, last_log: float) -> float:
        if self._pending is None:
            return last_log
        stats = self._pending.result()
        self._pending = None
        self._sync_actor()
        point = self._log_point(stats, t_start)
        if self.ppo.updates % 25 == 0:
            self.save_checkpoint()
        if time.time() - last_log > 20.0:
            last_log = time.time()
            self.log(f"practice[{self.spec.name}]: " + self._fmt(point))
        return last_log

    def _train(self, ro: Rollout, last_value: torch.Tensor) -> dict:
        with self._weights_lock:
            self.body.train()
            stats = self.ppo.update(ro, last_value)
            self.body.eval()
        return stats

    # -- main loop -----------------------------------------------------
    def run(self, *, max_decisions: int | None = None, max_seconds: float | None = None,
            learn: bool = True, fixed_stage: int | None = None, max_episodes: int | None = None) -> dict:
        spec = self.spec
        N = self.N
        SC = self.schema.scene_field
        t_start = time.time()
        start_decisions, start_episodes, start_succ = self.decisions, self.episodes, self.successes
        budget = spec.budget_decisions if max_decisions is None else max_decisions
        self._sync_actor()
        for i in range(N):
            self._reset_env(i, fixed_stage)
        frames = np.stack([e.prev_frame for e in self.envs])
        ro = self.rollouts[self.ro_idx]
        ro.reset(self.h, unimix=self._exploration_boost())
        last_log = time.time()
        skill = torch.full((N,), spec.skill_id, dtype=torch.long, device=self.device)
        while True:
            if self.decisions - start_decisions >= budget:
                break
            if max_seconds is not None and time.time() - t_start >= max_seconds:
                break
            if max_episodes is not None and self.episodes - start_episodes >= max_episodes:
                break
            if learn and self.complete:
                break
            # -- act
            obs = self.actor.perceive(self._obs_batch(frames))      # frames, or frozen features
            prev_oh, first = self._meta_batch()
            self.h = self.h * (1.0 - first)[None, :, None]
            actions, logp, value, self.h = self.actor.act(obs, prev_oh, skill, self.h)
            acts_np = actions.cpu().numpy()
            valid = None
            demo = None
            overridden = False
            if self.approach is not None:
                valid = np.ones(N, dtype=np.float32)
                for i, e in enumerate(self.envs):
                    if e.approaching:
                        a, arrived = self.approach.act(i, frames[i], e.prev_frame, e.prev)
                        if a is not None:
                            acts_np[i] = a
                        valid[i] = 0.0
                        e.approach_steps += 1
                        overridden = True
            babble_acts = self.babbler.draw() if any(e.babble for e in self.envs) else None
            for i, e in enumerate(self.envs):
                if e.babble and e.demo is None:
                    if valid is None:
                        valid = np.ones(N, dtype=np.float32)
                    acts_np[i] = np.asarray(babble_acts[i], dtype=np.int64)
                    valid[i] = 0.0
                    overridden = True
            for i, e in enumerate(self.envs):
                if e.demo is not None:
                    if valid is None:
                        valid = np.ones(N, dtype=np.float32)
                    if demo is None:
                        demo = np.zeros(N, dtype=np.float32)
                    acts_np[i] = np.asarray(e.demo[e.demo_i], dtype=np.int64)
                    e.demo_i += 1
                    if e.demo_i >= len(e.demo):
                        e.demo = None                      # the policy takes over where the recording ends
                    valid[i] = 0.0
                    demo[i] = 1.0
                    overridden = True
            if overridden:
                actions = torch.as_tensor(acts_np, device=self.device)
            for i, e in enumerate(self.envs):
                if not e.approaching:
                    e.taken.append([int(x) for x in acts_np[i]])
            if learn:
                ro.add(obs, prev_oh, skill, first, actions, logp, value, valid=valid, demo=demo)
            for e in self.envs:
                e.first = False
            # -- step
            res = self.fleet.step(acts_np, spec.frames_per_decision)
            self.decisions += N
            rewards = np.zeros(N)
            dones = np.zeros(N)
            for i in range(N):
                e = self.envs[i]
                m = res.measures[i]
                e.step += 1
                e.ctx["step"] = e.step
                fc = float(np.abs(res.frames[i].astype(np.int16) - frames[i].astype(np.int16)).mean() / 255.0)
                e.ctx["frame_change"] = fc
                if e.approaching:
                    verdict = "restart" if res.restarted[i] else self.approach.after_step(i, m)
                    if verdict == "arrived":
                        self._begin_episode(i, res.frames[i], m)
                    elif verdict == "restart":
                        self.approach.begin(i)
                        e.approach_steps = 0
                        fr, mm = self.fleet.current(i)
                        e.prev_frame, e.prev = fr, dict(mm)
                    else:
                        e.prev = dict(m)
                    rewards[i] = 0.0
                    dones[i] = 0.0
                    continue
                if res.restarted[i]:
                    r, done, reason = 0.0, True, "restart"
                else:
                    try:
                        r = float(self.programs.reward(e.prev, m, e.ctx))
                        succ = bool(self.programs.success(e.prev, m, e.ctx))
                        fail = (not succ) and bool(self.programs.failure(e.prev, m, e.ctx))
                    except Exception as ex:  # noqa: BLE001
                        self.log(f"practice[{spec.name}]: program error: {type(ex).__name__}: {ex}")
                        r, succ, fail = 0.0, False, True
                    if not np.isfinite(r):
                        r = 0.0
                    done, reason = False, ""
                    if e.stable is not None and int(m[SC]) != int(e.prev[SC]) \
                            and int(e.stable[SC]) == int(e.prev[SC]) and self._forward(e.stable[SC], m[SC]):
                        self._note_transition(e.stable, m)
                    if succ:
                        r += spec.success_bonus
                        done, reason = True, "success"
                        if self.on_success is not None:
                            try:
                                self.on_success(i, m)
                            except Exception as ex:  # noqa: BLE001
                                self.log(f"practice[{spec.name}]: on_success hook failed: {ex}")
                    elif fail:
                        r -= float(spec.failure_penalty)
                        done, reason = True, "failure"
                    elif e.step >= self._horizon(e.stage):
                        done, reason = True, "timeout"
                e.ret += r
                rewards[i] = r
                dones[i] = 1.0 if done else 0.0
                if e.prev is not None and int(m[SC]) == int(e.prev[SC]) and self.schema.dist(e.prev, m) < 400.0:
                    e.stable = m
                e.prev = m
                e.prev_action = acts_np[i]
                e.ring.append(res.frames[i])
                if len(e.ring) > 400:
                    e.ring = e.ring[::2]
                if done:
                    self._end_episode(i, reason == "success", reason)
            if learn:
                scaled = self.norm(rewards, dones) if self.cfg.norm_returns else rewards
                self._out_host[0].copy_(torch.from_numpy(np.asarray(scaled, dtype=np.float32)))
                self._out_host[1].copy_(torch.from_numpy(np.asarray(dones, dtype=np.float32)))
                out_dev = self._out_host.to(self.device, non_blocking=True)
                ro.set_outcome(out_dev[0], out_dev[1])
            # -- new frames / resets
            new_frames = res.frames.copy()
            for i in range(N):
                e = self.envs[i]
                if dones[i]:
                    self._reset_env(i, fixed_stage)
                    new_frames[i] = e.prev_frame
                else:
                    e.prev_frame = frames[i]
            frames = new_frames
            # -- learn (asynchronously)
            if learn and ro.full:
                obs = self._obs_batch(frames).clone()
                prev_oh, first = self._meta_batch()
                with torch.no_grad():
                    h_next = self.h * (1.0 - first)[None, :, None]
                    _, _, last_value, _ = self.actor.act(obs, prev_oh, skill, h_next)
                last_log = self._finish_pending(t_start, last_log)
                self._pending = self._learner.submit(self._train, ro, last_value.clone())
                self.ro_idx ^= 1
                ro = self.rollouts[self.ro_idx]
                ro.reset(self.h, unimix=self._exploration_boost())
        if learn:
            last_log = self._finish_pending(t_start, last_log)
        elapsed = time.time() - t_start
        if learn:
            self.save_checkpoint()
            self.persist_entry_points()
        return self.report(elapsed, self.decisions - start_decisions, self.episodes - start_episodes,
                           self.successes - start_succ)

    # -- reporting -----------------------------------------------------
    def _stage_rates(self) -> dict:
        return {s: (round(float(np.mean(h)), 2) if len(h) else None) for s, h in self.stage_hist.items()}

    def _log_point(self, stats: dict, t_start: float) -> dict:
        point = {"t": round(time.time() - t_start, 1), "wall": round(time.time(), 1), "decisions": self.decisions, "updates": self.ppo.updates,
                 "episodes": self.episodes, "cur_stage": self.cur_stage, "stage_rates": self._stage_rates(),
                 "ent": round(stats["ent"], 3), "kl": round(stats["kl"], 4), "vf": round(stats["vf"], 3),
                 "pg": round(stats["pg"], 4), "clipfrac": round(stats["clipfrac"], 3),
                 "ent_coef": round(stats.get("ent_coef", 0.0), 4)}
        self.curve.append(point)
        self._log_f.write(json.dumps(point) + "\n")
        self._log_f.flush()
        return point

    def _fmt(self, p: dict) -> str:
        return (f"{p['decisions']} dec, {p['updates']} upd, {p['episodes']} eps, stage {p['cur_stage']}/{self.n_stages - 1}, "
                f"rates {p['stage_rates']}, ent {p['ent']}, kl {p['kl']}")

    def report(self, elapsed: float, decisions: int, episodes: int, successes: int) -> dict:
        return {
            "name": self.spec.name, "elapsed_s": round(elapsed, 1), "decisions": decisions,
            "decisions_per_s": round(decisions / max(1e-6, elapsed), 1), "episodes": episodes,
            "successes": successes, "success_rate": round(successes / max(1, episodes), 3),
            "cur_stage": self.cur_stage, "n_stages": self.n_stages, "stage_rates": self._stage_rates(),
            "stage_episodes": self.stage_episodes, "complete": self.complete, "updates": self.ppo.updates,
            "best_rates": {s: round(v, 2) for s, v in self.best_rate.items()}, "regressions": self.regressions(),
            "entry_points_learned": {lvl: {k: (round(v) if isinstance(v, float) else v) for k, v in m.items()
                                           if k in self.schema.place_fields or k in (self.schema.place_code_field, "n")}
                                     for lvl, m in self.entry_learned.items()},
            "clips": self.clips[-8:], "curve_tail": self.curve[-6:],
            "demo_episodes": self.demo_episodes, "demo_successes": self.demo_successes,
            "demo_routes": sum(1 for r, _ in self._demo_cache.values() if r),
            "babble_episodes": self.babble_episodes, "babble_successes": self.babble_successes,
        }

    def persist_entry_points(self) -> None:
        if not self.entry_learned or self.spec.goal_cell is None:
            return
        goal = self.archive.by_id.get(self.spec.goal_cell)
        if goal is None:
            return
        for lvl, m in self.entry_learned.items():
            n = int(m.get("n") or 0)
            spread = float(getattr(self, "entry_spread", 0.0))
            if n < 8 or spread > 350.0:
                continue
            rich = dict(goal.rich or {})
            if "entry_from" not in rich or rich.get("entry_from_learned_n") is not None:
                rich["entry_from"] = {k: v for k, v in m.items() if k not in ("entry_point", "learned", "n")}
                rich["entry_from_learned_n"] = n
                rich["entry_from_spread"] = round(spread, 1)
                goal.rich = rich
                self.archive.save()

    def save_checkpoint(self) -> None:
        try:
            self._counts_path.write_text(json.dumps({"ladder": json.dumps(self.spec.ladder),
                                                     "episodes": {str(k): int(n) for k, n in self.stage_episodes.items()},
                                                     "successes": {str(k): int(n) for k, n in self.stage_successes.items()}}))
        except Exception:  # noqa: BLE001
            pass
        with self._weights_lock:
            state = {k: v.detach().cpu().clone() for k, v in self.body.state_dict().items()}
        torch.save({"body": state, "spec": asdict(self.spec), "cur_stage": self.cur_stage, "encoder": self.body.encoder,
                    "updates": self.ppo.updates, "decisions": self.decisions}, self.out / "body.pt")

    def evaluate(self, stage: int, episodes: int, max_seconds: float = 600.0) -> dict:
        rep = self.run(max_seconds=max_seconds, learn=False, fixed_stage=stage, max_episodes=episodes)
        return {"stage": stage, "episodes": rep["episodes"], "success_rate": rep["success_rate"], "clips": rep["clips"]}

    def close(self) -> None:
        if self._pending is not None:
            try:
                self._pending.result()
            except Exception:  # noqa: BLE001
                pass
            self._pending = None
        self._learner.shutdown(wait=True)
        self._log_f.close()
        self._ep_f.close()


__all__ = ["stalled_minutes", "Practice", "PracticeSpec", "ladder_from_chain", "ladder_from_cells"]
