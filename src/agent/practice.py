"""Practice: learn one skill from savestate starts with a coach-written program.

A practice is (ladder of start cells, program, horizon, budget). Reverse
curriculum starts from the rung nearest the goal and walks back toward
the hardest rung as the success rate clears ``promote_at``. Episodes end
on program success (+bonus), program failure, or the horizon. PPO learns
from every episode; the coach reads the curve and the clips.

Acting and learning overlap: the fleet is stepped with an actor copy of
the body while the previous rollout trains on a background thread; the
actor is refreshed after every update (one rollout stale at most).
"""

from __future__ import annotations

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

from agent import actions as A
from agent.archive import Archive
from agent.body import Body
from agent.measure import summarize
from agent.ppo import PPO, PPOConfig, ReturnNormalizer, Rollout
from agent.programs import Programs


@dataclass
class PracticeSpec:
    name: str
    skill_id: int
    program: str
    ladder: list[int]                    # archive cell ids; [0] hardest ... [-1] nearest the goal
    goal_cell: int | None = None
    horizon: int = 300                   # decisions per episode
    frames_per_decision: int = 3
    success_bonus: float = 10.0
    curriculum: str = "reverse"          # reverse | uniform | fixed
    promote_at: float = 0.7
    window: int = 16
    budget_decisions: int = 2_000_000
    frame_stack: int = 2
    notes: str = ""
    ppo: dict = field(default_factory=dict)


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
                      max_gap_steps: int = 80, max_rungs: int = 24) -> list[int]:
    """Rungs from root->goal spaced so that consecutive rungs are never more
    than ``max_gap_units`` apart along the chain, nor more than
    ``max_gap_steps`` babble decisions apart, and a rung sits at every
    scene change. Discovery chains wander: neighbouring cells can be a
    whole rollout apart, so spacing by cell count produced rungs 4,700
    units from the next one. At least ``min_rungs`` (evenly by path
    distance), at most ``max_rungs``. The goal itself is excluded."""
    body = list(cells[:-1]) if len(cells) > 1 else list(cells)
    if len(body) <= 1:
        return [c.id for c in body]
    pos = np.array([[c.measure["x"], c.measure["y"], c.measure["z"]] for c in body])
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
    # the rung nearest the goal is always a rung
    chosen.add(len(body) - 1)
    # guarantee min_rungs by even path-distance spacing
    cum = np.cumsum(seg)
    if len(chosen) < min_rungs and len(body) >= min_rungs:
        targets = np.linspace(0, cum[-1], min_rungs)
        for t in targets:
            chosen.add(int(np.argmin(np.abs(cum - t))))
    idx = sorted(chosen)
    if len(idx) > max_rungs:
        keep = np.linspace(0, len(idx) - 1, max_rungs).round().astype(int)
        idx = [idx[k] for k in sorted(set(keep.tolist()))]
    return [body[i].id for i in idx]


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
        self.prev_action = A.neutral()
        self.first = True
        self.ring: list[np.ndarray] = []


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
        self.programs = Programs(spec.program)
        cfg = PPOConfig(**spec.ppo) if spec.ppo else PPOConfig()
        self.cfg = cfg
        self.ppo = ppo or PPO(body, cfg, device)
        N = fleet.n
        self.N = N
        obs_ch = 3 * spec.frame_stack
        self.rollouts = [Rollout(cfg.rollout_len, N, body.obs_hw, obs_ch, body.gru_dim, device) for _ in range(2)]
        self.ro_idx = 0
        self.norm = ReturnNormalizer(N, cfg.gamma)
        self.envs = [_Env() for _ in range(N)]
        self.actor = copy.deepcopy(body).eval()
        self.h = body.initial_state(N, device)
        H, W = body.obs_hw
        pin = device.type == "cuda"
        self._obs_host = torch.empty((N, H, W, obs_ch), dtype=torch.uint8, pin_memory=pin)
        self._meta_host = torch.empty((N, A.N_HEADS + 1), dtype=torch.int64, pin_memory=pin)  # prev action + first
        self._out_host = torch.empty((2, N), dtype=torch.float32, pin_memory=pin)             # reward, done
        self._prev_frames: np.ndarray | None = None
        self._learner = ThreadPoolExecutor(max_workers=1)
        self._pending: Future | None = None
        self._weights_lock = threading.Lock()
        self.rng = np.random.default_rng(int(time.time()) % 100000)
        self.n_stages = len(spec.ladder)
        self.cur_stage = self.n_stages - 1 if spec.curriculum == "reverse" else 0
        self.stage_hist: dict[int, deque] = {s: deque(maxlen=spec.window) for s in range(self.n_stages)}
        self.stage_episodes: dict[int, int] = {s: 0 for s in range(self.n_stages)}
        self.best_rate: dict[int, float] = {s: 0.0 for s in range(self.n_stages)}
        self.decisions = 0
        self.episodes = 0
        self.successes = 0
        self.clip_times: dict[str, float] = {}
        self.clips: list[str] = []
        self.curve: list[dict] = []
        self.complete = False
        self.on_success = None      # optional callable(i, measure) — e.g. mint handover states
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
        self.chain_measures = []
        # transition points learned from scene changes the body triggers
        # (any forward change along the chain's scene order, not only the
        # final one): the last continuous measure in the old scene
        self.entry_samples: dict[int, list[tuple[float, float, float]]] = {}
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
                    self.entry_learned[int(e["level"])] = e
                self.chain_measures.append(e)
            elif prev_level is not None and c.level != prev_level:
                # no point recorded on this chain: use the world's knowledge of
                # how prev_level -> c.level is entered, if any skill learned it
                known = archive.transition_point(prev_level, c.level)
                if known is not None:
                    e = {"valid": True, "level": prev_level, "area": 1, "stars": 0, "x": known["x"],
                         "y": known["y"], "z": known["z"], "dead": False, "paused": False,
                         "entry_point": True, "learned": True, "n": 0}
                    self.entry_learned[prev_level] = e
                    self.chain_measures.append(e)
            self.chain_measures.append(dict(c.measure))
            prev_level = c.level
        # scene order along the chain, to tell forward transitions from detours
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
        # replay share of easier rungs grows with the worst regression among
        # them: 30% when all is well, up to 60% while a mastered rung is
        # being forgotten, so interference is paid for immediately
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
        """Rungs whose windowed success fell by more than ``threshold`` from their best."""
        out = {}
        for s in range(self.n_stages):
            r = self._rate(s)
            if r is not None and self.best_rate[s] - r > threshold:
                out[s] = (round(self.best_rate[s], 2), round(r, 2))
        return out

    def _maybe_promote(self) -> None:
        hist = self.stage_hist[self.cur_stage]
        if len(hist) >= self.spec.window:
            self.best_rate[self.cur_stage] = max(self.best_rate[self.cur_stage], float(np.mean(hist)))
        if self.spec.curriculum != "reverse":
            return
        cleared = len(hist) >= self.spec.window and np.mean(hist) >= self.spec.promote_at
        # ladders are not always monotone in difficulty (a rung can sit on a
        # detour the discovery babble took): if the next harder rung's probe
        # episodes already clear the bar, the current rung is not the bottleneck
        harder = self.stage_hist.get(self.cur_stage - 1) if self.cur_stage > 0 else None
        skip = harder is not None and len(harder) >= self.spec.window and np.mean(harder) >= self.spec.promote_at
        if cleared or skip:
            if self.cur_stage == 0:
                self.complete = True
            else:
                self.cur_stage -= 1
                self.log(f"practice[{self.spec.name}]: promoted to stage {self.cur_stage} "
                         f"(cell {self.spec.ladder[self.cur_stage]})" + (" via the harder rung's probes" if skip and not cleared else ""))
                if skip and not cleared:
                    # the skipped rung stays in the replay pool; mark its best so
                    # regressions there are still noticed
                    self.best_rate[self.cur_stage + 1] = max(self.best_rate[self.cur_stage + 1], float(np.mean(hist)) if len(hist) else 0.0)

    # -- episodes ------------------------------------------------------
    def _rung_cell(self, stage: int):
        """A rung is one cell id or a list of them (e.g. a previous skill's
        handover states); lists are sampled uniformly."""
        entry = self.spec.ladder[int(stage)]
        if isinstance(entry, (list, tuple)):
            entry = entry[int(self.rng.integers(0, len(entry)))]
        return self.archive.by_id[int(entry)]

    def _reset_env(self, i: int, stage: int | None = None) -> None:
        e = self.envs[i]
        e.stage = self._pick_stage() if stage is None else int(stage)
        cell = self._rung_cell(e.stage)
        self.fleet.load(i, self.archive.blob(cell))
        frame, m = self.fleet.current(i)
        e.step = 0
        e.ret = 0.0
        e.prev = dict(m)
        e.stable = dict(m)
        e.start = dict(m)
        e.ctx = {"step": 0, "start": e.start, "goal": self.goal_measure, "chain": self.chain_measures,
                 "state": {}, "rich": None, "frame_change": 0.0}
        e.prev_frame = frame
        e.prev_action = A.neutral()
        e.first = True
        e.ring = [frame]

    def _obs(self, i: int, frame: np.ndarray) -> np.ndarray:
        e = self.envs[i]
        prev = e.prev_frame if e.prev_frame is not None else frame
        return np.concatenate([prev, frame], axis=-1)

    def _meta_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        """prev-action one-hot (N,36) and first flags (N,) on the device, one copy."""
        meta_np = np.empty((self.N, A.N_HEADS + 1), dtype=np.int64)
        for i, e in enumerate(self.envs):
            meta_np[i, :A.N_HEADS] = e.prev_action
            meta_np[i, A.N_HEADS] = 1 if e.first else 0
        self._meta_host.copy_(torch.from_numpy(meta_np))
        dev = self._meta_host.to(self.device, non_blocking=True)
        if not hasattr(self, "_head_offsets"):
            self._head_offsets = torch.as_tensor([0, 25, 27, 29, 31], device=self.device)
        idx = dev[:, :A.N_HEADS] + self._head_offsets
        onehot = torch.zeros((self.N, A.ONEHOT_DIM), device=self.device)
        onehot.scatter_(1, idx, 1.0)
        return onehot, dev[:, A.N_HEADS].float()

    def _obs_batch(self, frames: np.ndarray) -> torch.Tensor:
        """Stack (prev, cur) for every env into the pinned host buffer and ship
        it to the device in one asynchronous copy."""
        N = self.N
        prev = np.stack([e.prev_frame if e.prev_frame is not None else frames[i] for i, e in enumerate(self.envs)])
        host = self._obs_host
        c = frames.shape[-1]
        host[..., :c].copy_(torch.from_numpy(prev))
        host[..., c:].copy_(torch.from_numpy(frames))
        return host.to(self.device, non_blocking=True)

    def _forward(self, from_level, to_level) -> bool:
        """True when to_level comes after from_level in the chain's scene order."""
        lo = self.level_order
        try:
            return lo.index(int(to_level)) > lo.index(int(from_level))
        except ValueError:
            return False

    def _horizon(self, stage: int) -> int:
        """Episode horizon grows with the rung's distance from the goal: 60 more
        decisions per rung between it and the goal, capped at 3x the base."""
        base = int(self.spec.horizon)
        rungs_to_go = max(0, self.n_stages - 1 - int(stage))
        return int(min(3 * base, base + 60 * rungs_to_go))

    def _note_transition(self, before: dict, after: dict) -> None:
        """A successful scene change: remember where it was triggered and keep
        the chain's entry point for that scene at the running mean, so shaping
        points at the real door even when discovery did not record it."""
        lvl = int(before["level"])
        if lvl == int(after["level"]):
            return
        samples = self.entry_samples.setdefault(lvl, [])
        samples.append((float(before["x"]), float(before["y"]), float(before["z"])))
        if len(samples) > 40:
            del samples[:-40]
        self.archive.note_transition(lvl, int(after["level"]), before)   # world knowledge, shared by every skill
        if any(m.get("entry_point") and not m.get("learned") and int(m["level"]) == lvl for m in self.chain_measures):
            return   # discovery recorded the exact point already
        xs = np.array(samples)
        mean = xs.mean(axis=0)
        self.entry_spread = float(np.sqrt(((xs - mean) ** 2).sum(axis=1).mean())) if len(xs) > 1 else 0.0
        entry = self.entry_learned.get(lvl)
        if entry is None:
            entry = dict(before)
            entry["entry_point"] = True
            entry["learned"] = True
            # insert before the first chain measure of the next scene
            idx = next((k for k, m in enumerate(self.chain_measures) if int(m["level"]) != lvl
                        and k > 0 and int(self.chain_measures[k - 1]["level"]) == lvl), len(self.chain_measures))
            self.chain_measures.insert(idx, entry)
            self.entry_learned[lvl] = entry
            self.log(f"practice[{self.spec.name}]: learned transition point out of scene {lvl} at "
                     f"({mean[0]:.0f},{mean[1]:.0f},{mean[2]:.0f})")
        entry["x"], entry["y"], entry["z"] = float(mean[0]), float(mean[1]), float(mean[2])
        entry["n"] = len(samples)

    def _end_episode(self, i: int, success: bool, reason: str) -> None:
        e = self.envs[i]
        self.episodes += 1
        self.successes += int(success)
        self.stage_hist[e.stage].append(1.0 if success else 0.0)
        self.stage_episodes[e.stage] += 1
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
        """Collect the in-flight update (if any), refresh the actor, log."""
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
        t_start = time.time()
        start_decisions, start_episodes, start_succ = self.decisions, self.episodes, self.successes
        budget = spec.budget_decisions if max_decisions is None else max_decisions
        self._sync_actor()
        for i in range(N):
            self._reset_env(i, fixed_stage)
        frames = np.stack([e.prev_frame for e in self.envs])
        ro = self.rollouts[self.ro_idx]
        ro.reset(self.h)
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
            obs = self._obs_batch(frames)
            prev_oh, first = self._meta_batch()
            self.h = self.h * (1.0 - first)[None, :, None]
            actions, logp, value, self.h = self.actor.act(obs, prev_oh, skill, self.h)
            if learn:
                ro.add(obs, prev_oh, skill, first, actions, logp, value)
            acts_np = actions.cpu().numpy()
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
                    if e.stable is not None and int(m["level"]) != int(e.prev["level"]) \
                            and int(e.stable["level"]) == int(e.prev["level"]) and self._forward(e.stable["level"], m["level"]):
                        # a forward scene change (toward the goal along the chain's scene
                        # order): remember where it was triggered. The emulator zeroes the
                        # position for a few frames while a scene loads, so the last
                        # continuous old-scene measure is the point, not e.prev.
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
                        done, reason = True, "failure"
                    elif e.step >= self._horizon(e.stage):
                        done, reason = True, "timeout"
                e.ret += r
                rewards[i] = r
                dones[i] = 1.0 if done else 0.0
                if e.prev is not None and int(m["level"]) == int(e.prev["level"]) \
                        and abs(m["x"] - e.prev["x"]) + abs(m["y"] - e.prev["y"]) + abs(m["z"] - e.prev["z"]) < 400.0:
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
            # -- learn (asynchronously: hand the full rollout to the learner thread)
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
                ro.reset(self.h)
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
        point = {"t": round(time.time() - t_start, 1), "decisions": self.decisions, "updates": self.ppo.updates,
                 "episodes": self.episodes, "cur_stage": self.cur_stage, "stage_rates": self._stage_rates(),
                 "ent": round(stats["ent"], 3), "kl": round(stats["kl"], 4), "vf": round(stats["vf"], 3),
                 "pg": round(stats["pg"], 4), "clipfrac": round(stats["clipfrac"], 3)}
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
            "entry_points_learned": {lvl: {"x": round(m["x"]), "y": round(m["y"]), "z": round(m["z"]), "n": m.get("n")}
                                     for lvl, m in self.entry_learned.items()},
            "clips": self.clips[-8:], "curve_tail": self.curve[-6:],
        }

    def persist_entry_points(self) -> None:
        """Write learned transition points into the archive's goal cell so
        later practices and the coach see them."""
        if not self.entry_learned or self.spec.goal_cell is None:
            return
        goal = self.archive.by_id.get(self.spec.goal_cell)
        if goal is None:
            return
        for lvl, m in self.entry_learned.items():
            n = int(m.get("n") or 0)
            spread = float(getattr(self, "entry_spread", 0.0))
            if n < 8 or spread > 350.0:
                continue      # not enough consistent evidence to write into the archive
            rich = dict(goal.rich or {})
            if "entry_from" not in rich or rich.get("entry_from_learned_n") is not None:
                rich["entry_from"] = {k: v for k, v in m.items() if k not in ("entry_point", "learned", "n")}
                rich["entry_from_learned_n"] = n
                rich["entry_from_spread"] = round(spread, 1)
                goal.rich = rich
                self.archive.save()

    def save_checkpoint(self) -> None:
        with self._weights_lock:
            state = {k: v.detach().cpu().clone() for k, v in self.body.state_dict().items()}
        torch.save({"body": state, "spec": asdict(self.spec), "cur_stage": self.cur_stage,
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


__all__ = ["Practice", "PracticeSpec", "ladder_from_chain", "ladder_from_cells"]
