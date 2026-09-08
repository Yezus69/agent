"""A life: the continuous loop that is the agent.

Every fleet step: frames -> eyes (frozen features) -> the body carries its beliefs through the motion -> the
navigator acts (the mind consulted between destinations; the servo or the pilot steering) -> the replay stores
the frame, the action, the feet, the homography -> events from pixels (cut, black, HUD change, freeze). A learner
thread trains the pilot from the replay by hindsight while the fleet plays; the mind's judgements of scene and
counter changes write the valence that weights it. Nothing in this loop reads game telemetry or loads a state:
the agent watches the screen and holds the pad. The one exception is the SCOREBOARD, which reads telemetry for
the owner's milestones and probes and is never read by any module of the agent.
"""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import wait
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch

from agent.critic import Critic, CriticActor, CriticConfig, Valuation
from agent.events import EventDetector
from agent.navigator import Navigator
from agent.pilot import Hindsight, HindsightConfig, Pilot, PilotActor
from agent.replay import FLAG_BLACK, FLAG_CUT, FLAG_EVENT, FLAG_HUD, KIND_REACH, Replay

THUMB_HW = (45, 80)
RUN_PROVENANCE = {"observation_contract": "pixels-and-controller", "version": 2}


@dataclass
class LifeConfig:
    ring_steps: int = 50_000
    window_len: int = 48
    reservoir_windows: int = 3000
    valued_windows: int = 1000
    learner_warmup_steps: int = 600          # fleet steps before the learner starts
    checkpoint_every_s: float = 600.0
    status_every_s: float = 30.0
    event_span: int = 60                     # decisions credited before an event judged progress
    setback_span: int = 60                   # decisions debited before a setback
    hud_persist: int = 10                    # decisions an interface change must last before it is judged
    max_hz: float = 0.0                      # cap the decision rate per instance (a TV runs in real time; 0 = free-running)
    hindsight: dict = field(default_factory=dict)
    critic: dict = field(default_factory=dict)
    navigator: dict = field(default_factory=dict)
    events: dict = field(default_factory=dict)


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
        self.rows: list = []            # per-step (step, inst, level, x, y, z, arm) for the navigation probe
        self.have = hasattr(fleet, "measures")

    def update(self, step: int, arms: np.ndarray) -> None:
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
            d["y_max"] = max(d["y_max"], float(m.get("y", -1e9)))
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
            if step % 5 == 0:
                self.rows.append((step, i, lv, float(m.get("x", 0)), float(m.get("y", 0)), float(m.get("z", 0)), int(arms[i])))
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
        learned = [out / name for name in ("pilot.pt", "critic.pt", "replay.npz", "state.json", "visible", "atlas", "routes", "cortex")]
        if any(path.exists() for path in learned) or any(out.glob("experiments*.npz")):
            raise RuntimeError(error)
        out.mkdir(parents=True, exist_ok=True)
        with marker.open("x", encoding="utf-8") as f:
            json.dump(RUN_PROVENANCE, f)
        return out

    def __init__(self, fleet, eyes, out: str | Path, device, *, mind=None, cfg: LifeConfig | None = None, log=print,
                 seed: int = 0) -> None:
        self.fleet = fleet
        self.eyes = eyes                      # callable(frames uint8 (N,H,W,3)) -> (N,D) float32 unit vectors; .dim
        self.out = self.prepare_output(out)
        (self.out / "clips").mkdir(exist_ok=True)
        self.device = device
        self.mind = mind
        self.cfg = cfg or LifeConfig()
        self.log = log
        self.N = fleet.n
        if device.type == "cuda":
            # the learners' few CPU tensor ops must not spin a pool of worker threads against the Python-bound
            # loop (measured: two learners cost the loop 27% of its rate with the default pool, 6% with one thread)
            torch.set_num_threads(1)
        self.space = fleet.spec.actions
        D = int(eyes.dim)
        self.replay = Replay(self.N, D, self.space.n_heads, ring_steps=self.cfg.ring_steps, window_len=self.cfg.window_len,
                             reservoir_windows=self.cfg.reservoir_windows, valued_windows=self.cfg.valued_windows, seed=seed)
        if (self.out / "replay.npz").exists():
            self.replay.load(self.out / "replay.npz")
            log(f"life: resumed replay ({self.replay.written} steps, {len(self.replay.val_used)} valued windows)")
        # the learner trains on a second GPU when there is one (next to the VLM, which leaves a few GB), so the
        # eyes and the body's trackers on the first GPU never queue behind training kernels
        self.learner_device = self._learner_device(device)
        self.pilot = Pilot(self.space, feat_dim=D).to(self.learner_device)
        self.learner = Hindsight(self.pilot, self.replay, self.learner_device, HindsightConfig(**self.cfg.hindsight),
                                 actor_device=device)
        log(f"life: acting on {device}, learning on {self.learner_device}")
        ck = self.out / "pilot.pt"
        if ck.exists():
            self.learner.load(torch.load(ck, map_location=self.learner_device))
            log(f"life: resumed pilot from {ck} ({self.learner.updates} updates)")
        self.actor = PilotActor(self.learner, self.N, device)
        self.critic = Critic(D).to(self.learner_device)
        self.valuation = Valuation(self.critic, self.replay, self.learner_device, CriticConfig(**self.cfg.critic),
                                   actor_device=device, seed=seed)
        ck = self.out / "critic.pt"
        if ck.exists():
            self.valuation.load(torch.load(ck, map_location=self.learner_device))
            log(f"life: resumed critic from {ck} ({self.valuation.updates} updates)")
        nav_eyes = eyes if hasattr(eyes, "patches") else None
        self.navigator = Navigator(fleet.spec, self.N, mind, self.out / "visible", log=log, seed=seed, eyes=nav_eyes,
                                   device=device, pilot=self.actor, critic=CriticActor(self.valuation, device),
                                   **self.cfg.navigator)
        self.navigator.on_judged = self._judged
        self.navigator.on_relocalized = self._relocalized
        self.navigator.on_teacher = self.replay.mark_teacher
        self.navigator.seen_before = self._seen_before
        self.events = EventDetector(self.N, **self.cfg.events)
        self.scoreboard = Scoreboard(fleet, self.out, log)
        self.judging: dict[str, tuple] = {}      # HUD event key -> (future, instance, event step) awaiting the mind
        self.hud_pending: dict[str, tuple] = {}  # HUD event key -> (step, instance, frames before, box) awaiting persistence
        self.event_counts: dict[str, int] = {}
        self.neutral_keys: dict[str, int] = {}   # HUD regions whose changes the mind judged as nothing, per region
        self.recent_frames: list[list] = [[] for _ in range(self.N)]   # short frame history for judgements and clips
        self.step = self.replay.written
        self.start_step = self.step
        self.navigator.step = self.step
        self.t0 = time.time()
        self.stats = {"hud": 0, "cuts": 0, "progress": 0, "gains": 0, "setbacks": 0, "pinned": 0}
        self.timers: dict[str, float] = {}       # EMA seconds per loop stage (where the step time goes)
        self._last_status = self.t0
        self._last_ckpt = self.t0
        self._stop = False
        self.learner_started = False
        if (self.out / "state.json").exists():
            state = json.loads((self.out / "state.json").read_text(encoding="utf-8"))
            self.event_counts.update(state.get("event_counts", {}))
            self.stats.update(state.get("events", {}))

    # -- what the mind's judgements do to the replay ----------------------------------------------------------
    def _relocalized(self, i: int, at: int) -> None:
        """A corrected body identity is not movement; remove its disputed hindsight labels in every tier."""
        rp = self.replay
        disputed = (rp.inst == i) & (rp.step >= at) & (rp.step < rp.written)
        rp.feet[disputed] = np.nan
        previous, place = rp.prev_segment[i], rp.last_place[i]
        rp.new_segment(i)
        rp.prev_segment[i], rp.last_place[i] = previous, place

    def _seen_before(self, i: int, step: int, before: int) -> bool:
        """Instance i stood in the visual place of its frame at ``step`` at some frame before ``before`` (the crossing)."""
        rp = self.replay
        row = rp.row_at(i, step)
        if row is None:
            return False
        ring = slice(0, rp.R)
        return bool(((rp.inst[ring] == i) & (rp.place[ring] == rp.place[row]) & (rp.step[ring] >= 0) & (rp.step[ring] < before)).any())

    def _judged(self, i: int, key: str, res: dict, previous: bool, at: int | None = None, kind: int = KIND_REACH,
                pin: str | None = None, after: int | None = None) -> None:
        """A scene change (``previous``: the segment before the cut earned it) or an interface change seen at fleet
        step ``at`` was judged. The event's valence is written once where it happened (the critic's reward) and
        smeared over the decisions before it (the pilot's weight). Only a crossing judged progress is pinned, under
        ``pin`` (the mission step and program, so repeats of one crossing share a count) with the program's ``kind``:
        an interface counter is a resource, worth a quarter of a crossing and 1/sqrt(n) of that the n-th time it
        recurs (live, coins in the moat were read as stars and outweighed everything else). A crossing into a view
        seen before (the place of the first frame ``after`` it was entered already) is a return, never progress."""
        cfg = self.cfg
        v = float(res.get("valence", 0.0))
        n = self.event_counts[key] = self.event_counts.get(key, 0) + 1
        if key.startswith("hud:"):
            v = float(np.clip(v, -0.25, 0.25)) / np.sqrt(n)
        if res.get("respawn"):
            v = min(v, -0.5)
        if key.startswith("cut:") and v > 0 and after is not None and at is not None and self._seen_before(i, after, at):
            self.stats["returns"] = self.stats.get("returns", 0) + 1   # a place this instance stood in before: a return
            res["kind"], v = "neutral", 0.0
        if v == 0.0 or not self.replay.mark_event(i, v, at=at, previous=previous):
            return
        self.replay.mark_valence(i, v, cfg.event_span if v > 0 else cfg.setback_span, at=at, previous=previous)
        if key.startswith("cut:") and v > 0:
            self.stats["progress"] += 1
            row = self.replay.row_at(i, at) if at is not None else self.replay.row_of(i, 0, previous)
            if row is not None:
                self.replay.flags[row] |= FLAG_EVENT
            slot = self.replay.pin_valued(i, pin or res.get("name") or key.split(":")[0], kind, previous, at)
            self.stats["pinned"] += int(slot is not None)
        else:
            self.stats["gains" if v > 0 else "setbacks"] += 1

    def _hud_event(self, i: int, detail: dict, frames: np.ndarray) -> None:
        """Queue a HUD region change; every recurrence must persist and supply its own pixel evidence."""
        y0, y1, x0, x1 = detail["hud"]
        key = f"hud:{y0 // 4}:{x0 // 8}:{'+' if detail.get('hud_delta', 0) > 0 else '-'}"
        self.stats["hud"] += 1
        if key in self.judging or key in self.hud_pending or self.neutral_keys.get(key, 0) >= 3:
            return                                             # a region judged empty three times (a meter) is left alone
        if getattr(self.mind, "judge", None) is not None and len(self.judging) + len(self.hud_pending) < 4:
            self.hud_pending[key] = (self.step, i, [f.copy() for f in self.recent_frames[i][-4:]], detail["hud"])

    def _poll_hud(self, frames: np.ndarray, flags: np.ndarray) -> None:
        """Send a HUD change to the judge once it has lasted ``hud_persist`` decisions; a flicker, a fade or an icon
        animating back is not a counter changing. The judge sees the region before and after, side by side."""
        for key, (step0, i, before, box) in list(self.hud_pending.items()):
            if flags[i] & FLAG_CUT:
                self.hud_pending.pop(key)
            elif self.step - step0 >= self.cfg.hud_persist:
                self.hud_pending.pop(key)
                fy0, fy1, fx0, fx1 = self.events.hud_box_full_res(box, frames[i].shape[:2])
                was, now = before[-1][fy0:fy1, fx0:fx1], frames[i][fy0:fy1, fx0:fx1]
                if float(np.abs(was.astype(np.int16) - now.astype(np.int16)).mean()) < 8.0:
                    self.stats["hud_flicker"] = self.stats.get("hud_flicker", 0) + 1
                    continue
                pair = np.concatenate([was, np.full((was.shape[0], 4, 3), 255, np.uint8), now], axis=1)
                context = "a part of the screen that stays fixed while the world moves (an interface element) changed"
                fut = self.navigator.pool.submit(self.mind.judge, key, before, frames[i].copy(), context, pair,
                                                 self.navigator.memory(i))
                self.judging[key] = (fut, i, step0)
                if self.event_counts.get(key, 0) == 0:
                    self._clip(f"hud_{key.replace(':', '_')}_{step0}", before + [frames[i]])

    def _poll_judgements(self) -> None:
        for key, (fut, i, step0) in list(self.judging.items()):
            if not fut.done():
                continue
            self.judging.pop(key)
            try:
                res = fut.result()
            except Exception as exc:  # noqa: BLE001
                res = None
                self.log(f"life: judgement of {key} failed: {exc!r}")
            if res is not None:
                if res.get("kind") == "neutral":
                    self.neutral_keys[key] = self.neutral_keys.get(key, 0) + 1
                self._judged(i, key, res, False, at=step0)

    def _clip(self, name: str, frames: list) -> None:
        try:
            strip = np.concatenate([np.asarray(f) for f in frames[-16:]], axis=1)
            cv2.imwrite(str(self.out / "clips" / f"{name}.png"), cv2.cvtColor(strip, cv2.COLOR_RGB2BGR))
        except Exception:  # noqa: BLE001
            pass

    # -- bookkeeping ---------------------------------------------------------------------------------------------
    def status(self) -> dict:
        el = time.time() - self.t0
        return {"step": self.step, "minutes": round(el / 60, 1),
                "dec_per_s": round((self.step - self.start_step) * self.N / max(1e-6, el)),
                "replay": self.replay.summary(), "navigator": self.navigator.summary(),
                "learner": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in self.learner.last.items()},
                "critic": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in self.valuation.last.items()},
                "events": dict(self.stats), "event_keys": len(self.event_counts),
                "timers_ms": {k: round(v * 1000, 1) for k, v in self.timers.items()},
                "scoreboard": self.scoreboard.summary()}

    def checkpoint(self) -> None:
        self.prepare_output(self.out)
        self.navigator.save()
        resume = self.learner_started and not self._stop
        if resume:
            self.learner.stop()
            self.valuation.stop()
        try:
            for name, learner in (("pilot", self.learner), ("critic", self.valuation)):
                tmp = self.out / f"{name}.pt.tmp"
                torch.save(learner.state(), tmp)
                tmp.replace(self.out / f"{name}.pt")
        finally:
            if resume:
                self.learner.start()
                self.valuation.start()
        self.replay.save(self.out / "replay.npz")
        try:
            ev = self.events
            if ev.seen >= ev.warmup:
                mask = (ev.hud_mask.astype(np.uint8) * 255)
                cv2.imwrite(str(self.out / "hud_mask.png"), cv2.resize(mask, (320, 180), interpolation=cv2.INTER_NEAREST))
        except Exception:  # noqa: BLE001
            pass
        (self.out / "state.json").write_text(json.dumps({
            "run_provenance": RUN_PROVENANCE, "step": self.step, "events": self.stats, "event_counts": self.event_counts,
            "arms": self.navigator.arms}, indent=1, default=str))
        self.scoreboard.save_rows(self.out)

    def _watchdog(self, stall_s: float = 45.0) -> None:
        """If the loop makes no progress for ``stall_s``, dump every thread's stack so a hang is diagnosable."""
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
                if i == act_device.index:
                    continue
                free, total = torch.cuda.mem_get_info(i)
                if total >= 16 * 1024 ** 3 and free > best_free:
                    best, best_free = i, free
            if best is not None and best_free >= 3 * 1024 ** 3:
                return torch.device(f"cuda:{best}")
        except Exception:  # noqa: BLE001
            pass
        return act_device

    def _tick(self, name: str, t0: float) -> float:
        now = time.perf_counter()
        self.timers[name] = 0.98 * self.timers.get(name, now - t0) + 0.02 * (now - t0)
        return now

    # -- the loop ---------------------------------------------------------------------------------------------------
    def run(self, max_minutes: float, *, max_steps: int | None = None) -> dict:
        try:
            self._run(max_minutes, max_steps=max_steps)
        finally:
            # A failed live connection ends play, but must not erase what was learned.
            self._stop = True
            self.learner.stop()
            self.valuation.stop()
            pending = [future for future, _, _ in self.judging.values()]
            pending += [it.judging[0] for it in self.navigator.inst if it.judging is not None]
            if pending:
                _, unfinished = wait(pending, timeout=30.0)
                self._poll_judgements()
                for i in range(self.N):
                    self.navigator._poll_judgement(i)
                if unfinished:
                    self.log(f"life: {len(unfinished)} judgements were still unfinished at shutdown")
            self.navigator.close()
            self.checkpoint()
        return self.status()

    def _run(self, max_minutes: float, *, max_steps: int | None = None) -> None:
        cfg = self.cfg
        N = self.N
        fleet = self.fleet
        nav = self.navigator
        res = fleet.observe()
        frames = res.frames
        visual_frames = res.full_frames if res.full_frames is not None else frames
        feats = self.eyes(frames)
        nav.observe(visual_frames, feats, hud=self.events.hud_mask)
        th = thumbs_of(frames)
        prev_thumbs = th.copy()
        self.events.update(frames)
        was_black = np.zeros(N, dtype=bool)
        (self.out / "life.jsonl").touch()
        self._watchdog()
        deadline = time.time() + max_minutes * 60.0
        period = 1.0 / cfg.max_hz if cfg.max_hz > 0 else 0.0
        next_tick = time.perf_counter()
        while time.time() < deadline and not self._stop and not (self.out / "STOP").exists():
            if max_steps is not None and self.step - self.start_step >= max_steps:
                break
            if period:
                wait = next_tick - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
                next_tick = max(next_tick + period, time.perf_counter() - period)
            t0 = time.perf_counter()
            decided = nav.act(visual_frames, feats, np.concatenate([prev_thumbs, th], axis=-1), hud=self.events.hud_mask)
            t0 = self._tick("act", t0)
            feet, H, objective, arm = nav.replay_rows()
            rows = self.replay.add(feats, th, decided, feet, H, objective, arm)
            nav.credit(self.replay.novelty[rows])
            self.step += 1
            if self.step % self.replay.L == 0:
                for i in range(N):
                    self.replay.offer_reservoir(i)
            for i in range(N):
                rf = self.recent_frames[i]
                rf.append(visual_frames[i].copy())
                if len(rf) > 4:
                    rf.pop(0)
            t0 = self._tick("replay", t0)
            res = fleet.step(decided)
            t0 = self._tick("fleet", t0)
            prev_feats, prev_thumbs = feats, th
            frames = res.frames
            visual_frames = res.full_frames if res.full_frames is not None else frames
            feats = self.eyes(frames)
            t0 = self._tick("eyes", t0)
            th = thumbs_of(frames)
            flags, details = self.events.update(frames, (feats * prev_feats).sum(axis=1))
            for i in range(N):
                if flags[i] & FLAG_CUT and not was_black[i]:
                    # a load is cut -> black -> cut; the black stub is not a segment of its own, else the
                    # "previous segment" a door event credits would be the stub
                    self.replay.new_segment(i)
                    self.stats["cuts"] += 1
            was_black = (flags & FLAG_BLACK) != 0
            t0 = self._tick("events", t0)
            nav.observe(visual_frames, feats, decided, flags, hud=self.events.hud_mask)
            t0 = self._tick("observe", t0)
            self.replay.flags[self.replay._block_rows(self.step - 1)] |= flags     # the transition into this frame
            for i in range(N):
                if flags[i] & FLAG_HUD and details[i].get("hud") is not None and not (flags[i] & FLAG_CUT):
                    self._hud_event(i, details[i], visual_frames)
            self._poll_hud(visual_frames, flags)
            self._poll_judgements()
            self.scoreboard.update(self.step, arm)
            self._tick("score", t0)
            if not self.learner_started and self.step >= cfg.learner_warmup_steps:
                self.learner.start()
                self.valuation.start()
                self.learner_started = True
                self.log("life: learners started")
            now = time.time()
            if now - self._last_status > cfg.status_every_s:
                self._last_status = now
                st = self.status()
                with open(self.out / "life.jsonl", "a", encoding="utf-8") as f:
                    f.write(json.dumps(st, default=str) + "\n")
                ln, cr, nv = st["learner"], st["critic"], st["navigator"]
                self.log(f"life: {st['minutes']} min, {st['dec_per_s']} dec/s {st['timers_ms']}, goals {nv['goals']} arrived {nv['arrived']} "
                         f"entered {nv.get('transition', 0)} arms {nv['arms']} share {nv.get('pilot_share', 0)}, "
                         f"stage {nv['stage']} {nv['situation']} target {nv['target']}, servo n={nv['servo']['samples']}, "
                         f"pilot upd {ln.get('updates', 0)} heldout {ln.get('eval_acc_move', 0)}/{ln.get('eval_acc_move_shuffled_goal', 0)} "
                         f"effect skill/cos {ln.get('eval_effect_skill', 0)}/{ln.get('eval_effect_cos', 0)} "
                         f"src_valued {ln.get('src_valued', 0)}, critic upd {cr.get('updates', 0)} reach {cr.get('acc_reach_ema', 0)} "
                         f"corr {cr.get('value_corr_ema', 0)} teacher {cr.get('acc_teacher_ema', 0)}/{cr.get('teacher_rows', 0)} "
                         f"{'ready' if self.valuation.ready else ''}{' teacher' if self.valuation.teacher_ready else ''}, "
                         f"places {st['replay']['places']}, mind {nv['mind']}, events {st['events']} | score {st['scoreboard']}")
            if now - self._last_ckpt > cfg.checkpoint_every_s:
                self._last_ckpt = now
                self.checkpoint()


__all__ = ["Life", "LifeConfig", "Scoreboard", "thumbs_of", "RUN_PROVENANCE"]
