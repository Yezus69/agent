"""One command: a real practice session (architecture v3 §5 ring 3).

env -> reward -> learner updates -> checkpoints -> metrics, unattended.

  .venv/Scripts/python.exe scripts/core/rl/practice.py --minutes 30
  .venv/Scripts/python.exe scripts/core/rl/practice.py --minutes 30 \
      --run m1 --resume runs/v3/m1/checkpoints/latest.pt
  .venv/Scripts/python.exe scripts/core/rl/practice.py --set n_envs=4 ...

Every decision the agent makes here comes from pixels. Telemetry is
read on exactly three named channels -- reward, ring minting, and the
metrics log -- and never reaches the policy (rl.ring2).

Out, under runs/v3/<run>/:
  config.json      the exact Config this session ran
  metrics.jsonl    one row per log interval and per episode
  ledger.jsonl     the Director's durable outcome journal
  checkpoints/     step-<n>.pt and latest.pt
  rings/           savestates minted from the agent's own play
  summary.json     the session's headline numbers
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from rl.actions import (  # noqa: E402
    N64_ACTION_SPEC, factored_to_indices, indices_to_factored)
from rl.adapter import load_adapter  # noqa: E402
from rl.config import Config, parse_set_args  # noqa: E402
from rl.director import EXPLORE_TASK, Director  # noqa: E402
from rl.learner.dreamer import DreamerAgent  # noqa: E402
from rl.reward import NoveltyCounts  # noqa: E402
from rl.rings import RingEntry, RingMinter, frontier_target  # noqa: E402
from rl.vecenv import PHASE_PLAY, VecEnv  # noqa: E402

MAX_REACH_TASKS = 3
REACH_PROPOSAL_EVERY = 3_000        # vec-steps between target proposals
MIN_RING_FOR_REACH = 4


def log(message: str) -> None:
    print(f"[practice {time.strftime('%H:%M:%S')}] {message}", flush=True)


class MetricsWriter:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = open(path, "a", encoding="ascii")

    def write(self, row: dict) -> None:
        self.handle.write(json.dumps(row, sort_keys=True) + "\n")
        self.handle.flush()

    def close(self) -> None:
        self.handle.close()


class PracticeSession:
    def __init__(self, config: Config, minutes: float,
                 resume: Path | None = None) -> None:
        self.config = config
        self.minutes = float(minutes)
        self.run_dir = config.run_dir
        self.run_dir.mkdir(parents=True, exist_ok=True)
        config.write(self.run_dir / "config.json")

        self.adapter = load_adapter(config.game)
        self.novelty = NoveltyCounts(float(config.reward_novelty_cell))
        self.minter = RingMinter(float(config.reward_novelty_cell),
                                 int(config.ring_mint_every_ticks),
                                 bool(config.ring_mint_novel_only))
        self.director = Director(config, self.run_dir / "ledger.jsonl",
                                 seed=config.seed)
        # v0: reach tasks share the explore ring. Per-task rings become
        # meaningful at M2, when tasks are star-specific; sharing keeps
        # ~6.6 MB savestates from multiplying for no benefit yet.
        self.shared_ring = self.director.explore().ring
        self.metrics = MetricsWriter(self.run_dir / "metrics.jsonl")
        self.agent = DreamerAgent(config, N64_ACTION_SPEC, seed=config.seed)
        # A fresh pool root PER SESSION, not per run. The boot-lineage
        # ledger refuses to re-mint generation 0 for an instance it has
        # already seen (correctly -- that would forge a boot identity),
        # and a reused instance directory would also carry the previous
        # session's sm64 save file into what claims to be a fresh boot.
        self.session_tag = time.strftime("%Y%m%d-%H%M%S")
        self.env = VecEnv(config, self.adapter,
                          root=self.run_dir / "env" / self.session_tag,
                          n_envs=config.n_envs,
                          episode_source="savestate", novelty=self.novelty,
                          start_provider=self.director.next_start,
                          seed=config.seed)
        self.ticks = 0
        self.play_ticks = 0
        self.episodes = 0
        self.successes = 0
        self.censored = 0
        self.returns: list[float] = []
        self.session_origin: tuple[float, ...] | None = None
        self.reach_tasks = 0
        self.last_train_metrics: dict = {}
        self.stop_reason = "budget"
        self.resumed_from = None
        if resume is not None:
            self._resume(Path(resume))

    # -- persistence ------------------------------------------------------
    def _resume(self, path: Path) -> None:
        self.agent.load(path)
        self.resumed_from = str(path)
        rings_dir = self.run_dir / "rings" / EXPLORE_TASK
        restored = self.shared_ring.load(rings_dir,
                                         int(self.config.ring_capacity))
        if restored is not None:
            self.director.explore().ring = restored
            self.shared_ring = restored
        state_path = self.run_dir / "director.json"
        if state_path.exists():
            state = json.loads(state_path.read_text(encoding="ascii"))
            self.session_origin = (tuple(state["session_origin"])
                                   if state.get("session_origin") else None)
            for row in state.get("tasks", []):
                if row["task_id"] == EXPLORE_TASK:
                    record = self.director.explore()
                else:
                    from rl.reward import Target
                    target = None
                    if row.get("target_position"):
                        target = Target(
                            position=tuple(row["target_position"]),
                            scene=tuple(row["target_scene"]),
                            source=row["target_source"])
                    record = self.director.register(
                        row["task_id"], row["kind"], target)
                    record.ring = self.shared_ring
                    self.reach_tasks += 1
                record.attempts = int(row.get("attempts", 0))
                record.successes = int(row.get("successes", 0))
                record.censored = int(row.get("censored", 0))
                record.shelved = bool(row.get("shelved", False))
                record.shelve_reason = row.get("shelve_reason")
        log(f"resumed from {path} at env_steps={self.agent.env_steps} "
            f"train_steps={self.agent.train_steps} "
            f"ring={len(self.shared_ring)}")

    def _save_director(self) -> None:
        rows = []
        for record in self.director.tasks.values():
            row = record.row()
            if record.target is not None:
                row["target_position"] = [float(v)
                                          for v in record.target.position]
                row["target_scene"] = [int(v) for v in record.target.scene]
                row["target_source"] = record.target.source
            rows.append(row)
        (self.run_dir / "director.json").write_text(
            json.dumps({"tasks": rows,
                        "session_origin": (list(self.session_origin)
                                           if self.session_origin else None)},
                       indent=1), encoding="ascii")

    def checkpoint(self) -> Path:
        directory = self.run_dir / "checkpoints"
        path = self.agent.save(directory / f"step-{self.agent.train_steps:07d}.pt")
        shutil.copyfile(path, directory / "latest.pt")
        self.shared_ring.save(self.run_dir / "rings" / EXPLORE_TASK)
        self._save_director()
        return path

    # -- the loop ----------------------------------------------------------
    def run(self) -> dict:
        config = self.config
        stop_file = Path(config.stop_file)
        deadline = time.time() + self.minutes * 60.0
        started = time.time()
        batch = None
        try:
            self.env.start()
            log(f"fleet up: {config.n_envs} instances, "
                f"device={self.agent.device}, budget {self.minutes:.1f} min")
            while time.time() < deadline:
                if self.ticks % 200 == 0 and stop_file.exists():
                    self.stop_reason = "stop_file"
                    log(f"STOP file present ({stop_file}); shutting down")
                    break
                if batch is None:
                    batch = self.env.step(None)
                else:
                    indices = self.agent.act(batch.obs, batch.valid,
                                             batch.is_first)
                    actions = [indices_to_factored(indices[i])
                               for i in range(config.n_envs)]
                    batch = self.env.step(actions)
                self.ticks += 1
                self._absorb(batch)
                self._maybe_train()
                self._maybe_log(started)
                if (self.agent.train_steps > 0
                        and self.ticks % int(config.checkpoint_every_ticks) == 0):
                    path = self.checkpoint()
                    log(f"checkpoint {path.name}")
        except KeyboardInterrupt:
            self.stop_reason = "interrupt"
            log("interrupted")
        except Exception as error:
            self.stop_reason = f"error:{type(error).__name__}"
            log(f"HALTED: {type(error).__name__}: {error}")
            import traceback
            traceback.print_exc()
        finally:
            summary = self._finish(started)
        return summary

    def _absorb(self, batch) -> None:
        """Store transitions, run reward bookkeeping, mint rings."""

        config = self.config
        any_valid = False
        for index in range(config.n_envs):
            if batch.valid[index] and batch.obs[index] is not None:
                any_valid = True
                self.agent.observe(
                    index, batch.obs[index],
                    factored_to_indices(batch.action[index]),
                    float(batch.reward[index]),
                    bool(batch.is_first[index]),
                    bool(batch.is_terminal[index]))
        if any_valid:
            self.play_ticks += 1

        samples = batch.telemetry.open("ring_minter")
        for index, info in enumerate(batch.info):
            state = self.adapter.read(samples[index])
            if state.valid and state.in_world and self.session_origin is None:
                self.session_origin = state.position
            if "episode_begin" in info:
                self.minter.begin_episode(index, state)
            if "episode_end" in info:
                summary = info["episode_end"]
                self.episodes += 1
                self.successes += int(bool(summary.get("success")))
                self.returns.append(float(summary.get("return", 0.0)))
                if len(self.returns) > 200:
                    self.returns.pop(0)
                self.director.record_episode(summary)
                self.metrics.write({"kind": "episode", "tick": self.ticks,
                                    **summary})
            if "episode_censored" in info:
                self.censored += 1
                self.director.record_episode(info["episode_censored"],
                                             censored=True)
            if batch.phase[index] != PHASE_PLAY:
                continue
            provenance = self.minter.consider(index, state, self.ticks)
            if provenance is None:
                continue
            try:
                payload = self.env.capture(index)
            except Exception as error:
                log(f"savestate mint failed on slot {index}: {error}")
                continue
            task_id = self.director.assigned.get(index, EXPLORE_TASK)
            self.shared_ring.add(RingEntry(
                payload=payload, position=state.position, scene=state.scene,
                counters=state.counters,
                source=f"{provenance}:{task_id}", minted_at=self.ticks))
        self._maybe_propose_target()

    def _maybe_propose_target(self) -> None:
        if self.reach_tasks >= MAX_REACH_TASKS:
            return
        if self.ticks % REACH_PROPOSAL_EVERY != 0 or self.ticks == 0:
            return
        if len(self.shared_ring) < MIN_RING_FOR_REACH:
            return
        target = frontier_target(self.shared_ring, self.session_origin)
        if target is None:
            return
        self.reach_tasks += 1
        task_id = f"reach-{self.reach_tasks:02d}"
        record = self.director.register(task_id, "reach", target)
        record.ring = self.shared_ring
        log(f"new practice task {task_id}: target {target.source} "
            f"scene={target.scene}")
        self.metrics.write({"kind": "task", "tick": self.ticks,
                            "task_id": task_id,
                            "target": target.source,
                            "scene": list(target.scene)})

    def _maybe_train(self) -> None:
        config = self.config
        if self.play_ticks < int(config.prefill_ticks):
            return
        if self.ticks % int(config.train_every_ticks) != 0:
            return
        if not self.agent.ready():
            return
        for _ in range(int(config.train_steps_per_call)):
            self.last_train_metrics = self.agent.train_step()

    def _maybe_log(self, started: float) -> None:
        if self.ticks % int(self.config.log_every_ticks) != 0:
            return
        elapsed = time.time() - started
        row = {
            "kind": "progress", "tick": self.ticks,
            "play_ticks": self.play_ticks,
            "wall_s": round(elapsed, 1),
            "env_steps": self.agent.env_steps,
            "train_steps": self.agent.train_steps,
            "episodes": self.episodes, "successes": self.successes,
            "censored": self.censored,
            "steps_per_s": round(self.agent.env_steps / max(elapsed, 1e-6), 1),
            "mean_return": (round(float(np.mean(self.returns)), 3)
                            if self.returns else None),
            "ring": len(self.shared_ring),
            "novelty_cells": self.novelty.cells,
            "restarts": self.env.restarts,
            "phases": list(self.env.phases()),
            **{k: v for k, v in self.last_train_metrics.items()},
        }
        self.metrics.write(row)
        log(f"t={self.ticks} play={self.play_ticks} "
            f"env_steps={self.agent.env_steps} "
            f"train={self.agent.train_steps} eps={self.episodes} "
            f"ret={row['mean_return']} ring={row['ring']} "
            f"cells={row['novelty_cells']} "
            f"wm={self.last_train_metrics.get('wm_loss')}")

    def _finish(self, started: float) -> dict:
        try:
            if self.agent.train_steps > 0:
                self.checkpoint()
            else:
                self.shared_ring.save(self.run_dir / "rings" / EXPLORE_TASK)
                self._save_director()
        except Exception as error:
            log(f"final checkpoint failed: {error}")
        try:
            self.env.close()
        except Exception as error:
            log(f"env close reported: {error}")
        summary = {
            "module": "practice", "run": self.config.run_name,
            "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "stop_reason": self.stop_reason,
            "session_tag": self.session_tag,
            "resumed_from": self.resumed_from,
            "minutes": round((time.time() - started) / 60.0, 2),
            "vec_steps": self.ticks, "play_ticks": self.play_ticks,
            "env_steps": self.agent.env_steps,
            "train_steps": self.agent.train_steps,
            "episodes": self.episodes, "successes": self.successes,
            "censored": self.censored,
            "restarts": self.env.restarts,
            "savestate_saves": self.env.savestate_saves,
            "savestate_loads": self.env.savestate_loads,
            "ring": len(self.shared_ring),
            "novelty_cells": self.novelty.cells,
            "mean_return": (round(float(np.mean(self.returns)), 3)
                            if self.returns else None),
            "director": self.director.report(),
            "final_train_metrics": self.last_train_metrics,
        }
        (self.run_dir / "summary.json").write_text(
            json.dumps(summary, indent=1), encoding="ascii")
        self.metrics.write({"kind": "summary", **{
            k: v for k, v in summary.items() if k != "director"}})
        self.metrics.close()
        self.director.close()
        log(f"done: {summary['stop_reason']} after "
            f"{summary['minutes']} min, {summary['env_steps']} env steps, "
            f"{summary['train_steps']} train steps, "
            f"{summary['episodes']} episodes")
        return summary


def main(argv: list[str]) -> int:
    overrides = parse_set_args(argv)
    if "--run" in argv:
        overrides["run_name"] = argv[argv.index("--run") + 1]
    config = Config.from_overrides(overrides)
    minutes = float(argv[argv.index("--minutes") + 1]) \
        if "--minutes" in argv else config.practice_minutes
    resume = Path(argv[argv.index("--resume") + 1]) \
        if "--resume" in argv else None
    session = PracticeSession(config, minutes, resume)
    summary = session.run()
    print(json.dumps({k: v for k, v in summary.items() if k != "director"},
                     indent=1))
    return 0 if summary["stop_reason"] in ("budget", "stop_file") else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
