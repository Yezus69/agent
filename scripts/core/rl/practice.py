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
from rl.bridge import (  # noqa: E402
    AsyncNominator, Ladder, NominatorSettings, load_nominator)
from rl.config import Config, parse_set_args  # noqa: E402
from rl.director import EXPLORE_TASK, Director  # noqa: E402
from rl.experience import ExperienceDeck, ExperienceLog  # noqa: E402
from rl.field import ProminencePotential  # noqa: E402
from rl.learner.dreamer import DreamerAgent  # noqa: E402
from rl.reward import NoveltyCounts, SceneCounts  # noqa: E402
from rl.rings import RingEntry, RingMinter  # noqa: E402
from rl.vecenv import VecEnv  # noqa: E402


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
        self.scene_counts = SceneCounts()
        self.minter = RingMinter(float(config.reward_novelty_cell),
                                 int(config.ring_mint_every_ticks),
                                 bool(config.ring_mint_novel_only))
        # The ladder and its nominator. Everything above this line is
        # identical across the A/B; `config.nominator` is the variable.
        self.ladder = Ladder.load(self.run_dir / "ladder.json",
                                  self.scene_counts)
        self.experience = ExperienceLog(
            self.run_dir / "experience", run=config.run_name,
            every_ticks=int(config.frame_log_every_ticks),
            cap=int(config.frame_log_cap))
        self.nominator = AsyncNominator(
            load_nominator(
                config.nominator, log=log,
                settings=NominatorSettings(
                    plan_rounds=int(config.bridge_plan_rounds),
                    candidates=int(config.bridge_candidates),
                    coarse_votes=int(config.bridge_coarse_votes),
                    fine_votes=int(config.bridge_fine_votes),
                    admit_p=float(config.bridge_admit_p))),
            log=log)
        self.director = Director(config, self.run_dir / "ledger.jsonl",
                                 seed=config.seed, ladder=self.ladder)
        self.potential = None
        if config.potential_path and float(config.reward_field_weight) != 0.0:
            self.potential = ProminencePotential.load(
                Path(config.potential_path))
            if self.potential is None:
                raise FileNotFoundError(
                    f"no distilled potential at {config.potential_path}")
            log(f"potential '{self.potential.statement}' "
                f"weight={config.reward_field_weight} "
                f"skill={self.potential.stats.get('skill')} "
                f"pearson={self.potential.stats.get('test_pearson')}")
        # v0: reach tasks share the explore ring. Per-task rings become
        # meaningful at M2, when tasks are star-specific; sharing keeps
        # ~6.6 MB savestates from multiplying for no benefit yet.
        self.shared_ring = self.director.explore().ring
        # A ring on disk is practice that compounds -- and it is how two
        # arms of a comparison are given IDENTICAL start states.
        restored = self.shared_ring.load(self.run_dir / "rings" / EXPLORE_TASK,
                                         int(config.ring_capacity))
        if restored is not None:
            self.director.explore().ring = restored
            self.shared_ring = restored
            log(f"ring restored from disk: {len(restored)} entries")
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
                          scenes=self.scene_counts, potential=self.potential,
                          start_provider=self.director.next_start,
                          seed=config.seed)
        self.ticks = 0
        self.play_ticks = 0
        self.episodes = 0
        self.successes = 0
        self.censored = 0
        self.scene_advances = 0
        self.first_advance_tick: dict[str, int] = {}
        self.returns: list[float] = []
        self.session_origin: tuple[float, ...] | None = None
        self.last_nominate_tick = -10 ** 9
        self.deck_scene_counts: dict = {}
        self.deck_order: list = []
        self.last_train_metrics: dict = {}
        self.stop_reason = "budget"
        self.resumed_from = None
        if resume is not None:
            self._resume(Path(resume))

    # -- persistence ------------------------------------------------------
    def _resume(self, path: Path) -> None:
        self.agent.load(path)
        self.resumed_from = str(path)
        state_path = self.run_dir / "director.json"
        if state_path.exists():
            state = json.loads(state_path.read_text(encoding="ascii"))
            self.session_origin = (tuple(state["session_origin"])
                                   if state.get("session_origin") else None)
            by_id = {row["task_id"]: row for row in state.get("tasks", [])}
            for task_id in self._sync_tasks():
                row = by_id.get(task_id)
                if row is None:
                    continue
                record = self.director.tasks[task_id]
                record.attempts = int(row.get("attempts", 0))
                record.successes = int(row.get("successes", 0))
                record.censored = int(row.get("censored", 0))
                record.shelved = bool(row.get("shelved", False))
                record.shelve_reason = row.get("shelve_reason")
        log(f"resumed from {path} at env_steps={self.agent.env_steps} "
            f"train_steps={self.agent.train_steps} "
            f"ring={len(self.shared_ring)} rungs={len(self.ladder.rungs)}")

    def _sync_tasks(self) -> list[str]:
        """Register a reach task per rung; every task shares the ring."""

        self.director.sync_rungs()
        for record in self.director.tasks.values():
            record.ring = self.shared_ring
        return list(self.director.tasks)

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
        self.ladder.save(self.run_dir / "ladder.json")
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
        log_frames = self.experience.due(self.ticks)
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
                if summary.get("reason") == "scene_advance":
                    self.scene_advances += 1
                    key = "-".join(str(v) for v in state.scene)
                    self.first_advance_tick.setdefault(key, self.ticks)
                    log(f"SCENE ADVANCE -> {state.scene} "
                        f"(entry #{self.scene_counts.counts.get(state.scene)},"
                        f" tick {self.ticks})")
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
            # `played`, not `phase`: phase already reads LOAD on the
            # decision an episode ended, which is exactly the decision
            # that entered a new scene and is worth remembering.
            if not batch.played[index]:
                continue
            if log_frames:
                self.experience.record(self.env.last_native_frame(index),
                                       state, self.ticks, index)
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
            if provenance == "new_scene":
                log(f"minted first savestate in scene {state.scene}")
        self._maybe_nominate()

    # -- the bridge --------------------------------------------------------
    def _nomination_scene(self) -> tuple | None:
        """Which scene to ask about: the newest one we know enough about.

        Deepest-first is the only ordering available without game
        knowledge, and it is the right one: the most recently discovered
        scene is the frontier of the scene graph.
        """

        minimum = int(self.config.nominate_min_frames)
        counts = self.deck_scene_counts
        deep_first = list(reversed(self.deck_order))
        unrunged = [scene for scene in deep_first
                    if counts.get(scene, 0) >= minimum
                    and self.ladder.rung_for(scene) is None]
        if unrunged:
            return unrunged[0]
        runged = [scene for scene in deep_first
                  if counts.get(scene, 0) >= minimum]
        return runged[0] if runged else None

    def _maybe_nominate(self) -> None:
        rung = self.nominator.collect()
        if rung is not None:
            self.ladder.set_rung(rung)
            self._sync_tasks()
            log(f"RUNG scene={rung.scene} '{rung.label[:60]}' "
                f"<- {rung.source}")
            self.metrics.write({"kind": "rung", "tick": self.ticks,
                                **rung.meta()})
            self.ladder.save(self.run_dir / "ladder.json")
        if self.ticks - self.last_nominate_tick \
                < int(self.config.nominate_every_ticks):
            return
        if self.nominator.busy:
            return
        deck = ExperienceDeck.load(self.run_dir / "experience")
        self.deck_scene_counts = deck.scenes()
        self.deck_order = deck.discovery_order()
        scene = self._nomination_scene()
        if scene is None:
            return
        self.last_nominate_tick = self.ticks
        if self.nominator.request(deck, scene, self.session_origin,
                                  seed=self.config.seed + self.ticks):
            log(f"nomination requested for scene {scene} "
                f"({self.deck_scene_counts.get(scene, 0)} frames, "
                f"{self.config.nominator})")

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
            "scenes": self.scene_counts.scenes,
            "scene_advances": self.scene_advances,
            "field_mean": (round(self.env.field_sum
                                 / max(1, self.env.field_steps), 4)
                           if self.env.field_steps else None),
            "rungs": len(self.ladder.rungs),
            "frames_logged": self.experience.count,
            "restarts": self.env.restarts,
            "phases": list(self.env.phases()),
            **{k: v for k, v in self.last_train_metrics.items()},
        }
        self.metrics.write(row)
        log(f"t={self.ticks} play={self.play_ticks} "
            f"env_steps={self.agent.env_steps} "
            f"train={self.agent.train_steps} eps={self.episodes} "
            f"ret={row['mean_return']} ring={row['ring']} "
            f"cells={row['novelty_cells']} scenes={row['scenes']} "
            f"adv={self.scene_advances} rungs={row['rungs']} "
            f"wm={self.last_train_metrics.get('wm_loss')}")

    def _finish(self, started: float) -> dict:
        try:
            if self.agent.train_steps > 0:
                self.checkpoint()
            else:
                self.shared_ring.save(self.run_dir / "rings" / EXPLORE_TASK)
                self.ladder.save(self.run_dir / "ladder.json")
                self._save_director()
        except Exception as error:
            log(f"final checkpoint failed: {error}")
        try:
            self.experience.close()
            (self.run_dir / "bridge.json").write_text(json.dumps({
                "nominator": self.config.nominator,
                "requests": self.nominator.requests,
                "completions": self.nominator.completions,
                "failures": self.nominator.failures,
                "reports": self.nominator.reports,
            }, indent=1, default=str), encoding="utf-8")
        except Exception as error:
            log(f"bridge report failed: {error}")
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
            # The headline of the with/without comparison.
            "nominator": self.config.nominator,
            "potential": (None if self.potential is None else {
                "statement": self.potential.statement,
                "weight": float(self.config.reward_field_weight),
                "path": self.config.potential_path,
                "fit": self.potential.stats,
                "mean_value": (round(self.env.field_sum
                                     / max(1, self.env.field_steps), 4)),
                "evaluations": self.env.field_steps,
                "failures": self.env.field_failures}),
            "scene_advances": self.scene_advances,
            "scenes_visited": self.scene_counts.meta(),
            "first_advance_tick": self.first_advance_tick,
            "rungs": [rung.meta() for rung in self.ladder.rungs.values()],
            "nominations": {"requested": self.nominator.requests,
                            "completed": self.nominator.completions,
                            "failed": self.nominator.failures},
            "frames_logged": self.experience.count,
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
            f"{summary['episodes']} episodes, "
            f"{summary['scene_advances']} scene advances "
            f"({self.config.nominator})")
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
