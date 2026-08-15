"""Run a checkpoint policy live from a ring savestate and record it.

Ring-3 EVALUATOR instrument, for humans: one native frame per PLAY
decision goes to disk, with the telemetry the evaluator is allowed to
read beside it (position/scene per frame, for captions and altitude
curves). Nothing here trains, nothing writes into a practice run's own
files, and the policy sees exactly its ordinary observation (pixels,
plus a goal image when one is handed). Episodes START FROM A RESTORED
SAVESTATE, which a claim run never has -- footage from this module is
practice footage and must be labelled as such.

Game-agnostic: the ring, the goal bank and the adapter carry everything
game-specific.

Usage:
  python scripts/core/rl/showcase.py \
      --checkpoint runs/v3/<run>/checkpoints/latest.pt \
      --ring runs/v3/<run>/rings/explore \
      --out runs/v3/<run>/showcase/<name> \
      [--entry N] [--goal N] [--ticks 2400] [--episode-ticks 1200] \
      [--set key=value ...]

--entry -1 (default) starts each episode from the ring entry FARTHEST
from the previous start, cycling by the ring's own positions; --goal -1
(default) hands each episode the bank goal farthest from its start
entry, by the bank's own positions. Both rules are the farthest-point
spread the rest of this stack already uses; nobody types a coordinate.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts" / "core"))

from PIL import Image

from rl.adapter import load_adapter
from rl.claim import Arm, checkpoint_geometry, resolve_goal_dir
from rl.config import Config, parse_set_args
from rl.goals import GoalBank
from rl.rings import SavestateRing
from rl.vecenv import (EpisodeStart, VecEnv, PHASE_DEAD, PHASE_DONE,
                       PHASE_PLAY)


def log(message: str) -> None:
    print(f"[showcase {time.strftime('%H:%M:%S')}] {message}", flush=True)


def _farthest(from_position, positions: np.ndarray) -> int:
    gaps = np.linalg.norm(positions - np.asarray(from_position, dtype=np.float64),
                          axis=1)
    return int(np.argmax(gaps))


def main(argv: list[str]) -> int:
    def arg(name: str, default=None):
        return argv[argv.index(name) + 1] if name in argv else default

    checkpoint = Path(arg("--checkpoint"))
    ring_dir = Path(arg("--ring"))
    out_dir = Path(arg("--out"))
    entry_pick = int(arg("--entry", -1))
    goal_pick = int(arg("--goal", -1))
    budget_ticks = int(arg("--ticks", 2400))
    episode_ticks = int(arg("--episode-ticks", 1200))

    overrides = parse_set_args(argv)
    config = Config.from_overrides(overrides)
    config = config.replace(**checkpoint_geometry(checkpoint))
    config = config.replace(n_envs=1, claim_policy="checkpoint")

    adapter = load_adapter(config.game)
    arm = Arm("checkpoint", config, checkpoint, seed=config.seed)

    ring = SavestateRing.load(ring_dir, capacity=4096, protect_given=True)
    if ring is None or len(ring) == 0:
        raise FileNotFoundError(f"no ring at {ring_dir}")
    entries = list(ring.entries)
    positions = np.array([e.position for e in entries], dtype=np.float64)
    log(f"ring: {len(entries)} entries from {ring_dir}")

    bank = None
    goal_dir, why = resolve_goal_dir(config, checkpoint, None)
    if goal_dir is not None:
        bank = GoalBank.load(goal_dir, capacity=int(config.goal_bank_capacity))
        if bank is not None and len(bank) and arm.goal_conditioned:
            log(f"goal bank: {len(bank)} goals from {goal_dir} ({why})")
        else:
            bank = None
    if bank is None:
        log("no goal bank; the policy runs on its learned absent token")

    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "frames.jsonl"
    meta = open(meta_path, "w", encoding="ascii")

    state = {"last_start": None, "episode": 0}

    def provider(index: int) -> EpisodeStart:
        if entry_pick >= 0:
            chosen = entry_pick % len(entries)
        elif state["last_start"] is None:
            chosen = 0
        else:
            chosen = _farthest(state["last_start"], positions)
        entry = entries[chosen]
        state["last_start"] = entry.position
        state["episode"] += 1
        goal = None
        if bank is not None:
            if goal_pick >= 0:
                goal = bank.get(goal_pick % len(bank))
            else:
                goal = bank.get(_farthest(entry.position, bank.positions()))
        log(f"episode {state['episode']}: entry {chosen} "
            f"scene={list(entry.scene)} pos={[round(v) for v in entry.position]}"
            + (f" goal={goal.label or goal.source}" if goal else ""))
        return EpisodeStart(payload=entry.payload, task_id="showcase",
                            ring_id="showcase", goal=goal,
                            goal_ref=-1)

    pool_root = out_dir / "pool"
    env = VecEnv(config, adapter, root=pool_root, n_envs=1,
                 episode_source="savestate", start_provider=provider,
                 max_episode_ticks=episode_ticks, seed=config.seed)
    env.start()
    played = 0
    saved = 0
    batch = None
    hard_budget = budget_ticks + int(config.reset_max_ticks) * 3 + 400
    try:
        for _ in range(hard_budget):
            if batch is None:
                batch = env.step(None)
            else:
                batch = env.step(arm.act(batch, 1))
            samples = batch.telemetry.open("showcase")
            if batch.phase[0] == PHASE_PLAY and batch.valid[0]:
                played += 1
                frame = env.last_native_frame(0)
                if frame is not None:
                    Image.fromarray(frame).save(
                        frames_dir / f"f{played:06d}.jpg", quality=90)
                    saved += 1
                game = adapter.read(samples[0])
                meta.write(json.dumps({
                    "frame": played, "episode": state["episode"],
                    "position": [float(v) for v in game.position],
                    "scene": [int(v) for v in game.scene],
                }) + "\n")
            if played >= budget_ticks:
                break
            if all(phase in (PHASE_DONE, PHASE_DEAD) for phase in batch.phase):
                break
    finally:
        env.close()
        meta.close()
    log(f"done: {played} play decisions, {saved} frames -> {frames_dir}")
    report = {
        "module": "showcase", "ring": 3, "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "checkpoint": str(checkpoint), "ring_dir": str(ring_dir),
        "episodes": state["episode"], "play_ticks": played, "frames": saved,
        "disclosure": ("practice footage: episodes start from restored "
                       "savestates (ring 3); not a claim run"),
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=1),
                                         encoding="ascii")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
