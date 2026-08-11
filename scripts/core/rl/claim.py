"""Ring-1 claim runs (architecture v3 §5, §8, rule 5).

Fresh power-on -> reset script -> the policy acts FROM PIXELS ONLY ->
scored. One result row per boot. No savestate is ever loaded here and
no reward is computed: the policy's only input is the downscaled frame
(rl.ring2.PolicyObservation), and every number in the score is produced
on the evaluator side.

Scoring is deliberately double-entry:
  telemetry   ground truth (ring-2, evaluator-side and disclosed):
              stars banked, deaths, levels visited, distance travelled;
  pixels      the retained instruments -- StarRead (E3v3: 0 false
              positives over 48.6k reads) and EyeLive death (E1: .994)
              -- which keep us honest about what is actually visible.

Arms:
  checkpoint  the learned policy from a saved checkpoint
  random      uniform factored actions -- the ring-1 random baseline
  babble      the arm-B babble distribution (the scripted BASELINE's
              own menu-clearing draw). NOT the full scripted castle-
              entry chain; that chain's fresh-boot rate is cited in the
              summary from findings.md, not re-run here.

  .venv/Scripts/python.exe scripts/core/rl/claim.py --arm random --boots 4
  .venv/Scripts/python.exe scripts/core/rl/claim.py \
      --checkpoint runs/v3/m1/checkpoints/latest.pt --boots 20
Out: runs/v3/<run>/claims/claim-<arm>-<stamp>.json
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from rl.actions import N64_ACTION_SPEC, indices_to_factored  # noqa: E402
from rl.adapter import load_adapter  # noqa: E402
from rl.config import Config, parse_set_args  # noqa: E402
from rl.games.sm64 import NEUTRAL_ACTION, random_action  # noqa: E402
from rl.reward import distance  # noqa: E402
from rl.vecenv import PHASE_DEAD, PHASE_DONE, PHASE_PLAY, VecEnv  # noqa: E402

# The standing scripted BASELINE, cited not re-run (findings.md,
# 2026-08-08): the frozen Phase-2 castle-entry chain reached the castle
# interior on 16/20 fresh boots, vs .111 for a budget-matched decoy.
SCRIPTED_BASELINE = {
    "what": "frozen scripted castle-entry chain (attempt2 + entrychain "
            "+ MenuPolicy + servo2 + point_live)",
    "fresh_boot_entry_rate": 0.800,
    "n_boots": 20,
    "null_rate": 0.111,
    "measured": "2026-08-08",
    "note": "cited from findings.md; not re-run by this runner",
}


def log(message: str) -> None:
    print(f"[claim {time.strftime('%H:%M:%S')}] {message}", flush=True)


class BootScore:
    """Evaluator-side scoring of one ring-1 boot."""

    def __init__(self, boot_id: str, arm: str) -> None:
        self.boot_id = boot_id
        self.arm = arm
        self.reached_world = False
        self.reset_ticks: int | None = None
        self.ticks = 0
        self.start_position: tuple[float, ...] | None = None
        self.max_displacement = 0.0
        self.path_length = 0.0
        self.previous_position: tuple[float, ...] | None = None
        self.scenes: list[list[int]] = []
        self.start_stars = 0
        self.max_stars = 0
        self.telemetry_deaths = 0
        self.was_dead = False
        self.pixel_star_events = 0
        self.pixel_death_events = 0
        self.pixel_instruments = False
        self.final_scene: tuple[int, ...] = ()
        self.last_death_tick = -10 ** 9
        self.last_scene_change_tick = -10 ** 9
        self.in_world_now = False

    def star_read_allowed(self) -> bool:
        """StarRead's documented gating: in-world keyframe cadence only,
        clear of a recent death or scene transition (eye.StarRead)."""

        return (self.in_world_now
                and self.ticks % 20 == 0
                and self.ticks - self.last_death_tick > 240
                and self.ticks - self.last_scene_change_tick > 60)

    def observe(self, state) -> None:
        if not state.valid:
            return
        self.ticks += 1
        self.in_world_now = bool(state.in_world)
        scene = list(state.scene)
        if not self.scenes or self.scenes[-1] != scene:
            if self.scenes:
                self.last_scene_change_tick = self.ticks
            self.scenes.append(scene)
        self.final_scene = state.scene
        if state.counters:
            if not self.reached_world:
                self.start_stars = int(state.counters[0])
            self.max_stars = max(self.max_stars, int(state.counters[0]))
        if state.in_world and not self.reached_world:
            self.reached_world = True
            self.start_position = state.position
        if state.in_world and self.start_position is not None:
            self.max_displacement = max(
                self.max_displacement,
                distance(state.position, self.start_position))
            if self.previous_position is not None:
                self.path_length += distance(state.position,
                                             self.previous_position)
            self.previous_position = state.position
        if not state.alive and not self.was_dead:
            self.telemetry_deaths += 1
            self.last_death_tick = self.ticks
        self.was_dead = not state.alive

    def row(self) -> dict:
        return {
            "boot_id": self.boot_id, "arm": self.arm,
            "reached_world": self.reached_world,
            "reset_ticks": self.reset_ticks,
            "play_ticks": self.ticks,
            "stars_start": self.start_stars,
            "stars_max": self.max_stars,
            "stars_gained": max(0, self.max_stars - self.start_stars),
            "success": bool(self.max_stars > self.start_stars),
            "telemetry_deaths": self.telemetry_deaths,
            "max_displacement": round(self.max_displacement, 1),
            "path_length": round(self.path_length, 1),
            "scenes": self.scenes,
            "final_scene": list(self.final_scene),
            "n_scene_changes": max(0, len(self.scenes) - 1),
            "pixel_instruments": self.pixel_instruments,
            "pixel_star_events": self.pixel_star_events,
            "pixel_death_events": self.pixel_death_events,
        }


class PixelInstruments:
    """StarRead + EyeLive over native frames. Degrades to nothing."""

    def __init__(self, n_envs: int, device: str | None) -> None:
        self.available = False
        self.stars = None
        self.eyes = None
        self.encoder = None
        try:
            from eye import EyeLive, StarRead
            self.stars = [StarRead() for _ in range(n_envs)]
            self.eyes = [EyeLive(device) for _ in range(n_envs)]
            if any(eye.head is None for eye in self.eyes):
                self.eyes = None
            if self.eyes is not None:
                from features import FrozenEncoder
                self.encoder = FrozenEncoder(device)
            self.available = True
        except Exception as error:  # missing weights is not fatal
            log(f"pixel instruments unavailable ({type(error).__name__}: "
                f"{error}); scoring on telemetry only")
            self.available = False

    def reset(self, index: int) -> None:
        if self.stars is not None:
            self.stars[index].reset()
        if self.eyes is not None:
            self.eyes[index].reset()

    def update(self, entries: list) -> dict:
        """entries: [(index, tick, frame, star_ok)] -> {index: (stars, deaths)}.

        Batched on purpose: one DINO forward for the whole fleet rather
        than one per instance, which otherwise dominates a claim run.

        `star_ok` carries StarRead's own usage contract (its docstring:
        "feed only in-world keyframes", reset on transition or death).
        Feeding it every tick instead produced phantom star events on
        the first claim runs of 2026-08-11 -- an instrument whose job is
        to keep the score honest has to be used the way it was gated.
        """

        out: dict[int, tuple[int, int]] = {}
        if not self.available or not entries:
            return out
        for index, tick, frame, star_ok in entries:
            stars = 0
            if self.stars is not None and frame is not None and star_ok:
                stars = int(self.stars[index].update(
                    tick, np.asarray(frame)) is not None)
            out[index] = (stars, 0)
        if self.eyes is None or self.encoder is None:
            return out
        usable = [row for row in entries if row[2] is not None]
        if not usable:
            return out
        features = self.encoder.encode(
            np.stack([np.asarray(row[2]) for row in usable]))
        for (index, tick, _frame, _star_ok), feature in zip(usable, features):
            deaths = sum(1 for event in self.eyes[index].update(tick, feature)
                         if event["type"] == "DEATH")
            out[index] = (out[index][0], deaths)
        return out


class Arm:
    """One claim actor. Every arm sees pixels only."""

    def __init__(self, name: str, config: Config, checkpoint: Path | None,
                 seed: int) -> None:
        self.name = name
        self.config = config
        self.rng = np.random.default_rng(seed)
        self.agent = None
        self.babblers = None
        self.checkpoint = checkpoint
        if name == "checkpoint":
            from rl.learner.dreamer import DreamerAgent
            if checkpoint is None:
                raise ValueError("the checkpoint arm needs --checkpoint")
            # A claim run never learns, so it needs only enough replay to
            # exist -- not the practice session's multi-gigabyte ring.
            self.agent = DreamerAgent(
                config.replace(replay_capacity=config.n_envs * 8),
                N64_ACTION_SPEC, seed=seed)
            self.agent.load(Path(checkpoint), weights_only_ok=True)
        elif name == "babble":
            from harness import ArmBBabble
            self.babblers = [ArmBBabble(seed + 17 * i)
                             for i in range(config.n_envs)]
        elif name != "random":
            raise ValueError(f"unknown claim arm {name!r}")

    def reset(self, index: int) -> None:
        if self.babblers is not None:
            from harness import ArmBBabble
            self.babblers[index] = ArmBBabble(
                int(self.rng.integers(0, 2 ** 31)))

    def act(self, batch, n_envs: int) -> list:
        if self.agent is not None:
            indices = self.agent.act(batch.obs, batch.valid, batch.is_first)
            return [indices_to_factored(indices[i]) for i in range(n_envs)]
        actions = []
        for index in range(n_envs):
            if not batch.valid[index]:
                actions.append(NEUTRAL_ACTION)
            elif self.babblers is not None:
                actions.append(self.babblers[index].draw())
            else:
                actions.append(random_action(self.rng))
        return actions

    def provenance(self) -> dict:
        return {
            "arm": self.name,
            "checkpoint": (None if self.checkpoint is None
                           else str(self.checkpoint)),
            "policy_inputs": "pixels only (rl.ring2.PolicyObservation)",
        }


def run_cycle(config: Config, adapter, arm: Arm, instruments, n_envs: int,
              root: Path, boot_prefix: str) -> list[dict]:
    """One pool of genuine power-on lineages, one claim episode each."""

    env = VecEnv(config, adapter, root=root, n_envs=n_envs,
                 episode_source="single",
                 max_episode_ticks=int(config.claim_episode_max_ticks),
                 seed=config.seed)
    scores = [BootScore(f"{boot_prefix}s{i}", arm.name) for i in range(n_envs)]
    for index in range(n_envs):
        arm.reset(index)
        if instruments is not None:
            instruments.reset(index)
    env.start()
    batch = None
    budget = (int(config.reset_max_ticks) * 3
              + int(config.claim_episode_max_ticks) + 200)
    try:
        for _ in range(budget):
            if batch is None:
                batch = env.step(None)
            else:
                batch = env.step(arm.act(batch, n_envs))
            samples = batch.telemetry.open("claim_scorer")
            pending = []
            for index in range(n_envs):
                score = scores[index]
                if batch.phase[index] == PHASE_PLAY and batch.valid[index]:
                    score.observe(adapter.read(samples[index]))
                    pending.append((index, score.ticks,
                                    env.last_native_frame(index),
                                    score.star_read_allowed()))
                if "reset_report" in batch.info[index]:
                    score.reset_ticks = batch.info[index]["reset_report"].get(
                        "ticks")
            if instruments is not None and instruments.available and pending:
                for index, (stars, deaths) in instruments.update(
                        pending).items():
                    scores[index].pixel_instruments = True
                    scores[index].pixel_star_events += stars
                    scores[index].pixel_death_events += deaths
            if all(phase in (PHASE_DONE, PHASE_DEAD)
                   for phase in batch.phase):
                break
    finally:
        env.close()
    return [score.row() for score in scores]


SHAPE_FIELDS = ("obs_size", "wm_deter", "wm_stoch", "wm_classes", "wm_units",
                "wm_cnn_depth")


def checkpoint_shape(path: Path) -> dict:
    """Adopt the checkpoint's network and observation geometry.

    A claim run must feed the policy exactly the observation it was
    trained on, so the checkpoint -- not the current defaults -- decides
    the observation size and model widths.
    """

    import torch

    saved = torch.load(Path(path), map_location="cpu", weights_only=False)
    saved_config = saved.get("config", {}) or {}
    return {field: saved_config[field] for field in SHAPE_FIELDS
            if field in saved_config}


def main(argv: list[str]) -> int:
    overrides = parse_set_args(argv)
    if "--run" in argv:
        overrides["run_name"] = argv[argv.index("--run") + 1]
    if "--arm" in argv:
        overrides["claim_policy"] = argv[argv.index("--arm") + 1]
    if "--boots" in argv:
        overrides["claim_boots"] = argv[argv.index("--boots") + 1]
    config = Config.from_overrides(overrides)
    checkpoint = (Path(argv[argv.index("--checkpoint") + 1])
                  if "--checkpoint" in argv else None)
    if checkpoint is not None and "--arm" not in argv:
        config = config.replace(claim_policy="checkpoint")
    if checkpoint is not None:
        config = config.replace(**checkpoint_shape(checkpoint))
    # A claim episode runs to its tick budget: death, a level change and
    # a star are all things to SCORE, not reasons to stop the run.
    config = config.replace(terminate_on_death=False,
                            terminate_on_scene_change=False,
                            terminate_on_counter=False)

    adapter = load_adapter(config.game)
    arm = Arm(config.claim_policy, config, checkpoint, seed=config.seed)
    device = None
    if arm.agent is not None:
        device = str(arm.agent.device)
    else:
        from rl.learner.dreamer import resolve_device
        try:
            device = resolve_device(config.device)
        except RuntimeError:
            device = "cpu"
    instruments = (PixelInstruments(config.n_envs, device)
                   if config.claim_pixel_instruments else None)

    stamp = time.strftime("%Y%m%d-%H%M%S")
    out_dir = config.run_dir / "claims"
    out_dir.mkdir(parents=True, exist_ok=True)
    scratch = out_dir / f"pools-{stamp}"

    rows: list[dict] = []
    cycle = 0
    started = time.time()
    while len(rows) < int(config.claim_boots):
        want = min(int(config.n_envs), int(config.claim_boots) - len(rows))
        log(f"cycle {cycle}: {want} fresh power-on(s), arm={arm.name}")
        cycle_rows = run_cycle(config, adapter, arm, instruments, want,
                               scratch / f"c{cycle:03d}",
                               f"claim-{stamp}-c{cycle:02d}")
        for row in cycle_rows:
            log(f"  {row['boot_id']}: world={row['reached_world']} "
                f"ticks={row['play_ticks']} stars+={row['stars_gained']} "
                f"deaths={row['telemetry_deaths']} "
                f"maxdisp={row['max_displacement']} "
                f"scenes={row['n_scene_changes']}")
        rows.extend(cycle_rows)
        cycle += 1

    reached = sum(1 for row in rows if row["reached_world"])
    successes = sum(1 for row in rows if row["success"])
    report = {
        "module": "claim", "ring": 1, "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "wall_minutes": round((time.time() - started) / 60.0, 2),
        "arm": arm.provenance(),
        "config": config.to_dict(),
        "n_boots": len(rows),
        "reached_world": reached,
        "reached_world_rate": round(reached / len(rows), 4) if rows else 0.0,
        "star_boots": successes,
        "star_rate": round(successes / len(rows), 4) if rows else 0.0,
        "median_max_displacement": (
            round(float(np.median([r["max_displacement"] for r in rows])), 1)
            if rows else None),
        "median_path_length": (
            round(float(np.median([r["path_length"] for r in rows])), 1)
            if rows else None),
        "total_scene_changes": sum(r["n_scene_changes"] for r in rows),
        "total_telemetry_deaths": sum(r["telemetry_deaths"] for r in rows),
        "total_pixel_star_events": sum(r["pixel_star_events"] for r in rows),
        "total_pixel_death_events": sum(r["pixel_death_events"] for r in rows),
        "scripted_baseline": SCRIPTED_BASELINE,
        "rows": rows,
    }
    path = out_dir / f"claim-{arm.name}-{stamp}.json"
    path.write_text(json.dumps(report, indent=1), encoding="ascii")
    print(json.dumps({k: v for k, v in report.items()
                      if k not in ("rows", "config")}, indent=1))
    log(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
