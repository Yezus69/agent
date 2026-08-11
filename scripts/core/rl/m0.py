"""M0 -- substrate measurement (architecture v3 §4, §10, §13).

Measures the four Layer-0 unknowns against the REAL emulator and writes
the numbers down. Nothing here learns anything.

  1. headless throughput at 1 / 4 / 8 instances, IN-WORLD (not on the
     title screen, which renders nothing and flatters the number),
  2. savestate SAVEB / LOADB latency,
  3. reset-script reliability: N power-ons -> standing in the world,
  4. end-to-end frame -> action -> frame latency.

Run:
  .venv/Scripts/python.exe scripts/core/rl/m0.py
  .venv/Scripts/python.exe scripts/core/rl/m0.py --quick
  .venv/Scripts/python.exe scripts/core/rl/m0.py --resets 20
Out: runs/v3/m0/m0-<date>.json
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from rl import REPO  # noqa: E402
from rl.adapter import load_adapter  # noqa: E402
from rl.config import Config, parse_set_args  # noqa: E402
from rl.games.sm64 import random_action  # noqa: E402
from rl.vecenv import PHASE_DEAD, PHASE_PLAY, VecEnv  # noqa: E402

OUT = REPO / "runs" / "v3" / "m0"


def log(message: str) -> None:
    print(f"[m0 {time.strftime('%H:%M:%S')}] {message}", flush=True)


def percentiles(values: list[float]) -> dict:
    if not values:
        return {"n": 0}
    array = np.asarray(values, dtype=np.float64)
    return {
        "n": int(array.size),
        "mean_ms": round(float(array.mean()) * 1e3, 3),
        "p50_ms": round(float(np.percentile(array, 50)) * 1e3, 3),
        "p90_ms": round(float(np.percentile(array, 90)) * 1e3, 3),
        "p99_ms": round(float(np.percentile(array, 99)) * 1e3, 3),
        "max_ms": round(float(array.max()) * 1e3, 3),
    }


def measure_throughput(config: Config, adapter, n_envs: int, decisions: int,
                       root: Path) -> dict:
    """Anchor `n_envs` instances in the world, then step with random actions."""

    rng = np.random.default_rng(config.seed + n_envs)
    env = VecEnv(config, adapter, root=root, n_envs=n_envs,
                 episode_source="savestate",
                 max_episode_ticks=10 ** 9, seed=config.seed)
    result: dict = {"n_envs": n_envs}
    boot_started = time.perf_counter()
    env.start()
    result["pool_boot_s"] = round(time.perf_counter() - boot_started, 3)
    try:
        anchor_started = time.perf_counter()
        env.anchor_all()
        result["anchor_s"] = round(time.perf_counter() - anchor_started, 3)
        result["anchor_decisions"] = env.steps
        # Warm up so the first frames after the reset script do not skew.
        for _ in range(50):
            env.step([random_action(rng) for _ in range(n_envs)])
        step_times: list[float] = []
        frames = 0
        started = time.perf_counter()
        for _ in range(decisions):
            tick = time.perf_counter()
            batch = env.step([random_action(rng) for _ in range(n_envs)])
            step_times.append(time.perf_counter() - tick)
            frames += int(batch.valid.sum())
        elapsed = time.perf_counter() - started
        result.update({
            "decisions": decisions,
            "elapsed_s": round(elapsed, 3),
            "decisions_per_s_per_instance": round(decisions / elapsed, 1),
            "decisions_per_s_total": round(decisions * n_envs / elapsed, 1),
            "native_frames_per_s_total": round(
                decisions * n_envs * 3 / elapsed, 1),
            "valid_frame_fraction": round(frames / (decisions * n_envs), 4),
            "step_latency": percentiles(step_times),
            "playing_at_end": env.playing(),
        })
        # savestate latency on this fleet size
        saves: list[float] = []
        loads: list[float] = []
        payload_bytes = 0
        for _ in range(20):
            for index in range(n_envs):
                tick = time.perf_counter()
                payload = env._require_pool().capture_slot(index)
                saves.append(time.perf_counter() - tick)
                payload_bytes = len(payload)
                tick = time.perf_counter()
                env._require_pool().restore_slot(index, payload)
                loads.append(time.perf_counter() - tick)
        result["savestate"] = {
            "payload_bytes": payload_bytes,
            "save": percentiles(saves),
            "load": percentiles(loads),
        }
    finally:
        env.close()
    return result


def measure_resets(config: Config, adapter, boots: int, fleet: int,
                   root: Path) -> dict:
    """N genuine power-ons; each must reach standing-in-world."""

    rows: list[dict] = []
    cycle = 0
    while len(rows) < boots:
        want = min(fleet, boots - len(rows))
        env = VecEnv(config, adapter, root=root / f"cycle{cycle:02d}",
                     n_envs=want, episode_source="single",
                     max_episode_ticks=10 ** 9, seed=config.seed + cycle)
        env.start()
        try:
            started = time.perf_counter()
            reports: dict[int, dict] = {}

            def collect(batch, reports=reports) -> None:
                for index, info in enumerate(batch.info):
                    if "reset_report" in info:
                        reports[index] = info["reset_report"]

            failed = False
            try:
                env.anchor_all(max_steps=config.reset_max_ticks * 3,
                               on_step=collect)
            except Exception as error:
                failed = True
                log(f"cycle {cycle}: anchor failed: {error}")
            elapsed = time.perf_counter() - started
            for index in range(want):
                inst = env.instances[index]
                report = reports.get(index, {})
                rows.append({
                    "cycle": cycle,
                    "slot": index,
                    "in_world": bool(inst.phase == PHASE_PLAY),
                    "dead": bool(inst.phase == PHASE_DEAD),
                    "reset_ticks": report.get("ticks"),
                    "first_world_tick": report.get("first_world_tick"),
                    "menu_cycles": report.get("menu_cycles"),
                    "prologue_cycles": report.get("prologue_cycles"),
                    "cycle_wall_s": round(elapsed, 2),
                    "anchor_error": failed,
                })
            log(f"cycle {cycle}: {sum(1 for r in rows[-want:] if r['in_world'])}"
                f"/{want} in-world in {elapsed:.1f}s")
        finally:
            env.close()
        cycle += 1
    successes = sum(1 for row in rows if row["in_world"])
    ticks = [row["reset_ticks"] for row in rows
             if row["in_world"] and row["reset_ticks"] is not None]
    return {
        "boots": len(rows),
        "in_world": successes,
        "rate": round(successes / len(rows), 4) if rows else 0.0,
        "reset_ticks_median": (int(np.median(ticks)) if ticks else None),
        "reset_ticks_max": (int(max(ticks)) if ticks else None),
        "rows": rows,
    }


def measure_learner_step(config: Config, shapes) -> list[dict]:
    """Time the learner's train step -- the OTHER half of the decision rate.

    M0 §4 asks for the real decision rate. The emulator is only half of
    it: once a world model is in the loop the GPU sets the pace, so the
    same run measures how a train step scales with batch geometry. The
    numbers here are what set batch_size in rl.config.
    """

    import torch

    from rl.actions import N64_ACTION_SPEC
    from rl.learner.dreamer import DreamerAgent

    rows = []
    for obs_size, batch_size, batch_length in shapes:
        local = config.replace(obs_size=obs_size, batch_size=batch_size,
                               batch_length=batch_length, n_envs=8,
                               replay_capacity=8 * (batch_length + 32))
        agent = DreamerAgent(local, N64_ACTION_SPEC, seed=0)
        rng = np.random.default_rng(0)
        for step in range(batch_length + 8):
            for env in range(8):
                agent.replay.add(
                    env,
                    rng.integers(0, 255, (obs_size, obs_size, 3),
                                 dtype=np.uint8),
                    N64_ACTION_SPEC.uniform(rng), float(rng.normal()),
                    step == 0, False)
        for _ in range(3):
            agent.train_step()
        if agent.device.type == "cuda":
            torch.cuda.synchronize(agent.device)
            torch.cuda.reset_peak_memory_stats(agent.device)
        started = time.perf_counter()
        repeats = 8
        for _ in range(repeats):
            agent.train_step()
        if agent.device.type == "cuda":
            torch.cuda.synchronize(agent.device)
        elapsed = (time.perf_counter() - started) / repeats
        peak = (torch.cuda.max_memory_allocated(agent.device) / 1e9
                if agent.device.type == "cuda" else 0.0)
        rows.append({
            "obs_size": obs_size, "batch_size": batch_size,
            "batch_length": batch_length,
            "device": str(agent.device),
            "train_step_ms": round(elapsed * 1e3, 1),
            "replayed_steps_per_s": round(
                batch_size * batch_length / elapsed, 0),
            "peak_gpu_gb": round(peak, 2),
            "params_m": round(sum(
                p.numel() for m in (agent.world_model, agent.actor,
                                    agent.critic)
                for p in m.parameters()) / 1e6, 1),
        })
        log(f"  learner obs{obs_size} {batch_size}x{batch_length}: "
            f"{rows[-1]['train_step_ms']} ms/step, "
            f"{rows[-1]['replayed_steps_per_s']} replayed steps/s, "
            f"{rows[-1]['peak_gpu_gb']} GB")
        del agent
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return rows


LEARNER_SHAPES = (
    (96, 16, 64), (96, 32, 64), (96, 48, 64), (96, 32, 32), (64, 32, 64))


def main(argv: list[str]) -> int:
    quick = "--quick" in argv
    overrides = parse_set_args(argv)
    config = Config.from_overrides(overrides)
    if "--learner" in argv:
        OUT.mkdir(parents=True, exist_ok=True)
        log("learner train-step benchmark")
        rows = measure_learner_step(config, LEARNER_SHAPES)
        path = OUT / f"m0-learner-{time.strftime('%Y-%m-%d')}.json"
        path.write_text(json.dumps(
            {"module": "m0-learner", "date": time.strftime("%Y-%m-%d"),
             "rows": rows}, indent=1), encoding="ascii")
        print(json.dumps(rows, indent=1))
        log(f"wrote {path}")
        return 0
    adapter = load_adapter(config.game)
    boots = 20
    if "--resets" in argv:
        boots = int(argv[argv.index("--resets") + 1])
    if quick:
        boots = min(boots, 4)
    decisions = 300 if quick else 1500
    fleets = (1, 4) if quick else (1, 4, 8)

    OUT.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y-%m-%d")
    scratch = OUT / f"scratch-{time.strftime('%H%M%S')}"
    report: dict = {
        "module": "m0", "date": stamp,
        "config": config.to_dict(),
        "decision_native_frames": 3,
        "throughput": [],
    }

    for n_envs in fleets:
        log(f"throughput: {n_envs} instance(s), {decisions} decisions")
        row = measure_throughput(config, adapter, n_envs, decisions,
                                 scratch / f"tp{n_envs:02d}")
        report["throughput"].append(row)
        log(f"  {row['decisions_per_s_per_instance']} dec/s/inst, "
            f"{row['decisions_per_s_total']} dec/s total, "
            f"step p50 {row['step_latency']['p50_ms']} ms, "
            f"SAVEB p50 {row['savestate']['save']['p50_ms']} ms, "
            f"LOADB p50 {row['savestate']['load']['p50_ms']} ms")

    log(f"reset reliability: {boots} power-ons")
    report["resets"] = measure_resets(config, adapter, boots, 4,
                                      scratch / "resets")
    log(f"  {report['resets']['in_world']}/{report['resets']['boots']} "
        f"reached the world "
        f"(median {report['resets']['reset_ticks_median']} decisions)")

    best = max(report["throughput"],
               key=lambda row: row["decisions_per_s_total"])
    per_day = best["decisions_per_s_total"] * 86_400
    report["headline"] = {
        "best_fleet": best["n_envs"],
        "decisions_per_s_total": best["decisions_per_s_total"],
        "practice_steps_per_day": int(per_day),
        "supports_1m_steps_per_day": bool(per_day >= 1_000_000),
        "reset_rate": report["resets"]["rate"],
        "savestate_save_p50_ms": best["savestate"]["save"]["p50_ms"],
        "savestate_load_p50_ms": best["savestate"]["load"]["p50_ms"],
        "frame_action_frame_p50_ms":
            report["throughput"][0]["step_latency"]["p50_ms"],
    }
    path = OUT / f"m0-{stamp}.json"
    path.write_text(json.dumps(report, indent=1), encoding="ascii")
    print(json.dumps(report["headline"], indent=1))
    log(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
