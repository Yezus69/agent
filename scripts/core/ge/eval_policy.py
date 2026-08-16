"""Evaluate a cloned policy from FRESH BOOTS, pixels only, and film it.

No savestates, no archive, no telemetry in the policy's input: boot,
reset-script to the world, then the policy acts from the 96px frame at
decision rate for a fixed budget. Native frames and evaluator-side
telemetry are recorded per decision; a control arm (--arm babble) runs
the same protocol with sticky random actions. The comparison
BC-checkpoint-vs-babble, repeated as the archive grows, is the
improvement-with-experience measurement.

Usage (the emulator fleet must be free -- one pool per machine):
  python scripts/core/ge/eval_policy.py --run runs/ge/main \
      --checkpoint runs/ge/main/bc/bc-latest.pt --out runs/ge/main/eval/<tag> \
      [--envs 4] [--ticks 1500] [--temperature 0.8] [--video]
  python scripts/core/ge/eval_policy.py --run runs/ge/main --arm babble ...
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts" / "core"))

from PIL import Image

from rl.adapter import GameState, load_adapter
from rl.config import Config
from rl.ring2 import Ring2Sample
from sm64rl.env.actions import FactoredAction
from sm64rl.env.env_pool import ControllerState
from sm64rl.env.eval_process_factory import (
    EvalSavestateEnvironmentPool, EvalSavestateSm64ProcessFactory)
from sm64rl.env.process_factory import BootLineageLedger
from sm64rl.env.telemetry import parse_telem_v1

from ge.babble import Babble
from ge.explore import (HEADS, NEUTRAL, NEUTRAL_IDX, Tap,
                        action_from_indices, jpg_bytes)


def log(message: str) -> None:
    print(f"[eval {time.strftime('%H:%M:%S')}] {message}", flush=True)


def downscale96(frame: np.ndarray) -> np.ndarray:
    image = Image.fromarray(np.asarray(frame, dtype=np.uint8), mode="RGB")
    return np.asarray(image.resize((96, 96), Image.BILINEAR), dtype=np.uint8)


def main(argv: list[str]) -> int:
    def arg(name: str, default=None):
        return argv[argv.index(name) + 1] if name in argv else default

    out = Path(arg("--out"))
    checkpoint = arg("--checkpoint")
    arm = arg("--arm", "bc" if checkpoint else "babble")
    n_envs = int(arg("--envs", 4))
    ticks = int(arg("--ticks", 1500))
    temperature = float(arg("--temperature", 0.8))
    seed = int(arg("--seed", 21))
    video = "--video" in argv
    out.mkdir(parents=True, exist_ok=True)

    config = Config()
    adapter = load_adapter(config.game)
    masked = set(adapter.policy_action_mask.keys())

    model = None
    device = None
    if checkpoint:
        import torch
        from ge.bc import PolicyNet
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        blob = torch.load(checkpoint, map_location=device, weights_only=False)
        model = PolicyNet().to(device)
        model.load_state_dict(blob["model"])
        model.eval()
        log(f"policy: {checkpoint} ({blob.get('rollouts')} rollouts, "
            f"{blob.get('pairs')} pairs)")

    babbles = [Babble(HEADS, NEUTRAL_IDX, masked,
                      np.random.default_rng(seed * 331 + i))
               for i in range(n_envs)]

    root = out / "env"
    root.mkdir(parents=True, exist_ok=True)
    factory = EvalSavestateSm64ProcessFactory(
        REPO, connect_timeout_seconds=float(config.connect_timeout_s))
    ledger = BootLineageLedger(root / "boot-lineages.jsonl")
    tap = Tap()
    pool = EvalSavestateEnvironmentPool.for_size(
        root / "instances", size=n_envs, process_factory=factory,
        lineage_factory=ledger.mint,
        receive_timeout_seconds=float(config.transport_watchdog_s),
        sealed_telemetry_callback=tap)

    scripts = [adapter.new_reset_script(config) for _ in range(n_envs)]
    for i, script in enumerate(scripts):
        script.seed = seed * 131 + i
        script.reset()

    states = [GameState.invalid(n_counters=1, n_channels=3)
              for _ in range(n_envs)]
    playing = [False] * n_envs
    played = [0] * n_envs
    series: list[list[dict]] = [[] for _ in range(n_envs)]
    frame_dirs = []
    for i in range(n_envs):
        d = out / "frames" / f"e{i:02d}"
        if video:
            d.mkdir(parents=True, exist_ok=True)
        frame_dirs.append(d)

    log(f"fleet up: {n_envs} boots, arm={arm}")
    last_obs: list = [None] * n_envs
    pool.start()
    try:
        budget = int(config.reset_max_ticks) * 3 + ticks + 200
        for _ in range(budget):
            actions = []
            obs_index = []
            for i in range(n_envs):
                if not playing[i]:
                    actions.append(scripts[i].act(states[i]))
                elif played[i] >= ticks:
                    actions.append(NEUTRAL)
                elif model is not None and last_obs[i] is not None:
                    actions.append(None)   # filled after the batch forward
                    obs_index.append(i)
                else:
                    actions.append(action_from_indices(babbles[i].next()))
            if obs_index:
                import torch
                x = torch.from_numpy(np.stack(
                    [last_obs[i] for i in obs_index])).permute(0, 3, 1, 2) \
                    .float().to(device)
                picks = model.act(x, temperature=temperature)
                for bi, i in enumerate(obs_index):
                    row = {name: int(picks[name][bi]) for name in picks}
                    row["Start"] = 0
                    actions[i] = action_from_indices(row)

            controls = [ControllerState.from_factored_action(a.as_dict())
                        for a in actions]
            results = pool.step(controls)
            telem = tap.drain()
            for i, result in enumerate(results):
                has_frame = (result.loss_mask == 1.0
                             and result.pixels is not None)
                parsed = telem.get(i)
                if not has_frame or parsed is None:
                    continue
                states[i] = adapter.read(Ring2Sample.from_telem_v1(parsed))
                last_obs[i] = downscale96(result.pixels)
                if not playing[i]:
                    if scripts[i].done and not scripts[i].failed:
                        playing[i] = True
                        log(f"e{i}: in world after "
                            f"{scripts[i].report()['ticks']} decisions")
                    elif scripts[i].failed:
                        scripts[i].reset()
                    continue
                if played[i] < ticks:
                    played[i] += 1
                    if video:
                        Image.fromarray(result.pixels).save(
                            frame_dirs[i] / f"f{played[i]:05d}.jpg",
                            quality=90)
                    state = states[i]
                    series[i].append({
                        "t": played[i],
                        "pos": ([float(v) for v in state.position]
                                if state.valid else None),
                        "scene": ([int(v) for v in state.scene]
                                  if state.valid else None),
                        "alive": bool(state.alive),
                    })
            if all(playing) and all(played[i] >= ticks
                                    for i in range(n_envs)):
                break
    finally:
        try:
            pool.close()
        except Exception as error:
            log(f"pool close: {error}")

    rows = []
    for i in range(n_envs):
        pts = [r for r in series[i] if r["pos"]]
        if not pts:
            rows.append({"env": i, "reached_world": False})
            continue
        first = np.array(pts[0]["pos"])
        disp = [float(np.linalg.norm(np.array(r["pos"]) - first))
                for r in pts]
        scenes = []
        for r in pts:
            key = "-".join(str(v) for v in (r["scene"] or []))
            if key and (not scenes or scenes[-1] != key):
                scenes.append(key)
        rows.append({
            "env": i, "reached_world": True, "decisions": len(pts),
            "max_displacement": round(max(disp), 1),
            "final_displacement": round(disp[-1], 1),
            "path_length": round(float(np.sum(np.abs(np.diff(disp)))), 1),
            "scenes_visited": scenes,
            "deaths": sum(1 for a, b in zip(pts, pts[1:])
                          if a["alive"] and not b["alive"]),
        })
    report = {
        "module": "ge.eval_policy", "arm": arm,
        "checkpoint": checkpoint, "temperature": temperature,
        "ticks": ticks, "n_envs": n_envs,
        "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "median_max_displacement": (round(float(np.median(
            [r["max_displacement"] for r in rows
             if r.get("reached_world")])), 1) if rows else None),
        # the currency that still measures once the frontier moves
        # indoors: displacement saturates inside rooms and courses
        # (bc-t5, 2026-08-16), scene changes do not
        "median_scenes_visited": (round(float(np.median(
            [len(set(r["scenes_visited"])) for r in rows
             if r.get("reached_world")])), 1)
            if any(r.get("reached_world") for r in rows) else None),
        "scene_change_rate": (round(sum(
            1 for r in rows
            if r.get("reached_world")
            and len(set(r["scenes_visited"])) > 1)
            / max(1, sum(1 for r in rows if r.get("reached_world"))), 3)),
        "rows": rows,
        "disclosure": "fresh boots, pixels-only policy input; telemetry "
                      "used evaluator-side for scoring only",
    }
    (out / "eval.json").write_text(json.dumps(report, indent=1),
                                   encoding="ascii")
    log(json.dumps({k: v for k, v in report.items() if k != "rows"}))
    if video:
        for i in range(n_envs):
            if any(frame_dirs[i].glob("f*.jpg")):
                subprocess.run(
                    ["ffmpeg", "-y", "-framerate", "10",
                     "-i", str(frame_dirs[i] / "f%05d.jpg"),
                     "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23",
                     str(out / f"e{i:02d}.mp4")],
                    check=True, capture_output=True)
        log("videos written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
