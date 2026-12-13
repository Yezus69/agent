"""Collect independent fresh-seed validation suite (fresh_cal_v1) strictly disjoint mod-65536 from all prior runs.

Contains two fresh-seed validation sets (NEVER used for training or threshold fitting!):
1. fresh_r0_probe (2 batches x 36 = 72 independent single-probe R0 launches, 50% control / 50% randomized intervention)
2. fresh_adv_challenge (2 batches x 36 = 72 independent launches: 24 passive idle, 24 camera-only sweeps, 24 action-in-place)
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from couch import adapter
from couch.adapter.base import STICK
from couch.adapter.sm64 import body_seed
from couch.brain.cawl_schema import design, draw
from couch.brain.outcome_bank import infer_controls_from_manual


def _collect_all_used_mod65536_seeds(root_dirs: list[Path]) -> set[int]:
    """Scan all config.json and *.json seed lists to guarantee 100% mod-65536 disjointness."""
    seen: set[int] = set()
    for d in root_dirs:
        if not d.exists():
            continue
        for base, dirs, files in os.walk(d):
            dirs[:] = [a for a in dirs if a not in ("sims", "telem", "__pycache__")]
            for fn in files:
                p = Path(base) / fn
                if fn == "config.json":
                    try:
                        cfg = json.loads(p.read_text())
                        if isinstance(cfg.get("seed"), int):
                            n = int(cfg.get("bodies", cfg.get("envs", 36)))
                            seen.update(body_seed(cfg["seed"], i, False) % 65536 for i in range(n))
                    except Exception:
                        pass
                elif fn in ("sample.json", "test.json", "trial.json", "frozen.json"):
                    try:
                        arr = json.loads(p.read_text())
                        if isinstance(arr, list):
                            n = 16 if fn == "frozen.json" else 36
                            for s in arr:
                                if isinstance(s, int):
                                    seen.update(body_seed(s, i, False) % 65536 for i in range(n))
                    except Exception:
                        pass
    return seen


def _draw_disjoint_seeds(seen: set[int], count: int, n_bodies: int, rng_seed: int = 20261299) -> list[int]:
    rng = np.random.default_rng(rng_seed)
    picked = []
    for _ in range(200000):
        s = int(rng.integers(1, 2**31 - 1))
        fam = {body_seed(s, i, False) % 65536 for i in range(n_bodies)}
        if fam & seen:
            continue
        seen.update(fam)
        picked.append(s)
        if len(picked) == count:
            return picked
    raise RuntimeError("Could not find enough mod-65536 disjoint seeds!")


def _collect_r0_probe_batch(
    out_dir: Path,
    seed: int,
    checkpoint: Path,
    gpu: int,
    n: int = 36,
    spread: int = 354,
    history: int = 4,
    horizon: int = 100,
    max_ticks: int = 2050,
    shards: int = 3,
):
    """Single-probe R0 washout batch matching Astra's exact isolate0/sample protocol."""
    t0 = time.time()
    game = adapter.game("sm64")
    editable = game.ACTION_MASK & ~game.META_MASK
    durations = (2, 4, 6, 8)
    rng_start, rng_dur, rng_choice = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(3))

    mod = importlib.import_module("couch.brain.continuation")
    player = mod.ContinuationArm(
        ckpt=str(checkpoint), buttons=game.BUTTONS, allowed=game.ACTION_MASK, device="cpu", seed=seed
    )
    player.reset(n)

    out_dir.mkdir(parents=True, exist_ok=False)
    win_len = history + horizon
    rgb_buf = np.zeros((win_len, n, 240, 320, 3), dtype=np.uint8)
    pad_buf = np.zeros((win_len - 1, n, len(game.BUTTONS) + 1), dtype=np.uint8)
    off_buf = np.zeros_like(pad_buf)
    first_buf = np.zeros((win_len, n), dtype=bool)
    first_buf[0] = True
    hist_fr = np.zeros((history, n, 240, 320, 3), dtype=np.uint8)
    hist_pad = np.zeros((history - 1, n, len(game.BUTTONS) + 1), dtype=np.uint8)
    hist_off = np.zeros_like(hist_pad)

    onset = np.full(n, -1, dtype=np.int32)
    lag = rng_start.integers(spread + 1, size=n)
    dec_t = np.full(n, -1, dtype=np.int32)
    step_after = np.full(n, -1, dtype=np.int32)
    done = np.zeros(n, dtype=bool)

    holds = np.zeros(n, dtype=np.int16)
    actions = np.zeros(n, dtype=np.int16)
    forced_pad = np.zeros((n, len(game.BUTTONS) + 1), dtype=np.uint8)
    # Pre-build editable single-factor candidate table matching cawl_schema
    from couch.brain.cawl_schema import alternatives as make_candidates

    env = game.fleet(n, out_dir / "sims", seed, rt=False, gpus=(gpu,), shards=shards)
    try:
        frame = env.initial_frames()
        first_cur = np.ones(n, dtype=bool)
        for t in range(max_ticks):
            hist_fr = np.roll(hist_fr, -1, axis=0)
            hist_fr[-1] = frame
            request = player.act(frame, first_cur.copy())
            request[:, 1:] *= game.ACTION_MASK
            onset[(onset < 0) & getattr(player, "arrived")] = t

            can_start = (
                (dec_t < 0)
                & (onset >= 0)
                & (t - onset >= lag)
                & (~request[:, 1:][:, game.META_MASK].any(1))
                & (t >= history)
            )
            starts_b = np.flatnonzero(can_start)
            if len(starts_b):
                h_draw = rng_dur.choice(durations, size=len(starts_b)).astype(np.int16)
                opts = make_candidates(request[starts_b], editable)
                mu = design(len(starts_b), editable, 0.5)
                picks = draw(mu, rng_choice).astype(np.int16)
                for idx_i, b in enumerate(starts_b):
                    dec_t[b] = t
                    step_after[b] = 0
                    holds[b] = h_draw[idx_i]
                    actions[b] = picks[idx_i]
                    forced_pad[b] = opts[idx_i, picks[idx_i]]
                    rgb_buf[:history, b] = hist_fr[:, b]
                    pad_buf[: history - 1, b] = hist_pad[:, b]
                    off_buf[: history - 1, b] = hist_off[:, b]

            exec_pad = request.copy()
            for b in range(n):
                if 0 <= step_after[b] < holds[b] and actions[b] > 0:
                    exec_pad[b] = forced_pad[b]
                elif done[b]:
                    exec_pad[b] = 0
                    exec_pad[b, 0] = STICK["center"]

            hist_pad = np.roll(hist_pad, -1, axis=0)
            hist_pad[-1] = exec_pad
            hist_off = np.roll(hist_off, -1, axis=0)
            hist_off[-1] = request

            frame = env.step(exec_pad)
            dones = env.dones()
            first_cur = dones
            if hasattr(player, "observe"):
                player.observe(exec_pad.copy())

            for b in range(n):
                if 0 <= step_after[b] < horizon:
                    idx = history - 1 + step_after[b]
                    pad_buf[idx, b] = exec_pad[b]
                    off_buf[idx, b] = request[b]
                    rgb_buf[idx + 1, b] = frame[b]
                    first_buf[idx + 1, b] = dones[b]
                    step_after[b] += 1
                    if step_after[b] == horizon:
                        done[b] = True

            if done.all():
                break
    finally:
        env.close()

    vb = np.flatnonzero(done)
    np.save(out_dir / "rgb.npy", rgb_buf[:, vb])
    np.savez_compressed(
        out_dir / "transitions.npz",
        pad=pad_buf[:, vb],
        offered=off_buf[:, vb],
        first=first_buf[:, vb],
        tick=np.full(len(vb), history - 1, dtype=np.int32),
        hold=holds[vb],
        action=actions[vb],
        dec_t=dec_t[vb],
        lag=lag[vb],
    )
    cfg = {
        "purpose": "fresh_cal_v1 independent single-probe R0 validation batch (mod-65536 seed disjoint)",
        "checkpoint": str(checkpoint),
        "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "seed": seed,
        "bodies": len(vb),
        "interventions": int((actions[vb] > 0).sum()),
        "controls": int((actions[vb] == 0).sum()),
        "spread": spread,
        "buttons": list(game.BUTTONS),
    }
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    print(f"[fresh_r0_probe] {out_dir.name}: {len(vb)}/{n} (ctrl={cfg['controls']}, int={cfg['interventions']}) in {time.time()-t0:.1f}s", flush=True)


def _collect_adv_batch(
    out_dir: Path,
    seed: int,
    checkpoint: Path,
    gpu: int,
    inferred: dict,
    n: int = 36,
    spread: int = 354,
    history: int = 4,
    horizon: int = 100,
    max_ticks: int = 2050,
    shards: int = 3,
):
    """36-launch fresh adversarial batch: 12 idle, 12 camera-only sweeps, 12 jump/action-in-place."""
    t0 = time.time()
    game = adapter.game("sm64")
    buttons = list(game.BUTTONS)
    editable_names = [b for b, ed in zip(buttons, (game.ACTION_MASK & ~game.META_MASK).tolist()) if ed]
    view_cols = [buttons.index(b) + 1 for b in inferred["view_buttons"] if b in editable_names]
    act_cols = [buttons.index(b) + 1 for b in inferred["action_meta_buttons"] if b in editable_names]

    rng_start, rng_act = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(2))
    mod = importlib.import_module("couch.brain.continuation")
    player = mod.ContinuationArm(
        ckpt=str(checkpoint), buttons=game.BUTTONS, allowed=game.ACTION_MASK, device="cpu", seed=seed
    )
    player.reset(n)

    out_dir.mkdir(parents=True, exist_ok=False)
    win_len = history + horizon
    rgb_buf = np.zeros((win_len, n, 240, 320, 3), dtype=np.uint8)
    pad_buf = np.zeros((win_len - 1, n, len(buttons) + 1), dtype=np.uint8)
    first_buf = np.zeros((win_len, n), dtype=bool)
    first_buf[0] = True
    hist_fr = np.zeros((history, n, 240, 320, 3), dtype=np.uint8)
    hist_pad = np.zeros((history - 1, n, len(buttons) + 1), dtype=np.uint8)

    onset = np.full(n, -1, dtype=np.int32)
    lag = rng_start.integers(spread + 1, size=n)
    dec_t = np.full(n, -1, dtype=np.int32)
    step_after = np.full(n, -1, dtype=np.int32)
    done = np.zeros(n, dtype=bool)

    # 0..11 = idle (arm 0), 12..23 = camera sweeps (arm 1), 24..35 = action-in-place (arm 2)
    arm_type = np.array([0] * 12 + [1] * 12 + [2] * (n - 24), dtype=np.int16)
    sched = np.zeros((horizon, n, len(buttons) + 1), dtype=np.uint8)
    sched[:, :, 0] = STICK["center"]
    for b in range(n):
        if arm_type[b] == 0:
            continue
        k = 0
        while k < horizon:
            dur = int(rng_act.integers(3, 12))
            end = min(horizon, k + dur)
            if arm_type[b] == 1 and view_cols:
                c = int(rng_act.integers(0, len(view_cols) + 1))
                if c < len(view_cols):
                    sched[k:end, b, view_cols[c]] = 1
            elif arm_type[b] == 2:
                u = float(rng_act.random())
                if u < 0.65 and act_cols:
                    sched[k:end, b, act_cols[int(rng_act.integers(0, len(act_cols)))]] = 1
                elif u < 0.85 and view_cols:
                    sched[k:end, b, view_cols[int(rng_act.integers(0, len(view_cols)))]] = 1
            k = end

    env = game.fleet(n, out_dir / "sims", seed, rt=False, gpus=(gpu,), shards=shards)
    try:
        frame = env.initial_frames()
        first_cur = np.ones(n, dtype=bool)
        for t in range(max_ticks):
            hist_fr = np.roll(hist_fr, -1, axis=0)
            hist_fr[-1] = frame
            request = player.act(frame, first_cur.copy())
            request[:, 1:] *= game.ACTION_MASK
            onset[(onset < 0) & getattr(player, "arrived")] = t

            can_start = (
                (dec_t < 0)
                & (onset >= 0)
                & (t - onset >= lag)
                & (~request[:, 1:][:, game.META_MASK].any(1))
                & (t >= history)
            )
            for b in np.flatnonzero(can_start):
                dec_t[b] = t
                step_after[b] = 0
                rgb_buf[:history, b] = hist_fr[:, b]
                pad_buf[: history - 1, b] = hist_pad[:, b]

            exec_pad = request.copy()
            for b in range(n):
                if 0 <= step_after[b] < horizon:
                    exec_pad[b] = sched[step_after[b], b]
                elif done[b]:
                    exec_pad[b] = 0
                    exec_pad[b, 0] = STICK["center"]

            hist_pad = np.roll(hist_pad, -1, axis=0)
            hist_pad[-1] = exec_pad
            frame = env.step(exec_pad)
            dones = env.dones()
            first_cur = dones
            if hasattr(player, "observe"):
                player.observe(exec_pad.copy())

            for b in range(n):
                if 0 <= step_after[b] < horizon:
                    idx = history - 1 + step_after[b]
                    pad_buf[idx, b] = exec_pad[b]
                    rgb_buf[idx + 1, b] = frame[b]
                    first_buf[idx + 1, b] = dones[b]
                    step_after[b] += 1
                    if step_after[b] == horizon:
                        done[b] = True

            if done.all():
                break
    finally:
        env.close()

    vb = np.flatnonzero(done)
    np.save(out_dir / "rgb.npy", rgb_buf[:, vb])
    np.savez_compressed(
        out_dir / "transitions.npz",
        pad=pad_buf[:, vb],
        first=first_buf[:, vb],
        tick=np.full(len(vb), history - 1, dtype=np.int32),
        arm_type=arm_type[vb],
        dec_t=dec_t[vb],
        lag=lag[vb],
    )
    cfg = {
        "purpose": "fresh_cal_v1 independent adversarial validation (0=idle, 1=camera_sweep, 2=action_inplace)",
        "checkpoint": str(checkpoint),
        "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "seed": seed,
        "bodies": len(vb),
        "counts_idle_cam_inp": [int((arm_type[vb] == k).sum()) for k in (0, 1, 2)],
        "inferred_controls": inferred,
        "buttons": buttons,
    }
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    print(f"[fresh_adv] {out_dir.name}: {len(vb)}/{n} (idle/cam/inp={cfg['counts_idle_cam_inp']}) in {time.time()-t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("/home/yezus/agent/runs/lab/C1-effects/20261212/fresh_cal_v1"))
    ap.add_argument("--checkpoint", type=Path, default=Path("/home/yezus/agent/runs/lab/G7-practice/20261212/guarded/latest.pt"))
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    lab_root = Path("/home/yezus/agent/runs/lab")
    seen = _collect_all_used_mod65536_seeds([lab_root / "C1-effects", lab_root / "G6-traverse", lab_root / "G7-practice", lab_root / "G11-hypotheses"])
    seeds = _draw_disjoint_seeds(seen, count=4, n_bodies=36)
    (args.out / "seeds.json").write_text(
        json.dumps({"r0_probe": seeds[:2], "adv_challenge": seeds[2:], "prior_mod65536_count": len(seen) - 4 * 36}, indent=2) + "\n"
    )
    print(f"[fresh_cal_v1] drew 4 mod-65536 disjoint seeds (prior={len(seen)-144}): {seeds}", flush=True)

    game = adapter.game("sm64")
    inferred = infer_controls_from_manual("sm64", list(game.BUTTONS))

    for idx, s in enumerate(seeds[:2]):
        _collect_r0_probe_batch(args.out / f"r0_probe_b{idx:02d}", s, args.checkpoint, args.gpu)
    for idx, s in enumerate(seeds[2:]):
        _collect_adv_batch(args.out / f"adv_b{idx:02d}", s, args.checkpoint, args.gpu, inferred)


if __name__ == "__main__":
    main()
