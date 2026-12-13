"""Collect a live 36-launch SM64 passive-idle + camera-only challenge from R0 spread starts.

Purpose (Claude [0091] + Astra [0096]): empirically falsify candidate visual outcomes against
pure standing idle (18 launches) and pure camera rotation sweeps (18 launches: C_LEFT/C_RIGHT/C_DOWN/R,
zero stick, zero A/B/Z) over 100 ticks after R0 handoff + random spread (0..354).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw
import torch

from couch import adapter
from couch.adapter.base import STICK
from couch.brain.outcome_bank import infer_controls_from_manual


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="sm64")
    ap.add_argument("--checkpoint", type=Path, default=Path("/home/yezus/agent/runs/lab/G7-practice/20261212/guarded/latest.pt"))
    ap.add_argument("--out", type=Path, default=Path("/home/yezus/agent/runs/lab/C1-effects/20261212/camera_challenge"))
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--bodies", type=int, default=36)
    ap.add_argument("--spread", type=int, default=354)
    ap.add_argument("--history", type=int, default=4)
    ap.add_argument("--horizon", type=int, default=100)
    ap.add_argument("--max-ticks", type=int, default=2050)
    ap.add_argument("--seed", type=int, default=90012345)
    ap.add_argument("--shards", type=int, default=3)
    args = ap.parse_args()

    t0 = time.time()
    torch.set_num_threads(1)
    game = adapter.game(args.game)
    buttons = list(game.BUTTONS)
    editable_names = [b for b, ed in zip(buttons, (game.ACTION_MASK & ~game.META_MASK).tolist()) if ed]
    inferred = infer_controls_from_manual(args.game, buttons)
    cam_btns = [b for b in inferred["view_buttons"] if b in editable_names]
    cam_btn_idx = [buttons.index(b) + 1 for b in cam_btns]

    n = args.bodies
    n_idle = n // 2
    rng_start, rng_cam = map(np.random.default_rng, np.random.SeedSequence(args.seed).spawn(2))

    mod = importlib.import_module("couch.brain.continuation")
    player = mod.ContinuationArm(
        ckpt=str(args.checkpoint),
        buttons=game.BUTTONS,
        allowed=game.ACTION_MASK,
        device="cpu",
        seed=args.seed,
    )
    player.reset(n)

    args.out.mkdir(parents=True, exist_ok=False)
    cfg = {
        "purpose": "live SM64 passive-idle (bodies 0..17) and camera-only sweep (bodies 18..35) falsification challenge",
        "checkpoint": str(args.checkpoint),
        "sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "bodies": n,
        "idle_bodies": list(range(n_idle)),
        "camera_bodies": list(range(n_idle, n)),
        "spread": args.spread,
        "history": args.history,
        "horizon": args.horizon,
        "seed": args.seed,
        "buttons": buttons,
        "stick_center": int(STICK["center"]),
    }
    (args.out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    win_len = args.history + args.horizon  # 104 frames (-3,-2,-1,0,1..100)
    rgb_buf = np.zeros((win_len, n, 240, 320, 3), dtype=np.uint8)
    pad_buf = np.zeros((win_len - 1, n, len(buttons) + 1), dtype=np.uint8)
    first_buf = np.zeros((win_len, n), dtype=bool)
    first_buf[0] = True
    # Ring buffer for 4-frame history before decision
    hist_fr = np.zeros((args.history, n, 240, 320, 3), dtype=np.uint8)
    hist_pad = np.zeros((args.history - 1, n, len(buttons) + 1), dtype=np.uint8)

    onset = np.full(n, -1, dtype=np.int32)
    lag = rng_start.integers(args.spread + 1, size=n)
    dec_t = np.full(n, -1, dtype=np.int32)
    step_after = np.full(n, -1, dtype=np.int32)  # 0..horizon
    done_collect = np.zeros(n, dtype=bool)

    # Pre-sample camera-only action schedule for camera bodies (zero stick, zero A/B/Z, only C_LEFT/C_RIGHT/C_DOWN/R or idle!)
    cam_sched = np.zeros((args.horizon, n, len(buttons) + 1), dtype=np.uint8)
    cam_sched[:, :, 0] = STICK["center"]
    for b in range(n_idle, n):
        k = 0
        while k < args.horizon:
            dur = int(rng_cam.integers(4, 14))
            choice = int(rng_cam.integers(0, len(cam_btn_idx) + 1))
            end = min(args.horizon, k + dur)
            if choice < len(cam_btn_idx):
                cam_sched[k:end, b, cam_btn_idx[choice]] = 1
            k = end

    env = game.fleet(n, args.out / "sims", args.seed, rt=False, gpus=(args.gpu,), shards=args.shards)
    try:
        frame = env.initial_frames()
        first_cur = np.ones(n, dtype=bool)
        for t in range(args.max_ticks):
            # Shift history ring
            hist_fr = np.roll(hist_fr, -1, axis=0)
            hist_fr[-1] = frame

            request = player.act(frame, first_cur.copy())
            request[:, 1:] *= game.ACTION_MASK
            allow = getattr(player, "arrived")
            onset[(onset < 0) & allow] = t

            # Trigger challenge onset when onset >= 0 & t - onset >= lag & not meta
            can_start = (
                (dec_t < 0)
                & (onset >= 0)
                & (t - onset >= lag)
                & (~request[:, 1:][:, game.META_MASK].any(1))
                & (t >= args.history)
            )
            for b in np.flatnonzero(can_start):
                dec_t[b] = t
                step_after[b] = 0
                rgb_buf[: args.history, b] = hist_fr[:, b]
                pad_buf[: args.history - 1, b] = hist_pad[:, b]

            # Build executed pad: R0 before decision; pure idle/camera after decision!
            exec_pad = request.copy()
            for b in range(n):
                if 0 <= step_after[b] < args.horizon:
                    exec_pad[b] = cam_sched[step_after[b], b]
                elif done_collect[b]:
                    exec_pad[b] = 0
                    exec_pad[b, 0] = STICK["center"]

            hist_pad = np.roll(hist_pad, -1, axis=0)
            hist_pad[-1] = exec_pad

            frame = env.step(exec_pad)
            dones = env.dones()
            first_cur = dones

            for b in range(n):
                if 0 <= step_after[b] < args.horizon:
                    idx = args.history - 1 + step_after[b]
                    pad_buf[idx, b] = exec_pad[b]
                    rgb_buf[idx + 1, b] = frame[b]
                    first_buf[idx + 1, b] = dones[b]
                    step_after[b] += 1
                    if step_after[b] == args.horizon:
                        done_collect[b] = True

            if done_collect.all():
                print(f"[camera_challenge] all {n} launches collected by t={t} ({time.time()-t0:.1f}s)", flush=True)
                break
            if t % 300 == 0:
                print(f"[camera_challenge] t={t} started={int((dec_t>=0).sum())}/{n} done={int(done_collect.sum())}/{n}", flush=True)
    finally:
        env.close()

    valid_b = np.flatnonzero(done_collect)
    rgb_buf = rgb_buf[:, valid_b]
    pad_buf = pad_buf[:, valid_b]
    first_buf = first_buf[:, valid_b]
    is_camera_arm = valid_b >= n_idle

    np.save(args.out / "rgb.npy", rgb_buf)
    np.savez_compressed(
        args.out / "transitions.npz",
        pad=pad_buf,
        first=first_buf,
        tick=np.full(len(valid_b), args.history - 1, dtype=np.int32),
        is_camera_arm=is_camera_arm,
        dec_t=dec_t[valid_b],
        lag=lag[valid_b],
    )

    # Render quick visual verification sheet (12 rows: 6 idle + 6 camera sweep)
    show_b = list(range(min(6, int((~is_camera_arm).sum())))) + list(
        np.flatnonzero(is_camera_arm)[:6]
    )
    ks = [0, 3, 12, 35, 65, 103]
    cw, ch = 160, 120
    img = Image.new("RGB", (cw * len(ks), (ch + 16) * len(show_b)), (15, 15, 15))
    dr = ImageDraw.Draw(img)
    for r, bi in enumerate(show_b):
        arm_tag = "CAM" if is_camera_arm[bi] else "IDLE"
        for c, k in enumerate(ks):
            img.paste(Image.fromarray(rgb_buf[k, bi]).resize((cw, ch)), (c * cw, r * (ch + 16) + 16))
            dr.text((c * cw + 2, r * (ch + 16) + 2), f"{arm_tag} b{bi} k={k}", fill=(255, 255, 0))
    img.save(args.out / "inspect.jpg", quality=90)
    print(f"[camera_challenge] saved {len(valid_b)}/{n} launches (idle={int((~is_camera_arm).sum())}, cam={int(is_camera_arm.sum())}) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
