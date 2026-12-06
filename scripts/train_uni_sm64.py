"""Universal Zero-Heuristic UniAgent on Sparse-Reward SM64 (EXACT SAME UniTrainer as BallToss!).

Strict H1-H7 & D087 compliance:
  - ZERO Polar Jacobian R, ZERO hardcoded ReturnController, ZERO FrontierExplorer,
    ZERO Tier 1/2/3/4, ZERO had_hub_water, ZERO in_interior, ZERO seen_clean_fade, ZERO bridges!
  - Telemetry is strictly for diagnostic eval logging (never enters any reward, memory, or promotion).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from couch.adapter.fleet import make as make_sm64_fleet
from couch.adapter.sm64 import BUTTONS as SM64_BUTTONS
from couch.brain.hud_sense import FastGpuHud
from couch.brain.uni import UniArm, UniTrainer
from couch.brain.vge.motor import STILL
from couch.configs import load as load_cfg


def eval_frozen_sm64(
    ckpt: Path,
    out_dir: Path,
    tag: str,
    buttons: tuple[str, ...],
    allowed: np.ndarray,
    device: torch.device,
    seed: int = 991501,
    bodies: int = 4,
    ticks: int = 1800,
) -> dict:
    env = make_sm64_fleet(bodies, out_dir / f"eval_{tag}_sims", seed, shards=min(4, bodies), buttons=buttons, prefix=(15, 25), gpus=(1,))
    arm = UniArm(ckpt=str(ckpt), buttons=buttons, allowed=allowed, device=str(device), seed=seed + 1, game="sm64", use_hud=True)
    arm.reset(bodies)

    l6_hit = np.zeros(bodies, dtype=bool)
    lobby_hit = np.zeros(bodies, dtype=bool)
    paint_hit = np.zeros(bodies, dtype=bool)
    l9_hit = np.zeros(bodies, dtype=bool)
    max_y_bob = np.full(bodies, -1e9, dtype=np.float32)
    max_stars = 0
    water_t = blk_t = a_press = b_press = stage_px_t = 0
    uniq_cls: list[np.ndarray] = []
    snaps = [[] for _ in range(bodies)]
    snap_every = max(1, ticks // 10)
    idx_a, idx_b = buttons.index("A"), buttons.index("B")

    try:
        frs = env.initial_frames().copy()
        arm.warm(frs)
        t0 = time.perf_counter()
        prev_xy = None
        for t in range(ticks):
            first = env.dones() | (t == 0)
            tel = env.telem()
            cur_xy = np.stack([tel["x"], tel["z"]], axis=-1).astype(np.float32)
            disp_xy = np.full(bodies, 99.0, dtype=np.float32) if prev_xy is None else np.linalg.norm(cur_xy - prev_xy, axis=-1)
            disp_xy = np.where(first, 99.0, disp_xy)
            prev_xy = cur_xy.copy()

            pad = arm.act(frs, first=first, temp=0.35)
            if (t % 10 == 0) and (arm.eye is not None) and (arm.eye.cls_ring is not None):
                idx_r = (arm.eye.cls_ring_idx - 1) % 300
                c_now = arm.eye.cls_ring[:, idx_r].cpu().numpy()
                for b in range(bodies):
                    if not uniq_cls or float(np.max(np.stack(uniq_cls) @ c_now[b])) < 0.88:
                        if len(uniq_cls) < 256:
                            uniq_cls.append(c_now[b].copy())
            if arm.hud is not None and hasattr(arm.hud, "_c_shown"):
                if arm.hud._c_shown[:, 1].any():
                    stage_px_t += int(arm.hud._c_shown[:, 1].sum())

            a_press += int(pad[:, 1 + idx_a].sum())
            b_press += int(pad[:, 1 + idx_b].sum())
            for b in range(bodies):
                lv = int(tel["level"][b])
                if lv == 6:
                    l6_hit[b] = True
                    if float(tel["x"][b]) < -1100.0:
                        lobby_hit[b] = True
                    if float(tel["x"][b]) < -3500.0:
                        paint_hit[b] = True
                if lv == 9:
                    l9_hit[b] = True
                    max_y_bob[b] = max(max_y_bob[b], float(tel["y"][b]))
                max_stars = max(max_stars, int(tel["stars"][b]))
                if (int(tel["action"][b]) & 0xC0) == 0xC0:
                    water_t += 1
                if float(disp_xy[b]) < 4.0 and pad[b, 0] != STILL:
                    blk_t += 1

            if t % snap_every == 0 or t == ticks - 1:
                for b in range(bodies):
                    im = Image.fromarray(frs[b].copy())
                    dr = ImageDraw.Draw(im)
                    dr.rectangle([0, 0, 320, 14], fill=(0, 0, 0))
                    dr.text((3, 1), f"b{b} t{t} L{int(tel['level'][b])} y={float(tel['y'][b]):.0f} st={int(tel['stars'][b])}", fill=(255, 255, 255))
                    snaps[b].append(im)
            frs = env.step(pad).copy()
        dt = time.perf_counter() - t0
    finally:
        arm.close()
        env.close()

    w, h_im = snaps[0][0].size
    canvas = Image.new("RGB", (len(snaps[0]) * w, bodies * h_im))
    for r, row in enumerate(snaps):
        for c, im in enumerate(row):
            canvas.paste(im, (c * w, r * h_im))
    canvas.save(out_dir / f"eval_{tag}_frozen.jpg", quality=88)

    tot = float(bodies * ticks)
    best_y = float(max(max_y_bob)) if (max_y_bob > -1e8).any() else 0.0
    px_score = round(
        0.15 * stage_px_t + 0.06 * len(uniq_cls) - 8.0 * max(0.0, (a_press / tot) - 0.12) - 8.0 * max(0.0, (b_press / tot) - 0.12),
        3,
    )
    return {
        "tag": tag,
        "L6": int(l6_hit.sum()),
        "lobby": int(lobby_hit.sum()),
        "paint": int(paint_hit.sum()),
        "L9": int(l9_hit.sum()),
        "bodies": bodies,
        "best_y_bob": round(best_y, 1),
        "stars": int(max_stars),
        "water": round(water_t / tot, 4),
        "blk": round(blk_t / tot, 4),
        "a_rate": round(a_press / tot, 4),
        "b_rate": round(b_press / tot, 4),
        "uniq_views": len(uniq_cls),
        "px_score": px_score,
        "ms_step": round(1000.0 * dt / ticks, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--minutes", type=float, default=12.0)
    ap.add_argument("--bodies", type=int, default=16)
    ap.add_argument("--seed", type=int, default=994000)
    ap.add_argument("--eval-every-min", type=float, default=6.0)
    ap.add_argument("--vlm-url", type=str, default="http://127.0.0.1:8792")
    ap.add_argument("--vlm-model", type=str, default="Qwen/Qwen4-35B-A3B-FP8")
    ap.add_argument("--no-vlm", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_cfg("sm64")
    keep = set(cfg["action_buttons"])
    buttons = tuple(SM64_BUTTONS)
    allowed = np.array([b in keep for b in buttons], dtype=bool)
    dev = torch.device("cuda:0")

    env = make_sm64_fleet(args.bodies, out_dir / "train_sims", args.seed, shards=min(8, args.bodies), buttons=buttons, prefix=(15, 25), gpus=(1,))
    hud = FastGpuHud("sm64", args.bodies, dev)

    def outcome_fn(frs, obs, first):
        if first.any():
            hud.reset(first)
        frs_gpu = torch.from_numpy(np.ascontiguousarray(frs)).to(dev, non_blocking=True)
        return hud.step(frs, frs_gpu, first, obs["is_fade"])

    # Diagnostic-only telemetry snapshot (NEVER enters agent logic!)
    stats = {
        "ticks": 0, "cum_l6": 0, "cum_lob": 0, "cum_paint": 0, "cum_l9": 0,
        "max_y_bob": 0.0, "min_x6": 0.0, "prev_lv": np.full(args.bodies, 16, dtype=np.int32),
        "prev_lob": np.zeros(args.bodies, dtype=bool), "prev_paint": np.zeros(args.bodies, dtype=bool),
    }

    def diag_fn():
        stats["ticks"] += 1
        tel = env.telem()
        out = {}
        for b in range(args.bodies):
            lv = int(tel["level"][b])
            x, y, z = float(tel["x"][b]), float(tel["y"][b]), float(tel["z"][b])
            if lv == 6 and stats["prev_lv"][b] != 6:
                stats["cum_l6"] += 1
            if lv == 6:
                stats["min_x6"] = min(stats["min_x6"], x)
            in_lob = (lv == 6) and (x < -1100.0)
            if in_lob and not stats["prev_lob"][b]:
                stats["cum_lob"] += 1
            in_p = (lv == 6) and (x < -3500.0)
            if in_p and not stats["prev_paint"][b]:
                stats["cum_paint"] += 1
            if lv == 9 and stats["prev_lv"][b] != 9:
                stats["cum_l9"] += 1
            if lv == 9:
                stats["max_y_bob"] = max(stats["max_y_bob"], y)
            stats["prev_lv"][b] = lv
            stats["prev_lob"][b] = in_lob
            stats["prev_paint"][b] = in_p
            out[b] = {"lv": lv, "x": round(x, 0), "y": round(y, 0), "z": round(z, 0)}
        if stats["ticks"] % 200 == 0:
            l6_now = int((tel["level"] == 6).sum())
            l9_now = int((tel["level"] == 9).sum())
            print(
                f"   [sm64_diag t={stats['ticks']}] live(L6={l6_now} L9={l9_now}) "
                f"cum(L6={stats['cum_l6']} lob={stats['cum_lob']} paint={stats['cum_paint']} minX6={stats['min_x6']:.0f} L9={stats['cum_l9']} maxY={stats['max_y_bob']:.0f})",
                flush=True,
            )
        return out

    manual_goal = str(cfg.get("manual", cfg.get("goal", "Enter Peach's Castle, enter paintings into courses, climb to the summit, defeat bosses, and collect Power Stars.")))[:400]

    try:
        trainer = UniTrainer(
            env=env,
            out_dir=out_dir,
            buttons=buttons,
            allowed=allowed,
            outcome_fn=outcome_fn,
            manual_goal=manual_goal,
            device=dev,
            game="sm64",
            n_goal_bodies=max(1, args.bodies - 5),
            ep_len=2400,
            babble_ticks=200,
            vlm_url=None if args.no_vlm else args.vlm_url,
            vlm_model=args.vlm_model,
            seed=args.seed,
            diag_fn=diag_fn,
            eval_fn=lambda ck, tag: eval_frozen_sm64(ck, out_dir, tag, buttons, allowed, dev, seed=991501, bodies=4, ticks=1800),
            eval_every_min=args.eval_every_min,
        )
        trainer.run(minutes=args.minutes)
        print(f"=== SM64 DIAG SUMMARY: cum_l6={stats['cum_l6']} cum_l9={stats['cum_l9']} max_y_bob={stats['max_y_bob']:.1f} ===", flush=True)
    finally:
        hud.close()
        env.close()


if __name__ == "__main__":
    main()
