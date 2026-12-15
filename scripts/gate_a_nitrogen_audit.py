from __future__ import annotations

import argparse
import contextlib
import io
import json
from pathlib import Path
import sys
import time
from typing import Any

import cv2
from huggingface_hub import hf_hub_download
import imageio.v3 as iio
import numpy as np
from PIL import Image
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
NITROGEN_ROOT = REPO_ROOT / "extern" / "NitroGen"
for p in (str(REPO_ROOT), str(NITROGEN_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from nitrogen.inference_session import load_model
from nitrogen.shared import BUTTON_ACTION_TOKENS

from couch.adapter.env_proto import run_realtime_episode
from couch.adapter.sm64_unified import SM64_ACTION_BUTTONS, Sm64RealtimeEnv
from couch.brain.coach import make_contact_sheet, sample_episode_indices

BTN_IDX = {name: i for i, name in enumerate(BUTTON_ACTION_TOKENS)}
SM64_LEVEL_NAMES = {
    4: "BBH",
    5: "CCM",
    6: "Castle_Inside",
    7: "HMC",
    8: "SSL",
    9: "BoB",
    10: "SL",
    11: "WDW",
    12: "JRB",
    13: "THI",
    14: "TTC",
    15: "RR",
    16: "Castle_Grounds",
    20: "PSS",
    24: "WF",
    26: "Courtyard",
}


def parse_seeds(spec: str) -> list[int]:
    seeds: list[int] = []
    for part in str(spec).split(","):
        tok = part.strip()
        if not tok:
            continue
        if ".." in tok:
            lo_s, hi_s = tok.split("..", 1)
            seeds.extend(range(int(lo_s.strip()), int(hi_s.strip()) + 1))
        else:
            seeds.append(int(tok))
    if not seeds:
        raise ValueError(f"no seeds parsed from {spec!r}")
    return seeds


def _write_mp4(path: Path, frames: np.ndarray, hz: float) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(
        path,
        np.ascontiguousarray(frames, dtype=np.uint8),
        fps=max(1, int(round(hz))),
        plugin="pyav",
        codec="libx264",
        out_pixel_format="yuv420p",
    )
    return path


class NitroGenSm64Adapter:
    """Zero-SM64-heuristic generic Xbox/PS gamepad -> N64 adapter for frozen nvidia/NitroGen."""

    def __init__(
        self,
        ckpt_path: str | Path,
        device: str = "cuda:0",
        replan_ticks: int = 3,
        steps_per_tick: int = 6,
        cfg_scale: float = 1.0,
        stick_thresh: float = 0.45,
        btn_pool: str = "max",
        invert_y: bool = True,
    ) -> None:
        self.device = torch.device(device)
        self.replan_ticks = max(1, int(replan_ticks))
        self.steps_per_tick = max(1, int(steps_per_tick))
        self.cfg_scale = float(cfg_scale)
        self.stick_thresh = float(stick_thresh)
        self.btn_pool = str(btn_pool)
        self.invert_y = bool(invert_y)

        with contextlib.redirect_stdout(io.StringIO()):
            model, tokenizer, img_proc, ckpt_config, _, _ = load_model(str(ckpt_path))
        self.model = model.to(self.device).eval()
        self.tokenizer = tokenizer
        self.img_proc = img_proc
        self.ckpt_config = ckpt_config
        self.horizon = int(ckpt_config.tokenizer_cfg.action_horizon)
        if self.replan_ticks * self.steps_per_tick > self.horizon:
            raise ValueError(
                f"replan_ticks({self.replan_ticks}) * steps_per_tick({self.steps_per_tick}) > horizon({self.horizon})"
            )

        self._queue: list[tuple[np.ndarray, np.ndarray]] = []
        self._infer_ms: list[float] = []
        self._raw_jl: list[np.ndarray] = []
        self._raw_jr: list[np.ndarray] = []
        self._raw_btn: list[np.ndarray] = []
        self._mapped_btn: list[np.ndarray] = []
        self._mapped_cont: list[np.ndarray] = []

    def reset_episode(self) -> None:
        self._queue.clear()
        self._infer_ms.clear()
        self._raw_jl.clear()
        self._raw_jr.clear()
        self._raw_btn.clear()
        self._mapped_btn.clear()
        self._mapped_cont.clear()

    def warmup(self, n: int = 4) -> float:
        dummy = np.zeros((240, 320, 3), dtype=np.uint8)
        t0 = time.perf_counter()
        for _ in range(n):
            self._predict_chunk(dummy)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return (time.perf_counter() - t0) * 1000.0 / max(1, n)

    def _predict_chunk(self, frame_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        t0 = time.perf_counter()
        resized = cv2.resize(frame_rgb, (256, 256), interpolation=cv2.INTER_AREA)
        img = Image.fromarray(resized)
        px = self.img_proc([img], return_tensors="pt")["pixel_values"].to(self.device)
        dropped = torch.zeros((1,), dtype=torch.bool, device=self.device)
        tok = self.tokenizer.encode({"frames": px, "dropped_frames": dropped, "game": None})
        batch = {}
        for k, v in tok.items():
            if isinstance(v, torch.Tensor):
                batch[k] = v.unsqueeze(0).to(self.device)
            elif isinstance(v, np.ndarray):
                batch[k] = torch.tensor(v, device=self.device).unsqueeze(0)
            else:
                batch[k] = [v]

        with torch.inference_mode():
            with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16):
                out = self.model.get_action(batch, old_layout=False)
                dec = self.tokenizer.decode(out)

        j_left = dec["j_left"].squeeze(0).float().cpu().numpy()
        j_right = dec["j_right"].squeeze(0).float().cpu().numpy()
        buttons = dec["buttons"].squeeze(0).float().cpu().numpy()
        self._infer_ms.append((time.perf_counter() - t0) * 1000.0)
        return j_left, j_right, buttons

    def _map_window(self, jl_w: np.ndarray, jr_w: np.ndarray, bt_w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        y_sign = -1.0 if self.invert_y else 1.0
        sx = float(np.clip(np.mean(jl_w[:, 0]), -1.0, 1.0))
        sy = float(np.clip(y_sign * np.mean(jl_w[:, 1]), -1.0, 1.0))
        rx = float(np.clip(np.mean(jr_w[:, 0]), -1.0, 1.0))
        ry = float(np.clip(y_sign * np.mean(jr_w[:, 1]), -1.0, 1.0))

        if self.btn_pool == "max":
            b = (np.max(bt_w, axis=0) > 0.5)
        elif self.btn_pool == "mean":
            b = (np.mean(bt_w, axis=0) >= 0.5)
        elif self.btn_pool == "first":
            b = (bt_w[0] > 0.5)
        else:
            raise ValueError(f"unknown btn_pool: {self.btn_pool}")

        # Generic modern gamepad -> N64 controller adapter (SM64_ACTION_BUTTONS = A, B, Z, C_LEFT, C_RIGHT, C_DOWN, R)
        btn = np.zeros(len(SM64_ACTION_BUTTONS), dtype=np.uint8)
        btn[0] = int(b[BTN_IDX["SOUTH"]])  # A
        btn[1] = int(b[BTN_IDX["WEST"]] or b[BTN_IDX["EAST"]])  # B
        btn[2] = int(b[BTN_IDX["LEFT_TRIGGER"]] or b[BTN_IDX["LEFT_SHOULDER"]])  # Z
        btn[3] = int((rx < -self.stick_thresh) or b[BTN_IDX["RIGHT_LEFT"]])  # C_LEFT
        btn[4] = int((rx > self.stick_thresh) or b[BTN_IDX["RIGHT_RIGHT"]])  # C_RIGHT
        btn[5] = int((ry < -self.stick_thresh) or b[BTN_IDX["RIGHT_BOTTOM"]])  # C_DOWN
        btn[6] = int(b[BTN_IDX["RIGHT_SHOULDER"]] or b[BTN_IDX["RIGHT_TRIGGER"]])  # R
        return np.array([sx, sy], dtype=np.float32), btn

    def __call__(self, frame_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if not self._queue:
            jl, jr, bt = self._predict_chunk(frame_rgb)
            self._raw_jl.append(jl)
            self._raw_jr.append(jr)
            self._raw_btn.append(bt)
            for k in range(self.replan_ticks):
                s0 = k * self.steps_per_tick
                s1 = s0 + self.steps_per_tick
                self._queue.append(self._map_window(jl[s0:s1], jr[s0:s1], bt[s0:s1]))
        cont, btn = self._queue.pop(0)
        self._mapped_cont.append(cont)
        self._mapped_btn.append(btn)
        return cont, btn

    def episode_action_stats(self) -> dict[str, Any]:
        if not self._raw_jl:
            return {}
        jl = np.concatenate(self._raw_jl, axis=0)
        jr = np.concatenate(self._raw_jr, axis=0)
        bt = np.concatenate(self._raw_btn, axis=0)
        mc = np.stack(self._mapped_cont, axis=0)
        mb = np.stack(self._mapped_btn, axis=0)
        raw_btn_rates = {
            name: round(float(bt[:, i].mean()), 4)
            for i, name in enumerate(BUTTON_ACTION_TOKENS)
            if float(bt[:, i].mean()) >= 0.005
        }
        mapped_btn_rates = {
            name: round(float(mb[:, i].mean()), 4)
            for i, name in enumerate(SM64_ACTION_BUTTONS)
        }
        return {
            "n_replans": len(self._infer_ms),
            "infer_ms_median": round(float(np.median(self._infer_ms)), 2),
            "infer_ms_p95": round(float(np.percentile(self._infer_ms, 95)), 2),
            "infer_ms_max": round(float(np.max(self._infer_ms)), 2),
            "raw_jl_mean": [round(float(jl[:, 0].mean()), 3), round(float(jl[:, 1].mean()), 3)],
            "mapped_stick_mean": [round(float(mc[:, 0].mean()), 3), round(float(mc[:, 1].mean()), 3)],
            "mapped_stick_mag_mean": round(float(np.linalg.norm(mc, axis=1).mean()), 3),
            "raw_jr_abs_mean": [round(float(np.abs(jr[:, 0]).mean()), 3), round(float(np.abs(jr[:, 1]).mean()), 3)],
            "raw_btn_rates_ge_0p5pct": raw_btn_rates,
            "mapped_btn_rates": mapped_btn_rates,
        }


def summarize_sm64_eval(infos: list[dict[str, Any]], hz: float) -> dict[str, Any]:
    levels = [int(d["level"]) for d in infos]
    xs = [float(d["x"]) for d in infos]
    ys = [float(d["y"]) for d in infos]
    zs = [float(d["z"]) for d in infos]
    stars = [int(d["stars"]) for d in infos]
    water = [bool(d["water"]) for d in infos]
    dead = [bool(d["dead"]) for d in infos]
    health = [int(d["health"]) for d in infos]

    unique_levels = sorted(set(levels))
    first_castle_tick = next((i + 1 for i, lv in enumerate(levels) if lv == 6), None)
    first_bob_tick = next((i + 1 for i, lv in enumerate(levels) if lv == 9), None)
    first_star_tick = next((i + 1 for i, st in enumerate(stars) if st > 0), None)
    ground_zs = [z for lv, z in zip(levels, zs) if lv == 16]
    castle_zs = [z for lv, z in zip(levels, zs) if lv == 6]
    castle_xs = [x for lv, x in zip(levels, xs) if lv == 6]
    return {
        "ticks": len(infos),
        "levels_visited": unique_levels,
        "level_names": [SM64_LEVEL_NAMES.get(lv, f"L{lv}") for lv in unique_levels],
        "final_level": levels[-1] if levels else -1,
        "entered_castle": 6 in unique_levels,
        "first_castle_tick": first_castle_tick,
        "first_castle_s": round(first_castle_tick / hz, 2) if first_castle_tick else None,
        "entered_bob": 9 in unique_levels,
        "first_bob_tick": first_bob_tick,
        "max_stars": max(stars) if stars else 0,
        "first_star_tick": first_star_tick,
        "min_z_grounds": round(min(ground_zs), 1) if ground_zs else None,
        "min_z_castle": round(min(castle_zs), 1) if castle_zs else None,
        "castle_x_range": [round(min(castle_xs), 1), round(max(castle_xs), 1)] if castle_xs else None,
        "max_y": round(max(ys), 1) if ys else None,
        "water_rate": round(float(np.mean(water)), 4) if water else 0.0,
        "water_any": any(water),
        "dead_any": any(dead),
        "min_health": min(health) if health else 0,
        "final_pos": [round(xs[-1], 1), round(ys[-1], 1), round(zs[-1], 1)] if infos else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Gate A: Frozen nvidia/NitroGen zero-shot 10 Hz real-time SM64 audit")
    ap.add_argument("--seeds", default="3001..3008")
    ap.add_argument("--max-ticks", type=int, default=600)
    ap.add_argument("--hz", type=float, default=10.0)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--replan-ticks", type=int, default=3)
    ap.add_argument("--steps-per-tick", type=int, default=6)
    ap.add_argument("--btn-pool", default="max", choices=("max", "mean", "first"))
    ap.add_argument("--no-invert-y", action="store_true", default=False)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--save-videos", action="store_true", default=True)
    ap.add_argument("--seed-torch", type=int, default=42)
    args = ap.parse_args()

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    sheets_dir = out / "sheets"
    videos_dir = out / "videos"

    torch.manual_seed(args.seed_torch)
    np.random.seed(args.seed_torch)

    ckpt_path = hf_hub_download("nvidia/NitroGen", "ng.pt")
    device = f"cuda:{args.gpu}"
    adapter = NitroGenSm64Adapter(
        ckpt_path=ckpt_path,
        device=device,
        replan_ticks=args.replan_ticks,
        steps_per_tick=args.steps_per_tick,
        btn_pool=args.btn_pool,
        invert_y=not args.no_invert_y,
    )
    warm_ms = adapter.warmup(n=4)
    print(f"[Gate A] Loaded nvidia/NitroGen on {device}; warmup avg={warm_ms:.1f} ms/chunk", flush=True)

    seeds = parse_seeds(args.seeds)
    env = Sm64RealtimeEnv(run_dir=out / "sm64_rt", gpu=args.gpu, max_ticks=args.max_ticks)
    ep_rows: list[dict[str, Any]] = []
    try:
        for s in seeds:
            torch.manual_seed(args.seed_torch + s)
            adapter.reset_episode()
            res = run_realtime_episode(env, adapter, seed=s, max_ticks=args.max_ticks, hz=args.hz)
            frames = res["frames"]
            ev = summarize_sm64_eval(res["eval_info"], hz=args.hz)
            act_stats = adapter.episode_action_stats()

            idxs = sample_episode_indices(len(frames), num_frames=12)
            sheet_path = make_contact_sheet(
                [frames[i] for i in idxs],
                [f"t={i} L{res['eval_info'][min(i, len(res['eval_info'])-1)]['level']}" for i in idxs],
                sheets_dir / f"seed_{s}.png",
                cols=4,
                scale=1,
            )
            video_path = None
            if args.save_videos:
                video_path = str(_write_mp4(videos_dir / f"seed_{s}.mp4", frames, hz=args.hz))

            lat = res["frame_to_action_ms"]
            row = {
                "seed": s,
                "eval_only": ev,
                "action_stats": act_stats,
                "total_ticks": int(res["total_ticks"]),
                "late_ticks": int(res["late_ticks"]),
                "frame_to_action_ms": {k: round(float(v), 2) for k, v in lat.items()},
                "sheet_path": str(sheet_path),
                "video_path": video_path,
            }
            ep_rows.append(row)
            print(
                f"  seed={s}: levels={ev['level_names']} castle={ev['entered_castle']} "
                f"(t={ev['first_castle_tick']}) bob={ev['entered_bob']} stars={ev['max_stars']} "
                f"minZ_g={ev['min_z_grounds']} water={ev['water_rate']:.3f} dead={ev['dead_any']} "
                f"f2p_p50={lat['median']:.1f}ms p95={lat['p95']:.1f}ms max={lat['max']:.1f}ms late={res['late_ticks']}",
                flush=True,
            )
    finally:
        env.close()

    n = len(ep_rows)
    castle_wins = sum(1 for r in ep_rows if r["eval_only"]["entered_castle"])
    bob_wins = sum(1 for r in ep_rows if r["eval_only"]["entered_bob"])
    star_wins = sum(1 for r in ep_rows if r["eval_only"]["max_stars"] > 0)
    castle_times = [r["eval_only"]["first_castle_s"] for r in ep_rows if r["eval_only"]["first_castle_s"] is not None]

    summary = {
        "model": "nvidia/NitroGen (ng.pt, frozen zero-shot)",
        "contamination_note": "SHARD_0000: super_mario_64 = 536 / 108,316 chunks (0.49%)",
        "config": {
            "seeds": seeds,
            "max_ticks": args.max_ticks,
            "hz": args.hz,
            "gpu": args.gpu,
            "replan_ticks": args.replan_ticks,
            "steps_per_tick": args.steps_per_tick,
            "btn_pool": args.btn_pool,
            "invert_y": not args.no_invert_y,
        },
        "n_episodes": n,
        "castle_rate": f"{castle_wins}/{n} ({100.0 * castle_wins / max(1, n):.1f}%)",
        "bob_rate": f"{bob_wins}/{n} ({100.0 * bob_wins / max(1, n):.1f}%)",
        "star_rate": f"{star_wins}/{n} ({100.0 * star_wins / max(1, n):.1f}%)",
        "median_castle_s": round(float(np.median(castle_times)), 2) if castle_times else None,
        "mean_water_rate": round(float(np.mean([r["eval_only"]["water_rate"] for r in ep_rows])), 4),
        "dead_episodes": sum(1 for r in ep_rows if r["eval_only"]["dead_any"]),
        "f2p_p50_ms": round(float(np.median([r["frame_to_action_ms"]["median"] for r in ep_rows])), 2),
        "f2p_p95_ms": round(float(np.max([r["frame_to_action_ms"]["p95"] for r in ep_rows])), 2),
        "f2p_max_ms": round(float(np.max([r["frame_to_action_ms"]["max"] for r in ep_rows])), 2),
        "late_ticks": sum(r["late_ticks"] for r in ep_rows),
        "total_ticks": sum(r["total_ticks"] for r in ep_rows),
        "paid_calls": 0,
        "paid_usd": 0.0,
        "episodes": ep_rows,
    }
    (out / "eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    compact = {k: v for k, v in summary.items() if k != "episodes"}
    print("\n=== GATE A SUMMARY ===", flush=True)
    print(json.dumps(compact, indent=2), flush=True)


if __name__ == "__main__":
    main()
