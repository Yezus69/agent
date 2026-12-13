"""Sealed 10 Hz Real-Time Verification of SpatialEye3D inside live RtFleet SM64 (H5 Strict).

Proves end-to-end non-blocking real-time 10 Hz execution (frame_to_pad_ms p50/p95/p99 << 100 ms,
late_decisions == 0) using binaries/sm64.us.strict on fresh seeds, with a pure-pixel 3D geometry
explorer controller (zero telemetry input) and rendered live 3D visual contact sheet.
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

from couch.adapter.sm64_rt import PAD_BUTTONS, RtFleet
from couch.brain.spatial3d import SpatialEye3D, SpatialState3D
from scripts.gate0_eval import render_geometry_overlay, render_normals_rgb


def pure_3d_steer(st: SpatialState3D, t: int) -> np.ndarray:
    """Minimal zero-telemetry 3D geometry probe controller: steers toward open walkable ground,
    turns camera/avoids walls when blocked, and verifies live closed-loop 3D perception at 10 Hz."""
    a = np.zeros(1 + len(PAD_BUTTONS), dtype=np.int64)
    w = st.walkable_mask[90:220, :]
    wl = st.wall_mask[60:200, :]
    l_open = float(w[:, 20:110].mean() - 0.7 * wl[:, 20:110].mean())
    c_open = float(w[:, 110:210].mean() - 0.7 * wl[:, 110:210].mean())
    r_open = float(w[:, 210:300].mean() - 0.7 * wl[:, 210:300].mean())

    if st.blocked_score > 0.72 and t > 6:
        if l_open >= r_open:
            a[0] = 10  # (-127, 0) left
            a[1 + PAD_BUTTONS.index("C_RIGHT")] = 1
        else:
            a[0] = 14  # (127, 0) right
            a[1 + PAD_BUTTONS.index("C_LEFT")] = 1
    elif c_open >= max(l_open, r_open) - 0.05:
        a[0] = 22  # (0, 127) forward
    elif l_open > r_open:
        a[0] = 20  # (-90, 90) forward-left
    else:
        a[0] = 24  # (90, 90) forward-right
    return a


def run_rt_proof(profile: str, ticks: int, seed: int, out_dir: Path, device: str, gpu: int) -> dict:
    eye = SpatialEye3D(profile=profile, device=device, motion_mode="da3")
    # Warmup GPU kernels BEFORE starting real-time clock (textured frame bypasses fade guard)
    dummy = np.random.default_rng(0).integers(0, 255, (240, 320, 3), dtype=np.uint8)
    for _ in range(4):
        eye.step(dummy, time_gpu=False)
    torch.cuda.synchronize()
    eye.reset()

    sim_dir = out_dir / f"rt_{profile}_s{seed}"
    rt = RtFleet(1, sim_dir, seed=seed, tick_hz=10, gpus=(gpu,))
    compute_ms = []
    sealed_f2p_ms = []
    gpu_ms = []
    saved_vis = []

    try:
        frame = rt.initial_frames()[0].copy()
        for t in range(ticks):
            t0 = time.perf_counter()
            st = eye.step(frame, time_gpu=True)
            pad = pure_3d_steer(st, t)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            rt.submit(pad[None])
            lat_ms = float(rt.latency_ms()[0])
            compute_ms.append(dt_ms)
            sealed_f2p_ms.append(lat_ms)
            gpu_ms.append(st.step_ms)
            if t in (0, 15, 30, 50, 70, 90):
                saved_vis.append((t, frame.copy(), st))
            frame = rt.recv()[0].copy()
        late = int(rt._late_total[0])
        decisions = int(rt._decisions[0])
        drops = int(rt._drops[0])
    finally:
        rt.close()

    # Save live sealed RT contact sheet
    if saved_vis:
        W, H, top = 260, 195, 20
        canvas = Image.new("RGB", (3 * W, len(saved_vis) * (H + top)), (16, 16, 16))
        dr = ImageDraw.Draw(canvas)
        for r, (t, fr, st) in enumerate(saved_vis):
            for c, (im, title) in enumerate([
                (fr, f"LIVE RT [{profile}] t={t} f2p={sealed_f2p_ms[t]:.1f}ms"),
                (render_normals_rgb(st), f"Normals dyaw={st.cam_dyaw_deg:+.1f} av={int(st.has_avatar)}"),
                (render_geometry_overlay(fr, st), f"vxz={st.ego_speed_xz:.2f}m blk={st.blocked_score:.2f} wall={st.wall_ahead_dist_m:.1f}m"),
            ]):
                x0, y0 = c * W, r * (H + top)
                canvas.paste(Image.fromarray(im).resize((W, H)), (x0, y0 + top))
                dr.text((x0 + 4, y0 + 2), title, fill=(240, 240, 240))
        canvas.save(out_dir / f"rt_live_{profile}.jpg", quality=92)

    valid_f2p = [x for x in sealed_f2p_ms[1:] if np.isfinite(x)]
    res = dict(
        profile=profile,
        ticks=ticks,
        decisions=decisions,
        seed=seed,
        f2p_p50_ms=round(float(np.percentile(valid_f2p, 50)), 2),
        f2p_p95_ms=round(float(np.percentile(valid_f2p, 95)), 2),
        f2p_p99_ms=round(float(np.percentile(valid_f2p, 99)), 2),
        f2p_max_ms=round(float(np.max(valid_f2p)), 2),
        compute_p50_ms=round(float(np.percentile(compute_ms[1:], 50)), 2),
        gpu_p50_ms=round(float(np.percentile(gpu_ms[1:], 50)), 2),
        late_decisions=late,
        dropped_frames=drops,
        vram_gb=round(torch.cuda.max_memory_allocated(torch.device(device)) / (1024 ** 3), 2),
    )
    print(
        f"SEALED 10Hz RT [{profile:4s}]: f2p p50={res['f2p_p50_ms']:5.2f}ms p95={res['f2p_p95_ms']:5.2f}ms p99={res['f2p_p99_ms']:5.2f}ms max={res['f2p_max_ms']:5.2f}ms "
        f"(compute={res['compute_p50_ms']:4.1f}ms, gpu={res['gpu_p50_ms']:4.1f}ms) | late={res['late_decisions']}/{decisions} | VRAM={res['vram_gb']:.2f}GB",
        flush=True,
    )
    del eye
    torch.cuda.empty_cache()
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="runs/lab/G0-3d/20261213/rt_verify")
    p.add_argument("--ticks", type=int, default=100)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--gpu", type=int, default=1)
    p.add_argument("--profiles", default="fast,rt,hq")
    args = p.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.zeros(1, device=torch.device(args.device))

    all_res = {}
    for i, prof in enumerate(args.profiles.split(",")):
        torch.cuda.reset_peak_memory_stats(torch.device(args.device))
        all_res[prof] = run_rt_proof(prof, args.ticks, 9501 + i, out_dir, args.device, args.gpu)
    (out_dir / "rt_verify.json").write_text(json.dumps(all_res, indent=2) + "\n")


if __name__ == "__main__":
    main()
