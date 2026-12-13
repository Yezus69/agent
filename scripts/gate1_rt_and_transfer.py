"""Gate 1 Final Proofs: Sealed 10 Hz Single-Agent Real-Time Proof (H5) + Unseen-Level Zero-Shot Transfer (H6).

Part A (`--mode rt_proof`):
  Runs authentic single-body (B=1) sealed 10 Hz RtFleet (binaries/sm64.us.strict) across N fresh held-out
  seeds x all 6 Subproblem A tasks, strictly on an idle GPU. Reports exact frame_to_pad_ms (p50/p95/p99/max),
  late_decisions == 0, and aggregated 6-task success rates vs naive2d and wrong-goal shifted control.

Part B (`--mode transfer`):
  1. Zero-shot ActionEffect3DNet evaluation on unseen Gate 0 multi-level clips (Peach's Castle Lobby L6
     and Bob-omb Battlefield L9 — zero training frames from either level!).
  2. Live zero-shot indoor Peach's Castle Lobby (L6) navigation exam (entered naturally from blank save via
     controller play — zero savestates, H4 strict!) comparing naive2d, frozen Gate1PolicyArm, frozen
     Gate1MpcArm, and wrong-goal shifted control on unseen indoor visible_nav + look_around.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from couch.adapter.base import STICK
from couch.adapter.sm64_senses import ACTION_MASK, BUTTONS, META_MASK
from couch.brain.motor.arm import load_gate1_checkpoint
from couch.brain.motor.body_schema import stick_vec, stick_vecs_batch
from couch.brain.motor.tracker3d import extract_ego_vec
from couch.brain.spatial3d import SpatialEye3D, world_to_grav
from scripts.gate import make_fleet
from scripts.gate1_exam import (
    STILL,
    _score_task,
    load_exam_arm,
    run_task,
    sample_pixel_target_3d,
    save_task_sheet,
)


def run_sealed_rt_proof(
    ckpt_path: Path,
    out_dir: Path,
    seeds: list[int],
    device: str,
    gpu: int,
    profile: str,
) -> dict:
    """Run authentic B=1 sealed 10 Hz RtFleet proof across fresh seeds and all 6 tasks."""
    out_dir.mkdir(parents=True, exist_ok=True)
    buttons = tuple(BUTTONS)
    keep = np.asarray(ACTION_MASK & (~META_MASK), dtype=bool)
    eval_ticks = dict(
        visible_nav=60,
        ledge_nav=70,
        look_around=40,
        orbit_nav=80,
        recovery=60,
        perturbed_nav=70,
    )
    tasks = list(eval_ticks.keys())

    # Single shared SpatialEye3D instance for evaluator target sampling & Gate1 arms (clean GPU timing)
    eval_eye = SpatialEye3D(profile=profile, device=device)
    # Warmup GPU kernels thoroughly before any RT clock starts
    dummy = np.random.default_rng(0).integers(0, 255, (240, 320, 3), dtype=np.uint8)
    for _ in range(5):
        eval_eye.step(dummy, time_gpu=False)
    torch.cuda.synchronize(torch.device(device))

    arm_specs = [
        ("naive2d", "naive2d", None, 0),
        ("p2b_policy", "couch.brain.motor:Gate1PolicyArm", str(ckpt_path), 0),
        ("p2b_mpc", "couch.brain.motor:Gate1MpcArm", str(ckpt_path), 0),
        ("p2b_hybrid", "couch.brain.motor:Gate1HybridArm", str(ckpt_path), 0),
        ("p2b_hybrid_wrong_goal", "couch.brain.motor:Gate1HybridArm", str(ckpt_path), 1),
    ]

    summary = dict(
        ckpt=str(ckpt_path),
        ckpt_sha256=hashlib.sha256(ckpt_path.read_bytes()).hexdigest(),
        profile=profile,
        seeds=seeds,
        arms={},
    )

    for name, spec, ck, gshift in arm_specs:
        extra = dict(profile=profile, eye=eval_eye) if ":" in spec else {}
        arm, _ = load_exam_arm(spec, ck, buttons, keep, device, seeds[0], **extra)
        per_task_rows: dict[str, list[dict]] = {t: [] for t in tasks}
        all_p50, all_p95, all_max = [], [], []
        tot_dec, tot_late = 0, 0

        try:
            for sd in seeds:
                for task in tasks:
                    # Note: for B=1 wrong-goal control, flip target horizontally & flip param sign cleanly
                    # inside a dedicated single-body wrapper so wrong-goal really differs from true goal!
                    tdir = out_dir / name / f"s{sd}"
                    if gshift and task in ("visible_nav", "ledge_nav", "perturbed_nav", "orbit_nav"):
                        m, rts = _run_single_rt_wrong_goal(
                            task, arm, eval_eye, tdir, sd, gpu, buttons, keep, eval_ticks[task]
                        )
                    else:
                        m, rts = run_task(
                            task, arm, eval_eye, tdir, sd, 1, "rt", (gpu,), buttons, keep, gshift, eval_ticks
                        )
                    per_task_rows[task].append(m)
                    if rts is not None:
                        tot_dec += rts["decisions"]
                        tot_late += rts["late_decisions"]
                        all_p50.append(rts["f2p_p50_ms"])
                        all_p95.append(rts["f2p_p95_ms"])
                        all_max.append(rts["f2p_max_ms"])
                print(f"  [{name:21s} s{sd}] cum_dec={tot_dec} cum_late={tot_late} p95_med={np.median(all_p95):.1f}ms max={np.max(all_max):.1f}ms", flush=True)
        finally:
            if hasattr(arm, "close"):
                arm.close()

        agg_tasks = {}
        for task in tasks:
            rows = per_task_rows[task]
            keys = [k for k in rows[0] if k not in ("bodies", "ticks")]
            agg_tasks[task] = dict(
                trials=len(rows),
                **{k: round(float(np.mean([r[k] for r in rows])), 4) for k in keys},
            )

        rt_agg = dict(
            decisions=tot_dec,
            late_decisions=tot_late,
            f2p_p50_median_ms=round(float(np.median(all_p50)), 2) if all_p50 else None,
            f2p_p95_median_ms=round(float(np.median(all_p95)), 2) if all_p95 else None,
            f2p_max_ms=round(float(np.max(all_max)), 2) if all_max else None,
        )
        summary["arms"][name] = dict(rt=rt_agg, tasks=agg_tasks)
        (out_dir / "rt_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(f"\n=== SEALED 10Hz RT [{name}] RT={rt_agg} ===", flush=True)
        for task, m in agg_tasks.items():
            print(f"  {task:14s}: {json.dumps(m)}", flush=True)

    (out_dir / "rt_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def _run_single_rt_wrong_goal(task, arm, eval_eye, out_dir, seed, gpu, buttons, keep, T):
    """Single-body (B=1) RT wrong-goal control: reflects target UV horizontally (1-u, v) and flips side."""
    from scripts.motion_challenge import MotionChallenge

    tdir = out_dir / task
    tdir.mkdir(parents=True, exist_ok=True)
    eval_ticks = dict(visible_nav=60, ledge_nav=70, look_around=40, orbit_nav=80, recovery=60, perturbed_nav=70)
    rng = np.random.default_rng(seed + abs(hash(task)) % 10000)
    env = make_fleet("sm64", 1, tdir / "sims", seed + 37 * (list(eval_ticks).index(task) + 1), True, (gpu,), (0, 0))
    nb = len(buttons)
    still = np.zeros((1, 1 + nb), dtype=np.uint8)
    still[:, 0] = STILL
    cl_i = buttons.index("C_LEFT")
    cr_i = buttons.index("C_RIGHT")
    rt_lats, rt_late, rt_dec = [], 0, 0

    try:
        arm.reset(1)
        frames = env.initial_frames().copy()
        w_rng = np.random.default_rng(seed + 101 + list(eval_ticks).index(task))
        w_dirs1 = w_rng.choice([STICK["forward"], STICK["forward_left"], STICK["forward_right"]], size=1)
        w_dirs2 = w_rng.choice([STICK["forward"], STICK["forward_left"], STICK["forward_right"], STICK["left"], STICK["right"]], size=1)
        cam_spins = w_rng.choice([-2, -1, 0, 1, 2], size=1)
        for t_w in range(26):
            aw = still.copy()
            aw[:, 0] = w_dirs1 if t_w < 14 else w_dirs2
            if t_w in (16, 17, 21, 22):
                if cam_spins[0] > 0 and (t_w < 20 or cam_spins[0] >= 2):
                    aw[0, 1 + cl_i] = 1
                elif cam_spins[0] < 0 and (t_w < 20 or cam_spins[0] <= -2):
                    aw[0, 1 + cr_i] = 1
            frames = env.step(aw).copy()
        for _ in range(4):
            if hasattr(arm, "warm"):
                arm.warm(frames)
            frames = env.step(still).copy()

        eval_eye.reset()
        st0 = eval_eye.step(frames[0], time_gpu=False)
        uv_true, dm_true, par_true = sample_pixel_target_3d(st0, task, rng, seed)
        # Flush one still tick so evaluator target sampling never eats into t=0's 100 ms RT window
        frames = env.step(still).copy()
        # Wrong goal: mirror u horizontally to opposite side of frame (or push away from center) & flip orbit side
        u_wrong = float(np.clip(1.0 - uv_true[0] + (0.28 if abs(uv_true[0] - 0.5) < 0.12 else 0.0), 0.08, 0.92))
        uv_given = np.array([[u_wrong, uv_true[1]]], dtype=np.float32)
        par_given = np.array([-par_true], dtype=np.float32)

        intent_mode = {"visible_nav": "goto", "ledge_nav": "goto", "perturbed_nav": "goto", "orbit_nav": "orbit"}[task]
        arm.set_intent(intent_mode, uv=uv_given, param=par_given)
        nz = [-135, -90, -45, 45, 90, 135]
        challenge = MotionChallenge(seed + 505, 1, 1, [nz[seed % len(nz)]], duration=6, max_delay=12) if task == "perturbed_nav" else None

        tel = np.zeros((T, 1), env.telem().dtype)
        pads = np.zeros((T, 1, 1 + nb), dtype=np.uint8)
        for t in range(T):
            tel[t] = env.telem()
            pad = np.asarray(arm.act(frames, first=np.zeros(1, dtype=bool)), dtype=np.uint8)
            pad[:, 1:] &= keep.astype(np.uint8)[None, :]
            if challenge is not None:
                challenge.apply(t, pad, np.ones(1, dtype=bool))
            env.send(pad)
            rt_lats.extend([float(x) for x in env.latency_ms() if np.isfinite(x)])
            rt_late += int(env.late_actions().sum())
            rt_dec += 1
            pads[t] = pad
            if hasattr(arm, "observe"):
                arm.observe(pad)
            frames = env.recv().copy()
    finally:
        env.close()

    m = _score_task(task, tel, pads, uv_true[None], np.array([dm_true]), np.array([par_true]), [st0], buttons)
    rts = dict(
        decisions=rt_dec,
        late_decisions=rt_late,
        f2p_p50_ms=round(float(np.percentile(rt_lats, 50)), 2) if rt_lats else 0.0,
        f2p_p95_ms=round(float(np.percentile(rt_lats, 95)), 2) if rt_lats else 0.0,
        f2p_p99_ms=round(float(np.percentile(rt_lats, 99)), 2) if rt_lats else 0.0,
        f2p_max_ms=round(float(np.max(rt_lats)), 2) if rt_lats else 0.0,
    )
    return m, rts


def run_unseen_level_transfer(ckpt_path: Path, out_dir: Path, device: str, gpu: int, profile: str) -> dict:
    """Test zero-shot transfer of frozen outdoor-trained Gate 1 weights to UNSEEN indoor Castle (L6) & BoB (L9)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    dyn, pol, meta = load_gate1_checkpoint(ckpt_path, device=dev)
    eye = SpatialEye3D(profile=profile, device=dev)
    av_p = meta.get("meta", {}).get("avatar_dino")
    bg_p = meta.get("meta", {}).get("bg_dino")

    # 1. Offline zero-shot ActionEffect3DNet counterfactual physics probe on unseen multi-level clips
    #    (Peach's Castle Lobby L6 & Bob-omb Battlefield L9 — zero training frames from either level!)
    clip_dir = Path("runs/lab/G0-3d/20261213/multilevel")
    offline_res = {}
    H = dyn.horizon

    for cname in ("fade_castle_entry", "bob_hills_combat"):
        cp = clip_dir / f"{cname}.npz"
        if not cp.is_file():
            continue
        d = np.load(cp)
        frs, tl = d["frames"], d["telem"]
        eye.reset()
        if av_p is not None and bg_p is not None:
            eye.set_avatar_prototype(np.asarray(av_p, np.float32), np.asarray(bg_p, np.float32))
        sts = [eye.step(f, time_gpu=False) for f in frs]

        target_lv = 6 if "castle" in cname else 9
        cf_h = []
        for t in range(4, len(sts) - 2, 3):
            if int(tl[t]["level"]) != target_lv or sts[t].is_fade or sts[t].scene_cut:
                continue
            grid_t = torch.from_numpy(sts[t].grid_15x20[None]).to(dev)
            dino_t = dyn.project_dino(torch.from_numpy(sts[t].dino_patches[None]).to(dev))
            ego_t = torch.from_numpy(extract_ego_vec(sts[t])[None]).to(dev)
            with torch.inference_mode():
                cf_h.append(dyn.encode_scene(grid_t, dino_t, ego_t))
            if len(cf_h) >= 32:
                break

        if cf_h:
            h_cat = torch.cat(cf_h, dim=0)
            cf_out = {}
            with torch.inference_mode():
                for lbl, cell, bi in [
                    ("fwd", STICK["forward"], -1), ("back", STICK["back"], -1),
                    ("right", STICK["right"], -1), ("left", STICK["left"], -1),
                    ("jump", STICK["forward"], int(dyn.disc_jump_btn.item())),
                    ("cam_r", STICK["center"], int(dyn.disc_cam_right_btn.item())),
                    ("cam_l", STICK["center"], int(dyn.disc_cam_left_btn.item())),
                ]:
                    asq = np.zeros((len(h_cat), H, dyn.act_dim), dtype=np.float32)
                    asq[:, :, :3] = stick_vec(cell)[None, None, :]
                    if 0 <= bi < dyn.nb:
                        asq[:, :4, 3 + bi] = 1.0
                    pr_c = dyn.rollout(h_cat, torch.from_numpy(asq).to(dev))
                    d10 = pr_c["cum_dpos"][:, 9].mean(dim=0).cpu().numpy()
                    cf_out[lbl] = dict(
                        dx10=round(float(d10[0]), 2), dz10=round(float(d10[2]), 2),
                        dyaw10=round(float(pr_c["cum_dyaw"][:, 9].mean().item() * 45.0), 1),
                        max_h=round(float(pr_c["ego_height"].max(dim=1).values.mean().item()), 2),
                    )
            offline_res[cname] = dict(
                unseen_level=target_lv,
                scenes=len(cf_h),
                counterfactual=cf_out,
            )
            print(f"ZERO-SHOT UNSEEN LEVEL [{cname} L{target_lv}]: {json.dumps(offline_res[cname])}", flush=True)

    # 2. Live Zero-Shot Indoor Peach's Castle Lobby (L6) Navigation Exam + Unseen-L6 Forward Dynamics Accuracy
    indoor_res, indoor_dyn = _run_live_indoor_castle_transfer(ckpt_path, eye, dyn, dev, av_p, bg_p, out_dir / "indoor_l6", device, gpu, profile)
    res = dict(offline_unseen_levels=offline_res, live_indoor_l6_dynamics=indoor_dyn, live_indoor_castle_l6=indoor_res)
    (out_dir / "transfer_summary.json").write_text(json.dumps(res, indent=2) + "\n")
    return res


def _walk_into_castle_lobby_blank(env, bodies: int, buttons: tuple[str, ...]):
    """Natural blank-save open-loop controller walk across bridge & through castle door into L6 (zero savestates/WARP/telemetry)."""
    nb = len(buttons)
    a_i = buttons.index("A")
    seq = [23]*6 + [35]*11 + [22]*3 + [35] + [22]*3 + [35] + [22]*3 + [35] + [22]*2 + [35] + [22] + [35] + [21]*5 + [36]*11 + [22]*3 + [36] + [22]*6
    lakitu = [(12, 1 if k % 3 == 0 else 0) for k in range(80)]
    door = [22]*10 + [36] + [22]*5 + [36] + [22]*4 + [36] + [22]*4 + [36] + [22]*2 + [36] + [22]*2 + [36] + [22] + [36] + [21]*2 + [36] + [22]*6 + [36, 37, 15, 22]
    bowser = [(12, 0)] * 12 + [(12, 1 if k % 3 == 0 else 0) for k in range(18)] + [(12, 0)] * 4
    # Walk naturally out of the cramped front-door alcove onto the wide-open checkered sun-carpet main hall (x~200, z~600)
    hall = [(STICK["back"], 0)] * 10 + [(STICK["forward_right"], 0)] * 8 + [(STICK["forward"], 0)] * 5
    plan = [(c, 0) for c in seq] + lakitu + [(c, 0) for c in door] + bowser + hall
    frames = env.initial_frames().copy()
    for sc, ab in plan:
        pad = np.zeros((bodies, 1 + nb), dtype=np.uint8)
        pad[:, 0] = sc
        pad[:, 1 + a_i] = ab
        frames = env.step(pad).copy()
    return frames


def _eval_dynamics_on_indoor_rollout(dyn, eye, dev, av_p, bg_p, fhist: np.ndarray, pads: np.ndarray, tel: np.ndarray) -> dict:
    """Zero-shot forward dynamics accuracy of outdoor-trained ActionEffect3DNet on unseen indoor L6 trajectories."""
    T, B = fhist.shape[:2]
    H = dyn.horizon
    p_dp, y_dp, p_dy, y_dy = [], [], [], []
    for b in range(B):
        eye.reset()
        if av_p is not None and bg_p is not None:
            eye.set_avatar_prototype(np.asarray(av_p, np.float32), np.asarray(bg_p, np.float32))
        sts = [eye.step(fhist[t, b], time_gpu=False) for t in range(T)]
        for t in range(2, T - H - 1):
            if int(tel[t, b]["level"]) != 6:
                continue
            if any(sts[k].is_fade or sts[k].scene_cut for k in range(t, t + H + 1)):
                continue
            grid_t = torch.from_numpy(sts[t].grid_15x20[None]).to(dev)
            dino_t = dyn.project_dino(torch.from_numpy(sts[t].dino_patches[None]).to(dev))
            ego_t = torch.from_numpy(extract_ego_vec(sts[t])[None]).to(dev)
            a_seq = np.concatenate([stick_vecs_batch(pads[t : t + H, b, 0]), pads[t : t + H, b, 1:].astype(np.float32)], axis=-1)
            with torch.inference_mode():
                hs = dyn.encode_scene(grid_t, dino_t, ego_t)
                pr = dyn.rollout(hs, torch.from_numpy(a_seq[None]).to(dev))
            gt_dp = np.stack([world_to_grav(sts[t], sts[t + k].ego_pos_world - sts[t].ego_pos_world) for k in range(1, H + 1)])
            gt_dy = np.cumsum([sts[t + k].cam_dyaw_deg for k in range(1, H + 1)])
            p_dp.append(pr["cum_dpos"][0].cpu().numpy())
            y_dp.append(gt_dp)
            p_dy.append(pr["cum_dyaw"][0].cpu().numpy() * 45.0)
            y_dy.append(gt_dy)
    if not p_dp:
        return dict(windows=0)
    p_dp_a, y_dp_a = np.stack(p_dp), np.stack(y_dp)
    p_dy_a, y_dy_a = np.stack(p_dy), np.stack(y_dy)
    axz, bxz = p_dp_a[:, 4, [0, 2]], y_dp_a[:, 4, [0, 2]]
    na, nb_ = np.linalg.norm(axz, axis=-1), np.linalg.norm(bxz, axis=-1)
    m = (na > 0.25) & (nb_ > 0.25)
    cos5 = float(np.mean(np.sum(axz[m] * bxz[m], axis=-1) / (na[m] * nb_[m]))) if m.any() else 0.0
    axz15, bxz15 = p_dp_a[:, H - 1, [0, 2]], y_dp_a[:, H - 1, [0, 2]]
    na15, nb15 = np.linalg.norm(axz15, axis=-1), np.linalg.norm(bxz15, axis=-1)
    m15 = (na15 > 0.4) & (nb15 > 0.4)
    cos15 = float(np.mean(np.sum(axz15[m15] * bxz15[m15], axis=-1) / (na15[m15] * nb15[m15]))) if m15.any() else 0.0
    dy5_r = float(np.corrcoef(p_dy_a[:, 4], y_dy_a[:, 4])[0, 1]) if np.std(y_dy_a[:, 4]) > 0.5 else 0.0
    return dict(windows=len(p_dp), dpos5_cos=round(cos5, 3), dpos15_cos=round(cos15, 3), dyaw5_r=round(dy5_r, 3))


def _run_live_indoor_castle_transfer(
    ckpt_path: Path,
    eval_eye: SpatialEye3D,
    dyn,
    dev,
    av_p,
    bg_p,
    out_dir: Path,
    device: str,
    gpu: int,
    profile: str,
    bodies: int = 8,
    seed: int = 9401,
) -> tuple[dict, dict]:
    """Zero-shot unseen indoor Castle Lobby (L6) visible_nav + look_around exam (zero retraining!)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    buttons = tuple(BUTTONS)
    keep = np.asarray(ACTION_MASK & (~META_MASK), dtype=bool)
    arms = [
        ("naive2d", "naive2d", None, 0),
        ("p2b_policy", "couch.brain.motor:Gate1PolicyArm", str(ckpt_path), 0),
        ("p2b_mpc", "couch.brain.motor:Gate1MpcArm", str(ckpt_path), 0),
        ("p2b_hybrid", "couch.brain.motor:Gate1HybridArm", str(ckpt_path), 0),
        ("p2b_hybrid_shifted", "couch.brain.motor:Gate1HybridArm", str(ckpt_path), 1),
    ]
    out = {}
    dyn_eval = {}

    for name, spec, ck, gshift in arms:
        extra = dict(profile=profile, eye=eval_eye) if ":" in spec else {}
        arm, _ = load_exam_arm(spec, ck, buttons, keep, device, seed, **extra)
        arm_res = {}
        try:
            for task, T in (("visible_nav", 60), ("look_around", 40)):
                tdir = out_dir / name / task
                tdir.mkdir(parents=True, exist_ok=True)
                env = make_fleet("sm64", bodies, tdir / "sims", seed + (0 if task == "visible_nav" else 50), False, (gpu,), (0, 0))
                nb = len(buttons)
                still = np.zeros((bodies, 1 + nb), dtype=np.uint8)
                still[:, 0] = STILL
                try:
                    arm.reset(bodies)
                    frames = _walk_into_castle_lobby_blank(env, bodies, buttons)
                    # Diversify inside the unseen open indoor sun-carpet hall via 10-tick walk + camera pans
                    rng = np.random.default_rng(seed + (11 if task == "visible_nav" else 22))
                    w_dirs = rng.choice([STICK["forward_left"], STICK["left"], STICK["forward"], STICK["forward_right"], STICK["back_left"]], size=bodies)
                    cam_sp = rng.choice([-2, -1, 0, 1, 2], size=bodies)
                    cl_i, cr_i = buttons.index("C_LEFT"), buttons.index("C_RIGHT")
                    for tw in range(10):
                        aw = still.copy()
                        aw[:, 0] = w_dirs
                        if tw in (4, 5, 8, 9):
                            for b in range(bodies):
                                if cam_sp[b] > 0 and (tw < 7 or cam_sp[b] >= 2):
                                    aw[b, 1 + cl_i] = 1
                                elif cam_sp[b] < 0 and (tw < 7 or cam_sp[b] <= -2):
                                    aw[b, 1 + cr_i] = 1
                        frames = env.step(aw).copy()
                    for _ in range(4):
                        if hasattr(arm, "warm"):
                            arm.warm(frames)
                        frames = env.step(still).copy()

                    tel0 = env.telem()
                    in_l6 = (tel0["level"] == 6)
                    sts0, uvs, d_ms, params = [], np.zeros((bodies, 2), np.float32), np.zeros(bodies, np.float32), np.zeros(bodies, np.float32)
                    for b in range(bodies):
                        eval_eye.reset()
                        st0 = eval_eye.step(frames[b], time_gpu=False)
                        uv_b, dm_b, par_b = sample_pixel_target_3d(st0, task, rng, b)
                        sts0.append(st0)
                        uvs[b], d_ms[b], params[b] = uv_b, dm_b, par_b

                    uvs_g = np.roll(uvs, gshift, axis=0) if gshift else uvs
                    par_g = -params if (gshift and task == "look_around") else (np.roll(params, gshift, axis=0) if gshift else params)
                    arm.set_intent("goto" if task == "visible_nav" else "look", uv=uvs_g, param=par_g)

                    tel = np.zeros((T, bodies), env.telem().dtype)
                    pads = np.zeros((T, bodies, 1 + nb), dtype=np.uint8)
                    fhist = np.zeros((T, bodies, *frames.shape[1:]), dtype=np.uint8)
                    for t in range(T):
                        tel[t] = env.telem()
                        fhist[t] = frames
                        pad = np.asarray(arm.act(frames, first=np.zeros(bodies, dtype=bool)), dtype=np.uint8)
                        pad[:, 1:] &= keep.astype(np.uint8)[None, :]
                        env.send(pad)
                        pads[t] = pad
                        if hasattr(arm, "observe"):
                            arm.observe(pad)
                        frames = env.recv().copy()
                finally:
                    env.close()

                m = _score_task(task, tel, pads, uvs, d_ms, params, sts0, buttons)
                m["in_castle_l6"] = int(in_l6.sum())
                save_task_sheet(tdir / "sheet.jpg", f"L6_{task}", fhist, pads, uvs_g, par_g, buttons)
                arm_res[task] = m
                print(f"[ZERO-SHOT INDOOR L6 | {name:18s}] {task:12s}: {json.dumps(m)}", flush=True)
                if name == "p2b_hybrid":
                    dyn_eval[task] = _eval_dynamics_on_indoor_rollout(dyn, eval_eye, dev, av_p, bg_p, fhist, pads, tel)
                    print(f"[ZERO-SHOT INDOOR L6 DYNAMICS | {task:12s}]: {json.dumps(dyn_eval[task])}", flush=True)
        finally:
            if hasattr(arm, "close"):
                arm.close()
        out[name] = arm_res
    return out, dyn_eval


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("rt_proof", "transfer", "both"), default="both")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seeds", default="9301,9302,9303,9304,9305,9306,9307,9308")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--gpu", type=int, default=1)
    p.add_argument("--profile", default="rt")
    args = p.parse_args()

    out = Path(args.out)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    if args.mode in ("rt_proof", "both"):
        run_sealed_rt_proof(Path(args.ckpt), out / "rt_proof", seeds, args.device, args.gpu, args.profile)
    if args.mode in ("transfer", "both"):
        run_unseen_level_transfer(Path(args.ckpt), out / "transfer", args.device, args.gpu, args.profile)


if __name__ == "__main__":
    main()
