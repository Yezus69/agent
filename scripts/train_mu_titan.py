import argparse
from collections import deque
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from couch import adapter
from couch.adapter.fleet import make as make_sm64_fleet
from couch.brain.cortex import STILL
from couch.brain.mu_memory import AsyncPriorTeacher, FastGpuHud, LifelongNguEngine, PatrFrontierReplay
from couch.brain.mu_titan import (
    ENC_H,
    ENC_W,
    MuTitanArm,
    MuTitanNet,
    N_POLICIES,
    action_log_prob_and_entropy,
    gumbel_muzero_plan,
    sample_actions,
)
from couch.brain.runtime import HEAVY_SM64, save_contact_sheet, seed_sim_save, sync_lifelong_save
from couch.brain.s2_mind import S2MindClient
from scripts.gate import EVAL, allowed_buttons


def make_fast_env(game: str, n: int, run_dir: Path, seed: int, buttons: tuple[str, ...], gpus: tuple[int, ...], restart_every: int | list[int] = 0):
    if game == "sm64":
        shards = min(16, n)
        return make_sm64_fleet(
            n,
            run_dir,
            seed,
            shards=shards,
            framebuffer=(320, 240),
            buttons=buttons,
            prefix=(15, 25),
            gpus=gpus,
            restart_every=restart_every,
        )
    from couch.adapter import doom_senses

    return doom_senses.DoomPlayFleet(n, run_dir, seed, shards=min(8, n))


def compute_gae(
    rews: torch.Tensor,
    vals: torch.Tensor,
    dones: torch.Tensor,
    last_val: torch.Tensor,
    gamma: torch.Tensor,
    lam: float = 0.95,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized GAE across (B, T) with per-body discount gamma (B,)."""
    b, t = rews.shape
    adv = torch.zeros_like(rews)
    gae = torch.zeros(b, device=rews.device, dtype=rews.dtype)
    next_v = last_val
    for ti in range(t - 1, -1, -1):
        not_done = (~dones[:, ti]).float()
        delta = rews[:, ti] + gamma * next_v * not_done - vals[:, ti]
        gae = delta + gamma * float(lam) * not_done * gae
        adv[:, ti] = gae
        next_v = vals[:, ti]
    return adv, adv + vals


def eval_frozen(
    ckpt_path: Path,
    out_dir: Path,
    tag: str,
    game: str,
    buttons: tuple[str, ...],
    keep: np.ndarray,
    bodies: int,
    ticks: int,
    seed: int,
    use_search: bool = False,
) -> dict:
    """Honest blank-save frozen evaluation of pure exploiter j=0 (0 LLM calls, H1-H7 strict)."""
    t0 = time.perf_counter()
    arm = MuTitanArm(
        ckpt=ckpt_path,
        buttons=buttons,
        allowed=keep,
        device="cuda:0",
        seed=seed,
        use_search=use_search,
        deterministic=False,
        temp=0.50,
    )
    arm.reset(bodies)
    eval_sims = out_dir / f"eval_{tag}"
    env = make_fast_env(game, bodies, eval_sims, seed, buttons, (1,), restart_every=0)
    try:
        frames = env.initial_frames().copy()
        still = np.zeros((bodies, 1 + len(buttons)), dtype=np.uint8)
        still[:, 0] = STILL
        for _ in range(EVAL[game]["warmup"]):
            frames = env.step(still).copy()

        castle = np.zeros(bodies, dtype=bool)
        bob = np.zeros(bodies, dtype=bool)
        summit = np.zeros(bodies, dtype=bool)
        y_bob = np.full(bodies, -9999.0, dtype=np.float32)
        stars = np.zeros(bodies, dtype=np.int32)
        grabs = np.zeros(bodies, dtype=np.int32)
        prev_hv = np.zeros(bodies, dtype=bool)
        water_t = 0
        snaps_by_b: list[list[tuple[np.ndarray, str]]] = [[] for _ in range(bodies)]
        snap_ts = set(np.linspace(0, ticks - 1, 16).round().astype(int).tolist())
        lat_ms = []

        for t in range(ticks):
            first = env.dones() | (t == 0)
            ta = time.perf_counter()
            pad = arm.act(frames, first)
            lat_ms.append((time.perf_counter() - ta) * 1000.0)
            tel = env.telem()
            if game == "sm64":
                lv = tel["level"]
                act = tel["action"].astype(np.int64)
                for b in range(bodies):
                    if lv[b] == 6:
                        castle[b] = True
                    if lv[b] == 9:
                        bob[b] = True
                        y_bob[b] = max(y_bob[b], float(tel["y"][b]))
                        if float(tel["y"][b]) > 4000.0 and np.hypot(float(tel["x"][b]) - 1636.0, float(tel["z"][b]) + 5567.0) < 1500.0:
                            summit[b] = True
                    hv = int(act[b]) in HEAVY_SM64
                    if hv and not prev_hv[b]:
                        grabs[b] += 1
                    prev_hv[b] = hv
                    if int(lv[b]) == 16 and (int(act[b]) & 0x1C0) == 0xC0:
                        water_t += 1
                    stars[b] = max(stars[b], int(tel["stars"][b]))
            if t in snap_ts:
                for b in range(bodies):
                    tg = f"t={t} L{int(tel['level'][b])} y={int(tel['y'][b])} S={int(tel['stars'][b])}" if game == "sm64" else f"t={t}"
                    snaps_by_b[b].append((frames[b].copy(), tg))
            frames = env.step(pad).copy()

        best_b = int(np.argmax(stars * 100000.0 + summit * 20000.0 + bob * 10000.0 + np.maximum(0.0, y_bob) + castle * 1000.0))
        save_contact_sheet(snaps_by_b[best_b], out_dir / f"eval_{tag}.jpg", cols=4)
        return {
            "tag": tag,
            "search": bool(use_search and arm.dyn_ready),
            "L6": f"{int(castle.sum())}/{bodies}",
            "L9": f"{int(bob.sum())}/{bodies}",
            "summit": f"{int(summit.sum())}/{bodies}",
            "grabs": int(grabs.sum()),
            "stars": int(stars.sum()),
            "y_bob_max": round(float(np.max(y_bob)), 1) if bob.any() else 0.0,
            "water": round(water_t / float(bodies * ticks), 4),
            "ms_p50": round(float(np.median(lat_ms)), 2),
            "ms_p95": round(float(np.percentile(lat_ms, 95)), 2),
            "sec": round(time.perf_counter() - t0, 1),
        }
    finally:
        env.close()
        del arm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser(description="MU-TITAN: 500+ bh/hr Superhuman 3-GPU RL + Gumbel-MuZero Trainer")
    p.add_argument("--game", default="sm64", choices=("sm64", "doom"))
    p.add_argument("--out", required=True)
    p.add_argument("--bodies", type=int, default=64)
    p.add_argument("--rollout", type=int, default=64)
    p.add_argument("--updates", type=int, default=20000)
    p.add_argument("--hours", type=float, default=0.0, help="Optional wall-clock budget in hours (0 = unlimited)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--restart-every", type=int, default=3000)
    p.add_argument("--warmup-updates", type=int, default=15)
    p.add_argument("--eval-every", type=int, default=300)
    p.add_argument("--eval-bodies", type=int, default=8)
    p.add_argument("--eval-ticks", type=int, default=2400)
    p.add_argument("--s2-url", default="http://127.0.0.1:8791")
    p.add_argument("--no-s2", action="store_true")
    p.add_argument("--no-prior", action="store_true")
    p.add_argument("--lifelong", action="store_true", default=True)
    p.add_argument("--init-archive", default="")
    p.add_argument("--init-clips", default="")
    p.add_argument("--hub-anchor", type=float, default=0.0, help="Gentle KL anchor to compiled hub policy on ~stage_hud ticks (0 inside courses!)")
    p.add_argument("--reset-sw", action="store_true", help="Reset sw_head to smooth ~0.27 switch rate when resuming from jittery BC")
    p.add_argument("--resume", default="")
    a = p.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(a), indent=2))

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    prior_dev = torch.device("cuda:1" if torch.cuda.device_count() >= 2 else dev)
    env_gpus = (0, 1) if torch.cuda.device_count() >= 2 else (0,)

    buttons = tuple(adapter.game(a.game).BUTTONS)
    nb = len(buttons)
    keep = allowed_buttons(a.game, buttons, "yaml", [])
    allowed_t = torch.from_numpy(keep).to(dev)

    B = int(a.bodies)
    T = int(a.rollout)
    rng = np.random.default_rng(int(a.seed))
    torch.manual_seed(int(a.seed))

    net = MuTitanNet(n_buttons=nb, n_policies=N_POLICIES).to(dev)

    # Agent57 heterogeneous policy indices across the B bodies:
    # b=0..15 pinned pure exploiters (j=0..15, beta=0), b=16..47 guided climbers, b=48..63 deep explorers!
    pol_idx_np = np.zeros(B, dtype=np.int64)
    n_pin = min(16, B)
    pol_idx_np[:n_pin] = np.arange(n_pin) % 16
    if B > n_pin:
        pol_idx_np[n_pin:] = np.linspace(16, N_POLICIES - 1, B - n_pin).round().astype(np.int64)
    pol_idx_t = torch.from_numpy(pol_idx_np).to(dev)
    pol_beta_t = net.pol_beta[pol_idx_t]
    pol_gamma_t = net.pol_gamma[pol_idx_t]

    ngu = LifelongNguEngine(B, device=dev)
    replay = PatrFrontierReplay(elite_cap=500, frontier_cap=500, seed=a.seed + 11)
    hud = FastGpuHud(a.game, B, dev, hud_stride=3, meter_stride=6)

    s2 = None
    if not a.no_s2:
        try:
            cli = S2MindClient(a.s2_url, auto_start=False)
            if cli.healthy():
                s2 = cli
                print(f"[mu_titan] GPU-2 S2Mind connected: {a.s2_url}", flush=True)
        except Exception as exc:
            print(f"[mu_titan WARN] S2Mind unavailable ({exc}); running 0-VLM mode.", flush=True)

    prior_teacher = None
    if not a.no_prior:
        prior_teacher = AsyncPriorTeacher(a.game, device=prior_dev, s2_client=s2, pairs_per_batch=16, seed=a.seed + 7)
        prior_teacher.start()
        print(f"[mu_titan] GPU-1 AsyncPriorTeacher started (DINOv3 + Depth-Anything-V2 + Qwen4 BT)", flush=True)

    start_upd = 0
    dyn_cos_ema = 0.0
    dyn_ready = False
    oracle_ready = False
    best_eval_score = -1.0
    hub_net = None

    if prior_teacher is not None and a.init_archive and Path(a.init_archive).is_file():
        n_ar = prior_teacher.load_archive(Path(a.init_archive))
        print(f"[mu_titan] Loaded initial archive: {n_ar} items from {a.init_archive}", flush=True)

    resumed_opt_sd = None
    if a.resume and Path(a.resume).is_file():
        ck = torch.load(a.resume, map_location="cpu", weights_only=False)
        net_sd = {k.replace("._orig_mod.", "."): v for k, v in ck["net"].items()}
        load_res = net.load_state_dict(net_sd, strict=False)
        bad_missing = [k for k in load_res.missing_keys if not (k.startswith("goal_") or k.startswith("aux_tdepth"))]
        if bad_missing:
            raise RuntimeError(f"Resume dropped non-goal weights: {bad_missing[:10]}")
        print(
            f"[mu_titan] Loaded checkpoint weights cleanly (missing={len(load_res.missing_keys)}, unexpected={len(load_res.unexpected_keys)})",
            flush=True,
        )
        resumed_opt_sd = ck.get("opt")
        start_upd = int(ck.get("update", 0))
        dyn_cos_ema = float(ck.get("dyn_cos_ema", 0.0))
        dyn_ready = bool(ck.get("dyn_ready", False))
        if float(a.hub_anchor) > 0.0:
            hub_net = MuTitanNet(n_buttons=nb, n_policies=N_POLICIES).to(dev).eval()
            hub_net.load_state_dict(net_sd, strict=False)
            hub_net.requires_grad_(False)
            print(f"[mu_titan] Frozen hub_net KL anchor active ({a.hub_anchor:.2f} on ~stage_hud ticks, 0.0 inside courses!)", flush=True)
        if a.reset_sw:
            with torch.no_grad():
                torch.nn.init.orthogonal_(net.sw_head.weight, gain=0.02)
                net.sw_head.bias.fill_(-1.0)  # ~0.27 switch/tick (~0.37s smooth holds on elevators, ramps & spiral roads!)
            print("[mu_titan] Reset sw_head bias -> -1.0 (smooth temporal holds unchained from BC jitter!)", flush=True)
        arch_p = Path(a.resume).parent / "prog_archive.pt"
        if prior_teacher is not None and (not (a.init_archive and Path(a.init_archive).is_file())) and arch_p.is_file():
            n_ar = prior_teacher.load_archive(arch_p)
            print(f"[mu_titan] Resumed u={start_upd}, archive={n_ar}", flush=True)

    # Compile encoder trunk AFTER loading checkpoint weights so _orig_mod prefix never drops weights!
    if dev.type == "cuda":
        net.enc.trunk = torch.compile(net.enc.trunk)
    opt = torch.optim.AdamW(net.main_params(), lr=float(a.lr), eps=1e-5, weight_decay=1e-4)
    goal_opt = torch.optim.AdamW(net.goal_params(), lr=1e-3, eps=1e-5, weight_decay=1e-4)
    tdepth_opt = torch.optim.AdamW(net.tdepth_params(), lr=3e-3, eps=1e-5, weight_decay=1e-3)
    phi_opt = torch.optim.AdamW(net.phi_params(), lr=5e-3, eps=1e-5, weight_decay=1e-3)
    if resumed_opt_sd is not None:
        try:
            opt.load_state_dict(resumed_opt_sd)
            print("[mu_titan] Restored main optimizer state cleanly.", flush=True)
        except Exception:
            pass

    if prior_teacher is not None and a.init_clips and Path(a.init_clips).is_file():
        sc = torch.load(a.init_clips, map_location="cpu", weights_only=False)
        if sc:
            mid_fr = np.stack([c["clip"][-1] for c in sc], axis=0)
            st_flags = np.ones(len(mid_fr), dtype=bool)
            if a.game == "sm64":
                flags_l = []
                for s0 in range(0, len(mid_fr), 64):
                    rd = hud._eval_reader_gpu(hud.counters.head, torch.from_numpy(mid_fr[s0 : s0 + 64]).to(dev))
                    flags_l.append(rd["shown"][:, 1])
                st_flags = np.concatenate(flags_l, axis=0)
            seeded = []
            for idx_c, c in enumerate(sc):
                st_str = "stage_hud=YES" if bool(st_flags[idx_c]) else "stage_hud=NO"
                p4 = np.array([float(st_flags[idx_c]), 0.0, -0.1, 0.1], dtype=np.float32)
                seeded.append({"clip": c["clip"], "phys_4": p4, "meta": f"{c['meta']}_{st_str}"})
            # Prioritize ALL stage_hud=YES clips + diverse non-stage clips!
            yes_c = [c for c, f in zip(seeded, st_flags) if f]
            no_c = [c for c, f in zip(seeded, st_flags) if not f]
            ordered = yes_c[:64] + no_c[:64]
            ord_fr = np.stack([c["clip"][-1] for c in ordered[:64]], axis=0)
            ord_p4 = np.stack([c["phys_4"] for c in ordered[:64]], axis=0)
            prior_teacher.submit_batch(ord_fr, ord_p4, cand_items=ordered)
            print(
                f"[mu_titan] Seeded Qwen4 archive with {len(ordered)} own-play clips "
                f"({len(yes_c[:64])} stage_hud=YES, {len(no_c[:64])} stage_hud=NO)!",
                flush=True,
            )

    sims_dir = out_dir / "sims"
    lifelong_save = out_dir / "lifelong_save.bin"
    if a.lifelong and lifelong_save.is_file():
        for b_i in range(B):
            seed_sim_save(a.game, sims_dir / f"sim{b_i}", lifelong_save)

    # Dual-horizon shards (100% H4/H6 clean): exploiters b=0..15 practice crisp 6-min power-on runs,
    # climbers b=16..63 get full human-length 30-min sessions inside courses!
    re_arg: int | list[int] = int(a.restart_every)
    if a.game == "sm64" and B >= 32 and int(a.restart_every) >= 6000:
        n_sh = min(16, B)
        n_exp_sh = max(1, n_sh // 4)
        re_arg = [3600] * n_exp_sh + [int(a.restart_every)] * (n_sh - n_exp_sh)
        print(f"[mu_titan] Dual-horizon shards: {n_exp_sh}x3600t exploiters + {n_sh - n_exp_sh}x{int(a.restart_every)}t climbers", flush=True)
    env = make_fast_env(a.game, B, sims_dir, a.seed, buttons, env_gpus, restart_every=re_arg)
    t_start = time.perf_counter()
    total_ticks = 0

    try:
        frames_np = env.initial_frames().copy()
        still = np.zeros((B, 1 + nb), dtype=np.uint8)
        still[:, 0] = STILL
        for _ in range(EVAL[a.game]["warmup"]):
            frames_np = env.step(still).copy()

        h_cur = net.init_state(B, dev)
        prev_stick = torch.full((B,), STILL, device=dev, dtype=torch.long)
        prev_btns = torch.zeros((B, nb), device=dev, dtype=torch.float32)
        prev_frames_gpu = torch.from_numpy(frames_np).to(dev)

        # Per-body H1 pure-pixel episode trackers
        phi_ema = np.zeros(B, dtype=np.float32)
        phi_hwm = np.full(B, -12.0, dtype=np.float32)
        tdepth_ema = np.zeros(B, dtype=np.float32)
        tdepth_hwm = np.zeros(B, dtype=np.float32)
        stage_age = np.zeros(B, dtype=np.int32)
        haz_ema = np.zeros(B, dtype=np.float32)
        prev_haz = np.zeros(B, dtype=bool)
        haz_cd = np.zeros(B, dtype=np.int32)
        stage_streak = np.zeros(B, dtype=np.int32)
        off_stage_streak = np.full(B, 30, dtype=np.int32)
        in_stage_entry = np.zeros(B, dtype=np.int32)
        got_stage_ep = np.zeros(B, dtype=bool)
        ep_age = np.zeros(B, dtype=np.int32)
        post_fade_cd = np.zeros(B, dtype=np.int32)
        prev_fade_np = np.zeros(B, dtype=bool)
        d_front_ema = 1.5
        td_ring: deque = deque(maxlen=8)

        # Deep-Frontier Two-Phase Go-Explore (b=16..47) + EZ-Greedy (Phase 2 & b=48..63) + Per-Policy Adaptive Entropy!
        go_lo, go_hi = min(16, B), min(48, B)
        ez_lo = min(48, B)
        go_phase = np.zeros(B, dtype=np.int32)       # 0=climb/return(beta=0.05), 2=frontier-explore burst(beta=1.60 + EZ-Greedy)
        go_timer = np.zeros(B, dtype=np.int32)
        go_gid = np.full(B, -1, dtype=np.int32)
        ez_hold = np.zeros(B, dtype=np.int32)
        idle_cl_ticks = np.zeros(B, dtype=np.int32)
        goal_cur = torch.zeros((B, 768), device=dev, dtype=torch.float32)
        ep_chunks: list[list[dict]] = [[] for _ in range(B)]
        cum_arrives = 0

        ent_tgt_np = np.full(B, 1.55, dtype=np.float32)
        ent_tgt_np[:n_pin] = 0.85
        if ez_lo < B:
            ent_tgt_np[ez_lo:] = 2.20
        ent_tgt_t = torch.from_numpy(ent_tgt_np).to(dev)
        ent_coef_t = torch.where(
            torch.arange(B, device=dev) < n_pin,
            torch.full((B,), 0.002, device=dev),
            torch.where(torch.arange(B, device=dev) < ez_lo, torch.full((B,), 0.005, device=dev), torch.full((B,), 0.011, device=dev)),
        )

        # Reusable preallocated rollout buffers (zero GC churn!)
        buf_imgs_120 = torch.empty((B, T, ENC_H, ENC_W, 3), device=dev, dtype=torch.uint8)
        f240_stride = 3
        buf_frames_240 = np.empty(((T + f240_stride - 1) // f240_stride, B, 240, 320, 3), dtype=np.uint8)
        buf_sticks = torch.empty((B, T), device=dev, dtype=torch.long)
        buf_sws = torch.empty((B, T), device=dev, dtype=torch.bool)
        buf_btns = torch.empty((B, T, nb), device=dev, dtype=torch.float32)
        buf_prev_sticks = torch.empty((B, T), device=dev, dtype=torch.long)
        buf_prev_btns = torch.empty((B, T, nb), device=dev, dtype=torch.float32)
        buf_firsts = torch.empty((B, T), device=dev, dtype=torch.bool)
        buf_goals = torch.zeros((B, T, 768), device=dev, dtype=torch.float32)
        buf_betas = torch.zeros((B, T), device=dev, dtype=torch.float32)
        buf_lps = torch.empty((B, T), device=dev, dtype=torch.float32)
        buf_v_ext = torch.empty((B, T), device=dev, dtype=torch.float32)
        buf_v_int = torch.empty((B, T), device=dev, dtype=torch.float32)
        buf_r_ext = torch.empty((B, T), device=dev, dtype=torch.float32)
        buf_r_int = torch.empty((B, T), device=dev, dtype=torch.float32)
        buf_haz = torch.empty((B, T), device=dev, dtype=torch.float32)
        buf_phi = torch.empty((B, T), device=dev, dtype=torch.float32)
        buf_tdepth = torch.zeros((B, T), device=dev, dtype=torch.float32)
        buf_td_feat = torch.zeros((B, T, 908), device=dev, dtype=torch.float16)
        buf_td_anchor = torch.zeros((B, T), device=dev, dtype=torch.bool)
        buf_td_moving = torch.zeros((B, T), device=dev, dtype=torch.bool)
        buf_td_age = torch.zeros((B, T), device=dev, dtype=torch.float32)
        buf_z_glob = torch.empty((B, T, 128), device=dev, dtype=torch.float32)
        buf_z_cent = torch.zeros((B, T, 768), device=dev, dtype=torch.float16)
        prev_z_u = torch.zeros((B, 128), device=dev, dtype=torch.float32)
        buf_fade = np.zeros((T, B), dtype=bool)
        buf_stage = np.zeros((T, B), dtype=bool)
        buf_star = np.zeros((T, B), dtype=bool)
        buf_coin = np.zeros((T, B), dtype=np.float32)
        buf_visits = np.ones((T, B), dtype=np.int32)
        buf_is_new = np.zeros((T, B), dtype=bool)
        buf_phys4 = np.zeros((T, B, 4), dtype=np.float32)

        metrics_fp = open(out_dir / "metrics.jsonl", "a", buffering=1)
        last_log_t = time.perf_counter()
        last_log_ticks = 0
        cum_stars_live = 0
        cum_summit_live = 0
        cum_grabs_live = 0
        saved_stars = -1

        for upd in range(start_upd + 1, start_upd + int(a.updates) + 1):
            if a.hours > 0.0 and (time.perf_counter() - t_start) >= a.hours * 3600.0:
                print(f"[mu_titan] Reached {a.hours:.2f}h wall budget at u={upd}.", flush=True)
                break

            h_chunk_init = h_cur.detach().clone()
            net.eval()

            # Evaluation-only live diagnostics (H1: NEVER enters any reward/input/replay!)
            live_L6 = np.zeros(B, dtype=bool)
            live_L9 = np.zeros(B, dtype=bool)
            live_y_bob = 0.0
            live_water = 0
            live_sum = 0
            live_stars = 0
            live_coins = 0
            live_grabs = 0
            prev_hv_live = np.zeros(B, dtype=bool)

            t_roll0 = time.perf_counter()
            for ti in range(T):
                first_np = env.dones() | (upd == start_upd + 1 and ti == 0)
                first_t = torch.from_numpy(first_np).to(dev)

                frames_gpu = torch.from_numpy(np.ascontiguousarray(frames_np)).to(dev, non_blocking=True)
                if ti % f240_stride == 0:
                    buf_frames_240[ti // f240_stride] = frames_np

                # Pure-pixel fade (including iris/star wipes via black_frac > 0.45!) & motion (H1 & H6)
                luma = frames_gpu.float().mean(dim=(1, 2, 3))
                black_frac = (frames_gpu.max(dim=-1).values < 14).float().mean(dim=(1, 2))
                is_fade_t = (luma < 14.0) | (luma > 246.0) | (black_frac > 0.45)
                d_pix_t = (frames_gpu.float() - prev_frames_gpu.float()).abs().mean(dim=(1, 2, 3)) / 255.0
                d_pix_t = torch.where(first_t, torch.zeros_like(d_pix_t), d_pix_t)
                prev_frames_gpu = frames_gpu

                img_120 = (
                    F.interpolate(frames_gpu.permute(0, 3, 1, 2).float(), (ENC_H, ENC_W), mode="area")
                    .round()
                    .clamp(0, 255)
                    .to(torch.uint8)
                    .permute(0, 2, 3, 1)
                )
                buf_imgs_120[:, ti] = img_120
                buf_prev_sticks[:, ti] = prev_stick
                buf_prev_btns[:, ti] = prev_btns
                buf_firsts[:, ti] = first_t
                if first_np.any():
                    go_phase[first_np] = 0
                    go_timer[first_np] = 0
                    go_gid[first_np] = -1
                    ez_hold[first_np] = 0
                    idle_cl_ticks[first_np] = 0
                    goal_cur[first_t] = 0.0
                buf_goals[:, ti] = goal_cur

                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                    out = net.step(img_120, prev_stick, prev_btns, pol_idx_t, h_cur, first=first_t, goal=goal_cur)
                    ps_eff = torch.where(first_t, torch.full_like(prev_stick, STILL), prev_stick)
                    stick, sw, btns, lp = sample_actions(
                        out["stick_logits"], out["sw_logit"], out["btn_logits"], ps_eff, allowed_t, first=first_t
                    )
                    # Dabney et al. (ICLR 2021) EZ-Greedy smooth directional holds on Phase-2 frontier bursts & b=48..63!
                    ez_active = (np.arange(B) >= ez_lo) | (go_phase == 2)
                    if ez_active.any():
                        ez_idx = np.flatnonzero(ez_active)
                        ez_mod = False
                        ps_cpu = ps_eff[ez_idx].cpu().numpy()
                        st_cpu = stick[ez_idx].cpu().numpy()
                        sw_cpu = sw[ez_idx].cpu().numpy()
                        for li, eb in enumerate(ez_idx):
                            if ez_hold[eb] > 0 and (not first_np[eb]) and int(ps_cpu[li]) != STILL:
                                st_cpu[li] = ps_cpu[li]
                                sw_cpu[li] = False
                                ez_hold[eb] -= 1
                                ez_mod = True
                            elif bool(sw_cpu[li]) and int(st_cpu[li]) != STILL and rng.random() < 0.08:
                                ez_hold[eb] = int(min(26, max(6, np.floor(1.0 / max(1e-4, 1.0 - rng.random()) ** 0.85) + 4)))
                        if ez_mod:
                            idx_t = torch.from_numpy(ez_idx).to(dev, dtype=torch.long)
                            stick[idx_t] = torch.from_numpy(st_cpu).to(dev, dtype=torch.long)
                            sw[idx_t] = torch.from_numpy(sw_cpu).to(dev, dtype=torch.bool)
                            forced_ez = first_t[idx_t] | (ps_eff[idx_t] == STILL)
                            lp[idx_t], _ = action_log_prob_and_entropy(
                                out["stick_logits"][idx_t],
                                out["sw_logit"][idx_t],
                                out["btn_logits"][idx_t],
                                stick[idx_t],
                                sw[idx_t],
                                btns[idx_t],
                                allowed_t,
                                forced_sw=forced_ez,
                            )

                h_cur = out["h_gru"].detach()
                buf_td_feat[:, ti] = out["td_feat"].half()

                # ONE single batched GPU->CPU transfer for all tick scalars + pad!
                pack_cpu = torch.cat(
                    [
                        stick.float().unsqueeze(1),
                        btns.float(),
                        out["phi_pred"].float().unsqueeze(1),
                        torch.sigmoid(out["haz_logit"].float()).unsqueeze(1),
                        is_fade_t.float().unsqueeze(1),
                        d_pix_t.float().unsqueeze(1),
                        out["tdepth_pred"].float().unsqueeze(1),
                    ],
                    dim=1,
                ).cpu().numpy()

                pad = np.zeros((B, 1 + nb), dtype=np.uint8)
                pad[:, 0] = pack_cpu[:, 0].astype(np.uint8)
                pad[:, 1:] = pack_cpu[:, 1 : 1 + nb].astype(np.uint8)
                phi_now = pack_cpu[:, 1 + nb]
                haz_now = pack_cpu[:, 2 + nb]
                is_fade_np = pack_cpu[:, 3 + nb] > 0.5
                d_pix_np = pack_cpu[:, 4 + nb]
                td_now = pack_cpu[:, 5 + nb]

                # Fast GPU-native HUD (H1 & H6)
                hud_o = hud.step(frames_np, frames_gpu, first_np, is_fade_np)

                # Update per-body pure-pixel HWM & one-time hazard-entry state (ViSiR-Parkour laws!)
                if first_np.any():
                    phi_ema[first_np] = phi_now[first_np]
                    phi_hwm[first_np] = phi_now[first_np]
                    tdepth_ema[first_np] = 0.0
                    tdepth_hwm[first_np] = 0.0
                    stage_age[first_np] = 0
                    haz_ema[first_np] = haz_now[first_np]
                    prev_haz[first_np] = False
                    haz_cd[first_np] = 0
                    stage_streak[first_np] = 0
                    off_stage_streak[first_np] = 30
                    in_stage_entry[first_np] = 0
                    got_stage_ep[first_np] = False
                    ep_age[first_np] = 0
                    post_fade_cd[first_np] = 0
                    prev_fade_np[first_np] = False

                keep_m = ~first_np
                fade_ended = prev_fade_np & (~is_fade_np) & keep_m
                post_fade_cd = np.where(fade_ended, 25, np.maximum(0, post_fade_cd - 1))
                prev_fade_np = is_fade_np.copy()
                phi_ema[keep_m] = 0.70 * phi_ema[keep_m] + 0.30 * phi_now[keep_m]
                haz_ema[keep_m] = 0.70 * haz_ema[keep_m] + 0.30 * haz_now[keep_m]
                ep_age += 1
                stage_age += 1
                haz_cd = np.maximum(0, haz_cd - 1)

                in_haz_np = (haz_ema > 0.65) & (~is_fade_np) & oracle_ready
                haz_enter = in_haz_np & (~prev_haz) & (haz_cd == 0)
                haz_cd[haz_enter] = 15
                prev_haz = in_haz_np.copy()

                # First-time per-episode sustained active-stage bonus (universal H6, flicker-proof!)
                stage_now = hud_o["stage_hud"]
                gen_entry = stage_now & (stage_streak == 0) & (off_stage_streak >= 20)
                in_stage_entry = np.where(gen_entry, 10, np.maximum(0, in_stage_entry - 1))
                off_stage_streak = np.where(stage_now, 0, off_stage_streak + 1)
                stage_streak = np.where(stage_now, stage_streak + 1, 0)
                first_stage = (stage_streak >= 10) & (~got_stage_ep)
                got_stage_ep |= first_stage
                # Fresh stage entry resets temporal depth origin so every stage gets a clean 0 -> Summit climb!
                fresh_st = (in_stage_entry > 0) & stage_now
                if fresh_st.any():
                    stage_age[fresh_st] = 0
                    tdepth_hwm[fresh_st] = 0.0
                    tdepth_ema[fresh_st] = 0.0

                # Exact Place-Counting Lifelong NGU + O(1) Graph-Free Shortest-Path Geodesic Relaxation (0 collapse, 0 loop farming!)
                in_haz_t = torch.from_numpy(in_haz_np).to(dev)
                z_u = F.normalize(out["z_glob"].float(), dim=-1)
                z_cos = (z_u * prev_z_u).sum(dim=-1)
                prev_z_u = z_u
                moving_t = (d_pix_t > 0.015) & (z_cos < 0.985) & (~is_fade_t) & (~in_haz_t) & (~first_t)
                r_int_raw, v_n_np, is_new_np, z_cent_t, sp_dist_np = ngu.step(
                    out["dino_pred"],
                    first_t,
                    moving_t,
                    stage_hud=stage_now,
                    phi_now=phi_ema,
                    allow_insert=(upd >= start_upd + int(a.warmup_updates)),
                    reset_dist=(fresh_st | (ep_age <= 10)),
                )
                upd_d = keep_m & (~fresh_st)
                tdepth_ema[upd_d] = 0.70 * tdepth_ema[upd_d] + 0.30 * sp_dist_np[upd_d]
                buf_tdepth[:, ti] = torch.from_numpy(sp_dist_np).to(dev)

                # Strictly non-farmable Monotonic HWM breakthrough (Qwen4 phi + Exact Shortest-Path Frontier Depth!)
                r_prog_np = np.zeros(B, dtype=np.float32)
                if oracle_ready:
                    valid_hwm = (~is_fade_np) & (~in_haz_np) & (ep_age >= 15)
                    d_hwm = np.clip(phi_ema - phi_hwm, 0.0, 3.0)
                    r_prog_np = np.where(valid_hwm, 2.5 * d_hwm, 0.0).astype(np.float32)
                    phi_hwm = np.where(valid_hwm, np.maximum(phi_hwm, phi_ema), phi_hwm)
                else:
                    phi_hwm = phi_ema.copy()

                d_ready = upd >= start_upd + 20
                r_deep_np = np.zeros(B, dtype=np.float32)
                if d_ready:
                    valid_d = (~is_fade_np) & (~in_haz_np) & (ep_age >= 15) & (~fresh_st)
                    d_gain = np.clip(tdepth_ema - tdepth_hwm, 0.0, 1.5)
                    d_w = np.where(stage_now, 4.5, 0.0)
                    r_deep_np = np.where(valid_d, d_w * d_gain, 0.0).astype(np.float32)
                    tdepth_hwm = np.where(valid_d, np.maximum(tdepth_hwm, tdepth_ema), tdepth_hwm)
                else:
                    tdepth_hwm = tdepth_ema.copy()

                # Real pixel HUD + monotonic progress + shortest-path frontier climb + one-time hazard entry
                r_ext_np = (
                    50.0 * hud_o["obj_pos"]
                    - 2.0 * hud_o["obj_neg"]
                    + 1.5 * hud_o["prog_pos"]
                    - 0.40 * np.minimum(hud_o["hurt"], 4.0)
                    - 2.0 * hud_o["dead"].astype(np.float32)
                    + 8.0 * first_stage.astype(np.float32)
                    + r_prog_np
                    + r_deep_np
                    - 2.5 * haz_enter.astype(np.float32)
                ).astype(np.float32)

                if oracle_ready:
                    prog_gate = 0.55 * torch.sigmoid(0.75 * (torch.from_numpy(phi_ema).to(dev) - 0.5))
                else:
                    prog_gate = 0.28
                r_int_t = r_int_raw * prog_gate

                fresh_ep_hit = (r_int_raw.cpu().numpy() > 0.0) | (hud_o["obj_pos"] > 0.5) | (hud_o["prog_pos"] > 0.5) | first_stage | is_fade_np | first_np
                idle_cl_ticks = np.where(fresh_ep_hit, 0, idle_cl_ticks + 1)
                bored_np = (idle_cl_ticks > 100) & (~in_haz_np) & (~is_fade_np) & (~first_np)
                if bored_np.any():
                    r_int_t = r_int_t - 0.025 * torch.from_numpy(bored_np.astype(np.float32)).to(dev)
                buf_z_cent[:, ti] = z_cent_t.half()

                # Deep-Frontier Two-Phase Go-Explore on b=16..47:
                # Phase 0: Crisp focused climb straight back up to 80% of the fleet's deepest frontier (beta=0.05)
                # Phase 2: The instant Mario arrives at the frontier, unleash 20s beta=1.60 + EZ-Greedy exploration burst!
                eff_beta = pol_beta_t.clone()
                if go_hi > go_lo and d_ready and d_front_ema >= 0.40:
                    for gb in range(go_lo, go_hi):
                        if not stage_now[gb]:
                            go_phase[gb] = 0
                            go_timer[gb] = 0
                            continue
                        if go_phase[gb] == 0:
                            eff_beta[gb] = 0.05
                            if (not is_fade_np[gb]) and (not in_haz_np[gb]) and (tdepth_ema[gb] >= 0.80 * d_front_ema):
                                go_phase[gb] = 2
                                go_timer[gb] = 200
                                cum_arrives += 1
                        else:
                            eff_beta[gb] = 1.60
                            go_timer[gb] -= 1
                            if go_timer[gb] <= 0 or (tdepth_ema[gb] < 0.45 * d_front_ema):
                                go_phase[gb] = 0
                                go_timer[gb] = 0
                                ez_hold[gb] = 0

                buf_betas[:, ti] = eff_beta
                buf_sticks[:, ti] = stick
                buf_sws[:, ti] = sw
                buf_btns[:, ti] = btns.float()
                buf_lps[:, ti] = lp
                buf_v_ext[:, ti] = out["v_ext"].float()
                buf_v_int[:, ti] = out["v_int"].float()
                buf_r_ext[:, ti] = torch.from_numpy(r_ext_np).to(dev)
                buf_r_int[:, ti] = r_int_t
                buf_haz[:, ti] = in_haz_t.float()
                buf_phi[:, ti] = torch.from_numpy(phi_ema).to(dev)
                buf_z_glob[:, ti] = out["z_glob"].float()

                buf_fade[ti] = is_fade_np
                buf_stage[ti] = stage_now
                buf_star[ti] = hud_o["obj_pos"] > 0.5
                buf_coin[ti] = hud_o["prog_pos"]
                buf_visits[ti] = v_n_np
                buf_is_new[ti] = is_new_np
                buf_phys4[ti, :, 0] = stage_now.astype(np.float32)
                buf_phys4[ti, :, 1] = hud_o["health_vis"].astype(np.float32)
                buf_phys4[ti, :, 2] = np.clip(hud_o["health_val"] / 8.0, -0.1, 1.0)
                buf_phys4[ti, :, 3] = np.clip(d_pix_np, 0.0, 1.0)

                # Step game environment
                frames_np = env.step(pad).copy()
                prev_stick = stick.long()
                prev_btns = btns.float()
                total_ticks += B

                # Evaluation-only live telemetry counters (strictly H1 logging!)
                if a.game == "sm64":
                    tel = env.telem()
                    lv = tel["level"]
                    act = tel["action"].astype(np.int64)
                    live_L6 |= (lv == 6)
                    m9 = (lv == 9)
                    live_L9 |= m9
                    if m9.any():
                        yb = float(tel["y"][m9].max())
                        live_y_bob = max(live_y_bob, yb)
                        sm = m9 & (tel["y"] > 4000.0) & (np.hypot(tel["x"] - 1636.0, tel["z"] + 5567.0) < 1500.0)
                        if sm.any():
                            live_sum += int(sm.sum())
                    hv_now = np.isin(act, HEAVY_SM64)
                    live_grabs += int((hv_now & (~prev_hv_live)).sum())
                    prev_hv_live = hv_now
                    live_water += int(((lv == 16) & ((act & 0x1C0) == 0xC0)).sum())
                live_stars += int((hud_o["obj_pos"] > 0.5).sum())
                live_coins += int(hud_o["prog_pos"].sum())

            roll_s = time.perf_counter() - t_roll0
            cum_stars_live += live_stars
            cum_summit_live += live_sum
            cum_grabs_live += live_grabs

            # Bootstrap terminal values on post-rollout frame
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                last_first = torch.from_numpy(env.dones()).to(dev)
                last_gpu = torch.from_numpy(np.ascontiguousarray(frames_np)).to(dev, non_blocking=True)
                last_120 = (
                    F.interpolate(last_gpu.permute(0, 3, 1, 2).float(), (ENC_H, ENC_W), mode="area")
                    .round()
                    .clamp(0, 255)
                    .to(torch.uint8)
                    .permute(0, 2, 3, 1)
                )
                last_out = net.step(last_120, prev_stick, prev_btns, pol_idx_t, h_cur, first=last_first, goal=goal_cur)
                v_ext_last = last_out["v_ext"].float()
                v_int_last = last_out["v_int"].float()

            # Compute Decoupled Agent57 GAEs and combine in REAL reward scale (extrinsic always dominates!)
            dones_next = torch.cat([buf_firsts[:, 1:], last_first.unsqueeze(1)], dim=1)
            adv_ext, ret_ext = compute_gae(buf_r_ext, buf_v_ext, dones_next, v_ext_last, pol_gamma_t, lam=0.95)
            adv_int, ret_int = compute_gae(buf_r_int, buf_v_int, dones_next, v_int_last, torch.full_like(pol_gamma_t, 0.985), lam=0.95)

            adv_tot = adv_ext + buf_betas * adv_int
            adv_tot = (adv_tot - adv_tot.mean()) / adv_tot.std().clamp_min(1e-4)

            # Push elite & PATR frontier chunks into Replay (top 20 + any star/stage/coin/doorway-fade chunks)
            imgs_120_cpu = buf_imgs_120.cpu().numpy()
            sticks_cpu = buf_sticks.cpu().numpy().astype(np.uint8)
            sws_cpu = buf_sws.cpu().numpy()
            btns_cpu = buf_btns.cpu().numpy().astype(np.uint8)
            psticks_cpu = buf_prev_sticks.cpu().numpy().astype(np.uint8)
            pbtns_cpu = buf_prev_btns.cpu().numpy().astype(np.uint8)
            firsts_cpu = buf_firsts.cpu().numpy()
            h_init_cpu = h_chunk_init.half().cpu().numpy()
            r_ext_cpu = buf_r_ext.cpu().numpy()
            ret_ext_cpu = ret_ext.cpu().numpy()
            haz_cpu = buf_haz.cpu().numpy()
            phi_cpu = buf_phi.cpu().numpy()
            r_int_cpu = buf_r_int.cpu().numpy()
            td_cpu = (ret_ext - buf_v_ext).abs().mean(dim=1).cpu().numpy()
            tdepth_cpu = buf_tdepth.cpu().numpy()
            # Track rolling 90th-percentile frontier depth across active-stage bodies for Deep-Frontier Go-Explore!
            st_depths = tdepth_cpu[buf_stage.T]
            if st_depths.size >= 64:
                d_p90_now = float(np.percentile(st_depths, 90))
                d_front_ema = 0.94 * d_front_ema + 0.06 * d_p90_now

            phi_cut = float(np.percentile(phi_cpu, 75))
            el_scores = np.zeros(B, dtype=np.float32)
            fr_scores = np.zeros(B, dtype=np.float32)
            for b_i in range(B):
                has_st = bool(buf_star[:, b_i].any())
                st_frac = float(buf_stage[:, b_i].mean())
                c_sum = float(buf_coin[:, b_i].sum())
                ret_m = float(ret_ext_cpu[b_i].mean())
                phi_max = float(phi_cpu[b_i].max())
                d_max = float(tdepth_cpu[b_i].max()) if st_frac > 0.1 else 0.0
                r_int_pos = float(np.maximum(0.0, r_int_cpu[b_i]).sum())
                rare_st_new = float((buf_is_new[:, b_i] & buf_stage[:, b_i]).sum())
                el_scores[b_i] = (
                    100.0 * float(has_st)
                    + 12.0 * st_frac
                    + 4.0 * c_sum
                    + 1.5 * max(0.0, phi_max)
                    + max(0.0, ret_m)
                    + 10.0 * d_max
                    + 4.0 * r_int_pos
                    + 10.0 * min(5.0, rare_st_new)
                )
                g_k = max(0.0, phi_cut - float(phi_cpu[b_i].mean()))
                fr_scores[b_i] = (g_k * g_k) * 0.1 + 0.5 * float(td_cpu[b_i]) + 2.0 * st_frac + float(np.maximum(0.0, r_int_cpu[b_i]).mean())

            must_keep = set(np.flatnonzero((buf_star.any(axis=0)) | (buf_coin.sum(axis=0) > 0) | (buf_stage.any(axis=0))).tolist())
            top_el = set(np.argsort(el_scores)[-8:].tolist())
            top_fr = set(np.argsort(fr_scores)[-12:].tolist())
            keep_ids = list(must_keep | top_el | top_fr)[:28]
            replay.decay_non_star(0.997)
            mid_z_cpu = buf_z_cent[:, T // 2].cpu().numpy()  # (B, 768) fp16 (3.2s future)
            end_z_cpu = buf_z_cent[:, -1].cpu().numpy()      # (B, 768) fp16 (6.4s..38.4s future)
            # Multi-horizon geometric HER stamping (up to 38.4s future goals across unbroken episodes, 0 graphs!)
            for b_i in range(B):
                if bool(firsts_cpu[b_i].any()):
                    ep_chunks[b_i].clear()
                else:
                    for pc in ep_chunks[b_i]:
                        if rng.random() < 0.5:
                            pc["end_z"][:] = end_z_cpu[b_i]

            for b_i in keep_ids:
                ch_d = {
                    "imgs": imgs_120_cpu[b_i].copy(),
                    "sticks": sticks_cpu[b_i].copy(),
                    "sws": sws_cpu[b_i].copy(),
                    "btns": btns_cpu[b_i].copy(),
                    "prev_sticks": psticks_cpu[b_i].copy(),
                    "prev_btns": pbtns_cpu[b_i].copy(),
                    "firsts": firsts_cpu[b_i].copy(),
                    "h_init": h_init_cpu[b_i].copy(),
                    "r_ext": r_ext_cpu[b_i].copy(),
                    "ret_ext": ret_ext_cpu[b_i].copy(),
                    "haz": haz_cpu[b_i].copy(),
                    "mid_z": mid_z_cpu[b_i].copy(),
                    "end_z": end_z_cpu[b_i].copy(),
                }
                replay.add_chunk(
                    ch_d,
                    elite_score=float(el_scores[b_i]),
                    frontier_score=float(fr_scores[b_i]),
                    has_star=bool(buf_star[:, b_i].any()),
                )
                if not bool(firsts_cpu[b_i].any()):
                    ep_chunks[b_i].append(ch_d)
                    if len(ep_chunks[b_i]) > 6:
                        ep_chunks[b_i].pop(0)

            # Submit async GPU-1 DINOv3+Depth + GPU-2 Qwen4 BT batch (every upd early, then every 2 upds)
            if prior_teacher is not None and (upd <= 120 or upd % 2 == 1):
                n_s = buf_frames_240.shape[0]
                pick_s = rng.integers(0, n_s, size=64)
                pick_b = rng.integers(0, B, size=64)
                sub_fr = buf_frames_240[pick_s, pick_b]
                sub_p4 = buf_phys4[np.minimum(pick_s * f240_stride, T - 1), pick_b]

                # Harvest 10 causal 3-frame clips [t-15, t-6, t] prioritizing stage, post-fade rooms & new clusters!
                cands = []
                fade_trans = (buf_fade[:-1] & (~buf_fade[1:])).any(axis=0)
                new_cl = buf_is_new.any(axis=0)
                cand_bodies = list(
                    dict.fromkeys(
                        np.flatnonzero(buf_stage.any(axis=0)).tolist()[:4]
                        + np.flatnonzero(fade_trans).tolist()[:3]
                        + np.flatnonzero(new_cl).tolist()[:3]
                        + rng.choice(B, size=min(8, B), replace=False).tolist()
                    )
                )[:10]
                s_lo = min(5, max(0, n_s - 1))
                for cb in cand_bodies:
                    if fade_trans[cb]:
                        ft_idx = np.flatnonzero(buf_fade[:-1, cb] & (~buf_fade[1:, cb]))
                        t_post = min(T - 1, int(ft_idx[-1]) + 12)
                        cs = max(s_lo, min(n_s - 1, t_post // f240_stride))
                    elif new_cl[cb]:
                        nt_idx = np.flatnonzero(buf_is_new[:, cb])
                        cs = max(s_lo, min(n_s - 1, int(nt_idx[-1]) // f240_stride))
                    else:
                        cs = int(rng.integers(s_lo, max(s_lo + 1, n_s)))
                    ct = min(T - 1, cs * f240_stride)
                    if buf_fade[ct, cb]:
                        continue  # NEVER admit fade/wipe transition screens into progress archive!
                    clip = [
                        buf_frames_240[max(0, cs - 5), cb].copy(),
                        buf_frames_240[max(0, cs - 2), cb].copy(),
                        buf_frames_240[cs, cb].copy(),
                    ]
                    st_tag = "stage_hud=YES" if buf_stage[ct, cb] else "stage_hud=NO"
                    fd_tag = "_fade1" if fade_trans[cb] else ""
                    vn = int(buf_visits[ct, cb])
                    meta = f"u{upd}_b{cb}_{st_tag}{fd_tag}_v{vn}_c{int(buf_coin[:, cb].sum())}"
                    cands.append({"clip": clip, "phys_4": buf_phys4[ct, cb].copy(), "meta": meta, "is_win": bool(buf_star[:, cb].any())})

                # Zero-VLM self-verified winning chains on real pixel HUD Stars!
                win_chains = []
                for wb in np.flatnonzero(buf_star.any(axis=0)):
                    wt = int(np.flatnonzero(buf_star[:, wb])[0])
                    ws_end = min(n_s - 1, wt // f240_stride)
                    ss = np.unique(np.linspace(0, ws_end, 5).round().astype(int))
                    if len(ss) >= 2:
                        wc = [
                            {
                                "clip": [
                                    buf_frames_240[max(0, int(si) - 5), wb].copy(),
                                    buf_frames_240[max(0, int(si) - 2), wb].copy(),
                                    buf_frames_240[int(si), wb].copy(),
                                ],
                                "phys_4": buf_phys4[min(T - 1, int(si) * f240_stride), wb].copy(),
                                "meta": f"u{upd}_WIN_stage_hud=YES",
                            }
                            for si in ss
                        ]
                        win_chains.append(wc)
                prior_teacher.submit_batch(sub_fr, sub_p4, cand_items=cands, win_chains=win_chains)

            # ======================== OPTIMIZATION PHASE (GPU 0) ========================
            t_opt0 = time.perf_counter()
            net.train()
            is_warmup = upd <= start_upd + int(a.warmup_updates)
            l_pi_sum = l_ve_sum = l_vi_sum = ent_sum = kl_sum = 0.0
            n_mb = 0
            mb_size = max(4, B // 4)
            ent_meas = torch.zeros(B, device=dev)

            for _ep in range(2):
                perm = torch.randperm(B, device=dev)
                for s0 in range(0, B, mb_size):
                    idx = perm[s0 : s0 + mb_size]
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                        fw = net.forward_seq(
                            buf_imgs_120[idx],
                            buf_prev_sticks[idx],
                            buf_prev_btns[idx],
                            pol_idx_t[idx],
                            h_chunk_init[idx],
                            buf_firsts[idx],
                            goal=buf_goals[idx],
                        )
                        forced_mb = buf_firsts[idx] | (buf_prev_sticks[idx] == STILL)
                        new_lp, ent = action_log_prob_and_entropy(
                            fw["stick_logits"],
                            fw["sw_logit"],
                            fw["btn_logits"],
                            buf_sticks[idx],
                            buf_sws[idx],
                            buf_btns[idx],
                            allowed_t,
                            forced_sw=forced_mb,
                        )
                        ratio = (new_lp - buf_lps[idx]).clamp(-10.0, 10.0).exp()
                        adv_mb = adv_tot[idx]
                        surr1 = ratio * adv_mb
                        surr2 = ratio.clamp(0.80, 1.20) * adv_mb
                        l_pi = -torch.min(surr1, surr2).mean()
                        l_ve = net.v_ext_head.loss(fw["v_ext_logits"], ret_ext[idx])
                        l_vi = net.v_int_head.loss(fw["v_int_logits"], ret_int[idx])
                        ent_per_b = ent.mean(dim=1)
                        ent_m = ent_per_b.mean()
                        ent_bonus = (ent_coef_t[idx] * ent_per_b).mean()
                        if _ep == 1:
                            ent_meas[idx] = ent_per_b.detach()

                        # Zero-forgetting Hub KL anchor ONLY on unconditional ticks outside courses (~stage_hud) & decays once stars>0!
                        l_hub = torch.tensor(0.0, device=dev)
                        if hub_net is not None and float(a.hub_anchor) > 0.0:
                            uncond_m = (buf_goals[idx].abs().sum(dim=-1) < 1e-6).float()
                            hub_mask = torch.from_numpy((~buf_stage[:, idx.cpu().numpy()]).T).to(dev, dtype=torch.float32) * uncond_m
                            if hub_mask.sum() > 0:
                                with torch.no_grad():
                                    hfw = hub_net.forward_seq(
                                        buf_imgs_120[idx],
                                        buf_prev_sticks[idx],
                                        buf_prev_btns[idx],
                                        pol_idx_t[idx],
                                        h_chunk_init[idx],
                                        buf_firsts[idx],
                                    )
                                p_ref = F.softmax(hfw["stick_logits"].float(), dim=-1)
                                kl_s = (p_ref * (F.log_softmax(hfw["stick_logits"].float(), dim=-1) - F.log_softmax(fw["stick_logits"].float(), dim=-1))).sum(dim=-1)
                                pb_ref = torch.sigmoid(hfw["btn_logits"].float())
                                kl_b = (F.binary_cross_entropy_with_logits(fw["btn_logits"].float(), pb_ref, reduction="none") * allowed_t.float().view(1, 1, -1)).sum(dim=-1)
                                l_hub = ((kl_s + 0.5 * kl_b) * hub_mask).sum() / hub_mask.sum().clamp_min(1.0)

                        hub_w = float(a.hub_anchor) * (0.15 if (saved_stars >= 1 or cum_stars_live >= 1) else 1.0)
                        if is_warmup:
                            loss = l_ve + 0.5 * l_vi + hub_w * l_hub
                        else:
                            loss = l_pi + 0.8 * l_ve + 0.4 * l_vi - ent_bonus + hub_w * l_hub

                    opt.zero_grad(set_to_none=True)
                    goal_opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.main_params(), 1.0)
                    torch.nn.utils.clip_grad_norm_(net.goal_params(), 1.0)
                    opt.step()
                    goal_opt.step()

                    l_pi_sum += float(l_pi.detach())
                    l_ve_sum += float(l_ve.detach())
                    l_vi_sum += float(l_vi.detach())
                    ent_sum += float(ent_m.detach())
                    kl_sum += float((buf_lps[idx] - new_lp).detach().mean())
                    n_mb += 1

            # SAC-style per-policy adaptive entropy temperature (zero hand-tuned decay; prevents entropy collapse forever!)
            if not is_warmup:
                ent_coef_t = (ent_coef_t * torch.exp(0.03 * (ent_tgt_t - ent_meas))).clamp(3e-4, 0.08)

            # Off-Policy SIL + 5-Step EfficientZero World Model + Gumbel-MuZero Frontier Search Distillation!
            l_sil_val = l_dyn_val = l_srch_val = l_gcsl_val = 0.0
            rep_b = replay.sample(min(16, B), dev, elite_frac=0.5)
            if rep_b is not None:
                rb = rep_b["imgs"].shape[0]
                pol0 = torch.zeros(rb, device=dev, dtype=torch.long)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                    rfw = net.forward_seq(
                        rep_b["imgs"],
                        rep_b["prev_sticks"],
                        rep_b["prev_btns"],
                        pol0,
                        rep_b["h_init"],
                        rep_b["firsts"],
                    )
                    # 1) SIL: pure exploiter j=0 absorbs explorers' breakthroughs (Oh et al. exact mean scaling!)
                    forced_r = rep_b["firsts"] | (rep_b["prev_sticks"] == STILL)
                    sil_lp, _ = action_log_prob_and_entropy(
                        rfw["stick_logits"],
                        rfw["sw_logit"],
                        rfw["btn_logits"],
                        rep_b["sticks"],
                        rep_b["sws"],
                        rep_b["btns"],
                        allowed_t,
                        forced_sw=forced_r,
                    )
                    adv_sil = (rep_b["ret_ext"] - rfw["v_ext"].detach()).clamp(0.0, 4.0)
                    w_sil = (adv_sil > 0.25).float()
                    l_sil_pi = (w_sil * adv_sil * (-sil_lp)).mean()
                    l_sil_v = net.v_ext_head.loss(rfw["v_ext_logits"], rep_b["ret_ext"])

                    # 2) EfficientZero K=5-step Latent Dynamics unroll
                    k_unroll = 5
                    h_seq_f = rfw["h_seq"].float()
                    t0s = torch.randint(0, max(1, T - k_unroll - 1), (rb,), device=dev)
                    bi_ar = torch.arange(rb, device=dev)
                    h_d = h_seq_f[bi_ar, t0s]
                    alive = torch.ones(rb, device=dev, dtype=torch.bool)
                    l_dyn = torch.tensor(0.0, device=dev)
                    cos_list = []
                    for kk in range(k_unroll):
                        tk = t0s + kk
                        tk1 = tk + 1
                        alive = alive & (~rep_b["firsts"][bi_ar, tk1])
                        h_d, r_lg, hz_lg = net.dyn.step(h_d, rep_b["sticks"][bi_ar, tk], rep_b["btns"][bi_ar, tk])
                        if alive.any():
                            l_cos, cos_m = net.dyn.simsiam_loss(h_d[alive], h_seq_f[bi_ar[alive], tk1[alive]])
                            l_r = net.dyn.r_head.loss(r_lg[alive], rep_b["r_ext"][bi_ar[alive], tk[alive]])
                            l_hz = F.binary_cross_entropy_with_logits(hz_lg[alive], rep_b["haz"][bi_ar[alive], tk[alive]])
                            l_dyn = l_dyn + (l_cos + 0.5 * l_r + 0.3 * l_hz) / float(k_unroll)
                            cos_list.append(float(cos_m.detach()))
                    if cos_list:
                        cm = float(np.mean(cos_list))
                        dyn_cos_ema = 0.95 * dyn_cos_ema + 0.05 * cm if dyn_cos_ema > 0 else cm
                        if dyn_cos_ema > 0.85 and upd > int(a.warmup_updates) + 100:
                            dyn_ready = True

                    # 3) Move-37 Gumbel-MuZero Frontier Search Distillation (strictly on fresh decision roots!)
                    l_srch = torch.tensor(0.0, device=dev)
                    if dyn_ready and (not is_warmup):
                        rt_t = torch.randint(0, T, (rb,), device=dev)
                        h_roots = h_seq_f[bi_ar, rt_t].detach()
                        plan = gumbel_muzero_plan(net, h_roots, allowed_t, m_actions=8, depth=4, macro_hold=2)
                        sl_roots = rfw["stick_logits"][bi_ar, rt_t].float()
                        vl_roots = rfw["v_ext_logits"][bi_ar, rt_t]
                        l_srch = -(plan["pi_improve"] * F.log_softmax(sl_roots, dim=-1)).sum(dim=-1).mean()
                        l_srch = l_srch + 0.25 * net.v_ext_head.loss(vl_roots, plan["v_search"].detach())

                    loss_rep = (0.0 if is_warmup else 0.10 * l_sil_pi) + 0.40 * l_sil_v + 0.60 * l_dyn + 0.02 * l_srch

                opt.zero_grad(set_to_none=True)
                loss_rep.backward()
                torch.nn.utils.clip_grad_norm_(net.main_params(), 1.0)
                opt.step()
                l_sil_val = float(l_sil_pi.detach())
                l_dyn_val = float(l_dyn.detach())
                l_srch_val = float(l_srch.detach())

            # Clean supervised distillation of exact O(1) shortest-path geodesic depth into aux_tdepth (<0.5ms, zero collapse!)
            f_td = buf_td_feat.reshape(-1, 908)
            y_td_all = buf_tdepth.reshape(-1)
            l_td_val = 0.0
            for _ in range(8):
                si = torch.randint(0, f_td.shape[0], (min(1024, f_td.shape[0]),), device=dev)
                pred_td = net.score_tdepth_feat(f_td[si])
                l_td = F.smooth_l1_loss(pred_td, y_td_all[si])
                tdepth_opt.zero_grad(set_to_none=True)
                l_td.backward()
                torch.nn.utils.clip_grad_norm_(net.tdepth_params(), 2.0)
                tdepth_opt.step()
                l_td_val = float(l_td.detach())

            # Async GPU-1 Pretrained Prior + Stratified Qwen4 BT Oracle Distillation (<4 ms on GPU 0!)
            l_dist_val = 0.0
            if prior_teacher is not None:
                db = prior_teacher.pop_distill_batch()
                if db is not None:
                    oracle_ready = bool(db["oracle_ready"])
                    di = db["imgs_120"].to(dev, non_blocking=True)
                    dt_dep = db["depth_n"].to(dev, non_blocking=True)
                    dt_dino = db["dino_cls"].to(dev, non_blocking=True)
                    dt_phi = db["phi"].to(dev, non_blocking=True)
                    dt_haz = db["haz_p"].to(dev, non_blocking=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                        ao = net.encode_aux(di)
                        l_d = F.smooth_l1_loss(ao["depth_pred"].float(), dt_dep.float())
                        l_c = (1.0 - F.cosine_similarity(ao["dino_pred"].float(), dt_dino.float(), dim=-1)).mean()
                        l_dist = 0.60 * l_d + 0.60 * l_c
                        if oracle_ready:
                            l_dist = (
                                l_dist
                                + 0.25 * F.smooth_l1_loss(ao["phi_pred"].float(), dt_phi.float())
                                + 0.25 * F.binary_cross_entropy_with_logits(ao["haz_logit"].float(), dt_haz.float())
                            )
                    opt.zero_grad(set_to_none=True)
                    l_dist.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
                    l_dist_val = float(l_dist.detach())

                    # Fast dedicated multi-step phi/haz head fit on fresh + stratified archive anchors (<1.5 ms!)
                    if oracle_ready:
                        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                            if db["arch_imgs"] is not None:
                                ai = torch.cat([di, db["arch_imgs"].to(dev, non_blocking=True)], dim=0)
                                y_phi = torch.cat([dt_phi, db["arch_phi"].to(dev, non_blocking=True)], dim=0).float()
                                y_haz = torch.cat([dt_haz, db["arch_haz"].to(dev, non_blocking=True)], dim=0).float()
                            else:
                                ai, y_phi, y_haz = di, dt_phi.float(), dt_haz.float()
                            f_a, zg_a, _ = net.enc(ai)
                            dp_a = net.aux_depth(f_a).squeeze(1).detach().float()
                            dn_a = net.aux_dino(zg_a).detach().float()
                            zg_a = zg_a.detach().float()
                        for _ in range(24):
                            pp, hl = net.score_phi_haz(zg_a, dn_a, dp_a)
                            lp_fit = F.smooth_l1_loss(pp, y_phi) + 0.75 * F.binary_cross_entropy_with_logits(hl, y_haz)
                            phi_opt.zero_grad(set_to_none=True)
                            lp_fit.backward()
                            torch.nn.utils.clip_grad_norm_(net.phi_params(), 2.0)
                            phi_opt.step()

            # 0-VLM empirical (rare_frontier > overvisited_hub_dead_end) de-biasing into GlobalProgressArchive!
            if prior_teacher is not None and upd % 10 == 0:
                debias_p = ngu.harvest_debias_pairs(rng, max_pairs=8)
                if debias_p:
                    prior_teacher.submit_debias_pairs(debias_p)
            opt_s = time.perf_counter() - t_opt0

            # Lifelong save sync every 25 updates
            if a.lifelong and upd % 25 == 0:
                saved_stars = sync_lifelong_save(a.game, sims_dir, lifelong_save)

            # Logging every 10 updates
            if upd % 10 == 0 or upd == start_upd + 1:
                now = time.perf_counter()
                dt_log = max(now - last_log_t, 1e-3)
                tps = (total_ticks - last_log_ticks) / dt_log
                bh_hr = tps / 10.0  # 10 ticks/sec = 1 body-sec/sec -> 36000 ticks/hr = 1 bh/hr -> tps/10 = bh/hr!
                last_log_t = now
                last_log_ticks = total_ticks
                bh_tot = total_ticks / 36000.0
                jst = prior_teacher.get_judge_stats() if prior_teacher is not None else {}
                exp_r = float(buf_r_ext[:n_pin].sum(dim=1).mean().item())
                all_r = float(buf_r_ext.sum(dim=1).mean().item())
                row = {
                    "u": upd,
                    "bh": round(bh_tot, 2),
                    "bh_hr": round(bh_hr, 1),
                    "roll_ms": round(roll_s * 1000.0, 1),
                    "opt_ms": round(opt_s * 1000.0, 1),
                    "L6": int(live_L6.sum()),
                    "L9": int(live_L9.sum()),
                    "y_bob": round(live_y_bob, 0),
                    "sum": cum_summit_live,
                    "grb": cum_grabs_live,
                    "S": cum_stars_live,
                    "C": live_coins,
                    "wat": round(live_water / float(B * T), 3),
                    "r_exp": round(exp_r, 2),
                    "r_all": round(all_r, 2),
                    "ent": round(ent_sum / max(1, n_mb), 3),
                    "cos": round(dyn_cos_ema, 3),
                    "srch": int(dyn_ready),
                    "orcl": int(oracle_ready),
                    "prefs": int(jst.get("prefs", 0)),
                    "j_acc": float(jst.get("acc", 0.0)),
                    "rep": f"{len(replay.elite)}/{len(replay.frontier)}",
                    "l_pi": round(l_pi_sum / max(1, n_mb), 3),
                    "l_sil": round(l_sil_val, 3),
                    "l_dyn": round(l_dyn_val, 3),
                    "l_dst": round(l_dist_val, 3),
                    "l_td": round(l_td_val, 4),
                    "d90": round(d_front_ema, 2),
                    "dM": round(float(buf_tdepth.max().item()), 2),
                    "cl": int(ngu.n_clusters),
                    "arr": int(cum_arrives),
                    "sv_s": saved_stars,
                }
                metrics_fp.write(json.dumps(row) + "\n")
                print(
                    f"[u={upd:05d} bh={bh_tot:6.1f} {bh_hr:5.0f}bh/h {roll_s*1000:4.0f}+{opt_s*1000:3.0f}ms] "
                    f"L6={row['L6']:2d} L9={row['L9']:2d} y={row['y_bob']:4.0f} sum={cum_summit_live} grb={cum_grabs_live} "
                    f"S={cum_stars_live} C={live_coins:2d} wat={row['wat']:.3f} cl={ngu.n_clusters:4d} d={row['d90']:.2f}/{row['dM']:.2f} arr={cum_arrives:4d} | "
                    f"rE={exp_r:+5.2f} ent={row['ent']:.2f} cos={dyn_cos_ema:.2f} srch={int(dyn_ready)} "
                    f"orcl={int(oracle_ready)}({row['prefs']}p/{row['j_acc']:.2f}) rep={row['rep']}",
                    flush=True,
                )

            # Periodic checkpoint + visual audit + honest blank-save frozen exam
            if (a.eval_every > 0 and upd % a.eval_every == 0) or upd == start_upd + int(a.updates):
                ck_latest = out_dir / "latest.pt"
                torch.save(
                    {
                        "net": net.clean_state_dict(),
                        "opt": opt.state_dict(),
                        "update": upd,
                        "bh": total_ticks / 36000.0,
                        "dyn_cos_ema": dyn_cos_ema,
                        "dyn_ready": dyn_ready,
                        "buttons": buttons,
                        "keep": keep,
                    },
                    ck_latest,
                )
                if prior_teacher is not None:
                    prior_teacher.request_audit_sheet(out_dir / f"prog_top_u{upd:05d}.jpg")
                    prior_teacher.save_archive(out_dir / "prog_archive.pt")

                ev = eval_frozen(
                    ck_latest,
                    out_dir,
                    f"u{upd:05d}",
                    a.game,
                    buttons,
                    keep,
                    a.eval_bodies,
                    a.eval_ticks,
                    a.seed + 10000 + upd,
                    use_search=False,
                )
                metrics_fp.write(json.dumps({"eval": ev, "u": upd, "bh": round(total_ticks / 36000.0, 2)}) + "\n")
                print(f"[EVAL u={upd:05d}] {json.dumps(ev)}", flush=True)
                score = (
                    ev["stars"] * 100000.0
                    + int(ev["summit"].split("/")[0]) * 10000.0
                    + int(ev["L9"].split("/")[0]) * 2000.0
                    + ev["y_bob_max"]
                    + int(ev["L6"].split("/")[0]) * 100.0
                )
                if score >= best_eval_score:
                    best_eval_score = score
                    torch.save(torch.load(ck_latest, map_location="cpu", weights_only=False), out_dir / "best.pt")

        metrics_fp.close()
    finally:
        env.close()
        hud.close()
        if prior_teacher is not None:
            prior_teacher.stop()


if __name__ == "__main__":
    main()
