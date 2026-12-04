import argparse
import copy
import json
import math
import shutil
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from couch import adapter
from couch.adapter.fleet import SAVE as SM64_SAVE, make as make_sm64_fleet, merge_saves
from couch.brain.cortex import (
    CortexNet,
    EpisodicSceneTracker,
    EpisodicViewMemory,
    EpisodicWorkingMemory,
    GOAL_DIM,
    LifelongNGU,
    MEM_DIM,
    MEM_SLOTS,
    ProgressSenseNet,
    STILL,
    TriEyeRND,
    VisualPlaceGraph,
    ar1_gauss_log_prob,
    encode_goal_str,
    encode_pad_vec,
    enforce_opposite_buttons,
    peak_soft_argmax,
    v_to_cells,
)
from couch.brain.nav_graph import SECTOR_NAMES, depth_sectors, describe_tri_eye_state
from couch.brain.progress_judge import AsyncProgressJudge
from couch.brain.s2_mind import DEFAULT_PORT, S2MindClient
from couch.brain.tri_eye import GRID_H, GRID_W, TriEye
from couch.brain.world_atlas import AsyncAtlasStrategist, WorldAtlas
from scripts.gate import EVAL, allowed_buttons
from scripts.train_cortex import GameHudSense, calibrate_phase1, compute_gae

HEAVY_SM64 = (0x08000208, 0x00000447, 0x80000589)


class MultiGpuTriEye:
    """Data-parallel frozen TriEye across multiple GPUs (e.g. RTX 4090 GPU 0 + GPU 1) with zero API change."""

    def __init__(self, devices: list[torch.device], batch_size: int, out_device: torch.device, use_vjepa: bool = True):
        self.devices = list(devices)
        self.out_device = out_device
        self.batch_size = int(batch_size)
        n_d = len(self.devices)
        splits = [batch_size // n_d + (1 if i < batch_size % n_d else 0) for i in range(n_d)]
        self.eyes = [TriEye(d, batch_size=max(1, s), use_vjepa=use_vjepa, use_cudagraph=(d.type == "cuda")) for d, s in zip(self.devices, splits)]
        self._pool = ThreadPoolExecutor(max_workers=n_d)

    def reset(self, batch_size: int):
        self.batch_size = int(batch_size)
        n_d = len(self.eyes)
        if batch_size <= 8 or n_d == 1:
            self.eyes[0].reset(batch_size)
            return
        splits = [batch_size // n_d + (1 if i < batch_size % n_d else 0) for i in range(n_d)]
        for ey, s in zip(self.eyes, splits):
            ey.reset(max(1, s))

    def step(self, frames: np.ndarray, first: np.ndarray | None = None) -> dict:
        n = int(frames.shape[0])
        n_d = len(self.eyes)
        if n <= 8 or n_d == 1:
            out = self.eyes[0].step(frames, first=first)
            if self.devices[0] != self.out_device:
                out = {k: (v.to(self.out_device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in out.items()}
            return out
        splits = [n // n_d + (1 if i < n % n_d else 0) for i in range(n_d)]
        offs = np.cumsum([0] + splits)

        def _run(idx: int):
            lo, hi = int(offs[idx]), int(offs[idx + 1])
            f_sub = frames[lo:hi]
            fi_sub = None if first is None else first[lo:hi]
            return self.eyes[idx].step(f_sub, first=fi_sub)

        futs = [self._pool.submit(_run, i) for i in range(n_d)]
        parts = [f.result() for f in futs]
        merged = {}
        for k in parts[0].keys():
            if torch.is_tensor(parts[0][k]):
                merged[k] = torch.cat([p[k].to(self.out_device, non_blocking=True) for p in parts], dim=0)
            else:
                merged[k] = np.concatenate([p[k] for p in parts], axis=0)
        return merged

    def close(self):
        self._pool.shutdown(wait=False)


def build_chunk_consistent_her(
    p_mb: torch.Tensor,
    cls_mb: torch.Tensor,
    rst_mb: torch.Tensor,
    haz_mb: torch.Tensor,
    nb: int,
    rng: np.random.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Chunk-consistent DINOv3 Hindsight Visual Goal Conditioning (R1081-strict, 0 VLM calls).
    Uses the EXACT same central-patch prototype and 2-ch spatial heatmap format as WorldAtlas.build_s2_guidance
    so self-supervised hindsight directly sharpens 10 Hz WorldAtlas breadcrumb navigation!
    """
    mb, T_len = p_mb.shape[:2]
    dev = p_mb.device
    her_map = torch.zeros(mb, T_len, 2, GRID_H, GRID_W, device=dev, dtype=torch.float32)
    her_vec = torch.zeros(mb, T_len, 3 + nb, device=dev, dtype=torch.float32)
    her_mask = torch.zeros(mb, T_len, device=dev, dtype=torch.float32)

    p_n = F.normalize(p_mb.float(), dim=-1)
    c_n = F.normalize(cls_mb.float(), dim=-1)
    rst_np = rst_mb.cpu().numpy()
    haz_np = haz_mb.cpu().numpy()
    yy = torch.arange(GRID_H, device=dev, dtype=torch.float32).view(1, GRID_H, 1)
    xx = torch.arange(GRID_W, device=dev, dtype=torch.float32).view(1, 1, GRID_W)

    for b in range(mb):
        # Pick up to 2 clean, non-reset, low-hazard sub-windows (14..26 ticks) per chunk
        for s0 in (0, T_len // 2):
            span = int(rng.integers(14, min(27, T_len - s0))) if (T_len - s0) > 15 else 0
            if span < 12:
                continue
            s1 = s0 + span
            if rst_np[b, s0 + 1 : s1 + 1].any() or float(haz_np[b, s0 : s1 + 1].mean()) > 0.25:
                continue
            if float((c_n[b, s0] * c_n[b, s1]).sum().item()) > 0.945:
                continue
            # Goal prototype at s1 (exact WorldAtlas._extract_node_proto formula!)
            pg_g = p_n[b, s1].view(GRID_H, GRID_W, 768)[3:11, 5:15].mean(dim=(0, 1))
            proto = F.normalize(pg_g, dim=-1)
            sim = torch.einsum("tnd,d->tn", p_n[b, s0:s1], proto).view(span, GRID_H, GRID_W)
            her_map[b, s0:s1, 0] = ((sim - 0.30) / 0.55).clamp(0.0, 1.0)
            valid = sim.clone()
            valid[:, :2, :] = -2.0
            pk_val, pk_idx = valid.flatten(1).max(dim=-1)
            pr = (pk_idx // GRID_W).float().view(span, 1, 1)
            pc = (pk_idx % GRID_W).float().view(span, 1, 1)
            vis = ((pk_val - 0.48) / 0.30).clamp(0.0, 1.0)
            g_pk = torch.exp(-0.5 * (((yy - pr) / 1.8) ** 2 + ((xx - pc) / 2.2) ** 2))
            her_map[b, s0:s1, 1] = vis.view(span, 1, 1) * g_pk
            px = ((pc.view(span) + 0.5) / float(GRID_W)) * 2.0 - 1.0
            py = ((pr.view(span) + 0.5) / float(GRID_H)) * 2.0 - 1.0
            her_vec[b, s0:s1, 0] = vis
            her_vec[b, s0:s1, 1] = px * vis
            her_vec[b, s0:s1, 2] = py * vis
            her_mask[b, s0:s1] = 1.0

    return her_map, her_vec, her_mask


class _AsyncFrontierScout:
    """Non-blocking background GPU-2 semantic scout for dedicated frontier explorer bodies ONLY.
    Zero stall on GPUs 0+1; never contaminates on-policy PPO gradients (masked out of l_pg);
    discovers deep landmarks/chokepoints/boss tactics for ProgressSenseNet & Breakthrough AWR.
    """

    def __init__(self, coach, game: str, buttons: tuple[str, ...], n_bodies: int):
        self.coach = coach
        self.game = str(game)
        self.buttons = tuple(buttons)
        self.nb = len(self.buttons)
        self._lock = threading.Lock()
        self._req = None
        self._cmds: dict[int, dict] = {}
        self._hist: dict[int, deque] = {i: deque(maxlen=10) for i in range(int(n_bodies))}
        self._stop = threading.Event()
        self._wake = threading.Event()
        self.calls = 0
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def clear_body(self, bi: int):
        with self._lock:
            self._cmds.pop(int(bi), None)
            if int(bi) in self._hist:
                self._hist[int(bi)].clear()

    def submit(self, idxs: list[int], clips: list[list[np.ndarray]], patches: np.ndarray, notes: list[str]):
        enriched = []
        with self._lock:
            for bi, nt in zip(idxs, notes):
                h_b = self._hist.get(int(bi))
                if h_b:
                    enriched.append(f"{nt} Recent 25s trail (avoid loops): {' -> '.join(list(h_b)[-6:])}")
                else:
                    enriched.append(nt)
            self._req = (list(idxs), clips, patches, enriched, time.perf_counter())
        self._wake.set()

    def get_cmd(self, bi: int, max_age_s: float = 4.5) -> dict | None:
        with self._lock:
            c = self._cmds.get(int(bi))
            if c is None or (time.perf_counter() - c["ts"]) > max_age_s:
                return None
            return c

    def _loop(self):
        while not self._stop.is_set():
            self._wake.wait(timeout=0.3)
            self._wake.clear()
            with self._lock:
                req = self._req
                self._req = None
            if req is None or self.coach is None:
                continue
            idxs, clips, patches, notes, _ = req
            try:
                labels, _ = self.coach.label_steer_clips(self.game, clips, notes=notes, scale=1, timeout=45.0)
                self.calls += len(clips)
                now = time.perf_counter()
                with self._lock:
                    for k, (bi, lb) in enumerate(zip(idxs, labels)):
                        if not lb.get("ok"):
                            continue
                        x, y, f = float(lb["x"]), float(lb["y"]), float(lb["f"])
                        r_i = int(np.clip(round(y * (GRID_H - 1)), 0, GRID_H - 1))
                        c_i = int(np.clip(round(x * (GRID_W - 1)), 0, GRID_W - 1))
                        pr = patches[k, r_i * GRID_W + c_i].astype(np.float32)
                        pr /= max(float(np.linalg.norm(pr)), 1e-6)
                        bv = np.zeros(self.nb, dtype=np.float32)
                        for bn in lb.get("b", []):
                            if bn in self.buttons:
                                bv[self.buttons.index(bn)] = 1.0
                        self._cmds[int(bi)] = {"gx": x * 2.0 - 1.0, "gy": y * 2.0 - 1.0, "gf": f, "gb": bv, "proto": pr, "ts": now}
                        if lb.get("s") and int(bi) in self._hist:
                            self._hist[int(bi)].append(f"{lb['s'][:32]}(x={x:.2f},f={f:+.1f})")
            except Exception:
                pass

    def close(self):
        self._stop.set()
        self._wake.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)


def make_hires_env(game: str, n: int, run_dir: Path, seed: int, buttons: tuple[str, ...], gpus_t: tuple[int, ...], hires: bool = True):
    """Launch parallel native game bodies. High-res 480x360 feeds lossless PNG clips to GPU-2 judge
    while area-downsampling cleanly to 320x240 for TriEye/HUD matching sealed gate.py.
    """
    if game == "sm64":
        fb = (480, 360) if hires else (320, 240)
        return make_sm64_fleet(n, run_dir, seed, shards=min(8, n), framebuffer=fb, buttons=buttons, prefix=(15, 25), gpus=gpus_t, restart_every=0)
    from couch.adapter import doom_senses

    return doom_senses.DoomPlayFleet(n, run_dir, seed, shards=min(8, n))


def resize_frames_320(frames: np.ndarray) -> np.ndarray:
    if frames.shape[1] == 240 and frames.shape[2] == 320:
        return frames
    t = torch.from_numpy(np.ascontiguousarray(frames)).permute(0, 3, 1, 2).float()
    out = F.interpolate(t, (240, 320), mode="area").round().clamp(0, 255).to(torch.uint8)
    return out.permute(0, 2, 3, 1).contiguous().numpy()


def sync_lifelong_save(game: str, sims_root: Path, save_out: Path) -> int:
    if game != "sm64":
        return -1
    paths = [p for p in sims_root.glob(f"**/sim*/{SM64_SAVE}") if p.is_file()]
    if save_out.is_file():
        paths.append(save_out)
    if not paths:
        return -1
    return int(merge_saves(paths, save_out))


def seed_sim_save(game: str, sim_dir: Path, save_src: Path):
    if game != "sm64" or (not save_src.is_file()):
        return
    sim_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(save_src, sim_dir / SM64_SAVE)


def _make_phys_t(obs_d: dict, depth_d: np.ndarray, nov_d: np.ndarray, device: torch.device) -> torch.Tensor:
    stall_sim = np.maximum(obs_d["cos16"], obs_d.get("loop_sim", obs_d["cos16"]))
    return torch.as_tensor(
        np.stack(
            [
                obs_d["sim4"],
                np.log1p(np.maximum(0.0, obs_d["vj_dyn"])),
                obs_d["is_fade"].astype(np.float32),
                np.clip(depth_d.astype(np.float32) / 4.0, 0.0, 2.0),
                nov_d,
                stall_sim,
            ],
            axis=1,
        ),
        device=device,
        dtype=torch.float32,
    )


def _make_prog_feat(obs_d: dict, nov_d: np.ndarray, device: torch.device) -> torch.Tensor:
    """Drift-free Markovian frozen-TriEye feature vector for Global ProgressSenseNet (zero scene-depth counter!)."""
    phys4 = torch.as_tensor(
        np.stack(
            [
                obs_d["sim4"],
                np.log1p(np.maximum(0.0, obs_d["vj_dyn"])),
                obs_d.get("loop_sim", obs_d["cos16"]),
                nov_d,
            ],
            axis=1,
        ),
        device=device,
        dtype=torch.float32,
    )
    return ProgressSenseNet.extract_feat(obs_d["cls"], obs_d["depth_map"], obs_d["vj_pool"], phys4)


def run_frozen_solo_eval(
    *,
    game: str,
    net: CortexNet,
    eye: TriEye,
    buttons: tuple[str, ...],
    keep: np.ndarray,
    device: torch.device,
    gpus_t: tuple[int, ...],
    sim_dir: Path,
    seed: int,
    bodies: int,
    ticks: int,
    gain_x: float,
    active_goal: str,
    lifelong_save: Path | None = None,
    sheet_path: Path | None = None,
) -> dict:
    """Pure frozen >=10 Hz CortexNet solo evaluation matching CortexArm (ZERO VLM, ZERO exploration!)."""
    t0 = time.perf_counter()
    nb = len(buttons)
    net.eval()
    R_np = net.polar_R().detach().cpu().numpy().astype(np.float32)
    if lifelong_save is not None and lifelong_save.is_file():
        for bi in range(bodies):
            seed_sim_save(game, sim_dir / f"sim{bi}", lifelong_save)

    eye.reset(bodies)
    hud = GameHudSense(game, bodies, device)
    scene_trk = EpisodicSceneTracker(bodies)
    view_mem = EpisodicViewMemory(bodies, device)
    work_mem = EpisodicWorkingMemory(bodies, device)
    place_g = VisualPlaceGraph(bodies)
    env = make_hires_env(game, bodies, sim_dir, seed, buttons, gpus_t, hires=False)
    try:
        frames = env.initial_frames().copy()
        still = np.zeros((bodies, 1 + nb), dtype=np.uint8)
        still[:, 0] = STILL
        for _ in range(EVAL[game]["warmup"]):
            frames = env.step(still).copy()

        h = torch.zeros(1, bodies, net.gru_dim, device=device)
        prev_pad = still.copy()
        loop_run = np.zeros(bodies, dtype=np.int32)
        recent_dead = np.zeros(bodies, dtype=np.int32)
        prev_phi = np.zeros(bodies, dtype=np.float32)
        prev_dphi = np.zeros(bodies, dtype=np.float32)
        prev_haz = np.zeros(bodies, dtype=np.float32)
        hud_obj = np.zeros(bodies, dtype=np.float32)
        hud_prog = np.zeros(bodies, dtype=np.float32)
        stage_run = np.zeros(bodies, dtype=np.int32)
        stage_hit = np.zeros(bodies, dtype=bool)
        phi_sum_e = 0.0
        phi_cnt_e = 0
        win_tick = np.full(bodies, ticks, dtype=np.int32)
        max_places = np.zeros(bodies, dtype=np.int32)

        diag_max_y = np.full(bodies, -1e9, dtype=np.float32)
        diag_l6 = np.zeros(bodies, dtype=bool)
        diag_l9 = np.zeros(bodies, dtype=bool)
        diag_stars = np.zeros(bodies, dtype=np.int32)
        diag_grabs = np.zeros(bodies, dtype=np.int32)
        prev_hv = np.zeros(bodies, dtype=bool)
        water_t = 0
        snaps: list[tuple[np.ndarray, str]] = []
        snap_ticks = set(np.linspace(0, max(1, ticks - 1), 16).round().astype(int).tolist())
        g_vec = torch.from_numpy(encode_goal_str(active_goal)).to(device=device, dtype=torch.float32)
        g_emb = g_vec.view(1, 1, GOAL_DIM).expand(bodies, 1, GOAL_DIM)

        for t in range(ticks):
            first = (t == 0) | env.dones()
            if first.any():
                h[:, torch.as_tensor(first, device=device, dtype=torch.bool)] = 0.0
                prev_pad[first] = 0
                prev_pad[first, 0] = STILL
                loop_run[first] = 0
                recent_dead[first] = 0
                stage_run[first] = 0
                prev_phi[first] = 0.0
                prev_dphi[first] = 0.0
                prev_haz[first] = 0.0

            obs = eye.step(frames, first=first)
            hud_o = hud.step(frames, first, obs["is_fade"])
            recent_dead = np.maximum(0, recent_dead - 1)
            recent_dead[hud_o["dead"]] = 45
            cls_np = obs["cls"].float().cpu().numpy()
            sc_ev, depth = scene_trk.step(cls_np, obs["is_fade"], first, frames=frames, recent_dead=(recent_dead > 0))
            vis_map, view_nov = view_mem.step(obs["p"], obs["cls"], first, obs["is_fade"])
            loop_run = np.where((~obs["is_fade"]) & (obs["loop_sim"] > 0.945), loop_run + 1, 0)
            pg = place_g.step(cls_np, obs["is_fade"], first | (sc_ev != 0), loop_trapped=(loop_run >= 12))

            prev_act = encode_pad_vec(prev_pad, nb, device)
            phys = _make_phys_t(obs, depth, view_nov, device)
            out8 = torch.as_tensor(
                np.stack(
                    [
                        prev_phi, prev_dphi, prev_haz, obs["loop_sim"],
                        np.maximum(obs["cos16"], obs["loop_sim"]), hud_o["prog_pos"],
                        pg["place_dead"], pg["place_nov"],
                    ],
                    axis=1,
                ),
                device=device,
                dtype=torch.float32,
            )
            mem_seq, mem_mask, _ = work_mem.step(
                obs["cls"], obs["vj_pool"], obs["depth_map"], prev_act, out8, first, obs["is_fade"],
                is_event=(sc_ev != 0) | (loop_run == 12),
            )

            with torch.no_grad():
                out = net.forward_seq(
                    obs["p"].unsqueeze(1), obs["dp"].unsqueeze(1), obs["cls"].unsqueeze(1),
                    obs["depth_map"].unsqueeze(1), obs["vj_grid"].unsqueeze(1), obs["vj_pool"].unsqueeze(1),
                    vis_map.unsqueeze(1), prev_act.unsqueeze(1), phys.unsqueeze(1),
                    h0=h, goal_emb=g_emb, mem_seq=mem_seq, mem_mask=mem_mask,
                    gain_x=gain_x, use_res=True,
                )
                h = out["h_last"].detach().clone()

            cur_phi = out["phi"][:, 0].cpu().numpy().astype(np.float32)
            cur_haz = torch.sigmoid(out["haz_logit"][:, 0]).cpu().numpy().astype(np.float32)
            lit_m = ~obs["is_fade"]
            prev_dphi = np.where(lit_m, cur_phi - prev_phi, 0.0)
            prev_phi = np.where(lit_m, cur_phi, prev_phi)
            prev_haz = np.where(lit_m, cur_haz, prev_haz)

            mu_v = out["mu_v"][:, 0].cpu().numpy()
            bp = torch.sigmoid(out["btn_logits"][:, 0]).cpu().numpy()
            cells = v_to_cells(mu_v, R_np)
            btns = enforce_opposite_buttons(((bp >= 0.5) & keep[None, :]).astype(np.uint8), bp, buttons)
            pad = np.concatenate([cells[:, None], btns], axis=1).astype(np.uint8)
            prev_pad = pad.copy()
            frames = env.step(pad).copy()

            st_raw = np.asarray(hud_o.get("stage_hud", np.zeros(bodies, bool)), dtype=bool)
            stage_run = np.where(st_raw, stage_run + 1, 0)
            for b in range(bodies):
                hud_obj[b] += float(hud_o["obj_pos"][b])
                hud_prog[b] += float(hud_o["prog_pos"][b])
                if stage_run[b] >= 8:
                    stage_hit[b] = True
                max_places[b] = max(max_places[b], int(pg["n_places"][b]))
                if hud_o["obj_pos"][b] > 0.0 and win_tick[b] == ticks:
                    win_tick[b] = t
            if lit_m.any():
                phi_sum_e += float(cur_phi[lit_m].mean())
                phi_cnt_e += 1

            tel = env.telem()
            if game == "sm64":
                for b in range(bodies):
                    lv, y, act = int(tel["level"][b]), float(tel["y"][b]), int(tel["action"][b])
                    hv = act in HEAVY_SM64
                    if hv and (not prev_hv[b]):
                        diag_grabs[b] += 1
                    prev_hv[b] = hv
                    diag_stars[b] = max(diag_stars[b], int(tel["stars"][b]))
                    if lv == 6:
                        diag_l6[b] = True
                    if lv == 16 and (act & 0x1C0) == 0x0C0:
                        water_t += 1
                    if lv == 9 and act != 0:
                        diag_l9[b] = True
                        if (act & 0x800) == 0 and y > diag_max_y[b]:
                            diag_max_y[b] = y
            if sheet_path is not None and t in snap_ticks:
                bi_s = int(np.argmax(diag_max_y)) if (game == "sm64" and np.any(diag_l9)) else 0
                if game == "sm64":
                    tag_s = f"b{bi_s} t{t} L{int(tel['level'][bi_s])} y={int(tel['y'][bi_s])} st={int(tel['stars'][bi_s])}"
                else:
                    tag_s = f"b{bi_s} t{t} fr={int(tel['frags'][bi_s])}"
                snaps.append((frames[bi_s].copy(), tag_s))
    finally:
        env.close()

    if sheet_path is not None and snaps:
        W_s, H_s, hdr_s, cols_s = 220, 165, 18, 8
        rows_s = (len(snaps) + cols_s - 1) // cols_s
        canv = Image.new("RGB", (cols_s * W_s, rows_s * (H_s + hdr_s)), (18, 18, 18))
        dr_s = ImageDraw.Draw(canv)
        for idx_s, (fr_s, tg_s) in enumerate(snaps):
            rs_i, cs_i = idx_s // cols_s, idx_s % cols_s
            x0_s, y0_s = cs_i * W_s, rs_i * (H_s + hdr_s)
            dr_s.text((x0_s + 3, y0_s + 2), tg_s[:34], fill=(235, 235, 235))
            canv.paste(Image.fromarray(fr_s).resize((W_s, H_s), Image.Resampling.LANCZOS), (x0_s, y0_s + hdr_s))
        sheet_path.parent.mkdir(parents=True, exist_ok=True)
        canv.save(sheet_path, quality=88)

    wins = int((hud_obj > 0).sum())
    mean_win_s = float(win_tick[hud_obj > 0].mean() / 10.0) if wins > 0 else float(ticks / 10.0)
    return {
        "sec": round(time.perf_counter() - t0, 1),
        "obj_rate": round(wins / max(1, bodies), 3),
        "mean_win_s": round(mean_win_s, 1),
        "stage_rate": round(float(stage_hit.mean()), 3),
        "mean_phi": round(phi_sum_e / max(1, phi_cnt_e), 3),
        "prog_mean": round(float(hud_prog.mean()), 2),
        "places_mean": round(float(max_places.mean()), 1),
        "diag": {
            "l6": f"{int(diag_l6.sum())}/{bodies}",
            "l9": f"{int(diag_l9.sum())}/{bodies}",
            "water": round(water_t / max(1, bodies * ticks), 3),
            "stood_y": [round(float(v), 0) if v > -1e8 else None for v in diag_max_y],
            "grabs": diag_grabs.tolist(),
            "stars": diag_stars.tolist(),
        },
    }


def main():
    ap = argparse.ArgumentParser(description="Cortex-RL: High-Throughput 10 Hz AR(1) PPO + 30s Memory + Async GPU-2 Global Outcome-Grounded ProgressSenseNet (H1-H7 strict)")
    ap.add_argument("--game", default="sm64", choices=("sm64", "doom"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", default="")
    ap.add_argument("--prog-resume", default="", help="Optional separate checkpoint to restore ProgressSenseNet + prog_archive.pt from")
    ap.add_argument("--fresh-prog", action="store_true", help="Always start a fresh Global ProgressSenseNet & archive")
    ap.add_argument("--reset-rnd", action="store_true", help="Reset lifelong TriEyeRND fresh while keeping resumed model & ProgressSenseNet")
    ap.add_argument("--scouts", type=int, default=0, help="Dedicated async GPU-2 Frontier Scout bodies (0 = pure 10 Hz Agent57 Multi-Horizon RL)")
    ap.add_argument("--bodies", type=int, default=24)
    ap.add_argument("--rollout", type=int, default=64)
    ap.add_argument("--updates", type=int, default=0, help="Stop after N updates (0 = use --minutes)")
    ap.add_argument("--minutes", type=float, default=480.0, help="Wall-clock budget in minutes (480 = 8h overnight)")
    ap.add_argument("--warmup-ticks", type=int, default=500, help="Startup calibration rollout ticks before PPO u=1")
    ap.add_argument("--seed", type=int, default=999201)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--eye-gpus", default="", help="Optional comma-separated GPU indices for parallel TriEye shards (e.g. '0,1')")
    ap.add_argument("--gpus", default="1")
    ap.add_argument("--vlm-url", default=f"http://127.0.0.1:{DEFAULT_PORT}")
    ap.add_argument("--atlas", action="store_true", help="Enable WorldAtlas topological frontier routing, anti-dead-end de-biasing, and async Qwen4 Atlas Strategist")
    ap.add_argument("--atlas-url", default="http://127.0.0.1:8792/v1")
    ap.add_argument("--atlas-period", type=float, default=35.0)
    ap.add_argument("--her-coef", type=float, default=0.18, help="Chunk-consistent DINOv3-HER visual goal homing loss coefficient")
    ap.add_argument("--hub-anchor", type=float, default=0.22, help="Frozen best-eval KL anchor outside active stage to eliminate hub/moat forgetting")
    ap.add_argument("--lr", type=float, default=1.2e-4)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--ar-rho", type=float, default=0.72, help="Exact AR(1) temporal stick exploration correlation")
    ap.add_argument("--btn-floor", type=float, default=0.015, help="Minimum button sampling floor so combat/interact buttons never die")
    ap.add_argument("--sem-weight", type=float, default=0.80)
    ap.add_argument("--kl-ema", type=float, default=0.18)
    ap.add_argument("--ema-tau", type=float, default=0.015)
    ap.add_argument("--awr-coef", type=float, default=0.18)
    ap.add_argument("--gain-x", type=float, default=1.6)
    ap.add_argument("--save-every", type=int, default=40)
    ap.add_argument("--audit-every", type=int, default=40)
    ap.add_argument("--eval-every", type=int, default=120)
    ap.add_argument("--no-hires", action="store_true")
    ap.add_argument("--lifelong-save", action="store_true", help="Persist built-in game save across restarts for continuous multi-star play (H4 legal)")
    a = ap.parse_args()

    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(a), indent=2))
    lifelong_save = out / "lifelong_save.bin"

    device = torch.device(a.device)
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)

    buttons = tuple(adapter.game(a.game).BUTTONS)
    nb = len(buttons)
    keep = allowed_buttons(a.game, buttons, "yaml", [])
    keep_t = torch.from_numpy(keep).to(device)
    gpus_t = tuple(int(g) for g in a.gpus.split(","))
    B = int(a.bodies)
    T = int(a.rollout)
    rho = float(np.clip(a.ar_rho, 0.0, 0.92))
    innov_scale = float(math.sqrt(max(1e-6, 1.0 - rho * rho)))
    p_floor = float(np.clip(a.btn_floor, 1e-4, 0.15))
    use_hires = not a.no_hires

    if a.eye_gpus.strip():
        eye_devs = [torch.device(f"cuda:{int(g.strip())}") for g in a.eye_gpus.split(",") if g.strip()]
        eye = MultiGpuTriEye(eye_devs, batch_size=B, out_device=device, use_vjepa=True)
    else:
        eye = TriEye(device, batch_size=B, use_vjepa=True, use_cudagraph=(device.type == "cuda"))
    net = CortexNet(n_buttons=nb).to(device)
    prog_net = ProgressSenseNet(n_depths=1).to(device)
    rnd_net = TriEyeRND().to(device)
    opt_rnd = torch.optim.AdamW(rnd_net.pred.parameters(), lr=3e-4, weight_decay=1e-4)
    coach = S2MindClient(url=a.vlm_url, auto_start=False) if a.vlm_url else None

    jac_info = {}
    active_goal = ""
    best_eval_score = (-1.0, -1e9, -1.0, -1.0, -1e9)
    best_stage_rate = -1.0
    best_saved_stars = -1
    total_obj_wins = 0
    pure_obj_wins = 0
    best_stood_y = 0.0
    start_u = 0

    if a.resume:
        ck = torch.load(a.resume, map_location="cpu", weights_only=False)
        net.load_state_dict(ck["model"], strict=False)
        jac_info = ck.get("jac", {})
        active_goal = str(ck.get("active_goal", ""))
        if (not a.fresh_prog) and ("prog_net" in ck):
            try:
                prog_net.load_state_dict(ck["prog_net"], strict=True)
            except Exception:
                pass
        if (not a.fresh_prog) and (not a.reset_rnd) and ("rnd_net" in ck):
            try:
                rnd_net.load_state_dict(ck["rnd_net"], strict=True)
            except Exception:
                pass
        print(f"[cortex_rl] Resumed {a.resume} (B={B} T={T} scouts={a.scouts} rho={rho} hires={use_hires} lifelong={a.lifelong_save})", flush=True)
    else:
        print("[cortex_rl] Day-1 Jacobian self-calibration...", flush=True)
        env0 = make_hires_env(a.game, min(8, B), out / "sims" / "boot", a.seed, buttons, gpus_t, hires=False)
        try:
            _, jac_info = calibrate_phase1(env0, eye, net, device, nb, 160, EVAL[a.game]["warmup"], rng)
        finally:
            env0.close()
        eye.reset(B)

    if a.prog_resume and (not a.fresh_prog):
        pck = torch.load(a.prog_resume, map_location="cpu", weights_only=False)
        if "prog_net" in pck:
            try:
                prog_net.load_state_dict(pck["prog_net"], strict=True)
                print(f"[cortex_rl] Loaded ProgressSenseNet from {a.prog_resume}", flush=True)
            except Exception:
                pass
        if pck.get("active_goal") and not active_goal:
            active_goal = str(pck["active_goal"])

    judge = AsyncProgressJudge(coach, a.game, prog_net, pairs_per_batch=16, cap=1500, seed=a.seed + 17)
    if active_goal:
        judge.active_goal = active_goal
    arch_src = Path(a.prog_resume).parent if a.prog_resume else (Path(a.resume).parent if a.resume else None)
    if arch_src is not None and (not a.fresh_prog):
        pa_p = arch_src / "prog_archive.pt"
        if pa_p.is_file():
            judge.load_archive(pa_p)
            print(f"[cortex_rl] Restored {len(judge.archive)} archive states & {len(judge.archive.prefs)} prefs from {pa_p}", flush=True)

    net_ema = copy.deepcopy(net).eval().requires_grad_(False)
    net_anchor = copy.deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW([p for nm, p in net.named_parameters() if nm != "J"], lr=a.lr, weight_decay=1e-3)
    R_np = net.polar_R().detach().cpu().numpy().astype(np.float32)

    def save_ckpt(path: Path, extra: dict):
        torch.save(
            {
                "model": net.state_dict(),
                "prog_net": prog_net.state_dict(),
                "rnd_net": rnd_net.state_dict(),
                "ch": net.ch,
                "gru_dim": net.gru_dim,
                "buttons": buttons,
                "allowed": keep.tolist(),
                "game": a.game,
                "gain_x": a.gain_x,
                "btn_thr": 0.5,
                "use_res": True,
                "jac": jac_info,
                "active_goal": judge.get_active_goal(),
                **extra,
            },
            path,
        )

    sim_dir = out / "sims" / "live"
    if a.lifelong_save and lifelong_save.is_file():
        for bi in range(B):
            seed_sim_save(a.game, sim_dir / f"sim{bi}", lifelong_save)

    env = make_hires_env(a.game, B, sim_dir, a.seed, buttons, gpus_t, hires=use_hires)
    hud = GameHudSense(a.game, B, device)
    scene_trk = EpisodicSceneTracker(B)
    view_mem = EpisodicViewMemory(B, device)
    work_mem = EpisodicWorkingMemory(B, device)
    place_g = VisualPlaceGraph(B)
    atlas = WorldAtlas(B) if a.atlas else None
    atlas_strat = (
        AsyncAtlasStrategist(atlas, a.game, judge=judge, openai_url=a.atlas_url, period_s=a.atlas_period, save_sheet_dir=out)
        if (atlas is not None and a.atlas_url)
        else None
    )
    if atlas_strat is not None and active_goal:
        atlas_strat.set_goal(active_goal)
    n_solo = max(4, B // 3)
    frontier_mask = np.zeros(B, dtype=bool)
    frontier_mask[n_solo:] = True
    frontier_bodies = list(range(n_solo, B))

    still = np.zeros((B, 1 + nb), dtype=np.uint8)
    still[:, 0] = STILL
    h_roll = torch.zeros(1, B, net.gru_dim, device=device)
    prev_pad = still.copy()
    ar_eps = np.zeros((B, 2), dtype=np.float32)
    prev_phi_net = np.zeros(B, dtype=np.float32)
    prev_dphi_net = np.zeros(B, dtype=np.float32)
    prev_haz_net = np.zeros(B, dtype=np.float32)
    phi_ema = np.zeros(B, dtype=np.float32)
    phi_best = np.full(B, -6.0, dtype=np.float32)
    phi_init = np.zeros(B, dtype=bool)
    loop_run = np.zeros(B, dtype=np.int32)
    stage_run = np.zeros(B, dtype=np.int32)
    recent_dead = np.zeros(B, dtype=np.int32)
    cum_prog = np.zeros(B, dtype=np.float32)
    body_age = np.linspace(0, 1500, B, endpoint=False).astype(np.int32)
    clip_ring = [deque(maxlen=70) for _ in range(B)]
    life_feats = [deque(maxlen=40) for _ in range(B)]
    elite_buf: list[dict] = []
    elite_cap = 64
    # Agent57 Heterogeneous Multi-Horizon Stage Exploration Tiers (strictly exact on-policy PPO!):
    # Tier 0 (0..B/3): mastery/speedrun | Tier 1 (B/3..2B/3): 1.0s arcs | Tier 2 (2B/3..B): 2.5s macro-escape + combat buttons!
    tier1_lo = B // 3
    tier2_lo = (2 * B) // 3
    stage_rho_vec = np.full(B, rho, dtype=np.float32)
    stage_sc_vec = np.full(B, 0.75, dtype=np.float32)
    stage_pf_vec = np.full(B, p_floor, dtype=np.float32)
    stage_rho_vec[tier1_lo:tier2_lo] = 0.90
    stage_sc_vec[tier1_lo:tier2_lo] = 1.65
    stage_pf_vec[tier1_lo:tier2_lo] = max(p_floor, 0.030)
    stage_rho_vec[tier2_lo:] = 0.96
    stage_sc_vec[tier2_lo:] = 2.35
    stage_pf_vec[tier2_lo:] = max(p_floor, 0.060)
    # Multi-horizon LifelongNGU frontier weights matching Agent57 tiers (exploiters 0.4 -> climbers 1.0 -> scouts 1.8)
    ngu = LifelongNGU(B, cap=4096, sim_thr=0.88)
    beta_ngu_vec = np.full(B, 0.40, dtype=np.float32)
    beta_ngu_vec[tier1_lo:tier2_lo] = 1.00
    beta_ngu_vec[tier2_lo:] = 1.80
    n_scouts = min(max(0, int(a.scouts)), max(0, B - 8)) if coach is not None else 0
    scout_start = B - n_scouts
    scout = _AsyncFrontierScout(coach, a.game, buttons, B) if n_scouts > 0 else None
    last_scout_t = 0.0
    scout_btn_hold = np.zeros((B, nb), dtype=np.int32)
    scout_solo_rem = np.zeros(B, dtype=np.int32)

    ent_s_coef = 0.010
    ent_b_coef = 0.010
    tgt_ent_s = -0.35
    tgt_ent_b = 0.16

    t0_all = time.perf_counter()
    rl_bh = 0.0
    u_idx = start_u
    global_tick = 0
    log_path = out / "rl_log.jsonl"

    try:
        frames_hi = env.initial_frames().copy()
        for _ in range(EVAL[a.game]["warmup"]):
            frames_hi = env.step(still).copy()
        frames = resize_frames_320(frames_hi)

        dones_cur = np.ones(B, dtype=bool)
        obs_cur = eye.step(frames, first=dones_cur)
        hud_cur = hud.step(frames, dones_cur, obs_cur["is_fade"])
        sc_cur, depth_cur = scene_trk.step(obs_cur["cls"].float().cpu().numpy(), obs_cur["is_fade"], dones_cur, frames=frames)
        vis_cur, nov_cur = view_mem.step(obs_cur["p"], obs_cur["cls"], dones_cur, obs_cur["is_fade"])
        pg_cur = place_g.step(obs_cur["cls"].float().cpu().numpy(), obs_cur["is_fade"], dones_cur)

        def push_clip_ring(f_hi, obs_d, hud_d, nov_d, reset_m, tk, rnd_v=None, st_ok=None, visit_n=None):
            pf = _make_prog_feat(obs_d, nov_d, device).half().cpu()
            cls_u = F.normalize(obs_d["cls"].float(), dim=-1).cpu().numpy()
            d0 = obs_d["depth_map"][:, 0].float().cpu().numpy()
            lum_c = f_hi[:, ::4, ::4].reshape(B, -1).mean(axis=1)
            new_cands = []
            for bi in range(B):
                if reset_m[bi]:
                    clip_ring[bi].clear()
                    life_feats[bi].clear()
                _, open_i, _ = depth_sectors(d0[bi])
                st_b = bool(st_ok[bi]) if st_ok is not None else bool(hud_d.get("stage_hud", np.zeros(B, bool))[bi])
                vn_b = int(visit_n[bi]) if visit_n is not None else 0
                clip_ring[bi].append(
                    {
                        "rgb": f_hi[bi].copy(),
                        "feat": pf[bi],
                        "cls_u": cls_u[bi],
                        "fade": bool(obs_d["is_fade"][bi]) or (float(lum_c[bi]) < 34.0),
                        "prog": float(hud_d["prog_pos"][bi]),
                        "hurt": float(hud_d["hurt"][bi]),
                        "stage_hud": st_b,
                        "h_vis": bool(hud_d.get("health_vis", np.zeros(B, bool))[bi]),
                        "h_val": float(hud_d.get("health_val", np.full(B, -1.0))[bi]),
                        "loop": float(obs_d["loop_sim"][bi]),
                        "open": SECTOR_NAMES[open_i].split("(")[0],
                        "rnd": float(rnd_v[bi]) if rnd_v is not None else 0.0,
                        "vn": vn_b,
                    }
                )
                if len(clip_ring[bi]) >= 36 and (tk % 12 == (bi % 12)):
                    bef = clip_ring[bi][-36]
                    mid = clip_ring[bi][-21]
                    aft = clip_ring[bi][-1]
                    if (not mid["fade"]) and (not aft["fade"]):
                        tail_s = list(clip_ring[bi])[-21:]
                        p_sum = sum(x["prog"] for x in tail_s)
                        h_sum = sum(x["hurt"] for x in tail_s)
                        st_s = "YES" if aft["stage_hud"] else "NO"
                        mt_s = f"ON({aft['h_val']:.0f}/8)" if aft["h_vis"] else "OFF"
                        vn_s = f" visits={aft['vn']}" if aft["vn"] > 0 else ""
                        meta_s = f"stage_hud={st_s} meter={mt_s} prog={cum_prog[bi]:.0f}(+{p_sum:.0f}) hurt={h_sum:.0f} loop={aft['loop']:.2f}{vn_s} open={mid['open']}"
                        rare_b = (2.0 / math.sqrt(max(1, aft["vn"]))) if (aft["stage_hud"] and aft["vn"] > 0) else 0.0
                        c_item = {
                            "feat": mid["feat"],
                            "cls_u": mid["cls_u"],
                            "clip": [bef["rgb"], mid["rgb"], aft["rgb"]],
                            "meta": meta_s,
                            "prio": (2.5 if aft["stage_hud"] else 0.0) + rare_b + float(mid["rnd"]) + 0.5 * p_sum,
                        }
                        new_cands.append(c_item)
                        if tk % 24 == (bi % 12):
                            life_feats[bi].append(c_item)
            return new_cands

        # Startup Calibration Rollout (~15s): seed Global ProgressSenseNet BEFORE Update #1!
        if len(judge.archive.prefs) < 20 and coach is not None and a.warmup_ticks > 0:
            t_w0 = time.perf_counter()
            warm_cands = []
            net.eval()
            for wt in range(a.warmup_ticks):
                global_tick += 1
                if dones_cur.any():
                    ft = torch.as_tensor(dones_cur, device=device, dtype=torch.bool)
                    h_roll[:, ft] = 0.0
                    prev_pad[dones_cur] = 0
                    prev_pad[dones_cur, 0] = STILL
                    ar_eps[dones_cur] = 0.0
                    prev_phi_net[dones_cur] = 0.0
                    prev_dphi_net[dones_cur] = 0.0
                    prev_haz_net[dones_cur] = 0.0
                    loop_run[dones_cur] = 0
                    cum_prog[dones_cur] = 0.0
                prev_act = encode_pad_vec(prev_pad, nb, device)
                phys_cur = _make_phys_t(obs_cur, depth_cur, nov_cur, device)
                g_emb_w = torch.from_numpy(encode_goal_str(judge.get_active_goal())).to(device=device, dtype=torch.float32).view(1, 1, GOAL_DIM).expand(B, 1, GOAL_DIM)
                out8 = torch.as_tensor(
                    np.stack([prev_phi_net, prev_dphi_net, prev_haz_net, obs_cur["loop_sim"], np.maximum(obs_cur["cos16"], obs_cur["loop_sim"]), hud_cur["prog_pos"], pg_cur["place_dead"], pg_cur["place_nov"]], axis=1),
                    device=device, dtype=torch.float32,
                )
                ms_w, mm_w, _ = work_mem.step(obs_cur["cls"], obs_cur["vj_pool"], obs_cur["depth_map"], prev_act, out8, dones_cur, obs_cur["is_fade"], is_event=(sc_cur != 0) | (loop_run == 12))
                with torch.no_grad():
                    op = net.forward_seq(
                        obs_cur["p"].unsqueeze(1), obs_cur["dp"].unsqueeze(1), obs_cur["cls"].unsqueeze(1),
                        obs_cur["depth_map"].unsqueeze(1), obs_cur["vj_grid"].unsqueeze(1), obs_cur["vj_pool"].unsqueeze(1),
                        vis_cur.unsqueeze(1), prev_act.unsqueeze(1), phys_cur.unsqueeze(1),
                        h0=h_roll, goal_emb=g_emb_w, mem_seq=ms_w, mem_mask=mm_w, gain_x=a.gain_x, use_res=True,
                    )
                    h_roll = op["h_last"].detach().clone()
                mu_np = op["mu_v"][:, 0].cpu().numpy()
                std_np = net.log_std_v.clamp(-2.1, -1.0).exp().detach().cpu().numpy()
                ar_eps = rho * ar_eps + innov_scale * std_np * rng.normal(0.0, 1.0, size=(B, 2)).astype(np.float32)
                v_exec = np.clip(mu_np + ar_eps, -1.0, 1.0)
                bp_np = np.clip(torch.sigmoid(op["btn_logits"][:, 0]).cpu().numpy(), p_floor, 1.0 - p_floor)
                btns_np = enforce_opposite_buttons(((rng.random(bp_np.shape) < bp_np) & keep[None, :]).astype(np.uint8), bp_np, buttons)
                pad = np.concatenate([v_to_cells(v_exec, R_np)[:, None], btns_np], axis=1).astype(np.uint8)
                prev_pad = pad.copy()

                frames_hi = env.step(pad).copy()
                frames = resize_frames_320(frames_hi)
                dones_cur = env.dones()
                obs_cur = eye.step(frames, first=dones_cur)
                hud_cur = hud.step(frames, dones_cur, obs_cur["is_fade"])
                cum_prog = np.where(dones_cur, 0.0, cum_prog + hud_cur["prog_pos"])
                recent_dead = np.maximum(0, recent_dead - 1)
                recent_dead[dones_cur] = 0
                recent_dead[hud_cur["dead"]] = 45
                sc_cur, depth_cur = scene_trk.step(obs_cur["cls"].float().cpu().numpy(), obs_cur["is_fade"], dones_cur, frames=frames, recent_dead=(recent_dead > 0))
                vis_cur, nov_cur = view_mem.step(obs_cur["p"], obs_cur["cls"], dones_cur, obs_cur["is_fade"])
                loop_run = np.where((~obs_cur["is_fade"]) & (obs_cur["loop_sim"] > 0.945), loop_run + 1, 0)
                pg_cur = place_g.step(obs_cur["cls"].float().cpu().numpy(), obs_cur["is_fade"], dones_cur | (sc_cur != 0), loop_trapped=(loop_run >= 12))

                # Detect bright stage-select card for pure-pixel screen goal reading
                sub_w = frames[:, ::4, ::4].reshape(B, -1).astype(np.float32)
                bmenu = (sub_w.mean(axis=1) > 210.0) & (sub_w.std(axis=1) >= 14.0)
                if bmenu.any() and not judge.get_active_goal():
                    judge.submit_goal_card(frames_hi[int(np.flatnonzero(bmenu)[0])])

                warm_cands.extend(push_clip_ring(frames_hi, obs_cur, hud_cur, nov_cur, dones_cur | hud_cur["dead"], global_tick))

            rng.shuffle(warm_cands)
            w_st = judge.warmup_sync(warm_cands, prog_net, n_batches=2, audit_path=out / "prog_top_u0000.jpg")
            print(f"[warmup] {a.warmup_ticks}t in {time.perf_counter()-t_w0:.1f}s | cands={len(warm_cands)} | prog={json.dumps(w_st)}", flush=True)

        judge.start()
        rl_t0 = time.perf_counter()

        while (a.updates <= 0 or u_idx < a.updates) and (time.perf_counter() - t0_all < a.minutes * 60.0):
            u_idx += 1
            ut0 = time.perf_counter()
            synced, j_st = judge.sync_into(prog_net, alpha=0.45)
            cur_goal = judge.get_active_goal()
            if atlas is not None:
                atlas.assign_frontier_targets(frontier_bodies)
                if atlas_strat is not None and cur_goal:
                    atlas_strat.set_goal(cur_goal)
                if u_idx % 5 == 0:
                    deb_p = atlas.harvest_debias_pairs(max_pairs=8)
                    if deb_p:
                        judge.submit_debias_pairs(deb_p)
            if u_idx % 5 == 0:
                deb_ngu = ngu.harvest_debias_pairs(rng, max_pairs=8)
                if deb_ngu:
                    judge.submit_debias_pairs(deb_ngu)
            g_vec_u = torch.from_numpy(encode_goal_str(cur_goal)).to(device=device, dtype=torch.float32)
            phi_med = float(j_st.get("phi_med", 0.0))
            phi_p75 = float(j_st.get("phi_p75", phi_med + 1.0))
            phi_p90 = float(j_st.get("phi_p90", phi_p75 + 0.5))

            net.eval()
            prog_net.eval()
            R_np = net.polar_R().detach().cpu().numpy().astype(np.float32)

            buf = {
                "p": torch.empty(T, B, GRID_H * GRID_W, 768, dtype=torch.float16),
                "dp": torch.empty(T, B, GRID_H * GRID_W, 768, dtype=torch.float16),
                "cls": torch.empty(T, B, 768, dtype=torch.float16),
                "depth_map": torch.empty(T, B, 4, GRID_H, GRID_W, dtype=torch.float16),
                "vj_grid": torch.empty(T, B, 1024, 8, 8, dtype=torch.float16),
                "vj_pool": torch.empty(T, B, 1024, dtype=torch.float16),
                "vis_map": torch.empty(T, B, 1, GRID_H, GRID_W, dtype=torch.float16),
                "prev_act": torch.empty(T, B, net.act_dim, dtype=torch.float32),
                "phys": torch.empty(T, B, 6, dtype=torch.float32),
                "mem_seq": torch.empty(T, B, MEM_SLOTS, MEM_DIM, dtype=torch.float16),
                "mem_mask": torch.empty(T, B, MEM_SLOTS, dtype=torch.bool),
                "s2_map": torch.zeros(T, B, 2, GRID_H, GRID_W, dtype=torch.float16),
                "s2_vec": torch.zeros(T, B, 3 + nb, dtype=torch.float32),
                "act_v_raw": np.empty((T, B, 2), dtype=np.float32),
                "eps_prev": np.empty((T, B, 2), dtype=np.float32),
                "act_cell": np.empty((T, B), dtype=np.int64),
                "act_btn": np.empty((T, B, nb), dtype=np.float32),
                "logp": np.empty((T, B), dtype=np.float32),
                "v_ext": np.empty((T, B), dtype=np.float32),
                "v_sem": np.empty((T, B), dtype=np.float32),
                "r_ext": np.empty((T, B), dtype=np.float32),
                "r_sem": np.empty((T, B), dtype=np.float32),
                "phi_tgt": np.empty((T, B), dtype=np.float32),
                "haz_tgt": np.empty((T, B), dtype=np.float32),
                "resets": np.empty((T, B), dtype=bool),
                "is_scout": np.empty((T, B), dtype=bool),
                "mot_tgt": np.empty((T, B, 2), dtype=np.float32),
            }
            h0_roll = h_roll.detach().cpu().clone()
            u_cands = []
            ep_stats = {"obj+": 0.0, "prog": 0.0, "hurt": 0.0, "deaths": 0, "loop": 0.0, "haz": 0.0, "phi": 0.0, "rnd": 0.0}
            buf["rnd_r"] = np.empty((T, B), dtype=np.float32)
            buf["hw_r"] = np.empty((T, B), dtype=np.float32)
            buf["phi_raw"] = np.empty((T, B), dtype=np.float32)
            buf["rho_b"] = np.empty((T, B), dtype=np.float32)
            buf["std_sc_b"] = np.empty((T, B), dtype=np.float32)
            buf["pf_b"] = np.empty((T, B), dtype=np.float32)
            buf["st_ok"] = np.empty((T, B), dtype=bool)
            buf["new_node"] = np.empty((T, B), dtype=bool)
            rnd_feats_u: list[torch.Tensor] = []
            diag_l6 = np.zeros(B, dtype=bool)
            diag_l9 = np.zeros(B, dtype=bool)
            diag_max_y = -1e9
            diag_grabs = 0
            diag_stars = 0
            water_t = 0
            prev_hv = np.zeros(B, dtype=bool)

            for t in range(T):
                global_tick += 1
                rst_in = dones_cur | hud_cur["dead"]
                if rst_in.any():
                    h_roll[:, torch.as_tensor(rst_in, device=device, dtype=torch.bool)] = 0.0
                    ar_eps[rst_in] = 0.0
                if dones_cur.any():
                    prev_pad[dones_cur] = 0
                    prev_pad[dones_cur, 0] = STILL
                    prev_phi_net[dones_cur] = 0.0
                    prev_dphi_net[dones_cur] = 0.0
                    prev_haz_net[dones_cur] = 0.0
                    stage_run[dones_cur] = 0
                    cum_prog[dones_cur] = 0.0
                    scout_btn_hold[dones_cur] = 0
                    scout_solo_rem[dones_cur] = 0
                    if scout is not None:
                        for bi_d in np.flatnonzero(dones_cur):
                            scout.clear_body(int(bi_d))

                prev_act = encode_pad_vec(prev_pad, nb, device)
                phys_cur = _make_phys_t(obs_cur, depth_cur, nov_cur, device)
                g_step = g_vec_u.view(1, 1, GOAL_DIM).expand(B, 1, GOAL_DIM)
                out8 = torch.as_tensor(
                    np.stack(
                        [
                            prev_phi_net, prev_dphi_net, prev_haz_net, obs_cur["loop_sim"],
                            np.maximum(obs_cur["cos16"], obs_cur["loop_sim"]), hud_cur["prog_pos"],
                            pg_cur["place_dead"], pg_cur["place_nov"],
                        ],
                        axis=1,
                    ),
                    device=device,
                    dtype=torch.float32,
                )
                ms_t, mm_t, _ = work_mem.step(
                    obs_cur["cls"], obs_cur["vj_pool"], obs_cur["depth_map"], prev_act, out8, dones_cur, obs_cur["is_fade"],
                    is_event=(sc_cur != 0) | (loop_run == 12) | (hud_cur["hurt"] > 0),
                )

                st_ok_cur = stage_run >= 8
                if atlas is not None:
                    p_norm_cur = F.normalize(obs_cur["p"].float(), dim=-1).cpu().numpy()
                    s2_map_t, s2_vec_t, _ = atlas.build_s2_guidance(frontier_mask & st_ok_cur, p_norm_cur, nb, device)
                else:
                    s2_map_t = torch.zeros(B, 2, GRID_H, GRID_W, device=device, dtype=torch.float32)
                    s2_vec_t = torch.zeros(B, 3 + nb, device=device, dtype=torch.float32)

                with torch.no_grad():
                    out_p = net.forward_seq(
                        obs_cur["p"].unsqueeze(1), obs_cur["dp"].unsqueeze(1), obs_cur["cls"].unsqueeze(1),
                        obs_cur["depth_map"].unsqueeze(1), obs_cur["vj_grid"].unsqueeze(1), obs_cur["vj_pool"].unsqueeze(1),
                        vis_cur.unsqueeze(1), prev_act.unsqueeze(1), phys_cur.unsqueeze(1),
                        h0=h_roll, s2_map=s2_map_t.unsqueeze(1), s2_vec=s2_vec_t.unsqueeze(1),
                        goal_emb=g_step, mem_seq=ms_t, mem_mask=mm_t, gain_x=a.gain_x, use_res=True,
                    )
                    h_roll = out_p["h_last"].detach().clone()

                    mu_v = out_p["mu_v"][:, 0]
                    bl = out_p["btn_logits"][:, 0]
                    # Tight Hub noise (0.35x -> preserves bridge/castle/painting entry!) + Multi-Horizon Stage Exploration + Tool-Tuned Atlas Frontier Explosion!
                    rho_bt_np = np.where(st_ok_cur, stage_rho_vec, min(rho, 0.65)).astype(np.float32)
                    sc_bt_np = np.where(st_ok_cur, stage_sc_vec, 0.35).astype(np.float32)
                    pf_bt_np = np.where(st_ok_cur, stage_pf_vec, min(p_floor, 0.008)).astype(np.float32)
                    if atlas is not None:
                        exp_m_raw, exp_sc, exp_pf = atlas.get_explore_overrides()
                        exp_m = st_ok_cur & exp_m_raw
                        rho_bt_np = np.where(exp_m, np.maximum(rho_bt_np, 0.94), rho_bt_np)
                        sc_bt_np = np.where(exp_m, exp_sc, sc_bt_np)
                        pf_bt_np = np.where(exp_m, np.maximum(pf_bt_np, exp_pf), pf_bt_np)
                    esc_m = st_ok_cur & (loop_run >= 12)
                    rho_bt_np = np.where(esc_m, np.maximum(rho_bt_np, 0.95), rho_bt_np)
                    sc_bt_np = np.where(esc_m, np.maximum(sc_bt_np, 2.20), sc_bt_np)

                    rho_bt = torch.as_tensor(rho_bt_np, device=device, dtype=torch.float32).unsqueeze(-1)
                    sc_bt = torch.as_tensor(sc_bt_np, device=device, dtype=torch.float32).unsqueeze(-1)
                    pf_bt = torch.as_tensor(pf_bt_np, device=device, dtype=torch.float32).unsqueeze(-1)
                    innov_bt = (1.0 - rho_bt * rho_bt).clamp_min(1e-6).sqrt()
                    std_v = net.log_std_v.clamp(-2.1, -1.0).exp().unsqueeze(0) * sc_bt

                    eps_prev_np = ar_eps.copy()
                    eps_prev_t = torch.as_tensor(eps_prev_np, device=device, dtype=torch.float32)
                    z_t = torch.randn_like(mu_v)
                    eps_new_t = rho_bt * eps_prev_t + innov_bt * std_v * z_t
                    v_raw_t = mu_v + eps_new_t
                    ar_eps = eps_new_t.cpu().numpy().astype(np.float32)
                    v_exec_np = v_raw_t.clamp(-1.0, 1.0).cpu().numpy()

                    bp_raw = torch.sigmoid(bl)
                    bp_safe = torch.minimum(torch.maximum(bp_raw, pf_bt), 1.0 - pf_bt)
                    dist_b = torch.distributions.Bernoulli(probs=bp_safe)
                    btns_samp = (dist_b.sample() * keep_t.float()).cpu().numpy().astype(np.uint8)
                    btns_np = enforce_opposite_buttons(btns_samp, bp_safe.cpu().numpy(), buttons)
                    btns_t = torch.as_tensor(btns_np, device=device, dtype=torch.float32)

                    lp_v = ar1_gauss_log_prob(v_raw_t, mu_v, net.log_std_v, eps_prev_t, rho=rho_bt, std_scale=sc_bt)
                    lp_b = (dist_b.log_prob(btns_t) * keep_t.float()).sum(dim=-1)
                    logp_np = (lp_v + lp_b).cpu().numpy()

                # Non-blocking Async Frontier Scout for Bodies [scout_start..B-1] ONLY once inside active stage (stage_hud=True)
                # Automatically decays to 0 once pure 10 Hz Bodies [0..scout_start-1] win >=3 times!
                is_scout_t = np.zeros(B, dtype=bool)
                v_raw_store = v_raw_t.cpu().numpy()
                if scout is not None and n_scouts > 0 and pure_obj_wins < 3:
                    st_hud_cur = hud_cur.get("stage_hud", np.zeros(B, dtype=bool))
                    now_sc = time.perf_counter()
                    if now_sc - last_scout_t >= 2.2:
                        sc_idxs = [
                            bi_s for bi_s in range(scout_start, B)
                            if bool(st_hud_cur[bi_s]) and (not obs_cur["is_fade"][bi_s]) and len(clip_ring[bi_s]) >= 1
                        ]
                        if sc_idxs:
                            last_scout_t = now_sc
                            d0_sc = obs_cur["depth_map"][:, 0].float().cpu().numpy()
                            dp_sc = obs_cur["dp"].float().cpu().numpy()
                            mv_sc = mu_v.cpu().numpy()
                            bp_sc = bp_safe.cpu().numpy()
                            sc_clips, sc_notes = [], []
                            for bi_s in sc_idxs:
                                cr = clip_ring[bi_s]
                                if len(cr) >= 60:
                                    c3 = [cr[-60]["rgb"], cr[-20]["rgb"], cr[-1]["rgb"]]
                                elif len(cr) >= 20:
                                    c3 = [cr[0]["rgb"], cr[-10]["rgb"], cr[-1]["rgb"]]
                                else:
                                    c3 = [cr[0]["rgb"], cr[len(cr) // 2]["rgb"], cr[-1]["rgb"]]
                                sc_clips.append(c3)
                                desc_s, _ = describe_tri_eye_state(
                                    d0_sc[bi_s], dp_patches=dp_sc[bi_s], mu_v=mv_sc[bi_s], btn_probs=bp_sc[bi_s],
                                    buttons=buttons, loop_sim=float(obs_cur["loop_sim"][bi_s]), stuck_ticks=int(loop_run[bi_s]),
                                )
                                g_s = f" ACTIVE LEVEL OBJECTIVE (read from screen): {cur_goal}." if cur_goal else ""
                                sc_notes.append(f"{g_s} {desc_s}".strip())
                            scout.submit(sc_idxs, sc_clips, obs_cur["p"][sc_idxs].float().cpu().numpy(), sc_notes)

                    p_u_sc = F.normalize(obs_cur["p"][scout_start:].float(), dim=-1)
                    xx_g, yy_g = net.xy_grid[0], net.xy_grid[1]
                    for bi_s in range(scout_start, B):
                        if (not bool(st_hud_cur[bi_s])) or obs_cur["is_fade"][bi_s]:
                            continue
                        if scout_solo_rem[bi_s] > 0:
                            scout_solo_rem[bi_s] -= 1
                            continue
                        if float(rng.random()) < 0.006:
                            # Occasional 2.5s pure 10 Hz motor burst inside active stage for smooth platforming reflexes!
                            scout_solo_rem[bi_s] = 25
                            continue
                        cmd = scout.get_cmd(bi_s, max_age_s=4.5)
                        if cmd is None:
                            continue
                        pr_t = torch.as_tensor(cmd["proto"], device=device, dtype=torch.float32)
                        psim = (p_u_sc[bi_s - scout_start] @ pr_t).clamp(0.0, 1.0).view(GRID_H, GRID_W)
                        prior = torch.exp(-((xx_g - cmd["gx"]) ** 2 + (yy_g - cmd["gy"]) ** 2) / (2.0 * 0.45 * 0.45))
                        tscore = (psim * (0.35 + 0.65 * prior)).flatten().unsqueeze(0) * 18.0
                        txy = peak_soft_argmax(tscore, net.xy_grid, radius=2)[0].cpu().numpy()
                        use_raw = (cmd["gf"] < 0.0) or (abs(cmd["gx"]) > 0.72)
                        sx = cmd["gx"] if use_raw else (0.45 * cmd["gx"] + 0.55 * float(txy[0]))
                        v_sc = np.tanh(np.array([a.gain_x * sx, cmd["gf"]], dtype=np.float32))
                        v_exec_np[bi_s] = v_sc
                        v_raw_store[bi_s] = v_sc
                        sc_b = ((cmd["gb"] > 0.5) & (scout_btn_hold[bi_s] < 2) & keep).astype(np.uint8)
                        btns_np[bi_s] = enforce_opposite_buttons(sc_b[None], cmd["gb"][None], buttons)[0]
                        is_scout_t[bi_s] = True
                scout_btn_hold = np.where(btns_np > 0, scout_btn_hold + 1, 0)

                cells_np = v_to_cells(v_exec_np, R_np)
                pad = np.concatenate([cells_np[:, None], btns_np], axis=1).astype(np.uint8)

                # Update CortexNet's own phi/haz stream for next tick's 30s memory (matches CortexArm 100%!)
                c_phi = out_p["phi"][:, 0].cpu().numpy().astype(np.float32)
                c_haz = torch.sigmoid(out_p["haz_logit"][:, 0]).cpu().numpy().astype(np.float32)
                lit_c = ~obs_cur["is_fade"]
                prev_dphi_net = np.where(lit_c, c_phi - prev_phi_net, 0.0)
                prev_phi_net = np.where(lit_c, c_phi, prev_phi_net)
                prev_haz_net = np.where(lit_c, c_haz, prev_haz_net)

                buf["p"][t] = obs_cur["p"].cpu()
                buf["dp"][t] = obs_cur["dp"].cpu()
                buf["cls"][t] = obs_cur["cls"].cpu()
                buf["depth_map"][t] = obs_cur["depth_map"].cpu()
                buf["vj_grid"][t] = obs_cur["vj_grid"].cpu()
                buf["vj_pool"][t] = obs_cur["vj_pool"].cpu()
                buf["vis_map"][t] = vis_cur.cpu()
                buf["prev_act"][t] = prev_act.cpu()
                buf["phys"][t] = phys_cur.cpu()
                buf["mem_seq"][t] = ms_t.cpu()
                buf["mem_mask"][t] = mm_t.cpu()
                buf["s2_map"][t] = s2_map_t.half().cpu()
                buf["s2_vec"][t] = s2_vec_t.cpu()
                buf["act_v_raw"][t] = v_raw_store
                buf["eps_prev"][t] = eps_prev_np
                buf["act_cell"][t] = cells_np
                buf["act_btn"][t] = btns_np
                buf["logp"][t] = logp_np
                buf["v_ext"][t] = out_p["v_ext"][:, 0].cpu().numpy()
                buf["v_sem"][t] = out_p["v_sem"][:, 0].cpu().numpy()
                buf["resets"][t] = rst_in
                buf["is_scout"][t] = is_scout_t
                buf["rho_b"][t] = rho_bt_np
                buf["std_sc_b"][t] = sc_bt_np
                buf["pf_b"][t] = pf_bt_np
                buf["st_ok"][t] = st_ok_cur

                # Pure-pixel adaptive patience staggered full power-on restarts (H4 strict!)
                if hasattr(env, "restart"):
                    body_age += 1
                    lim_age = np.where(
                        (cum_prog > 0) | (phi_best > phi_med + 0.6),
                        5400,
                        np.where(phi_best > phi_med, 3200, 1800),
                    )
                    need_rst = body_age >= lim_age
                    if need_rst.any():
                        if a.lifelong_save and lifelong_save.is_file():
                            for bi_r in np.flatnonzero(need_rst):
                                seed_sim_save(a.game, sim_dir / f"sim{int(bi_r)}", lifelong_save)
                        env.restart(need_rst)
                        body_age[need_rst] = 0

                # Execute action -> observe s_{t+1}
                frames_hi = env.step(pad).copy()
                frames = resize_frames_320(frames_hi)
                dones_nxt = env.dones()
                if dones_nxt.any():
                    body_age[dones_nxt] = 0

                obs_nxt = eye.step(frames, first=dones_nxt)
                hud_nxt = hud.step(frames, dones_nxt, obs_nxt["is_fade"])
                cum_prog = np.where(dones_nxt, 0.0, cum_prog + hud_nxt["prog_pos"])
                recent_dead = np.maximum(0, recent_dead - 1)
                recent_dead[dones_nxt] = 0
                recent_dead[hud_nxt["dead"]] = 45
                sc_nxt, depth_nxt = scene_trk.step(
                    obs_nxt["cls"].float().cpu().numpy(), obs_nxt["is_fade"], dones_nxt, frames=frames, recent_dead=(recent_dead > 0)
                )
                vis_nxt, nov_nxt = view_mem.step(obs_nxt["p"], obs_nxt["cls"], dones_nxt, obs_nxt["is_fade"])
                loop_run = np.where((~obs_nxt["is_fade"]) & (obs_nxt["loop_sim"] > 0.945), loop_run + 1, 0)
                pg_nxt = place_g.step(obs_nxt["cls"].float().cpu().numpy(), obs_nxt["is_fade"], dones_nxt | (sc_nxt != 0), loop_trapped=(loop_run >= 12))

                # Global Outcome-Grounded ProgressSenseNet + Lifelong TriEyeRND Novelty on s_{t+1} (0.2 ms on GPU 0!)
                with torch.no_grad():
                    pf_nxt = _make_prog_feat(obs_nxt, nov_nxt, device)
                    z_dep = torch.zeros(B, device=device, dtype=torch.long)
                    g_b = g_vec_u.unsqueeze(0).expand(B, GOAL_DIM)
                    phi_t, haz_l = prog_net(pf_nxt, depth=z_dep, goal_emb=g_b)
                    phi_now = phi_t.cpu().numpy().astype(np.float32)
                    haz_now = torch.sigmoid(haz_l).cpu().numpy().astype(np.float32)
                    rnd_now = rnd_net.score(pf_nxt).cpu().numpy().astype(np.float32)

                buf["phi_tgt"][t] = (2.0 * np.tanh(phi_now / 4.5)).astype(np.float32)
                buf["haz_tgt"][t] = haz_now
                buf["phi_raw"][t] = phi_now

                # Clean Strictly Monotonic Unexploitable Frontier Reward (ZERO stationary phi farming!):
                # - r_ext: pure-pixel HUD outcomes + speedrun pressure once winning
                # - r_sem: monotonic high-water + LifelongNGU (episodic first-visit x 1/sqrt(N_life)) + light RND - hazard/loop
                r_ext_t = hud_nxt["r_ext"].copy()
                lit_nxt = (~obs_nxt["is_fade"]) & (~hud_nxt["dead"])
                st_raw_nxt = np.asarray(hud_nxt.get("stage_hud", np.zeros(B, dtype=bool)), dtype=bool)
                stage_run = np.where(dones_nxt | hud_nxt["dead"], 0, np.where(st_raw_nxt, stage_run + 1, 0))
                st_hud_nxt = stage_run >= 8
                in_frontier = lit_nxt & st_hud_nxt & (haz_now < 0.30)
                if in_frontier.any():
                    rnd_feats_u.append(pf_nxt[torch.as_tensor(in_frontier, device=device, dtype=torch.bool)].detach())
                if total_obj_wins > 0:
                    r_ext_t[lit_nxt] -= 0.004

                ngu_o = ngu.step(
                    obs_nxt["cls"].float().cpu().numpy(),
                    pf_nxt.cpu().numpy(),
                    in_frontier,
                    dones_nxt | hud_nxt["dead"],
                    obs_nxt["sim4"],
                    loop_run >= 10,
                )

                if atlas is not None:
                    p_norm_nxt = F.normalize(obs_nxt["p"].float(), dim=-1).cpu().numpy()
                    atlas_o = atlas.step(
                        obs_nxt["cls"].float().cpu().numpy(),
                        p_norm_nxt,
                        pf_nxt.cpu().numpy(),
                        frames_hi,
                        obs_nxt["depth_mot"],
                        obs_nxt["is_fade"],
                        dones_nxt | hud_nxt["dead"],
                        st_hud_nxt,
                        phi_now,
                        haz_now,
                        loop_run >= 12,
                        hud_nxt["obj_pos"] > 0.0,
                        global_tick,
                    )
                    buf["new_node"][t] = (atlas_o["new_node"] | ngu_o["is_new"]) & in_frontier
                else:
                    atlas_o = None
                    buf["new_node"][t] = ngu_o["is_new"] & in_frontier

                r_sem_t = np.zeros(B, dtype=np.float32)
                hw_t = np.zeros(B, dtype=np.float32)
                rnd_t = np.zeros(B, dtype=np.float32)
                for bi in range(B):
                    if dones_nxt[bi] or hud_nxt["dead"][bi]:
                        phi_init[bi] = False
                        phi_ema[bi] = 0.0
                        phi_best[bi] = -12.0
                        loop_run[bi] = 0
                        continue
                    if lit_nxt[bi]:
                        is_dead_end_b = bool((atlas_o is not None and atlas_o["dead_end"][bi]) or ngu_o["is_dead_end"][bi])
                        if not phi_init[bi]:
                            phi_ema[bi] = phi_now[bi]
                            phi_best[bi] = phi_now[bi]
                            phi_init[bi] = True
                        else:
                            phi_ema[bi] = 0.55 * phi_ema[bi] + 0.45 * phi_now[bi]
                            hw = 0.0
                            if (not is_dead_end_b) and haz_now[bi] < 0.35 and loop_run[bi] < 10 and hud_nxt["hurt"][bi] <= 0.0:
                                hw = max(0.0, phi_ema[bi] - phi_best[bi])
                                if hw > 0.0:
                                    phi_best[bi] = phi_ema[bi]
                            hw_t[bi] = hw
                            r_nov = float(rnd_now[bi]) if (bool(in_frontier[bi]) and (not is_dead_end_b) and loop_run[bi] == 0) else 0.0
                            p_nov = float(pg_nxt["place_nov"][bi]) if (bool(in_frontier[bi]) and (not is_dead_end_b) and loop_run[bi] == 0) else 0.0
                            r_ngu_b = float(ngu_o["r_ngu"][bi])
                            rnd_t[bi] = r_nov + r_ngu_b
                            r_atlas = 0.0
                            if atlas_o is not None and bool(in_frontier[bi]):
                                if atlas_o["new_node"][bi]:
                                    r_atlas += 1.20
                                if atlas_o["arrived_tgt"][bi]:
                                    r_atlas += 0.80
                                r_atlas += 0.12 * float(atlas_o["node_nov"][bi])
                            # ZERO stationary 0.02*phi farming! Only unfarmable high-water + LifelongNGU frontier + hazard avoidance!
                            r_sem_t[bi] = (
                                0.55 * hw
                                + float(beta_ngu_vec[bi]) * r_ngu_b
                                + 0.15 * r_nov
                                + 0.04 * p_nov
                                + r_atlas
                                - 0.28 * float(haz_now[bi])
                                - (0.08 if is_dead_end_b else 0.0)
                            )
                            if loop_run[bi] >= 12:
                                r_sem_t[bi] -= 0.08

                    # Self-verified 0-VLM win-chain injection on real pixel HUD objective wins!
                    if hud_nxt["obj_pos"][bi] > 0.0:
                        total_obj_wins += 1
                        if bi < scout_start:
                            pure_obj_wins += 1
                        if len(life_feats[bi]) >= 2:
                            judge.submit_win_chain(list(life_feats[bi]))

                buf["r_ext"][t] = r_ext_t
                buf["r_sem"][t] = r_sem_t
                buf["hw_r"][t] = hw_t
                buf["rnd_r"][t] = rnd_t
                buf["mot_tgt"][t, :, 0] = 1.0 - obs_nxt["sim4"]
                buf["mot_tgt"][t, :, 1] = obs_nxt["depth_mot"]

                ep_stats["obj+"] += float(hud_nxt["obj_pos"].sum())
                ep_stats["prog"] += float(hud_nxt["prog_pos"].sum())
                ep_stats["hurt"] += float(hud_nxt["hurt"].sum())
                ep_stats["deaths"] += int(hud_nxt["dead"].sum())
                ep_stats["loop"] += float((loop_run >= 12).mean())
                ep_stats["haz"] += float(haz_now.mean())
                ep_stats["phi"] += float(phi_now[lit_nxt].mean()) if lit_nxt.any() else 0.0
                ep_stats["rnd"] += float(rnd_t[lit_nxt].mean()) if lit_nxt.any() else 0.0

                # Screen-objective title card check + outcome-grounded clip harvesting for GPU-2 judge
                if not cur_goal:
                    sub_f = frames[:, ::4, ::4].reshape(B, -1).astype(np.float32)
                    bmenu = (sub_f.mean(axis=1) > 210.0) & (sub_f.std(axis=1) >= 14.0)
                    if bmenu.any():
                        judge.submit_goal_card(frames_hi[int(np.flatnonzero(bmenu)[0])])
                u_cands.extend(push_clip_ring(frames_hi, obs_nxt, hud_nxt, nov_nxt, dones_nxt | hud_nxt["dead"], global_tick, rnd_v=rnd_t, st_ok=st_hud_nxt, visit_n=ngu_o["visit_n"]))

                prev_pad = pad.copy()
                obs_cur, hud_cur, sc_cur, depth_cur, vis_cur, nov_cur, pg_cur, dones_cur = (
                    obs_nxt, hud_nxt, sc_nxt, depth_nxt, vis_nxt, nov_nxt, pg_nxt, dones_nxt
                )

                # Diagnostic-only telemetry (H1 strict: NEVER fed to policy, reward, or judge!)
                tel = env.telem()
                if a.game == "sm64":
                    for bi in range(B):
                        lv, y, act = int(tel["level"][bi]), float(tel["y"][bi]), int(tel["action"][bi])
                        hv = act in HEAVY_SM64
                        if hv and (not prev_hv[bi]):
                            diag_grabs += 1
                        prev_hv[bi] = hv
                        diag_stars = max(diag_stars, int(tel["stars"][bi]))
                        if lv == 6:
                            diag_l6[bi] = True
                        if lv == 16 and (act & 0x1C0) == 0x0C0:
                            water_t += 1
                        if lv == 9 and act != 0:
                            diag_l9[bi] = True
                            if (act & 0x800) == 0 and y > diag_max_y:
                                diag_max_y = y

            if u_cands:
                # Priority-submit TOP 16 frontier/high-RND clips so Qwen4 upgrades ProgressSenseNet on every new altitude within seconds!
                u_cands.sort(key=lambda c: float(c.get("prio", 0.0)), reverse=True)
                top_f = u_cands[:16]
                rest_f = u_cands[16:]
                rng.shuffle(rest_f)
                judge.submit_candidates(top_f + rest_f[:16])

            # Bootstrap value from obs_cur
            with torch.no_grad():
                pa_b = encode_pad_vec(prev_pad, nb, device)
                ph_b = _make_phys_t(obs_cur, depth_cur, nov_cur, device)
                o_boot = net.forward_seq(
                    obs_cur["p"].unsqueeze(1), obs_cur["dp"].unsqueeze(1), obs_cur["cls"].unsqueeze(1),
                    obs_cur["depth_map"].unsqueeze(1), obs_cur["vj_grid"].unsqueeze(1), obs_cur["vj_pool"].unsqueeze(1),
                    vis_cur.unsqueeze(1), pa_b.unsqueeze(1), ph_b.unsqueeze(1),
                    h0=h_roll, goal_emb=g_vec_u.view(1, 1, GOAL_DIM).expand(B, 1, GOAL_DIM),
                    mem_seq=buf["mem_seq"][-1].to(device), mem_mask=buf["mem_mask"][-1].to(device),
                    gain_x=a.gain_x, use_res=True,
                )

            adv_ext, ret_ext = compute_gae(buf["r_ext"], buf["v_ext"], o_boot["v_ext"][:, 0].cpu().numpy(), buf["resets"], 0.992, 0.95)
            adv_sem, ret_sem = compute_gae(buf["r_sem"], buf["v_sem"], o_boot["v_sem"][:, 0].cpu().numpy(), buf["resets"], 0.985, 0.94)
            adv_tot = (adv_ext - adv_ext.mean()) / max(float(adv_ext.std()), 0.25) + a.sem_weight * (adv_sem - adv_sem.mean()) / max(float(adv_sem.std()), 0.15)
            adv_tot = np.clip(adv_tot, -6.0, 6.0).astype(np.float32)

            # Update Lifelong TriEyeRND predictor on lit rollout states (0.2 ms -> decays visited places to 0!)
            if rnd_feats_u:
                rf_all = torch.cat(rnd_feats_u, dim=0)
                if len(rf_all) > 512:
                    rf_all = rf_all[torch.randperm(len(rf_all), device=device)[:512]]
                rnd_net.train()
                rnd_net.update(rf_all, opt_rnd)
                rnd_net.eval()

            # Retain ONLY clean high-phi / breakthrough chunks & real HUD wins in Elite AWR buffer (NEVER hazards!)
            # Scout chunks enter ONLY on genuine frontier breakthroughs (strictly higher phi or real win!)
            for bi in range(B):
                mean_hz_b = float(buf["haz_tgt"][:, bi].mean())
                is_win_ch = bool(buf["r_ext"][:, bi].max() >= 2.5)
                if (not is_win_ch) and mean_hz_b > 0.20:
                    continue
                had_scout = bool(buf["is_scout"][:, bi].any())
                hw_sum_b = float(buf["hw_r"][:, bi].sum())
                mean_phi_b = float(buf["phi_raw"][:, bi].mean())
                if had_scout and (not is_win_ch) and (hw_sum_b < 0.25 and mean_phi_b < phi_p90):
                    continue
                sc_e = (
                    (100.0 if is_win_ch else 0.0)
                    + 5.0 * float(buf["r_ext"][:, bi].sum())
                    + 2.5 * float(buf["new_node"][:, bi].sum())
                    + mean_phi_b
                    + 1.0 * hw_sum_b
                    + 0.35 * float(buf["rnd_r"][:, bi].mean())
                )
                if is_win_ch or bool(buf["new_node"][:, bi].any()) or sc_e > phi_p75 or len(elite_buf) < 12:
                    has_stage_ch = bool(buf["st_ok"][:, bi].any())
                    is_bt_ch = bool(buf["new_node"][:, bi].any()) and has_stage_ch
                    kind_ch = "win" if is_win_ch else ("breakthrough" if is_bt_ch else ("frontier" if has_stage_ch else "hub"))
                    elite_buf.append(
                        {
                            "kind": kind_ch,
                            "is_win": is_win_ch,
                            "score": sc_e,
                            "p": buf["p"][:, bi].clone(),
                            "cls": buf["cls"][:, bi].clone(),
                            "depth_map": buf["depth_map"][:, bi].clone(),
                            "vj_grid": buf["vj_grid"][:, bi].clone(),
                            "vj_pool": buf["vj_pool"][:, bi].clone(),
                            "vis_map": buf["vis_map"][:, bi].clone(),
                            "prev_act": buf["prev_act"][:, bi].clone(),
                            "phys": buf["phys"][:, bi].clone(),
                            "mem_seq": buf["mem_seq"][:, bi].clone(),
                            "mem_mask": buf["mem_mask"][:, bi].clone(),
                            "s2_map": buf["s2_map"][:, bi].clone(),
                            "s2_vec": buf["s2_vec"][:, bi].clone(),
                            "goal_emb": g_vec_u.detach().cpu().clone(),
                            "resets": buf["resets"][:, bi].copy(),
                            "act_v": np.clip(buf["act_v_raw"][:, bi], -1.0, 1.0).copy(),
                            "act_btn": buf["act_btn"][:, bi].copy(),
                            "adv": np.maximum(0.0, adv_tot[:, bi]).copy(),
                        }
                    )
            if len(elite_buf) > elite_cap:
                # Stratified Anti-Forgetting Retention: wins (<=20), rare new-node breakthroughs (<=24), stage frontier (<=20), hub anchors (<=12)!
                e_wins = sorted([x for x in elite_buf if x.get("kind") == "win"], key=lambda x: x["score"], reverse=True)[:20]
                e_bt = sorted([x for x in elite_buf if x.get("kind") == "breakthrough"], key=lambda x: x["score"], reverse=True)[:24]
                e_front = sorted([x for x in elite_buf if x.get("kind") == "frontier"], key=lambda x: x["score"], reverse=True)[:20]
                e_hub = sorted([x for x in elite_buf if x.get("kind") == "hub"], key=lambda x: x["score"], reverse=True)[:12]
                elite_buf = e_wins + e_bt + e_front + e_hub

            # Exact On-Policy AR(1) PPO + 4D 30s Memory + Frozen Hub Anchor + Chunk-Consistent DINOv3-HER + Solo H3 AWR
            net.train()
            mb_bodies = max(2, min(4, B))
            st = {"pg": 0.0, "vf": 0.0, "kl": 0.0, "ent_s": 0.0, "ent_b": 0.0, "mot": 0.0, "dist": 0.0, "awr": 0.0, "her": 0.0, "cnt": 0}
            for _ in range(a.epochs):
                perm = rng.permutation(B)
                for b0 in range(0, B, mb_bodies):
                    bi = perm[b0 : b0 + mb_bodies]
                    mb = len(bi)
                    p_mb = buf["p"][:, bi].transpose(0, 1).to(device)
                    dp_mb = buf["dp"][:, bi].transpose(0, 1).to(device)
                    cls_mb = buf["cls"][:, bi].transpose(0, 1).to(device)
                    dep_mb = buf["depth_map"][:, bi].transpose(0, 1).to(device)
                    vjg_mb = buf["vj_grid"][:, bi].transpose(0, 1).to(device)
                    vjp_mb = buf["vj_pool"][:, bi].transpose(0, 1).to(device)
                    vis_mb = buf["vis_map"][:, bi].transpose(0, 1).to(device)
                    pa_mb = buf["prev_act"][:, bi].transpose(0, 1).to(device)
                    ph_mb = buf["phys"][:, bi].transpose(0, 1).to(device)
                    ms_mb = buf["mem_seq"][:, bi].transpose(0, 1).to(device)
                    mm_mb = buf["mem_mask"][:, bi].transpose(0, 1).to(device)
                    s2m_mb = buf["s2_map"][:, bi].transpose(0, 1).to(device)
                    s2v_mb = buf["s2_vec"][:, bi].transpose(0, 1).to(device)
                    ge_mb = g_vec_u.view(1, 1, GOAL_DIM).expand(mb, T, GOAL_DIM)
                    rst_mb = torch.as_tensor(buf["resets"][:, bi].T, device=device, dtype=torch.bool)
                    st_mb = torch.as_tensor(buf["st_ok"][:, bi].T, device=device, dtype=torch.bool)
                    h0_mb = h0_roll[:, bi].to(device)

                    out_mb = net.forward_seq(
                        p_mb, dp_mb, cls_mb, dep_mb, vjg_mb, vjp_mb, vis_mb, pa_mb, ph_mb,
                        h0=h0_mb, resets=rst_mb, s2_map=s2m_mb, s2_vec=s2v_mb,
                        goal_emb=ge_mb, mem_seq=ms_mb, mem_mask=mm_mb, gain_x=a.gain_x, use_res=True,
                    )
                    with torch.no_grad():
                        out_ref = net_ema.forward_seq(
                            p_mb, dp_mb, cls_mb, dep_mb, vjg_mb, vjp_mb, vis_mb, pa_mb, ph_mb,
                            h0=h0_mb, resets=rst_mb, s2_map=s2m_mb, s2_vec=s2v_mb,
                            goal_emb=ge_mb, mem_seq=ms_mb, mem_mask=mm_mb, gain_x=a.gain_x, use_res=True,
                        )
                        out_anc = (
                            net_anchor.forward_seq(
                                p_mb, dp_mb, cls_mb, dep_mb, vjg_mb, vjp_mb, vis_mb, pa_mb, ph_mb,
                                h0=h0_mb, resets=rst_mb, s2_map=s2m_mb, s2_vec=s2v_mb,
                                goal_emb=ge_mb, mem_seq=ms_mb, mem_mask=mm_mb, gain_x=a.gain_x, use_res=True,
                            )
                            if (a.hub_anchor > 0.0 and (~st_mb).any())
                            else None
                        )

                    avr_mb = torch.as_tensor(buf["act_v_raw"][:, bi].transpose(1, 0, 2), device=device, dtype=torch.float32)
                    ep_mb = torch.as_tensor(buf["eps_prev"][:, bi].transpose(1, 0, 2), device=device, dtype=torch.float32)
                    ac_mb = torch.as_tensor(buf["act_cell"][:, bi].T, device=device, dtype=torch.long)
                    ab_mb = torch.as_tensor(buf["act_btn"][:, bi].transpose(1, 0, 2), device=device, dtype=torch.float32)
                    old_lp = torch.as_tensor(buf["logp"][:, bi].T, device=device, dtype=torch.float32)
                    adv_mb = torch.as_tensor(adv_tot[:, bi].T, device=device, dtype=torch.float32)
                    re_mb = torch.as_tensor(ret_ext[:, bi].T, device=device, dtype=torch.float32)
                    rs_mb = torch.as_tensor(ret_sem[:, bi].T, device=device, dtype=torch.float32)
                    pt_mb = torch.as_tensor(buf["phi_tgt"][:, bi].T, device=device, dtype=torch.float32)
                    ht_mb = torch.as_tensor(buf["haz_tgt"][:, bi].T, device=device, dtype=torch.float32)
                    mot_mb = torch.as_tensor(buf["mot_tgt"][:, bi].transpose(1, 0, 2), device=device, dtype=torch.float32)

                    rho_mb = torch.as_tensor(buf["rho_b"][:, bi].T, device=device, dtype=torch.float32).unsqueeze(-1)
                    sc_mb = torch.as_tensor(buf["std_sc_b"][:, bi].T, device=device, dtype=torch.float32).unsqueeze(-1)
                    pf_mb = torch.as_tensor(buf["pf_b"][:, bi].T, device=device, dtype=torch.float32).unsqueeze(-1)
                    bp_raw_mb = torch.sigmoid(out_mb["btn_logits"])
                    bp_cur = torch.minimum(torch.maximum(bp_raw_mb, pf_mb), 1.0 - pf_mb)
                    dist_b = torch.distributions.Bernoulli(probs=bp_cur)
                    new_lp = ar1_gauss_log_prob(avr_mb, out_mb["mu_v"], net.log_std_v, ep_mb, rho=rho_mb, std_scale=sc_mb) + (
                        dist_b.log_prob(ab_mb) * keep_t.float()
                    ).sum(dim=-1)

                    ratio = (new_lp - old_lp).clamp(-4.0, 4.0).exp()
                    # Protect mastered Hub entry from noisy Hub gradients once active stage is discovered (0.12x Hub PG vs 1.0x Stage PG!)
                    pg_w_mb = torch.where(st_mb, torch.ones_like(ratio), torch.full_like(ratio, 0.12 if a.hub_anchor > 0.5 else 1.0))
                    on_pol_mb = torch.as_tensor(~buf["is_scout"][:, bi].T, device=device, dtype=torch.float32) * pg_w_mb
                    pg_raw = torch.maximum(-adv_mb * ratio, -adv_mb * ratio.clamp(0.8, 1.2))
                    l_pg = (pg_raw * on_pol_mb).sum() / on_pol_mb.sum().clamp_min(1.0)
                    l_vf = F.smooth_l1_loss(out_mb["v_ext"], re_mb) + F.smooth_l1_loss(out_mb["v_sem"], rs_mb)

                    # Closed-form KL to slow EMA reference (rock-solid hub retention!)
                    std_cur = net.log_std_v.clamp(-2.1, -1.0).exp()
                    std_ref = net_ema.log_std_v.clamp(-2.1, -1.0).exp()
                    kl_s = (
                        (std_ref.log() - std_cur.log())
                        + (std_cur.pow(2) + (out_mb["mu_v"] - out_ref["mu_v"]).pow(2)) / (2.0 * std_ref.pow(2))
                        - 0.5
                    ).sum(dim=-1).mean()
                    p_ref_b = torch.sigmoid(out_ref["btn_logits"]).clamp(1e-5, 1.0 - 1e-5)
                    p_cur_b = torch.sigmoid(out_mb["btn_logits"]).clamp(1e-5, 1.0 - 1e-5)
                    kl_b = (
                        (p_ref_b * (p_ref_b.log() - p_cur_b.log()) + (1.0 - p_ref_b) * ((1.0 - p_ref_b).log() - (1.0 - p_cur_b).log()))
                        * keep_t.float()
                    ).sum(dim=-1).mean()
                    l_kl = kl_s + kl_b
                    l_hub = torch.tensor(0.0, device=device)
                    if out_anc is not None:
                        hub_m = (~st_mb).float()
                        hm_sum = hub_m.sum().clamp_min(1.0)
                        ka_s = ((out_mb["mu_v"] - out_anc["mu_v"]).pow(2).sum(dim=-1) * hub_m).sum() / hm_sum
                        pa_b = torch.sigmoid(out_anc["btn_logits"]).clamp(1e-5, 1.0 - 1e-5)
                        ka_b = (
                            ((pa_b * (pa_b.log() - p_cur_b.log()) + (1.0 - pa_b) * ((1.0 - pa_b).log() - (1.0 - p_cur_b).log())) * keep_t.float()).sum(dim=-1)
                            * hub_m
                        ).sum() / hm_sum
                        l_hub = ka_s + ka_b

                    # Chunk-consistent DINOv3-HER visual-goal homing strictly inside active stage (0 Hub drift!)
                    l_her = torch.tensor(0.0, device=device)
                    if a.her_coef > 0.0 and st_mb.any():
                        her_map, her_vec, her_mask = build_chunk_consistent_her(p_mb, cls_mb, rst_mb, ht_mb, nb, rng)
                        her_mask = her_mask * st_mb.float()
                        hm_n = her_mask.sum()
                        if float(hm_n.item()) >= 8.0:
                            o_her = net.forward_seq(
                                p_mb, dp_mb, cls_mb, dep_mb, vjg_mb, vjp_mb, vis_mb, pa_mb, ph_mb,
                                h0=h0_mb, resets=rst_mb, s2_map=her_map, s2_vec=her_vec,
                                goal_emb=ge_mb, mem_seq=ms_mb, mem_mask=mm_mb, gain_x=a.gain_x, use_res=True,
                            )
                            av_clip = avr_mb.clamp(-1.0, 1.0)
                            lh_s = (F.smooth_l1_loss(o_her["mu_v"], av_clip, reduction="none", beta=0.2).sum(dim=-1) * her_mask).sum() / hm_n
                            if keep_t.any():
                                db_h = torch.distributions.Bernoulli(logits=o_her["btn_logits"])
                                lh_b = ((-db_h.log_prob(ab_mb) * keep_t.float()).sum(dim=-1) * her_mask).sum() / hm_n
                            else:
                                lh_b = o_her["btn_logits"].sum() * 0.0
                            l_her = lh_s + 0.5 * lh_b

                    ent_s = (net.log_std_v.clamp(-2.1, -1.0) + 0.5 * math.log(2.0 * math.pi * math.e)).sum()
                    ent_b = (torch.distributions.Bernoulli(logits=out_mb["btn_logits"]).entropy() * keep_t.float()).sum(dim=-1).mean()

                    # Physical motion prediction + Progress/Hazard distillation directly into CortexNet's trunk & 30s memory!
                    act_exec = encode_pad_vec(torch.cat([ac_mb.unsqueeze(-1), ab_mb.long()], dim=-1), nb, device)
                    l_mot = F.smooth_l1_loss(net.predict_motion(out_mb["h_seq"], act_exec), mot_mb)
                    l_dist = F.smooth_l1_loss(out_mb["phi"], pt_mb) + F.binary_cross_entropy_with_logits(out_mb["haz_logit"], ht_mb)

                    # Positive-return Elite Breakthrough AWR rehearsal (with exact 4D 30s memory!)
                    l_awr = torch.tensor(0.0, device=device)
                    if a.awr_coef > 0 and len(elite_buf) >= 4:
                        e_picks = [elite_buf[int(j)] for j in rng.integers(0, len(elite_buf), size=min(4, len(elite_buf)))]
                        ep_t = torch.stack([x["p"] for x in e_picks]).to(device)
                        erst_t = torch.as_tensor(np.stack([x["resets"] for x in e_picks]), device=device, dtype=torch.bool)
                        edp_t = torch.zeros_like(ep_t)
                        edp_t[:, 1:] = ep_t[:, 1:] - ep_t[:, :-1]
                        edp_t[erst_t] = 0
                        ege_t = torch.stack([x["goal_emb"] for x in e_picks]).to(device).unsqueeze(1).expand(-1, T, -1)
                        # 25% goal dropout in AWR so Mode-A 0-VLM frozen play always stays sharp without perturbing PPO ratio!
                        ege_t = ege_t * (torch.rand(len(e_picks), 1, 1, device=device) >= 0.25).float()
                        # 50% Solo Mode (s2_map=0 -> H3 compilation into autonomous weights!) + 50% Atlas Breadcrumb Mode!
                        es2m_t = torch.stack([x["s2_map"] for x in e_picks]).to(device).float()
                        es2v_t = torch.stack([x["s2_vec"] for x in e_picks]).to(device).float()
                        keep_s2 = (torch.rand(len(e_picks), 1, 1, 1, 1, device=device) >= 0.50).float()
                        es2m_t = es2m_t * keep_s2
                        es2v_t = es2v_t * keep_s2.view(len(e_picks), 1, 1)
                        oe = net.forward_seq(
                            ep_t, edp_t,
                            torch.stack([x["cls"] for x in e_picks]).to(device),
                            torch.stack([x["depth_map"] for x in e_picks]).to(device),
                            torch.stack([x["vj_grid"] for x in e_picks]).to(device),
                            torch.stack([x["vj_pool"] for x in e_picks]).to(device),
                            torch.stack([x["vis_map"] for x in e_picks]).to(device),
                            torch.stack([x["prev_act"] for x in e_picks]).to(device),
                            torch.stack([x["phys"] for x in e_picks]).to(device),
                            resets=erst_t, s2_map=es2m_t, s2_vec=es2v_t, goal_emb=ege_t,
                            mem_seq=torch.stack([x["mem_seq"] for x in e_picks]).to(device),
                            mem_mask=torch.stack([x["mem_mask"] for x in e_picks]).to(device),
                            gain_x=a.gain_x, use_res=True,
                        )
                        e_av = torch.as_tensor(np.stack([x["act_v"] for x in e_picks]), device=device, dtype=torch.float32)
                        e_ab = torch.as_tensor(np.stack([x["act_btn"] for x in e_picks]), device=device, dtype=torch.float32)
                        e_w = torch.as_tensor(np.stack([x["adv"] for x in e_picks]), device=device, dtype=torch.float32)
                        e_w = (e_w / 1.5).clamp(0.0, 4.0).exp()
                        e_w = e_w / e_w.mean().clamp_min(1e-4)
                        db_e = torch.distributions.Bernoulli(logits=oe["btn_logits"])
                        nll_e = F.smooth_l1_loss(oe["mu_v"], e_av, reduction="none", beta=0.2).sum(dim=-1) - (
                            db_e.log_prob(e_ab) * keep_t.float()
                        ).sum(dim=-1)
                        l_awr = (e_w * nll_e).mean()

                    loss = (
                        l_pg
                        + 0.50 * l_vf
                        + a.kl_ema * l_kl
                        + a.hub_anchor * l_hub
                        - ent_s_coef * ent_s
                        - ent_b_coef * ent_b
                        + 0.20 * l_mot
                        + 0.15 * l_dist
                        + a.awr_coef * l_awr
                        + a.her_coef * l_her
                    )
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()

                    st["pg"] += float(l_pg.detach())
                    st["vf"] += float(l_vf.detach())
                    st["kl"] += float(l_kl.detach())
                    st["ent_s"] += float(ent_s.detach())
                    st["ent_b"] += float(ent_b.detach())
                    st["mot"] += float(l_mot.detach())
                    st["dist"] += float(l_dist.detach())
                    st["awr"] += float(l_awr.detach())
                    st["her"] += float(l_her.detach())
                    st["cnt"] += 1

            with torch.no_grad():
                for pe, p in zip(net_ema.parameters(), net.parameters()):
                    pe.mul_(1.0 - a.ema_tau).add_(p, alpha=a.ema_tau)

            c_cnt = max(1, st["cnt"])
            mean_es = st["ent_s"] / c_cnt
            mean_eb = st["ent_b"] / c_cnt
            ent_s_coef = float(np.clip(ent_s_coef * math.exp(0.05 * (tgt_ent_s - mean_es)), 0.002, 0.08))
            ent_b_coef = float(np.clip(ent_b_coef * math.exp(0.05 * (tgt_ent_b - mean_eb)), 0.003, 0.06))

            if a.lifelong_save and (u_idx % 20 == 0 or ep_stats["obj+"] > 0):
                ms = sync_lifelong_save(a.game, out / "sims", lifelong_save)
                if ms > best_saved_stars:
                    best_saved_stars = ms
                    print(f"[u{u_idx:04d}] LIFELONG SAVE UPDATED: {best_saved_stars} stars persisted!", flush=True)

            if a.audit_every > 0 and (u_idx % a.audit_every == 0):
                judge.request_audit_sheet(out / f"prog_top_u{u_idx:04d}.jpg")

            dt_u = time.perf_counter() - ut0
            rl_bh += (T * B) / 36000.0
            bh_hr = ((T * B) / 36000.0) / max(dt_u / 3600.0, 1e-6)
            if diag_max_y > best_stood_y:
                best_stood_y = diag_max_y
            btn_rates = {buttons[j]: round(float(buf["act_btn"][:, :, j].mean()), 3) for j in range(nb) if keep[j]}
            row = {
                "u": u_idx,
                "min": round((time.perf_counter() - rl_t0) / 60.0, 2),
                "bh": round(rl_bh, 3),
                "bh_hr": round(bh_hr, 1),
                "r_ext": round(float(buf["r_ext"].sum(0).mean()), 3),
                "r_sem": round(float(buf["r_sem"].sum(0).mean()), 3),
                "obj+": round(ep_stats["obj+"], 1),
                "prog": round(ep_stats["prog"], 1),
                "deaths": ep_stats["deaths"],
                "phi": round(ep_stats["phi"] / T, 2),
                "rnd": round(ep_stats["rnd"] / T, 2),
                "haz": round(ep_stats["haz"] / T, 3),
                "loop": round(ep_stats["loop"] / T, 3),
                "kl": round(st["kl"] / c_cnt, 4),
                "vf": round(st["vf"] / c_cnt, 3),
                "her": round(st["her"] / c_cnt, 3),
                "mem_g": round(float(torch.tanh(net.mem_gate).item()), 4),
                "std_v": round(float(net.log_std_v.clamp(-2.1, -1.0).exp().mean().detach()), 3),
                "btn": btn_rates,
                "sc_t": int(buf["is_scout"].sum()),
                "sc_calls": scout.calls if scout is not None else 0,
                "ngu_places": len(ngu),
                "atlas": atlas.stats() if atlas is not None else None,
                "prog_st": {k: j_st.get(k) for k in ("items", "prefs", "acc", "j_ag", "calls") if k in j_st},
                "diag": {
                    "l6": f"{int(diag_l6.sum())}/{B}",
                    "l9": f"{int(diag_l9.sum())}/{B}",
                    "water": round(water_t / max(1, B * T), 3),
                    "stood_y": round(float(diag_max_y), 0) if diag_max_y > -1e8 else 0.0,
                    "best_y": round(float(best_stood_y), 0),
                    "grabs": diag_grabs,
                    "stars": diag_stars,
                },
            }
            with open(log_path, "a", encoding="utf-8") as fp:
                fp.write(json.dumps(row) + "\n")
            if u_idx == 1 or u_idx % 10 == 0 or ep_stats["obj+"] > 0 or synced:
                print(f"[u{u_idx:04d}] {json.dumps(row)}", flush=True)

            if a.save_every > 0 and (u_idx % a.save_every == 0):
                save_ckpt(out / f"ckpt_u{u_idx:04d}.pt", {"u": u_idx, "rl_bh": round(rl_bh, 3)})
                judge.save_archive(out / "prog_archive.pt")

            if a.eval_every > 0 and (u_idx % a.eval_every == 0):
                ev = run_frozen_solo_eval(
                    game=a.game, net=net, eye=eye, buttons=buttons, keep=keep,
                    device=device, gpus_t=gpus_t, sim_dir=out / "sims" / f"eval_u{u_idx:04d}",
                    seed=a.seed + 70000 + u_idx, bodies=8, ticks=1800, gain_x=a.gain_x,
                    active_goal=cur_goal, lifelong_save=lifelong_save if a.lifelong_save else None,
                    sheet_path=out / f"eval_u{u_idx:04d}.jpg",
                )
                eye.reset(B)
                _ = eye.step(frames, first=np.zeros(B, dtype=bool))
                sc_ev = (ev["obj_rate"], -ev["mean_win_s"], ev["stage_rate"], ev["prog_mean"], ev["mean_phi"])
                print(f"[EVAL u{u_idx:04d}] {json.dumps(ev)}", flush=True)
                with open(out / "eval_log.jsonl", "a", encoding="utf-8") as fp:
                    fp.write(json.dumps({"u": u_idx, "bh": round(rl_bh, 3), **ev}) + "\n")
                if sc_ev > best_eval_score:
                    best_eval_score = sc_ev
                    save_ckpt(out / "best.pt", {"u": u_idx, "rl_bh": round(rl_bh, 3), "eval": ev})
                if ev["stage_rate"] >= max(0.375, best_stage_rate):
                    best_stage_rate = float(ev["stage_rate"])
                    net_anchor.load_state_dict(net.state_dict())

        save_ckpt(out / "final.pt", {"u": u_idx, "rl_bh": round(rl_bh, 3)})
        judge.save_archive(out / "prog_archive.pt")
        with judge._arch_lock:
            judge.archive.save_audit_sheet(out / "prog_top_final.jpg")
        print(f"[cortex_rl DONE] u={u_idx} bh={rl_bh:.2f} best_y={best_stood_y:.0f} wins={total_obj_wins} saved_stars={best_saved_stars}", flush=True)
    finally:
        if atlas_strat is not None:
            atlas_strat.stop()
        if scout is not None:
            scout.close()
        judge.stop()
        if hasattr(eye, "close"):
            eye.close()
        env.close()


if __name__ == "__main__":
    main()
