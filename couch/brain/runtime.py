import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from couch.adapter.fleet import SAVE as SM64_SAVE, make as make_sm64_fleet, merge_saves
from couch.brain.cortex import OUTER32, STILL, UNIT, measure_visual_flow
from couch.brain.tri_eye import TriEye
from couch.configs import load as load_cfg

ROOT = Path(__file__).resolve().parents[2]
HEAVY_SM64 = (0x08000208, 0x00000447, 0x80000589)


class GameHudSense:
    """100% pixel-only game HUD & outcome reader (H1 strict; telemetry never enters)."""

    def __init__(self, game: str, n: int, device: torch.device):
        self.game = str(game)
        self.n = int(n)
        self.device = device
        self.t = 0
        if self.game == "doom":
            from couch.adapter.doom_senses import DoomEventTracker, DoomHudReader

            self.reader = DoomHudReader()
            self.trk = DoomEventTracker(self.n)
        else:
            from couch.agent.hud import Ledger, MeterReader, Pain, Reader

            cfg = load_cfg("sm64")["senses"]
            sdir = ROOT / cfg["dir"]
            self.counters = Reader(str(sdir / cfg["reader"]), device)
            self.lives_rd = Reader(str(sdir / cfg["lives"]), device)
            self.meter = MeterReader(str(ROOT / cfg["meter"])) if cfg.get("meter") else None
            self.ledger = Ledger(self.n, hold=3, star_hold=5, star_sure=30, calibrate=80)
            self.pain = Pain(self.n, hold=3, need=3)
            self.prev_lives = np.full(self.n, -1, dtype=np.int32)
            self.lives_run = np.zeros(self.n, dtype=np.int32)
            self.lives_cand = np.full(self.n, -1, dtype=np.int32)

    def reset(self, mask: np.ndarray | None = None):
        m = np.ones(self.n, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
        if self.game == "doom":
            self.trk.reset(m)
        else:
            self.ledger.reset(m)
            self.prev_lives[m] = -1
            self.lives_run[m] = 0
            self.lives_cand[m] = -1

    def step(self, frames: np.ndarray, first: np.ndarray, is_fade: np.ndarray) -> dict[str, np.ndarray]:
        self.t += 1
        first = np.asarray(first, dtype=bool)
        is_fade = np.asarray(is_fade, dtype=bool)

        r_ext = np.zeros(self.n, dtype=np.float32)
        obj_pos = np.zeros(self.n, dtype=np.float32)
        obj_neg = np.zeros(self.n, dtype=np.float32)
        prog_pos = np.zeros(self.n, dtype=np.float32)
        hurt = np.zeros(self.n, dtype=np.float32)
        dead = np.zeros(self.n, dtype=bool)
        text_box = np.zeros(self.n, dtype=bool)
        stage_hud = np.zeros(self.n, dtype=bool)
        health_vis = np.zeros(self.n, dtype=bool)
        health_val = np.full(self.n, -1.0, dtype=np.float32)

        if self.game == "doom":
            rd = self.reader(frames)
            stage_hud = ~is_fade
            h_arr = np.asarray(rd.get("health", np.full(self.n, -1.0)), dtype=np.float32)
            health_vis = (h_arr >= 0) & (~is_fade)
            health_val = h_arr
            res = self.trk.step(self.t, rd, first)
            for _, b in res["deaths"]:
                dead[b] = True
                r_ext[b] -= 1.5
            for _, b, ev_i, amt in res["events"]:
                if ev_i == 0:
                    if amt > 0:
                        obj_pos[b] += amt
                        r_ext[b] += 3.0 * amt
                    elif amt < 0:
                        obj_neg[b] += abs(amt)
                        r_ext[b] -= 2.5 * abs(amt)
                elif ev_i == 1:
                    prog_pos[b] += amt
                    r_ext[b] += 0.35 * min(amt, 2.0)
                elif ev_i == 2:
                    hurt[b] += amt
                    r_ext[b] -= 0.30 * min(amt, 2.0)
        else:
            self.ledger.reset(first)
            rd = self.counters(frames)
            text_box = np.asarray(rd["text"], dtype=bool)
            visible = np.asarray(rd["shown"][:, 1], dtype=bool) & (~is_fade)
            stage_hud = visible
            evs = self.ledger.step(self.t, rd["coins"], rd["stars"], visible, is_fade)
            for b, _, kind, amt in evs:
                if kind == "coin":
                    prog_pos[b] += float(amt)
                    r_ext[b] += 0.60 * float(amt)
                else:
                    obj_pos[b] += float(amt)
                    r_ext[b] += 20.0 * float(amt)

            if self.meter is not None:
                lv = np.asarray(self.meter(frames), dtype=np.float32)
                health_vis = (lv >= 0.0) & (~is_fade)
                health_val = lv
                lost, _ = self.pain.step(lv, first, is_fade)
                for b in np.flatnonzero(lost > 0):
                    hurt[b] += float(lost[b])
                    r_ext[b] -= 0.45 * float(min(lost[b], 4))

            lvs = self.lives_rd(frames)["lives"]
            for b in range(self.n):
                if first[b]:
                    self.prev_lives[b] = -1
                    self.lives_run[b] = 0
                    self.lives_cand[b] = -1
                    continue
                v = int(lvs[b]) if (not is_fade[b]) else -1
                if v < 0:
                    continue
                if v == self.lives_cand[b]:
                    self.lives_run[b] += 1
                else:
                    self.lives_cand[b] = v
                    self.lives_run[b] = 1
                if self.lives_run[b] >= 5:
                    if self.prev_lives[b] >= 0 and v == self.prev_lives[b] - 1:
                        dead[b] = True
                        r_ext[b] -= 2.0
                    self.prev_lives[b] = v

        return {
            "r_ext": r_ext,
            "obj_pos": obj_pos,
            "obj_neg": obj_neg,
            "prog_pos": prog_pos,
            "hurt": hurt,
            "dead": dead,
            "text_box": text_box,
            "stage_hud": stage_hud,
            "health_vis": health_vis,
            "health_val": health_val,
        }


class MultiGpuTriEye:
    """Data-parallel frozen TriEye across GPUs (e.g. GPU 0 + GPU 1) with zero API change."""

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
            return self.eyes[idx].step(frames[lo:hi], first=None if first is None else first[lo:hi])

        parts = [f.result() for f in [self._pool.submit(_run, i) for i in range(n_d)]]
        merged = {}
        for k in parts[0].keys():
            if torch.is_tensor(parts[0][k]):
                merged[k] = torch.cat([p[k].to(self.out_device, non_blocking=True) for p in parts], dim=0)
            else:
                merged[k] = np.concatenate([p[k] for p in parts], axis=0)
        return merged

    def close(self):
        self._pool.shutdown(wait=False)


def calibrate_polar_jacobian(env, eye: TriEye, device: torch.device, nb: int, ticks: int, warmup: int, rng: np.random.Generator) -> tuple[np.ndarray, dict]:
    """Self-supervised Day-0 2x2 Polar Jacobian J + stall calibration (~10s, 0 VLM calls, H6 universal)."""
    t0 = time.perf_counter()
    n = env.n
    frames = env.initial_frames().copy()
    still = np.zeros((n, 1 + nb), dtype=np.uint8)
    still[:, 0] = STILL
    for _ in range(warmup):
        frames = env.step(still).copy()

    eye.reset(n)
    o0 = eye.step(frames, first=np.ones(n, dtype=bool))
    p_hist = [o0["p"]]
    d_hist = [o0["depth_raw"]]

    cells = rng.choice(OUTER32, size=n)
    burst = np.zeros(n, dtype=np.int32)
    U_list, F_list, sim4_list = [], [], []

    for t in range(int(ticks)):
        re = (burst >= 4) | env.dones()
        if re.any():
            cells[re] = rng.choice(OUTER32, size=int(re.sum()))
            burst[re] = 0
        pad = np.zeros((n, 1 + nb), dtype=np.uint8)
        pad[:, 0] = cells
        frames = env.step(pad).copy()
        dones = env.dones()
        obs = eye.step(frames, first=dones)
        if t >= 4 and not dones.all():
            ok_m = (~dones) & (~obs["is_fade"])
            if ok_m.any():
                sim4_list.append(obs["sim4"][ok_m])
        p_hist.append(obs["p"])
        d_hist.append(obs["depth_raw"])
        burst += 1
        if len(p_hist) >= 3:
            keep_m = (burst >= 3) & (~dones) & (~obs["is_fade"])
            if keep_m.any():
                flow, valid = measure_visual_flow(p_hist[-3], p_hist[-1], d_hist[-3], d_hist[-1])
                ok = valid.cpu().numpy() & keep_m
                if ok.any():
                    U_list.append(torch.from_numpy(UNIT[cells[ok]]).to(device))
                    F_list.append(flow[ok])
        if len(p_hist) > 3:
            p_hist.pop(0)
            d_hist.pop(0)

    J = torch.eye(2, device=device, dtype=torch.float32, requires_grad=True)
    loss_val = 0.0
    if U_list:
        U = torch.cat(U_list, dim=0)
        FL = torch.cat(F_list, dim=0)
        scale = FL.std(dim=0).clamp_min(1e-4)
        opt = torch.optim.Adam([J], lr=5e-2)
        for _ in range(250):
            opt.zero_grad()
            pred = (U @ J.T) * scale
            loss = F.smooth_l1_loss(pred / scale, FL / scale)
            loss.backward()
            opt.step()
        loss_val = float(loss.item())

    with torch.no_grad():
        u_s, _, vt_s = torch.linalg.svd(J)
        R = u_s @ vt_s
        if torch.det(R) < 0:
            u_s[:, -1] *= -1.0
            R = u_s @ vt_s
    R_np = R.cpu().numpy().astype(np.float32)
    ang = float(np.degrees(np.arctan2(R_np[1, 0], R_np[0, 0])))
    stall_thr = float(np.clip(np.percentile(np.concatenate(sim4_list), 95), 0.90, 0.985)) if sim4_list else 0.965
    return J.detach().cpu().numpy().astype(np.float32), {
        "n_pairs": int(sum(len(x) for x in U_list)),
        "sec": round(time.perf_counter() - t0, 2),
        "angle_deg": round(ang, 2),
        "det_R": round(float(np.linalg.det(R_np)), 2),
        "stall_thr": round(stall_thr, 4),
        "loss_jac": round(loss_val, 4),
    }


def make_env(game: str, n: int, run_dir: Path, seed: int, buttons: tuple[str, ...], gpus_t: tuple[int, ...], hires: bool = True, restart_every: int = 0):
    if game == "sm64":
        fb = (480, 360) if hires else (320, 240)
        return make_sm64_fleet(n, run_dir, seed, shards=min(8, n), framebuffer=fb, buttons=buttons, prefix=(15, 25), gpus=gpus_t, restart_every=int(restart_every))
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


def save_contact_sheet(snaps: list[tuple[np.ndarray, str]], out_path: Path, cols: int = 8):
    if not snaps:
        return
    W, H, hdr = 220, 165, 18
    rows = (len(snaps) + cols - 1) // cols
    canv = Image.new("RGB", (cols * W, rows * (H + hdr)), (18, 18, 18))
    dr = ImageDraw.Draw(canv)
    for i, (fr, tg) in enumerate(snaps):
        r, c = i // cols, i % cols
        x0, y0 = c * W, r * (H + hdr)
        dr.text((x0 + 3, y0 + 2), tg[:34], fill=(235, 235, 235))
        canv.paste(Image.fromarray(fr).resize((W, H), Image.Resampling.LANCZOS), (x0, y0 + hdr))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canv.save(out_path, quality=88)
