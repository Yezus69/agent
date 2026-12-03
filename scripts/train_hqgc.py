import argparse
import base64
import copy
import io
import json
import math
import os
import shutil
import subprocess
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

from couch.adapter.fleet import ShardedFleet
from couch.agent.hud import Ledger, Pain, Reader, SCENES
from couch.brain.geosem_eye import TriStreamEye
from couch.brain.hqgc import (
    CorrelatedGumbel,
    OBS_FLAT,
    TriStreamHQGC,
    pack_tristream,
    universal_aff_prior,
)

BUTTONS = ("A", "B", "Z", "C_LEFT", "C_RIGHT", "C_UP", "C_DOWN")
ACT_FLAG_SWIMMING = 0x00002000
KING_POS = np.array([1636.0, 4242.0, -5567.0], dtype=np.float32)
HEAVY_ACTS = (0x08000208, 0x00000447, 0x80000589)
VLLM_PY = str(Path.home() / "venvs" / "vllm" / "bin" / "python")

DIR_TO_CELL = {"F": 22, "FL": 20, "FR": 24, "L": 10, "R": 14, "BL": 0, "BR": 4, "B": 2, "STOP": 12}
BTN_TO_COL = {"A": 1, "B": 2, "Z": 3, "C_L": 4, "C_R": 5}
ZONE_MAP = ("starting_exterior", "main_hub_interior", "active_level", "menu_screen", "other")


def ou_step(rng, stick_xy, btn_state, a_on=0.05, b_on=0.02):
    rho = 0.90
    stick_xy = rho * stick_xy + math.sqrt(1.0 - rho * rho) * rng.standard_normal(stick_xy.shape)
    q = np.clip(np.round(stick_xy * 2.2), -2, 2).astype(np.int64)
    cell = (q[:, 1] + 2) * 5 + (q[:, 0] + 2)

    p_on = np.array([a_on, b_on, 0.012, 0.035, 0.035, 0.006, 0.006])
    p_off = np.array([0.35, 0.45, 0.45, 0.30, 0.30, 0.55, 0.55])
    u = rng.random(btn_state.shape)
    btn_state = np.where((btn_state == 0) & (u < p_on), 1, np.where((btn_state == 1) & (u < p_off), 0, btn_state))

    acts = np.zeros((len(cell), 1 + len(BUTTONS)), dtype=np.int32)
    acts[:, 0] = cell
    acts[:, 1:] = btn_state
    return acts, stick_xy, btn_state


def start_s2_server(port=8792, gpu="2", model="google/gemma-4-26b-a4b-it", gpu_mem=0.85, log_path=None):
    env = os.environ.copy()
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["PYTHONPATH"] = "/home/yezus/agent"
    fp = open(log_path, "w") if log_path else subprocess.DEVNULL
    proc = subprocess.Popen(
        [VLLM_PY, "/home/yezus/agent/scripts/s2_judge.py", "--port", str(port), "--model", model, "--gpu-mem", str(gpu_mem)],
        env=env,
        stdout=fp,
        stderr=subprocess.STDOUT,
    )
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 240.0:
        if proc.poll() is not None:
            raise RuntimeError(f"s2_judge exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2.0) as r:
                if r.status == 200:
                    print(f"[S2] Server ({model}) ready on port {port} in {time.perf_counter()-t0:.1f}s", flush=True)
                    return proc, fp
        except Exception:
            time.sleep(2.0)
    proc.terminate()
    raise TimeoutError("S2 server did not become healthy in 240s")


def encode_jpg_b64(rgb_arr):
    buf = io.BytesIO()
    Image.fromarray(rgb_arr).save(buf, format="JPEG", quality=92)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def post_s2(endpoint, body, port=8792):
    payload = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/{endpoint}",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120.0) as r:
        return json.loads(r.read().decode("utf-8"))


def save_contact_sheet(rows, row_labels, out_path, thumb=(160, 120)):
    n_rows = len(rows)
    n_cols = max(len(r) for r in rows)
    pad_left, pad_top = 185, 20
    w, h = thumb
    canvas = Image.new("RGB", (pad_left + n_cols * w, pad_top + n_rows * h), (18, 18, 22))
    draw = ImageDraw.Draw(canvas)
    for r_idx, (imgs, lbl) in enumerate(zip(rows, row_labels)):
        y = pad_top + r_idx * h
        draw.text((8, y + h // 2 - 6), lbl, fill=(235, 235, 240))
        for c_idx, arr in enumerate(imgs):
            canvas.paste(Image.fromarray(arr).resize((w, h), Image.BILINEAR), (pad_left + c_idx * w, y))
    canvas.save(out_path)


class PixelHudSensor:
    """Strictly pixel-only HUD reward & metadata sensor (H1-strict, 0 telemetry)."""

    def __init__(self, device):
        root = Path("/home/yezus/agent/runs/core/senses")
        self.reader = Reader(str(root / "reader.pt"), device)
        self.lives_reader = Reader(str(root / "lives_head.pt"), device)

    def quick_meta(self, frames, haz_vals):
        # Fast live HUD summary for S2 explorer bodies (strictly pixel-only)
        rd = self.reader(frames)
        out = []
        for b in range(len(frames)):
            co = int(rd["coins"][b]) if rd["coins"][b] >= 0 else -1
            hl = int(rd["health"][b]) if rd["health"][b] >= 0 else 8
            sc = int(rd["scene"][b])
            zn = ZONE_MAP[sc] if 0 <= sc < len(ZONE_MAP) else "other"
            in_lv = bool(rd["course"][b]) or sc == 2
            out.append(
                f"zone={zn}, in_level={'yes' if in_lv else 'no'}, "
                f"coins={co if co >= 0 else 'none'}, "
                f"hurt_or_water_meter={'YES' if rd['health_visible'][b] else 'no'}, health={hl}/8, "
                f"dialog={'yes' if rd['text'][b] else 'no'}, water_haz={float(haz_vals[b]):.2f}"
            )
        return out

    def process_episode_batch(self, frames_nt, haz_nt):
        N, T = frames_nt.shape[:2]
        ledger = Ledger(N, calibrate=60, star_sure=50)
        pain = Pain(N, hold=4, need=4)
        r_real = np.zeros((N, T), dtype=np.float32)

        # Confirmed lives tracking: requires 5-tick stable read + intervening dark fade to avoid false deaths!
        lv_ring = np.full((5, N), -1, dtype=np.int32)
        lv_ref = np.full(N, -1, dtype=np.int32)
        saw_dark = np.zeros(N, dtype=bool)
        stars_ev = coins_ev = hurt_ev = death_ev = 0

        sub_stride = 8
        n_sub = T // sub_stride
        meta_sub = [[""] * n_sub for _ in range(N)]
        valid_sub = np.zeros((N, n_sub), dtype=bool)

        for t in range(T):
            fr = frames_nt[:, t]
            first = np.full(N, t == 0, dtype=bool)
            rd = self.reader(fr)
            lv = self.lives_reader(fr)["lives"]
            luma = fr[:, ::8, ::8].mean(axis=(1, 2, 3))
            dark = rd["black"] | (luma < 20.0)
            if t == 0:
                ledger.reset(first)
            visible = rd["shown"][:, 1] & (~dark)
            for b, row, kind, c in ledger.step(t, rd["coins"], rd["stars"], visible, dark, with_levels=True):
                idx_t = int(np.clip(row, 0, T - 1))
                if kind == "coin":
                    r_real[b, idx_t] += 1.0 * float(c)
                    coins_ev += int(c)
                else:
                    r_real[b, idx_t] += 50.0
                    stars_ev += 1

            lost_h, back_h = pain.step(rd["health"], first, dark)
            for b in np.flatnonzero(lost_h > 0):
                idx_t = max(0, t - int(back_h[b]))
                r_real[b, idx_t] -= 0.4 * float(lost_h[b])
                hurt_ev += int(lost_h[b])

            saw_dark |= dark
            lv_ring = np.roll(lv_ring, 1, axis=0)
            lv_ring[0] = np.where(dark, -1, lv)
            stable_lv = (lv_ring[0] >= 0) & (lv_ring == lv_ring[0:1]).all(axis=0)
            for b in np.flatnonzero(stable_lv):
                cur_lv = int(lv_ring[0, b])
                if lv_ref[b] < 0:
                    lv_ref[b] = cur_lv
                elif cur_lv < lv_ref[b] and (lv_ref[b] - cur_lv) == 1 and saw_dark[b]:
                    r_real[b, t] -= 2.0
                    death_ev += 1
                    lv_ref[b] = cur_lv
                    saw_dark[b] = False
                elif cur_lv > lv_ref[b]:
                    lv_ref[b] = cur_lv
                    saw_dark[b] = False

            if t % sub_stride == 0 and (t // sub_stride) < n_sub:
                si = t // sub_stride
                for b in range(N):
                    st_v = int(max(0, ledger.star_ref[b])) if ledger.star_ref[b] >= 0 else 0
                    co_v = int(rd["coins"][b]) if rd["coins"][b] >= 0 else -1
                    hl_v = int(rd["health"][b]) if rd["health"][b] >= 0 else 8
                    sc = int(rd["scene"][b])
                    zn = ZONE_MAP[sc] if 0 <= sc < len(ZONE_MAP) else "other"
                    in_lv = bool(rd["course"][b]) or sc == 2
                    meta_sub[b][si] = (
                        f"zone={zn}, stars={st_v}, in_level={'yes' if in_lv else 'no'}, "
                        f"coins={co_v if co_v >= 0 else 'none'}, "
                        f"hurt_or_water_meter={'YES' if rd['health_visible'][b] else 'no'}, health={hl_v}/8, "
                        f"dialog={'yes' if rd['text'][b] else 'no'}, water_haz={haz_nt[b, t]:.2f}"
                    )
                    valid_sub[b, si] = (not bool(dark[b])) and (luma[b] >= 28.0)

        ret_real = np.zeros_like(r_real)
        running = np.zeros(N, dtype=np.float32)
        for t in range(T - 1, -1, -1):
            running = r_real[:, t] + 0.995 * running
            ret_real[:, t] = running

        stats = {"hud_stars": stars_ev, "hud_coins": coins_ev, "hud_hurt": hurt_ev, "hud_deaths": death_ev}
        return r_real, ret_real, meta_sub, valid_sub, stats


class UnifiedReplay:
    def __init__(self, max_eps, T, n_btn, dev, sub_stride=8):
        self.max_eps, self.T, self.sub_stride = int(max_eps), int(T), int(sub_stride)
        self.n_sub = T // sub_stride
        self.dev = dev
        self.obs = torch.empty((max_eps, T, OBS_FLAT), dtype=torch.float16, device=dev)
        self.acts = torch.empty((max_eps, T, 1 + n_btn), dtype=torch.int32, device=dev)
        self.aff_prior = torch.empty((max_eps, T), dtype=torch.float16, device=dev)
        self.r_real = torch.empty((max_eps, T), dtype=torch.float32, device=dev)
        self.ret_real = torch.empty((max_eps, T), dtype=torch.float32, device=dev)
        self.rgb_sub = np.empty((max_eps, self.n_sub, 240, 320, 3), dtype=np.uint8)
        self.meta_sub = [[""] * self.n_sub for _ in range(max_eps)]
        self.valid_sub = np.zeros((max_eps, self.n_sub), dtype=bool)
        self.ep_round = np.full(max_eps, -1, dtype=np.int32)
        self.ep_score = np.zeros(max_eps, dtype=np.float32)
        self.pinned = np.zeros(max_eps, dtype=bool)
        self.count = 0
        self.cursor = 0

    def _alloc(self):
        if self.count < self.max_eps:
            sl = self.count
            self.count += 1
            return sl
        for _ in range(self.max_eps):
            sl = self.cursor
            self.cursor = (self.cursor + 1) % self.max_eps
            if not self.pinned[sl]:
                return sl
        sl = self.cursor
        self.cursor = (self.cursor + 1) % self.max_eps
        self.pinned[sl] = False
        return sl

    def add_batch(self, obs_b, acts_b, aff_p_b, r_b, ret_b, frames_b, meta_sub_b, valid_sub_b, round_idx):
        slots = []
        N, s = obs_b.shape[0], self.sub_stride
        for i in range(N):
            sl = self._alloc()
            self.obs[sl].copy_(obs_b[i])
            self.acts[sl].copy_(torch.from_numpy(acts_b[i]).to(self.dev))
            self.aff_prior[sl].copy_(aff_p_b[i].to(torch.float16))
            self.r_real[sl].copy_(torch.from_numpy(r_b[i]).to(self.dev))
            self.ret_real[sl].copy_(torch.from_numpy(ret_b[i]).to(self.dev))
            self.rgb_sub[sl] = frames_b[i, ::s][: self.n_sub]
            self.meta_sub[sl] = meta_sub_b[i]
            self.valid_sub[sl] = valid_sub_b[i]
            self.ep_round[sl] = round_idx
            self.ep_score[sl] = float(r_b[i].clip(min=0.0).sum())
            self.pinned[sl] = False
            slots.append(sl)
        return slots

    @torch.no_grad()
    def refresh_pins(self, agent, max_pinned=96):
        n = self.count
        if n == 0:
            return
        agent.eval()
        scores = np.zeros(n, dtype=np.float32)
        sub_t = torch.arange(0, self.T, self.sub_stride, device=self.dev)
        for e in range(n):
            u_tot, _, _ = agent.total_desirability(agent.encode(self.obs[e, sub_t]))
            peak_u = float(torch.quantile(u_tot, 0.95))
            pos_r = float(self.r_real[e].clamp_min(0.0).sum())
            scores[e] = peak_u + 0.5 * math.log1p(pos_r)
        self.ep_score[:n] = scores
        self.pinned[:] = False
        k = min(max_pinned, max(8, n // 3))
        self.pinned[np.argsort(scores)[::-1][:k]] = True


class PreferenceBuffer:
    def __init__(self, cap=6000):
        self.cap = int(cap)
        self.obs_win = []
        self.obs_lose = []
        self.lock = threading.Lock()

    def add(self, win_obs_cpu, lose_obs_cpu):
        with self.lock:
            self.obs_win.append(win_obs_cpu.to(torch.float16).cpu())
            self.obs_lose.append(lose_obs_cpu.to(torch.float16).cpu())
            if len(self.obs_win) > self.cap:
                self.obs_win.pop(0)
                self.obs_lose.pop(0)

    def __len__(self):
        with self.lock:
            return len(self.obs_win)

    def sample_train_and_val(self, batch_size, dev):
        with self.lock:
            n = len(self.obs_win)
            if n < 10:
                return None, None, None, None
            tr_idx = [i for i in range(n) if (i % 5) != 0]
            va_idx = [i for i in range(n) if (i % 5) == 0]
            pick = np.random.choice(tr_idx, size=min(batch_size, len(tr_idx)), replace=len(tr_idx) < batch_size)
            wa = torch.stack([self.obs_win[i] for i in pick], dim=0).to(dev)
            wb = torch.stack([self.obs_lose[i] for i in pick], dim=0).to(dev)
            va = torch.stack([self.obs_win[i] for i in va_idx[-160:]], dim=0).to(dev) if va_idx else None
            vb = torch.stack([self.obs_lose[i] for i in va_idx[-160:]], dim=0).to(dev) if va_idx else None
            return wa, wb, va, vb


@torch.no_grad()
def build_goal_bank(agent, replay, M=64):
    agent.eval()
    dev = replay.dev
    s = replay.sub_stride
    n_eps = replay.count

    valid_es, valid_ss = np.nonzero(replay.valid_sub[:n_eps])
    keep = valid_ss >= 2
    valid_es, valid_ss = valid_es[keep], valid_ss[keep]
    if len(valid_es) < 8:
        valid_es, valid_ss = np.nonzero(np.ones((n_eps, replay.n_sub), dtype=bool))

    rng = np.random.default_rng(int(n_eps * 97 + replay.ep_round[:n_eps].max()))
    if len(valid_es) > 3500:
        pin_m = replay.pinned[valid_es]
        p_idx, o_idx = np.flatnonzero(pin_m), np.flatnonzero(~pin_m)
        if len(p_idx) > 2000:
            p_idx = rng.choice(p_idx, 2000, replace=False)
        if len(o_idx) > 1500:
            o_idx = rng.choice(o_idx, 1500, replace=False)
        sel = np.concatenate([p_idx, o_idx])
        valid_es, valid_ss = valid_es[sel], valid_ss[sel]

    es_t = torch.as_tensor(valid_es, device=dev, dtype=torch.long)
    ts_t = torch.as_tensor(valid_ss * s, device=dev, dtype=torch.long)

    s_list, u_list, utot_list = [], [], []
    for i in range(0, len(es_t), 256):
        st = agent.encode(replay.obs[es_t[i:i + 256], ts_t[i:i + 256]])
        s_list.append(st)
        u_list.append(agent.metric.embed(st))
        utot_list.append(agent.total_desirability(st)[0])
    s_pool = torch.cat(s_list, dim=0)
    u_pool = torch.cat(u_list, dim=0)
    utot_pool = torch.cat(utot_list, dim=0).cpu().numpy()

    order = np.argsort(utot_pool)[::-1].copy()
    # Scale diversity radius to the learned IQE diameter so the 64-slot bank spans 64 genuinely distinct places!
    samp_k = min(256, len(u_pool))
    u_s = u_pool[torch.as_tensor(order[:samp_k], device=dev, dtype=torch.long)]
    d_est = agent.metric.dist_from_embed(u_s, u_s[torch.randperm(samp_k, device=dev)])
    d_scale = float(torch.quantile(d_est, 0.90)) if samp_k >= 4 else 40.0
    min_d_top = max(10.0, 0.10 * d_scale)
    min_d_mid = max(14.0, 0.14 * d_scale)
    picked, picked_u = [], []
    ep_counts = {}

    def try_pick(idx, min_d=10.0, max_per_ep=99):
        ep = int(valid_es[idx])
        if ep_counts.get(ep, 0) >= max_per_ep:
            return False
        ui = u_pool[idx]
        if picked_u:
            pu = torch.stack(picked_u, dim=0)
            df = agent.metric.dist_from_embed(ui.unsqueeze(0).expand(len(pu), -1), pu)
            db = agent.metric.dist_from_embed(pu, ui.unsqueeze(0).expand(len(pu), -1))
            if float(torch.minimum(df, db).min()) < min_d:
                return False
        picked.append(int(idx))
        picked_u.append(ui)
        ep_counts[ep] = ep_counts.get(ep, 0) + 1
        return True

    for idx in order:
        if len(picked) >= M // 2:
            break
        try_pick(idx, min_d=min_d_top, max_per_ep=3)

    q_indices = order[np.linspace(0, len(order) - 1, min(len(order), 600)).astype(int)]
    for idx in q_indices:
        if len(picked) >= M:
            break
        try_pick(idx, min_d=min_d_mid, max_per_ep=6)

    for idx in order:
        if len(picked) >= M:
            break
        if int(idx) not in picked:
            picked.append(int(idx))
            picked_u.append(u_pool[idx])

    p_idx = np.asarray(picked, dtype=np.int64)
    p_idx = p_idx[np.argsort(utot_pool[p_idx])[::-1]]
    return {
        "es": valid_es[p_idx],
        "ss": valid_ss[p_idx],
        "ts": valid_ss[p_idx] * s,
        "s": s_pool[p_idx],
        "u_iqe": u_pool[p_idx],
        "u_tot": torch.as_tensor(utot_pool[p_idx], device=dev, dtype=torch.float32),
    }


def submit_s2_pairs_async(executor, pref_buf, replay, bank, round_idx, port=8792, n_pairs=64):
    M = len(bank["es"])
    if M < 4:
        return None
    rng = np.random.default_rng(5000 + round_idx)
    pairs_idx, seen = [], set()
    new_locs = np.flatnonzero(replay.ep_round[bank["es"]] == round_idx)
    top_k = min(16, M)

    def _add(ia, ib):
        if ia != ib and (ia, ib) not in seen and (ib, ia) not in seen:
            seen.add((ia, ib))
            pairs_idx.append((int(ia), int(ib)))

    # 1. Active frontier tournament: every Top-16 candidate verified head-to-head
    for i in range(top_k):
        _add(i, int(rng.integers(0, top_k)))
        if len(pairs_idx) < n_pairs // 3:
            _add(i, int(rng.integers(top_k, M)) if M > top_k else int(rng.integers(0, M)))

    # 2. Newest-round discoveries judged directly against the Top-24 frontier
    n_new_target = min(len(pairs_idx) + n_pairs // 3, n_pairs)
    for _ in range(n_pairs * 2):
        if len(pairs_idx) >= n_new_target or len(new_locs) == 0:
            break
        _add(int(rng.choice(new_locs)), int(rng.integers(0, min(24, M))))

    # 3. Stratified global calibration across all progression stages
    for _ in range(n_pairs * 3):
        if len(pairs_idx) >= n_pairs:
            break
        ia = int(rng.integers(0, min(24, M))) if rng.random() < 0.65 else int(rng.integers(0, M))
        ib = int(rng.integers(0, M))
        _add(ia, ib)

    payload, obs_pairs = [], []
    for ia, ib in pairs_idx:
        ea, sa, ta = int(bank["es"][ia]), int(bank["ss"][ia]), int(bank["ts"][ia])
        eb, sb, tb = int(bank["es"][ib]), int(bank["ss"][ib]), int(bank["ts"][ib])
        payload.append({
            "a_b64": encode_jpg_b64(replay.rgb_sub[ea, sa]),
            "b_b64": encode_jpg_b64(replay.rgb_sub[eb, sb]),
            "meta_a": replay.meta_sub[ea][sa],
            "meta_b": replay.meta_sub[eb][sb],
        })
        obs_pairs.append((replay.obs[ea, ta].detach().cpu(), replay.obs[eb, tb].detach().cpu()))

    def _job():
        try:
            res = post_s2("judge_pairs", {"game": "sm64", "pairs": payload}, port=port)
            added = 0
            for (oa, ob), r in zip(obs_pairs, res["results"]):
                if r["verdict"] == 1:
                    pref_buf.add(oa, ob)
                    added += 1
                elif r["verdict"] == -1:
                    pref_buf.add(ob, oa)
                    added += 1
            sample = next((r["why"] for r in res["results"] if r["verdict"] != 0), res["results"][0]["why"] if res["results"] else "")
            return {"sent": len(payload), "ok": added, "dt_s": res["dt_s"], "why": sample}
        except Exception as exc:
            return {"error": str(exc), "ok": 0}

    return executor.submit(_job)


def summarize_telemetry(pos, level, mario_act, stars):
    in_water = (mario_act & ACT_FLAG_SWIMMING) != 0
    on_grounds = level == 16
    bridge = (on_grounds & (np.abs(pos[:, :, 0]) < 650.0) & (pos[:, :, 2] < 1800.0) & (pos[:, :, 1] > 150.0)) | (level != 16)
    carpet = (on_grounds & (np.abs(pos[:, :, 0]) < 650.0) & (pos[:, :, 2] < -700.0) & (pos[:, :, 1] > 700.0)) | (level != 16)
    castle = level == 6
    paint_room = castle & (pos[:, :, 0] < -1100.0)
    bob = level == 9
    positioned_bob = bob & (mario_act != 0) & ((mario_act & 0x800) == 0)
    max_y_bob = float(pos[positioned_bob, 1].max()) if positioned_bob.any() else 0.0
    abv_1600 = int((positioned_bob & (pos[:, :, 1] >= 1600.0)).any(axis=1).sum())
    abv_2500 = int((positioned_bob & (pos[:, :, 1] >= 2500.0)).any(axis=1).sum())
    dist_king = np.linalg.norm(pos - KING_POS[None, None, :], axis=-1)
    min_dist_king = float(dist_king[positioned_bob].min()) if positioned_bob.any() else 99999.0
    summit = int((positioned_bob & (np.hypot(pos[:, :, 0] - KING_POS[0], pos[:, :, 2] - KING_POS[2]) < 1500.0) & (pos[:, :, 1] > 4000.0)).any(axis=1).sum())
    grabs = int((bob & np.isin(mario_act, HEAVY_ACTS)).any(axis=1).sum())
    star_bodies = int((stars.max(axis=1) > stars[:, 0]).sum())
    return {
        "n": int(pos.shape[0]),
        "bridge": int(bridge.any(axis=1).sum()),
        "carpet": int(carpet.any(axis=1).sum()),
        "castle_L6": int(castle.any(axis=1).sum()),
        "paint": int(paint_room.any(axis=1).sum()),
        "bob_L9": int(bob.any(axis=1).sum()),
        "abv1600": abv_1600,
        "abv2500": abv_2500,
        "summit": summit,
        "king_grabs": grabs,
        "stars": star_bodies,
        "max_y_bob": round(max_y_bob, 0),
        "min_d_king": round(min_dist_king, 0),
        "water": round(float(in_water.mean()), 3),
    }


def train_updates(agent, opts, replay, pref_buf, bank, qrl_steps, val_steps, pol_steps, auto_steps, batch_size=256):
    opt_qrl, opt_val, opt_pol, opt_auto = opts
    dev = replay.dev
    T = replay.T
    pinned_idx = torch.as_tensor(np.flatnonzero(replay.pinned[: replay.count]), device=dev, dtype=torch.long)

    def sample_eps(n):
        if len(pinned_idx) >= 2:
            half = n // 2
            return torch.cat([
                torch.randint(0, replay.count, (half,), device=dev),
                pinned_idx[torch.randint(0, len(pinned_idx), (n - half,), device=dev)],
            ])
        return torch.randint(0, replay.count, (n,), device=dev)

    agent.train()
    last_q, last_v, last_g, last_a = {}, {}, {}, {}

    for _ in range(qrl_steps):
        e = sample_eps(batch_size)
        t = torch.randint(0, T - 9, (batch_size,), device=dev)
        primal, _, last_q = agent.qrl_loss(replay.obs[e, t], replay.obs[e, t + 1], replay.obs[e, t + 4], replay.obs[e, t + 8])
        opt_qrl.zero_grad(set_to_none=True)
        primal.backward()
        torch.nn.utils.clip_grad_norm_(list(agent.encoder.parameters()) + list(agent.metric.parameters()), 5.0)
        opt_qrl.step()
        # Direct non-momentum dual update (no Adam stale second-moment avalanche!)
        with torch.no_grad():
            agent.log_lam.add_(0.04 * (last_q["viol"] - agent.eps_viol)).clamp_(0.0, 4.2)

    n_pref = len(pref_buf)
    s2_blend = min(1.0, n_pref / 120.0)
    val_bt_acc = 0.0
    for _ in range(val_steps):
        e = sample_eps(batch_size)
        t = torch.randint(0, T - 2, (batch_size,), device=dev)
        pa, pb, _, _ = pref_buf.sample_train_and_val(128, dev)
        v_loss, last_v = agent.value_loss(
            replay.obs[e, t], replay.obs[e, t + 1], replay.aff_prior[e, t], replay.ret_real[e, t],
            pair_a=pa, pair_b=pb, s2_blend=s2_blend,
        )
        opt_val.zero_grad(set_to_none=True)
        v_loss.backward()
        torch.nn.utils.clip_grad_norm_(agent.val_net.parameters(), 5.0)
        opt_val.step()
    if n_pref >= 15:
        _, _, va, vb = pref_buf.sample_train_and_val(128, dev)
        if va is not None and len(va) >= 3:
            agent.val_net.eval()
            with torch.no_grad():
                ua, _ = agent.val_net(agent.encode(va))
                ub, _ = agent.val_net(agent.encode(vb))
                val_bt_acc = float((ua > ub).float().mean())
            agent.val_net.train()
    last_v["heldout_bt_acc"] = round(val_bt_acc, 3)
    last_v["n_pref"] = n_pref

    bank_now = build_goal_bank(agent, replay, M=64)
    agent.train()

    for _ in range(pol_steps):
        e = sample_eps(batch_size)
        t = torch.randint(0, T - 17, (batch_size,), device=dev)
        half = batch_size // 2
        dt_l = torch.randint(4, 21, (half,), device=dev)
        e_wl = torch.cat([e[:half], sample_eps(batch_size - half)])
        t_wl = torch.cat([(t[:half] + dt_l).clamp_max(T - 1), torch.randint(0, T, (batch_size - half,), device=dev)])
        dt_h = torch.randint(16, 481, (half,), device=dev)
        e_gh = torch.cat([e[:half], sample_eps(batch_size - half)])
        t_gh = torch.cat([(t[:half] + dt_h).clamp_max(T - 1), torch.randint(0, T, (batch_size - half,), device=dev)])

        g_loss, last_g = agent.goal_policy_loss(
            replay.obs[e, t], replay.obs[e, t + 4], replay.obs[e, t + 16],
            replay.obs[e_wl, t_wl], replay.obs[e_gh, t_gh],
            replay.acts[e, t, 0], replay.acts[e, t, 1:],
        )
        opt_pol.zero_grad(set_to_none=True)
        g_loss.backward()
        torch.nn.utils.clip_grad_norm_(list(agent.pi_h.parameters()) + list(agent.pi_l.parameters()), 5.0)
        opt_pol.step()

    seq_len, seq_b = 72, 32
    offs = torch.arange(seq_len, device=dev)
    for _ in range(auto_steps):
        e = sample_eps(seq_b)
        t0 = torch.randint(0, T - seq_len, (seq_b,), device=dev)
        t_idx = t0[:, None] + offs[None, :]
        e_idx = e[:, None].expand(-1, seq_len)
        a_loss, last_a = agent.auto_policy_loss(
            replay.obs[e_idx, t_idx], replay.acts[e_idx, t_idx, 0], replay.acts[e_idx, t_idx, 1:],
            replay.r_real[e_idx, t_idx], bank_now["u_iqe"], bank_now["u_tot"],
        )
        opt_auto.zero_grad(set_to_none=True)
        a_loss.backward()
        torch.nn.utils.clip_grad_norm_(agent.pi_auto.parameters(), 5.0)
        opt_auto.step()

    return bank_now, last_q, last_v, last_g, last_a


@torch.no_grad()
def rollout_sm64(
    agent,
    eye,
    hud,
    mode,  # "boot", "online", "frozen_smooth", "frozen_det", "frozen_goal"
    goal_bank,
    out_dir,
    tag,
    seed,
    n_bodies=24,
    n_ticks=1200,
    sm64_gpus=(1,),
    s2_port=8792,
    n_s2_explorers=6,
    s2_period=20,
    keep_sims=False,
):
    dev = eye.dev
    eye.n = n_bodies
    eye.prev_d = torch.zeros(n_bodies, 14, 14, device=dev, dtype=torch.float32)
    eye.has_prev = torch.zeros(n_bodies, dtype=torch.bool, device=dev)
    eye.ring = torch.zeros(n_bodies, eye.T, 3, eye.vjepa_hw, eye.vjepa_hw, device=dev, dtype=torch.bfloat16)
    eye.refill = torch.ones(n_bodies, dtype=torch.bool, device=dev)
    eye.graph = None

    sim_dir = out_dir / "sims" / (tag if keep_sims else "active_roll")
    if not keep_sims and sim_dir.exists():
        # Fresh 0-star saves each training episode after preserving any earned star save
        for sf in sim_dir.glob("sim*/sm64_save_file.bin"):
            sf.unlink(missing_ok=True)
    fleet = ShardedFleet(
        n_bodies, sim_dir, seed, shards=min(6, n_bodies), framebuffer=(320, 240), gpus=sm64_gpus, prefix=(15, 25), buttons=BUTTONS
    )
    rng = np.random.default_rng(seed)
    stick_xy = np.zeros((n_bodies, 2), dtype=np.float64)
    btn_state = np.zeros((n_bodies, len(BUTTONS)), dtype=np.int64)

    frames = np.empty((n_bodies, n_ticks, 240, 320, 3), dtype=np.uint8)
    acts = np.empty((n_bodies, n_ticks, 1 + len(BUTTONS)), dtype=np.int32)
    pos = np.empty((n_bodies, n_ticks, 3), dtype=np.float32)
    level = np.empty((n_bodies, n_ticks), dtype=np.int16)
    mario_act = np.empty((n_bodies, n_ticks), dtype=np.uint32)
    stars = np.empty((n_bodies, n_ticks), dtype=np.int16)
    obs_out = torch.empty((n_bodies, n_ticks, OBS_FLAT), dtype=torch.float16, device=dev)
    aff_p_out = torch.empty((n_bodies, n_ticks), dtype=torch.float32, device=dev)
    haz_out = np.empty((n_bodies, n_ticks), dtype=np.float32)

    agent.eval()
    gumbel_a = CorrelatedGumbel(n_bodies, agent.n_stick, rho=0.80, device=dev)
    gumbel_g = CorrelatedGumbel(n_bodies, agent.n_stick, rho=0.80, device=dev)
    h_gru = None
    lats = []

    # Online split: [0..n_auto-1] pi_auto, [n_auto..n_bodies-n_s2-1] frontier_s2 (125Hz HQGC -> S2 at frontier), [last n_s2] pure S2
    is_front_body = np.zeros(n_bodies, dtype=bool)
    is_pure_s2 = np.zeros(n_bodies, dtype=bool)
    s2_active = np.zeros(n_bodies, dtype=bool)
    s_goals = None
    u_front_thr = 1e9

    if mode == "frozen_goal" and goal_bank is not None:
        s_goals = goal_bank["s"][0:1].expand(n_bodies, -1)
    elif mode == "online" and goal_bank is not None:
        n_s2 = min(int(n_s2_explorers), n_bodies // 3)
        n_rem = n_bodies - n_s2
        n_auto = max(1, n_rem // 2)
        is_front_body[n_auto : n_bodies - n_s2] = True
        if n_s2 > 0:
            is_pure_s2[n_bodies - n_s2 :] = True
        M = len(goal_bank["u_tot"])
        top_k = min(8, M)
        u_top = goal_bank["u_tot"][:top_k]
        probs = torch.softmax((u_top - u_top.max()) * 1.5, dim=0).cpu().numpy()
        picks = rng.choice(top_k, size=n_bodies, p=probs)
        s_goals = goal_bank["s"][torch.as_tensor(picks, device=dev, dtype=torch.long)]
        u_front_thr = float(torch.quantile(goal_bank["u_tot"], 0.85))
    elif mode in ("boot", "online") and n_s2_explorers > 0:
        is_pure_s2[n_bodies - min(int(n_s2_explorers), n_bodies // 3) :] = True

    s2_cmd = [{"dir": "F", "btn": "none"} for _ in range(n_bodies)]
    s2_hist = [[] for _ in range(n_bodies)]
    prev_s2_crop = [None for _ in range(n_bodies)]
    s2_ticks_front = 0

    eye.reset()
    try:
        cur_frames = fleet.initial_frames()
        cur_tel = fleet.telem()
        for t in range(n_ticks):
            frames[:, t] = cur_frames
            pos[:, t, 0] = cur_tel["x"]
            pos[:, t, 1] = cur_tel["y"]
            pos[:, t, 2] = cur_tel["z"]
            level[:, t] = cur_tel["level"]
            mario_act[:, t] = cur_tel["action"]
            stars[:, t] = cur_tel["stars"]

            t0 = time.perf_counter()
            geo, aff, vis, mot, vj_last, _ = eye.step(cur_frames, new=None, return_vj=True)
            obs_t = pack_tristream(geo, aff, vis, mot, vj_last)
            aff_p, haz_pk = universal_aff_prior(aff)
            obs_out[:, t].copy_(obs_t)
            aff_p_out[:, t].copy_(aff_p)
            haz_np = haz_pk.cpu().numpy()
            haz_out[:, t] = haz_np

            if mode == "boot":
                a_np, stick_xy, btn_state = ou_step(rng, stick_xy, btn_state)
            else:
                s_t = agent.encode(obs_t)
                if mode == "frozen_det":
                    st, bt, h_gru = agent.act_auto(s_t, h_gru, deterministic=True)
                elif mode == "frozen_smooth":
                    st, bt, h_gru = agent.act_auto(s_t, h_gru, temp=0.55, gumbel=gumbel_a, deterministic=False)
                elif mode == "frozen_goal":
                    st, bt, _ = agent.act_goal(s_t, s_goals, temp=0.55, gumbel=gumbel_g, deterministic=False)
                elif s_goals is None:
                    st, bt, h_gru = agent.act_auto(s_t, h_gru, temp=0.65, gumbel=gumbel_a, deterministic=False)
                else:
                    st_a, bt_a, h_gru = agent.act_auto(s_t, h_gru, temp=0.65, gumbel=gumbel_a, deterministic=False)
                    st_g, bt_g, d_g = agent.act_goal(s_t, s_goals, temp=0.65, gumbel=gumbel_g, deterministic=False)
                    u_now = agent.total_desirability(s_t)[0].cpu().numpy()
                    d_np = d_g.cpu().numpy()
                    # Half of frontier bodies transit via pi_goal, half via pi_auto (whichever reaches frontier faster!)
                    front_ids = np.flatnonzero(is_front_body)
                    use_goal = np.zeros(n_bodies, dtype=bool)
                    use_goal[front_ids[: len(front_ids) // 2]] = True
                    gm = torch.as_tensor(use_goal, device=dev)
                    st = torch.where(gm, st_g, st_a)
                    bt = torch.where(gm[:, None], bt_g, bt_a)

                    # Bidirectional frontier handoff: hand off to S2 AT frontier, back to 125Hz HQGC if dropped far behind!
                    enter_s2 = is_front_body & ((d_np < 14.0) | (u_now >= u_front_thr))
                    exit_s2 = is_front_body & (u_now < (u_front_thr - 1.5)) & (d_np > 24.0)
                    s2_active = (s2_active | enter_s2) & (~exit_s2)
                    s2_ticks_front += int(s2_active.sum())

                torch.cuda.synchronize(dev)
                lats.append((time.perf_counter() - t0) * 1000.0)

                a_np = np.zeros((n_bodies, 1 + len(BUTTONS)), dtype=np.int32)
                a_np[:, 0] = st.cpu().numpy()
                a_np[:, 1:] = bt.cpu().numpy()

            # Slow System-2 exploration (STRICTLY training-only, NEVER cloned by BC, 0 at frozen test!)
            cur_s2_mask = is_pure_s2 | (is_front_body & s2_active)
            cur_s2_idx = np.flatnonzero(cur_s2_mask)
            if len(cur_s2_idx) > 0 and mode in ("boot", "online"):
                if t % s2_period == 0:
                    metas = hud.quick_meta(cur_frames[cur_s2_idx], haz_np[cur_s2_idx])
                    items = []
                    for k, bi in enumerate(cur_s2_idx):
                        crop = cur_frames[bi, 48:216:4, 40:280:4].astype(np.float32)
                        mot_tag = "MOVING"
                        if prev_s2_crop[bi] is not None and "dialog=yes" not in metas[k]:
                            mad = float(np.abs(crop - prev_s2_crop[bi]).mean())
                            if mad < 8.0:
                                mot_tag = "STUCK_AGAINST_WALL"
                        prev_s2_crop[bi] = crop
                        items.append({
                            "img_b64": encode_jpg_b64(cur_frames[bi]),
                            "meta": f"{metas[k]}, motion={mot_tag}",
                            "hist": ", ".join(s2_hist[bi][-3:]) if s2_hist[bi] else "none",
                        })
                    try:
                        res = post_s2("guide_explore", {"game": "sm64", "items": items}, port=s2_port)
                        for bi, mv in zip(cur_s2_idx, res["moves"]):
                            s2_cmd[bi] = mv
                            s2_hist[bi].append(f"{mv['dir']}+{mv['btn']}")
                    except Exception:
                        pass
                phase = t % s2_period
                for bi in cur_s2_idx:
                    mv = s2_cmd[bi]
                    a_np[bi, :] = 0
                    a_np[bi, 0] = DIR_TO_CELL.get(mv["dir"], 22)
                    bname = mv["btn"]
                    bcol = BTN_TO_COL.get(bname)
                    if bcol is not None:
                        if bname == "A" and phase in (0, 1):
                            a_np[bi, bcol] = 1
                        elif bname == "B" and phase in (0, 1):
                            a_np[bi, bcol] = 1
                        elif bname == "Z" and phase in (0, 1, 2):
                            a_np[bi, bcol] = 1
                        elif bname in ("C_L", "C_R") and phase in (0, 1, 2):
                            a_np[bi, bcol] = 1

            acts[:, t] = a_np
            cur_frames = fleet.step(a_np)
            cur_tel = fleet.telem()
    finally:
        fleet.close()

    # Preserve any earned star save file immediately!
    if (stars.max(axis=1) > stars[:, 0]).any():
        earn_dir = out_dir / "earned_saves"
        earn_dir.mkdir(exist_ok=True)
        for bi in np.flatnonzero(stars.max(axis=1) > stars[:, 0]):
            src = sim_dir / f"sim{bi}" / "sm64_save_file.bin"
            if src.is_file():
                shutil.copy2(src, earn_dir / f"{tag}_b{bi}_sm64_save_file.bin")

    telem = summarize_telemetry(pos, level, mario_act, stars)
    telem["still"] = round(float((acts[:, :, 0] == 12).mean()), 3)
    telem["sw"] = round(float((acts[:, 1:, 0] != acts[:, :-1, 0]).mean()), 3)
    telem["btn_A"] = round(float(acts[:, :, 1].mean()), 3)
    telem["btn_B"] = round(float(acts[:, :, 2].mean()), 3)
    if lats:
        telem["lat_p50_ms"] = round(float(np.median(lats)), 2)
    if mode == "online" and goal_bank is not None:
        is_auto = ~(is_front_body | is_pure_s2)
        grp = {}
        for gname, mask in (("auto", is_auto), ("front", is_front_body), ("s2", is_pure_s2)):
            if mask.any():
                gt = summarize_telemetry(pos[mask], level[mask], mario_act[mask], stars[mask])
                grp[gname] = {k: gt[k] for k in ("n", "bridge", "carpet", "castle_L6", "paint", "bob_L9", "max_y_bob", "summit", "stars", "water")}
        grp["front_s2_share"] = round(s2_ticks_front / max(int(is_front_body.sum()) * n_ticks, 1), 3)
        telem["grp"] = grp
    return obs_out, acts, aff_p_out, haz_out, frames, telem


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/lab/tristream_hqgc_v3")
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--bodies", type=int, default=24)
    ap.add_argument("--ticks", type=int, default=1200)
    ap.add_argument("--max-eps", type=int, default=256)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--eval-bodies", type=int, default=16)
    ap.add_argument("--eval-ticks", type=int, default=1200)
    ap.add_argument("--s2-explorers", type=int, default=6)
    ap.add_argument("--s2-period", type=int, default=12)
    ap.add_argument("--s2-pairs", type=int, default=64)
    ap.add_argument("--port", type=int, default=8792)
    ap.add_argument("--seed", type=int, default=40000)
    ap.add_argument("--resume", default="")
    args = ap.parse_args()

    t_start = time.perf_counter()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda:0")
    sm64_gpus = (1,)

    s2_proc, s2_fp = start_s2_server(port=args.port, gpu="2", log_path=out_dir / "s2_server.log")
    executor = ThreadPoolExecutor(max_workers=1)
    try:
        eye = TriStreamEye(dev, n_streams=args.bodies, graph=False)
        hud = PixelHudSensor(dev)
        agent = TriStreamHQGC(n_btn=len(BUTTONS)).to(dev)
        pref_buf = PreferenceBuffer(cap=8000)
        if args.resume:
            ckpt = torch.load(args.resume, map_location=dev, weights_only=False)
            agent.load_state_dict(ckpt["agent"] if "agent" in ckpt else ckpt)
            print(f"[Resume] Loaded weights from {args.resume}", flush=True)
            pb_path = Path(args.resume).parent / "pref_buf.pt"
            if pb_path.is_file():
                pb = torch.load(pb_path, map_location="cpu", weights_only=False)
                pref_buf.obs_win = list(pb["win"])[-pref_buf.cap :]
                pref_buf.obs_lose = list(pb["lose"])[-pref_buf.cap :]
                print(f"[Resume] Loaded {len(pref_buf)} S2 preference pairs from {pb_path}", flush=True)

        opt_qrl = torch.optim.AdamW(list(agent.encoder.parameters()) + list(agent.metric.parameters()), lr=3e-4, weight_decay=1e-4)
        opt_val = torch.optim.AdamW(agent.val_net.parameters(), lr=3e-4, weight_decay=1e-3)
        opt_pol = torch.optim.AdamW(list(agent.pi_h.parameters()) + list(agent.pi_l.parameters()), lr=3e-4, weight_decay=1e-4)
        opt_auto = torch.optim.AdamW(agent.pi_auto.parameters(), lr=3e-4, weight_decay=1e-4)
        opts = (opt_qrl, opt_val, opt_pol, opt_auto)

        replay = UnifiedReplay(max_eps=args.max_eps, T=args.ticks, n_btn=len(BUTTONS), dev=dev, sub_stride=8)

        history, frozen_log = [], []
        s2_future = None

        boot_mode = "boot" if not args.resume else "online"
        obs0, a0, aff0, haz0, f0, t0 = rollout_sm64(
            agent, eye, hud, boot_mode, None, out_dir, "r0_boot", seed=args.seed,
            n_bodies=args.bodies, n_ticks=args.ticks, sm64_gpus=sm64_gpus,
            s2_port=args.port, n_s2_explorers=args.s2_explorers, s2_period=args.s2_period,
        )
        r0_rew, ret0, meta0, val0, hud0 = hud.process_episode_batch(f0, haz0)
        replay.add_batch(obs0, a0, aff0, r0_rew, ret0, f0, meta0, val0, round_idx=0)
        bank = build_goal_bank(agent, replay, M=64)
        bank, q0, v0, g0, au0 = train_updates(agent, opts, replay, pref_buf, bank, qrl_steps=1600, val_steps=400, pol_steps=1000, auto_steps=500)
        replay.refresh_pins(agent)
        s2_future = submit_s2_pairs_async(executor, pref_buf, replay, bank, round_idx=0, port=args.port, n_pairs=args.s2_pairs)
        print(f"[Round  0 BOOT] {t0} | {hud0} | q={q0} | auto={au0} | t={time.perf_counter()-t_start:.0f}s", flush=True)
        history.append({"round": 0, "telem": t0, "hud": hud0, "qrl": q0, "val": v0, "goal_pol": g0, "auto_pol": au0})
        r0_state = copy.deepcopy(agent.state_dict())

        # Round-0 Frozen Baseline (ZERO LLM!)
        _, _, _, _, f_fr0, sum_fr0 = rollout_sm64(
            agent, eye, hud, "frozen_smooth", None, out_dir, "frozen_r0", seed=990000,
            n_bodies=args.eval_bodies, n_ticks=args.eval_ticks, sm64_gpus=sm64_gpus, keep_sims=True,
        )
        print(f"[FROZEN R0 BASELINE (0 LLM)] {sum_fr0}", flush=True)
        frozen_log.append({"round": 0, "mode": "frozen_smooth", "telem": sum_fr0})

        for r in range(1, args.rounds + 1):
            s2_stat = s2_future.result() if s2_future is not None else {}

            obs_r, a_r, aff_r, haz_r, f_r, t_r = rollout_sm64(
                agent, eye, hud, "online", bank, out_dir, f"r{r:03d}_roll", seed=args.seed + r * 1000,
                n_bodies=args.bodies, n_ticks=args.ticks, sm64_gpus=sm64_gpus,
                s2_port=args.port, n_s2_explorers=args.s2_explorers, s2_period=args.s2_period,
            )
            r_rew, ret_r, meta_r, val_r, hud_r = hud.process_episode_batch(f_r, haz_r)
            replay.add_batch(obs_r, a_r, aff_r, r_rew, ret_r, f_r, meta_r, val_r, round_idx=r)

            bank_for_s2 = build_goal_bank(agent, replay, M=64)
            s2_future = submit_s2_pairs_async(executor, pref_buf, replay, bank_for_s2, round_idx=r, port=args.port, n_pairs=args.s2_pairs)

            bank, qr, vr, gr, aur = train_updates(
                agent, opts, replay, pref_buf, bank_for_s2, qrl_steps=600, val_steps=250, pol_steps=600, auto_steps=500
            )
            replay.refresh_pins(agent)

            grp_s = ""
            if "grp" in t_r:
                g = t_r["grp"]
                grp_s = " | ".join(
                    f"{k}(br={g[k]['bridge']},ca={g[k]['carpet']},L6={g[k]['castle_L6']},pa={g[k]['paint']},L9={g[k]['bob_L9']},y={int(g[k]['max_y_bob'])},st={g[k]['stars']},w={g[k]['water']})"
                    for k in ("auto", "front", "s2") if k in g
                ) + f" | f_s2={g.get('front_s2_share', 0):.2f}"
            t_r_main = {k: v for k, v in t_r.items() if k != "grp"}
            print(
                f"[Round {r:3d}] {t_r_main} | {hud_r} | S2={s2_stat}\n"
                f"           grp: {grp_s}\n"
                f"           q={{d1:{qr['d1']:.2f}, dr:{qr['d_rand']:.1f}, v:{qr['viol']:.3f}, lam:{qr['lam']:.1f}}} "
                f"val={{bt:{vr['heldout_bt_acc']}, n:{vr['n_pref']}, u:{vr['u_mean']:.2f}±{vr['u_std']:.2f}}} "
                f"auto={{ent:{aur['ent_st']:.2f}, acc:{aur['acc']:.3f}}} t={time.perf_counter()-t_start:.0f}s",
                flush=True,
            )
            history.append({"round": r, "telem": t_r, "hud": hud_r, "s2": s2_stat, "qrl": qr, "val": vr, "goal_pol": gr, "auto_pol": aur})

            if r % args.eval_every == 0 or r == args.rounds:
                top_goal = bank["s"][0].detach().cpu()
                torch.save({"round": r, "agent": agent.state_dict(), "r0": r0_state, "top_goal": top_goal}, out_dir / f"ckpt_r{r:03d}.pt")
                torch.save({"round": r, "agent": agent.state_dict(), "r0": r0_state, "top_goal": top_goal}, out_dir / "latest.pt")
                with pref_buf.lock:
                    torch.save({"win": list(pref_buf.obs_win), "lose": list(pref_buf.obs_lose)}, out_dir / "pref_buf.pt")

                _, _, _, _, f_frs, sum_frs = rollout_sm64(
                    agent, eye, hud, "frozen_smooth", None, out_dir, f"frozen_r{r:03d}_smooth", seed=990000,
                    n_bodies=args.eval_bodies, n_ticks=args.eval_ticks, sm64_gpus=sm64_gpus, keep_sims=True,
                )
                _, _, _, _, f_frg, sum_frg = rollout_sm64(
                    agent, eye, hud, "frozen_goal", bank, out_dir, f"frozen_r{r:03d}_goal", seed=990000,
                    n_bodies=args.eval_bodies, n_ticks=args.eval_ticks, sm64_gpus=sm64_gpus, keep_sims=True,
                )
                print(f"[FROZEN R{r:03d} AUTO   (0 LLM)] {sum_frs}", flush=True)
                print(f"[FROZEN R{r:03d} GOAL   (0 LLM)] {sum_frg}", flush=True)
                frozen_log.append({"round": r, "mode": "frozen_auto", "telem": sum_frs})
                frozen_log.append({"round": r, "mode": "frozen_goal", "telem": sum_frg})

                t_strip = np.linspace(0, args.eval_ticks - 1, 8).astype(int)
                save_contact_sheet(
                    [[f_frs[b, tt] for tt in t_strip] for b in range(min(6, args.eval_bodies))],
                    [f"R{r} auto b{b}" for b in range(min(6, args.eval_bodies))],
                    out_dir / f"frozen_r{r:03d}_auto.png",
                )
                save_contact_sheet(
                    [[f_frg[b, tt] for tt in t_strip] for b in range(min(6, args.eval_bodies))],
                    [f"R{r} goal b{b}" for b in range(min(6, args.eval_bodies))],
                    out_dir / f"frozen_r{r:03d}_goal.png",
                )
                top8 = [replay.rgb_sub[int(bank["es"][i]), int(bank["ss"][i])] for i in range(min(8, len(bank["es"])))]
                low4 = [replay.rgb_sub[int(bank["es"][-1 - i]), int(bank["ss"][-1 - i])] for i in range(min(4, len(bank["es"])))]
                save_contact_sheet(
                    [top8[:4], top8[4:8], low4],
                    [f"R{r} Top U 1-4", f"R{r} Top U 5-8", f"R{r} Low U 1-4"],
                    out_dir / f"value_bank_r{r:03d}.png",
                )
                top_eps = np.argsort(replay.ep_score[: replay.count])[::-1][:4].copy()
                sub_strip = np.linspace(0, replay.n_sub - 1, 8).astype(int)
                save_contact_sheet(
                    [[replay.rgb_sub[int(e), int(ss)] for ss in sub_strip] for e in top_eps],
                    [f"R{r} TopEp {i+1} (r{int(replay.ep_round[e])})" for i, e in enumerate(top_eps)],
                    out_dir / f"top_episodes_r{r:03d}.png",
                )

                (out_dir / "report.json").write_text(json.dumps({
                    "wall_s": round(time.perf_counter() - t_start, 1),
                    "args": vars(args),
                    "history": history,
                    "frozen": frozen_log,
                }, indent=2))

        if s2_future is not None:
            s2_future.result()

    finally:
        executor.shutdown(wait=False)
        s2_proc.terminate()
        try:
            s2_proc.wait(timeout=15)
        except Exception:
            s2_proc.kill()
        if hasattr(s2_fp, "close"):
            s2_fp.close()

    print(f"\n[DONE] Total wall-clock: {time.perf_counter()-t_start:.1f}s -> {out_dir / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
