import hashlib
import math
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from couch.adapter.base import CELLS, stick_dir
from couch.brain.tri_eye import GRID_H, GRID_W, TriEye

GOAL_DIM = 64
MEM_DIM = 128
MEM_RING = 30
MEM_BANK = 32
MEM_SLOTS = MEM_RING + MEM_BANK


def encode_goal_str(goal: str) -> np.ndarray:
    """Zero-latency deterministic 64-d signed n-gram embedding of any screen-read objective string.
    Empty string maps to exact zeros (for Mode A 0-VLM play or hub exploration).
    """
    vec = np.zeros(GOAL_DIM, dtype=np.float32)
    s = " ".join(str(goal or "").lower().strip().split())
    if not s:
        return vec
    tokens = s.split()
    feats = list(tokens)
    for w in tokens:
        if len(w) >= 3:
            for i in range(len(w) - 2):
                feats.append(w[i : i + 3])
    for i in range(len(tokens) - 1):
        feats.append(f"{tokens[i]}_{tokens[i+1]}")
    for f in feats:
        h = hashlib.blake2b(f.encode("utf-8"), digest_size=4).digest()
        v = int.from_bytes(h, "little")
        idx = v % GOAL_DIM
        sgn = 1.0 if ((v >> 6) & 1) else -1.0
        vec[idx] += sgn
    nrm = float(np.linalg.norm(vec))
    if nrm > 1e-6:
        vec /= nrm
    return vec

STILL = 12
UNIT = np.array([stick_dir(c)[:2] for c in range(CELLS)], dtype=np.float32)
RING = np.array([stick_dir(c)[2] for c in range(CELLS)], dtype=np.int64)
RING_SCALE = np.where(RING == 0, 0.0, np.where(RING == 1, 0.65, 1.0)).astype(np.float32)
INNER8 = np.flatnonzero(RING == 1)
INNER_UNIT = UNIT[INNER8]
OUTER32 = np.flatnonzero(RING == 2)
OUTER_UNIT = UNIT[OUTER32]
OPPOSITE_BUTTONS = (("C_LEFT", "C_RIGHT"), ("C_UP", "C_DOWN"), ("D_LEFT", "D_RIGHT"), ("D_UP", "D_DOWN"))


def v_to_cells(v_np: np.ndarray, R_np: np.ndarray) -> np.ndarray:
    """Map continuous 2D steering vector v in [-1, 1]^2 through calibrated polar Jacobian R to 41-cell stick."""
    u = np.asarray(v_np, dtype=np.float32) @ np.asarray(R_np, dtype=np.float32)
    norm = np.linalg.norm(u, axis=-1)
    outer_c = OUTER32[(u @ OUTER_UNIT.T).argmax(axis=-1)]
    inner_c = INNER8[(u @ INNER_UNIT.T).argmax(axis=-1)]
    cells = np.where(norm < 0.14, STILL, np.where(norm < 0.52, inner_c, outer_c))
    return cells.astype(np.uint8)


def mix_gauss_log_prob(v: torch.Tensor, mu_v: torch.Tensor, log_std: torch.Tensor, eps: float = 0.08) -> torch.Tensor:
    """Exact log-density of (1 - eps) * N(mu_v, std^2 I) + eps * Uniform([-1, 1]^2)."""
    ls = log_std.clamp(-2.2, -1.0)
    std = ls.exp()
    var = std * std
    lp_g = -0.5 * (((v - mu_v) ** 2) / var + 2.0 * ls + np.log(2.0 * np.pi)).sum(dim=-1)
    if eps <= 0.0:
        return lp_g
    lp_u = torch.full_like(lp_g, float(np.log(eps / 4.0)))
    return torch.logaddexp(lp_g + float(np.log(1.0 - eps)), lp_u)


def ar1_gauss_log_prob(
    v_raw: torch.Tensor,
    mu_v: torch.Tensor,
    log_std: torch.Tensor,
    eps_prev: torch.Tensor,
    rho: float | torch.Tensor = 0.72,
    std_scale: float | torch.Tensor = 1.0,
) -> torch.Tensor:
    """Exact conditional Gaussian log-density of temporally-correlated AR(1) stick action:
    v_raw_t = mu_t + rho_t * eps_{t-1} + sqrt(1 - rho_t^2) * (std_t * std_scale_t) * z_t.
    Supports both scalar and per-(B, T, 1) heterogeneous multi-horizon exploration schedules,
    guaranteeing exact ratio == 1.0 at epoch 0 for coherent multi-second on-policy PPO.
    """
    ls_base = log_std.clamp(-2.1, -1.0)
    sc = torch.as_tensor(std_scale, device=v_raw.device, dtype=v_raw.dtype).clamp_min(1e-3)
    ls = ls_base + sc.log()
    std = ls.exp()
    rho_t = torch.as_tensor(rho, device=v_raw.device, dtype=v_raw.dtype).clamp(0.0, 0.995)
    innov = (1.0 - rho_t * rho_t).clamp_min(1e-6).sqrt()
    cond_mu = mu_v + rho_t * eps_prev
    cond_std = std * innov
    cond_ls = ls + innov.log()
    return -0.5 * (((v_raw - cond_mu) / cond_std) ** 2 + 2.0 * cond_ls + math.log(2.0 * math.pi)).sum(dim=-1)


def _make_xy_grid():
    xs = torch.linspace(-1.0 + 1.0 / GRID_W, 1.0 - 1.0 / GRID_W, GRID_W)
    ys = torch.linspace(-1.0 + 1.0 / GRID_H, 1.0 - 1.0 / GRID_H, GRID_H)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([xx, yy], dim=0)


def button_swap_indices(buttons: tuple[str, ...]) -> list[tuple[int, int]]:
    names = list(buttons)
    pairs = []
    for a, b in (("C_LEFT", "C_RIGHT"), ("D_LEFT", "D_RIGHT")):
        if a in names and b in names:
            pairs.append((names.index(a), names.index(b)))
    return pairs


def peak_soft_argmax(logits: torch.Tensor, xy_grid: torch.Tensor, radius: int = 2) -> torch.Tensor:
    """Compute soft-argmax in a local (2r+1)x(2r+1) window around the peak to prevent bimodal averaging."""
    b = logits.shape[0]
    w_map = F.softmax(logits, dim=-1).view(b, GRID_H, GRID_W)
    peak_idx = logits.argmax(dim=-1)
    pr = peak_idx // GRID_W
    pc = peak_idx % GRID_W

    rr = torch.arange(GRID_H, device=logits.device).view(1, GRID_H, 1)
    cc = torch.arange(GRID_W, device=logits.device).view(1, 1, GRID_W)
    mask = ((rr - pr.view(b, 1, 1)).abs() <= radius) & ((cc - pc.view(b, 1, 1)).abs() <= radius)
    w_loc = w_map * mask.float()
    w_loc = w_loc / w_loc.sum(dim=(1, 2), keepdim=True).clamp_min(1e-8)

    xx = xy_grid[0].unsqueeze(0)
    yy = xy_grid[1].unsqueeze(0)
    x_hat = (w_loc * xx).sum(dim=(1, 2))
    y_hat = (w_loc * yy).sum(dim=(1, 2))
    return torch.stack([x_hat, y_hat], dim=-1)


def enforce_opposite_buttons(btns: np.ndarray, probs: np.ndarray, buttons: tuple[str, ...]) -> np.ndarray:
    names = list(buttons)
    out = btns.copy()
    for a, b in OPPOSITE_BUTTONS:
        if a in names and b in names:
            ia, ib = names.index(a), names.index(b)
            both = (out[:, ia] > 0) & (out[:, ib] > 0)
            if both.any():
                pick_a = probs[:, ia] >= probs[:, ib]
                out[both, ia] = pick_a[both].astype(np.uint8)
                out[both, ib] = (~pick_a[both]).astype(np.uint8)
    return out


@torch.no_grad()
def measure_visual_flow(p0: torch.Tensor, p1: torch.Tensor, d0: torch.Tensor, d1: torch.Tensor):
    b = p0.shape[0]
    dev = p0.device
    p0n = F.normalize(p0.float().view(b, GRID_H, GRID_W, -1), dim=-1)
    p1n = F.normalize(p1.float().view(b, GRID_H, GRID_W, -1), dim=-1)

    src = p0n[:, 1:12, 1:19].reshape(b, -1, p0n.shape[-1])
    dst = p1n.reshape(b, GRID_H * GRID_W, -1)
    sim = torch.bmm(src, dst.transpose(1, 2))
    topv, topi = sim.topk(5, dim=-1)
    w = F.softmax(topv * 20.0, dim=-1)

    gr = torch.arange(GRID_H, device=dev, dtype=torch.float32)[:, None].expand(GRID_H, GRID_W).reshape(-1)
    gc = torch.arange(GRID_W, device=dev, dtype=torch.float32)[None, :].expand(GRID_H, GRID_W).reshape(-1)
    qr = (w * gr[topi]).sum(dim=-1)
    qc = (w * gc[topi]).sum(dim=-1)

    pr = torch.arange(1, 12, device=dev, dtype=torch.float32)[:, None].expand(11, 18).reshape(1, -1)
    pc = torch.arange(1, 19, device=dev, dtype=torch.float32)[None, :].expand(11, 18).reshape(1, -1)
    ok = (topv[:, :, 0] > 0.62) & ((qr - pr).abs() <= 4.0) & ((qc - pc).abs() <= 6.0)

    d1_flat = d1.float().reshape(b, -1)
    d1_q = (w * torch.gather(d1_flat.unsqueeze(1).expand(-1, src.shape[1], -1), 2, topi)).sum(dim=-1)
    d0_p = d0.float()[:, 1:12, 1:19].reshape(b, -1)
    dd = d1_q - d0_p
    du = (qc - pc) / float(GRID_W)

    flow = torch.zeros(b, 2, device=dev, dtype=torch.float32)
    valid = torch.zeros(b, device=dev, dtype=torch.bool)
    for i in range(b):
        m = ok[i]
        if int(m.sum()) >= 20:
            flow[i, 0] = -du[i, m].mean()
            flow[i, 1] = dd[i, m].median()
            valid[i] = True
    return flow, valid


class EpisodicSceneTracker:
    """100% pixel-only View-Bank scene depth & revolving-door backtrack detector (H1 & H6 strict).
    Uses DINOv3 CLS + 3x4 spatial RGB lighting signature, skips post-fade iris-opening frames, and only
    commits pre-iris clean frames from a 6-tick ring so outside daylight vs indoor foyers never conflate.
    """

    def __init__(
        self,
        n: int,
        match_thr: float = 0.88,
        min_fade: int = 1,
        skip_post_fade: int = 4,
        settle: int = 3,
        bank_cap: int = 24,
    ):
        self.n = int(n)
        self.match_thr = float(match_thr)
        self.min_fade = int(min_fade)
        self.skip_post_fade = int(skip_post_fade)
        self.settle = int(settle)
        self.bank_cap = int(bank_cap)
        self.reset_all()

    def reset_all(self):
        self.scenes = [[] for _ in range(self.n)]  # list of {"embs": [unit_emb...], "depth": int}
        self.cur_idx = np.full(self.n, -1, dtype=np.int32)
        self.cur_depth = np.zeros(self.n, dtype=np.int32)
        self.max_depth = np.zeros(self.n, dtype=np.int32)
        self.fade_run = np.zeros(self.n, dtype=np.int32)
        self.skip_left = np.zeros(self.n, dtype=np.int32)
        self.await_settle = np.zeros(self.n, dtype=np.int32)
        self.settle_buf = [[] for _ in range(self.n)]
        self.clean_ring = [[] for _ in range(self.n)]
        self.ticks_since_trans = np.full(self.n, 999, dtype=np.int32)
        self.at_entry = np.zeros(self.n, dtype=bool)
        self.fade_best_rgb = [None for _ in range(self.n)]
        self.fade_best_std = np.zeros(self.n, dtype=np.float32)
        self.last_trans_rgb = [None for _ in range(self.n)]

    def reset_body(self, b: int):
        self.scenes[b] = []
        self.cur_idx[b] = -1
        self.cur_depth[b] = 0
        self.max_depth[b] = 0
        self.fade_run[b] = 0
        self.skip_left[b] = 0
        self.await_settle[b] = 0
        self.settle_buf[b] = []
        self.clean_ring[b] = []
        self.ticks_since_trans[b] = 999
        self.at_entry[b] = False
        self.fade_best_rgb[b] = None
        self.fade_best_std[b] = 0.0
        self.last_trans_rgb[b] = None

    def _add_to_bank(self, b: int, idx: int, emb: np.ndarray, force: bool = False):
        embs = self.scenes[b][idx]["embs"]
        if not force and embs:
            if max(float(np.dot(emb, e)) for e in embs) >= 0.92:
                return
        if len(embs) >= self.bank_cap:
            embs.pop(1 if len(embs) > 1 else 0)  # keep root view at slot 0, evict oldest middle view
        embs.append(emb.copy())

    @staticmethod
    def _encode(cls_np: np.ndarray, frames: np.ndarray | None) -> np.ndarray:
        norms = np.linalg.norm(cls_np, axis=-1, keepdims=True)
        c = cls_np / np.maximum(norms, 1e-6)
        if frames is None:
            return c.astype(np.float32)
        b, h, w, _ = frames.shape
        h3, w4 = (h // 3) * 3, (w // 4) * 4
        grid = frames[:, :h3, :w4].reshape(b, 3, h3 // 3, 4, w4 // 4, 3).mean(axis=(2, 4)).reshape(b, -1).astype(np.float32) / 255.0
        gn = grid / np.maximum(np.linalg.norm(grid, axis=-1, keepdims=True), 1e-6)
        lum = grid.mean(axis=-1, keepdims=True)
        v = np.concatenate([0.72 * c, 0.55 * gn, 0.42 * lum], axis=-1)
        return (v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-6)).astype(np.float32)

    def step(
        self,
        cls_np: np.ndarray,
        is_fade: np.ndarray,
        first: np.ndarray,
        frames: np.ndarray | None = None,
        recent_dead: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Returns (scene_event: +1 new deeper scene / -1 backtrack to shallower scene / 0 none, cur_depth)."""
        events = np.zeros(self.n, dtype=np.int8)
        embs = self._encode(cls_np, frames)
        dead_m = np.zeros(self.n, dtype=bool) if recent_dead is None else np.asarray(recent_dead, dtype=bool)

        for b in range(self.n):
            if first[b]:
                self.reset_body(b)
            self.ticks_since_trans[b] = min(999, self.ticks_since_trans[b] + 1)

            if is_fade[b]:
                # Anchor the clean pre-iris doorstep view (~5 ticks before fade) into the current scene's bank!
                if self.fade_run[b] == 0:
                    self.fade_best_rgb[b] = None
                    self.fade_best_std[b] = 0.0
                    if self.cur_idx[b] >= 0 and len(self.clean_ring[b]) >= 5:
                        self._add_to_bank(b, int(self.cur_idx[b]), self.clean_ring[b][-5], force=True)
                # Capture peak-contrast mid-fade transition card (e.g. bright-white Star-Select / mission banner!)
                if frames is not None and self.fade_run[b] >= 1:
                    st_f = float(frames[b, ::4, ::4].std())
                    if st_f > self.fade_best_std[b] and st_f > 8.0:
                        self.fade_best_std[b] = st_f
                        self.fade_best_rgb[b] = frames[b].copy()
                self.fade_run[b] += 1
                self.settle_buf[b].clear()
                self.clean_ring[b].clear()
                if self.fade_run[b] >= self.min_fade:
                    self.skip_left[b] = self.skip_post_fade
                    self.await_settle[b] = self.settle
                continue

            self.fade_run[b] = 0
            # Initialize root scene (depth 0) on first settled lit frames
            if self.cur_idx[b] < 0:
                self.settle_buf[b].append(embs[b])
                if len(self.settle_buf[b]) >= self.settle:
                    mu = np.mean(self.settle_buf[b], axis=0)
                    mu /= max(np.linalg.norm(mu), 1e-6)
                    self.scenes[b].append({"embs": [mu], "depth": 0})
                    self.cur_idx[b] = 0
                    self.cur_depth[b] = 0
                    self.clean_ring[b] = [mu]
                    self.settle_buf[b].clear()
                continue

            if self.skip_left[b] > 0:
                self.skip_left[b] -= 1
                self.at_entry[b] = False
                continue

            # Normal settled play inside current scene: only commit clean views from 6 ticks ago (zero iris contamination!)
            if self.await_settle[b] == 0:
                entry_emb = self.scenes[b][int(self.cur_idx[b])]["embs"][0]
                self.at_entry[b] = bool(self.cur_depth[b] >= 1 and float(np.dot(embs[b], entry_emb)) > 0.88)
                self.clean_ring[b].append(embs[b])
                if len(self.clean_ring[b]) > 10:
                    self.clean_ring[b].pop(0)
                if len(self.clean_ring[b]) >= 6:
                    self._add_to_bank(b, int(self.cur_idx[b]), self.clean_ring[b][-6], force=False)
                continue

            self.settle_buf[b].append(embs[b])
            if len(self.settle_buf[b]) < self.await_settle[b]:
                continue

            mu = np.mean(self.settle_buf[b], axis=0)
            mu /= max(np.linalg.norm(mu), 1e-6)
            self.settle_buf[b].clear()
            self.await_settle[b] = 0
            self.clean_ring[b] = [mu]

            # Match against EVERY stored view in each visited scene's bank
            sims = [max(float(np.dot(mu, e)) for e in sc["embs"]) for sc in self.scenes[b]]
            best_i = int(np.argmax(sims))
            best_s = sims[best_i]

            if best_s < self.match_thr and (not dead_m[b]):
                new_depth = int(self.cur_depth[b]) + 1
                self.scenes[b].append({"embs": [mu], "depth": new_depth})
                self.cur_idx[b] = len(self.scenes[b]) - 1
                self.cur_depth[b] = new_depth
                if new_depth > self.max_depth[b]:
                    self.max_depth[b] = new_depth
                events[b] = 1
                self.ticks_since_trans[b] = 0
                self.at_entry[b] = True
                self.last_trans_rgb[b] = self.fade_best_rgb[b]
            else:
                if dead_m[b] and best_s < self.match_thr:
                    # After a death fade, respawn is in an existing shallower/same hub or checkpoint (never a new deeper scene!)
                    cand_i = [i for i, sc in enumerate(self.scenes[b]) if int(sc["depth"]) <= max(0, int(self.cur_depth[b]) - 1)]
                    if cand_i:
                        best_i = max(cand_i, key=lambda i: sims[i])
                    self._add_to_bank(b, best_i, mu, force=True)
                old_depth = int(self.cur_depth[b])
                tgt_depth = int(self.scenes[b][best_i]["depth"])
                if best_i != self.cur_idx[b]:
                    self.cur_idx[b] = best_i
                    self.cur_depth[b] = tgt_depth
                    self.ticks_since_trans[b] = 0
                    if tgt_depth < old_depth and (not dead_m[b]):
                        events[b] = -1
                entry_emb = self.scenes[b][int(self.cur_idx[b])]["embs"][0]
                self.at_entry[b] = bool(self.cur_depth[b] >= 1 and float(np.dot(mu, entry_emb)) > 0.88)
        return events, self.cur_depth.copy()


class EpisodicViewMemory:
    """Fast GPU 30-second round-robin episodic view-novelty + spatial patch familiarity memory (<0.1 ms)."""

    def __init__(self, n: int, device: torch.device, cap_cls: int = 300, n_snaps: int = 6, snap_stride: int = 12):
        self.n = int(n)
        self.device = device
        self.cap_cls = int(cap_cls)
        self.n_snaps = int(n_snaps)
        self.snap_stride = int(snap_stride)
        self.cls_buf = torch.zeros(self.n, self.cap_cls, 768, device=device, dtype=torch.float16)
        self.cls_valid = torch.zeros(self.n, self.cap_cls, device=device, dtype=torch.bool)
        self.cls_ptr = np.zeros(self.n, dtype=np.int32)
        self.patch_snaps = torch.zeros(self.n, self.n_snaps, GRID_H * GRID_W, 768, device=device, dtype=torch.float16)
        self.snap_valid = torch.zeros(self.n, self.n_snaps, device=device, dtype=torch.bool)
        self.snap_ptr = np.zeros(self.n, dtype=np.int32)
        self.tick_cnt = np.zeros(self.n, dtype=np.int32)

    @torch.no_grad()
    def step(self, p: torch.Tensor, cls: torch.Tensor, first: np.ndarray, is_fade: np.ndarray):
        first_t = torch.as_tensor(first, device=self.device, dtype=torch.bool)
        if first_t.any():
            self.cls_valid[first_t] = False
            self.snap_valid[first_t] = False
            self.cls_ptr[first] = 0
            self.snap_ptr[first] = 0
            self.tick_cnt[first] = 0

        cls_n = F.normalize(cls.float(), dim=-1).half()
        p_n = F.normalize(p.float(), dim=-1).half()

        # Global view novelty = 1 - max cosine sim against episodic CLS ring
        sim_cls = torch.bmm(self.cls_buf, cls_n.unsqueeze(-1)).squeeze(-1).float()  # (B, cap)
        sim_cls = sim_cls.masked_fill(~self.cls_valid, -1.0)
        has_any = self.cls_valid.any(dim=-1)
        max_sim = torch.where(has_any, sim_cls.amax(dim=-1), torch.zeros(self.n, device=self.device))
        view_nov = (1.0 - max_sim.clamp(0.0, 1.0)).cpu().numpy().astype(np.float32)

        # Spatial familiarity map (B, 1, 15, 20): max patch cosine similarity against recent snapshots
        # Compare patch i in current frame against patch i in each stored snapshot (fast elementwise dot)
        dot_s = (self.patch_snaps.float() * p_n.unsqueeze(1).float()).sum(dim=-1)  # (B, S, 300)
        dot_s = dot_s.masked_fill(~self.snap_valid.unsqueeze(-1), 0.0)
        vis_flat = dot_s.amax(dim=1).clamp(0.0, 1.0)
        vis_map = vis_flat.view(self.n, 1, GRID_H, GRID_W).half()

        # Write current view into episodic ring when lit and novel or on stride
        max_sim_np = max_sim.cpu().numpy()
        for b in range(self.n):
            if is_fade[b]:
                continue
            self.tick_cnt[b] += 1
            if (not bool(has_any[b])) or max_sim_np[b] < 0.92 or (self.tick_cnt[b] % 20 == 0):
                idx = self.cls_ptr[b] % self.cap_cls
                self.cls_buf[b, idx] = cls_n[b]
                self.cls_valid[b, idx] = True
                self.cls_ptr[b] += 1
            if self.tick_cnt[b] % self.snap_stride == 1:
                si = self.snap_ptr[b] % self.n_snaps
                self.patch_snaps[b, si] = p_n[b]
                self.snap_valid[b, si] = True
                self.snap_ptr[b] += 1

        view_nov[is_fade] = 0.0
        return vis_map, view_nov


class EpisodicWorkingMemory:
    """Real 30.0-second round-robin working memory (30 slots @ 1 Hz) + full-episode landmark/event bank
    (32 slots across the entire run) directly readable by CortexNet via cross-attention (<0.3 ms/tick).
    Zero learnable parameters inside the token encoder -> 100% drift-proof across train, compile, RL, and frozen eval.
    """

    def __init__(self, n: int, device: torch.device, ring_sec: int = MEM_RING, bank_cap: int = MEM_BANK, stride: int = 10):
        self.n = int(n)
        self.device = torch.device(device)
        self.ring_sec = int(ring_sec)
        self.bank_cap = int(bank_cap)
        self.stride = int(stride)
        self.reset_all()

    def reset_all(self):
        self.ring = torch.zeros(self.n, self.ring_sec, MEM_DIM, device=self.device, dtype=torch.float16)
        self.ring_valid = torch.zeros(self.n, self.ring_sec, device=self.device, dtype=torch.bool)
        self.ring_tick = torch.zeros(self.n, self.ring_sec, device=self.device, dtype=torch.int32)
        self.ring_ptr = np.zeros(self.n, dtype=np.int32)

        self.bank = torch.zeros(self.n, self.bank_cap, MEM_DIM, device=self.device, dtype=torch.float16)
        self.bank_cls = torch.zeros(self.n, self.bank_cap, 768, device=self.device, dtype=torch.float32)
        self.bank_valid = torch.zeros(self.n, self.bank_cap, device=self.device, dtype=torch.bool)
        self.bank_tick = torch.zeros(self.n, self.bank_cap, device=self.device, dtype=torch.int32)
        self.bank_ptr = np.zeros(self.n, dtype=np.int32)
        self.tick = np.zeros(self.n, dtype=np.int32)

    @staticmethod
    @torch.no_grad()
    def make_token(
        cls: torch.Tensor,
        vj_pool: torch.Tensor,
        depth_map: torch.Tensor,
        prev_act: torch.Tensor,
        outcome_8: torch.Tensor,
    ) -> torch.Tensor:
        """Build 128-d multimodal episodic token (B, 128) fp32 from frozen TriEye + action + outcome."""
        b = cls.shape[0]
        cls_u = F.normalize(cls.float(), dim=-1)
        vj_u = F.normalize(vj_pool.float(), dim=-1)
        c64 = F.adaptive_avg_pool1d(cls_u.unsqueeze(1), 64).squeeze(1) * 4.0
        v32 = F.adaptive_avg_pool1d(vj_u.unsqueeze(1), 32).squeeze(1) * 4.0
        d12 = F.adaptive_avg_pool2d(depth_map[:, :1].float(), (3, 4)).reshape(b, 12)
        pa = prev_act.float()
        if pa.shape[-1] >= 8:
            a8 = pa[:, :8]
        else:
            a8 = F.pad(pa, (0, 8 - pa.shape[-1]))
        o8 = outcome_8.float().clamp(-4.0, 4.0)
        z4 = torch.zeros(b, 4, device=cls.device, dtype=torch.float32)
        return torch.cat([c64, v32, d12, a8, o8, z4], dim=-1)

    @torch.no_grad()
    def step(
        self,
        cls: torch.Tensor,
        vj_pool: torch.Tensor,
        depth_map: torch.Tensor,
        prev_act: torch.Tensor,
        outcome_8: torch.Tensor,
        first: np.ndarray,
        is_fade: np.ndarray,
        is_event: np.ndarray | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Update 30-second ring & full-episode bank; return (mem_seq[B,62,128] fp16, mem_mask[B,62] bool, cur_tok[B,128] fp16)."""
        first = np.asarray(first, dtype=bool)
        is_fade = np.asarray(is_fade, dtype=bool)
        ev_m = np.zeros(self.n, dtype=bool) if is_event is None else np.asarray(is_event, dtype=bool)

        if first.any():
            ft = torch.as_tensor(first, device=self.device, dtype=torch.bool)
            self.ring[ft] = 0
            self.ring_valid[ft] = False
            self.ring_tick[ft] = 0
            self.bank[ft] = 0
            self.bank_cls[ft] = 0
            self.bank_valid[ft] = False
            self.bank_tick[ft] = 0
            self.ring_ptr[first] = 0
            self.bank_ptr[first] = 0
            self.tick[first] = 0

        self.tick += 1
        tok = self.make_token(cls, vj_pool, depth_map, prev_act, outcome_8)
        cls_u = F.normalize(cls.float(), dim=-1)

        for b in range(self.n):
            if is_fade[b]:
                continue
            tb = int(self.tick[b])
            if tb == 1 or (tb % self.stride == 0):
                ri = int(self.ring_ptr[b] % self.ring_sec)
                self.ring[b, ri] = tok[b].half()
                self.ring_valid[b, ri] = True
                self.ring_tick[b, ri] = tb
                self.ring_ptr[b] += 1

            add_bank = bool(ev_m[b])
            if not add_bank:
                bv = self.bank_valid[b]
                if not bool(bv.any()):
                    add_bank = True
                else:
                    max_s = float((self.bank_cls[b, bv] @ cls_u[b]).max().item())
                    if max_s < 0.85:
                        add_bank = True
            if add_bank:
                bi = int(self.bank_ptr[b] % self.bank_cap)
                self.bank[b, bi] = tok[b].half()
                self.bank_cls[b, bi] = cls_u[b]
                self.bank_valid[b, bi] = True
                self.bank_tick[b, bi] = tb
                self.bank_ptr[b] += 1

        # Build age-annotated view (B, 62, 128) fp16
        t_now = torch.as_tensor(self.tick, device=self.device, dtype=torch.float32)[:, None]
        age_r = ((t_now - self.ring_tick.float()).clamp_min(0.0)) / 10.0
        age_b = ((t_now - self.bank_tick.float()).clamp_min(0.0)) / 10.0

        r_out = self.ring.float()
        r_out[:, :, -4] = torch.log1p(age_r) / 4.0
        r_out[:, :, -3] = torch.sin(age_r / 5.0)
        r_out[:, :, -2] = torch.cos(age_r / 5.0)
        r_out[:, :, -1] = 0.0

        b_out = self.bank.float()
        b_out[:, :, -4] = torch.log1p(age_b) / 5.0
        b_out[:, :, -3] = torch.sin(age_b / 15.0)
        b_out[:, :, -2] = torch.cos(age_b / 15.0)
        b_out[:, :, -1] = 1.0

        mem_seq = torch.cat([r_out, b_out], dim=1).half()
        mem_mask = torch.cat([self.ring_valid, self.bank_valid], dim=1)
        return mem_seq, mem_mask, tok.half()


class VisualPlaceGraph:
    """Pure-pixel DINOv3 topological place memory (per body, reset per scene transition, <0.2 ms/tick).
    Builds a 256-node visual map of distinct locations inside large open 3D worlds without any RAM/coordinates:
    - Count-based episodic novelty: 1 / sqrt(visits[node])
    - Automatic dead-end / trap memory: marks places where loop_sim traps occur so bodies stop cycling dead ends.
    """

    def __init__(self, n: int, cap: int = 256, match_thr: float = 0.87):
        self.n = int(n)
        self.cap = int(cap)
        self.match_thr = float(match_thr)
        self.reset_all()

    def reset_all(self):
        self.nodes: list[list[np.ndarray]] = [[] for _ in range(self.n)]
        self.visits: list[list[float]] = [[] for _ in range(self.n)]
        self.dead_end: list[list[float]] = [[] for _ in range(self.n)]
        self.edges: list[set[tuple[int, int]]] = [set() for _ in range(self.n)]
        self.cur_node = np.full(self.n, -1, dtype=np.int32)
        self.stay_ticks = np.zeros(self.n, dtype=np.int32)

    def reset_body(self, b: int):
        self.nodes[b].clear()
        self.visits[b].clear()
        self.dead_end[b].clear()
        self.edges[b].clear()
        self.cur_node[b] = -1
        self.stay_ticks[b] = 0

    def step(
        self,
        cls_np: np.ndarray,
        is_fade: np.ndarray,
        reset_mask: np.ndarray,
        loop_trapped: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        nrm = np.maximum(np.linalg.norm(cls_np, axis=-1, keepdims=True), 1e-6)
        cls_u = (cls_np / nrm).astype(np.float32)
        trapped = np.zeros(self.n, dtype=bool) if loop_trapped is None else np.asarray(loop_trapped, dtype=bool)

        place_id = np.full(self.n, -1, dtype=np.int32)
        place_nov = np.zeros(self.n, dtype=np.float32)
        place_dead = np.zeros(self.n, dtype=np.float32)
        n_places = np.zeros(self.n, dtype=np.int32)

        for b in range(self.n):
            if reset_mask[b]:
                self.reset_body(b)
            if is_fade[b]:
                n_places[b] = len(self.nodes[b])
                place_id[b] = self.cur_node[b]
                continue

            nb_nodes = self.nodes[b]
            e = cls_u[b]
            if not nb_nodes:
                nb_nodes.append(e.copy())
                self.visits[b].append(1.0)
                self.dead_end[b].append(0.0)
                self.cur_node[b] = 0
                self.stay_ticks[b] = 1
                place_id[b] = 0
                place_nov[b] = 1.0
                place_dead[b] = 0.0
                n_places[b] = 1
                continue

            mat = np.stack(nb_nodes, axis=0)
            sims = mat @ e
            best_i = int(np.argmax(sims))
            best_s = float(sims[best_i])
            prev_n = int(self.cur_node[b])

            if best_s >= self.match_thr or len(nb_nodes) >= self.cap:
                node = best_i
                if node != prev_n:
                    self.visits[b][node] += 1.0
                    if prev_n >= 0:
                        self.edges[b].add((prev_n, node))
                    self.stay_ticks[b] = 1
                else:
                    self.stay_ticks[b] += 1
                    if self.stay_ticks[b] % 25 == 0:
                        self.visits[b][node] += 0.5
            else:
                node = len(nb_nodes)
                nb_nodes.append(e.copy())
                self.visits[b].append(1.0)
                self.dead_end[b].append(0.0)
                if prev_n >= 0:
                    self.edges[b].add((prev_n, node))
                self.stay_ticks[b] = 1

            if trapped[b]:
                self.dead_end[b][node] = min(1.0, self.dead_end[b][node] + 0.08)

            self.cur_node[b] = node
            place_id[b] = node
            place_nov[b] = float(1.0 / math.sqrt(max(1.0, self.visits[b][node])))
            place_dead[b] = float(self.dead_end[b][node])
            n_places[b] = len(nb_nodes)

        return {
            "place_id": place_id,
            "place_nov": place_nov,
            "place_dead": place_dead,
            "n_places": n_places,
        }


class ProgressSenseNet(nn.Module):
    """Drift-proof, non-saturating, scene-decomposed & goal-conditioned Semantic Progress Potential (phi_sem)
    & Hazard detector sitting strictly on FROZEN TriEye features.
    """

    def __init__(self, in_dim: int = 768 + 48 + 1024 + 4, n_depths: int = 4, goal_dim: int = GOAL_DIM):
        super().__init__()
        self.n_depths = int(n_depths)
        self.goal_dim = int(goal_dim)
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(0.25),
            nn.Linear(in_dim, 128),
            nn.GELU(),
            nn.Dropout(0.30),
        )
        self.goal_proj = nn.Linear(self.goal_dim, 128)
        nn.init.zeros_(self.goal_proj.weight)
        nn.init.zeros_(self.goal_proj.bias)
        self.phi_heads = nn.Linear(128, self.n_depths)
        self.haz_out = nn.Linear(128, 1)

    @staticmethod
    def extract_feat(cls: torch.Tensor, depth_map: torch.Tensor, vj_pool: torch.Tensor, phys_4: torch.Tensor) -> torch.Tensor:
        """Compact frozen-eye feature vector (B, 1844): CLS(768) + Depth 3x4 pooled(48) + V-JEPA2 pool(1024) + phys(4)."""
        b = cls.shape[0]
        dep_small = F.adaptive_avg_pool2d(depth_map.float(), (3, 4)).reshape(b, 48)
        return torch.cat([cls.float(), dep_small, vj_pool.float(), phys_4.float()], dim=-1)

    def forward(
        self,
        feat: torch.Tensor,
        depth: torch.Tensor | None = None,
        goal_emb: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        f = feat.float()
        h = self.net(f)
        if goal_emb is not None:
            h = h + self.goal_proj(goal_emb.float())
        if depth is None:
            dep_idx = (f[:, -1] * 4.0).round().long().clamp(0, self.n_depths - 1)
        else:
            dep_idx = depth.long().clamp(0, self.n_depths - 1)
        phi_all = self.phi_heads(h)
        phi = phi_all.gather(1, dep_idx.unsqueeze(-1)).squeeze(-1).clamp(-12.0, 12.0)
        haz_logit = self.haz_out(h).squeeze(-1)
        return phi, haz_logit


class LifelongNGU:
    """Pure-pixel Lifelong + Episodic Visual Place-Count Frontier Engine (Badia et al. NGU, H1 & H6 strict).

    Emits `r_ngu = min(2.5, 2.0 / sqrt(N_life[k]))` strictly on the FIRST visit to visual cluster `k`
    in the current life inside non-hazard active frontiers (`sim4 < 0.96` ensures real physical motion,
    never camera-spin farming). Automatically decays over-visited dead ends (`25°` grass slopes, shut gates)
    toward 0 while paying 20x higher rewards at brand-new unexplored passages, AND harvests 0-VLM empirical
    (rare_frontier > stuck_dead_end) de-biasing pairs for ProgressSenseNet.
    """

    def __init__(self, n_bodies: int, cap: int = 4096, sim_thr: float = 0.88):
        self.n = int(n_bodies)
        self.cap = int(cap)
        self.sim_thr = float(sim_thr)
        self.cls_list: list[np.ndarray] = []
        self.feat_list: list[np.ndarray] = []
        self.counts: list[int] = []
        self.dead_hits: list[int] = []
        self._cls_mat: np.ndarray | None = None
        self.ep_seen: list[set[int]] = [set() for _ in range(self.n)]
        self.last_k = np.full(self.n, -1, dtype=np.int32)

    def __len__(self) -> int:
        return len(self.cls_list)

    def _ensure_mat(self):
        if self._cls_mat is None or len(self._cls_mat) != len(self.cls_list):
            if self.cls_list:
                self._cls_mat = np.stack(self.cls_list, axis=0).astype(np.float32)
            else:
                self._cls_mat = np.zeros((0, 768), dtype=np.float32)

    def step(
        self,
        cls_np: np.ndarray,
        prog_feat_np: np.ndarray,
        in_frontier: np.ndarray,
        resets: np.ndarray,
        sim4: np.ndarray,
        loop_trapped: np.ndarray,
    ) -> dict[str, np.ndarray]:
        r_ngu = np.zeros(self.n, dtype=np.float32)
        is_new = np.zeros(self.n, dtype=bool)
        visit_n = np.zeros(self.n, dtype=np.int32)
        is_dead_end = np.zeros(self.n, dtype=bool)

        for b in range(self.n):
            if resets[b]:
                self.ep_seen[b].clear()
                self.last_k[b] = -1
            if not in_frontier[b]:
                continue
            c = np.asarray(cls_np[b], dtype=np.float32)
            cn = float(np.linalg.norm(c))
            if cn < 1e-6:
                continue
            c = c / cn

            k_star = -1
            if self.cls_list:
                self._ensure_mat()
                sims = self._cls_mat @ c
                best_k = int(np.argmax(sims))
                if float(sims[best_k]) >= self.sim_thr:
                    k_star = best_k

            if k_star < 0:
                if len(self.cls_list) < self.cap:
                    k_star = len(self.cls_list)
                    self.cls_list.append(c)
                    self.feat_list.append(np.asarray(prog_feat_np[b], dtype=np.float32).copy())
                    self.counts.append(1)
                    self.dead_hits.append(0)
                    self._cls_mat = None
                    is_new[b] = True
                else:
                    # Replace the most over-visited cluster only if truly novel; otherwise map to nearest
                    self._ensure_mat()
                    k_star = int(np.argmax(self._cls_mat @ c))
                    self.counts[k_star] += 1
            elif k_star != int(self.last_k[b]):
                self.counts[k_star] += 1

            if loop_trapped[b]:
                self.dead_hits[k_star] += 1
            self.last_k[b] = k_star
            cnt_k = int(self.counts[k_star])
            visit_n[b] = cnt_k
            if cnt_k >= 25 and self.dead_hits[k_star] >= max(15, int(0.45 * cnt_k)):
                is_dead_end[b] = True

            # Strictly first visit per episode AND requires actual motion (sim4 < 0.96 -> zero camera-spin farming!)
            if (k_star not in self.ep_seen[b]) and (float(sim4[b]) < 0.96 or is_new[b]):
                self.ep_seen[b].add(k_star)
                if not is_dead_end[b]:
                    r_ngu[b] = float(min(2.5, 2.0 / math.sqrt(float(max(1, cnt_k)))))

        return {"r_ngu": r_ngu, "is_new": is_new, "visit_n": visit_n, "is_dead_end": is_dead_end}

    def harvest_debias_pairs(self, rng: np.random.Generator, max_pairs: int = 8) -> list[tuple[np.ndarray, np.ndarray]]:
        """Return (rare_live_frontier_feat, overvisited_stuck_dead_end_feat) pairs for 0-VLM ProgressSenseNet correction."""
        if len(self.cls_list) < 12:
            return []
        live_ids = [i for i in range(len(self.cls_list)) if 1 <= self.counts[i] <= 8 and self.dead_hits[i] <= 2]
        dead_ids = [i for i in range(len(self.cls_list)) if self.counts[i] >= 25 and self.dead_hits[i] >= max(15, int(0.45 * self.counts[i]))]
        if not live_ids or not dead_ids:
            return []
        pairs: list[tuple[np.ndarray, np.ndarray]] = []
        for _ in range(int(max_pairs)):
            il = int(live_ids[int(rng.integers(0, len(live_ids)))])
            id_ = int(dead_ids[int(rng.integers(0, len(dead_ids)))])
            pairs.append((self.feat_list[il], self.feat_list[id_]))
        return pairs


class TriEyeRND(nn.Module):
    """Lifelong frozen-TriEye Random Network Distillation novelty (H1 & H6 strict, <0.2 ms/tick).
    Automatically decays repeatedly-visited rooms/ledges/platforms toward 0.0 so RL breaks out of
    local plateaus and pushes continuously into unseen landmarks, heights, bosses, and new worlds.
    """

    def __init__(self, in_dim: int = 768 + 48 + 1024 + 4, hid: int = 128, out_dim: int = 64):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim, elementwise_affine=False)
        self.target = nn.Sequential(nn.Linear(in_dim, hid), nn.GELU(), nn.Linear(hid, out_dim))
        for p in self.target.parameters():
            p.requires_grad_(False)
        self.pred = nn.Sequential(
            nn.Linear(in_dim, hid),
            nn.GELU(),
            nn.Linear(hid, hid),
            nn.GELU(),
            nn.Linear(hid, out_dim),
        )
        self.register_buffer("err_rms", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("rms_init", torch.tensor(False, dtype=torch.bool))

    @torch.no_grad()
    def score(self, feat: torch.Tensor) -> torch.Tensor:
        x = self.norm(feat.float())
        err = (self.pred(x) - self.target(x)).pow(2).mean(dim=-1)
        denom = self.err_rms.clamp_min(1e-4) if bool(self.rms_init.item()) else err.mean().clamp_min(1e-4)
        return (err / denom).clamp(0.0, 3.0)

    def update(self, feat: torch.Tensor, opt: torch.optim.Optimizer) -> float:
        x = self.norm(feat.float())
        with torch.no_grad():
            tgt = self.target(x)
        err = (self.pred(x) - tgt).pow(2).mean(dim=-1)
        loss = err.mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.pred.parameters(), 2.0)
        opt.step()
        with torch.no_grad():
            if not bool(self.rms_init.item()):
                self.err_rms.copy_(loss.detach().clamp_min(1e-4))
                self.rms_init.fill_(True)
            else:
                self.err_rms.mul_(0.98).add_(loss.detach().clamp_min(1e-4), alpha=0.02)
        return float(loss.detach())


class CortexNet(nn.Module):
    """Unified real-time (>=10 Hz) embodied brain fusing DINOv3 + Depth-Anything-V2 + V-JEPA 2
    with causal GRU working memory, calibrated visuomotor coordinate frame + unconstrained residual
    policy, semantic progress potential, hazard head, decomposed critics, and physical motion predictor.
    """

    def __init__(self, n_buttons: int, ch: int = 112, gru_dim: int = 256):
        super().__init__()
        self.n_buttons = int(n_buttons)
        self.ch = int(ch)
        self.gru_dim = int(gru_dim)

        # Phase 1 self-calibrated 2x2 visuomotor Jacobian J & physical stall thresholds
        self.J = nn.Parameter(torch.eye(2, dtype=torch.float32))
        self.log_std_v = nn.Parameter(torch.tensor([-1.55, -1.55], dtype=torch.float32))
        self.register_buffer("flow_scale", torch.ones(2, dtype=torch.float32))
        self.register_buffer("stall_thr", torch.tensor(0.965, dtype=torch.float32))
        self.register_buffer("depth_stall_thr", torch.tensor(0.04, dtype=torch.float32))
        self.register_buffer("xy_grid", _make_xy_grid())
        self.register_buffer("unit_vec", torch.from_numpy(UNIT))
        self.register_buffer("ring_scale", torch.from_numpy(RING_SCALE))

        # Stream projections
        self.proj_p = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, 96))
        self.proj_d = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, 32))
        self.proj_vj_g = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, 32))
        self.proj_cls = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, 48), nn.GELU())
        self.proj_vj_p = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, 48), nn.GELU())

        # Spatial 15x20 fusion conv stack: 96(p) + 32(dp) + 32(vj) + 4(depth) + 1(vis) + 2(s2) + 2(xy) = 169
        in_ch = 96 + 32 + 32 + 4 + 1 + 2 + 2
        self.conv_in = nn.Sequential(nn.Conv2d(in_ch, ch, 3, padding=1), nn.GroupNorm(8, ch), nn.GELU())
        self.res1 = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1, groups=ch),
            nn.Conv2d(ch, ch, 1),
            nn.GroupNorm(8, ch),
            nn.GELU(),
        )
        self.res2 = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1, groups=ch),
            nn.Conv2d(ch, ch, 1),
            nn.GroupNorm(8, ch),
            nn.GELU(),
        )
        self.ptr = nn.Conv2d(ch, 1, 1)

        # Causal working memory GRU
        # Inputs: f_att(ch) + f_avg(ch) + f_max(ch) + cls(48) + vj(48) + xy(2) + prev_act(3+nb) + phys(6) + s2_vec(3+nb)
        self.s2_vec_dim = 3 + self.n_buttons
        self.act_dim = 3 + self.n_buttons
        self.goal_dim = GOAL_DIM
        gru_in = ch * 3 + 48 + 48 + 2 + self.act_dim + 6 + self.s2_vec_dim
        self.gru_proj = nn.Sequential(nn.Linear(gru_in, gru_dim), nn.LayerNorm(gru_dim), nn.GELU())
        self.goal_proj = nn.Linear(self.goal_dim, gru_dim)
        nn.init.zeros_(self.goal_proj.weight)
        nn.init.zeros_(self.goal_proj.bias)
        self.gru = nn.GRU(gru_dim, gru_dim, batch_first=True)
        self.h_norm = nn.LayerNorm(gru_dim)

        # 30-second round-robin + full-episode landmark cross-attention memory (<0.3 ms/tick)
        self.mem_norm = nn.LayerNorm(MEM_DIM)
        self.mem_q = nn.Linear(gru_dim, 128)
        self.mem_k = nn.Linear(MEM_DIM, 128)
        self.mem_v = nn.Linear(MEM_DIM, 128)
        self.mem_out = nn.Linear(128, gru_dim)
        nn.init.normal_(self.mem_out.weight, std=1e-3)
        nn.init.zeros_(self.mem_out.bias)
        self.mem_gate = nn.Parameter(torch.tensor(0.05, dtype=torch.float32))

        # Policy heads: calibrated pointer+drive prior + continuous 2D analog residual stick + buttons
        self.fwd_head = nn.Linear(gru_dim, 1)
        self.pi_stick_res = nn.Linear(gru_dim, 2)
        nn.init.normal_(self.pi_stick_res.weight, std=0.01)
        nn.init.zeros_(self.pi_stick_res.bias)
        self.pi_btn = nn.Linear(gru_dim, self.n_buttons)

        # Semantic progress potential, hazard head, decomposed critics, and physical motion predictor
        self.phi_head = nn.Sequential(nn.Linear(gru_dim, 64), nn.GELU(), nn.Linear(64, 1))
        self.haz_head = nn.Sequential(nn.Linear(gru_dim, 64), nn.GELU(), nn.Linear(64, 1))
        self.v_ext_head = nn.Sequential(nn.Linear(gru_dim, 64), nn.GELU(), nn.Linear(64, 1))
        self.v_sem_head = nn.Sequential(nn.Linear(gru_dim, 64), nn.GELU(), nn.Linear(64, 1))
        self.move_head = nn.Sequential(nn.Linear(gru_dim + self.act_dim, 64), nn.GELU(), nn.Linear(64, 2))

    def polar_R(self) -> torch.Tensor:
        u, _, vt = torch.linalg.svd(self.J.float())
        return u @ vt

    def encode_step_features(
        self,
        p: torch.Tensor,
        dp: torch.Tensor,
        cls: torch.Tensor,
        depth_map: torch.Tensor,
        vj_grid: torch.Tensor,
        vj_pool: torch.Tensor,
        vis_map: torch.Tensor,
        prev_act: torch.Tensor,
        phys: torch.Tensor,
        s2_map: torch.Tensor | None = None,
        s2_vec: torch.Tensor | None = None,
        goal_emb: torch.Tensor | None = None,
    ):
        """Encode flattened batch N=(B*T) of spatial+physical inputs -> (ptr_logits, xy_hat, gru_in_emb)."""
        n = p.shape[0]
        dev = p.device
        fp = self.proj_p(p.float()).view(n, GRID_H, GRID_W, -1).permute(0, 3, 1, 2)
        fd = self.proj_d(dp.float()).view(n, GRID_H, GRID_W, -1).permute(0, 3, 1, 2)

        vj_g = vj_grid.float().permute(0, 2, 3, 1)  # (N, 8, 8, 1024)
        fvj = self.proj_vj_g(vj_g).permute(0, 3, 1, 2)
        fvj = F.interpolate(fvj, (GRID_H, GRID_W), mode="bilinear", align_corners=False)

        if s2_map is None:
            s2_map = torch.zeros(n, 2, GRID_H, GRID_W, device=dev, dtype=torch.float32)
        else:
            s2_map = s2_map.float()
        if s2_vec is None:
            s2_vec = torch.zeros(n, self.s2_vec_dim, device=dev, dtype=torch.float32)
        else:
            s2_vec = s2_vec.float()

        xy = self.xy_grid.unsqueeze(0).expand(n, -1, -1, -1)
        x = torch.cat([fp, fd, fvj, depth_map.float(), vis_map.float(), s2_map, xy], dim=1)
        x = self.conv_in(x)
        x = x + self.res1(x)
        x = x + self.res2(x)

        ptr_logits = self.ptr(x).flatten(1)
        w = F.softmax(ptr_logits, dim=-1)
        xy_hat = peak_soft_argmax(ptr_logits, self.xy_grid, radius=2)

        x_flat = x.flatten(2)
        f_att = torch.bmm(x_flat, w.unsqueeze(-1)).squeeze(-1)
        f_avg = x_flat.mean(dim=-1)
        f_max = x_flat.amax(dim=-1)
        f_cls = self.proj_cls(cls.float())
        f_vjp = self.proj_vj_p(vj_pool.float())

        cat = torch.cat([f_att, f_avg, f_max, f_cls, f_vjp, xy_hat, prev_act.float(), phys.float(), s2_vec], dim=-1)
        z = self.gru_proj(cat)
        if goal_emb is not None:
            z = z + self.goal_proj(goal_emb.float())
        return ptr_logits, xy_hat, z

    def _heads_from_h(self, h: torch.Tensor, xy_hat: torch.Tensor, gain_x: float = 1.6, use_res: bool = True):
        fwd_hat = torch.tanh(self.fwd_head(h).squeeze(-1))
        v_geo = torch.stack([gain_x * xy_hat[..., 0], fwd_hat], dim=-1)
        v_res = self.pi_stick_res(h) if use_res else torch.zeros_like(v_geo)
        mu_v = torch.tanh(v_geo + v_res)
        btn_logits = 10.0 * torch.tanh(self.pi_btn(h) / 10.0)
        phi = 2.0 * torch.tanh(self.phi_head(h).squeeze(-1))
        haz_logit = self.haz_head(h).squeeze(-1)
        v_ext = self.v_ext_head(h).squeeze(-1)
        v_sem = self.v_sem_head(h).squeeze(-1)
        return {
            "fwd_hat": fwd_hat,
            "mu_v": mu_v,
            "v_geo": v_geo,
            "v_res": v_res,
            "btn_logits": btn_logits,
            "phi": phi,
            "haz_logit": haz_logit,
            "v_ext": v_ext,
            "v_sem": v_sem,
        }

    def forward_seq(
        self,
        p: torch.Tensor,
        dp: torch.Tensor,
        cls: torch.Tensor,
        depth_map: torch.Tensor,
        vj_grid: torch.Tensor,
        vj_pool: torch.Tensor,
        vis_map: torch.Tensor,
        prev_act: torch.Tensor,
        phys: torch.Tensor,
        h0: torch.Tensor | None = None,
        resets: torch.Tensor | None = None,
        s2_map: torch.Tensor | None = None,
        s2_vec: torch.Tensor | None = None,
        goal_emb: torch.Tensor | None = None,
        mem_seq: torch.Tensor | None = None,
        mem_mask: torch.Tensor | None = None,
        gain_x: float = 1.6,
        use_res: bool = True,
    ):
        """Full sequence forward over (B, T, ...) with exact per-tick reset handling inside the GRU."""
        b, t = p.shape[:2]
        n = b * t
        ptr_l, xy_hat, z_in = self.encode_step_features(
            p.reshape(n, *p.shape[2:]),
            dp.reshape(n, *dp.shape[2:]),
            cls.reshape(n, *cls.shape[2:]),
            depth_map.reshape(n, *depth_map.shape[2:]),
            vj_grid.reshape(n, *vj_grid.shape[2:]),
            vj_pool.reshape(n, *vj_pool.shape[2:]),
            vis_map.reshape(n, *vis_map.shape[2:]),
            prev_act.reshape(n, *prev_act.shape[2:]),
            phys.reshape(n, *phys.shape[2:]),
            None if s2_map is None else s2_map.reshape(n, *s2_map.shape[2:]),
            None if s2_vec is None else s2_vec.reshape(n, *s2_vec.shape[2:]),
            None if goal_emb is None else goal_emb.reshape(n, *goal_emb.shape[2:]),
        )
        z_seq = z_in.view(b, t, self.gru_dim)
        xy_seq = xy_hat.view(b, t, 2)
        ptr_seq = ptr_l.view(b, t, GRID_H * GRID_W)

        h = torch.zeros(1, b, self.gru_dim, device=p.device, dtype=z_seq.dtype) if h0 is None else h0
        self.gru.flatten_parameters()
        if resets is None or (not bool(resets.any())):
            h_seq, h_last = self.gru(z_seq, h)
        else:
            hs = []
            for k in range(t):
                if bool(resets[:, k].any()):
                    mask = (~resets[:, k]).float().view(1, b, 1)
                    h = h * mask
                hk, h = self.gru(z_seq[:, k : k + 1], h)
                hs.append(hk)
            h_seq = torch.cat(hs, dim=1)
            h_last = h

        h_norm = self.h_norm(h_seq)
        if mem_seq is not None:
            # 4-head cross-attention from GRU state over 30s rolling ring + full-episode landmark bank
            m_in = self.mem_norm(mem_seq.float())
            if m_in.ndim == 4:
                # Exact per-tick memory sequence (B, T, S, 128) -> 100% equivalence with live tick-by-tick rollout!
                s_len = m_in.shape[2]
                q = self.mem_q(h_norm).view(b, t, 4, 32)
                k = self.mem_k(m_in).view(b, t, s_len, 4, 32)
                v = self.mem_v(m_in).view(b, t, s_len, 4, 32)
                scores = torch.einsum("bthd,btshd->bths", q, k) * (32.0 ** -0.5)
                if mem_mask is not None:
                    mm_t = mem_mask if mem_mask.ndim == 3 else mem_mask.unsqueeze(1).expand(b, t, s_len)
                    has_any = mm_t.any(dim=-1, keepdim=True)
                    safe_mask = mm_t | (~has_any)
                    scores = scores.masked_fill(~safe_mask.unsqueeze(2), -1e4)
                    attn = F.softmax(scores, dim=-1) * has_any.float().unsqueeze(2)
                else:
                    attn = F.softmax(scores, dim=-1)
                m_ctx = torch.einsum("bths,btshd->bthd", attn, v).reshape(b, t, 128)
            else:
                # Shared snapshot (B, S, 128) for single-step inference or chunk-snapshot queries
                s_len = m_in.shape[1]
                q = self.mem_q(h_norm).view(b, t, 4, 32).transpose(1, 2)  # (B, 4, T, 32)
                k = self.mem_k(m_in).view(b, s_len, 4, 32).transpose(1, 2)  # (B, 4, S, 32)
                v = self.mem_v(m_in).view(b, s_len, 4, 32).transpose(1, 2)  # (B, 4, S, 32)
                scores = torch.matmul(q, k.transpose(-2, -1)) * (32.0 ** -0.5)  # (B, 4, T, S)
                if mem_mask is not None:
                    has_any = mem_mask.any(dim=-1, keepdim=True)  # (B, 1)
                    safe_mask = mem_mask | (~has_any)
                    scores = scores.masked_fill(~safe_mask[:, None, None, :], -1e4)
                    attn = F.softmax(scores, dim=-1) * has_any.float()[:, None, None, :]
                else:
                    attn = F.softmax(scores, dim=-1)
                m_ctx = torch.matmul(attn, v).transpose(1, 2).reshape(b, t, 128)
            h_norm = h_norm + torch.tanh(self.mem_gate) * self.mem_out(m_ctx)

        out = self._heads_from_h(h_norm, xy_seq, gain_x=gain_x, use_res=use_res)
        out["ptr_logits"] = ptr_seq
        out["xy_hat"] = xy_seq
        out["h_seq"] = h_norm
        out["h_last"] = h_last
        return out

    def predict_motion(self, h: torch.Tensor, act_vec: torch.Tensor) -> torch.Tensor:
        return self.move_head(torch.cat([h, act_vec.float()], dim=-1))


def encode_pad_vec(pad: np.ndarray | torch.Tensor, nb: int, device: torch.device | None = None) -> torch.Tensor:
    if not torch.is_tensor(pad):
        pad_t = torch.as_tensor(pad, device=device, dtype=torch.long)
    else:
        pad_t = pad.long()
    cells = pad_t[..., 0].clamp(0, CELLS - 1)
    unit = torch.as_tensor(UNIT, device=pad_t.device)
    ring = torch.as_tensor(RING, device=pad_t.device, dtype=torch.float32) / 2.0
    xy = unit[cells]
    rn = ring[cells].unsqueeze(-1)
    btns = pad_t[..., 1 : 1 + nb].float()
    return torch.cat([xy, rn, btns], dim=-1)


def loss_jacobian(net: CortexNet, u: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    target = flow.float() / net.flow_scale.clamp_min(1e-4)
    pred = u.float() @ net.J.T
    return F.smooth_l1_loss(pred, target, beta=0.5)


def loss_bc_warmstart(
    out: dict[str, torch.Tensor],
    xy_grid: torch.Tensor,
    tgt_xy: torch.Tensor,
    tgt_f: torch.Tensor,
    tgt_b: torch.Tensor,
    tgt_haz: torch.Tensor,
    allowed: torch.Tensor,
    sigma: float = 0.22,
):
    ptr_logits = out["ptr_logits"][:, -1]
    xy_hat = out["xy_hat"][:, -1]
    fwd_hat = out["fwd_hat"][:, -1]
    btn_logits = out["btn_logits"][:, -1]
    haz_logit = out["haz_logit"][:, -1]

    xy_flat = xy_grid.flatten(1).T.unsqueeze(0)
    dist2 = ((xy_flat - tgt_xy.unsqueeze(1)) ** 2).sum(dim=-1)
    q = F.softmax(-dist2 / (2.0 * sigma * sigma), dim=-1)
    log_q = torch.log(q.clamp_min(1e-8))
    l_map = (q * (log_q - F.log_softmax(ptr_logits, dim=-1))).sum(dim=-1).mean()
    l_xy = F.smooth_l1_loss(xy_hat, tgt_xy, beta=0.15)
    l_f = F.smooth_l1_loss(fwd_hat, tgt_f, beta=0.25)

    mask = allowed.bool()
    if mask.any():
        l_btn = F.binary_cross_entropy_with_logits(btn_logits[:, mask], tgt_b[:, mask])
    else:
        l_btn = btn_logits.sum() * 0.0
    l_haz = F.binary_cross_entropy_with_logits(haz_logit, tgt_haz.float())
    # Keep residual stick small ONLY when use_res=False isn't set; in Phase 3 frontier BC, v_res is untouched!
    l_res = 0.05 * (out["v_res"][:, -1] ** 2).mean()
    total = 0.5 * l_map + 2.0 * l_xy + 1.0 * l_f + 1.0 * l_btn + 0.5 * l_haz + l_res
    return total, {
        "map": float(l_map.detach()),
        "xy": float(l_xy.detach()),
        "f": float(l_f.detach()),
        "btn": float(l_btn.detach()),
        "haz": float(l_haz.detach()),
    }


def loss_bt_pairs(
    phi_a: torch.Tensor,
    phi_b: torch.Tensor,
    pref: torch.Tensor,
    haz_logit_a: torch.Tensor,
    haz_logit_b: torch.Tensor,
    haz_a: torch.Tensor,
    haz_b: torch.Tensor,
):
    """Bradley-Terry pairwise semantic progress loss + hazard classification loss.
    pref = +1 means A > B, -1 means B > A.
    """
    margin = pref * (phi_a - phi_b)
    l_bt = F.softplus(-margin).mean()
    l_haz = 0.5 * (
        F.binary_cross_entropy_with_logits(haz_logit_a, haz_a.float())
        + F.binary_cross_entropy_with_logits(haz_logit_b, haz_b.float())
    )
    # Keep unbounded Bradley-Terry potential centered & well-scaled (never saturates like tanh!)
    l_reg = 0.04 * (phi_a.pow(2).mean() + phi_b.pow(2).mean())
    acc = float(((phi_a - phi_b) * pref > 0).float().mean().detach())
    return l_bt + 0.7 * l_haz + l_reg, {"bt": float(l_bt.detach()), "haz": float(l_haz.detach()), "acc": acc}


class _AsyncS2Worker:
    """Non-blocking background System-2 thread ($0 local VLM on GPU 2) that updates high-level semantic targets
    without EVER blocking the >=10 Hz real-time controller (H5 & H7 strict).
    """

    def __init__(self, url: str, game: str, buttons: tuple[str, ...], period_s: float = 2.0):
        from couch.brain.s2_mind import S2MindClient

        self.client = S2MindClient(url=url, auto_start=False)
        self.game = game
        self.buttons = tuple(buttons)
        self.nb = len(self.buttons)
        self.period_s = float(period_s)
        self._lock = threading.Lock()
        self._req = None  # (clips, patches_at_req, notes, req_time)
        self._goal_reqs: deque = deque(maxlen=8)  # (depth_int, [trans_rgb, cur_rgb])
        self._goals = None  # dict of numpy/torch goal state
        self.scene_goals: dict[int, str] = {}
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        self.calls = 0
        self.hist: list[deque] = []

    def submit_goal_read(self, depth: int, frames: list[np.ndarray]):
        with self._lock:
            if depth in self.scene_goals:
                return
            self._goal_reqs.append((int(depth), [f.copy() for f in frames[:2]]))
        self._wake.set()

    def clear_hist(self, idx: int):
        if 0 <= idx < len(self.hist):
            self.hist[idx].clear()

    def get_scene_goal(self, depth: int) -> str:
        with self._lock:
            return self.scene_goals.get(int(depth), "")

    def submit(self, clips: list[list[np.ndarray]], patches_last: np.ndarray, notes: list[str]):
        if len(self.hist) != len(clips):
            self.hist = [deque(maxlen=15) for _ in range(len(clips))]
        enriched = []
        for i, nt in enumerate(notes):
            if self.hist[i]:
                rec = " -> ".join(list(self.hist[i])[-10:])
                enriched.append(f"{nt} 30s rolling memory (avoid loops): {rec}")
            else:
                enriched.append(nt)
        with self._lock:
            self._req = (clips, patches_last, enriched, time.perf_counter())
        self._wake.set()

    def latest(self):
        with self._lock:
            return self._goals

    def _loop(self):
        while not self._stop.is_set():
            self._wake.wait(timeout=0.25)
            self._wake.clear()
            goal_req = None
            with self._lock:
                if self._goal_reqs:
                    goal_req = self._goal_reqs.popleft()
                req = self._req
                self._req = None
            if goal_req is not None:
                dep_i, g_frames = goal_req
                try:
                    g_txt = self.client.read_goal_from_frames(self.game, g_frames, scale=2, timeout=20.0)
                    self.calls += 1
                    if g_txt:
                        with self._lock:
                            self.scene_goals[dep_i] = g_txt
                except Exception:
                    pass
            if req is None:
                continue
            clips, p_last, notes, t_req = req
            try:
                labels, _ = self.client.label_steer_clips(self.game, clips, notes=notes, scale=2, timeout=30.0)
                self.calls += len(clips)
                n = len(clips)
                gx = np.zeros(n, dtype=np.float32)
                gy = np.zeros(n, dtype=np.float32)
                gf = np.zeros(n, dtype=np.float32)
                gb = np.zeros((n, self.nb), dtype=np.float32)
                protos = np.zeros((n, 768), dtype=np.float32)
                ok_m = np.zeros(n, dtype=np.float32)
                for i, lb in enumerate(labels):
                    if not lb.get("ok"):
                        continue
                    if i < len(self.hist) and lb.get("s"):
                        self.hist[i].append(f"{lb['s'][:36]}(x={lb['x']:.2f},f={lb['f']:+.1f})")
                    x, y, f = float(lb["x"]), float(lb["y"]), float(lb["f"])
                    gx[i] = x * 2.0 - 1.0
                    gy[i] = y * 2.0 - 1.0
                    gf[i] = f
                    for bname in lb.get("b", []):
                        if bname in self.buttons:
                            gb[i, self.buttons.index(bname)] = 1.0
                    # Extract DINOv3 patch prototype at (x, y) on the frame S2 actually saw!
                    r = int(np.clip(round(y * (GRID_H - 1)), 0, GRID_H - 1))
                    c = int(np.clip(round(x * (GRID_W - 1)), 0, GRID_W - 1))
                    pr = p_last[i, r * GRID_W + c].astype(np.float32)
                    protos[i] = pr / max(np.linalg.norm(pr), 1e-6)
                    ok_m[i] = 1.0
                with self._lock:
                    self._goals = {
                        "gx": gx,
                        "gy": gy,
                        "gf": gf,
                        "gb": gb,
                        "protos": protos,
                        "ok": ok_m,
                        "ts": time.perf_counter(),
                        "age_s": time.perf_counter() - t_req,
                    }
            except Exception:
                pass

    def close(self):
        self._stop.set()
        self._wake.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)


class CortexArm:
    """Real-time (>=10 Hz) frozen or live arm for scripts/gate.py.
    Supports Mode A (pure frozen System-1 weights, 0 VLM calls) and Mode B (frozen System 1 +
    non-blocking $0 local async System 2 via s2_url).
    """

    def __init__(
        self,
        ckpt=None,
        buttons=(),
        allowed=None,
        device="cuda:0",
        seed=0,
        net: CortexNet | None = None,
        eye: TriEye | None = None,
        deterministic: bool = True,
        s2_url: str | None = None,
        game: str = "sm64",
    ):
        self.buttons = tuple(buttons)
        self.nb = len(self.buttons)
        self.allowed = np.ones(self.nb, dtype=bool) if allowed is None else np.asarray(allowed, dtype=bool)
        self.device = torch.device(device)
        self.rng = np.random.default_rng(int(seed))
        self.deterministic = bool(deterministic)
        self.gain_x = 1.6
        self.btn_thr = 0.5
        self.use_res = True
        self.s2_url = s2_url
        self.game = game

        if net is not None:
            self.net = net.to(self.device)
            self.ckpt_btn_map = list(range(self.nb))
        elif ckpt is not None:
            ckpt_path = Path(ckpt)
            if not ckpt_path.is_file():
                raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
            data = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            ckpt_btns = tuple(data["buttons"])
            ch = int(data.get("ch", 112))
            gru_dim = int(data.get("gru_dim", 256))
            self.net = CortexNet(n_buttons=len(ckpt_btns), ch=ch, gru_dim=gru_dim).to(self.device).eval()
            self.net.load_state_dict(data["model"], strict=False)
            self.ckpt_btn_map = [ckpt_btns.index(b) if b in ckpt_btns else -1 for b in self.buttons]
            self.gain_x = float(data.get("gain_x", 1.6))
            self.btn_thr = float(data.get("btn_thr", 0.5))
            self.use_res = bool(data.get("use_res", True))
            self.game = str(data.get("game", self.game))
        else:
            self.net = CortexNet(n_buttons=self.nb).to(self.device).eval()
            self.ckpt_btn_map = list(range(self.nb))

        self.eye = eye
        self.s2 = None
        self.n = 0

    def _ensure_eye(self, n: int):
        if self.eye is None:
            self.eye = TriEye(self.device, batch_size=n, use_vjepa=True, use_cudagraph=(self.device.type == "cuda"))
        elif self.eye.bs != n:
            self.eye.reset(n)

    def reset(self, n: int):
        self.n = int(n)
        self._ensure_eye(self.n)
        self.eye.reset(self.n)
        self.scene_trk = EpisodicSceneTracker(self.n)
        self.view_mem = EpisodicViewMemory(self.n, self.device)
        self.work_mem = EpisodicWorkingMemory(self.n, self.device)
        self.place_g = VisualPlaceGraph(self.n)
        self.h = torch.zeros(1, self.n, self.net.gru_dim, device=self.device, dtype=torch.float32)
        self.prev_pad = np.zeros((self.n, 1 + self.nb), dtype=np.uint8)
        self.prev_pad[:, 0] = STILL
        self.frame_hist = [deque(maxlen=300) for _ in range(self.n)]
        self.btn_hold = np.zeros((self.n, self.nb), dtype=np.int32)
        self.loop_run = np.zeros(self.n, dtype=np.int32)
        self.prev_phi = np.zeros(self.n, dtype=np.float32)
        self.prev_dphi = np.zeros(self.n, dtype=np.float32)
        self.prev_haz = np.zeros(self.n, dtype=np.float32)
        self.last_s2_submit = 0.0
        self._R_np = self.net.polar_R().detach().cpu().numpy().astype(np.float32)
        if self.s2_url and self.s2 is None:
            self.s2 = _AsyncS2Worker(self.s2_url, self.game, self.buttons)
        self._warmup()

    @torch.no_grad()
    def _warmup(self):
        was_train = self.net.training
        self.net.eval()
        p0 = torch.zeros(self.n, 1, GRID_H * GRID_W, 768, device=self.device, dtype=torch.float16)
        c0 = torch.zeros(self.n, 1, 768, device=self.device, dtype=torch.float16)
        d0 = torch.zeros(self.n, 1, 4, GRID_H, GRID_W, device=self.device, dtype=torch.float16)
        vg0 = torch.zeros(self.n, 1, 1024, 8, 8, device=self.device, dtype=torch.float16)
        vp0 = torch.zeros(self.n, 1, 1024, device=self.device, dtype=torch.float16)
        vm0 = torch.zeros(self.n, 1, 1, GRID_H, GRID_W, device=self.device, dtype=torch.float16)
        pa0 = torch.zeros(self.n, 1, self.net.act_dim, device=self.device, dtype=torch.float32)
        ph0 = torch.zeros(self.n, 1, 6, device=self.device, dtype=torch.float32)
        g0 = torch.zeros(self.n, 1, GOAL_DIM, device=self.device, dtype=torch.float32)
        m0 = torch.zeros(self.n, MEM_SLOTS, MEM_DIM, device=self.device, dtype=torch.float16)
        mm0 = torch.ones(self.n, MEM_SLOTS, device=self.device, dtype=torch.bool)
        _ = self.net.forward_seq(
            p0, p0, c0, d0, vg0, vp0, vm0, pa0, ph0,
            h0=self.h, goal_emb=g0, mem_seq=m0, mem_mask=mm0, gain_x=self.gain_x, use_res=self.use_res,
        )
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        if was_train:
            self.net.train()

    def _build_s2_tensors(self, p: torch.Tensor):
        if self.s2 is None:
            return None, None, None, np.zeros(self.n, dtype=np.float32)
        g = self.s2.latest()
        if g is None:
            return None, None, None, np.zeros(self.n, dtype=np.float32)
        age = time.perf_counter() - g["ts"]
        decay = float(np.clip(1.0 - age / 4.0, 0.0, 1.0))
        if decay <= 0.0:
            return None, None, None, np.zeros(self.n, dtype=np.float32)
        active = g["ok"] * decay
        p_n = F.normalize(p.float(), dim=-1)  # (B, 300, 768)
        protos = torch.as_tensor(g["protos"], device=self.device, dtype=torch.float32)  # (B, 768)
        proto_sim = torch.bmm(p_n, protos.unsqueeze(-1)).squeeze(-1).clamp(0.0, 1.0).view(self.n, GRID_H, GRID_W)

        gx = torch.as_tensor(g["gx"], device=self.device, dtype=torch.float32).view(self.n, 1, 1)
        gy = torch.as_tensor(g["gy"], device=self.device, dtype=torch.float32).view(self.n, 1, 1)
        xx = self.net.xy_grid[0].unsqueeze(0)
        yy = self.net.xy_grid[1].unsqueeze(0)
        gauss = torch.exp(-((xx - gx) ** 2 + (yy - gy) ** 2) / (2.0 * 0.25 * 0.25))

        # Real-time 100 Hz DINOv3 visual tracking of S2's semantic target between async S2 updates!
        prior = torch.exp(-((xx - gx) ** 2 + (yy - gy) ** 2) / (2.0 * 0.45 * 0.45))
        track_score = (proto_sim * (0.35 + 0.65 * prior)).flatten(1) * 18.0
        txy = peak_soft_argmax(track_score, self.net.xy_grid, radius=2)  # (B, 2) in [-1, 1]
        gf_t = torch.as_tensor(g["gf"], device=self.device, dtype=torch.float32)
        gx_raw = gx.view(self.n)
        # When walking away/toward-camera (gf < 0) or sharp wall escape (|gx| > 0.75), follow S2 direction directly
        use_raw = (gf_t < 0.0) | (gx_raw.abs() > 0.75)
        sx = torch.where(use_raw, gx_raw, 0.5 * gx_raw + 0.5 * txy[:, 0])
        v_s2 = torch.stack([self.gain_x * sx, gf_t], dim=-1).cpu().numpy()

        act_t = torch.as_tensor(active, device=self.device, dtype=torch.float32)
        s2_map = torch.stack([proto_sim, gauss], dim=1) * act_t.view(self.n, 1, 1, 1)
        s2_vec_raw = np.concatenate([g["gx"][:, None], g["gy"][:, None], g["gf"][:, None], g["gb"]], axis=1)
        s2_vec = torch.as_tensor(s2_vec_raw, device=self.device, dtype=torch.float32) * act_t.view(self.n, 1)
        s2_cmd = {"v": v_s2, "b": g["gb"], "active": active}
        return s2_map, s2_vec, s2_cmd, active

    @torch.no_grad()
    def warm(self, frames: np.ndarray):
        obs = self.eye.step(frames, first=np.zeros(self.n, dtype=bool))
        _ = self.view_mem.step(obs["p"], obs["cls"], np.zeros(self.n, dtype=bool), obs["is_fade"])

    @torch.no_grad()
    def act(self, frames: np.ndarray, first: np.ndarray) -> np.ndarray:
        first = np.asarray(first, dtype=bool)
        if first.any():
            self.h[:, torch.as_tensor(first, device=self.device, dtype=torch.bool)] = 0.0
            self.prev_pad[first] = 0
            self.prev_pad[first, 0] = STILL
            self.btn_hold[first] = 0
            self.loop_run[first] = 0
            self.prev_phi[first] = 0.0
            self.prev_dphi[first] = 0.0
            self.prev_haz[first] = 0.0
            for b in np.flatnonzero(first):
                self.frame_hist[b].clear()
                if self.s2 is not None:
                    self.s2.clear_hist(int(b))

        obs = self.eye.step(frames, first=first)
        cls_np = obs["cls"].float().cpu().numpy()
        sc_ev, cur_depth = self.scene_trk.step(cls_np, obs["is_fade"], first, frames=frames)
        vis_map, view_nov = self.view_mem.step(obs["p"], obs["cls"], first, obs["is_fade"])
        cos16 = obs.get("cos16", np.zeros(self.n, dtype=np.float32))
        loop_sim = obs.get("loop_sim", cos16)
        stall_sim = np.maximum(cos16, loop_sim)
        self.loop_run = np.where((~obs["is_fade"]) & (loop_sim > 0.945), self.loop_run + 1, 0)
        pg = self.place_g.step(cls_np, obs["is_fade"], first | (sc_ev != 0), loop_trapped=(self.loop_run >= 12))

        if self.s2 is not None:
            for b in range(self.n):
                self.frame_hist[b].append(frames[b].copy())
                if sc_ev[b] != 0:
                    self.s2.clear_hist(b)
                if sc_ev[b] == 1 and cur_depth[b] >= 1 and self.scene_trk.last_trans_rgb[b] is not None:
                    self.s2.submit_goal_read(int(cur_depth[b]), [self.scene_trk.last_trans_rgb[b], frames[b]])
            now = time.perf_counter()
            if now - self.last_s2_submit >= self.s2.period_s:
                self.last_s2_submit = now
                from couch.brain.nav_graph import describe_tri_eye_state

                d0_np = obs["depth_map"][:, 0].float().cpu().numpy()
                dp_np = obs["dp"].float().cpu().numpy()
                clips, notes = [], []
                for b in range(self.n):
                    h_b = self.frame_hist[b]
                    if len(h_b) >= 200:
                        clips.append([h_b[-200], h_b[-50], h_b[-1]])
                    elif len(h_b) >= 20:
                        clips.append([h_b[-20], h_b[-10], h_b[-1]])
                    elif len(h_b) >= 2:
                        clips.append([h_b[0], h_b[len(h_b) // 2], h_b[-1]])
                    else:
                        clips.append([frames[b], frames[b], frames[b]])
                    g_txt = self.s2.get_scene_goal(int(cur_depth[b]))
                    g_note = f" ACTIVE LEVEL OBJECTIVE (read from screen): {g_txt}." if g_txt else ""
                    eye_desc, _ = describe_tri_eye_state(
                        d0_np[b], dp_patches=dp_np[b], loop_sim=float(loop_sim[b]), stuck_ticks=int(self.loop_run[b])
                    )
                    if self.scene_trk.at_entry[b] or (self.scene_trk.ticks_since_trans[b] <= 25 and cur_depth[b] >= 1):
                        notes.append(
                            f"Just entered new area (depth {cur_depth[b]}); DO NOT walk back into the entrance door you came through — push f=-1.0 toward camera to enter the room.{g_note} {eye_desc}"
                        )
                    else:
                        notes.append(f"Area depth {cur_depth[b]}.{g_note} {eye_desc}")
                self.s2.submit(clips, obs["p"].float().cpu().numpy(), notes)

        s2_map, s2_vec, s2_cmd, s2_active = self._build_s2_tensors(obs["p"])
        mapped_btns = np.zeros((self.n, self.net.n_buttons), dtype=np.uint8)
        for j, cj in enumerate(self.ckpt_btn_map):
            if cj >= 0:
                mapped_btns[:, cj] = self.prev_pad[:, 1 + j]
        mapped_pad = np.concatenate([self.prev_pad[:, :1], mapped_btns], axis=1)
        prev_act = encode_pad_vec(mapped_pad, self.net.n_buttons, self.device)
        phys_np = np.stack(
            [
                obs["sim4"],
                np.log1p(np.maximum(0.0, obs["vj_dyn"])),
                obs["is_fade"].astype(np.float32),
                np.clip(cur_depth.astype(np.float32) / 4.0, 0.0, 2.0),
                view_nov,
                stall_sim,
            ],
            axis=1,
        )
        phys = torch.as_tensor(phys_np, device=self.device, dtype=torch.float32)

        goal_emb = None
        if self.s2 is not None:
            g_arr = np.stack([encode_goal_str(self.s2.get_scene_goal(int(cur_depth[b]))) for b in range(self.n)], axis=0)
            goal_emb = torch.as_tensor(g_arr, device=self.device, dtype=torch.float32).unsqueeze(1)

        out8 = torch.as_tensor(
            np.stack(
                [
                    self.prev_phi,
                    self.prev_dphi,
                    self.prev_haz,
                    loop_sim,
                    stall_sim,
                    np.zeros(self.n, dtype=np.float32),
                    pg["place_dead"],
                    pg["place_nov"],
                ],
                axis=1,
            ),
            device=self.device,
            dtype=torch.float32,
        )
        mem_seq, mem_mask, _ = self.work_mem.step(
            obs["cls"], obs["vj_pool"], obs["depth_map"], prev_act, out8, first, obs["is_fade"], is_event=(sc_ev != 0) | (self.loop_run == 12)
        )

        out = self.net.forward_seq(
            obs["p"].unsqueeze(1),
            obs["dp"].unsqueeze(1),
            obs["cls"].unsqueeze(1),
            obs["depth_map"].unsqueeze(1),
            obs["vj_grid"].unsqueeze(1),
            obs["vj_pool"].unsqueeze(1),
            vis_map.unsqueeze(1),
            prev_act.unsqueeze(1),
            phys.unsqueeze(1),
            h0=self.h,
            s2_map=None if s2_map is None else s2_map.unsqueeze(1),
            s2_vec=None if s2_vec is None else s2_vec.unsqueeze(1),
            goal_emb=goal_emb,
            mem_seq=mem_seq,
            mem_mask=mem_mask,
            gain_x=self.gain_x,
            use_res=self.use_res,
        )
        self.h = out["h_last"].detach().clone()
        cur_phi = out["phi"][:, 0].cpu().numpy().astype(np.float32)
        cur_haz = torch.sigmoid(out["haz_logit"][:, 0]).cpu().numpy().astype(np.float32)
        lit_m = ~obs["is_fade"]
        self.prev_dphi = np.where(lit_m, cur_phi - self.prev_phi, 0.0)
        self.prev_phi = np.where(lit_m, cur_phi, self.prev_phi)
        self.prev_haz = np.where(lit_m, cur_haz, self.prev_haz)

        # Fast System 1 (CortexNet, >=10 Hz) ALWAYS owns motor output (s2_map & s2_vec condition it neurally!)
        # Zero hardcoded 1 Hz motor override — preserves superhuman 10 Hz reflexes in SM64, Elden Ring, and Fortnite.
        mu_v = out["mu_v"][:, 0].cpu().numpy()
        R_np = self._R_np
        if self.deterministic:
            v_exec = mu_v
        else:
            std = self.net.log_std_v.clamp(-2.2, -1.0).exp().detach().cpu().numpy()
            v_exec = np.clip(mu_v + self.rng.normal(0.0, std, size=mu_v.shape).astype(np.float32), -1.0, 1.0)
        cells = v_to_cells(v_exec, R_np)

        raw_bp = torch.sigmoid(out["btn_logits"][:, 0]).cpu().numpy()
        bp = np.zeros((self.n, self.nb), dtype=np.float32)
        for j, cj in enumerate(self.ckpt_btn_map):
            if cj >= 0:
                bp[:, j] = raw_bp[:, cj]

        if self.deterministic:
            btns = ((bp >= self.btn_thr) & self.allowed[None, :]).astype(np.uint8)
        else:
            btns = ((self.rng.random(bp.shape) < bp) & self.allowed[None, :]).astype(np.uint8)
        btns = enforce_opposite_buttons(btns, bp, self.buttons)
        self.btn_hold = np.where(btns > 0, self.btn_hold + 1, 0)

        pad = np.concatenate([cells[:, None], btns], axis=1).astype(np.uint8)
        self.prev_pad = pad.copy()
        return pad

    def observe(self, executed_pad: np.ndarray):
        self.prev_pad = np.asarray(executed_pad, dtype=np.uint8).copy()

    def close(self):
        if self.s2 is not None:
            self.s2.close()
            self.s2 = None


class CortexS2Arm(CortexArm):
    """Mode B arm for scripts/gate.py: frozen >=10 Hz System 1 + non-blocking $0 local async S2Mind."""

    def __init__(self, ckpt=None, buttons=(), allowed=None, device="cuda:0", seed=0, s2_url="http://127.0.0.1:8791"):
        super().__init__(ckpt=ckpt, buttons=buttons, allowed=allowed, device=device, seed=seed, s2_url=s2_url)

    def reset(self, n: int):
        super().reset(n)
        if self.s2 is not None:
            self.s2.period_s = 1.0  # brisk 1 Hz non-blocking async guidance (still zero blocking on >=10 Hz loop!)
