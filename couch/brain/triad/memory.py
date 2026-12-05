from collections import deque

import numpy as np
import torch
import torch.nn.functional as F

from couch.brain.hud_sense import FastGpuHud

GRID_H, GRID_W = 15, 20
MODES = ("APPROACH", "JUMP_TO", "INTERACT", "CONFIRM", "SCAN_LEFT", "SCAN_RIGHT", "RETREAT")
MODE_TO_IDX = {m: i for i, m in enumerate(MODES)}
OUTCOMES = (
    "NONE",
    "REACHED",
    "SCENE_CHANGED",
    "HUD_GAIN",
    "DIALOG_LOCKED",
    "BLOCKED",
    "SLID_BACK",
    "HAZARD_HURT",
    "TARGET_LOST",
    "TIMEOUT",
)


def _patch_3x3_descriptors(p_grid: torch.Tensor) -> torch.Tensor:
    """Build distinctive 3x3 context-blended unit descriptors on (B, H, W, D)."""
    p_u = F.normalize(p_grid.float(), dim=-1)
    # 3x3 spatial average captures edges/boundaries (doorframes, bridges, arches, bosses)
    x = p_u.permute(0, 3, 1, 2)
    ctx = F.avg_pool2d(x, kernel_size=3, stride=1, padding=1).permute(0, 2, 3, 1)
    desc = 0.60 * p_u + 0.40 * F.normalize(ctx, dim=-1)
    return F.normalize(desc, dim=-1)


class PatchTracker:
    """Fast-forward DINOv3 visual landmark tracker eliminating System-2 latency drift.

    Keeps a short rolling ring of live 15x20 patch descriptors. When System 2 replies
    with a target (x, y) referencing an earlier frame t_req (e.g. 1.2s ago), bind()
    extracts the 3x3 descriptor at t_req and fast-forward tracks it across all
    intermediate frames up to t_now in <0.5 ms so System 1 locks onto the exact
    live pixel position with zero lag drift.
    """

    def __init__(self, n: int, device: torch.device, ring_len: int = 36):
        self.n = int(n)
        self.device = torch.device(device)
        self.ring_len = int(ring_len)
        rr = torch.arange(GRID_H, device=self.device, dtype=torch.float32)[:, None].expand(GRID_H, GRID_W)
        cc = torch.arange(GRID_W, device=self.device, dtype=torch.float32)[None, :].expand(GRID_H, GRID_W)
        self.rr = rr
        self.cc = cc
        self.reset()

    def reset(self, mask: np.ndarray | None = None):
        if mask is None or not hasattr(self, "active"):
            self.active = np.zeros(self.n, dtype=bool)
            self.mode = np.zeros(self.n, dtype=np.int64)
            self.goal_desc = torch.zeros(self.n, 768, device=self.device, dtype=torch.float32)
            self.cur_r = np.full(self.n, GRID_H * 0.5, dtype=np.float32)
            self.cur_c = np.full(self.n, GRID_W * 0.5, dtype=np.float32)
            self.start_r = np.full(self.n, GRID_H * 0.5, dtype=np.float32)
            self.start_c = np.full(self.n, GRID_W * 0.5, dtype=np.float32)
            self.start_depth = np.zeros(self.n, dtype=np.float32)
            self.conf = np.zeros(self.n, dtype=np.float32)
            self.lost_cnt = np.zeros(self.n, dtype=np.int32)
            self.commit_ticks = np.full(self.n, 35, dtype=np.int32)
            self.elapsed = np.zeros(self.n, dtype=np.int32)
            self.desc_str = [""] * self.n
            self.rings: list[deque[tuple[int, torch.Tensor, torch.Tensor]]] = [
                deque(maxlen=self.ring_len) for _ in range(self.n)
            ]
            self.last_heatmap = torch.zeros(self.n, GRID_H, GRID_W, device=self.device, dtype=torch.float32)
            return

        m = np.asarray(mask, dtype=bool)
        for b in np.flatnonzero(m):
            self.active[b] = False
            self.mode[b] = 0
            self.goal_desc[b].zero_()
            self.cur_r[b] = GRID_H * 0.5
            self.cur_c[b] = GRID_W * 0.5
            self.conf[b] = 0.0
            self.lost_cnt[b] = 0
            self.elapsed[b] = 0
            self.desc_str[b] = ""
            self.rings[b].clear()
            self.last_heatmap[b].zero_()

    @torch.no_grad()
    def _track_single(self, b: int, desc_grid: torch.Tensor, sigma: float = 3.2) -> tuple[float, float, float, torch.Tensor]:
        # desc_grid: (H, W, D) unit norm
        sim = torch.einsum("hwd,d->hw", desc_grid, self.goal_desc[b])
        d2 = (self.rr - float(self.cur_r[b])) ** 2 + (self.cc - float(self.cur_c[b])) ** 2
        prior = torch.exp(-0.5 * d2 / (sigma * sigma))
        score = 0.60 * sim + 0.40 * sim * prior
        g_max, g_idx = sim.reshape(-1).max(dim=0)
        s_max, s_idx = score.reshape(-1).max(dim=0)

        # Global re-lock if target re-enters view strongly elsewhere
        if float(g_max) > 0.72 and float(g_max) - float(sim.reshape(-1)[s_idx]) > 0.14:
            idx = int(g_idx)
            conf = float(g_max)
            hm = F.softmax((sim.reshape(-1) * 14.0), dim=0).view(GRID_H, GRID_W)
        else:
            idx = int(s_idx)
            conf = float(sim.reshape(-1)[idx])
            hm = F.softmax((score.reshape(-1) * 14.0), dim=0).view(GRID_H, GRID_W)

        r = float((hm * self.rr).sum())
        c = float((hm * self.cc).sum())
        return r, c, conf, hm

    @torch.no_grad()
    def push_and_track(
        self,
        tick: int,
        p_raw: torch.Tensor,
        depth_n: torch.Tensor,
        first: np.ndarray,
    ) -> dict:
        first = np.asarray(first, dtype=bool)
        if first.any():
            self.reset(first)

        b_sz = p_raw.shape[0]
        p_grid = p_raw.view(b_sz, GRID_H, GRID_W, -1)
        desc = _patch_3x3_descriptors(p_grid)  # (B, H, W, 768)
        d_f = depth_n.float()

        hm_out = torch.zeros(b_sz, GRID_H, GRID_W, device=self.device, dtype=torch.float32)
        reached = np.zeros(b_sz, dtype=bool)
        lost = np.zeros(b_sz, dtype=bool)

        for b in range(b_sz):
            self.rings[b].append((int(tick), desc[b].half(), d_f[b].half()))
            if not self.active[b]:
                continue
            self.elapsed[b] += 1
            m_name = MODES[int(self.mode[b])]
            if m_name in ("SCAN_LEFT", "SCAN_RIGHT", "CONFIRM", "RETREAT"):
                # Directional/modal modes have no receding patch landmark to track
                self.conf[b] = 1.0
                if m_name == "RETREAT":
                    self.cur_r[b] = max(float(self.start_r[b]), GRID_H * 0.90)
                    self.cur_c[b] = float(self.start_c[b])
                else:
                    self.cur_r[b] = GRID_H * 0.5
                    if m_name == "SCAN_LEFT":
                        self.cur_c[b] = 1.5
                    elif m_name == "SCAN_RIGHT":
                        self.cur_c[b] = GRID_W - 2.5
                    else:
                        self.cur_c[b] = GRID_W * 0.5
                d2 = (self.rr - self.cur_r[b]) ** 2 + (self.cc - self.cur_c[b]) ** 2
                hm_out[b] = F.softmax((-0.5 * d2 / 4.0).reshape(-1), dim=0).view(GRID_H, GRID_W)
                continue

            r, c, conf, hm = self._track_single(b, desc[b])
            self.cur_r[b] = r
            self.cur_c[b] = c
            self.conf[b] = conf
            hm_out[b] = hm

            if conf < 0.52:
                self.lost_cnt[b] += 1
            else:
                self.lost_cnt[b] = 0

            # Arrival check: target moved close to Mario's feet/lower-center or depth jumped much nearer
            ri = int(np.clip(round(r), 0, GRID_H - 1))
            ci = int(np.clip(round(c), 0, GRID_W - 1))
            cur_d = float(d_f[b, ri, ci])
            if (
                m_name in ("APPROACH", "JUMP_TO", "INTERACT")
                and self.elapsed[b] >= 6
                and conf >= 0.55
            ):
                near_avatar = (abs(c / GRID_W - 0.5) < 0.16) and (r / GRID_H > 0.68)
                depth_closed = (cur_d - float(self.start_depth[b])) > 0.85 and (r / GRID_H > 0.56)
                if near_avatar or depth_closed:
                    reached[b] = True

            if self.lost_cnt[b] >= 6:
                lost[b] = True

        self.last_heatmap = hm_out
        tx = np.clip((self.cur_c + 0.5) / GRID_W, 0.0, 1.0).astype(np.float32)
        ty = np.clip((self.cur_r + 0.5) / GRID_H, 0.0, 1.0).astype(np.float32)
        return {
            "desc": desc,
            "heatmap": hm_out,
            "tx": tx,
            "ty": ty,
            "conf": self.conf.copy(),
            "reached": reached,
            "lost": lost,
            "active": self.active.copy(),
            "mode": self.mode.copy(),
        }

    @torch.no_grad()
    def bind_subgoal(
        self,
        b: int,
        req_tick: int,
        mode_str: str,
        x: float,
        y: float,
        commit_s: float = 3.5,
        target_desc: str = "",
    ) -> bool:
        b = int(b)
        mode_idx = MODE_TO_IDX.get(str(mode_str).upper(), 0)
        self.mode[b] = mode_idx
        self.commit_ticks[b] = int(np.clip(round(float(commit_s) * 10.0), 15, 60))
        self.elapsed[b] = 0
        self.lost_cnt[b] = 0
        self.desc_str[b] = str(target_desc)[:64]

        r0 = float(np.clip(y, 0.02, 0.98) * GRID_H - 0.5)
        c0 = float(np.clip(x, 0.02, 0.98) * GRID_W - 0.5)
        if MODES[mode_idx] == "RETREAT":
            r0 = max(r0, GRID_H * 0.90)
            self.commit_ticks[b] = int(np.clip(self.commit_ticks[b], 15, 25))
        self.cur_r[b] = r0
        self.cur_c[b] = c0
        self.start_r[b] = r0
        self.start_c[b] = c0
        self.active[b] = True

        if MODES[mode_idx] in ("SCAN_LEFT", "SCAN_RIGHT", "CONFIRM", "RETREAT"):
            self.conf[b] = 1.0
            d2 = (self.rr - self.cur_r[b]) ** 2 + (self.cc - self.cur_c[b]) ** 2
            self.last_heatmap[b] = F.softmax((-0.5 * d2 / 4.0).reshape(-1), dim=0).view(GRID_H, GRID_W)
            return True

        ring = self.rings[b]
        if not ring:
            self.active[b] = False
            return False

        # Find exact stored frame closest to req_tick, then fast-forward track to t_now
        best_idx = 0
        best_gap = 10**9
        for idx, (tk, _, _) in enumerate(ring):
            gap = abs(tk - int(req_tick))
            if gap < best_gap:
                best_gap = gap
                best_idx = idx

        _, d_req, dep_req = ring[best_idx]
        ri = int(np.clip(round(r0), 0, GRID_H - 1))
        ci = int(np.clip(round(c0), 0, GRID_W - 1))
        self.goal_desc[b] = d_req[ri, ci].float()
        self.start_depth[b] = float(dep_req[ri, ci])
        self.conf[b] = 1.0

        # Fast-forward through all frames observed while System 2 was thinking
        for idx in range(best_idx + 1, len(ring)):
            _, d_step, _ = ring[idx]
            r, c, conf, hm = self._track_single(b, d_step.float(), sigma=3.6)
            self.cur_r[b] = r
            self.cur_c[b] = c
            self.conf[b] = conf
            self.last_heatmap[b] = hm

        return True

    def clear(self, b: int):
        b = int(b)
        self.active[b] = False
        self.elapsed[b] = 0
        self.lost_cnt[b] = 0
        self.conf[b] = 0.0


class EpisodicWorkingMemory:
    """D087-strict neural keyframe working memory spanning entire 5-10 min episodes.

    Zero 3D coordinates, zero SLAM, zero explicit graphs. Stores unit-norm DINOv3
    view/target embeddings + pure-pixel outcome tags and attends over them every tick
    to produce [bad_map, revisit_map, good_map] spatial channels and scene summary.
    """

    META_DIM = 10  # [blocked, dialog_locked, slid_back, hurt, water, scene_chg, hud_gain, reached, is_bad, is_good]

    def __init__(self, n: int, device: torch.device, cap: int = 192, d_emb: int = 768):
        self.n = int(n)
        self.device = torch.device(device)
        self.cap = int(cap)
        self.d_emb = int(d_emb)
        self.reset()

    def reset(self, mask: np.ndarray | None = None):
        if mask is None or not hasattr(self, "k_cls"):
            self.k_cls = torch.zeros(self.n, self.cap, self.d_emb, device=self.device, dtype=torch.float16)
            self.k_patch = torch.zeros(self.n, self.cap, self.d_emb, device=self.device, dtype=torch.float16)
            self.v_meta = torch.zeros(self.n, self.cap, self.META_DIM, device=self.device, dtype=torch.float32)
            self.slot_tick = torch.full((self.n, self.cap), -1, device=self.device, dtype=torch.int32)
            self.ptr = np.zeros(self.n, dtype=np.int32)
            self.size = np.zeros(self.n, dtype=np.int32)
            self.last_write_cls = torch.zeros(self.n, self.d_emb, device=self.device, dtype=torch.float32)
            self.last_write_tick = np.full(self.n, -999, dtype=np.int32)
            return

        m = np.asarray(mask, dtype=bool)
        if m.any():
            mt = torch.as_tensor(m, device=self.device, dtype=torch.bool)
            self.k_cls[mt].zero_()
            self.k_patch[mt].zero_()
            self.v_meta[mt].zero_()
            self.slot_tick[mt] = -1
            self.last_write_cls[mt].zero_()
            self.ptr[m] = 0
            self.size[m] = 0
            self.last_write_tick[m] = -999

    @torch.no_grad()
    def write_slot(
        self,
        b: int,
        tick: int,
        cls_u: torch.Tensor,
        patch_u: torch.Tensor,
        outcome: str = "NONE",
        force: bool = False,
    ):
        b = int(b)
        if not force and self.size[b] > 0:
            sim_last = float((cls_u * self.last_write_cls[b]).sum())
            if sim_last > 0.89 and (tick - int(self.last_write_tick[b])) < 18:
                return

        idx = int(self.ptr[b]) % self.cap
        self.k_cls[b, idx] = cls_u.half()
        self.k_patch[b, idx] = patch_u.half()
        meta = torch.zeros(self.META_DIM, device=self.device, dtype=torch.float32)
        if outcome == "BLOCKED":
            meta[0] = 1.0
            meta[8] = 1.0
        elif outcome == "DIALOG_LOCKED":
            meta[1] = 1.0
            meta[8] = 1.0
        elif outcome == "SLID_BACK":
            meta[2] = 1.0
            meta[8] = 1.0
        elif outcome == "HAZARD_HURT":
            meta[3] = 1.0
            meta[4] = 1.0
            meta[8] = 1.0
        elif outcome == "SCENE_CHANGED":
            meta[5] = 1.0
            meta[9] = 1.0
        elif outcome == "HUD_GAIN":
            meta[6] = 1.0
            meta[9] = 1.0
        elif outcome == "REACHED":
            meta[7] = 1.0
            meta[9] = 1.0

        self.v_meta[b, idx] = meta
        self.slot_tick[b, idx] = int(tick)
        self.ptr[b] = (idx + 1) % self.cap
        self.size[b] = min(self.cap, int(self.size[b]) + 1)
        self.last_write_cls[b] = cls_u.float()
        self.last_write_tick[b] = int(tick)

    @torch.no_grad()
    def query(
        self,
        tick: int,
        cls_u: torch.Tensor,
        desc_grid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return spatial memory maps (B, 3, 15, 20) [bad, revisit, good] & scene summary (B, 12)."""
        b_sz = cls_u.shape[0]
        maps = torch.zeros(b_sz, 3, GRID_H, GRID_W, device=self.device, dtype=torch.float32)
        summary = torch.zeros(b_sz, 12, device=self.device, dtype=torch.float32)

        p_flat = desc_grid.view(b_sz, GRID_H * GRID_W, self.d_emb)
        for b in range(b_sz):
            sz = int(self.size[b])
            if sz == 0:
                continue
            kc = self.k_cls[b, :sz].float()  # (S, D)
            kp = self.k_patch[b, :sz].float()  # (S, D)
            vm = self.v_meta[b, :sz]  # (S, 10)
            age = (int(tick) - self.slot_tick[b, :sz]).clamp_min(0).float()

            # Scene similarity across episode history
            s_sim = (kc @ cls_u[b].float()).clamp(0.0, 1.0)  # (S,)
            old_mask = age >= 15.0  # exclude immediate 1.5s frames from revisit familiarity
            fam_max = float(s_sim[old_mask].max()) if old_mask.any() else 0.0
            rec_w = F.softmax((s_sim * 12.0), dim=0)
            summary[b, 0] = fam_max
            summary[b, 1] = min(1.0, float(sz) / float(self.cap))
            summary[b, 2:12] = (rec_w[:, None] * vm).sum(dim=0)

            # Patch-level cross-attention against stored episode outcomes
            psim = (p_flat[b] @ kp.T).clamp(0.0, 1.0)  # (300, S)
            ctx_w = (0.35 + 0.65 * s_sim).unsqueeze(0)  # emphasize memories from similar scenes

            # Bad/dead-end map (locked doors, walls, slippery slopes, hazards)
            bad_w = vm[:, 8]  # (S,)
            if float(bad_w.sum()) > 0.0:
                bad_score = ((psim - 0.62).clamp_min(0.0) / 0.38) * ctx_w * bad_w.unsqueeze(0)
                maps[b, 0] = bad_score.max(dim=1).values.view(GRID_H, GRID_W)

            # Revisit / recently-traversed map (suppresses revolving-door backtracking!)
            rev_w = ((age >= 20.0) & (age <= 450.0) & (vm[:, 9] == 0.0)).float()
            if float(rev_w.sum()) > 0.0:
                rev_score = ((psim - 0.72).clamp_min(0.0) / 0.28) * ctx_w * rev_w.unsqueeze(0)
                maps[b, 1] = rev_score.max(dim=1).values.view(GRID_H, GRID_W)

            # Good/frontier-breakthrough map
            good_w = vm[:, 9]
            if float(good_w.sum()) > 0.0:
                good_score = ((psim - 0.62).clamp_min(0.0) / 0.38) * ctx_w * good_w.unsqueeze(0)
                maps[b, 2] = good_score.max(dim=1).values.view(GRID_H, GRID_W)

        return maps, summary


class PixelOutcomeSensor:
    """100% pure-pixel event & subgoal outcome classifier (H1 & H6 strict)."""

    def __init__(self, game: str, n: int, device: torch.device, stall_thr: float = 0.962):
        self.game = str(game)
        self.n = int(n)
        self.device = torch.device(device)
        self.stall_thr = float(stall_thr)
        self.hud = FastGpuHud(game, n, device, hud_stride=2, meter_stride=4)
        self.reset()

    def close(self):
        self.hud.close()

    def reset(self, mask: np.ndarray | None = None):
        self.hud.reset(mask)
        if mask is None or not hasattr(self, "stall_cnt"):
            self.stall_cnt = np.zeros(self.n, dtype=np.int32)
            self.in_fade = np.zeros(self.n, dtype=bool)
            self.fade_ticks = np.zeros(self.n, dtype=np.int32)
            self.fade_min_lum = np.full(self.n, 255.0, dtype=np.float32)
            self.fade_max_lum = np.zeros(self.n, dtype=np.float32)
            self.awaiting_post_fade = np.zeros(self.n, dtype=bool)
            self.post_fade_wait = np.zeros(self.n, dtype=np.int32)
            self.pending_fade_extreme = np.zeros(self.n, dtype=bool)
            self.pre_fade_cls = torch.zeros(self.n, 768, device=self.device, dtype=torch.float32)
            self.last_bright_cls = torch.zeros(self.n, 768, device=self.device, dtype=torch.float32)
            self.has_bright = np.zeros(self.n, dtype=bool)
            self.prev_cls = torch.zeros(self.n, 768, device=self.device, dtype=torch.float32)
            self.has_prev = np.zeros(self.n, dtype=bool)
            self.sub_start_cls = torch.zeros(self.n, 768, device=self.device, dtype=torch.float32)
            self.sub_min_sim = np.ones(self.n, dtype=np.float32)
            self.sub_had_dialog = np.zeros(self.n, dtype=bool)
            self.dialog_active = np.zeros(self.n, dtype=bool)
            self.dialog_grace = np.zeros(self.n, dtype=np.int32)
            self.post_scene_cool = np.zeros(self.n, dtype=np.int32)
            self.water_cnt = np.zeros(self.n, dtype=np.int32)
            self.in_water_state = np.zeros(self.n, dtype=bool)
            return

        m = np.asarray(mask, dtype=bool)
        if m.any():
            mt = torch.as_tensor(m, device=self.device, dtype=torch.bool)
            self.stall_cnt[m] = 0
            self.in_fade[m] = False
            self.fade_ticks[m] = 0
            self.fade_min_lum[m] = 255.0
            self.fade_max_lum[m] = 0.0
            self.awaiting_post_fade[m] = False
            self.post_fade_wait[m] = 0
            self.pending_fade_extreme[m] = False
            self.pre_fade_cls[mt].zero_()
            self.last_bright_cls[mt].zero_()
            self.has_bright[m] = False
            self.prev_cls[mt].zero_()
            self.has_prev[m] = False
            self.sub_start_cls[mt].zero_()
            self.sub_min_sim[m] = 1.0
            self.sub_had_dialog[m] = False
            self.dialog_active[m] = False
            self.dialog_grace[m] = 0
            self.post_scene_cool[m] = 0
            self.water_cnt[m] = 0
            self.in_water_state[m] = False

    def start_subgoal(self, b: int, cls_u: torch.Tensor):
        b = int(b)
        self.sub_start_cls[b] = cls_u.float()
        self.sub_min_sim[b] = 1.0
        self.sub_had_dialog[b] = False
        self.stall_cnt[b] = 0

    @torch.no_grad()
    def step(
        self,
        frames_np: np.ndarray,
        frames_gpu: torch.Tensor,
        cls_u: torch.Tensor,
        sim4: np.ndarray,
        loop_sim: np.ndarray,
        first: np.ndarray,
        tracker: PatchTracker,
        track_out: dict,
    ) -> dict:
        first = np.asarray(first, dtype=bool)
        if first.any():
            self.reset(first)

        lum = frames_np.mean(axis=(1, 2, 3))
        is_fade = (lum < 14.0) | (lum > 242.0)
        hud = self.hud.step(frames_np, frames_gpu, first, is_fade)

        scene_changed = np.zeros(self.n, dtype=bool)
        dialog_locked = np.zeros(self.n, dtype=bool)
        blocked = np.zeros(self.n, dtype=bool)
        slid_back = np.zeros(self.n, dtype=bool)
        hazard_hurt = np.zeros(self.n, dtype=bool)
        hud_gain = (hud["obj_pos"] > 0) | (hud["prog_pos"] > 0)

        for b in range(self.n):
            if first[b]:
                self.prev_cls[b] = cls_u[b].float()
                self.sub_start_cls[b] = cls_u[b].float()
                self.has_prev[b] = True
                if 38.0 <= float(lum[b]) <= 235.0:
                    self.last_bright_cls[b] = cls_u[b].float()
                    self.has_bright[b] = True
                continue

            if self.post_scene_cool[b] > 0:
                self.post_scene_cool[b] -= 1

            lum_b = float(lum[b])
            clean_bright = 38.0 <= lum_b <= 235.0

            # Fade-based (black iris/fade & white portal/painting fade) & cut-based scene transition detection
            if is_fade[b]:
                if not self.in_fade[b]:
                    self.in_fade[b] = True
                    self.fade_ticks[b] = 1
                    self.fade_min_lum[b] = lum_b
                    self.fade_max_lum[b] = lum_b
                    self.pre_fade_cls[b] = self.last_bright_cls[b].clone() if self.has_bright[b] else self.prev_cls[b].clone()
                else:
                    self.fade_ticks[b] += 1
                    self.fade_min_lum[b] = min(float(self.fade_min_lum[b]), lum_b)
                    self.fade_max_lum[b] = max(float(self.fade_max_lum[b]), lum_b)
                self.awaiting_post_fade[b] = False
                self.post_fade_wait[b] = 0
            else:
                if self.in_fade[b]:
                    if self.fade_ticks[b] >= 2:
                        self.awaiting_post_fade[b] = True
                        self.post_fade_wait[b] = 0
                        self.pending_fade_extreme[b] = bool(
                            self.fade_ticks[b] >= 3
                            and (float(self.fade_min_lum[b]) < 5.0 or float(self.fade_max_lum[b]) > 248.0)
                        )
                    self.in_fade[b] = False
                    self.fade_ticks[b] = 0

                if self.awaiting_post_fade[b]:
                    self.post_fade_wait[b] += 1
                    if clean_bright or self.post_fade_wait[b] >= 5:
                        sim_pre = float((cls_u[b].float() * self.pre_fade_cls[b]).sum())
                        if bool(self.pending_fade_extreme[b]) or sim_pre < 0.84:
                            scene_changed[b] = True
                            self.post_scene_cool[b] = 15
                        self.awaiting_post_fade[b] = False
                        self.post_fade_wait[b] = 0
                        self.pending_fade_extreme[b] = False
                elif self.has_prev[b] and self.post_scene_cool[b] == 0:
                    sim_step = float((cls_u[b].float() * self.prev_cls[b]).sum())
                    if sim_step < 0.42 and not hud["text_box"][b]:
                        scene_changed[b] = True
                        self.post_scene_cool[b] = 15

            if clean_bright and (not self.awaiting_post_fade[b]):
                self.last_bright_cls[b] = cls_u[b].float()
                self.has_bright[b] = True

            # Track subgoal displacement & locked-dialog rejection
            sim_start = float((cls_u[b].float() * self.sub_start_cls[b]).sum())
            self.sub_min_sim[b] = min(float(self.sub_min_sim[b]), sim_start)

            tb = bool(hud["text_box"][b])
            if tb:
                self.sub_had_dialog[b] = True
                self.dialog_grace[b] = 12
                self.stall_cnt[b] = 0
            elif self.dialog_active[b] and not tb:
                # Dialog just finished: grant grace period so camera return never triggers false BLOCKED,
                # and let System 2 read the actual message rather than falsely calling NPC dialogs DIALOG_LOCKED!
                self.dialog_grace[b] = 12
                self.stall_cnt[b] = 0
            elif self.dialog_grace[b] > 0:
                self.dialog_grace[b] -= 1
            self.dialog_active[b] = tb

            # Stall / blockage (background DINOv3 invariant to avatar/muzzle; muted during fades/dialogs/grace)
            is_confirming = bool(tracker.active[b]) and (MODES[int(tracker.mode[b])] == "CONFIRM")
            stalled_now = (
                (float(sim4[b]) > self.stall_thr)
                and (not is_fade[b])
                and (not tb)
                and (not is_confirming)
                and (self.dialog_grace[b] == 0)
            )
            if stalled_now:
                self.stall_cnt[b] += 1
            else:
                self.stall_cnt[b] = max(0, int(self.stall_cnt[b]) - 1)
            if self.stall_cnt[b] >= 14:
                blocked[b] = True
                self.stall_cnt[b] = 0

            # Hazard / water / hurt / death: fire on RISING EDGE of hub-water entry or actual damage/death
            # (never spam HAZARD_HURT every 0.6s while already swimming out toward shore!)
            in_water_now = bool(hud["health_vis"][b]) and (not bool(hud["stage_hud"][b]))
            if bool(hud["dead"][b]) or float(hud["hurt"][b]) > 0.0:
                hazard_hurt[b] = True
            elif in_water_now:
                self.water_cnt[b] += 1
                if self.water_cnt[b] >= 3 and (not self.in_water_state[b]):
                    self.in_water_state[b] = True
                    hazard_hurt[b] = True
            else:
                self.water_cnt[b] = 0
                self.in_water_state[b] = False

            # True slide-back / bounce-back invariant:
            # Must move substantially away from sub_start_cls (< 0.80), then SNAP BACK to sub_start_cls (+0.10 rise & > 0.86)
            if (
                tracker.active[b]
                and tracker.elapsed[b] >= 18
                and MODES[int(tracker.mode[b])] in ("APPROACH", "JUMP_TO")
                and not is_fade[b]
                and not tb
            ):
                if float(self.sub_min_sim[b]) < 0.80 and sim_start > 0.86 and (sim_start - float(self.sub_min_sim[b])) > 0.10:
                    slid_back[b] = True

            if not is_fade[b]:
                self.prev_cls[b] = cls_u[b].float()
                self.has_prev[b] = True

        # Determine per-body terminal subgoal event (highest priority first)
        events = ["NONE"] * self.n
        for b in range(self.n):
            if hud_gain[b]:
                events[b] = "HUD_GAIN"
            elif scene_changed[b]:
                events[b] = "SCENE_CHANGED"
            elif hazard_hurt[b]:
                events[b] = "HAZARD_HURT"
            elif dialog_locked[b]:
                events[b] = "DIALOG_LOCKED"
            elif blocked[b]:
                events[b] = "BLOCKED"
            elif slid_back[b]:
                events[b] = "SLID_BACK"
            elif track_out["reached"][b]:
                events[b] = "REACHED"
            elif track_out["lost"][b]:
                events[b] = "TARGET_LOST"
            elif tracker.active[b] and tracker.elapsed[b] >= tracker.commit_ticks[b]:
                events[b] = "TIMEOUT"

        return {
            "events": events,
            "hud": hud,
            "is_fade": is_fade | self.awaiting_post_fade,
            "scene_changed": scene_changed,
            "dialog_locked": dialog_locked,
            "blocked": blocked,
            "slid_back": slid_back,
            "hazard_hurt": hazard_hurt,
            "hud_gain": hud_gain,
            "text_box": hud["text_box"],
        }
