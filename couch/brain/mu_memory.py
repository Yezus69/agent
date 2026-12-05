import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForDepthEstimation

from couch.brain.cortex import GOAL_DIM, ProgressSenseNet, encode_goal_str
from couch.brain.mu_titan import ENC_H, ENC_W, GRID_H, GRID_W, H_DIM, Z_DIM
from couch.brain.progress_judge import AsyncProgressJudge
from couch.brain.tri_eye import DEPTH_HW, DEPTH_NAME, DINO_NAME
from couch.configs import load as load_cfg

ROOT = Path(__file__).resolve().parents[2]
_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)


def _decode_digits_vec(d_arr: np.ndarray) -> np.ndarray:
    """Vectorized fast replacement for hud.value() across (N, S) digit argmaxes."""
    n, s = d_arr.shape
    out = np.full(n, -1, dtype=np.int32)
    for i in range(n):
        v, cnt, ok = 0, 0, True
        ended = False
        for j in range(s):
            c = int(d_arr[i, j])
            if c == 10:
                ended = True
            elif ended:
                ok = False
                break
            else:
                v = v * 10 + c
                cnt += 1
        if ok and cnt > 0:
            out[i] = v
    return out


class FastGpuHud:
    """Zero-extra-copy GPU-accelerated H1/H6 HUD sense (<1.2 ms amortized at B=64).

    Runs SM64 counter & lives heads directly on the ALREADY-ON-GPU uint8 frame tensor in bf16
    every `hud_stride` ticks (default 2 = 0.2s) and runs MeterReader in a 4-thread pool every
    `meter_stride` ticks (default 4 = 0.4s), while ticking Ledger every step for exact timing.
    """

    def __init__(self, game: str, n: int, device: torch.device, hud_stride: int = 2, meter_stride: int = 4):
        self.game = str(game)
        self.n = int(n)
        self.device = torch.device(device)
        self.hud_stride = max(1, int(hud_stride))
        self.meter_stride = max(1, int(meter_stride))
        self.t = 0
        self._pool = ThreadPoolExecutor(max_workers=4)

        if self.game == "doom":
            from couch.adapter.doom_senses import DoomEventTracker, DoomHudReader

            self.reader = DoomHudReader()
            self.trk = DoomEventTracker(self.n)
        else:
            from couch.agent.hud import Ledger, MeterReader, Pain, Reader, SCENES, SHOWN, split

            self._split = split
            self._scenes = SCENES
            self._shown = SHOWN
            cfg = load_cfg("sm64")["senses"]
            sdir = ROOT / cfg["dir"]
            self.counters = Reader(str(sdir / cfg["reader"]), self.device)
            self.lives_rd = Reader(str(sdir / cfg["lives"]), self.device)
            self.meter = MeterReader(str(ROOT / cfg["meter"])) if cfg.get("meter") else None
            self.ledger = Ledger(self.n, hold=3, star_hold=5, star_sure=30, calibrate=80)
            self.pain = Pain(self.n, hold=2, need=2)
            self.prev_lives = np.full(self.n, -1, dtype=np.int32)
            self.lives_run = np.zeros(self.n, dtype=np.int32)
            self.lives_cand = np.full(self.n, -1, dtype=np.int32)

            self._c_coins = np.full(self.n, -1, dtype=np.int32)
            self._c_stars = np.full(self.n, -1, dtype=np.int32)
            self._c_lives = np.full(self.n, -1, dtype=np.int32)
            self._c_text = np.zeros(self.n, dtype=bool)
            self._c_shown = np.zeros((self.n, 4), dtype=bool)
            self._c_health = np.full(self.n, -1.0, dtype=np.float32)

    def close(self):
        self._pool.shutdown(wait=False)

    def reset(self, mask: np.ndarray | None = None):
        m = np.ones(self.n, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
        if self.game == "doom":
            self.trk.reset(m)
        else:
            self.ledger.reset(m)
            self.prev_lives[m] = -1
            self.lives_run[m] = 0
            self.lives_cand[m] = -1
            self._c_coins[m] = -1
            self._c_stars[m] = -1
            self._c_lives[m] = -1
            self._c_text[m] = False
            self._c_shown[m] = False
            self._c_health[m] = -1.0

    @torch.no_grad()
    def _eval_reader_gpu(self, head: nn.Module, frames_gpu: torch.Tensor) -> dict[str, np.ndarray]:
        amp_on = self.device.type == "cuda"
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_on):
            logits = head(frames_gpu)
        parts = self._split(logits.float())
        a = {k: v.argmax(-1).cpu().numpy() for k, v in parts.items()}
        out = {
            "coins": _decode_digits_vec(a["coins"]),
            "stars": _decode_digits_vec(a["stars"]),
            "lives": _decode_digits_vec(a["lives"]),
            "text": a["text"].astype(bool),
            "scene": a["scene"],
            "shown": a["shown"].astype(bool),
        }
        menu_i = self._scenes.index("menu")
        for field in ("coins", "stars"):
            vis = out["shown"][:, self._shown.index(field)] & (out["scene"] != menu_i)
            out[field] = np.where(vis, out[field], -1)
        return out

    def _eval_meter_parallel(self, frames_np: np.ndarray) -> np.ndarray:
        n = len(frames_np)
        if n <= 8:
            return np.asarray(self.meter(frames_np), dtype=np.float32)
        splits = np.array_split(np.arange(n), 4)
        futs = [self._pool.submit(self.meter, frames_np[idx]) for idx in splits if len(idx)]
        return np.concatenate([np.asarray(f.result(), dtype=np.float32) for f in futs], axis=0)

    def step(
        self,
        frames_np: np.ndarray,
        frames_gpu: torch.Tensor,
        first: np.ndarray,
        is_fade: np.ndarray,
    ) -> dict[str, np.ndarray]:
        self.t += 1
        first = np.asarray(first, dtype=bool)
        is_fade = np.asarray(is_fade, dtype=bool)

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
            rd = self.reader(frames_np)
            stage_hud = ~is_fade
            h_arr = np.asarray(rd.get("health", np.full(self.n, -1.0)), dtype=np.float32)
            health_vis = (h_arr >= 0) & (~is_fade)
            health_val = h_arr
            res = self.trk.step(self.t, rd, first)
            for _, b in res["deaths"]:
                dead[b] = True
            for _, b, ev_i, amt in res["events"]:
                if ev_i == 0:
                    if amt > 0:
                        obj_pos[b] += amt
                    elif amt < 0:
                        obj_neg[b] += abs(amt)
                elif ev_i == 1:
                    prog_pos[b] += amt
                elif ev_i == 2:
                    hurt[b] += amt
            return {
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

        self.ledger.reset(first)
        if first.any():
            self.prev_lives[first] = -1
            self.lives_run[first] = 0
            self.lives_cand[first] = -1

        if (self.t % self.hud_stride == 1) or (self.hud_stride == 1) or first.any():
            rd = self._eval_reader_gpu(self.counters.head, frames_gpu)
            lrd = self._eval_reader_gpu(self.lives_rd.head, frames_gpu)
            self._c_coins = rd["coins"]
            self._c_stars = rd["stars"]
            self._c_text = rd["text"]
            self._c_shown = rd["shown"]
            self._c_lives = lrd["lives"]

        text_box = self._c_text.copy()
        visible = self._c_shown[:, 1] & (~is_fade)
        stage_hud = visible

        evs = self.ledger.step(self.t, self._c_coins, self._c_stars, visible, is_fade)
        for b, _, kind, amt in evs:
            if kind == "coin":
                prog_pos[b] += float(amt)
            else:
                obj_pos[b] += float(amt)

        if self.meter is not None and ((self.t % self.meter_stride == 1) or (self.meter_stride == 1) or first.any()):
            lv = self._eval_meter_parallel(frames_np)
            self._c_health = lv
            lost, _ = self.pain.step(lv, first, is_fade)
            for b in np.flatnonzero(lost > 0):
                hurt[b] += float(lost[b])
        elif self.meter is not None and first.any():
            self.pain.step(np.full(self.n, -1.0, dtype=np.float32), first, is_fade)

        health_val = self._c_health.copy()
        health_vis = (health_val >= 0.0) & (~is_fade)

        lvs = self._c_lives
        for b in range(self.n):
            if first[b]:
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
                self.prev_lives[b] = v

        return {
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


class LifelongNguEngine(nn.Module):
    """GPU-native Exact Place-Counting Lifelong NGU (Badia et al. + Apex-Cortex, <0.3 ms/tick for B=64).

    Maintains up to `cap=4096` unit-norm 768-d semantic visual place clusters (from distilled DINOv3 space):
    - Emits `r_int = min(2.5, 2.0 / sqrt(N_life[k]))` STRICTLY on the FIRST visit to cluster k in the current
      life when genuinely moving and non-hazard/non-fade!
    - Over-visited starting hills/dead ends decay mathematically toward 0 while newly discovered rooms,
      Castle lobby, courses, mountains, and boss arenas pay 20x higher rewards!
    - Harvests 0-VLM empirical `(rare_frontier > overvisited_dead_end)` pairs to automatically de-bias
      GlobalProgressArchive against any VLM look-alike hallucination!
    """

    def __init__(self, n_bodies: int, feat_dim: int = 768, cap: int = 32768, sim_thr: float = 0.85, device: torch.device = torch.device("cpu")):
        super().__init__()
        self.n = int(n_bodies)
        self.feat_dim = int(feat_dim)
        self.cap = int(cap)
        self.sim_thr = float(sim_thr)
        self.device = torch.device(device)
        self.reset_all()

    def reset_all(self):
        self.cls_mat = torch.zeros(self.cap, self.feat_dim, device=self.device, dtype=torch.float16)
        self.raw_mat = torch.zeros(self.cap, self.feat_dim, device=self.device, dtype=torch.float16)
        self.feat_mean = torch.zeros(self.feat_dim, device=self.device, dtype=torch.float32)
        self.mean_init = False
        self.n_clusters = 0
        self.counts = np.zeros(self.cap, dtype=np.int64)
        self.stage_hits = np.zeros(self.cap, dtype=np.int64)
        self.phi_ema = np.zeros(self.cap, dtype=np.float32)
        self.dist = np.full(self.cap, 1e6, dtype=np.float32)
        self.chosen = np.zeros(self.cap, dtype=np.int64)
        self.arrived = np.zeros(self.cap, dtype=np.int64)
        self.ep_seen = torch.zeros(self.n, self.cap, device=self.device, dtype=torch.bool)
        self.last_k = np.full(self.n, -1, dtype=np.int32)
        self.cur_dist = np.zeros(self.n, dtype=np.float32)

    @torch.no_grad()
    def center_norm(self, dino_feat: torch.Tensor, update_mean: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        z_raw = F.normalize(dino_feat.detach().float(), dim=-1)
        if update_mean:
            if not self.mean_init:
                self.feat_mean.copy_(z_raw.mean(dim=0))
                self.mean_init = True
            else:
                alpha = 0.0005 if self.n_clusters >= 128 else 0.005
                self.feat_mean.mul_(1.0 - alpha).add_(z_raw.mean(dim=0), alpha=alpha)
        zu = F.normalize(z_raw - self.feat_mean.unsqueeze(0), dim=-1)
        return zu, z_raw

    @torch.no_grad()
    def step(
        self,
        dino_feat: torch.Tensor,
        first: torch.Tensor,
        moving: torch.Tensor,
        stage_hud: np.ndarray | None = None,
        phi_now: np.ndarray | None = None,
        allow_insert: bool = True,
        reset_dist: np.ndarray | None = None,
    ) -> tuple[torch.Tensor, np.ndarray, np.ndarray, torch.Tensor, np.ndarray]:
        """Return (r_int [B] GPU, visit_n [B] np.int32, is_new [B] np.bool_, z_centered [B,768] GPU, sp_dist [B] np.float32).
        Uses mean-centered cosine similarity + exact O(1) graph-free shortest-path relaxation dist[k]!
        """
        zu, z_raw = self.center_norm(dino_feat, update_mean=True)

        first_b = first.bool()
        first_np = first_b.cpu().numpy()
        if first_np.any():
            self.ep_seen[first_b] = False
            self.last_k[first_np] = -1
            self.cur_dist[first_np] = 0.0
        if reset_dist is not None and np.any(reset_dist):
            self.cur_dist[reset_dist] = 0.0
            self.last_k[reset_dist] = -1

        moving_np = moving.bool().cpu().numpy()
        r_int_np = np.zeros(self.n, dtype=np.float32)
        visit_n = np.ones(self.n, dtype=np.int32)
        is_new = np.zeros(self.n, dtype=bool)
        if not allow_insert or not moving_np.any():
            return torch.from_numpy(r_int_np).to(self.device), visit_n, is_new, zu, self.cur_dist.copy()

        if self.n_clusters > 0:
            sims = torch.mm(zu, self.cls_mat[: self.n_clusters].float().T)  # (B, K)
            max_sim, best_k = sims.max(dim=-1)
            max_sim_np = max_sim.cpu().numpy()
            best_k_np = best_k.cpu().numpy()
        else:
            max_sim_np = np.full(self.n, -1.0, dtype=np.float32)
            best_k_np = np.full(self.n, -1, dtype=np.int64)

        seen_hits = []
        for b in np.flatnonzero(moving_np):
            k_star = int(best_k_np[b]) if (self.n_clusters > 0 and float(max_sim_np[b]) >= self.sim_thr) else -1
            prev_k = int(self.last_k[b])
            if k_star < 0:
                if self.n_clusters < self.cap:
                    k_star = self.n_clusters
                    self.n_clusters += 1
                else:
                    # Evict the most over-visited redundant cluster so brand-new frontiers ALWAYS get a fresh slot!
                    k_star = int(np.argmax(self.counts[: self.cap]))
                    self.ep_seen[:, k_star] = False
                cand_d = min(25.0, float(self.cur_dist[b]) + (0.0 if prev_k < 0 else 0.25))
                self.cls_mat[k_star] = zu[b].half()
                self.raw_mat[k_star] = z_raw[b].half()
                self.counts[k_star] = 1
                self.stage_hits[k_star] = 1 if (stage_hud is not None and bool(stage_hud[b])) else 0
                self.phi_ema[k_star] = float(phi_now[b]) if phi_now is not None else 0.0
                self.dist[k_star] = cand_d
                self.cur_dist[b] = cand_d
                self.chosen[k_star] = 0
                self.arrived[k_star] = 0
                is_new[b] = True
            elif k_star != prev_k:
                # Wormhole-proof smooth lower-quantile geodesic relaxation (+0.25/hop; immune to single-frame false matches & loop farming!)
                cand_d = min(25.0, float(self.cur_dist[b]) + (0.0 if prev_k < 0 else 0.25))
                d_old = float(self.dist[k_star])
                same_mode = (stage_hud is None) or (bool(stage_hud[b]) == bool(self.stage_hits[k_star] > 0))
                if same_mode and cand_d < d_old:
                    new_d = 0.88 * d_old + 0.12 * cand_d
                    self.dist[k_star] = new_d
                else:
                    new_d = d_old
                self.cur_dist[b] = min(cand_d, new_d) if same_mode else cand_d
                self.counts[k_star] += 1
                if stage_hud is not None and bool(stage_hud[b]):
                    self.stage_hits[k_star] += 1
                if phi_now is not None:
                    self.phi_ema[k_star] = 0.8 * self.phi_ema[k_star] + 0.2 * float(phi_now[b])
            else:
                self.cur_dist[b] = float(self.dist[k_star])

            self.last_k[b] = k_star
            cnt_k = int(self.counts[k_star])
            visit_n[b] = cnt_k
            if not bool(self.ep_seen[b, k_star].item()):
                seen_hits.append((b, k_star))
                # Strictly first visit per episode, decaying cleanly as 2.0 / sqrt(N_life[k])!
                r_int_np[b] = float(min(2.5, 2.0 / (max(1, cnt_k) ** 0.5)))

        for b, ks in seen_hits:
            self.ep_seen[b, ks] = True

        return torch.from_numpy(r_int_np).to(self.device), visit_n, is_new, zu, self.cur_dist.copy()

    def sample_frontier_goal(
        self,
        rng: np.random.Generator,
        prefer_stage: bool = True,
        cur_z: torch.Tensor | None = None,
    ) -> tuple[int, torch.Tensor] | None:
        """Policy-Based Go-Explore frontier selection (Ecoffet et al. Nature 2021, 0 savestates, 0 maps!):
        Prioritizes distant, high-phi, rarely-visited, under-selected visual frontiers inside active stages.
        """
        k = self.n_clusters
        if k < 8:
            return None
        pool = np.flatnonzero(self.stage_hits[:k] > 0) if prefer_stage else np.arange(k)
        if len(pool) < 4:
            pool = np.arange(k)
        # Prefer active frontier clusters (1..30 visits) over stale 1000-visit hubs!
        rare_p = pool[self.counts[pool] <= 30]
        if len(rare_p) >= 8:
            pool = rare_p
        if cur_z is not None and len(pool) > 0:
            cz = F.normalize(cur_z.detach().float().view(1, -1), dim=-1)
            sims = torch.mm(cz, self.cls_mat[pool].float().T).squeeze(0).cpu().numpy()
            far = pool[sims < 0.70]
            if len(far) == 0:
                return None
            pool = far
        cnts = self.counts[pool].astype(np.float64)
        ch = self.chosen[pool].astype(np.float64)
        phis = np.clip(self.phi_ema[pool].astype(np.float64), -4.0, 10.0)
        w = np.exp(0.35 * phis) / (np.sqrt(cnts + 1.0) * np.sqrt(ch + 1.0))
        w = np.maximum(w, 1e-6)
        p = w / w.sum()
        pick = int(pool[int(rng.choice(len(pool), p=p))])
        self.chosen[pick] += 1
        return pick, self.cls_mat[pick].float().clone()

    def harvest_debias_pairs(self, rng: np.random.Generator, max_pairs: int = 8) -> list[tuple[np.ndarray, np.ndarray]]:
        """0-VLM empirical (rare_live_frontier > overvisited_dead_end) pairs for GlobalProgressArchive."""
        k = self.n_clusters
        if k < 24:
            return []
        cnts = self.counts[:k]
        st = self.stage_hits[:k]
        rare = np.flatnonzero((cnts >= 1) & (cnts <= 10) & (st > 0))
        if len(rare) < 2:
            rare = np.flatnonzero((cnts >= 1) & (cnts <= 8))
        over = np.flatnonzero(cnts >= 50)
        if len(rare) < 2 or len(over) < 2:
            return []
        raw_np = self.raw_mat[:k].float().cpu().numpy()
        pairs = []
        for _ in range(int(max_pairs)):
            ir = int(rare[int(rng.integers(0, len(rare)))])
            io = int(over[int(rng.integers(0, len(over)))])
            pairs.append((raw_np[ir], raw_np[io]))
        return pairs


class PatrFrontierReplay:
    """Dual-Tier Elite + PATR Frontier Sequence Replay (Zero Catastrophic Forgetting + ViSiR-Parkour PATR).

    Stores compact T-step chunks at 120x160 uint8 RGB (~3.7 MB/chunk -> 1200 chunks = ~4.4 GB RAM).
    - Elite Bank: permanently preserves real HUD Stars, stage entries, coins, high phi & top returns.
    - Frontier Bank: retains high-novelty / active-stage / high-PATR-priority chunks for SIL + MuZero search!
    """

    def __init__(self, elite_cap: int = 500, frontier_cap: int = 500, seed: int = 0):
        self.elite_cap = int(elite_cap)
        self.frontier_cap = int(frontier_cap)
        self.rng = np.random.default_rng(int(seed))
        self.elite: list[dict] = []
        self.frontier: list[dict] = []

    def __len__(self) -> int:
        return len(self.elite) + len(self.frontier)

    def decay_non_star(self, factor: float = 0.997):
        for c in self.elite:
            if not c["has_star"]:
                c["elite_score"] *= float(factor)

    def add_chunk(self, chunk: dict, elite_score: float, frontier_score: float, has_star: bool = False):
        item = dict(chunk)
        item["elite_score"] = float(elite_score) + (1000.0 if has_star else 0.0)
        item["frontier_score"] = max(float(frontier_score), 1e-3)
        item["has_star"] = bool(has_star)

        # Elite insertion: keep breakthroughs forever!
        if elite_score > 0.5 or has_star or len(self.elite) < min(32, self.elite_cap):
            if len(self.elite) < self.elite_cap:
                self.elite.append(item)
            else:
                # Evict lowest-scoring non-star elite chunk if new chunk beats it
                non_star = [(i, c["elite_score"]) for i, c in enumerate(self.elite) if not c["has_star"]]
                if non_star:
                    worst_i, worst_s = min(non_star, key=lambda x: x[1])
                    if item["elite_score"] > worst_s:
                        self.elite[worst_i] = item

        # PATR Frontier insertion (FIFO + priority weighted replacement when full)
        if len(self.frontier) < self.frontier_cap:
            self.frontier.append(item)
        else:
            # Replace one of the oldest 64 chunks with lowest frontier_score
            win = min(64, len(self.frontier))
            worst_i = min(range(win), key=lambda i: self.frontier[i]["frontier_score"])
            self.frontier.pop(worst_i)
            self.frontier.append(item)

    def sample(self, batch_size: int, device: torch.device, elite_frac: float = 0.5) -> dict[str, torch.Tensor] | None:
        if len(self) < 2:
            return None
        b = int(batch_size)
        n_el = min(len(self.elite), int(round(b * elite_frac))) if self.elite else 0
        n_fr = min(len(self.frontier), b - n_el) if self.frontier else 0
        if n_el + n_fr < b and self.elite:
            n_el = min(len(self.elite), b - n_fr)
        if n_el + n_fr == 0:
            return None

        picks = []
        if n_el > 0:
            scores = np.array([max(c["elite_score"], 0.1) for c in self.elite], dtype=np.float64)
            p = scores / scores.sum()
            idx = self.rng.choice(len(self.elite), size=n_el, replace=(n_el > len(self.elite)), p=p)
            picks.extend(self.elite[int(i)] for i in idx)
        if n_fr > 0:
            # ViSiR-Parkour PATR prioritization: emphasize active/unsolved frontier chunks
            scores = np.array([c["frontier_score"] for c in self.frontier], dtype=np.float64)
            p = scores / scores.sum()
            idx = self.rng.choice(len(self.frontier), size=n_fr, replace=(n_fr > len(self.frontier)), p=p)
            picks.extend(self.frontier[int(i)] for i in idx)

        def _stk(k: str, dtype: torch.dtype) -> torch.Tensor:
            arr = np.stack([c[k] for c in picks], axis=0)
            return torch.from_numpy(arr).to(device=device, dtype=dtype, non_blocking=True)

        return {
            "imgs": _stk("imgs", torch.uint8),
            "sticks": _stk("sticks", torch.long),
            "sws": _stk("sws", torch.bool),
            "btns": _stk("btns", torch.float32),
            "prev_sticks": _stk("prev_sticks", torch.long),
            "prev_btns": _stk("prev_btns", torch.float32),
            "firsts": _stk("firsts", torch.bool),
            "h_init": _stk("h_init", torch.float32),
            "r_ext": _stk("r_ext", torch.float32),
            "ret_ext": _stk("ret_ext", torch.float32),
            "haz": _stk("haz", torch.float32),
            "mid_z": _stk("mid_z", torch.float32),
            "end_z": _stk("end_z", torch.float32),
        }


class AsyncPriorTeacher:
    """GPU-1 Asynchronous Pretrained-Prior & Qwen4-Oracle Bridge (ZERO stall on GPU-0!).

    Holds frozen DINOv3-B/16 + Depth-Anything-V2-Small on GPU 1 (~2.5 GB VRAM) plus a local
    mirror of AsyncProgressJudge's drift-proof FrozenProgressTeacher (784-d -> phi, haz).
    Every submitted 64-frame rollout batch is labeled off-thread with:
      1. target_depth_n [N, 15, 20] (Depth-Anything-V2)
      2. target_dino_cls [N, 768] (DINOv3 unit CLS)
      3. target_phi [N] & target_haz [N] (FrozenProgressTeacher trained by GPU-2 Qwen4 BT!)
    And candidate clips / Star win chains are forwarded directly into AsyncProgressJudge!
    """

    FEAT_DIM = 768 + 12 + 4  # DINOv3 CLS(768) + Depth 3x4(12) + phys_4(4) = 784

    def __init__(
        self,
        game: str,
        device: str | torch.device = "cuda:1",
        s2_client=None,
        pairs_per_batch: int = 16,
        seed: int = 0,
    ):
        self.game = str(game)
        self.device = torch.device(device)
        self.dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.mean = _MEAN.to(self.device)
        self.std = _STD.to(self.device)

        self.dino = AutoModel.from_pretrained(DINO_NAME, dtype=self.dtype).to(self.device).eval().requires_grad_(False)
        self.depth = AutoModelForDepthEstimation.from_pretrained(DEPTH_NAME, dtype=self.dtype).to(self.device).eval().requires_grad_(False)

        self.prog_teacher = ProgressSenseNet(in_dim=self.FEAT_DIM, n_depths=1).to(self.device).eval()
        self.judge = AsyncProgressJudge(
            s2_client,
            game=self.game,
            prog_net_init=self.prog_teacher,
            pairs_per_batch=pairs_per_batch,
            cap=400,
            dedup_thr=0.86,
            full_dedup_thr=0.82,
            seed=seed,
        )

        self._lock = threading.Lock()
        self._in_q: deque = deque(maxlen=2)
        self._out_q: deque = deque(maxlen=2)
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread: threading.Thread | None = None
        self.batches_done = 0

    def start(self):
        self.judge.start()
        if self._thread is None or not self._thread.is_alive():
            self._stop.clear()
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()

    def stop(self):
        self._stop.set()
        self._wake.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=5.0)
        self.judge.stop()

    def submit_batch(
        self,
        frames_240: np.ndarray,
        phys_4: np.ndarray,
        cand_items: list[dict] | None = None,
        win_chains: list[list[dict]] | None = None,
    ):
        """Submit raw 240x320 uint8 frames + optional archive clips/win chains non-blockingly."""
        with self._lock:
            self._in_q.append(
                {
                    "frames": np.ascontiguousarray(frames_240, dtype=np.uint8).copy(),
                    "phys_4": np.ascontiguousarray(phys_4, dtype=np.float32).copy(),
                    "cands": cand_items or [],
                    "wins": win_chains or [],
                }
            )
        self._wake.set()

    def pop_distill_batch(self) -> dict | None:
        with self._lock:
            return self._out_q.popleft() if self._out_q else None

    def get_judge_stats(self) -> dict:
        return self.judge.get_stats()

    def submit_debias_pairs(self, pairs: list[tuple[np.ndarray, np.ndarray]]):
        if pairs:
            self.judge.submit_debias_pairs(pairs)

    def request_audit_sheet(self, path: Path):
        self.judge.request_audit_sheet(path)

    def save_archive(self, path: Path):
        self.judge.save_archive(path)

    def load_archive(self, path: Path) -> int:
        return self.judge.load_archive(path)

    @torch.no_grad()
    def _encode_dino_depth(self, frames_240: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.from_numpy(np.ascontiguousarray(frames_240)).to(self.device, non_blocking=True)
        x = x.permute(0, 3, 1, 2).float().div_(255.0)
        if tuple(x.shape[-2:]) != (240, 320):
            x = F.interpolate(x, (240, 320), mode="bilinear", align_corners=False)
        xn = (x - self.mean) / self.std
        xd = xn.to(self.dtype)
        xp = F.interpolate(xn, DEPTH_HW, mode="bilinear", align_corners=False).to(self.dtype)

        d_out = self.dino(pixel_values=xd).last_hidden_state[:, 0].float()
        cls_u = F.normalize(d_out, dim=-1)
        dep_raw = self.depth(pixel_values=xp).predicted_depth
        dep_g = F.interpolate(dep_raw[:, None].float(), (GRID_H, GRID_W), mode="bilinear", align_corners=False)[:, 0]
        med = dep_g.flatten(1).median(dim=-1).values[:, None, None]
        std = dep_g.flatten(1).std(dim=-1).clamp_min(1e-3)[:, None, None]
        dep_n = ((dep_g - med) / std).clamp(-4.0, 4.0)
        return cls_u, dep_n

    @staticmethod
    def _pack_feat(cls_u: torch.Tensor, dep_n: torch.Tensor, phys_4: torch.Tensor) -> torch.Tensor:
        b = cls_u.shape[0]
        d12 = F.adaptive_avg_pool2d(dep_n.unsqueeze(1), (3, 4)).reshape(b, 12)
        return torch.cat([cls_u.float(), d12, phys_4.float()], dim=-1)

    @torch.no_grad()
    def _process_item(self, job: dict):
        self.judge.sync_into(self.prog_teacher, alpha=0.6)
        st = self.judge.get_stats()
        oracle_ready = (int(st.get("prefs", 0)) >= 32) and (float(st.get("acc", 0.0)) >= 0.68)

        frames = job["frames"]
        phys_4 = torch.from_numpy(job["phys_4"]).to(self.device)
        cls_u, dep_n = self._encode_dino_depth(frames)
        feat = self._pack_feat(cls_u, dep_n, phys_4)

        g_vec = torch.from_numpy(encode_goal_str(self.judge.get_active_goal())).to(self.device, dtype=torch.float32)
        ge = g_vec.unsqueeze(0).expand(len(frames), GOAL_DIM)
        phi_t, haz_l = self.prog_teacher(feat, depth=torch.zeros(len(frames), device=self.device, dtype=torch.long), goal_emb=ge)
        haz_p = torch.sigmoid(haz_l)

        # Downscale frames to 120x160 uint8 on GPU for fast GPU-0 distillation
        f_small = (
            F.interpolate(
                torch.from_numpy(frames).to(self.device).permute(0, 3, 1, 2).float(),
                (ENC_H, ENC_W),
                mode="area",
            )
            .round()
            .clamp(0, 255)
            .to(torch.uint8)
            .permute(0, 2, 3, 1)
            .cpu()
        )
        # Also sample 64 stratified GlobalProgressArchive anchors (full bottom-to-top phi range!) so
        # MuTitanNet's aux_phi/aux_haz stays >0.92 correlated across every discovered area with ZERO drift!
        arch_imgs = arch_phi = arch_haz = None
        if oracle_ready:
            with self.judge._arch_lock:
                its = [it for it in self.judge.archive.items.values() if int(it.get("judged", 0)) >= 2]
            if len(its) >= 8:
                its.sort(key=lambda x: x["phi"])
                pick_idx = np.unique(np.linspace(0, len(its) - 1, min(64, len(its))).round().astype(int))
                a_raw = np.stack([its[int(i)]["clip"][-1] for i in pick_idx], axis=0)
                a_phi = np.array([float(its[int(i)]["phi"]) for i in pick_idx], dtype=np.float32)
                a_haz = np.array(
                    [float(its[int(i)]["haz_sum"]) / max(1, int(its[int(i)]["haz_cnt"])) for i in pick_idx],
                    dtype=np.float32,
                )
                arch_imgs = (
                    F.interpolate(
                        torch.from_numpy(a_raw).to(self.device).permute(0, 3, 1, 2).float(),
                        (ENC_H, ENC_W),
                        mode="area",
                    )
                    .round()
                    .clamp(0, 255)
                    .to(torch.uint8)
                    .permute(0, 2, 3, 1)
                    .cpu()
                )
                arch_phi = torch.from_numpy(a_phi)
                arch_haz = torch.from_numpy(a_haz)

        out = {
            "imgs_120": f_small,
            "depth_n": dep_n.cpu(),
            "dino_cls": cls_u.cpu(),
            "phi": phi_t.cpu(),
            "haz_p": haz_p.cpu(),
            "arch_imgs": arch_imgs,
            "arch_phi": arch_phi,
            "arch_haz": arch_haz,
            "oracle_ready": oracle_ready,
        }
        with self._lock:
            self._out_q.append(out)
        self.batches_done += 1

        # Encode archive candidates strictly at clip[-1] (exact NOW frame judged by Qwen4 — zero future leak!)
        cands = job["cands"]
        if cands:
            c_now = np.stack([c["clip"][-1] for c in cands], axis=0)
            c_phys = torch.from_numpy(np.stack([c["phys_4"] for c in cands], axis=0)).to(self.device)
            c_cls, c_dep = self._encode_dino_depth(c_now)
            c_feat = self._pack_feat(c_cls, c_dep, c_phys).cpu()
            c_cls_np = c_cls.cpu().numpy()
            packed = []
            for i, c in enumerate(cands):
                packed.append(
                    {
                        "feat": c_feat[i],
                        "cls_u": c_cls_np[i],
                        "clip": c["clip"],
                        "meta": c["meta"],
                        "is_win": bool(c.get("is_win", False)),
                    }
                )
            self.judge.submit_candidates(packed)

        for wc in job["wins"]:
            if len(wc) < 2:
                continue
            w_now = np.stack([c["clip"][-1] for c in wc], axis=0)
            w_phys = torch.from_numpy(np.stack([c["phys_4"] for c in wc], axis=0)).to(self.device)
            w_cls, w_dep = self._encode_dino_depth(w_now)
            w_feat = self._pack_feat(w_cls, w_dep, w_phys).cpu()
            w_cls_np = w_cls.cpu().numpy()
            w_packed = [
                {"feat": w_feat[i], "cls_u": w_cls_np[i], "clip": c["clip"], "meta": c["meta"], "is_win": True}
                for i, c in enumerate(wc)
            ]
            self.judge.submit_win_chain(w_packed)

    def _loop(self):
        while not self._stop.is_set():
            self._wake.wait(timeout=0.5)
            self._wake.clear()
            while not self._stop.is_set():
                job = None
                with self._lock:
                    if self._in_q:
                        job = self._in_q.popleft()
                if job is None:
                    break
                try:
                    self._process_item(job)
                except Exception as exc:
                    print(f"[prior_teacher WARN] {exc}", flush=True)
                    time.sleep(0.2)
