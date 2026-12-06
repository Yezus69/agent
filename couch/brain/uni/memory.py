import base64
import io
import json
import threading
import time
import urllib.request
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from couch.brain.vge.archive import LifelongVisualIndex, _encode_cropped_jpg, _query_vlm_pair
from couch.brain.vge.field import extract_keyframe_chain
from couch.brain.vge.motor import STILL, UNIT


class OnlineHerBuffer:
    """Universal Progress-Weighted Online Hindsight Replay Buffer (H1/H3/H6/D087 strict).

    Stores recent raw trajectories from ALL bodies and samples (chunk, future visual goal g)
    weighted strictly by causal visual progress toward g (eliminating random backward-babble noise).
    Works identically on 3D games (SM64/Doom/Elden Ring) and real-time robotics (balltoss.comma.ai).
    """

    def __init__(self, max_episodes: int = 120, chunk_len: int = 10):
        self.max_episodes = int(max_episodes)
        self.chunk_len = int(chunk_len)
        self.episodes: list[dict[str, np.ndarray]] = []

    def add_episode(
        self,
        p: np.ndarray,
        cls: np.ndarray,
        dep: np.ndarray,
        d_raw: np.ndarray,
        pad: np.ndarray,
        outcome: np.ndarray | None = None,
    ):
        t_len = len(p)
        if t_len < self.chunk_len + 6:
            return
        ep = {
            "p": np.array(p, dtype=np.float16, copy=True),
            "cls": np.array(cls, dtype=np.float16, copy=True),
            "dep": np.array(dep, dtype=np.float16, copy=True),
            "d_raw": np.array(d_raw, dtype=np.float16, copy=True),
            "pad": np.array(pad, dtype=np.uint8, copy=True),
            "has_out": bool(outcome is not None and float(np.max(outcome)) > 0.0),
        }
        self.episodes.append(ep)
        if len(self.episodes) > self.max_episodes:
            # Protect 30% diverse early/high-outcome motor grounding episodes so HER NEVER forgets 360-deg control!
            keep_base = max(4, int(self.max_episodes * 0.30))
            drop_i = keep_base if len(self.episodes) > keep_base + 1 else 0
            for idx in range(keep_base, min(keep_base + 24, len(self.episodes))):
                if not self.episodes[idx]["has_out"]:
                    drop_i = idx
                    break
            self.episodes.pop(drop_i)

    def __len__(self) -> int:
        return len(self.episodes)

    def sample_batch(
        self,
        batch_size: int,
        cls_mean: np.ndarray,
        rng: np.random.Generator,
        device: torch.device,
    ) -> dict[str, torch.Tensor] | None:
        if not self.episodes:
            return None
        L = self.chunk_len
        n_ep = len(self.episodes)
        ps, clss, deps, draws, gps, gds, cells, helds, canhs, btns, ws = (
            [], [], [], [], [], [], [], [], [], [], []
        )
        cm = cls_mean.astype(np.float32).reshape(1, -1)
        for _ in range(batch_size):
            ep = self.episodes[int(rng.integers(0, n_ep))]
            T = len(ep["p"])
            t0 = int(rng.integers(0, max(1, T - L - 3)))
            k_max = min(12, T - 1 - (t0 + L))
            k_fut = int(rng.integers(1, max(2, k_max + 1)))
            tg = min(T - 1, t0 + L + k_fut)

            p_c = ep["p"][t0 : t0 + L]
            c_c = ep["cls"][t0 : t0 + L]
            d_c = ep["dep"][t0 : t0 + L]
            dr_c = ep["d_raw"][t0 : t0 + L]
            pd_c = ep["pad"][t0 : t0 + L]
            gp = ep["p"][tg]
            gd = ep["d_raw"][tg]

            # Pure visual progress weighting toward goal tg (filters out backward babble!)
            c_seq = ep["cls"][t0 : t0 + L + 1].astype(np.float32) - cm
            c_seq = c_seq / np.linalg.norm(c_seq, axis=-1, keepdims=True).clip(1e-6, None)
            gc_u = ep["cls"][tg].astype(np.float32) - cm[0]
            gc_u = gc_u / max(1e-6, float(np.linalg.norm(gc_u)))
            sims = c_seq @ gc_u  # (L+1,)
            dsim = sims[1:] - sims[:-1]
            any_btn = (pd_c[:, 1:] > 0).any(axis=-1)
            wt = np.where(
                dsim >= 0.0,
                1.0 + 4.0 * np.clip(dsim, 0.0, 0.25),
                np.where(any_btn, 1.0, np.where(dsim > -0.02, 0.45, 0.15)),
            ).astype(np.float32)

            c_arr = pd_c[:, 0].astype(np.int64)
            prev_c = np.concatenate([[int(ep["pad"][t0 - 1, 0]) if t0 > 0 else STILL], c_arr[:-1]])
            can_h = (prev_c != STILL).astype(np.float32)
            held = (can_h > 0.5) & (c_arr == prev_c)

            ps.append(p_c)
            clss.append(c_c)
            deps.append(d_c)
            draws.append(dr_c)
            gps.append(gp)
            gds.append(gd)
            cells.append(c_arr)
            helds.append(held.astype(np.float32))
            canhs.append(can_h)
            btns.append(pd_c[:, 1:].astype(np.float32))
            ws.append(wt)

        p_t = torch.from_numpy(np.stack(ps, 0)).to(device, non_blocking=True)
        dp_t = torch.zeros_like(p_t)
        dp_t[:, 1:] = p_t[:, 1:] - p_t[:, :-1]
        return {
            "p": p_t,
            "dp": dp_t,
            "cls": torch.from_numpy(np.stack(clss, 0)).to(device, non_blocking=True),
            "dep": torch.from_numpy(np.stack(deps, 0)).to(device, non_blocking=True),
            "d_raw": torch.from_numpy(np.stack(draws, 0)).to(device, non_blocking=True),
            "goal_p": torch.from_numpy(np.stack(gps, 0)).to(device, non_blocking=True),
            "goal_d": torch.from_numpy(np.stack(gds, 0)).to(device, non_blocking=True),
            "cell": torch.from_numpy(np.stack(cells, 0)).to(device, non_blocking=True),
            "held": torch.from_numpy(np.stack(helds, 0)).to(device, non_blocking=True),
            "can_hold": torch.from_numpy(np.stack(canhs, 0)).to(device, non_blocking=True),
            "btn": torch.from_numpy(np.stack(btns, 0)).to(device, non_blocking=True),
            "weight": torch.from_numpy(np.stack(ws, 0)).to(device, non_blocking=True),
        }


@dataclass
class VisualFrontier:
    fid: int
    cls_u: np.ndarray
    b64_crop: str
    chain: dict  # {"p": Tensor(M,300,768), "d_raw": Tensor(M,15,20), "cls_u": Tensor(M,768)}
    pruned_len: int
    outcome_val: float = 0.0  # Real observed cumulative extrinsic outcome along path!
    scene_novelty: float = 0.0  # Pure DINOv3 CLS visual distinctness at discovery (1 - max_sim)
    start_disp: float = 0.0  # Pure DINOv3 CLS visual displacement from episode start frame (1 - cos(end, start))
    scene_depth: int = 0  # Count of non-hazard non-backtrack global visual scene-cuts along path!
    attempts: int = 0
    arrivals: int = 0
    fails: int = 0
    children: int = 0
    vlm_elo: float = 0.0
    vlm_matches: int = 0
    act_tries: np.ndarray = field(default_factory=lambda: np.zeros(25, dtype=np.int32))
    diag_meta: dict = field(default_factory=dict)


class VisualFrontierMemory:
    """100% Universal Game-Agnostic Visual Frontier Memory (ZERO tiers, ZERO fade/water/room hacks!).

    Ranks frontiers by ONE universal law across SM64, Doom, Elden Ring, and balltoss.comma.ai:
      real observed visual outcome gain + async optional manual-brief VLM preference + inverse-UCB - empirical fail/saturation.
    """

    def __init__(
        self,
        device: torch.device,
        max_entries: int = 64,
        merge_sim: float = 0.72,
        vlm_url: str | None = None,
        vlm_model: str = "Qwen/Qwen4-35B-A3B-FP8",
        manual_goal: str = "Maximize game progress and score.",
    ):
        self.device = torch.device(device)
        self.max_entries = int(max_entries)
        self.merge_sim = float(merge_sim)
        self.vlm_url = vlm_url
        self.vlm_model = vlm_model
        self.manual_goal = manual_goal

        self.entries: dict[int, VisualFrontier] = {}
        self.next_fid = 1
        self.clusters = LifelongVisualIndex(cap=4096, sim_thr=0.46)
        self._lock = threading.Lock()
        self._stop = False
        self._vlm_calls = 0
        self._vlm_agreed = 0
        self._vlm_thread: threading.Thread | None = None
        if self.vlm_url:
            self._vlm_thread = threading.Thread(target=self._vlm_worker, daemon=True)
            self._vlm_thread.start()

    def close(self):
        self._stop = True

    def _vlm_worker(self):
        rng = np.random.default_rng(77)
        while not self._stop:
            pair = None
            with self._lock:
                cands = list(self.entries.values())
                if len(cands) >= 2:
                    # Focus VLM tournament on the leading visual scene_depth band (d >= max_depth - 1)!
                    md = max(e.scene_depth for e in cands)
                    lead = [e for e in cands if e.scene_depth >= max(0, md - 1)]
                    if len(lead) >= 2:
                        cands = lead
                    cands.sort(key=lambda e: (e.vlm_matches, -e.scene_depth, -e.outcome_val))
                    ea = cands[0]
                    pool = [e for e in cands[1:] if float(e.cls_u @ ea.cls_u) < 0.85]
                    if pool:
                        eb = pool[int(rng.integers(0, len(pool)))]
                        pair = (ea.fid, ea.b64_crop, eb.fid, eb.b64_crop)
            if pair is None:
                time.sleep(0.8)
                continue
            fa, ba, fb, bb = pair
            w1 = _query_vlm_pair(self.vlm_url, self.vlm_model, ba, bb, self.manual_goal)
            if self._stop:
                break
            w2 = _query_vlm_pair(self.vlm_url, self.vlm_model, bb, ba, self.manual_goal)
            self._vlm_calls += 2
            if w1 != 0 and w1 == -w2:
                self._vlm_agreed += 1
                with self._lock:
                    if fa in self.entries and fb in self.entries:
                        ea, eb = self.entries[fa], self.entries[fb]
                        p_a = 1.0 / (1.0 + np.exp(np.clip(eb.vlm_elo - ea.vlm_elo, -6.0, 6.0)))
                        s_a = 1.0 if w1 > 0 else 0.0
                        ea.vlm_elo = float(np.clip(ea.vlm_elo + 0.45 * (s_a - p_a), -4.0, 4.0))
                        eb.vlm_elo = float(np.clip(eb.vlm_elo + 0.45 * ((1.0 - s_a) - (1.0 - p_a)), -4.0, 4.0))
                        ea.vlm_matches += 1
                        eb.vlm_matches += 1
            else:
                with self._lock:
                    if fa in self.entries:
                        self.entries[fa].vlm_matches += 1
                    if fb in self.entries:
                        self.entries[fb].vlm_matches += 1
            time.sleep(0.25)

    def _score_unlocked(self, e: VisualFrontier) -> float:
        arr_rate = (e.arrivals + 1.0) / (e.attempts + 2.0)
        nontrivial = (e.pruned_len >= 6) or (e.scene_depth >= 1) or (e.outcome_val > 0.0)
        ucb = 1.8 / np.sqrt(1.0 + e.attempts + 0.5 * e.children)
        fail_rate = e.fails / max(1.0, float(e.arrivals) + 1.0)
        sat_pen = 0.75 * max(0.0, float(e.arrivals) - 2.0) + 0.30 * max(0.0, float(e.attempts) - 8.0)
        unreach_pen = 6.0 if (e.attempts >= 8 and e.arrivals == 0) else 0.0
        no_child_pen = 3.0 if (e.arrivals >= 4 and e.children == 0 and e.outcome_val <= 0.0) else 0.0
        return (
            3.5 * float(np.log1p(max(0.0, e.outcome_val)))
            + 5.5 * float(e.scene_depth)
            + 1.6 * float(e.scene_novelty)
            + 2.2 * float(e.start_disp)
            + 1.6 * float(e.vlm_elo)
            + 0.75 * float(np.log1p(min(e.pruned_len, 24)))
            + ucb
            + (1.5 * arr_rate if nontrivial else 0.0)
            - 3.0 * fail_rate
            - sat_pen
            - unreach_pen
            - no_child_pen
        )

    def add_or_update(
        self,
        p_seq: torch.Tensor,
        d_raw_seq: torch.Tensor,
        cls_seq: np.ndarray,
        end_frame_rgb: np.ndarray,
        outcome_val: float,
        patch_mean: torch.Tensor,
        cls_mean: np.ndarray,
        parent_fid: int | None = None,
        diag_meta: dict | None = None,
        cut_depth: int = 0,
    ) -> tuple[int | None, bool]:
        if len(p_seq) < 8:
            return None, False
        kfs = extract_keyframe_chain(
            p_seq, cls_seq, fade_mask=None, patch_mean=patch_mean, cls_mean=cls_mean,
            loop_thr=0.74, conf_overlap_thr=0.64, min_step=6, max_step=18,
        )
        if len(kfs) < 2:
            return None, False

        end_cls = cls_seq[kfs[-1]].astype(np.float32) - cls_mean.astype(np.float32)
        end_cls = end_cls / max(1e-6, float(np.linalg.norm(end_cls)))
        ch_cls_mc = cls_seq[kfs].astype(np.float32) - cls_mean.astype(np.float32).reshape(1, -1)
        ch_cls_u = ch_cls_mc / np.linalg.norm(ch_cls_mc, axis=-1, keepdims=True).clip(1e-6, None)
        start_disp = float(np.clip(1.0 - max(0.0, float(end_cls @ ch_cls_u[0])), 0.0, 1.0))
        sc_depth = int(max(0, cut_depth))

        chain = {
            "p": p_seq[kfs].to(self.device, dtype=torch.float16).contiguous(),
            "d_raw": d_raw_seq[kfs].to(self.device, dtype=torch.float16).contiguous(),
            "cls_u": torch.from_numpy(ch_cls_u).to(self.device, dtype=torch.float32).contiguous(),
        }

        with self._lock:
            best_fid, best_sim = None, -1.0
            for fid, ent in self.entries.items():
                sim = float(ent.cls_u @ end_cls)
                if sim > best_sim:
                    best_sim, best_fid = sim, fid

            if best_fid is not None and best_sim >= self.merge_sim:
                ent = self.entries[best_fid]
                if (
                    (outcome_val > ent.outcome_val)
                    or (sc_depth > ent.scene_depth)
                    or (len(kfs) < ent.pruned_len and outcome_val >= ent.outcome_val - 0.1)
                ):
                    ent.outcome_val = max(ent.outcome_val, float(outcome_val))
                    ent.scene_depth = max(ent.scene_depth, int(sc_depth))
                    ent.start_disp = max(ent.start_disp, float(start_disp))
                    ent.chain = chain
                    ent.pruned_len = len(kfs)
                    ent.b64_crop = _encode_cropped_jpg(end_frame_rgb)
                    if diag_meta:
                        ent.diag_meta = dict(diag_meta)
                return best_fid, False

            # Anti-churn gate once archive is full: only accept higher scene_depth, genuinely distinct new scenes
            # (cos < 0.50), OR higher real outcome gains!
            if len(self.entries) >= self.max_entries:
                min_out = min(e.outcome_val for e in self.entries.values())
                max_d = max(e.scene_depth for e in self.entries.values())
                if best_sim >= 0.50 and outcome_val <= min_out and sc_depth <= max_d:
                    return best_fid, False

            fid = self.next_fid
            self.next_fid += 1
            sc_nov = float(np.clip(1.0 - max(0.0, best_sim), 0.0, 1.0)) if self.entries else 0.0
            ent = VisualFrontier(
                fid=fid,
                cls_u=end_cls,
                b64_crop=_encode_cropped_jpg(end_frame_rgb),
                chain=chain,
                pruned_len=len(kfs),
                outcome_val=float(outcome_val),
                scene_novelty=sc_nov,
                start_disp=float(start_disp),
                scene_depth=int(sc_depth),
                diag_meta=dict(diag_meta or {}),
            )
            self.entries[fid] = ent
            if parent_fid is not None and parent_fid in self.entries:
                self.entries[parent_fid].children += 1

            # Evict lowest-scoring already-evaluated frontier (protecting brand-new discovery & top-Elo winners!)
            if len(self.entries) > self.max_entries:
                evict_pool = [e for e in self.entries.values() if e.fid != fid and e.vlm_matches >= 2]
                if not evict_pool:
                    evict_pool = [e for e in self.entries.values() if e.fid != fid]
                if evict_pool:
                    worst = min(evict_pool, key=lambda e: self._score_unlocked(e))
                    del self.entries[worst.fid]
            return fid, True

    def sample(self, rng: np.random.Generator) -> VisualFrontier | None:
        with self._lock:
            if not self.entries:
                return None
            # Focus on the highest unlocked visual scene_depth (unless all top-depth entries are unreachable!)
            md = max(e.scene_depth for e in self.entries.values())
            ents = [e for e in self.entries.values() if e.scene_depth == md]
            if md >= 1 and ents and all(e.attempts >= 10 and e.arrivals == 0 for e in ents):
                if rng.random() < 0.35:
                    prev = [e for e in self.entries.values() if e.scene_depth == md - 1]
                    if prev:
                        ents = prev
            scores = np.array([self._score_unlocked(e) for e in ents], dtype=np.float64)
            probs = np.exp(np.clip((scores - scores.max()) * 2.0, -12.0, 0.0))
            probs /= probs.sum()
            pick = ents[int(rng.choice(len(ents), p=probs))]
            pick.attempts += 1
            return pick

    def get_act_tries(self, fid: int, n_stick: int) -> np.ndarray:
        with self._lock:
            if fid in self.entries:
                t = self.entries[fid].act_tries
                if len(t) == n_stick:
                    return t.copy()
        return np.zeros(n_stick, dtype=np.int32)

    def record_act_try(self, fid: int, act_idx: int):
        with self._lock:
            if fid in self.entries:
                t = self.entries[fid].act_tries
                if 0 <= act_idx < len(t):
                    t[act_idx] += 1

    def record_arrival(self, fid: int) -> tuple[float, float, int]:
        with self._lock:
            if fid in self.entries:
                e = self.entries[fid]
                e.arrivals += 1
                return float(e.outcome_val), float(e.vlm_elo), int(e.scene_depth)
        return 0.0, 0.0, 0

    def record_fail(self, fid: int):
        with self._lock:
            if fid in self.entries:
                self.entries[fid].fails += 1

    def summary(self) -> dict:
        with self._lock:
            ents = sorted(self.entries.values(), key=lambda e: self._score_unlocked(e), reverse=True)
            return {
                "n_frontiers": len(ents),
                "n_clusters": self.clusters.n,
                "vlm_calls": self._vlm_calls,
                "vlm_agreed": self._vlm_agreed,
                "top": [
                    {
                        "fid": e.fid,
                        "dep": e.scene_depth,
                        "kf": e.pruned_len,
                        "out": round(e.outcome_val, 2),
                        "att": e.attempts,
                        "arr": e.arrivals,
                        "fail": e.fails,
                        "elo": round(e.vlm_elo, 2),
                        "sc": round(self._score_unlocked(e), 2),
                        "diag": e.diag_meta,
                    }
                    for e in ents[:6]
                ],
            }


class StratifiedSceneReplay:
    """Pure Visual-Cluster Stratified Replay Buffer (ZERO game-specific flags, ZERO forgetting)."""

    def __init__(self, max_buckets: int = 32, cap_per_bucket: int = 48, sim_thr: float = 0.35, chunk_len: int = 12):
        self.max_buckets = int(max_buckets)
        self.cap_per_bucket = int(cap_per_bucket)
        self.sim_thr = float(sim_thr)
        self.chunk_len = int(chunk_len)
        self.bucket_vecs: list[np.ndarray] = []
        self.buckets: list[list[dict]] = []

    def _find_or_make_bucket(self, cls_u: np.ndarray) -> int:
        best_i, best_s = -1, -1.0
        for i, bv in enumerate(self.bucket_vecs):
            s = float(bv @ cls_u)
            if s > best_s:
                best_s, best_i = s, i
        if best_i >= 0 and best_s >= self.sim_thr:
            nv = 0.97 * self.bucket_vecs[best_i] + 0.03 * cls_u
            self.bucket_vecs[best_i] = nv / max(1e-6, float(np.linalg.norm(nv)))
            return best_i
        if len(self.buckets) < self.max_buckets:
            self.bucket_vecs.append(cls_u.copy())
            self.buckets.append([])
            return len(self.buckets) - 1
        return max(0, best_i)

    def add_trajectory(
        self,
        p: np.ndarray,
        cls: np.ndarray,
        dep: np.ndarray,
        pad: np.ndarray,
        cls_mean: np.ndarray,
        quality: float = 1.0,
        stride: int = 6,
    ) -> int:
        t_len = len(p)
        L = self.chunk_len
        if t_len < L + 2:
            return 0
        nb = pad.shape[1] - 1
        added = 0
        for t0 in range(0, t_len - L, max(1, stride)):
            t1 = t0 + L
            c_mid = cls[t0 + L // 2].astype(np.float32) - cls_mean.astype(np.float32)
            c_mid = c_mid / max(1e-6, float(np.linalg.norm(c_mid)))
            bi = self._find_or_make_bucket(c_mid)

            cells = pad[t0:t1, 0].astype(np.int64)
            prev_c = np.concatenate([[int(pad[t0 - 1, 0]) if t0 > 0 else STILL], cells[:-1]])
            can_h = (prev_c != STILL).astype(np.float32)
            held = ((can_h > 0.5) & (cells == prev_c)).astype(np.float32)
            pa = np.zeros((L, 2 + nb), dtype=np.float32)
            pa[:, :2] = UNIT[np.clip(prev_c, 0, len(UNIT) - 1)]
            if t0 > 0:
                pa[0, 2:] = pad[t0 - 1, 1:]
            pa[1:, 2:] = pad[t0 : t1 - 1, 1:]

            chunk = {
                "p": np.array(p[t0:t1], dtype=np.float16, copy=True),
                "cls": np.array(cls[t0:t1], dtype=np.float16, copy=True),
                "dep": np.array(dep[t0:t1], dtype=np.float16, copy=True),
                "prev_act": pa,
                "cell": cells,
                "held": held,
                "can_hold": can_h,
                "btn": pad[t0:t1, 1:].astype(np.float32),
                "weight": float(quality),
            }
            bkt = self.buckets[bi]
            if len(bkt) < self.cap_per_bucket:
                bkt.append(chunk)
            else:
                min_i = int(np.argmin([c["weight"] for c in bkt]))
                if quality >= bkt[min_i]["weight"] * 0.9:
                    bkt[min_i] = chunk
            added += 1
        return added

    def total_chunks(self) -> int:
        return sum(len(b) for b in self.buckets)

    def sample_batch(self, batch_size: int, rng: np.random.Generator, device: torch.device) -> dict[str, torch.Tensor] | None:
        non_empty = [i for i, b in enumerate(self.buckets) if len(b) > 0]
        if not non_empty:
            return None
        chosen = []
        for _ in range(batch_size):
            bkt = self.buckets[non_empty[int(rng.integers(0, len(non_empty)))]]
            ws = np.array([max(0.1, c["weight"]) for c in bkt], dtype=np.float64)
            ws /= ws.sum()
            chosen.append(bkt[int(rng.choice(len(bkt), p=ws))])
        p_t = torch.from_numpy(np.stack([c["p"] for c in chosen], 0)).to(device, non_blocking=True)
        dp_t = torch.zeros_like(p_t)
        dp_t[:, 1:] = p_t[:, 1:] - p_t[:, :-1]
        return {
            "p": p_t,
            "dp": dp_t,
            "cls": torch.from_numpy(np.stack([c["cls"] for c in chosen], 0)).to(device, non_blocking=True),
            "dep": torch.from_numpy(np.stack([c["dep"] for c in chosen], 0)).to(device, non_blocking=True),
            "prev_act": torch.from_numpy(np.stack([c["prev_act"] for c in chosen], 0)).to(device, non_blocking=True),
            "cell": torch.from_numpy(np.stack([c["cell"] for c in chosen], 0)).to(device, non_blocking=True),
            "held": torch.from_numpy(np.stack([c["held"] for c in chosen], 0)).to(device, non_blocking=True),
            "can_hold": torch.from_numpy(np.stack([c["can_hold"] for c in chosen], 0)).to(device, non_blocking=True),
            "btn": torch.from_numpy(np.stack([c["btn"] for c in chosen], 0)).to(device, non_blocking=True),
            "weight": torch.tensor([c["weight"] for c in chosen], device=device, dtype=torch.float32),
        }

    def stats(self) -> dict:
        sizes = [len(b) for b in self.buckets]
        return {"buckets": len(sizes), "total": sum(sizes), "min_bkt": min(sizes) if sizes else 0}
