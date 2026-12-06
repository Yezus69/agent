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

from couch.brain.vge.field import extract_keyframe_chain


def _encode_cropped_jpg(frame_rgb: np.ndarray, crop_top_frac: float = 0.24) -> str:
    """HUD-cropped JPEG (removes top 24% counters to prevent coin-counter VLM shortcuts!)."""
    h = frame_rgb.shape[0]
    y0 = int(round(h * crop_top_frac))
    im = Image.fromarray(frame_rgb[y0:]).resize((256, 144), Image.BILINEAR)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=80)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _query_vlm_pair(
    url: str,
    model: str,
    b64_a: str,
    b64_b: str,
    manual_goal: str,
    timeout: float = 12.0,
) -> int:
    """Ask local GPU-2 VLM which HUD-cropped scene is closer to winning (returns +1 for A, -1 for B, 0 unsure)."""
    prompt = (
        f"Game goal: {manual_goal}\n"
        "Compare Image A (first) vs Image B (second). Top HUD counters are cropped out.\n"
        "Which scene shows deeper real progress toward the objective (inside the course, higher up/further along, "
        "closer to the boss/goal — NOT swimming in water, facing a blank wall, stuck in a starting lobby, or slipping on a steep grass hill)?\n"
        'Reply ONLY with JSON: {"winner": "A"} or {"winner": "B"} or {"winner": "TIE"}.'
    )
    payload = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 32,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_a}"}},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_b}"}},
                ],
            }
        ],
    }
    u = url.rstrip("/")
    endpoint = u if u.endswith("/v1/chat/completions") else f"{u}/v1/chat/completions"
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        txt = str(raw["choices"][0]["message"].get("content", "")).strip().upper()
        if '"A"' in txt or "'A'" in txt or txt.endswith("A"):
            return 1
        if '"B"' in txt or "'B'" in txt or txt.endswith("B"):
            return -1
    except Exception:
        pass
    return 0


class LifelongVisualIndex:
    """Mean-centered DINOv3 visual novelty cluster bank (calibrated sim_thr=0.58 on SM64)."""

    def __init__(self, cap: int = 4096, sim_thr: float = 0.58, d: int = 768):
        self.cap = int(cap)
        self.sim_thr = float(sim_thr)
        self.vecs = np.zeros((self.cap, d), dtype=np.float32)
        self.counts = np.zeros(self.cap, dtype=np.int32)
        self.n = 0

    def query_and_update(self, cls_mc_unit: np.ndarray, update: bool = True) -> tuple[int, bool, int]:
        """Returns (cluster_id, is_new, visit_count)."""
        v = cls_mc_unit.astype(np.float32)
        v = v / max(1e-6, float(np.linalg.norm(v)))
        if self.n == 0:
            if update:
                self.vecs[0] = v
                self.counts[0] = 1
                self.n = 1
            return 0, True, 1
        sims = self.vecs[: self.n] @ v
        bi = int(np.argmax(sims))
        bs = float(sims[bi])
        if bs >= self.sim_thr:
            if update:
                self.counts[bi] += 1
                # Gentle prototype tracking
                nv = 0.96 * self.vecs[bi] + 0.04 * v
                self.vecs[bi] = nv / max(1e-6, float(np.linalg.norm(nv)))
            return bi, False, int(self.counts[bi])
        if self.n < self.cap:
            idx = self.n
            if update:
                self.vecs[idx] = v
                self.counts[idx] = 1
                self.n += 1
            return idx, True, 1
        # Full: replace least-visited rare slot only if truly novel
        return bi, False, int(self.counts[bi])


@dataclass
class FrontierEntry:
    fid: int
    tier: int  # 1=hub/deep-cluster, 2=novel-room/hud-gain, 3=stage-entry/in-stage-deep, 4=star/obj
    stage_hud: bool
    room_id: int
    cls_u: np.ndarray        # (768,) mean-centered unit-norm endpoint CLS
    b64_crop: str            # HUD-cropped JPEG for async VLM tournament
    chain: dict              # {"p": Tensor(M,300,768), "d_raw": Tensor(M,15,20), "cls_u": Tensor(M,768), "btn_prob": ndarray(M,nb)}
    raw_len: int
    pruned_len: int
    depth_rank: float        # loop-free visual path length proxy
    returns_attempted: int = 0
    returns_arrived: int = 0
    children_spawned: int = 0
    dead_ends: int = 0
    vlm_elo: float = 0.0
    vlm_matches: int = 0
    # Per-frontier 8-sector exploration memory: eliminates re-trying locked doors / slippery slopes!
    sector_tries: np.ndarray = field(default_factory=lambda: np.zeros(8, dtype=np.int32))
    sector_dead: np.ndarray = field(default_factory=lambda: np.zeros(8, dtype=np.int32))
    # Diagnostic metadata (never used by selection or training — evaluation inspection only!)
    diag_meta: dict = field(default_factory=dict)


class FrontierArchive:
    """Visual Go-Explore Frontier Archive with UCB Dead-End Demotion & Async Both-Order VLM Triage."""

    def __init__(
        self,
        device: torch.device,
        max_entries: int = 96,
        merge_sim: float = 0.74,
        vlm_url: str | None = None,
        vlm_model: str = "Qwen/Qwen4-35B-A3B-FP8",
        manual_goal: str = "Explore Peach's Castle, enter paintings into courses, climb to the summit, defeat bosses, and collect Power Stars.",
    ):
        self.device = torch.device(device)
        self.max_entries = int(max_entries)
        self.merge_sim = float(merge_sim)
        self.vlm_url = vlm_url
        self.vlm_model = vlm_model
        self.manual_goal = manual_goal

        self.entries: dict[int, FrontierEntry] = {}
        self.next_fid = 1
        self.rooms = LifelongVisualIndex(cap=128, sim_thr=0.45)
        self.clusters = LifelongVisualIndex(cap=4096, sim_thr=0.58)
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
        rng = np.random.default_rng(42)
        while not self._stop:
            pair = None
            with self._lock:
                # Always run HUD-cropped both-order VLM tournament on the HIGHEST unlocked tier!
                # (Tier 1: finds Castle Bridge/Door -> Tier 2: finds 0-Star Door/Painting -> Tier 3: climbs BoB Mountain!)
                if self.entries:
                    mt = max(e.tier for e in self.entries.values())
                    cands = [e for e in self.entries.values() if e.tier == mt]
                else:
                    cands = []
                if len(cands) >= 2:
                    cands.sort(key=lambda e: (e.vlm_matches, -e.tier))
                    ea = cands[0]
                    # Compare ONLY visually distinct frontiers (cos < 0.85) so VLM never wastes calls on duplicate spawns!
                    pool = [e for e in cands[1:] if float(e.cls_u @ ea.cls_u) < 0.85]
                    if not pool:
                        pair = None
                    else:
                        eb = pool[int(rng.integers(0, len(pool)))]
                        pair = (ea.fid, ea.b64_crop, eb.fid, eb.b64_crop)
            if pair is None:
                time.sleep(1.0)
                continue
            fa, ba, fb, bb = pair
            w1 = _query_vlm_pair(self.vlm_url, self.vlm_model, ba, bb, self.manual_goal)
            if self._stop:
                break
            w2 = _query_vlm_pair(self.vlm_url, self.vlm_model, bb, ba, self.manual_goal)
            self._vlm_calls += 2
            # Strict both-order agreement (eliminates VLM position bias!)
            if w1 != 0 and w1 == -w2:
                self._vlm_agreed += 1
                with self._lock:
                    if fa in self.entries and fb in self.entries:
                        ea, eb = self.entries[fa], self.entries[fb]
                        p_a = 1.0 / (1.0 + np.exp(np.clip(eb.vlm_elo - ea.vlm_elo, -6.0, 6.0)))
                        s_a = 1.0 if w1 > 0 else 0.0
                        k_lr = 0.45
                        ea.vlm_elo = float(np.clip(ea.vlm_elo + k_lr * (s_a - p_a), -4.0, 4.0))
                        eb.vlm_elo = float(np.clip(eb.vlm_elo + k_lr * ((1.0 - s_a) - (1.0 - p_a)), -4.0, 4.0))
                        ea.vlm_matches += 1
                        eb.vlm_matches += 1
            else:
                with self._lock:
                    if fa in self.entries:
                        self.entries[fa].vlm_matches += 1
                    if fb in self.entries:
                        self.entries[fb].vlm_matches += 1
            time.sleep(0.25)

    def add_or_update(
        self,
        p_seq: torch.Tensor,
        d_raw_seq: torch.Tensor,
        cls_seq: np.ndarray,
        pad_seq: np.ndarray,
        fade_mask: np.ndarray,
        end_frame_rgb: np.ndarray,
        tier: int,
        stage_hud: bool,
        patch_mean: torch.Tensor,
        cls_mean: np.ndarray,
        parent_fid: int | None = None,
        diag_meta: dict | None = None,
        full_pad_seq: np.ndarray | None = None,
        pad_stride: int = 1,
    ) -> tuple[int | None, bool]:
        """Extract loop-pruned visual keyframe chain and insert/improve frontier in archive."""
        if len(p_seq) < 12:
            return None, False

        kfs = extract_keyframe_chain(
            p_seq,
            cls_seq,
            fade_mask=fade_mask,
            patch_mean=patch_mean,
            cls_mean=cls_mean,
            loop_thr=0.74,
            conf_overlap_thr=0.64,
            min_step=8,
            max_step=18,
        )
        if len(kfs) < 2:
            return None, False

        # Compute per-keyframe segment button pulse rates + any-press flags + exact fade/button motor bridges!
        nb = pad_seq.shape[1] - 1
        btn_prob = np.zeros((len(kfs), nb), dtype=np.float32)
        btn_any = np.zeros((len(kfs), nb), dtype=bool)
        bridges: list[np.ndarray | None] = [None] * len(kfs)
        src_pad = full_pad_seq if full_pad_seq is not None else pad_seq
        st_m = int(pad_stride) if full_pad_seq is not None else 1
        for j in range(len(kfs)):
            i0 = kfs[j]
            i1 = kfs[j + 1] if (j + 1 < len(kfs)) else min(len(pad_seq), i0 + 10)
            seg = pad_seq[i0 : max(i0 + 1, i1), 1:]
            btn_prob[j] = seg.mean(axis=0).astype(np.float32)
            btn_any[j] = (seg > 0).any(axis=0)
            has_fade = bool(fade_mask[i0 : min(len(fade_mask), i1 + 3)].any())
            if has_fade:
                # Capture ONLY the final <=14 ticks (1.4s) right into the room/painting fade (never long open-loop walks!)
                f_rel = np.flatnonzero(fade_mask[i0 : min(len(fade_mask), i1 + 3)])
                fade_end = int((i0 + int(f_rel[0])) * st_m) + 2
                f0 = max(int(i0 * st_m), fade_end - 14)
                f1 = min(len(src_pad), fade_end)
                if f1 > f0 + 1:
                    bridges[j] = np.ascontiguousarray(src_pad[f0:f1], dtype=np.uint8)

        end_cls = cls_seq[kfs[-1]].astype(np.float32) - cls_mean.astype(np.float32)
        end_cls = end_cls / max(1e-6, float(np.linalg.norm(end_cls)))

        ch_cls_mc = cls_seq[kfs].astype(np.float32) - cls_mean.astype(np.float32).reshape(1, -1)
        ch_cls_u = ch_cls_mc / np.linalg.norm(ch_cls_mc, axis=-1, keepdims=True).clip(1e-6, None)

        chain = {
            "p": p_seq[kfs].to(self.device, dtype=torch.float16).contiguous(),
            "d_raw": d_raw_seq[kfs].to(self.device, dtype=torch.float16).contiguous(),
            "cls_u": torch.from_numpy(ch_cls_u).to(self.device, dtype=torch.float32).contiguous(),
            "btn_prob": btn_prob,
            "btn_any": btn_any,
            "bridges": bridges,
        }

        room_id, _, _ = self.rooms.query_and_update(end_cls, update=True)

        with self._lock:
            # Check if an existing frontier already represents this exact visual place (same stage_hud)
            best_fid, best_sim = None, -1.0
            for fid, ent in self.entries.items():
                if ent.stage_hud != stage_hud:
                    continue
                sim = float(ent.cls_u @ end_cls)
                if sim > best_sim:
                    best_sim = sim
                    best_fid = fid

            if best_fid is not None and best_sim >= self.merge_sim:
                ent = self.entries[best_fid]
                # Replace with SHORTER cleaner chain or HIGHER tier!
                if (tier > ent.tier) or (len(kfs) < ent.pruned_len and tier >= ent.tier):
                    ent.tier = max(ent.tier, tier)
                    ent.chain = chain
                    ent.pruned_len = len(kfs)
                    ent.raw_len = len(p_seq)
                    ent.b64_crop = _encode_cropped_jpg(end_frame_rgb)
                    if diag_meta:
                        ent.diag_meta = dict(diag_meta)
                    return best_fid, False
                return best_fid, False

            fid = self.next_fid
            self.next_fid += 1
            ent = FrontierEntry(
                fid=fid,
                tier=int(tier),
                stage_hud=bool(stage_hud),
                room_id=int(room_id),
                cls_u=end_cls,
                b64_crop=_encode_cropped_jpg(end_frame_rgb),
                chain=chain,
                raw_len=int(len(p_seq)),
                pruned_len=int(len(kfs)),
                depth_rank=float(len(kfs)),
                diag_meta=dict(diag_meta or {}),
            )
            self.entries[fid] = ent
            if parent_fid is not None and parent_fid in self.entries:
                self.entries[parent_fid].children_spawned += 1

            # Prune lowest-priority frontier if over capacity (never evict max-tier frontiers!)
            if len(self.entries) > self.max_entries:
                max_t = max(e.tier for e in self.entries.values())
                victims = [e for e in self.entries.values() if e.tier < max_t] or list(self.entries.values())
                worst = min(victims, key=lambda e: self._score_unlocked(e))
                del self.entries[worst.fid]
            return fid, True

    def _score_unlocked(self, e: FrontierEntry) -> float:
        # Prioritize highest unlocked tier (Star > In-Stage > Post-Fade Room > Hub),
        # with classic Go-Explore inverse visit/children UCB + HUD-cropped VLM ranking,
        # strictly dominated by empirical saturation & dead-end evidence (prevents shiny locked-door traps!).
        arr_rate = (e.returns_arrived + 1.0) / (e.returns_attempted + 2.0)
        ucb = 1.8 / np.sqrt(1.0 + e.returns_attempted + 0.5 * e.children_spawned)
        dead_rate = e.dead_ends / max(1.0, float(e.returns_arrived) + 1.0)
        visit_decay = 0.28 * max(0.0, float(e.returns_attempted) - 8.0)
        unreach_pen = 7.0 if (e.returns_attempted >= 7 and e.returns_arrived == 0) else 0.0
        no_child_pen = 3.5 if (e.returns_arrived >= 5 and e.children_spawned == 0) else 0.0
        dead_pen = 3.5 * dead_rate + (4.0 if (e.dead_ends >= 3 and e.children_spawned == 0) else 0.0)
        alive_frac = float((e.sector_dead < 2).mean())
        vlm_w = 1.55 if e.stage_hud else (1.05 if e.tier == 2 else 1.75)
        len_w = 1.15 if e.stage_hud else (0.65 if e.tier == 2 else 0.35)
        len_val = float(np.log1p(e.pruned_len if e.tier >= 2 else min(e.pruned_len, 16)))
        return (
            4.0 * float(e.tier)
            + (2.5 if e.stage_hud else 0.0)
            + vlm_w * float(e.vlm_elo)
            + len_w * len_val
            + ucb
            + 1.0 * alive_frac
            + 2.5 * arr_rate
            - dead_pen
            - visit_decay
            - unreach_pen
            - no_child_pen
        )

    def save_state(self, path):
        with self._lock:
            ents_ser = []
            for e in self.entries.values():
                ch_cpu = {
                    k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v)
                    for k, v in e.chain.items()
                }
                ents_ser.append(
                    {
                        "fid": e.fid,
                        "tier": e.tier,
                        "stage_hud": e.stage_hud,
                        "room_id": e.room_id,
                        "cls_u": e.cls_u,
                        "b64_crop": e.b64_crop,
                        "chain": ch_cpu,
                        "raw_len": e.raw_len,
                        "pruned_len": e.pruned_len,
                        "depth_rank": e.depth_rank,
                        "returns_attempted": e.returns_attempted,
                        "returns_arrived": e.returns_arrived,
                        "children_spawned": e.children_spawned,
                        "dead_ends": e.dead_ends,
                        "vlm_elo": e.vlm_elo,
                        "vlm_matches": e.vlm_matches,
                        "sector_tries": e.sector_tries.copy(),
                        "sector_dead": e.sector_dead.copy(),
                        "diag_meta": dict(e.diag_meta),
                    }
                )
            st = {
                "next_fid": self.next_fid,
                "entries": ents_ser,
                "rooms": (self.rooms.vecs[: self.rooms.n].copy(), self.rooms.counts[: self.rooms.n].copy(), self.rooms.n),
                "clusters": (self.clusters.vecs[: self.clusters.n].copy(), self.clusters.counts[: self.clusters.n].copy(), self.clusters.n),
            }
        torch.save(st, path)

    def load_state(self, path):
        st = torch.load(path, map_location="cpu", weights_only=False)
        with self._lock:
            self.next_fid = int(st["next_fid"])
            self.entries.clear()
            for d in st["entries"]:
                ch_dev = {
                    k: (v.to(self.device) if isinstance(v, torch.Tensor) else v)
                    for k, v in d["chain"].items()
                }
                ent = FrontierEntry(
                    fid=int(d["fid"]),
                    tier=int(d["tier"]),
                    stage_hud=bool(d["stage_hud"]),
                    room_id=int(d["room_id"]),
                    cls_u=d["cls_u"],
                    b64_crop=d["b64_crop"],
                    chain=ch_dev,
                    raw_len=int(d["raw_len"]),
                    pruned_len=int(d["pruned_len"]),
                    depth_rank=float(d["depth_rank"]),
                    returns_attempted=int(d["returns_attempted"]),
                    returns_arrived=int(d["returns_arrived"]),
                    children_spawned=int(d["children_spawned"]),
                    dead_ends=int(d["dead_ends"]),
                    vlm_elo=float(d["vlm_elo"]),
                    vlm_matches=int(d["vlm_matches"]),
                    sector_tries=d["sector_tries"].copy(),
                    sector_dead=d["sector_dead"].copy(),
                    diag_meta=dict(d.get("diag_meta", {})),
                )
                self.entries[ent.fid] = ent
            rv, rc, rn = st["rooms"]
            self.rooms.n = int(min(rn, self.rooms.cap))
            self.rooms.vecs[: self.rooms.n] = rv[: self.rooms.n]
            self.rooms.counts[: self.rooms.n] = rc[: self.rooms.n]
            cv, cc, cn = st["clusters"]
            self.clusters.n = int(min(cn, self.clusters.cap))
            self.clusters.vecs[: self.clusters.n] = cv[: self.clusters.n]
            self.clusters.counts[: self.clusters.n] = cc[: self.clusters.n]

    def max_tier(self) -> int:
        with self._lock:
            return max((e.tier for e in self.entries.values()), default=0)

    def sample_frontier(self, rng: np.random.Generator) -> FrontierEntry | None:
        with self._lock:
            if not self.entries:
                return None
            # Focus 100% of returns on the highest unlocked tier (Castle -> BoB -> Mountain -> Star!)
            mt = max(e.tier for e in self.entries.values())
            ents = [e for e in self.entries.values() if e.tier == mt]
            if mt >= 2 and ents and all(e.returns_attempted >= 12 and e.returns_arrived == 0 for e in ents):
                # Failsafe: if every top-tier chain is currently unreachable, mix in tier mt-1 (35%) to find a cleaner route!
                if rng.random() < 0.35:
                    prev_ents = [e for e in self.entries.values() if e.tier == mt - 1]
                    if prev_ents:
                        ents = prev_ents
            if not ents:
                ents = list(self.entries.values())
            scores = np.array([self._score_unlocked(e) for e in ents], dtype=np.float64)
            s_shift = (scores - scores.max()) * 0.75
            probs = np.exp(np.clip(s_shift, -10.0, 0.0))
            probs /= probs.sum()
            pick = ents[int(rng.choice(len(ents), p=probs))]
            pick.returns_attempted += 1
            return pick

    def record_arrival(self, fid: int):
        with self._lock:
            if fid in self.entries:
                self.entries[fid].returns_arrived += 1

    def record_dead_end(self, fid: int, sector: int | None = None):
        with self._lock:
            if fid in self.entries:
                e = self.entries[fid]
                e.dead_ends += 1
                if sector is not None and 0 <= sector < 8:
                    e.sector_dead[sector] += 1

    def pick_explore_sector(self, fid: int | None, rng: np.random.Generator) -> int:
        with self._lock:
            if fid is None or fid not in self.entries:
                return int(rng.integers(0, 8))
            e = self.entries[fid]
            # Prioritize untried, non-dead-end outgoing sectors (systematic 360-deg frontier sweep!)
            pen = e.sector_tries.astype(np.float64) + 3.5 * e.sector_dead.astype(np.float64)
            logits = -1.2 * (pen - pen.min())
            p = np.exp(np.clip(logits, -10.0, 0.0))
            p /= p.sum()
            sec = int(rng.choice(8, p=p))
            e.sector_tries[sec] += 1
            return sec

    def summary(self) -> dict:
        with self._lock:
            ents = sorted(self.entries.values(), key=lambda e: (e.tier, self._score_unlocked(e)), reverse=True)
            top = [
                {
                    "fid": e.fid,
                    "tier": e.tier,
                    "stg": e.stage_hud,
                    "kf": e.pruned_len,
                    "att": e.returns_attempted,
                    "arr": e.returns_arrived,
                    "dead": e.dead_ends,
                    "elo": round(e.vlm_elo, 2),
                    "sc": round(self._score_unlocked(e), 2),
                    "diag": e.diag_meta,
                }
                for e in ents[:6]
            ]
            return {
                "n_frontiers": len(ents),
                "n_rooms": self.rooms.n,
                "n_clusters": self.clusters.n,
                "vlm_calls": self._vlm_calls,
                "vlm_agreed": self._vlm_agreed,
                "top": top,
            }
