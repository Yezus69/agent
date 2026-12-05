import copy
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from couch.brain.cortex import GOAL_DIM, ProgressSenseNet, encode_goal_str


class GlobalProgressArchive:
    """Pure-pixel DINOv3 Diversity Reservoir + Outcome-Grounded Bradley-Terry Progress Archive (H1 & H6 strict).

    Retains up to `cap` visually distinct states across the entire game (evicting only the most visually
    redundant state so early hubs/hazards are never forgotten while deeper frontiers accumulate).
    Uses monotonic integer IDs so evictions never corrupt preference pairs.
    """

    def __init__(self, cap: int = 1500, dedup_thr: float = 0.945, full_dedup_thr: float = 0.88, max_prefs: int = 20000):
        self.cap = int(cap)
        self.dedup_thr = float(dedup_thr)
        self.full_dedup_thr = float(full_dedup_thr)
        self.max_prefs = int(max_prefs)
        self.next_id = 1
        self.items: dict[int, dict] = {}
        self.prefs: list[tuple[int, int, float, float]] = []  # (id_a, id_b, pref in {-1,+1}, weight)
        self._ids_cache: list[int] = []
        self._cls_mat: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.items)

    def _invalidate(self):
        self._ids_cache = []
        self._cls_mat = None

    def _ensure_mat(self):
        if self._cls_mat is None or len(self._ids_cache) != len(self.items):
            self._ids_cache = list(self.items.keys())
            if not self._ids_cache:
                self._cls_mat = np.zeros((0, 768), dtype=np.float32)
            else:
                self._cls_mat = np.stack([self.items[i]["cls_u"] for i in self._ids_cache], axis=0).astype(np.float32)

    def max_sim(self, cls_u: np.ndarray) -> float:
        if not self.items:
            return 0.0
        self._ensure_mat()
        return float((self._cls_mat @ np.asarray(cls_u, dtype=np.float32)).max())

    def add_candidate(self, cand: dict) -> int | None:
        """Add an outcome-grounded candidate if visually distinct. Returns item_id if added, else None."""
        c = np.asarray(cand["cls_u"], dtype=np.float32)
        c = c / max(float(np.linalg.norm(c)), 1e-6)
        is_full = len(self.items) >= self.cap
        thr = self.full_dedup_thr if (is_full and not cand.get("is_win", False)) else self.dedup_thr
        prev_max_sim = 0.0
        if self.items:
            self._ensure_mat()
            prev_max_sim = float((self._cls_mat @ c).max())
            if prev_max_sim >= thr:
                return None

        if is_full:
            # Evict the most visually redundant NON-WIN item, gently protecting heavily-judged anchors
            # so preference pairs accumulate monotonically instead of churning!
            self._ensure_mat()
            gram = self._cls_mat @ self._cls_mat.T
            np.fill_diagonal(gram, -1.0)
            redundancy = gram.max(axis=1)
            for idx_i, iid_i in enumerate(self._ids_cache):
                it_i = self.items[iid_i]
                if it_i.get("is_win", False):
                    redundancy[idx_i] -= 10.0
                else:
                    redundancy[idx_i] -= 0.015 * min(10, int(it_i.get("judged", 0)))
            ev_id = self._ids_cache[int(np.argmax(redundancy))]
            del self.items[ev_id]
            self.prefs = [p for p in self.prefs if p[0] != ev_id and p[1] != ev_id]
            self._invalidate()

        iid = self.next_id
        self.next_id += 1
        self.items[iid] = {
            "id": iid,
            "feat": cand["feat"].half().cpu().clone(),
            "cls_u": c,
            "clip": [np.asarray(fr, dtype=np.uint8).copy() for fr in cand["clip"]],
            "meta": str(cand.get("meta", "")),
            "phi": 0.0,
            "haz_sum": 0.0,
            "haz_cnt": 0,
            "judged": 0,
            "novel": bool(prev_max_sim < 0.78 or ("stage_hud=YES" in str(cand.get("meta", ""))) or ("fade1" in str(cand.get("meta", "")))),
            "is_win": bool(cand.get("is_win", False)),
        }
        self._invalidate()
        return iid

    def add_candidates(self, cands: list[dict], max_add: int = 24) -> int:
        added = 0
        for c in cands:
            if added >= max_add:
                break
            if self.add_candidate(c) is not None:
                added += 1
        return added

    def add_win_chain(self, cands_seq: list[dict], rng: np.random.Generator) -> int:
        """Zero-VLM self-verified temporal preference pairs from a real pixel HUD objective win (H1 & H3)."""
        if len(cands_seq) < 2:
            return 0
        ids = []
        for c in cands_seq:
            iid = self.add_candidate({**c, "is_win": True})
            if iid is not None:
                ids.append(iid)
            elif self.items:
                self._ensure_mat()
                cu = np.asarray(c["cls_u"], dtype=np.float32)
                cu = cu / max(float(np.linalg.norm(cu)), 1e-6)
                near_id = self._ids_cache[int(np.argmax(self._cls_mat @ cu))]
                self.items[near_id]["is_win"] = True
                ids.append(near_id)
        added_p = 0
        # Late-in-winning-life strictly beats early-in-winning-life
        for j in range(len(ids) - 1):
            for k in range(j + 1, len(ids)):
                if ids[k] != ids[j]:
                    self.prefs.append((ids[k], ids[j], 1.0, 2.0))
                    added_p += 1
        # Final winning moments strictly beat random non-winning archive states
        non_wins = [i for i, it in self.items.items() if not it.get("is_win", False)]
        if non_wins and ids:
            win_tail = ids[-min(3, len(ids)) :]
            picks = rng.choice(non_wins, size=min(12, len(non_wins)), replace=False)
            for wi in win_tail:
                for nw in picks:
                    self.prefs.append((int(wi), int(nw), 1.0, 2.0))
                    added_p += 1
        if len(self.prefs) > self.max_prefs:
            self.prefs = self.prefs[-self.max_prefs :]
        return added_p

    def select_pairs(self, k: int, rng: np.random.Generator) -> list[tuple[int, int]]:
        """Within-stage stratified pairing: 65% within active-stage comparisons (prevents phi saturation at
        stage entry so fine mountain/boss climbing stays razor-sharp!), 20% unjudged insertion, 15% cross-stage.
        """
        ids = list(self.items.keys())
        n = len(ids)
        if n < 2:
            return []

        ids_by_phi = sorted(ids, key=lambda i: self.items[i]["phi"])
        q_idxs = np.unique(np.linspace(0, n - 1, min(8, n)).round().astype(int))
        anchors = [ids_by_phi[int(q)] for q in q_idxs]
        unjudged = sorted(ids, key=lambda i: (self.items[i]["judged"], -i))
        stage_ids = [
            i for i in ids
            if ("stage_hud=YES" in self.items[i].get("meta", "") or "_st1" in self.items[i].get("meta", ""))
        ]
        stage_by_phi = sorted(stage_ids, key=lambda i: self.items[i]["phi"]) if len(stage_ids) >= 2 else []
        top_cut = max(2, int(0.30 * n))
        frontier = ids_by_phi[-top_cut:]

        pairs: list[tuple[int, int]] = []
        seen: set[tuple[int, int]] = set()

        def _push(a: int, b: int) -> bool:
            if a == b:
                return False
            key = (min(a, b), max(a, b))
            if key in seen:
                return False
            seen.add(key)
            pairs.append((a, b))
            return True

        # 0) IMMEDIATE novelty-first top-anchor calibration: any newly discovered room/area/stage
        # (low max_sim < 0.78, post-fade, or stage_hud=YES) with <3 judgments gets paired IMMEDIATELY
        # against the current TOP-phi anchors so new areas (Castle Lobby, BoB, Summit) NEVER sit at phi=0!
        top_anchors = ids_by_phi[-min(6, n) :]
        urgent = [i for i in ids if self.items[i].get("novel", False) and self.items[i]["judged"] < 3]
        urgent.sort(key=lambda i: (self.items[i]["judged"], -i))
        n_urg = max(1, int(0.40 * k))
        for a in urgent:
            if len(pairs) >= min(k, n_urg):
                break
            b = int(top_anchors[int(rng.integers(0, len(top_anchors)))])
            if not _push(int(a), b):
                b2 = int(anchors[int(rng.integers(0, len(anchors)))])
                _push(int(a), b2)

        # 1) Within-stage sharpening (up to 45%): compare newest/top states inside active stages against stage peers
        if len(stage_by_phi) >= 4:
            n_stage = len(pairs) + max(1, int(0.45 * k))
            st_unjudged = sorted(stage_ids, key=lambda i: (self.items[i]["judged"], -i))
            st_top = stage_by_phi[-max(2, int(0.40 * len(stage_by_phi))):]
            for a in st_unjudged:
                if len(pairs) >= min(k, n_stage):
                    break
                b = int(stage_by_phi[int(rng.integers(0, len(stage_by_phi)))])
                _push(int(a), b)
            tries = 0
            while len(pairs) < min(k, n_stage) and tries < k * 10:
                tries += 1
                pool = st_top if (tries % 2 == 0 and len(st_top) >= 2) else stage_by_phi
                a, b = rng.choice(pool, size=2, replace=False)
                _push(int(a), int(b))

        # 2) Unjudged global anchor insertion (25%)
        n_ins = len(pairs) + max(1, int(0.25 * k))
        for a in unjudged:
            if len(pairs) >= min(k, n_ins):
                break
            b = int(anchors[int(rng.integers(0, len(anchors)))])
            _push(int(a), b)

        # 3) Remaining: global frontier sharpening & cross-stage calibration (15%)
        tries = 0
        while len(pairs) < k and tries < k * 12:
            tries += 1
            if tries % 2 == 0 and len(frontier) >= 2:
                a, b = rng.choice(frontier, size=2, replace=False)
                _push(int(a), int(b))
            else:
                ia, ib = rng.choice(ids, size=2, replace=False)
                _push(int(ia), int(ib))
        return pairs

    def record_judgments(self, pairs: list[tuple[int, int]], results: list[dict]) -> dict:
        agreed = 0
        for (ia, ib), res in zip(pairs, results):
            if ia not in self.items or ib not in self.items:
                continue
            self.items[ia]["judged"] += 1
            self.items[ib]["judged"] += 1
            self.items[ia]["haz_sum"] += float(res.get("haz_a", 0.0))
            self.items[ia]["haz_cnt"] += 1
            self.items[ib]["haz_sum"] += float(res.get("haz_b", 0.0))
            self.items[ib]["haz_cnt"] += 1
            pref = float(res.get("pref", 0.0))
            if pref != 0.0:
                agreed += 1
                self.prefs.append((ia, ib, pref, 1.0))
        if len(self.prefs) > self.max_prefs:
            self.prefs = self.prefs[-self.max_prefs :]
        return {"pairs": len(pairs), "agreed": agreed}

    def add_empirical_debias_pairs(self, feat_pairs: list[tuple[np.ndarray, np.ndarray]], weight: float = 1.6) -> int:
        """0-VLM empirical topological de-biasing: match (onward_frontier_feat, dead_end_feat) to nearest
        archive items and append (live > dead_end) preferences so ProgressSenseNet self-corrects VLM
        slope/dead-end illusions from real physical experience!
        """
        if not feat_pairs or len(self.items) < 2:
            return 0
        self._ensure_mat()
        added = 0
        for f_live, f_dead in feat_pairs:
            c_l = np.asarray(f_live[:768], dtype=np.float32)
            c_l = c_l / max(float(np.linalg.norm(c_l)), 1e-6)
            c_d = np.asarray(f_dead[:768], dtype=np.float32)
            c_d = c_d / max(float(np.linalg.norm(c_d)), 1e-6)
            sl = self._cls_mat @ c_l
            sd = self._cls_mat @ c_d
            il_idx, id_idx = int(np.argmax(sl)), int(np.argmax(sd))
            if float(sl[il_idx]) < 0.78 or float(sd[id_idx]) < 0.78:
                continue
            ia, ib = int(self._ids_cache[il_idx]), int(self._ids_cache[id_idx])
            if ia != ib:
                self.prefs.append((ia, ib, +1.0, float(weight)))
                added += 1
        if len(self.prefs) > self.max_prefs:
            self.prefs = self.prefs[-self.max_prefs :]
        return added

    def fit_net(
        self,
        prog_net: ProgressSenseNet,
        opt: torch.optim.Optimizer,
        device: torch.device,
        goal_str: str = "",
        steps: int = 100,
        bs: int = 64,
    ) -> dict:
        valid_prefs = [p for p in self.prefs if p[0] in self.items and p[1] in self.items]
        if len(valid_prefs) < 4:
            return {"steps": 0, "prefs": len(valid_prefs), "acc": 0.0}

        rng = np.random.default_rng(len(valid_prefs) + len(self.items) * 31)
        g_vec = torch.from_numpy(encode_goal_str(goal_str)).to(device=device, dtype=torch.float32)
        haz_ids = [i for i, it in self.items.items() if it["haz_cnt"] > 0]
        prog_net.train()
        bt_sum = hz_sum = acc_sum = 0.0
        n_steps = 0

        for _ in range(int(steps)):
            idx = rng.integers(0, len(valid_prefs), size=min(int(bs), len(valid_prefs)))
            batch = [valid_prefs[int(j)] for j in idx]
            fa = torch.stack([self.items[a]["feat"].float() for a, _, _, _ in batch]).to(device)
            fb = torch.stack([self.items[b]["feat"].float() for _, b, _, _ in batch]).to(device)
            pr = torch.tensor([p for _, _, p, _ in batch], device=device, dtype=torch.float32)
            wt = torch.tensor([w for _, _, _, w in batch], device=device, dtype=torch.float32)
            ge = g_vec.unsqueeze(0).expand(len(batch), GOAL_DIM)

            phi_a, _ = prog_net(fa, depth=torch.zeros(len(batch), device=device, dtype=torch.long), goal_emb=ge)
            phi_b, _ = prog_net(fb, depth=torch.zeros(len(batch), device=device, dtype=torch.long), goal_emb=ge)
            margin = pr * (phi_a - phi_b)
            l_bt = (F.softplus(-margin) * wt).sum() / wt.sum().clamp_min(1.0)
            # Mild centering allows phi to span [-5.5 .. +5.5] across hubs -> climbing -> boss without saturation!
            l_reg = 0.005 * (phi_a.pow(2).mean() + phi_b.pow(2).mean())

            l_haz = torch.tensor(0.0, device=device)
            if len(haz_ids) >= 4:
                h_pick = [haz_ids[int(j)] for j in rng.integers(0, len(haz_ids), size=min(int(bs), len(haz_ids)))]
                fh = torch.stack([self.items[i]["feat"].float() for i in h_pick]).to(device)
                yh = torch.tensor([self.items[i]["haz_sum"] / max(1, self.items[i]["haz_cnt"]) for i in h_pick], device=device, dtype=torch.float32)
                ge_h = g_vec.unsqueeze(0).expand(len(h_pick), GOAL_DIM)
                _, hl = prog_net(fh, depth=torch.zeros(len(h_pick), device=device, dtype=torch.long), goal_emb=ge_h)
                l_haz = F.binary_cross_entropy_with_logits(hl, yh)

            loss = l_bt + 0.75 * l_haz + l_reg
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(prog_net.parameters(), 2.0)
            opt.step()

            bt_sum += float(l_bt.detach())
            hz_sum += float(l_haz.detach())
            acc_sum += float(((phi_a - phi_b) * pr > 0).float().mean().detach())
            n_steps += 1

        # Refresh cached phi on all archive items for stratified pairing & visual audit
        prog_net.eval()
        all_ids = list(self.items.keys())
        with torch.no_grad():
            for s0 in range(0, len(all_ids), 128):
                chunk_ids = all_ids[s0 : s0 + 128]
                fc = torch.stack([self.items[i]["feat"].float() for i in chunk_ids]).to(device)
                ge_c = g_vec.unsqueeze(0).expand(len(chunk_ids), GOAL_DIM)
                phis, _ = prog_net(fc, depth=torch.zeros(len(chunk_ids), device=device, dtype=torch.long), goal_emb=ge_c)
                for iid, pv in zip(chunk_ids, phis.cpu().numpy()):
                    self.items[iid]["phi"] = float(pv)

        phis_all = np.array([it["phi"] for it in self.items.values()], dtype=np.float32)
        return {
            "steps": n_steps,
            "items": len(self.items),
            "prefs": len(valid_prefs),
            "bt": round(bt_sum / max(1, n_steps), 4),
            "haz_l": round(hz_sum / max(1, n_steps), 4),
            "acc": round(acc_sum / max(1, n_steps), 3),
            "phi_med": round(float(np.median(phis_all)), 2),
            "phi_p75": round(float(np.percentile(phis_all, 75)), 2),
            "phi_p90": round(float(np.percentile(phis_all, 90)), 2),
        }

    def save_audit_sheet(self, path: Path, top_k: int = 6):
        """Save crisp visual audit sheet: Row 1 = Top-K highest-phi states, Row 2 = Bottom-K lowest-phi states."""
        if len(self.items) < 2:
            return
        ordered = sorted(self.items.values(), key=lambda x: x["phi"], reverse=True)
        top = ordered[: min(top_k, len(ordered))]
        bot = list(reversed(ordered[-min(top_k, len(ordered)) :]))
        cols = max(len(top), len(bot))
        W, H, hdr = 240, 180, 22
        canvas = Image.new("RGB", (cols * W, 2 * (H + hdr)), (18, 18, 18))
        dr = ImageDraw.Draw(canvas)
        for row_i, (grp, col_txt) in enumerate(((top, (170, 255, 170)), (bot, (255, 175, 175)))):
            y0 = row_i * (H + hdr)
            for c, it in enumerate(grp):
                x0 = c * W
                hz = it["haz_sum"] / max(1, it["haz_cnt"])
                tag = f"phi={it['phi']:+.2f} hz={hz:.2f} j={it['judged']} {it['meta'][:18]}"
                dr.text((x0 + 3, y0 + 3), tag[:36], fill=col_txt)
                fr = it["clip"][-1]
                im = Image.fromarray(fr).resize((W, H), Image.Resampling.LANCZOS)
                canvas.paste(im, (x0, y0 + hdr))
        path.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(path, quality=90)

    def state_dict(self) -> dict:
        slim_items = {}
        for iid, it in self.items.items():
            # Save downscaled audit thumbnails (160x120) on disk so archive resumes cleanly without bloat
            thumbs = [
                np.asarray(Image.fromarray(fr).resize((320, 240), Image.Resampling.LANCZOS), dtype=np.uint8)
                for fr in it["clip"]
            ]
            slim_items[iid] = {**it, "clip": thumbs}
        return {"next_id": self.next_id, "items": slim_items, "prefs": list(self.prefs)}

    def load_state_dict(self, sd: dict):
        self.next_id = int(sd.get("next_id", 1))
        self.items = dict(sd.get("items", {}))
        self.prefs = list(sd.get("prefs", []))
        self._invalidate()


class AsyncProgressJudge:
    """Non-blocking GPU-2 Qwen4 Outcome-Grounded Progress Judge + CPU ProgressSenseNet Refiner.
    Zero stall on GPUs 0+1! Runs continuously in background while 10 Hz PPO trains at full speed.
    """

    def __init__(
        self,
        coach,
        game: str,
        prog_net_init: ProgressSenseNet,
        *,
        pairs_per_batch: int = 16,
        cap: int = 1500,
        dedup_thr: float = 0.945,
        full_dedup_thr: float = 0.88,
        seed: int = 0,
    ):
        self.coach = coach
        self.game = str(game)
        self.pairs_per_batch = int(pairs_per_batch)
        self.archive = GlobalProgressArchive(cap=cap, dedup_thr=dedup_thr, full_dedup_thr=full_dedup_thr)
        self.rng = np.random.default_rng(int(seed))
        self.cpu_net = copy.deepcopy(prog_net_init).cpu()
        self.cpu_opt = torch.optim.AdamW(self.cpu_net.parameters(), lr=8e-4, weight_decay=0.08)

        self._lock = threading.Lock()
        self._arch_lock = threading.Lock()
        self._cand_q: deque = deque(maxlen=4)
        self._win_q: deque = deque(maxlen=8)
        self._debias_q: deque = deque(maxlen=8)
        self._goal_q: deque = deque(maxlen=4)
        self._latest_sd: dict | None = None
        self._latest_ver = 0
        self._synced_ver = 0
        self._latest_stats: dict = {"items": 0, "prefs": 0, "acc": 0.0, "phi_med": 0.0, "calls": 0}
        self._audit_req: Path | None = None
        self.active_goal = ""
        self.total_calls = 0

        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self):
        if self._thread is None or not self._thread.is_alive():
            self._stop.clear()
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()

    def stop(self):
        self._stop.set()
        self._wake.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=5.0)

    def submit_candidates(self, cands: list[dict]):
        if not cands:
            return
        with self._lock:
            self._cand_q.append(cands)
        self._wake.set()

    def submit_win_chain(self, cands_seq: list[dict]):
        if len(cands_seq) < 2:
            return
        with self._lock:
            self._win_q.append(cands_seq)
        self._wake.set()

    def submit_debias_pairs(self, feat_pairs: list[tuple[np.ndarray, np.ndarray]]):
        if not feat_pairs:
            return
        with self._lock:
            self._debias_q.append(list(feat_pairs))
        self._wake.set()

    def submit_goal_card(self, rgb_hi: np.ndarray):
        with self._lock:
            if self.active_goal:
                return
            self._goal_q.append(np.asarray(rgb_hi, dtype=np.uint8).copy())
        self._wake.set()

    def request_audit_sheet(self, path: Path):
        with self._lock:
            self._audit_req = Path(path)
        self._wake.set()

    def get_active_goal(self) -> str:
        with self._lock:
            return self.active_goal

    def get_stats(self) -> dict:
        with self._lock:
            return dict(self._latest_stats)

    def save_archive(self, path: Path):
        with self._arch_lock:
            sd = self.archive.state_dict()
        tmp = Path(path).with_suffix(".pt.tmp")
        torch.save(sd, tmp)
        tmp.replace(path)

    def load_archive(self, path: Path) -> int:
        sd = torch.load(path, map_location="cpu", weights_only=False)
        with self._arch_lock:
            self.archive.load_state_dict(sd)
            phis = [float(it.get("phi", 0.0)) for it in self.archive.items.values()]
            if phis:
                pa = np.array(phis, dtype=np.float32)
                with self._lock:
                    self._latest_stats.update(
                        {
                            "items": len(self.archive),
                            "prefs": len(self.archive.prefs),
                            "phi_med": round(float(np.median(pa)), 2),
                            "phi_p75": round(float(np.percentile(pa, 75)), 2),
                            "phi_p90": round(float(np.percentile(pa, 90)), 2),
                        }
                    )
            return len(self.archive)

    def _run_one_cycle(self, fit_steps: int = 100) -> dict | None:
        # 1) Read any pending screen-printed level objective
        goal_img = None
        with self._lock:
            if self._goal_q and not self.active_goal:
                goal_img = self._goal_q.popleft()
        if goal_img is not None and self.coach is not None:
            try:
                g_txt = self.coach.read_goal_from_frames(self.game, [goal_img], scale=1, timeout=30.0)
                self.total_calls += 1
                if g_txt:
                    with self._lock:
                        self.active_goal = g_txt
                    print(f"[prog_judge] READ SCREEN OBJECTIVE: {g_txt!r}", flush=True)
            except Exception:
                pass

        # 2) Drain queued candidates, self-verified winning chains, and empirical Atlas dead-end de-biasing pairs
        cands_all, wins_all, debias_all = [], [], []
        with self._lock:
            while self._cand_q:
                cands_all.extend(self._cand_q.popleft())
            while self._win_q:
                wins_all.append(self._win_q.popleft())
            while self._debias_q:
                debias_all.extend(self._debias_q.popleft())

        with self._arch_lock:
            add_lim = 4 if len(self.archive) >= self.archive.cap else 24
            n_added = self.archive.add_candidates(cands_all, max_add=add_lim) if cands_all else 0
            win_pairs = 0
            for wc in wins_all:
                win_pairs += self.archive.add_win_chain(wc, self.rng)
            debias_pairs = self.archive.add_empirical_debias_pairs(debias_all) if debias_all else 0
            if len(self.archive) < 2:
                return None
            pairs = self.archive.select_pairs(self.pairs_per_batch, self.rng) if self.coach is not None else []
            pair_clips = [(self.archive.items[a]["clip"], self.archive.items[b]["clip"]) for a, b in pairs]
            pair_metas = [(self.archive.items[a]["meta"], self.archive.items[b]["meta"]) for a, b in pairs]

        # 3) Query GPU-2 Qwen4 Reasoning-First JSON symmetric judge (high-res lossless PNGs, outside lock!)
        j_stats = {"pairs": 0, "agreed": 0, "dt_s": 0.0}
        if self.coach is not None and pairs:
            cur_goal = self.get_active_goal()
            try:
                results, dt_s = self.coach.judge_pairs_symmetric(
                    self.game, pair_clips, goals=[cur_goal] * len(pairs), metas=pair_metas, scale=1, timeout=120.0
                )
                self.total_calls += 2 * len(pairs)
                with self._arch_lock:
                    j_stats = self.archive.record_judgments(pairs, results)
                j_stats["dt_s"] = round(float(dt_s), 2)
            except Exception as exc:
                print(f"[prog_judge WARN] {exc}", flush=True)

        # 4) Fit ProgressSenseNet on CPU (zero GPU-0 contention!)
        with self._arch_lock:
            fit_m = self.archive.fit_net(
                self.cpu_net, self.cpu_opt, torch.device("cpu"), goal_str=self.get_active_goal(), steps=fit_steps, bs=64
            )
        sd_snap = {k: v.detach().cpu().clone() for k, v in self.cpu_net.state_dict().items()}
        audit_p = None
        with self._lock:
            if fit_m.get("steps", 0) > 0:
                self._latest_sd = sd_snap
                self._latest_ver += 1
            self._latest_stats = {
                **fit_m,
                "added": n_added,
                "win_p": win_pairs,
                "j_ag": f"{j_stats['agreed']}/{j_stats['pairs']}",
                "j_s": j_stats.get("dt_s", 0.0),
                "calls": self.total_calls,
            }
            audit_p = self._audit_req
            self._audit_req = None
        if audit_p is not None:
            with self._arch_lock:
                self.archive.save_audit_sheet(audit_p)
        return self.get_stats()

    def warmup_sync(
        self,
        cands: list[dict],
        prog_net_gpu: ProgressSenseNet,
        *,
        n_batches: int = 2,
        audit_path: Path | None = None,
    ) -> dict:
        """Fast ~16s startup calibration so ProgressSenseNet is accurate from Update #1!"""
        self.archive.add_candidates(cands, max_add=48)
        st = {}
        for _ in range(max(1, int(n_batches))):
            st = self._run_one_cycle(fit_steps=160) or st
        if audit_path is not None:
            self.archive.save_audit_sheet(audit_path)
        self.sync_into(prog_net_gpu, alpha=1.0)
        return st

    def sync_into(self, prog_net_gpu: ProgressSenseNet, alpha: float = 0.45) -> tuple[bool, dict]:
        """Smoothly blend latest async ProgressSenseNet weights into GPU-0 model (<0.5 ms)."""
        with self._lock:
            if self._latest_sd is None or self._latest_ver == self._synced_ver:
                return False, dict(self._latest_stats)
            sd = self._latest_sd
            self._synced_ver = self._latest_ver
            stats = dict(self._latest_stats)
        dev = next(prog_net_gpu.parameters()).device
        with torch.no_grad():
            for k, p in prog_net_gpu.state_dict().items():
                src = sd[k].to(dev)
                if alpha >= 0.999 or not p.is_floating_point():
                    p.copy_(src)
                else:
                    p.mul_(1.0 - alpha).add_(src, alpha=alpha)
        return True, stats

    def _loop(self):
        while not self._stop.is_set():
            self._wake.wait(timeout=1.0)
            self._wake.clear()
            if self._stop.is_set():
                break
            self._run_one_cycle(fit_steps=100)
            # Yield GPU-2 headroom to async frontier scouts once archive is well-populated
            with self._lock:
                n_pr = len(self.archive.prefs)
                has_win = bool(self._win_q)
            with self._arch_lock:
                has_urg = any(it.get("novel", False) and int(it.get("judged", 0)) < 3 for it in self.archive.items.values())
            if not has_win and not has_urg:
                wait_s = 4.0 if n_pr >= 4000 else (1.5 if n_pr >= 1500 else 0.2)
                self._stop.wait(timeout=wait_s)
