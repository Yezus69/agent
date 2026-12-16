from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from couch.brain.coach import make_contact_sheet


def _l2_norm(v: np.ndarray) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(arr))
    return arr / max(n, 1e-8)


@dataclass
class EpisodicEntry:
    entry_id: int
    key_emb: np.ndarray  # (1024,) normalized SigLIP2 visual key of frontier scene
    scene_summary: str
    next_tactic: str
    subgoals: list[str] = field(default_factory=list)
    failed_attempts: list[str] = field(default_factory=list)
    peak_progress: float = 0.0
    visits: int = 1


class VisualEpisodicMemory:
    """Timescale-1 visual-keyed cross-life episodic memory (SASH upper-tier analog, H1/H6/H7 strict).

    Keys each frontier failure diagnosis by the normalized SigLIP2 visual embedding of the frontier
    scene so lessons from one location never overwrite or pollute another, and returning to a
    frontier automatically retrieves what failed there last life and what new tactic to try next.
    Strictly empty and disabled under test_mode=True (H7).
    """

    def __init__(
        self,
        *,
        merge_sim: float = 0.65,
        max_entries: int = 32,
        test_mode: bool = False,
        ref_mu: np.ndarray | None = None,
    ) -> None:
        self.merge_sim = float(merge_sim)
        self.max_entries = int(max_entries)
        self.test_mode = bool(test_mode)
        self.ref_mu: np.ndarray | None = None if ref_mu is None else np.asarray(ref_mu, dtype=np.float32).reshape(-1)
        self.entries: list[EpisodicEntry] = []
        self._next_id = 0

    def set_ref_mu(self, mu: np.ndarray | None) -> None:
        if mu is not None and len(mu) > 0:
            self.ref_mu = np.asarray(mu, dtype=np.float32).reshape(-1)

    def _embed_key(self, v: np.ndarray) -> np.ndarray:
        arr = np.asarray(v, dtype=np.float32).reshape(-1)
        if self.ref_mu is not None and self.ref_mu.shape == arr.shape:
            arr = arr - self.ref_mu
        return _l2_norm(arr)

    def record(
        self,
        key_emb: np.ndarray,
        *,
        scene_summary: str,
        what_failed: str,
        next_tactic: str,
        subgoals: Sequence[str] = (),
        peak_progress: float = 0.0,
    ) -> EpisodicEntry:
        if self.test_mode:
            raise RuntimeError("VisualEpisodicMemory.record is forbidden in test_mode (H7)")
        raw_k = np.asarray(key_emb, dtype=np.float32).reshape(-1)
        k_cent = self._embed_key(raw_k)
        clean_fail = str(what_failed).strip()[:180]
        clean_tactic = str(next_tactic).strip()[:220]
        clean_scene = str(scene_summary).strip()[:120]
        clean_subs = [str(s).strip()[:100] for s in subgoals if str(s).strip()][:4]

        best_e: EpisodicEntry | None = None
        best_sim = -1.0
        for e in self.entries:
            sim = float(np.dot(k_cent, self._embed_key(e.key_emb)))
            if sim > best_sim:
                best_sim = sim
                best_e = e

        if best_e is not None and best_sim >= self.merge_sim:
            # Update existing visual landmark memory in-place (EMA raw key + append failed attempt)
            best_e.key_emb = (0.75 * best_e.key_emb + 0.25 * raw_k).astype(np.float32)
            best_e.visits += 1
            best_e.peak_progress = max(best_e.peak_progress, float(peak_progress))
            if clean_scene:
                best_e.scene_summary = clean_scene
            if clean_fail and clean_fail.lower() not in (f.lower() for f in best_e.failed_attempts):
                best_e.failed_attempts.append(clean_fail)
                best_e.failed_attempts = best_e.failed_attempts[-5:]
            if clean_tactic:
                best_e.next_tactic = clean_tactic
            if clean_subs:
                best_e.subgoals = clean_subs
            return best_e

        entry = EpisodicEntry(
            entry_id=self._next_id,
            key_emb=raw_k,
            scene_summary=clean_scene,
            next_tactic=clean_tactic,
            subgoals=clean_subs,
            failed_attempts=[clean_fail] if clean_fail else [],
            peak_progress=float(peak_progress),
        )
        self._next_id += 1
        self.entries.append(entry)
        if len(self.entries) > self.max_entries:
            self.entries.sort(key=lambda e: (round(e.peak_progress, 2), e.visits, e.entry_id))
            self.entries.pop(0)
        return entry

    def retrieve(
        self,
        vis_emb: np.ndarray,
        *,
        top_k: int = 2,
        min_sim: float = 0.45,
    ) -> list[tuple[float, EpisodicEntry]]:
        if self.test_mode or not self.entries:
            return []
        q = self._embed_key(vis_emb)
        scored = [(float(np.dot(q, self._embed_key(e.key_emb))), e) for e in self.entries]
        scored = [(s, e) for s, e in scored if s >= min_sim]
        scored.sort(key=lambda x: x[0], reverse=True)
        return scored[: max(1, int(top_k))]

    def format_for_scene(self, vis_emb: np.ndarray, *, top_k: int = 2, min_sim: float = 0.45) -> list[str]:
        hits = self.retrieve(vis_emb, top_k=top_k, min_sim=min_sim)
        lines: list[str] = []
        for _, e in hits:
            fails = "; ".join(e.failed_attempts[-2:])
            sub_txt = f" Subgoals: {' -> '.join(e.subgoals[:3])}." if e.subgoals else ""
            fail_txt = f" Avoid repeating: {fails}." if fails else ""
            lines.append(f"[{e.scene_summary or 'Frontier'}] Try: {e.next_tactic}.{sub_txt}{fail_txt}")
        return lines

    def all_prior_failures(self, vis_emb: np.ndarray, *, min_sim: float = 0.55) -> list[str]:
        hits = self.retrieve(vis_emb, top_k=2, min_sim=min_sim)
        out: list[str] = []
        for _, e in hits:
            out.extend(e.failed_attempts)
        return out[-6:]

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = [
            {
                "entry_id": e.entry_id,
                "key_emb": e.key_emb.tolist(),
                "scene_summary": e.scene_summary,
                "next_tactic": e.next_tactic,
                "subgoals": e.subgoals,
                "failed_attempts": e.failed_attempts,
                "peak_progress": e.peak_progress,
                "visits": e.visits,
            }
            for e in self.entries
        ]
        doc: dict[str, Any] = {"entries": payload}
        if self.ref_mu is not None:
            doc["ref_mu"] = self.ref_mu.tolist()
        p.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        return p

    def load(self, path: str | Path) -> int:
        if self.test_mode:
            return 0
        p = Path(path)
        if not p.exists():
            return 0
        data = json.loads(p.read_text(encoding="utf-8"))
        if data.get("ref_mu") is not None:
            self.ref_mu = np.asarray(data["ref_mu"], dtype=np.float32).reshape(-1)
        self.entries.clear()
        for d in data.get("entries", []):
            e = EpisodicEntry(
                entry_id=int(d.get("entry_id", self._next_id)),
                key_emb=np.asarray(d["key_emb"], dtype=np.float32).reshape(-1),
                scene_summary=str(d.get("scene_summary", "")),
                next_tactic=str(d.get("next_tactic", "")),
                subgoals=list(d.get("subgoals", [])),
                failed_attempts=list(d.get("failed_attempts", [])),
                peak_progress=float(d.get("peak_progress", 0.0)),
                visits=int(d.get("visits", 1)),
            )
            self.entries.append(e)
            self._next_id = max(self._next_id, e.entry_id + 1)
        return len(self.entries)


def extract_frontier_failure_clip(
    frames_rgb: np.ndarray,
    vis_pooled: np.ndarray,
    dense_progress: np.ndarray,
    out_sheet: Path | str,
    *,
    num_frames: int = 12,
    pre_ticks: int = 40,
    post_ticks: int = 90,
) -> tuple[Path, np.ndarray, int, float]:
    """Crop a crisp ~13s chronological contact sheet centered on the furthest visual frontier reached (H1 strict)."""
    t_len = min(len(frames_rgb), len(vis_pooled), len(dense_progress))
    prog = np.asarray(dense_progress[:t_len], dtype=np.float32)
    peak_val = float(prog.max()) if t_len > 0 else 0.0
    # Locate the latest sustained frontier peak (>= 92% of peak) so noisy early spikes never hide the real frontier
    if peak_val > 0.05:
        pk_idxs = np.flatnonzero(prog >= peak_val * 0.92)
        t_peak = int(pk_idxs[-1]) if len(pk_idxs) > 0 else int(np.argmax(prog))
        # Pull back slightly only if peak sits at the final 3s so we capture approach + stall/failure
        if len(pk_idxs) > 1 and t_peak > t_len - 30:
            mid_candidates = pk_idxs[pk_idxs <= max(0, t_len - 40)]
            if len(mid_candidates) > 0:
                t_peak = int(mid_candidates[-1])
    else:
        t_peak = max(0, t_len // 2)
    t0 = max(0, t_peak - int(pre_ticks))
    t1 = min(t_len - 1, t_peak + int(post_ticks))
    if t1 - t0 < num_frames:
        t0 = max(0, t1 - max(num_frames, 60))
    idxs = np.linspace(t0, t1, num=min(num_frames, max(1, t1 - t0 + 1))).round().astype(int).tolist()
    sheet = Path(out_sheet)
    make_contact_sheet(
        [frames_rgb[i] for i in idxs],
        [f"#{k + 1} t={i}" for k, i in enumerate(idxs)],
        sheet,
        cols=4,
    )
    key_slice = vis_pooled[max(0, t_peak - 10) : min(len(vis_pooled), t_peak + 20)].astype(np.float32)
    key_emb = key_slice.mean(axis=0).astype(np.float32)
    return sheet, key_emb, t_peak, peak_val
