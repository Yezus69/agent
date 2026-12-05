import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from couch.brain.tri_eye import GRID_H, GRID_W

SECTOR_NAMES = ("FAR_LEFT(x=0.1)", "LEFT(x=0.3)", "CENTER(x=0.5)", "RIGHT(x=0.7)", "FAR_RIGHT(x=0.9)")


def depth_sectors(depth_ch0: np.ndarray) -> tuple[list[float], int, float]:
    """Compute 5 horizontal eye-level depth closeness sectors (rows 4..11).
    Higher value = closer solid obstacle; lower value = farther open space.
    Returns (sectors[5], most_open_idx, center_vs_open_margin).
    """
    band = np.asarray(depth_ch0, dtype=np.float32)[4:11, :]
    secs = [float(band[:, s * 4 : (s + 1) * 4].mean()) for s in range(5)]
    open_idx = int(np.argmin(secs))
    margin = float(secs[2] - secs[open_idx])
    return secs, open_idx, margin


def describe_tri_eye_state(
    depth_ch0: np.ndarray,
    dp_patches: np.ndarray | None = None,
    mu_v: np.ndarray | None = None,
    btn_probs: np.ndarray | None = None,
    buttons: tuple[str, ...] = (),
    loop_sim: float = 0.0,
    stuck_ticks: int = 0,
) -> tuple[str, dict]:
    """Zero-information-loss perception & policy summary for System-2 reasoning (H1 & H6 strict).
    Exposes Depth-Anything-V2 5-sector 3D openness, V-JEPA2/DINOv3 moving-object peak, 30s loop state,
    and CortexNet's live motor probabilities so System-2 never blindly steers into close walls.
    """
    secs, open_idx, margin = depth_sectors(depth_ch0)
    parts = [
        f"3D Depth closeness [FL,L,C,R,FR]={[round(v, 2) for v in secs]} "
        f"(lower=open path, higher=close wall; MOST OPEN={SECTOR_NAMES[open_idx]})."
    ]
    info = {"secs": secs, "open_idx": open_idx, "margin": margin}

    if dp_patches is not None:
        mag = np.linalg.norm(np.asarray(dp_patches, dtype=np.float32), axis=-1).reshape(GRID_H, GRID_W)
        mean_m = float(mag.mean()) + 1e-6
        pk = int(mag.argmax())
        pr, pc = divmod(pk, GRID_W)
        ratio = float(mag[pr, pc]) / mean_m
        mx = (pc + 0.5) / float(GRID_W)
        my = (pr + 0.5) / float(GRID_H)
        info["motion_peak"] = (mx, my, ratio)
        if ratio >= 2.2:
            parts.append(f"Strong moving object/hazard peak at (x={mx:.2f}, y={my:.2f}).")

    if mu_v is not None:
        mv = np.asarray(mu_v, dtype=np.float32)
        b_str = ""
        if btn_probs is not None and len(buttons) == len(btn_probs):
            bp = np.asarray(btn_probs, dtype=np.float32)
            top_b = [f"{bn}={bp[i]:.2f}" for i, bn in enumerate(buttons) if bp[i] >= 0.25]
            if top_b:
                b_str = " btns=" + ",".join(top_b[:3])
        parts.append(f"Fast policy aimed ({mv[0]:+.2f}, {mv[1]:+.2f}){b_str}.")

    if stuck_ticks >= 12 or loop_sim > 0.935:
        parts.append(
            f"STUCK/LOOPING in same spot ({stuck_ticks / 10.0:.1f}s, loop_sim={loop_sim:.2f})! "
            f"Do NOT keep pushing into the close wall — steer away toward {SECTOR_NAMES[open_idx]} (or f=-0.6 to turn around)!"
        )
    return " ".join(parts), info


def draw_policy_crosshair(rgb: np.ndarray, x: float, y: float) -> np.ndarray:
    """Draw a crisp red crosshair at normalized (x, y) on a high-res RGB frame for retrospective causal inspection."""
    im = Image.fromarray(np.asarray(rgb, dtype=np.uint8).copy())
    dr = ImageDraw.Draw(im)
    px = int(np.clip(round(float(x) * (im.width - 1)), 0, im.width - 1))
    py = int(np.clip(round(float(y) * (im.height - 1)), 0, im.height - 1))
    r = max(10, im.width // 32)
    dr.ellipse((px - r, py - r, px + r, py + r), outline=(255, 40, 40), width=3)
    dr.line((px - r - 6, py, px + r + 6, py), fill=(255, 40, 40), width=2)
    dr.line((px, py - r - 6, px, py + r + 6), fill=(255, 40, 40), width=2)
    return np.asarray(im, dtype=np.uint8)


class VisualDiversityReservoir:
    """Pure-pixel DINOv3 visual-coverage reservoir (H1 & H6 strict; zero fragile scene-depth counters).

    Retains verified retrospective counterfactual corrections across EVERY visually distinct room,
    bridge, cliff, platform, and arena. When capacity is reached, evicts the most visually redundant
    item (highest nearest-neighbor cosine similarity to another item) so earlier hubs and rooms are
    NEVER forgotten while deeper frontiers accumulate.
    """

    def __init__(self, cap: int = 2000, dedup_thr: float = 0.96):
        self.cap = int(cap)
        self.dedup_thr = float(dedup_thr)
        self.items: list[dict] = []
        self._cls_mat: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.items)

    def _ensure_mat(self):
        if self._cls_mat is None or len(self._cls_mat) != len(self.items):
            if not self.items:
                self._cls_mat = np.zeros((0, 768), dtype=np.float32)
            else:
                self._cls_mat = np.stack([it["cls_u"] for it in self.items], axis=0).astype(np.float32)

    def max_sim(self, cls_u: np.ndarray) -> float:
        if not self.items:
            return 0.0
        self._ensure_mat()
        return float((self._cls_mat @ np.asarray(cls_u, dtype=np.float32)).max())

    def add(self, item: dict) -> str:
        """Insert or refresh a correction item. Returns 'added', 'updated', or 'evicted_add'."""
        c = np.asarray(item["cls_u"], dtype=np.float32)
        c = c / max(float(np.linalg.norm(c)), 1e-6)
        item = {**item, "cls_u": c}

        if self.items:
            self._ensure_mat()
            sims = self._cls_mat @ c
            best_i = int(np.argmax(sims))
            # If nearly identical view already exists, overwrite with the newer causal correction!
            if float(sims[best_i]) >= self.dedup_thr:
                if item.get("thumb") is None and self.items[best_i].get("thumb") is not None:
                    item["thumb"] = self.items[best_i]["thumb"]
                self.items[best_i] = item
                self._cls_mat[best_i] = c
                return "updated"

        if len(self.items) < self.cap:
            self.items.append(item)
            self._cls_mat = None
            return "added"

        # Evict the most visually crowded/redundant item (never evicts rare rooms or unique frontiers!)
        self._ensure_mat()
        gram = self._cls_mat @ self._cls_mat.T
        np.fill_diagonal(gram, -1.0)
        redundancy = gram.max(axis=1)
        ev_i = int(np.argmax(redundancy))
        self.items[ev_i] = item
        self._cls_mat[ev_i] = c
        return "evicted_add"

    def sample(self, k: int, rng) -> list[dict]:
        n = len(self.items)
        if n == 0:
            return []
        idx = rng.integers(0, n, size=min(int(k), n))
        return [self.items[int(i)] for i in idx]

    def state_dict(self) -> dict:
        return {"cap": self.cap, "dedup_thr": self.dedup_thr, "items": self.items}

    def load_state_dict(self, sd: dict):
        self.cap = int(sd.get("cap", self.cap))
        self.dedup_thr = float(sd.get("dedup_thr", self.dedup_thr))
        self.items = list(sd.get("items", []))
        self._cls_mat = None
