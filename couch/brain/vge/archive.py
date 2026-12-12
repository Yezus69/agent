import base64
import io
import json
import urllib.request

import numpy as np
from PIL import Image


def _encode_cropped_jpg(frame_rgb: np.ndarray, crop_top_frac: float = 0.24) -> str:
    frames = frame_rgb[None] if frame_rgb.ndim == 3 else frame_rgb
    y0 = int(round(frames.shape[1] * crop_top_frac))
    row = np.concatenate(frames[:, y0:], axis=1)
    im = Image.fromarray(row).resize((256 * len(frames), 144), Image.Resampling.BILINEAR)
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
) -> int | None:
    prompt = (
        f"{manual_goal}\n\n"
        "Compare attempts A (first image) and B (second image) from the player's own experience. "
        "Each image shows a single view or consecutive views ordered left to right. "
        "For each attempt briefly describe what changed from its first to its last view. "
        "Which ending gives the player better access to the objective or achieves more of it? "
        "Use only the brief and visible evidence. Ignore camera changes or motion that reverses. "
        "If neither has an advantage, choose TIE.\n"
        'Return JSON only, with winner A, B or TIE. Format {"a":"change","b":"change","winner":"..."}.'
    )
    payload = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 128,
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
        text = raw["choices"][0]["message"]["content"].strip()
        result = json.loads(text.removeprefix("```json").removeprefix("```").removesuffix("```"))
        return {"A": 1, "B": -1, "TIE": 0}[result["winner"]]
    except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError):
        return None


def compare_frontiers(archive, pair):
    fa, ba, fb, bb = pair
    votes = []
    for left, right in ((ba, bb), (bb, ba)):
        if archive._stop:
            return
        vote = _query_vlm_pair(archive.vlm_url, archive.vlm_model, left, right, archive.manual_goal)
        archive._vlm_calls += 1
        if vote is None:
            archive._vlm_errors += 1
            return
        votes.append(vote)
    with archive._lock:
        a, b = archive.entries.get(fa), archive.entries.get(fb)
        if a is None or b is None or a.b64_crop != ba or b.b64_crop != bb:
            return
        a.vlm_matches += 1
        b.vlm_matches += 1
        if not votes[0] or votes[0] != -votes[1]:
            return
        archive._vlm_agreed += 1
        expected = 1.0 / (1.0 + np.exp(np.clip(b.vlm_elo - a.vlm_elo, -6.0, 6.0)))
        delta = 0.45 * (float(votes[0] > 0) - expected)
        a.vlm_elo = float(np.clip(a.vlm_elo + delta, -4.0, 4.0))
        b.vlm_elo = float(np.clip(b.vlm_elo - delta, -4.0, 4.0))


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
