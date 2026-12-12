"""Pure-pixel (H1/H6) training-only local VLM outcome verifier, screener, and target proposer."""

from __future__ import annotations

import base64
import io
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse
import urllib.request

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F


def _parse_json(text: str) -> dict | None:
    s = text.strip()
    if s.startswith("```"):
        s = s.split("\n", 1)[1] if "\n" in s else s[3:]
        if s.endswith("```"):
            s = s[:-3]
        s = s.strip()
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except ValueError:
        lo, hi = s.find("{"), s.rfind("}")
        if lo >= 0 and hi > lo:
            try:
                obj = json.loads(s[lo : hi + 1])
                return obj if isinstance(obj, dict) else None
            except ValueError:
                return None
        return None


def _read_raw_reply(folder: Path) -> dict | None:
    raw_path = folder / "raw.json"
    if not raw_path.exists():
        return None
    try:
        content = json.loads(raw_path.read_text())["choices"][0]["message"]["content"]
        return _parse_json(content)
    except Exception:
        return None


def load_teacher_effects(teacher_root: Path) -> dict[str, str]:
    """Load teacher-authored observable effects dynamically from training artifacts (H6-pure, zero hardcoded strings)."""
    effects: dict[str, str] = {}
    q0 = _read_raw_reply(teacher_root / "sustained" / "q0")
    mech = _read_raw_reply(teacher_root / "sustained" / "mechanics")
    if isinstance(q0, dict) and isinstance(q0.get("goals"), list):
        targets = mech.get("targets", []) if isinstance(mech, dict) else []
        for idx, g in enumerate(q0["goals"]):
            task = g.get("task")
            if not task:
                continue
            parts = []
            if idx < len(targets) and isinstance(targets[idx], dict) and targets[idx].get("effect"):
                parts.append(str(targets[idx]["effect"]).strip())
            elif g.get("effect"):
                parts.append(str(g["effect"]).strip())
            if parts:
                effects[str(task)] = " ".join(parts)

    rcfg_path = teacher_root / "replay_plan" / "config.json"
    if rcfg_path.exists():
        rcfg = json.loads(rcfg_path.read_text())
        goal = rcfg.get("goal", {})
        if goal.get("task") and goal.get("effect"):
            effects[str(goal["task"])] = str(goal["effect"]).strip()
    return effects


def select_attempt_indices(
    cls_seq: np.ndarray,
    sim_seq: np.ndarray | None = None,
    min_t: int = 6,
) -> tuple[int, int, list[int], list[int]]:
    """Pure-pixel selection of peak, effect cutoff (t_peak+1, no trailing coasting), and two 4-frame strips."""
    t_len = len(cls_seq)
    if t_len <= min_t + 2:
        idx = [0, min(1, t_len - 1), min(2, t_len - 1), t_len - 1]
        return t_len - 1, t_len - 1, idx, idx

    if sim_seq is not None and len(sim_seq) == t_len:
        t_peak = int(min_t + np.argmax(sim_seq[min_t:]))
    else:
        c0 = cls_seq[0]
        nov = 1.0 - (cls_seq @ c0)
        t_peak = int(min_t + np.argmax(nov[min_t:]))

    # Frame[t_peak] occurs after actions 0..t_peak-1; cut tightly at t_peak+1 to eliminate post-effect coasting
    t_eff = min(t_len - 1, max(min_t + 1, t_peak + 1))
    pass1 = [0, max(0, t_peak - 6), t_peak, min(t_len - 1, t_peak + 10)]
    pass2 = [0, max(0, t_peak - 2), min(t_len - 1, t_peak + 4), min(t_len - 1, t_peak + 14)]
    return t_peak, t_eff, pass1, pass2


def make_strip(rgb: np.ndarray, indices: list[int], mirror: bool = False, scale: int = 2) -> Image.Image:
    step = -1 if mirror else 1
    panels = [rgb[i, :, ::step] for i in indices]
    arr = np.hstack(panels)
    im = Image.fromarray(arr)
    if scale > 1:
        im = im.resize((im.width * scale, im.height * scale), Image.BILINEAR)
    return im


class LocalVlmVerifier:
    def __init__(
        self,
        url: str = "http://127.0.0.1:8792",
        model: str = "Qwen/Qwen4-35B-A3B-FP8",
        workers: int = 8,
        timeout: int = 90,
        retries: int = 1,
    ):
        if urlparse(url).hostname not in ("127.0.0.1", "localhost", "::1"):
            raise ValueError("LocalVlmVerifier requires a localhost URL (H7)")
        base = url.rstrip("/")
        if base.endswith("/v1/chat/completions"):
            self.url = base
        elif base.endswith("/v1"):
            self.url = base + "/chat/completions"
        else:
            self.url = base + "/v1/chat/completions"
        self.model = model
        self.workers = int(workers)
        self.timeout = int(timeout)
        self.retries = int(retries)
        self.total_calls = 0

    def _ask_one(self, im: Image.Image, prompt: str, max_tokens: int = 120, save_dir: Path | None = None) -> dict:
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=88)
        b64 = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
        body = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": b64}},
                    ],
                }
            ],
        }
        payload = json.dumps(body).encode("utf-8")
        last_err = None
        content = None
        parsed = None
        for attempt in range(self.retries + 1):
            try:
                req = urllib.request.Request(self.url, data=payload, headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    raw = resp.read()
                self.total_calls += 1
                data = json.loads(raw)
                content = data["choices"][0]["message"]["content"]
                parsed = _parse_json(content)
                if isinstance(parsed, dict):
                    break
                last_err = f"unparseable_json: {content[:120]}"
            except Exception as exc:
                last_err = str(exc)
            if attempt < self.retries:
                time.sleep(0.5)

        if save_dir is not None:
            save_dir.mkdir(parents=True, exist_ok=True)
            # Save compact audit strip + full response
            im.resize((im.width // 2, im.height // 2), Image.BILINEAR).save(save_dir / "strip.jpg", quality=85)
            (save_dir / "reply.json").write_text(
                json.dumps({"raw": content, "parsed": parsed, "error": last_err}, indent=2) + "\n"
            )
        if isinstance(parsed, dict):
            return parsed
        return {"error": last_err or "unknown"}

    def verify_batch(
        self,
        items: list[dict],
        audit_dir: Path | None = None,
    ) -> list[dict]:
        """Two-pass strict confirmation (normal + shifted-mirrored) with distinct achieved/failed/inconclusive status."""
        if not items:
            return []

        def prompt_for(task: str, effect: str) -> str:
            return (
                "These 4 frames are moments from a single gameplay attempt in chronological order "
                "(left to right: Frame 1 = attempt start, Frame 2 = approach, Frame 3 = peak moment, Frame 4 = ~1 second later).\n"
                f"Task: {task}\n"
                f"Required observable outcome: {effect}\n"
                "Rules:\n"
                "1. Require clear, sustained, direct visual evidence across at least TWO of Frames 2-4 that the required outcome "
                "newly occurred after Frame 1 (a fleeting mid-air pass or single-frame glance does NOT count).\n"
                "2. Verify that the target object/interaction itself is clearly visible in Frames 2-4. Pause screens, menus, "
                "swimming/hazards, or unrelated screens NEVER count as achieving the task.\n"
                "3. Frame 1 is the start of the attempt: if the required outcome was ALREADY active in Frame 1 "
                "(standing still in an earlier outcome), answer false.\n"
                "4. Merely walking toward, looking at, passing by, or standing near the object does NOT count. If uncertain, answer false.\n"
                'Return JSON only: {"evidence": "one brief sentence", "achieved": true or false}'
            )

        def run_pass1(it: dict) -> dict:
            im = make_strip(it["rgb"], it["pass1_idx"], mirror=False, scale=2)
            sdir = (audit_dir / f"{it['id']}_p1") if audit_dir is not None else None
            return self._ask_one(im, prompt_for(it["task"], it["effect"]), max_tokens=120, save_dir=sdir)

        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            p1_res = list(pool.map(run_pass1, items))

        cand_idx = [i for i, r in enumerate(p1_res) if isinstance(r, dict) and r.get("achieved") is True]
        p2_map: dict[int, dict] = {}
        if cand_idx:
            def run_pass2(i: int) -> tuple[int, dict]:
                it = items[i]
                im = make_strip(it["rgb"], it["pass2_idx"], mirror=True, scale=2)
                sdir = (audit_dir / f"{it['id']}_p2") if audit_dir is not None else None
                return i, self._ask_one(im, prompt_for(it["task"], it["effect"]), max_tokens=120, save_dir=sdir)

            with ThreadPoolExecutor(max_workers=self.workers) as pool:
                for i, r in pool.map(run_pass2, cand_idx):
                    p2_map[i] = r

        out = []
        for i, r1 in enumerate(p1_res):
            valid1 = isinstance(r1, dict) and isinstance(r1.get("achieved"), bool)
            if not valid1:
                out.append({"status": "inconclusive", "achieved": False, "pass1": r1, "pass2": None})
                continue
            if r1["achieved"] is False:
                out.append({"status": "failed", "achieved": False, "pass1": r1, "pass2": None})
                continue
            r2 = p2_map.get(i)
            valid2 = isinstance(r2, dict) and isinstance(r2.get("achieved"), bool)
            if not valid2:
                out.append({"status": "inconclusive", "achieved": False, "pass1": r1, "pass2": r2})
            elif r2["achieved"] is True:
                out.append({"status": "achieved", "achieved": True, "pass1": r1, "pass2": r2})
            else:
                out.append({"status": "failed", "achieved": False, "pass1": r1, "pass2": r2})
        return out


class VisualOutcomeScreener(nn.Module):
    def __init__(self, n_goals: int, cls_dim: int = 768):
        super().__init__()
        self.n_goals = n_goals
        in_dim = cls_dim * 4 + 2 + n_goals
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(256, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

    @staticmethod
    def build_feature(cls_seq: np.ndarray, t_peak: int, sim_peak: float, goal_id: int, n_goals: int) -> np.ndarray:
        t_len = len(cls_seq)
        c0 = cls_seq[0]
        cp = cls_seq[min(t_peak, t_len - 1)]
        ca = cls_seq[min(t_peak + 10, t_len - 1)]
        diff = cp - c0
        nov = float(1.0 - np.dot(cp, c0))
        oh = np.zeros(n_goals, dtype=np.float32)
        if 0 <= goal_id < n_goals:
            oh[goal_id] = 1.0
        return np.concatenate([c0, cp, ca, diff, np.array([sim_peak, nov], dtype=np.float32), oh]).astype(np.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class ScreenerManager:
    def __init__(self, n_goals: int, device: torch.device | str):
        self.n_goals = n_goals
        self.device = torch.device(device)
        self.model = VisualOutcomeScreener(n_goals).to(self.device)
        self.feats: list[np.ndarray] = []
        self.labels: list[float] = []
        self.goal_ids: list[int] = []
        self.calibrated = False
        self.val_precision = 0.0
        self.val_recall = 0.0
        self.threshold = 0.20

    def add(self, feat: np.ndarray, label: bool, goal_id: int):
        self.feats.append(feat.astype(np.float32))
        self.labels.append(1.0 if label else 0.0)
        self.goal_ids.append(int(goal_id))

    @torch.inference_mode()
    def predict_prob(self, feats: np.ndarray) -> np.ndarray:
        if not self.calibrated:
            return np.ones(len(feats), dtype=np.float32)
        self.model.eval()
        x = torch.from_numpy(feats).to(self.device)
        return torch.sigmoid(self.model(x)).cpu().numpy()

    def fit_and_calibrate(self, min_samples: int = 80, seed: int = 0) -> dict:
        n = len(self.feats)
        pos = sum(self.labels)
        if n < min_samples or pos < 10 or (n - pos) < 20:
            self.calibrated = False
            return {"n": n, "pos": int(pos), "calibrated": False}
        x_all = np.stack(self.feats, axis=0)
        y_all = np.array(self.labels, dtype=np.float32)
        rng = np.random.default_rng(seed + n)
        idx = np.arange(n)
        rng.shuffle(idx)
        n_val = max(20, n // 5)
        va_idx, tr_idx = idx[:n_val], idx[n_val:]
        if y_all[va_idx].sum() < 3 or (len(va_idx) - y_all[va_idx].sum()) < 5:
            self.calibrated = False
            return {"n": n, "pos": int(pos), "calibrated": False}
        self.model = VisualOutcomeScreener(self.n_goals).to(self.device)
        opt = torch.optim.AdamW(self.model.parameters(), lr=1e-3, weight_decay=1e-2)
        x_tr = torch.from_numpy(x_all[tr_idx]).to(self.device)
        y_tr = torch.from_numpy(y_all[tr_idx]).to(self.device)
        x_va = torch.from_numpy(x_all[va_idx]).to(self.device)
        y_va = y_all[va_idx]
        pw = torch.tensor([min(5.0, max(1.0, (len(y_tr) - float(y_tr.sum())) / max(1.0, float(y_tr.sum()))))], device=self.device)
        self.model.train()
        for _ in range(80):
            opt.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(self.model(x_tr), y_tr, pos_weight=pw)
            loss.backward()
            opt.step()
        self.model.eval()
        with torch.inference_mode():
            probs = torch.sigmoid(self.model(x_va)).cpu().numpy()
        best_thr, best_rec = 0.15, 0.0
        for thr in (0.50, 0.40, 0.30, 0.25, 0.20, 0.15, 0.10):
            pred = probs >= thr
            tp = float((pred & (y_va > 0.5)).sum())
            fn = float(((~pred) & (y_va > 0.5)).sum())
            rec = tp / max(1.0, tp + fn)
            if rec >= 0.92:
                best_thr, best_rec = thr, rec
                break
        p50 = probs >= 0.5
        tp50 = float((p50 & (y_va > 0.5)).sum())
        fp50 = float((p50 & (y_va < 0.5)).sum())
        prec50 = tp50 / max(1.0, tp50 + fp50)
        self.val_precision = prec50
        self.val_recall = best_rec
        self.threshold = best_thr
        self.calibrated = bool(best_rec >= 0.92 and prec50 >= 0.85)
        return {"n": n, "pos": int(pos), "val_prec50": round(prec50, 3), "val_rec": round(best_rec, 3), "thr": best_thr, "calibrated": self.calibrated}
