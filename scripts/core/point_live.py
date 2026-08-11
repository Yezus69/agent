"""CONTRACT — detector-v3 LIVE inference wrapper + pre-registered
operating point (P1-LEARN wiring prep; consumer-first rule).

Purpose: the servo2 probe steers from the distilled detector on the
live encoder pathway. This module is the ONE place that (a) rebuilds
the PatchScorer3 architecture (pinned to point_distill.py
stage_train_gate_v3 — the state_dict load validates the match), (b)
defines the live signals, and (c) calibrates + persists the
acquisition operating point BEFORE any live run.

Live signals (per frame, from FrozenEncoder._tokens [B,144,384]):
  vis_score  = max cell logit − NONE logit  (identical to the gated
               D-VIS construct in gates-v3.json)
  cell       = argmax over 10 (9 cells + NONE)
  col_cont   = expected patch column from softmax over the 144
               per-patch castle scores, mapped to offset ∈ [−1, 1]
               (finer than the 3-col cell grain; same trained scores)

OPERATING POINT (pre-registered rule, computed offline on the HELD
3-vote eval set, never tuned live): the acquisition threshold is the
smallest vis_score threshold achieving precision ≥ 0.95 for
"castle visible" on held eval frames; recall at that point is
reported, not gated. Persisted to
runs/phase1c/servo2/operating-point.json with parity numbers.

PARITY CHECK (deployment-gap guard): re-encode the held eval frames
from JPEG through the live path (FrozenEncoder._tokens → this
wrapper) and reproduce gates-v3.json D-COL / D-VIS within
|ΔD-COL| ≤ 0.01, |ΔD-VIS| ≤ 0.005. A parity failure means the live
path is NOT the gated path — hard stop before any live spend.

Run: .venv/Scripts/python.exe scripts/core/point_live.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

REPO = Path(__file__).resolve().parents[2]
for entry in (REPO / "scripts" / "core", REPO / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from point_distill import CELL_IDX, CLASSES, frame_inventory, majority  # noqa: E402

D = REPO / "runs" / "phase1c" / "distill"
OUT = REPO / "runs" / "phase1c" / "servo2"
K = len(CLASSES)


class PatchScorer3(nn.Module):
    """Pinned copy of point_distill.stage_train_gate_v3's architecture;
    the detector-v3 state_dict load is the compatibility check."""

    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(384)
        self.mlp = nn.Sequential(nn.Linear(384, 256), nn.GELU(),
                                 nn.Linear(256, 128), nn.GELU())
        self.w = nn.Linear(128, K)
        self.absent = nn.Parameter(torch.zeros(K))

    def patch_scores(self, tok):                   # [B,144,384] f32
        return self.w(self.mlp(self.norm(tok)))    # [B,144,K]

    def forward(self, tok):
        s = self.patch_scores(tok).permute(0, 2, 1)
        grid = s.reshape(-1, K, 12, 12)
        cells = grid.reshape(-1, K, 3, 4, 3, 4) \
            .permute(0, 1, 2, 4, 3, 5).reshape(-1, K, 3, 3, 16)
        cell_logits = torch.logsumexp(cells, dim=-1).reshape(-1, K, 9)
        none_l = self.absent[None, :, None].expand(len(tok), K, 1)
        return torch.cat([cell_logits, none_l], dim=-1)  # [B,K,10]


class LiveDetector:
    """Detector-v3 on the live encoder pathway. Zero VLM calls."""

    def __init__(self, device):
        self.device = torch.device(device)
        ckpt = torch.load(D / "detector-v3.pt", map_location="cpu",
                          weights_only=True)
        assert ckpt.get("arch") == "patch-scorer-v3", ckpt.get("arch")
        self.model = PatchScorer3().to(self.device).eval()
        self.model.load_state_dict(ckpt["state"])
        op_path = OUT / "operating-point.json"
        self.vis_thr = (json.loads(op_path.read_text())["vis_threshold"]
                        if op_path.exists() else None)
        self._cols = torch.arange(12, device=self.device,
                                  dtype=torch.float32).repeat(12)

    @torch.no_grad()
    def read(self, tokens: torch.Tensor) -> list[dict]:
        """tokens [B,144,384] (any float dtype, live encoder order) ->
        per-frame {vis, cell, col_cont} for the castle class."""
        tok = tokens.to(self.device, dtype=torch.float32)
        ps = self.model.patch_scores(tok)            # [B,144,K]
        out = self.model(tok)[:, 0]                  # [B,10] castle
        vis = (out[:, :9].max(-1).values - out[:, 9])
        cell = out.argmax(-1)
        w = torch.softmax(ps[:, :, 0], dim=1)        # [B,144]
        exp_col = (w * self._cols[None, :]).sum(-1)  # [B] in [0,11]
        off = (exp_col - 5.5) / 5.5
        return [{"vis": float(vis[i]), "cell": int(cell[i]),
                 "col_cont": float(off[i])} for i in range(len(tok))]

    @torch.no_grad()
    def read_multi(self, tokens: torch.Tensor) -> dict:
        """All K classes at once -> {vis [B,K], col [B,K]} numpy.
        vis = max cell logit − NONE logit (the gated construct);
        col = softmax-weighted expected patch column offset [−1,1]."""
        tok = tokens.to(self.device, dtype=torch.float32)
        ps = self.model.patch_scores(tok)            # [B,144,K]
        out = self.model(tok)                        # [B,K,10]
        vis = (out[:, :, :9].max(-1).values - out[:, :, 9])
        w = torch.softmax(ps, dim=1)                 # [B,144,K]
        exp_col = (w * self._cols[None, :, None]).sum(1)  # [B,K]
        off = (exp_col - 5.5) / 5.5
        return {"vis": vis.cpu().numpy(), "col": off.cpu().numpy()}


def calibrate() -> dict:
    from PIL import Image
    from features import FrozenEncoder
    from harness import pick_4090

    device = pick_4090()
    det = LiveDetector(device)
    enc = FrozenEncoder(device)
    inv = frame_inventory()
    by: dict[str, list] = {}
    for line in (D / "eval-labels.jsonl").open(encoding="ascii"):
        r = json.loads(line)
        by.setdefault(r["img"], []).append(r["cell"])
    eval_rows = [(k, majority(v)) for k, v in by.items()
                 if majority(v) is not None and k in inv]
    print(f"eval frames: {len(eval_rows)}")

    vis_scores, cells, cols = [], [], []
    t0 = time.time()
    B = 96
    for i in range(0, len(eval_rows), B):
        batch = eval_rows[i:i + B]
        imgs = np.stack([np.asarray(Image.open(inv[k]).convert("RGB"))
                         for k, _ in batch])
        tok = enc._tokens(imgs).float()
        for r in det.read(tok):
            vis_scores.append(r["vis"])
            cells.append(r["cell"])
            cols.append(r["col_cont"])
    vis_scores = np.array(vis_scores)
    cells = np.array(cells)
    truth = np.array([CELL_IDX[c] for _, c in eval_rows])
    vis_true = truth < 9

    # ---- parity vs gates-v3 -----------------------------------------
    from eye_probe import auc_of
    d_vis = float(auc_of(vis_scores, vis_true.astype(np.int64)))
    pv, tv = cells[vis_true], truth[vis_true]
    okv = pv < 9
    d_col = float((okv & (np.minimum(pv, 8) % 3 == tv % 3)).mean())
    gates = json.loads((D / "gates-v3.json").read_text())
    parity = {"D_COL_live": d_col, "D_COL_gated": gates["D_COL"],
              "D_VIS_live": d_vis, "D_VIS_gated": gates["D_VIS"],
              "ok": bool(abs(d_col - gates["D_COL"]) <= 0.01
                         and abs(d_vis - gates["D_VIS"]) <= 0.005)}

    # ---- operating point: precision >= 0.95 -------------------------
    order = np.argsort(-vis_scores)
    tp = np.cumsum(vis_true[order])
    n = np.arange(1, len(order) + 1)
    prec = tp / n
    ok_idx = np.flatnonzero(prec >= 0.95)
    pick = ok_idx[-1] if len(ok_idx) else 0
    thr = float(vis_scores[order][pick])
    recall = float(tp[pick] / max(1, vis_true.sum()))
    report = {
        "module": "point-live", "date": time.strftime("%Y-%m-%d"),
        "vis_threshold": thr,
        "precision_at_thr": float(prec[pick]),
        "recall_at_thr": recall,
        "n_eval": len(eval_rows), "n_visible_true": int(vis_true.sum()),
        "parity": parity,
        "wall_s": round(time.time() - t0, 1),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "operating-point.json").write_text(
        json.dumps(report, indent=1), encoding="ascii")
    print(json.dumps(report, indent=1))
    if not parity["ok"]:
        print("PARITY FAILURE — live path is not the gated path")
        return report
    return report


if __name__ == "__main__":
    r = calibrate()
    raise SystemExit(0 if r["parity"]["ok"] else 1)
