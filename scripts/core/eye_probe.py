"""CONTRACT — Phase 0d Eye probes: pixel-milestone detectors vs ring-2
telemetry ground truth.

Spec: docs/architecture-distilled-2026-08-06.md §4.7, §9 Phase 0d.
The Eye must eventually detect, from pixels alone: deaths, scene
transitions, star-counter changes. The corpus provides ring-2 truth
(death flags, level ids, star counts) to VALIDATE pixel-side detectors
offline. Detectors here run on the stored frozen-DINO features — the
same signal the live system computes in-stream.

Probes + PRE-REGISTERED BARS (written before first run):
  E1 death detector: logistic head on [feat_t, feat_t - feat_{t-1}],
     boot-split held-out AUC >= 0.90.
  E2 transition detector (parameter-free): cosine gap between
     consecutive feats ranks level-change ticks; AUC >= 0.90.
  E3 star counter: corpus-wide scan of the stars array (expected all
     zero — no star was ever earned); establishes the HUD-OCR truth
     used by the 0c reading probe.
  E4 edge lag (report-only): distribution of |predicted death onset -
     telemetry rising edge| in ticks on held boots.
Outputs: runs/phase0/eye-probe.json.
Run: .venv/Scripts/python.exe scripts/core/eye_probe.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

REPO = Path(__file__).resolve().parents[2]
for entry in (REPO / "scripts" / "core", REPO / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

SEED = 20260806


def auc_of(scores: np.ndarray, labels: np.ndarray) -> float:
    order = np.argsort(scores)
    ranks = np.empty(len(scores))
    ranks[order] = np.arange(1, len(scores) + 1)
    n1 = int(labels.sum())
    n0 = len(labels) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((ranks[labels == 1].sum() - n1 * (n1 + 1) / 2)
                 / (n1 * n0))


def main() -> int:
    out = REPO / "runs" / "phase0"
    out.mkdir(parents=True, exist_ok=True)
    files = sorted((REPO / "runs" / "core" / "c1").glob("eval-*.npz"))
    # eval files carry the death array inline; ep files predate it.
    boots = sorted({f.name.split("-s")[0] for f in files})
    held_boots = set(boots[::4])
    report: dict = {"module": "eye-probe", "date": "2026-08-06",
                    "death_files": len(files),
                    "held_boots": sorted(held_boots)}

    Xtr, Ytr, Xev, Yev = [], [], [], []
    ev_series = []          # (feat, death) per held file for lag audit
    star_max = 0
    for f in files:
        d = np.load(f)
        feat = d["feat"].astype(np.float32)
        death = d["death"].astype(np.int64)
        star_max = max(star_max, int(d["stars"].max()))
        diff = np.vstack([np.zeros((1, feat.shape[1]), np.float32),
                          np.diff(feat, axis=0)])
        X = np.hstack([feat, diff])
        held = f.name.split("-s")[0] in held_boots
        (Xev if held else Xtr).append(X)
        (Yev if held else Ytr).append(death)
        if held:
            ev_series.append((f.name, feat, death))
    # star array scan must cover the WHOLE corpus, ep files included
    for f in sorted((REPO / "runs" / "core" / "c1").glob("ep-*.npz")):
        star_max = max(star_max, int(np.load(f)["stars"].max()))
    Xtr_a = np.vstack(Xtr)
    Ytr_a = np.concatenate(Ytr)
    Xev_a = np.vstack(Xev)
    Yev_a = np.concatenate(Yev)
    report["death_pos_train"] = int(Ytr_a.sum())
    report["death_pos_held"] = int(Yev_a.sum())
    print(f"death positives: train {Ytr_a.sum()}/{len(Ytr_a)} "
          f"held {Yev_a.sum()}/{len(Yev_a)}")

    from vlm import pick_device
    device = f"cuda:{pick_device()}"
    torch.manual_seed(SEED)
    head = nn.Sequential(nn.LayerNorm(Xtr_a.shape[1]),
                         nn.Linear(Xtr_a.shape[1], 1)).to(device)
    opt = torch.optim.Adam(head.parameters(), lr=1e-3, weight_decay=1e-4)
    Xt = torch.tensor(Xtr_a, device=device)
    Yt = torch.tensor(Ytr_a.astype(np.float32), device=device)
    pos_w = torch.tensor((len(Ytr_a) - Ytr_a.sum()) / max(1, Ytr_a.sum()),
                         device=device)
    gen = torch.Generator("cpu").manual_seed(SEED)
    for _ in range(1500):
        idx = torch.randint(0, len(Yt), (4096,), generator=gen)
        loss = nn.functional.binary_cross_entropy_with_logits(
            head(Xt[idx]).squeeze(-1), Yt[idx], pos_weight=pos_w)
        opt.zero_grad()
        loss.backward()
        opt.step()
    head.eval()
    with torch.no_grad():
        scores = head(torch.tensor(Xev_a, device=device)) \
            .squeeze(-1).cpu().numpy()
    e1_auc = auc_of(scores, Yev_a)
    report["E1_death_auc"] = e1_auc

    # E4 — onset lag on held boots: first tick with sigmoid>0.5 within
    # +-30 ticks of each telemetry rising edge.
    lags = []
    misses = 0
    with torch.no_grad():
        for name, feat, death in ev_series:
            diff = np.vstack([np.zeros((1, feat.shape[1]), np.float32),
                              np.diff(feat, axis=0)])
            s = head(torch.tensor(np.hstack([feat, diff]),
                                  device=device)).squeeze(-1).cpu().numpy()
            for edge in np.flatnonzero(np.diff(death) == 1) + 1:
                w0, w1 = max(0, edge - 30), min(len(s), edge + 30)
                fired = np.flatnonzero(s[w0:w1] > 0.0)
                if len(fired):
                    lags.append(int(fired[0] + w0 - edge))
                else:
                    misses += 1
    report["E4_lag"] = {"n_edges": len(lags) + misses,
                       "misses": misses,
                       "median_lag_ticks": (float(np.median(lags))
                                            if lags else None),
                       "abs_lag_p90": (float(np.quantile(
                           np.abs(lags), 0.9)) if lags else None)}

    # E2 — transitions: cosine gap ranks level-change ticks (all files
    # with level arrays, held boots only for honesty).
    gaps, labels = [], []
    for f in files:
        if f.name.split("-s")[0] not in held_boots:
            continue
        d = np.load(f)
        feat = d["feat"].astype(np.float32)
        lv = d["level"]
        fn = feat / (np.linalg.norm(feat, axis=1, keepdims=True) + 1e-6)
        gap = 1.0 - (fn[1:] * fn[:-1]).sum(1)
        change = (np.diff(lv) != 0).astype(np.int64)
        gaps.append(gap)
        labels.append(change)
    e2_auc = auc_of(np.concatenate(gaps), np.concatenate(labels))
    report["E2_transition_auc"] = e2_auc
    report["E2_n_transitions"] = int(np.concatenate(labels).sum())

    report["E3_star_max_corpus"] = star_max
    report["verdicts"] = {
        "E1_death": bool(e1_auc >= 0.90),
        "E2_transition": bool(e2_auc >= 0.90),
        "E3_star_truth_is_zero": bool(star_max == 0),
    }
    report["all_pass"] = bool(report["verdicts"]["E1_death"]
                              and report["verdicts"]["E2_transition"])
    (out / "eye-probe.json").write_text(
        json.dumps(report, indent=1), encoding="ascii")
    print(json.dumps(report, indent=1))
    return 0 if report["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
