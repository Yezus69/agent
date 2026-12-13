"""Blind pure-pixel (H1/H6) causal goal attainment scorer CLI (goal_attainment_v1).

Reads ONLY:
  FOLDER/rgb.npy          uint8 [T+1, N, H, W, 3]
  FOLDER/transitions.npz  ONLY first [T+1, N] bool
Writes:
  FOLDER/goal_hits.npy    bool [T+1, N, M] (fresh causal attainment hits with temporal-order verification)
  FOLDER/goal_state.npy   bool [T+1, N, M] (causal held state hits)
  FOLDER/goal_elig3.npy   bool [N, M]      (causal index-3 eligibility mask)
  FOLDER/goal_meta.json   detector sha256, keys, summary counts, wall time
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from couch.brain.goal_attainment import GoalAttainmentDetector
from couch.brain.transition_bank import FineVisualEncoder


def _expand(paths: list[Path], skip_existing: bool = False) -> list[Path]:
    out = []
    for p in paths:
        if (p / "rgb.npy").exists() and (p / "transitions.npz").exists():
            if not (skip_existing and (p / "goal_hits.npy").exists()):
                out.append(p)
        else:
            for d in sorted(p.glob("batch*")):
                if (d / "rgb.npy").exists() and (d / "transitions.npz").exists():
                    if not (skip_existing and (d / "goal_hits.npy").exists()):
                        out.append(d)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, nargs="+", required=True)
    ap.add_argument("--bank", type=Path, required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--anchor-tick", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    det = GoalAttainmentDetector.load(args.bank)
    enc = FineVisualEncoder(device=device)
    folders = _expand(args.input, skip_existing=args.skip_existing)
    if not folders:
        print("[score_goals] nothing new to score.", flush=True)
        return

    for fld in folders:
        t0 = time.time()
        rgb = np.load(fld / "rgb.npy", mmap_mode="r")
        with np.load(fld / "transitions.npz") as tr:
            first = np.asarray(tr["first"], dtype=bool)
        res = det.score_rollout(rgb, first, enc, anchor_tick=args.anchor_tick, batch_size=args.batch_size)
        gh = res["attain_hits"]
        gs = res["state_hits"]
        el = res["elig_anchor"]
        assert gh.shape == (rgb.shape[0], rgb.shape[1], det.num_goals) and gh.dtype == np.bool_
        np.save(fld / "goal_hits.npy", gh)
        np.save(fld / "goal_state.npy", gs)
        np.save(fld / "goal_elig3.npy", el)
        meta = {
            "detector_dir": str(args.bank),
            "detector_sha256": det.meta.get("detector_sha256", ""),
            "goal_keys": det.goal_keys,
            "shape": list(gh.shape),
            "anchor_tick": args.anchor_tick,
            "blind_inputs_only": ["rgb.npy", "transitions.npz:first"],
            "elig_at_anchor": {k: int(el[:, i].sum()) for i, k in enumerate(det.goal_keys)},
            "launches_attained": {k: int(gh[args.anchor_tick + 1 :, :, i].any(axis=0).sum()) for i, k in enumerate(det.goal_keys)},
            "wall_s": round(time.time() - t0, 2),
        }
        (fld / "goal_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        print(
            f"[score_goals] {fld.parent.name}/{fld.name} attained={meta['launches_attained']} ({meta['wall_s']}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
