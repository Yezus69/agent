"""Blind pure-pixel (H1/H6) causal outcome scorer for CAWL rollout folders.

Contract (Astra [0093] + Claude [0091]):
  python -m scripts.score_outcomes --input FOLDER [FOLDER ...] --bank BANK_DIR --gpu 0
Reads ONLY:
  FOLDER/rgb.npy          uint8 [T+1, N, H, W, 3]
  FOLDER/transitions.npz  ONLY first [T+1, N] bool (blind to action, mu, pad, ready, telemetry!)
Writes:
  FOLDER/hits.npy         bool [T+1, N, G] (strictly causal hold=3 verification, zero future peeking)
  FOLDER/hits_meta.json   bank sha256, keys, per-outcome summary counts, wall time
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from couch.brain.outcome_bank import BlindVisualEncoder, OutcomeBank


def _expand_folders(paths: list[Path], skip_existing: bool = False) -> list[Path]:
    out = []
    for p in paths:
        if (p / "rgb.npy").exists() and (p / "transitions.npz").exists():
            if not (skip_existing and (p / "hits.npy").exists()):
                out.append(p)
        else:
            subs = sorted(
                d for d in p.glob("batch*") if (d / "rgb.npy").exists() and (d / "transitions.npz").exists()
            )
            if subs:
                for d in subs:
                    if not (skip_existing and (d / "hits.npy").exists()):
                        out.append(d)
            elif not skip_existing:
                raise FileNotFoundError(f"No completed (rgb.npy + transitions.npz) folders found in {p}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, nargs="+", required=True)
    ap.add_argument("--bank", type=Path, required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--save-scores", action="store_true")
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    bank = OutcomeBank.load(args.bank)
    encoder = BlindVisualEncoder(device=device)
    folders = _expand_folders(args.input, skip_existing=args.skip_existing)
    if not folders:
        print("[score_outcomes] nothing new to score.", flush=True)
        return

    for fld in folders:
        t0 = time.time()
        rgb = np.load(fld / "rgb.npy", mmap_mode="r")
        tr_path = fld / "transitions.npz"
        if tr_path.exists():
            with np.load(tr_path) as tr:
                first = np.asarray(tr["first"], dtype=bool)
        else:
            first = np.zeros(rgb.shape[:2], dtype=bool)
            first[0] = True

        hits, scores = bank.score_rollout(rgb, first, encoder, batch_size=args.batch_size)
        assert hits.shape == (rgb.shape[0], rgb.shape[1], bank.num_outcomes)
        assert hits.dtype == np.bool_

        np.save(fld / "hits.npy", hits)
        if args.save_scores:
            np.save(fld / "hits_scores.npy", scores.astype(np.float16))

        launches_hit = hits.any(axis=0).sum(axis=0).tolist()
        frames_hit = hits.sum(axis=(0, 1)).tolist()
        meta = {
            "bank_dir": str(args.bank),
            "bank_sha256": bank.meta.get("bank_sha256", ""),
            "keys": bank.keys,
            "shape": list(hits.shape),
            "hold_frames": bank.hold_frames,
            "blind_inputs_only": ["rgb.npy", "transitions.npz:first"],
            "launches_hit": {k: int(v) for k, v in zip(bank.keys, launches_hit)},
            "frames_hit": {k: int(v) for k, v in zip(bank.keys, frames_hit)},
            "wall_s": round(time.time() - t0, 2),
        }
        (fld / "hits_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        print(
            f"[score_outcomes] {fld.parent.name}/{fld.name} shape={hits.shape} "
            f"any_hit_launches={int(hits.any(axis=(0, 2)).sum())}/{hits.shape[1]} ({meta['wall_s']}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
