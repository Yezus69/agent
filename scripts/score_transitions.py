"""Blind pure-pixel (H1/H6) causal transition scorer CLI (transition_bank_v1).

Reads ONLY:
  FOLDER/rgb.npy          uint8 [T+1, N, H, W, 3]
  FOLDER/transitions.npz  ONLY first [T+1, N] bool (blind to action, mu, pad, ready, telemetry!)
Writes:
  FOLDER/trans_hits.npy   bool [T+1, N, K] (causal before->after learned transition hits)
  FOLDER/trans_meta.json  bank sha256, keys, index-3 eligibility coverage, hit counts, runtime
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from couch.brain.transition_bank import FineVisualEncoder, TransitionBank


def _expand(paths: list[Path], skip_existing: bool = False) -> list[Path]:
    out = []
    for p in paths:
        if (p / "rgb.npy").exists() and (p / "transitions.npz").exists():
            if not (skip_existing and (p / "trans_hits.npy").exists()):
                out.append(p)
        else:
            for d in sorted(p.glob("batch*")):
                if (d / "rgb.npy").exists() and (d / "transitions.npz").exists():
                    if not (skip_existing and (d / "trans_hits.npy").exists()):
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
    bank = TransitionBank.load(args.bank)
    encoder = FineVisualEncoder(device=device)
    folders = _expand(args.input, skip_existing=args.skip_existing)
    if not folders:
        print("[score_transitions] nothing new to score.", flush=True)
        return

    for fld in folders:
        t0 = time.time()
        rgb = np.load(fld / "rgb.npy", mmap_mode="r")
        with np.load(fld / "transitions.npz") as tr:
            first = np.asarray(tr["first"], dtype=bool)
        res = bank.score_rollout(rgb, first, encoder, anchor_tick=args.anchor_tick, batch_size=args.batch_size)
        th = res["trans_hits"]
        ph = res["place_hits"]
        assert th.shape == (rgb.shape[0], rgb.shape[1], len(bank.trans_keys))
        assert th.dtype == np.bool_
        np.save(fld / "trans_hits.npy", th)

        # Compute index-3 eligibility mask (not already at destination at anchor_tick) strictly from causal place_hits[anchor_tick]
        dst_idx = [b for _, b in bank.trans_pairs]
        elig3 = ~ph[min(args.anchor_tick, len(ph) - 1)][:, dst_idx]  # [N, K]
        np.save(fld / "trans_elig3.npy", elig3)

        meta = {
            "bank_dir": str(args.bank),
            "bank_sha256": bank.meta.get("bank_sha256", ""),
            "trans_keys": bank.trans_keys,
            "shape": list(th.shape),
            "anchor_tick": args.anchor_tick,
            "blind_inputs_only": ["rgb.npy", "transitions.npz:first"],
            "elig_at_anchor": {k: int(elig3[:, i].sum()) for i, k in enumerate(bank.trans_keys)},
            "launches_hit": {k: int(th[args.anchor_tick + 1 :, :, i].any(axis=0).sum()) for i, k in enumerate(bank.trans_keys)},
            "wall_s": round(time.time() - t0, 2),
        }
        (fld / "trans_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        print(
            f"[score_transitions] {fld.parent.name}/{fld.name} shape={th.shape} "
            f"any_trans_launches={int(th[args.anchor_tick+1:].any(axis=(0,2)).sum())}/{th.shape[1]} ({meta['wall_s']}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
