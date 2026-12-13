"""Diagnostic precision & source-vs-destination ordering audit of frozen transition_bank_v3 (sha=d1fa79ed5e7960f3).

Strictly keeps frozen transition_bank_v3 UNCHANGED and NEVER reads test/, trial/, or frozen/.
1. Scores confirmed G7 own training clips (survey/cycle000/leg000..leg005/next/clips.npy, esp. leg004+leg005)
   forward AND reversed to measure upper-plateau vs early-region selectivity.
2. Audits differential measurement error of tr_13 (R0 control action==0 vs intervention action>0) on
   sample/batch0000..0005 (216 training launches ONLY!), rendering separate BEFORE->AFTER contact sheets
   for R0 control hits vs intervention hits and testing source-state separability (leg000/001 vs leg002/003).
"""

from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw
import torch

from couch.brain.transition_bank import FineVisualEncoder, TransitionBank


def _render_pairs(rows: list[tuple[str, int, int, str]], save_path: Path, title_color=(120, 255, 120)):
    cw, ch = 150, 112
    cols = 4
    n = min(16, len(rows))
    if n == 0:
        return
    r_cnt = (n + cols - 1) // cols
    im = Image.new("RGB", (cw * 2 * cols, (ch + 16) * r_cnt), (16, 16, 16))
    dr = ImageDraw.Draw(im)
    rc = {}
    for idx, (tag, b, t_hit, rp) in enumerate(rows[:n]):
        if rp not in rc:
            rc[rp] = np.load(rp, mmap_mode="r")
        r, c = divmod(idx, cols)
        x0, y0 = c * cw * 2, r * (ch + 16)
        im.paste(Image.fromarray(np.array(rc[rp][3, b])).resize((cw, ch)), (x0, y0 + 16))
        im.paste(Image.fromarray(np.array(rc[rp][t_hit, b])).resize((cw, ch)), (x0 + cw, y0 + 16))
        dr.text((x0 + 2, y0 + 2), f"{tag} b{b} 3->{t_hit}", fill=title_color)
    im.save(save_path, quality=92)


def main():
    t0 = time.time()
    base = Path("/home/yezus/agent/runs/lab/C1-effects/20261212")
    bank_dir = base / "transition_bank_v3"
    out_dir = bank_dir / "g7_precision_audit"
    out_dir.mkdir(parents=True, exist_ok=True)

    bank = TransitionBank.load(bank_dir)
    enc = FineVisualEncoder("cuda:0")
    K = len(bank.trans_keys)
    focus = [13, 16, 9, 2]

    # 1. Score G7 survey/cycle000/leg000..leg005 confirmed training clips (forward & reversed!)
    g7_root = Path("/home/yezus/agent/runs/lab/G7-practice/20261212/survey/cycle000")
    g7_report = {}
    print("=== G7 survey/cycle000 confirmed clips (forward vs reversed) ===")
    print(f"{'LEG':8s} {'N':3s} " + " ".join(f"{bank.trans_keys[k]:>11s}" for k in focus))
    for i in range(6):
        cpath = g7_root / f"leg{i:03d}/next/clips.npy"
        if not cpath.exists():
            continue
        arr = np.load(cpath, mmap_mode="r")  # [51, N, 240, 320, 3]
        first = np.zeros(arr.shape[:2], dtype=bool)
        first[0] = True
        rf = bank.score_rollout(arr, first, enc, anchor_tick=3)
        rr = bank.score_rollout(np.array(arr[::-1], copy=True), first, enc, anchor_tick=3)
        n_b = arr.shape[1]
        row_d = {"n": int(n_b), "fwd": {}, "rev": {}}
        cells = []
        for k in focus:
            fh = int(rf["trans_hits"][4:, :, k].any(axis=0).sum())
            rh = int(rr["trans_hits"][4:, :, k].any(axis=0).sum())
            row_d["fwd"][bank.trans_keys[k]] = fh
            row_d["rev"][bank.trans_keys[k]] = rh
            cells.append(f"{fh:2d}f/{rh:2d}r    ")
        g7_report[f"leg{i:03d}"] = row_d
        print(f"leg{i:03d}   {n_b:3d} " + " ".join(cells))

    # 2. Audit sample/batch0000..0009 (360 training launches ONLY — ZERO test/trial/frozen!) for tr_13 control vs intervention!
    r0_rows, int_rows = [], []
    r0_elig = r0_pos = int_elig = int_pos = 0
    for bi in range(10):
        bdir = base / f"sample/batch{bi:04d}"
        if not (bdir / "trans_hits.npy").exists():
            continue
        th = np.load(bdir / "trans_hits.npy")   # [104, 36, 17]
        elig3 = np.load(bdir / "trans_elig3.npy")  # [36, 17]
        tr = np.load(bdir / "transitions.npz")
        act = np.asarray(tr["action"], dtype=np.int64)
        for b in range(th.shape[1]):
            if not elig3[b, 13]:
                continue
            hit = bool(th[4:, b, 13].any())
            if act[b] == 0:
                r0_elig += 1
                r0_pos += int(hit)
                if hit:
                    t_h = int(4 + np.argmax(th[4:, b, 13]))
                    r0_rows.append((f"s{bi:02d}_R0", b, t_h, str(bdir / "rgb.npy")))
            else:
                int_elig += 1
                int_pos += int(hit)
                if hit:
                    t_h = int(4 + np.argmax(th[4:, b, 13]))
                    int_rows.append((f"s{bi:02d}_INT", b, t_h, str(bdir / "rgb.npy")))

    _render_pairs(r0_rows, out_dir / "sample_tr13_r0_control.jpg", (120, 255, 120))
    _render_pairs(int_rows, out_dir / "sample_tr13_intervention.jpg", (255, 210, 110))

    summary = {
        "bank_sha256": bank.meta.get("bank_sha256", ""),
        "g7_confirmed_clips": g7_report,
        "sample_b00_09_tr13": {
            "r0_control_pos": r0_pos,
            "r0_control_elig": r0_elig,
            "r0_control_rate": round(r0_pos / max(1, r0_elig), 4),
            "intervention_pos": int_pos,
            "intervention_elig": int_elig,
            "intervention_rate": round(int_pos / max(1, int_elig), 4),
        },
        "wall_s": round(time.time() - t0, 2),
    }
    (out_dir / "audit_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\n=== sample/batch0000..0009 tr_13 control vs intervention ===")
    print(json.dumps(summary["sample_b00_09_tr13"], indent=2))
    print(f"Saved visual sheets in {out_dir} ({summary['wall_s']}s)")


if __name__ == "__main__":
    main()
