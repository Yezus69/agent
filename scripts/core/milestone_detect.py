"""P4: pixel milestone detectors, labeled by judge BINDING (the one
verified-strong judge skill: ~0.9 precision with score+margin+inverse),
statements authored by the JUDGE from the agent's own frames — no
hand-written route text ever enters.

Pipeline (all offline: llama + encoder, no game):
  1. The judge proposes K distinct visible milestone statements from a
     deck of the agent's own candidate views (its priors, its words).
  2. Every cand view is bind-scored against every statement:
     score>=7 AND inverse-YES -> positive; score<=3 -> negative;
     middle -> unlabeled (never trained on).
  3. Per-statement logistic heads on frozen-DINO pooled features,
     k-fold AUC reported; detectors saved to milestones.pt.
Detector firings become EVENTS for the v3 learner (learner2) — dense
pixel-native progress reward that generalizes wherever the judge can
say what progress looks like. Deployment of detector events into live
lanes happens only after this report's AUC bar and disclosure.

    .venv/Scripts/python.exe scripts/core/milestone_detect.py --tag c1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

REPO = Path(__file__).resolve().parents[2]
for entry in (REPO / "src", REPO / "scripts" / "core"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from judge import Judge, _yes_no, VERIFY_PROMPT  # noqa: E402

ELICIT_PROMPT = (
    "These images are scenes a player has visited in this game level. "
    "From your own knowledge of this game, list {k} DISTINCT situations "
    "describing WHERE THE PLAYER IS or WHAT THE PLAYER IS STANDING ON "
    "that each indicate real progress toward collecting this level's "
    "star. Describe the player's own position, not scenery visible in "
    "the distance (a distant landmark is visible from everywhere and "
    "indicates nothing). Each must be judgeable from a single "
    "screenshot of the 3D world (never interface elements). Phrase "
    "each as 'The player is ...'. Reply with exactly {k} lines, one "
    "situation per line, no numbering."
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="c1")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--views", type=int, default=80)
    parser.add_argument("--seed", type=int, default=23)
    args = parser.parse_args()

    out = REPO / "runs" / "core" / args.tag
    views = []
    for vp in sorted((out / "anchors").glob("cand-*.jpg")):
        try:
            y = int(vp.stem.rsplit("-y", 1)[1].split("-")[0])
        except (IndexError, ValueError):
            continue
        views.append((y, vp))
    views.sort()
    step = max(1, len(views) // args.views)
    deck = [v for _, v in views[::step]][:args.views]
    print(f"{len(deck)} views for labeling")

    judge = Judge(out)
    # 1. judge authors the milestone statements from its own priors
    elicit_deck = [v for _, v in views[:: max(1, len(views) // 6)]][:6]
    reply = judge.vlm._generate(
        elicit_deck, ELICIT_PROMPT.format(k=args.k), max_new_tokens=220)
    statements = [ln.strip("-* \t").strip()
                  for ln in reply.splitlines() if len(ln.strip()) > 8]
    statements = statements[:args.k]
    print("judge milestones:")
    for s in statements:
        print("  -", s)

    # 2. bind-label every view against every statement
    labels: dict[str, list] = {s: [] for s in statements}
    for k, vp in enumerate(deck):
        for s in statements:
            score, _ = judge.vlm.score(str(vp), s)
            if score >= 7.0:
                verdict, _ = _yes_no(judge.vlm, vp,
                                     VERIFY_PROMPT.format(statement=s))
                labels[s].append((vp.name, 1 if verdict else None))
            elif score <= 3.0:
                labels[s].append((vp.name, 0))
            else:
                labels[s].append((vp.name, None))
        if (k + 1) % 10 == 0:
            print(f"labeled {k + 1}/{len(deck)} views", flush=True)

    # 3. frozen-DINO features for the deck + per-statement heads
    from features import FrozenEncoder
    from harness import pick_4090
    from PIL import Image
    device = pick_4090()
    encoder = FrozenEncoder(device)
    feats = {}
    for vp in deck:
        img = np.asarray(Image.open(vp).convert("RGB"))
        pooled, _ = encoder.encode_full(img)
        feats[vp.name] = pooled[0].astype(np.float32)

    rng = np.random.Generator(np.random.PCG64(args.seed))
    detectors = {}
    report = {"statements": statements, "heads": {}}
    for s in statements:
        rows = [(feats[n], y) for n, y in labels[s] if y is not None]
        n_pos = sum(1 for _, y in rows if y == 1)
        n_neg = len(rows) - n_pos
        if n_pos < 8 or n_neg < 8:
            report["heads"][s] = {"skipped": True, "pos": n_pos,
                                  "neg": n_neg}
            continue
        X = torch.tensor(np.stack([f for f, _ in rows]))
        Y = torch.tensor([float(y) for _, y in rows])
        idx = rng.permutation(len(rows))
        aucs = []
        for fold in range(4):
            held = set(int(i) for i in idx[fold::4])
            tr = [i for i in range(len(rows)) if i not in held]
            head = nn.Linear(X.shape[1], 1)
            opt = torch.optim.Adam(head.parameters(), lr=1e-2,
                                   weight_decay=1e-3)
            for _ in range(300):
                p = head(X[tr]).squeeze(-1)
                l = nn.functional.binary_cross_entropy_with_logits(
                    p, Y[tr])
                opt.zero_grad()
                l.backward()
                opt.step()
            with torch.no_grad():
                ph = head(X[sorted(held)]).squeeze(-1).numpy()
                yh = Y[sorted(held)].numpy()
            if len(set(yh)) < 2:
                continue
            order = np.argsort(ph)
            ranks = np.empty(len(ph))
            ranks[order] = np.arange(1, len(ph) + 1)
            n1 = int(yh.sum())
            n0 = len(yh) - n1
            auc = (ranks[yh == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
            aucs.append(float(auc))
        # final head on all rows
        head = nn.Linear(X.shape[1], 1)
        opt = torch.optim.Adam(head.parameters(), lr=1e-2,
                               weight_decay=1e-3)
        for _ in range(300):
            p = head(X).squeeze(-1)
            l = nn.functional.binary_cross_entropy_with_logits(p, Y)
            opt.zero_grad()
            l.backward()
            opt.step()
        detectors[s] = {k2: v.detach().clone()
                        for k2, v in head.state_dict().items()}
        # truth check beyond label learnability: a progress-position
        # head should fire more on HIGHER-captured views (telemetry y
        # from the filename; ring 3, offline). A head that can't
        # correlate with height is describing scenery, not progress.
        with torch.no_grad():
            deck_p = torch.sigmoid(head(torch.tensor(np.stack(
                [feats[vp.name] for vp in deck])))).squeeze(-1).numpy()
        deck_y = np.array([int(vp.stem.rsplit("-y", 1)[1].split("-")[0])
                           for vp in deck], np.float32)
        y_corr = float(np.corrcoef(deck_p, deck_y)[0, 1]) \
            if deck_p.std() > 1e-6 else 0.0
        report["heads"][s] = {"pos": n_pos, "neg": n_neg,
                              "kfold_auc": aucs,
                              "auc_mean": (float(np.mean(aucs))
                                           if aucs else None),
                              "height_corr": y_corr}
        print(f"head [{s[:50]}]: pos {n_pos} neg {n_neg} "
              f"AUC {report['heads'][s]['auc_mean']} "
              f"height_corr {y_corr:+.3f}")

    torch.save(detectors, out / "milestones.pt")
    (out / "milestones-report.json").write_text(
        json.dumps(report, indent=1), encoding="ascii")
    print("saved milestones.pt + milestones-report.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
