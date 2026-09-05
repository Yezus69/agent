"""Owner's eyes on the atlas: a contact sheet of node thumbnails with ids, visits, valence, danger.

Usage: python scripts/atlas_sheet.py <run_dir> [--top N] [--sort visits|valence|danger|recent|frontier]
Writes <run_dir>/atlas_sheet.png and prints the summary. Reads only the atlas files (no telemetry).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--top", type=int, default=64)
    ap.add_argument("--sort", default="visits", choices=["visits", "valence", "danger", "recent", "frontier", "id"])
    args = ap.parse_args()
    from PIL import Image, ImageDraw

    run = Path(args.run)
    z = np.load(run / "atlas" / "atlas.npz")
    meta = json.loads((run / "atlas" / "atlas.json").read_text())
    n = int(meta["n"])
    thumbs, has = z["thumbs"], z["has_thumb"]
    visits, valence = z["visits"], z["valence"]
    danger = z["danger"] if "danger" in z else np.zeros(n)
    first = z["first_seen"]
    edges = meta.get("edges", {})
    outdeg = np.array([len(edges.get(str(j), {})) for j in range(n)])
    if args.sort == "visits":
        order = np.argsort(-visits)
    elif args.sort == "valence":
        order = np.argsort(-valence)
    elif args.sort == "danger":
        order = np.argsort(-danger)
    elif args.sort == "recent":
        order = np.argsort(-first)
    elif args.sort == "frontier":
        order = np.argsort(np.sqrt(1 + visits) * (1 + 0.5 * outdeg))
    else:
        order = np.arange(n)
    order = [int(j) for j in order if has[j]][:args.top]
    th, tw = thumbs.shape[1:3]
    cols = 8
    rows = (len(order) + cols - 1) // cols
    scale = 2
    sheet = Image.new("RGB", (cols * tw * scale, rows * (th * scale + 14)), (20, 20, 20))
    draw = ImageDraw.Draw(sheet)
    for k, j in enumerate(order):
        r, c = divmod(k, cols)
        im = Image.fromarray(thumbs[j]).resize((tw * scale, th * scale), Image.NEAREST)
        x, y = c * tw * scale, r * (th * scale + 14)
        sheet.paste(im, (x, y + 14))
        draw.text((x + 2, y + 1), f"#{j} v{int(visits[j])} val{valence[j]:+.1f} d{danger[j]:.1f} o{int(outdeg[j])}", fill=(255, 255, 0))
    sheet.save(run / "atlas_sheet.png")
    print(json.dumps({"nodes": n, "with_thumb": int(has.sum()), "edges": sum(len(d) for d in edges.values()),
                      "visits_total": int(visits.sum()), "valued": int((valence > 0.5).sum()), "dangerous": int((danger > 0.3).sum()),
                      "sheet": str(run / "atlas_sheet.png")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
