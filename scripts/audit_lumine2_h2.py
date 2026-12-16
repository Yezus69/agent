from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from huggingface_hub import HfApi

TARGET_KEYWORDS = (
    "mario",
    "sm64",
    "nintendo",
    "n64",
    "zelda",
    "elden",
    "souls",
    "bloodborne",
    "sekiro",
    "fortnite",
    "apex",
    "pubg",
    "warzone",
)


def run_audit(out_path: Path) -> dict:
    api = HfApi()
    tree = list(api.list_repo_tree("LumineResearch/Lumine2-data", repo_type="dataset", recursive=False))
    game_folders = sorted(
        entry.path
        for entry in tree
        if hasattr(entry, "path")
        and entry.path not in {".gitattributes", "README.md", "README_zh.md", "assets"}
        and not entry.path.endswith(".md")
    )
    keyword_hits = {
        kw: [g for g in game_folders if kw in g.lower()]
        for kw in TARGET_KEYWORDS
    }
    sm64_present = any(
        any(k in g.lower() for k in ("mario", "sm64", "n64")) for g in game_folders
    )
    model_en_files = sorted(api.list_repo_files("LumineResearch/Lumine2-EN", repo_type="model"))
    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_repo": "LumineResearch/Lumine2-data",
        "model_repo": "LumineResearch/Lumine2-EN",
        "num_game_folders": len(game_folders),
        "sm64_contaminated": sm64_present,
        "sm64_matches": [g for g in game_folders if any(k in g.lower() for k in ("mario", "sm64", "n64"))],
        "keyword_hits": {k: v for k, v in keyword_hits.items() if v},
        "all_game_folders": game_folders,
        "model_en_file_count": len(model_en_files),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="H2 contamination audit for LumineResearch/Lumine2-data")
    ap.add_argument("--out", type=Path, default=Path("runs/lab/A27-lumine2/h2_contamination_audit.json"))
    args = ap.parse_args()
    rep = run_audit(args.out)
    print(f"Games audited: {rep['num_game_folders']}")
    print(f"SM64 contaminated: {rep['sm64_contaminated']} (matches: {rep['sm64_matches']})")
    print(f"Keyword hits: {json.dumps(rep['keyword_hits'])}")
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()
