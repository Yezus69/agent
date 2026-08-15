"""Stitch an anchor's lineage into a watchable video.

Every anchor's discovery segment was recorded as (frame, action) at
decision rate when it was minted, so the full trajectory root -> anchor
is the concatenation of its lineage's segments -- actual footage of the
runs that discovered each hop, no emulator required.

Usage:
  python scripts/core/ge/lineage_video.py --run runs/ge/main \
      [--anchor N | --deepest | --deepest-scene 9] [--fps 10] [--scale 4]
      [--out <mp4 path>]
"""

from __future__ import annotations

import io
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts" / "core"))

from PIL import Image

from ge.archive import Archive


def log(message: str) -> None:
    print(f"[lineage] {message}", flush=True)


def segment_frames(run: Path, anchor) -> list[bytes]:
    if anchor.rollout < 0 or anchor.offset <= 0:
        return []
    path = run / "traj" / f"r{anchor.rollout:07d}.npz"
    if not path.exists():
        return []
    blob = np.load(path, allow_pickle=True)
    jpgs = blob["jpgs"][:anchor.offset]
    return [j for j in jpgs if j]


def main(argv: list[str]) -> int:
    def arg(name: str, default=None):
        return argv[argv.index(name) + 1] if name in argv else default

    run = Path(arg("--run"))
    fps = int(arg("--fps", 10))
    scale = int(arg("--scale", 4))
    archive = Archive.load(run / "archive", require_cells=False)
    anchors = archive.anchors
    if "--anchor" in argv:
        target = anchors[int(arg("--anchor"))]
    elif "--deepest-scene" in argv:
        want = int(arg("--deepest-scene"))
        pool = [a for a in anchors if a.scene_eval
                and int(a.scene_eval[0]) == want]
        if not pool:
            log(f"no anchors in scene {want}")
            return 1
        target = max(pool, key=lambda a: a.depth)
    else:
        target = max(anchors, key=lambda a: a.depth)
    chain = archive.lineage(target)
    log(f"anchor {target.anchor_id}: depth {target.depth}, "
        f"scene_eval {list(target.scene_eval)}, lineage {len(chain)} hops")

    frames: list[bytes] = []
    missing = 0
    for anchor in chain:
        seg = segment_frames(run, anchor)
        if not seg and anchor.parent >= 0:
            missing += 1
        frames.extend(seg)
    log(f"{len(frames)} frames ({missing} hops without footage)")
    if not frames:
        return 1

    out = Path(arg("--out", run / "videos" /
                   f"lineage-a{target.anchor_id}-d{target.depth}.mp4"))
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        size = None
        for i, jpg in enumerate(frames):
            image = Image.open(io.BytesIO(jpg)).convert("RGB")
            if scale != 1:
                image = image.resize((image.width * scale,
                                      image.height * scale), Image.NEAREST)
            size = image.size
            image.save(Path(tmp) / f"f{i:06d}.jpg", quality=92)
        cmd = ["ffmpeg", "-y", "-framerate", str(fps),
               "-i", str(Path(tmp) / "f%06d.jpg"),
               "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23",
               str(out)]
        subprocess.run(cmd, check=True, capture_output=True)
    meta = {"anchor": target.anchor_id, "depth": target.depth,
            "scene_eval": list(target.scene_eval),
            "pos_eval": list(target.pos_eval),
            "hops": len(chain), "frames": len(frames),
            "missing_segments": missing, "fps": fps, "size": size,
            "note": ("archive discovery footage: each hop is the actual "
                     "rollout that found the next anchor (ring-3 practice "
                     "with savestate returns, not a single fresh-boot run)")}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1),
                                        encoding="ascii")
    log(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
