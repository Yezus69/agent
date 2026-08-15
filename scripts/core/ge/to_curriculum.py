"""Turn an exploration archive into a CURRICULUM for a learning agent.

The archive's anchors are places the explorer earned from power-on this
session: start states (savestates) and objectives (frames) at every
depth from the spawn lawn to the castle lobby. This tool converts a
spread of them into the reward stack's own formats -- a protected
SavestateRing and a GoalBank -- so a reward-maximizing learner
practices FROM the frontier TOWARD the frontier, with hindsight, from
its first minute. Search discovers; the learner learns. Ring-2/3 data
preparation; telemetry stays on the reward side where it belongs.

Usage:
  python scripts/core/ge/to_curriculum.py --run runs/ge/main \
      --out runs/ge/main/curriculum [--ring-size 160] [--goal-size 160]
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts" / "core"))

from PIL import Image

from ge.archive import Archive
from rl.goals import Goal, GoalBank
from rl.rings import RingEntry, SavestateRing


def log(message: str) -> None:
    print(f"[curriculum] {message}", flush=True)


def spread(anchors: list, limit: int, must: set[int]) -> list:
    """Farthest-point spread over telemetry positions, must-set first.

    Vectorized greedy k-center: one running min-distance array, one
    O(n) update per pick."""

    chosen = [a for a in anchors if a.anchor_id in must]
    pool = [a for a in anchors if a.anchor_id not in must
            and len(a.pos_eval) == 3]
    if not chosen and pool:
        chosen = [pool.pop(0)]
    if not pool or len(chosen) >= limit:
        return chosen
    coords = np.array([a.pos_eval for a in pool], dtype=np.float64)
    d_min = np.full(len(pool), np.inf)
    for c in chosen:
        d_min = np.minimum(d_min, np.linalg.norm(
            coords - np.array(c.pos_eval)[None, :], axis=1))
    taken = np.zeros(len(pool), dtype=bool)
    while len(chosen) < limit and not taken.all():
        idx = int(np.argmax(np.where(taken, -np.inf, d_min)))
        taken[idx] = True
        chosen.append(pool[idx])
        d_min = np.minimum(d_min, np.linalg.norm(
            coords - coords[idx][None, :], axis=1))
    return chosen


def main(argv: list[str]) -> int:
    def arg(name: str, default=None):
        return argv[argv.index(name) + 1] if name in argv else default

    run = Path(arg("--run"))
    out = Path(arg("--out", run / "curriculum"))
    ring_size = int(arg("--ring-size", 160))
    goal_size = int(arg("--goal-size", 160))

    archive = Archive.load(run / "archive", require_cells=False)
    anchors = [a for a in archive.anchors if len(a.pos_eval) == 3]
    # every scene beyond the first is scarce and always included; so is
    # the deepest anchor of each scene
    scenes = {}
    for a in anchors:
        scenes.setdefault(tuple(a.scene_eval), []).append(a)
    first_scene = max(scenes, key=lambda s: len(scenes[s]))
    must = set()
    for scene, members in scenes.items():
        deepest = max(members, key=lambda a: a.depth)
        must.add(deepest.anchor_id)
        if scene != first_scene:
            must.update(a.anchor_id for a in members)
    log(f"{len(anchors)} anchors over scenes "
        f"{ {('-'.join(map(str, s))): len(v) for s, v in scenes.items()} }; "
        f"{len(must)} must-keep")

    ring_pick = spread(anchors, ring_size, must)
    ring = SavestateRing("curriculum", max(256, len(ring_pick) + 64),
                        protect_given=True)
    for a in ring_pick:
        ring.entries.append(RingEntry(
            payload=archive.payload(a),
            position=tuple(float(v) for v in a.pos_eval),
            scene=tuple(int(v) for v in a.scene_eval),
            counters=(0,),
            source="replay",           # the scarce marker: GIVEN, protected
            minted_at=int(a.anchor_id)))
    ring.save(out / "ring")
    log(f"ring: {len(ring_pick)} entries -> {out / 'ring'}")

    goal_pick = spread(anchors, goal_size, must)
    bank = GoalBank(96, capacity=max(512, len(goal_pick) + 32))
    for a in goal_pick:
        jpg = (run / "archive" / a.frame_file).read_bytes()
        frame = np.asarray(Image.open(io.BytesIO(jpg)).convert("RGB")
                           .resize((96, 96), Image.BILINEAR), dtype=np.uint8)
        bank.add(Goal(pixels=frame,
                      position=tuple(float(v) for v in a.pos_eval),
                      scene=tuple(int(v) for v in a.scene_eval),
                      source="replay", label=f"anchor-{a.anchor_id}",
                      tick=int(a.anchor_id)))
    bank.save(out / "goals")
    log(f"goals: {len(bank)} images -> {out / 'goals'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
