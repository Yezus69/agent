"""What does a game spend its time on while it is drawn? python -m yard.slow <game> [--room folder]
The game looks 500 times a second where in its own work it is. Printed: how long a tenth of a second of the game takes, and the kinds of work in it, the dearest first."""
import argparse
import bisect
import collections
import os
import pickle
import re
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from yard.stage import HOME, RUNS, Stage

DEEP = 24
KINDS = [("drawing: sending the picture to the card", r"RendererSceneCull|RendererCanvas|RenderForward|RendererViewport|RenderingDevice|RendererSceneRender|vkQueue|LightStorage|MeshStorage"),
         ("animations and skeletons", r"AnimationMixer|AnimationPlayer|AnimationTree|Skeleton3D|AnimationLibrary"), ("particles", r"Particles"),
         ("physics", r"JoltPhysics|JPH::|PhysicsServer3D|move_and_|CharacterBody3D|PhysicsDirectSpace"), ("the screen over the game (labels, bars, canvas)", r"Control::|Label|CanvasItem|TextServer|Container|Viewport::_gui|RichText|Font"),
         ("moving things about in the tree", r"Node3D::|Transform3D|_propagate_transform|SceneTree::flush"), ("scripts", r"GDScript")]


def names():
    """Where each function of the engine lies"""
    engine, keep = (RUNS / "bin/yardgodot_prof").resolve(), RUNS / "engine/prof_names.pkl"
    if not keep.exists() or keep.stat().st_mtime < engine.stat().st_mtime:
        rows = [l.split(" ", 2) for l in subprocess.run(["nm", "-C", "--defined-only", str(engine)], capture_output=True, text=True).stdout.splitlines()]
        rows = sorted((int(r[0], 16), r[2]) for r in rows if len(r) == 3 and r[1] in "tTwWuV")
        keep.write_bytes(pickle.dumps(([r[0] for r in rows], [r[1] for r in rows])))
    return pickle.loads(keep.read_bytes())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("game")
    p.add_argument("--room", default=str(HOME))
    p.add_argument("--card", type=int, default=0)
    a = p.parse_args()
    at, name = names()
    out = os.environ["YARD_PROF"] = tempfile.mktemp(suffix=".looks")
    s = Stage([a.game], a.room, a.card, twin=False, engine="yardgodot_prof")
    s.new(3, 0, 0.3)
    pad, took = np.zeros(18, np.float32), []
    for i in range(102):
        pad[1], pad[0] = 1, np.sin(i / 9)
        t = time.time()
        s.step(pad)
        took.append(time.time() - t)
    s.close()
    head, raw = Path(out).read_bytes().split(b"====\n", 1)
    os.unlink(out)
    maps = []
    for l in head.decode().splitlines():
        lo, hi, off, file = re.match(r"(\w+)-(\w+) \S+ (\w+) \S+ \S+\s*(.*)", l).groups()
        maps.append((int(lo, 16), int(hi, 16), int(off, 16), file))
    exe = str((RUNS / "bin/yardgodot_prof").resolve())
    seg = {int(x[1], 16): int(x[2], 16) for x in re.findall(r"(LOAD)\s+0x(\w+)\s+0x(\w+)", subprocess.run(["readelf", "-lW", exe], capture_output=True, text=True).stdout)}  # place in the file -> address

    def what(x):
        for lo, hi, off, file in maps:
            if lo <= x < hi:
                if file != exe:
                    return "[" + Path(file).name.split(".so")[0] + "]"
                base = max((k for k in seg if k <= off), default=0)
                return re.sub(r"\(.*", "", name[bisect.bisect_right(at, x - lo + off - base + seg.get(base, 0)) - 1])
        return "?"

    known, own, within, kinds = {}, collections.Counter(), collections.Counter(), collections.Counter()
    looks = np.frombuffer(raw, np.uint64).reshape(-1, DEEP)
    for row in looks:
        F = [known.setdefault(x, what(x)) for x in row.tolist() if x][2:]  # the first two are the looking itself
        if not F:
            continue
        own[F[0]] += 1
        within.update(set(F))
        all_ = " ".join(F)
        kinds[next((k for k, pat in KINDS if re.search(pat, all_)), "other")] += 1
    n, tick = max(1, len(looks)), 1000 * np.median(took[20:100])
    print(f"{a.game}: {tick:.0f} ms for a tenth of a second of the game with its picture ({n} looks)")
    for k, v in kinds.most_common():
        print(f"  {v / n:5.0%}  {k}")
    print("inside:", "; ".join(f"{k} {v / n:.0%}" for k, v in within.most_common(60) if v / n < 0.7 and "::" in k)[:1800])
    print("itself:", "; ".join(f"{k} {v / n:.0%}" for k, v in own.most_common(14)))


if __name__ == "__main__":
    main()
