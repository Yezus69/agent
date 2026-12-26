"""A life of one of our own games once more, from what was pressed in it, drawn properly: for whoever wants to watch the replay."""
import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from reflex.yards import GAMES, ROOT

ENGINE = ROOT / "runs/lab/worlds/20261223/engine"
W, H = 320, 240


def replays(game, lives, card=0, at_once=6, display=":77"):
    """lives: [{"seed", "hard", "late", "pads": int array [steps, 5], "moments": steps to keep}] -> for each life its pictures [moments, H, W, 3] and
    [[health, x], ...] of every step, by which one sees that it was the same life"""
    room = Path(tempfile.mkdtemp(prefix="again_", dir="/dev/shm"))
    jobs = []
    env = os.environ | {"DISPLAY": display, "LD_LIBRARY_PATH": str(ENGINE / "xvfb/usr/lib/x86_64-linux-gnu"), "__GL_SHADER_DISK_CACHE_PATH": str(ENGINE.parent / "shaders"),
                        "__GL_SHADER_DISK_CACHE_SIZE": "40000000000", "__GL_SHADER_DISK_CACHE_SKIP_CLEANUP": "1"}
    for k in range(min(at_once, len(lives))):
        mine = [dict(seed=int(x["seed"]), hard=float(x["hard"]), late=int(x["late"]), pads=np.asarray(x["pads"]).tolist(), moments=sorted(int(m) for m in x["moments"]), to=str(room / f"{i}"))
                for i, x in enumerate(lives) if i % at_once == k]
        (room / f"lives{k}.json").write_text(json.dumps(mine))
        command = [str(ENGINE / "yardgodot_fleet"), "--path", str(GAMES), "--fixed-fps", "10", "--display-driver", "x11", "--rendering-driver", "vulkan", "--audio-driver", "Dummy",
                   "--disable-vsync", "--disable-render-loop", "--gpu-index", str(card), "--", "--role=again", f"--games={game}", f"--lives={room / f'lives{k}.json'}", "--feel"]
        jobs.append(subprocess.Popen(command, env=env, stdout=open(room / f"log{k}", "wb"), stderr=subprocess.STDOUT))
    for j in jobs:
        j.wait(300)
    out = []
    for i, x in enumerate(lives):
        told = json.loads((room / f"{i}.json").read_text()) if (room / f"{i}.json").exists() else []
        out.append((np.fromfile(room / f"{i}", np.uint8).reshape(-1, H, W, 3), told))
    subprocess.run(["rm", "-r", str(room)])
    return out
