import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from couch.adapter.sm64 import SPEC, Sm64
from couch.assessor.psi_kappa import Assessor
from couch.configs import load
from couch.memory.replay import Replay
from couch.perception.encoder import Encoder
from couch.runtime import probe
from couch.runtime.actor import Actor
from couch.student.model import Student
from couch.teacher.embed import recover_embedding

REPO = Path(__file__).resolve().parents[2]
SIZES = np.array([n for _, kind, n in SPEC.factors for n in ([n] if kind == "grid" else [3] * n)])
TEACHER = "import sys; from couch.runtime.teacher_loop import main; main(sys.argv[1], sys.argv[2])"


def coldstart(cfg, rng):
    rc, hz = cfg["runtime"], cfg["runtime"]["tick_hz"]
    s = probe.coldstart(SPEC, rc["probe"], hz, rng, cfg["adapter"].get("probe_fixup"))
    n = 2 * rc["probe"]["repeat_at_s"] * hz
    return np.concatenate([s, np.tile(probe.neutral(SPEC), (max(0, n - len(s)), 1))])


def spawn(run, name, args):
    log = open(run / f"{name}.out", "w")
    return subprocess.Popen([sys.executable, *args], cwd=REPO, stdout=log, stderr=subprocess.STDOUT), log


def main(run_dir, seed=1, minutes=30, url="http://127.0.0.1:8090", teacher=True, learner=True, adapter=None, stop=None):
    cfg, run = load("sm64"), Path(run_dir)
    if (run / "replay" / "header.json").exists():
        raise FileExistsError(f"Run replay already exists: {run}; use a fresh run directory.")
    rc, hz = cfg["runtime"], cfg["runtime"]["tick_hz"]
    dev = torch.device(rc["actor_device"])
    torch.cuda.set_device(dev)
    torch.set_num_threads(1)
    run.mkdir(parents=True, exist_ok=True)
    (run / "pub").mkdir(exist_ok=True)
    n = minutes * 60 * hz
    recover_embedding(run)
    enc = Encoder(dev)
    replay = Replay(run / "replay", enc.P, len(SIZES), int(SIZES.sum()), n + 16)
    procs = []
    if learner:
        procs.append(spawn(run, "learner", ["-m", "couch.runtime.learner", str(run)]))
    if teacher:
        procs.append(spawn(run, "teacher", ["-c", TEACHER, str(run), url]))
    game = adapter or Sm64(run / "game", seed)
    t0, actor = time.time(), None
    try:
        student = (
            Student(enc.P, enc.R, enc.C, SPEC.factors, cfg["student"], cfg["perception"]["idm"]["hidden"])
            .to(dev)
            .eval()
        )
        script = coldstart(cfg, np.random.default_rng(seed))
        actor = Actor(cfg, game, enc, student, replay, dev, run, "student", run / "pub", script, Assessor(), teacher)

        def stopped():
            for process, log in procs:
                if process.poll() is not None:
                    raise RuntimeError(f"{Path(log.name).stem} exited with code {process.returncode}: {log.name}")
            return (run / "STOP").exists() or (stop is not None and stop(actor))

        stats = actor.run(n, True, stopped)
    finally:
        (run / "STOP").write_text("")
        (run / "pub" / "STOP").write_text("")
        try:
            if actor is not None:
                actor.close()
        finally:
            try:
                game.close()
            finally:
                for p, log in procs:
                    try:
                        p.wait(timeout=300)
                    except subprocess.TimeoutExpired:
                        p.kill()
                    log.close()
    return dict(
        stats, ticks=len(replay), wall_s=time.time() - t0, actor=actor.stats(), rc=[p.returncode for p, _ in procs]
    )


if __name__ == "__main__":
    print(
        main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1, int(sys.argv[3]) if len(sys.argv) > 3 else 30)
    )
