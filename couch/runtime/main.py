import json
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
from couch.runtime import initial, probe
from couch.runtime.actor import Actor
from couch.runtime.checkpoint import read
from couch.runtime.episodic_retry import EpisodicRetry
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
    log = open(run / f"{name}.out", "a")
    return subprocess.Popen([sys.executable, *args], cwd=REPO, stdout=log, stderr=subprocess.STDOUT), log


def main(
    run_dir,
    seed=1,
    minutes=30,
    url="http://127.0.0.1:8090",
    teacher=True,
    learner=True,
    adapter=None,
    stop=None,
    unwhiten_tracker=False,
):
    cfg, run = load("sm64", run_dir), Path(run_dir)
    if (run / "replay" / "header.json").exists():
        raise FileExistsError(f"Run replay already exists: {run}; use a fresh run directory.")
    rc, hz = cfg["runtime"], cfg["runtime"]["tick_hz"]
    dev = torch.device(rc["actor_device"])
    torch.cuda.set_device(dev)
    torch.set_num_threads(1)
    run.mkdir(parents=True, exist_ok=True)
    if unwhiten_tracker:
        cfg["perception"]["tracker"]["unwhitened_matching"] = True
        (run / "experiment.json").write_text(
            json.dumps(
                dict(
                    tracker_matching="unwhitened",
                    deviation="Spec 4.4: undo PCA whitening only in tracker cosine matching",
                )
            )
        )
    (run / "pub").mkdir(exist_ok=True)
    n = minutes * 60 * hz
    recover_embedding(run)
    enc = Encoder(dev)
    replay = Replay(run / "replay", enc.P, len(SIZES), int(SIZES.sum()), n + 16)
    procs = []
    if learner:
        procs.append(spawn(run, "learner", ["-m", "couch.runtime.learner", str(run), str(seed)]))
    if teacher:
        procs.append(spawn(run, "teacher", ["-c", TEACHER, str(run), url]))
    game, t0, actor = adapter, time.time(), None
    try:
        game = adapter or Sm64(run / "game", seed)
        torch.manual_seed(seed)
        student = (
            Student(enc.P, enc.R, enc.C, SPEC.factors, cfg["student"], cfg["perception"]["idm"]["hidden"])
            .to(dev)
            .eval()
        )
        script = coldstart(cfg, np.random.default_rng(seed))
        actor = Actor(cfg, game, enc, student, replay, dev, run, "student", run / "pub", script, Assessor(), teacher)
        initial.actor(actor, run)
        restarts, probe_reset = 0, False
        retry = EpisodicRetry(rc, hz, len(script))

        def stopped():
            nonlocal restarts, probe_reset
            if (run / "STOP").exists() or (stop is not None and stop(actor)):
                return True
            for i, (process, log) in enumerate(procs):
                if process.poll() is not None:
                    if (
                        Path(log.name).stem == "learner"
                        and (run / "checkpoints" / "snapshots.json").exists()
                        and read(run / "checkpoints" / "final.json", {}).get("clean_exit") is not False
                        and restarts < 3
                    ):
                        with (run / "runtime_restarts.jsonl").open("a") as events:
                            events.write(json.dumps(dict(t=actor.t, process="learner", code=process.returncode)) + "\n")
                        log.close()
                        procs[i] = spawn(run, "learner", ["-m", "couch.runtime.learner", str(run), str(seed)])
                        restarts += 1
                        continue
                    raise RuntimeError(f"{Path(log.name).stem} exited with code {process.returncode}: {log.name}")
            if actor.restart_pending:
                game.reset()
                actor.reset_event()
            if rc.get("reset_after_probe") and not probe_reset and actor.t >= len(script):
                game.reset()
                actor.reset_event()
                probe_reset = True
            if retry.lost_ticks and retry.step(actor.t, actor.tracked_box() is not None, actor.ledger.rows):
                with (run / "runtime_retries.jsonl").open("a") as events:
                    events.write(
                        json.dumps(
                            dict(
                                t=actor.t,
                                lost_s=(actor.t - retry.visible_t) / hz,
                                progress_s=(actor.t - retry.progress_t) / hz,
                            )
                        )
                        + "\n"
                    )
                game.reset()
                actor.reset_event()
                retry.reset(actor.t)
            return False

        stats = actor.run(n, True, stopped)
    finally:
        (run / "STOP").write_text("")
        (run / "pub" / "STOP").write_text("")
        try:
            if actor is not None:
                actor.close()
        finally:
            try:
                if game is not None:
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
