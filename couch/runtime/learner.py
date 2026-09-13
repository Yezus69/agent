import sys
import time
from pathlib import Path

import torch

from couch.adapter.sm64 import SPEC
from couch.assessor.psi_kappa import Assessor
from couch.configs import load
from couch.learn.rewards import labels
from couch.learn.trainer import Trainer
from couch.memory.replay import Replay
from couch.runtime.publish import write_blob
from couch.student.model import Student


def run(trainer, publish_dir, first_update_s=180, rate_caps=(1, 3), publish_every_s=5, stop_file=None, t0=None):
    stop_file = Path(stop_file or Path(publish_dir) / "STOP")
    t0 = t0 or time.time()
    while time.time() < t0 + first_update_s and not stop_file.exists():
        time.sleep(min(1.0, t0 + first_update_s - time.time()))
    n, last_pub = 0, 0.0
    while not stop_file.exists():
        t1 = time.perf_counter()
        stats = trainer.update()
        n += 1
        if time.time() - last_pub >= publish_every_s:
            blob, sidecar = trainer.publish_blob()
            v = write_blob(blob, dict(sidecar, updates=n), publish_dir)
            last_pub = time.time()
            print(f"update {n} publish v{v} " + " ".join(f"{k}={float(x):.4g}" for k, x in stats.items()))
        cap = rate_caps[0] if time.time() - t0 < 600 else rate_caps[1]
        time.sleep(max(0.0, 1 / cap - (time.perf_counter() - t1)))
    return n


def snapshots(path):
    from couch.memory.topomap import Snapshot

    snap = [None, 0]

    def latest():
        try:
            m = path.stat().st_mtime_ns
        except OSError:
            return None
        if m != snap[1]:
            snap[:] = Snapshot.load(path), m
        return snap[0]

    return latest


def main(run_dir):
    t0, rd, cfg = time.time(), Path(run_dir), load("sm64")
    rc, lc, hz = cfg["runtime"], cfg["learn"], cfg["runtime"]["tick_hz"]
    dev = torch.device(rc["learner_device"])
    torch.cuda.set_device(dev)
    replay, stop = Replay.open(rd / "replay"), rd / "pub" / "STOP"
    W, fit = lc["burnin"] + lc["T"] + lc["T_extra"], cfg["perception"]["pca"]["fit_at_s"] * hz
    need = rc["first_learner_update_s"] * hz + W + (-fit) % 16
    while len(replay) < need and not stop.exists():
        time.sleep(1)
    w, h = cfg["adapter"]["framebuffer"]
    R, C = h // 16, w // 16
    student, assessor = Student(R * C, R, C, SPEC.factors, cfg["student"]).to(dev), Assessor().to(dev)
    snap = snapshots(rd / "map" / "snapshot.npz")
    pv = dict(labels=lambda win, version, burnin=None: labels(win, snap(), cfg, burnin))
    pv.update(hud=lambda: None, skill=lambda: None, attempts=lambda: None, labeled=lambda: None)
    trainer = Trainer(student, assessor, replay, cfg, dev, pv)
    caps = (lc["rate_cap_per_s"]["first10min"], lc["rate_cap_per_s"]["after"])
    run(trainer, rd / "pub", first_update_s=0, rate_caps=caps, publish_every_s=rc["publish"]["interval_s"], t0=t0)


if __name__ == "__main__":
    main(sys.argv[1])
