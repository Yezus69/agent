import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from couch.adapter.sm64 import SPEC, Sm64
from couch.configs import load
from couch.memory.replay import Replay
from couch.perception.encoder import PCA, Encoder, prep
from couch.runtime.actor import Actor
from couch.runtime.publish import write_blob
from couch.student.model import Student

SIZES = np.array([n for _, kind, n in SPEC.factors for n in ([n] if kind == "grid" else [3] * n)])


def calibrate(game, enc, rng, n=256):
    frames = []
    for _ in range(n):
        game.set_pad((rng.random(len(SIZES)) * SIZES).astype(np.int16))
        frames.append(game.get_frame().rgb.copy())
    X, cls = zip(*(enc(prep(np.stack(frames[i : i + 64]), enc.device)) for i in range(0, n, 64)), strict=True)
    return PCA().fit(torch.cat(X), torch.cat(cls))


def main(run, n_ticks, seed=1):
    cfg = load("sm64")
    dev = torch.device(cfg["runtime"]["actor_device"])
    torch.cuda.set_device(dev)
    torch.set_num_threads(1)
    run, rng = Path(run), np.random.default_rng(seed)
    enc = Encoder(dev)
    game = Sm64(run / "game", seed)
    try:
        pca = calibrate(game, enc, rng)
        student = Student(enc.P, enc.R, enc.C, SPEC.factors, cfg["student"]).to(dev).eval()
        replay = Replay(run / "replay", enc.P, len(SIZES), int(SIZES.sum()), n_ticks + 16)
        actor = Actor(cfg, game, enc, pca, student, replay, dev, "student", run / "pub")
        half = n_ticks // 2
        s1 = actor.run(half)
        torch.manual_seed(seed + 1)
        other = Student(enc.P, enc.R, enc.C, SPEC.factors, cfg["student"])
        write_blob(torch.cat([p.detach().reshape(-1) for p in other.parameters()]), {"S": 1.0}, run / "pub")
        t0 = time.perf_counter()
        s2 = actor.run(n_ticks - half)
        actor.close()
        ms = np.array([s1["p50"], s1["p99"], s2["p50"], s2["p99"]])
        n = len(replay)
        out = dict(
            ticks=n,
            wall_s=time.perf_counter() - t0,
            first_half=s1,
            second_half=s2,
            exposure_exact=bool((replay.m["ambiguous"][:n] == 0).all()),
            cmd_ids_consecutive=bool((np.diff(replay.m["cmd_id"][:n]) == 1).all()),
            swaps_ms=s2["swaps"],
            staging_version=actor.staging.version,
            p99_max_ms=float(ms[[1, 3]].max()),
        )
    finally:
        game.close()
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 3000)
