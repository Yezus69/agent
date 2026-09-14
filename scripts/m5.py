import hashlib
import json
import os
import struct
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import cv2
import numpy as np

from couch.adapter.sm64 import Sm64
from couch.memory.replay import LEDGER_KIND, Replay, Table
from couch.runtime.initial import stage
from couch.runtime.main import main

TELEM = struct.Struct("<IhhBBhfff")


class Scored(Sm64):
    def __init__(self, run, seed):
        self.raw = (run / "telem.bin").open("wb", buffering=0)
        self.wall = (run / "wall.bin").open("wb", buffering=0)
        self.started = time.monotonic()
        super().__init__(run / "game", seed)

    def set_pad(self, action, tap_frames=2):
        command = super().set_pad(action, tap_frames)
        self.raw.write(self.telem)
        self.wall.write(struct.pack("<d", time.monotonic() - self.started))
        return command


def score(run):
    run = Path(run)
    replay = Replay.open(run / "replay")
    telemetry = np.array(list(TELEM.iter_unpack((run / "telem.bin").read_bytes())))
    wall = np.fromfile(run / "wall.bin", "<f8")
    ledger = Table.open(run / "replay", "ledger").rows
    level = telemetry[:, 1].astype(int) if len(telemetry) else np.zeros(0, int)
    crossings = ledger[ledger["kind"] == LEDGER_KIND.index("crossing")]
    result = dict(ticks=len(replay), wall_s=float(wall[-1]) if len(wall) else 0, game_s=len(replay) / 10)
    for name, target in (("castle", 6), ("painting", 9)):
        entered = np.flatnonzero(level == target)
        verified = [int(r["t"]) for r in crossings if 0 <= r["t"] < len(level) and level[r["t"]] == target]
        result[name] = dict(
            telemetry_tick=int(entered[0]) if len(entered) else None,
            verified_tick=verified[0] if verified else None,
            wall_s=float(wall[verified[0]]) if verified else None,
        )
        if len(entered):
            t = verified[0] if verified else int(entered[0])
            writer = cv2.VideoWriter(str(run / f"{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 240))
            for i in range(max(0, t - 300), min(len(replay), t + 150)):
                writer.write(cv2.imdecode(np.frombuffer(replay.jpeg(i), np.uint8), cv2.IMREAD_COLOR))
            writer.release()
    result["verified_painting_within_3h"] = bool(
        result["painting"]["wall_s"] is not None and result["painting"]["wall_s"] <= 10800
    )
    (run / "m5.json").write_text(json.dumps(result, indent=2))
    return result


def start(
    run,
    seed=1,
    minutes=180,
    unwhiten_tracker=False,
    url="http://127.0.0.1:8090",
    config=None,
    initial_checkpoint=None,
    initial_pca=None,
):
    run = Path(run)
    if run.exists() and any(run.iterdir()):
        raise FileExistsError(f"Run directory is not empty: {run}")
    run.mkdir(parents=True, exist_ok=True)
    if (initial_checkpoint is None) != (initial_pca is None):
        raise ValueError("Initial checkpoint and PCA must be supplied together")
    if initial_checkpoint is not None:
        stage(run, initial_checkpoint, initial_pca)
    if config is not None:
        (run / "config.yaml").write_bytes(Path(config).read_bytes())
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    diff = subprocess.check_output(["git", "diff", "HEAD"], text=True)
    (run / "source.diff").write_text(diff)
    files = sorted(p for p in Path("couch").rglob("*") if p.suffix in (".py", ".cu", ".yaml", ".txt"))
    files += [Path(__file__), Path("docs/COUCH_agent_architecture.md")]
    with tarfile.open(run / "source.tar", "w") as archive:
        for p in files:
            archive.add(p, arcname=p.resolve().relative_to(Path.cwd()).as_posix())
    (run / "build.json").write_text(
        json.dumps(
            dict(
                head=revision,
                seed=seed,
                minutes=minutes,
                unwhiten_tracker=unwhiten_tracker,
                teacher_url=url,
                config=None if config is None else str(Path(config).resolve()),
                dxgi_adapter=os.environ.get("SM64_DXGI_ADAPTER"),
                native_manifest=json.loads(Path("binaries/manifest.json").read_text(encoding="utf-8-sig")),
                files={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
            ),
            indent=2,
        )
    )
    game, painted, crossing = Scored(run, seed), -1, -1

    def stop(actor):
        nonlocal painted, crossing
        if actor.t and actor.t % 300 == 0:
            (run / "latest.jpg").write_bytes(actor.replay.jpeg(len(actor.replay) - 1))
        latest = actor.ledger.last("crossing")
        if painted < 0 and latest > crossing:
            crossing = latest
            with (run / "telem.bin").open("rb") as evidence:
                evidence.seek(crossing * TELEM.size)
                frame = evidence.read(TELEM.size)
            if len(frame) == TELEM.size and TELEM.unpack(frame)[1] == 9:
                painted = actor.t
        return time.monotonic() - game.started >= minutes * 60 or (painted >= 0 and actor.t - painted >= 150)

    try:
        result = main(run, seed, minutes, url=url, adapter=game, stop=stop, unwhiten_tracker=unwhiten_tracker)
        (run / "run.json").write_text(json.dumps(result, indent=2))
    finally:
        game.close()
        game.raw.close()
        game.wall.close()
        if (run / "replay" / "ledger_layout.json").exists():
            print(json.dumps(score(run), indent=2), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "score":
        print(json.dumps(score(sys.argv[2]), indent=2))
    else:
        start(
            sys.argv[1],
            int(sys.argv[2]) if len(sys.argv) > 2 else 1,
            int(sys.argv[3]) if len(sys.argv) > 3 else 180,
            len(sys.argv) > 4 and sys.argv[4] == "unwhitened",
            sys.argv[5] if len(sys.argv) > 5 else "http://127.0.0.1:8090",
            sys.argv[6] if len(sys.argv) > 6 else None,
            sys.argv[7] if len(sys.argv) > 7 else None,
            sys.argv[8] if len(sys.argv) > 8 else None,
        )
