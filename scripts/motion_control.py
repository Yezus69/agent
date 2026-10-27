import argparse
import copy
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import torch

from couch.agent import continuous, effects


def prepare(source, out):
    out.mkdir(parents=True, exist_ok=False)
    state = torch.load(source, map_location="cpu", weights_only=False)
    motion = state["consequence"]["motion"]
    replay = continuous.DiskReplay(out / "unused", motion["data"])
    rows = [(i, replay[i]) for i in range(len(replay))]
    rows = [(i, r) for i, r in rows if r["horizon"] == 1.]
    np.savez(out / "goals.npz", targets=np.stack([r["target"] for _, r in rows]).astype(np.float32),
             source_rows=np.array([i for i, _ in rows]), bodies=np.array([r["body"] for _, r in rows]), ticks=np.array([r["t"] for _, r in rows]))
    shutil.copyfile(source, out / "parent.pt")
    report = {"source": str(source.resolve()), "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
              "rows": len(replay), "fitted": motion["model"]["seen"], "goals": len(rows)}
    (out / "source.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


def shuffled(parent, checkpoint, out):
    out.mkdir(parents=True, exist_ok=False)
    base = torch.load(parent, map_location="cpu", weights_only=False)
    final = torch.load(checkpoint, map_location="cpu", weights_only=False)
    start = base["consequence"]["motion"]
    end = final["consequence"]["motion"]
    rows = continuous.DiskReplay(out / "unused", end["data"])
    model = effects.Online(base["resume"]["config"]["factors"], 1, out / "replay", continuous.segments,
                           continuous.DiskReplay, state=start, shuffle=True)
    old = len(model.data)
    for i in range(old, len(rows)):
        model.add(rows[i])
    saved = model.state()
    saved["control"] = copy.deepcopy(end.get("control"))
    final["consequence"]["motion"] = saved
    torch.save(final, out / "checkpoint.pt")
    report = {"start_rows": old, "end_rows": len(rows), "start_seen": start["model"]["seen"], "end_seen": saved["model"]["seen"],
              "parent_sha256": hashlib.sha256(parent.read_bytes()).hexdigest(), "source_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest()}
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="mode", required=True)
    a = sub.add_parser("prepare")
    a.add_argument("source", type=Path)
    a.add_argument("out", type=Path)
    a = sub.add_parser("shuffled")
    a.add_argument("parent", type=Path)
    a.add_argument("checkpoint", type=Path)
    a.add_argument("out", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.mode == "prepare":
        prepare(args.source, args.out)
    else:
        shuffled(args.parent, args.checkpoint, args.out)


if __name__ == "__main__":
    main()
