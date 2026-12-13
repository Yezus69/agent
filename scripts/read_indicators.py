"""Measure visual changes from observations, without actions or privileged game state."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from couch.brain.indicators import Indicators


def score(reader, source, dest):
    frames = np.load(source/"rgb.npy", mmap_mode="c")
    with np.load(source/"transitions.npz") as data:
        first = data["first"]
    curves, flags = reader.read(frames, first)
    np.savez_compressed(dest, curves=curves, events=flags)


def apply(args):
    state = torch.load(args.reader, weights_only=True, map_location="cpu")
    reader = Indicators(state, args.device)
    signature = hashlib.sha256(args.reader.read_bytes()).hexdigest()
    args.out.mkdir(exist_ok=True, parents=True)
    for d in args.data:
        path = args.out / d.name
        path.mkdir(exist_ok=False)
        (path / "manifest.json").write_text(
            json.dumps(dict(roles=reader.roles, source=str(d), sha256=signature), indent=2) + "\n"
        )
        for f in sorted(d.glob("batch*/transitions.npz")):
            dest = path / f"{f.parent.name}.npz"
            score(reader, f.parent, dest)
            print(d.name, f.parent.name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", nargs="+", type=Path, required=True)
    parser.add_argument("--reader", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", required=True)
    torch.set_num_threads(1)
    apply(parser.parse_args())
