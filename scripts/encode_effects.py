"""Cache one latent per distinct observation, while retaining every occurrence in order."""

import argparse
import hashlib
import zlib
from pathlib import Path

import numpy as np
import torch

from couch.brain.cawl_schema import read_transitions, validate
from couch.brain.effect_vision import ObservationEncoder


def unique_views(frames):
    index = np.empty(len(frames), np.int32)
    buckets, retained = {}, []
    for i, frame in enumerate(frames):
        group = buckets.setdefault(zlib.crc32(frame), [])
        for j in group:
            if np.array_equal(frames[retained[j]], frame):
                index[i] = j
                break
        else:
            index[i] = len(retained)
            group.append(len(retained))
            retained.append(i)
    return np.array(retained), index


def source(folder):
    validate(read_transitions(folder))
    rgb = np.load(folder / "rgb.npy", mmap_mode="r")
    return rgb.reshape((-1, *rgb.shape[2:])), rgb.shape[:2]


def batches(frames, indices, batch):
    for start in range(0, len(indices), batch):
        yield frames[indices[start:start+batch]]


def encode(args):
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    init = None
    if args.basis.exists():
        init = torch.load(args.basis, weights_only=True, map_location="cpu")
    encoder = ObservationEncoder(device, args.batch, init)
    for folder in args.data:
        path = folder / "vision.npz"
        if path.exists():
            raise FileExistsError(path)
        frames, shape = source(folder)
        retained, index = unique_views(frames)
        print(folder.name, "unique", len(retained), "of", len(frames), flush=True)
        if init is None:
            sample = np.random.default_rng(args.seed).choice(retained, min(512, len(retained)), replace=False)
            init = encoder.fit(batches(frames, sample, args.batch), args.width)
            torch.save(init, args.basis)
        offset = 0
        for x in batches(frames, retained, args.batch):
            patches, cls = encoder.encode(x)
            if offset == 0:
                grid = np.lib.format.open_memmap(folder / "patches.npy", mode="w+", dtype=np.float16,
                                                 shape=(len(retained), *patches.shape[1:]))
                full = np.empty((len(retained), cls.shape[-1]), np.float16)
            end = offset + len(x)
            grid[offset:end] = patches.cpu().numpy()
            full[offset:end] = cls.cpu().numpy()
            offset = end
        grid.flush()
        if not np.isfinite(full).all():
            raise RuntimeError("nonfinite visual projections")
        signature = hashlib.sha256(args.basis.read_bytes()).hexdigest()
        np.savez(folder / "vision.npz", index=index.reshape(shape), cls=full, basis=signature)
        print("done", folder.name, grid.shape, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", nargs="+", type=Path, required=True, help="training folder first if fitting a new basis")
    p.add_argument("--device", required=True)
    p.add_argument("--basis", type=Path, required=True)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--width", type=int, default=96)
    p.add_argument("--seed", type=int, default=48019)
    encode(p.parse_args())
