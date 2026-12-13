"""Estimate local depth and camera calibration for each independent movement trial."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


@torch.inference_mode()
def run(args):
    sys.path.insert(0, str(args.source))
    from vggt.models.vggt import VGGT
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    model = VGGT(enable_point=False, enable_track=False)
    weights = torch.load(args.weights, map_location="cpu", mmap=True, weights_only=True)
    missing, _ = model.load_state_dict(weights, strict=False, assign=True)
    if missing:
        raise ValueError(f"missing VGGT parameters {missing}")
    model.aggregator.to(torch.bfloat16)
    model.to(args.device).eval()
    frames = np.load(args.episode / args.images, mmap_mode="r")

    def reconstruct(sequence):
        x = torch.from_numpy(sequence).to(args.device).permute(0, 3, 1, 2).float()/255
        hw = [28*((dim+27)//28) for dim in x.shape[-2:]]
        images = F.interpolate(x, hw, mode="bilinear")[None]
        # VGGT-SLAM also returns retrieval features after the patch index.
        tokens, index, *_ = model.aggregator(images.bfloat16())
        tokens = [v.float() if v is not None else None for v in tokens]
        depth, confidence = model.depth_head(tokens, images=images, patch_start_idx=index)
        pose = model.camera_head(tokens)[-1]
        extrinsic, intrinsic = pose_encoding_to_extri_intri(pose, hw)
        return dict(depth=depth[0, ..., 0], conf=confidence[0], K=intrinsic[0], ext=extrinsic[0])

    if args.practice:
        # Exploration archives are episode-major. Each short clip gets its own camera frame.
        args.practice.mkdir(parents=True, exist_ok=True)
        steps = np.asarray(args.ticks)
        if len(steps) < 2 or steps[0] != 0 or (np.diff(steps) <= 0).any() or steps[-1] >= frames.shape[1]:
            raise ValueError("need ascending offsets from zero fitting inside one trajectory")
        ticks = np.arange(0, frames.shape[1]-steps[-1], steps[-1])[:, None] + steps
        for i, episode in enumerate(frames):
            dst = args.practice / f"move{i:03}.npz"
            if dst.exists():
                raise FileExistsError(dst)
            records = []
            for ts in ticks:
                result = reconstruct(episode[ts])
                low = F.avg_pool2d(result["depth"][:, None], 4)[:, 0]
                result["K"][:, :2] /= 4
                records.append(dict(depth=low.half(), K=result["K"], ext=result["ext"]))
            np.savez(dst, ticks=ticks, **{k: torch.stack([r[k] for r in records]).cpu().numpy() for k in records[0]})
        return

    records = [reconstruct(frames[args.ticks, i]) for i in range(frames.shape[1])]
    np.savez(args.episode/"geometry.npz", **{
        k: torch.stack([row[k] for row in records]).float().cpu().numpy() for k in records[0]
    })


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--episode", type=Path, required=True)
    p.add_argument("--images", default="rgb.npy")
    p.add_argument("--ticks", type=int, nargs="+", required=True)
    p.add_argument("--practice", type=Path, help="reconstruct short clips of every exploratory episode")
    p.add_argument("--device", default="cuda:0")
    run(p.parse_args())
