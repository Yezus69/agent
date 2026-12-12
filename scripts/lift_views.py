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
    records = []
    for i in range(frames.shape[1]):
        x = torch.from_numpy(frames[args.ticks, i]).to(args.device).permute(0, 3, 1, 2).float()/255
        hw = [28*((dim+27)//28) for dim in x.shape[-2:]]
        images = F.interpolate(x, hw, mode="bilinear")[None]
        # VGGT-SLAM also returns retrieval features after the patch index.
        tokens, index, *_ = model.aggregator(images.bfloat16())
        tokens = [v.float() if v is not None else None for v in tokens]
        depth, confidence = model.depth_head(tokens, images=images, patch_start_idx=index)
        pose = model.camera_head(tokens)[-1]
        extrinsic, intrinsic = pose_encoding_to_extri_intri(pose, hw)
        records.append(dict(depth=depth[0, ..., 0], conf=confidence[0], K=intrinsic[0], ext=extrinsic[0]))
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
    p.add_argument("--device", default="cuda:0")
    run(p.parse_args())
