"""Training perception for independent attempts at the same physical task."""

import os
import subprocess
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from scripts.physical_motion import measure


def locate(teacher, folder, image):
    prompt = teacher.brief + """
Locate the controlled player with a tight box. Distinguish the player from icons and other characters.
Mark up to three ground points on different physically accessible passages, objects, or other useful
opportunities to investigate for the current objective. Give visual evidence. Prefer points on ground
to walls or free space. Estimate whether the objective suggests gaining height (+1), losing height (-1)
or neither (0). Suggest a single manual button that may help cross an obstacle, or null.
Use coordinates from 0 to 1000, origin at top left. Never give a route, timing or controls for steering.
JSON only:
{"self":[left,top,right,bottom],"vertical":0,"locomotion":null,"places":[{"point":[x,y],"evidence":"..."}]}"""
    answer = teacher.ask(folder, image, prompt, 410)
    box = answer.get("self")
    if not isinstance(box, list) or len(box) != 4 or not all(isinstance(v, int | float) for v in box):
        return None
    if not (0 <= box[0] < box[2] <= 1000 and 0 <= box[1] < box[3] <= 1000):
        return None
    return answer


class PlayerTracker:
    def __init__(self, device):
        from transformers import Sam2VideoModel, Sam2VideoProcessor

        self.device = device
        name = "facebook/sam2.1-hiera-tiny"
        self.processor = Sam2VideoProcessor.from_pretrained(name, local_files_only=True)
        model = Sam2VideoModel.from_pretrained(name, local_files_only=True, dtype=torch.bfloat16)
        self.net = model.to(device).eval()

    @torch.inference_mode()
    def segment(self, clip, box):
        h, w = clip.shape[1:3]
        xy = (np.array(box) * [w, h, w, h] / 1000).tolist()
        session = self.processor.init_video_session(video=np.ascontiguousarray(clip), inference_device=self.device,
                                                    dtype=torch.bfloat16)
        self.processor.add_inputs_to_inference_session(inference_session=session, frame_idx=0,
                                                       obj_ids=1, input_boxes=[[xy]])
        masks = []
        for row in self.net.propagate_in_video_iterator(session, start_frame_idx=0):
            scores = row.pred_masks.float().reshape(1, 1, *row.pred_masks.shape[-2:])
            masks.append(F.interpolate(scores, size=(h, w), mode="bilinear")[0, 0] > 0)
        return torch.stack(masks).cpu().numpy()


def reconstruct(tracker, trial, valid, box, args):
    folder = trial.folder
    ticks = np.linspace(0, len(trial.frames)-1, min(args.samples, len(trial.frames))).round().astype(int)
    path = folder / "geometry.npz"
    if not path.is_file():
        cmd = [str(args.vision_python), "-m", "scripts.lift_views", "--source", str(args.vggt),
               "--weights", str(args.weights), "--episode", str(folder), "--images", "clips.npy",
               "--ticks", *map(str, ticks)]
        env = os.environ | dict(PYTHONPATH=".", CUDA_VISIBLE_DEVICES=str(args.gpu))
        with (folder / "geometry.log").open("a") as file:
            subprocess.run(cmd, env=env, check=True, stdout=file, stderr=file)
    saved = folder / "mask.npz"
    if not saved.exists():
        masks = np.zeros((len(ticks), *trial.frames.shape[1:4]), bool)
        for i in np.flatnonzero(valid):
            masks[:, i] = tracker.segment(trial.frames[ticks, i], box)
        np.savez_compressed(saved, ticks=ticks, mask=masks)
    with np.load(saved) as data:
        if not np.array_equal(ticks, data["ticks"]):
            raise ValueError("cached observations use different sampling times")
        mask = data["mask"].swapaxes(0, 1)
    mask[~valid] = False
    with np.load(path) as geometry:
        depth = geometry["depth"]
        track = measure(mask, depth, geometry["K"], geometry["ext"])
    return track, depth, ticks


def contrast(features, support, target):
    """Compare a query to alternative physical effects in this same situation."""
    if not 0 <= target < support or support < 2:
        raise ValueError("need a goal and at least one counterexample")
    x = F.normalize(features - features[:support].mean(0, keepdim=True), dim=-1)
    similarities = torch.einsum("npd,mpd->nmp", x[support:], x[:support])
    scores = (similarities[:, :, 0] + similarities[:, :, 1:].mean(-1)) / 2
    chosen = scores[:, target]
    other = torch.cat((scores[:, :target], scores[:, target+1:]), 1).amax(1)
    return (chosen > other).cpu().numpy(), chosen.cpu().numpy()


class OutcomeEncoder:
    def __init__(self, device):
        from transformers import AutoModel

        name = "facebook/dinov3-vitb16-pretrain-lvd1689m"
        self.net = AutoModel.from_pretrained(name, local_files_only=True, dtype=torch.bfloat16).to(device).eval()
        self.device = device

    @torch.inference_mode()
    def encode(self, images):
        outputs = []
        for rows in torch.from_numpy(np.array(images)).split(24):
            x = rows.to(self.device).permute(0, 3, 1, 2).float() / 255
            x = (x - x.new_tensor([.485, .456, .406])[:, None, None]) / x.new_tensor([.229, .224, .225])[:, None, None]
            v = self.net(pixel_values=x.bfloat16()).last_hidden_state.float()
            h, w = (d // self.net.config.patch_size for d in x.shape[2:])
            patches = v[:, -h*w:].reshape(len(x), h, w, -1)
            grid = F.adaptive_avg_pool2d(patches.permute(0, 3, 1, 2), (3, 4)).flatten(2).transpose(1, 2)
            outputs.append(torch.cat((v[:, :1], grid), 1).cpu())
        return torch.cat(outputs)

    def compare(self, reference, visits, target):
        return contrast(self.encode(np.concatenate((reference, visits))), len(reference), target)


def vision_arguments(parser):
    home = Path.home()
    parser.add_argument("--vision-python", type=Path, default=home / "venvs/slam2/bin/python")
    parser.add_argument("--vggt", type=Path, default=home / "ext2/VGGT-SLAM/third_party/vggt")
    parser.add_argument("--weights", type=Path, default=home / "models/vggt_slam/torch/hub/checkpoints/model.pt")
    parser.add_argument("--samples", type=int, default=13)
