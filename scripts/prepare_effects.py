"""Collect fresh, task-independent exploration and describe its frames offline."""

import argparse
import fcntl
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from couch.brain.motor_probe import Probe
from scripts.blank_practice import collect
from scripts.learn_consequences import BASIS, SPAN
from scripts.verify_practice import verify

# Previously charged practice power-on seeds only. No archive of images or controls.
PRACTICE = [7126, 19460, 25359, 28201, 41892, 43635, 44964, 47005, 50765, 53328, 58289, 62373, 63359]
TASKS = [
    "a screenshot of active 3d platform game play, a character in the game world with no menu open",
    "a screenshot of a paused game with the pause menu and status text overlaid on the game world",
    "a video game file selection, a main menu or a list of settings and buttons",
    "the title screen of a video game with a logo or press start",
    "a cutscene, a letter, a story or dialogue shown on the screen",
    "a blank screen or a loading screen",
]


@torch.inference_mode()
def describe(root, device):
    from transformers import AutoModel, AutoTokenizer

    source = "google/siglip2-base-patch16-224"
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    net = AutoModel.from_pretrained(source, dtype=torch.bfloat16, local_files_only=True).eval().to(device)
    goals = json.loads((root / "goals.json").read_text())
    tokens = tokenizer(goals, padding="max_length", max_length=64, truncation=True, return_tensors="pt")
    text = net.get_text_features(input_ids=tokens["input_ids"].to(device)).pooler_output
    text = F.normalize(text.float())
    for i in range(3):
        path = root / f"probe{i}"
        verify(path)
        rgb = np.load(path / "rgb.npy", mmap_mode="r")[:, :: SPAN // 2]
        scores = []
        for episode in rgb:
            frames = torch.tensor(np.array(episode), device=device).permute(0, 3, 1, 2).float() / 127.5 - 1
            for imgs in frames.split(128):
                im = F.interpolate(imgs, (224, 224), mode="bilinear", align_corners=False)
                vec = net.get_image_features(pixel_values=im.to(net.dtype)).pooler_output
                scores.append(F.normalize(vec.float()) @ text.T * net.logit_scale.exp().float())
        with (path / "labels.npy").open("xb") as output:
            np.save(output, torch.cat(scores).cpu().numpy().reshape(*rgb.shape[:2], len(goals)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("stage", choices=("explore", "describe"))
    p.add_argument("--device", default="cuda:2")
    args = p.parse_args()
    with Path("runs/lab/autonomy/lease").open() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.stage == "describe":
            describe(args.root, args.device)
        else:
            args.root.mkdir(parents=True)
            (args.root / "goals.json").write_text(json.dumps(TASKS, indent=2))
            for i in range(3):
                collect(args.root / f"probe{i}", Probe(BASIS, 12000 + i, SPAN), np.array(PRACTICE), 2400)


if __name__ == "__main__":
    main()
