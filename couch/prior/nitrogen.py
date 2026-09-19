import math
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from transformers import AutoConfig, SiglipVisionModel

from couch.adapter.base import stick_dir
from couch.adapter.sm64 import BUTTONS, MAG

EXTERN = Path(__file__).resolve().parents[2] / "extern" / "NitroGen"
sys.path.insert(0, str(EXTERN))

import nitrogen.flow_matching_transformer.nitrogen as official  # noqa: E402
from nitrogen.shared import BUTTON_ACTION_TOKENS as TOKENS  # noqa: E402

CKPT = next((Path.home() / ".cache/huggingface/hub/models--nvidia--NitroGen/snapshots").glob("*/ng.pt"))
NB = len(TOKENS)
PAD = {
    "A": ["SOUTH"],
    "B": ["WEST"],
    "Z": ["LEFT_TRIGGER", "RIGHT_TRIGGER"],
    "D_UP": ["DPAD_UP"],
    "D_DOWN": ["DPAD_DOWN"],
    "D_LEFT": ["DPAD_LEFT"],
    "D_RIGHT": ["DPAD_RIGHT"],
    "L": ["LEFT_SHOULDER"],
    "R": ["RIGHT_SHOULDER"],
}
C_STICK = {"C_UP": (1, -1), "C_DOWN": (1, 1), "C_LEFT": (0, -1), "C_RIGHT": (0, 1)}
CELLS = np.array([stick_dir(c) for c in range(25)])


def stick_cell(x, y):
    ring = int(np.abs(np.array(MAG) / MAG[-1] - min(math.hypot(x, y), 1.0)).argmin())
    dots = np.where(CELLS[:, 2] == ring, CELLS[:, 0] * x + CELLS[:, 1] * y, -np.inf)
    return int(dots.argmax()) if ring else 12


def to_sm64(steps):
    steps = np.atleast_2d(steps)
    on, jl, jr = steps[:, :NB] > 0.5, steps[:, NB : NB + 2], steps[:, NB + 2 :]
    row = np.zeros(1 + len(BUTTONS), dtype=np.int64)
    row[0] = stick_cell(jl[:, 0].mean(), -jl[:, 1].mean())
    for i, name in enumerate(BUTTONS):
        if name in PAD:
            pressed = on[:, [TOKENS.index(t) for t in PAD[name]]].any(1)
        elif name in C_STICK:
            axis, sign = C_STICK[name]
            pressed = jr[:, axis] * sign > 0.5
        else:
            continue
        row[1 + i] = 2 if pressed.mean() > 0.5 else int(pressed.any())
    return row


def squash(rgb):
    return cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_AREA)


def letterbox(rgb):
    h, w = rgb.shape[:2]
    s = 256 / max(h, w)
    nh, nw = round(h * s), round(w * s)
    out = np.zeros((256, 256, 3), np.uint8)
    y, x = (256 - nh) // 2, (256 - nw) // 2
    out[y : y + nh, x : x + nw] = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
    return out


class Vision:
    @staticmethod
    def from_pretrained(name):
        return SimpleNamespace(vision_model=SiglipVisionModel(AutoConfig.from_pretrained(name).vision_config))


official.SiglipVisionModel = Vision


class NitroGen:
    def __init__(self, device, prep=squash, dtype=torch.bfloat16):
        ck = torch.load(CKPT, map_location="cpu", weights_only=True, mmap=True)
        self.net = official.NitroGen(official.NitroGen_Config.model_validate(ck["ckpt_config"]["model_cfg"]))
        self.net.load_state_dict(ck["model"])
        for part in (self.net.vision_encoder, self.net.model, self.net.vl_self_attention_model):
            part.to(dtype)
        self.net.eval().to(device)
        self.device, self.prep = device, prep
        self.horizon = self.net.config.action_horizon

    @torch.inference_mode()
    def act(self, frames):
        x = torch.from_numpy(np.stack([self.prep(f) for f in frames])).to(self.device)
        x = x.permute(0, 3, 1, 2).float() / 127.5 - 1
        n, dev = len(x), self.device
        data = {
            "images": x[:, None],
            "dropped_images": torch.zeros(n, 1, dtype=torch.bool, device=dev),
            "vl_token_ids": torch.ones(n, 256, dtype=torch.long, device=dev),
            "sa_token_ids": torch.full((n, self.horizon), 4, dtype=torch.long, device=dev),
            "vl_attn_mask": torch.ones(n, 256, dtype=torch.bool, device=dev),
            "embodiment_id": torch.zeros(n, dtype=torch.long, device=dev),
            "game_ids": None,
        }
        with torch.autocast("cuda", dtype=torch.bfloat16):
            a = self.net.get_action(data)["action_tensor"].float()
        a[..., NB:] = (a[..., NB:] * 2 - 1).clamp(-1, 1)
        return a.cpu().numpy()
