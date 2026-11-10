from dataclasses import dataclass

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForDepthEstimation

DINO = "facebook/dinov3-vitb16-pretrain-lvd1689m"
DEPTH = "depth-anything/Depth-Anything-V2-Small-hf"
GH, GW, CELL, D = 30, 40, 8, 768


@dataclass
class Obs:
    t: int
    rgb: np.ndarray
    tok: torch.Tensor
    raw: torch.Tensor
    cls: torch.Tensor
    disp: np.ndarray
    dtok: np.ndarray
    flow: np.ndarray | None
    hud: np.ndarray
    dark: bool
    moved: float
    tex: np.ndarray


def cell(xy):
    return int(np.clip(xy[1] // CELL, 0, GH - 1)), int(np.clip(xy[0] // CELL, 0, GW - 1))


def centre(i, j):
    return np.array([j * CELL + CELL / 2, i * CELL + CELL / 2])


class Sight:
    def __init__(self, device):
        self.dev = torch.device(device)
        self.dino = AutoModel.from_pretrained(DINO, dtype=torch.float32).to(self.dev).eval().requires_grad_(False)
        self.depth = AutoModelForDepthEstimation.from_pretrained(DEPTH).to(self.dev).eval().requires_grad_(False)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.dev).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.dev).view(1, 3, 1, 1)
        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        self.gray = self.rgb = None
        self.t = 0
        self.same = np.zeros((240, 320), np.float32)
        self.cnt = np.zeros((240, 320), np.float32)
        self.m0 = None
        self.pool = []

    @torch.no_grad()
    def __call__(self, rgb):
        x = torch.from_numpy(np.ascontiguousarray(rgb)).to(self.dev).permute(2, 0, 1)[None].float() / 255
        with torch.autocast("cuda", torch.bfloat16):
            y = (F.interpolate(x, (GH * 16, GW * 16), mode="bilinear", align_corners=False) - self.mean) / self.std
            h = self.dino(pixel_values=y).last_hidden_state
            z = (F.interpolate(x, (476, 644), mode="bilinear", align_corners=False) - self.mean) / self.std
            dp = self.depth(pixel_values=z).predicted_depth
        raw = F.normalize(h[0, 5:].float(), dim=-1).view(GH, GW, D)
        if self.m0 is None and self.t % 4 == 0:
            self.pool.append(raw.view(-1, D)[torch.randperm(GH * GW, device=self.dev)[:200]])
        tok = raw if self.m0 is None else F.normalize(raw - self.m0, dim=-1)
        cls = F.normalize(h[0, 0].float(), dim=-1)
        dp = F.interpolate(dp[:, None].float(), (240, 320), mode="bilinear", align_corners=False)
        dtok = F.avg_pool2d(dp, CELL)[0, 0].cpu().numpy()
        disp = dp[0, 0].cpu().numpy()
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        lum = float(gray[::4, ::4].mean())
        dark = lum < 24 or lum > 250
        flow, moved = None, 0.0
        if self.gray is not None:
            flow = self.dis.calc(self.gray, gray, None)
            moved = float(np.median(np.hypot(flow[::8, ::8, 0], flow[::8, ::8, 1])))
            if moved > 1.5 and not dark:
                same = (np.abs(rgb.astype(np.int16) - self.rgb.astype(np.int16)).max(-1) < 10).astype(np.float32)
                edge = cv2.dilate((np.abs(cv2.Laplacian(gray, cv2.CV_32F)) > 24).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                self.cnt[edge] = np.minimum(self.cnt[edge] + 1, 60)
                self.same[edge] += (same[edge] - self.same[edge]) / self.cnt[edge]
                self.cnt[~edge & (same < 0.5)] = 0
        self.gray, self.rgb = gray, rgb
        hud = cv2.dilate(((self.same > 0.9) & (self.cnt >= 25)).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        self.t += 1
        tex = cv2.resize(np.abs(cv2.Laplacian(gray, cv2.CV_32F)), (GW, GH), interpolation=cv2.INTER_AREA) / 8.0
        return Obs(self.t - 1, rgb, tok, raw, cls, disp, dtok, flow, hud, dark, moved, tex)

    def centre(self):
        self.m0 = torch.cat(self.pool).mean(0)
        self.pool = []

    def hud_tok(self, obs):
        return cv2.resize(obs.hud.astype(np.float32), (GW, GH), interpolation=cv2.INTER_AREA) > 0.3
