import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel

NAME = "facebook/dinov3-vitb16-pretrain-lvd1689m"
HW = (240, 320)
DIM = 1536
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_dino(device):
    return AutoModel.from_pretrained(NAME, dtype=torch.bfloat16).to(device).eval().requires_grad_(False)


def to_input(frames, device):
    x = frames.to(device, non_blocking=True).permute(0, 3, 1, 2).float() / 255
    if tuple(x.shape[-2:]) != HW:
        x = F.interpolate(x, HW, mode="bilinear", antialias=True, align_corners=False)
    return (x - MEAN.to(x)) / STD.to(x)


@torch.inference_mode()
def embed(dino, frames, device):
    out = dino(pixel_values=to_input(frames, device).to(torch.bfloat16)).last_hidden_state
    return torch.cat([out[:, 0], out[:, 5:].mean(1)], 1).float()


def head():
    return nn.Sequential(nn.Linear(DIM, 512), nn.SiLU(), nn.Dropout(0.1), nn.Linear(512, 1))


class Phi:
    def __init__(self, device, path="runs/r3c/phi.pt", batch=64):
        k = torch.load(path, map_location="cpu", weights_only=False)
        self.device, self.batch, self.clip = torch.device(device), batch, float(k["clip"])
        self.dino = load_dino(self.device)
        self.head = head().to(self.device).eval().requires_grad_(False)
        self.head.load_state_dict(k["head"])
        self.mu, self.sd = k["mu"].to(self.device), k["sd"].to(self.device)

    @torch.inference_mode()
    def logit(self, frames):
        out = []
        for i in range(0, len(frames), self.batch):
            with torch.autocast("cuda", torch.bfloat16):
                z = self.head((embed(self.dino, frames[i : i + self.batch], self.device) - self.mu) / self.sd)
            out.append(z.float().squeeze(1).clamp(-self.clip, self.clip))
        return torch.cat(out)

    def __call__(self, frames):
        return torch.sigmoid(self.logit(frames))
