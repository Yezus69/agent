import numpy as np
import torch
import torch.nn.functional as tf
from transformers import AutoModel

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
NAME = "facebook/dinov3-vitb16-pretrain-lvd1689m"


def prep(rgb, device=None, long_side=320):
    x = rgb if torch.is_tensor(rgb) else torch.from_numpy(np.ascontiguousarray(rgb))
    if x.ndim == 3:
        x = x[None]
    x = x.to(device or x.device, non_blocking=True).permute(0, 3, 1, 2).float().div_(255)
    hw = x.shape[-2:]
    s = long_side / max(hw)
    hw2 = tuple(max(16, round(v * s / 16) * 16) for v in hw)
    if hw2 != tuple(hw):
        x = tf.interpolate(x, hw2, mode="bilinear", antialias=True, align_corners=False)
    return (x - MEAN.to(x)) / STD.to(x)


class Encoder:
    def __init__(self, device, hw=(240, 320), name=NAME, batch_size=1):
        self.device = torch.device(device)
        self.hw = tuple(hw)
        self.model = AutoModel.from_pretrained(name, dtype=torch.float32).to(device=self.device, dtype=torch.bfloat16).eval().requires_grad_(False)
        self.static_in = torch.zeros(batch_size, 3, *self.hw, device=self.device, dtype=torch.bfloat16)
        s = torch.cuda.Stream(self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.inference_mode(), torch.cuda.stream(s):
            for _ in range(3):
                self.model(pixel_values=self.static_in)
        torch.cuda.current_stream(self.device).wait_stream(s)
        self.graph = torch.cuda.CUDAGraph()
        with torch.inference_mode(), torch.cuda.graph(self.graph, stream=s):
            self.static_out = self.model(pixel_values=self.static_in).last_hidden_state

    @torch.no_grad()
    def __call__(self, x):
        if x.shape == self.static_in.shape:
            self.static_in.copy_(x)
            self.graph.replay()
            out = self.static_out.clone()
        else:
            out = self.model(pixel_values=x.to(torch.bfloat16)).last_hidden_state
        return out[:, 5:], out[:, 0]


class Eyes:
    def __init__(self, device, hw=(240, 320), batch_size=1):
        self.device = torch.device(device)
        self.hw = tuple(16 * (int(v) // 16) for v in hw)
        self.encoder = Encoder(self.device, self.hw, batch_size=batch_size)

    @torch.inference_mode()
    def __call__(self, frames):
        x = prep(frames, self.device, long_side=max(self.hw))
        if tuple(x.shape[-2:]) != self.hw:
            x = tf.interpolate(x, self.hw, mode="bilinear", align_corners=False, antialias=True)
        patches, cls = self.encoder(x)
        return patches.half(), cls.half()
