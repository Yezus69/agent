import torch
import torch.nn.functional as F

from couch.perception.encoder import Encoder, prep


class Eyes:
    def __init__(self, device, hw=(240, 320), batch_size=1):
        self.device = torch.device(device)
        self.hw = tuple(16 * (int(v) // 16) for v in hw)
        if min(self.hw) < 16:
            raise ValueError("frame dimensions must be at least 16")
        self.encoder = Encoder(self.device, self.hw, batch_size=batch_size)

    @torch.inference_mode()
    def __call__(self, frames):
        x = prep(frames, self.device, long_side=max(self.hw))
        if tuple(x.shape[-2:]) != self.hw:
            x = F.interpolate(x, self.hw, mode="bilinear", align_corners=False, antialias=True)
        patches, cls = self.encoder(x)
        return patches.half(), cls.half()
