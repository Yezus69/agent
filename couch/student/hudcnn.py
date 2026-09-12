import torch
from torch import nn


class HUDCNN(nn.Module):
    def __init__(self, chans=(32, 64, 128, 128)):
        super().__init__()
        layers, cin = [], 3
        for c in chans:
            layers += [nn.Conv2d(cin, c, 3, 2, 1), nn.GroupNorm(8, c), nn.SiLU()]
            cin = c
        self.net = nn.Sequential(*layers)

    def forward(self, crops):
        B, S = crops.shape[:2]
        x = crops.flatten(0, 1)
        x = x.float() / 255 if x.dtype == torch.uint8 else x.to(self.net[0].weight.dtype)
        return self.net(x).mean((2, 3)).view(B, S, -1)
