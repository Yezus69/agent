import torch
import torch.nn as nn
import torch.nn.functional as F

HUD = 3


class Reach(nn.Module):
    def __init__(self, d=32, c=128, e=256, h=256):
        super().__init__()
        self.cfg = {"d": d, "c": c, "e": e, "h": h}
        self.register_buffer("mu", torch.zeros(d))
        self.register_buffer("sd", torch.ones(d))
        self.conv = nn.Sequential(nn.Conv2d(d, c, 3, 1, 1), nn.GELU(), nn.Conv2d(c, c, 3, 2, 1), nn.GELU(), nn.Conv2d(c, c, 3, 2, 1), nn.GELU())
        self.emb = nn.Linear(c * 4 * 5, e)
        self.head = nn.Sequential(nn.Linear(4 * e, h), nn.GELU(), nn.Linear(h, 1))

    def embed(self, tok):
        x = ((tok.float() - self.mu) / self.sd).permute(0, 3, 1, 2)
        x = torch.cat([torch.zeros_like(x[:, :, :HUD]), x[:, :, HUD:]], 2)
        return F.normalize(self.emb(self.conv(x).flatten(1)), dim=-1)

    def score(self, ea, eb):
        return self.head(torch.cat([ea, eb, ea * eb, (ea - eb).abs()], -1))[:, 0]

    def forward(self, a, b):
        return self.score(self.embed(a), self.embed(b))

    def save(self, path, **extra):
        torch.save({"cfg": self.cfg, "net": self.state_dict(), **extra}, path)

    @classmethod
    def load(cls, path, device="cuda"):
        c = torch.load(path, map_location="cpu", weights_only=False)
        m = cls(**c["cfg"])
        m.load_state_dict(c["net"])
        return m.to(device).eval()


def pooled(tok):
    t = tok.float().clone()
    t[:, :HUD] = 0
    return F.normalize(t.reshape(len(t), 3, 5, 4, 5, -1).mean((2, 4)).reshape(len(t), -1), dim=-1)
