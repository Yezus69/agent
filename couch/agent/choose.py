import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from couch.agent.see import CELL, GH, GW, D

WAY = np.linspace(0.15, 0.9, 8)
NS, NA = 15, 4  # NA: walk into the thing, or walk into it and press one of my first three buttons there
HEADS = ("ok", "wet", "hurt", "g0", "g1")
GAMMA = (0.99, 0.998)


def describe(raw, body, hud_tok, r, rise, far, dtok, dead, mob, been, life):
    # every place in the picture as a thing to go and touch: how it looks, how the way to it looks (near half, far half),
    # how the ground under my feet looks, how the whole scene looks, where it lies from me, and what I have done since power-on
    # (how often I chose it from a view like this, how many new scenes I have found, how often I have come to the place I am in):
    # what pays the first time does not pay again
    dev = raw.device
    flat = raw.view(-1, D)
    fx, fy = body.feet
    yy = np.clip(((fy + WAY[:, None, None] * r[..., 1]) // CELL).astype(int), 0, GH - 1)
    xx = np.clip(((fx + WAY[:, None, None] * r[..., 0]) // CELL).astype(int), 0, GW - 1)
    idx = torch.from_numpy(yy * GW + xx).to(dev).view(len(WAY), -1)
    w = torch.from_numpy(~(body.mask | hud_tok)[yy, xx]).to(dev).view(len(WAY), -1).float()
    way = flat[idx] * w[..., None]
    tgt = flat
    half = len(WAY) // 2
    mean = lambda a, b: torch.where(w[a:b].sum(0)[:, None] > 0, way[a:b].sum(0) / w[a:b].sum(0).clamp(min=1.0)[:, None], tgt)
    cy, cx = int(np.clip((fy + 4) // CELL, 0, GH - 1)), int(np.clip(fx // CELL, 1, GW - 2))
    here = raw[cy, cx - 1:cx + 2].mean(0)
    scene = flat[torch.from_numpy(~hud_tok.ravel()).to(dev)].mean(0)
    T = torch.stack([tgt, mean(0, half), mean(half, len(WAY))], 1)
    px, py = np.meshgrid(np.arange(GW) * CELL + CELL / 2, np.arange(GH) * CELL + CELL / 2)
    one = np.ones((GH, GW))
    s = np.stack([r[..., 0] / 160.0, r[..., 1] / 120.0, np.minimum(far, 400.0) / 100.0, np.clip(rise, -5.0, 5.0), np.clip(np.log(np.maximum(dtok, 1e-4) / max(body.disp, 1e-4)), -3.0, 3.0),
                  px / 320.0, py / 240.0, one * fx / 320.0, one * fy / 240.0, one * body.h / 40.0, one * float(dead), one * float(mob), np.minimum(been, 5.0), one * min(life[0], 5), one * min(life[1], 5)], -1)
    return T, here, scene, torch.from_numpy(s.reshape(-1, NS)).to(dev).float()


class Net(nn.Module):
    def __init__(self, k=96, h=384, drop=0.1):
        super().__init__()
        self.proj = nn.Linear(D, k)
        self.body = nn.Sequential(nn.Linear(5 * k + NS + NA - 1, h), nn.GELU(), nn.Dropout(drop), nn.Linear(h, h), nn.GELU(), nn.Dropout(drop), nn.Linear(h, len(HEADS)))

    def forward(self, T, here, scene, s):
        # T (n, 3, D); here, scene (D) or (n, D); s (n, NS)
        n = len(T)
        a = self.proj(T).view(n, -1)
        b = self.proj(here).expand(n, -1) if here.dim() == 1 else self.proj(here)
        c = self.proj(scene).expand(n, -1) if scene.dim() == 1 else self.proj(scene)
        return self.body(torch.cat([a, b, c, s], -1))


class Chooser:
    # what my own choices led to, pooled over every body and every power-on: for a thing to go and touch, will I get there with my
    # controls still mine, will I be hurt, and how much of what pays follows
    def __init__(self, path, device):
        ck = torch.load(path, map_location=device, weights_only=False)
        self.dev, self.mu, self.smu, self.ssd = torch.device(device), ck["mu"].to(device), ck["smu"].to(device), ck["ssd"].to(device)
        self.nets = []
        for sd in ck["nets"]:
            net = Net(ck["k"], ck["h"], 0.0).to(device).eval()
            net.load_state_dict(sd)
            self.nets.append(net)
        self.n, self.E, self.P = ck.get("rows", 0), ck["E"].to(device), ck["P"].to(device)

    @torch.no_grad()
    def __call__(self, T, here, scene, s):
        s, eye = (s - self.smu) / self.ssd, torch.eye(NA, device=self.dev)[:, 1:]
        out = torch.stack([torch.stack([net(T - self.mu, here - self.mu, scene - self.mu, torch.cat([s, eye[a].expand(len(s), -1)], -1)) for a in range(NA)]) for net in self.nets])
        p = torch.sigmoid(out[..., :3])
        g = out[..., 3:]
        m = lambda x: x.mean(0).view(NA, GH, GW).cpu().numpy()
        # how little each button has been tried, by any body, on things that look like this one
        z = F.normalize((T[:, 0] - self.mu) @ self.E, dim=-1)
        new = torch.cat([torch.zeros(1, len(z), device=self.dev), torch.einsum("ni,aij,nj->an", z, self.P, z).clamp(0.0, 1.0)])
        return {"ok": m(p[..., 0]), "wet": m(p[..., 1]), "hurt": m(p[..., 2]), "g0": m(g[..., 0]), "g1": m(g[..., 1]), "sd": g[..., 1].std(0).view(NA, GH, GW).cpu().numpy(), "new": new.view(NA, GH, GW).cpu().numpy()}
