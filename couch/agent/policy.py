import torch
import torch.nn as nn
import torch.nn.functional as F

STICK, NEUTRAL, GRID = 25, 12, (15, 20)


class Policy(nn.Module):
    def __init__(self, buttons, mean, W, goal=16, emb=256, hid=512, drop=0.1, gmap=0, gate=False):
        super().__init__()
        self.buttons, self.cfg = tuple(buttons), {"buttons": list(buttons), "goal": goal, "emb": emb, "hid": hid, "drop": drop, "gmap": gmap, "gate": gate}
        self.hdim = hid * (1 + gate)
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("W", torch.as_tensor(W, dtype=torch.float32))
        if gate:
            self.base, self.branch = (Policy(buttons, mean, W, goal, emb, hid, drop, g) for g in (0, gmap))
            self.base.requires_grad_(False)
            return
        d, nb = self.W.shape[1], len(buttons)
        self.eye = nn.Sequential(nn.Conv2d(d + gmap, 64, 3, 1, 1), nn.GELU(), nn.Conv2d(64, 128, 3, 2, 1), nn.GELU(), nn.Conv2d(128, 128, 3, 2, 1), nn.GELU(),
                                 nn.Flatten(), nn.Dropout(drop), nn.Linear(128 * 4 * 5, emb), nn.GELU())
        self.stick_in, self.btn_in, self.goal_in = nn.Embedding(STICK, 64), nn.Linear(nb, 64), nn.Linear(goal, 64)
        self.gru = nn.GRU(emb + 128, hid)
        self.stick, self.btn, self.value = nn.Linear(hid, STICK), nn.Linear(hid, nb), nn.Linear(hid, 1)

    def tokens(self, patches):
        return ((patches.float() - self.mean) @ self.W).view(len(patches), *GRID, -1)

    def forward(self, tok, prev, goal=None, h=None, gmap=None):
        if self.cfg["gate"]:
            k = self.cfg["hid"]
            s0, b0, v0, h0 = self.base(tok, prev, None, None if h is None else h[..., :k].contiguous())
            s1, b1, v1, h1 = self.branch(tok, prev, goal, None if h is None else h[..., k:].contiguous(), gmap)
            on = torch.zeros(tok.shape[:2], dtype=torch.bool, device=tok.device) if goal is None else goal[..., 0] > 0
            return torch.where(on[..., None], s1, s0), torch.where(on[..., None], b1, b0), torch.where(on, v1, v0), torch.cat([h0, h1], -1)
        T, B = tok.shape[:2]
        x = tok.float()
        if self.cfg["gmap"]:
            x = torch.cat([x, torch.zeros(*x.shape[:-1], self.cfg["gmap"], device=x.device) if gmap is None else gmap.float().view(*x.shape[:-1], -1)], -1)
        x = self.eye(x.flatten(0, 1).permute(0, 3, 1, 2)).view(T, B, -1)
        a = self.stick_in(prev[..., 0].long()) + self.btn_in(prev[..., 1:].float())
        g = self.goal_in(torch.zeros(T, B, self.cfg["goal"], device=tok.device) if goal is None else goal.float())
        y, h = self.gru(torch.cat([x, F.gelu(a), g], -1), h)
        return self.stick(y), self.btn(y), self.value(y)[..., 0], h

    @torch.no_grad()
    def step(self, tok, prev, goal=None, h=None, gmap=None):
        s, b, v, h = self(tok[None], prev[None], None if goal is None else goal[None], h, None if gmap is None else gmap[None])
        return s[0], b[0], v[0], h

    def grow(self, gmap=1):
        net = Policy(self.buttons, self.mean, self.W, **{k: v for k, v in self.cfg.items() if k not in ("buttons", "gmap", "gate")}, gmap=gmap).to(self.mean.device)
        state = self.state_dict()
        w = state["eye.0.weight"]
        state["eye.0.weight"] = torch.cat([w, torch.zeros(w.shape[0], gmap - self.cfg["gmap"], *w.shape[2:], device=w.device)], 1)
        state["goal_in.weight"] = torch.zeros_like(state["goal_in.weight"])
        net.load_state_dict(state)
        return net.eval()

    def gated(self, gmap=1):
        assert not self.cfg["gmap"] and not self.cfg["gate"]
        net = Policy(self.buttons, self.mean, self.W, **{k: v for k, v in self.cfg.items() if k not in ("buttons", "gmap", "gate")}, gmap=gmap, gate=True).to(self.mean.device)
        net.base.load_state_dict(self.state_dict())
        net.branch.load_state_dict(self.grow(gmap).state_dict())
        return net.eval()

    @staticmethod
    def sample(stick, btn, temperature=1.0, gen=None):
        if temperature <= 0:
            return torch.cat([stick.argmax(-1, keepdim=True), (btn > 0).long()], -1)
        p = torch.softmax(stick.float() / temperature, -1)
        s = torch.multinomial(p, 1, generator=gen)
        b = (torch.rand(btn.shape, device=btn.device, generator=gen) < torch.sigmoid(btn.float() / temperature)).long()
        return torch.cat([s, b], -1)

    def save(self, path, **extra):
        torch.save({"cfg": self.cfg, "net": self.state_dict(), **extra}, path)

    @classmethod
    def load(cls, path, device="cpu"):
        c = torch.load(path, map_location="cpu", weights_only=False)
        net = cls(c["cfg"]["buttons"], c["net"]["mean"], c["net"]["W"], **{k: v for k, v in c["cfg"].items() if k != "buttons"})
        net.load_state_dict(c["net"])
        return net.to(device).eval()
