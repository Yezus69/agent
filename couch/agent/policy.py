import torch
import torch.nn as nn
import torch.nn.functional as F

STICK, NEUTRAL, GRID = 25, 12, (15, 20)


class Policy(nn.Module):
    def __init__(self, buttons, mean, W, goal=16, emb=256, hid=512, drop=0.1):
        super().__init__()
        self.buttons, self.cfg = tuple(buttons), {"buttons": list(buttons), "goal": goal, "emb": emb, "hid": hid, "drop": drop}
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("W", torch.as_tensor(W, dtype=torch.float32))
        d, nb = self.W.shape[1], len(buttons)
        self.eye = nn.Sequential(nn.Conv2d(d, 64, 3, 1, 1), nn.GELU(), nn.Conv2d(64, 128, 3, 2, 1), nn.GELU(), nn.Conv2d(128, 128, 3, 2, 1), nn.GELU(),
                                 nn.Flatten(), nn.Dropout(drop), nn.Linear(128 * 4 * 5, emb), nn.GELU())
        self.stick_in, self.btn_in, self.goal_in = nn.Embedding(STICK, 64), nn.Linear(nb, 64), nn.Linear(goal, 64)
        self.gru = nn.GRU(emb + 128, hid)
        self.stick, self.btn, self.value = nn.Linear(hid, STICK), nn.Linear(hid, nb), nn.Linear(hid, 1)
        self.ahead = nn.Linear(hid, 3)

    def tokens(self, patches):
        return ((patches.float() - self.mean) @ self.W).view(len(patches), *GRID, -1)

    def features(self, tok, prev, goal=None, h=None, first=None):
        T, B = tok.shape[:2]
        x = self.eye(tok.float().flatten(0, 1).permute(0, 3, 1, 2)).view(T, B, -1)
        a = self.stick_in(prev[..., 0].long()) + self.btn_in(prev[..., 1:].float())
        g = self.goal_in(torch.zeros(T, B, self.cfg["goal"], device=tok.device) if goal is None else goal.float())
        x = torch.cat([x, F.gelu(a), g], -1)
        if first is None:
            return self.gru(x, h)
        h = x.new_zeros(1, B, self.cfg["hid"]) if h is None else h
        cuts = [0] + first.any(-1).nonzero().flatten().tolist()
        cuts = sorted(set(cuts)) + [T]
        out = []
        for t, end in zip(cuts, cuts[1:]):
            h = h * (1 - first[t].float())[None, :, None]
            y, h = self.gru(x[t:end], h)
            out.append(y)
        return torch.cat(out), h

    def forward(self, tok, prev, goal=None, h=None, aux=False, first=None):
        y, h = self.features(tok, prev, goal, h, first)
        out = (self.stick(y), self.btn(y), self.value(y)[..., 0], h)
        return (*out, self.ahead(y)) if aux else out

    @torch.no_grad()
    def step(self, tok, prev, goal=None, h=None):
        s, b, v, h = self(tok[None], prev[None], None if goal is None else goal[None], h)
        return s[0], b[0], v[0], h

    @staticmethod
    def sample(stick, btn, temperature=1.0, gen=None, floor=0.0, prev=None, stay=0.0):
        if temperature <= 0:
            return torch.cat([stick.argmax(-1, keepdim=True), (btn > 0).long()], -1)
        f = torch.as_tensor(floor, device=stick.device, dtype=torch.float32)[..., None]
        p = torch.softmax(stick.float() / temperature, -1) * (1 - f) + f / stick.shape[-1]
        s = torch.multinomial(p, 1, generator=gen)
        b = (torch.rand(btn.shape, device=btn.device, generator=gen) < f + (1 - 2 * f) * torch.sigmoid(btn.float() / temperature)).long()
        a = torch.cat([s, b], -1)
        if prev is None or (not torch.is_tensor(stay) and not stay):
            return a
        keep = torch.rand(a.shape, device=a.device, generator=gen) < torch.as_tensor(stay, device=a.device, dtype=torch.float32)[..., None]
        return torch.where(keep, prev.long(), a)

    def save(self, path, **extra):
        torch.save({"cfg": self.cfg, "net": self.state_dict(), **extra}, path)

    @classmethod
    def load(cls, path, device="cpu"):
        c = torch.load(path, map_location="cpu", weights_only=False)
        net = cls(c["cfg"]["buttons"], c["net"]["mean"], c["net"]["W"], **{k: v for k, v in c["cfg"].items() if k in ("goal", "emb", "hid", "drop")})
        for k in ("ahead.weight", "ahead.bias"):
            c["net"].setdefault(k, net.state_dict()[k])
        net.load_state_dict(c["net"])
        return net.to(device).eval()

    @classmethod
    def upgrade(cls, path, goal=None, buttons=None, device="cpu"):
        parent = cls.load(path)
        goal = parent.cfg["goal"] if goal is None else goal
        buttons = tuple(parent.buttons) if buttons is None else tuple(buttons)
        if any(b not in buttons for b in parent.buttons):
            raise ValueError((parent.buttons, buttons))
        net = cls(buttons, parent.mean, parent.W, **{k: v for k, v in parent.cfg.items() if k in ("emb", "hid", "drop")}, goal=goal)
        old, idx = parent.state_dict(), [buttons.index(b) for b in parent.buttons]
        net.load_state_dict({k: old[k] if k in old and old[k].shape == v.shape else v for k, v in net.state_dict().items()})
        with torch.no_grad():
            if goal != parent.cfg["goal"]:
                net.goal_in.weight.zero_()
            if buttons != tuple(parent.buttons):
                net.btn_in.weight.zero_()
                net.btn_in.weight[:, idx] = old["btn_in.weight"]
                net.btn.weight.zero_()
                net.btn.weight[idx] = old["btn.weight"]
                net.btn.bias.fill_(-20.0)
                net.btn.bias[idx] = old["btn.bias"]
        return net.to(device).eval()
