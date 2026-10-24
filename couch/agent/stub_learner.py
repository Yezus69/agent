import numpy as np
import torch

from couch.agent.motor import Store
from couch.agent.play import ACK, THUMB

EXTRA = {"thumb": (np.uint8, (*THUMB, 3)), "hud": (np.int16, (4,)), "prob": (np.float32, ()), "ack": (ACK, ())}


class Pad:
    def __init__(self, logits, factors, gen):
        self.logits, self.factors, self.gen = logits, factors, gen

    def parts(self):
        return self.logits.split(self.factors, -1)

    def sample(self):
        return torch.stack([torch.multinomial(p.softmax(-1).float(), 1, generator=self.gen)[:, 0] for p in self.parts()], -1)

    def log_prob(self, pad):
        return sum(p.log_softmax(-1).gather(-1, pad[:, j, None].long())[:, 0] for j, p in enumerate(self.parts()))


class Stub:
    def __init__(self, n, factors, device="cuda", seed=0, d=64, hid=128, press=0.2):
        self.n, self.factors, self.dev, self.d, self.hid = n, list(factors), torch.device(device), d, hid
        self.gen = torch.Generator(self.dev).manual_seed(seed)
        g = torch.Generator().manual_seed(seed)
        w = lambda *s: (torch.randn(*s, generator=g) / np.sqrt(s[0])).to(self.dev)
        bias = torch.cat([torch.zeros(factors[0])] + [torch.tensor([0.0, float(np.log(press / (1 - press)))])] * (len(factors) - 1)).to(self.dev)
        self.w = {"tok": w(d, hid), "hud": w(4, hid), "pad": w(sum(factors), hid), "act": w(hid, sum(factors)) * 0.1, "goal": w(d, sum(factors)) * 0.1, "left": w(1, sum(factors)) * 0.1, "bias": bias, "key": w(hid, d)}
        self.h = torch.zeros(n, hid, device=self.dev)
        self.level, self.steps, self.seen = 0.95, 0, []

    def feat(self, tok):
        x = tok.float().mean((1, 2)) * (4 / 127)
        return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-6)

    def cell(self, h, tok, thumb, hud, pad):
        onehot = torch.cat([torch.nn.functional.one_hot(pad[:, j].long(), k) for j, k in enumerate(self.factors)], -1).float()
        return torch.tanh(0.9 * h + self.feat(tok) @ self.w["tok"] + (hud.float().clamp_min(-1) / 10) @ self.w["hud"] + onehot @ self.w["pad"] * 0.1 + thumb.float().mean((1, 2, 3))[:, None] / 255)

    def observe(self, tok, thumb, hud, pad, first):
        self.h = self.cell(self.h * ~first[:, None], tok, thumb, hud, pad)
        return self.h, (self.h[:, :32] > 0).float()

    @torch.no_grad()
    def chunk_loss(self, tok, thumb, hud, pad):
        h, loss = torch.zeros(len(tok), self.hid, device=self.dev), 0.0
        for t in range(tok.shape[1] - 1):
            h = self.cell(h, tok[:, t], thumb[:, t], hud[:, t], pad[:, t])
            loss = loss + (h @ self.w["key"] - self.feat(tok[:, t + 1])).pow(2).mean(-1)
        return loss / (tok.shape[1] - 1)

    def encode_goal(self, tok, thumb, hud):
        return self.feat(tok)

    def act(self, h, z, goal, left):
        self.seen.append((goal.clone(), left.clone()))
        self.seen = self.seen[-2000:]
        return Pad(h @ self.w["act"] + goal @ self.w["goal"] + (left.float()[:, None] / 600) @ self.w["left"] + self.w["bias"], self.factors, self.gen)

    def hit(self, h, z, goal):
        k = h @ self.w["key"]
        return ((torch.nn.functional.cosine_similarity(k, goal, dim=-1) + 1) / 2) * (goal.abs().sum(-1) > 0)

    def state_dict(self):
        return {"w": {k: v.cpu() for k, v in self.w.items()}, "h": self.h.cpu(), "gen": self.gen.get_state(), "level": self.level, "steps": self.steps, "factors": self.factors}

    def load_state_dict(self, sd):
        self.w = {k: v.to(self.dev) for k, v in sd["w"].items()}
        self.h, self.level, self.steps = sd["h"].to(self.dev), sd["level"], sd["steps"]
        self.gen.set_state(sd["gen"])

    def save(self, path):
        torch.save(self.state_dict(), path)

    def stats(self):
        return {"learner": "stub", "updates": self.steps}


def load(path, n, factors, device="cuda", seed=0):
    agent = Stub(n, factors, device, seed)
    if path not in (None, "", "stub"):
        agent.load_state_dict(torch.load(path, map_location="cpu", weights_only=False))
    return agent


class Columns(Store):
    def __init__(self, root, n, factors, stride=1):
        super().__init__(root, n, factors, stride)
        self.extra = {}
        for c, (dt, shape) in EXTRA.items():
            size, f = n * np.dtype(dt).itemsize * int(np.prod(shape)), self.root / f"{c}.bin"
            with open(f, "r+b" if f.exists() else "wb") as fh:
                have = fh.seek(0, 2) // size
                fh.truncate(min(have, self.rows) * size)
                fh.write(np.zeros((max(0, self.rows - have)) * size, np.uint8).tobytes())
            self.extra[c] = open(f, "ab")

    def add(self, **cols):
        for c, (dt, shape) in EXTRA.items():
            x = np.zeros((self.n, *shape), dt) if c not in cols else np.asarray(cols[c], dt).reshape(self.n, *shape)
            self.extra[c].write(np.ascontiguousarray(x).tobytes())
            self.extra[c].flush()
        super().add(**cols)

    def view(self, c):
        if c not in EXTRA:
            return super().view(c)
        dt, shape = EXTRA[c]
        f = self.root / f"{c}.bin"
        rows = f.stat().st_size // (self.n * np.dtype(dt).itemsize * int(np.prod(shape)))
        return np.memmap(f, dt, "r", shape=(rows, self.n, *shape)) if rows else np.zeros((0, self.n, *shape), dt)

    def close(self):
        for f in self.extra.values():
            f.close()
        super().close()
