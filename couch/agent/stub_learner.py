import contextlib
import threading
import time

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


class Point:
    def __init__(self, pad, logp):
        self.pad, self.logp = pad, logp

    def sample(self):
        return self.pad.clone()

    def log_prob(self, pad):
        return self.logp


class Stub:
    def __init__(self, n, factors, device="cuda", seed=0, d=64, hid=128, press=0.2, plan_hz=0.0, plan_k=256, chunks=False):
        self.n, self.factors, self.dev, self.d, self.hid = n, list(factors), torch.device(device), d, hid
        self.gen = torch.Generator(self.dev).manual_seed(seed)
        g = torch.Generator().manual_seed(seed)
        w = lambda *s: (torch.randn(*s, generator=g) / np.sqrt(s[0])).to(self.dev)
        bias = torch.cat([torch.zeros(factors[0])] + [torch.tensor([0.0, float(np.log(press / (1 - press)))])] * (len(factors) - 1)).to(self.dev)
        self.w = {"tok": w(d, hid), "hud": w(4, hid), "pad": w(sum(factors), hid), "act": w(hid, sum(factors)) * 0.1, "goal": w(d, sum(factors)) * 0.1, "left": w(1, sum(factors)) * 0.1, "bias": bias, "key": w(hid, d)}
        self.w["dyn"] = w(hid, hid)
        self.h = torch.zeros(n, hid, device=self.dev)
        self.level, self.steps, self.seen, self.press = 0.95, 0, [], press
        self.plan_hz, self.plan_k, self.chunks, self.halt, self.thread = plan_hz, plan_k, chunks, False, None
        self.plan, self.plan_t, self.snap, self.ages, self.gaps, self.replans = torch.zeros(n, sum(factors), device=self.dev), None, None, [], [], 0
        self.hold, self.held = torch.zeros(n, dtype=torch.long, device=self.dev), torch.zeros(n, len(factors), dtype=torch.long, device=self.dev)

    def start(self):
        if self.plan_hz and self.thread is None:
            self.thread = threading.Thread(target=self.planner, daemon=True)
            self.thread.start()

    def stop(self):
        self.halt = True
        if self.thread is not None:
            self.thread.join(10)

    @torch.no_grad()
    def planner(self):
        stream, gen = torch.cuda.Stream(self.dev) if self.dev.type == "cuda" else None, torch.Generator(self.dev).manual_seed(int(self.gen.initial_seed()) + 1)
        due = time.time()
        while not self.halt:
            if self.snap is None:
                time.sleep(0.01)
                continue
            h, goal, ev, at = self.snap
            with torch.cuda.stream(stream) if stream is not None else contextlib.nullcontext():
                if ev is not None:
                    stream.wait_event(ev)
                x = h.repeat_interleave(self.plan_k, 0)
                x = x + 0.1 * torch.randn(x.shape, device=self.dev, generator=gen)
                for _ in range(20):
                    x = torch.tanh(x @ self.w["dyn"])
                score = ((x @ self.w["key"]) * goal.repeat_interleave(self.plan_k, 0)).sum(-1).view(self.n, self.plan_k)
                plan = x.view(self.n, self.plan_k, -1)[torch.arange(self.n, device=self.dev), score.argmax(1)] @ self.w["act"]
            if stream is not None:
                stream.synchronize()
            now = time.time()
            if self.plan_t is not None:
                self.gaps.append((now - self.plan_t, now - at))
            self.plan, self.plan_t, self.replans = plan, now, self.replans + 1
            due = max(due + 1 / self.plan_hz, now)
            time.sleep(max(0.0, due - time.time()))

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
        if self.chunks:
            new = self.hold <= 0
            k = int(new.sum())
            if k:
                self.held[new] = torch.stack([torch.randint(0, self.factors[0], (k,), device=self.dev, generator=self.gen)] + [(torch.rand(k, device=self.dev, generator=self.gen) < self.press).long() for _ in self.factors[1:]], -1)
                self.hold[new] = torch.randint(2, 11, (k,), device=self.dev, generator=self.gen)
            self.hold -= 1
            return Point(self.held, torch.zeros(self.n, device=self.dev))
        logits = h @ self.w["act"] + goal @ self.w["goal"] + (left.float()[:, None] / 600) @ self.w["left"] + self.w["bias"]
        if self.plan_hz:
            ev = torch.cuda.Event() if self.dev.type == "cuda" else None
            snap = (h.clone(), goal.clone(), ev, time.time())
            if ev is not None:
                ev.record()
            self.snap = snap
            if self.plan_t is not None:
                self.ages.append(time.time() - self.plan_t)
            logits = logits + self.plan
        return Pad(logits, self.factors, self.gen)

    def hit(self, h, z, goal):
        k = h @ self.w["key"]
        return ((torch.nn.functional.cosine_similarity(k, goal, dim=-1) + 1) / 2) * (goal.abs().sum(-1) > 0)

    def state_dict(self):
        return {"w": {k: v.cpu() for k, v in self.w.items()}, "h": self.h.cpu(), "gen": self.gen.get_state(), "level": self.level, "steps": self.steps, "factors": self.factors, "chunks": self.chunks, "hold": self.hold.cpu(), "held": self.held.cpu()}

    def load_state_dict(self, sd):
        self.w = {k: v.to(self.dev) for k, v in sd["w"].items()}
        self.h, self.level, self.steps, self.chunks = sd["h"].to(self.dev), sd["level"], sd["steps"], sd.get("chunks", False)
        self.hold, self.held = sd["hold"].to(self.dev), sd["held"].to(self.dev)
        self.gen.set_state(sd["gen"])

    def save(self, path):
        torch.save(self.state_dict(), path)

    def stats(self):
        out = {"learner": "random_chunks" if self.chunks else "stub", "updates": self.steps}
        if self.plan_hz and self.ages:
            a, g = np.asarray(self.ages) * 1000, np.asarray(self.gaps or [(0.0, 0.0)]) * 1000
            out |= {"plan_age_p50": round(float(np.percentile(a, 50)), 1), "plan_age_p99": round(float(np.percentile(a, 99)), 1), "plan_age_max": round(float(a.max()), 1), "replans": self.replans,
                    "replan_gap_p50": round(float(np.percentile(g[:, 0], 50)), 1), "replan_gap_p99": round(float(np.percentile(g[:, 0], 99)), 1), "replan_input_age_p99": round(float(np.percentile(g[:, 1], 99)), 1),
                    "replans_within_500ms": round(float((g[:, 1] <= 500).mean()), 4)}
            self.ages, self.gaps, self.replans = [], [], 0
        return out


def load(path, n, factors, device="cuda", seed=0, plan_hz=0.0):
    agent = Stub(n, factors, device, seed, plan_hz=plan_hz, chunks=path == "random")
    if path not in (None, "", "stub", "random"):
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
