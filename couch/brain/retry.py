"""Use outcomes from natural retries to select another intervention."""

import numpy as np
import torch

from couch.brain.campaign import CampaignArm
from couch.brain.inquiry import Inquiry


class RetryArm(CampaignArm):
    greedy = False
    exchange = False

    def __init__(self, ckpt, buttons, allowed, device, seed=0):
        super().__init__(ckpt, buttons, allowed, device, seed)
        data = torch.load(ckpt, map_location="cpu", weights_only=True)["inquiry"]
        self.selector = Inquiry()
        self.selector.load_state_dict(data["net"])
        self.selector.eval()
        self.dist = data["dist"]
        self.read, self.phase, self.width = data["read"], data["phase"], data["width"]
        self.w, self.b = data["w"].to(device), data["b"].to(device)
        self.cells = data["cells"].numpy()
        self.switch = data["switch"].numpy()
        self.button = 1 + buttons.index(data["button"])
        if not allowed[self.button - 1]:
            raise ValueError("intervention requires a disabled button")

    def intervene(self, out, editing):
        idx = self.current[editing] - 1
        out[editing, 0] = self.cells[idx]
        out[editing, self.button] ^= self.switch[idx]

    def reset(self, n):
        super().reset(n)
        self.enabled = np.zeros(n, bool)
        self.begin = np.full(n, -1)
        self.current = np.zeros(n, int)
        self.attempts = [[] for _ in range(n)]
        self.events = []

    def decide(self, i):
        history = self.attempts[i]
        if not history:
            return 0
        # Each player draws a private partition, shared across comparison arms.
        options = np.random.default_rng(i).permutation(len(self.cells)) + 1
        if len(history) == 1:
            return int(options[0])
        past, times = zip(*history, strict=True)
        h = torch.tensor(times, dtype=torch.float32)[None]
        if self.exchange:
            h = h.roll(1, -1)
        if len(history) >= 4:
            return past[int(h.argmax())]
        probes, final = options[1:7], options[7:]
        b = self.dist[final][:, list(past)][None]
        if len(history) == 3:
            return int(final[int(self.selector.predict(b, h).argmax())])
        a = self.dist[probes][:, list(past)][None]
        if self.greedy:
            scores = self.selector.predict(a, h)
        else:
            scores = self.selector.probe(a, b, self.dist[probes][:, final][None], h)
        return int(probes[int(scores.argmax())])

    @torch.inference_mode()
    def act(self, frames, first):
        for i in np.flatnonzero(first):
            self.attempts[i].clear()
            self.enabled[i] = False
            self.begin[i] = -1
            self.current[i] = 0
        out = super().act(frames, first)
        clock = self.clock.cpu().numpy() - 1
        returning = self.age.cpu().numpy() >= 0
        read = np.flatnonzero((clock == self.read) & ~returning)
        if len(read):
            x = torch.as_tensor(frames[read, ::2, ::2].copy(), device=self.device)
            self.enabled[read] = (x.flatten(1).float() @ self.w + self.b > 0).cpu().numpy()
        for i in np.flatnonzero(self.enabled & returning & (self.begin >= 0)):
            self.attempts[i].append((int(self.current[i]), int(clock[i] - self.begin[i])))
            self.begin[i] = -1
        for i in np.flatnonzero(self.enabled & ~returning & (clock == self.phase)):
            self.current[i] = self.decide(i)
            self.begin[i] = clock[i]
            self.events.append((int(i), self.attempts[i].copy(), int(self.current[i])))
        editing = (self.begin >= 0) & (clock >= self.begin) & (clock < self.begin + self.width) & (self.current > 0)
        if editing.any():
            self.intervene(out, editing)
        return out


class GreedyArm(RetryArm):
    greedy = True


class ExchangedArm(RetryArm):
    exchange = True
