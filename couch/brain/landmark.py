import numpy as np
import torch
from torch import nn

from couch.adapter.base import CELLS, STICK


def decode(logits):
    stick = logits[:, :CELLS].argmax(dim=1, keepdim=True)
    return torch.cat((stick, logits[:, CELLS:] > 0), dim=1).byte()


class Access(nn.Module):
    def __init__(self, pixels, classes, controls):
        super().__init__()
        self.recognize = nn.Linear(pixels, classes)
        self.readout = nn.Linear(classes, CELLS + controls, bias=False)

    def forward(self, frames):
        x = frames.flatten(1).float() / 255
        scores = self.recognize(x) - x.square().sum(1, keepdim=True)
        classes = nn.functional.one_hot(scores.argmax(1), scores.size(1)).float()
        return scores, self.readout(classes)


class PulseArm:
    def __init__(self, ckpt, buttons, allowed, device, seed=0):
        data = torch.load(ckpt, map_location="cpu", weights_only=True)
        self._load(data, buttons, allowed, device)

    def _load(self, data, buttons, allowed, device):
        state = data["access"]
        self.device = device
        self.size = data["size"]
        self.span = state["span"]
        self.controls = len(buttons) + 1
        self.cols = [0, *(1 + buttons.index(k) for k in data["buttons"])]
        if any(not allowed[i - 1] for i in self.cols[1:]):
            raise ValueError("a learned control is disabled")
        self.policy = Access(*state["shape"])
        self.policy.load_state_dict(state["weights"])
        self.policy.to(device).eval()

    def reset(self, n):
        self.left = torch.zeros(n, dtype=torch.long, device=self.device)
        self.pad = torch.zeros(n, len(self.cols), dtype=torch.uint8, device=self.device)

    @torch.inference_mode()
    def act(self, frames, first):
        self.left[torch.as_tensor(first, dtype=torch.bool, device=self.device)] = 0
        sy, sx = (max(1, n // m) for n, m in zip(frames.shape[1:3], self.size, strict=True))
        obs = torch.as_tensor(frames[:, ::sy, ::sx], device=self.device)
        scores, logits = self.policy(obs)
        issue = (self.left == 0) & (scores.amax(1) > 0)
        self.pad[issue] = decode(logits[issue])
        self.left[issue] = self.span + 1
        active = self.left > 1
        out = np.zeros((len(frames), self.controls), dtype=np.uint8)
        out[:, 0] = STICK["center"]
        out[np.ix_(active.cpu().numpy(), self.cols)] = self.pad[active].cpu().numpy()
        self.left.sub_(1).clamp_min_(0)
        return out


def features(rgb, stride):
    return torch.as_tensor(rgb[:, ::stride, ::stride].copy()).flatten(1).float() / 255


class LandmarkArm(PulseArm):
    def __init__(self, ckpt, buttons, allowed, device, seed=0):
        ck = torch.load(ckpt, weights_only=True, map_location="cpu")
        self._load(ck, buttons, allowed, device)
        self.heads = {name: {k: v.to(device) for k, v in head.items()} for name, head in ck["goals"].items()}
        self.stride = ck["stride"]
        self.set_task(next(iter(self.heads)))

    def set_task(self, goal):
        self.head = self.heads[goal]

    @property
    def motion_ready(self):
        return self.age > self.span

    def reset(self, n):
        super().reset(n)
        self.seen = np.zeros((n, self.policy.recognize.out_features), bool)
        self.age = np.full(n, -1)
        self.previous = None
        self.index = np.full(n, -1)

    @torch.inference_mode()
    def act(self, frames, first):
        self.seen[first] = False
        self.age[first] = -1
        out = super().act(frames, first)
        firing = (self.left == self.span).cpu().numpy()
        if firing.any():
            sy, sx = (n // m for n, m in zip(frames.shape[1:3], self.size, strict=True))
            obs = torch.as_tensor(frames[firing, ::sy, ::sx], device=self.device)
            classes = self.policy(obs)[0].argmax(1).cpu().numpy()
            self.seen[np.flatnonzero(firing), classes] = True
        enter = (self.age < 0) & self.seen.all(1) & (self.left.cpu().numpy() == 0)
        self.age[enter] = 0
        ready = self.age >= 0
        out[ready] = 0
        out[ready, 0] = STICK["center"]
        active = self.age >= self.span
        if ready.any():
            current = features(frames, self.stride).to(self.device)
            previous = self.previous if self.previous is not None else current
            state = torch.cat((current, previous), dim=1)
            scores = state @ self.head["projection"] + self.head["bias"]
            index = scores.argmax(1)
            self.index = index.cpu().numpy()
            output = self.head["readout"][index]
            self.previous = current
            out[np.ix_(active, self.cols)] = decode(output)[active].cpu().numpy()
            self.age[ready] += 1
        return out
