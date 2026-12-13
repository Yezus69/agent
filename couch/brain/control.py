"""Predict body motion for candidate commands, then steer relative to a visible target."""

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from couch.adapter.base import CELLS, STICK, stick_dir
from couch.brain.continuation import ContinuationArm
from couch.brain.tri_eye import GRID_H, GRID_W, TriEye


def patches(view):
    return view["p"].reshape(len(view["p"]), GRID_H, GRID_W, -1)


def sample(grid, points):
    return F.grid_sample(grid.float(), 2 * points[:, None] - 1, align_corners=False, padding_mode="border")[:, :, 0]


class Locator(nn.Module):
    """Per-patch presence, bounding box and contact point in normalized image coordinates."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU())
        self.head = nn.Sequential(nn.Conv2d(64, 48, 3, padding=1), nn.SiLU(), nn.Conv2d(48, 7, 1))

    def forward(self, x):
        _, h, w, _ = x.shape
        z = self.net(x.float()).permute(0, 3, 1, 2)
        z = self.head(torch.cat((z, z.mean((2, 3), keepdim=True).expand_as(z)), 1)).flatten(2).transpose(1, 2)
        y, u = torch.meshgrid(torch.arange(h, device=x.device), torch.arange(w, device=x.device), indexing="ij")
        centers = torch.stack((u.flatten(), y.flatten()), 1) + .5
        coords = centers.repeat(1, 3) + z[..., 1:]
        # Derive the normalization on device so the decoder can run in a CUDA graph.
        return z[..., 0], coords / (centers[-1] + .5).repeat(3), centers

    def locate(self, x):
        prob, points, _ = self(x)
        peak = prob.argmax(1)
        row = torch.arange(len(x), device=x.device)
        return points[row, peak], prob[row, peak]

    def track(self, grid):
        body, prob = self.locate(grid)
        mid = body[:, None, None, :2].lerp(body[:, None, None, 2:4], .5)
        appearance = F.grid_sample(grid.permute(0, 3, 1, 2).float(), 2 * mid - 1, align_corners=False)
        return body, prob, appearance.flatten(1)


class Motion(nn.Module):
    """Learn both movement and desired displacement in the current camera, in body lengths."""

    def __init__(self, buttons, memory):
        super().__init__()
        self.buttons, self.memory = buttons, memory
        xy = torch.tensor([stick_dir(i) for i in range(CELLS)])
        xy[:, :2] *= xy[:, 2:3] * .5
        self.register_buffer("direction", xy)
        self.place = nn.Sequential(nn.Linear(12, 96), nn.SiLU(), nn.Linear(96, 96), nn.SiLU(), nn.Linear(96, 3))
        self.appearance = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, 32), nn.SiLU(), nn.Dropout(.25))
        self.depth = nn.Sequential(nn.Linear(30, 32), nn.SiLU())
        inputs = 3 + len(buttons)
        self.initial = nn.Sequential(nn.Linear(70 + memory * inputs, 128), nn.LayerNorm(128),
                                     nn.SiLU(), nn.Linear(128, 96))
        self.roll = nn.GRU(inputs, 96, batch_first=True)
        self.travel = nn.Sequential(nn.Linear(96, 64), nn.SiLU(), nn.Linear(64, 3))

    def controls(self, pad):
        return torch.cat((self.direction[pad[..., 0].long()], pad[..., 1:].float()), -1)

    def state(self, body, appearance, depth, past):
        d = F.adaptive_avg_pool2d(depth[:, None].float(), (5, 6)).flatten(1)
        z = torch.cat((self.appearance(appearance.float()), self.depth(d), body, self.controls(past).flatten(1)), 1)
        return self.initial(z)

    def imagine(self, state, future):
        return self.travel(self.roll(self.controls(future), state[None].contiguous())[0])

    def lift(self, body, depth, points):
        center = body[:, :2].lerp(body[:, 2:4], .5)
        contact = body[:, 4:]
        size = (body[:, 2:4] - body[:, :2]).clamp_min(1/depth.shape[-1])
        z = sample(depth[:, None], torch.stack((center, contact), 1))[:, 0]
        tz = sample(depth[:, None], points)[:, 0]
        aspect = body.new_ones(2)
        aspect[0].mul_(depth.shape[2] / depth.shape[1])
        delta = (points - contact[:, None]) * aspect / size[:, None, 1:2]
        ref = torch.cat((contact, size, z), 1)[:, None].expand(-1, points.shape[1], -1)
        return self.place(torch.cat((ref, points, tz[..., None], torch.asinh(delta), (tz - z[:, :1])[..., None]), 2))

    def forecast(self, state, pads, horizon):
        n, k = pads.shape[:2]
        trial = pads.flatten(0, 1).unsqueeze(1).expand(-1, horizon, -1)
        s = state[:, None].expand(-1, k, -1).flatten(0, 1)
        return self.imagine(s, trial).unflatten(0, (n, k))


def respond(theta, move, goal, sign, evidence, visibility, previous, confidence):
    """Learn a bilinear action score and a recurrent gate from episode outcomes."""
    w = theta[:, :9].reshape(-1, 3, 3) + torch.eye(3, device=theta.device)
    aim = (w @ goal.unsqueeze(-1)).squeeze(-1)
    fit = (move * aim[:, None, None]).sum(-1) * sign
    fit -= .5 * theta[:, 9, None, None].exp() * move.square().sum(-1)
    features = torch.stack((torch.ones_like(evidence), evidence, visibility.tanh(), goal.norm(dim=1).log1p()), 1)
    signal = (features * theta[:, 10:14]).sum(1) + evidence
    decay = theta[:, 14].sigmoid()
    weight = theta[:, 15, None].sigmoid()
    confidence = torch.maximum(signal, confidence * decay - (1 - decay))
    old = previous * weight
    scores = torch.where((signal >= 0)[:, None], old + fit.mean(-1) * (1 - weight), old)
    return scores, confidence


class ControlArm(ContinuationArm):
    """Keep the existing player and add an optional visual interaction goal."""

    def __init__(self, ckpt, buttons, allowed, device, seed=0):
        torch.cuda.set_device(device)
        self.entities = {}
        super().__init__(ckpt, buttons, allowed, device, seed)
        data = torch.load(ckpt, weights_only=True, map_location="cpu")
        info = data["motion"]
        self.inputs = [0, *(1 + buttons.index(k) for k in info["buttons"])]
        self.motion = Motion(info["buttons"], info["memory"])
        self.motion.load_state_dict(info["weights"])
        self.motion.to(device).eval()
        self.horizon = info["horizon"]
        self.vision = None

        def sensor(weights):
            model = Locator()
            model.load_state_dict(weights)
            return model.to(device).eval()

        self.body = sensor(data["body"])
        for name, entry in data["entities"].items():
            self.entities[name] = (sensor(entry["weights"]), entry["threshold"], entry["direction"])
        self.response = data.get("response", torch.zeros(16))
        self.set_task(data.get("intent") or next(k for k, (_, _, s) in self.entities.items() if s > 0))

    def set_task(self, goal):
        self.request = goal if goal in self.entities else None
        super().set_task(self.goals[-1] if self.request else goal)
        self.goal_text = goal

    def reset(self, n):
        super().reset(n)
        self.memory = torch.zeros((n, self.motion.memory, len(self.inputs)), device=self.device)
        self.memory[..., 0] = STICK["center"]
        self.bank = self.memory.new_zeros((n, CELLS, len(self.inputs)))
        self.bank[:, :, 0] = torch.arange(CELLS, device=self.device)
        self.scores = torch.zeros(n, CELLS, device=self.device)
        self.confidence = torch.zeros(n, device=self.device)
        self.params = self.response.to(self.device).expand(n, -1).clone()
        if self.vision is None:
            self.vision = TriEye(self.device, n, use_vjepa=False)
        else:
            self.vision.reset(n)

    def observe(self, pads):
        self.memory = torch.roll(self.memory, -1, dims=1)
        self.memory[:, -1] = torch.as_tensor(pads[:, self.inputs], device=self.device)

    def propose(self, frames):
        view = self.vision.encode_static(frames)
        grid, depth = patches(view), view["depth_n"]
        body, confidence, appearance = self.body.track(grid)
        state = self.motion.state(body, appearance, depth, self.memory)
        move = self.motion.forecast(state, self.bank, self.horizon)[:, :, 1::2]
        locator, threshold, sign = self.entities[self.request]
        target, value = locator.locate(grid)
        goal = self.motion.lift(body, depth, target[:, None, 4:])[:, 0]
        return move, goal, sign, value - threshold, confidence

    @torch.inference_mode()
    def warm(self, frames):
        """Exercise both branches before attaching the real-time clock."""
        n = len(frames)
        self.act(frames, np.ones(n, bool))
        self.settle.fill(0)
        self.arrived.fill(True)
        self.observe(self.act(frames, np.zeros(n, bool)))
        torch.cuda.synchronize(self.device)
        self.reset(n)

    @torch.inference_mode()
    def act(self, frames, first):
        pads = super().act(frames, first)
        if first.any():
            self.memory[first] = 0
            self.memory[first, :, 0] = STICK["center"]
            self.scores[first] = 0
            self.confidence[first] = 0
        if self.request and self.arrived.any():
            scores, confidence = respond(self.params, *self.propose(frames), self.scores, self.confidence)
            # A faster player in the batch must not prime another player's response.
            ready = torch.as_tensor(self.arrived, device=self.device)
            self.scores = torch.where(ready[:, None], scores, 0.)
            self.confidence = torch.where(ready, confidence, 0.)
            active = self.arrived & (self.confidence >= 0).cpu().numpy()
            pads[active] = 0
            pads[active, 0] = self.scores.argmax(1).cpu().numpy()[active]
        return pads
