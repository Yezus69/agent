"""Closed-loop movement on a learned surface with visual prediction of setbacks."""

import numpy as np
import torch
import torch.nn.functional as F

from couch.brain.contact import ContactArm
from couch.brain.control import Locator, patches, respond


def image_code(view, grid):
    tiles = F.adaptive_avg_pool2d(grid.permute(0, 3, 1, 2).float(), (3, 4)).flatten(1)
    return torch.cat((tiles, view["cls"].float()), 1).half().float()


def classify(x, probe):
    z = x.unflatten(-1, probe["center"].shape)
    z = ((z - probe["center"]) / probe["std"]).flatten(-2)
    return F.normalize(z, dim=-1) @ probe["weight"]


def logit(x, probe):
    return ((x - probe["mean"]) / probe["std"]).clamp(-4, 4) @ probe["w"] + probe["bias"]


def support(grid, rgb, model):
    shape = grid.shape[1:3]
    mean = F.adaptive_avg_pool2d(rgb, shape)
    spread = (F.adaptive_avg_pool2d(rgb.square(), shape) - mean.square()).clamp_min(0).sqrt()
    color = torch.cat((mean, spread), 1).flatten(2).transpose(1, 2)
    descriptor = F.normalize(grid.flatten(1, 2).float() - model["mean"], dim=2)
    basis = torch.cat((descriptor, .1*color, torch.ones_like(color[:, :, :1])), 2)
    raw = basis @ model["weight"]
    smooth = F.avg_pool2d(raw.reshape(-1, 1, *shape), 3, 1, 1, count_include_pad=False)
    return raw, smooth.flatten(1)


def risk_features(body, obj, strength, offset):
    size = (body[..., 2:4] - body[..., :2]).clamp_min(.001)
    other = (obj[..., 2:4] - obj[..., :2]).clamp_min(.001)
    delta = (obj[..., 4:6] - body[..., 4:6]) / (size + other)
    y = torch.cat((strength[..., None].tanh(), other, delta.asinh(), offset, (other/size).log()), -1)
    return torch.cat((y, y.abs(), y.square()), -1)


def stall_features(body, confidence, center, aim, peak):
    y = torch.cat((body[..., 2:4] - body[..., :2], center - body[..., 4:6], aim,
                   aim.norm(dim=-1, keepdim=True), confidence[..., None], peak[..., None]), -1)
    return torch.cat((y, y.square(), y.abs()), -1)


def correction(motion, past, rollout, points, space, scores):
    """Center the spatial features under the distribution of visual support in this frame."""
    velocity = F.normalize(motion.controls(past)[..., :2].mean(1), dim=1)
    match = (motion.direction[None, :, :2] * velocity[:, None]).sum(2)
    travel = rollout[torch.arange(len(past), device=past.device), match.argmax(1)].mean(1)
    along = (space * F.normalize(travel[:, None], dim=2)).sum(2, keepdim=True)
    x = torch.cat((space, points, space.norm(dim=2, keepdim=True), along, scores[..., None]), 2)
    probability = scores.softmax(1)[:, None]
    diff = x - probability @ x
    return diff / (probability @ diff.square()).clamp_min(1e-6).sqrt()


class TerrainArm(ContactArm):
    recurrent = ("last_view", "history", "memory", "blocked", "loss", "phase", "scores", "confidence")

    def __init__(self, ckpt, buttons, allowed, device, seed=0):
        self.compiled = None
        self.nav = None
        super().__init__(ckpt, buttons, allowed, device, seed)
        self.nav = torch.load(ckpt, weights_only=True, map_location=device)["navigation"]
        self.sensors = {}
        for k in ("threat", "target"):
            net = Locator()
            net.load_state_dict(self.nav[k]["weights"])
            self.sensors[k] = net.to(device).eval()
        self.output = torch.tensor([buttons.index(k)+1 for k in self.nav["buttons"]], device=device)
        self.actions = {k: buttons.index(self.nav[k])+1 for k in ("hazard_button", "loss_button", "ack")}
        if not all(allowed[i-1] for i in self.actions.values()):
            raise ValueError("unavailable control")
        self.set_task(self.nav["name"])

    def set_task(self, goal):
        self.navigating = self.nav is not None and goal == self.nav["name"]
        super().set_task(self.goals[-1] if self.navigating else goal)
        self.goal_text = goal

    def reset(self, n):
        super().reset(n)
        self.active = np.zeros(n, bool)
        self.last_view = self.memory.new_zeros(n, self.nav["approach"]["mean"].numel())
        if self.compiled is not None and len(self.compiled[2]) != n:
            self.compiled = None
        self.phase = torch.zeros((n, 4), device=self.device, dtype=torch.bool)
        size = self.motion.memory
        self.history = self.memory.new_zeros(n, size, 30)
        self.blocked = self.memory.new_zeros(n, size)
        self.loss = self.memory.new_zeros(n, size)
        self.points = None

    def sense(self, key, grid, depth, body):
        box, value = self.sensors[key].locate(grid)
        offset = self.motion.lift(body, depth, box[:, None, 4:])[:, 0]
        return box, value - self.nav[key]["threshold"], offset

    def follow(self, view, grid, body, visible, rollout):
        nav = self.nav
        if self.points is None:
            h, w = grid.shape[1:3]
            y, x = torch.meshgrid(torch.arange(h, device=self.device), torch.arange(w, device=self.device), indexing="ij")
            points = torch.stack(((x.flatten()+.5)/w, (y.flatten()+.5)/h), 1)
            self.points = points.expand(len(body), -1, -1)
        depth = view["depth_n"]
        space = self.motion.lift(body, depth, self.points)
        raw, scores = support(grid, view["x_norm"], nav["surface"])
        probs = scores.softmax(1)
        self.material = raw.amax(1)
        x = stall_features(body, visible, probs @ self.points[0], (probs[:, None] @ space)[:, 0], self.material)
        slowdown = logit(x, nav["reject"]).sigmoid()
        self.blocked = torch.roll(self.blocked, -1, 1)
        self.blocked[:, -1] = slowdown * self.phase[:, 0]
        self.phase[:, 1] |= self.blocked.mean(1) >= .5
        change = correction(self.motion, self.memory, rollout, self.points, space, scores)
        residual = (change * nav["steering"]).sum(2)
        logits = torch.where(self.phase[:, 1:2], scores + residual, scores)
        return (logits.softmax(1)[:, None] @ space)[:, 0]

    def react(self, pad, z, obs, first):
        risk = self.nav["risk"]
        self.history = torch.where(first[:, None, None], obs[:, None], self.history)
        self.history = torch.roll(self.history, -1, 1)
        self.history[:, -1] = obs
        state = torch.cat((obs, self.history.mean(1), obs - self.history[:, 0]), 1)
        danger = logit(state, risk) >= risk["cut"]
        self.loss = torch.roll(self.loss, -1, 1)
        self.loss[:, -1] = classify(z, self.nav["loss"]) - self.nav["loss"]["cut"]
        near = self.loss.amax(1) > 0
        prediction = classify(z, self.nav["phase"])
        apply = prediction[:, 0] - prediction[:, 2] >= self.nav["phase_cut"]
        pad[:, self.actions["hazard_button"]] = danger & ~near
        pad[:, self.actions["loss_button"]] |= (near & apply).byte()

    def decode(self, view, first):
        nav = self.nav
        grid, depth = patches(view), view["depth_n"]
        z = image_code(view, grid)
        self.last_view = torch.where(first[:, None], z, self.last_view)
        self.phase.masked_fill_(first[:, None], False)
        self.blocked.masked_fill_(first[:, None], 0)
        self.loss.masked_fill_(first[:, None], 0)
        self.scores.masked_fill_(first[:, None], 0)
        self.confidence.masked_fill_(first, 0)
        body, visible, app = self.body.track(grid)
        state = self.motion.state(body, app, depth, self.memory)
        rollout = self.motion.forecast(state, self.bank, self.horizon)[:, :, 1::2]
        self.phase[:, 0] |= classify(z, nav["entry"]) >= nav["entry"]["cut"]
        approach = nav["approach"]
        cue = torch.cat((F.normalize(z - approach["mean"]), F.normalize(z - self.last_view), torch.ones_like(z[:, :1])), 1)
        self.last_view = z
        aim = self.follow(view, grid, body, visible, rollout)
        aim = torch.where(self.phase[:, :1], aim, cue @ approach["aim"])
        pad = torch.zeros_like(self.last, dtype=torch.uint8)
        threat = self.sense("threat", grid, depth, body)
        self.react(pad, z, risk_features(body, *threat), first)
        pad[:, self.output] = torch.where(self.phase[:, :1], pad[:, self.output], (cue @ approach["button"] > .5).byte())
        pad[:, 0] = (rollout - aim[:, None, None]).square().sum(3).mean(2).argmin(1).byte()
        self.phase[:, 2] |= self.phase[:, 0] & (classify(z, nav["site"]) >= nav["site"]["threshold"])
        _, signal, relative = self.sense("target", grid, depth, body)
        self.phase[:, 3] |= self.phase[:, 2] & (signal >= 0)
        scores, conf = respond(self.params, rollout, relative, 1, signal, visible, self.scores, self.confidence)
        self.scores = torch.where(self.phase[:, 3:4], scores, 0.)
        self.confidence = torch.where(self.phase[:, 3], conf, 0.)
        reached = self.phase[:, 3] & (self.confidence >= 0)
        return self.engage(pad, grid, z, first, reached)

    def engage(self, pad, grid, z, first, reached):
        pad[:, 1:].masked_fill_(reached[:, None], 0)
        pad[:, 0] = torch.where(reached, self.scores.argmax(1).byte(), pad[:, 0])
        return pad

    @torch.inference_mode()
    def navigate(self, frames, first):
        view = self.vision.encode_static(frames)
        reset = torch.as_tensor(first, dtype=torch.bool, device=self.device)
        if self.compiled is None:
            return self.decode(view, reset)
        graph, values, start, history, output = self.compiled
        for key in values:
            values[key].copy_(view[key])
        start.copy_(reset)
        for key in history:
            history[key].copy_(getattr(self, key))
        graph.replay()
        for key in history:
            setattr(self, key, history[key])
        return output

    @torch.inference_mode()
    def capture(self, frames):
        sample = self.vision.encode_static(frames)
        view = {key: sample[key].clone() for key in ("cls", "p", "x_norm", "depth_n")}
        reset = self.phase[:, 0].clone()
        initial = {k: getattr(self, k).clone() for k in self.recurrent}
        # Reset creates new buffers. Keep every fixed address referenced by the captured kernels alive.
        self.persistent = (self.points, self.bank, self.params)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for key, tensor in initial.items():
                setattr(self, key, tensor)
            out = self.decode(view, reset)
            for key, tensor in initial.items():
                if tensor is not getattr(self, key):
                    tensor.copy_(getattr(self, key))
        self.compiled = graph, view, reset, initial, out

    @torch.inference_mode()
    def act(self, frames, first):
        pad = super().act(frames, first)
        self.active[first] = False
        if self.navigating:
            ready = self.arrived & (self.arrival > .5)
            enter = ready & ~self.active
            self.active |= ready
            if self.active.any():
                suggestion = self.navigate(frames, enter).cpu().numpy()
                pad[self.active] = suggestion[self.active]
        return pad

    @torch.no_grad()
    def warm(self, frames):
        super().warm(frames)
        self.reset(len(frames))
        if self.navigating:
            self.active.fill(True)
            self.observe(self.act(frames, np.zeros(len(frames), bool)))
            self.phase = torch.ones_like(self.phase)
            self.observe(self.act(frames, np.zeros(len(frames), bool)))
            torch.cuda.synchronize(self.device)
            if self.compiled is None:
                self.capture(frames)
            self.reset(len(frames))
