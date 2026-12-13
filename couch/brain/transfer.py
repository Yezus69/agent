"""Reuse visual skills when interaction becomes possible in a different order."""
import numpy as np
import torch
from couch.adapter.base import STICK
from couch.brain.continuation import ContinuationArm
from couch.brain.control import patches
from couch.brain.g5_spatial import G5SpatialArm
from couch.brain.pursuit import PursuitArm, detectors, steer, track
from couch.brain.skills import observe
from couch.brain.terrain import classify, image_code


class SharedView:
    """Share one encoder pass between skills within the current decision only."""

    def __init__(self, sensor):
        self.sensor = sensor
        self.mean = sensor.mean
        self.std = sensor.std
        self.current = None

    def reset(self, n):
        self.sensor.reset(n)
        self.current = None

    def encode_static(self, frames):
        if self.current is None:
            self.current = self.sensor.encode_static(frames)
        return self.current


class TransferArm(PursuitArm):
    def __init__(self, ckpt, buttons, allowed, device, seed=0):
        super().__init__(ckpt, buttons, allowed, device, seed)
        data = torch.load(ckpt, weights_only=True, map_location=device)
        self.available = data["availability"]
        self.guide = G5SpatialArm(ckpt, buttons, allowed, device, seed)
        self.resume = G5SpatialArm(ckpt, buttons, allowed, device, seed, head="rejoin")
        self.task_view = data["coursework"]
        self.handoff = data["handoff"]
        action = self.task_view["response"]
        self.operate = buttons.index(action)+1 if action else None
        if self.operate and not allowed[self.operate-1]:
            raise ValueError("unavailable interaction")
        self.seek = detectors(self.task_view, device)
        self.reflect = False

    def reset(self, n):
        self.guide.reset(n)
        self.resume.reset(n)
        self.vision = self.guide.eye = self.resume.eye = SharedView(self.guide.eye)
        super().reset(n)
        self.alternate = np.zeros(n, bool)
        self.recognized = np.zeros(n, bool)
        self.joined = np.zeros(n, bool)
        self.resuming = np.zeros(n, bool)
        self.prior = None
        self.ever = self.seen_message.clone()
        self.acknowledged = self.ever.clone()
        self.finished = self.ever.clone()
        self.relation = self.displacement.clone()
        self.visible = self.recent.clone()
        self.used = self.ever.clone()

    def approach(self, frames, first, view, z, pad):
        rgb = torch.as_tensor(frames, device=self.device)
        ready = torch.as_tensor(self.recognized, device=self.device)
        delta, hit = track(patches(view), rgb, self.task_view, self.seek, self.task["axes"], ready)
        self.relation = torch.where(hit[:, None], delta, self.relation)
        self.visible = torch.roll(self.visible, -1, 1)
        self.visible[first] = 0
        self.visible[:, -1] = hit
        self.ever = (self.ever & ~first) | hit
        talk = self.ever & (classify(z, self.nav["notice"]) >= self.task["text"])
        self.finished = (self.finished & ~first) | talk
        use = self.ever & ~self.finished
        move = steer(self.relation, self.visible, self.motion.direction, self.reflect)
        out = torch.as_tensor(pad, device=self.device)
        out.masked_fill_((use | talk)[:, None], 0)
        out[:, 0] = torch.where(use, move.byte(), torch.where(talk, STICK["center"], out[:, 0]))
        if self.operate:
            near = use & hit & (delta.norm(dim=1) <= self.task_view["radius"])
            self.used = near if self.task_view["hold"] else near & ~self.used
            out[:, self.operate] |= self.used.byte()
        self.acknowledged = talk & ~self.acknowledged
        out[:, self.actions["ack"]] |= self.acknowledged.byte()
        return out.cpu().numpy(), (self.finished & ~talk).cpu().numpy()

    def shift(self, frames, first):
        route = self.guide.act(frames, first)
        self.motion_ready[self.alternate] = self.guide.motion_ready[self.alternate]
        self.recognized |= self.alternate & (self.guide.arrival > .5)
        if not self.guide.motion_ready.any():
            return route, np.zeros_like(first)
        x = observe(frames, self.stride).to(self.device)
        previous = self.prior if self.prior is not None else x
        self.prior = x
        if not self.recognized.any():
            return route, np.zeros_like(first)
        selected = self.recognized
        logits, _ = self.next_policy(x[selected], previous[selected], self.code.expand(int(selected.sum()), -1))
        route[np.ix_(selected, self.cols)] = self.continuations[logits.argmax(1).cpu().numpy()]
        view = self.vision.encode_static(frames)
        z = image_code(view, patches(view))
        acted, resume = self.approach(frames, torch.as_tensor(first, device=self.device), view, z, route)
        if resume.any():
            self.resume.settle[resume & ~self.resuming] = 0
            self.resuming |= resume
            suggestion = self.resume.act(frames, first)
            self.joined |= resume & (self.resume.arrival > .5)
            choose = resume & ~self.joined
            acted[choose] = suggestion[choose]
        reached = self.joined & (classify(z, self.handoff) >= self.handoff["cut"]).cpu().numpy()
        return acted, reached

    @torch.no_grad()
    def warm(self, frames):
        super().warm(frames)
        if not self.navigating:
            return
        n = len(frames)
        self.reset(n)
        self.alternate.fill(True)
        self.guide.settle.fill(0)
        self.recognized.fill(True)
        self.finished.fill_(True)
        self.active.fill(True)
        self.observe(self.act(frames, np.zeros(n, bool)))
        torch.cuda.synchronize(self.device)
        self.reset(n)

    @torch.inference_mode()
    def act(self, frames, first):
        self.vision.current = None
        if not self.navigating:
            return super().act(frames, first)
        pad = ContinuationArm.act(self, frames, first)
        for flag in (self.alternate, self.recognized, self.joined, self.resuming, self.active):
            flag[first] = False
        if first.any():
            for skill in (self.guide, self.resume):
                skill.left[first] = 0
                skill.settle[first] = -1
                skill.seen[first] = False
                skill.win_init[first] = False
                skill.arrival[first] = 0
            for state in (self.ever, self.acknowledged, self.finished, self.visible, self.used, self.relation):
                state[first] = 0
        sy, sx = (n//m for n, m in zip(frames.shape[1:3], self.size))
        small = torch.as_tensor(frames[:, ::sy, ::sx], device=self.device).flatten(1).float()/255
        distance = (small-self.available["center"]).square().sum(1)
        enter = ~self.alternate & ~self.motion_ready & (distance < self.available["cut"]).cpu().numpy()
        self.guide.seen[enter] = True
        self.alternate |= enter
        ready = self.arrived & (self.arrival > .5)
        if self.alternate.any():
            use = self.alternate
            suggested, reached = self.shift(frames, first)
            pad[use] = suggested[use]
            ready[use] = reached[use]
        onset = ready & ~self.active
        self.active |= ready
        if self.active.any():
            update = self.navigate(frames, onset).cpu().numpy()
            pad[self.active] = update[self.active]
        self.vision.current = None
        return pad
