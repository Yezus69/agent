"""Extend an existing policy after a learned arrival without rewriting earlier goals."""

import numpy as np
import torch
import torch.nn.functional as F

from couch.brain.skills import SkillArm, SkillNet


class ContinuationArm(SkillArm):
    def __init__(self, ckpt, buttons, allowed, device, seed=0):
        self.code = None
        super().__init__(ckpt, buttons, allowed, device, seed)
        child = torch.load(ckpt, map_location="cpu", weights_only=True)["after"]
        self.parent_count = len(self.goals)
        self.goals = self.goals + child["names"]
        if len(set(self.goals)) != len(self.goals):
            raise ValueError("each outcome needs a distinct name")
        self.keys = child["keys"].to(device)
        self.parents = child["ids"]
        self.support = {i: (axis.to(device), radius.to(device))
                        for i, (axis, radius) in child.get("support", {}).items()}
        self.next_policy = SkillNet(*child["shape"])
        self.next_policy.load_state_dict(child["weights"])
        self.next_policy.to(device).eval()
        self.continuations = child["commands"].numpy()
        self.set_task(self.goals[-1])

    def set_task(self, goal):
        index = self.goals.index(goal)
        if hasattr(self, "arrived") and goal != self.goal_text:
            self.arrived.fill(False)
        if not hasattr(self, "parent_count") or index < self.parent_count:
            self.code = None
            self.region = None
            return super().set_task(goal)
        row = index - self.parent_count
        self.goal_text = goal
        self.target = self.embeddings[self.parents[row]]
        self.code = self.keys[row]
        self.region = self.support.get(self.parents[row])

    def reset(self, n):
        super().reset(n)
        self.arrived = np.zeros(n, bool)

    @torch.inference_mode()
    def act(self, frames, first):
        previous = self.previous
        pads = super().act(frames, first)
        self.arrived[first] = False
        if self.code is None:
            return pads
        proposed = self.motion_ready & ~self.arrived & (self.arrival > .5)
        if self.region is not None and proposed.any():
            axis, radius = self.region
            view = F.normalize(self.net.view(self.previous[proposed]))
            supported = 1 - view @ axis <= radius
            refused = np.flatnonzero(proposed)[~supported.cpu().numpy()]
            self.arrival[refused] = 0
            proposed[refused] = False
        self.arrived |= proposed
        if self.arrived.any():
            x = self.previous[self.arrived]
            before = previous[self.arrived] if previous is not None else x
            logits, done = self.next_policy(x, before, self.code.expand(len(x), -1))
            self.arrival[self.arrived] = done.sigmoid().cpu().numpy()
            pads[np.ix_(self.arrived, self.cols)] = self.continuations[logits.argmax(1).cpu().numpy()]
        return pads
