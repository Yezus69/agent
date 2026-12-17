"""Compile tested alternatives and choose between them from visual evidence."""

import numpy as np
import torch
from torch import nn

from couch.adapter.base import STICK
from couch.brain.campaign import CampaignArm
from couch.brain.landmark import decode
from couch.brain.repertoire import Motor


def discriminate(frames, labels, classes):
    x = torch.as_tensor(frames).float().flatten(1) / 255
    y = nn.functional.one_hot(torch.as_tensor(labels), classes).double()
    center = x.mean(0)
    x = (x - center).double()
    w = (x.T @ torch.linalg.pinv(x @ x.T, hermitian=True) @ (y - y.mean(0))).float()
    result = dict(weight=w, bias=y.mean(0).float() - center @ w)
    if not torch.equal(classify(frames, result), torch.as_tensor(labels)):
        raise ValueError("insufficient evidence to distinguish the alternatives")
    return result


def classify(frames, state):
    x = torch.as_tensor(frames, device=state["weight"].device).float().flatten(1) / 255
    return (x @ state["weight"] + state["bias"]).argmax(1)


class ReconsiderArm(CampaignArm):
    revise = True

    def __init__(self, ckpt, buttons, allowed, device, seed=0):
        super().__init__(ckpt, buttons, allowed, device, seed)
        state = torch.load(ckpt, weights_only=True, map_location="cpu")["alternatives"]
        if tuple(buttons) != tuple(state["buttons"]):
            raise ValueError("controller layout changed")
        self.length = state["ticks"]
        self.decoder = Motor(state["groups"], self.length, len(buttons))
        self.decoder.load_state_dict(state["motor"])
        self.decoder.to(device).eval()
        self.decisions = {}
        for tick, source, options, detector in state["decisions"]:
            if self.revise or source < 0:
                outputs = options if self.revise else state["baseline"]
                features = {k: v.to(device) for k, v in detector.items()}
                self.decisions[tick] = source, np.array(outputs), features

    def reset(self, n):
        super().reset(n)
        self.tick = np.zeros(n, dtype=int)
        self.selected = np.full(n, -1, dtype=int)

    @torch.inference_mode()
    def act(self, frames, first):
        self.selected[first] = -1
        self.tick[first] = 0
        pads = super().act(frames, first)
        for t, (source, outputs, state) in self.decisions.items():
            ids = np.flatnonzero((self.tick == t) & (self.selected == source))
            if len(ids):
                label = classify(frames[ids, ::2, ::2], state)
                self.selected[ids] = outputs[label.cpu().numpy()]
        active = self.selected >= 0
        pads[active] = 0
        pads[active, 0] = STICK["center"]
        issuing = active & (self.tick < self.length)
        if issuing.any():
            ids = torch.as_tensor(self.selected[issuing], device=self.device)
            clock = torch.as_tensor(self.tick[issuing], device=self.device)
            pads[issuing] = decode(self.decoder(ids, clock)).cpu().numpy()
        self.tick += 1
        return pads


class UnchangedArm(ReconsiderArm):
    revise = False
