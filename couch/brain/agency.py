import functools
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from couch.adapter.base import STICK
from couch.brain.landmark import LandmarkArm, features


def interaction(frames):
    differential = frames[:, 0] - frames[:, 1]
    mismatch = differential - differential[:, :1]
    axes = (0, 2, 3, 4)
    return np.sqrt(np.square(differential).mean(axes) * np.square(mismatch).mean(axes))


def observations(folder):
    with np.load(Path(folder) / "attempts/play.npz") as data:
        cutoff = int(data["cutoff"])
        frames = data["frames"]
        future = frames[cutoff + 1 :, :, ::4, ::4].astype(np.float32) / 255
        score = interaction(future.reshape(len(future), 2, -1, *future.shape[2:]))
        best = int(score.argmax())
        if not best:
            raise ValueError(f"No observed response in {folder}")
        return frames[cutoff, : best + 1].copy(), str(data["buttons"][best]), score[: best + 1]


def fit_response(parent, trials, out):
    state = torch.load(parent, weights_only=True, map_location="cpu")
    frames, targets = [], []
    for folder in trials:
        images, button, _ = observations(folder)
        frames.extend(images)
        targets.extend([1 + state["buttons"].index(button)] * (len(images) - 1) + [0])
    x = features(np.stack(frames), state["stride"] // 2).double()
    y = F.one_hot(torch.tensor(targets), len(state["buttons"]) + 1).double()
    center = x.mean(0)
    x -= center
    weight = x.T @ torch.linalg.pinv(x @ x.T, hermitian=True) @ (y - y.mean(0))
    state["response"] = (weight.float(), (y.mean(0) - center @ weight).float())
    with out.open("xb") as stream:
        torch.save(state, stream)


@functools.cache
def vision(device):
    from transformers import AutoModel

    return (
        AutoModel.from_pretrained(
            "facebook/dinov3-vitb16-pretrain-lvd1689m", dtype=torch.bfloat16, local_files_only=True
        )
        .to(device)
        .eval()
    )


@torch.inference_mode()
def visual_state(images, device):
    x = torch.as_tensor(np.ascontiguousarray(images), device=device).permute(0, 3, 1, 2) / 255
    x = F.interpolate(x, (224, 224), mode="bilinear", align_corners=False)
    x = (x - x.new_tensor([0.485, 0.456, 0.406])[:, None, None]) / x.new_tensor([0.229, 0.224, 0.225])[:, None, None]
    z = vision(device)(pixel_values=x.bfloat16()).last_hidden_state[:, 0]
    return F.normalize(z.float())


def fit_change(parent, source, out, target=None, device="cuda:2"):
    state = torch.load(parent, weights_only=True, map_location="cpu")
    images, button, scores = observations(source)
    labels = np.arange(len(scores)) == len(scores) - 1
    means = np.array([scores[~labels].mean(), scores[labels].mean()])
    z = visual_state(images, device)
    distance = torch.linalg.vector_norm(z - z[:1], dim=1).cpu().numpy()
    if target is not None:
        images, _, measured = observations(target)
        assigned = np.abs(measured[:, None] - means).argmin(1)
        labels = np.concatenate([labels, assigned.astype(bool)])
        z = visual_state(images, device)
        distance = np.concatenate([distance, torch.linalg.vector_norm(z - z[:1], dim=1).cpu().numpy()])
    centers = torch.tensor([float(distance[~labels].mean()), float(distance[labels].mean())])
    state["effect"] = (centers, 1 + state["buttons"].index(button))
    print(source, target, "response means", means, "distances", distance, "labels", labels, "centers", centers)
    with out.open("xb") as stream:
        torch.save(state, stream)


class ResponseArm(LandmarkArm):
    def __init__(self, ckpt, buttons, allowed, device, seed=0):
        super().__init__(ckpt, buttons, allowed, device, seed)
        state = torch.load(ckpt, weights_only=True, map_location="cpu")
        self.effect = state.get("effect")
        if self.effect is None:
            self.weight, self.bias = (x.to(device) for x in state["response"])

    def reset(self, n):
        super().reset(n)
        self.action = np.zeros(n, dtype=int)
        self.anchor = None

    def warm(self, frames):
        if self.effect is not None:
            self.age[:] = self.span
            self.act(frames, np.zeros(len(frames), bool))
            self.frames = frames
            for i in range(1, len(frames) + 1):
                self.choose(np.arange(i), np.zeros(i, dtype=int))

    def choose(self, rows, step):
        if self.effect is None:
            return (self.previous[rows] @ self.weight + self.bias).argmax(1).cpu().numpy()
        centers, button = self.effect
        z = visual_state(self.frames[rows, ::2, ::2], self.device).cpu()
        if self.anchor is None:
            self.anchor = z.new_zeros((len(self.action), z.size(1)))
        self.anchor[rows[step == 0]] = z[step == 0]
        distance = torch.linalg.vector_norm(z - self.anchor[rows], dim=1)
        return (torch.abs(distance[:, None] - centers).argmin(1).numpy() == 0) * button

    @torch.inference_mode()
    def act(self, frames, first):
        pads = super().act(frames, first)
        self.action[first] = 0
        age = self.age - self.span - len(self.head["blind"]) - 1
        phase = age % (2 * self.span)
        decide = np.flatnonzero((age >= 0) & (phase == 0))
        if len(decide):
            self.frames = frames
            self.action[decide] = self.choose(decide, age[decide] // (2 * self.span))
        pads[age >= 0] = 0
        pads[age >= 0, 0] = STICK["center"]
        active = np.flatnonzero((age >= 0) & (phase < self.span) & (self.action > 0))
        pads[active, np.asarray(self.cols)[self.action[active]]] = 1
        return pads
