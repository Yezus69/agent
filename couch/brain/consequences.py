"""Learn what interventions produce, then infer their local meaning from experience."""

import numpy as np
import torch
from torch import nn


class Observer(nn.Module):
    def __init__(self, outcomes):
        super().__init__()
        self.encode = nn.Sequential(
            nn.Conv2d(3, 24, 5, 3, 2),
            nn.SiLU(),
            nn.Conv2d(24, 48, 3, 2, 1),
            nn.SiLU(),
            nn.Conv2d(48, 64, 3, 2, 1),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((3, 4)),
            nn.Flatten(),
            nn.Linear(64 * 12, 128),
            nn.SiLU(),
            nn.Linear(128, outcomes),
        )

    def forward(self, frames):
        return self.encode(frames.permute(0, 3, 1, 2).float() / 127.5 - 1)


def learn_effects(labels, actions, outcomes, choices):
    """Estimate next observations under randomized controls. Never join different lives."""
    if labels.shape != actions.shape or labels.ndim != 2:
        raise ValueError("aligned episode by intervention arrays required")
    repeat = np.zeros_like(actions)
    repeat[:, 1:] = actions[:, 1:] == actions[:, :-1]
    count = np.zeros((outcomes, 2, choices, outcomes), dtype=np.float64)
    np.add.at(count, (labels[:, :-1], repeat[:, :-1], actions[:, :-1], labels[:, 1:]), 1)
    # One observation of prior mass, pooled over controls in the same situation.
    pooled = count.sum((1, 2), keepdims=True) + 1 / outcomes
    count += pooled / pooled.sum(-1, keepdims=True)
    return count / count.sum(-1, keepdims=True)


class Binding:
    """One posterior per unfamiliar actuator. Evidence stays local to one body."""

    def __init__(self, effects, interchangeable, n):
        self.effects = np.asarray(effects)
        self.keys = np.asarray(interchangeable)
        self.logp = np.zeros((n, len(self.keys), len(self.keys)))
        self.previous = np.full(n, -1)
        self.before = self.predictions = None
        self.rows = np.arange(n)

    def observe(self, probabilities, *, update=True):
        if update and self.predictions is not None:
            # Likelihood of what we saw under each possible meaning of the last control.
            likelihood = np.einsum("nko,no->nk", self.predictions, probabilities)
            rows, slots = np.nonzero(self.previous[:, None] == self.keys)
            self.logp[rows, slots] += np.log(likelihood[rows])
        self.before = probabilities

    def forecast(self):
        # Test every action, distinguishing a repeated input from a new one.
        forecasts = np.einsum("no,ohak->nhak", self.before, self.effects)
        repeated = np.arange(self.effects.shape[2])[None, :] == self.previous[:, None]
        out = np.where(repeated[:, :, None], forecasts[:, 1], forecasts[:, 0])
        weights = np.exp(self.logp - self.logp.max(-1, keepdims=True))
        weights /= weights.sum(-1, keepdims=True)
        mixture = weights @ forecasts[:, :, self.keys, :].transpose(1, 0, 2, 3)
        out[:, self.keys, :] = np.where(repeated[:, self.keys, None], mixture[1], mixture[0])
        self.pending = forecasts[:, :, self.keys, :]
        return out

    def issued(self, choices):
        self.predictions = self.pending[self.rows, (choices == self.previous).astype(int)]
        self.previous = choices.copy()


class Player:
    def __init__(self, observer, effects, basis, interchangeable, seed, span, *, remember=True):
        self.observer = observer.eval()
        self.device = next(observer.parameters()).device
        self.effects = effects
        self.pads, self.prior = basis
        self.keys = interchangeable
        self.seed, self.span, self.remember = seed, span, remember

    def reset(self, n):
        self.memory = Binding(self.effects, self.keys, n)
        self.rng = np.random.default_rng(self.seed)
        self.left = 0

    @torch.inference_mode()
    def act(self, frames, request):
        if self.left == 0:
            x = torch.as_tensor(frames, device=self.device)
            p = self.observer(x).softmax(-1).cpu().numpy()
            self.memory.observe(p, update=self.remember)
            predictions = self.memory.forecast()
            # Draw plausible successes, retaining the exploration prior when none are predicted.
            goal_prob = np.einsum("nak,nk->na", predictions, request)
            candidates = self.rng.random(goal_prob.shape) < goal_prob
            weight = self.prior * np.where(candidates.any(1, keepdims=True), candidates, True)
            cdf = weight.cumsum(1)
            ids = (cdf < self.rng.random((len(frames), 1)) * cdf[:, -1:]).sum(1)
            self.memory.issued(ids)
            self.pad = self.pads[ids]
            self.left = self.span
        self.left -= 1
        return self.pad
