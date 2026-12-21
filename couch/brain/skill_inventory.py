"""Discover persistent effects of self-generated interventions, without storing motor sequences."""

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


def _features(before, after, device=None):
    x = torch.as_tensor(before, dtype=torch.float32, device=device)
    y = torch.as_tensor(after, dtype=torch.float32, device=x.device)
    if x.ndim != 2 or not x.numel() or y.ndim != 3 or y.shape[1] < 2 or y.shape[::2] != x.shape:
        raise ValueError("expected pre-action [N,D] and delayed post-action [N,H,D] observations with H >= 2")
    if not (x.isfinite().all() and y.isfinite().all()):
        raise ValueError("non-finite observation")
    delta = y - x[:, None]
    center = delta.mean(dim=1)
    # Distance of the entire post-action ball from the starting point. Returning to the start gives zero.
    radius = (delta - center[:, None]).norm(dim=-1).amax(dim=1)
    persistent = (center.norm(dim=-1) - radius).clamp_min(0)
    return x, F.normalize(center, dim=-1) * persistent[:, None]


def _nearest(x, centers):
    return torch.cdist(x, centers).argmin(dim=1)


def _codebook(x, size, anchor_null):
    """Farthest-first initialization and centroid updates. Only the effect codebook has a fixed origin."""
    centers = x.new_zeros((size, x.shape[1]))
    if not anchor_null:
        centers[0] = x.mean(0)
    distances = (x - centers[0]).square().sum(1)
    for j in range(1, size):
        centers[j] = x[distances.argmax()]
        distances = distances.minimum((x - centers[j]).square().sum(1))
    labels = _nearest(x, centers)
    for _ in range(32):
        n = torch.bincount(labels, minlength=size)
        centers = torch.zeros_like(centers).index_add_(0, labels, x) / n.clamp_min(1)[:, None]
        if anchor_null:
            centers[0].zero_()
        else:
            centers = centers[n > 0]
            size = len(centers)
        new = _nearest(x, centers)
        if torch.equal(new, labels):
            break
        labels = new
    return centers


def _counts(states, events, actions, shape):
    actions = torch.as_tensor(actions, device=states.device)
    if actions.dtype not in (torch.int32, torch.int64) or actions.shape != states.shape:
        raise ValueError("one integer action per observed intervention required")
    s, a, k = shape
    if (actions < 0).any() or (actions >= a).any():
        raise ValueError("unknown action")
    codes = (states * a + actions) * k + events
    return torch.bincount(codes, minlength=s * a * k).view(shape)


def _posterior(counts):
    """Shrink sparse actions toward the local rate. An untried action has zero estimated advantage."""
    pooled = counts.sum(1)
    prior = pooled.float() / pooled.sum(-1, keepdim=True).clamp_min(1)
    strength = torch.where(pooled.sum(1) > 0, (pooled > 0).sum(1), 1)[:, None, None]
    p = (counts + strength * prior[:, None]) / (counts.sum(-1, keepdim=True) + strength)
    return p, prior


def _brier(probabilities, counts):
    squared = probabilities.square().sum(-1, keepdim=True)
    return float(((squared - 2 * probabilities + 1) * counts).sum() / counts.sum())


class SkillInventory(nn.Module):
    """State-conditional effect hypotheses. A visible displacement alone does not imply control."""

    def __init__(self, contexts, centers, counts):
        super().__init__()
        self.register_buffer("contexts", contexts)
        self.register_buffer("centers", centers)
        self.register_buffer("counts", counts)

    @classmethod
    @torch.no_grad()
    def fit(cls, before, after, actions, *, n_actions, n_skills=16, n_contexts=None):
        """Pass aligned windows entirely inside one life per row. Split by episode before fitting."""
        n_contexts = n_skills if n_contexts is None else n_contexts
        if min(n_actions, n_skills, n_contexts) < 1:
            raise ValueError("positive vocabulary sizes required")
        x, delta = _features(before, after)
        contexts = _codebook(x, min(n_contexts, len(x)), False)
        centers = _codebook(delta, n_skills + 1, True)
        counts = _counts(
            _nearest(x, contexts), _nearest(delta, centers), actions, (len(contexts), n_actions, len(centers))
        )
        return cls(contexts, centers, counts)

    @property
    def events(self):
        return self.counts.sum(0)

    @property
    def attempts(self):
        return self.events.sum(-1)

    @torch.no_grad()
    def assign(self, before, after):
        _, delta = _features(before, after, self.centers.device)
        return _nearest(delta, self.centers)

    @torch.no_grad()
    def evidence(self, before):
        """Return action forecasts [N,A,K+1], state prior [N,K+1], and local attempt counts [N,A]."""
        x = torch.as_tensor(before, device=self.contexts.device, dtype=self.contexts.dtype)
        if x.ndim != 2 or x.shape[1] != self.contexts.shape[1]:
            raise ValueError("expected [N,D] initiation observations")
        state = _nearest(x, self.contexts)
        forecasts, prior = _posterior(self.counts)
        return forecasts[state], prior[state], self.counts.sum(-1)[state]

    def predict(self, before):
        return self.evidence(before)[0]

    @torch.no_grad()
    def evaluate(self, before, after, actions):
        """Independent episodes only. Contrast held-out outcomes within initiation contexts with overlap."""
        x, delta = _features(before, after, self.contexts.device)
        test = _counts(_nearest(x, self.contexts), _nearest(delta, self.centers), actions, self.counts.shape)
        predicted, prior = _posterior(self.counts)
        action_only, _ = _posterior(self.events[None])
        # Select the preferred action for each context/effect using training data only.
        best, choice = predicted.max(1)
        attempts = test.sum(-1)
        tried = attempts.gather(1, choice)
        successes = test.gather(1, choice[:, None]).squeeze(1)
        other = attempts.sum(1, keepdim=True) - tried
        other_hits = test.sum(1) - successes
        overlap = (best > prior) & (other > 0) & (tried > 0)
        overlap[:, 0] = False
        baseline = other_hits * tried.float() / other.clamp_min(1)
        return dict(
            windows=len(x),
            effect_counts=test.sum((0, 1)).tolist(),
            brier=_brier(predicted, test),
            state_only_brier=_brier(prior[:, None], test),
            action_only_brier=_brier(action_only, test),
            preferred_attempts=(tried * overlap).sum(0).tolist(),
            preferred_hits=(successes * overlap).sum(0).tolist(),
            expected_hits_other_actions=(baseline * overlap).sum(0).tolist(),
        )

    def save(self, path):
        with Path(path).open("xb") as out:
            torch.save(self.state_dict(), out)

    @classmethod
    def load(cls, path, map_location="cpu"):
        return cls(**torch.load(path, map_location=map_location, weights_only=True))
