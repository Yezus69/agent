"""Propose persistent new situations from own play. A discovery never implies agency."""

import torch
from torch.nn import functional as F


def _norm(x):
    if x.ndim < 2 or not x.numel() or not x.isfinite().all():
        raise ValueError("finite visual features required")
    return F.normalize(x.float(), dim=-1)


def familiarity(frames, archive):
    if archive.ndim != 2 or archive.size(-1) != frames.size(-1):
        raise ValueError("expected a bank of prior observations")
    history = _norm(archive)
    obs = _norm(frames)
    return torch.cat([(part @ history.T).amax(-1) for part in obs.flatten(0, -2).split(256)]).reshape(obs.shape[:-1])


def discoveries(frames, archive):
    """Find where the distribution of reachable views changed at multiple time scales.

    Each row must be an uninterrupted observation sequence. An onset candidate
    separates two intervals within that row. It cannot be used as an action label.
    """
    if frames.ndim != 3 or frames.shape[1] < 4:
        raise ValueError("expected [episodes, time>=4, features]")
    x = _norm(frames)
    novel = 1 - familiarity(x, archive)
    sums = F.pad(torch.cat([x, novel[..., None]], -1).cumsum(1), (0, 0, 1, 0))
    scores = torch.zeros_like(novel)
    widths = torch.zeros_like(novel, dtype=torch.long)
    width = 2
    while 2 * width <= x.shape[1]:
        avg = (sums[:, width:] - sums[:, :-width]) / width
        diff = avg[:, width:] - avg[:, :-width]
        # Mean embedding distance times the gain in unfamiliarity. Short flashes
        # should not dominate sustained changes with similar visual contrast.
        score = diff[..., :-1].norm(dim=-1) * diff[..., -1].clamp_min(0) * width**0.5
        part = slice(width, x.shape[1] - width + 1)
        widths[:, part] = torch.where(score > scores[:, part], width, widths[:, part])
        scores[:, part] = torch.maximum(scores[:, part], score)
        width *= 2
    best = scores.argmax(1)
    row = torch.arange(len(best), device=x.device)
    return best, widths[row, best], scores[row, best]


def recognition(frames, witnesses, archive):
    """Positive only where a new view is closer to discovery evidence than to prior experience."""
    return familiarity(frames, witnesses) - familiarity(frames, archive)


def recurring_change(frames, archive):
    """Rank proposals by how much they explain later observations the archive could not.

    Do not select a destination by recognition on another arm. Both directions
    are cross-fitted within each discovery, against prior play alone.
    """
    onset, span, _ = discoveries(frames, archive)
    baseline = familiarity(frames, archive)
    confidence = torch.zeros_like(baseline[:, 0])
    for i in range(len(frames)):
        t, w = int(onset[i]), int(span[i])
        if not w:
            continue
        first, later = frames[i, t : t + w].chunk(2)
        estimate = torch.cat([familiarity(first, later), familiarity(later, first)])
        gain = estimate - baseline[i, t : t + w]
        # Evidence must persist in both directions.
        confidence[i] = torch.stack([g.mean() for g in gain.chunk(2)]).amin()
    return onset, span, confidence


class SituationMemory(torch.nn.Module):
    """Frozen visual evidence only. There are no actions, episode IDs or clocks at inference."""

    def __init__(self, archive, witnesses):
        super().__init__()
        self.register_buffer("archive", _norm(archive))
        self.register_buffer("witnesses", _norm(witnesses))

    @classmethod
    @torch.no_grad()
    def fit(cls, frames, archive):
        """Offer all self-confirming changes. Choosing a useful one belongs to the task planner."""
        onset, span, gain = recurring_change(frames, archive)
        for i in torch.where(gain > 0)[0].tolist():
            a, b = int(onset[i]), int(onset[i] + span[i])
            prior = torch.cat(
                [archive, frames[:i].flatten(0, 1), frames[i, :a], frames[i, b:], frames[i + 1 :].flatten(0, 1)]
            )
            yield cls(prior, frames[i, a:b])

    @torch.no_grad()
    def forward(self, frames):
        return recognition(frames, self.witnesses, self.archive)


def bracket_change(margins, available):
    """Bracket a visual boundary even if control was interrupted.

    A negative margin indicates an old situation, a positive margin a new one.
    Locate the split with the strongest evidence for that ordering. The gap
    can include a reset. Never assign a motor action or success to this pair.
    """
    if margins.ndim != 1 or available.shape != margins.shape or available.dtype != torch.bool:
        raise ValueError("expected one series and its observation availability mask")
    if not margins.isfinite().all():
        raise ValueError("non-finite boundary evidence")
    seen = torch.where(available)[0]
    if len(seen) < 2:
        return None
    prefix = margins[seen].double().cumsum(0)
    split = int(prefix.argmin())
    if prefix[split] >= 0 or prefix[-1] <= prefix[split]:
        return None
    return int(seen[split]), int(seen[split + 1])


@torch.no_grad()
def discover_predecessors(frames, archive, available):
    """Return observation hypotheses, keeping the gap out of the action-effect learner."""
    if available.shape != frames.shape[:2] or available.dtype != torch.bool:
        raise ValueError("one availability mask per episode required")
    onset, span, gain = recurring_change(frames, archive)
    for i in torch.where(gain > 0)[0].tolist():
        a, w = int(onset[i]), int(span[i])
        # Find the entrance using the disjoint later half as evidence of arrival.
        # Include one earlier interval so the raw proposal can start too late.
        start, stop = a - w, a + w // 2
        scores = recognition(frames[i, start:stop], frames[i, stop : a + w], archive)
        pair = bracket_change(scores, available[i, start:stop])
        if pair is not None:
            yield i, start + pair[0], start + pair[1]
