"""Choose an experiment about an observed transition. No unverified edge enters the planner."""

from typing import NamedTuple

import torch
from torch.nn import functional as F


class Inquiry(NamedTuple):
    index: torch.Tensor
    scores: torch.Tensor


def information(success, failure):
    """Expected reduction in uncertainty about a binary outcome with a uniform prior."""
    a = success.float() + 1
    b = failure.float() + 1
    p = a / (a + b)
    entropy = -torch.special.xlogy(p, p) - torch.special.xlogy(1 - p, 1 - p)
    conditional = torch.digamma(a + b + 1) - p * torch.digamma(a + 1) - (1 - p) * torch.digamma(b + 1)
    return (entropy - conditional).clamp_min(0)


@torch.no_grad()
def choose_inquiry(values, pairs, reach, misses, success, failure):
    """Rank unresolved questions on a separate exploration turn.

    values [B,C] estimates utility from the current request. pairs [K,2] are
    *observed* precursor and result context indices. The remaining [B,K] inputs
    are probability of reaching the precursor, failed approaches, and counts
    of verified outcomes conditional on arrival. Never count interrupted or
    ambiguous observations as verified outcomes. Index -1 means abstain.
    """
    if values.ndim != 2 or pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.dtype != torch.long:
        raise ValueError("expected batched utilities and context pairs")
    shape = (len(values), len(pairs))
    if any(t.shape != shape or not torch.isfinite(t).all() or (t < 0).any() for t in (reach, misses, success, failure)):
        raise ValueError("invalid evidence per body and hypothesis")
    if (pairs < 0).any() or (pairs >= values.shape[1]).any() or not values.isfinite().all() or (reach > 1).any():
        raise ValueError("invalid context, request or reachability")
    if not len(pairs):
        return Inquiry(pairs.new_full((len(values),), -1), reach.clone())
    source, result = pairs.T
    # Expected positive difference from a uniformly drawn familiar alternative.
    advantage = F.relu(values[:, result, None] - values[:, None, :]).mean(-1)
    scores = advantage * reach * information(success, failure) / (1 + misses)
    scores[:, source == result] = 0
    best = scores.max(1).values
    tied = (scores == best[:, None]).sum(1) > 1
    return Inquiry(torch.where((best > 0) & ~tied, scores.argmax(1), -1), scores)
