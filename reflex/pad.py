"""A pad as the player knows it: a stick, some buttons, a view to turn. What each button is for it is told in words. How a game takes
all this is the affair of its adapter (games.py)."""
import numpy as np
import torch
import torch.nn.functional as F

STICKS, STAY = 25, 4.5  # rest, 16 directions pushed through, 8 pushed half way; idle hands leave the thumb where it is


class Pad:
    def __init__(self, buttons, views=(0, 1, 2), turn=-3.5):
        """buttons: {its place among the 14 of the body: (what it is for, how willingly idle hands press it now and then)}; views: which of the
        body's ways to turn the view this pad has, the first is none"""
        self.places, self.meant, self.views = list(buttons), {k: words for k, (words, _) in buttons.items()}, list(views)
        self.sizes = [STICKS] + [2] * len(buttons) + [len(views)]
        # Hands without a reason. Practice begins here and is drawn back here, not to trembling, wherever it has no reason to do anything else.
        self.idle = [0.0] * STICKS + [x for _, often in buttons.values() for x in (0.0, often)] + [0.0] + [turn] * (len(views) - 1)
        self.steps = np.cumprod([1] + self.sizes[:-1])

    def pack(self, act):
        """Choices [n, parts] -> one number each"""
        return (act * self.steps).sum(-1).astype(np.uint32)

    def unpack(self, code):
        return np.asarray(code).astype(np.int64)[..., None] // self.steps % self.sizes

    def split(self, x):
        return x.split(self.sizes, -1)

    def draw(self, logits):
        return torch.stack([(p - torch.empty_like(p).exponential_().log()).argmax(-1) for p in self.split(logits.float())], -1)

    def weigh(self, logits, act, last):
        """-> log probability of the pad, entropy of each part [n, parts], and how much of what idle hands try now and then is no longer tried"""
        logits = logits.float()
        idle = logits.new_tensor(self.idle).expand_as(logits).clone()
        idle[:, :STICKS] += STAY * F.one_hot(last[:, 0], STICKS)
        logp, far, spread = 0, [], []
        for k, (p, q) in enumerate(zip(self.split(logits), self.split(idle))):
            lp, lq = p.log_softmax(-1), q.log_softmax(-1)
            logp = logp + lp.gather(-1, act[:, k:k + 1]).squeeze(-1)
            far.append((lq.exp() * (lq - lp)).sum(-1))
            spread.append(-(lp.exp() * lp).sum(-1))
        return logp, torch.stack(far, -1), torch.stack(spread, -1)
