"""Plan over learned effects. No controller commands, destination IDs or paths enter a plan."""

from typing import NamedTuple

import torch
from torch import nn

from couch.brain.skill_inventory import SkillInventory


class Plan(NamedTuple):
    effect: torch.Tensor
    target: torch.Tensor
    scores: torch.Tensor
    reliability: torch.Tensor


class Attempts(NamedTuple):
    tried: torch.Tensor
    achieved: torch.Tensor


class CapabilityGraph(nn.Module):
    """A model of which capabilities become available after producing an effect.

    The executor owns how to produce it. A hypothesis is actionable only where the
    learner observed alternatives and the predicted effect beats the local base rate.
    """

    def __init__(self, inventory, transitions):
        super().__init__()
        self.inventory = inventory
        self.register_buffer("transitions", transitions)
        self.register_buffer("outcomes", transitions.sum(-1))
        self.register_buffer("destination", transitions.float() / transitions.sum(-1, keepdim=True).clamp_min(1))
        forecast, prior, support = inventory.evidence(inventory.contexts)
        gain = (forecast.max(1).values - prior).clamp_min(0)
        gain[:, 0] = 0
        gain[(support > 0).sum(1) < 2] = 0
        self.register_buffer("lift", gain)

    @property
    def contexts(self):
        return self.inventory.contexts

    def _states(self, x):
        return torch.cdist(x, self.contexts).argmin(-1)

    @classmethod
    @torch.no_grad()
    def fit(cls, inventory, before, after, actions):
        """Input rows are independent windows. Never connect adjacent rows of replay."""
        x = torch.as_tensor(before, dtype=torch.float32, device=inventory.contexts.device)
        y = torch.as_tensor(after, dtype=torch.float32, device=x.device)
        effect = inventory.assign(x, y)
        source = torch.cdist(x, inventory.contexts).argmin(-1)
        dest = torch.cdist(y.mean(1), inventory.contexts).argmin(-1)
        s, a, k = inventory.counts.shape
        commands = torch.as_tensor(actions, device=x.device)
        if commands.shape != source.shape or commands.dtype not in (torch.int32, torch.int64):
            raise ValueError("one intervention per window required")
        if (commands < 0).any() or (commands >= a).any():
            raise ValueError("invalid intervention")
        counts = torch.bincount((source * a + commands) * k + effect, minlength=s * a * k)
        if not torch.equal(counts.reshape(s, a, k), inventory.counts):
            raise ValueError("inventory and transition evidence must match")
        records = torch.bincount((source * k + effect) * s + dest, minlength=s * k * s)
        return cls(inventory, records.view(s, k, s))

    def new_memory(self, n):
        return Attempts(*(self.lift.new_zeros((n, *self.lift.shape)) for _ in range(2)))

    @torch.no_grad()
    def update(self, memory, before, effect, after):
        """Call only after the option has ended. Count failures even if the view changed."""
        state = self._states(before)
        observed = self.inventory.assign(before, after)
        if effect.shape != observed.shape or len(effect) != len(memory.tried):
            raise ValueError("each body needs its own decision and memory")
        if (effect < 0).any() or (effect >= self.lift.shape[1]).any():
            raise ValueError("unknown effect")
        live = torch.where(effect != 0)[0]
        ix = (live, state[live], effect[live])
        memory.tried[ix] += 1
        hit = observed == effect
        memory.achieved[ix] += hit[live].float()
        return hit & (effect != 0)

    @torch.no_grad()
    def plan(self, before, values, *, budget, memory=None):
        """Value a possible next observation by what it enables under the same request.

        values contains one utility per observed context, not a success signal.
        Zero means abstain if no supported option improves on stopping. Replan after
        the next actual observation. Do not turn imagined paths into a motor tape.
        """
        if budget < 1 or before.ndim != 2:
            raise ValueError("positive budget and batched observations required")
        n = len(before)
        v = torch.as_tensor(values, dtype=before.dtype, device=before.device)
        if v.ndim == 1:
            v = v.expand(n, -1)
        if v.shape != (n, len(self.contexts)) or not v.isfinite().all():
            raise ValueError("expected a finite value per context")
        state = self._states(before)
        row = torch.arange(n, device=state.device)
        rate = self.lift.expand(n, -1, -1)
        if memory is not None:
            if memory.tried.shape != rate.shape:
                raise ValueError("wrong memory shape")
            # One aggregate prior per new situation. New attempts only update their own body.
            rate = torch.where(rate > 0, (rate + memory.achieved) / (1 + memory.tried), 0.0)
        future = v
        for _ in range(budget):
            # Subtract before averaging so tied outcomes contribute exactly zero.
            advantage = future[:, None, :] - v[:, :, None]
            delta = rate * torch.einsum("sek,bsk->bse", self.destination, advantage)
            future = v + delta.amax(-1)
        scores = delta[row, state]
        effect = scores.argmax(1)
        target = before + self.inventory.centers[effect]
        return Plan(effect, target, scores, rate[row, state, effect])

    def save(self, path):
        with open(path, "xb") as out:
            torch.save(dict(inventory=self.inventory.state_dict(), transitions=self.transitions), out)

    @classmethod
    def load(cls, path, map_location="cpu"):
        data = torch.load(path, map_location=map_location, weights_only=True)
        return cls(SkillInventory(**data["inventory"]), data["transitions"])
