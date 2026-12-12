import torch

from couch.brain.options import OptionArm


class HoldArm(OptionArm):
    def reset(self, n):
        super().reset(n)
        self.remaining = torch.full_like(self.clock, self.value["readout"].shape[1])

    def select(self, decide, scores):
        # A new observation can shorten a correction, never renew it indefinitely.
        remaining = torch.minimum(self.remaining[decide], scores.argmax(-1))
        self.choice[decide] = (remaining > 0).long()
        self.remaining[decide] = remaining - 1

    def act(self, frames, first):
        self.remaining[torch.as_tensor(first, device=self.device, dtype=torch.bool)] = self.value["readout"].shape[1]
        pads = super().act(frames, first)
        self.clock.sub_((self.choice == 1).long())
        self.choice.fill_(-1)
        return pads


class TimedArm(HoldArm):
    fixed = True
