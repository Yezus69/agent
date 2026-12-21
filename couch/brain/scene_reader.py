"""Read visual context using the player’s own encoder and distilled weights."""

from dataclasses import dataclass
from itertools import groupby

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Hypothesis:
    context: str
    observed: str
    passive: str
    test: str

    @classmethod
    def parse(cls, answer):
        fields = {}
        for line in answer.splitlines():
            key, sep, text = line.strip().partition(":")
            if sep and key in ("SEE", "PASSIVE", "TEST", "MODE"):
                if key in fields:
                    return cls("uncertain", "", "", "")
                fields[key] = text.strip()
        mode = fields.get("MODE", "").lower()
        if mode not in ("scripted", "playable", "interface") or len(fields) != 4 or not all(fields.values()):
            mode = "uncertain"
        return cls(mode, fields.get("SEE", ""), fields.get("PASSIVE", ""), fields.get("TEST", ""))


def summarize(pads, neutral, buttons):
    """Include every issued pad up to, but never at or after, the last observation."""
    if pads.ndim != 2 or pads.shape[1] != len(buttons) + 1 or len(pads) == 0 or len(pads) % 3:
        raise ValueError("need three complete and equally spaced command intervals")

    def describe(pad):
        stick = "center" if pad[0] == neutral else f"position {pad[0]}"
        held = [name for name, pressed in zip(buttons, pad[1:], strict=True) if pressed]
        return "stick " + stick + ", " + ("+".join(held) or "no buttons")

    def interval(part):
        return " / ".join(f"{len(list(group))} ticks {name}" for name, group in groupby(map(describe, part)))

    return "; ".join(f"{i} to {i + 1}: " + interval(part) for i, part in enumerate(np.split(pads, 3), 1))


CONTEXTS = ("playable", "interface", "scripted")
CHANGES = ("travel", "view", "interface", "automatic", "still")


def features(encoder, clips):
    if clips.ndim != 5 or clips.shape[1] != 4 or clips.shape[-1] != 3 or clips.dtype != torch.uint8:
        raise ValueError("expected four successive RGB observations")
    pixels = clips.flatten(0, 1).permute(0, 3, 1, 2).float() / 127.5 - 1
    z = F.normalize(encoder(pixels).flatten(1), dim=-1).view(len(clips), 4, -1)
    delta = F.normalize(z.diff(dim=1), dim=-1)
    return z, F.normalize(torch.cat((z, delta), dim=1).flatten(1), dim=-1)


class SceneReader(nn.Module):
    """Only the two heads are new. The encoder is shared with the visual policy."""

    def __init__(self, encoder, width):
        super().__init__()
        self.encoder = encoder
        self.context = nn.Linear(width, len(CONTEXTS))
        self.change = nn.Linear(7 * width, len(CHANGES))

    @classmethod
    def from_weights(cls, encoder, path):
        state = torch.load(path, weights_only=True, map_location="cpu")
        stored = {k.removeprefix("encoder."): v for k, v in state.items() if k.startswith("encoder.")}
        current = encoder.state_dict()
        if stored.keys() != current.keys() or any(not torch.equal(v.cpu(), stored[k]) for k, v in current.items()):
            raise ValueError("context weights belong to a different visual encoder")
        with torch.random.fork_rng(devices=[]):
            reader = cls(encoder, state["context.weight"].shape[1])
        device = next(encoder.parameters()).device
        for name in ("context", "change"):
            head = getattr(reader, name)
            head.load_state_dict({k.removeprefix(name + "."): v for k, v in state.items() if k.startswith(name + ".")})
            head.to(device)
        return reader

    def forward(self, clips):
        frames, motion = features(self.encoder, clips)
        return self.context(frames), self.change(motion)

    @torch.inference_mode()
    def read(self, clips, histories):
        if len(clips) != len(histories):
            raise ValueError("one command history per clip")
        if not clips:
            return []
        x = torch.as_tensor(np.stack(clips), device=self.context.weight.device)
        modes, changes = self(x)
        results = []
        for row, change in zip(modes.argmax(-1).tolist(), changes.argmax(-1).tolist(), strict=True):
            # Mixed windows cannot credit an uninterrupted motor attempt. Motion is never a reward.
            context = CONTEXTS[row[-1]] if len(set(row)) == 1 else "uncertain"
            results.append(Hypothesis(context, CHANGES[change], "", ""))
        return results
