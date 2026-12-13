"""Read a learned screen indicator from recurring local color patterns."""

import torch


def tokens(frames):
    """One integer per overlapping 2x2 block. Small color changes share bins."""
    rgb = frames.int() >> 4
    code = (rgb[..., 0] + (rgb[..., 1] << 4) + (rgb[..., 2] << 8)).long()
    return code[:, :-1, :-1] + (code[:, :-1, 1:] << 12) + (code[:, 1:, :-1] << 24) + (code[:, 1:, 1:] << 36)


def strength(patches, marker):
    y, x = marker["coords"].T
    dy, dx = marker["offsets"].T
    matches = patches[:, dy[:, None]+y, dx[:, None]+x] == marker["signature"]
    return matches.float().mean(-1).max(-1)


def decode(curves, marker):
    high = curves >= marker["threshold"]
    states = marker["centers"]
    ids = (curves[..., None] - states).abs().argmin(-1)
    if marker["change"] in ("increase", "decrease"):
        # The final entry is the recurrent reference symbol.
        ids[high] = len(states)-1
        visible = torch.ones_like(high)
    else:
        visible = high if marker["change"] == "appears" else ~high
    return marker["order"][ids], visible


def changes(curves, marker):
    """For each adjacent pair, return a binary observed event, not a quantity of lost health."""
    value, visible = decode(curves, marker)
    difference = value[1:] - value[:-1]
    if marker["role"] in ("health", "life"):
        difference = -difference
    return (~visible[:-1] & visible[1:]) | (visible[:-1] & visible[1:] & (difference > 0))


class Indicators:
    def __init__(self, state, device):
        self.device = torch.device(device)
        self.size = tuple(state["size"])
        self.markers = [{k: v.to(device) if torch.is_tensor(v) else v for k, v in m.items()}
                        for m in state["markers"]]
        self.roles = tuple(m["role"] for m in self.markers)

    @torch.no_grad()
    def measure(self, frames):
        if frames.shape[-3:] != self.size:
            raise ValueError("indicator resolution changed")
        x = tokens(torch.as_tensor(frames, device=self.device))
        return torch.stack([strength(x, m).values for m in self.markers], -1)

    @torch.no_grad()
    def read(self, frames, first=None, batch=128):
        """Process observations in chronological order. Event t describes the change from t to t+1."""
        t, n = frames.shape[:2]
        flat = frames.reshape(t*n, *self.size)
        curves = torch.cat([self.measure(flat[k:k+batch]) for k in range(0, t*n, batch)]).view(t, n, -1)
        flags = torch.stack([changes(curves[..., j], m) for j, m in enumerate(self.markers)], -1)
        if first is not None:
            flags[torch.as_tensor(first[1:], device=self.device, dtype=torch.bool)] = False
        return curves.cpu().numpy(), flags.cpu().numpy()
