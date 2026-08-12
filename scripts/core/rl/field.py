"""The bridge's dense half: a reasoner's referent, distilled into pixels.

THE ROAD HERE, because the negative results are the design.

  1. The reasoner names what to head for, correctly, from the agent's
     own frames ("the castle entrance", 6/6 recognition of the game).
     But a frame's telemetry position is where the agent STOOD while
     looking at the thing. In a run where the agent has never been near
     it, every bound frame nominates a place already reached. A point
     target cannot be recovered from binding alone.

  2. So try a field: regress the reasoner's per-frame score onto the
     abstract position and follow the gradient. Measured: R^2 0.014,
     permutation p 0.03-1.00 across question forms. The score is
     POSE-DOMINATED -- two frames from one spot, camera swung around,
     score 0.26 and 0.00. Position -> score is not a function, because
     camera angle is not in the adapter's state.

  3. So marginalise pose out by averaging within cells of the abstract
     state. Measured across cell sizes 300-1200: R^2 climbs (0.07 ->
     0.74) purely as cells drop toward the parameter count, and the
     permutation null is never beaten (p 0.087-0.87). No spatial
     structure survives. The averaging destroys the signal it was meant
     to clean.

  4. The signal was never spatial. Per frame it is strong and real:
     with a referent big enough to see from a distance, 220/400 frames
     score nonzero with a histogram spread across 0-6 out of 10, and
     the top and bottom frames are exactly right by eye. Pose
     dependence is not noise to be removed -- it is the steering signal.
     A frame where the referent is large and centred means the agent is
     FACING it and CLOSE to it, which is precisely what we want to pay
     for, and it agrees with the one steering channel that ever passed
     live here (a servo on a visible referent, .683 vs .317).

So: keep the per-frame score and distil it. The reasoner labels frames
from the agent's own stream, offline, at its leisure; a small
convolutional regressor learns pixels -> score; the regressor is a
POTENTIAL evaluated at decision rate, in microseconds, on the same
pixels the policy sees. Potential-based, so turning the camera back and
forth telescopes to zero and cannot be farmed.

That is the whole bridge: game knowledge enters as a referent the
reasoner named for itself, and leaves as a dense scalar the policy can
chase in real time. Nothing in this file knows what game it is in, what
the referent is, or that either exists.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PROMINENCE_TEMPLATE = (
    "How much of this image is taken up by {statement}? Answer with a "
    "single number from 0 (not visible at all) to 10 (fills the view). "
    "Answer with only the number."
)

# The referent is elicited, never written down here. The template asks
# only for something big enough to steer by -- a property of usable
# referents in any game, not a fact about any one of them.
REFERENT_TEMPLATE = (
    "The attached {n} images are places a player has actually stood in "
    "one video game. The player has been wandering this area without "
    "making progress. If you recognise the game, name it. Then, from "
    "your own knowledge of that game, name the LARGE landmark the "
    "player should head toward to advance beyond this area -- something "
    "big enough to be seen and recognised from across the area, so it "
    "can be walked toward from far away. Then name the specific thing "
    "on or at that landmark the player must actually reach. Reply as:\n"
    "GAME: <name or unknown>\n"
    "LANDMARK: <the large thing to walk toward>\n"
    "TARGET: <the specific thing to reach on or at it>"
)

_NUMBER = re.compile(r"\b(10|\d)\b")


def parse_prominence(reply: str) -> float:
    match = _NUMBER.search(reply)
    return float(match.group(1)) / 10.0 if match else 0.0


# ---------------------------------------------------------------------
# Label diagnostics. Reported with every referent, always: a referent
# whose labels have no spread cannot steer anything, however correct
# the words are. That is the selection rule, and it needs no game
# knowledge -- "the castle entrance" is the RIGHT answer and a USELESS
# referent, because a door is a few pixels from anywhere the agent has
# stood (mean 0.042, everything 0 or 1 out of 10).
# ---------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class LabelStats:
    n: int
    mean: float
    std: float
    nonzero: float
    span: float
    entropy: float

    @property
    def usable(self) -> bool:
        """Enough spread to be a gradient rather than a constant."""

        return self.n >= 32 and self.std >= 0.06 and self.nonzero >= 0.15

    def meta(self) -> dict:
        return {"n": self.n, "mean": round(self.mean, 4),
                "std": round(self.std, 4), "nonzero": round(self.nonzero, 4),
                "span": round(self.span, 4), "entropy": round(self.entropy, 4),
                "usable": self.usable}


def label_stats(scores) -> LabelStats:
    scores = np.asarray(scores, dtype=np.float64)
    if scores.size == 0:
        return LabelStats(0, 0.0, 0.0, 0.0, 0.0, 0.0)
    histogram = np.bincount(np.clip((scores * 10).astype(int), 0, 10),
                            minlength=11).astype(np.float64)
    probabilities = histogram / histogram.sum()
    nonzero_bins = probabilities[probabilities > 0]
    return LabelStats(
        n=int(scores.size), mean=float(scores.mean()),
        std=float(scores.std()), nonzero=float((scores > 0).mean()),
        span=float(scores.max() - scores.min()),
        entropy=float(-(nonzero_bins * np.log(nonzero_bins)).sum()))


# ---------------------------------------------------------------------
# The distilled potential
# ---------------------------------------------------------------------

def build_model(size: int, depth: int = 16):
    """A deliberately small regressor: pixels -> scalar in [0, 1].

    It runs once per environment per decision forever, so it is sized
    to disappear next to the world model rather than to win anything.
    """

    import torch.nn as nn

    layers: list = []
    channels = 3
    resolution = size
    while resolution > 6:
        out_channels = depth * min(4, max(1, channels // depth * 2)) \
            if channels > 3 else depth
        layers += [nn.Conv2d(channels, out_channels, 4, stride=2, padding=1),
                   nn.GroupNorm(1, out_channels), nn.SiLU()]
        channels = out_channels
        resolution //= 2
    layers += [nn.AdaptiveAvgPool2d(1), nn.Flatten(),
               nn.Linear(channels, 64), nn.SiLU(), nn.Linear(64, 1)]
    return nn.Sequential(*layers)


class ProminencePotential:
    """pixels -> the reasoner's score for its own referent, at 10 Hz.

    Trained offline on frames the agent produced and the reasoner
    labelled; used online as a potential. The policy never sees it; it
    only shapes the reward, so no observation boundary is crossed
    either way (and, being a pure function of pixels, it would be a
    legal policy input too if a later milestone wants one).
    """

    def __init__(self, model, size: int, device: str = "cpu",
                 statement: str = "", stats: dict | None = None) -> None:
        self.model = model
        self.size = int(size)
        self.device = device
        self.statement = statement
        self.stats = stats or {}
        self.calls = 0

    def __call__(self, frames) -> np.ndarray:
        """A batch of uint8 [H, W, 3] observations -> [n] scores."""

        import torch

        if not len(frames):
            return np.zeros(0, dtype=np.float32)
        batch = np.stack([np.asarray(f, dtype=np.uint8) for f in frames])
        tensor = torch.from_numpy(batch).to(self.device).float().div_(255.0)
        tensor = tensor.permute(0, 3, 1, 2)
        with torch.no_grad():
            out = self.model(tensor).squeeze(-1).clamp(0.0, 1.0)
        self.calls += len(frames)
        return out.float().cpu().numpy()

    # -- persistence -------------------------------------------------
    def save(self, path: Path) -> Path:
        import torch

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": self.model.state_dict(), "size": self.size,
                    "statement": self.statement, "stats": self.stats}, path)
        return path

    @classmethod
    def load(cls, path: Path, device: str = "cpu") \
            -> "ProminencePotential | None":
        import torch

        path = Path(path)
        if not path.exists():
            return None
        blob = torch.load(path, map_location=device, weights_only=False)
        model = build_model(int(blob["size"]))
        model.load_state_dict(blob["state_dict"])
        model.to(device).eval()
        return cls(model, int(blob["size"]), device,
                   str(blob.get("statement", "")), dict(blob.get("stats", {})))


def train_potential(images: np.ndarray, targets: np.ndarray, size: int,
                    device: str = "cpu", steps: int = 600,
                    batch_size: int = 64, lr: float = 1e-3,
                    holdout: float = 0.15, seed: int = 0,
                    statement: str = "", log=None) -> tuple:
    """Fit the regressor. Returns (potential, report).

    The report carries a HELD-OUT correlation, because a distilled
    reward that has only memorised its training frames is a reward that
    says nothing about the frames the agent is about to produce.
    """

    import torch
    import torch.nn as nn

    log = log or (lambda message: None)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(images))
    cut = max(8, int(len(order) * holdout))
    test_index, train_index = order[:cut], order[cut:]

    model = build_model(size).to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    def batch_of(index):
        pixels = torch.from_numpy(images[index]).to(device).float().div_(255.0)
        return (pixels.permute(0, 3, 1, 2),
                torch.from_numpy(targets[index]).to(device).float())

    model.train()
    history = []
    for step in range(int(steps)):
        picks = rng.choice(train_index, size=min(batch_size, len(train_index)),
                           replace=False)
        pixels, target = batch_of(picks)
        loss = loss_fn(model(pixels).squeeze(-1), target)
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        optimiser.step()
        if step % 100 == 0:
            history.append(round(float(loss.detach()), 5))
            log(f"  step {step:4d} train mse {float(loss.detach()):.5f}")

    model.eval()
    with torch.no_grad():
        pixels, target = batch_of(test_index)
        predicted = model(pixels).squeeze(-1).clamp(0.0, 1.0)
        test_mse = float(((predicted - target) ** 2).mean())
        p = predicted.cpu().numpy()
        t = target.cpu().numpy()
    correlation = float(np.corrcoef(p, t)[0, 1]) if p.std() > 1e-9 \
        and t.std() > 1e-9 else 0.0
    # The null a distilled reward has to beat: predicting the mean.
    baseline_mse = float(((t.mean() - t) ** 2).mean())
    report = {
        "n_train": int(len(train_index)), "n_test": int(len(test_index)),
        "test_mse": round(test_mse, 5),
        "baseline_mse": round(baseline_mse, 5),
        "skill": round(1.0 - test_mse / max(baseline_mse, 1e-9), 4),
        "test_pearson": round(correlation, 4),
        "pred_std": round(float(p.std()), 4),
        "label_std": round(float(t.std()), 4),
        "train_mse_history": history,
    }
    potential = ProminencePotential(model, size, device, statement, report)
    return potential, report


__all__ = [
    "LabelStats",
    "PROMINENCE_TEMPLATE",
    "REFERENT_TEMPLATE",
    "ProminencePotential",
    "build_model",
    "label_stats",
    "parse_prominence",
    "train_potential",
]
