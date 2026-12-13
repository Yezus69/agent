"""Randomly assign model-preferred, delegated, context-blind or image-shifted choices in new games."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from couch.brain.action_effects import ActionEffects
from couch.brain.cawl_schema import design
from couch.brain.effect_vision import ObservationEncoder
from couch.brain.intervention_value import control_features, estimate, observation_features, relative_effect
from scripts.intervention_features import decision_history
from scripts.isolated_effects import isolate, parser

ARMS = ("conditional", "continue", "blind", "shifted")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def alternatives_by_arm(mean, effect, noise, confidence):
    """Each row is eligible or ineligible before assignment to any arm."""
    score = (mean + effect).mean(-1)
    uncertainty = noise.mean(-2).square().mean(-1).sqrt()
    low = score - score[:, :1] - confidence * uncertainty
    choice = low.argmax(1)
    correct, shifted = choice.chunk(2)
    blind = mean[:len(correct)].mean(-1).argmax(1)
    decisions = torch.stack((correct, torch.zeros_like(correct), blind, shifted), dim=1)
    decisions[correct == 0] = 0
    return decisions, low


def assign_alternatives(choices, n_actions, rng):
    """Two algorithms may select the same action, so sum their randomization mass."""
    group = rng.integers(choices.shape[1], size=len(choices))
    mu = np.zeros((len(choices), n_actions), np.float32)
    for j in range(choices.shape[1]):
        mu[np.arange(len(choices)), choices[:, j]] += 1 / choices.shape[1]
    return group, choices[np.arange(len(group)), group], mu


class PreferenceTrial:
    def __init__(self, args):
        self.args = args
        self.device = torch.device(args.critic_device)
        torch.cuda.set_device(self.device)
        critic = torch.load(args.value, weights_only=True, map_location=self.device)
        encoder, base, _, horizon = critic["signature"]
        if sha(args.encoder) != encoder or sha(args.checkpoint) != base or args.horizon != horizon:
            raise ValueError("a different initial player, horizon or predictor changes this experiment")
        self.model = critic["weights"]
        features = torch.load(args.encoder, weights_only=True, map_location="cpu")
        basis = torch.load(args.basis, weights_only=True, map_location="cpu")
        if sha(args.basis) != features["basis"] or args.history != features["shape"]["history"]:
            raise ValueError("visual basis or history changed")
        self.net = ActionEffects(**features["shape"])
        self.net.load_state_dict(features["weights"])
        self.net.to(self.device).eval()
        self.vision = ObservationEncoder(self.device, args.history, basis)
        from couch import adapter
        game = adapter.game(args.game)
        if features["buttons"] != tuple(game.BUTTONS):
            raise ValueError("incompatible controls")
        self.editable = game.ACTION_MASK & ~game.META_MASK
        # Independent pre-decision observations. Never allow outcomes of one trial to
        # affect the alternatives another trial receives.
        records = [decision_history(p.parent, args.history, features["basis"])
                   for p in sorted(args.calibration.glob("batch*/transitions.npz"))]
        self.other = [torch.as_tensor(np.concatenate([r[i] for r in records]), device=self.device) for i in (0, 1)]

    def reset(self, n, seed):
        self.rng, alternate = map(np.random.default_rng, np.random.SeedSequence([seed, 1]).spawn(2))
        self.source = alternate.integers(len(self.other[0]), size=n)
        self.arm = np.full(n, -1, np.int32)
        self.choices = np.full((n, len(ARMS)), -1, np.int32)
        self.lower = np.full((n, 2, design(1, self.editable, self.args.probability).shape[1]), np.nan, np.float32)

    @torch.inference_mode()
    def assign(self, rows, duration, options, images, history):
        n, h = images.shape[:2]
        patches, cls = self.vision.encode(images.reshape(-1, *images.shape[2:]))
        source = torch.as_tensor(self.source[rows], device=self.device)
        x, y = [torch.cat((value.unflatten(0, (n, h)), other[source]), 0)
                for value, other in zip((patches, cls), self.other, strict=True)]
        past = torch.as_tensor(history, device=self.device)
        vis = observation_features(self.net, x, y, past.repeat(2, 1, 1))
        base, edits = control_features(self.net, past, torch.as_tensor(options, device=self.device),
                                       torch.as_tensor(duration, device=self.device))
        base = base.repeat(2, 1)
        edits = edits.repeat(2, 1, 1)
        mu = torch.as_tensor(design(2*n, self.editable, self.args.probability), device=self.device)
        _, blind, gain = estimate(vis, base, edits, mu, self.model)
        uncertainty = relative_effect(vis, base, edits, self.model)
        choices, low = alternatives_by_arm(blind, gain, uncertainty, self.args.confidence)
        self.choices[rows] = choices.cpu().numpy()
        self.lower[rows] = low.unflatten(0, (2, n)).transpose(0, 1).cpu().numpy()
        group, actions, mu = assign_alternatives(self.choices[rows], options.shape[1], self.rng)
        self.arm[rows] = group
        return actions, mu

    def save(self, path):
        np.savez_compressed(path / "assignment.npz", group=self.arm, alternatives=self.choices,
                            lower=self.lower, other=self.source)
        print("eligible", int((self.choices[:, 0] > 0).sum()), "of", len(self.arm), flush=True)


if __name__ == "__main__":
    p = parser()
    p.add_argument("--encoder", type=Path, required=True)
    p.add_argument("--value", type=Path, required=True)
    p.add_argument("--basis", type=Path, required=True)
    p.add_argument("--calibration", type=Path, required=True)
    p.add_argument("--critic-device", required=True)
    p.add_argument("--confidence", type=float, default=1.645)
    args = p.parse_args()
    torch.set_num_threads(1)
    seeds = json.loads(args.seeds.read_text())
    if not seeds or len(set(seeds)) != len(seeds):
        p.error("independent launch groups required")
    trial = PreferenceTrial(args)
    for index, seed in enumerate(seeds):
        path = args.out / f"batch{index:04}"
        if (args.out / "pause").exists():
            break
        isolate(args, path, seed, trial)
