"""Blank power-ons with independent, hidden permutations of the physical button channels."""

import argparse
import fcntl
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from couch.adapter.base import CELLS
from couch.adapter.sm64_senses import ACTION_MASK
from couch.brain.consequences import Observer, Player
from scripts.blank_practice import collect
from scripts.learn_consequences import BASIS, SPAN

ARMS = ("adaptive", "no_memory", "black", "opposite", "random")
EXPLORE = 1200
WINDOW = 100
REQUESTS = 12


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_conditions(n):
    rng = np.random.default_rng(38721059)
    enabled = np.flatnonzero(ACTION_MASK) + 1
    order = np.tile(np.arange(len(ACTION_MASK) + 1), (n, 1))
    for row in order:
        row[enabled] = rng.permutation(enabled)
    first = rng.permutation(np.arange(n) % 2)
    goals = (first[:, None] + np.arange(REQUESTS)) % 2
    return order, goals


class Challenge:
    """The evaluator owns the layout and schedule. Neither enters the player's observation."""

    def __init__(self, player, arm, layout, targets):
        self.player, self.arm, self.layout, self.targets = player, arm, layout, targets

    def reset(self, n):
        self.player.reset(n)
        self.commands = []
        self.aims = []

    def act(self, rgb):
        t = len(self.commands)
        x = rgb[:, ::4, ::4]
        if self.arm == "black":
            x = np.zeros_like(x)
        request = np.zeros((len(x), self.player.effects.shape[0]))
        if t >= EXPLORE and self.arm != "random":
            k = self.targets[:, (t - EXPLORE) // WINDOW]
            if self.arm == "opposite":
                k = 1 - k
            request[np.arange(len(x)), k] = 1
        cmd = self.player.act(x, request)
        self.commands.append(cmd.copy())
        self.aims.append(request)
        return np.take_along_axis(cmd, self.layout, axis=1)


def run(path, seeds, arm):
    ckpt = torch.load(path / "brain.pt", map_location="cpu", weights_only=True)
    assert ckpt["span"] == SPAN and arm in ARMS
    model = Observer(len(ckpt["goals"]))
    model.load_state_dict(ckpt["observer"])
    player = Player(
        model, ckpt["effects"].numpy(), BASIS, np.arange(CELLS, len(BASIS[0])), 61521, SPAN, remember=arm != "no_memory"
    )
    challenge = Challenge(player, arm, *make_conditions(len(seeds)))
    dst = path / arm
    report = collect(dst, challenge, seeds, EXPLORE + REQUESTS * WINDOW)
    controls = np.stack(challenge.commands, axis=1)
    with np.load(dst / "actions.npz") as actions:
        assert np.array_equal(actions["plans"], np.take_along_axis(controls, challenge.layout[:, None, :], axis=2))
    with (dst / "trial.npz").open("xb") as f:
        np.savez_compressed(
            f,
            commands=controls,
            request=np.stack(challenge.aims, axis=1),
            goals=challenge.targets,
            layout=challenge.layout,
        )
    print(arm, report["verified"], report["policy_pads"], flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("reservation", type=Path)
    args = p.parse_args()
    root = args.root
    record = json.loads(args.reservation.read_text())
    if record["study"] != "blank-effect-20261220":
        raise ValueError("wrong practice allocation")
    seeds = np.array(record["groups"]["practice"]["raw"])
    files = [
        args.reservation,
        root / "brain.pt",
        root / "comparison.md",
        root / "protocol.md",
        root / "goals.json",
        Path(__file__),
        Path("scripts/blank_practice.py"),
        Path("scripts/learn_consequences.py"),
        Path("scripts/verify_practice.py"),
        Path("couch/adapter/sm64_senses.py"),
        Path("couch/brain/consequences.py"),
        Path("couch/brain/motor_probe.py"),
    ]
    signature = {str(k): digest(k) for k in files}
    torch.set_num_threads(1)
    with Path("runs/lab/autonomy/lease").open() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with (root / "comparison.lock.json").open("x") as out:
            json.dump(signature, out, indent=2)
        for arm in ARMS:
            if any(digest(k) != signature[str(k)] for k in files):
                raise RuntimeError("locked source changed")
            run(root, seeds, arm)


if __name__ == "__main__":
    main()
