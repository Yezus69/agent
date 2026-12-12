"""Match contrasting outcomes in a player's own practice, without using exam footage."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from scripts.landmark_teacher import response


def match(plans, outcomes):
    """Minimize changed requests without reusing trials, preferring later forks on ties."""
    ticks, bodies, _ = plans.shape
    if len(outcomes) != bodies:
        raise ValueError("need one outcome per attempt")
    known = [(i, bool(x)) for i, x in enumerate(outcomes) if isinstance(x, (bool, np.bool_))]
    wins = np.array([i for i, x in known if x], dtype=int)
    losses = np.array([i for i, x in known if not x], dtype=int)
    count = min(len(wins), len(losses))
    if not ticks or not count:
        return
    changes = np.zeros((len(wins), len(losses)), dtype=np.int64)
    first = np.full_like(changes, ticks)
    for t, pad in enumerate(plans):
        diff = (pad[wins, None] != pad[None, losses]).any(-1)
        first[diff & (changes == 0)] = t
        changes += diff
    scale = ticks * count + 1
    cost = changes * scale - first
    # Identical controls with conflicting outcomes give no action contrast.
    cost[changes == 0] = scale * scale
    for i, j in zip(*linear_sum_assignment(cost), strict=True):
        if changes[i, j]:
            yield dict(t=int(first[i, j]), win=int(wins[i]), loss=int(losses[j]), n_changed=int(changes[i, j]))


def verdict(folder, index):
    def vote(phase):
        try:
            return response(folder / phase / str(index)).get("achieved")
        except (FileNotFoundError, ValueError, KeyError, IndexError, AttributeError):
            return None

    result = vote("effects")
    if result is False and vote("confirm") is not True:
        return False
    if result is True and vote("confirm") is True:
        return True
    return None


def mine(run):
    info = json.loads((run / "config.json").read_text())
    source = Path(info["practice"] or run)
    pairs = {}
    for k, (task, record) in enumerate(info["tasks"].items()):
        for family, batch in record["attempts"].items():
            folder = source / {"reach": f"reach{k}", "fan": f"fan{k}_1"}[family]
            plans = np.load(folder / "plans.npy", mmap_mode="r")
            labels = [verdict(folder, i) for i in range(batch["total"])]
            if [i for i, x in enumerate(labels) if x] != batch["wins"]:
                raise ValueError(f"recorded and verified outcomes disagree in {folder}")
            for pair in match(plans, labels):
                pairs.setdefault(task, []).append(dict(path=str(folder), **pair))
    return pairs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="output of scripts.learn_landmarks")
    parser.add_argument("out", type=Path, help="new JSON file indexing the recorded frames and requests")
    args = parser.parse_args()
    result = mine(args.run)
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print({task: len(rows) for task, rows in result.items()})
