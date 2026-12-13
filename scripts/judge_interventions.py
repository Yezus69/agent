"""Application of a prespecified, action-blind outcome detector to a randomized live comparison."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from couch.brain.cawl_schema import read_transitions, validate
from scripts.compare_interventions import ARMS, sha
from scripts.fit_interventions import labels


def arm_delta(active, control):
    """Newcombe confidence interval using independent Wilson score bounds."""
    def interval(sample, z=1.959964):
        n, p = len(sample), float(np.mean(sample))
        midpoint = (p + z*z/(2*n)) / (1+z*z/n)
        width = z * np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1+z*z/n)
        return p, midpoint-width, midpoint+width

    a, al, ah = interval(active)
    b, bl, bh = interval(control)
    return dict(difference=a-b, interval=[a-b-np.hypot(a-al, bh-b), a-b+np.hypot(ah-a, b-bl)])


def tally(arm, achieved, mask):
    groups = [achieved[mask & (arm == k)] for k in range(len(ARMS))]
    if any(not len(g) for g in groups):
        raise ValueError("missing randomized comparison")
    results = {}
    for k, group in enumerate(groups):
        info = dict(n=len(group), hits=int(group.sum()), rate=float(group.mean()))
        if k:
            info.update(arm_delta(groups[0], group))
        results[ARMS[k]] = info
    return results


def audit(folder, model, persistence, value_hash):
    config = json.loads((folder / "config.json").read_text())
    meta = json.loads((folder / "hits_meta.json").read_text())
    keys = model["keys"]
    if meta["bank_sha256"] != model["signature"][2] or sha(Path(config["value"])) != value_hash:
        raise ValueError("mismatched detector or intervention model")
    if (config["sha256"], config["horizon"]) != (model["signature"][1], model["signature"][3]):
        raise ValueError("different initial policy or intervention duration")
    data = read_transitions(folder)
    validate(data)
    body, tick = data["body"], data["tick"]
    if len(np.unique(body)) != len(body):
        raise ValueError("expected one independent decision per launch")
    with np.load(folder / "assignment.npz") as a:
        choices, group = a["alternatives"][body], a["group"][body]
        if not np.array_equal(choices[:, 0], a["lower"][body, 0].argmax(-1)):
            raise ValueError("assignment does not match proposal")
    if (group < 0).any() or (group >= len(ARMS)).any() or choices[:, 1].any():
        raise ValueError("invalid arm")
    assigned = choices[np.arange(len(group)), group]
    if not np.array_equal(assigned, data["action"]):
        raise ValueError("assignment not followed")
    expected = np.zeros_like(data["mu"])
    for row in choices.T:
        expected[np.arange(len(row)), row] += 1/len(ARMS)
    if not np.array_equal(expected, data["mu"]):
        raise ValueError("inconsistent randomization mass")
    hits = np.load(folder / "hits.npy")
    if not (len(hits) - tick == config["horizon"]+1).all():
        raise ValueError("incomplete follow-up")
    achieved = labels(hits, tick, body, persistence)
    primary = achieved[:, [meta["keys"].index(k) for k in keys]]
    return dict(arm=group, eligible=choices[:, 0] != 0, action=assigned, proposal=choices[:, 0],
                outcome=primary, all_events=achieved, body=body, seed=np.full(len(body), config["seed"]))


def report(folder, value, persistence):
    model = torch.load(value, map_location="cpu", weights_only=True)
    key = sha(value)
    paths = sorted(folder.glob("batch*/config.json"))
    batches = [audit(f.parent, model, persistence, key) for f in paths]
    cfg = json.loads(paths[0].read_text())
    schedule = json.loads(Path(cfg["seeds"]).read_text())
    if schedule != [int(batch["seed"][0]) for batch in batches] or len(set(schedule)) != len(schedule):
        raise ValueError("missing, reordered or repeated launch batch")
    all_data = {k: np.concatenate([b[k] for b in batches]) for k in batches[0]}
    arm, eligible = all_data["arm"], all_data["eligible"]
    n = sum(json.loads(f.read_text())["bodies"] for f in paths)
    result = dict(launched=n, assigned=len(arm), eligible=int(eligible.sum()),
                  proposed_changes=np.bincount(all_data["proposal"]).tolist(), goals={})
    for i, goal in enumerate(model["keys"]):
        y = all_data["outcome"][:, i]
        result["goals"][goal] = dict(eligible=tally(arm, y, eligible), all=tally(arm, y, np.ones_like(eligible)))
    return result, all_data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--value", type=Path, required=True)
    p.add_argument("--persistence", type=int, required=True)
    args = p.parse_args()
    result, data = report(args.folder, args.value, args.persistence)
    (args.folder / "evaluation.json").write_text(json.dumps(result, indent=2) + "\n")
    np.savez_compressed(args.folder / "decisions.npz", **data)
    print(json.dumps(result))
