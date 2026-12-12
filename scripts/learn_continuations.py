"""Teach several further outcomes in a shared policy while retaining the earlier player."""

import argparse
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F

from couch.adapter.base import STICK
from couch.brain.skills import SkillNet, observe
from scripts.learn_skills import arrival_labels, read, write
from scripts.skill_trials import Trial


class Visit(NamedTuple):
    views: torch.Tensor
    previous: torch.Tensor
    pads: torch.Tensor
    target: torch.Tensor
    parent: int
    done: torch.Tensor
    approach: torch.Tensor


def support_region(success, earlier):
    """Choose a cosine radius by separating successful starts from earlier views."""
    if not len(earlier) or not len(success):
        raise ValueError("need both successful and earlier views")
    axis = F.normalize(success.mean(0), dim=0)
    positive = 1 - success @ axis
    negative = 1 - earlier @ axis
    values = torch.cat((positive, negative)).unique(sorted=True)
    if len(values) < 2:
        raise ValueError("no visual separation at this switch")
    candidates = values[:-1] + (values[1:] - values[:-1]) / 2

    def rates(distances):
        return torch.searchsorted(distances.sort().values, candidates, right=True) / len(distances)

    advantage = rates(positive) - rates(negative)
    if advantage.max() <= 0:
        raise ValueError("no predictive support for this switch")
    return axis, candidates[advantage.argmax()]


@torch.no_grad()
def calibrate_entries(pack, visits):
    data = pack["skills"]
    net = SkillNet(*data["shape"])
    net.load_state_dict(data["weights"])
    net.eval()
    result = {}
    for key in sorted({v.parent for v in visits}):
        starts, background = [], []
        for v in visits:
            if v.parent != key or not len(v.approach):
                continue
            features = F.normalize(net.view(torch.cat((v.approach, v.views[:1]))))
            starts.append(features[-1:])
            background.append(features[:-1])
        if starts:
            result[key] = support_region(torch.cat(starts), torch.cat(background))
    return result


@torch.no_grad()
def examples(pack, trial, rows, *, until_arrival=False):
    """Recover the actual start of the learning interval from the parent's visual decision."""
    parent = pack["skills"]
    name = trial.meta["task"]
    if name in parent["goals"]:
        goal = parent["goals"].index(name)
    else:
        child = pack["after"]
        goal = child["ids"][child["names"].index(name)]
    events = trial.meta.get("root_arrived")
    if events is None:
        policy = SkillNet(*parent["shape"])
        policy.load_state_dict(parent["weights"])
        policy.eval()
    cols = [0, *(1 + trial.meta["buttons"].index(b) for b in pack["buttons"])]
    span = pack["access"]["span"]
    if trial.meta["stride"] != parent["stride"]:
        raise ValueError("observation stride changed")
    with np.load(trial.folder / "experience.npz") as data:
        frames, actions = data["frames"], data["actions"]
    result = []
    for j in rows:
        if not 0 <= j < len(trial.gate) or trial.gate[j] < span:
            raise ValueError("missing visual arrival")
        end = trial.gate[j] if until_arrival else trial.gate[j] + len(trial.frames) - 1
        if end >= len(frames):
            raise ValueError("incomplete experience")
        x = observe(frames[:end+1, j], 1)
        if events is None:
            key = parent["embeddings"][goal].expand(len(x)-span, -1)
            _, logits = policy(x[span:], x[span-1:-1], key)
            hits = torch.where(logits > 0)[0]
            start = span + int(hits[0]) if len(hits) else -1
        else:
            start = events[j]
        if not span <= start <= trial.gate[j]:
            raise ValueError("parent did not arrive before intervention")
        pads = torch.from_numpy(actions[start:end, j][:, cols].copy())
        stop = end
        if until_arrival:
            # At the stopping observation the exploratory intervention begins. Teach a
            # neutral terminal command and never include that next experiment.
            terminal = pads.new_zeros((1, len(cols)))
            terminal[0, 0] = STICK["center"]
            pads = torch.cat((pads, terminal))
            stop += 1
        if start >= end:
            raise ValueError("no movement after the parent event")
        views = x[start:stop]
        done = arrival_labels(views, 1 if until_arrival else span)
        result.append(Visit(views, x[start-1:stop-1], pads, x[end], goal, done, x[span:start]))
    return result


def fit(pack, groups, names, *, device, seed, steps, calibrate=False):
    """Give equal weight to each outcome, irrespective of the number of successful visits."""
    if not groups or not all(groups) or len(names) != len(groups) or steps < 1:
        raise ValueError("each outcome needs successful experience and a training budget")
    if len(set(names + pack["skills"]["goals"])) != len(names) + len(pack["skills"]["goals"]):
        raise ValueError("ambiguous goal names")
    if any(len({row.parent for row in group}) != 1 for group in groups):
        raise ValueError("one outcome cannot have different activation conditions")
    torch.manual_seed(seed)
    samples = [(i, row) for i, group in enumerate(groups) for row in group]
    obs, prev, pads, ends = [torch.cat([getattr(row, k) for _, row in samples])
                             for k in ("views", "previous", "pads", "done")]
    tasks = torch.cat([torch.full((len(row.views),), i, dtype=torch.long) for i, row in samples])
    goals = torch.stack([torch.stack([row.target for row in group]).mean(0) for group in groups])
    commands, labels = torch.unique(pads, dim=0, return_inverse=True)
    shape = (obs.shape[1], len(commands))
    net = SkillNet(*shape).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3)
    x, before = torch.stack([obs, prev]).to(device)
    targets = goals.to(device)
    y, arrived, ids = labels.to(device), ends.float().to(device), tasks.to(device)
    weight = 1 / tasks.bincount()[tasks].float()
    weight = (weight / weight.mean()).to(device)
    for step in range(steps):
        s, z = net(x, before, targets, ids)
        ce = F.cross_entropy(s, y, reduction="none")
        arrival = F.binary_cross_entropy_with_logits(z, arrived, reduction="none")
        loss = ((ce + arrival) * weight).mean()
        if step % 50 == 0 and loss.item() < .01 and (s.argmax(1) == y).all() and ((z > 0) == arrived).all():
            break
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    net.cpu().eval()
    child = dict(shape=shape, weights=net.state_dict(), commands=commands, names=names,
                 keys=net.view(goals).detach(), ids=[group[0].parent for group in groups])
    if calibrate:
        child["support"] = calibrate_entries(pack, [v for _, v in samples])
    elif "support" in pack.get("after", {}):
        child["support"] = pack["after"]["support"]
    return {k: pack[k] for k in pack if k != "approaches"} | {"after": child}


def train(checkpoint, sources, out, **kwargs):
    pack = torch.load(checkpoint, map_location="cpu", weights_only=True)
    groups, names = [], []
    for group in sources:
        visits = []
        for record in group:
            visits.extend(examples(pack, Trial(record["trial"]), record["ids"],
                                   until_arrival=record.get("until_arrival", False)))
        groups.append(visits)
        names.append(group[0]["criterion"]["task"])
    model = fit(pack, groups, names, **kwargs)
    out.mkdir(parents=True, exist_ok=False)
    write(out / "training.json", dict(parent=str(checkpoint), sources=sources, **kwargs))
    torch.save(model, out / "latest.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--source", action="append", type=Path, nargs="+", required=True,
                        help="one set of verified trials per goal, repeat for each goal")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, default=900)
    parser.add_argument("--calibrate", action="store_true")
    args = parser.parse_args()
    train(args.parent, [[read(f) for f in paths] for paths in args.source], args.out,
          device=args.device, seed=args.seed, steps=args.steps, calibrate=args.calibrate)
