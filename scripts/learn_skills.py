"""Learn visual returns from independently approved own-play attempts."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from couch import adapter
from couch.brain.skills import SkillNet, observe
from scripts.landmark_teacher import response


def read(path):
    return json.loads(Path(path).read_text())


def write(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2) + "\n")


def approved(interactions, extension=None):
    """Import the agent's existing teacher-judged experiments, excluding test games."""
    archive = read(interactions / "config.json")
    source = Path(archive["practice"] or interactions)
    triggers = response(source / "mechanics")["targets"]
    goals = []
    for k, (name, record) in enumerate(archive["tasks"].items()):
        trials = []
        for group, batch in record["attempts"].items():
            folder = source / {"reach": f"reach{k}", "fan": f"fan{k}_1"}[group]
            for i in batch["wins"]:
                votes = (response(folder / phase / str(i)) for phase in ("effects", "confirm"))
                if not all(vote.get("achieved") is True for vote in votes):
                    raise ValueError(f"missing confirmation for {folder}, attempt {i}")
                trials.append(dict(path=str(folder), index=i))
        if trials:
            goals.append(dict(task=name, effect=triggers[k]["effect"], trials=trials))
    if extension:
        plan = read(extension / "config.json")
        folder = Path(plan["practice"] or extension) / str(len(plan["selected"])-2)
        if not plan["fitted"] or response(folder / "follow").get("achieved") is not True:
            raise ValueError("no confirmed extension")
        trial = dict(path=str(folder), index=plan["selected"][-2]["index"])
        goals.append(dict(task=plan["goal"]["task"], effect=plan["goal"]["effect"], trials=[trial]))
    return dict(game=archive["game"], opener=archive["opener"], goals=goals)


def representative(trials):
    """Pick a demonstrated joint action path instead of averaging incompatible choices."""
    if len(trials) == 1:
        return trials[0]
    pads = [np.load(Path(t["path"]) / "plans.npy", mmap_mode="r")[:, t["index"]] for t in trials]
    n = min(map(len, pads))
    a = np.stack([x[:n] for x in pads])
    cost = np.array([(a != x).any(-1).sum() for x in a])
    return trials[cost.argmin()]


def arrival_labels(views, span):
    # Include the entire final still image if it lasts longer than the settling window.
    same = (views == views[-1]).all(1)
    suffix = same.flip(0).int().cumprod(0).flip(0).bool()
    return suffix | (torch.arange(len(views)) >= len(views)-span)


def training_data(info, opener, stride):
    buttons = adapter.game(info["game"]).BUTTONS
    cols = [0, *(1 + buttons.index(b) for b in opener["buttons"])]
    span = opener["access"]["span"]
    records = {}
    examples = []
    for k, goal in enumerate(info["goals"]):
        name = goal["task"]
        if name in records:
            raise ValueError(f"duplicate goal {name}")
        trial = representative(goal["trials"])
        records[name] = trial
        folder, i = Path(trial["path"]), trial["index"]
        frames = np.load(folder / "rgb.npy", mmap_mode="r")[:, i]
        pads = np.load(folder / "plans.npy", mmap_mode="r")[:, i]
        if len(frames) != len(pads) or len(pads) <= span:
            raise ValueError(f"incomplete trial in {folder}")
        x = observe(frames, 1 if trial.get("subsampled") else stride)
        y = torch.tensor(pads[span:][:, cols])
        tasks = torch.full((len(y),), k, dtype=torch.long)
        examples.append((x[span:], x[span-1:-1], y, tasks, arrival_labels(x[span:], span)))
    if not examples:
        raise ValueError("no confirmed outcomes")
    targets = torch.stack([obs[-1] for obs, *_ in examples])
    return [torch.cat(part) for part in zip(*examples, strict=True)], targets, records


def fit(info, out, *, seed, steps, stride=8):
    if steps < 1 or stride < 1:
        raise ValueError("steps and stride must be positive")
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed)
    opener = torch.load(info["opener"], map_location="cpu", weights_only=True)
    data, targets, goals = training_data(info, opener, stride)
    x, previous, pads, tasks, ends = data
    commands, labels = torch.unique(pads, return_inverse=True, dim=0)
    shape = x.size(1), len(commands)
    net = SkillNet(*shape)
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3)
    weights = torch.ones(len(labels)) / tasks.bincount()[tasks].float()
    weights /= weights.mean()
    for _iteration in range(1, steps+1):
        logits, done = net(x, previous, targets, tasks)
        policy = F.cross_entropy(logits, labels, reduction="none")
        arrival = F.binary_cross_entropy_with_logits(done, ends.float(), reduction="none")
        loss = ((policy+arrival) * weights).mean()
        if (logits.argmax(1) == labels).all() and ((done > 0) == ends).all() and loss.item() < .01:
            break
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        embeddings = net.view(targets)
        logits, done = net(x, previous, embeddings[tasks])
        errors = torch.bincount(tasks[logits.argmax(1) != labels], minlength=len(goals)).tolist()
        arrival_errors = torch.bincount(tasks[(done > 0) != ends], minlength=len(goals)).tolist()
    skills = dict(shape=shape, weights=net.state_dict(), embeddings=embeddings, goals=list(goals),
                  commands=commands, stride=stride)
    payload = {k: opener[k] for k in ("access", "size", "buttons")}
    torch.save(payload | {"skills": skills}, out / "latest.pt")
    report = dict(seed=seed, steps=steps, stride=stride, iteration=_iteration, examples=goals,
                  command_errors=errors, arrival_errors=arrival_errors)
    write(out / "practice.json", info)
    write(out / "config.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--practice", type=Path, help="JSON index of approved practice")
    g.add_argument("--interactions", type=Path, help="training output of scripts.learn_landmarks")
    parser.add_argument("--extension", type=Path, help="verified output of scripts.explore_landmarks")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    opt = parser.parse_args()
    if opt.practice and opt.extension:
        parser.error("--extension applies only to --interactions")
    data = read(opt.practice) if opt.practice else approved(opt.interactions, opt.extension)
    print(fit(data, opt.out, seed=opt.seed, steps=opt.steps))
