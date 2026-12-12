"""Learn alternate approaches from control experiments without more teacher queries."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize

from couch import adapter
from couch.adapter.base import stick_dir
from couch.brain.rehearsal import decode
from couch.perception.encoder import Eyes
from scripts.learn_landmarks import collect, directions, encode, idle, relative, response, verified


def motion_model(radial):
    # A shared local linearization of how stick inputs change object-relative
    # position. The intercept cancels when comparing two candidate movements.
    relative_xyz = relative(np.load(radial/"points.npy"), np.load(radial/"geometry.npz"))
    changes = (relative_xyz[:, 0]-relative_xyz[:, 1])[..., [0, 2]]
    measured = np.nanmedian(changes, axis=1)
    rays = np.array([stick_dir(s)[:2] for s in directions()])
    valid = np.isfinite(measured).all(1)
    design = np.column_stack([rays, np.ones(len(rays))])
    if np.linalg.matrix_rank(design[valid]) < design.shape[1]:
        raise ValueError("insufficient independent motion observations")
    mapping = np.linalg.lstsq(design[valid], measured[valid], rcond=None)[0]
    return rays @ mapping[:2], mapping


def alternatives(base, steps, effect, count):
    """Propose the action most likely to undo a displacement at each horizon."""
    cells = directions()
    first = np.flatnonzero(cells == base[0, 0])
    if not len(first):
        return
    edges = np.flatnonzero((base != base[0]).any(1))
    end = edges[0] if len(edges) else len(base)
    delta = effect - effect[first[0]]
    for initial in np.argsort(np.linalg.norm(delta, axis=1))[1:count+1]:
        used = set()
        for duration in range(1, end-steps+1):
            residual = steps*delta[initial] + duration*delta
            best = np.linalg.norm(residual, axis=1).argmin()
            trial = base.copy()
            trial[:steps, 0] = cells[initial]
            trial[steps:steps+duration, 0] = cells[best]
            if trial.tobytes() not in used:
                yield trial
                used.add(trial.tobytes())


def endings(folder, span):
    rgb = np.load(folder/"rgb.npy", mmap_mode="r")
    return np.stack([rgb[-1-i*span] for i in range(3)], axis=1)


def outcomes(encoder, images):
    n = len(images)
    vectors = []
    for batch in torch.as_tensor(images).flatten(0, 1).split(encoder.encoder.static_in.size(0)):
        _, summary = encoder(batch)
        vectors.append(normalize(summary.float()).cpu())
    return torch.cat(vectors).reshape(n, -1)


def prior(encoder, practice, span, extension=None):
    clips, labels = [], []
    for k, task in enumerate(response(practice/"q0")["goals"]):
        for folder in [practice/f"reach{k}", practice/f"fan{k}_1"]:
            if folder.exists():
                batch = endings(folder, span)
                clips.append(batch)
                labels.extend(task["task"] if verified(folder, i) else "" for i in range(len(batch)))
    if extension:
        record = json.loads((extension/"config.json").read_text())
        if not record["fitted"]:
            raise ValueError("no confirmed continuation")
        archive = Path(record["practice"] or extension)
        # The last selection verifies the preceding transition.
        i = len(record["selected"])-2
        index = record["selected"][i]["index"]
        clips.append(endings(archive/str(i), span)[index:index+1])
        labels.append(record["goal"]["task"])
    return outcomes(encoder, np.concatenate(clips)), np.asarray(labels)


def extend(head, examples, start, stride):
    keys = [head["projection"]]
    biases = [head["bias"]]
    weights = [head["readout"]]
    for video, actions in examples:
        # The exploratory disturbance was an experiment, not a desirable action.
        x, y = encode(video, actions, start, stride)
        keys.append(2*x.T)
        biases.append(-x.square().sum(1))
        weights.append(y)
    return dict(head, projection=torch.cat(keys, 1), bias=torch.cat(biases), readout=torch.cat(weights))


def run(args):
    ck = torch.load(args.opener, map_location="cpu", weights_only=True)
    buttons = adapter.game(args.game).BUTTONS
    cols = [0, *(buttons.index(s)+1 for s in ck["buttons"])]
    span = ck["access"]["span"]
    steps = span//2
    args.out.mkdir(parents=True, exist_ok=False)
    if args.nominal_motion:
        effect = np.array([stick_dir(s)[:2] for s in directions()])
        mapping = np.eye(2)
    else:
        effect, mapping = motion_model(args.practice/"radial")
    encoder = Eyes(args.device, batch_size=16)
    memories, labels = prior(encoder, args.practice, span, args.extension)
    report = dict(vars(args), mapping=mapping.tolist(), tasks={})
    rng = np.random.default_rng(args.seed)
    for k, (task, head) in enumerate(ck["goals"].items()):
        if args.extension and task != json.loads((args.extension/"config.json").read_text())["goal"]["task"]:
            continue
        original = decode(head["blind"]).numpy()
        base = idle(len(original), 1, buttons)[:, 0]
        base[:, cols] = original
        plans = list(alternatives(base, steps, effect, args.poses))
        if not plans:
            continue
        match = torch.as_tensor(labels == task)
        if not match.any() or match.all():
            raise ValueError("need both successful and failed interaction examples")
        groups = defaultdict(list)
        rows = []
        for j, batch in enumerate(np.array_split(plans, int(np.ceil(len(plans)/args.parallel)))):
            bank = np.concatenate([idle(span, len(batch), buttons), batch.swapaxes(0, 1)])
            folder = (args.reuse or args.out)/f"adapt{k}_{j}"
            if args.reuse:
                if not np.array_equal(np.load(folder/"plans.npy"), bank):
                    raise ValueError(f"proposals differ from {folder}")
            else:
                collect(args, folder, int(rng.integers(2**31)), bank)
            rgb = np.load(folder/"rgb.npy", mmap_mode="r")
            observed = outcomes(encoder, endings(folder, span))
            dist = torch.cdist(observed, memories)
            margin = dist[:, ~match].amin(1)-dist[:, match].amin(1)
            for i, score in enumerate(margin.tolist()):
                rows.append(dict(batch=j, index=i, score=score))
                if score > 0:
                    groups[int(bank[span, i, 0])].append((score, rgb[:, i], bank[:, i][:, cols]))
        examples = [max(group, key=lambda row: row[0])[1:] for group in groups.values()]
        ck["goals"][task] = extend(head, examples, span+steps, ck["stride"])
        report["tasks"][task] = dict(trials=rows, added=len(examples))
        print(task, len(examples), "new approaches from", len(plans), "experiments", flush=True)
    torch.save(ck, args.out/"latest.pt")
    (args.out/"config.json").write_text(json.dumps(report, indent=2, default=str)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--game", required=True)
    p.add_argument("--opener", type=Path, required=True, help="existing landmark checkpoint")
    p.add_argument("--practice", type=Path, required=True, help="its grounded training archive")
    p.add_argument("--extension", type=Path, help="practice a newly learned longer task in isolation")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--reuse", type=Path, help="re-evaluate previously executed proposals")
    p.add_argument("--gpus", type=int, nargs="+", default=[0])
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--budget", type=int, default=1800)
    p.add_argument("--parallel", type=int, default=48)
    p.add_argument("--poses", type=int, default=4)
    p.add_argument("--nominal-motion", action="store_true",
                   help="control experiment assuming displacement equals the requested direction")
    p.add_argument("--seed", type=int, required=True)
    run(p.parse_args())
