"""Find a recurring return to an earlier context and compile its intervening actions."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from couch import adapter
from scripts.fit_options import compile_motor
from scripts.option_trials import change_point


def features(frames, device):
    return torch.as_tensor(np.ascontiguousarray(frames), device=device).float().flatten(-3) / 255


def energy(x, width):
    mean = x.unfold(-2, width, 1).mean(-1)
    power = x.square().sum(-1).unfold(-1, width, 1).sum(-1)
    return (power - width*mean.square().sum(-1)).clamp_min(0)


def similarity(x, y, width):
    """Distance along aligned diagonals, normalized by variation over time."""
    raw = x.square().sum(-1, keepdim=True) + y.square().sum(-1)[None] - 2*x@y.T
    n, m = raw.shape[-2:]
    n, m = n-width+1, m-width+1
    loss = raw[..., :n, :m].clone()
    for i in range(1, width):
        loss += raw[..., i:i+n, i:i+m]
    scale = energy(x, width).unsqueeze(-1) + energy(y, width)
    return 1-loss.clamp_min(0)/scale.clamp_min(torch.finfo(x.dtype).eps)


def matches(x, y, width):
    best, when = [], []
    for subset in x.split(2):
        v, t = similarity(subset, y, width).max(1)
        best.append(v)
        when.append(t)
    return torch.cat(best), torch.cat(when)


def mine(x, reference, width):
    error = (x-reference).abs().mean(-1).T.cpu().numpy()*255
    split = change_point(error)
    if split < width or len(reference)-split < 2*width:
        raise ValueError("need a longer recording around the divergence")
    prefix, tail = reference[:split], x[:, split:]
    sim, when = matches(tail, prefix, width)
    peak = sim.max(1).indices
    quality = sim.amax(1).clamp_min(0).square() * energy(prefix, width)[peak]
    i = int(quality.argmax())
    end = int(when[i, peak[i]]) + split + width-1
    dest = int(peak[i]) + width-1
    if end-split < 2*width or quality[i] <= 0:
        raise ValueError("no dynamic return to an earlier context")
    lead = x[i, split:end-width]
    sim, when = matches(tail, lead, width)
    # Synchronous copies can just reflect playing the same prefix.
    support = (sim.clamp_min(0) * (when != torch.arange(len(lead)-width+1, device=x.device))).mean(0)
    earlier = similarity(prefix, lead, width).amax(0).clamp_min(0)
    rank = support * (1-earlier)
    j = int(rank.argmax())
    if rank[j] <= 0:
        raise ValueError("no recurring lead-in outside the original prefix")
    trigger = j+split+width-1
    times = when[:, j]+split+width-1
    return dict(split=split, example=i, trigger=trigger, end=end, dest=dest), times, sim[:, j] > 0


def detector(x, times, width, negatives=None):
    # Positive examples are the aligned clips. Adjacent clips train timing precision.
    seq = torch.arange(len(x), device=x.device)[:, None]
    ticks = times[:, None] + torch.arange(1-width, 1, device=x.device)
    aligned = x[seq, ticks]
    key = aligned.mean(0)
    key -= key.mean(0)
    key /= key.norm().clamp_min(torch.finfo(x.dtype).eps)

    def score(v):
        centered = (v-v.mean(1, keepdim=True)).flatten(1)
        return torch.nn.functional.normalize(centered) @ key.flatten()

    pos = score(aligned)
    neg = torch.cat([score(x[seq, (ticks+dt).clamp(0, x.size(1)-1)]) for dt in (-1, 1)])
    if negatives is not None:
        for reference in negatives:
            neg = torch.cat([neg, score(reference.unfold(0, width, 1).transpose(1, 2))])
    if pos.min() <= neg.max():
        raise ValueError("the cue is ambiguous against adjacent frames")
    return key, (pos.min()+neg.max())/2


def refine(probes, out, inputs, names, rgb, info, width):
    """Test when to hand control back by comparing both sides of the return."""
    meta = json.loads(probes.with_name("config.json").read_text())
    game = adapter.game(meta["game"])
    i, a, b, dest = (info[k] for k in ("example", "trigger", "end", "dest"))
    radius = 2*width
    if dest < max(b-a, radius) or dest+radius > len(rgb):
        raise ValueError("insufficient context around the original arrival")
    pads = inputs[:, i]
    original = pads[a:b]
    previous = pads[dest-len(original):dest]
    changes = (original[1:] != original[:-1]) | (previous[1:] != previous[:-1])
    splits = np.r_[0, np.flatnonzero(changes.any(1))+1, len(original)]
    plans = np.stack([np.concatenate([pads[:a+k], previous[k:], pads[dest:dest+radius]]) for k in splits])
    seeds = [meta["seeds"][i]]*len(plans)
    sims = out/"sims"
    if meta["initial_save"]:
        game.copy_initial_save(Path(meta["initial_save"]), sims, len(plans))
    sy, sx = info["stride"]
    reference = rgb[dest-radius:dest+radius, i].astype(np.float32)
    observed = []
    for t, batch in enumerate(game.matched_play(sims, seeds, meta["gpus"], names, plans)):
        if t >= b-radius:
            observed.append(batch[:, ::sy, ::sx].copy())
    clips = np.stack(observed)
    error = np.abs(clips-reference[:, None]).mean((0, 2, 3, 4))
    best = int(error.argmin())
    np.savez(out/"verification.npz", clips=clips, plans=plans, reference=reference, seeds=seeds)
    info.update(splits=splits.tolist(), errors=error.tolist(), handoff=int(splits[best]))
    return plans[best, a:b]


def train(args):
    ck = torch.load(args.parent, weights_only=True, map_location="cpu")
    with np.load(args.probes) as z:
        inputs, rgb = z["pads"], z["rgb"]
        names = z["buttons"].tolist()
        stride = z["stride"].tolist()
    if rgb.ndim != 5 or rgb.dtype != np.uint8 or inputs.shape != (*rgb.shape[:2], len(names)+1):
        raise ValueError("expected time x starts of matched frames and input requests")
    if rgb.shape[1] < 2 or inputs.dtype != np.uint8 or len(names) != len(set(names)):
        raise ValueError("need multiple attempts with distinct button names and uint8 controls")
    if set(names) != set(ck["buttons"]) or not np.array_equal(inputs, np.broadcast_to(inputs[:, :1], inputs.shape)):
        raise ValueError("need repeats of the same movement on the parent controller")
    x = features(rgb, args.device).transpose(0, 1)
    ref = np.load(args.reference, mmap_mode="r")
    q = features(ref[:, ::stride[0], ::stride[1]], args.device)
    if x.shape[1:] != q.shape:
        raise ValueError("the reference must cover the same horizon and resolution")
    width = ck["clip_shape"][0]
    info, times, good = mine(x, q, width)
    # A successful ending can share a large transition with a failure.
    loss = (x[:, -width:]-q[-width:]).abs().mean((1, 2))
    ordered = loss.sort().values
    bound = ordered[ordered.diff().argmax()]
    good &= loss > bound
    if not good[info["example"]] or good.sum() < 2:
        raise ValueError("the return needs a failed example and a repeatable cue")
    start = detector(x[good], times[good], width, torch.cat([q[None], x[loss <= bound]]))
    dest = detector(x, torch.full_like(times, info["dest"]), width)
    args.out.mkdir(parents=True, exist_ok=False)
    info["stride"] = stride
    motion = inputs[info["trigger"]:info["end"], info["example"]]
    if args.verify:
        motion = refine(args.probes, args.out, inputs, names, rgb, info, width)
    motion = motion[:, [0, *(1+names.index(k) for k in ck["buttons"])]]
    temp = args.out/"skill"
    temp.mkdir()
    fit = argparse.Namespace(**(vars(args) | {"out": temp}))
    torch.manual_seed(args.seed)
    compile_motor(fit, [(ck["goal"], motion[None])], dict(fixed=torch.ones(1)), ck["buttons"], ck["clip_shape"])
    motor = torch.load(temp/"latest.pt", weights_only=True, map_location="cpu")["motor"]
    block = dict(keys=torch.stack([start[0], dest[0]]).cpu(), cut=torch.stack([start[1], dest[1]]).cpu(),
                 stride=stride, duration=len(motion), motor=motor,
                 typical_delay=int(times[good].median())-info["dest"])
    info.update(vars(args), times=times.tolist(), aligned=good.tolist(), cut=block["cut"].tolist())
    (args.out/"config.json").write_text(json.dumps(info, default=str, indent=2)+"\n")
    torch.save(ck | {"reentry": block}, args.out/"latest.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parent", type=Path, required=True)
    p.add_argument("--probes", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--verify", action="store_true", help="try earlier handoffs on fresh matched starts")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--batch", type=int, default=512)
    train(p.parse_args())
