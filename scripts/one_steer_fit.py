import argparse
import json
import sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch.agent.one import CHUNK, STICK, Net, fit_state, npz_memmap


@lru_cache(32)
def source_dump(path):
    with np.load(path) as z:
        keys = set(z.files)
    return {k: npz_memmap(path, k) for k in ("fresh", "pad", "lid", "lit", "first", "exec_ok", "h", "e") if k in keys}


def recordings(paths):
    files = set()
    for path in paths:
        if path.is_file():
            files.add(path)
        elif (path / "cand").is_dir():
            files.update((path / "cand").glob("*.pt"))
        elif (path / "dump").is_dir():
            files.update((path / "dump").glob("d*.npz"))
        else:
            files.update(path.glob("*.pt"))
            files.update(path.glob("d*.npz"))
    if not files:
        raise ValueError("supply candidate recordings with source action dumps, or One dumps containing e")
    return sorted(files)


def chunks(file):
    if file.suffix == ".npz":
        z = source_dump(file)
        if "e" not in z:
            raise ValueError(f"{file} has no screen embeddings")
        with np.load(file) as archive:
            ticks = np.arange(0, len(z["h"]), int(archive["e_stride"]))
        e = z["e"]
        if e.shape != (len(ticks), *z["h"].shape[1:]):
            raise ValueError(f"screen embedding layout disagrees with {file}")
        for b in range(e.shape[1]):
            yield file, b, ticks, e[:, b], 0, 0
        return
    clip = torch.load(file, map_location="cpu", weights_only=False)
    actor, b = Path(clip["src"][0]), int(clip["src"][1])
    if not (actor / "dump").is_dir():
        actor = file.parent.parent / actor.name
    dumps = sorted((actor / "dump").glob("d*.npz"))
    if not dumps:
        raise ValueError(f"no source action dump for {file}")
    starts = np.array([int(d.stem[1:]) for d in dumps])
    ticks = np.asarray(clip["ticks"], np.int64)
    e = np.asarray(clip["e"])
    if len(e) != len(ticks) or (np.diff(ticks) <= 0).any():
        raise ValueError(f"recorded ticks and embeddings disagree in {file}")
    part = np.searchsorted(starts, ticks, side="right") - 1
    for k in np.unique(part):
        if k < 0:
            raise ValueError(f"missing early source ticks for {file}")
        on = np.flatnonzero(part == k)
        t = ticks[on] - starts[k]
        z = source_dump(dumps[k])
        if len(clip["src"]) == 3 and (z["lid"][t, b] != int(clip["src"][2])).any():
            raise ValueError(f"source life disagrees with {file}")
        count, repairs = 0, 0
        if "pad" in clip:
            count = len(t)
            repairs = int((np.asarray(clip["pad"])[on] != z["pad"][t, b]).any(1).sum())
        yield dumps[k], b, t, e[on], count, repairs


def segments(z, body):
    life, lit = z["lid"][:, body], z["lit"][:, body]
    breaks = (np.diff(life) != 0) | ~lit[:-1] | ~lit[1:]
    if "first" in z:
        breaks |= z["first"][1:, body]
    if "exec_ok" in z:
        breaks |= ~z["exec_ok"][:-1, body]
    return np.r_[0, breaks.cumsum()]


def sustained(pads, fresh):
    changed = np.r_[True, fresh[1:] | (pads[1:] != pads[:-1]).any(1)].cumsum()
    result = np.zeros(len(fresh), bool)
    last = 3 * CHUNK - 1
    result[:-last] = fresh[:-last] & (changed[:-last] == changed[last:])
    return result


def paired(t, seg, rng, limit, distance, eligible, stride):
    stop = np.searchsorted(t, t + distance)
    i = np.flatnonzero(stop < len(t))
    j = stop[i]
    i = i[(t[j] == t[i] + distance) & (seg[i] == seg[j]) & eligible[i]]
    if limit:
        if len(i) > limit:
            i = np.sort(rng.choice(i, limit, replace=False))
    else:
        i = i[::stride]
    return i, stop[i]


def read_rows(files, goal_steps, per_body=24, intent=False):
    fields, counts, actors = defaultdict(list), {}, {}
    checked = repaired = 0
    for fid, file in enumerate(files):
        for source, b, t, e, n, pad_repairs in chunks(file):
            z = source_dump(source)
            actor = str(source.parent.parent.resolve())
            a = actors.setdefault(actor, len(actors))
            totals = counts.setdefault(actor, dict(projection=0, fresh=0, held9=0))
            checked += n
            repaired += pad_repairs
            seg = segments(z, b)[t]
            hp, pa, fr = z["h"][:, b], z["pad"][:, b], z["fresh"][:, b]
            rng = np.random.default_rng((int(source.stem[1:]) + int(t[0]), b, 841))

            args = (t, seg, rng, per_body if file.suffix == ".npz" else 0)
            x, y = paired(*args, CHUNK, np.ones(len(t), bool), 4)
            i, j = paired(*args, CHUNK * goal_steps, fr[t], 2)
            rec = dict(
                dh=hp[t[y]].astype(np.float32) - hp[t[x]],
                de=e[y].astype(np.float32) - e[x],
                e=e[x],
                start=e[i],
                goal=e[j],
                h=hp[t[i]],
                stick=pa[t[i], 0],
                actor=np.full(len(i), a),
                body=np.full(len(i), b),
                life=np.full(len(i), fid),
            )
            totals["projection"] += len(x)
            totals["fresh"] += len(i)
            if intent:
                i, j = paired(*args, CHUNK * 3, sustained(pa, fr)[t], 1)
                rec.update(intent_h=hp[t[i]], intent_start=e[i], intent_goal=e[j], intent_pad=pa[t[i]])
                totals["held9"] += len(i)
            for key, value in rec.items():
                fields[key].append(value)
    rows = {k: np.concatenate(v) for k, v in fields.items()}
    if not fields or not len(rows["dh"]) or len(rows["h"]) < 2:
        raise ValueError("recordings lack consecutive screen transitions or fresh decisions")
    for k in ("e", "h", "goal", "start"):
        rows[k] = rows[k].astype(np.float32, copy=False)
    rows["stick"] = rows["stick"].astype(np.int64, copy=False)
    info = dict(
        files=len(files),
        source_pads_checked=checked,
        source_pad_repairs=repaired,
        projection_rows=len(rows["dh"]),
        fresh_rows=len(rows["h"]),
        actor_rows=counts,
    )
    return rows, info


def shuffle_within_scene(e, seed):
    rng = np.random.default_rng(seed)
    anchors = e[rng.choice(len(e), size=min(64, len(e)), replace=False)]
    group = (e @ anchors.T).argmax(1)
    indices = np.arange(len(e))
    for g in np.unique(group):
        rows = rng.permutation(np.flatnonzero(group == g))
        indices[rows] = np.roll(rows, 1)
    return indices


def project(rows, shuffle):
    h, de = rows["dh"], rows["de"]
    if shuffle:
        de = de[shuffle_within_scene(rows["e"], 799)]
    gram = h.T @ h
    gram.flat[:: len(gram) + 1] += max(0.01 * np.trace(gram) / len(gram), 1e-7)
    return torch.from_numpy(np.linalg.solve(gram, h.T @ de))


def neighbors(rows):
    e = rows["start"]
    groups = next((rows[k] for k in ("actor", "body", "life") if len(np.unique(rows[k])) > 1), None)
    if groups is None:
        return np.arange(len(e)), shuffle_within_scene(e, 803)
    bank = np.arange(len(e))
    if len(bank) > 16384:
        bank = np.random.default_rng(807).choice(bank, 16384, replace=False)
    memory = e[bank]
    ids, other = [], []
    for i in range(0, len(e), 128):
        chunk = slice(i, i + 128)
        similarity = e[chunk] @ memory.T
        similarity[groups[chunk, None] == groups[bank][None]] = -2
        match = similarity.argmax(1)
        keep = similarity.max(1) >= 0.90
        ids.append(i + np.flatnonzero(keep))
        other.append(bank[match[keep]])
    ids, other = np.concatenate(ids), np.concatenate(other)
    if not len(ids):
        return np.arange(len(e)), shuffle_within_scene(e, 803)
    return ids, other


def fit_head(net, rows, indices, futures):
    outputs = []
    with torch.no_grad():
        for i in range(0, len(indices), 512):
            q = slice(i, i + 512)
            h = torch.from_numpy(rows["h"][indices[q]])
            g = net.gn(torch.from_numpy(rows["goal"][futures[q]]))
            outputs.append(net.goal[:-1](torch.cat((h, g, h * g), dim=1)))
    features = torch.cat(outputs)
    labels = torch.from_numpy(rows["stick"][indices])
    w, bias = net.goal[-1].weight[:STICK].detach(), net.goal[-1].bias[:STICK].detach()
    mean, sd = features.mean(0), features.std(0, unbiased=False).clamp_min(0.05)
    x, base = (features - mean) / sd, F.linear(features, w, bias)
    correction = torch.zeros((x.shape[1], STICK), requires_grad=True)
    opt = torch.optim.LBFGS([correction], lr=0.8, max_iter=28, history_size=10)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(base + x @ correction, labels) + 0.15 * correction.square().sum()
        loss.backward()
        return loss

    opt.step(closure)
    slope = correction.detach() / sd[:, None]
    return w + slope.T, bias - mean @ slope


def fitted(parent, net, rows, indices, futures, shuffle):
    state = dict(parent["net"])
    for k, v in zip(("goal.4.weight", "goal.4.bias"), fit_head(net, rows, indices, futures), strict=True):
        state[k] = state[k].clone()
        state[k][:STICK].copy_(v)
    state["screen_delta"] = project(rows, shuffle)
    if "intent_h" in rows:
        from couch.agent.steer_goal import fit_intent

        h, s, g, p = (rows[k] for k in ("intent_h", "intent_start", "intent_goal", "intent_pad"))
        if shuffle:
            change = g.astype(np.float32) - s
            g = s.astype(np.float32) + change[shuffle_within_scene(s, 823)]
        state.update(fit_intent(net, h, s, g, p))
    return dict(parent, net=state)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("clips", nargs="+", type=Path)
    p.add_argument("--ckpt", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--shuffled-out", type=Path)
    p.add_argument(
        "--fit-intent",
        action="store_true",
        help="also learn the 9-tick consequence of holding an intended pad from confirmed actions",
    )
    p.add_argument("--goal-steps", type=int, default=3)
    p.add_argument(
        "--per-body",
        type=int,
        default=24,
        help="maximum retained projection and goal samples per body per continuous dump file",
    )
    args = p.parse_args()
    if args.per_body < 1:
        p.error("--per-body must be positive")
    if args.goal_steps < 1:
        p.error("--goal-steps must be positive")
    outputs = [path.resolve() for path in (args.out, args.shuffled_out) if path]
    if len(set(outputs)) != len(outputs) or args.ckpt.resolve() in outputs or any(path.exists() for path in outputs):
        p.error("use distinct new output paths to preserve checkpoints")
    parent = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    net = Net(**parent["cfg"]).eval()
    _, invalid = fit_state(net, parent["net"])
    if invalid:
        raise ValueError(f"checkpoint missing weights: {invalid}")
    rows, report = read_rows(recordings(args.clips), args.goal_steps, args.per_body, args.fit_intent)
    indices, wrong = neighbors(rows)
    for out, shuffle, targets in [(args.out, False, indices), (args.shuffled_out, True, wrong)]:
        if out is None:
            continue
        checkpoint = fitted(parent, net, rows, indices, targets, shuffle)
        out.parent.mkdir(parents=True, exist_ok=True)
        temp = out.with_suffix(out.suffix + ".tmp")
        torch.save(checkpoint, temp)
        temp.replace(out)
    print(
        json.dumps(
            report
            | {
                "goal_training_rows": len(indices),
                "goal_ticks": CHUNK * args.goal_steps,
                "outputs": [str(path) for path in outputs],
            }
        )
    )


if __name__ == "__main__":
    main()
