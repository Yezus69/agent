import argparse
import copy
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch.agent.one import TB, chunk_logp, first_hit, load_net, policy, publish
from scripts.reach_fit import old_grid_scorer, preferences, prepare, tensors


def fork_pairs(lives, theta, seed):
    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    spans = []
    for life_id, life in enumerate(lives):
        ticks = np.arange(len(life["ok"]))
        last = np.minimum.accumulate(np.where(life["ok"], len(ticks) - 1, ticks)[::-1])[::-1]
        spans.append(last - ticks)
        warm = (life["zero"] == 0) | (ticks >= 512) | life["joined"]
        eligible = warm & life["known"] & life["fresh"] & (last - ticks >= 20)
        for t in np.flatnonzero(eligible):
            groups[life["incoming"][t].tobytes()].append((life_id, int(t)))
    unit_id = {unit: i for i, unit in enumerate(sorted({d["unit"] for d in lives}))}
    rows, matched_units = [], set()
    matched_starts, considered = 0, 0
    for ids in groups.values():
        if len(ids) < 2:
            continue
        rng.shuffle(ids)
        starts = np.stack([lives[i]["vw"][t] for i,t in ids])
        units = np.array([unit_id[lives[i]["unit"]] for i,t in ids])
        sticks = np.array([lives[i]["pad"][t,0] for i,t in ids])
        used = np.zeros(len(ids), bool)
        for s in range(0, len(ids), 64):
            sim = starts[s:s+64] @ starts.T
            valid = (sim >= theta) & (units[s:s+64,None] != units) & (sticks[s:s+64,None] != sticks)
            matched_starts += int(valid.any(1).sum())
            for u, mask in enumerate(valid):
                a = s + u
                if used[a]:
                    continue
                i, t = ids[a]
                choices = np.flatnonzero(mask & ~used)
                ordered = choices[np.argsort(-sim[u, choices], kind="stable")]
                for b in ordered:
                    k, v = ids[b]
                    considered += 1
                    lags = np.arange(20, min(60, spans[i][t], spans[k][v]) + 1)
                    ga, gb = lives[i]["vw"][t+lags], lives[k]["vw"][v+lags]
                    largest = np.maximum.reduce((ga @ starts[a], ga @ starts[b], gb @ starts[a], gb @ starts[b],
                                                 np.einsum("ij,ij->i", ga, gb)))
                    candidates = lags[largest < theta - .1]
                    if not len(candidates):
                        continue
                    lag = int(rng.choice(candidates))
                    pair = []
                    for li, tick in (ids[a], ids[b]):
                        tick_goal = tick + lag
                        views = lives[li]["vw"]
                        hit = first_hit(views[tick:tick_goal+1], views[tick_goal], theta)
                        if not 0 < hit <= lag:
                            raise ValueError("own observed goal has no positive first hit")
                        pair.append((li, tick, li, tick_goal, hit, 0))
                    rows.append(pair)
                    used[[a,b]] = True
                    matched_units.update((int(units[a]), int(units[b])))
                    break
    stats = dict(eligible_starts=sum(map(len, groups.values())), visually_matched_starts=matched_starts,
                 attempted_pairs=considered, pairs=len(rows), units=len(matched_units))
    return np.asarray(rows, np.int32).reshape(-1, 2, 6), stats


def fork_loss(net, lives, forks, swapped, device):
    count = len(forks)
    bt = tensors(lives, forks.reshape(-1, 6), device)
    index = torch.arange(count, device=device)[:, None]
    side = torch.arange(2, device=device)[None, :].expand(count, -1)
    starts = (2 * index + side).repeat_interleave(2, dim=1).flatten()
    goals = (2 * index + side).repeat(1, 2).flatten()
    with torch.autocast("cuda", torch.bfloat16):
        time, residual = net.goal(bt["x"][starts], bt["g"][goals], bt["h"][starts])
        base = net.act(bt["h"], bt["ef"], bt["rs"])[starts]
    logits = base + residual.float()
    pads = torch.as_tensor(np.stack([lives[i]["pad"][t:t+8] for i,t in forks[:, :, :2].reshape(-1, 2)]), device=device)
    mask = torch.arange(8, device=device)[None] < bt["j"][:, None]
    stick = policy(logits)[0].log()
    chunk_scores, stick_scores = [], []
    for branch in range(2):
        row = (2 * index + branch).expand(-1, 4).flatten()
        chunk_scores.append(chunk_logp(logits, {"pads": pads[row], "pm": mask[row]}))
        stick_scores.append(stick.gather(1, pads[row, 0, :1].long())[:, 0])
    chunks = torch.stack(chunk_scores, -1).reshape(count, 2, 2, 2)
    sticks = torch.stack(stick_scores, -1).reshape_as(chunks)
    target = side ^ torch.as_tensor(swapped[:, None], device=device).long()
    signed = (1 - 2 * target[:, None]).float()
    contrast = (F.softplus(-signed * (chunks[..., 0] - chunks[..., 1])).mean()
                + F.softplus(-signed * (sticks[..., 0] - sticks[..., 1])).mean()) / 2
    actual_chunk = -chunks[index, side, target, side].mean()
    actual_time = time.float().reshape(count, 2, 2, -1)[index, side, side].reshape(-1, len(TB)+1)
    time_label = torch.bucketize(bt["j"].contiguous(), torch.as_tensor(TB, device=device))
    return actual_chunk + contrast + F.cross_entropy(actual_time, time_label)


def flip_scores(preference):
    a, b = preference[:, :, 0], preference[:, :, 1]
    return np.stack((((a > 0) & (b < 0)).mean(1), ((a < 0) & (b > 0)).mean(1),
                     ((a > b) + .5 * (a == b)).mean(1)), 1)


def compare(scores, nodes):
    names = ["aligned_correct", "aligned_reverse", "aligned_direction", "shuffled_correct", "shuffled_reverse",
             "shuffled_direction", "old_correct", "old_reverse", "old_direction",
             "correct_minus_reverse", "correct_minus_shuffled", "correct_minus_old"]
    raw = np.column_stack([scores[n] for n in ("aligned", "shuffled", "old")])
    raw = np.column_stack((raw, raw[:, 0] - raw[:, 1], raw[:, 0] - raw[:, 3], raw[:, 0] - raw[:, 6]))
    units, ids = np.unique(nodes, return_inverse=True)
    ids = ids.reshape(-1, 2)
    rng = np.random.default_rng(4507)
    estimates = []
    for _ in range(50):
        n = rng.multinomial(len(units), np.full(len(units), 1 / len(units)), size=100)
        w = n[:, ids[:, 0]] * n[:, ids[:, 1]]
        w = w[w.sum(1) > 0]
        estimates.extend((w @ raw) / w.sum(1, keepdims=True))
    if not estimates:
        raise ValueError("no bootstrap draw covers a fork")
    limits = np.quantile(estimates, [.025, .975], axis=0).T
    out = {name: dict(rate=float(value), ci95=ci.tolist()) for name, value, ci in zip(names, raw.mean(0), limits, strict=True)}
    out["pass"] = bool((limits[-3:, 0] > 0).all() and len(estimates) >= 4750)
    out["usable_bootstraps"] = len(estimates)
    return out


def save_checkpoint(path, net, parent, theta):
    publish(dict(kind=parent["kind"], cfg=parent["cfg"], net={k: v.cpu() for k,v in net.state_dict().items()},
                 rl_updates=parent["rl_updates"], theta=theta), path)


def main():
    ap = argparse.ArgumentParser()
    root = Path("runs/lab/One-reach/20261118/fit2")
    ap.add_argument("--out", type=Path, default=root)
    ap.add_argument("--parent", type=Path, default=Path("runs/lab/One-native/20261118/parent.pt"))
    ap.add_argument("--theta", type=float, default=.845)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "result.json").exists() or (args.out / "net.pt").exists():
        ap.error("a completed fit already exists here; use a separate --out")
    dev = torch.device("cuda:2")
    torch.cuda.set_device(dev)
    torch.cuda.set_per_process_memory_fraction(min(1., 27e9 / torch.cuda.get_device_properties(dev).total_memory), dev)
    torch.set_num_threads(2)
    torch.manual_seed(18112026)
    net, parent, missing = load_net(args.parent, dev)
    if any(k.startswith("reach.") for k in missing):
        init = torch.load("runs/lab/One-explore/20261118/psi_gated.pt", map_location="cpu", weights_only=True)
        net.reach.load_state_dict(init["reach"])
    net.requires_grad_(False)
    net.goal.requires_grad_(True)
    initial = copy.deepcopy(net.goal.state_dict())
    save_checkpoint(args.out / "start.pt", net, parent, args.theta)
    lives, provenance = prepare(net, dev)
    train, held = ([d for d in lives if d["held"] == test] for test in (False, True))
    if {d["unit"] for d in train} & {d["unit"] for d in held}:
        raise ValueError("training and held bodies overlap")
    train_forks, tr_stats = fork_pairs(train, args.theta, 7121)
    held_forks, ev_stats = fork_pairs(held, args.theta, 7122)
    np.savez(args.out / "samples.npz", train=train_forks, held=held_forks, train_paths=[d["path"] for d in train],
             held_paths=[d["path"] for d in held])
    report = dict(train=tr_stats, held=ev_stats, data=provenance, theta=args.theta, llm_calls=0)
    print("corpus", json.dumps(report), flush=True)
    if not len(train_forks) or not len(held_forks):
        report.update(passed=False, reason="no eligible forks in a required split")
        (args.out / "result.json").write_text(json.dumps(report, indent=2)+"\n")
        return
    rng = np.random.default_rng(7191)
    shuffled = np.zeros(len(train_forks), bool)
    shuffled[rng.permutation(len(shuffled))[:len(shuffled)//2]] = True
    draws = [order[k:k+12] for order in (rng.permutation(len(shuffled)) for _ in range(16))
             for k in range(0,len(shuffled),12)][:768]
    pairs = np.arange(held_forks.shape[0]*2).reshape(-1, 2)
    rows = held_forks.reshape(-1, 6)
    preferences_by_arm = {}
    for arm in ("aligned", "shuffled"):
        net.goal.load_state_dict(initial)
        opt = torch.optim.AdamW(net.goal.parameters(), lr=.0002)
        flips = np.zeros_like(shuffled) if arm == "aligned" else shuffled
        for step, idx in enumerate(draws, 1):
            opt.zero_grad(set_to_none=True)
            loss = fork_loss(net, train, train_forks[idx], flips[idx], dev)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.goal.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            if step % 128 == 0:
                print(arm, step, float(loss.detach()), flush=True)
        save_checkpoint(args.out / f"{arm}.pt", net, parent, args.theta)
    for arm in ("aligned", "shuffled"):
        ck = torch.load(args.out / f"{arm}.pt", map_location="cpu", weights_only=True)
        net.load_state_dict(ck["net"])
        preferences_by_arm[arm] = preferences(net, held, rows, pairs, dev)[1]
    old = old_grid_scorer(net, dev)
    preferences_by_arm["old"] = preferences(net, held, rows, pairs, dev, old)[1]
    nodes = np.array([[held[i]["unit"] for i in row] for row in held_forks[:,:,0]])
    np.savez(args.out / "held_scores.npz", bodies=nodes, **preferences_by_arm)
    stats = compare({k: flip_scores(v) for k,v in preferences_by_arm.items()}, nodes)
    report.update(steps_per_arm=len(draws), training_pair_exposures=sum(map(len,draws)), scores=stats,
                  passed=stats["pass"], peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(dev))
    if stats["pass"]:
        ck = torch.load(args.out/"aligned.pt",map_location="cpu",weights_only=True)
        publish(ck,args.out/"net.pt")
    (args.out/"result.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
