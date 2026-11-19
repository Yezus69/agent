import argparse
import copy
import hashlib
import inspect
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch.agent.one import NT, STICK, TB, Tape, goal_loss, goal_pairs, load_net, publish


BASE = Path("runs/lab/One-reach/20261118")
DEVICE = torch.device("cuda:2")
THETA = .904
LOSS_ARGS = {"shrink": 0.0} if "shrink" in inspect.signature(goal_loss).parameters else {}


def body_pools(tapes):
    pools = [[], []]
    for a, tp in enumerate(tapes):
        for b in range(tp.n):
            u = a * 32 + b
            fields = {k: getattr(tp, k)[:, b:b + 1] for k in ("pad", "fresh", "mu", "rs", "lid", "lit", "ok", "cut", "tok", "vw")}
            index = np.column_stack([np.full(tp.c, u, np.int32), np.arange(tp.c, dtype=np.int32)])
            pools[int(u % 3 == 2)].append(SimpleNamespace(**fields, h=index[:, None], n=1, c=tp.c, ct=tp.ct, t=tp.t))
    return pools


def batch(tapes, pool, rng, size):
    sample = goal_pairs(pool, rng, size, THETA)
    if sample is None or len(sample["j"]) != size:
        raise RuntimeError("insufficient valid hindsight rows")
    coord = sample["h"]
    sample["h"] = np.stack([tapes[u // 32].h[t, u % 32] for u, t in coord])
    return {k: torch.as_tensor(v, device=DEVICE) for k, v in sample.items()}, coord


def shuffled_loss(net, bt, rng):
    eligible = ((bt["pm"].sum(-1) >= 2) & (bt["j"] != 0) & (bt["w"] > 0)).cpu().numpy()
    order = rng.permutation(np.flatnonzero(eligible))
    permutation = np.arange(len(eligible))
    permutation[order] = np.roll(order, 1)
    perm = torch.as_tensor(permutation, device=DEVICE)
    smooth_l1 = F.smooth_l1_loss
    def shuffle_target(pred, target, **kw):
        return smooth_l1(pred, target[perm], **kw)
    with patch.object(F, "smooth_l1_loss", shuffle_target):
        result = goal_loss(net, bt, **LOSS_ARGS)
    return result


@torch.no_grad()
def predictions(net, bt):
    z = net.goal.encode(bt["x"], bt["g"], bt["h"])
    time = net.goal.time(z).float().softmax(-1)
    held = net.goal.held(z).float()
    base = net.act(bt["h"].float(), bt["ef"], bt["rs"]).float()[:, :STICK]
    return dict(mean=(time * torch.arange(NT, device=DEVICE, dtype=torch.float32)).sum(-1), held=held,
                state=(held * base.softmax(-1)).sum(-1), plain=base.argmax(-1))


def evaluate(tapes, pool, nets, n, size, out):
    rng = np.random.default_rng(71984)
    parts = []
    for _ in range(n // size):
        bt, coord = batch(tapes, pool, rng, size)
        pad = bt["pads"][:, :, 0].long()
        counts = (F.one_hot(pad, STICK) * bt["pm"][:, :, None]).sum(1)
        tot = counts.sum(1)
        mode = counts.argmax(-1)
        w = counts.max(-1).values / tot.clamp(min=1) * bt["w"] * ((tot >= 2) & (bt["j"] != 0))
        y = torch.bucketize(bt["j"], torch.tensor(TB, device=DEVICE))
        rec = dict(body=coord[:, 0], state_slot=coord[:, 1], j=bt["j"], y=y, mode=mode, w=w)
        for arm, net in nets.items():
            with torch.autocast("cuda", torch.bfloat16):
                p = predictions(net, bt)
            rec |= {arm + "_time": p["mean"], arm + "_chosen": p["held"].gather(1, mode[:, None])[:, 0],
                    arm + "_state": p["state"], arm + "_best": p["held"].argmax(-1), "plain": p["plain"]}
        parts.append({k: v.detach().cpu().numpy() if torch.is_tensor(v) else v for k, v in rec.items()})
    rows = {k: np.concatenate([r[k] for r in parts]) for k in parts[0]}
    np.savez_compressed(out / "held_rows.npz", **rows)
    return metrics(rows)


def metrics(z):
    target = z["aligned_time"] - z["y"]
    valid = z["w"] > 0
    reached = np.flatnonzero(valid & (z["j"] <= TB[-1]))
    fast, _, slow = np.array_split(reached[np.argsort(z["j"][reached], kind="stable")], 3)
    adjusted_slow, _, adjusted_fast = np.array_split(reached[np.argsort(target[reached], kind="stable")], 3)
    weight = z["w"]
    bodies, body = np.unique(z["body"], return_inverse=True)
    def pool(x):
        return np.bincount(body, weights=x, minlength=len(bodies))
    def subset(ix, x):
        return np.bincount(body[ix], weights=x[ix], minlength=len(bodies))
    allstats = []
    out = dict(rows=len(body), eligible=int(valid.sum()), reached=len(reached), bodies=len(bodies),
               fast=dict(n=len(fast), max_ticks=int(z["j"][fast].max())), slow=dict(n=len(slow), min_ticks=int(z["j"][slow].min())))
    for arm in ("aligned", "shuffled", "plain"):
        match = (z[arm] if arm == "plain" else z[arm + "_best"]) == z["mode"]
        columns = {}
        for name, g1, g2 in (("time", fast, slow), ("residual", adjusted_fast, adjusted_slow)):
            counts = [subset(ix, np.ones_like(body)) for ix in (g1, g2)]
            hits = [subset(ix, match) for ix in (g1, g2)]
            for end, num, den in zip(("fast", "slow"), hits, counts, strict=True):
                columns[name + "_" + end] = num, den
        if arm != "plain":
            pred = z[arm + "_chosen"]
            natural = z[arm + "_time"] - z["y"]
            columns["fit"] = pool(weight * (target**2 - (pred - target)**2)), pool(weight * target**2)
            columns["native_fit"] = pool(weight * (natural**2 - (pred - natural)**2)), pool(weight * natural**2)
            columns["fit_over_state"] = pool(weight * ((z[arm + "_state"] - target)**2 - (pred - target)**2)), pool(weight * target**2)
        counts = np.random.default_rng(71981).multinomial(len(bodies), np.full(len(bodies), 1 / len(bodies)), size=5000)
        draws = {k: (counts @ a) / (counts @ b) for k, (a, b) in columns.items()}
        points = {k: a.sum()/b.sum() for k, (a, b) in columns.items()}
        for name in ("time", "residual"):
            k = name + "_fast_minus_slow"
            draws[k] = draws[name + "_fast"] - draws[name + "_slow"]
            points[k] = points[name + "_fast"] - points[name + "_slow"]
        out[arm] = {k: [float(points[k]), *np.quantile(d, [.025, .975]).tolist()] for k, d in draws.items()}
        preferred = z[arm] if arm == "plain" else z[arm + "_best"]
        out[arm]["best_stick_hist"] = np.bincount(preferred[reached].astype(int), minlength=STICK).tolist()
        out[arm]["fast_hits"], out[arm]["slow_hits"] = int(match[fast].sum()), int(match[slow].sum())
        allstats.append((points, draws))
    p, ds = allstats[0]
    q, es = allstats[1]
    out["aligned_minus_shuffled"] = {k: [float(p[k]-q[k]), *np.quantile(ds[k]-es[k], [.025,.975]).tolist()] for k in p}
    return out


def save_checkpoint(net, parent, out):
    publish(dict(kind=parent["kind"], cfg=parent["cfg"], net={k: v.cpu() for k,v in net.state_dict().items()},
                 rl_updates=parent["rl_updates"], theta=THETA), out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=BASE / "advfit")
    ap.add_argument("--steps", type=int, default=768)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--eval-rows", type=int, default=8192)
    ap.add_argument("--compare-at-768", type=Path)
    args = ap.parse_args()
    if (args.out / "aligned.pt").exists():
        ap.error("output already holds fitted weights")
    args.out.mkdir(parents=True, exist_ok=True)
    source = Path(inspect.getfile(goal_loss))
    spec = dict(goal_source=str(source), goal_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                goal_loss_signature=str(inspect.signature(goal_loss)), goal_loss_args=LOSS_ARGS)
    print(json.dumps(spec), flush=True)
    torch.set_num_threads(2)
    torch.cuda.set_device(DEVICE)
    torch.cuda.set_per_process_memory_fraction(8 * 1024**3 / torch.cuda.get_device_properties(DEVICE).total_memory, DEVICE)
    torch.manual_seed(71980)
    tapes = [Tape(str(p.parent)) for p in sorted((BASE / "pilot1/tapes").glob("A*-*/meta.json"))]
    assert len(tapes) == 3 and all(tp.n == 32 and tp.ct == 4096 for tp in tapes)
    train, held = body_pools(tapes)
    net, parent, missing = load_net("runs/lab/One-native/20261118/parent.pt", DEVICE)
    if any(k.startswith("reach.") for k in missing):
        net.reach.load_state_dict(torch.load("runs/lab/One-explore/20261118/psi_gated.pt", map_location=DEVICE, weights_only=True)["reach"])
    assert all("goal." + k in missing for k in net.goal.state_dict())
    net.requires_grad_(False)
    net.goal.requires_grad_(True)
    nets = dict(aligned=net, shuffled=copy.deepcopy(net))
    save_checkpoint(net, parent, args.out / "start.pt")
    opt = {k: torch.optim.Adam(m.goal.parameters(), lr=3e-4, eps=1e-6) for k,m in nets.items()}
    rng, shuffle = np.random.default_rng(71982), np.random.default_rng(71983)
    train_counts = torch.zeros(STICK, dtype=torch.long, device=DEVICE)
    start = time.monotonic()
    for step in range(1, args.steps + 1):
        bt, _ = batch(tapes, train, rng, args.batch)
        counts = (F.one_hot(bt["pads"][:, :, 0].long(), STICK) * bt["pm"][:, :, None]).sum(1)
        eligible = (counts.sum(1) >= 2) & (bt["j"] != 0)
        train_counts += (F.one_hot(counts.argmax(1), STICK) * eligible[:, None]).sum(0)
        for name, model in nets.items():
            opt[name].zero_grad(set_to_none=True)
            with torch.autocast("cuda", torch.bfloat16):
                loss, stats = goal_loss(model, bt, **LOSS_ARGS) if name == "aligned" else shuffled_loss(model, bt, shuffle)
            if not torch.isfinite(loss):
                raise ValueError(f"nonfinite loss for {name} at {step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.goal.parameters(), 1., error_if_nonfinite=True)
            opt[name].step()
        if step == 768 and args.compare_at_768:
            comparison = {}
            for name, model in nets.items():
                prior = torch.load(args.compare_at_768 / f"{name}.pt", map_location="cpu", weights_only=True)["net"]
                diffs = [(v.detach().cpu().double() - prior["goal." + k].double()) for k, v in model.goal.state_dict().items()]
                comparison[name] = dict(max_abs=max(float(d.abs().max()) for d in diffs),
                                        rms=(sum(float(d.square().sum()) for d in diffs)/sum(d.numel() for d in diffs))**.5)
                if comparison[name]["max_abs"] > 0:
                    (args.out / "early").mkdir(exist_ok=True)
                    save_checkpoint(model, parent, args.out / "early" / f"{name}.pt")
            (args.out / "compare_768.json").write_text(json.dumps(comparison, indent=2)+"\n")
            print("step_768_comparison", json.dumps(comparison), flush=True)
        if step == 1 or step % 64 == 0:
            print("paired_updates", step, "seconds", round(time.monotonic()-start, 1), flush=True)
        if time.monotonic() - start > 1000:
            break
    elapsed = time.monotonic() - start
    for name, model in nets.items():
        save_checkpoint(model, parent, args.out / f"{name}.pt")
    result = evaluate(tapes, held, nets, args.eval_rows, args.batch, args.out)
    result |= spec
    result |= dict(train_bodies=len(train), held_bodies=len(held), paired_steps=step, rows_per_arm=step*args.batch,
                   fit_seconds=elapsed, train_dominant_sticks=train_counts.tolist(), process_reserved_bytes=torch.cuda.max_memory_reserved(DEVICE), theta=THETA)
    (args.out / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
