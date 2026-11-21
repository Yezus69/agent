import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch.agent.one import EFF, EYES, NB, POLICY, Tape, brain, kl_probs, load_adam, load_net, pad_logp, policy, probs, publish, read_windows, replay_row, trunk_hash, weights_hash


class ReplayOverwritten(ValueError):
    pass


def replay_starts(tapes, net):
    signature, eyes = trunk_hash(net), weights_hash(net.state_dict(), EYES)[:12]
    out = []
    for tp in tapes:
        same = tp.meta.get("trunk") == signature
        if tp.meta.get("eyes", eyes if same else None) != eyes:
            raise ValueError(f"{tp.path}: policy inputs were recorded by different eyes")
        out.append(tp.meta.get("trunk_changed_at", np.iinfo(np.int64).max) if same else 0)
    return out


def warm_start(tp, body, burn):
    oldest = max(0, tp.t - tp.c + 1)
    return 0 if oldest == 0 and tp.first[0, body] else oldest + burn


@torch.no_grad()
def rebuild(net, tp, h, t, b, wanted, burn, device):
    keys = ("pad", "e", "sc", "first", "m", "h")
    if not tp.meta.get("brain") or any(not isinstance(getattr(tp, key), np.memmap) for key in keys):
        raise ValueError(f"{tp.path}: missing recorded inputs for recurrent replay")
    width = min(net.ctx, 128)
    order = wanted[np.lexsort((t[wanted], b[wanted]))]
    cuts = np.flatnonzero((np.diff(b[order]) != 0) | (np.diff(t[order] // width) != 0)) + 1
    groups = {}
    ready = tp.ready(0)
    for idx in np.split(order, cuts):
        body, tick = int(b[idx[0]]), int(t[idx[0]])
        low = int(warm_start(tp, body, burn))
        if tick < low and tp.t >= tp.c:
            raise ReplayOverwritten(f"{tp.path}: burn-in overwritten before recurrent replay")
        if tick < low or t[idx[-1]] >= ready[body]:
            raise ValueError(f"{tp.path}: insufficient settled history for recurrent replay")
        start = max(tick // width * width, low)
        end = min((tick // width + 1) * width, ready[body])
        native = low == 0 and start <= burn
        prefix = start if native else burn
        groups.setdefault((prefix, 0 if native else None, end - start), []).append((body, start, idx))
    for (prefix, native, size), windows in groups.items():
        for i in range(0, len(windows), 8):
            batch = windows[i:i + 8]
            states = read_windows([(tp, body, start) for body, start, _ in batch], size - 1, prefix, keys)
            if not tp.live(min(start - prefix for _, start, _ in batch)):
                raise ReplayOverwritten(f"{tp.path}: burn-in overwritten during recurrent replay")
            states = {key: torch.as_tensor(value, device=device) for key, value in states.items()}
            with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
                out = brain(net, states, native)
            for j, (_, start, idx) in enumerate(batch):
                h[idx] = out[j, prefix + t[idx] - start].float().cpu().numpy()


def read_states(tapes, rows, device, net=None, burn=512, replay_from=None):
    device = torch.device(device)
    if net is not None and replay_from is None:
        replay_from = replay_starts(tapes, net)
    parts, order = [], []
    for j, tp in enumerate(tapes):
        idx = np.flatnonzero(rows[:, 0] == j)
        t, b = rows[idx, 1:].T
        if (t < 0).any() or (t >= tp.ready(0)[b]).any():
            raise ValueError(f"{tp.path}: unsettled or missing replay row")
        history = t[:, None] + np.arange(-EFF, 0)
        previous = replay_row("pad", tp.pad[history.clip(min=0) % tp.c, b[:, None]])[..., 1:]
        ef = ((previous > 0) & (previous != 255) & (history >= 0)[..., None]).reshape(len(t), EFF * NB)
        k = t % tp.c
        h = tp.h[k, b]
        meta = json.loads((Path(tp.path) / "meta.json").read_text())["meta"]
        changed = meta.get("trunk_changed_at", np.iinfo(np.int64).max)
        if net is not None:
            wanted = np.flatnonzero(t >= min(changed, replay_from[j]))
            if len(wanted):
                h = h.astype(np.float32)
                rebuild(net, tp, h, t, b, wanted, burn, device)
        elif np.any(t >= changed):
            raise ValueError(f"{tp.path}: hidden-state encoder changed")
        parts.append((h, ef, tp.rs[k, b], tp.since[k, b], replay_row("pad", tp.pad[k, b]), tp.fresh[k, b]))
        if len(t) and not tp.live(max(0, int(t.min()) - EFF)):
            raise ReplayOverwritten(f"{tp.path}: replay history overwritten during the read")
        if meta.get("id") != tp.meta.get("id") or json.loads((Path(tp.path) / "meta.json").read_text())["meta"].get("id") != meta.get("id"):
            raise ValueError(f"{tp.path}: recording identity or hidden-state encoder changed")
        order.extend(idx)
    order = np.argsort(order)
    return [torch.as_tensor(np.concatenate(x)[order], device=device) for x in zip(*parts, strict=True)]


def observed_logp(logits, pad, fresh, timed, physical=False):
    p, b, s = policy(logits)
    clock = torch.where(fresh, s.log(), torch.log1p(-s)) if physical else F.logsigmoid(torch.where(fresh, logits[:, -1], -logits[:, -1]))
    return torch.where(timed, clock, 0.) + torch.where(timed & ~fresh, 0., pad_logp(p, b, pad))


@torch.enable_grad()
def fit_pairs(net, opt, data, *, steps, batch, lr, kl, seed, shuffle, burn=512):
    if steps < 1 or batch < 1:
        raise ValueError("preference steps and batch size must be positive")
    if not np.isfinite([lr, kl]).all() or min(lr, kl) < 0:
        raise ValueError("preference learning rate and KL weight must be finite and nonnegative")
    adv = np.asarray(data["adv"], dtype=np.float32)
    if not adv.size:
        raise ValueError("no recorded preference pairs")
    policy_ids = {id(p) for name, p in net.named_parameters() if name.startswith(POLICY) and p.requires_grad}
    active = [(g, g["lr"]) for g in opt.param_groups if g["lr"] > 0 and any(id(p) in policy_ids for p in g["params"])]
    trainable = [p for group, _ in active for p in group["params"] if id(p) in policy_ids]
    if not trainable:
        raise ValueError("optimizer has no enabled policy parameters for preference training")
    device = next(net.parameters()).device
    rng = np.random.default_rng(seed)
    tapes = [Tape(str(p)) for p in data["tapes"]]
    if "tape_ids" in data and not np.array_equal(data["tape_ids"], [tp.meta.get("id") for tp in tapes]):
        raise ValueError("preference coordinates belong to different recordings")
    starts = np.stack((data["left"], data["right"]), 1)
    ticks = np.asarray(data["ticks"]) if "ticks" in data else np.array(1)
    if adv.ndim != 1 or starts.shape != (len(adv), 2, 3) or not np.issubdtype(starts.dtype, np.integer) or not np.issubdtype(ticks.dtype, np.integer):
        raise ValueError("expected integer (tape,tick,body) pairs, integer durations and scalar advantages")
    ticks = np.broadcast_to(ticks[:, None] if ticks.ndim == 1 else ticks, starts.shape[:2])
    burn = max(EFF, burn)
    replay_from = replay_starts(tapes, net)
    timing = []
    for tp in tapes:
        age_recorded = isinstance(tp.since, np.memmap) and isinstance(tp.fresh, np.memmap)
        first = max(0, tp.t - tp.c + 1) % tp.c
        native = tp.meta.get("onpolicy", age_recorded and np.any(tp.since[first] > 0))
        if native and not age_recorded:
            raise ValueError(f"{tp.path}: missing the recorded age or switch decisions")
        timing.append(bool(net.cfg.get("onpolicy") and native))
    clips, weights, objective_pairs = [], [], []
    for sides, widths, w in zip(starts, ticks, adv, strict=True):
        rows, earned = [], []
        for (j, t, b), width in zip(sides, widths, strict=True):
            if not 0 <= j < len(tapes) or not 0 <= b < tapes[j].n:
                raise ValueError("unknown tape or body")
            tp = tapes[j]
            if width <= 0 or not tp.live(max(0, int(t) - EFF)) or t < 0 or t + width >= tp.ready(0)[b]:
                break
            if t + width > replay_from[j] and max(t, replay_from[j]) < warm_start(tp, b, burn):
                break
            k = np.arange(t, t + width) % tp.c
            if not tp.ok[k, b].all() or tp.cut[k, b].any() or (tp.lid[k, b] != tp.lid[k[0], b]).any():
                break
            after = (k + 1) % tp.c
            if tp.lid[after[-1], b] != tp.lid[k[0], b]:
                break
            earned.append(np.count_nonzero(tp.read("won", after, b)))
            ticks_used = t + (np.arange(width) if timing[j] else np.flatnonzero(tp.fresh[k, b]))
            if not len(ticks_used):
                break
            rows.append(np.column_stack((np.full_like(ticks_used, j), ticks_used, np.full_like(ticks_used, b))))
        if len(rows) != 2 or timing[sides[0, 0]] != timing[sides[1, 0]]:
            continue
        native = np.sign(earned[0] - earned[1])
        w = native if native else w
        if np.isfinite(w) and w:
            clips.extend(rows)
            weights.append(w)
            objective_pairs.append(bool(native))
    if not weights:
        for j, tp in enumerate(tapes):
            ticks_needed = starts[..., 1][starts[..., 0] == j]
            if len(ticks_needed) and not tp.live(max(0, int(ticks_needed.min()) - EFF)):
                raise ReplayOverwritten(f"{tp.path}: all usable comparisons expired")
        raise ValueError("no pairs with two complete, received continuations and a nonzero preference")
    anchors = []
    for j, tp in enumerate(tapes):
        lo = tp.t - tp.c + 1 + EFF if tp.t >= tp.c else 0
        hi = tp.ready(0)
        for b in np.flatnonzero(hi > lo):
            count = max(1, 8192 // (len(tapes) * tp.n))
            if hi[b] > replay_from[j]:
                gap = max(lo, replay_from[j])
                skip = max(0, min(hi[b], warm_start(tp, b, burn)) - gap)
                available = hi[b] - lo - skip
                if not available:
                    continue
                blocks = rng.integers(available, size=((count + 15) // 16, 1))
                t = lo + ((blocks + np.arange(16)) % available).ravel()[:count]
                t += (t >= gap) * skip
            else:
                t = rng.integers(lo, hi[b], size=count)
            anchors.append(np.column_stack((np.full_like(t, j), t, np.full_like(t, b))))
    rows, inverse = np.unique(np.concatenate(clips + anchors), axis=0, return_inverse=True)
    idx = np.split(inverse, np.cumsum([len(c) for c in clips]))
    clips, anchors = idx[:-1], idx[-1]
    h, ef, rs, since, pad, fresh = read_states(tapes, rows, device, net, burn, replay_from)
    timed = torch.as_tensor(np.array(timing)[rows[:, 0]], device=device)

    def logits(i):
        return net.act(h[i].float(), ef[i], rs[i], since[i] if net.cfg.get("onpolicy") else None)
    with torch.no_grad():
        ref = torch.cat([logits(i) for i in torch.arange(len(h), device=device).split(2048)])
        ref_lp = [observed_logp(ref, pad, fresh, timed, physical) for physical in (False, True)]
        ref = probs(ref)
    weights = np.asarray(weights, dtype=np.float32)
    if shuffle:
        weights *= np.where(objective_pairs, 1., np.random.default_rng([seed, 49]).choice([-1., 1.], size=len(weights)))
    weights = torch.as_tensor(weights / np.mean(np.abs(weights)), device=device)
    def margins(pair, physical=False):
        selected, inverse = np.unique(pair, return_inverse=True)
        sides = [clips[i] for i in (2 * selected[:, None] + [0, 1]).ravel()]
        k = np.concatenate(sides)
        current = logits(k)
        delta = observed_logp(current, pad[k], fresh[k], timed[k], physical) - ref_lp[physical][k]
        lengths = torch.tensor([len(s) for s in sides], device=device)
        means = torch.segment_reduce(delta, "mean", lengths=lengths).reshape(-1, 2)
        return (means[:, 0] - means[:, 1])[inverse]

    old_grads = [(p, p.grad) for group in opt.param_groups for p in group["params"]]
    try:
        for group, _ in active:
            group["lr"] = lr
        for _ in range(steps):
            pair = rng.integers(len(weights), size=batch)
            gain = margins(pair)
            keep = rng.choice(anchors, size=2 * batch)
            distance = kl_probs(ref[keep], logits(keep)).mean()
            w = weights[pair]
            loss = (w.abs() * F.softplus(-w.sign() * gain)).mean() + kl * distance
            opt.zero_grad(set_to_none=True)
            loss.backward(inputs=trainable)
            torch.nn.utils.clip_grad_norm_(trainable, 1., error_if_nonfinite=True)
            opt.step()
    finally:
        for group, previous_lr in active:
            group["lr"] = previous_lr
        for p, grad in old_grads:
            p.grad = grad
    with torch.no_grad():
        batches = np.array_split(np.arange(len(weights)), (len(weights) + batch - 1) // batch)
        gains = [float((weights * torch.cat([margins(part, physical) for part in batches])).mean()) for physical in (False, True)]
        ordinary_kl = torch.cat([kl_probs(ref[i], logits(i)) for i in np.array_split(anchors, (len(anchors) + 2047) // 2048)]).mean()
    observed = fresh[np.concatenate(clips)]
    return dict(pairs=len(weights), native_objective_pairs=sum(objective_pairs), excluded=len(adv) - len(weights),
                fresh_draws=int(observed.sum()), held_ticks=int((~observed).sum()), steps=steps, shuffle=shuffle,
                fitted_signed_gain=gains[0], physical_signed_gain=gains[1], ordinary_kl=float(ordinary_kl))


def main():
    ap = argparse.ArgumentParser(description="Fit One on preferences between its own executed continuations")
    for name in ("ckpt", "pairs", "out"):
        ap.add_argument("--" + name, required=True, type=Path)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--kl", type=float, default=1.)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shuffle", action="store_true")
    a = ap.parse_args()
    if a.out.exists() or a.steps < 1 or a.batch < 1:
        ap.error("provide a new output file and positive steps and batch size")
    torch.manual_seed(a.seed)
    net, state, _ = load_net(a.ckpt, a.device)
    params = dict(net.named_parameters())
    opt = torch.optim.Adam([{"params": [params[n] for n in g["param_names"] if n in params]} for g in state["learn_opt"]["param_groups"]])
    load_adam(opt, state["learn_opt"], net)
    original_lrs = [g["lr"] for g in opt.param_groups]
    for g in opt.param_groups:
        if any(n.startswith(POLICY) for n in g["param_names"]):
            g["lr"] = a.lr or 1.
    with np.load(a.pairs, allow_pickle=False) as pairs:
        stats = fit_pairs(net, opt, pairs, steps=a.steps, batch=a.batch, lr=a.lr, kl=a.kl, seed=a.seed, shuffle=a.shuffle)
    for group, old_lr in zip(opt.param_groups, original_lrs, strict=True):
        group["lr"] = old_lr
    state.update(net=net.state_dict(), learn_opt=opt.state_dict(), rl_updates=state.get("rl_updates", 0) + a.steps)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    publish(state, a.out)
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
