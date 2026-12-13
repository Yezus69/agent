"""Use the camera estimates of own exploration to teach a short-range forward model."""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from couch.brain.control import Motion
from scripts.learn_skills import read


def project(view, geo):
    """Express later contact points in each earlier camera's frame, up to a shared scale."""
    ticks = geo["ticks"]
    boxes = view["point"][ticks].astype(float)
    depth = geo["depth"].astype(float)
    h, w = depth.shape[-2:]
    y, x = np.mgrid[:h, :w]
    lo, hi = boxes[..., :2] * [w, h], boxes[..., 2:4] * [w, h]
    mid, size = (lo + hi) / 2, (hi - lo).clip(1)
    nx = (x + .5 - mid[..., 0, None, None]) / size[..., 0, None, None]
    ny = (y + .5 - mid[..., 1, None, None]) / size[..., 1, None, None]
    center = nx**2 + ny**2 <= .25**2
    z = np.ma.median(np.ma.array(depth, mask=~center), axis=(-2, -1)).filled(np.nan)
    valid = (view["conf"][ticks] > 0) & np.isfinite(z)
    k, pose = geo["K"].astype(float), geo["ext"].astype(float)
    rotation, offset = pose[..., :3], pose[..., 3:]
    uv = boxes[..., 4:] * [w, h]
    ray = np.concatenate((uv, np.ones_like(uv[..., :1])), -1)
    start = np.linalg.solve(k, (ray * z[..., None])[..., None])
    world = rotation.swapaxes(-1, -2) @ (start - offset)
    future = rotation[:, :, None] @ world[:, None] + offset[:, :, None]
    unit = size[..., 1] * z / k[..., 1, 1]
    return ticks, (future[..., 0] - start[..., None, :, 0]) / unit[..., None, None], valid


def surfaces(body, depth, intrinsic, rng):
    """Sample the same physical coordinate system on surfaces, including ones never reached."""
    n, h, w = depth.shape
    points = rng.random((n, 48, 2))
    scale = body[:, None, 3:4] - body[:, None, 1:2]
    points[:, 24:] = np.clip(body[:, None, 4:] + (points[:, 24:] - .5) * 3 * scale, 0, 1)

    def position(uv):
        xy = uv * [w, h]
        rays = np.concatenate((xy, np.ones_like(xy[..., :1])), -1) @ np.linalg.inv(intrinsic).transpose(0, 2, 1)
        u, v = np.minimum(xy.astype(int), [w-1, h-1]).clip(min=0).transpose(2, 0, 1)
        return rays * depth[np.arange(n)[:, None], v, u, None]

    z = position(.5 * (body[:, None, :2] + body[:, None, 2:4]))[..., 2:]
    pt = position(body[:, None, 4:])
    contact = pt * z / pt[..., 2:].clip(1e-6)
    unit = z * scale.clip(1/h) * h / intrinsic[:, 1, 1, None, None]
    return points, np.arcsinh((position(points) - contact) / unit)


def examples(folder, pads, episodes, memory, horizon, seed, device):
    rng = np.random.default_rng(seed)
    result = []
    for episode in episodes:
        with np.load(folder / f"view{episode:03}.npz") as raw, np.load(folder / f"move{episode:03}.npz") as geo:
            ticks, travel, valid = project(raw, geo)
            if not (np.diff(ticks, axis=1) == 2).all():
                raise ValueError("camera reconstruction must sample every second observation")
            b, t = np.where(valid & (ticks >= memory) & (ticks + horizon <= pads.shape[1]))
            step = t[:, None] + np.arange(1, horizon//2 + 1)
            j = np.minimum(step, ticks.shape[1] - 1)
            change = travel[b[:, None], t[:, None], j]
            good = (step == j) & valid[b[:, None], j] & np.isfinite(change).all(-1)
            at = ticks[b, t]
            body = raw["point"][at]
            points, relative = surfaces(body, geo["depth"][b, t].astype(float), geo["K"][b, t].astype(float), rng)
            result.append(dict(body=body, depth=raw["depth"][at], appearance=raw["appearance"][at],
                               past=pads[episode, at[:, None] + np.arange(-memory, 0)],
                               future=pads[episode, at[:, None] + np.arange(horizon)],
                               change=np.arcsinh(np.where(good[..., None], change, 0)), valid=good,
                               points=points, relative=relative))
    return {k: torch.from_numpy(np.concatenate([r[k] for r in result])).float().to(device) for k in result[0]}


def losses(net, data):
    state = net.state(*(data[k] for k in ("body", "appearance", "depth", "past")))
    forecast = net.imagine(state, data["future"])[:, 1::2]
    lifted = net.lift(data["body"], data["depth"], data["points"])
    err = F.smooth_l1_loss(forecast, data["change"], reduction="none").sum(-1)
    valid = data["valid"]
    motion = (err * valid).sum() / valid.sum().clamp_min(1)
    space = F.smooth_l1_loss(lifted, data["relative"], reduction="none").sum(-1).mean()
    return motion, space


def fit(source, fields, device, steps, seed=243286):
    pads = np.load(source / "pads.npy")
    buttons = read(source / "config.json")["buttons"]
    edge = np.flatnonzero
    spans = [np.diff(np.r_[0, edge(t[1:, 0] != t[:-1, 0]) + 1, len(t)]) for t in pads]
    horizon = 2 * max(1, int(np.median(np.concatenate(spans)) / 2))
    memory = horizon // 2
    torch.manual_seed(seed)
    net = Motion(buttons, memory).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    held = np.arange(len(pads)) % 8 == 7
    train = examples(fields, pads, edge(~held), memory, horizon, 548423, device)
    if not all(v.isfinite().all() for v in train.values()) or not train["valid"].any():
        raise ValueError("insufficient valid visual measurements")
    for _ in range(steps):
        idx = torch.randint(len(train["body"]), (192,), device=device)
        cost = sum(losses(net, {k: v[idx] for k, v in train.items()}))
        opt.zero_grad(set_to_none=True)
        cost.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        schedule.step()
    if held.any():
        net.eval()
        with torch.no_grad():
            val = examples(fields, pads, edge(held), memory, horizon, 58920, device)
            print("reserved motion and surface loss", *(v.item() for v in losses(net, val)))
    return dict(weights=net.cpu().state_dict(), buttons=buttons, memory=memory, horizon=horizon, episodes=len(pads))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "fields", "out"):
        cli.add_argument("--"+key, type=Path, required=True)
    cli.add_argument("--steps", type=int, default=2200)
    cli.add_argument("--device", required=True)
    args = cli.parse_args()
    torch.save(fit(args.source, args.fields, args.device, args.steps), args.out)
