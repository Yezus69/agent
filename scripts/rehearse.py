import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from couch.adapter.base import CELLS
from couch.brain.rehearsal import RehearsalNet, decode, goal_code, vision


def data(paths, device, names=None):
    episodes = []
    goals = []
    for path in paths:
        frames = np.load(path / "frames.npy", mmap_mode="r")
        with np.load(path / "actions.npz") as z:
            pads = z["pads"]
            buttons = z["buttons"].astype(str).tolist()
            goal = str(z["goal"].astype(str).item())
        n = len(frames)
        if not n or frames.ndim != 4 or frames.shape[-1] != 3 or frames.dtype != np.uint8:
            raise ValueError(f"{path}: expected nonempty uint8 THWC RGB frames")
        if pads.shape != (n, len(buttons) + 1) or pads.dtype != np.uint8:
            raise ValueError(f"{path}: expected one uint8 stick and all buttons per frame")
        if (pads[:, 0] >= CELLS).any() or (pads[:, 1:] > 1).any():
            raise ValueError(f"{path}: invalid controller values")
        if names is None:
            names = buttons
        if len(set(buttons)) != len(buttons) or set(buttons) != set(names):
            raise ValueError(f"{path}: incompatible button set")
        pads = pads[:, [0, *(1 + buttons.index(b) for b in names)]]
        x = torch.cat([vision(frames[i:i + 256].copy(), device) for i in range(0, n, 256)])
        prev = torch.cat((x[:1], x[:-1]))
        task = goal_code(goal, device).expand(n, -1)
        episodes.append((x, prev, torch.arange(n, device=device), task, torch.as_tensor(pads, device=device)))
        goals.append(goal)
    return names, goals, tuple(torch.cat(part) for part in zip(*episodes, strict=True))


@torch.no_grad()
def errors(net, samples, batch):
    bad = []
    for chunk in zip(*(t.split(batch) for t in samples), strict=True):
        pred = decode(net(*chunk[:-1]))
        bad.append((pred != chunk[-1]).any(dim=1))
    return int(torch.cat(bad).sum().item())


def main():
    p = argparse.ArgumentParser(description="Compile own frame and pad episodes into a shared task-conditioned policy")
    p.add_argument("episodes", nargs="+", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--resume", type=Path)
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--jitter", type=int, default=0, help="maximum random tick offset during training")
    p.add_argument("--offset", type=int, default=0, help="initial elapsed ticks at deployment")
    args = p.parse_args()
    if min(args.epochs, args.batch) < 1 or args.jitter < 0:
        p.error("epochs and batch must be positive, jitter must be nonnegative")
    if args.out.exists() and any(args.out.iterdir()):
        p.error("use a fresh output directory")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    ck = torch.load(args.resume, weights_only=True, map_location="cpu") if args.resume else {}
    names, goals, samples = data(args.episodes, device, ck.get("buttons"))
    net = RehearsalNet(len(names)).to(device)
    if ck:
        net.load_state_dict(ck["model"])
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    n = len(samples[-1])
    config = dict(vars(args), buttons=names, goals=goals, frames=n)
    (args.out / "config.json").write_text(json.dumps(config, default=str, indent=2) + "\n")

    def save(name):
        payload = dict(model=net.state_dict(), buttons=names, goal=goals[0], offset=args.offset)
        tmp = args.out / f"{name}.tmp"
        torch.save(payload, tmp)
        tmp.replace(args.out / f"{name}.pt")

    save("start")
    best = n + 1
    for epoch in range(1, args.epochs + 1):
        net.train()
        for idx in torch.randperm(n, device=device).split(args.batch):
            x, prev, t, goal, target = (part[idx] for part in samples)
            if args.jitter:
                shift = torch.randint(-args.jitter, args.jitter + 1, t.shape, device=device)
                t = t + shift * (torch.rand(t.shape, device=device) < 0.5)
            logits = net(x, prev, t, goal)
            stick = F.cross_entropy(logits[:, :CELLS], target[:, 0].long())
            buttons = F.binary_cross_entropy_with_logits(logits[:, CELLS:], target[:, 1:].float(), reduction="sum")
            opt.zero_grad(set_to_none=True)
            (stick + buttons / len(idx)).backward()
            opt.step()
        schedule.step()
        net.eval()
        bad = errors(net, samples, args.batch)
        print(f"epoch={epoch} pad_errors={bad}/{n}", flush=True)
        if bad <= best:
            save("best")
            best = bad
    save("latest")


if __name__ == "__main__":
    main()
