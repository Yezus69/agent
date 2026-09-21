import argparse
import json
import math
import os
import time
from pathlib import Path

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np
import torch
import torch.nn.functional as F

from couch.agent.play import objective
from couch.agent.s1 import BOUND, S1


def diagnostic(output, source, steps, minutes, seeds):
    torch.set_num_threads(4)
    dev = torch.device("cuda")
    if "4090" not in torch.cuda.get_device_name(dev):
        raise RuntimeError(torch.cuda.get_device_name(dev))
    began = time.monotonic()
    x = {
        "patches": torch.ones(1, 2, 300, 768, device=dev),
        "gray": torch.zeros(1, 2, 2, 60, 80, dtype=torch.uint8, device=dev),
        "text": F.one_hot(torch.arange(2, device=dev), 768).float()[None],
        "target": torch.zeros(1, 2, 2, 773, device=dev),
        "meta": torch.zeros(1, 2, 3, device=dev),
        "prev_pad": torch.zeros(1, 2, 2, dtype=torch.long, device=dev),
        "prior": torch.zeros(1, 2, 27, device=dev),
        "open": torch.ones(1, 2, 27, device=dev),
    }
    x["prev_pad"][..., 0] = 12
    if source:
        from couch.agent.signals import Eyes
        from couch.agent.store import load
        frames = torch.as_tensor(np.stack(load(source, 0, 0, 499, 501)["frames"]), device=dev)
        eyes = Eyes(dev)
        x["patches"][:] = eyes(frames)[0][-1]
        x["gray"][:] = F.interpolate(frames.permute(0, 3, 1, 2).float().mean(1, keepdim=True), (60, 80), mode="area").round().to(torch.uint8)[:, 0].flip(0)
        del eyes
    context = torch.arange(2, device=dev).repeat_interleave(50)
    act = torch.cartesian_prod(torch.arange(25, device=dev), torch.arange(2, device=dev)).repeat(2, 1)[None]
    label = ((act[..., 0] == (24 * context)[None]) & (act[..., 1] == context[None])).float()
    data = {"act": act, "ret": label, "known": torch.ones_like(label), "label": label, "policy": torch.ones_like(label)}
    results = {"gpu": torch.cuda.get_device_name(dev), "steps": steps, "source": source, "arms": [],
               "legacy_max_stick_probability": math.exp(2 * BOUND) / (math.exp(2 * BOUND) + 24),
               "legacy_max_button_press": math.exp(2 * BOUND) / (9 + math.exp(2 * BOUND))}
    for seed in seeds:
        for direct in (False, True):
            torch.manual_seed(seed)
            model = S1([25, 2], 300, direct=direct).to(dev)
            opt = torch.optim.Adam(model.parameters(), lr=1e-4, eps=1e-5)
            h = torch.zeros(2, model.hidden, device=dev)
            history = []
            for step in range(steps):
                if time.monotonic() - began > minutes * 60:
                    raise TimeoutError("diagnostic time limit")
                outputs = model(x, h)
                expanded = tuple(u[:, context] if j < 6 else u[context] for j, u in enumerate(outputs))
                mu = expanded[2].detach()
                data["mu"], data["val"] = mu, expanded[3].detach()
                w = mu[..., :25].gather(-1, act[..., :1]).squeeze(-1) * mu[..., 25:].gather(-1, act[..., 1:]).squeeze(-1) / 2
                loss, stats = objective(model, data, w, w, expanded)
                if not torch.isfinite(loss):
                    raise RuntimeError("nonfinite loss")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                opt.step()
                if step in (0, 9, 49, 199, steps - 1):
                    history.append({"step": step + 1, "expected_success": float((w * label).sum()), "loss": float(loss.detach())})
            with torch.no_grad():
                _, r, probs, value, _, _, _ = model(x, h)
                shuffled = model(dict(x, text=x["text"].flip(1)), h)[2]
                score = lambda p: p[0, [0, 1], [0, 24]] * p[0, [0, 1], [25, 26]]
                success = score(probs)
                row = {"seed": seed, "direct": direct, "expected_success": success.tolist(),
                       "shuffled_success": score(shuffled).tolist(), "value": value[0].tolist(),
                       "press_on_command": float(probs[0, 1, 26]), "press_without_command": float(probs[0, 0, 26]),
                       "history": history}
            results["arms"].append(row)
            print(json.dumps(row), flush=True)
            Path(output).mkdir(parents=True, exist_ok=True)
            results["seconds"] = time.monotonic() - began
            (Path(output) / "report.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="runs/f2/diagnostic")
    parser.add_argument("--source")
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--minutes", type=float, default=2)
    parser.add_argument("--seeds", default="73,74,75")
    args = parser.parse_args()
    diagnostic(args.output, args.source, args.steps, args.minutes, [int(s) for s in args.seeds.split(",")])
