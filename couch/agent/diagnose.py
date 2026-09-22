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


def diagnostic(output, source, steps, minutes, seeds, delayed=False):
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
               "probe": "delayed-outcome choice probe" if delayed else "immediate contextual choice",
               "legacy_max_stick_probability": math.exp(2 * BOUND) / (math.exp(2 * BOUND) + 24),
               "legacy_max_button_press": math.exp(2 * BOUND) / (9 + math.exp(2 * BOUND))}
    if delayed:
        results.update(delays={"success": 64, "wrong_choice": 8, "waiting_timeout": 128}, reversal_update=steps // 2,
                       failure_only_updates=10, limitation="Analytical terminal discount; no recurrent long-horizon credit or burn-in test.")
    for seed in seeds:
        for arm in (("positive_only", "signed") if delayed else ("legacy", "signed")):
            prior_kl = 0.02 if arm == "positive_only" else 0.1 if arm == "signed" else 0
            torch.manual_seed(seed)
            model = S1([25, 2], 300, direct=arm != "legacy").to(dev)
            opt = torch.optim.Adam(model.parameters(), lr=1e-4, eps=1e-5)
            h = torch.zeros(2, model.hidden, device=dev)
            history, reversal = [], {}
            old_score = lambda p: p[0, [0, 1], [0, 24]] * p[0, [0, 1], [25, 26]]
            for step in range(steps):
                if time.monotonic() - began > minutes * 60:
                    raise TimeoutError("diagnostic time limit")
                changed = delayed and step >= steps // 2
                label = ((act[..., 0] == (24 * (1 - context if changed else context))[None]) & (act[..., 1] == context[None])).float()
                data["label"], data["ret"] = label, label * (0.999 ** 63 if delayed else 1)
                outputs = model(x, h)
                expanded = tuple(u[:, context] if j < 6 else u[context] for j, u in enumerate(outputs))
                mu = expanded[2].detach()
                data["mu"], data["val"] = mu, expanded[3].detach()
                w = mu[..., :25].gather(-1, act[..., :1]).squeeze(-1) * mu[..., 25:].gather(-1, act[..., 1:]).squeeze(-1) / 2
                if delayed and steps // 2 <= step < steps // 2 + 10:
                    w = w * (1 - label)
                    w = w / w.sum().clamp_min(1e-8)
                loss, stats = objective(model, data, w, w, expanded)
                actor = stats[0]
                prior = prior_kl * (expanded[5] * w).sum() / w.sum().clamp_min(1)
                if arm == "positive_only":
                    lp = sum(p.clamp_min(1e-8).log().gather(-1, act[..., j, None]).squeeze(-1) for j, p in enumerate(expanded[2].split(model.factors, -1)))
                    weight = ((data["ret"] - expanded[3].detach() - 0.05) / 0.25).clamp(0, 4) * label
                    actor = -(weight * lp * w).sum() / w.sum().clamp_min(1) + prior
                    loss = loss - stats[0] + actor
                if delayed and step == steps // 2:
                    grad = torch.autograd.grad(actor - prior, outputs[1], retain_graph=True)[0]
                    reversal.update(old_choice_before=old_score(outputs[2]).detach().tolist(), failed_logit_gradient=grad[0, [0, 1], [0, 24]].detach().tolist())
                if not torch.isfinite(loss):
                    raise RuntimeError("nonfinite loss")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                opt.step()
                if delayed and step == steps // 2 + 9:
                    with torch.no_grad():
                        reversal["old_choice_after_failure_only"] = old_score(model(x, h)[2]).tolist()
                if step in (0, 9, 49, 199, steps // 2 - 1, steps // 2, steps // 2 + 9, steps - 1):
                    history.append({"step": step + 1, "expected_success": float((w * label).sum()), "loss": float(loss.detach())})
            with torch.no_grad():
                _, r, probs, value, _, _, _ = model(x, h)
                shuffled = model(dict(x, text=x["text"].flip(1)), h)[2]
                score = lambda p: p[0, [0, 1], [24, 0] if delayed else [0, 24]] * p[0, [0, 1], [25, 26]]
                success = score(probs)
                row = {"seed": seed, "arm": arm, "direct": model.direct, "prior_kl": prior_kl, "expected_success": success.tolist(),
                       "expected_return": (success * (0.999 ** 63 if delayed else 1)).tolist(), "reversal": reversal,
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
    parser.add_argument("--delayed", action="store_true")
    args = parser.parse_args()
    diagnostic(args.output, args.source, args.steps, args.minutes, [int(s) for s in args.seeds.split(",")], args.delayed)
