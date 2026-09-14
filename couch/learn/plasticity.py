import torch
from torch import nn


def _heads(student):
    return {"actor": [*student.actor.trunk, student.actor.out], "v1": list(student.v1), "v2": list(student.v2)}


def layers(student):
    return {
        f"{name}.{i}": (head[i], head[i + 2], head[i + 3])
        for name, head in _heads(student).items()
        for i in range(0, len(head) - 1, 3)
    }


def _rank(x):
    if not torch.isfinite(x).all():
        return float("nan")
    scale = x.abs().max()
    if not scale:
        return 0.0
    singular = torch.linalg.svdvals(x.float() / scale)
    p = singular / singular.sum()
    return float((-(p * p.clamp_min(torch.finfo(p.dtype).tiny).log()).sum()).exp())


@torch.no_grad()
def observe(student, x, threshold):
    masks, fractions, actor = {}, {}, None
    finite = torch.isfinite(x).all()
    for name, head in _heads(student).items():
        activation = x.to(head[0].weight.dtype)
        for i, module in enumerate(head[:-1]):
            activation = module(activation)
            if isinstance(module, nn.RMSNorm):
                finite &= torch.isfinite(activation).all()
                key = f"{name}.{i - 2}"
                activity = activation.float().abs().mean(0)
                mean = activity.mean()
                masks[key] = (activity < threshold * mean) | (mean == 0)
                fractions[key] = float(masks[key].float().mean())
                if name == "actor":
                    actor = activation
    return masks, dict(
        plasticity_dormant=sum(float(mask.sum()) for mask in masks.values()) / sum(m.numel() for m in masks.values()),
        plasticity_rank=_rank(actor) if finite else float("nan"),
        plasticity_layers=fractions,
        plasticity_samples=len(x),
    )


def _clear(opt, parameter, index=...):
    for optimizer in opt.values():
        state = optimizer.state.get(parameter, {})
        for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
            if key in state:
                state[key][index] = 0


@torch.no_grad()
def recycle(student, opt, masks):
    selected = [(modules, masks[name]) for name, modules in layers(student).items() if name in masks]
    for (incoming, norm, _), mask in selected:
        bound = incoming.in_features**-0.5
        incoming.weight[mask] = torch.empty_like(incoming.weight[mask]).uniform_(-bound, bound)
        incoming.bias[mask], norm.weight[mask] = 0, 1
        for parameter in (incoming.weight, incoming.bias, norm.weight):
            _clear(opt, parameter, mask)
    for (_, _, outgoing), mask in selected:
        outgoing.weight[:, mask] = 0
        _clear(opt, outgoing.weight, (slice(None), mask))
    return sum(int(mask.sum()) for _, mask in selected)


@torch.no_grad()
def reset_heads(student, opt, last_layers, actor_bias):
    if last_layers < 0:
        raise ValueError("last_layers must be nonnegative")
    count = 0
    for name, head in _heads(student).items():
        indices = [i for i, module in enumerate(head) if isinstance(module, nn.Linear)]
        for i in indices[max(0, len(indices) - last_layers) :]:
            linear = head[i]
            if i == len(head) - 1:
                nn.init.normal_(linear.weight, std=0.01)
                linear.bias.copy_(actor_bias) if name == "actor" else linear.bias.zero_()
            else:
                linear.reset_parameters()
                head[i + 2].weight.fill_(1)
                _clear(opt, head[i + 2].weight)
            for parameter in linear.parameters():
                _clear(opt, parameter)
            count += 1
    return count
