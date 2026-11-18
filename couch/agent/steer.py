import math

import torch

from couch.agent.one import CHUNK, STICK, pad32, sample


@torch.no_grad()
def fit_native_intent(net, hidden_states, button_histories, chosen_directions, support_gate, stick_outcomes,
                      *, scale=None, previous_delta=None):
    head = net.pi[2]
    device = head.weight.device
    if net.intent_folded:
        if previous_delta is not None:
            raise ValueError("the checkpoint already records its folded intent delta")
        previous_delta = -net.intent_stick[0]
    elif previous_delta is not None:
        previous_delta = torch.as_tensor(previous_delta, device=device)
        if previous_delta.shape != net.intent_stick.shape[1:] or not torch.isfinite(previous_delta).all():
            raise ValueError("previous_delta must contain finite (stick choices, actor features + bias) coefficients")
    elif net.intent_stick.any():
        raise ValueError("refitting an unmarked intent checkpoint needs its actual previous_delta")
    hidden_states = torch.as_tensor(hidden_states)
    if hidden_states.ndim != 2 or hidden_states.shape[1] != net.pi[0].in_features or not len(hidden_states):
        raise ValueError("hidden_states must have shape (samples, trunk width) with at least one sample")
    samples = len(hidden_states)
    button_histories = torch.as_tensor(button_histories)
    if button_histories.shape != (samples, net.eff.in_features):
        raise ValueError("button_histories must have shape (samples, flattened button history width)")
    dtype = torch.float64 if head.weight.dtype == torch.float64 else torch.float32
    directions, gate, outcomes = (torch.as_tensor(t, device=device, dtype=dtype)
                                  for t in (chosen_directions, support_gate, stick_outcomes))
    if directions.shape != (samples, 2) or gate.shape != (samples,) or outcomes.shape != (STICK, 2):
        raise ValueError(f"expected chosen_directions (samples, 2), support_gate (samples,), "
                         f"and stick_outcomes ({STICK}, 2)")
    if not all(torch.isfinite(t).all() for t in (hidden_states, button_histories, directions, gate, outcomes)):
        raise ValueError("intent fit inputs must be finite")
    if (gate < 0).any() or (gate > 1).any():
        raise ValueError("support_gate must be between zero and one")
    if scale is None and not (gate > 0.9).any():
        raise ValueError("automatic scale needs calibration samples with support_gate above 0.9")
    if scale is not None and (not math.isfinite(scale) or scale < 0):
        raise ValueError("scale must be finite and nonnegative")

    batches = zip(hidden_states.split(1024), button_histories.split(1024), strict=True)
    features = torch.cat([net.pi[1](net.pi[0](h.to(head.weight)) + net.eff(b.to(head.weight))) for h, b in batches])
    features = features.to(dtype)
    design = torch.cat([features, features.new_ones((samples, 1))], dim=1)
    weights = 1 + gate[:, None]
    gram = design.T @ (weights * design)
    gram.diagonal().add_(0.0004 * gram.diagonal()[:-1].mean())

    def solve(target):
        centered = target - target.mean(-1, keepdim=True)
        return torch.linalg.solve(gram, design.T @ (weights * (gate[:, None] * centered))).T

    delta = solve(directions @ outcomes.T)
    if scale is None:
        correction = features @ delta[:, :-1].T + delta[:, -1]
        scale = min(18.0, float(1.2 / correction[gate > 0.9].std(1).median().clamp_min(0.01)))
    delta = delta * scale
    basis = torch.stack([-delta, solve(outcomes[:, 0]) * scale, solve(outcomes[:, 1]) * scale]).to(net.intent_stick)
    change = -basis[0]
    if previous_delta is not None:
        change = change - previous_delta.to(change)
    weight = head.weight[:STICK] + change[:, :-1].to(head.weight)
    bias = head.bias[:STICK] + change[:, -1].to(head.bias)
    if not all(torch.isfinite(t).all() for t in (basis, weight, bias)):
        raise ValueError("intent fit produced non-finite weights")
    head.weight[:STICK].copy_(weight)
    head.bias[:STICK].copy_(bias)
    net.intent_stick.copy_(basis)
    net.intent_folded.fill_(True)
    return float(scale)


@torch.no_grad()
def steer_scores(net, read, h, current, goal, pads):
    batch, count = pads.shape[:2]
    start = h.repeat_interleave(count, 0)
    action = pad32(pads.flatten(0, 1)).unsqueeze(1).expand(-1, CHUNK, -1)
    first, second = net.dyn(start, action), net.dyn2(start, action)
    change = (first.float() + second.float()) * 0.5 - start.float()
    predicted = (change @ read).float().reshape(batch, count, -1)
    requested = (goal.float() - current.float()).unsqueeze(1)
    return -(predicted - requested).square().sum(-1)


@torch.no_grad()
def steer_pad(net, read, h, current, goal, logits, prev, gen, candidates=8, goal_proposals=None, nominal=None):
    if goal_proposals is None:
        goal_proposals = (candidates - 1) // 2
    if not 0 <= goal_proposals <= candidates - 1 or candidates < 2:
        raise ValueError("steering needs at least two candidates including the previous pad")
    if len(h) == 0:
        return prev.to(torch.uint8)
    draws = candidates - 1
    ls = logits[:, None].expand(-1, draws - goal_proposals, -1)
    if goal_proposals:
        conditioned = torch.cat((net.gout(h, goal)[..., :STICK], logits[..., STICK:]), dim=-1)
        ls = torch.cat((ls, conditioned[:, None].expand(-1, goal_proposals, -1)), dim=1)
    pads = torch.cat((sample(ls, gen), prev[:, None].to(torch.uint8)), dim=1)
    if nominal is not None:
        replace = max(0, draws - goal_proposals - 1)
        pads = torch.cat((nominal[:, None].to(pads), pads[:, :replace], pads[:, replace + 1:]), dim=1)
    best = steer_scores(net, read, h, current, goal, pads).argmax(1)
    return pads[torch.arange(len(h), device=h.device), best]
