import hashlib
import json

import torch
import torch.nn.functional as F

from couch.agent.one import CHUNK, NB, STICK, pad32


def screen_basis(net):
    signature = hashlib.sha256(json.dumps(net.cfg, sort_keys=True).encode())
    for name, value in net.state_dict().items():
        if name.startswith(("enc.", "inp_", "blocks.", "norm.", "mem.", "mem_out.", "dyn.", "dyn2.")):
            signature.update(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return signature.hexdigest()


def rollout_change(net, h, pads):
    if pads.ndim != 3 or not pads.shape[1] or pads.shape[1] % CHUNK:
        raise ValueError("expected a whole number of controller chunks")
    first, second = h, h
    for action in pad32(pads).split(CHUNK, dim=1):
        first = net.dyn(first, action)
        second = net.dyn2(second, action)
    return (first.float() + second.float()) * 0.5 - h.float()


def intended_change(net, h, pad):
    return rollout_change(net, h, pad[:, None].expand(-1, 3 * CHUNK, -1))


@torch.inference_mode()
def fit_screen_effect(net, h, start, end, pads, moments=None):
    n = len(h)
    if h.shape != (n, net.d) or start.shape != h.shape or end.shape != h.shape or n < 2:
        raise ValueError("expected matched start states and screen observations")
    if pads.ndim != 3 or pads.shape[0] != n or pads.shape[2] != NB + 1 or not pads.shape[1] or pads.shape[1] % CHUNK:
        raise ValueError("each outcome needs its actual outgoing controller sequence")
    controls = torch.as_tensor(pads)
    if controls.is_floating_point() or controls.is_complex() or controls[..., 0].amin() < 0 or controls[..., 0].amax() >= STICK:
        raise ValueError("expected native integer stick inputs")
    if not ((controls[..., 1:] == 0) | (controls[..., 1:] == 1)).all():
        raise ValueError("expected binary native buttons")
    device = net.screen_delta.device
    xx = torch.zeros(net.d, net.d, dtype=torch.float64, device=device)
    xy, yy = torch.zeros_like(xx), torch.zeros_like(xx)
    for i in range(0, n, 128):
        batch = slice(i, i + 128)
        x = rollout_change(net, torch.as_tensor(h[batch], device=device).float(), controls[batch].to(device)).double()
        begin = F.normalize(torch.as_tensor(start[batch], device=device).double())
        delta = F.normalize(torch.as_tensor(end[batch], device=device).double()) - begin
        xx.addmm_(x.T, x)
        xy.addmm_(x.T, delta)
        yy.addmm_(delta.T, delta)
    if moments is not None:
        if moments["span"] != pads.shape[1]:
            raise ValueError("combining screen-effect samples requires the same action horizon")
        xx = xx + moments["xx"].to(xx)
        xy = xy + moments["xy"].to(xy)
        yy = yy + moments["yy"].to(yy)
        n += moments["n"]
    moments = dict(n=n, span=pads.shape[1], xx=xx.cpu(), xy=xy.cpu(), yy=yy.cpu())
    gram = xx.clone()
    gram.diagonal().add_(.05 * gram.diagonal().mean().clamp_min(1e-12))
    read = torch.linalg.solve(gram, xy)
    cross = read.T @ xy
    covariance = yy - cross - cross.T + read.T @ xx @ read
    var, axes = torch.linalg.eigh((covariance + covariance.T) / (2 * n))
    metric = (axes * (var.clamp_min(0) + .25 * var.mean().clamp_min(1e-12)).rsqrt()) @ axes.T
    if not torch.isfinite(read).all() or not torch.isfinite(metric).all():
        raise ValueError("screen-effect fit produced non-finite weights")
    weights = {"screen_delta": read.to(net.screen_delta), "steer_metric": metric.to(net.steer_metric),
               "steer_chunks": net.steer_chunks.new_tensor(pads.shape[1] // CHUNK)}
    return weights, moments


@torch.no_grad()
def stick_effects(net, h, past):
    batch = len(h)
    pads = past[:, None].expand(-1, STICK, -1, -1).clone()
    pads[..., 0] = torch.arange(STICK, device=h.device)[None, :, None]
    predicted = rollout_change(net, h.repeat_interleave(STICK, dim=0), pads.flatten(0, 1))
    return (predicted @ net.screen_delta).reshape(batch, STICK, net.d).float()


@torch.no_grad()
def proposed_screen(net, h, e, pad):
    change = intended_change(net, h, pad) - net.steer_center.float()
    delta = (change @ net.steer_target[:-1]).float() + net.steer_target[-1].float()
    return F.normalize(e.float() + delta, dim=-1)


@torch.inference_mode()
def fit_intent(net, h, start, goal, pad):
    if len(h) < 2 or any(len(x) != len(h) for x in (start, goal, pad)):
        raise ValueError("intent fitting needs matching states, endpoints and nine-tick held pads")
    device = net.screen_delta.device
    h, pad = torch.as_tensor(h), torch.as_tensor(pad)
    change = torch.cat([intended_change(net, s.to(device).float(), p.to(device)) for s, p in zip(h.split(96), pad.split(96))])
    center = change.mean(0)
    change = change - center
    target = torch.as_tensor(goal, device=device).float() - torch.as_tensor(start, device=device).float()
    bias = target.mean(0)
    gram = change.T @ change
    gram.diagonal().add_(0.05 * gram.trace().clamp_min(1e-6) / len(gram))
    mat = torch.linalg.solve(gram, change.T @ (target - bias))
    return {"steer_target": torch.cat([mat, bias[None]]), "steer_center": center, "steer_scale": center.new_tensor([1., 0.])}
