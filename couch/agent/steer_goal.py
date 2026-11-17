import torch
import torch.nn.functional as F

from couch.agent.one import CHUNK, pad32


def intended_change(net, h, pad):
    action = pad32(pad).unsqueeze(1).expand(-1, CHUNK, -1)
    first, second = h, h
    for _ in range(3):
        first = net.dyn(first, action)
        second = net.dyn2(second, action)
    return (first.float() + second.float()) * 0.5 - h.float()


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
