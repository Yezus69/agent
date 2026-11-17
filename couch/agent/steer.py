import torch

from couch.agent.one import CHUNK, STICK, pad32, sample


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
