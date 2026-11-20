import torch

@torch.no_grad()
def plan_scores(model, skills, h, base, previous_pad, z_history, hypothesis=None, generator=None):
    from couch.agent.one import NB, policy
    n, count, span, draws = len(h), skills.choices, model.span, 4
    age = torch.arange(2 * span, device=h.device)
    state = h[:, None].expand(-1, len(age), -1)
    native = base[:, None].expand(-1, len(age), -1)
    logits = native[..., None, :] + skills.offsets(state, age, native)
    stick, buttons, switch = policy(logits)
    if generator is None:
        generator = torch.Generator(device=h.device).manual_seed(670051)
    noise = torch.rand(1, len(age), 1, 1, NB + 2, device=h.device, generator=generator)
    strata = torch.arange(draws, device=h.device).view(1, 1, draws, 1, 1) / draws
    u = (noise + strata).remainder(1)
    picked = (u[..., :1] > stick[:, :, None].cumsum(-1)).sum(-1, keepdim=True).clamp_max(stick.shape[-1] - 1)
    bits = u[..., 1:-1] < buttons[:, :, None]
    pads = torch.cat((picked, bits), -1).to(previous_pad.dtype)
    redraw = u[..., -1] < switch[:, :, None]
    last = torch.where(redraw, age[None, :, None, None] + 1, 0).cummax(1).values
    initial = previous_pad[:, None, None, None, :].expand(-1, 1, draws, count, -1)
    pads = torch.cat((initial, pads), 1).gather(1, last[..., None].expand_as(pads))
    blocks = pads.permute(0, 2, 3, 1, 4).unflatten(-2, (2, span))
    history = z_history[:, None, None].expand(n, draws, count, 3, model.width)
    ends = model.rollout(history, blocks)
    head = None if hypothesis is None else torch.as_tensor(hypothesis, device=h.device).expand(n).reshape(n, 1, 1, 1)
    score = model.utility(ends, head).mean(1).transpose(1, 2)
    return (score - score.mean(-1, keepdim=True)).flatten(1)
