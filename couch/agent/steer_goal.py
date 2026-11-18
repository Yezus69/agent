import hashlib
import json

import torch
import torch.nn.functional as F

from couch.agent.one import CHUNK, GRID, GRID_APPEAR, GRID_FLOW, K, NB, STICK, pad32


def token_pair_features(current, goal):
    if current.ndim != 4 or current.shape[1:] != (*GRID, K) or goal.shape != current.shape:
        raise ValueError(f"expected two equally sized batches of {(*GRID, K)} native token maps")
    with torch.autocast(current.device.type, enabled=False):
        start = current.flatten(1, 2).float()
        end = goal.flatten(1, 2).float()
        rows, cols = [(torch.arange(n, device=start.device) + 0.5) / n for n in GRID]
        xy = torch.stack(torch.meshgrid(rows, cols, indexing="ij"), -1).reshape(-1, 2).flip(-1)
        similarity = 14 * (F.normalize(start, dim=-1) @ F.normalize(end, dim=-1).transpose(1, 2))
        matches = similarity.softmax(dim=2) * similarity.softmax(dim=1)

        def pool(x):
            return F.adaptive_avg_pool2d(x.reshape(len(x), *GRID, -1).permute(0, 3, 1, 2), (3, 3)).flatten(1)

        def flow(m):
            mass = m.sum(2, keepdim=True)
            delta = (m @ xy) / mass.clamp_min(1e-8) - xy
            delta = delta - (mass * delta).sum(1, keepdim=True) / mass.sum(1, keepdim=True).clamp_min(1e-8)
            return pool(torch.cat((delta, delta.abs(), mass), dim=-1))

        return torch.cat((flow(matches), flow(matches.transpose(1, 2)), pool((end - start) / 32)), dim=-1)


def _grid_design(features, screen, norm, context):
    z = ((features - norm[0]) / norm[1]).clamp(-5, 5)
    flow, appearance = z.split((GRID_FLOW, GRID_APPEAR), dim=1)
    z = torch.cat((flow / GRID_FLOW**0.5, appearance / GRID_APPEAR**0.5), dim=1)
    coords = (screen @ context[:-1] + context[-1]).clamp(-3, 3)
    multiplier = torch.cat((torch.ones_like(coords[:, :1]), 0.35 * coords), dim=1)
    return (multiplier[:, :, None] * z[:, None, :]).flatten(1)


@torch.no_grad()
def fit_token_goal(net, start_tokens, goal_tokens, assigned_sticks, stick_vectors, *, start_embeddings=None):
    start, goal, cells = map(torch.as_tensor, (start_tokens, goal_tokens, assigned_sticks))
    n, device = len(start), net.steer_grid_read.device
    if n < 5 or start.ndim != 4 or start.shape[1:] != (*GRID, K) or goal.shape != start.shape:
        raise ValueError("token goal fitting needs five or more matched native start and outcome screens")
    if cells.shape != (n,) or cells.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
        raise ValueError("expected one native integer stick index per observed pair")
    if cells.amin() < 0 or cells.amax() >= STICK:
        raise ValueError("native stick index outside the controller range")
    axes = torch.as_tensor(stick_vectors, device=device, dtype=torch.float32)
    if axes.shape != (STICK, 2) or not torch.isfinite(axes).all():
        raise ValueError(f"expected {STICK} finite adapter stick vectors with two components")
    if start_embeddings is not None:
        start_embeddings = torch.as_tensor(start_embeddings)
        if start_embeddings.shape != (n, net.d):
            raise ValueError("starting screen embeddings must match the samples and native encoder width")
    with torch.autocast(device.type, enabled=False):
        features = torch.cat([token_pair_features(s.to(device), g.to(device))
                              for s, g in zip(start.split(32), goal.split(32), strict=True)])
        screen = (torch.cat([net.gemb(s.to(device)) for s in start.split(32)]) if start_embeddings is None
                  else torch.as_tensor(start_embeddings, device=device))
        screen = F.normalize(screen.float(), dim=-1)
        if not torch.isfinite(features).all() or not torch.isfinite(screen).all():
            raise ValueError("token goal training requires finite screen features")
        centered = screen - screen.mean(0)
        _, _, axes_e = torch.linalg.svd(centered, full_matrices=False)
        pc = axes_e[:4].T
        projection = centered @ pc
        scale = projection.std(0, correction=0).clamp_min(.001)
        context = torch.cat((pc, (-screen.mean(0) @ pc - projection.mean(0))[None])) / scale
        stds = []
        for group in features.split((GRID_FLOW, GRID_APPEAR), dim=1):
            sd = group.std(0, correction=0)
            nonzero = sd[sd > 1e-5]
            floor = 1e-5 + .05 * torch.quantile(nonzero, .5) if len(nonzero) else 1e-5
            stds.append(sd.clamp_min(floor))
        norm = torch.stack((features.mean(0), torch.cat(stds)))
        basis = torch.cat((axes, axes.norm(dim=1, keepdim=True)), dim=1)
        basis = (basis - basis.mean(0)) / basis.std(0, correction=0).clamp_min(1e-7)
        y = basis[cells.to(device=device, dtype=torch.long)]
        y = y - y.mean(0)
        if not y.any():
            raise ValueError("token goal fitting requires distinct observed stick vectors")
        width = net.steer_grid_read.numel() // basis.shape[1]
        if n <= width:
            design = _grid_design(features, screen, norm, context)
            gram = design @ design.T
            gram.diagonal().add_(4 * gram.diagonal().mean().clamp_min(1e-12))
            read = design.T @ torch.linalg.solve(gram, y)
        else:
            gram = features.new_zeros((width, width))
            rhs = features.new_zeros((width, basis.shape[1]))
            for f, s, v in zip(features.split(256), screen.split(256), y.split(256), strict=True):
                design = _grid_design(f, s, norm, context)
                gram.addmm_(design.T, design)
                rhs.addmm_(design.T, v)
            gram.diagonal().add_(4 * (gram.trace() / n).clamp_min(1e-12))
            read = torch.linalg.solve(gram, rhs)
        if not torch.isfinite(read).all():
            raise ValueError("token goal fit produced non-finite controller weights")
        net.steer_grid_norm.copy_(norm)
        net.steer_grid_context.copy_(context)
        net.steer_grid_read.copy_(read.reshape_as(net.steer_grid_read))
        net.steer_grid_actions.copy_(basis)
        net.steer_grid_count.fill_(n)


def token_goal_scores(net, current_tokens, goal_tokens, current_e=None):
    if not net.steer_grid_count.item():
        raise ValueError("the native token goal controller has no fitted observations")
    shape = current_tokens.shape
    if len(shape) < 4 or shape[-3:] != (*GRID, K) or goal_tokens.shape != shape:
        raise ValueError("expected matching current and desired native token grids")
    if current_e is not None and current_e.shape != (*shape[:-3], net.d):
        raise ValueError("current screen embeddings must match the leading token dimensions")
    current = current_tokens.reshape(-1, *GRID, K)
    goal = goal_tokens.reshape_as(current)
    if not len(current):
        return net.steer_grid_read.new_empty((*shape[:-3], STICK))
    e = net.gemb(current) if current_e is None else current_e.reshape(len(current), net.d)
    with torch.autocast(current.device.type, enabled=False):
        screen = F.normalize(e.float(), dim=-1)
        scores = []
        for s, g, v in zip(current.split(32), goal.split(32), screen.split(32), strict=True):
            design = _grid_design(token_pair_features(s, g), v, net.steer_grid_norm, net.steer_grid_context)
            scores.append(design @ net.steer_grid_read.flatten(0, 1) @ net.steer_grid_actions.T)
        return torch.cat(scores).reshape(*shape[:-3], STICK)


def screen_basis(net, *, dynamics=True):
    signature = hashlib.sha256(json.dumps(net.cfg, sort_keys=True).encode())
    layers = ("enc.", "inp_", "blocks.", "norm.", "mem.", "mem_out.") + (("dyn.", "dyn2.") if dynamics else ("slopes",))
    for name, value in net.state_dict().items():
        if name.startswith(layers):
            signature.update(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return signature.hexdigest()


def rollout_states(net, h, pads):
    if pads.ndim != 3 or not pads.shape[1] or pads.shape[1] % CHUNK:
        raise ValueError("expected a whole number of controller chunks")
    first, second = h, h
    for action in pad32(pads).split(CHUNK, dim=1):
        first = net.dyn(first, action)
        second = net.dyn2(second, action)
    return first, second


def rollout_change(net, h, pads):
    first, second = rollout_states(net, h, pads)
    return (first.float() + second.float()) * 0.5 - h.float()


@torch.no_grad()
def imagined_tokens(net, h, pad, ticks):
    first, second = rollout_states(net, h, pad[:, None].expand(-1, ticks, -1))
    target = (net.dec(first).float() + net.dec(second).float()) * 16
    return target.round().clamp(-127, 127).to(torch.int8)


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
