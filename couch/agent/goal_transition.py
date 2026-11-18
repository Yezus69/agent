import torch
import torch.nn.functional as F

from couch.agent.one import NB, STICK


def fit(start_gid, end_gid, previous_pad, drawn_pad, *, body, stick_vectors, shuffle=False, seed=0):
    start, end, before, after, groups = [torch.as_tensor(x, device="cpu").detach()
                                        for x in (start_gid, end_gid, previous_pad, drawn_pad, body)]
    if start.ndim != 1 or end.shape != start.shape or groups.shape != start.shape:
        raise ValueError("each controller draw needs a starting goal, an observed ending goal and a body")
    if before.shape != (len(start), NB + 1) or after.shape != before.shape:
        raise ValueError("previous_pad and drawn_pad must contain one complete native pad per draw")
    if any(x.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
           for x in (start, end, before, after, groups)):
        raise ValueError("goal IDs, body IDs and native pads must be integers")
    if (start < 0).any() or (end < 0).any():
        raise ValueError("fit only admits observations with known nonnegative goal IDs")
    for pad in (before, after):
        if ((pad[:, 0] < 0) | (pad[:, 0] >= STICK)).any() or ((pad[:, 1:] != 0) & (pad[:, 1:] != 1)).any():
            raise ValueError("native controller values are outside their vocabulary")
    xy = torch.as_tensor(stick_vectors, dtype=torch.float32, device="cpu").detach()
    if xy.shape != (STICK, 2) or not torch.isfinite(xy).all():
        raise ValueError("stick_vectors must contain two finite coordinates per native stick")
    sticks = torch.cat((xy, xy.norm(dim=1, keepdim=True)), dim=1)
    a = torch.cat((sticks[after[:, 0].long()], after[:, 1:].float()), dim=1)
    b = torch.cat((sticks[before[:, 0].long()], before[:, 1:].float()), dim=1)
    features = torch.cat((a, a - b), dim=1)
    if shuffle:
        rng = torch.Generator().manual_seed(seed)
        end = end.clone()
        strata = torch.stack((start.long(), groups.long()), 1)
        for key in torch.unique(strata, dim=0):
            row = (strata == key).all(1).nonzero().flatten()
            end[row] = end[row[torch.randperm(len(row), generator=rng)]]
    pairs = torch.stack((start, end), 1).long()
    fitted, stick_tables, button_tables = [], [], []
    for edge in pairs[start != end].unique(dim=0):
        source = start == edge[0]
        hit, bodies, values = end[source] == edge[1], groups[source], features[source]
        if hit.all():
            continue
        best, split = -1., None
        for col, v in enumerate(values.T):
            u = v.unique()
            for cut in (u[1:] + u[:-1]) * .5:
                high = v > cut
                if min(int(high.sum()), int((~high).sum())) < 20:
                    continue
                if min(bodies[high].unique().numel(), bodies[~high].unique().numel()) < 6:
                    continue
                counts = torch.stack(((hit & high).sum(), (~hit & high).sum(),
                                      (hit & ~high).sum(), (~hit & ~high).sum())).double() + .5
                yes, no, other_yes, other_no = counts
                evidence = abs((yes / no).log() - (other_yes / other_no).log()) / counts.reciprocal().sum().sqrt()
                if evidence > best:
                    best = float(evidence)
                    split = col, cut, (yes / (yes + no)).log(), (other_yes / (other_yes + other_no)).log()
        if split is None or best == 0:
            continue
        col, cut, log_high, log_low = split
        number = col % a.shape[1]
        sticks_out = torch.zeros(STICK, STICK)
        buttons_out = torch.zeros(NB, 2, 2)
        values = sticks[:, number] if number < 3 else torch.arange(2)
        candidates = values[None, :] - (values[:, None] if col >= a.shape[1] else torch.zeros_like(values[:, None]))
        table = torch.where(candidates > cut, log_high, log_low).float()
        table -= table.mean(1, keepdim=True)
        if number < 3:
            sticks_out.copy_(table)
        else:
            buttons_out[number - 3].copy_(table)
        fitted.append(edge)
        stick_tables.append(sticks_out)
        button_tables.append(buttons_out)
    if not fitted:
        return pairs[:0], torch.empty(0, STICK, STICK), torch.empty(0, NB, 2, 2)
    return torch.stack(fitted), torch.stack(stick_tables), torch.stack(button_tables)


def apply(logits, h, previous_pad, gid, read, edges, stick, buttons):
    if logits.shape != (*h.shape[:-1], STICK + NB) or previous_pad.shape != (*h.shape[:-1], NB + 1):
        raise ValueError("controller logits, native state and previous pad must share batch dimensions")
    if read.ndim != 2 or read.shape[1] != h.shape[-1] + 1:
        raise ValueError("read must have one affine row for unknown and one per recognized goal")
    if edges.shape != (len(edges), 2) or stick.shape != (len(edges), STICK, STICK) or buttons.shape != (len(edges), NB, 2, 2):
        raise ValueError("expected aligned goal edges, stick tables and button tables")
    requested = torch.as_tensor(gid, device=h.device)
    if requested.ndim != 0 and requested.shape != h.shape[:-1]:
        raise ValueError("gid must be scalar or match the native state batch dimensions")
    if not len(read):
        return logits, torch.zeros(h.shape[:-1], device=h.device, dtype=torch.bool)
    with torch.autocast(device_type=h.device.type, enabled=False):
        current = F.linear(h.float(), read[:, :-1].float(), read[:, -1].float()).argmax(-1) - 1
    achieved = (current >= 0) & (current == requested)
    if not len(edges):
        return logits, achieved
    match = (current[..., None] == edges[:, 0]) & (requested[..., None] == edges[:, 1])
    edge = match.long().argmax(-1)
    old = previous_pad.long()
    s = stick[edge, old[..., 0]]
    channel = torch.arange(NB, device=h.device)
    b = buttons[edge[..., None], channel, old[..., 1:]]
    correction = torch.cat((s, b[..., 1] - b[..., 0]), -1).to(logits)
    actionable = match.any(-1)
    return torch.where(actionable.unsqueeze(-1), logits + correction, logits), achieved | actionable


@torch.no_grad()
def fit_observations(net, known, batch, shuffle_seed=None):
    names = batch["names"].tolist()
    if not isinstance(names, list) or not names or any(not isinstance(s, str) or not s.strip() for s in names) or len(set(names)) != len(names):
        raise ValueError("training names must be distinct, nonempty strings")
    goals = [*known, *(s for s in names if s not in known)]
    if len(known) > len(net.words) or len(net.steer_task_read) > len(known) + 1:
        raise ValueError("checkpoint goal names do not match its stored weights")
    words = torch.as_tensor(batch["goal_words"]).float()
    if words.shape != (len(names), net.words.shape[1]) or not words.isfinite().all():
        raise ValueError("each observed goal needs its language embedding")
    ids = torch.tensor([goals.index(s) for s in names], dtype=torch.long)
    h = torch.as_tensor(batch["hidden_states"]).float()
    label = torch.as_tensor(batch["observed_goal"])
    if h.ndim != 2 or h.shape != (label.numel(), net.d) or label.ndim != 1 or not h.isfinite().all():
        raise ValueError("each observed goal needs a finite hidden state")
    classes = torch.arange(len(names) + 1)
    if label.is_floating_point() or not torch.equal((label.long() + 1).unique(), classes):
        raise ValueError("observations must include background (-1) and every named class")
    y = label.long() + 1
    x = F.pad(h, (0, 1), value=1)
    weight = len(y) / (len(classes) * y.bincount()[y])
    xt = x.T * weight
    gram = xt @ x
    gram.diagonal().add_(.002 * gram.diagonal().mean())
    read = torch.linalg.solve(gram, xt @ F.one_hot(y, len(classes)).float()).T.contiguous()
    background = F.linear(x[y == 0], read)
    read[1:, -1] -= torch.quantile(background[:, 1:].amax(1) - background[:, 0], .999)
    old = net.steer_task_read.cpu()
    stored = (old[0] if len(old) else read[0]).expand(len(goals) + 1, -1).clone()
    if len(old):
        stored[:len(old)] = old
        read = (read - read[0]) + old[0]
    stored[ids + 1] = read[1:]
    source, target = (torch.as_tensor(batch[k]) for k in ("start_gid", "end_gid"))
    if any(i.is_floating_point() or (i < 0).any() or (i >= len(names)).any() for i in (source, target)):
        raise ValueError("controller outcomes must index the observed goal names")
    edges, stick, buttons = fit(ids[source.long()], ids[target.long()], batch["previous_pad"], batch["drawn_pad"],
                                body=batch["body"], stick_vectors=batch["stick_vectors"],
                                shuffle=shuffle_seed is not None, seed=shuffle_seed or 0)
    prior = net.steer_task_edges.cpu()
    keep = ~torch.isin(prior, ids).all(1)
    edges = torch.cat((prior[keep], edges))
    stick = torch.cat((net.steer_task_stick.cpu()[keep], stick))
    buttons = torch.cat((net.steer_task_buttons.cpu()[keep], buttons))
    net.set_transitions(stored, edges, stick, buttons)
    for i, name in enumerate(names):
        if name not in known:
            net.words[ids[i]].copy_(words[i])
    return goals
