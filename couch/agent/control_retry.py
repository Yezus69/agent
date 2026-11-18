from operator import index

import torch
import torch.nn.functional as F

from couch.agent.one import NB, STICK, pad32


def _projection(x):
    center = x.mean(0)
    z = x - center
    _, vectors = torch.linalg.eigh(z.T @ z)
    axes = vectors[:, -3:]
    spread = (z @ axes).square().mean(0).sqrt().clamp_min(.01)
    return torch.cat((axes, (-center @ axes)[None])) / spread


def _context(h, original, state):
    x = torch.cat((F.normalize(h.float(), dim=-1), pad32(original)), -1)
    projection = state["projection"].float()
    z = F.linear(x, projection[:-1].T, projection[-1])
    return F.pad(z.clamp(-3, 3), (1, 0), value=1)


def _ridge(x, y):
    gram = x.T @ x
    gram.diagonal().add_(.2 * gram.diagonal().mean().clamp_min(1.))
    factor = torch.linalg.cholesky(gram)
    return torch.cholesky_solve(x.T @ y[:, None], factor)[:, 0], factor


def _model(h, original, detour, before, outcome, body, shuffle=None):
    a, b = pad32(original), pad32(detour)
    repeat = (original == detour).all(1)
    hp, ap = _projection(F.normalize(h, dim=1)), _projection(a)
    projection = F.pad(torch.block_diag(hp[:-1], ap[:-1]), (0, 0, 0, 1))
    projection[-1] = torch.cat((hp[-1], ap[-1]))
    state = {"projection": projection}
    c = _context(h, original, state)
    location = before[repeat].mean()
    scale = before[repeat].std(correction=0).clamp_min(.01)
    nuisance = torch.cat((c, ((before - location) / scale).clamp(-4, 4)[:, None]), 1)
    base, _ = _ridge(nuisance[repeat], outcome[repeat])
    residual = outcome - nuisance @ base
    if shuffle is not None:
        residual = residual.clone()
        strata = torch.stack((body, original[:, 0]), 1)
        for key in strata.unique(dim=0):
            ix = (strata == key).all(1).nonzero().flatten()
            residual[ix] = residual[ix[torch.randperm(len(ix), generator=shuffle)]]
    change = (c[:, :, None] * (b - a)[:, None]).flatten(1)
    weights, factor = _ridge(change, residual)
    errors = residual - change @ weights
    groups, ix = body.unique(return_inverse=True)
    scores = torch.zeros(len(groups), len(weights)).index_add_(0, ix, change * errors[:, None])
    influence = torch.cholesky_solve(scores.T, factor)
    covariance = (influence @ influence.T) * (len(groups) / (len(groups) - 1))
    native_width = STICK + NB
    stick_support = torch.zeros(STICK, STICK, dtype=torch.int32)
    bit_support = torch.zeros(NB, 2, 2, dtype=torch.int32)
    control_support = torch.zeros(STICK, dtype=torch.int32)
    for group in groups:
        take = body == group
        pairs = (original[take, 0] * STICK + detour[take, 0]).unique()
        stick_support.flatten()[pairs] += 1
        control_support[original[take & repeat, 0].unique()] += 1
        channels = torch.arange(NB) * 4
        for_bit = channels + 2 * original[take, 1:] + detour[take, 1:]
        bit_support.flatten()[for_bit.unique()] += 1
    eigenvalues, axes = torch.linalg.eigh((b - a).T @ (b - a))
    null = axes[:, eigenvalues <= eigenvalues[-1].clamp_min(1.) * 1e-6]
    separable_stick = (null[:STICK, None] - null[None, :STICK]).square().sum(-1) < 1e-5
    separable_button = null[STICK:].square().sum(-1) < 1e-5
    state.update(weights=weights.reshape(-1, native_width),
                 covariance=covariance.reshape(c.shape[1], native_width, c.shape[1], native_width),
                 stick_support=(stick_support >= 2) & separable_stick,
                 button_support=(bit_support >= 2) & separable_button[:, None, None], control_support=control_support >= 2,
                 noise=errors[repeat].square().mean().sqrt().clamp_min(1e-5))
    return state, base, location, scale


def _advantages(h, original, state):
    c = _context(h, original, state)
    mean = c @ state["weights"].float()
    cov = torch.einsum("...i,iajb,...j->...ab", c, state["covariance"].float(), c)
    variance = cov.diagonal(dim1=-2, dim2=-1)
    old = original[..., 0].long()
    ix = old[..., None]
    effect = mean[..., :STICK] - mean.gather(-1, ix)
    cross = cov[..., :STICK, :STICK].gather(-1, ix[..., None].expand(*ix.shape[:-1], STICK, 1)).squeeze(-1)
    se = (variance[..., :STICK] + variance.gather(-1, ix) - 2 * cross).clamp_min(0).sqrt()
    s = (effect - 2 * se).clamp_min(0) * state["stick_support"][old]
    previous = original[..., 1:].long()
    direction = 1 - 2 * previous
    bit = (direction * mean[..., STICK:] - 2 * variance[..., STICK:].clamp_min(0).sqrt()).clamp_min(0)
    supported = state["button_support"][torch.arange(NB, device=h.device), previous, 1 - previous]
    bias = torch.cat((s, direction * bit * supported), -1)
    return bias * state["control_support"][old][..., None]


def retry_bias(h, original_pad, state_dict=None):
    if original_pad.shape != (*h.shape[:-1], NB + 1):
        raise ValueError("original_pad and native hidden states must share batch dimensions")
    if not state_dict:
        return h.new_zeros((*h.shape[:-1], STICK + NB))
    if state_dict["projection"].shape[0] != h.shape[-1] + STICK + NB + 1:
        raise ValueError("retry weights do not match the native hidden width")
    with torch.autocast(device_type=h.device.type, enabled=False):
        return (_advantages(h, original_pad, state_dict) / state_dict["noise"]).clamp(-3, 3).to(h.dtype)


def best_retry(bias, original):
    original = original.long()
    stick, buttons = original[..., :1], original[..., 1:]
    gains = torch.cat((bias[..., :STICK] - bias.gather(-1, stick), bias[..., STICK:] * (1 - 2 * buttons)), -1)
    gain, choice = gains.max(-1, keepdim=True)
    new_stick = torch.where((gain > 0) & (choice < STICK), choice, stick)
    toggle = (gain > 0) & (choice == STICK + torch.arange(NB, device=bias.device))
    return torch.cat((new_stick, buttons ^ toggle.long()), dim=-1)


def _lower(values):
    rng = torch.Generator().manual_seed(61027)
    sampled = values[torch.randint(len(values), (2000, len(values)), generator=rng)].mean(1)
    return [float(values.mean()), float(sampled.quantile(.025)), float(sampled.quantile(.975))]


@torch.no_grad()
def fit_retry(h, original_pad, detour_pad, before, after, body, *, randomized=None, pool_actuators=False, shuffle_seed=None,
              start=None, stream=None, span=0, assigned=None):
    h, a, b, before, after, group = [torch.as_tensor(v, device="cpu").detach()
                                      for v in (h, original_pad, detour_pad, before, after, body)]
    if h.ndim != 2 or h.shape[1] < 3 or a.shape != (len(h), NB + 1) or b.shape != a.shape:
        raise ValueError("expected native predecision h and two complete pads per retry")
    if any(v.shape != (len(h),) for v in (before, after, group)):
        raise ValueError("each A→B→A trial needs scalar before/after response and a body ID")
    integers = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
    if any(v.dtype not in integers for v in (a, b, group)):
        raise ValueError("native controller values and body IDs must be integers")
    if randomized is None:
        selected = torch.zeros(len(h), dtype=torch.bool)
    else:
        selected = torch.as_tensor(randomized, device="cpu")
        if selected.shape != (len(h),) or selected.dtype != torch.bool:
            raise ValueError("randomized must explicitly identify each experimentally assigned trial")
    admitted = selected
    assigned = admitted if assigned is None else torch.as_tensor(assigned, device="cpu")
    if assigned.dtype != torch.bool or assigned.shape != admitted.shape or (admitted & ~assigned).any():
        raise ValueError("delivered randomized retries must be a subset of all randomized assignments")
    if start is not None:
        start = torch.as_tensor(start, device="cpu")
        stream = torch.zeros_like(start) if stream is None else torch.as_tensor(stream, device="cpu")
        if (start.shape != group.shape or stream.shape != group.shape or start.dtype not in integers or
                stream.dtype not in integers or (start[assigned] < 0).any() or index(span) < 1):
            raise ValueError("expected a native decision tick, recording and positive response horizon")
        start, stream = start[assigned].long(), stream[assigned].long()
    h, a, b, before, after, group = [v[assigned] for v in (h, a, b, before, after, group)]
    admitted = admitted[assigned]
    h, a, b, before, after, group = h.float(), a.long(), b.long(), before.float(), after.float(), group.long()
    if any(not torch.isfinite(v).all() for v in (h, before, after)):
        raise ValueError("randomized trials need finite predecision states and both registered response measurements")
    for pad in (a, b):
        if ((pad[:, 0] < 0) | (pad[:, 0] >= STICK)).any() or ((pad[:, 1:] < 0) | (pad[:, 1:] > 1)).any():
            raise ValueError("native pad components outside their vocabulary")
    if ((a != b).sum(1) > 1).any():
        raise ValueError("a randomized retry must repeat or change one controller component")
    y = after - before
    report = dict(assigned=int(admitted.sum()), controls=int(((a == b).all(1) & admitted).sum()),
                  bodies=len(group[admitted].unique()), armed=False)
    if not admitted.any():
        return {}, {**report, "reason": "no explicitly randomized retry receipts"}
    if pool_actuators:
        return _families(a[admitted], b[admitted], y[admitted], group[admitted], report, shuffle_seed)
    weights, report = _validate(*(v[admitted] for v in (h, a, b, before, after, group)), report)
    if weights or start is None:
        return weights, report
    return _future_family(a, b, y, group, start, stream, span, admitted, report)


def _families(a, b, y, body, report, shuffle_seed):
    kind = torch.where((a == b).all(1), 0, torch.where(a[:, 0] != b[:, 0], 1, 2))
    groups, ix = body.unique(return_inverse=True)
    if shuffle_seed is not None:
        rng = torch.Generator().manual_seed(shuffle_seed)
        for g in range(len(groups)):
            rows = (ix == g).nonzero().flatten()
            kind[rows] = kind[rows[torch.randperm(len(rows), generator=rng)]]
    draws = F.one_hot(kind, 3).float()
    counts = torch.zeros(len(groups), 3).index_add_(0, ix, draws)
    sums = torch.zeros_like(counts).index_add_(0, ix, draws * y[:, None])
    report.update(family_counts=counts.sum(0).int().tolist(), family_means=(sums.sum(0) / counts.sum(0).clamp_min(1)).tolist())
    if ((counts > 0).sum(0) < 6).any():
        return {}, {**report, "reason": "insufficient independently randomized actuator families"}
    held_mean = ((sums.sum(0) - sums) / (counts.sum(0) - counts))[ix]
    corrected = held_mean + 3 * draws * (y[:, None] - held_mean)
    values = torch.zeros_like(counts).index_add_(0, ix, corrected) / counts.sum(1, keepdim=True)
    effects = [_lower(v) for v in (values[:, 1:] - values[:, :1]).T]
    gain = torch.tensor([max(0., effect[1]) for effect in effects])
    report.update(family_gain=effects, armed=bool(gain.any()))
    return ({"family_gain": gain} if report["armed"] else {}), report


def _future_family(a, b, y, body, start, stream, span, admitted, report):
    train_rows = []
    held = torch.zeros_like(admitted)
    recordings = torch.stack((stream, body), 1)
    for key in recordings.unique(dim=0):
        rows = (recordings == key).all(1).nonzero().flatten()
        rows = rows[start[rows].argsort()]
        if (start[rows][1:] == start[rows][:-1]).any():
            raise ValueError("duplicate retry at the same recording, body and decision tick")
        past, future = rows[:len(rows)//2], rows[len(rows)//2:]
        train_rows.append(past[admitted[past] & (start[past] + 2*span < start[future[0]] - span)])
        held[future] = True
    train = torch.cat(train_rows)
    check = dict(train=len(train), held=int(held.sum()), bodies=len(body[held].unique()))
    report = {**report, "future_family": check}
    if check["bodies"] < 30 or not len(train):
        return {}, report
    args = [v[train] for v in (a, b, y, body)]
    candidate, first = _families(*args, {}, None)
    sham, _ = _families(*args, {}, 26113490)
    if not candidate:
        return {}, report
    choice = 1 + int(candidate["family_gain"].argmax())
    control = 1 + int(sham["family_gain"].argmax()) if sham else 0
    check.update(family=choice, shuffled_family=control)
    means = torch.tensor(first["family_means"])
    kind = torch.where((a == b).all(1), 0, torch.where(a[:, 0] != b[:, 0], 1, 2))
    values = means + 3 * F.one_hot(kind, 3) * (y[:, None] - means)
    gain = values[:, choice, None] - values[:, [0, control]]
    for name, take in (("all_assigned", held), ("delivered", held & admitted)):
        groups, ix, counts = body[take].unique(return_inverse=True, return_counts=True)
        if len(groups) < 30 or any(len(body[take & (kind == c)].unique()) < 6 for c in (0, choice, control)):
            return {}, report
        per_body = torch.zeros(len(groups), 2).index_add_(0, ix, gain[take]) / counts[:, None]
        repeat, shuffled = map(_lower, per_body.T)
        check[name] = dict(rows=int(take.sum()), bodies=len(groups), vs_repeat=repeat, vs_shuffle=shuffled)
        if min(repeat[1], shuffled[1]) <= 0:
            return {}, report
    weights, full = _families(a[admitted], b[admitted], y[admitted], body[admitted], {}, None)
    if not weights or weights["family_gain"][choice-1] <= 0:
        return {}, report
    weights["family_gain"][torch.arange(len(weights["family_gain"])) != choice-1] = 0
    return weights, {**report, "armed": True, "reason": "pooled actuator verified on later randomized trials", "refit": full}


def _validate(h, a, b, before, after, group, report):
    repeat = (a == b).all(1)
    groups = group.unique()
    supported = [g for g in groups if repeat[group == g].any() and (~repeat[group == g]).any()]
    if len(supported) < 6:
        return {}, {**report, "reason": "need repeat and detour receipts on six distinct bodies"}
    rng = torch.Generator().manual_seed(99173)
    folds = groups[torch.randperm(len(groups), generator=rng)].tensor_split(min(5, len(groups)))
    y = after - before
    predicted = torch.zeros(len(y), 3)
    policy_gain = torch.zeros_like(y)
    exact = torch.zeros(len(y), dtype=torch.bool)
    offered = torch.zeros_like(exact)
    for fold in folds:
        held = torch.isin(group, fold)
        train = ~held
        if group[train & repeat].unique().numel() < 2 or group[train & ~repeat].unique().numel() < 2:
            return {}, {**report, "reason": "incomplete training folds"}
        args = [v[train] for v in (h, a, b, before, y, group)]
        for j, shuffle in enumerate((None, rng)):
            state, baseline, location, scale = _model(*args, shuffle=shuffle)
            c = _context(h[held], a[held], state)
            base = c @ baseline[:-1] + ((before[held] - location) / scale).clamp(-4, 4) * baseline[-1]
            delta = pad32(b[held]) - pad32(a[held])
            effect = (delta * (c @ state["weights"])).sum(1)
            predicted[held, 0] = base
            predicted[held, j + 1] = base + effect
            if j == 0:
                chosen = best_retry(retry_bias(h[held], a[held], state), a[held])
                active = (chosen != a[held]).any(1)
                match = (chosen == b[held]).all(1) & active
                expected_gain = ((pad32(chosen) - pad32(a[held])) * (c @ state["weights"])).sum(1)
                inv_prob = 3 * torch.where(chosen[:, 0] != a[held, 0], STICK - 1, NB)
                residual = y[held] - base
                policy_gain[held] = active * (expected_gain + match * inv_prob * (residual - expected_gain)
                                              - 3 * repeat[held] * residual)
                exact[held], offered[held] = match, active
    error = (predicted - y[:, None]).square()
    vs_control, vs_shuffle = [], []
    for g in supported:
        alternative = (group == g) & ~repeat
        vs_control.append((error[alternative, 0] - error[alternative, 1]).mean())
        vs_shuffle.append((error[alternative, 2] - error[alternative, 1]).mean())
    report.update(vs_control=_lower(torch.stack(vs_control)), vs_shuffle=_lower(torch.stack(vs_shuffle)),
                  recommendations=int(offered.sum()), exact_matches=int(exact.sum()), matched_bodies=len(group[exact].unique()),
                  policy_gain=_lower(torch.stack([policy_gain[group == g].mean() for g in groups])))
    if report["matched_bodies"] < 6:
        return {}, {**report, "reason": "insufficient held matches to the deployed policy"}
    if min(report[k][1] for k in ("vs_control", "vs_shuffle", "policy_gain")) <= 0:
        return {}, {**report, "reason": "body-held effect unresolved"}
    state, _, _, _ = _model(h, a, b, before, y, group)
    return state, {**report, "armed": True}


def _op_x(h, pad, pre, projection):
    raw = torch.cat((F.normalize(h.float(), dim=-1), pre.float().unsqueeze(-1)), dim=-1)
    axes = F.linear(raw, projection[:-1].T.float(), projection[-1].float()).clamp(-3, 3)
    return torch.cat((torch.ones_like(axes[..., :1]), axes, F.one_hot(pad[..., 0].long(), STICK).float()), -1)


def opportunity_arm(h, original_pad, pre_response, weights=None):
    shape = h.shape[:-1]
    if original_pad.shape != (*shape, NB+1) or pre_response.shape != shape:
        raise ValueError("native state, original pad and predecision response must share their batch shape")
    if not weights:
        return torch.full(shape, 3, device=h.device, dtype=torch.long)
    with torch.autocast(device_type=h.device.type, enabled=False):
        x = _op_x(h, original_pad, pre_response, weights["op_projection"])
        value = F.linear(x, weights["op_value"].float())
        var = torch.einsum("...i,aij,...j->...a", x, weights["op_cov"].float(), x)
        lower = value[..., :3] - value[..., 3:] - 2 * var.clamp_min(0).sqrt()
        supported = weights["op_support"].T[original_pad[..., 0].long()]
        gain, best = lower.masked_fill(~supported, -torch.inf).max(-1)
        return torch.where(gain > 0, best, 3)


def _op_model(h, pad, pre, arm, y, group, logged):
    groups, ix = group.unique(return_inverse=True)
    if any(len(group[arm == k].unique()) < 6 for k in logged):
        return None
    proj = h.new_zeros(h.shape[1]+2, 4)
    pca = _projection(F.normalize(h, dim=1))
    proj[:-2, :3], proj[-1, :3] = pca[:-1], pca[-1]
    spread = pre.std(correction=0).clamp_min(.01)
    proj[-2, -1], proj[-1, -1] = 1/spread, -pre.mean()/spread
    x = _op_x(h, pad, pre, proj)
    width = x.shape[1]
    value = x.new_zeros(4, width)
    influence = x.new_zeros(4, len(groups), width)
    for k in logged:
        take = arm == k
        features = x[take]
        value[k], factor = _ridge(features, y[take])
        errors = y[take] - features @ value[k]
        score = torch.zeros_like(influence[k]).index_add_(0, ix[take], features * errors[:, None])
        influence[k] = torch.cholesky_solve(score.T, factor).T
    contrast = influence[:3] - influence[3]
    cov = (contrast.transpose(1, 2) @ contrast) * (len(groups) / (len(groups)-1))
    covered = torch.stack((group, arm, pad[:, 0]), 1).unique(dim=0)
    support = (covered[:, 1]*STICK + covered[:, 2]).bincount(minlength=4*STICK).reshape(4, STICK) >= 2
    return dict(op_projection=proj, op_value=value, op_cov=cov, op_support=support[:3] & support[3])


@torch.no_grad()
def fit_opportunity(h, original_pad, pre_response, arm, outcome, body, start, stream, *, randomized, span, delivered=None):
    h, pad, pre, arm, y, group, start, stream, verified = [
        torch.as_tensor(v, device="cpu").detach() for v in (h, original_pad, pre_response, arm, outcome, body, start, stream, randomized)]
    if h.ndim != 2 or h.shape[1] < 3 or pad.shape != (len(h), NB+1):
        raise ValueError("expected predecision native states and original full pads")
    if any(v.shape != (len(h),) for v in (pre, arm, y, group, start, stream, verified)) or verified.dtype != torch.bool:
        raise ValueError("each trial requires a scalar outcome, predecision response and explicit assignment provenance")
    ints = (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64)
    if any(v.dtype not in ints for v in (pad, arm, group, start, stream)) or index(span) < 1:
        raise ValueError("expected integer controller, assignment, body, recording, native tick and positive response horizon")
    accepted = torch.ones_like(verified) if delivered is None else torch.as_tensor(delivered, device="cpu")
    if accepted.shape != verified.shape or accepted.dtype != torch.bool:
        raise ValueError("expected a verified-delivery flag for each opportunity")
    accepted = accepted[verified]
    h, pad, pre, arm, y, group, start, stream = [v[verified] for v in (h, pad, pre, arm, y, group, start, stream)]
    if (not all(v.isfinite().all() for v in (h, pre, y)) or ((arm < 0) | (arm > 3)).any() or (start < 0).any()
            or ((pad[:, 0] < 0) | (pad[:, 0] >= STICK)).any() or ((pad[:, 1:] != 0) & (pad[:, 1:] != 1)).any()):
        raise ValueError("invalid randomized continuation receipt")
    if torch.stack((stream.long(), group.long(), start.long()),1).unique(dim=0).shape[0] != len(start):
        raise ValueError("duplicate randomized continuation at the same body and native tick")
    return _op_evaluate(h.float(), pad.long(), pre.float(), arm.long(), y.float(), group.long(),
                        start.long(), stream.long(), span, (0, 1, 2, 3), accepted)


def _op_evaluate(h, pad, pre, arm, y, body, start, stream, span, logged, delivered=None):
    report = dict(armed=False, assigned=len(h), families=arm.bincount(minlength=4).tolist())
    if body.unique().numel() < 30:
        return {}, {**report, "reason": "need thirty distinct randomized bodies"}
    early = torch.zeros(len(h), dtype=torch.bool)
    late = torch.zeros_like(early)
    for worker in stream.unique():
        take = stream == worker
        ticks = start[take]
        cutoff = (ticks.max() + ticks.min()) // 2
        early[take], late[take] = ticks + 2*span < cutoff, ticks - span >= cutoff
    if len(body[late].unique()) < 30 or not early.any():
        return {}, {**report, "reason": "insufficient chronologically separate trials"}
    groups = body.unique()
    folds = groups[torch.randperm(len(groups), generator=torch.Generator().manual_seed(26117001))].tensor_split(5)
    choices = torch.full((len(h), 2), 3, dtype=torch.long)
    higher_pre = torch.zeros_like(late)
    higher_free = torch.zeros_like(late)
    gains = torch.zeros(len(h), 2)
    rng = torch.Generator().manual_seed(26113490)
    for fold in folds:
        member = torch.isin(body,fold)
        train, held = early & ~member, late & member
        if not held.any():
            continue
        higher_pre[held] = pre[held] >= pre[train].median()
        logged_arm = arm[train].clone()
        for col in range(2):
            if col:
                for g in body[train].unique():
                    ix = (body[train] == g).nonzero().flatten()
                    logged_arm[ix] = logged_arm[ix[torch.randperm(len(ix), generator=rng)]]
            weights = _op_model(h[train],pad[train],pre[train],logged_arm,y[train],body[train],logged)
            if weights is None:
                return {}, {**report, "reason": "insufficient treatment support in earlier training bodies"}
            choices[held,col] = opportunity_arm(h[held],pad[held],pre[held],weights)
            if col == 0:
                x = _op_x(h[held],pad[held],pre[held],weights["op_projection"])
                q = F.linear(x, weights["op_value"])
                earlier_x = _op_x(h[train],pad[train],pre[train],weights["op_projection"])
                higher_free[held] = q[:,3] >= (earlier_x @ weights["op_value"][3]).median()
        factual = F.one_hot(arm[held], 4)
        dr = q + len(logged) * factual * (y[held, None]-q)
        value = dr.gather(1,choices[held])
        gains[held] = value[:, :1] - torch.stack((dr[:, 3], value[:, 1]), 1)
    groups, ix, count = body[late].unique(return_inverse=True, return_counts=True)
    per = gains.new_zeros(len(groups),2).index_add_(0,ix,gains[late])/count[:,None]
    active = late & (choices[:,0] != 3)
    match = active & (choices[:,0] == arm)
    free = active & (arm == 3)
    report.update(earlier=int(early.sum()), held=int(late.sum()), held_bodies=len(groups),
                  exact_changes=int(match.sum()), matched_bodies=len(body[match].unique()), free_bodies=len(body[free].unique()),
                  chosen=choices[late,0].bincount(minlength=4).tolist(), shuffled=choices[late,1].bincount(minlength=4).tolist(),
                  lower_pre_choices=choices[late & ~higher_pre,0].bincount(minlength=4).tolist(),
                  upper_pre_choices=choices[late & higher_pre,0].bincount(minlength=4).tolist(),
                  vs_free=_lower(per[:,0]), vs_shuffle=_lower(per[:,1]))
    for name, rows in (("higher_ordinary_value",late & higher_free), ("lower_ordinary_value",late & ~higher_free)):
        sub, inv, counts = body[rows].unique(return_inverse=True, return_counts=True)
        if len(sub):
            by_body = gains.new_zeros(len(sub)).index_add_(0, inv, gains[rows,0])/counts
            report[name] = dict(rows=int(rows.sum()), proposals=int((active & rows).sum()), vs_free=_lower(by_body))
    if delivered is not None:
        take = delivered & late
        groups, ix, count = body[take].unique(return_inverse=True, return_counts=True)
        if len(groups) < 30:
            return {}, {**report, "reason": "insufficient later bodies with verified opportunity outcomes"}
        per = gains.new_zeros(len(groups), 2).index_add_(0, ix, gains[take]) / count[:, None]
        free, shuffle = map(_lower, per.T)
        report["delivered"] = dict(rows=int(take.sum()), bodies=len(groups), vs_free=free, vs_shuffle=shuffle)
        if min(free[1], shuffle[1]) <= 0:
            return {}, {**report, "reason": "advantage unresolved on delivered opportunities"}
    if min(report["matched_bodies"],report["free_bodies"]) < 6 or min(report["vs_free"][1],report["vs_shuffle"][1]) <= 0:
        return {}, {**report, "reason": "later whole-body advantage over ordinary and shuffled choices unresolved"}
    state = _op_model(h,pad,pre,arm,y,body,logged)
    state["op_support"] &= (choices[late,0].bincount(minlength=4)[:3] > 0)[:,None]
    if not (opportunity_arm(h, pad, pre, state) != 3).any():
        return {}, {**report, "reason": "refit found no supported changes to ordinary play"}
    return state, {**report, "armed": True}
