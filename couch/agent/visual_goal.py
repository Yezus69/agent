import torch
from torch.nn import functional as F


class VisualGoal:
    def __init__(self, n, device, overlay=None):
        from couch.agent.one import GRID, K
        rows, cols = GRID
        y, x = torch.meshgrid(torch.arange(rows, device=device), torch.arange(cols, device=device), indexing="ij")
        self.cell = torch.stack((x, y), -1).reshape(-1, 2).float()
        self.window = (self.cell[:, None] - self.cell).abs().amax(-1)
        self.size = self.cell.new_tensor((cols, rows))
        self.xy = (self.cell + .5) / self.size
        self.overlay = None
        if overlay is not None:
            mask = torch.as_tensor(overlay, device=device)
            if mask.ndim == 2:
                mask = F.adaptive_max_pool2d(mask[None, None].float(), GRID)
            self.overlay = mask.reshape(rows * cols).bool()
        self.sides = torch.stack((y*cols+(x-1).clamp_min(0), y*cols+(x+1).clamp_max(cols-1),
                                  (y-1).clamp_min(0)*cols+x, (y+1).clamp_max(rows-1)*cols+x), -1).reshape(-1, 4)
        self.previous = torch.zeros(n, rows * cols, K, device=device)
        self.seen = torch.zeros(n, dtype=torch.bool, device=device)
        self.active = self.seen.clone()
        self.live = torch.zeros(n, 2, dtype=torch.bool, device=device)
        self.distinct = self.seen.clone()
        self.points = torch.zeros(n, 2, 2, device=device)
        self.source = torch.zeros(n, 2, K, device=device)
        self.pair = torch.zeros(n, 2, 10, device=device)
        self.choice = torch.zeros(n, dtype=torch.long, device=device)
        self.ids = torch.arange(rows * cols, device=device)
        self.body = torch.arange(n, device=device)

    @torch.no_grad()
    def tick(self, tokens, avatar_xy, present, new_long, long, reset, valid, h, scorer, generator, proposal=None, ground=None, alternative=None, nominate=None):
        raw = tokens.float().permute(0, 3, 1, 2)
        smooth = raw + F.avg_pool2d(raw, 3, stride=1, padding=1, count_include_pad=False)
        here = F.normalize(smooth.permute(0, 2, 3, 1).reshape_as(self.previous), dim=-1)
        present, new_long, long, reset, valid = [torch.as_tensor(x, device=here.device, dtype=torch.bool) for x in (present, new_long, long, reset, valid)]
        avatar = torch.as_tensor(avatar_xy, device=here.device).float()
        continuous = self.seen & valid & ~reset & long
        localized = present & avatar.isfinite().all(-1)
        self.active = self.active & continuous & ~new_long
        b = self.active.nonzero().flatten()
        if len(b):
            old = self.points[b]
            prev = self.previous[b].transpose(1, 2).reshape(len(b), raw.shape[1], *raw.shape[2:])
            tracked = F.grid_sample(prev, (2*old-1).unsqueeze(2), align_corners=False).squeeze(-1).transpose(1, 2)
            query = F.normalize(2*tracked + self.source[b], dim=-1)
            score = query @ here[b].transpose(-1, -2)
            dist = ((old[:, :, None] - self.xy) * self.size).abs().amax(-1)
            penalty = (.025 * dist).masked_fill(dist > 3, torch.inf)
            i = (score - penalty).argmax(-1)
            j = torch.arange(len(b), device=h.device)[:, None]
            desc = here[b][j, i]
            back = (desc @ self.previous[b].transpose(-1, -2) - penalty).argmax(-1)
            center = score.gather(-1, i[..., None])
            sides = score.gather(-1, self.sides[i]).unflatten(-1, (2, 2))
            lo, hi = sides.unbind(-1)
            offset = (.5 * (lo-hi) / (lo+hi-2*center).clamp_max(-1e-6)).clamp(-.5, .5)
            keep = (dist.gather(-1, back[..., None]).squeeze(-1) <= 1.5) & (center.squeeze(-1) > .5) & ((desc * self.source[b]).sum(-1) > .4)
            if self.overlay is not None:
                keep &= ~self.overlay[i]
            keep &= self.live[b]
            alternate = 1 - self.choice[b]
            keep[j[:, 0], alternate] &= i[:, 0] != i[:, 1]
            self.points[b] = torch.where(keep[..., None], self.xy[i] + offset / self.size, old)
            self.live[b] = keep
            self.active[b] = keep[j[:, 0], self.choice[b]]
        picked = torch.zeros_like(self.active)
        started = torch.zeros_like(self.active)
        logp = torch.zeros_like(self.active, dtype=torch.float32)
        lesson = None if ground is None else h.new_zeros((len(h), tokens.shape[-1] + 1), dtype=torch.float16)
        b = (continuous & localized & new_long).nonzero().flatten()
        if len(b):
            sim = self.previous[b] @ here[b].transpose(-1, -2)
            local = (sim - .025 * self.window).masked_fill(self.window > 3, -torch.inf)
            score, match = local.topk(2, dim=-2)
            best, second = score.unbind(-2)
            back = match[:, 0]
            margin = (best - second) / (1 - second).clamp_min(1e-5)
            matched = (local.argmax(-1).gather(1, back) == self.ids) & (best > .55) & (margin > .12)
            flow = self.cell - self.cell[back]
            support = F.avg_pool2d((flow * matched[..., None]).transpose(1, 2).reshape(len(b), 2, *raw.shape[2:]), 3, 1, 1)
            motion = (flow * support.flatten(2).transpose(1, 2)).sum(-1)
            relative = self.xy - avatar[b, None]
            distance = (relative * self.size).norm(dim=-1)
            world = motion > .15
            if self.overlay is not None:
                visual, at = sim.topk(2, dim=-2)
                unique = (at[:, 0] == back) & (visual[:, 0] - visual[:, 1] > .025)
                world = (world | unique) & ~self.overlay
            eligible = matched & world & (distance > 3)
            weight = best * margin * (1 + motion.clamp(0, 1)) / distance.clamp_min(1).square()
            features = F.normalize(tokens.flatten(1, 2)[b].float(), dim=-1)
            candidates = torch.cat((features[..., :8], relative), -1)
            log_weight = weight.clamp_min(1e-8).log()
            if proposal is not None:
                bonus = proposal(h[b], candidates)
                if bonus.shape != log_weight.shape:
                    raise ValueError("proposal must return one score per screen patch")
                log_weight = log_weight + bonus.float()
            if ground is not None:
                semantic, hint = ground(b, features)
                extra = semantic + hint
                log_weight = log_weight + extra
            def draw(mask, scores):
                noise = torch.rand(weight.shape, generator=generator, device=h.device).clamp_min(1e-7)
                return (scores - (-noise.log()).clamp_min(1e-7).log()).masked_fill(~mask, -torch.inf).argmax(-1)
            first = draw(eligible, log_weight)
            if nominate is not None:
                candidate = nominate(b, features, eligible, semantic)
                if candidate is not None:
                    cell, instruction = candidate
                    first = torch.where(cell >= 0, cell, first)
                    hint = hint + instruction
                    extra = extra + instruction
            batch = torch.arange(len(b), device=h.device)
            if alternative is None:
                other = eligible & ((relative * relative[batch, first, None]).sum(-1) < 0)
                second_weight = log_weight
            else:
                motor = alternative(b, self.xy)
                difference = (motor - motor[batch, first, None]).square().sum(-1)
                other = eligible & (difference > 1e-8)
                second_weight = log_weight + difference.clamp_min(1e-8).log()
            two, have = other.any(-1), eligible.any(-1)
            points = torch.stack((first, torch.where(two, draw(other, second_weight), first)), -1)
            b, points, two = b[have], points[have], two[have]
            if len(b):
                xy = self.xy[points]
                pair = candidates[have].gather(1, points[..., None].expand(-1, -1, candidates.shape[-1]))
                p = scorer(h[b], pair)
                if ground is not None:
                    shifts = extra[have].gather(1, points)
                    p = (p.log() + shifts).softmax(-1)
                    source = features[have].gather(1, points[..., None].expand(-1, -1, features.shape[-1]))
                    hint_pair = hint[have].gather(1, points)
                    lesson[b, :-1] = (source[:, 0] - source[:, 1]).half()
                    lesson[b, -1] = (hint_pair[:, 0] - hint_pair[:, 1]).half()
                p = torch.where(two[:, None], p, p.new_tensor([1., 0.]))
                choice = torch.multinomial(p, 1, generator=generator)
                self.points[b], self.source[b], self.pair[b] = xy, here[b[:, None], points], pair
                self.choice[b] = choice[:, 0]
                self.distinct[b], self.live[b, 0], self.live[b, 1] = two, True, two
                self.active[b], started[b], picked[b], logp[b] = True, True, two, p.gather(1, choice)[:, 0].log()
        self.previous, self.seen = here, valid.clone()
        active = self.active & localized
        points = self.points * active[:, None, None]
        other = 1 - self.choice
        return {"goal": points[self.body, self.choice], "other": points[self.body, other] * self.distinct[:, None], "active": active,
                "tracked": self.active, "other_valid": self.live[self.body, other] & active, "started": started, "singleton": active & ~self.distinct,
                "picked": picked, "index": self.choice * active, "pair": self.pair * active[:, None, None], "logp": logp, "comparison": lesson}
