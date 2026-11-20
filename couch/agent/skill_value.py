import torch
from torch import nn
from torch.nn import functional as F


class SkillValue(nn.Module):
    hypotheses = 4

    def __init__(self, d, prices=(50., .1)):
        super().__init__()
        self.q = nn.Sequential(nn.Linear(d, 128), nn.GELU(), nn.Linear(128, 16 * (1 + self.hypotheses)))
        nn.init.zeros_(self.q[-1].weight)
        nn.init.zeros_(self.q[-1].bias)
        self.register_buffer("weight", torch.zeros(d))
        self.register_buffer("prices", torch.tensor(prices))

        gen = torch.Generator().manual_seed(42017)
        self.register_buffer("random_prior", torch.randn(d, self.hypotheses // 2 * 16, generator=gen) / d ** .5)

    def components(self, h):
        h = h.detach().float()
        raw = self.q(h).float().unflatten(-1, (1 + self.hypotheses, 16))
        projection = (F.layer_norm(h, (h.shape[-1],)) @ self.random_prior).tanh()
        prior = projection.unflatten(-1, (self.hypotheses // 2, 16))
        prior = torch.stack((prior, -prior), -2).flatten(-3, -2)
        return raw[..., 0, :], raw[..., 1:, :] + self.prices[1] * prior

    def forward(self, h):
        win, progress = self.components(h)
        return self.prices[0] * win.clamp(0, 1) + progress.mean(-2)

    def potential(self, e):
        return (F.layer_norm(e.detach().float(), (self.weight.numel(),)) @ self.weight).tanh()

    @staticmethod
    def prior(h, skills):
        p = skills.choose(h)
        return torch.cat((.8 * p, .2 * p), -1)

    def choose(self, h, skills, hypothesis=None):
        p = self.prior(h, skills)
        win, progress = self.components(h)
        if hypothesis is None:
            local = progress.mean(-2)
        else:
            index = torch.broadcast_to(torch.as_tensor(hypothesis, device=h.device).long(), h.shape[:-1])
            local = progress.gather(-2, index[..., None, None].expand(*index.shape, 1, 16)).squeeze(-2)
        score = self.prices[0] * win.clamp(0, 1) + local
        return (p.clamp_min(1e-8).log() + score.detach() / self.prices[1].clamp_min(.1)).softmax(-1)

    def membership(self, e):
        bits = e[:, :8].detach().half().contiguous().view(torch.int16).long()
        primes = bits.new_tensor((1031, 1361, 1597, 2039, 2857, 3643, 4391, 4937))
        key = (bits * primes).sum(-1) & 0xffffffff
        key = ((key ^ (key >> 16)) * 0x45d9f3b) & 0xffffffff
        key = key ^ (key >> 16)
        members = ((key[:, None] >> torch.arange(self.hypotheses, device=e.device)) & 1).bool()
        fallback = F.one_hot((key >> self.hypotheses) % self.hypotheses, self.hypotheses).bool()
        return members | (~members.any(-1, keepdim=True) & fallback)

    @torch.no_grad()
    def transitions(self, skills, bt, P, base=None):
        intent, age, h = bt["intent"].long(), bt["age"], bt["h"]
        starts = (intent[:, P:-1] > (0 if base is not None else 16)) & (intent[:, P:-1] <= 32) & (age[:, P:-1] == 0)
        b, s = starts.nonzero(as_tuple=True)
        if not len(b):
            return None
        s = s + P
        pick = (intent[b, s] - 1) % 16
        step = torch.arange(24, device=s.device)
        t = (s[:, None] + step).clamp(max=h.shape[1] - 2)
        j, n = b[:, None], t + 1
        inside = s[:, None] + step + 1 < h.shape[1]
        awarded = bt["won"][j, n] != 0
        terminal = awarded | bt["cut"][j, n]
        end = (inside & (terminal | (age[j, n] == 0))).int().argmax(-1)
        used = step <= end[:, None]
        good = (inside & bt["ok"][j, t] & ~bt["cut"][j, t] & ~bt["first"][j, n] &
                (bt["lid"][j, n] == bt["lid"][j, t]) & (intent[j, t] == intent[b, s, None]) & (age[j, t] == step))
        finished = (terminal | (age[j, n] == 0)).gather(1, end[:, None]).squeeze(-1)
        keep = (good | ~used).all(-1) & finished & bt["lit"][b, s]
        keep &= terminal.gather(1, end[:, None]).squeeze(-1) | bt["lit"][b, s + end + 1]
        if not keep.any():
            return None
        b, s, end, t, used, awarded, terminal, pick = [x[keep] for x in (b, s, end, t, used, awarded, terminal, pick)]
        j, last = b[:, None], s + end + 1
        p = F.one_hot(pick, 16).float()
        inferred = intent[b, s] <= 16
        if inferred.any():
            from couch.agent.one import repeated_pads
            repeat = repeated_pads(bt, bt["pad"], P, base.shape[1])
            i = inferred.nonzero(as_tuple=True)[0]
            u, v = t[i], b[i, None]
            lp = skills.component_logp(h[v, u].float(), base[v, u-P], bt["pad"][v, u], bt["fresh"][v, u], repeat[v, u-P])
            joint = skills.choose(h[b[i], s[i]]).clamp_min(1e-8).log() + (lp * used[i, :, None]).sum(1)
            p[i] = (F.one_hot(pick[i] // 8, 2).float()[..., None] * joint.softmax(-1)[:, None]).flatten(1)
        won = (awarded & used).any(-1)
        going = ~(terminal & used).any(-1)
        outcome = bt["win_before_end"][b, s] if "win_before_end" in bt else torch.full_like(won, torch.nan, dtype=torch.float32)
        outcome = torch.where(going, outcome, won.float())
        discount = .995 ** (end + 1).float() * going
        native = bt["rew"][j, t + 1].float() - awarded * self.prices[0]
        native = (native.clamp(max=self.prices[1]) * used * .995 ** step).sum(-1)
        shaped = native + discount * self.potential(bt["e"][b, last]) - self.potential(bt["e"][b, s])
        data = dict(h=h[b,s], next_h=h[b,last], posterior=p, reward=torch.stack((won.float(), shaped), -1),
                    continuation=torch.stack((going.float(), discount), -1), outcome=outcome, members=self.membership(bt["e"][b, s]), native=native, duration=end + 1, body=b, start=s)
        if "progress_scale" in bt and "progress_delay" in bt:
            delay = bt["progress_delay"][b, s]
            observed = (pick >= skills.choices) & delay.isfinite()
            price = self.prices[1] * (delay >= 0) / (1 + delay.clamp_min(0) / bt["progress_scale"])
            data["long_progress"] = (price - self.potential(bt["e"][b, s])).masked_fill(~observed, torch.nan)
        return data

    def loss(self, skills, data, shuffle=False):
        with torch.no_grad():
            win, progress = self.components(data["next_h"])
            behavior = self.prior(data["next_h"], skills)
            future_scores = self.prices[0] * win.clamp(0, 1)[:, None] + progress
            future_p = (behavior.clamp_min(1e-8).log()[:, None] + future_scores / self.prices[1].clamp_min(.1)).softmax(-1)
            local_target = data["reward"][:, 1:2] + data["continuation"][:, 1:2] * (future_p * progress).sum(-1)
            if "long_progress" in data:
                observed = data["long_progress"][:, None]
                local_target = torch.where(observed.isfinite(), observed, local_target)
            p = data["posterior"]
            if shuffle:
                p = p.clone()
                for long in (False, True):
                    i = ((p[:, 8:].sum(-1) > .5) == long).nonzero(as_tuple=True)[0]
                    p[i] = p[i[torch.randperm(len(i), device=i.device, generator=shuffle if isinstance(shuffle, torch.Generator) else None)]]
        win, progress = self.components(data["h"])
        known = data["outcome"].isfinite()
        win_loss = (((win - data["outcome"].nan_to_num()[:, None]).square() * p).sum(-1) * known).sum() / known.sum().clamp_min(1)
        err = ((progress - local_target[..., None]).square() * p[:, None]).sum(-1)
        return win_loss + (err * data["members"]).sum() / data["members"].sum().clamp_min(1)

    def experience(self, goals, bt, P, q, shuffle=False):
        data = self.transitions(goals.skills, bt, P)
        if data is None:
            return bt["h"].new_zeros(()), {}
        loss = self.loss(goals.skills, data, shuffle)
        stats = {"skill_attempts": len(data["h"]), "skill_td": float(loss.detach())}
        if "long_progress" in data:
            stats["resolved_long_choices"] = int(data["long_progress"].isfinite().sum())
            trace = bt.get("goal_trace")
            if goals.aim is not None and trace is not None:
                row = trace[data["body"], data["start"]].float()
                picked = (row[:, 26] == 1) & data["long_progress"].isfinite()
                if picked.any():
                    row, h = row[picked], data["h"][picked]
                    b, t = data["body"][picked], data["start"][picked]
                    p = goals.patch_policy(h, row[:, 28:48].unflatten(-1, (2, 10)),
                                           bt["task"][b, t] if "task" in bt else None,
                                           bt["comparison"][b, t] if "comparison" in bt else None)
                    lp = p.gather(1, row[:, 27:28].long()).squeeze(-1).clamp_min(1e-12).log()
                    with torch.no_grad():
                        _, local = self.components(h)
                        baseline = (local.mean(-2) * data["posterior"][picked]).sum(-1)
                        advantage = (data["long_progress"][picked] - baseline) / self.prices[1].clamp_min(1e-6)
                        if shuffle:
                            order = torch.randperm(len(h), device=h.device, generator=shuffle if isinstance(shuffle, torch.Generator) else None)
                            advantage = advantage[order]
                        ratio = (lp - row[:, 56]).clamp(max=0).exp()
                    loss = loss - (lp * ratio * advantage).mean()
                    stats["resolved_patch_choices"] = int(picked.sum())
        return loss, stats
