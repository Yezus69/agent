import torch
from torch import nn
from torch.nn import functional as F


class Dynamics(nn.Module):
    span, width = 6, 64

    def __init__(self, d, hypotheses=4):
        super().__init__()
        from couch.agent.one import NA
        self.encoder = nn.Sequential(nn.LayerNorm(d, elementwise_affine=False), nn.Linear(d, 192), nn.GELU(), nn.Linear(192, self.width))
        self.residual = nn.Sequential(nn.Linear(3 * self.width + self.span * NA, 256), nn.GELU(), nn.Linear(256, self.width))
        self.gate = nn.Parameter(torch.full((self.width,), .1))
        self.readout = nn.Linear(self.width, 1 + hypotheses)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)
        self.register_buffer("objective_price", torch.tensor(50.))

    def encode(self, e):
        return F.layer_norm(self.encoder(e.float()), (self.width,))

    def predict(self, history, pads):
        from couch.agent.one import pad32
        x = torch.cat((history.flatten(-2), pad32(pads).flatten(-2)), -1)
        return history[..., -1, :] + self.gate * self.residual(x)

    def rollout(self, history, pads):
        prediction = []
        for actions in pads.unbind(-3):
            future = self.predict(history, actions)
            prediction.append(future)
            history = torch.cat((history[..., 1:, :], future.unsqueeze(-2)), -2)
        return torch.stack(prediction, -2)

    def score(self, history, candidates, goal):
        history = history.unsqueeze(-3).expand(*candidates.shape[:-3], 3, self.width)
        future = self.rollout(history, candidates)[..., -1, :]
        return -(future - goal.unsqueeze(-2)).square().mean(-1)

    def utility(self, z, hypothesis=None):
        values = self.readout(z.float())
        progress = values[..., 1:]
        if hypothesis is None:
            local = progress.mean(-1)
        else:
            index = torch.broadcast_to(hypothesis, z.shape[:-1])
            local = progress.gather(-1, index[..., None]).squeeze(-1)
        return self.objective_price * values[..., 0].clamp(0, 1) + local

    def value_loss(self, goals, bt, P, q):
        b, t = (q["physical"] & q["f"]).nonzero(as_tuple=True)
        if not len(b):
            return self.readout.weight.sum() * 0
        idx = torch.randperm(len(b), device=b.device)[:512]
        b, t = b[idx], t[idx] + P
        h, e = bt["h"][b, t], bt["e"][b, t]
        with torch.no_grad():
            value = goals.skill_value
            p = value.prior(h, goals.skills)
            win, progress = value.components(h)
            win = (p * win.clamp(0, 1)).sum(-1, keepdim=True)
            local = (p[:, None] * progress).sum(-1) + value.potential(e)[:, None]
            target = torch.cat((win, local), -1)
        return F.smooth_l1_loss(self.readout(self.encode(e)), target, beta=.1)

    def loss(self, e, pads):
        with torch.autocast(e.device.type, enabled=False):
            z = self.encode(e.detach())
            prediction = self.rollout(z[:, :3], pads)
            residual = F.mse_loss(prediction, z[:, 3:])
            slow = z[..., -self.width // 8:]
            variance = slow.flatten(0, 1).var(0, unbiased=False).mean()
            slowness = slow.diff(dim=1).square().mean() / (2 * variance).clamp_min(1e-6)
            directions = F.normalize(torch.randn(self.width, 128, device=z.device), dim=0)
            spread = (z.flatten(0, 1) @ directions).var(0, unbiased=False).clamp_min(1e-8).sqrt()
            local = z[..., :7 * self.width // 8]
            local = (local - local.mean(1, keepdim=True)).flatten(0, 1)
            with torch.no_grad():
                _, axes = torch.linalg.eigh(local.T @ local / len(local))
            motion = (local @ axes).square().mean(0).clamp_min(1e-8).sqrt()
            return residual + slowness + 10 * (1 - spread).clamp_min(0).square().mean() + 2 * (1 - motion / .2).clamp_min(0).square().mean()

    def experience(self, bt, P, shuffle=False):
        from couch.agent.one import NB
        zero = self.gate.sum() * 0
        span = self.span
        width = 5 * span + 1
        if bt["pad"].shape[-1] != 1 + NB or "e" not in bt or bt["e"].shape[1] < width:
            return zero, {"dynamics_rows": 0}
        ok = bt["lit"] & bt["ok"] & ~bt["first"] & ~bt["cut"] & (bt["pad"] != 255).all(-1)
        lives = bt["lid"].unfold(1, width, 1)
        valid = ok.unfold(1, width, 1).all(-1) & (lives == lives[..., :1]).all(-1)
        valid[:, :max(0, P - 2 * span)] = False
        body, before = valid.nonzero(as_tuple=True)
        idx = torch.randperm(len(body), device=ok.device)[:384]
        body, start = body[idx], before[idx] + 2 * span
        time = torch.arange(-2, 4, device=ok.device) * span
        e = bt["e"][body[:, None], start[:, None] + time]
        present = e.isfinite().all((-1, -2)) & e.ne(0).any(-1).all(-1)
        body, start, e = body[present], start[present], e[present]
        if len(e) < 2:
            return zero, {"dynamics_rows": 0}
        ticks = torch.arange(3 * span, device=ok.device).view(3, span)
        pads = bt["pad"][body[:, None, None], start[:, None, None] + ticks]
        if shuffle:
            generator = shuffle if isinstance(shuffle, torch.Generator) else None
            pads = pads[torch.randperm(len(pads), device=ok.device, generator=generator)]
        loss = self.loss(e, pads)
        return loss, {"dynamics_rows": len(e), "dynamics_loss": float(loss.detach())}
