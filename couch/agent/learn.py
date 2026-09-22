import copy
import math

import torch
from torch import nn
from torch.nn import functional as F


class Learner:
    def __init__(self, model, goal, version, gamma=0.99):
        if not model.direct:
            raise ValueError("head replay requires a direct S1 policy")
        self.model, self.goal, self.version, self.gamma = model, goal, int(version), gamma
        if not 0 < gamma < 1:
            raise ValueError("discount must lie between zero and one")
        self.temperature = 0.5 * (1 - gamma)
        self.device = next(model.parameters()).device
        model.requires_grad_(False)
        model.actor.requires_grad_(True)
        model.value.requires_grad_(True)
        self.q = nn.ModuleList([
            nn.Sequential(nn.Linear(model.hidden + model.nf, 256), nn.ReLU(), nn.Linear(256, 1))
            for _ in range(2)
        ]).to(self.device)
        for q in self.q:
            nn.init.zeros_(q[-1].weight)
            nn.init.zeros_(q[-1].bias)
        self.target_q = copy.deepcopy(self.q).requires_grad_(False)
        self.target_v = copy.deepcopy(model.value).requires_grad_(False)
        self.critic = list(self.q.parameters()) + list(model.value.parameters())
        self.actor = list(model.actor.parameters())
        self.params = self.critic + self.actor
        self.opt = torch.optim.Adam(self.params, lr=1e-4)
        self.updates = 0

    def update(self, batch):
        keep = torch.tensor([g == self.goal for g in batch["goal"]], dtype=torch.bool, device=self.device)
        keep &= batch["version"].to(self.device) == self.version
        if "eligible" in batch:
            keep &= batch["eligible"].to(self.device).bool()
        n = int(keep.sum())
        if not n:
            return {"n": 0, "updates": self.updates}
        data = {k: batch[k].to(self.device)[keep] for k in
                ("h", "next_h", "act", "prior", "open", "reward", "terminal")}
        elapsed = batch.get("elapsed", torch.ones(len(keep))).to(self.device)[keep].float()
        h, next_h, act = data["h"].detach().float(), data["next_h"].detach().float(), data["act"].long()
        ha = torch.cat([h, self.model.onehot(act)], -1)
        with torch.no_grad():
            y = data["reward"].float() + self.gamma ** elapsed * (1 - data["terminal"].float()) * self.target_v(next_h).squeeze(-1).clamp(0, 1)
            observed = torch.minimum(*[q(ha).squeeze(-1) for q in self.target_q]).clamp(0, 1)
        values = [q(ha).squeeze(-1) for q in self.q]
        q_loss = sum(F.mse_loss(q, y) for q in values) / 2
        v = self.model.value(h).squeeze(-1)
        advantage = observed - v
        v_loss = (torch.where(advantage > 0, 0.7, 0.3) * advantage.square()).mean()
        weight = (advantage.detach() / self.temperature).clamp(-50, math.log(20)).exp()
        residual = self.model.actor(h).float() * data["open"]
        logits = data["prior"] + self.model.base + residual
        lp = [F.log_softmax(x, -1) for x in logits.split(self.model.factors, -1)]
        chosen = sum(p.gather(-1, act[:, j, None]).squeeze(-1) for j, p in enumerate(lp))
        actor_loss = -(weight * chosen).mean()
        self.opt.zero_grad(set_to_none=True)
        (q_loss + v_loss + actor_loss).backward()
        grad = torch.nn.utils.clip_grad_norm_(self.critic, 1.0, error_if_nonfinite=True)
        actor_grad = torch.nn.utils.clip_grad_norm_(self.actor, 1.0, error_if_nonfinite=True)
        self.opt.step()
        with torch.no_grad():
            for target, source in ((self.target_q, self.q), (self.target_v, self.model.value)):
                for t, p in zip(target.parameters(), source.parameters()):
                    t.lerp_(p, 0.005)
        self.updates += 1
        stats = {"q_loss": q_loss, "v_loss": v_loss, "actor_loss": actor_loss,
                 "q": observed.mean(), "target": y.mean(), "v": v.mean(),
                 "q_raw": torch.minimum(*values).mean(), "q_outside": ((torch.stack(values) < 0) | (torch.stack(values) > 1)).float().mean(),
                 "advantage": advantage.mean(), "advantage_std": advantage.std(unbiased=False),
                 "weight": weight.mean(), "weight_max": weight.max(),
                 "entropy": -sum((p.exp() * p).sum(-1) for p in lp).mean(),
                 "q_disagreement": (values[0] - values[1]).abs().mean(), "grad_norm": grad,
                 "actor_grad_norm": actor_grad}
        return {"n": n, "updates": self.updates, **{k: float(v.detach()) for k, v in stats.items()}}

    def state_dict(self):
        return {"model": self.model.state_dict(), "q": self.q.state_dict(),
                "target_q": self.target_q.state_dict(), "target_v": self.target_v.state_dict(),
                "optimizer": self.opt.state_dict(), "updates": self.updates,
                "goal": self.goal, "version": self.version, "gamma": self.gamma,
                "expectile": 0.7, "temperature": self.temperature, "weight_cap": 20.0, "ema": 0.005, "target_bounds": [0.0, 1.0]}

    def load_state_dict(self, state):
        if (state["goal"], state["version"], state["gamma"]) != (self.goal, self.version, self.gamma):
            raise ValueError("learner goal, version or discount does not match checkpoint")
        if any(state[k] != v for k, v in {"expectile": 0.7, "temperature": self.temperature, "weight_cap": 20.0, "ema": 0.005, "target_bounds": [0.0, 1.0]}.items()):
            raise ValueError("learner configuration does not match checkpoint")
        self.model.load_state_dict(state["model"])
        self.q.load_state_dict(state["q"])
        self.target_q.load_state_dict(state["target_q"])
        self.target_v.load_state_dict(state["target_v"])
        self.opt.load_state_dict(state["optimizer"])
        self.updates = state["updates"]
