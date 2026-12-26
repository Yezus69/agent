"""Warmer, colder: how near the next success is, told from the picture alone.

Nobody writes down what "near" looks like. A small head on the judge's frozen eyes learns it from the player's own lives: from what
came of such moments a few seconds later. Practice is paid for getting warmer, once for every step, and pays it back for getting colder,
so there is nothing to be had by running to and fro."""
from collections import defaultdict, deque

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from reflex.sense import SEEN

SOON = 64  # decisions: a success so far away is worth a third of one that is there
PARTS = SEEN[0] // 16 * (SEEN[1] // 16)


class Nose(nn.Module):
    def __init__(self, goals, dim=384, size=128):
        super().__init__()
        self.goal, self.part = nn.Embedding(goals, size), nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, size))
        self.where = nn.Parameter(torch.randn(PARTS, size) * 0.02)
        self.mix = nn.ModuleList(nn.TransformerEncoderLayer(size, 4, 2 * size, 0.0, batch_first=True, norm_first=True) for _ in range(2))
        self.tell = nn.Sequential(nn.LayerNorm(size), nn.Linear(size, 1))
        nn.init.zeros_(self.tell[1].weight), nn.init.constant_(self.tell[1].bias, -2.0)

    def forward(self, parts, goal):
        """parts [n, PARTS, dim] of a picture, goal [n]: the step to be made -> logit of 1 at the success, a third at SOON before it, 0 where none came"""
        x = torch.cat([self.goal(goal)[:, None], self.part(parts.float()) + self.where], 1)
        for layer in self.mix:
            x = layer(x)
        return self.tell(x[:, 0]).squeeze(-1)


class Warmer:
    def __init__(self, n, goals, device, many=65536):
        self.net, self.device = Nose(goals).to(device), device
        self.opt = torch.optim.AdamW(self.net.parameters(), 5e-4, weight_decay=0.01)
        self.parts = torch.zeros(many, PARTS, 384, dtype=torch.half, device=device)  # moments of the last minutes, what was to be done, and what came of it
        self.goal, self.came, self.number = np.zeros(many, np.int64), np.full(many, np.nan, np.float32), np.zeros(many, np.int64)
        self.next, self.open = 0, [[] for _ in range(n)]  # moments of every life of which nothing has come yet
        self.last = np.full(n, np.nan)  # how warm each life was at the last look
        self.told = defaultdict(lambda: deque(maxlen=3000))  # what it said, and what came: its own exam, taken before it learns from the answer

    @torch.no_grad()
    def feel(self, i, parts, goal, time, keep):
        """How warm the lives i are, for the step each has to make now. keep: how likely each moment is remembered to learn from"""
        with torch.autocast("cuda", torch.bfloat16):
            warm = self.net(parts, torch.from_numpy(goal).to(self.device)).float().sigmoid().cpu().numpy()
        rows = np.flatnonzero(np.random.random(len(i)) < keep)
        if len(rows):
            at = (self.next + np.arange(len(rows))) % len(self.goal)
            self.parts[torch.from_numpy(at).to(self.device)] = parts[torch.from_numpy(rows).to(self.device)].half()
            self.goal[at], self.came[at], self.number[at] = goal[rows], np.nan, self.next + np.arange(len(rows))
            for r, k in zip(rows, at):
                self.open[i[r]].append((k, self.number[k], time[r], warm[r]))
            self.next += len(rows)
        return warm

    def close(self, q, time=None):
        """The step was made at this time, or never"""
        for k, number, then, said in self.open[q]:
            y = 0.0 if time is None else float(np.exp((then - time) / SOON))
            if self.number[k] == number:
                self.came[k] = y
            self.told[int(self.goal[k])].append((said, y))
        self.forget(q)

    def forget(self, q):
        self.open[q], self.last[q] = [], np.nan

    def study(self, steps=4, batch=512):
        can = np.flatnonzero(~np.isnan(self.came))
        for _ in range(steps):
            pick = np.random.choice(can, batch) if len(can) > 2000 else np.zeros(batch, np.int64)
            with torch.autocast("cuda", torch.bfloat16):
                guess = self.net(self.parts[torch.from_numpy(pick).to(self.device)], torch.from_numpy(self.goal[pick]).to(self.device))
            came = torch.from_numpy(np.nan_to_num(self.came[pick])).to(self.device)
            # a failure counts a tenth: how long it took those who got there says how far it is, that most did not know the way says little
            loss = (F.binary_cross_entropy_with_logits(guess.float(), came, reduction="none") * torch.where(came > 0, 1.0, 0.1)).mean() * (len(can) > 2000)
            self.opt.zero_grad()
            loss.backward()
            flat = torch.cat([p.grad.flatten() for p in self.net.parameters()])
            dist.all_reduce(flat)
            for p, x in zip(self.net.parameters(), (flat / dist.get_world_size()).split([p.numel() for p in self.net.parameters()])):
                p.grad.copy_(x.view_as(p))
            self.opt.step()

    def exam(self, goal):
        """-> how well what it said lately about this step goes with what came (1: perfectly), and how warm it was before successes and before failures"""
        x = np.array(self.told[goal]) if len(self.told[goal]) > 50 else None
        if x is None or x[:, 1].std() == 0 or x[:, 0].std() == 0:
            return None
        return [round(float(np.corrcoef(x.T)[0, 1]), 2), round(float(x[x[:, 1] > 0.5, 0].mean()), 2) if (x[:, 1] > 0.5).any() else None, round(float(x[x[:, 1] == 0, 0].mean()), 2) if (x[:, 1] == 0).any() else None, len(x)]
