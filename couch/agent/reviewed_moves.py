import hashlib
import io
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from couch.agent.one import NB, Tape, wm_forecast


class ReviewedMoves:
    def __init__(self, examples, eyes, device):
        with np.load(examples, allow_pickle=False) as archive:
            data = dict(archive)
        raw = Path(str(data["review_source"])).read_bytes()
        if hashlib.sha256(raw).hexdigest() != str(data["review_sha256"]):
            raise ValueError("reviewed outcomes changed after the moves were selected")
        with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
            review = dict(archive)
        paths = dict(zip(data["tape_ids"], data["source"], strict=True))
        @lru_cache(maxsize=4)
        def recording(key):
            tp = Tape(str(paths[key]))
            if tp.key != key or tp.meta.get("eyes") != eyes or str(data["eyes"]) != eyes:
                raise ValueError("proposal source recording or frozen eyes changed")
            return tp
        tensor = lambda x: torch.as_tensor(np.asarray(x), device=device)
        self.mu, self.sd = tensor(data["mean"]), tensor(data["std"])
        self.near, self.match = float(data["nearest"]), float(data["matched"])
        self.local_near, self.local_match = float(data["standard_nearest"]), float(data["standard_matched"])
        starts, goals, rejected = [], [], []
        self.holds = tensor(data["holds"])
        if not len(self.holds):
            return
        contexts = np.zeros((*self.holds.shape, len(self.mu)), np.float32)
        pads = np.zeros((*self.holds.shape, NB + 1), np.uint8)
        for i, pair in enumerate(data["goal_rows"][:, 0]):
            widths = np.broadcast_to(review["ticks"][pair], (2,))
            if not review["adv"][pair] or widths.min() < 15:
                raise ValueError("missing reviewed preference or endpoint history")
            for side, field in enumerate(("left", "right")):
                j, t, b = review[field][pair]
                tp = recording(review["tape_ids"][j])
                end = t + widths[side]
                if side == int(review["adv"][pair] < 0):
                    starts.append(tp.e[(end - 15) % tp.c, b].copy())
                    goals.append(tp.e[end % tp.c, b].copy())
                else:
                    rejected.append(tp.e[end % tp.c, b].copy())
                self.check(tp, t, end, b)
            for slot in np.flatnonzero(data["holds"][i]):
                source, tick, person = data["coordinates"][i, slot]
                duration = data["holds"][i, slot]
                tape = recording(data["tape_ids"][source])
                run = tape.pad[np.arange(tick, tick + duration) % tape.c, person]
                if run.shape[-1] != NB + 1 or not (run == run[0]).all() or (run == 255).any():
                    raise ValueError("candidate was not one complete executed pad")
                contexts[i, slot], pads[i, slot] = tape.e[tick % tape.c, person], run[0]
                self.check(tape, tick, tick + duration, person)
        self.start, self.context = (F.normalize(tensor(x).float(), dim=-1) for x in (starts, contexts))
        self.local, self.observed = (self.metric(tensor(x)) for x in (starts, contexts))
        self.target = self.metric(tensor(goals))
        self.contrast = self.target - self.metric(tensor(rejected))
        self.pads = tensor(pads)

    @staticmethod
    def check(tp, start, end, b):
        k = np.arange(start, end + 1) % tp.c
        if not 0 <= b < tp.n or not tp.live(start) or end >= tp.ready(0)[b] or not tp.ok[k[:-1], b].all() or tp.cut[k[:-1], b].any() or np.any(tp.lid[k, b] != tp.lid[k[0], b]):
            raise ValueError("incomplete proposal source interval")

    def metric(self, e):
        return F.normalize((e.float() - self.mu) / self.sd, dim=-1)

    @torch.no_grad()
    def choose(self, net, h, e, prev, older, eligible):
        n = len(e)
        self.last_goal = np.full(n, -1, np.int64)
        out = np.zeros((n, 1 + NB), np.uint8), np.zeros(n, np.int64), np.zeros(n, bool)
        r = torch.where(torch.as_tensor(eligible, device=e.device) & (e != prev).any(-1))[0]
        if not self.holds.numel() or not len(r) or net.cfg.get("wm_horizon", 0) < 4:
            return out
        x = F.normalize(e[r].float(), dim=-1)
        z = self.metric(e[r])
        local = (z @ self.local.T).masked_fill((x @ self.start.T) < self.near, -torch.inf)
        near, g = local.masked_fill(local < self.local_near, -torch.inf).max(1)
        good = ((self.context[g] * x[:, None]).sum(-1) >= self.match) & ((self.observed[g] * z[:, None]).sum(-1) >= self.local_match)
        pending = (z * self.contrast[g]).sum(-1) <= 0
        supported = near.isfinite() & pending & ((good & (self.holds[g] >= 4)).sum(1) >= 2)
        r, g, good = r[supported], g[supported], good[supported]
        if not len(r):
            return out
        pads = self.pads[g, :, None, :].expand(-1, -1, 3, -1).flatten(1, 2)
        dt = torch.tensor([4, 8, 15], device=e.device).repeat(self.pads.shape[1])
        mask = good.repeat_interleave(3, 1) & (dt <= self.holds[g].repeat_interleave(3, 1)) & (dt <= net.cfg["wm_horizon"])
        future = self.metric(wm_forecast(net, h[r, None], pads, e[r, None], prev[r, None], older[r, None], dt))
        reached = (future * self.contrast[g, None]).sum(-1) > 0
        gain = ((future - self.metric(e[r])[:, None]) * self.target[g, None]).sum(-1)
        score, k = gain.masked_fill(~(mask & reached), -torch.inf).max(1)
        use = (score > 0) & (mask & ~reached).any(1)
        rows = r[use].cpu().numpy()
        self.last_goal[rows] = g[use].cpu().numpy()
        out[0][rows], out[1][rows], out[2][rows] = pads[use, k[use]].cpu().numpy(), dt[k[use]].cpu().numpy(), True
        return out
