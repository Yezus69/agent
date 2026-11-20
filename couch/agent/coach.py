import math

import numpy as np
import torch
from torch.nn import functional as F


class VisualCoach:
    def __init__(self, path=None, device="cpu", query=None, support=None):
        self.count = 0
        self.query, self.nominated, self.considered = None, 0, 0
        if query is not None:
            from couch.agent.patch_query import PatchQuery
            state = torch.load(query, map_location=device, weights_only=True)
            with np.load(support, allow_pickle=False) as data:
                self.keys, self.key_min, self.margin = [torch.as_tensor(data[k], device=device).float() for k in ("cue", "cue_min", "peak_margin")]
            width = self.keys.shape[-1]
            self.query = PatchQuery(state["query.weight"].shape[1] - width, width).to(device)
            self.query.load_state_dict(state)
            self.query.eval().requires_grad_(False)
            if len(self.keys) == 0 or self.keys.shape[:-1] != self.key_min.shape or self.margin.shape != self.key_min.shape:
                raise ValueError("invalid visual proposal calibration")
            if not all(x.isfinite().all() for x in (self.keys, self.key_min, self.margin)):
                raise ValueError("nonfinite visual proposal calibration")
        if path is None:
            return
        names = ("scene", "cue", "positive", "negative", "strength", "scene_min", "cue_min", "positive_min", "margin_min")
        with np.load(path, allow_pickle=False) as bank:
            arrays = [torch.tensor(bank[name], dtype=torch.float32, device=device) for name in names]
        scene, cue, pos, neg, strength, scene_min, cue_min, positive_min, margin_min = arrays
        n = len(scene)
        if scene.ndim != 2 or cue.shape != (n, 16) or pos.ndim != 2 or neg.shape != pos.shape or len(pos) != n or any(a.shape != (n,) for a in arrays[4:]):
            raise ValueError("incompatible visual coach bank dimensions")
        if not all(a.isfinite().all() for a in arrays):
            raise ValueError("nonfinite visual coach bank")
        if any(((a < -1) | (a > 1)).any() for a in (scene_min, cue_min, positive_min)) or ((margin_min < 0) | (margin_min > 2) | (strength < 0)).any():
            raise ValueError("invalid visual coach support or strength")
        scene = scene - scene.mean(-1, keepdim=True)
        pos, neg = F.normalize(pos, dim=-1), F.normalize(neg, dim=-1)
        span = 1 - (pos * neg).sum(-1)
        good = (scene.norm(dim=-1) > 0) & (cue.norm(dim=-1) > 0) & (pos.norm(dim=-1) > 0) & (neg.norm(dim=-1) > 0) & (span > 1e-6) & (strength > 0)
        self.count = int(good.sum())
        self.scene, self.cue = F.normalize(scene[good], dim=-1), F.normalize(cue[good], dim=-1)
        self.pos, self.neg, self.span = pos[good], neg[good], span[good]
        self.strength = strength[good].clamp(max=math.log(4))
        self.scene_min, self.cue_min, self.positive_min, self.margin_min = (a[good] for a in arrays[5:])

    @torch.no_grad()
    def nominate(self, h, task, features, eligible):
        if self.query is None or task is None:
            return None
        key = task[:, :self.query.cue_width].float()
        known = (task[:, 19] > .5) & (task[:, 18] < .5) & (task[:, 16] < .5) & (eligible.sum(-1) >= 2)
        similarity = F.normalize(key, dim=-1) @ self.keys.T
        allowed = similarity >= self.key_min
        selected = similarity.masked_fill(~allowed, -torch.inf).argmax(-1)
        scores = self.query(h, key, features)
        peak, cell = scores.masked_fill(~eligible, -torch.inf).max(-1)
        median = scores.masked_fill(~eligible, torch.nan).nanmedian(-1).values
        use = known & allowed.any(-1) & (peak - median >= self.margin[selected])
        self.considered += len(h)
        self.nominated += int(use.sum())
        shift = (scores - median.nan_to_num()[:, None]).clamp(-math.log(4), math.log(4))
        return torch.where(use, cell, -1), torch.where(use[:, None], shift, 0.)

    @torch.no_grad()
    def scores(self, scene, task, tokens):
        patches = tokens.reshape(len(tokens), -1, tokens.shape[-1])
        if not self.count or task is None:
            return patches.new_zeros(patches.shape[:2], dtype=torch.float32)
        with torch.autocast(patches.device.type, enabled=False):
            e = scene.float() - scene.float().mean(-1, keepdim=True)
            cue = task[:, :16].float()
            pending = (task[:, 19] > .5) & (task[:, 18] < .5) & (task[:, 16] < .5) & (cue.norm(dim=-1) > 0) & (e.norm(dim=-1) > 0)
            context = pending[:, None] & (F.normalize(e, dim=-1) @ self.scene.T >= self.scene_min)
            context &= F.normalize(cue, dim=-1) @ self.cue.T >= self.cue_min
            x = F.normalize(patches.float(), dim=-1)
            pos, neg = x @ self.pos.T, x @ self.neg.T
            difference = pos - neg
            matches = context[:, None] & (pos >= self.positive_min) & (difference >= self.margin_min)
            foil = matches.any(1, keepdim=True) & (neg >= self.positive_min) & (-difference >= self.margin_min)
            tilt = (difference / self.span).clamp(-1, 1) * self.strength
            positive = torch.where(matches, tilt, 0.).amax(-1)
            conflict = torch.where(foil, -tilt, 0.).amax(-1)
            return (positive - conflict).clamp_min(0)
