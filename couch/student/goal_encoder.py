import numpy as np
import torch.nn.functional as F_
from torch import nn


class GoalEncoder(nn.Module):
    def __init__(self, d_in=945, d=256):
        super().__init__()
        self.lin = nn.Linear(d_in, d)
        self.norm = nn.RMSNorm(d)

    def forward(self, goal_inputs):
        return self.norm(F_.silu(self.lin(goal_inputs)))


def symlog(x):
    return np.sign(x) * np.log1p(abs(x))


def onehot(i, n):
    v = np.zeros(n, np.float32)
    v[i] = 1
    return v


def encode_inputs(
    e_g,
    family,
    type_,
    success_type,
    k,
    tgt_feat,
    cx,
    cy,
    area,
    desc_target,
    desc_at_node,
    counter_elem,
    counter_min,
    source,
    success_elem=None,
):
    parts = [
        e_g,
        onehot(family, 3),
        onehot(type_, 8),
        onehot(success_type, 6),
        onehot(8 if success_elem is None else success_elem, 9),
        [0, 0] if k is None else [symlog(k), 1],
        np.zeros(132) if tgt_feat is None else np.concatenate([tgt_feat, [cx, cy, area, 1]]),
        np.zeros(257) if desc_target is None else np.append(desc_target, 1),
        np.zeros(257) if desc_at_node is None else np.append(desc_at_node, 1),
        np.zeros(10) if counter_elem is None else np.concatenate([onehot(counter_elem, 8), [symlog(counter_min), 1]]),
        onehot(source, 5),
    ]
    return np.concatenate([np.asarray(p, np.float32) for p in parts])


TAIL = "self_generated age_over_ttl attempts tracked hazards nocontrol lag target_source".split()
FLAG = {k: 20 + i for i, k in enumerate(TAIL)}


def pack_flags(
    goal_type,
    tfeats0,
    has_place_goal,
    family,
    self_generated,
    age_over_ttl,
    attempts,
    tracked_count,
    hazard_count,
    nocontrol,
    lag,
    target_source,
):
    tail = [
        self_generated,
        age_over_ttl,
        attempts / 3,
        tracked_count / 3,
        hazard_count / 3,
        nocontrol,
        lag,
        target_source,
        0,
        0,
        0,
        0,
    ]
    return np.concatenate(
        [onehot(goal_type, 8), np.asarray(tfeats0, np.float32), [has_place_goal], onehot(family, 3), tail]
    ).astype(np.float32)
