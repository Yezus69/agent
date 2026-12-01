import torch
import torch.nn as nn
import torch.nn.functional as F

from couch.adapter.base import CELLS
from couch.brain.age8_core import Age8Core


class UnifiedBrain(nn.Module):
    """Unified Age-8 Embodied Brain combining V-JEPA 2 working memory, policy, distilled semantic potential, and RL critic.

    Exact same architecture & code across SM64, ViZDoom, Elden Ring, GTA 6 (H6).
    Zero LLM at test time (H7); runs at >= 10 Hz (< 15 ms frame-to-pad on 1 GPU, H5).
    """

    def __init__(self, d=384, layers=6, heads=6, ctx=48, stick_n=CELLS, n_buttons=9, dropout=0.1):
        super().__init__()
        self.core = Age8Core(d=d, layers=layers, heads=heads, ctx=ctx, stick_n=stick_n, n_buttons=n_buttons, dropout=dropout)
        self.ctx = ctx
        self.act_dim = self.core.act_dim
        self.stick_n = stick_n
        self.n_buttons = n_buttons
        # Distilled onboard semantic progress potential Phi(h_t) + RL value critic V(h_t)
        self.sem_head = nn.Sequential(nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, 1))
        self.val_head = nn.Sequential(nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, 1))

    def load_age8_init(self, age8_ckpt_path):
        ck = torch.load(age8_ckpt_path, map_location="cpu", weights_only=False)
        self.core.load_state_dict(ck["model"])
        return self

    def forward(self, vis_seq, prev_act_seq):
        out = self.core(vis_seq, prev_act_seq)
        h = out["h"]
        out["sem_phi"] = self.sem_head(h).squeeze(-1)
        out["value"] = self.val_head(h).squeeze(-1)
        return out
