"""G5SpatialNet: 3.2ms frozen DINOv3+Depth visual-corridor policy with joint command & arrival heads."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from couch.adapter.base import STICK
from couch.brain.gcrl import GRID_H, GRID_W, SpatialConv, _grid_coords, _shared_eye
from couch.brain.pulses import PulseArm


class G5SpatialNet(nn.Module):
    def __init__(self, patch_dim: int, n_commands: int, n_goals: int, hidden: int = 256, cls_dim: int = 768):
        super().__init__()
        self.patch_dim = patch_dim
        self.n_commands = n_commands
        self.n_goals = n_goals
        self.hidden = hidden
        self.cls_dim = cls_dim

        self.register_buffer("coords", _grid_coords(GRID_H, GRID_W))
        self.register_buffer("mu_p", torch.zeros(768))
        self.register_buffer("u_p", torch.eye(768, patch_dim))
        self.register_buffer("mu_cls", torch.zeros(768))

        self.patch_proj = nn.Linear(patch_dim, 32)
        self.cls_proj = nn.Sequential(nn.Linear(cls_dim, 128), nn.LayerNorm(128), nn.SiLU())
        self.obs_conv = SpatialConv(32 + 4, 256)
        self.gru = nn.GRU(256 + 128, hidden, batch_first=True)

        self.task_emb = nn.Embedding(n_goals, 128)
        self.actor_conv = SpatialConv(32 + 4 + 8, 256)
        self.head_mlp = nn.Sequential(
            nn.Linear(256 + hidden + 128 + 5, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(256, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
        )
        self.cmd_out = nn.Linear(256, n_commands)
        self.done_out = nn.Linear(256, 1)

    def project_raw(self, patches: torch.Tensor, cls: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        p = F.normalize((patches.float() - self.mu_p) @ self.u_p, dim=-1)
        c = F.normalize(cls.float() - self.mu_cls, dim=-1)
        return p, c

    def _obs_map(self, p: torch.Tensor, d: torch.Tensor, dd: torch.Tensor) -> torch.Tensor:
        pf = self.patch_proj(p).transpose(1, 2).reshape(-1, 32, GRID_H, GRID_W)
        return torch.cat([pf, d, dd], dim=1)

    def encode_frame_feat(self, p: torch.Tensor, d: torch.Tensor, dd: torch.Tensor) -> torch.Tensor:
        return self.obs_conv(self._obs_map(p, d, dd))

    def encode_seq(self, p: torch.Tensor, d: torch.Tensor, dd: torch.Tensor, cls: torch.Tensor) -> torch.Tensor:
        b, t = p.shape[:2]
        o_sp = self.encode_frame_feat(
            p.reshape(b * t, 300, -1), d.reshape(b * t, 3, GRID_H, GRID_W), dd.reshape(b * t, 1, GRID_H, GRID_W)
        ).reshape(b, t, -1)
        o_cl = self.cls_proj(cls.reshape(b * t, -1)).reshape(b, t, -1)
        z, _ = self.gru(torch.cat([o_sp, o_cl], dim=-1), None)
        return z

    def correspondence(self, p_t: torch.Tensor, d_t: torch.Tensor, p_g: torch.Tensor, d_g: torch.Tensor):
        sim = torch.bmm(p_t, p_g.transpose(1, 2))
        max_sim = sim.max(dim=-1).values
        mean_sim = sim.mean(dim=-1)
        att = F.softmax(sim * 10.0, dim=-1)
        matched_xy = torch.matmul(att, self.coords)
        dxy = matched_xy - self.coords.unsqueeze(0)
        dg0 = d_g[:, 0].flatten(1)
        dt0 = d_t[:, 0].flatten(1)
        matched_dg = torch.bmm(att, dg0.unsqueeze(-1)).squeeze(-1)
        depth_diff = (dt0 - matched_dg).clamp(-4.0, 4.0)

        cmap = torch.stack(
            [max_sim, mean_sim, matched_xy[..., 0], matched_xy[..., 1], dxy[..., 0], dxy[..., 1], matched_dg, depth_diff],
            dim=1,
        ).reshape(-1, 8, GRID_H, GRID_W)

        rev_max = sim.max(dim=1).values
        rev_att = F.softmax(sim.transpose(1, 2) * 10.0, dim=-1)
        g_in_cur = torch.matmul(rev_att, self.coords)
        w = F.softmax(rev_max * 5.0, dim=-1).unsqueeze(-1)
        centroid = (g_in_cur * w).sum(dim=1)
        spread = ((g_in_cur - centroid.unsqueeze(1)).square().sum(-1) * w.squeeze(-1)).sum(dim=1).sqrt()
        top25 = rev_max.topk(75, dim=-1).values.mean(dim=-1)
        rev_sum = torch.stack([rev_max.mean(dim=-1), top25, centroid[:, 0], centroid[:, 1], spread], dim=-1)
        return cmap, rev_sum

    def forward_head(
        self,
        z: torch.Tensor,
        p_t: torch.Tensor,
        d_t: torch.Tensor,
        dd_t: torch.Tensor,
        p_g: torch.Tensor,
        d_g: torch.Tensor,
        task_id: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cmap, rev_sum = self.correspondence(p_t, d_t, p_g, d_g)
        a_sp = self.actor_conv(torch.cat([self._obs_map(p_t, d_t, dd_t), cmap], dim=1))
        te = self.task_emb(task_id)
        h = self.head_mlp(torch.cat([a_sp, z, te, rev_sum], dim=-1))
        return self.cmd_out(h), self.done_out(h).squeeze(-1)


def select_corridor_waypoint(p_t: torch.Tensor, wp_p: torch.Tensor, rejoin_thr: float = 0.68) -> torch.Tensor:
    """Nearest visual corridor waypoint targeting (zero clocks, alignment-invariant).
    p_t: (B, 300, D), wp_p: (K, 300, D) -> target index (B,).
    """
    # Compute pairwise alignment-invariant patch similarity to all K corridor waypoints
    k = wp_p.size(0)
    if k == 1:
        return torch.zeros(p_t.size(0), dtype=torch.long, device=p_t.device)
    # (B, K, 300, 300) via einsum -> max over target patches -> mean over query patches
    sims = []
    for wi in range(k):
        s_w = torch.matmul(p_t, wp_p[wi].T).max(dim=-1).values.mean(dim=-1)
        sims.append(s_w)
    sim_mat = torch.stack(sims, dim=1)  # (B, K)
    best_s, best_k = sim_mat.max(dim=1)
    # If on-corridor (>= rejoin_thr), step toward next waypoint ahead; if off-corridor, steer back to nearest waypoint!
    tgt_k = torch.where(best_s >= rejoin_thr, (best_k + 1).clamp_max(k - 1), best_k)
    return tgt_k


class G5SpatialArm(PulseArm):
    """Frozen real-time visual-corridor DINOv3+Depth player compatible with paired_exam.py and g5_recover.py."""

    def __init__(self, ckpt, buttons, allowed, device, seed=0):
        super().__init__(ckpt, buttons, allowed, device, seed)
        data = torch.load(ckpt, map_location="cpu", weights_only=True)
        cfg = data["g5_spatial"]
        self.seq_len = int(cfg.get("seq_len", 8))
        self.rejoin_thr = float(cfg.get("rejoin_thr", 0.68))
        self.commands = cfg["commands"].numpy()
        self.goals = list(cfg["goals"])
        self.eye = _shared_eye(device, 1)
        self.net = G5SpatialNet(
            cfg["patch_dim"], len(self.commands), len(self.goals), hidden=cfg["hidden"]
        ).to(device).eval()
        self.net.load_state_dict(cfg["weights"])
        self.waypoints = {
            name: {"p": g["p"].to(device).float(), "d": g["d"].to(device).float()}
            for name, g in cfg["waypoints"].items()
        }
        self.set_task(self.goals[-1])
        self.motion_ready = np.zeros(0, dtype=bool)
        self.arrival = np.zeros(0, dtype=np.float32)

    def set_task(self, goal: str):
        self.goal_text = goal
        self.task_idx = self.goals.index(goal)
        self.cur_wp = self.waypoints[goal]

    def reset(self, n: int):
        super().reset(n)
        self.seen = np.zeros((n, self.policy.recognize.out_features), dtype=bool)
        self.settle = np.full(n, -1, dtype=np.int64)
        self.motion_ready = np.zeros(n, dtype=bool)
        self.arrival = np.zeros(n, dtype=np.float32)
        self.eye = _shared_eye(self.device, n)
        self.feat_win = torch.zeros(n, self.seq_len, 256 + 128, device=self.device)
        self.win_init = np.zeros(n, dtype=bool)
        self.prev_d0 = torch.zeros(n, 1, GRID_H, GRID_W, device=self.device)

    @torch.inference_mode()
    def warm(self, frames: np.ndarray):
        n = len(frames)
        self.reset(n)
        zeros = np.zeros_like(frames)
        _ = self.act(zeros, np.ones(n, dtype=bool))
        self.seen[:] = True
        self.left.zero_()
        self.settle[:] = 0
        _ = self.act(zeros, np.zeros(n, dtype=bool))
        self.reset(n)

    @torch.inference_mode()
    def act(self, frames: np.ndarray, first: np.ndarray) -> np.ndarray:
        first_b = np.asarray(first, dtype=bool)
        if first_b.any():
            self.seen[first_b] = False
            self.settle[first_b] = -1
            self.arrival[first_b] = 0.0
            self.win_init[first_b] = False

        out = super().act(frames, first_b)
        firing = (self.left == self.span).cpu().numpy()
        if firing.any():
            sy, sx = (max(1, n // m) for n, m in zip(frames.shape[1:3], self.size, strict=True))
            obs = torch.as_tensor(frames[firing, ::sy, ::sx], device=self.device)
            label = self.policy(obs)[0].argmax(1).cpu().numpy()
            self.seen[np.flatnonzero(firing), label] = True

        entered = (self.settle < 0) & self.seen.all(1) & (self.left.cpu().numpy() == 0)
        self.settle[entered] = self.span
        self.win_init[entered] = False
        self.motion_ready = self.settle == 0
        waiting = self.settle > 0
        out[waiting] = 0
        out[waiting, 0] = STICK["center"]
        self.settle[waiting] -= 1
        ready = waiting | self.motion_ready

        if ready.any():
            st = self.eye.encode_static(frames)
            d_n = st["depth_n"]
            gx = F.pad(d_n[:, :, 1:] - d_n[:, :, :-1], (0, 1))
            gy = F.pad(d_n[:, 1:, :] - d_n[:, :-1, :], (0, 0, 0, 1))
            d = torch.stack([d_n, gx, gy], dim=1).float()
            p, cls = self.net.project_raw(st["p"], st["cls"])

            fresh = torch.as_tensor(~self.win_init, device=self.device)
            dd = torch.where(fresh[:, None, None, None], torch.zeros_like(d[:, :1]), d[:, :1] - self.prev_d0)
            self.prev_d0 = d[:, :1].clone()

            step_feat = torch.cat([self.net.encode_frame_feat(p, d, dd), self.net.cls_proj(cls)], dim=-1)
            self.feat_win = torch.roll(self.feat_win, shifts=-1, dims=1)
            self.feat_win[:, -1] = step_feat
            if fresh.any():
                self.feat_win[fresh] = step_feat[fresh].unsqueeze(1).expand(-1, self.seq_len, -1)
                self.win_init[ready] = True

            z = self.net.gru(self.feat_win, None)[0][:, -1]

            if self.motion_ready.any():
                wp = self.cur_wp
                tgt_k = select_corridor_waypoint(p, wp["p"], self.rejoin_thr)
                t_id = torch.full((len(frames),), self.task_idx, dtype=torch.long, device=self.device)
                logits, done = self.net.forward_head(z, p, d, dd, wp["p"][tgt_k], wp["d"][tgt_k], t_id)
                act_m = self.motion_ready
                self.arrival[act_m] = done.sigmoid().cpu().numpy()[act_m]
                out[np.ix_(act_m, self.cols)] = self.commands[logits.argmax(1).cpu().numpy()[act_m]]
        return out
