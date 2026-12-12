"""G8-compose: Frozen G5 visual-corridor parent composed with separate continuation weights (zero parent forgetting)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from couch.adapter.base import STICK
from couch.brain.continuation import ContinuationArm
from couch.brain.gcrl import GRID_H, GRID_W
from couch.brain.g5_spatial import G5SpatialArm, G5SpatialNet, select_corridor_waypoint
from couch.brain.skills import SkillNet, observe


class G8SpatialComposeArm(G5SpatialArm):
    """Compose frozen G5SpatialArm parent with either a SkillNet ('after') or G5SpatialNet ('after_spatial') continuation."""

    def __init__(self, ckpt, buttons, allowed, device, seed=0):
        self.child_mode = None
        super().__init__(ckpt, buttons, allowed, device, seed)
        data = torch.load(ckpt, map_location="cpu", weights_only=True)
        self.parent_goals = list(self.goals)
        self.parent_count = len(self.parent_goals)

        if "after_spatial" in data:
            self.child_mode = "spatial"
            ch = data["after_spatial"]
            self.child_names = list(ch["names"])
            self.parents = list(ch["ids"])
            self.child_seq_len = int(ch.get("seq_len", 8))
            self.child_rejoin_thr = float(ch.get("rejoin_thr", 0.60))
            self.child_commands = ch["commands"].numpy()
            self.child_net = G5SpatialNet(
                ch["patch_dim"], len(self.child_commands), len(self.child_names), hidden=ch["hidden"]
            ).to(device).eval()
            self.child_net.load_state_dict(ch["weights"])
            self.child_waypoints = {
                name: {"p": g["p"].to(device).float(), "d": g["d"].to(device).float()}
                for name, g in ch["waypoints"].items()
            }
            self.goals = self.parent_goals + self.child_names
        elif "after" in data:
            self.child_mode = "skill"
            ch = data["after"]
            self.child_names = list(ch["names"])
            self.parents = list(ch["ids"])
            self.child_keys = ch["keys"].to(device)
            self.child_stride = int(ch.get("stride", 8))
            self.child_net = SkillNet(*ch["shape"]).to(device).eval()
            self.child_net.load_state_dict(ch["weights"])
            self.child_commands = ch["commands"].numpy()
            self.goals = self.parent_goals + self.child_names
        else:
            raise ValueError(f"{ckpt} contains neither 'after' nor 'after_spatial'")

        if len(set(self.goals)) != len(self.goals):
            raise ValueError("each outcome needs a distinct name")
        self.set_task(self.goals[-1])

    def set_task(self, goal: str):
        if not hasattr(self, "parent_count") or goal in self.parent_goals:
            self.active_child_row = None
            return super().set_task(goal)
        row = self.goals.index(goal) - self.parent_count
        self.active_child_row = row
        super().set_task(self.parent_goals[self.parents[row]])
        self.goal_text = goal
        if self.child_mode == "spatial":
            self.cur_child_wp = self.child_waypoints[goal]
        else:
            self.child_code = self.child_keys[row]

    def reset(self, n: int):
        super().reset(n)
        self.arrived = np.zeros(n, dtype=bool)
        self.parent_motion_ready = np.zeros(n, dtype=bool)
        self.prev_pix = None
        if self.child_mode == "spatial":
            self.child_feat_win = torch.zeros(n, self.child_seq_len, 256 + 128, device=self.device)
            self.child_win_init = np.zeros(n, dtype=bool)
            self.child_prev_d0 = torch.zeros(n, 1, GRID_H, GRID_W, device=self.device)

    @torch.inference_mode()
    def warm(self, frames: np.ndarray):
        n = len(frames)
        self.reset(n)
        zeros = np.zeros_like(frames)
        _ = self.act(zeros, np.ones(n, dtype=bool))
        self.seen[:] = True
        self.left.zero_()
        self.settle[:] = 0
        self.arrived[:] = True
        _ = self.act(zeros, np.zeros(n, dtype=bool))
        self.reset(n)

    @torch.inference_mode()
    def act(self, frames: np.ndarray, first: np.ndarray) -> np.ndarray:
        first_b = np.asarray(first, dtype=bool)
        if first_b.any():
            self.arrived[first_b] = False
            if self.child_mode == "spatial":
                self.child_win_init[first_b] = False

        # Track pixel observation for SkillNet continuation (exact current & previous views!)
        prev_pix = self.prev_pix
        cur_pix = None
        if self.child_mode == "skill":
            cur_pix = observe(frames, self.child_stride).to(self.device)

        # Run parent G5SpatialArm step (reusing cached TriEye features if child_mode == 'spatial')
        if first_b.any():
            self.seen[first_b] = False
            self.settle[first_b] = -1
            self.arrival[first_b] = 0.0
            self.win_init[first_b] = False

        out = super(G5SpatialArm, self).act(frames, first_b)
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
        self.parent_motion_ready = self.motion_ready.copy()
        waiting = self.settle > 0
        out[waiting] = 0
        out[waiting, 0] = STICK["center"]
        self.settle[waiting] -= 1
        ready = waiting | self.motion_ready

        st = None
        d = None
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

        if self.active_child_row is not None:
            newly = (~self.arrived) & self.parent_motion_ready & (self.arrival > 0.5)
            self.arrived |= newly
            if self.arrived.any():
                if self.child_mode == "skill":
                    x = cur_pix[self.arrived]
                    bef = prev_pix[self.arrived] if prev_pix is not None else x
                    logits_c, done_c = self.child_net(x, bef, self.child_code.expand(len(x), -1))
                    self.arrival[self.arrived] = done_c.sigmoid().cpu().numpy()
                    out[np.ix_(self.arrived, self.cols)] = self.child_commands[logits_c.argmax(1).cpu().numpy()]
                else:
                    # Single shared TriEye encode! Zero extra DINOv3/Depth pass!
                    pc, clsc = self.child_net.project_raw(st["p"], st["cls"])
                    cfresh = torch.as_tensor(~self.child_win_init, device=self.device)
                    cdd = torch.where(cfresh[:, None, None, None], torch.zeros_like(d[:, :1]), d[:, :1] - self.child_prev_d0)
                    self.child_prev_d0 = d[:, :1].clone()
                    cfeat = torch.cat([self.child_net.encode_frame_feat(pc, d, cdd), self.child_net.cls_proj(clsc)], dim=-1)
                    self.child_feat_win = torch.roll(self.child_feat_win, shifts=-1, dims=1)
                    self.child_feat_win[:, -1] = cfeat
                    if cfresh.any():
                        self.child_feat_win[cfresh] = cfeat[cfresh].unsqueeze(1).expand(-1, self.child_seq_len, -1)
                        self.child_win_init[self.arrived] = True
                    zc = self.child_net.gru(self.child_feat_win, None)[0][:, -1]
                    cwp = self.cur_child_wp
                    ctk = select_corridor_waypoint(pc, cwp["p"], self.child_rejoin_thr)
                    ct_id = torch.full((len(frames),), self.active_child_row, dtype=torch.long, device=self.device)
                    logits_c, done_c = self.child_net.forward_head(zc, pc, d, cdd, cwp["p"][ctk], cwp["d"][ctk], ct_id)
                    self.arrival[self.arrived] = done_c.sigmoid().cpu().numpy()[self.arrived]
                    out[np.ix_(self.arrived, self.cols)] = self.child_commands[logits_c.argmax(1).cpu().numpy()[self.arrived]]

        if self.child_mode == "skill":
            self.prev_pix = cur_pix
        return out


class G8SpatialInCourseArm(G8SpatialComposeArm):
    """Exposes motion_ready = arrived so paired_exam.py applies disturbances AT the in-course learned handoff."""

    @torch.inference_mode()
    def act(self, frames: np.ndarray, first: np.ndarray) -> np.ndarray:
        out = super().act(frames, first)
        self.motion_ready = self.arrived.copy()
        return out


class G8SkillInCourseArm(ContinuationArm):
    """ContinuationArm wrapper exposing motion_ready = arrived for fair in-course disturbance comparison."""

    @torch.inference_mode()
    def act(self, frames: np.ndarray, first: np.ndarray) -> np.ndarray:
        out = super().act(frames, first)
        self.motion_ready = self.arrived.copy()
        return out
