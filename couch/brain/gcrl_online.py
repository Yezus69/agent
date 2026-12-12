"""Online outcome-conditioned SpatialGoalNet + frozen RT OnlineGoalArm."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from couch.adapter.base import STICK
from couch.brain.gcrl import GRID_H, GRID_W, SpatialGoalNet, _BaseGoalArm, _shared_eye


class SpatialGoalValueNet(SpatialGoalNet):
    """Exact SpatialGoalNet weights + lightweight outcome probability head V(s, g)."""

    def __init__(self, patch_dim: int, n_buttons: int, hidden: int = 256, cls_dim: int = 768):
        super().__init__(patch_dim, n_buttons, hidden=hidden, cls_dim=cls_dim)
        self.v_head = nn.Sequential(
            nn.Linear(256 + hidden + hidden + 5, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )

    def load_base_weights(self, state_dict: dict) -> None:
        missing, unexpected = self.load_state_dict(state_dict, strict=False)
        bad_missing = [k for k in missing if not k.startswith("v_head.")]
        if bad_missing or unexpected:
            raise RuntimeError(f"Weight load mismatch! missing={bad_missing}, unexpected={unexpected}")

    def act_and_value(
        self,
        z: torch.Tensor,
        p_t: torch.Tensor,
        d_t: torch.Tensor,
        dd_t: torch.Tensor,
        p_g: torch.Tensor | None,
        d_g: torch.Tensor | None,
        psi_g: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if p_g is None or d_g is None or psi_g is None:
            b = z.size(0)
            cmap = torch.zeros(b, 8, GRID_H, GRID_W, device=z.device, dtype=z.dtype)
            rev_sum = torch.zeros(b, 5, device=z.device, dtype=z.dtype)
            psi_in = torch.zeros_like(z)
        else:
            cmap, rev_sum = self.correspondence(p_t, d_t, p_g, d_g)
            psi_in = psi_g
        obs_m = self._obs_map(p_t, d_t, dd_t)
        a_sp = self.actor_conv(torch.cat([obs_m, cmap], dim=1))
        joint = torch.cat([a_sp, z, psi_in, rev_sum], dim=-1)
        feat = self.drop(self.actor_mlp(self.drop(joint)))
        v_logit = self.v_head(joint.detach()).squeeze(-1)
        return self.stick_out(feat), self.btn_out(feat), v_logit, rev_sum

    def act_and_value_grad_v(
        self,
        z: torch.Tensor,
        p_t: torch.Tensor,
        d_t: torch.Tensor,
        dd_t: torch.Tensor,
        p_g: torch.Tensor,
        d_g: torch.Tensor,
        psi_g: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Same forward pass with gradients allowed into trunk for V (scaled cleanly in loss)."""
        cmap, rev_sum = self.correspondence(p_t, d_t, p_g, d_g)
        obs_m = self._obs_map(p_t, d_t, dd_t)
        a_sp = self.actor_conv(torch.cat([obs_m, cmap], dim=1))
        joint = torch.cat([a_sp, z, psi_g, rev_sum], dim=-1)
        feat = self.drop(self.actor_mlp(self.drop(joint)))
        v_logit = self.v_head(joint).squeeze(-1)
        return self.stick_out(feat), self.btn_out(feat), v_logit, rev_sum


class OnlineGoalArm(_BaseGoalArm):
    """Frozen real-time player (>= 10 Hz, ~3.3 ms B=1) with checkpoint-saved decoding."""

    default_q_alpha = 0.0

    def __init__(self, ckpt, buttons, allowed, device, seed=0):
        # Load parent PulseArm + SpatialGoalValueNet cleanly without calling _BaseGoalArm's strict SpatialGoalNet loader
        from couch.brain.pulses import PulseArm

        PulseArm.__init__(self, ckpt, buttons, allowed, device, seed)
        data = torch.load(ckpt, map_location="cpu", weights_only=True)
        cfg = data["gcrl"]
        self.seq_len = int(cfg.get("seq_len", 8))
        self.eye = _shared_eye(device, 1)
        self.net = SpatialGoalValueNet(cfg["patch_dim"], len(data["buttons"]), hidden=cfg["hidden"]).to(device).eval()
        self.net.load_base_weights(cfg["weights"])
        self.goals = {
            name: {
                "p": g["p"].to(device).float(),
                "d": g["d"].to(device).float(),
                "cls": g["cls"].to(device).float(),
                "arrive": float(g["arrive"]),
            }
            for name, g in data["goals"].items()
        }
        with torch.inference_mode():
            for g in self.goals.values():
                g["psi"] = self.net.encode_goal(g["p"], g["d"], g["cls"])
        self.goal_text = next(iter(self.goals))
        self.cur_goal = self.goals[self.goal_text]
        self.btn_thresh = float(cfg.get("btn_thresh", 0.5))
        self.q_alpha = 0.0
        self.cfg_w = float(cfg.get("cfg_w", 0.0))
        self.decode_mode = str(cfg.get("decode_mode", "sample"))
        self.decode_temp = float(cfg.get("decode_temp", 0.7))
        self.decode_hold = int(cfg.get("decode_hold", 2))
        self.decode_btn = str(cfg.get("decode_btn", "sample"))
        abm = cfg.get("active_btn_mask")
        self.active_btn_mask = (
            torch.tensor(abm, dtype=torch.bool, device=self.device)
            if abm is not None
            else torch.ones(len(data["buttons"]), dtype=torch.bool, device=self.device)
        )
        self._seed = int(seed)
        self._rng = torch.Generator(device=self.device)
        self._rng.manual_seed(self._seed + 1337)
        self._held_stick = None
        self._hold_left = None
        self.motion_ready = np.zeros(0, dtype=bool)

    def reset(self, n: int):
        super().reset(n)
        self._rng.manual_seed(self._seed + 1337)
        self._held_stick = torch.full((n,), STICK["center"], dtype=torch.long, device=self.device)
        self._hold_left = torch.zeros(n, dtype=torch.long, device=self.device)

    @torch.inference_mode()
    def act(self, frames: np.ndarray, first: np.ndarray) -> np.ndarray:
        first_b = np.asarray(first, dtype=bool)
        if first_b.any():
            self.seen[first_b] = False
            self.age[first_b] = -1
            self.stage[first_b] = 0
            self.win_init[first_b] = False
            self._hold_left[first_b] = 0

        from couch.brain.pulses import PulseArm

        out = PulseArm.act(self, frames, first_b)
        firing = (self.left == self.span).cpu().numpy()
        if firing.any():
            sy, sx = (n // m for n, m in zip(frames.shape[1:3], self.size, strict=True))
            obs = torch.as_tensor(frames[firing, ::sy, ::sx], device=self.device)
            classes = self.policy(obs)[0].argmax(1).cpu().numpy()
            self.seen[np.flatnonzero(firing), classes] = True

        enter = (self.age < 0) & self.seen.all(1) & (self.left.cpu().numpy() == 0)
        self.age[enter] = 0
        self.win_init[enter] = False
        ready = self.age >= 0
        out[ready] = 0
        out[ready, 0] = STICK["center"]
        active = self.age >= self.span
        self.motion_ready = active.copy()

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

            o_sp = self.net.encode_frame_feat(p, d, dd)
            o_cl = self.net.cls_proj(cls)
            step_feat = torch.cat([o_sp, o_cl], dim=-1)

            self.feat_win = torch.roll(self.feat_win, shifts=-1, dims=1)
            self.feat_win[:, -1] = step_feat
            if fresh.any():
                self.feat_win[fresh] = step_feat[fresh].unsqueeze(1).expand(-1, self.seq_len, -1)
                self.win_init[ready] = True

            z = self.net.gru(self.feat_win, None)[0][:, -1]

            if active.any():
                g = self.cur_goal
                k_stages = g["p"].size(0)
                if k_stages > 1:
                    st_idx = torch.as_tensor(self.stage, device=self.device)
                    sim_pat = torch.bmm(p, g["p"][st_idx].transpose(1, 2)).max(dim=-1).values.mean(dim=-1)
                    arrived = (sim_pat >= g["arrive"]).cpu().numpy() & active & (self.stage < k_stages - 1)
                    self.stage[arrived] += 1
                st_idx = torch.as_tensor(self.stage, device=self.device)
                s_log, b_log, _ = self.net.act_logits(z, p, d, dd, g["p"][st_idx], g["d"][st_idx], g["psi"][st_idx])
                s_score = F.log_softmax(s_log, dim=-1)
                b_score = b_log
                if self.cfg_w > 0.0:
                    s_log0, b_log0, _ = self.net.act_logits(z, p, d, dd, None, None, None)
                    s_score = s_score + self.cfg_w * (s_score - F.log_softmax(s_log0, dim=-1))
                    b_score = b_score + self.cfg_w * (b_score - b_log0).clamp(-4.0, 6.0)

                b_probs = torch.sigmoid(b_score)
                if self.decode_mode == "argmax":
                    stick = s_score.argmax(dim=-1)
                elif self.decode_mode == "move_mass":
                    s_probs = F.softmax(s_score, dim=-1)
                    p_ctr = s_probs[:, STICK["center"]]
                    s_move = s_score.clone()
                    s_move[:, STICK["center"]] = -1e9
                    best_move = s_move.argmax(dim=-1)
                    stick = torch.where(p_ctr >= 0.5, torch.full_like(best_move, STICK["center"]), best_move)
                else:
                    need = self._hold_left <= 0
                    if need.any():
                        sp = F.softmax(s_score / max(0.05, self.decode_temp), dim=-1)
                        sampled = torch.multinomial(sp, 1, generator=self._rng).squeeze(1)
                        self._held_stick = torch.where(need, sampled, self._held_stick)
                        self._hold_left = torch.where(
                            need, torch.full_like(self._hold_left, max(1, self.decode_hold)), self._hold_left
                        )
                    stick = self._held_stick.clone()
                    self._hold_left = (self._hold_left - 1).clamp_min(0)

                if self.decode_btn == "sample":
                    btns = ((torch.rand(b_probs.shape, device=self.device, generator=self._rng) < b_probs) & self.active_btn_mask.unsqueeze(0)).to(torch.uint8)
                else:
                    btns = ((b_probs >= self.btn_thresh) & self.active_btn_mask.unsqueeze(0)).to(torch.uint8)

                pred = torch.cat([stick.unsqueeze(1).to(torch.uint8), btns], dim=1).cpu().numpy()
                out[np.ix_(active, self.cols)] = pred[active]
            self.age[ready] += 1
        return out
