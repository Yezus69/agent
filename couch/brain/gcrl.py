"""Goal-conditioned closed-loop visuomotor control (GCBC and Contrastive RL)."""

import math
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from couch.adapter.base import CELLS, STICK, stick_dir
from couch.brain.pulses import PulseArm
from couch.brain.tri_eye import GRID_H, GRID_W, TriEye

_EYE_CACHE: dict[tuple[str, int], TriEye] = {}


def _shared_eye(device, batch_size: int) -> TriEye:
    key = (str(torch.device(device)), int(batch_size))
    eye = _EYE_CACHE.get(key)
    if eye is None:
        eye = TriEye(
            device=device,
            batch_size=batch_size,
            use_vjepa=False,
            use_cudagraph=torch.device(device).type == "cuda",
        )
        _EYE_CACHE[key] = eye
    return eye


def flip_stick_map() -> list[int]:
    dirs = [stick_dir(c) for c in range(CELLS)]
    out = []
    for x, y, ring in dirs:
        best = min(range(CELLS), key=lambda k: (dirs[k][0] + x) ** 2 + (dirs[k][1] - y) ** 2 + 10 * (dirs[k][2] != ring))
        out.append(best)
    return out


FLIP_STICK = flip_stick_map()


def _grid_coords(h: int, w: int) -> torch.Tensor:
    yy = torch.linspace(-1.0, 1.0, h).view(h, 1).expand(h, w)
    xx = torch.linspace(-1.0, 1.0, w).view(1, w).expand(h, w)
    return torch.stack([yy, xx], dim=-1).reshape(h * w, 2)


class SpatialConv(nn.Module):
    def __init__(self, in_ch: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 64, 3, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.GroupNorm(8, 128),
            nn.SiLU(),
            nn.Conv2d(128, 128, 3, stride=2, padding=1),
            nn.GroupNorm(8, 128),
            nn.SiLU(),
            nn.Conv2d(128, 64, 1),
            nn.SiLU(),
        )
        self.fc = nn.Sequential(nn.Linear(64 * 4 * 5, out_dim), nn.LayerNorm(out_dim), nn.SiLU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.net(x).flatten(1))


class SpatialGoalNet(nn.Module):
    def __init__(self, patch_dim: int, n_buttons: int, hidden: int = 256, cls_dim: int = 768):
        super().__init__()
        self.patch_dim = patch_dim
        self.n_buttons = n_buttons
        self.hidden = hidden
        self.cls_dim = cls_dim

        self.register_buffer("coords", _grid_coords(GRID_H, GRID_W))
        self.register_buffer("mu_p", torch.zeros(768))
        self.register_buffer("u_p", torch.eye(768, patch_dim))
        self.register_buffer("mu_cls", torch.zeros(768))
        self.register_buffer("log_pi_beta", torch.full((CELLS,), -math.log(CELLS)))

        self.patch_proj = nn.Linear(patch_dim, 32)
        self.cls_proj = nn.Sequential(nn.Linear(cls_dim, 128), nn.LayerNorm(128), nn.SiLU())
        self.obs_conv = SpatialConv(32 + 4, 256)
        self.gru = nn.GRU(256 + 128, hidden, batch_first=True)

        self.goal_conv = SpatialConv(32 + 3, 256)
        self.goal_head = nn.Sequential(nn.Linear(256 + 128, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Linear(hidden, hidden))

        self.stick_emb = nn.Embedding(CELLS, 64)
        self.btn_enc = nn.Linear(n_buttons, 32)
        self.q_head = nn.Sequential(
            nn.Linear(hidden + 64 + 32, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
        )
        self.drop = nn.Dropout(0.15)
        self.log_scale = nn.Parameter(torch.tensor(math.log(5.0)))
        self.q_bias = nn.Parameter(torch.zeros(1))

        self.actor_conv = SpatialConv(32 + 4 + 8, 256)
        self.actor_mlp = nn.Sequential(
            nn.Linear(256 + hidden + hidden + 5, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
        )
        self.stick_out = nn.Linear(256, CELLS)
        self.btn_out = nn.Linear(256, n_buttons)

    def project_raw(self, patches: torch.Tensor, cls: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        p = F.normalize((patches.float() - self.mu_p) @ self.u_p, dim=-1)
        c = F.normalize(cls.float() - self.mu_cls, dim=-1)
        return p, c

    def _obs_map(self, p: torch.Tensor, d: torch.Tensor, dd: torch.Tensor) -> torch.Tensor:
        pf = self.patch_proj(p).transpose(1, 2).reshape(-1, 32, GRID_H, GRID_W)
        return torch.cat([pf, d, dd], dim=1)

    def encode_frame_feat(self, p: torch.Tensor, d: torch.Tensor, dd: torch.Tensor) -> torch.Tensor:
        return self.obs_conv(self._obs_map(p, d, dd))

    def encode_goal(self, p_g: torch.Tensor, d_g: torch.Tensor, cls_g: torch.Tensor) -> torch.Tensor:
        pf = self.patch_proj(p_g).transpose(1, 2).reshape(-1, 32, GRID_H, GRID_W)
        g_sp = self.goal_conv(torch.cat([pf, d_g], dim=1))
        g_cl = self.cls_proj(cls_g)
        return F.normalize(self.goal_head(torch.cat([g_sp, g_cl], dim=-1)), dim=-1)

    def encode_seq(self, p: torch.Tensor, d: torch.Tensor, dd: torch.Tensor, cls: torch.Tensor):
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

    def q_emb(self, z: torch.Tensor, stick: torch.Tensor, btns: torch.Tensor):
        phi_sa = F.normalize(self.q_head(self.drop(torch.cat([z, self.stick_emb(stick), self.btn_enc(btns.float())], dim=-1))), dim=-1)
        scale = self.log_scale.exp().clamp(1.0, 25.0)
        return phi_sa, scale

    def q_all_sticks_emb(self, z: torch.Tensor, btns: torch.Tensor):
        b = z.size(0)
        sticks = torch.arange(CELLS, device=z.device).unsqueeze(0).expand(b, CELLS)
        z_exp = z.unsqueeze(1).expand(b, CELLS, -1)
        b_exp = self.btn_enc(btns.float()).unsqueeze(1).expand(b, CELLS, -1)
        phi = F.normalize(self.q_head(self.drop(torch.cat([z_exp, self.stick_emb(sticks), b_exp], dim=-1))), dim=-1)
        scale = self.log_scale.exp().clamp(1.0, 25.0)
        return phi, scale

    def q_all_sticks(self, z: torch.Tensor, btns: torch.Tensor, psi_g: torch.Tensor) -> torch.Tensor:
        phi, scale = self.q_all_sticks_emb(z, btns)
        return (phi * psi_g.unsqueeze(1)).sum(dim=-1) * scale + self.q_bias

    def v_from_q(self, q_all: torch.Tensor) -> torch.Tensor:
        return torch.logsumexp(q_all + self.log_pi_beta, dim=-1)

    def q_single_buttons(self, z: torch.Tensor, stick: torch.Tensor, psi_g: torch.Tensor) -> torch.Tensor:
        """Evaluate Q(z, stick, btn_k, psi_g) for no-button (col 0) and each single button k (cols 1..n_btn)."""
        b = z.size(0)
        nb = self.n_buttons
        eye_b = torch.zeros(nb + 1, nb, device=z.device)
        eye_b[1:] = torch.eye(nb, device=z.device)
        z_exp = z.unsqueeze(1).expand(b, nb + 1, -1)
        s_exp = self.stick_emb(stick).unsqueeze(1).expand(b, nb + 1, -1)
        b_exp = self.btn_enc(eye_b).unsqueeze(0).expand(b, -1, -1)
        phi = F.normalize(self.q_head(torch.cat([z_exp, s_exp, b_exp], dim=-1)), dim=-1)
        scale = self.log_scale.exp().clamp(1.0, 25.0)
        return (phi * psi_g.unsqueeze(1)).sum(dim=-1) * scale + self.q_bias

    def act_logits(self, z: torch.Tensor, p_t: torch.Tensor, d_t: torch.Tensor, dd_t: torch.Tensor, p_g: torch.Tensor | None, d_g: torch.Tensor | None, psi_g: torch.Tensor | None):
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
        feat = self.drop(self.actor_mlp(self.drop(torch.cat([a_sp, z, psi_in, rev_sum], dim=-1))))
        return self.stick_out(feat), self.btn_out(feat), rev_sum


class _BaseGoalArm(PulseArm):
    default_q_alpha = 0.0

    def __init__(self, ckpt, buttons, allowed, device, seed=0):
        super().__init__(ckpt, buttons, allowed, device, seed)
        data = torch.load(ckpt, map_location="cpu", weights_only=True)
        cfg = data["gcrl"]
        self.seq_len = int(cfg.get("seq_len", 8))
        self.eye = _shared_eye(device, 1)
        self.net = SpatialGoalNet(cfg["patch_dim"], len(data["buttons"]), hidden=cfg["hidden"]).to(device).eval()
        self.net.load_state_dict(cfg["weights"])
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
        self.q_alpha = self.default_q_alpha if self.default_q_alpha is not None else float(cfg.get("q_alpha", 0.0))
        self.cfg_w = float(cfg.get("cfg_w", 0.0))
        self.motion_ready = np.zeros(0, dtype=bool)

    def set_task(self, goal: str):
        self.goal_text = goal
        self.cur_goal = self.goals[goal]

    @torch.inference_mode()
    def set_goal_frames(self, frames: np.ndarray, arrive: float | None = None):
        arr = frames[None] if frames.ndim == 3 else frames
        eye = _shared_eye(self.device, len(arr))
        st = eye.encode_static(arr)
        d_n = st["depth_n"]
        gx = F.pad(d_n[:, :, 1:] - d_n[:, :, :-1], (0, 1))
        gy = F.pad(d_n[:, 1:, :] - d_n[:, :-1, :], (0, 0, 0, 1))
        d = torch.stack([d_n, gx, gy], dim=1).float()
        p, cls = self.net.project_raw(st["p"], st["cls"])
        psi = self.net.encode_goal(p, d, cls)
        self.goal_text = "custom_visual_goal"
        self.cur_goal = {
            "p": p,
            "d": d,
            "cls": cls,
            "psi": psi,
            "arrive": float(arrive if arrive is not None else next(iter(self.goals.values()))["arrive"]),
        }

    def reset(self, n: int):
        super().reset(n)
        self.seen = np.zeros((n, self.policy.recognize.out_features), dtype=bool)
        self.age = np.full(n, -1, dtype=np.int64)
        self.motion_ready = np.zeros(n, dtype=bool)
        self.stage = np.zeros(n, dtype=np.int64)
        self.eye = _shared_eye(self.device, n)
        self.feat_win = torch.zeros(n, self.seq_len, 256 + 128, device=self.device)
        self.win_init = np.zeros(n, dtype=bool)
        self.prev_d0 = torch.zeros(n, 1, GRID_H, GRID_W, device=self.device)

    @torch.inference_mode()
    def warm(self, frames: np.ndarray):
        n = len(frames)
        self.reset(n)
        zeros = np.zeros_like(frames)
        # Prime opener + GPU pulse + full act path including stage transition and q_single_buttons
        _ = self.act(zeros, np.ones(n, dtype=bool))
        self.seen[:] = True
        self.left.zero_()
        self.age[:] = self.span
        _ = self.act(zeros, np.zeros(n, dtype=bool))
        self.reset(n)

    @torch.inference_mode()
    def act(self, frames: np.ndarray, first: np.ndarray) -> np.ndarray:
        first_b = np.asarray(first, dtype=bool)
        self.seen[first_b] = False
        self.age[first_b] = -1
        self.stage[first_b] = 0
        self.win_init[first_b] = False

        out = super().act(frames, first_b)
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
                    # Alignment-invariant patch match (handles arbitrary camera rotation)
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
                btns_init = (torch.sigmoid(b_score) >= self.btn_thresh).float()
                if self.q_alpha > 0.0:
                    q_all = self.net.q_all_sticks(z, btns_init, g["psi"][st_idx])
                    q_norm = (q_all - q_all.mean(dim=-1, keepdim=True)) / q_all.std(dim=-1, keepdim=True).clamp_min(1e-3)
                    stick = (s_score + self.q_alpha * q_norm).argmax(dim=-1)
                    q_btn = self.net.q_single_buttons(z, stick, g["psi"][st_idx])
                    q_btn_adv = (q_btn[:, 1:] - q_btn[:, :1]) / q_all.std(dim=-1, keepdim=True).clamp_min(1e-3)
                    btns = (torch.sigmoid(b_score + self.q_alpha * q_btn_adv) >= self.btn_thresh).to(torch.uint8)
                else:
                    stick = s_score.argmax(dim=-1)
                    btns = btns_init.to(torch.uint8)
                pred = torch.cat([stick.unsqueeze(1).to(torch.uint8), btns], dim=1).cpu().numpy()
                out[np.ix_(active, self.cols)] = pred[active]
            self.age[ready] += 1
        return out


class GcbcArm(_BaseGoalArm):
    default_q_alpha = 0.0


class GcrlActorArm(_BaseGoalArm):
    default_q_alpha = 0.0


class GcrlArm(_BaseGoalArm):
    default_q_alpha = None
