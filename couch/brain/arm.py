import numpy as np
import torch

from couch.adapter.base import STICK
from couch.brain.embodied import EmbodiedBrain, EpisodicViewMemory, cross_mnn_sim
from couch.brain.eye import DualEye

STILL = STICK["center"]


class EmbodiedArm:
    def __init__(self, ckpt=None, buttons=(), allowed=None, device="cuda:0", seed=0, deterministic=False):
        self.dev = torch.device(device or "cuda:0")
        self.nb = len(buttons)
        self.allowed = np.ones(9, dtype=bool)
        if allowed is not None:
            self.allowed[:] = False
            self.allowed[:len(allowed)] = np.asarray(allowed, dtype=bool)
        self.allowed_t = torch.tensor(self.allowed, device=self.dev, dtype=torch.bool)
        self.det = bool(deterministic)
        self.seed = int(seed)
        self.ckpt_data = torch.load(ckpt, map_location="cpu", weights_only=False) if ckpt else None
        cfg = self.ckpt_data["brain_cfg"] if self.ckpt_data else {}
        self.brain = EmbodiedBrain(**cfg).to(self.dev).eval()
        if self.ckpt_data:
            self.brain.load_state_dict(self.ckpt_data["brain"])
        self.eye = None
        self.n = 0

    def reset(self, n):
        self.n = int(n)
        torch.manual_seed(self.seed)
        if self.eye is None or self.eye.n != self.n:
            eye_sd = self.ckpt_data.get("eye") if self.ckpt_data else None
            seed = int(eye_sd["seed"]) if eye_sd else 0
            self.eye = DualEye(self.dev, n_streams=self.n, seed=seed, graph=(self.n == 1))
            if eye_sd:
                self.eye.load_state_dict(eye_sd)
        else:
            self.eye.reset()
        self.st = self.brain.new_stream(self.n, device=self.dev, dtype=torch.bfloat16)
        self.mem = EpisodicViewMemory(self.n, cap=192, d=self.eye.d, device=self.dev)
        self.prev_pad = torch.zeros(self.n, 1 + self.brain.nb, dtype=torch.long, device=self.dev)
        self.prev_pad[:, 0] = STILL
        self.has_goal = torch.zeros(self.n, dtype=torch.float32, device=self.dev)
        self.g_s = torch.zeros(self.n, 64, self.eye.d, dtype=torch.float32, device=self.dev)
        self.g_v = torch.zeros(self.n, 64, self.eye.d, dtype=torch.float32, device=self.dev)
        self.prev_pblend = torch.zeros(self.n, dtype=torch.float32, device=self.dev)
        self.last_s = torch.zeros(self.n, 64, self.eye.d, dtype=torch.float32, device=self.dev)
        self.prev_rgb = torch.zeros(self.n, 3, dtype=torch.float32, device=self.dev)
        self.was_dark = torch.zeros(self.n, dtype=torch.bool, device=self.dev)
        self.warmed = False

    @torch.no_grad()
    def warm(self, frames):
        self.eye.step(frames, new=None)
        f = torch.as_tensor(np.asarray(frames), device=self.dev, dtype=torch.float32)
        if f.ndim == 3:
            f = f.unsqueeze(0)
        self.prev_rgb.copy_(f.mean(dim=(1, 2)) / 255.0)
        self.was_dark.copy_(self.prev_rgb.mean(dim=-1) < 0.08)
        self.warmed = True

    @torch.no_grad()
    def set_goal(self, goal_frames, mask):
        m = torch.as_tensor(mask, device=self.dev, dtype=torch.bool)
        if not bool(m.any()):
            return
        idx = m.nonzero().squeeze(1)
        gs, gv = self.eye.encode_goal(goal_frames[m.cpu().numpy()])
        self.g_s[idx] = gs
        self.g_v[idx] = gv
        self.has_goal[idx] = 1.0
        p0 = torch.sigmoid(self.brain.prox(self.last_s[idx], self.mem.last_v[idx], gs, gv))
        c0 = cross_mnn_sim(self.mem.last_v[idx], gv)
        self.prev_pblend[idx] = 0.65 * p0 + 0.35 * c0
        # Clear prev_stick on goal switch so the arm never blindly holds the prior driver's walk-away stick!
        self.prev_pad[idx, 0] = STILL

    @torch.no_grad()
    def clear_goal(self, mask=None):
        if mask is None:
            self.has_goal.zero_()
            self.prev_pblend.zero_()
        else:
            m = torch.as_tensor(mask, device=self.dev, dtype=torch.bool)
            self.has_goal[m] = 0.0
            self.prev_pblend[m] = 0.0

    @torch.no_grad()
    def observe(self, sent_pad):
        p = torch.as_tensor(sent_pad, device=self.dev, dtype=torch.long)
        self.prev_pad.zero_()
        self.prev_pad[:, :p.shape[-1]] = p

    @torch.no_grad()
    def act(self, frames, first):
        fst = torch.as_tensor(first, device=self.dev, dtype=torch.bool)
        if bool(fst.any()):
            self.mem.reset(fst)
            self.has_goal[fst] = 0.0
            self.prev_pblend[fst] = 0.0
            self.prev_pad[fst] = 0
            self.prev_pad[fst, 0] = STILL
            self.was_dark[fst] = False
        f_t = torch.as_tensor(np.asarray(frames), device=self.dev, dtype=torch.float32)
        if f_t.ndim == 3:
            f_t = f_t.unsqueeze(0)
        mean_rgb = f_t.mean(dim=(1, 2)) / 255.0
        is_dark = mean_rgb.mean(dim=-1) < 0.08
        emerged = (~fst) & self.was_dark & (~is_dark)
        rgb_jump = (mean_rgb - self.prev_rgb).abs().max(dim=-1).values
        is_flash = (~fst) & (~is_dark) & (~self.was_dark) & (rgb_jump > 0.22)
        pain_sig = (is_dark | is_flash).float()
        new_life = (fst | emerged).float()
        self.prev_rgb.copy_(mean_rgb)
        self.was_dark.copy_(is_dark)

        eye_new = None if self.warmed else fst
        self.warmed = False
        S, M, V = self.eye.step(frames, new=eye_new)
        self.last_s.copy_(S)
        d_step, d_novel = self.mem.step(S, V, store=True)
        hg_b = self.has_goal > 0.5
        cmnn = torch.where(hg_b, cross_mnn_sim(V, self.g_v), torch.zeros(self.n, device=self.dev))
        prox_p = torch.where(hg_b, torch.sigmoid(self.brain.prox(S, V, self.g_s, self.g_v)), torch.zeros(self.n, device=self.dev))
        p_blend = 0.65 * prox_p + 0.35 * cmnn
        d_pb = torch.where(hg_b & (~fst), p_blend - self.prev_pblend, torch.zeros(self.n, device=self.dev))
        self.prev_pblend.copy_(torch.where(hg_b, p_blend, torch.zeros_like(p_blend)))
        sense = torch.stack([d_step, d_novel, cmnn, prox_p, d_pb, self.has_goal, pain_sig, new_life], -1)
        with torch.autocast("cuda", torch.bfloat16):
            _, hl, mu, logstd, bl, _ = self.brain.step(self.st, S, M, V, self.g_s, self.g_v, self.has_goal,
                                                       self.prev_pad, sense, new=fst)
        pad, _, _, _, _ = self.brain.sample_pad(hl, mu, logstd, bl, prev_stick=self.prev_pad[:, 0], allowed=self.allowed_t, deterministic=self.det)
        self.prev_pad.copy_(pad)
        return pad[:, :1 + self.nb].cpu().numpy().astype(np.uint8)
