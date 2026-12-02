import numpy as np
import torch

from couch.adapter.base import STICK
from couch.brain.embodied import EmbodiedBrain, EpisodicViewMemory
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
            n0 = float(eye_sd["n0"]) if eye_sd else 4.0
            self.eye = DualEye(self.dev, n_streams=self.n, seed=seed, n0=n0, graph=(self.n == 1))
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
        self.prev_gsim = torch.zeros(self.n, dtype=torch.float32, device=self.dev)
        self.warmed = False

    @torch.no_grad()
    def warm(self, frames):
        self.eye.step(frames, new=None, update_norm=True)
        self.warmed = True

    @torch.no_grad()
    def set_goal(self, goal_frames, mask):
        m = torch.as_tensor(mask, device=self.dev, dtype=torch.bool)
        if not bool(m.any()):
            return
        idx = m.nonzero().squeeze(1)
        gs, gv = self.eye.encode_goal(goal_frames[m.cpu().numpy()], streams=idx)
        self.g_s[idx] = gs
        self.g_v[idx] = gv
        self.has_goal[idx] = 1.0
        self.prev_gsim[idx] = (self.mem.last_v[idx] * gv).sum(-1).mean(-1)

    @torch.no_grad()
    def clear_goal(self, mask=None):
        if mask is None:
            self.has_goal.zero_()
        else:
            self.has_goal[torch.as_tensor(mask, device=self.dev, dtype=torch.bool)] = 0.0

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
            self.prev_gsim[fst] = 0.0
            self.prev_pad[fst] = 0
            self.prev_pad[fst, 0] = STILL
        eye_new = None if self.warmed else fst
        self.warmed = False
        S, M, V = self.eye.step(frames, new=eye_new, update_norm=True)
        d_step, d_novel = self.mem.step(S, V, store=True)
        gsim = torch.where(self.has_goal > 0.5, (V * self.g_v).sum(-1).mean(-1), torch.zeros(self.n, device=self.dev))
        d_gsim = torch.where(self.has_goal > 0.5, gsim - self.prev_gsim, torch.zeros(self.n, device=self.dev))
        self.prev_gsim.copy_(gsim)
        sense = torch.stack([d_step, d_novel, gsim, d_gsim, self.has_goal, fst.float()], -1)
        with torch.autocast("cuda", torch.bfloat16):
            _, sl, bl, _ = self.brain.step(self.st, S, M, V, self.g_s, self.g_v, self.has_goal,
                                           self.prev_pad, sense, new=fst)
        pad, _ = self.brain.sample_pad(sl, bl, allowed=self.allowed_t, deterministic=self.det)
        self.prev_pad.copy_(pad)
        return pad[:, :1 + self.nb].cpu().numpy().astype(np.uint8)
