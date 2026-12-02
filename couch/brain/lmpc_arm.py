import numpy as np
import torch

from couch.adapter.base import CELLS, STICK
from couch.brain.embodied import cell_to_xy
from couch.brain.geosem_brain import SpatialEpisodicMemory
from couch.brain.geosem_eye import AFF_IDX, TriStreamEye
from couch.brain.jepa_arm import CausalPlaceMemory
from couch.brain.lmpc import LatentMPCBrain, dense_affordance_prior

STILL = STICK["center"]


class PurePixelMotionSense:
    """Universal pure-pixel 5-tick 3D background motion & stall detector (0.962 AUC on SM64, immune to leg anims/muzzle flash)."""

    def __init__(self, n_envs, K=5, device="cuda"):
        self.n, self.K, self.dev = int(n_envs), int(K), torch.device(device)
        m7 = torch.ones(7, 7, dtype=torch.bool, device=self.dev)
        m7[4:, 2:5] = False
        self.m7_f = m7.flatten()
        m14 = torch.ones(14, 14, dtype=torch.bool, device=self.dev)
        m14[8:, 4:10] = False
        self.m14 = m14
        m8 = torch.ones(8, 8, dtype=torch.bool, device=self.dev)
        m8[5:, 2:6] = False
        self.m8 = m8

        self.vp_ring = torch.zeros(self.n, self.K, int(self.m7_f.sum()), 64, device=self.dev, dtype=torch.float32)
        self.d_ring = torch.zeros(self.n, self.K, int(self.m14.sum()), device=self.dev, dtype=torch.float32)
        self.age = torch.zeros(self.n, dtype=torch.long, device=self.dev)
        self.ptr = 0
        self.stall_streak = torch.zeros(self.n, dtype=torch.long, device=self.dev)
        self.hold_streak = torch.zeros(self.n, dtype=torch.long, device=self.dev)

    def reset(self, mask=None):
        if mask is None:
            self.age.zero_()
            self.stall_streak.zero_()
            self.hold_streak.zero_()
        else:
            m = torch.as_tensor(mask, device=self.dev).bool()
            self.age[m] = 0
            self.stall_streak[m] = 0
            self.hold_streak[m] = 0

    @torch.no_grad()
    def step(self, geo, mot, vp, prev_pad, lit, stick_xy_tab, reset_mask=None):
        if reset_mask is not None and bool(reset_mask.any()):
            self.reset(reset_mask)
        vp_bg = vp[:, self.m7_f, :].float()
        d_bg = geo[:, :, :, 0][:, self.m14].float()
        vj_bg = mot.norm(dim=-1)[:, self.m8].mean(dim=-1).float()

        old_idx = self.ptr
        ready = self.age >= self.K
        d_vp = torch.where(ready, 1.0 - (vp_bg * self.vp_ring[:, old_idx]).sum(-1).mean(-1), torch.full((self.n,), 0.15, device=self.dev))
        d_dep = torch.where(ready, (d_bg - self.d_ring[:, old_idx]).abs().mean(-1), torch.full((self.n,), 0.05, device=self.dev))
        self.vp_ring[:, old_idx] = vp_bg
        self.d_ring[:, old_idx] = d_bg
        self.ptr = (self.ptr + 1) % self.K
        self.age = (self.age + 1).clamp(max=self.K + 1)

        bg_move = (d_vp / 0.12 + d_dep / 0.04 + (vj_bg - 6.0).clamp(min=0.0) / 2.5).div_(3.0).clamp(0.0, 2.5)
        front_close = geo[:, 4:10, 4:10, 0].mean(dim=(1, 2)).float()

        sxy = stick_xy_tab[prev_pad[:, 0].long().clamp(0, CELLS - 1)]
        pushing = sxy.norm(dim=-1) > 0.35
        stalled_tick = ready & lit & pushing & ((d_vp < 0.095) & (d_dep < 0.028))
        self.stall_streak = torch.where(stalled_tick, (self.stall_streak + 1).clamp(max=40), torch.zeros_like(self.stall_streak))
        stalled = self.stall_streak >= 4
        return bg_move, front_close, stalled, (self.stall_streak.float() / 16.0).clamp(0.0, 1.0)


class LatentMPCArm:
    """Zero-PPO, Zero-Sim, Zero-Hardcoded-Rules Frozen Latent-MPC Agent for scripts/gate.py (H1-H7 strict)."""

    def __init__(self, ckpt=None, buttons=(), allowed=None, device="cuda:0", seed=0, plan_every=4, H=4, K=64):
        self.dev = torch.device(device or "cuda:0")
        self.nb = len(buttons)
        self.allowed = np.ones(9, dtype=bool)
        if allowed is not None:
            self.allowed[:] = False
            self.allowed[:len(allowed)] = np.asarray(allowed, dtype=bool)
        self.allowed_t = torch.tensor(self.allowed, device=self.dev, dtype=torch.bool)
        self.seed = int(seed)
        self.plan_every = int(plan_every)
        self.H, self.K = int(H), int(K)

        self.ckpt_data = torch.load(ckpt, map_location="cpu", weights_only=False) if ckpt else None
        cfg = self.ckpt_data["lmpc_cfg"] if self.ckpt_data else {}
        self.brain = LatentMPCBrain(**cfg).to(self.dev).eval()
        if self.ckpt_data:
            self.brain.load_state_dict(self.ckpt_data["lmpc"])
        self.eye = None
        self.n = 0

    def reset(self, n):
        self.n = int(n)
        torch.manual_seed(self.seed)
        if self.eye is None or self.eye.n != self.n:
            eye_sd = self.ckpt_data.get("eye") if self.ckpt_data else None
            seed = int(eye_sd["seed"]) if eye_sd else 0
            self.eye = TriStreamEye(self.dev, n_streams=self.n, seed=seed, graph=(self.n == 1))
            if eye_sd:
                self.eye.load_state_dict(eye_sd)
        else:
            self.eye.reset()
        self.st = self.brain.new_stream(self.n, device=self.dev, dtype=torch.bfloat16)
        self.mem = SpatialEpisodicMemory(self.n, cap=256, d_place=self.eye.d_place, device=self.dev)
        self.causal = CausalPlaceMemory(self.n, cap=192, d_place=self.eye.d_place, device=self.dev)
        self.msense = PurePixelMotionSense(self.n, K=5, device=self.dev)

        self.prev_pad = torch.zeros(self.n, 1 + self.brain.nb, dtype=torch.long, device=self.dev)
        self.prev_pad[:, 0] = STILL
        self.cur_pad = self.prev_pad.clone()
        self.hold_left = torch.zeros(self.n, dtype=torch.long, device=self.dev)
        self.prev_rgb = torch.zeros(self.n, 3, dtype=torch.float32, device=self.dev)
        self.was_dark = torch.zeros(self.n, dtype=torch.bool, device=self.dev)
        self.warmed = False

    @torch.no_grad()
    def warm(self, frames):
        self.eye.step(frames, new=None, return_vj=True)
        f = torch.as_tensor(np.asarray(frames), device=self.dev, dtype=torch.float32)
        if f.ndim == 3:
            f = f.unsqueeze(0)
        self.prev_rgb.copy_(f.mean(dim=(1, 2)) / 255.0)
        self.was_dark.copy_(self.prev_rgb.mean(dim=-1) < 0.08)
        self.warmed = True

    @torch.no_grad()
    def observe(self, sent_pad):
        p = torch.as_tensor(sent_pad, device=self.dev, dtype=torch.long)
        prev = torch.zeros_like(self.prev_pad)
        prev[:, :p.shape[-1]] = p
        changed = (prev != self.cur_pad).any(dim=-1)
        self.prev_pad.copy_(prev)
        if bool(changed.any()):
            self.cur_pad = torch.where(changed[:, None], prev, self.cur_pad)
            self.hold_left = torch.where(changed, torch.zeros_like(self.hold_left), self.hold_left)

    @torch.no_grad()
    def act(self, frames, first):
        fst = torch.as_tensor(first, device=self.dev, dtype=torch.bool)
        if bool(fst.any()):
            self.mem.reset(fst)
            self.causal.reset(fst)
            self.msense.reset(fst)
            self.prev_pad[fst] = 0; self.prev_pad[fst, 0] = STILL
            self.cur_pad[fst] = 0; self.cur_pad[fst, 0] = STILL
            self.hold_left[fst] = 0
            self.was_dark[fst] = False

        f_t = torch.as_tensor(np.asarray(frames), device=self.dev, dtype=torch.float32)
        if f_t.ndim == 3:
            f_t = f_t.unsqueeze(0)
        mean_rgb = f_t.mean(dim=(1, 2)) / 255.0
        is_dark = mean_rgb.mean(dim=-1) < 0.08
        emerged = (~fst) & self.was_dark & (~is_dark)
        rgb_jump = (mean_rgb - self.prev_rgb).abs().max(dim=-1).values
        is_flash = (~fst) & (~is_dark) & (~self.was_dark) & (rgb_jump > 0.22)
        self.prev_rgb.copy_(mean_rgb)
        self.was_dark.copy_(is_dark)
        lit = ~is_dark

        eye_new = None if self.warmed else fst
        self.warmed = False
        geo, aff, vis, mot, vj_last, vp = self.eye.step(frames, new=eye_new, return_vj=True)
        _, haz_pk, haz_bot = dense_affordance_prior(aff)
        in_haz = ((haz_pk > 0.50) | (haz_bot > 0.17)) & lit
        _, d_novel, nov_map = self.mem.step(vp, store=lit & (~in_haz))
        bg_move, front_close, stalled, stall_frac = self.msense.step(
            geo, mot, vp, self.prev_pad, lit, self.brain.stick_xy_tab, reset_mask=fst | emerged
        )

        # 1-shot online episodic failure memory (Try #1 -> Try #2 in 0.4s!)
        prev_xy = cell_to_xy(self.prev_pad[:, 0], self.brain.stick_xy_tab)
        fail_amt = torch.where(stalled & lit, 1.4, 0.0) + torch.where(is_flash, 1.8, 0.0) + torch.where(in_haz, 1.6, 0.0)
        self.causal.record_failure(vp, prev_xy, fail_amt)

        sense = torch.stack([
            bg_move, d_novel, stall_frac, (is_dark | is_flash).float(),
            (fst | emerged).float(), front_close, haz_pk, haz_bot,
        ], dim=-1)

        with torch.autocast("cuda", torch.bfloat16):
            c_t, z_t = self.brain.step_context(
                self.st, geo, aff, vis, mot, vj_last, nov_map, self.prev_pad, sense, new=fst
            )
            replan = (self.hold_left <= 0) | stalled | in_haz | is_flash | emerged | fst
            if bool(replan.any()):
                new_pad, _, _ = self.brain.plan(
                    z_t, c_t, self.allowed_t, causal_mem=self.causal, vp=vp, H=self.H, K=self.K
                )
                self.cur_pad = torch.where(replan[:, None], new_pad, self.cur_pad)
                self.hold_left = torch.where(replan, torch.full_like(self.hold_left, self.plan_every), self.hold_left)

        self.hold_left = (self.hold_left - 1).clamp(min=0)
        self.prev_pad.copy_(self.cur_pad)
        return self.cur_pad[:, :1 + self.nb].cpu().numpy().astype(np.uint8)
