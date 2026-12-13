from pathlib import Path

import numpy as np
import torch

from couch.adapter.base import STICK
from couch.brain.motor.net import MotorNet
from couch.brain.motor.perception import MotorEye
from couch.brain.motor.tracker import MODE_ID, VisualTargetTracker


class MotorArm:
    """Frozen 10 Hz real-time embodied motor controller ('the 8-year-old's hands').

    Compatible with BOTH `scripts/motor_exam.py` (`set_intent`) AND `scripts/gate.py` (`set_goal`, `observe`, `warm`).
    Strictly pixels-in / pad-out (H1-H7, D087). Runs in <6 ms B=1 on RTX 4090.
    """

    def __init__(self, ckpt=None, buttons=(), allowed=None, device="cuda:0", seed=0, deterministic: bool = True):
        self.buttons = tuple(buttons)
        self.nb = len(self.buttons)
        self.device = torch.device(device)
        self.deterministic = bool(deterministic)
        self.allowed_np = (
            np.ones(self.nb, dtype=bool) if allowed is None else np.asarray(allowed, dtype=bool)
        )
        self.allowed_t = torch.as_tensor(self.allowed_np, device=self.device, dtype=torch.bool)
        torch.manual_seed(int(seed))

        self.net = MotorNet(nb=self.nb).to(self.device).eval()
        self.dino_mean = None
        if ckpt is not None and str(ckpt) != "":
            data = torch.load(Path(ckpt), map_location="cpu", weights_only=False)
            sd = data["net"] if isinstance(data, dict) and "net" in data else data
            missing, unexpected = self.net.load_state_dict(sd, strict=True)
            assert not missing and not unexpected, f"checkpoint mismatch: {missing} {unexpected}"
            if isinstance(data, dict) and "dino_mean" in data and data["dino_mean"] is not None:
                self.dino_mean = data["dino_mean"]

        self.eye: MotorEye | None = None
        self.tracker: VisualTargetTracker | None = None
        self.h: torch.Tensor | None = None
        self.n = 0
        self.default_mode = "recover"  # Free-roam anti-stuck exploration when no explicit goal is set (gate.py free-roam)

    def _ensure(self, n: int):
        n = int(n)
        if self.eye is None or self.n != n:
            self.n = n
            self.eye = MotorEye(device=str(self.device), batch_size=n, use_cudagraph=True)
            if self.dino_mean is not None:
                self.eye.set_dino_mean(self.dino_mean)
            self.tracker = VisualTargetTracker(n=n, nb=self.nb, device=self.device)
            self.h = torch.zeros(1, n, self.net.hidden, device=self.device)

    def reset(self, n: int):
        self._ensure(n)
        self.eye.reset(n)
        self.tracker.reset(n)
        self.tracker.set_intent(self.default_mode)
        self.h.zero_()

    @torch.no_grad()
    def warm(self, frames: np.ndarray):
        self._ensure(len(frames))
        self.eye.step(frames, first=np.ones(self.n, dtype=bool))

    @torch.no_grad()
    def set_intent(self, mode, uv=None, param=None, goal_frame=None, mask=None):
        self._ensure(self.n or (len(uv) if uv is not None else 1))
        goal_pn = goal_dn = None
        if goal_frame is not None:
            st = self.eye.eye.encode_static(goal_frame)
            p_f = st["p"].float()
            mu = self.eye.dino_mean if self.eye.dino_mean is not None else p_f.mean(dim=(0, 1), keepdim=True)
            goal_pn = torch.nn.functional.normalize(p_f - mu, dim=-1)
            goal_dn = st["depth_n"].float()
        self.tracker.set_intent(mode=mode, uv=uv, param=param, goal_pn=goal_pn, goal_dn=goal_dn, mask=mask)
        if mask is None:
            self.h.zero_()
        else:
            m = torch.as_tensor(mask, device=self.device, dtype=torch.bool)
            self.h[:, m] = 0.0

    @torch.no_grad()
    def set_goal(self, frames: np.ndarray, mask: np.ndarray):
        """Official scripts/gate.py homing hook: set whole-frame visual goal I_goal."""
        self._ensure(len(frames))
        self.set_intent("home", goal_frame=frames, mask=mask)

    def observe(self, executed_pad: np.ndarray):
        if self.tracker is not None:
            self.tracker.observe_pad(executed_pad)

    @torch.no_grad()
    def act(self, frames: np.ndarray, first: np.ndarray) -> np.ndarray:
        self._ensure(len(frames))
        first_np = np.asarray(first, dtype=bool)
        if first_np.any():
            ft = torch.as_tensor(first_np, device=self.device, dtype=torch.bool)
            self.h[:, ft] = 0.0
        eye_out = self.eye.step(frames, first=first_np, update_mean=False)
        trk = self.tracker.step(eye_out, first=first_np)
        z_dino = self.net.project_dino(eye_out["p"])
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            out = self.net.step(
                z_dino,
                eye_out["depth_map"],
                trk["t_map"],
                trk["s_vec"],
                h=self.h,
                deterministic=self.deterministic,
                allowed_btn=self.allowed_t,
            )
        self.h = out["hn"].detach()
        pad = np.zeros((self.n, 1 + self.nb), dtype=np.uint8)
        pad[:, 0] = out["stick"].cpu().numpy().astype(np.uint8)
        pad[:, 1:] = out["btn"].cpu().numpy().astype(np.uint8)
        pad[:, 1:] *= self.allowed_np
        # Update prev_pad immediately in case caller doesn't invoke observe()
        self.tracker.observe_pad(pad)
        return pad

    def close(self):
        pass
