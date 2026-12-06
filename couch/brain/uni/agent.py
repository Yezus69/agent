import numpy as np
import torch
import torch.nn.functional as F

from couch.adapter.base import CELLS
from couch.brain.hud_sense import FastGpuHud
from couch.brain.tri_eye import TriEye
from couch.brain.uni.net import UniNet
from couch.brain.vge.motor import STILL, UNIT, apply_button_hygiene


class UniArm:
    """Standalone Frozen Real-Time Universal Agent (has_goal=0, beta=0, ZERO VLM, ZERO chains, H1-H7 & D087).

    Drop-in compatible with scripts/gate.py --mode rt, scripts/summit.py, and non-HUD physics tasks (balltoss).
    """

    def __init__(
        self,
        ckpt: str | None = None,
        buttons: tuple[str, ...] = ("A", "B", "Z", "START", "C_LEFT", "C_RIGHT"),
        allowed: list[int] | np.ndarray | None = None,
        device: str | None = None,
        seed: int = 777,
        game: str = "sm64",
        n_stick: int = CELLS,
        use_hud: bool | None = None,
    ):
        self.game = str(game)
        self.buttons = tuple(buttons)
        self.nb = len(self.buttons)
        self.n_stick = int(n_stick)
        self.device = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
        self.seed = int(seed)

        if allowed is None:
            self.allowed = np.ones(self.nb, dtype=bool)
        else:
            arr = np.asarray(allowed)
            if arr.dtype == bool and len(arr) == self.nb:
                self.allowed = arr.copy()
            else:
                self.allowed = np.zeros(self.nb, dtype=bool)
                for idx in arr:
                    if 0 <= int(idx) < self.nb:
                        self.allowed[int(idx)] = True
        self.idx_a = self.buttons.index("A") if "A" in self.buttons else 0

        ch, h_dim = 96, 384
        self.ckpt_buttons = self.buttons
        sd = None
        if ckpt:
            data = torch.load(ckpt, map_location=self.device, weights_only=False)
            ch = int(data.get("ch", ch))
            h_dim = int(data.get("h_dim", h_dim))
            self.n_stick = int(data.get("n_stick", self.n_stick))
            if "game" in data:
                self.game = str(data["game"])
            if "buttons" in data and data["buttons"] is not None:
                self.ckpt_buttons = tuple(data["buttons"])
            sd = data["model"] if "model" in data else data
        self.ckpt_nb = len(self.ckpt_buttons)
        ckpt_idx = {name: i for i, name in enumerate(self.ckpt_buttons)}
        self._ext_pairs = [(ei, ckpt_idx[name]) for ei, name in enumerate(self.buttons) if name in ckpt_idx]

        self.use_hud = (self.game in ("sm64", "doom")) if use_hud is None else bool(use_hud)
        self.net = UniNet(n_buttons=self.ckpt_nb, n_stick=self.n_stick, ch=ch, h_dim=h_dim).to(self.device).eval()
        if sd is not None:
            missing, _ = self.net.load_state_dict(sd, strict=False)
            bad_m = [k for k in missing if not k.startswith("goal_net.")]
            assert not bad_m, f"Missing UniNet auto weights: {bad_m[:8]}"

        self.eye: TriEye | None = None
        self.hud: FastGpuHud | None = None
        self.n = 0
        self.h: torch.Tensor | None = None
        self.prev_cell: np.ndarray | None = None
        self.prev_act: np.ndarray | None = None
        self.hold_len: np.ndarray | None = None
        self.still_age: np.ndarray | None = None
        self.post_txt_cd: np.ndarray | None = None
        self.rng = np.random.default_rng(self.seed)
        self.tick = 0

    def reset(self, n: int):
        n = int(n)
        if self.eye is None or self.n != n:
            self.n = n
            self.eye = TriEye(self.device, batch_size=self.n, use_vjepa=False, use_cudagraph=(self.device.type == "cuda"))
            if self.hud is not None:
                self.hud.close()
                self.hud = None
            if self.use_hud:
                self.hud = FastGpuHud(self.game, self.n, self.device)
        else:
            self.eye.reset(self.n)
            if self.hud is not None:
                self.hud.reset()
        self.h = self.net.init_hidden(self.n, self.device)
        self.prev_cell = np.full(self.n, min(STILL, self.n_stick - 1), dtype=np.int64)
        self.prev_act = np.zeros((self.n, 2 + self.ckpt_nb), dtype=np.float32)
        self.hold_len = np.zeros((self.n, self.nb), dtype=np.int32)
        self.still_age = np.zeros(self.n, dtype=np.int32)
        self.post_txt_cd = np.zeros(self.n, dtype=np.int32)
        self.rng = np.random.default_rng(self.seed)
        self.tick = 0

    def close(self):
        if self.hud is not None:
            self.hud.close()
            self.hud = None

    @torch.inference_mode()
    def warm(self, frames: np.ndarray):
        if self.eye is None or self.n != len(frames):
            self.reset(len(frames))
        obs = self.eye.step(frames, first=np.ones(self.n, dtype=bool))
        if self.hud is not None:
            frs_gpu = torch.from_numpy(np.ascontiguousarray(frames)).to(self.device, non_blocking=True)
            self.hud.step(frames, frs_gpu, np.ones(self.n, dtype=bool), obs["is_fade"])
        self.net(
            obs["p"], obs["dp"], obs["cls"], obs["depth_map"], self.h,
            prev_act=torch.as_tensor(self.prev_act, device=self.device, dtype=torch.float32),
        )
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.h.zero_()
        self.prev_cell.fill(min(STILL, self.n_stick - 1))
        self.prev_act.fill(0.0)
        self.hold_len.fill(0)
        self.still_age.fill(0)
        self.post_txt_cd.fill(0)
        self.tick = 0

    def observe(self, executed_pad: np.ndarray):
        if self.prev_cell is not None and len(executed_pad) == self.n:
            cells = executed_pad[:, 0].astype(np.int64)
            self.prev_cell[:] = cells
            self.prev_act[:, :2] = UNIT[np.clip(cells, 0, len(UNIT) - 1)]
            if self.ckpt_nb > 0:
                self.prev_act[:, 2:] = 0.0
                for ei, ci in self._ext_pairs:
                    if 1 + ei < executed_pad.shape[1]:
                        self.prev_act[:, 2 + ci] = executed_pad[:, 1 + ei].astype(np.float32)

    @torch.inference_mode()
    def act(self, frames: np.ndarray, first: np.ndarray | None = None, temp: float = 0.35) -> np.ndarray:
        n = len(frames)
        if self.eye is None or self.n != n:
            self.reset(n)
        first_b = np.ones(n, dtype=bool) if (self.tick == 0 and first is None) else (
            np.zeros(n, dtype=bool) if first is None else np.asarray(first, dtype=bool)
        )
        if first_b.any():
            self.h[torch.as_tensor(first_b, device=self.device)] = 0.0
            self.prev_cell[first_b] = min(STILL, self.n_stick - 1)
            self.prev_act[first_b] = 0.0
            self.hold_len[first_b] = 0
            self.still_age[first_b] = 0
            self.post_txt_cd[first_b] = 0
            if self.hud is not None:
                self.hud.reset(first_b)

        obs = self.eye.step(frames, first=first_b)
        hv = None
        if self.hud is not None:
            frs_gpu = torch.from_numpy(np.ascontiguousarray(frames)).to(self.device, non_blocking=True)
            hv = self.hud.step(frames, frs_gpu, first_b, obs["is_fade"])

        out = self.net(
            obs["p"], obs["dp"], obs["cls"], obs["depth_map"], self.h,
            prev_act=torch.as_tensor(self.prev_act, device=self.device, dtype=torch.float32),
        )
        self.h = out["h_next"]

        p_h = torch.sigmoid(out["hold_logit"]).cpu().numpy()
        probs_s = F.softmax(out["stick_logits"].float() / max(0.15, temp), dim=-1).cpu().numpy()
        probs_b_ckpt = torch.sigmoid(out["btn_logits"]).cpu().numpy() if self.ckpt_nb > 0 else np.zeros((n, 0), dtype=np.float32)
        probs_b = np.zeros((n, self.nb), dtype=np.float32)
        for ei, ci in self._ext_pairs:
            probs_b[:, ei] = probs_b_ckpt[:, ci]

        still_id = min(STILL, self.n_stick - 1)
        can_hold = (~first_b) & (self.prev_cell != still_id)
        held = can_hold & (self.rng.random(n) < p_h)
        cells = np.zeros(n, dtype=np.uint8)
        for b in range(n):
            if held[b]:
                cells[b] = np.uint8(self.prev_cell[b])
            else:
                pr = probs_s[b]
                pr = pr / max(1e-8, float(pr.sum()))
                cells[b] = np.uint8(self.rng.choice(self.n_stick, p=pr))

        if self.nb > 0:
            btns = apply_button_hygiene(probs_b, self.allowed, self.buttons, self.hold_len, thr=0.45, max_hold=4)
            if hv is not None:
                for b in range(n):
                    is_txt = bool(hv["text_box"][b])
                    is_mod = is_txt or ((float(obs["sim4"][b]) > 0.988) and (float(obs["depth_mot"][b]) < 0.025) and (not bool(obs["is_fade"][b])))
                    self.still_age[b] = (self.still_age[b] + 1) if is_mod else 0
                    if is_txt:
                        self.post_txt_cd[b] = 15
                        if self.tick % 3 == 0:
                            btns[b, self.idx_a] = 1
                    else:
                        if self.post_txt_cd[b] > 0:
                            self.post_txt_cd[b] -= 1
                            btns[b, :] = 0
                        elif self.still_age[b] >= 12 and (self.tick % 4 == 0):
                            btns[b, self.idx_a] = 1
        else:
            btns = np.zeros((n, 0), dtype=np.uint8)

        self.prev_cell = cells.astype(np.int64)
        self.prev_act[:, :2] = UNIT[np.clip(cells, 0, len(UNIT) - 1)]
        if self.ckpt_nb > 0:
            self.prev_act[:, 2:] = 0.0
            for ei, ci in self._ext_pairs:
                self.prev_act[:, 2 + ci] = btns[:, ei].astype(np.float32)
        self.tick += 1
        return np.concatenate([cells[:, None], btns], axis=1).astype(np.uint8)
