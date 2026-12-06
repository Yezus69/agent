import numpy as np
import torch
import torch.nn.functional as F

from couch.brain.vge.motor import OUTER32, OUTER_UNIT, RING, STILL, UNIT

# 8 evenly spaced compass unit vectors for systematic 360-deg frontier exploration
_ANGLES_8 = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
SECTOR_DIRS = np.stack([np.cos(_ANGLES_8), np.sin(_ANGLES_8)], axis=-1).astype(np.float32)


class FrontierExplorer:
    """Smart Causal Frontier Explorer (H1/H6/D087 strict).

    Once Return delivers a body to frontier F:
      1. Launches along an untried, non-dead-end 8-sector direction (eliminates repeating locked doors/slopes).
      2. Moves in smooth human-like Switch/Hold arcs biased away from close Depth obstacles.
      3. Interaction-conditioned empowerment button probing (zero empty-grass spam):
         - text_box -> clean A dismiss
         - Close wall/painting/ledge contact -> sparse A jump probe (discovers paintings & ledges!)
         - Moving foreground entity (high center dp while bg calm) -> orbit + B probe (discovers boss grabs/throws!)
      4. Factual pixel dead-end detection (DIALOG_LOCKED, SLID_BACK snap-back, HAZARD_HURT) -> feeds back to Archive!
    """

    def __init__(self, n: int, buttons: tuple[str, ...], allowed: np.ndarray, R: np.ndarray, seed: int = 1):
        self.n = int(n)
        self.buttons = tuple(buttons)
        self.nb = len(buttons)
        self.allowed = np.asarray(allowed, dtype=bool)
        self.idx_a = self.buttons.index("A") if "A" in self.buttons else 0
        self.idx_b = self.buttons.index("B") if "B" in self.buttons else -1
        self.idx_z = self.buttons.index("Z") if "Z" in self.buttons else -1
        self.R = np.asarray(R, dtype=np.float32)
        self.rng = np.random.default_rng(seed)

        self.prev_cell = np.full(self.n, STILL, dtype=np.int64)
        self.burst_left = np.zeros(self.n, dtype=np.int32)
        self.launch_ticks = np.zeros(self.n, dtype=np.int32)
        self.launch_sector = np.full(self.n, -1, dtype=np.int32)
        self.launch_cls = np.zeros((self.n, 768), dtype=np.float32)
        self.min_launch_sim = np.ones(self.n, dtype=np.float32)
        self.pre_txt_cls = np.zeros((self.n, 768), dtype=np.float32)
        self.in_txt = np.zeros(self.n, dtype=bool)
        self.hurt_escape = np.zeros(self.n, dtype=np.int32)
        self.blk_streak = np.zeros(self.n, dtype=np.int32)
        self.fg_active_streak = np.zeros(self.n, dtype=np.int32)

    def start_explore(self, b: int, sector: int, cls_u: np.ndarray):
        self.launch_sector[b] = int(sector)
        self.launch_ticks[b] = 24  # Commit 2.4s cleanly along chosen unexplored sector!
        u_des = self.R @ SECTOR_DIRS[int(sector) % 8]
        self.prev_cell[b] = int(OUTER32[int(np.argmax(OUTER_UNIT @ u_des))])
        self.burst_left[b] = 24
        self.launch_cls[b] = cls_u.astype(np.float32)
        self.min_launch_sim[b] = 1.0
        self.in_txt[b] = False
        self.blk_streak[b] = 0
        self.fg_active_streak[b] = 0

    def reset(self, mask: np.ndarray):
        for b in np.flatnonzero(mask):
            b = int(b)
            self.prev_cell[b] = STILL
            self.burst_left[b] = 0
            self.launch_ticks[b] = 0
            self.launch_sector[b] = -1
            self.min_launch_sim[b] = 1.0
            self.in_txt[b] = False
            self.hurt_escape[b] = 0
            self.blk_streak[b] = 0
            self.fg_active_streak[b] = 0

    @torch.no_grad()
    def step(
        self,
        active_mask: np.ndarray,
        obs: dict,
        hud: dict,
        cls_u_all: np.ndarray,
        tick: int,
        allow_jump_probe: np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Returns (pad[N,1+nb], events dict: dialog_locked, slid_back, fg_empower)."""
        pad = np.zeros((self.n, 1 + self.nb), dtype=np.uint8)
        pad[:, 0] = STILL
        dialog_locked = np.zeros(self.n, dtype=bool)
        slid_back = np.zeros(self.n, dtype=bool)
        fg_empower = np.zeros(self.n, dtype=bool)

        idxs = np.flatnonzero(active_mask)
        if len(idxs) == 0:
            return pad, {"dialog_locked": dialog_locked, "slid_back": slid_back, "fg_empower": fg_empower}

        # Depth openness (lower disparity = more open space) & center close proximity (paintings/walls/ledges)
        d_n = obs["depth_map"][:, 0].float()  # (B, 15, 20)
        d_left = d_n[:, 4:12, :10].mean(dim=(1, 2)).cpu().numpy()
        d_right = d_n[:, 4:12, 10:].mean(dim=(1, 2)).cpu().numpy()
        d_center = d_n[:, 4:11, 6:14].mean(dim=(1, 2)).cpu().numpy()

        # Foreground dynamic motion vs calm background (detects moving bosses/enemies/interactive entities!)
        dp_grid = obs["dp"].float().view(self.n, 15, 20, -1).norm(dim=-1)
        fg_dp = dp_grid[:, 4:12, 5:15].mean(dim=(1, 2)).cpu().numpy()
        bg_dp = dp_grid[:, 2:7, :5].mean(dim=(1, 2)).cpu().numpy() + dp_grid[:, 2:7, 15:].mean(dim=(1, 2)).cpu().numpy()
        fg_ratio = fg_dp / np.maximum(0.5 * bg_dp, 1.5)

        for b in idxs:
            b = int(b)
            is_txt = bool(hud["text_box"][b])
            is_fade = bool(obs["is_fade"][b])
            hurt = float(hud["hurt"][b]) > 0.0
            if hurt:
                self.hurt_escape[b] = 10

            # 1. Factual DIALOG_LOCKED check (e.g. locked 3-star/1-star door!)
            if is_txt and (not self.in_txt[b]):
                self.in_txt[b] = True
                self.pre_txt_cls[b] = cls_u_all[b]
            elif (not is_txt) and self.in_txt[b] and (not is_fade):
                self.in_txt[b] = False
                if float(self.pre_txt_cls[b] @ cls_u_all[b]) > 0.80:
                    dialog_locked[b] = True
                    # Immediately turn away from locked door!
                    self.burst_left[b] = 0

            # 2. Factual SLID_BACK snap-back invariant (e.g. 25-deg slippery green grass slope!)
            if self.launch_sector[b] >= 0 and (not is_fade):
                sim_l = float(self.launch_cls[b] @ cls_u_all[b])
                if sim_l < self.min_launch_sim[b]:
                    self.min_launch_sim[b] = sim_l
                elif (self.min_launch_sim[b] < 0.72) and (sim_l > 0.84) and (sim_l - self.min_launch_sim[b] > 0.12):
                    slid_back[b] = True
                    self.min_launch_sim[b] = 1.0
                    self.burst_left[b] = 0

            # 3. Blockage & wall detection
            is_blk = (not is_txt) and (not is_fade) and (
                (float(obs["sim4"][b]) > 0.95 and float(obs["depth_mot"][b]) < 0.04)
                or (float(obs["cos16"][b]) > 0.955 and float(obs["depth_mot"][b]) < 0.03)
            )
            self.blk_streak[b] = (self.blk_streak[b] + 1) if is_blk else 0

            # 4. Smooth directional arc selection (hold forward into wall/painting/ledge until blk_streak >= 8
            #    when jump probing is active so Mario actually jumps FORWARD INTO paintings & onto ledges!)
            turn_thr = 9 if (allow_jump_probe is not None and bool(allow_jump_probe[b])) else 6
            if self.launch_ticks[b] > 0 and self.blk_streak[b] < turn_thr:
                self.launch_ticks[b] -= 1
                cell = int(self.prev_cell[b])
            elif self.blk_streak[b] >= turn_thr:
                turn = 0.85 if d_right[b] < d_left[b] else -0.85
                u_des = self.R @ np.array([turn, 0.50], dtype=np.float32)
                cell = int(OUTER32[int(np.argmax(OUTER_UNIT @ u_des))])
                self.prev_cell[b] = cell
                self.burst_left[b] = int(self.rng.integers(10, 18))
                self.blk_streak[b] = 0
            elif self.burst_left[b] <= 0:
                if self.rng.random() < 0.75:
                    open_bias = float(np.clip((d_left[b] - d_right[b]) * 0.65, -0.7, 0.7))
                    ang = float(self.rng.normal(open_bias * 0.9, 0.75))
                    u_des = self.R @ np.array([np.sin(ang), np.cos(ang)], dtype=np.float32)
                    cell = int(OUTER32[int(np.argmax(OUTER_UNIT @ u_des))])
                else:
                    cell = int(self.rng.choice(OUTER32))
                self.prev_cell[b] = cell
                self.burst_left[b] = int(self.rng.integers(10, 22))
            else:
                cell = int(self.prev_cell[b])
            self.burst_left[b] -= 1
            pad[b, 0] = np.uint8(cell)

            # 5. Interaction-Conditioned Empowerment Button Probing (ZERO Courtyard fence-vault spam!)
            # Also confirm frozen menus / Star-Select screens (sim4 > 0.985 & low depth_mot, e.g. Course 1 Star Select!)
            is_mod = is_txt or ((float(obs["sim4"][b]) > 0.985) and (float(obs["depth_mot"][b]) < 0.03) and (not is_fade))
            if is_mod:
                if tick % 3 == 0:
                    pad[b, 1 + self.idx_a] = 1
            elif self.hurt_escape[b] > 0:
                self.hurt_escape[b] -= 1
                if self.allowed[self.idx_a] and (tick % 3 == 0):
                    pad[b, 1 + self.idx_a] = 1
            else:
                jp_ok = True if allow_jump_probe is None else bool(allow_jump_probe[b])
                # Inside interior rooms / stages: actively jump FORWARD into paintings/ledges on contact!
                if jp_ok and self.allowed[self.idx_a]:
                    if 1 <= self.blk_streak[b] <= 7:
                        if self.rng.random() < 0.55:
                            pad[b, 1 + self.idx_a] = 1
                    elif d_center[b] > 0.65 and self.rng.random() < 0.25:
                        pad[b, 1 + self.idx_a] = 1

                # Probe B (Grab/Punch/Throw) when a dynamic moving foreground entity is present (e.g. Boss/Enemy!)
                moving_fg = (fg_ratio[b] > 2.2) and (fg_dp[b] > 18.0) and (float(obs["sim4"][b]) > 0.70) and (not is_fade)
                self.fg_active_streak[b] = (self.fg_active_streak[b] + 1) if moving_fg else max(0, self.fg_active_streak[b] - 1)
                if moving_fg and self.idx_b >= 0 and self.allowed[self.idx_b]:
                    if self.rng.random() < 0.25:
                        pad[b, 1 + self.idx_b] = 1
                    if self.fg_active_streak[b] == 8:
                        fg_empower[b] = True

        return pad, {"dialog_locked": dialog_locked, "slid_back": slid_back, "fg_empower": fg_empower}
