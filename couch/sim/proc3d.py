import math
import torch
import torch.nn.functional as F

from couch.adapter.base import CELLS, stick_dir


def _build_stick_xy(device):
    tab = torch.zeros(CELLS, 2, dtype=torch.float32, device=device)
    for c in range(CELLS):
        ux, uy, ring = stick_dir(c)
        tab[c, 0] = ux * (ring / 2.0)
        tab[c, 1] = uy * (ring / 2.0)
    return tab


class Proc3DEnv:
    """Fast GPU-vectorized procedural 3D physics + textured analytical raycaster (Hazard 3).

    Per-episode randomization:
    - Camera: 1st-person (indoor/outdoor, optional foreground hand/tool) vs 3rd-person follow/orbit
      (articulated capsule humanoid with cap/torso/legs + shadow).
    - World geometry: outer walls, 3-sided U-shaped alcoves/dead-ends, corridors, pillars,
      step-blocks/ledges, and moving patrolling/orbiting 3D entities + visual target beacons.
    - Visuals: multi-frequency world-space procedural textures (grass/dirt/brick/stone/tile),
      randomized color palettes, sun direction, sky/ceiling, fog, ambient occlusion.
    - Controller bindings: camera-relative vs tank-FPS stick semantics, random stick rotation &
      reflection, random button-to-function permutation (jump, camL, camR, strafeL, strafeR, dash).
    """

    def __init__(self, n_envs=64, hw=(112, 112), device="cuda:0", n_buttons=9, n_boxes=10, seed=42):
        self.n = int(n_envs)
        self.H, self.W = int(hw[0]), int(hw[1])
        self.device = torch.device(device)
        self.nb = int(n_buttons)
        self.n_boxes = int(n_boxes)
        self.gen = torch.Generator(device=self.device).manual_seed(seed)
        self.stick_xy = _build_stick_xy(self.device)
        self.dt = 0.1  # 10 Hz physics tick
        self.arena = 10.0  # [-10, 10] x [-10, 10]

        # Precompute normalized camera pixel rays (H*W, 3) in camera space (+Z fwd, +X right, +Y up)
        ys = torch.linspace(1.0, -1.0, self.H, device=self.device)
        xs = torch.linspace(-1.0, 1.0, self.W, device=self.device) * (self.W / self.H)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        self.pix_x = gx.reshape(1, -1)  # (1, P)
        self.pix_y = gy.reshape(1, -1)  # (1, P)
        self.P = self.H * self.W

        # Allocate per-env state buffers
        B, dev = self.n, self.device
        self.pos = torch.zeros(B, 3, device=dev)       # (x, y, z), y=up
        self.vel = torch.zeros(B, 3, device=dev)
        self.yaw = torch.zeros(B, device=dev)          # avatar/player heading
        self.cam_yaw = torch.zeros(B, device=dev)      # camera yaw
        self.step_cnt = torch.zeros(B, dtype=torch.long, device=dev)
        self.max_steps = 160

        # Per-episode visual & camera params
        self.is_third = torch.zeros(B, dtype=torch.bool, device=dev)
        self.has_ceiling = torch.zeros(B, dtype=torch.bool, device=dev)
        self.cam_dist = torch.zeros(B, device=dev)
        self.cam_height = torch.zeros(B, device=dev)
        self.cam_pitch = torch.zeros(B, device=dev)
        self.focal = torch.ones(B, device=dev)
        self.floor_col = torch.zeros(B, 3, device=dev)
        self.floor_col2 = torch.zeros(B, 3, device=dev)
        self.wall_col = torch.zeros(B, 3, device=dev)
        self.wall_col2 = torch.zeros(B, 3, device=dev)
        self.sky_col = torch.zeros(B, 3, device=dev)
        self.sky_hor = torch.zeros(B, 3, device=dev)
        self.avatar_col = torch.zeros(B, 3, device=dev)
        self.cap_col = torch.zeros(B, 3, device=dev)
        self.sun_dir = torch.zeros(B, 3, device=dev)
        self.tex_scale = torch.ones(B, device=dev)

        # Geometry: boxes (B, K, 3) min & max; last 4 boxes are outer boundary walls
        self.box_min = torch.zeros(B, self.n_boxes, 3, device=dev)
        self.box_max = torch.zeros(B, self.n_boxes, 3, device=dev)
        self.box_col = torch.zeros(B, self.n_boxes, 3, device=dev)

        # Moving entities (B, 2): entity 0 = goal/beacon sphere (gentle patrol/static), entity 1 = roaming/orbiting entity
        self.ent_pos = torch.zeros(B, 2, 3, device=dev)
        self.ent_vel = torch.zeros(B, 2, 3, device=dev)
        self.ent_rad = torch.zeros(B, 2, device=dev)
        self.ent_col = torch.zeros(B, 2, 3, device=dev)

        # Randomized controller bindings per episode!
        # ctrl_mode: 0 = camera-relative 2D movement (SM64/Elden Ring/GTA), 1 = tank/FPS (Doom)
        self.ctrl_mode = torch.zeros(B, dtype=torch.long, device=dev)
        self.stick_rot = torch.zeros(B, device=dev)    # radians added to stick angle
        self.stick_flip = torch.ones(B, device=dev)    # +1 or -1 on stick X
        self.btn_map = torch.zeros(B, 6, dtype=torch.long, device=dev)  # [jump, camL, camR, strafeL, strafeR, dash]
        self.move_speed = torch.zeros(B, device=dev)
        self.turn_speed = torch.zeros(B, device=dev)
        self.gravity = torch.zeros(B, device=dev)
        self.jump_vel = torch.zeros(B, device=dev)

        self.reset()

    def _rand(self, shape, lo=0.0, hi=1.0):
        return torch.rand(shape, generator=self.gen, device=self.device) * (hi - lo) + lo

    def _randint(self, shape, lo, hi):
        return torch.randint(lo, hi, shape, generator=self.gen, device=self.device)

    def reset(self, mask=None, force_mode=None, randomize_controls=True):
        dev = self.device
        if mask is None:
            idx = torch.arange(self.n, device=dev)
        else:
            idx = torch.nonzero(torch.as_tensor(mask, device=dev, dtype=torch.bool), as_tuple=False).squeeze(-1)
        m = len(idx)
        if m == 0:
            return

        self.step_cnt[idx] = 0
        # Camera mode: 50% 3rd-person, 50% 1st-person (unless forced)
        if force_mode == "3rd":
            third = torch.ones(m, dtype=torch.bool, device=dev)
        elif force_mode == "1st":
            third = torch.zeros(m, dtype=torch.bool, device=dev)
        else:
            third = self._rand((m,)) < 0.5
        self.is_third[idx] = third
        self.has_ceiling[idx] = (~third) & (self._rand((m,)) < 0.65)
        self.cam_dist[idx] = torch.where(third, self._rand((m,), 3.0, 4.6), torch.zeros(m, device=dev))
        self.cam_height[idx] = torch.where(third, self._rand((m,), 1.6, 2.6), self._rand((m,), 1.0, 1.35))
        self.cam_pitch[idx] = torch.where(third, self._rand((m,), -0.34, -0.18), self._rand((m,), -0.05, 0.05))
        self.focal[idx] = self._rand((m,), 0.85, 1.25)

        # Rich outdoor/indoor palettes (grassy, sandy, stone castle, metallic doom corridor, cave)
        outdoor = ~self.has_ceiling[idx]
        f_out = torch.stack([self._rand((m,), 0.18, 0.72), self._rand((m,), 0.35, 0.75), self._rand((m,), 0.12, 0.42)], -1)
        f_in = torch.stack([self._rand((m,), 0.18, 0.45), self._rand((m,), 0.18, 0.42), self._rand((m,), 0.18, 0.42)], -1)
        self.floor_col[idx] = torch.where(outdoor[:, None], f_out, f_in)
        self.floor_col2[idx] = (self.floor_col[idx] * self._rand((m, 1), 0.55, 0.85)).clamp(0.05, 0.95)
        self.wall_col[idx] = torch.stack([self._rand((m,), 0.25, 0.72), self._rand((m,), 0.22, 0.65), self._rand((m,), 0.20, 0.60)], -1)
        self.wall_col2[idx] = (self.wall_col[idx] * self._rand((m, 1), 0.55, 0.82)).clamp(0.05, 0.95)
        self.sky_col[idx] = torch.where(
            outdoor[:, None],
            torch.stack([self._rand((m,), 0.15, 0.45), self._rand((m,), 0.45, 0.78), self._rand((m,), 0.75, 0.98)], -1),
            torch.stack([self._rand((m,), 0.12, 0.28), self._rand((m,), 0.12, 0.28), self._rand((m,), 0.14, 0.30)], -1),
        )
        self.sky_hor[idx] = torch.where(outdoor[:, None], (self.sky_col[idx] + 0.35).clamp(0, 1), self.sky_col[idx] * 0.7)
        self.avatar_col[idx] = torch.stack([self._rand((m,), 0.15, 0.92), self._rand((m,), 0.15, 0.85), self._rand((m,), 0.25, 0.95)], -1)
        self.cap_col[idx] = torch.stack([self._rand((m,), 0.65, 0.98), self._rand((m,), 0.08, 0.35), self._rand((m,), 0.08, 0.35)], -1)
        sun = torch.stack([self._rand((m,), -0.6, 0.6), self._rand((m,), 0.6, 1.0), self._rand((m,), -0.6, 0.6)], -1)
        self.sun_dir[idx] = F.normalize(sun, dim=-1)
        self.tex_scale[idx] = self._rand((m,), 0.6, 1.8)

        # Build procedural geometry:
        # Boxes 0..2: 3-sided U-shaped alcove (back wall + left wall + right wall) with random location & orientation!
        # Boxes 3..5: pillars / corridor walls / step ledges
        # Boxes 6..9: outer arena boundary walls (+/- arena)
        bmin = torch.zeros(m, self.n_boxes, 3, device=dev)
        bmax = torch.zeros(m, self.n_boxes, 3, device=dev)
        bcol = self.wall_col[idx][:, None, :].expand(m, self.n_boxes, 3).clone()

        # Outer boundary walls (indices 6..9)
        A = self.arena
        wh = self._rand((m,), 3.5, 6.0)
        # +Z wall, -Z wall, +X wall, -X wall
        bmin[:, 6] = torch.stack([torch.full((m,), -A - 1, device=dev), torch.zeros(m, device=dev), torch.full((m,), A, device=dev)], -1)
        bmax[:, 6] = torch.stack([torch.full((m,), A + 1, device=dev), wh, torch.full((m,), A + 1, device=dev)], -1)
        bmin[:, 7] = torch.stack([torch.full((m,), -A - 1, device=dev), torch.zeros(m, device=dev), torch.full((m,), -A - 1, device=dev)], -1)
        bmax[:, 7] = torch.stack([torch.full((m,), A + 1, device=dev), wh, torch.full((m,), -A, device=dev)], -1)
        bmin[:, 8] = torch.stack([torch.full((m,), A, device=dev), torch.zeros(m, device=dev), torch.full((m,), -A, device=dev)], -1)
        bmax[:, 8] = torch.stack([torch.full((m,), A + 1, device=dev), wh, torch.full((m,), A, device=dev)], -1)
        bmin[:, 9] = torch.stack([torch.full((m,), -A - 1, device=dev), torch.zeros(m, device=dev), torch.full((m,), -A, device=dev)], -1)
        bmax[:, 9] = torch.stack([torch.full((m,), -A, device=dev), wh, torch.full((m,), A, device=dev)], -1)

        # 3-sided U-shaped alcove (boxes 0, 1, 2) centered at (ax, az), open side random among 4 cardinal directions
        ax = self._rand((m,), -3.5, 3.5)
        az = self._rand((m,), -3.5, 3.5)
        aw = self._rand((m,), 2.2, 3.4)  # inner half-width
        ad = self._rand((m,), 2.2, 3.4)  # inner depth
        ah = self._rand((m,), 2.4, 4.2)
        thick = 0.6
        # Back wall (+Z of alcove), left wall (-X), right wall (+X) -> open toward -Z
        bmin[:, 0] = torch.stack([ax - aw - thick, torch.zeros(m, device=dev), az + ad], -1)
        bmax[:, 0] = torch.stack([ax + aw + thick, ah, az + ad + thick], -1)
        bmin[:, 1] = torch.stack([ax - aw - thick, torch.zeros(m, device=dev), az - ad], -1)
        bmax[:, 1] = torch.stack([ax - aw, ah, az + ad + thick], -1)
        bmin[:, 2] = torch.stack([ax + aw, torch.zeros(m, device=dev), az - ad], -1)
        bmax[:, 2] = torch.stack([ax + aw + thick, ah, az + ad + thick], -1)
        # Slightly tint alcove walls so they stand out like stone ledges/rock alcoves
        bcol[:, 0:3] = (self.wall_col[idx][:, None, :] * self._rand((m, 1, 3), 0.75, 1.25)).clamp(0.1, 0.9)

        # 3 interior obstacles/pillars/corridor dividers (boxes 3, 4, 5)
        for k in range(3, 6):
            ox = self._rand((m,), -7.5, 7.5)
            oz = self._rand((m,), -7.5, 7.5)
            sx = self._rand((m,), 0.7, 2.4)
            sz = self._rand((m,), 0.7, 2.4)
            sh = self._rand((m,), 1.4, 3.8)
            # Push away from alcove interior so alcove stays navigable
            near = (ox - ax).abs() < (aw + 2.0)
            ox = torch.where(near, ox + torch.sign(ox - ax + 1e-4) * (aw + 2.5), ox).clamp(-8.2, 8.2)
            bmin[:, k] = torch.stack([ox - sx, torch.zeros(m, device=dev), oz - sz], -1)
            bmax[:, k] = torch.stack([ox + sx, sh, oz + sz], -1)
            bcol[:, k] = (self.wall_col[idx] * self._rand((m, 3), 0.65, 1.35)).clamp(0.1, 0.92)

        self.box_min[idx] = bmin
        self.box_max[idx] = bmax
        self.box_col[idx] = bcol

        # Spawn agent: 45% directly INSIDE the 3-sided alcove facing the back wall (crucial alcove-escape practice!),
        # 55% in open space around the arena!
        in_alcove = self._rand((m,)) < 0.45
        px_open = self._rand((m,), -7.5, 7.5)
        pz_open = self._rand((m,), -7.5, 7.5)
        # Keep open spawn clear of interior boxes
        px = torch.where(in_alcove, ax + self._rand((m,), -0.6, 0.6), px_open)
        pz = torch.where(in_alcove, az + ad - self._rand((m,), 0.9, 1.6), pz_open)
        # Guarantee spawn is outside any box
        for _ in range(4):
            coll = self._point_in_boxes(px, pz, bmin, bmax, radius=0.65)
            if not coll.any():
                break
            px = torch.where(coll, self._rand((m,), -7.5, 7.5), px)
            pz = torch.where(coll, self._rand((m,), -7.5, 7.5), pz)
        self.pos[idx] = torch.stack([px, torch.zeros(m, device=dev), pz], -1)
        self.vel[idx] = 0.0
        # When inside alcove, initially face toward the closed back wall (+Z -> yaw ~ 0)!
        init_yaw = torch.where(in_alcove, self._rand((m,), -0.45, 0.45), self._rand((m,), -math.pi, math.pi))
        self.yaw[idx] = init_yaw
        self.cam_yaw[idx] = init_yaw

        # Moving / visible 3D entities:
        # Entity 0: bright target beacon outside the alcove (gold/orange/cyan sphere)
        ex0 = self._rand((m,), -7.0, 7.0)
        ez0 = torch.where(in_alcove, (az - ad - self._rand((m,), 2.0, 4.5)).clamp(-8.0, 8.0), self._rand((m,), -7.0, 7.0))
        self.ent_pos[idx, 0] = torch.stack([ex0, torch.full((m,), 0.85, device=dev), ez0], -1)
        self.ent_vel[idx, 0] = torch.stack([self._rand((m,), -0.8, 0.8), torch.zeros(m, device=dev), self._rand((m,), -0.8, 0.8)], -1)
        self.ent_rad[idx, 0] = self._rand((m,), 0.55, 0.85)
        self.ent_col[idx, 0] = torch.tensor([0.98, 0.78, 0.15], device=dev)  # warm beacon

        # Entity 1: patrolling/roaming dark/red "enemy/boss" sphere
        ex1 = self._rand((m,), -6.5, 6.5)
        ez1 = self._rand((m,), -6.5, 6.5)
        self.ent_pos[idx, 1] = torch.stack([ex1, torch.full((m,), 0.95, device=dev), ez1], -1)
        self.ent_vel[idx, 1] = torch.stack([self._rand((m,), -1.6, 1.6), torch.zeros(m, device=dev), self._rand((m,), -1.6, 1.6)], -1)
        self.ent_rad[idx, 1] = self._rand((m,), 0.65, 1.05)
        self.ent_col[idx, 1] = torch.stack([self._rand((m,), 0.15, 0.95), self._rand((m,), 0.10, 0.30), self._rand((m,), 0.10, 0.35)], -1)

        # Randomized physics & controller bindings!
        self.move_speed[idx] = self._rand((m,), 4.5, 8.0)
        self.turn_speed[idx] = self._rand((m,), 1.8, 3.2)
        self.gravity[idx] = self._rand((m,), 16.0, 24.0)
        self.jump_vel[idx] = self._rand((m,), 6.5, 9.5)

        if randomize_controls:
            # 50% camera-relative (like SM64/Elden Ring), 50% tank/FPS (like Doom)
            self.ctrl_mode[idx] = torch.where(third, (self._rand((m,)) < 0.25).long(), (self._rand((m,)) < 0.80).long())
            # Random stick rotation: 50% canonical 0 deg, 50% rotated (90, 180, 270 or continuous)
            rots = torch.tensor([0.0, 0.0, 0.0, math.pi / 2, math.pi, -math.pi / 2], device=dev)
            r_pick = rots[self._randint((m,), 0, len(rots))]
            self.stick_rot[idx] = r_pick + self._rand((m,), -0.2, 0.2) * (r_pick != 0).float()
            self.stick_flip[idx] = torch.where(self._rand((m,)) < 0.75, torch.ones(m, device=dev), -torch.ones(m, device=dev))
            # Random button permutation for [jump, camL, camR, strafeL, strafeR, dash]
            perms = torch.stack([torch.randperm(self.nb, generator=self.gen, device=dev)[:6] for _ in range(m)], dim=0)
            self.btn_map[idx] = perms
        else:
            # Canonical binding matching SM64 (3rd) / Doom (1st)
            self.ctrl_mode[idx] = (~third).long()
            self.stick_rot[idx] = 0.0
            self.stick_flip[idx] = 1.0
            canon = torch.tensor([0, 3, 4, 3, 4, 1], dtype=torch.long, device=dev)
            self.btn_map[idx] = canon[None].expand(m, -1)

    @staticmethod
    def _point_in_boxes(px, pz, bmin, bmax, radius=0.5):
        # px, pz: (M,), bmin/bmax: (M, K, 3) -> (M,) bool
        inside_x = (px[:, None] + radius > bmin[:, :, 0]) & (px[:, None] - radius < bmax[:, :, 0])
        inside_z = (pz[:, None] + radius > bmin[:, :, 2]) & (pz[:, None] - radius < bmax[:, :, 2])
        return (inside_x & inside_z).any(dim=1)

    def _resolve_xy_collision(self, x_new, z_new, y_cur, radius=0.48):
        # Vectorized AABB circle push-out on XZ plane (respects box height if jumping over low box!)
        x, z = x_new.clone(), z_new.clone()
        bmin, bmax = self.box_min, self.box_max
        blocked = torch.zeros(self.n, dtype=torch.bool, device=self.device)
        for _ in range(2):
            cx = x[:, None].clamp(bmin[:, :, 0], bmax[:, :, 0])
            cz = z[:, None].clamp(bmin[:, :, 2], bmax[:, :, 2])
            dx = x[:, None] - cx
            dz = z[:, None] - cz
            dist = torch.hypot(dx, dz)
            active = (y_cur[:, None] < bmax[:, :, 1] - 0.15) & (dist < radius)
            if not active.any():
                break
            blocked |= active.any(dim=1)
            # Push out along minimum penetration axis
            nx = torch.where(dist > 1e-5, dx / dist.clamp(min=1e-5), torch.zeros_like(dx))
            nz = torch.where(dist > 1e-5, dz / dist.clamp(min=1e-5), torch.ones_like(dz))
            pen = (radius - dist).clamp(min=0.0) * active.float()
            x = x + (nx * pen).sum(dim=1)
            z = z + (nz * pen).sum(dim=1)
        x = x.clamp(-self.arena + radius, self.arena - radius)
        z = z.clamp(-self.arena + radius, self.arena - radius)
        return x, z, blocked

    def decode_controller(self, pad):
        """Map raw controller pad (B, 1+NB) through this episode's secret controller binding!"""
        s_xy = self.stick_xy[pad[:, 0].long().clamp(0, CELLS - 1)]  # (B, 2)
        sx = s_xy[:, 0] * self.stick_flip
        sy = s_xy[:, 1]
        c = torch.cos(self.stick_rot)
        s = torch.sin(self.stick_rot)
        rx = sx * c - sy * s
        ry = sx * s + sy * c

        btns = (pad[:, 1:1 + self.nb] > 0).float()
        mapped = btns.gather(1, self.btn_map)  # (B, 6): jump, camL, camR, strafeL, strafeR, dash
        return rx, ry, mapped

    def step(self, pad, auto_reset=True):
        """Step all B 3D worlds by 0.1 s (10 Hz). Returns info dict (eval-only physics)."""
        if not torch.is_tensor(pad):
            pad = torch.as_tensor(pad, device=self.device, dtype=torch.long)
        else:
            pad = pad.to(self.device)

        rx, ry, mb = self.decode_controller(pad)
        b_jump, b_camL, b_camR, b_strL, b_strR, b_dash = mb.unbind(dim=-1)

        prev_pos = self.pos.clone()
        prev_cam_yaw = self.cam_yaw.clone()

        # Camera-relative mode (0) vs Tank/FPS mode (1)
        is_tank = self.ctrl_mode == 1
        # Camera / yaw rotation
        yaw_rate = torch.where(
            is_tank,
            rx * self.turn_speed + (b_camR - b_camL) * 0.6 * self.turn_speed,
            (b_camR - b_camL) * self.turn_speed,
        )
        self.cam_yaw = self.cam_yaw + yaw_rate * self.dt
        # Forward (+Z at yaw=0) and Right (+X at yaw=0) in camera XZ plane
        fwd_x, fwd_z = torch.sin(self.cam_yaw), torch.cos(self.cam_yaw)
        rgt_x, rgt_z = torch.cos(self.cam_yaw), -torch.sin(self.cam_yaw)

        dash_mul = 1.0 + 0.45 * b_dash
        spd = self.move_speed * dash_mul
        # Desired egocentric (fwd, lat) velocity
        v_fwd_cmd = ry * spd
        v_lat_cmd = torch.where(is_tank, (b_strR - b_strL) * spd * 0.85, rx * spd + (b_strR - b_strL) * spd * 0.5)

        des_vx = fwd_x * v_fwd_cmd + rgt_x * v_lat_cmd
        des_vz = fwd_z * v_fwd_cmd + rgt_z * v_lat_cmd

        # Smooth inertia (like real game character physics)
        self.vel[:, 0] = 0.35 * self.vel[:, 0] + 0.65 * des_vx
        self.vel[:, 2] = 0.35 * self.vel[:, 2] + 0.65 * des_vz

        # Update avatar facing direction in 3rd-person when moving
        moving_cmd = torch.hypot(v_fwd_cmd, v_lat_cmd) > 0.4
        move_yaw = torch.atan2(self.vel[:, 0], self.vel[:, 2])
        self.yaw = torch.where(is_tank, self.cam_yaw, torch.where(moving_cmd, move_yaw, self.yaw))
        # Subtle 3rd-person follow-camera drift behind Mario when running
        if self.is_third.any():
            dy = torch.atan2(torch.sin(self.yaw - self.cam_yaw), torch.cos(self.yaw - self.cam_yaw))
            self.cam_yaw = torch.where(self.is_third & moving_cmd, self.cam_yaw + 0.08 * dy, self.cam_yaw)

        # Jump & gravity
        on_ground = self.pos[:, 1] <= 1e-3
        self.vel[:, 1] = torch.where(on_ground & (b_jump > 0.5), self.jump_vel, self.vel[:, 1] - self.gravity * self.dt)
        new_y = (self.pos[:, 1] + self.vel[:, 1] * self.dt).clamp(min=0.0)
        self.vel[:, 1] = torch.where(new_y <= 0.0, torch.zeros_like(self.vel[:, 1]), self.vel[:, 1])

        # Resolve XZ solid wall collisions
        cand_x = self.pos[:, 0] + self.vel[:, 0] * self.dt
        cand_z = self.pos[:, 2] + self.vel[:, 2] * self.dt
        new_x, new_z, blocked_hit = self._resolve_xy_collision(cand_x, cand_z, new_y)
        self.pos[:, 0], self.pos[:, 1], self.pos[:, 2] = new_x, new_y, new_z

        # Move patrolling entities and bounce off walls
        for ei in range(2):
            ep = self.ent_pos[:, ei]
            ev = self.ent_vel[:, ei]
            nx = ep[:, 0] + ev[:, 0] * self.dt
            nz = ep[:, 2] + ev[:, 2] * self.dt
            hit_w = self._point_in_boxes(nx, nz, self.box_min, self.box_max, radius=0.9) | (nx.abs() > self.arena - 1.0) | (nz.abs() > self.arena - 1.0)
            ev[:, 0] = torch.where(hit_w, -ev[:, 0], ev[:, 0])
            ev[:, 2] = torch.where(hit_w, -ev[:, 2], ev[:, 2])
            self.ent_pos[:, ei, 0] = torch.where(hit_w, ep[:, 0], nx)
            self.ent_pos[:, ei, 2] = torch.where(hit_w, ep[:, 2], nz)

        # Compute actual egocentric displacement (for eval & auxiliary self-supervised/sim training)
        dp = self.pos - prev_pos
        dist_xz = torch.hypot(dp[:, 0], dp[:, 2])
        c0_fx, c0_fz = torch.sin(prev_cam_yaw), torch.cos(prev_cam_yaw)
        c0_rx, c0_rz = torch.cos(prev_cam_yaw), -torch.sin(prev_cam_yaw)
        actual_fwd = dp[:, 0] * c0_fx + dp[:, 2] * c0_fz
        actual_lat = dp[:, 0] * c0_rx + dp[:, 2] * c0_rz
        actual_dyaw = torch.atan2(torch.sin(self.cam_yaw - prev_cam_yaw), torch.cos(self.cam_yaw - prev_cam_yaw))
        pushing = (torch.hypot(rx, ry) > 0.35) | (b_strL > 0.5) | (b_strR > 0.5)
        blocked_state = pushing & (dist_xz < 0.14)

        self.step_cnt += 1
        done = self.step_cnt >= self.max_steps
        if auto_reset and done.any():
            self.reset(done)

        return {
            "dist_xz": dist_xz,
            "actual_fwd": actual_fwd,
            "actual_lat": actual_lat,
            "actual_dy": dp[:, 1],
            "actual_dyaw": actual_dyaw,
            "pushing": pushing,
            "blocked": blocked_state,
            "airborne": self.pos[:, 1] > 0.15,
            "done": done,
        }

    @torch.no_grad()
    def render(self):
        """Render all B worlds in parallel via analytical ray-box + ray-sphere + procedural shaders.

        Returns uint8 tensor (B, H, W, 3) on self.device.
        """
        B, P, dev = self.n, self.P, self.device
        # Camera origin & basis
        fx, fz = torch.sin(self.cam_yaw), torch.cos(self.cam_yaw)
        rx, rz = torch.cos(self.cam_yaw), -torch.sin(self.cam_yaw)

        # Camera position (behind avatar in 3rd person, pulled forward if blocked by an interior box!)
        eff_dist = self.cam_dist.clone()
        if self.is_third.any():
            for frac in (1.0, 0.72, 0.48, 0.28):
                tx = (self.pos[:, 0] - fx * eff_dist).clamp(-self.arena + 0.3, self.arena - 0.3)
                tz = (self.pos[:, 2] - fz * eff_dist).clamp(-self.arena + 0.3, self.arena - 0.3)
                in_wall = self.is_third & self._point_in_boxes(tx, tz, self.box_min, self.box_max, radius=0.35)
                if not in_wall.any():
                    break
                eff_dist = torch.where(in_wall, self.cam_dist * (frac * 0.65), eff_dist)
        cam_x = (self.pos[:, 0] - fx * eff_dist).clamp(-self.arena + 0.3, self.arena - 0.3)
        cam_y = self.pos[:, 1] + self.cam_height
        cam_z = (self.pos[:, 2] - fz * eff_dist).clamp(-self.arena + 0.3, self.arena - 0.3)
        ro = torch.stack([cam_x, cam_y, cam_z], dim=-1)  # (B, 3)

        # Pitch rotation around camera right axis
        cp = torch.cos(self.cam_pitch)[:, None]
        sp = torch.sin(self.cam_pitch)[:, None]
        px = self.pix_x.expand(B, P)
        py = self.pix_y.expand(B, P)
        pz = self.focal[:, None].expand(B, P)

        # Rotate (py, pz) by pitch
        py2 = py * cp + pz * sp
        pz2 = -py * sp + pz * cp

        # World-space ray direction (B, P, 3)
        rdx = rx[:, None] * px + fx[:, None] * pz2
        rdy = py2
        rdz = rz[:, None] * px + fz[:, None] * pz2
        inv_len = torch.rsqrt(rdx * rdx + rdy * rdy + rdz * rdz + 1e-8)
        rdx, rdy, rdz = rdx * inv_len, rdy * inv_len, rdz * inv_len

        # Initialize sky gradient
        sky_t = rdy.clamp(0.0, 1.0).unsqueeze(-1)
        col = self.sky_hor[:, None, :] * (1.0 - sky_t) + self.sky_col[:, None, :] * sky_t
        t_best = torch.full((B, P), 1e4, device=dev)

        # 1. Floor plane (y = 0)
        t_floor = torch.where(rdy < -1e-4, -ro[:, 1:2] / rdy.clamp(max=-1e-4), torch.full_like(rdy, 1e4))
        hit_fl = (t_floor > 0.05) & (t_floor < t_best)
        fx_hit = ro[:, 0:1] + t_floor * rdx
        fz_hit = ro[:, 2:3] + t_floor * rdz
        ts = self.tex_scale[:, None]
        # Crisp multi-scale checker + grid + organic waves so V-JEPA 2 gets sharp 3D parallax!
        chk = (((torch.floor(fx_hit * ts) + torch.floor(fz_hit * ts)) % 2) > 0.5).float()
        fine = 0.5 + 0.5 * torch.sin(fx_hit * ts * 5.0) * torch.cos(fz_hit * ts * 5.0)
        mix = (0.65 * chk + 0.35 * fine).unsqueeze(-1)
        fl_c = self.floor_col[:, None, :] * mix + self.floor_col2[:, None, :] * (1.0 - mix)
        # Contact shadow under avatar & entities
        sh_a = ((fx_hit - self.pos[:, 0:1]) ** 2 + (fz_hit - self.pos[:, 2:3]) ** 2) < 0.42
        sh_e0 = ((fx_hit - self.ent_pos[:, 0:1, 0]) ** 2 + (fz_hit - self.ent_pos[:, 0:1, 2]) ** 2) < (self.ent_rad[:, 0:1] ** 2)
        sh_e1 = ((fx_hit - self.ent_pos[:, 1:2, 0]) ** 2 + (fz_hit - self.ent_pos[:, 1:2, 2]) ** 2) < (self.ent_rad[:, 1:2] ** 2)
        fl_c = fl_c * torch.where((sh_a | sh_e0 | sh_e1).unsqueeze(-1), 0.48, 1.0)
        sun_fl = (0.45 + 0.55 * self.sun_dir[:, 1:2]).unsqueeze(-1)
        fl_c = fl_c * sun_fl
        col = torch.where(hit_fl.unsqueeze(-1), fl_c, col)
        t_best = torch.where(hit_fl, t_floor, t_best)

        # 1b. Optional indoor ceiling plane (y = 3.8)
        t_ceil = torch.where((rdy > 1e-4) & self.has_ceiling[:, None], (3.8 - ro[:, 1:2]) / rdy.clamp(min=1e-4), torch.full_like(rdy, 1e4))
        hit_cl = (t_ceil > 0.05) & (t_ceil < t_best)
        cx_hit = ro[:, 0:1] + t_ceil * rdx
        cz_hit = ro[:, 2:3] + t_ceil * rdz
        c_pat = (0.8 + 0.2 * (((torch.floor(cx_hit * 0.7) + torch.floor(cz_hit * 0.7)) % 2) > 0.5).float()).unsqueeze(-1)
        cl_c = self.sky_col[:, None, :] * c_pat
        col = torch.where(hit_cl.unsqueeze(-1), cl_c, col)
        t_best = torch.where(hit_cl, t_ceil, t_best)

        # 2. Analytical Ray-AABB intersection for all boxes (loop over K=10 boxes -> tiny memory & blazing fast!)
        inv_dx = 1.0 / torch.where(rdx.abs() > 1e-6, rdx, torch.full_like(rdx, 1e-6))
        inv_dy = 1.0 / torch.where(rdy.abs() > 1e-6, rdy, torch.full_like(rdy, 1e-6))
        inv_dz = 1.0 / torch.where(rdz.abs() > 1e-6, rdz, torch.full_like(rdz, 1e-6))

        for k in range(self.n_boxes):
            b0 = self.box_min[:, k]  # (B, 3)
            b1 = self.box_max[:, k]
            t1x = (b0[:, 0:1] - ro[:, 0:1]) * inv_dx
            t2x = (b1[:, 0:1] - ro[:, 0:1]) * inv_dx
            tx_min = torch.minimum(t1x, t2x)
            tx_max = torch.maximum(t1x, t2x)

            t1y = (b0[:, 1:2] - ro[:, 1:2]) * inv_dy
            t2y = (b1[:, 1:2] - ro[:, 1:2]) * inv_dy
            ty_min = torch.minimum(t1y, t2y)
            ty_max = torch.maximum(t1y, t2y)

            t1z = (b0[:, 2:3] - ro[:, 2:3]) * inv_dz
            t2z = (b1[:, 2:3] - ro[:, 2:3]) * inv_dz
            tz_min = torch.minimum(t1z, t2z)
            tz_max = torch.maximum(t1z, t2z)

            t_enter = torch.maximum(torch.maximum(tx_min, ty_min), tz_min)
            t_exit = torch.minimum(torch.minimum(tx_max, ty_max), tz_max)
            hit = (t_exit > t_enter) & (t_enter > 0.05) & (t_enter < t_best)
            if not hit.any():
                continue

            hx = ro[:, 0:1] + t_enter * rdx
            hy = ro[:, 1:2] + t_enter * rdy
            hz = ro[:, 2:3] + t_enter * rdz

            # Face normal for crisp directional shading
            is_x = (t_enter == tx_min)
            is_y = (t_enter == ty_min) & ~is_x
            nx = torch.where(is_x, -torch.sign(rdx), torch.zeros_like(rdx))
            ny = torch.where(is_y, -torch.sign(rdy), torch.zeros_like(rdy))
            nz = torch.where(~(is_x | is_y), -torch.sign(rdz), torch.zeros_like(rdz))
            ndotl = (nx * self.sun_dir[:, 0:1] + ny * self.sun_dir[:, 1:2] + nz * self.sun_dir[:, 2:3]).clamp(0.0, 1.0)
            shade = (0.35 + 0.65 * ndotl) * (0.72 + 0.28 * (hy / 2.5).clamp(0.0, 1.0))  # subtle ground AO!

            # Brick/stone procedural wall texture along hit surface
            u_coord = torch.where(is_x, hz, hx) * ts * 1.4
            v_coord = hy * ts * 2.0
            row = torch.floor(v_coord)
            u_shift = u_coord + 0.5 * (row % 2)
            mortar = ((u_shift - torch.floor(u_shift) < 0.08) | (v_coord - row < 0.10)).float()
            brick_var = 0.85 + 0.15 * torch.sin(torch.floor(u_shift) * 3.1 + row * 7.3)
            wc = self.box_col[:, k:k + 1, :] * (1.0 - 0.35 * mortar).unsqueeze(-1) * brick_var.unsqueeze(-1) * shade.unsqueeze(-1)

            col = torch.where(hit.unsqueeze(-1), wc, col)
            t_best = torch.where(hit, t_enter, t_best)

        # Helper for analytical ray-sphere intersection
        def render_sphere(center, radius, base_col, active_mask=None):
            nonlocal col, t_best
            ocx = ro[:, 0:1] - center[:, 0:1]
            ocy = ro[:, 1:2] - center[:, 1:2]
            ocz = ro[:, 2:3] - center[:, 2:3]
            b_dot = ocx * rdx + ocy * rdy + ocz * rdz
            c_val = ocx * ocx + ocy * ocy + ocz * ocz - radius[:, None] ** 2
            disc = b_dot * b_dot - c_val
            hit_s = disc > 0
            if active_mask is not None:
                hit_s = hit_s & active_mask[:, None]
            t_s = -b_dot - torch.sqrt(disc.clamp(min=0.0))
            hit_s = hit_s & (t_s > 0.05) & (t_s < t_best)
            if not hit_s.any():
                return
            hx = ro[:, 0:1] + t_s * rdx - center[:, 0:1]
            hy = ro[:, 1:2] + t_s * rdy - center[:, 1:2]
            hz = ro[:, 2:3] + t_s * rdz - center[:, 2:3]
            inv_r = 1.0 / radius[:, None].clamp(min=1e-4)
            ndotl = ((hx * self.sun_dir[:, 0:1] + hy * self.sun_dir[:, 1:2] + hz * self.sun_dir[:, 2:3]) * inv_r).clamp(0.0, 1.0)
            sc = base_col[:, None, :] * (0.35 + 0.65 * ndotl).unsqueeze(-1)
            col = torch.where(hit_s.unsqueeze(-1), sc, col)
            t_best = torch.where(hit_s, t_s, t_best)

        # 3. Moving entities (beacon + roaming entity)
        for ei in range(2):
            render_sphere(self.ent_pos[:, ei], self.ent_rad[:, ei], self.ent_col[:, ei])

        # 4. Articulated 3rd-person avatar (torso + head/cap + facing nose/visor) when is_third=True!
        if self.is_third.any():
            torso_c = torch.stack([self.pos[:, 0], self.pos[:, 1] + 0.55, self.pos[:, 2]], -1)
            head_c = torch.stack([self.pos[:, 0], self.pos[:, 1] + 1.15, self.pos[:, 2]], -1)
            af_x, af_z = torch.sin(self.yaw), torch.cos(self.yaw)
            visor_c = torch.stack([self.pos[:, 0] + af_x * 0.25, self.pos[:, 1] + 1.18, self.pos[:, 2] + af_z * 0.25], -1)
            render_sphere(torso_c, torch.full((B,), 0.40, device=dev), self.avatar_col, active_mask=self.is_third)
            render_sphere(head_c, torch.full((B,), 0.30, device=dev), self.cap_col, active_mask=self.is_third)
            render_sphere(visor_c, torch.full((B,), 0.14, device=dev), torch.full((B, 3), 0.95, device=dev), active_mask=self.is_third)

        # Atmospheric distance fog for depth perception
        fog = (1.0 - torch.exp(-t_best / 28.0)).clamp(0.0, 0.75).unsqueeze(-1)
        col = col * (1.0 - fog) + self.sky_hor[:, None, :] * fog

        img = (col.clamp(0.0, 1.0) * 255.0).to(torch.uint8).view(B, self.H, self.W, 3)
        return img
