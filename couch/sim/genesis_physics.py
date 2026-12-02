import math

import numpy as np
import torch

import genesis as gs
from couch.adapter.base import CELLS, STICK, stick_dir

STILL = STICK["center"]
N_FUNCS = 6  # jump, interact, cam_left, cam_right, strafe_left, strafe_right
JUMP, INTERACT, CAM_L, CAM_R, STRAFE_L, STRAFE_R = range(N_FUNCS)


def _make_terrain(nx=81, ny=81, dx=0.5):
    """40m x 40m diverse real-physics terrain: slopes, chasm/moat, hill ridge, plateau, courtyard."""
    xs = (np.arange(nx) - nx // 2) * dx  # [-20, +20]
    ys = (np.arange(ny) - ny // 2) * dx  # [-20, +20]
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    H = np.zeros_like(X, dtype=np.float32)

    # Rolling open ground (south)
    south = Y < 1.5
    H[south] = 0.28 * np.sin(X[south] * 0.24) * np.cos(Y[south] * 0.24)

    # Steep + gentle climbable mountain on west (X < -6)
    hill = np.exp(-((X + 11.5) / 4.4) ** 2 - ((Y + 5.5) / 4.8) ** 2) * 3.4
    H += hill.astype(np.float32)

    # Deep recessed water/hazard trench across Y in [1.8, 6.2]
    moat = (Y >= 1.8) & (Y <= 6.2) & (np.abs(X) <= 15.0)
    H[moat] = -2.2

    # Raised north terrace (Y > 6.2)
    H[Y > 6.2] = 0.30

    # Raised east platform terrace with chasm gap (requires ballistic jump!)
    chasm = (X >= 5.2) & (X <= 7.8) & (Y >= -12.0) & (Y <= -6.0)
    H[chasm] = -2.0
    plat = (X > 7.8) & (X <= 14.5) & (Y >= -12.0) & (Y <= -6.0)
    H[plat] = 0.85

    # Clean bridge approaches at X in [-2.2, 2.2] and X in [-9.5, -6.5]
    app1 = (np.abs(X) <= 2.2) & (Y >= -3.0) & (Y <= 2.0)
    H[app1] = 0.15
    return H


class GenesisPhysicsGym:
    """Real GPU 3D Physics Developmental Environment for Abstract Physical Priors (Genesis 1.5).

    Teaches universal 3D physical reality across B parallel environments:
    - Variable gravity, walk speed, jump impulse, camera perspective (1P FPS / 3P follow / 3P orbit)
    - Ballistic jumping across gaps & stepped platforms
    - Solid walls, doorways, enclosed indoor corridors, 3-sided alcoves (true contact & occlusion)
    - Slopes, mountains, narrow bridges over hazards, dynamic moving entities
    - Controlled external force disturbances (wind/push) to verify 2611.24778v1 counterfactual residual reuse!
    """

    _gs_inited = False

    def __init__(self, n_envs=32, hw=(128, 128), device="cuda:0", n_buttons=9, seed=0,
                 ep_len=240, randomize_controls=True, wind_scale=0.0):
        self.n = int(n_envs)
        self.H, self.W = int(hw[0]), int(hw[1])
        self.dev = torch.device(device)
        self.nb = int(n_buttons)
        self.seed = int(seed)
        self.ep_len = int(ep_len)
        self.randomize_controls = bool(randomize_controls)
        self.wind_scale = float(wind_scale)
        self.rng = torch.Generator(device=self.dev).manual_seed(self.seed)

        if not GenesisPhysicsGym._gs_inited:
            gs.init(backend=gs.gpu, logging_level="warning")
            GenesisPhysicsGym._gs_inited = True

        self.stick_tab = torch.tensor(
            [[ux * r / 2.0, uy * r / 2.0] for ux, uy, r in map(stick_dir, range(CELLS))],
            device=self.dev, dtype=torch.float32,
        )

        self.scene = gs.Scene(
            show_viewer=False,
            renderer=gs.renderers.BatchRenderer(use_rasterizer=True),
            sim_options=gs.options.SimOptions(dt=0.025, substeps=2, gravity=(0.0, 0.0, -14.0)),
            vis_options=gs.options.VisOptions(
                background_color=(0.45, 0.74, 0.98),
                ambient_light=(0.65, 0.65, 0.65),
                shadow=True,
            ),
        )
        self.scene.add_light(pos=(9.0, -11.0, 24.0), dir=(-0.3, 0.35, -0.88), color=(1.0, 0.98, 0.92),
                             intensity=2.1, directional=True, castshadow=True)
        self.scene.add_light(pos=(-11.0, 11.0, 18.0), dir=(0.4, -0.4, -0.8), color=(0.75, 0.85, 1.0),
                             intensity=0.85, directional=True, castshadow=False)

        sky_s = gs.surfaces.Emission(color=(0.48, 0.76, 0.99))
        for bx, by, bz, sx, sy, sz in (
            (0.0, 23.0, 11.0, 48.0, 0.4, 24.0),
            (0.0, -23.0, 11.0, 48.0, 0.4, 24.0),
            (23.0, 0.0, 11.0, 0.4, 48.0, 24.0),
            (-23.0, 0.0, 11.0, 0.4, 48.0, 24.0),
            (0.0, 0.0, 22.0, 48.0, 48.0, 0.4),
        ):
            self.scene.add_entity(gs.morphs.Box(size=(sx, sy, sz), pos=(bx, by, bz), fixed=True, collision=False), surface=sky_s)

        # 1. Terrain heightfield (40m x 40m)
        hf = _make_terrain(81, 81, dx=0.5)
        self.hf_t = torch.from_numpy(hf).to(self.dev)
        self.scene.add_entity(
            gs.morphs.Terrain(pos=(-20.0, -20.0, 0.0), height_field=hf, horizontal_scale=0.5, vertical_scale=1.0),
            surface=gs.surfaces.Rough(color=(0.30, 0.62, 0.25), roughness=0.9),
        )

        # 2. Water moat & chasm hazard planes
        self.scene.add_entity(
            gs.morphs.Box(size=(30.0, 4.6, 0.08), pos=(0.0, 4.0, -0.35), fixed=True, collision=False),
            surface=gs.surfaces.Smooth(color=(0.12, 0.46, 0.88), roughness=0.15),
        )
        self.scene.add_entity(
            gs.morphs.Box(size=(2.8, 6.0, 0.08), pos=(6.5, -9.0, -0.80), fixed=True, collision=False),
            surface=gs.surfaces.Emission(color=(0.95, 0.32, 0.08)),  # lava chasm!
        )

        # 3. Dirt path + main wooden bridge over moat
        self.scene.add_entity(
            gs.morphs.Box(size=(2.8, 8.5, 0.06), pos=(0.0, -2.2, 0.16), fixed=True, collision=False),
            surface=gs.surfaces.Rough(color=(0.82, 0.74, 0.48), roughness=0.95),
        )
        self.scene.add_entity(
            gs.morphs.Box(size=(2.6, 5.4, 0.26), pos=(0.0, 4.0, 0.12), fixed=True),
            surface=gs.surfaces.Rough(color=(0.60, 0.40, 0.22), roughness=0.85),
        )
        for sx in (-1.22, 1.22):
            self.scene.add_entity(
                gs.morphs.Box(size=(0.16, 5.4, 0.35), pos=(sx, 4.0, 0.40), fixed=True),
                surface=gs.surfaces.Rough(color=(0.72, 0.70, 0.66), roughness=0.85),
            )
        # Second narrow stone bridge on the east (X=8.5, Y in [1.4, 6.6])
        self.scene.add_entity(
            gs.morphs.Box(size=(1.8, 5.4, 0.26), pos=(8.5, 4.0, 0.12), fixed=True),
            surface=gs.surfaces.Rough(color=(0.62, 0.60, 0.58), roughness=0.85),
        )

        # 4. North landmark building with open doorway + enclosed multi-room corridor maze + roof
        stone = gs.surfaces.Rough(color=(0.76, 0.74, 0.70), roughness=0.88)
        dark_stone = gs.surfaces.Rough(color=(0.48, 0.46, 0.44), roughness=0.90)
        roof_red = gs.surfaces.Rough(color=(0.78, 0.22, 0.18), roughness=0.70)
        wood_door = gs.surfaces.Rough(color=(0.45, 0.25, 0.12), roughness=0.75)

        self.scene.add_entity(gs.morphs.Box(size=(5.2, 0.8, 5.0), pos=(-3.95, 8.6, 2.75), fixed=True), surface=stone)
        self.scene.add_entity(gs.morphs.Box(size=(5.2, 0.8, 5.0), pos=(3.95, 8.6, 2.75), fixed=True), surface=stone)
        self.scene.add_entity(gs.morphs.Box(size=(2.8, 0.85, 2.2), pos=(0.0, 8.6, 4.15), fixed=True), surface=stone)
        self.scene.add_entity(gs.morphs.Box(size=(2.5, 2.8, 0.06), pos=(0.0, 8.4, 0.32), fixed=True, collision=False), surface=roof_red)
        for sx in (-1.35, 1.35):
            self.scene.add_entity(gs.morphs.Box(size=(0.24, 0.95, 2.9), pos=(sx, 8.6, 1.70), fixed=True), surface=wood_door)
        self.scene.add_entity(gs.morphs.Box(size=(0.8, 8.4, 5.0), pos=(-6.5, 12.8, 2.75), fixed=True), surface=stone)
        self.scene.add_entity(gs.morphs.Box(size=(0.8, 8.4, 5.0), pos=(6.5, 12.8, 2.75), fixed=True), surface=stone)
        self.scene.add_entity(gs.morphs.Box(size=(13.8, 0.8, 5.0), pos=(0.0, 16.8, 2.75), fixed=True), surface=dark_stone)
        self.scene.add_entity(gs.morphs.Box(size=(13.8, 8.6, 0.5), pos=(0.0, 12.8, 5.15), fixed=True), surface=dark_stone)
        # Interior dividing corridor walls (real indoor rooms & turns)
        self.scene.add_entity(gs.morphs.Box(size=(0.55, 4.4, 4.6), pos=(-2.4, 11.0, 2.55), fixed=True), surface=dark_stone)
        self.scene.add_entity(gs.morphs.Box(size=(0.55, 4.4, 4.6), pos=(2.4, 13.8, 2.55), fixed=True), surface=dark_stone)
        self.scene.add_entity(gs.morphs.Box(size=(3.4, 0.55, 4.6), pos=(4.4, 11.8, 2.55), fixed=True), surface=stone)
        for sx in (-5.8, 5.8):
            self.scene.add_entity(gs.morphs.Cylinder(radius=1.35, height=7.2, pos=(sx, 8.6, 3.8), fixed=True), surface=stone)
            self.scene.add_entity(gs.morphs.Cylinder(radius=1.55, height=1.2, pos=(sx, 8.6, 7.6), fixed=True), surface=roof_red)
        self.scene.add_entity(gs.morphs.Box(size=(3.2, 2.8, 2.6), pos=(0.0, 9.8, 6.5), fixed=True), surface=stone)
        self.scene.add_entity(gs.morphs.Box(size=(3.6, 3.2, 0.8), pos=(0.0, 9.8, 8.1), fixed=True), surface=roof_red)
        self.scene.add_entity(gs.morphs.Box(size=(2.6, 0.15, 2.2), pos=(0.0, 16.3, 1.8), fixed=True, collision=False),
                              surface=gs.surfaces.Emission(color=(0.25, 0.65, 1.0)))
        for k in range(5):
            self.scene.add_entity(
                gs.morphs.Box(size=(1.8, 0.8, 0.35), pos=(-4.2, 10.8 + k * 0.78, 0.45 + k * 0.34), fixed=True),
                surface=dark_stone,
            )

        # 5. Stepped jump ledges & 3-sided rock alcove (tests real gravity, jump arcs, & alcove escape!)
        rock = gs.surfaces.Rough(color=(0.54, 0.36, 0.24), roughness=0.95)
        self.scene.add_entity(gs.morphs.Box(size=(3.2, 0.6, 2.4), pos=(8.5, -1.5, 1.2), fixed=True), surface=rock)
        self.scene.add_entity(gs.morphs.Box(size=(0.6, 3.0, 2.4), pos=(7.0, -3.0, 1.2), fixed=True), surface=rock)
        self.scene.add_entity(gs.morphs.Box(size=(0.6, 3.0, 2.4), pos=(10.0, -3.0, 1.2), fixed=True), surface=rock)
        # Stepped jump platforms across south-west & east
        self.scene.add_entity(gs.morphs.Box(size=(2.4, 2.4, 0.70), pos=(3.4, -8.8, 0.35), fixed=True), surface=dark_stone)
        self.scene.add_entity(gs.morphs.Box(size=(2.4, 2.4, 1.30), pos=(9.6, -8.8, 0.75), fixed=True), surface=dark_stone)
        self.scene.add_entity(gs.morphs.Box(size=(2.6, 2.6, 1.90), pos=(12.4, -8.8, 1.15), fixed=True), surface=dark_stone)

        # 6. Trees & perimeter boundary walls
        trunk_s = gs.surfaces.Rough(color=(0.42, 0.26, 0.14), roughness=0.9)
        leaf_s = gs.surfaces.Rough(color=(0.14, 0.56, 0.18), roughness=0.8)
        for tx, ty in ((-5.5, -2.5), (4.8, -1.2), (-3.8, -8.5), (-7.2, -11.5), (3.5, -13.0)):
            self.scene.add_entity(gs.morphs.Cylinder(radius=0.32, height=2.2, pos=(tx, ty, 1.1), fixed=True), surface=trunk_s)
            self.scene.add_entity(gs.morphs.Sphere(radius=1.25, pos=(tx, ty, 2.8), fixed=True, collision=False), surface=leaf_s)
        for bx, by, sx, sy in ((0, -19.6, 40, 0.8), (0, 19.6, 40, 0.8), (-19.6, 0, 0.8, 40), (19.6, 0, 0.8, 40)):
            self.scene.add_entity(gs.morphs.Box(size=(sx, sy, 4.5), pos=(bx, by, 2.2), fixed=True), surface=rock)

        # 7. Dynamic Avatar + moving creatures + glowing collectibles
        self.avatar = self.scene.add_entity(
            gs.morphs.Sphere(radius=0.42, pos=(0.0, -6.0, 0.65)),
            surface=gs.surfaces.Plastic(color=(0.15, 0.30, 0.88)),
        )
        self.av_head = self.scene.add_entity(
            gs.morphs.Sphere(radius=0.30, pos=(0.0, -6.0, 1.30), fixed=False, collision=False),
            surface=gs.surfaces.Plastic(color=(0.90, 0.15, 0.15)),
        )
        self.creatures = [
            self.scene.add_entity(
                gs.morphs.Sphere(radius=0.55, pos=(-4.0, -5.0, 0.7)),
                surface=gs.surfaces.Rough(color=(0.12, 0.12, 0.14), roughness=0.5),
            ),
            self.scene.add_entity(
                gs.morphs.Sphere(radius=0.55, pos=(2.5, 11.5, 0.9)),
                surface=gs.surfaces.Rough(color=(0.82, 0.16, 0.12), roughness=0.5),
            ),
        ]
        for cx, cy, cz in ((0.0, 4.0, 0.88), (0.0, 12.2, 0.95), (-11.2, -5.5, 3.95), (12.4, -8.8, 2.65)):
            self.scene.add_entity(
                gs.morphs.Sphere(radius=0.32, pos=(cx, cy, cz), fixed=True, collision=False),
                surface=gs.surfaces.Emission(color=(1.0, 0.85, 0.12)),
            )

        self.cam = self.scene.add_camera(res=(self.W, self.H), pos=(0.0, -10.0, 2.4), lookat=(0.0, -6.0, 1.0), fov=62, GUI=False)
        self.scene.build(n_envs=self.n)
        self.av_head.set_dofs_velocity(torch.zeros((self.n, 6), device=self.dev))

        # Per-env embodiment & randomized physics parameters
        self.yaw = torch.zeros(self.n, device=self.dev)
        self.cam_yaw = torch.zeros(self.n, device=self.dev)
        self.cam_kind = torch.zeros(self.n, dtype=torch.long, device=self.dev)  # 0=1P, 1=3P follow, 2=3P orbit
        self.cam_dist = torch.full((self.n,), 4.2, device=self.dev)
        self.cam_h = torch.full((self.n,), 2.0, device=self.dev)
        self.walk_v = torch.full((self.n,), 6.2, device=self.dev)
        self.jump_v = torch.full((self.n,), 7.8, device=self.dev)
        self.extra_g = torch.zeros(self.n, device=self.dev)   # randomized gravity variation per env!
        self.wind_xy = torch.zeros(self.n, 2, device=self.dev)  # smooth hidden external disturbance for counterfactual testing!
        self.stick_rot = torch.zeros(self.n, device=self.dev)
        self.stick_mir = torch.zeros(self.n, device=self.dev)
        self.btn_map = torch.zeros(self.n, N_FUNCS, dtype=torch.long, device=self.dev)
        self.ep_t = torch.zeros(self.n, dtype=torch.long, device=self.dev)
        self.prev_btn = torch.zeros(self.n, self.nb, dtype=torch.bool, device=self.dev)

        self.in_hazard = torch.zeros(self.n, dtype=torch.bool, device=self.dev)
        self.blocked = torch.zeros(self.n, dtype=torch.bool, device=self.dev)
        self.want_move = torch.zeros(self.n, dtype=torch.bool, device=self.dev)
        self.grounded = torch.ones(self.n, dtype=torch.bool, device=self.dev)
        self.hurt = torch.zeros(self.n, dtype=torch.bool, device=self.dev)
        self.ui_open = torch.zeros(self.n, dtype=torch.bool, device=self.dev)
        self.interact_flash = torch.zeros(self.n, dtype=torch.bool, device=self.dev)
        self.cre_ang = torch.zeros(self.n, 2, device=self.dev)
        self.cre_home = torch.tensor([[-4.0, -5.0, 0.7], [2.5, 11.5, 0.9]], device=self.dev)
        self.v_ego = torch.zeros(self.n, 4, device=self.dev)  # [d_fwd, d_right, d_z, d_yaw] per tick in camera frame!
        self.height_above_g = torch.zeros(self.n, device=self.dev)
        self.move_dir = torch.zeros(self.n, 2, device=self.dev)
        self.all_idx = torch.arange(self.n, device=self.dev, dtype=torch.long)

    def _rand(self, *shape):
        return torch.rand(shape, device=self.dev, generator=self.rng)

    def _ground_z(self, pos):
        ix = ((pos[:, 0] + 20.0) / 0.5).round().long().clamp(0, 80)
        iy = ((pos[:, 1] + 20.0) / 0.5).round().long().clamp(0, 80)
        gz = self.hf_t[ix, iy]
        on_b1 = (pos[:, 0].abs() < 1.35) & (pos[:, 1] > 1.3) & (pos[:, 1] < 6.7)
        on_b2 = ((pos[:, 0] - 8.5).abs() < 0.95) & (pos[:, 1] > 1.3) & (pos[:, 1] < 6.7)
        gz = torch.where(on_b1 | on_b2, torch.maximum(gz, torch.full_like(gz, 0.25)), gz)
        return gz

    def _reset_envs(self, idx):
        m = len(idx)
        if m == 0:
            return
        u = self._rand(m, 9)
        zone = u[:, 0]
        # 35% outdoor yard, 20% hill/chasm/ledges, 15% bridges, 30% indoor corridor rooms
        sx = torch.where(zone < 0.35, (u[:, 1] - 0.5) * 18.0,
             torch.where(zone < 0.55, torch.where(u[:, 1] < 0.5, 2.5 + u[:, 1] * 18.0, -13.0 + (u[:, 1] - 0.5) * 14.0),
             torch.where(zone < 0.70, torch.where(u[:, 1] < 0.5, (u[:, 1] - 0.25) * 2.4, 8.5 + (u[:, 1] - 0.75) * 1.6),
             torch.where(zone < 0.85, (u[:, 1] - 0.5) * 3.2, 3.0 + u[:, 1] * 2.8))))
        sy = torch.where(zone < 0.35, -14.0 + u[:, 2] * 13.5,
             torch.where(zone < 0.55, -11.0 + u[:, 2] * 8.5,
             torch.where(zone < 0.70, 2.0 + u[:, 2] * 4.0,
             torch.where(zone < 0.85, 9.6 + u[:, 2] * 5.8, 9.4 + u[:, 2] * 5.8))))
        sz = torch.where(zone < 0.55, torch.full((m,), 2.2, device=self.dev), torch.full((m,), 0.85, device=self.dev))
        pos = torch.stack([sx, sy, sz], dim=-1)
        quat = torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.dev).expand(m, 4)

        self.avatar.set_pos(pos, envs_idx=idx)
        self.avatar.set_quat(quat, envs_idx=idx)
        self.avatar.set_dofs_velocity(torch.zeros((m, 6), device=self.dev), envs_idx=idx)

        ck = torch.where(u[:, 3] < 0.45, 0, torch.where(u[:, 3] < 0.72, 1, 2)).long()
        self.cam_kind[idx] = ck
        self.yaw[idx] = (u[:, 4] * 2.0 - 1.0) * math.pi
        self.cam_yaw[idx] = torch.where(ck == 0, self.yaw[idx], (u[:, 5] * 2.0 - 1.0) * math.pi)
        self.cam_dist[idx] = 3.5 + 2.0 * u[:, 6]
        self.cam_h[idx] = 1.6 + 1.1 * u[:, 7]
        self.walk_v[idx] = 4.8 + 3.2 * self._rand(m)
        self.jump_v[idx] = 6.5 + 3.0 * self._rand(m)
        # Randomize effective gravity across [-10, -19] m/s^2 (adds extra vertical acceleration per tick)
        self.extra_g[idx] = (self._rand(m) * 2.0 - 1.0) * 4.5
        if self.wind_scale > 0:
            self.wind_xy[idx] = (self._rand(m, 2) * 2.0 - 1.0) * self.wind_scale
        else:
            self.wind_xy[idx] = 0.0

        if self.randomize_controls:
            r_c = self._rand(m, 3)
            canon = r_c[:, 0] < 0.80
            self.stick_rot[idx] = torch.where(canon, 0.0, (r_c[:, 1] * 2.0 - 1.0) * math.pi)
            self.stick_mir[idx] = torch.where(canon, 0.0, (r_c[:, 2] < 0.4).float())
            base_map = torch.arange(N_FUNCS, device=self.dev)[None].expand(m, -1).clone()
            for j in range(m):
                if not bool(canon[j]):
                    base_map[j] = torch.randperm(self.nb, device=self.dev, generator=self.rng)[:N_FUNCS]
            self.btn_map[idx] = base_map
        else:
            self.stick_rot[idx] = 0.0
            self.stick_mir[idx] = 0.0
            self.btn_map[idx] = torch.arange(N_FUNCS, device=self.dev)[None].expand(m, -1)

        self.ep_t[idx] = 0
        self.prev_btn[idx] = False
        self.in_hazard[idx] = False
        self.blocked[idx] = False
        self.want_move[idx] = False
        self.hurt[idx] = False
        self.ui_open[idx] = self._rand(m) < 0.10
        self.interact_flash[idx] = False
        self.cre_ang[idx] = self._rand(m, 2) * 2.0 * math.pi
        for ci, cre in enumerate(self.creatures):
            cre.set_pos(self.cre_home[ci][None].expand(m, 3).clone(), envs_idx=idx)
            cre.set_dofs_velocity(torch.zeros((m, 6), device=self.dev), envs_idx=idx)

    def _update_visuals_and_cameras(self):
        pos = self.avatar.get_pos()
        fp = self.cam_kind == 0
        h_pos = pos.clone()
        h_pos[:, 2] = torch.where(fp, torch.full_like(pos[:, 2], -5.0), pos[:, 2] + 0.62)
        self.av_head.set_pos(h_pos)
        self.av_head.set_dofs_velocity(torch.zeros((self.n, 6), device=self.dev))

        cy = self.cam_yaw
        fx, fy = cy.sin(), cy.cos()
        p_fp = torch.stack([pos[:, 0] + fx * 0.48, pos[:, 1] + fy * 0.48, pos[:, 2] + 0.72], dim=-1)
        l_fp = torch.stack([pos[:, 0] + fx * 8.0, pos[:, 1] + fy * 8.0, pos[:, 2] + 0.65], dim=-1)

        indoors = (pos[:, 1] > 8.4) & (pos[:, 0].abs() < 6.4)
        eff_dist = torch.where(indoors, self.cam_dist.clamp(max=2.1), self.cam_dist)
        eff_h = torch.where(indoors, self.cam_h.clamp(max=1.5), self.cam_h)
        p_3p = torch.stack([pos[:, 0] - fx * eff_dist, pos[:, 1] - fy * eff_dist, pos[:, 2] + eff_h * 0.72], dim=-1)
        p_3p[:, 0] = torch.where(indoors, p_3p[:, 0].clamp(-5.8, 5.8), p_3p[:, 0].clamp(-18.5, 18.5))
        p_3p[:, 1] = torch.where(indoors, p_3p[:, 1].clamp(9.0, 16.0), p_3p[:, 1].clamp(-18.5, 18.5))
        p_3p[:, 2] = torch.where(indoors, p_3p[:, 2].clamp(1.0, 4.4), p_3p[:, 2].clamp(0.9, 11.0))
        l_3p = torch.stack([pos[:, 0] + fx * 4.5, pos[:, 1] + fy * 4.5, pos[:, 2] + 1.05], dim=-1)

        c_pos = torch.where(fp[:, None], p_fp, p_3p)
        c_look = torch.where(fp[:, None], l_fp, l_3p)
        c_up = torch.tensor([0.0, 0.0, 1.0], device=self.dev).expand(self.n, 3)
        self.cam.set_pose(pos=c_pos, lookat=c_look, up=c_up)

    def _apply_overlays(self, rgb):
        out = rgb.to(torch.uint8).clone()
        if bool(self.ui_open.any()):
            idx = self.ui_open.nonzero().squeeze(1)
            y0, y1, x0, x1 = int(self.H * 0.70), int(self.H * 0.94), int(self.W * 0.10), int(self.W * 0.90)
            out[idx, y0:y1, x0:x1] = (out[idx, y0:y1, x0:x1].float() * 0.20 + 18.0).to(torch.uint8)
            out[idx, y0:y0 + 2, x0:x1] = 240; out[idx, y1 - 2:y1, x0:x1] = 240
            out[idx, y0:y1, x0:x0 + 2] = 240; out[idx, y0:y1, x1 - 2:x1] = 240
            for ly in (y0 + 6, y0 + 13, y0 + 20):
                if ly + 2 < y1 - 3:
                    out[idx, ly:ly + 2, x0 + 8:x1 - 14] = 235
        if bool(self.interact_flash.any()):
            idx = self.interact_flash.nonzero().squeeze(1)
            cy, cx = int(self.H * 0.62), int(self.W * 0.50)
            out[idx, cy - 5:cy + 5, cx - 5:cx + 5, 0] = 255
            out[idx, cy - 5:cy + 5, cx - 5:cx + 5, 1] = 235
            out[idx, cy - 5:cy + 5, cx - 5:cx + 5, 2] = 140
        return out

    @torch.no_grad()
    def reset(self):
        self._reset_envs(self.all_idx)
        for _ in range(4):
            self.scene.step()
        self._update_visuals_and_cameras()
        rgb, _, _, _ = self.cam.render(rgb=True, depth=False)
        return self._apply_overlays(rgb), torch.ones(self.n, dtype=torch.bool, device=self.dev)

    @torch.no_grad()
    def step(self, pad):
        pad_t = torch.as_tensor(pad, device=self.dev, dtype=torch.long)
        xy = self.stick_tab[pad_t[:, 0].clamp(0, CELLS - 1)]
        sx, sy = xy[:, 0], xy[:, 1]
        sx = torch.where(self.stick_mir > 0.5, -sx, sx)
        cr, sr = self.stick_rot.cos(), self.stick_rot.sin()
        rx = sx * cr - sy * sr
        ry = sx * sr + sy * cr

        btns = pad_t[:, 1:1 + self.nb] > 0
        fn_down = btns.gather(1, self.btn_map)
        fn_press = fn_down & (~self.prev_btn.gather(1, self.btn_map))
        self.prev_btn = btns

        dismiss = self.ui_open & (fn_press[:, JUMP] | fn_press[:, INTERACT])
        ui_frozen = self.ui_open & (~dismiss)
        self.ui_open = ui_frozen
        self.interact_flash = (~ui_frozen) & fn_press[:, INTERACT]

        pos0 = self.avatar.get_pos().clone()
        vel0 = self.avatar.get_vel().clone()
        cy0 = self.cam_yaw.clone()
        fp = self.cam_kind == 0

        gz0 = self._ground_z(pos0)
        grounded = ((pos0[:, 2] - gz0) < 0.65) & (vel0[:, 2].abs() < 1.2)
        in_moat = (pos0[:, 1] > 1.8) & (pos0[:, 1] < 6.2) & (pos0[:, 2] < -0.10) & (pos0[:, 0].abs() < 15.0)
        in_lava = (pos0[:, 0] > 5.2) & (pos0[:, 0] < 7.8) & (pos0[:, 1] > -12.0) & (pos0[:, 1] < -6.0) & (pos0[:, 2] < -0.20)
        in_haz0 = in_moat | in_lava

        turn_fp = torch.where(ui_frozen, 0.0, rx * 0.28)
        self.yaw = torch.where(fp, torch.atan2((self.yaw + turn_fp).sin(), (self.yaw + turn_fp).cos()), self.yaw)
        cam_turn = torch.where(ui_frozen, 0.0, (fn_down[:, CAM_R].float() - fn_down[:, CAM_L].float()) * 0.24)
        cy = torch.where(fp, self.yaw, cy0 + cam_turn)

        fx, fy = cy.sin(), cy.cos()
        rgt_x, rgt_y = fy, -fx
        strafe = fn_down[:, STRAFE_R].float() - fn_down[:, STRAFE_L].float()

        vx_fp = (fx * ry + rgt_x * strafe * 0.85) * self.walk_v
        vy_fp = (fy * ry + rgt_y * strafe * 0.85) * self.walk_v
        vx_3p = (fx * ry + rgt_x * rx) * self.walk_v
        vy_3p = (fy * ry + rgt_y * rx) * self.walk_v

        w_drag = torch.where(ui_frozen, 0.0, torch.where(in_haz0, 0.45, 1.0))
        vx_tgt = torch.where(fp, vx_fp, vx_3p) * w_drag
        vy_tgt = torch.where(fp, vy_fp, vy_3p) * w_drag

        # Smooth acceleration + additive hidden wind disturbance + gravity variation + jump impulse!
        alpha = torch.where(grounded | in_haz0, 0.55, 0.16)
        nvx = torch.where(ui_frozen, 0.0, vel0[:, 0] * (1.0 - alpha) + vx_tgt * alpha + self.wind_xy[:, 0] * 0.10)
        nvy = torch.where(ui_frozen, 0.0, vel0[:, 1] * (1.0 - alpha) + vy_tgt * alpha + self.wind_xy[:, 1] * 0.10)
        do_jump = (~ui_frozen) & (~dismiss) & fn_press[:, JUMP] & (grounded | in_haz0)
        nvz = torch.where(do_jump, self.jump_v * torch.where(in_haz0, 0.65, 1.0), vel0[:, 2] + self.extra_g * 0.10)
        nvz = torch.where(in_haz0 & (~do_jump), (nvz + 1.4).clamp(-2.5, 2.0), nvz)

        dof_v = torch.zeros((self.n, 6), device=self.dev)
        dof_v[:, 0], dof_v[:, 1], dof_v[:, 2] = nvx, nvy, nvz
        self.avatar.set_dofs_velocity(dof_v)

        self.cre_ang += 0.14
        for ci, cre in enumerate(self.creatures):
            ang = self.cre_ang[:, ci]
            tx = self.cre_home[ci, 0] + 2.2 * ang.cos()
            ty = self.cre_home[ci, 1] + 1.8 * ang.sin()
            cpos = cre.get_pos()
            dx_c, dy_c = cpos[:, 0] - pos0[:, 0], cpos[:, 1] - pos0[:, 1]
            dist_c = torch.hypot(dx_c, dy_c).clamp(min=1e-4)
            fwd_dot = (dx_c * fx + dy_c * fy) / dist_c
            hit_c = self.interact_flash & (dist_c < 6.5) & (fwd_dot > 0.72)
            cv = torch.zeros((self.n, 6), device=self.dev)
            cv[:, 0] = torch.where(hit_c, (dx_c / dist_c) * 8.0, (tx - cpos[:, 0]).clamp(-2.5, 2.5))
            cv[:, 1] = torch.where(hit_c, (dy_c / dist_c) * 8.0, (ty - cpos[:, 1]).clamp(-2.5, 2.5))
            cv[:, 2] = torch.where(hit_c, 3.5, cre.get_vel()[:, 2])
            cre.set_dofs_velocity(cv)

        for _ in range(4):
            self.scene.step()

        pos1 = self.avatar.get_pos()
        vel1 = self.avatar.get_vel()
        dp = pos1 - pos0
        # Camera-frame egocentric displacement [d_fwd, d_right, d_z, d_yaw] (universal across 1P & 3P!)
        fx0, fy0 = cy0.sin(), cy0.cos()
        rx0, ry0 = fy0, -fx0
        d_fwd = dp[:, 0] * fx0 + dp[:, 1] * fy0
        d_rgt = dp[:, 0] * rx0 + dp[:, 1] * ry0
        d_z = dp[:, 2]

        disp_xy = torch.hypot(dp[:, 0], dp[:, 1])
        v_mag = torch.hypot(vx_tgt, vy_tgt)
        want_move = (v_mag > 1.2) | (ui_frozen & (torch.hypot(rx, ry) > 0.30))
        ux_t = vx_tgt / v_mag.clamp(min=1e-4)
        uy_t = vy_tgt / v_mag.clamp(min=1e-4)
        proj_disp = dp[:, 0] * ux_t + dp[:, 1] * uy_t

        spd = disp_xy / 0.10
        move_yaw = torch.atan2(dp[:, 0], dp[:, 1])
        cy = torch.where((self.cam_kind == 1) & (spd > 1.2), cy + 0.08 * torch.atan2((move_yaw - cy).sin(), (move_yaw - cy).cos()), cy)
        self.cam_yaw = torch.atan2(cy.sin(), cy.cos())
        d_yaw = torch.atan2((self.cam_yaw - cy0).sin(), (self.cam_yaw - cy0).cos())

        gz1 = self._ground_z(pos1)
        self.height_above_g = (pos1[:, 2] - gz1 - 0.42).clamp(-1.0, 6.0)
        self.grounded = (self.height_above_g < 0.28) & (vel1[:, 2].abs() < 1.5)
        in_m1 = (pos1[:, 1] > 1.8) & (pos1[:, 1] < 6.2) & (pos1[:, 2] < -0.10) & (pos1[:, 0].abs() < 15.0)
        in_l1 = (pos1[:, 0] > 5.2) & (pos1[:, 0] < 7.8) & (pos1[:, 1] > -12.0) & (pos1[:, 1] < -6.0) & (pos1[:, 2] < -0.20)
        self.in_hazard = in_m1 | in_l1
        self.want_move = want_move
        self.move_dir = torch.stack([ux_t, uy_t], dim=-1)
        self.blocked = want_move & ((proj_disp < 0.14) | ui_frozen)
        hurt = in_l1.clone()
        for cre in self.creatures:
            hurt |= ((pos1 - cre.get_pos()).norm(dim=-1) < 1.15)
        self.hurt = hurt
        self.v_ego = torch.stack([d_fwd, d_rgt, d_z, d_yaw], dim=-1)

        self.ep_t += 1
        first = (self.ep_t >= self.ep_len) | (pos1[:, 2] < -4.0)
        if bool(first.any()):
            self._reset_envs(first.nonzero().squeeze(1))
            for _ in range(2):
                self.scene.step()

        self._update_visuals_and_cameras()
        rgb, _, _, _ = self.cam.render(rgb=True, depth=False)
        return self._apply_overlays(rgb), first

    def telem(self):
        return {
            "pos": self.avatar.get_pos().clone(),
            "vel": self.avatar.get_vel().clone(),
            "cam_yaw": self.cam_yaw.clone(),
            "v_ego": self.v_ego.clone(),
            "grounded": self.grounded.clone(),
            "height_above_g": self.height_above_g.clone(),
            "in_hazard": self.in_hazard.clone(),
            "blocked": self.blocked.clone(),
            "want_move": self.want_move.clone(),
            "move_dir": self.move_dir.clone(),
            "ui_open": self.ui_open.clone(),
            "hurt": self.hurt.clone(),
            "cam_kind": self.cam_kind.clone(),
        }
