"""Gate 2 Persistent Egocentric 3D Local Spatial Memory, Learned Traversability & Geodesic Router (H1/H5/H6 strict).

Maintains a rolling 32m x 32m (64x64 @ 0.5m) gravity-aligned local 3D working memory around the agent
with zero rotational smearing (integer-shifted in current room-world coordinates, resetting on scene cuts):
  1. Day-0 3D Geometric Prior (SpatialEye3D): walkable ground elevation, body-height wall barriers,
     cliff drop-offs, and passable doorway openings (carving gaps through walls).
  2. Self-Learned Traversability Field (`TraversabilityNet3D`, < 0.4 ms GPU): predicts dense 15x20
     hazard & contact-blockage probabilities purely from own-play 3D foot backprojection (zero telemetry,
     zero color hacks — learns flat water/lava/swamps and steep slippery slopes from experience).
  3. Online Day-0 Experience Painting: immediately stamps touched hazards (+ visual DINOv3 surface match),
     wall/slope contacts, visited safe ground, and moving-actor predictive halos onto the local 3D grid.
  4. Fast Single-Source Geodesic Router (~0.45 ms CPU via sparse 8-connected Dijkstra):
     - Computes reachability, detour ratio, and line-of-sight clearance for every 3D candidate.
     - Extracts the immediate unobstructed 2.5-3.5m 3D sub-waypoint curving around fences/trees/moats/corners.
     - Flags genuine vertical step jumps (0.35 < dh <= 1.35m) while blocking unclimbable cliffs/sheer walls.
     - Discovers persistent reachable exploration frontiers (including behind the camera) and nearest dry shore.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import maximum_filter
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from couch.adapter.base import stick_dir
from couch.brain.spatial3d import SpatialState3D, grav_to_world, project_grav_to_uv, world_to_grav

GEO_CH = 12
GRID_H, GRID_W = 15, 20


def _stick_vec(cell: int) -> np.ndarray:
    ux, uy, r = stick_dir(int(cell))
    m = float(r) / 2.0
    return np.array([ux * m, uy * m, m], dtype=np.float32)


class TraversabilityNet3D(nn.Module):
    """Fast (< 0.2 ms GPU) strictly local 1x1 pointwise self-supervised hazard & blockage predictor.

    Pure 1x1 receptive field ensures each 15x20 patch is judged solely from its own local 3D geometry
    and local DINOv3 surface features (impossible to shortcut via HUD indicators or global room identity).
    """

    def __init__(self, dino_dim: int = 12):
        super().__init__()
        self.dino_dim = int(dino_dim)
        self.register_buffer("pca_mean", torch.zeros(768))
        self.register_buffer("pca_proj", torch.zeros(768, self.dino_dim))
        self.register_buffer("pca_ready", torch.tensor(False))
        self.register_buffer("trained_updates", torch.tensor(0, dtype=torch.long))

        # Use first 10 geometry channels (depth, normals, rel_y, walk, wall, ledge, cliff, door; exclude avatar/valid)
        self.geo_enc = nn.Sequential(
            nn.Conv2d(10, 32, 1),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            nn.Conv2d(32, 32, 1),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
        )
        self.sem_drop = nn.Dropout2d(0.15)
        self.sem_enc = nn.Sequential(
            nn.Conv2d(self.dino_dim, 32, 1),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            nn.Conv2d(32, 32, 1),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(64, 48, 1),
            nn.GroupNorm(8, 48),
            nn.SiLU(),
            nn.Conv2d(48, 32, 1),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            nn.Conv2d(32, 2, 1),
        )
        nn.init.constant_(self.fuse[-1].bias, -2.5)

    @torch.no_grad()
    def copy_pca_from(self, mean: torch.Tensor, proj: torch.Tensor):
        self.pca_mean.copy_(mean.to(self.pca_mean.device))
        self.pca_proj.copy_(proj.to(self.pca_proj.device))
        self.pca_ready.fill_(True)

    @torch.no_grad()
    def project_dino(self, dino_patches: torch.Tensor) -> torch.Tensor:
        if not bool(self.pca_ready.item()):
            shape = dino_patches.shape[:-3] + (self.dino_dim, GRID_H, GRID_W)
            return torch.zeros(shape, device=dino_patches.device, dtype=torch.float32)
        x = dino_patches.float() - self.pca_mean
        z = torch.matmul(x, self.pca_proj).clamp(-4.0, 4.0)
        return z.movedim(-1, -3).contiguous()

    def forward(self, grid_15x20: torch.Tensor, dino_pca: torch.Tensor) -> torch.Tensor:
        """Returns (B, 2, 15, 20) logits: ch 0 = hazard_logit, ch 1 = contact_block_logit."""
        g = self.geo_enc(grid_15x20[:, :10])
        s_in = self.sem_drop(dino_pca) if self.training else dino_pca
        if self.training:
            s_in = s_in + 0.06 * torch.randn_like(s_in)
        s = self.sem_enc(s_in)
        return self.fuse(torch.cat([g, s], dim=1))

    @torch.inference_mode()
    def predict_probs(self, st: SpatialState3D, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
        """Return (p_haz[15,20], p_blk[15,20]) float32 maps; zeros if untrained."""
        if int(self.trained_updates.item()) < 50 or st.is_fade:
            z = np.zeros((GRID_H, GRID_W), dtype=np.float32)
            return z, z.copy()
        g = torch.from_numpy(st.grid_15x20[None]).to(device)
        if st.dino_patches is not None:
            d = self.project_dino(torch.from_numpy(st.dino_patches[None]).to(device))
        else:
            d = torch.zeros((1, self.dino_dim, GRID_H, GRID_W), device=device)
        probs = torch.sigmoid(self.forward(g, d))[0].cpu().numpy()
        return probs[0].astype(np.float32), probs[1].astype(np.float32)


def save_traversability_net(path: str | Path, net: TraversabilityNet3D, meta: dict | None = None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        dict(
            version="traversability_net_v1",
            dino_dim=net.dino_dim,
            state_dict=net.state_dict(),
            meta=meta or {},
        ),
        path,
    )


def load_traversability_net(
    path: str | Path, device: str | torch.device = "cuda:0"
) -> tuple[TraversabilityNet3D, dict]:
    ckpt = torch.load(Path(path), map_location=device, weights_only=False)
    net = TraversabilityNet3D(dino_dim=int(ckpt.get("dino_dim", 12))).to(device)
    net.load_state_dict(ckpt["state_dict"], strict=True)
    net.eval()
    return net, ckpt


def _shift_2d(arr: np.ndarray, dx: int, dz: int, fill: float = 0.0) -> np.ndarray:
    """Integer-shift a (N, N) grid by (dx, dz) world cells with zero interpolation blur."""
    if dx == 0 and dz == 0:
        return arr
    n = arr.shape[0]
    out = np.full_like(arr, fill)
    if abs(dx) >= n or abs(dz) >= n:
        return out
    sx0, sx1 = max(0, dx), min(n, n + dx)
    dx0, dx1 = max(0, -dx), min(n, n - dx)
    sz0, sz1 = max(0, dz), min(n, n + dz)
    dz0, dz1 = max(0, -dz), min(n, n - dz)
    out[dz0:dz1, dx0:dx1] = arr[sz0:sz1, sx0:sx1]
    return out


class LocalSpatialMap3D:
    """Rolling 64x64 (0.5m, 32m x 32m) persistent 3D local traversability map + fast geodesic router."""

    def __init__(self, size: int = 64, res_m: float = 0.5, max_jump_h_m: float = 1.35, max_safe_drop_m: float = 1.8):
        self.size = int(size)
        self.res = float(res_m)
        self.half = self.size // 2
        self.max_jump_h = float(max_jump_h_m)
        self.max_safe_drop = float(max_safe_drop_m)

        # Precompute static 8-connected directed CSR topology ONCE for < 0.5 ms Dijkstra
        n = self.size
        rows, cols, lens = [], [], []
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
            r0 = np.arange(max(0, -dr), min(n, n - dr))
            c0 = np.arange(max(0, -dc), min(n, n - dc))
            rr, cc = np.meshgrid(r0, c0, indexing="ij")
            rows.append((rr * n + cc).ravel())
            cols.append(((rr + dr) * n + (cc + dc)).ravel())
            lens.append(np.full(rr.size, math.hypot(dr, dc) * self.res, dtype=np.float32))
        self._edge_u = np.concatenate(rows).astype(np.int32)
        self._edge_v = np.concatenate(cols).astype(np.int32)
        self._edge_len = np.concatenate(lens).astype(np.float32)
        # CSR sorts edges by (u, v); precompute permutation so updating G.data[:] is O(E) in-place!
        order = np.lexsort((self._edge_v, self._edge_u))
        self._edge_u = self._edge_u[order]
        self._edge_v = self._edge_v[order]
        self._edge_len = self._edge_len[order]
        self._graph = csr_matrix(
            (self._edge_len.copy(), (self._edge_u, self._edge_v)),
            shape=(n * n, n * n),
        )
        self.reset()

    def reset(self):
        s = (self.size, self.size)
        self._ox: int = -self.half
        self._oz: int = -self.half
        self._initialized: bool = False
        self._ego_y: float = 0.0
        self._ego_cell: tuple[int, int] = (self.half, self.half)
        self.seen = np.zeros(s, dtype=np.float32)
        self.ground_y = np.zeros(s, dtype=np.float32)
        self.ground_w = np.zeros(s, dtype=np.float32)
        self.wall_conf = np.zeros(s, dtype=np.float32)
        self.cliff_conf = np.zeros(s, dtype=np.float32)
        self.door_conf = np.zeros(s, dtype=np.float32)
        self.trav_haz = np.zeros(s, dtype=np.float32)
        self.trav_blk = np.zeros(s, dtype=np.float32)
        self.online_haz = np.zeros(s, dtype=np.float32)
        self.online_blk = np.zeros(s, dtype=np.float32)
        self.visited = np.zeros(s, dtype=np.float32)
        self.dyn_cost = np.zeros(s, dtype=np.float32)
        self._online_haz_dino: np.ndarray | None = None
        self._cell_cost = np.full(s, 2.5, dtype=np.float32)
        self._haz_grid_cache = np.zeros(s, dtype=np.float32)
        self._haz_halo_cache = np.zeros(s, dtype=np.float32)
        self._wall_eff_cache = np.zeros(s, dtype=np.float32)
        self._dist_map = np.full(self.size * self.size, np.inf, dtype=np.float64)
        self._pred_map = np.full(self.size * self.size, -9999, dtype=np.int32)
        self._geodesic_dirty = True

    def _world_to_cell(self, x_w: float, z_w: float) -> tuple[int, int]:
        ix = int(math.floor(x_w / self.res)) - self._ox
        iz = int(math.floor(z_w / self.res)) - self._oz
        return ix, iz

    def _cell_to_world_xz(self, ix: int, iz: int) -> tuple[float, float]:
        return (self._ox + ix + 0.5) * self.res, (self._oz + iz + 0.5) * self.res

    def _recenter(self, ego_x: float, ego_z: float):
        gx = int(math.floor(ego_x / self.res))
        gz = int(math.floor(ego_z / self.res))
        if not self._initialized:
            self._ox = gx - self.half
            self._oz = gz - self.half
            self._initialized = True
            self._ego_cell = (self.half, self.half)
            return
        ex = gx - self._ox
        ez = gz - self._oz
        if abs(ex - self.half) >= 4 or abs(ez - self.half) >= 4:
            dx = ex - self.half
            dz = ez - self.half
            self._ox += dx
            self._oz += dz
            for name in (
                "seen",
                "ground_y",
                "ground_w",
                "wall_conf",
                "cliff_conf",
                "door_conf",
                "trav_haz",
                "trav_blk",
                "online_haz",
                "online_blk",
                "visited",
                "dyn_cost",
            ):
                setattr(self, name, _shift_2d(getattr(self, name), dx, dz, 0.0))
            ex, ez = self.half, self.half
        self._ego_cell = (int(np.clip(ex, 0, self.size - 1)), int(np.clip(ez, 0, self.size - 1)))

    def _stamp_disk(self, arr: np.ndarray, ix: int, iz: int, radius_cells: int, val: float, mode: str = "max"):
        n = self.size
        z0, z1 = max(0, iz - radius_cells), min(n, iz + radius_cells + 1)
        x0, x1 = max(0, ix - radius_cells), min(n, ix + radius_cells + 1)
        if z0 >= z1 or x0 >= x1:
            return
        zz, xx = np.ogrid[z0:z1, x0:x1]
        m = ((zz - iz) ** 2 + (xx - ix) ** 2) <= (radius_cells * radius_cells + 0.5)
        sub = arr[z0:z1, x0:x1]
        if mode == "max":
            sub[m] = np.maximum(sub[m], val)
        elif mode == "add":
            sub[m] = np.minimum(1.0, sub[m] + val)
        elif mode == "mul":
            sub[m] = sub[m] * val

    def update(
        self,
        st: SpatialState3D,
        trav_haz_15x20: np.ndarray | None = None,
        trav_blk_15x20: np.ndarray | None = None,
        mod: dict | None = None,
        prev_pad: np.ndarray | None = None,
        actors: list | None = None,
    ):
        """Ingest one SpatialState3D tick + dense traversability + online experience (< 0.5 ms CPU)."""
        if st.is_fade:
            return
        if st.scene_cut:
            # Keep learned online hazard visual prototype across cuts within same game, reset room grid
            haz_proto = self._online_haz_dino
            self.reset()
            self._online_haz_dino = haz_proto

        ego_w = st.ego_pos_world.astype(np.float32)
        self._ego_y = float(ego_w[1])
        self._recenter(float(ego_w[0]), float(ego_w[2]))
        ex, ez = self._ego_cell

        # Gentle recency decay so long-horizon odometry drift washes out cleanly
        self.seen *= 0.996
        self.wall_conf *= 0.994
        self.cliff_conf *= 0.994
        self.door_conf *= 0.994
        self.trav_haz *= 0.995
        self.trav_blk *= 0.995
        self.online_blk *= 0.997
        self.online_haz *= 0.998
        self.dyn_cost.fill(0.0)

        # 1. Vectorized projection of SpatialEye3D 3D points (stride 4 -> 60x80) into rolling grid
        H, W = st.depth_m.shape
        feet = st.ego_feet_grav if st.ego_feet_grav is not None else np.zeros(3, dtype=np.float32)
        pts_s = st.points_grav[8::4, ::4]  # skip top HUD margin (~32px)
        val_s = st.valid_mask[8::4, ::4] & (~st.avatar_mask[8::4, ::4])
        if val_s.any():
            rel_g = pts_s - feet[None, None, :]
            d_xz = np.hypot(rel_g[..., 0], rel_g[..., 2])
            keep = val_s & np.isfinite(d_xz) & (d_xz >= 0.45) & (d_xz <= 15.5)
            if keep.any():
                wk_s = st.walkable_mask[8::4, ::4]
                wl_s = st.wall_mask[8::4, ::4]
                cl_s = st.cliff_mask[8::4, ::4]
                dr_s = st.doorway_mask[8::4, ::4]

                # Upsample 15x20 learned traversability maps via integer index lookup (zero interpolation overhead!)
                hs, ws = pts_s.shape[:2]
                ry = np.clip(((np.arange(hs) * 4 + 8) * GRID_H) // H, 0, GRID_H - 1)
                rx = np.clip(((np.arange(ws) * 4) * GRID_W) // W, 0, GRID_W - 1)
                if trav_haz_15x20 is not None:
                    th_s = trav_haz_15x20[ry[:, None], rx[None, :]]
                else:
                    th_s = np.zeros((hs, ws), dtype=np.float32)
                if trav_blk_15x20 is not None:
                    tb_s = trav_blk_15x20[ry[:, None], rx[None, :]]
                else:
                    tb_s = np.zeros((hs, ws), dtype=np.float32)

                # Online visual hazard matching: if agent has touched a hazard surface in this episode,
                # paint visually matching flat patches immediately even before TraversabilityNet3D retrains!
                oh_vis = np.zeros((hs, ws), dtype=np.float32)
                if self._online_haz_dino is not None and st.dino_patches is not None:
                    f15 = st.dino_patches.astype(np.float32)
                    fn = f15 / np.maximum(np.linalg.norm(f15, axis=-1, keepdims=True), 1e-6)
                    sim15 = (fn * self._online_haz_dino[None, None, :]).sum(axis=-1)
                    sim_s = sim15[ry[:, None], rx[None, :]]
                    oh_vis = np.where(wk_s & (~wl_s) & (sim_s > 0.72), np.clip((sim_s - 0.72) / 0.18, 0.0, 0.95), 0.0)

                rg_k = rel_g[keep]  # (P, 3)
                d_k = d_xz[keep]
                w_d = (1.0 / (1.0 + 0.15 * d_k)).astype(np.float32)
                p_w = ego_w[None, :] + grav_to_world(st, rg_k)
                ix = np.floor(p_w[:, 0] / self.res).astype(np.int32) - self._ox
                iz = np.floor(p_w[:, 2] / self.res).astype(np.int32) - self._oz
                in_b = (ix >= 0) & (ix < self.size) & (iz >= 0) & (iz < self.size)
                if in_b.any():
                    ix, iz = ix[in_b], iz[in_b]
                    flat = iz * self.size + ix
                    w_d = w_d[in_b]
                    y_w = p_w[in_b, 1]
                    ry_rel = rg_k[in_b, 1]

                    wk_k = wk_s[keep][in_b].astype(np.float32)
                    # Only body-height vertical surfaces (0.32..2.4m above feet) count as blocking barriers!
                    # Low curbs/steps (< 0.32m), high ceilings, arch tops, and treetops stay cleanly passable.
                    wl_k = (wl_s[keep][in_b] & (ry_rel >= 0.32) & (ry_rel <= 2.40)).astype(np.float32)
                    cl_k = cl_s[keep][in_b].astype(np.float32)
                    dr_k = dr_s[keep][in_b].astype(np.float32)
                    th_k = th_s[keep][in_b] * wk_k
                    tb_k = tb_s[keep][in_b]
                    oh_k = oh_vis[keep][in_b]

                    M = self.size * self.size
                    w_sum = np.bincount(flat, weights=w_d, minlength=M).astype(np.float32)
                    upd = w_sum > 1e-4
                    if upd.any():
                        idx_u = np.flatnonzero(upd)
                        ws_u = w_sum[idx_u]
                        alpha = np.clip(0.38 * ws_u / (ws_u + 0.6), 0.08, 0.45)

                        wk_w = np.bincount(flat, weights=w_d * wk_k, minlength=M)[idx_u]
                        wl_f = np.bincount(flat, weights=w_d * wl_k, minlength=M)[idx_u] / ws_u
                        cl_f = np.bincount(flat, weights=w_d * cl_k, minlength=M)[idx_u] / ws_u
                        dr_f = np.bincount(flat, weights=w_d * dr_k, minlength=M)[idx_u] / ws_u
                        th_f = np.bincount(flat, weights=w_d * th_k, minlength=M)[idx_u] / np.maximum(wk_w, 1e-4)
                        tb_f = np.bincount(flat, weights=w_d * tb_k, minlength=M)[idx_u] / ws_u
                        oh_f = np.bincount(flat, weights=w_d * oh_k, minlength=M)[idx_u] / np.maximum(wk_w, 1e-4)

                        uz, ux = np.divmod(idx_u, self.size)
                        self.seen[uz, ux] = np.minimum(1.0, self.seen[uz, ux] + 0.35 * ws_u / (ws_u + 0.5))
                        self.wall_conf[uz, ux] = (1.0 - alpha) * self.wall_conf[uz, ux] + alpha * wl_f
                        self.cliff_conf[uz, ux] = (1.0 - alpha) * self.cliff_conf[uz, ux] + alpha * cl_f
                        self.door_conf[uz, ux] = (1.0 - alpha) * self.door_conf[uz, ux] + alpha * dr_f
                        self.trav_blk[uz, ux] = (1.0 - alpha) * self.trav_blk[uz, ux] + alpha * tb_f

                        # Update walkable elevation & surface hazard only where walkable floor was observed
                        has_wk = wk_w > 1e-3
                        if has_wk.any():
                            u_wk = idx_u[has_wk]
                            wz, wx = np.divmod(u_wk, self.size)
                            y_mean = np.bincount(flat, weights=w_d * wk_k * y_w, minlength=M)[u_wk] / wk_w[has_wk]
                            # First observation initializes ground_y directly; later views blend via EMA
                            first_g = self.ground_w[wz, wx] < 1e-3
                            a_g = np.where(first_g, 1.0, alpha[has_wk])
                            self.ground_y[wz, wx] = (1.0 - a_g) * self.ground_y[wz, wx] + a_g * y_mean
                            self.ground_w[wz, wx] = np.minimum(1.0, self.ground_w[wz, wx] + 0.35)
                            ah = alpha[has_wk]
                            self.trav_haz[wz, wx] = (1.0 - ah) * self.trav_haz[wz, wx] + ah * th_f[has_wk]
                            if (oh_f[has_wk] > 0.05).any():
                                self.online_haz[wz, wx] = np.maximum(self.online_haz[wz, wx], oh_f[has_wk])

        # 2. Online Direct Experience Painting (zero-shot hazard, safe visited ground, & wall/slope contacts)
        in_haz = bool(mod and (mod.get("in_fluid", False) or mod.get("health_alert", False)))
        if in_haz:
            self._stamp_disk(self.online_haz, ex, ez, radius_cells=2, val=0.95, mode="max")
            # Learn/update online visual DINOv3 prototype of the flat surface currently hurting/immersing ego!
            if st.dino_patches is not None and st.walkable_mask.mean() > 0.15:
                wk15 = (
                    F.adaptive_avg_pool2d(
                        torch.from_numpy((st.walkable_mask & (~st.avatar_mask)).astype(np.float32))[None, None],
                        (GRID_H, GRID_W),
                    )[0, 0].numpy()
                    > 0.45
                )
                wk15[:6, :] = False  # lower half around ego
                if wk15.sum() >= 6:
                    f15 = st.dino_patches.astype(np.float32)
                    fn = f15 / np.maximum(np.linalg.norm(f15, axis=-1, keepdims=True), 1e-6)
                    proto = fn[wk15].mean(axis=0)
                    pn = float(np.linalg.norm(proto))
                    if pn > 1e-4:
                        proto /= pn
                        if self._online_haz_dino is None:
                            self._online_haz_dino = proto.astype(np.float32)
                        else:
                            m = 0.88 * self._online_haz_dino + 0.12 * proto
                            self._online_haz_dino = (m / max(float(np.linalg.norm(m)), 1e-6)).astype(np.float32)
        else:
            # Ego is safely standing/walking here on dry ground!
            if st.ego_speed_xz > 0.10 or st.blocked_score < 0.55:
                self._stamp_disk(self.visited, ex, ez, radius_cells=1, val=1.0, mode="max")
                self._stamp_disk(self.seen, ex, ez, radius_cells=1, val=0.8, mode="max")
                self._stamp_disk(self.online_haz, ex, ez, radius_cells=1, val=0.25, mode="mul")
                self._stamp_disk(self.wall_conf, ex, ez, radius_cells=1, val=0.35, mode="mul")
                if self.ground_w[ez, ex] < 1e-3:
                    self.ground_y[ez, ex] = self._ego_y
                    self.ground_w[ez, ex] = 0.5

        if st.blocked_score > 0.72 and prev_pad is not None and not in_haz:
            sv = _stick_vec(int(prev_pad[0]))
            if sv[2] >= 0.45:
                push_g = np.array([sv[0], 0.0, sv[1]], dtype=np.float32)
                push_w = grav_to_world(st, push_g)
                pn = math.hypot(float(push_w[0]), float(push_w[2]))
                if pn > 1e-3:
                    bx = float(ego_w[0]) + 0.75 * float(push_w[0]) / pn
                    bz = float(ego_w[2]) + 0.75 * float(push_w[2]) / pn
                    bix, biz = self._world_to_cell(bx, bz)
                    if 0 <= bix < self.size and 0 <= biz < self.size:
                        self._stamp_disk(self.online_blk, bix, biz, radius_cells=1, val=0.35, mode="add")

        # 3. Temporary moving-actor cost halo so geodesic paths naturally flank/dodge moving threats
        if actors:
            for tr in actors:
                if getattr(tr, "is_moving", False) and getattr(tr, "missed", 99) <= 1:
                    for lead in (0.0, 5.0):
                        pw = tr.predict_world(lead) if lead > 0 else tr.pos_world
                        ax, az = self._world_to_cell(float(pw[0]), float(pw[2]))
                        if 0 <= ax < self.size and 0 <= az < self.size:
                            self._stamp_disk(self.dyn_cost, ax, az, radius_cells=2, val=16.0, mode="max")

        self._geodesic_dirty = True

    def stamp_outcome(self, pos_world: np.ndarray, reason: str):
        """Paint verified causal failure (blocked / slid_back / hazard) directly onto the local 3D map."""
        if not self._initialized:
            return
        ix, iz = self._world_to_cell(float(pos_world[0]), float(pos_world[2]))
        if not (0 <= ix < self.size and 0 <= iz < self.size):
            return
        if reason == "hazard":
            self._stamp_disk(self.online_haz, ix, iz, radius_cells=2, val=0.90, mode="max")
        elif reason in ("blocked", "slid_back"):
            self._stamp_disk(self.online_blk, ix, iz, radius_cells=2, val=0.55, mode="add")
        self._geodesic_dirty = True

    def solve_geodesic(self):
        """Run single-source 8-connected Dijkstra from ego over the 64x64 local 3D map (~0.45 ms CPU)."""
        if not self._geodesic_dirty or not self._initialized:
            return
        base = np.where(self.seen > 0.15, np.where(self.visited > 0.5, 0.85, 1.0), 2.6).astype(np.float32)
        wall_eff = np.clip(self.wall_conf - 0.75 * self.door_conf, 0.0, 1.0)
        wall_halo = np.where((self.visited > 0.5) | (self.door_conf > 0.25), 0.0, maximum_filter(wall_eff, size=3))
        trav_haz_act = np.clip((self.trav_haz - 0.25) / 0.75, 0.0, 1.0)
        trav_blk_act = np.clip((self.trav_blk - 0.45) / 0.55, 0.0, 1.0)
        haz_eff = np.maximum(trav_haz_act, self.online_haz)
        haz_halo = maximum_filter(haz_eff, size=3)
        self._haz_grid_cache = haz_eff
        self._haz_halo_cache = haz_halo
        self._wall_eff_cache = wall_eff
        blk_eff = np.maximum(trav_blk_act, self.online_blk)

        cell_cost = (
            base
            + 48.0 * wall_eff
            + 2.0 * wall_halo
            + 26.0 * self.cliff_conf
            + 56.0 * haz_eff
            + 9.5 * haz_halo
            + 18.0 * blk_eff
            + self.dyn_cost
        ).astype(np.float32)
        # Keep ego's own cell escapable even if currently touching a fence or water
        ex, ez = self._ego_cell
        cell_cost[ez, ex] = min(float(cell_cost[ez, ex]), 2.0)
        self._cell_cost = cell_cost

        cc_flat = cell_cost.ravel()
        u = self._edge_u
        v = self._edge_v

        # Directed 3D elevation step physics: jumpable ledges (+2.5), unclimbable sheer walls (+30), unsafe drops (+22)
        gw = self.ground_w.ravel()
        gy = self.ground_y.ravel()
        both_g = (gw[u] > 0.20) & (gw[v] > 0.20)
        dh = np.where(both_g, gy[v] - gy[u], 0.0)
        step_pen = np.zeros_like(dh)
        step_pen = np.where(dh > self.max_jump_h, 30.0, step_pen)
        step_pen = np.where((dh > 0.35) & (dh <= self.max_jump_h), 2.5, step_pen)
        step_pen = np.where(dh < -self.max_safe_drop, 22.0, step_pen)

        w = (0.5 * (cc_flat[u] + cc_flat[v]) + step_pen) * self._edge_len
        self._graph.data[:] = np.maximum(w, 0.05)

        ego_idx = ez * self.size + ex
        dist, pred = dijkstra(self._graph, directed=True, indices=ego_idx, return_predecessors=True)
        self._dist_map = dist
        self._pred_map = pred
        self._geodesic_dirty = False

    def _los_clear_cells(self, x0: int, z0: int, x1: int, z1: int, cost_thr: float = 8.5) -> bool:
        """Fast Bresenham/linear grid check whether straight segment avoids walls/hazards/cliffs."""
        steps = max(abs(x1 - x0), abs(z1 - z0))
        if steps <= 1:
            return True
        xs = np.round(np.linspace(x0, x1, steps + 1)).astype(np.int32)[1:-1]
        zs = np.round(np.linspace(z0, z1, steps + 1)).astype(np.int32)[1:-1]
        if len(xs) == 0:
            return True
        return bool(float(self._cell_cost[zs, xs].max()) < cost_thr)

    def _reconstruct_cells(self, goal_idx: int) -> list[tuple[int, int]]:
        ex, ez = self._ego_cell
        ego_idx = ez * self.size + ex
        if goal_idx == ego_idx or self._pred_map[goal_idx] < 0:
            return [(ex, ez)]
        path = []
        cur = int(goal_idx)
        for _ in range(256):
            cz, cx = divmod(cur, self.size)
            path.append((cx, cz))
            if cur == ego_idx:
                break
            nxt = int(self._pred_map[cur])
            if nxt < 0:
                break
            cur = nxt
        path.reverse()
        return path

    def query_target(
        self,
        st: SpatialState3D,
        target_world: np.ndarray,
        allow_wall_endpoint: bool = False,
        lookahead_m: float = 3.2,
    ) -> dict:
        """Query geodesic reachability, detour ratio, and immediate unobstructed 3D sub-waypoint."""
        ego_w = st.ego_pos_world.astype(np.float32)
        tw = np.asarray(target_world, dtype=np.float32)
        euclid_xz = math.hypot(float(tw[0] - ego_w[0]), float(tw[2] - ego_w[2]))
        if not self._initialized or euclid_xz < 0.35:
            rel_g = world_to_grav(st, tw - ego_w)
            return dict(
                waypoint_world=tw.copy(),
                waypoint_rel_grav=rel_g,
                geodesic_cost=euclid_xz,
                path_len_m=euclid_xz,
                euclid_m=euclid_xz,
                detour_ratio=1.0,
                los_clear=True,
                path_blocked=False,
                needs_jump=False,
                turn_angle_deg=0.0,
            )

        self.solve_geodesic()
        ex, ez = self._ego_cell

        # Clamp distant target (> 14.5m) onto the boundary of our local 32m x 32m grid along its 3D ray
        max_r = (self.half - 2) * self.res
        if euclid_xz > max_r:
            sc = max_r / euclid_xz
            qx = float(ego_w[0] + (tw[0] - ego_w[0]) * sc)
            qz = float(ego_w[2] + (tw[2] - ego_w[2]) * sc)
        else:
            qx, qz = float(tw[0]), float(tw[2])

        tx, tz = self._world_to_cell(qx, qz)
        tx = int(np.clip(tx, 1, self.size - 2))
        tz = int(np.clip(tz, 1, self.size - 2))

        # For doorways / paintings / objects on walls, snap goal cell to the best walkable approach cell within 1.5m
        goal_x, goal_z = tx, tz
        if allow_wall_endpoint or self._cell_cost[tz, tx] > 12.0:
            best_d = float(self._dist_map[tz * self.size + tx])
            rad = 3 if allow_wall_endpoint else 2
            for dz in range(-rad, rad + 1):
                for dx in range(-rad, rad + 1):
                    nx, nz = tx + dx, tz + dz
                    if 0 <= nx < self.size and 0 <= nz < self.size:
                        dc = float(self._dist_map[nz * self.size + nx])
                        if dc < best_d - 0.5:
                            best_d = dc
                            goal_x, goal_z = nx, nz

        goal_idx = goal_z * self.size + goal_x
        g_cost = float(self._dist_map[goal_idx])
        cells = self._reconstruct_cells(goal_idx)
        if len(cells) <= 1 or not np.isfinite(g_cost):
            rel_g = world_to_grav(st, tw - ego_w)
            return dict(
                waypoint_world=tw.copy(),
                waypoint_rel_grav=rel_g,
                geodesic_cost=99.0,
                path_len_m=euclid_xz,
                euclid_m=euclid_xz,
                detour_ratio=3.0,
                los_clear=False,
                path_blocked=True,
                needs_jump=False,
                turn_angle_deg=0.0,
            )

        # Compute true metric path length and check if path interior stays clear of walls/hazards
        path_len = 0.0
        max_interior_cost = 0.0
        for k in range(1, len(cells)):
            c0, c1 = cells[k - 1], cells[k]
            path_len += math.hypot(c1[0] - c0[0], c1[1] - c0[1]) * self.res
            if k < len(cells) - 1:
                max_interior_cost = max(max_interior_cost, float(self._cell_cost[c1[1], c1[0]]))

        local_euclid = math.hypot(goal_x - ex, goal_z - ez) * self.res
        detour_ratio = float(np.clip(path_len / max(local_euclid, 0.5), 1.0, 5.0))
        los_clear = self._los_clear_cells(ex, ez, goal_x, goal_z, cost_thr=14.0)
        # Path is considered blocked if even the best geodesic detour must cross a barrier/hazard (> 18 cost/cell)
        path_blocked = bool(max_interior_cost > 18.0 or g_cost > max(local_euclid * 5.0, 20.0))

        # Extract immediate unobstructed 2.5-3.5m sub-waypoint along geodesic path!
        # Walk along cells while within lookahead_m AND line-of-sight from ego stays completely clear.
        wp_idx = min(len(cells) - 1, 2)
        acc_d = 0.0
        needs_jump = False
        for k in range(1, len(cells)):
            c_prev, c_cur = cells[k - 1], cells[k]
            acc_d += math.hypot(c_cur[0] - c_prev[0], c_cur[1] - c_prev[1]) * self.res
            if (
                acc_d <= 2.2
                and self.ground_w[c_prev[1], c_prev[0]] > 0.2
                and self.ground_w[c_cur[1], c_cur[0]] > 0.2
                and self.wall_conf[c_cur[1], c_cur[0]] < 0.25
                and self.cliff_conf[c_cur[1], c_cur[0]] < 0.20
                and max(self.trav_haz[c_cur[1], c_cur[0]], self.online_haz[c_cur[1], c_cur[0]]) < 0.25
            ):
                # Also verify no water/cliff hazard immediately beyond the step (prevents vaulting safety railings!)
                z0, z1 = max(0, c_cur[1] - 2), min(self.size, c_cur[1] + 3)
                x0, x1 = max(0, c_cur[0] - 2), min(self.size, c_cur[0] + 3)
                near_bad = float(
                    max(
                        self.cliff_conf[z0:z1, x0:x1].max(),
                        self.online_haz[z0:z1, x0:x1].max(),
                        self.trav_haz[z0:z1, x0:x1].max(),
                    )
                )
                dh = float(self.ground_y[c_cur[1], c_cur[0]] - self.ground_y[c_prev[1], c_prev[0]])
                if 0.35 < dh <= self.max_jump_h and near_bad < 0.35:
                    needs_jump = True
            if k >= 2 and not self._los_clear_cells(ex, ez, c_cur[0], c_cur[1], cost_thr=13.5):
                wp_idx = max(1, k - 1)
                break
            wp_idx = k
            if acc_d >= lookahead_m:
                break

        # If target is close and line-of-sight is completely clear, steer to exact sub-cell target_world!
        if los_clear and euclid_xz <= lookahead_m + 0.5 and not path_blocked:
            wp_w = tw.copy()
        else:
            wx_c, wz_c = cells[wp_idx]
            wx_w, wz_w = self._cell_to_world_xz(wx_c, wz_c)
            if self.ground_w[wz_c, wx_c] > 0.2:
                wy_w = float(self.ground_y[wz_c, wx_c])
            else:
                frac = min(1.0, acc_d / max(euclid_xz, 0.5))
                wy_w = float(ego_w[1] + frac * (tw[1] - ego_w[1]))
            wp_w = np.array([wx_w, wy_w, wz_w], dtype=np.float32)

        wp_rel = world_to_grav(st, wp_w - ego_w)
        # Signed bearing angle in current camera gravity frame (0 = straight ahead, +-180 = behind camera)
        wp_d = math.hypot(float(wp_rel[0]), float(wp_rel[2]))
        turn_deg = math.degrees(math.atan2(float(wp_rel[0]), float(wp_rel[2]))) if wp_d > 0.2 else 0.0

        return dict(
            waypoint_world=wp_w,
            waypoint_rel_grav=wp_rel,
            geodesic_cost=round(g_cost, 2),
            path_len_m=round(path_len, 2),
            euclid_m=round(euclid_xz, 2),
            detour_ratio=round(detour_ratio, 2),
            los_clear=los_clear,
            path_blocked=path_blocked,
            needs_jump=needs_jump,
            turn_angle_deg=round(turn_deg, 1),
        )

    def extract_reachable_frontiers(self, st: SpatialState3D, max_frontiers: int = 2) -> list[dict]:
        """Find highest-value unvisited, dry, low-cost reachable 3D frontiers (including out-of-FOV memory!)."""
        if not self._initialized:
            return []
        self.solve_geodesic()
        ego_w = st.ego_pos_world.astype(np.float32)
        ex, ez = self._ego_cell
        n = self.size
        dist2d = self._dist_map.reshape(n, n)

        wall_eff = np.clip(self.wall_conf - 0.75 * self.door_conf, 0.0, 1.0)
        haz_eff = np.maximum(self.trav_haz, self.online_haz)
        blk_eff = np.maximum(self.trav_blk, self.online_blk)
        unseen_nbr = maximum_filter((self.seen < 0.15).astype(np.float32), size=3) > 0.5

        zz, xx = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        euclid = np.hypot(xx - ex, zz - ez) * self.res

        # Candidate reachable dry walkable frontier cells
        cand_m = (
            (self.seen > 0.30)
            & (self.ground_w > 0.20)
            & (self.visited < 0.20)
            & (wall_eff < 0.22)
            & (haz_eff < 0.22)
            & (self.cliff_conf < 0.25)
            & (blk_eff < 0.35)
            & (euclid >= 3.2)
            & (euclid <= 14.0)
            & np.isfinite(dist2d)
            & (dist2d < 26.0)
        )
        if not cand_m.any():
            return []

        # Score favors genuine unseen-space boundary, distance from visited cells, and reasonable geodesic cost
        vis_blur = maximum_filter((self.visited > 0.5).astype(np.float32), size=7)
        score = (
            (1.5 * unseen_nbr.astype(np.float32))
            + (1.2 * (1.0 - vis_blur))
            + 0.35 * np.clip(self.ground_y - self._ego_y, -0.5, 1.5)
            + 0.12 * euclid
            - 0.08 * dist2d.astype(np.float32)
            - 2.0 * haz_eff
        )
        score = np.where(cand_m, score, -1e9)
        feet = st.ego_feet_grav if st.ego_feet_grav is not None else np.zeros(3, dtype=np.float32)

        out = []
        for _ in range(max_frontiers):
            flat_best = int(np.argmax(score))
            best_sc = float(score.ravel()[flat_best])
            if best_sc < -1e6:
                break
            fz, fx = divmod(flat_best, n)
            wx, wz = self._cell_to_world_xz(fx, fz)
            wy = float(self.ground_y[fz, fx])
            tw = np.array([wx, wy, wz], dtype=np.float32)
            rel_g = world_to_grav(st, tw - ego_w)
            u, v, zc = project_grav_to_uv(st, feet + rel_g)
            in_view = bool(zc > 0.5 and 0.04 <= u <= 0.96 and 0.14 <= v <= 0.88)
            out.append(
                dict(
                    target_world=tw,
                    rel_grav=rel_g,
                    uv=np.array([np.clip(u, 0.06, 0.94), np.clip(v, 0.18, 0.86)], dtype=np.float32)
                    if in_view
                    else np.array([0.12 if rel_g[0] < 0 else 0.88, 0.72], dtype=np.float32),
                    in_view=in_view,
                    dist_m=float(euclid[fz, fx]),
                    geodesic_cost=float(dist2d[fz, fx]),
                    score=best_sc,
                )
            )
            # NMS 4.0 m radius (8 cells)
            score[max(0, fz - 8) : min(n, fz + 9), max(0, fx - 8) : min(n, fx + 9)] = -1e9
        return out

    def nearest_dry_shore(self, st: SpatialState3D) -> np.ndarray | None:
        """When in fluid/hazard, find the closest remembered/visible climbable dry shore (never sheer walls!)."""
        if not self._initialized:
            return None
        n = self.size
        ex, ez = self._ego_cell
        wall_eff = np.clip(self.wall_conf - 0.75 * self.door_conf, 0.0, 1.0)
        wall_halo = maximum_filter(wall_eff, size=3)
        haz_eff = np.maximum(np.clip((self.trav_haz - 0.25) / 0.75, 0.0, 1.0), self.online_haz)

        dry_m = (
            (self.seen > 0.25)
            & (self.ground_w > 0.15)
            & (wall_eff < 0.18)
            & (wall_halo < 0.28)
            & (haz_eff < 0.20)
            & ((self.ground_y - self._ego_y) <= 1.25)
        )
        if not dry_m.any():
            dry_m = (
                (self.seen > 0.25)
                & (self.ground_w > 0.15)
                & (wall_eff < 0.22)
                & (wall_halo < 0.40)
                & (haz_eff < 0.22)
                & ((self.ground_y - self._ego_y) <= 1.55)
            )
        if not dry_m.any():
            # Fallback: any previously visited dry cell even if slightly higher
            dry_m = (self.visited > 0.5) & (wall_eff < 0.30) & (haz_eff < 0.30)
        if not dry_m.any():
            return None

        zz, xx = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        euclid = np.hypot(xx - ex, zz - ez) * self.res
        # Strongly prefer nearby, previously-visited, wall-free sloped shores!
        cost = euclid + 3.0 * wall_halo + 4.0 * haz_eff - 1.2 * (self.visited > 0.5).astype(np.float32)
        cost = np.where(dry_m & (euclid >= 1.0), cost, 1e9)
        flat = int(np.argmin(cost))
        if float(cost.ravel()[flat]) >= 1e8:
            return None
        sz, sx = divmod(flat, n)
        wx, wz = self._cell_to_world_xz(sx, sz)
        # Push target 1.5m past the shoreline lip onto dry land so agent doesn't stop on the wet edge!
        ego_w = st.ego_pos_world.astype(np.float32)
        dx_s, dz_s = wx - float(ego_w[0]), wz - float(ego_w[2])
        dn = math.hypot(dx_s, dz_s)
        if dn > 0.25:
            wx += 1.5 * dx_s / dn
            wz += 1.5 * dz_s / dn
        wy = float(max(self.ground_y[sz, sx], self._ego_y + 0.6))
        return np.array([wx, wy, wz], dtype=np.float32)

    def inland_away_from_hazard(self, st: SpatialState3D) -> np.ndarray | None:
        """Compute a 4m dry inland point moving AWAY from nearby observed hazards right after fluid exit."""
        if not self._initialized:
            return None
        n = self.size
        ex, ez = self._ego_cell
        haz_eff = np.maximum(np.clip((self.trav_haz - 0.25) / 0.75, 0.0, 1.0), self.online_haz)
        wall_eff = np.clip(self.wall_conf - 0.75 * self.door_conf, 0.0, 1.0)
        zz, xx = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        euclid = np.hypot(xx - ex, zz - ez) * self.res
        hm = (haz_eff > 0.40) & (euclid <= 6.5)
        if not hm.any():
            return None
        hx = float(np.mean((xx[hm] - ex) * self.res))
        hz = float(np.mean((zz[hm] - ez) * self.res))
        hn = math.hypot(hx, hz)
        if hn < 0.2:
            return None
        # Desired inland escape direction = directly opposite hazard centroid
        ux, uz = -hx / hn, -hz / hn
        # Score dry low-wall cells 3..6m away aligned with inland direction
        dry = (self.seen > 0.20) & (wall_eff < 0.25) & (haz_eff < 0.20) & (euclid >= 2.5) & (euclid <= 7.0)
        if not dry.any():
            ego_w = st.ego_pos_world.astype(np.float32)
            return np.array([float(ego_w[0]) + 4.0 * ux, self._ego_y, float(ego_w[2]) + 4.0 * uz], dtype=np.float32)
        vx = (xx - ex) * self.res
        vz = (zz - ez) * self.res
        align = (vx * ux + vz * uz) / np.maximum(euclid, 0.5)
        sc = np.where(dry, align - 0.15 * np.abs(euclid - 4.2), -1e9)
        flat = int(np.argmax(sc))
        if float(sc.ravel()[flat]) < -1e6:
            return None
        iz, ix = divmod(flat, n)
        wx, wz = self._cell_to_world_xz(ix, iz)
        wy = float(self.ground_y[iz, ix]) if self.ground_w[iz, ix] > 0.2 else self._ego_y
        return np.array([wx, wy, wz], dtype=np.float32)

    def score_trajectories(
        self,
        st: SpatialState3D,
        cum_dpos_grav: np.ndarray,
        include_haz: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized evaluation of (M, H, 3) imagined 3D trajectories against persistent LocalSpatialMap3D (< 0.1 ms).

        Returns (haz_cost[M], wall_cost[M], cliff_cost[M]) float32 arrays fusing Day-0 geometry,
        TraversabilityNet3D, online hazard/contact memory, and moving-actor halos.
        """
        M = int(cum_dpos_grav.shape[0])
        zeros = np.zeros(M, dtype=np.float32)
        if not self._initialized or st.is_fade:
            return zeros, zeros.copy(), zeros.copy()

        ego_w = st.ego_pos_world.astype(np.float32)
        M_g2w = (st.cam_R_world.astype(np.float64).T @ st.R_level.astype(np.float64).T).astype(np.float32)
        p_w = ego_w[None, None, :] + np.einsum("mhi,ji->mhj", cum_dpos_grav.astype(np.float32), M_g2w)

        ix = np.floor(p_w[..., 0] / self.res).astype(np.int32) - self._ox
        iz = np.floor(p_w[..., 2] / self.res).astype(np.int32) - self._oz
        in_b = (ix >= 0) & (ix < self.size) & (iz >= 0) & (iz < self.size)
        ix_c = np.clip(ix, 0, self.size - 1)
        iz_c = np.clip(iz, 0, self.size - 1)

        if self._geodesic_dirty:
            self._wall_eff_cache = np.clip(self.wall_conf - 0.75 * self.door_conf, 0.0, 1.0)
            trav_h = np.clip((self.trav_haz - 0.25) / 0.75, 0.0, 1.0)
            self._haz_grid_cache = np.maximum(trav_h, self.online_haz)
            self._haz_halo_cache = maximum_filter(self._haz_grid_cache, size=3)

        seen_m = in_b & (self.seen[iz_c, ix_c] > 0.15)
        wall_t = np.where(
            seen_m, np.maximum(self._wall_eff_cache[iz_c, ix_c], 0.65 * self.online_blk[iz_c, ix_c]), 0.0
        )
        dyn_t = np.where(in_b, np.clip(self.dyn_cost[iz_c, ix_c] / 16.0, 0.0, 1.0), 0.0)
        wall_tot = np.maximum(wall_t, dyn_t)

        if include_haz:
            haz_t = np.where(
                seen_m, np.maximum(self._haz_grid_cache[iz_c, ix_c], 0.35 * self._haz_halo_cache[iz_c, ix_c]), 0.0
            )
            haz_cost = (0.55 * haz_t.max(axis=1) + 0.45 * haz_t.mean(axis=1)).astype(np.float32)
        else:
            haz_cost = zeros

        drop_m = (
            seen_m
            & (self.ground_w[iz_c, ix_c] > 0.25)
            & ((self.ground_y[iz_c, ix_c] - self._ego_y) < -self.max_safe_drop)
        )
        cliff_t = np.where(seen_m, np.maximum(self.cliff_conf[iz_c, ix_c], drop_m.astype(np.float32) * 0.85), 0.0)

        wall_cost = (0.50 * wall_tot.max(axis=1) + 0.50 * wall_tot.mean(axis=1)).astype(np.float32)
        cliff_cost = (0.55 * cliff_t.max(axis=1) + 0.45 * cliff_t.mean(axis=1)).astype(np.float32)
        return haz_cost, wall_cost, cliff_cost

    def is_visited_world(self, pos_world: np.ndarray) -> bool:
        if not self._initialized:
            return False
        ix, iz = self._world_to_cell(float(pos_world[0]), float(pos_world[2]))
        if 0 <= ix < self.size and 0 <= iz < self.size:
            return bool(self.visited[iz, ix] > 0.5)
        return False

    def debug_rgb(self, path_cells: list[tuple[int, int]] | None = None) -> np.ndarray:
        """Render 64x64 top-down RGB visualization (green=walk, red=wall, blue=haz, cyan=visited, yellow=path)."""
        n = self.size
        img = np.full((n, n, 3), 24, dtype=np.uint8)
        seen_m = self.seen > 0.15
        img[seen_m] = (55, 115, 55)
        vis_m = self.visited > 0.5
        img[vis_m] = (60, 170, 170)
        haz_m = np.maximum(self.trav_haz, self.online_haz) > 0.40
        img[haz_m] = (45, 95, 225)
        blk_m = np.maximum(self.trav_blk, self.online_blk) > 0.45
        img[blk_m] = (205, 130, 40)
        wall_m = np.clip(self.wall_conf - 0.75 * self.door_conf, 0.0, 1.0) > 0.35
        img[wall_m] = (205, 55, 55)
        door_m = self.door_conf > 0.35
        img[door_m] = (50, 235, 110)
        if path_cells:
            for cx, cz in path_cells:
                if 0 <= cx < n and 0 <= cz < n:
                    img[cz, cx] = (255, 245, 70)
        ex, ez = self._ego_cell
        img[max(0, ez - 1) : min(n, ez + 2), max(0, ex - 1) : min(n, ex + 2)] = (255, 255, 255)
        return img
