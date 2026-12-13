import numpy as np
import torch
import torch.nn.functional as F

from couch.brain.tri_eye import GRID_H, GRID_W, TriEye

N_PATCH = GRID_H * GRID_W


def _grid_uv(device: torch.device) -> torch.Tensor:
    ys = (torch.arange(GRID_H, device=device, dtype=torch.float32) + 0.5) / GRID_H
    xs = (torch.arange(GRID_W, device=device, dtype=torch.float32) + 0.5) / GRID_W
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([gx, gy], dim=-1).view(N_PATCH, 2)


@torch.no_grad()
def locate_avatar_depth(depth_hi: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-pixel 3P avatar feet & torso locator from Depth-Anything-V2 horizontal protrusion.
    Returns (u_feet, v_feet, conf, av_mask_15x20) — zero telemetry, zero game-specific color priors.
    """
    dev = depth_hi.device
    d = F.interpolate(depth_hi[:, None].float(), (30, 40), mode="bilinear", align_corners=False)[:, 0]
    med = d.flatten(1).median(dim=-1).values[:, None, None]
    std = d.flatten(1).std(dim=-1).clamp_min(1e-3)[:, None, None]
    dn = (d - med) / std

    B, H, W = dn.shape
    d_pad = F.pad(dn, (6, 6, 0, 0), mode="replicate")
    prom = torch.minimum(dn - d_pad[:, :, :-12], dn - d_pad[:, :, 12:]).clamp_min(0.0)

    ys = (torch.arange(H, device=dev, dtype=torch.float32) + 0.5) / H
    xs = (torch.arange(W, device=dev, dtype=torch.float32) + 0.5) / W
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    mask = (gy >= 0.28) & (gy <= 0.78) & (gx >= 0.14) & (gx <= 0.86)
    prior = torch.exp(-0.5 * ((gx - 0.50) / 0.26).pow(2) - 0.5 * ((gy - 0.56) / 0.20).pow(2))
    score = F.avg_pool2d(prom[:, None], kernel_size=(5, 3), stride=1, padding=(2, 1))[:, 0] * prior[None]
    score = score.masked_fill(~mask[None], 0.0)

    flat_idx = score.flatten(1).argmax(dim=-1)
    peak_r = flat_idx // W
    peak_c = flat_idx % W
    conf = score.flatten(1).amax(dim=-1)

    u_out = torch.full((B,), 0.50, device=dev, dtype=torch.float32)
    v_out = torch.full((B,), 0.68, device=dev, dtype=torch.float32)
    for b in range(B):
        if float(conf[b]) < 0.08:
            continue
        c0, r0 = int(peak_c[b]), int(peak_r[b])
        c_lo, c_hi = max(0, c0 - 2), min(W, c0 + 3)
        r_lo, r_hi = max(0, r0 - 2), min(H, r0 + 3)
        patch = prom[b, r_lo:r_hi, c_lo:c_hi]
        ps = float(patch.sum())
        u_out[b] = float((patch * xs[None, c_lo:c_hi]).sum() / ps) if ps > 1e-4 else float(xs[c0])
        col_prom = prom[b, :, max(0, c0 - 1):min(W, c0 + 2)].amax(dim=-1)
        thr = 0.25 * float(col_prom[max(0, r0 - 2):min(H, r0 + 3)].max())
        r_bot = r0
        while r_bot + 1 < min(H - 1, r0 + 9) and float(col_prom[r_bot + 1]) >= thr:
            r_bot += 1
        v_out[b] = float((r_bot + 0.5) / H)

    uv15 = _grid_uv(dev).view(1, GRID_H, GRID_W, 2)
    av_mask = ((uv15[..., 0] - u_out[:, None, None]).abs() < 0.095) & (uv15[..., 1] > v_out[:, None, None] - 0.26) & (
        uv15[..., 1] < v_out[:, None, None] + 0.05
    )
    return u_out, v_out, conf, av_mask


@torch.no_grad()
def step_correspondence(
    pa: torch.Tensor,
    pb: torch.Tensor,
    da: torch.Tensor,
    db: torch.Tensor,
    av_a: torch.Tensor,
    av_b: torch.Tensor,
    sim_thr: float = 0.45,
) -> dict[str, torch.Tensor]:
    """Pure-pixel sub-cell DINOv3 mutual-nearest-neighbor correspondence between adjacent frames.
    pa, pb: (B, 300, C) mean-centered L2-normalized DINOv3 patches.
    da, db: (B, 300) normalized depth. av_a, av_b: (B, 300) bool avatar masks.
    Returns per-body scene camera shift (dx_cam, dy_cam), background flow, and MNN arrays for point hopping.
    """
    B, N, _ = pa.shape
    dev = pa.device
    uv = _grid_uv(dev)  # (300, 2)
    rows = torch.arange(N, device=dev) // GRID_W
    not_hud = (rows >= 2) & (rows <= 13)

    sim = torch.bmm(pa, pb.transpose(1, 2))  # (B, 300, 300)
    val_f, fwd_i = sim.max(dim=-1)
    bwd_i = sim.argmax(dim=-2)
    ar = torch.arange(N, device=dev)[None].expand(B, -1)
    ret_i = bwd_i.gather(1, fwd_i)
    cyc_ok = ((ret_i // GRID_W - ar // GRID_W).abs() <= 1) & ((ret_i % GRID_W - ar % GRID_W).abs() <= 1)

    not_av_a = ~av_a
    not_av_b = ~av_b.gather(1, fwd_i)
    ok = cyc_ok & (val_f > sim_thr) & not_hud[None] & not_av_a & not_av_b & not_hud[fwd_i]

    # Sub-cell refinement of uv_b around fwd_i (vectorized across B & N!)
    peak_uv = uv[fwd_i]  # (B, 300, 2)
    d2 = ((uv[None, None, :, 0] - peak_uv[:, :, 0:1]) * GRID_W).pow(2) + (
        (uv[None, None, :, 1] - peak_uv[:, :, 1:2]) * GRID_H
    ).pow(2)
    loc_s = sim.masked_fill(d2 > 2.25, -1e9)
    prob = F.softmax(loc_s / 0.05, dim=-1)  # (B, 300, 300)
    uv_b = torch.bmm(prob, uv[None].expand(B, -1, -1))  # (B, 300, 2)
    d_b = torch.bmm(prob, db.unsqueeze(-1)).squeeze(-1)  # (B, 300)
    duv = uv_b - uv[None]  # (B, 300, 2)

    # Global camera shift from far/upper-mid background MNNs (d <= median depth, rows 2..9)
    far_bg = ok & (rows[None] <= 9) & (da <= 0.25)
    cam_du = torch.zeros(B, device=dev)
    cam_dv = torch.zeros(B, device=dev)
    bg_mot = torch.zeros(B, device=dev)
    for b in range(B):
        m = far_bg[b] if int(far_bg[b].sum()) >= 5 else ok[b]
        if int(m.sum()) >= 4:
            cam_du[b] = duv[b, m, 0].median()
            cam_dv[b] = duv[b, m, 1].median()
            bg_mot[b] = duv[b, m].norm(dim=-1).median()

    return {
        "ok": ok,
        "uv_a": uv[None].expand(B, -1, -1),
        "uv_b": uv_b,
        "da": da,
        "db": d_b,
        "w": (val_f - sim_thr).clamp_min(0.05) * ok.float(),
        "cam_du": cam_du,
        "cam_dv": cam_dv,
        "bg_mot": bg_mot,
    }


@torch.no_grad()
def hop_points(
    corr: dict[str, torch.Tensor],
    u: torch.Tensor,
    v: torch.Tensor,
    d_val: torch.Tensor,
    reverse: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Advance (u, v, d_val) one tick forward (or backward) via depth-aware local weighted affine MNNs.
    u, v, d_val: (B,). Returns (u_next, v_next, d_next, ok_mask).
    """
    B = u.shape[0]
    dev = u.device
    src_uv = corr["uv_b"] if reverse else corr["uv_a"]
    dst_uv = corr["uv_a"] if reverse else corr["uv_b"]
    src_d = corr["db"] if reverse else corr["da"]
    dst_d = corr["da"] if reverse else corr["db"]
    w_all = corr["w"]
    ok_all = corr["ok"]

    u_out = u.clone()
    v_out = v.clone()
    d_out = d_val.clone()
    ok_out = torch.zeros(B, device=dev, dtype=torch.bool)
    reg = torch.diag(torch.tensor([1e-5, 0.03, 0.03], device=dev))

    for b in range(B):
        m = ok_all[b]
        if int(m.sum()) < 4:
            sgn = -1.0 if reverse else 1.0
            u_out[b] = u[b] + sgn * corr["cam_du"][b]
            v_out[b] = v[b] + sgn * corr["cam_dv"][b]
            continue
        su, du_pts = src_uv[b, m], dst_uv[b, m]
        sd, dd_pts = src_d[b, m], dst_d[b, m]
        wb = w_all[b, m]
        d2_uv = (su[:, 0] - u[b]).pow(2) + (su[:, 1] - v[b]).pow(2)
        d2_dp = (sd - d_val[b]).pow(2)
        kw = wb * torch.exp(-d2_uv / (2 * 0.25 * 0.25) - d2_dp / (2 * 0.65 * 0.65))
        if float(kw.sum()) < 1e-3:
            kw = wb * torch.exp(-d2_uv / (2 * 0.35 * 0.35))
        if float(kw.sum()) < 1e-4:
            sgn = -1.0 if reverse else 1.0
            u_out[b] = u[b] + sgn * corr["cam_du"][b]
            v_out[b] = v[b] + sgn * corr["cam_dv"][b]
            continue
        X = torch.stack([torch.ones_like(su[:, 0]), su[:, 0] - u[b], su[:, 1] - v[b]], dim=-1)
        XtWX = (X * kw[:, None]).T @ X + reg
        beta = torch.linalg.solve(XtWX, (X * kw[:, None]).T @ (du_pts - su))
        kw_n = kw / kw.sum()
        u_out[b] = u[b] + beta[0, 0]
        v_out[b] = v[b] + beta[0, 1]
        d_out[b] = d_val[b] + (kw_n * (dd_pts - sd)).sum()
        ok_out[b] = True
    return u_out, v_out, d_out, ok_out


@torch.no_grad()
def sample_pixel_targets(
    depth_raw: torch.Tensor,
    depth_hi: torch.Tensor,
    kind: str,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-pixel target sampler for 'goto' (ground/obstacle), 'ledge' (elevated), and 'orbit' (foreground object).
    Zero telemetry. Returns (uv: (B, 2) float32, valid: (B,) bool).
    """
    u_av, v_av, _, av_mask = locate_avatar_depth(depth_hi)
    d_raw = depth_raw.float().cpu().numpy()  # (B, 15, 20) higher = closer
    av_np = av_mask.cpu().numpy()
    u_av_np, v_av_np = u_av.cpu().numpy(), v_av.cpu().numpy()

    B, H, W = d_raw.shape
    ys = (np.arange(H) + 0.5) / H
    xs = (np.arange(W) + 0.5) / W
    gy, gx = np.meshgrid(ys, xs, indexing="ij")
    out_uv = np.zeros((B, 2), dtype=np.float32)
    valid = np.ones(B, dtype=bool)

    for b in range(B):
        dr = d_raw[b]
        med = float(np.median(dr[2:14]))
        std = max(float(np.std(dr[2:14])), 1e-3)
        dn = (dr - med) / std
        not_av = ~av_np[b]
        # Exclude a slightly wider safety margin around avatar so target isn't on avatar's shoulder
        far_av = np.hypot(gx - u_av_np[b], gy - (v_av_np[b] - 0.08)) > 0.14
        base = not_av & far_av & (gx >= 0.10) & (gx <= 0.90)

        if kind == "goto":
            d_lo, d_hi = np.percentile(dr[2:14], [32, 86])
            m = base & (gy >= 0.30) & (gy <= 0.72) & (dr >= d_lo) & (dr <= d_hi)
            cands = np.argwhere(m)
            if len(cands):
                r, c = cands[int(rng.integers(len(cands)))]
                out_uv[b] = (xs[c], ys[r])
            else:
                out_uv[b] = (float(rng.uniform(0.18, 0.82)), float(rng.uniform(0.36, 0.56)))
                valid[b] = False
        elif kind == "ledge":
            # Elevated visible surface: distinctly ABOVE avatar's feet (v <= v_av - 0.16), mid-close depth (not sky/far castle)
            d_lo, d_hi = np.percentile(dr[2:14], [40, 92])
            v_hi = min(0.50, float(v_av_np[b]) - 0.15)
            m = base & (gy >= 0.18) & (gy <= v_hi) & (dr >= d_lo) & (dr <= d_hi)
            cands = np.argwhere(m)
            if len(cands):
                # Prefer closer elevated surfaces (reachable hills/ledges/steps) over distant walls
                ds = np.array([dr[r, c] for r, c in cands])
                top = np.argsort(ds)[-max(1, len(ds) // 2):]
                r, c = cands[int(rng.choice(top))]
                out_uv[b] = (xs[c], ys[r])
            else:
                out_uv[b] = (float(rng.uniform(0.20, 0.80)), float(rng.uniform(0.24, 0.42)))
                valid[b] = False
        elif kind == "orbit":
            # Non-avatar foreground protruding object (tree, sign, pillar, post, enemy)
            prom = np.zeros((H, W), dtype=np.float32)
            for r in range(3, 12):
                for c in range(2, W - 2):
                    if not base[r, c]:
                        continue
                    l_bg = dn[r, max(0, c - 3):max(1, c - 1)].min()
                    r_bg = dn[r, min(W - 1, c + 2):min(W, c + 4)].min()
                    prom[r, c] = min(dn[r, c] - l_bg, dn[r, c] - r_bg)
            idx = np.unravel_index(int(np.argmax(prom)), prom.shape)
            if prom[idx] > 0.18:
                out_uv[b] = (xs[idx[1]], ys[idx[0]])
            else:
                # Fallback to closest mid-field vertical edge/landmark
                d_lo, d_hi = np.percentile(dr[3:12], [45, 85])
                m = base & (gy >= 0.28) & (gy <= 0.65) & (dr >= d_lo) & (dr <= d_hi)
                cands = np.argwhere(m)
                if len(cands):
                    r, c = cands[int(rng.integers(len(cands)))]
                    out_uv[b] = (xs[c], ys[r])
                else:
                    out_uv[b] = (0.35 if rng.random() < 0.5 else 0.65, 0.48)
                valid[b] = False
        else:
            raise ValueError(f"unknown target kind: {kind}")
    return out_uv, valid


class MotorEye:
    """Fast real-time streaming perception for Subproblem A (<4 ms B=1, H1/H2 strict).
    Wraps frozen TriEye (DINOv3-B/16 + Depth-Anything-V2-Small) + running DINO mean-centering +
    depth avatar locator + sub-cell DINOv3 MNN correspondence + pure-pixel stall/parallax cues.
    """

    def __init__(self, device: str = "cuda:0", batch_size: int = 1, use_cudagraph: bool = True):
        self.device = torch.device(device)
        self.eye = TriEye(device=device, batch_size=batch_size, use_vjepa=False, use_cudagraph=use_cudagraph)
        self.dino_mean: torch.Tensor | None = None
        self.mean_count = 0
        self.reset(batch_size)

    def set_dino_mean(self, mean: torch.Tensor):
        self.dino_mean = mean.to(self.device, dtype=torch.float32).view(1, 1, -1)
        self.mean_count = 10000

    def reset(self, n: int | None = None):
        self.eye.reset(n)
        self.prev_pn: torch.Tensor | None = None
        self.prev_dn: torch.Tensor | None = None
        self.prev_av: torch.Tensor | None = None

    @torch.no_grad()
    def step(self, frames: np.ndarray, first: np.ndarray | None = None, update_mean: bool = False) -> dict:
        b = len(frames)
        first_np = np.zeros(b, dtype=bool) if first is None else np.asarray(first, dtype=bool)
        first_t = torch.as_tensor(first_np, device=self.device, dtype=torch.bool)

        o = self.eye.step(frames, first=first_np)
        p_f = o["p"].float()  # (B, 300, 768)
        if self.dino_mean is None:
            self.dino_mean = p_f.mean(dim=(0, 1), keepdim=True)
            self.mean_count = b
        elif update_mean:
            batch_m = p_f.mean(dim=(0, 1), keepdim=True)
            alpha = min(0.05, b / max(self.mean_count + b, 1))
            self.dino_mean = (1.0 - alpha) * self.dino_mean + alpha * batch_m
            self.mean_count += b

        pn = F.normalize(p_f - self.dino_mean, dim=-1)  # (B, 300, 768)
        dn = o["depth_map"][:, 0].float().flatten(1)  # (B, 300)
        u_av, v_av, av_conf, av_mask_2d = locate_avatar_depth(o["depth_hi"])
        av_mask = av_mask_2d.flatten(1)  # (B, 300)

        if self.prev_pn is None or self.prev_pn.shape[0] != b:
            self.prev_pn = pn.clone()
            self.prev_dn = dn.clone()
            self.prev_av = av_mask.clone()
            corr = None
            cam_du = torch.zeros(b, device=self.device)
            cam_dv = torch.zeros(b, device=self.device)
            bg_mot = torch.zeros(b, device=self.device)
        else:
            prev_pn = torch.where(first_t[:, None, None], pn, self.prev_pn)
            prev_dn = torch.where(first_t[:, None], dn, self.prev_dn)
            prev_av = torch.where(first_t[:, None], av_mask, self.prev_av)
            corr = step_correspondence(prev_pn, pn, prev_dn, dn, prev_av, av_mask)
            cam_du = torch.where(first_t, torch.zeros_like(corr["cam_du"]), corr["cam_du"])
            cam_dv = torch.where(first_t, torch.zeros_like(corr["cam_dv"]), corr["cam_dv"])
            bg_mot = torch.where(first_t, torch.zeros_like(corr["bg_mot"]), corr["bg_mot"])
            self.prev_pn = pn.clone()
            self.prev_dn = dn.clone()
            self.prev_av = av_mask.clone()

        o["pn"] = pn
        o["u_av"] = u_av
        o["v_av"] = v_av
        o["av_conf"] = av_conf
        o["av_mask"] = av_mask
        o["corr"] = corr
        o["cam_du"] = cam_du
        o["cam_dv"] = cam_dv
        o["bg_mot"] = bg_mot
        return o
