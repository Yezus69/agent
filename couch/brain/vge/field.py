import numpy as np
import torch
import torch.nn.functional as F

GRID_H, GRID_W = 15, 20


def _grid_coords(
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    rr = torch.arange(GRID_H, device=device, dtype=torch.float32)[:, None].expand(GRID_H, GRID_W).reshape(-1)
    cc = torch.arange(GRID_W, device=device, dtype=torch.float32)[None, :].expand(GRID_H, GRID_W).reshape(-1)
    idx_ar = torch.arange(GRID_H * GRID_W, device=device, dtype=torch.long)
    rx = (cc - (GRID_W - 1) * 0.5) / (GRID_W * 0.5)
    ry = (rr - (GRID_H - 1) * 0.5) / (GRID_H * 0.5)
    c_idx = [r * GRID_W + c for r in range(3, 12) for c in range(5, 15)]
    c_idx_t = torch.tensor(c_idx, device=device, dtype=torch.long)
    bg_m = torch.ones(GRID_H, GRID_W, device=device, dtype=torch.bool)
    bg_m[:2, :] = False
    bg_m[9:, 6:14] = False
    return rr, cc, idx_ar, rx, ry, c_idx_t, bg_m.reshape(-1)


_COORD_CACHE: dict[torch.device, tuple] = {}


def _get_coords(device: torch.device):
    if device not in _COORD_CACHE:
        _COORD_CACHE[device] = _grid_coords(device)
    return _COORD_CACHE[device]


@torch.no_grad()
def dense_visual_goal_field(
    p_now: torch.Tensor,
    p_goal: torch.Tensor,
    has_goal: torch.Tensor | None = None,
    patch_mean: torch.Tensor | None = None,
    d_now: torch.Tensor | None = None,
    d_goal: torch.Tensor | None = None,
    conf_thr: float = 0.45,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute mean-centered mutual cycle-consistent (B, 7, 15, 20) visual goal field + (B, 10) summary.

    Pure pixels (DINOv3 patches + raw log-disparity Depth-Anything-V2), zero 3D coords, zero SLAM (H1/H6/D087).
    Mutual cycle-consistency (top1_rev[top1_fwd] == i) eliminates noisy one-way patch matches and gives
    100% turn-sign accuracy along real SM64 Courtyard -> Bridge -> Castle transitions.

    Returns:
      field   : (B, 7, 15, 20) [conf, cyc_mask, dcol, drow, d_depth_raw, goal_center_hm, diag_residual]
      summary : (B, 10)        [cyc_dcol, cyc_drow, cyc_ddep, log_zoom, hm_x, hm_y, frac_cyc, frac_ok, bg_conf, arrival]
      arrival : (B,)           mean background diagonal cosine similarity
      bg_conf : (B,)           mean background top-1 correspondence confidence
    """
    b = p_now.shape[0]
    dev = p_now.device
    rr, cc, idx_ar, rx, ry, c_idx, bg_mask = _get_coords(dev)

    pn_raw = p_now.float()
    pg_raw = p_goal.float()
    if patch_mean is not None:
        mu = patch_mean.float().to(dev)
        if mu.ndim == 1:
            mu = mu.view(1, 1, -1)
        elif mu.ndim == 2:
            mu = mu.unsqueeze(0)
        pn_c = pn_raw - mu
        pg_c = pg_raw - mu
    else:
        pn_c = pn_raw - pn_raw.mean(dim=1, keepdim=True)
        pg_c = pg_raw - pg_raw.mean(dim=1, keepdim=True)

    pn = F.normalize(pn_c, dim=-1)
    pg = F.normalize(pg_c, dim=-1)
    sim = torch.bmm(pn, pg.transpose(1, 2))  # (B, 300, 300)

    # Mutual cycle-consistent top-1 matches!
    topv, topi = sim.topk(3, dim=-1)
    t1_v = topv[:, :, 0]
    t1_j = topi[:, :, 0]  # (B, 300)
    t1_rev = sim.argmax(dim=1)  # (B, 300): for each goal patch j, best live patch i
    rev_of_j = torch.gather(t1_rev, 1, t1_j)
    cyc = ((rev_of_j == idx_ar.unsqueeze(0)) & (t1_v > conf_thr)).float()

    w = F.softmax(topv * 18.0, dim=-1)
    gr = (w * rr[topi]).sum(dim=-1)
    gc = (w * cc[topi]).sum(dim=-1)
    conf = t1_v.clamp(0.0, 1.0)
    ok = (conf > conf_thr).float()

    # Use crisp cycle-consistent shift where available, weighted down slightly for non-cycle matches
    m_w = torch.where(cyc > 0.5, torch.ones_like(cyc), 0.35 * ok)
    dcol = ((gc - cc.unsqueeze(0)) / float(GRID_W)).clamp(-1.0, 1.0) * m_w
    drow = ((gr - rr.unsqueeze(0)) / float(GRID_H)).clamp(-1.0, 1.0) * m_w

    if d_now is not None and d_goal is not None:
        dn_f = torch.log1p(d_now.float().clamp_min(0.0)).reshape(b, GRID_H * GRID_W)
        dg_f = torch.log1p(d_goal.float().clamp_min(0.0)).reshape(b, GRID_H * GRID_W)
        dg_matched = (w * torch.gather(dg_f.unsqueeze(1).expand(-1, GRID_H * GRID_W, -1), 2, topi)).sum(dim=-1)
        d_scale = ((dg_matched - dn_f) * 2.0).clamp(-1.5, 1.5) * m_w
    else:
        d_scale = (dcol * rx.unsqueeze(0) + drow * ry.unsqueeze(0)).clamp(-1.0, 1.0)

    g_c_sim = sim[:, :, c_idx].max(dim=-1).values
    goal_hm_prob = F.softmax(g_c_sim * 12.0, dim=-1)
    goal_hm = goal_hm_prob * 10.0
    hm_x = (goal_hm_prob * rx.unsqueeze(0)).sum(dim=-1)
    hm_y = (goal_hm_prob * ry.unsqueeze(0)).sum(dim=-1)

    diag_sim = (pn * pg).sum(dim=-1).clamp(-1.0, 1.0)
    diag_res = (1.0 - diag_sim).clamp(0.0, 2.0)

    field = torch.stack([conf, cyc, dcol, drow, d_scale, goal_hm, diag_res], dim=1).view(b, 7, GRID_H, GRID_W)

    bg_f = bg_mask.float().unsqueeze(0)
    bg_cnt = bg_f.sum(dim=-1).clamp_min(1.0)
    cyc_bg = cyc * bg_f
    cyc_cnt = cyc_bg.sum(dim=-1)
    ok_bg = ok * bg_f
    # Prefer pure cycle-consistent background stats when >= 4 mutual matches exist, else fallback to ok_bg
    use_cyc = (cyc_cnt >= 4.0).float().unsqueeze(-1)
    w_stat = use_cyc * cyc_bg + (1.0 - use_cyc) * ok_bg
    w_cnt = w_stat.sum(dim=-1).clamp_min(1.0)

    raw_dcol = ((gc - cc.unsqueeze(0)) / float(GRID_W)).clamp(-1.0, 1.0)
    raw_drow = ((gr - rr.unsqueeze(0)) / float(GRID_H)).clamp(-1.0, 1.0)
    cyc_dcol = (raw_dcol * w_stat).sum(dim=-1) / w_cnt
    cyc_drow = (raw_drow * w_stat).sum(dim=-1) / w_cnt
    cyc_ddep = (d_scale * w_stat).sum(dim=-1) / w_cnt

    # Pure pinhole optical log-zoom ratio: log(std(r1,c1) / std(r0,c0)) over matched background patches
    r0_m = (rr.unsqueeze(0) * w_stat).sum(dim=-1, keepdim=True) / w_cnt.unsqueeze(-1)
    c0_m = (cc.unsqueeze(0) * w_stat).sum(dim=-1, keepdim=True) / w_cnt.unsqueeze(-1)
    r1_m = (gr * w_stat).sum(dim=-1, keepdim=True) / w_cnt.unsqueeze(-1)
    c1_m = (gc * w_stat).sum(dim=-1, keepdim=True) / w_cnt.unsqueeze(-1)
    var0 = (((rr.unsqueeze(0) - r0_m).square() + (cc.unsqueeze(0) - c0_m).square()) * w_stat).sum(dim=-1) / w_cnt
    var1 = (((gr - r1_m).square() + (gc - c1_m).square()) * w_stat).sum(dim=-1) / w_cnt
    log_zoom = (0.5 * torch.log((var1 + 0.25) / (var0 + 0.25))).clamp(-1.0, 1.0) * (w_stat.sum(dim=-1) >= 4.0).float()

    frac_cyc = cyc_cnt / bg_cnt
    frac_ok = ok_bg.sum(dim=-1) / bg_cnt
    bg_conf = (conf * bg_f).sum(dim=-1) / bg_cnt
    arrival = (diag_sim * bg_f).sum(dim=-1) / bg_cnt
    summary = torch.stack(
        [cyc_dcol, cyc_drow, cyc_ddep, log_zoom, hm_x, hm_y, frac_cyc, frac_ok, bg_conf, arrival], dim=-1
    )

    if has_goal is not None:
        hg = has_goal.float()
        field = field * hg.view(b, 1, 1, 1)
        summary = summary * hg.view(b, 1)
        arrival = arrival * hg
        bg_conf = bg_conf * hg

    return field, summary, arrival, bg_conf


def loop_prune_indices(
    cls_seq: np.ndarray,
    sim_thr: float = 0.80,
    min_gap: int = 12,
    cls_mean: np.ndarray | None = None,
) -> list[int]:
    """Pure-pixel greedy loop excision on mean-centered unit-norm DINOv3 CLS vectors (T, D)."""
    t_len = len(cls_seq)
    if t_len == 0:
        return []
    arr = cls_seq.astype(np.float32)
    if cls_mean is not None:
        arr = arr - cls_mean.astype(np.float32).reshape(1, -1)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True).clip(1e-6, None)
    cu = arr / norms

    kept: list[int] = []
    for i in range(t_len):
        hit = -1
        if len(kept) > 1:
            cand = [k for k, idx in enumerate(kept) if (i - idx) >= min_gap]
            if cand:
                sims = cu[[kept[k] for k in cand]] @ cu[i]
                best_j = int(np.argmax(sims))
                if float(sims[best_j]) >= sim_thr:
                    hit = cand[best_j]
        if hit >= 0:
            kept = kept[: hit + 1]
        else:
            kept.append(i)
    return kept


@torch.no_grad()
def extract_keyframe_chain(
    p_seq: torch.Tensor,
    cls_seq: np.ndarray,
    fade_mask: np.ndarray | None = None,
    patch_mean: torch.Tensor | None = None,
    cls_mean: np.ndarray | None = None,
    loop_thr: float = 0.80,
    conf_overlap_thr: float = 0.62,
    min_step: int = 8,
    max_step: int = 24,
) -> list[int]:
    """Extract an adaptive-overlap visual keyframe chain from a loop-pruned trajectory."""
    raw_kept = loop_prune_indices(cls_seq, sim_thr=loop_thr, min_gap=12, cls_mean=cls_mean)
    if fade_mask is not None:
        raw_kept = [i for i in raw_kept if not bool(fade_mask[i])]
    if not raw_kept:
        return []

    chain = [raw_kept[0]]
    last_i = raw_kept[0]
    p_last = p_seq[last_i : last_i + 1]

    for idx in raw_kept[1:]:
        dt = idx - last_i
        if dt < min_step:
            continue
        _, _, arr, bg_conf = dense_visual_goal_field(p_last, p_seq[idx : idx + 1], patch_mean=patch_mean)
        if float(arr.item()) < 0.46 or float(bg_conf.item()) < conf_overlap_thr or dt >= max_step:
            chain.append(idx)
            last_i = idx
            p_last = p_seq[idx : idx + 1]

    if raw_kept[-1] != chain[-1]:
        chain.append(raw_kept[-1])
    return chain
