import numpy as np
import torch

from couch.adapter.base import STICK
from couch.brain.motor.perception import hop_points, sample_pixel_targets
from couch.brain.motor.tracker import MODE_ID, VisualTargetTracker
from couch.brain.tri_eye import GRID_H, GRID_W

BUCKETS = ("goto_ground", "goto_jump", "look", "orbit", "home", "recover")


class StratifiedSeqReplay:
    """Intent-stratified sequence replay buffer with protected per-bucket quotas (prevents catastrophic forgetting).
    Always stores `.copy()` arrays so parent rollout buffers can be freed cleanly (no RSS blowup).
    """

    def __init__(self, cap_per_bucket: dict[str, int] | None = None):
        defaults = {
            "goto_ground": 900,
            "goto_jump": 700,
            "look": 500,
            "orbit": 650,
            "home": 800,
            "recover": 550,
        }
        self.caps = dict(defaults if cap_per_bucket is None else cap_per_bucket)
        self.data: dict[str, list[dict]] = {k: [] for k in self.caps}
        self.total_added: dict[str, int] = {k: 0 for k in self.caps}

    def add(self, bucket: str, item: dict):
        buf = self.data[bucket]
        cap = self.caps[bucket]
        self.total_added[bucket] += 1
        # Copy all numpy arrays to prevent pinning parent rollout chunks
        clean = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in item.items()}
        if len(buf) < cap:
            buf.append(clean)
        else:
            # Replace a random slot (keeps diverse early + recent episodes rather than FIFO forgetting!)
            idx = int(np.random.randint(0, cap))
            buf[idx] = clean

    def sizes(self) -> dict[str, int]:
        return {k: len(v) for k, v in self.data.items()}

    def total(self) -> int:
        return sum(len(v) for v in self.data.values())

    def sample_batch(self, batch_size: int, seq_len: int, device: torch.device, rng: np.random.Generator) -> dict[str, torch.Tensor] | None:
        non_empty = [k for k, v in self.data.items() if len(v) > 0]
        if not non_empty:
            return None
        # Balanced sampling across all populated intent buckets (higher weight on goto & home)
        weights_map = {"goto_ground": 1.4, "goto_jump": 1.3, "look": 0.9, "orbit": 1.2, "home": 1.3, "recover": 1.0}
        probs = np.array([weights_map.get(k, 1.0) for k in non_empty], dtype=np.float64)
        probs /= probs.sum()
        chosen_buckets = rng.choice(non_empty, size=batch_size, p=probs)

        z_list, d_list, tm_list, sv_list, pad_list, arr_list, w_list, m_list = [], [], [], [], [], [], [], []
        for bname in chosen_buckets:
            buf = self.data[bname]
            ep = buf[int(rng.integers(len(buf)))]
            L = len(ep["pads"])
            if L >= seq_len:
                # Prefer slices that include the arrival/end or random interior
                s0 = int(rng.integers(0, L - seq_len + 1)) if rng.random() < 0.65 else (L - seq_len)
                sl = slice(s0, s0 + seq_len)
                z = ep["z_dino"][sl]
                d = ep["depth_map"][sl]
                tm = ep["t_map"][sl]
                sv = ep["s_vec"][sl]
                pd = ep["pads"][sl]
                ar = ep["arrive"][sl]
                mk = np.ones(seq_len, dtype=np.float32)
            else:
                # Pad tail with zeros and mask out padded ticks
                pad_n = seq_len - L
                z = np.concatenate([ep["z_dino"], np.zeros((pad_n, *ep["z_dino"].shape[1:]), ep["z_dino"].dtype)], 0)
                d = np.concatenate([ep["depth_map"], np.zeros((pad_n, *ep["depth_map"].shape[1:]), ep["depth_map"].dtype)], 0)
                tm = np.concatenate([ep["t_map"], np.zeros((pad_n, *ep["t_map"].shape[1:]), ep["t_map"].dtype)], 0)
                sv = np.concatenate([ep["s_vec"], np.zeros((pad_n, *ep["s_vec"].shape[1:]), ep["s_vec"].dtype)], 0)
                pd = np.concatenate([ep["pads"], np.zeros((pad_n, *ep["pads"].shape[1:]), ep["pads"].dtype)], 0)
                ar = np.concatenate([ep["arrive"], np.zeros((pad_n,), ep["arrive"].dtype)], 0)
                mk = np.concatenate([np.ones(L, np.float32), np.zeros(pad_n, np.float32)], 0)
            z_list.append(z)
            d_list.append(d)
            tm_list.append(tm)
            sv_list.append(sv)
            pad_list.append(pd)
            arr_list.append(ar)
            w_list.append(float(ep.get("weight", 1.0)))
            m_list.append(mk)

        return {
            "z_dino": torch.as_tensor(np.stack(z_list), device=device, dtype=torch.float32),
            "depth_map": torch.as_tensor(np.stack(d_list), device=device, dtype=torch.float32),
            "t_map": torch.as_tensor(np.stack(tm_list), device=device, dtype=torch.float32),
            "s_vec": torch.as_tensor(np.stack(sv_list), device=device, dtype=torch.float32),
            "pads": torch.as_tensor(np.stack(pad_list), device=device, dtype=torch.long),
            "arrive": torch.as_tensor(np.stack(arr_list), device=device, dtype=torch.float32),
            "weight": torch.as_tensor(np.array(w_list, dtype=np.float32), device=device),
            "mask": torch.as_tensor(np.stack(m_list), device=device, dtype=torch.float32),
        }


def _slice_corr(corr_t: dict | None, body_idx: torch.Tensor) -> dict | None:
    if corr_t is None:
        return None
    return {k: v[body_idx] for k, v in corr_t.items()}


@torch.no_grad()
def _replay_tracker_segment(
    roll: dict,
    b: int,
    t1: int,
    t2: int,
    mode: str,
    nb: int,
    device: torch.device,
    uv0: tuple[float, float] | None = None,
    param: float = 0.0,
    goal_t: int | None = None,
) -> tuple[dict, dict]:
    """Run VisualTargetTracker forward along recorded [t1..t2] to build 100% distribution-matched training inputs."""
    L = t2 - t1
    trk = VisualTargetTracker(n=1, nb=nb, device=device)
    uv_arr = np.array([[uv0[0], uv0[1]]], dtype=np.float32) if uv0 is not None else None
    p_arr = np.array([param], dtype=np.float32)
    g_pn = roll["pn"][goal_t, b : b + 1].to(device, dtype=torch.float32) if goal_t is not None else None
    g_dn = roll["depth_map"][goal_t, b : b + 1, 0].to(device, dtype=torch.float32) if goal_t is not None else None
    trk.set_intent(mode=mode, uv=uv_arr, param=p_arr, goal_pn=g_pn, goal_dn=g_dn)

    if t1 > 0:
        trk.observe_pad(roll["pads"][t1 - 1, b : b + 1])

    t_maps = np.empty((L, 6, GRID_H, GRID_W), dtype=np.float16)
    s_vecs = np.empty((L, 33 + nb), dtype=np.float32)
    b_idx = torch.tensor([b], device=device, dtype=torch.long)
    in_view_cnt = 0
    last_info = {}

    for step_i, t in enumerate(range(t1, t2)):
        eo = {
            "pn": roll["pn"][t, b : b + 1].to(device, dtype=torch.float32),
            "depth_map": roll["depth_map"][t, b : b + 1].to(device, dtype=torch.float32),
            "u_av": roll["u_av"][t, b : b + 1].to(device),
            "v_av": roll["v_av"][t, b : b + 1].to(device),
            "av_conf": roll["av_conf"][t, b : b + 1].to(device),
            "av_mask": roll["av_mask"][t, b : b + 1].to(device),
            "cam_du": roll["cam_du"][t, b : b + 1].to(device),
            "cam_dv": roll["cam_dv"][t, b : b + 1].to(device),
            "bg_mot": roll["bg_mot"][t, b : b + 1].to(device),
            "corr": _slice_corr(roll["corr"][t], b_idx) if step_i > 0 else None,
            "sim4": roll["sim4"][t, b : b + 1],
            "cos16": roll["cos16"][t, b : b + 1],
            "loop_sim": roll["loop_sim"][t, b : b + 1],
            "depth_mot": roll["depth_mot"][t, b : b + 1],
            "is_fade": roll["is_fade"][t, b : b + 1],
        }
        out = trk.step(eo, first=np.array([step_i == 0], dtype=bool))
        t_maps[step_i] = out["t_map"][0].cpu().numpy().astype(np.float16)
        s_vecs[step_i] = out["s_vec"][0].cpu().numpy().astype(np.float32)
        in_view_cnt += int(bool(out["in_view"][0]))
        last_info = out
        trk.observe_pad(roll["pads"][t, b : b + 1])

    arrive = np.zeros(L, dtype=np.float32)
    arrive[max(0, L - 3) :] = 1.0
    ep = {
        "z_dino": roll["z_dino"][t1:t2, b].copy(),
        "depth_map": roll["depth_map"][t1:t2, b].cpu().numpy().astype(np.float16),
        "t_map": t_maps,
        "s_vec": s_vecs,
        "pads": roll["pads"][t1:t2, b].copy(),
        "arrive": arrive,
        "weight": 1.0,
    }
    stats = {
        "in_view_frac": in_view_cnt / max(L, 1),
        "cum_cam_du": float(last_info["cum_cam_du"][0]) if last_info else 0.0,
        "cum_parallax": float(last_info["cum_parallax"][0]) if last_info else 0.0,
        "home_sim": float(last_info["home_sim"][0]) if last_info else 0.0,
        "end_dist": float(last_info["cur_dist"][0]) if last_info else 1.0,
    }
    return ep, stats


@torch.no_grad()
def extract_hindsight_from_rollout(
    roll: dict,
    replay: StratifiedSeqReplay,
    nb: int,
    device: torch.device,
    rng: np.random.Generator,
    max_per_bucket: int = 80,
) -> dict[str, int]:
    """Pure-pixel multi-intent hindsight relabeler over a recorded rollout chunk (H1-H7 strict, ZERO telemetry!)."""
    T, B = roll["pads"].shape[:2]
    added = {k: 0 for k in BUCKETS}
    fade = roll["is_fade"]  # (T, B) bool
    sim4 = roll["sim4"]     # (T, B) float32
    cos16 = roll["cos16"]   # (T, B) float32
    bg_mot = roll["bg_mot"].cpu().numpy()  # (T, B)
    cam_du = roll["cam_du"].cpu().numpy()  # (T, B)
    cls_n = torch.nn.functional.normalize(roll["cls"].float(), dim=-1)  # (T, B, 768)
    first = roll["first"]   # (T, B) bool
    pads = roll["pads"]     # (T, B, 1 + nb)

    def clean_span(b: int, t1: int, t2: int) -> bool:
        if t1 < 1 or t2 >= T or t2 - t1 < 6:
            return False
        if fade[t1 : t2 + 1, b].any() or first[t1 + 1 : t2 + 1, b].any():
            return False
        return True

    # 1. GOTO_ground & GOTO_jump via cycle-consistent depth-aware DINOv3 MNN backtracking!
    # Sample candidate (b, t1, t2) windows across the chunk
    cands = []
    for b in range(B):
        for t1 in range(2, T - 12, 6):
            for k in (10, 16, 24, 34):
                t2 = t1 + k
                if not clean_span(b, t1, t2):
                    continue
                # Require low stall & genuine visual travel
                stalled = (sim4[t1:t2, b] > 0.980) & (bg_mot[t1:t2, b] < 0.008)
                if stalled.mean() > 0.22:
                    continue
                if float((cls_n[t1, b] * cls_n[t2, b]).sum()) > 0.92:
                    continue
                has_btn = bool((pads[t1:t2, b, 1:] > 0).any())
                cands.append((b, t1, t2, has_btn))
    rng.shuffle(cands)
    cands = cands[:700]

    for b, t1, t2, has_btn in cands:
        if added["goto_ground"] >= max_per_bucket and added["goto_jump"] >= max_per_bucket:
            break
        if has_btn and added["goto_jump"] >= max_per_bucket and added["goto_ground"] >= max_per_bucket:
            continue
        b_idx = torch.tensor([b], device=device, dtype=torch.long)
        u_end = float(roll["u_av"][t2, b])
        v_end = float(roll["v_av"][t2, b])
        if float(roll["av_conf"][t2, b]) < 0.10:
            continue
        # Sample ground depth right beside feet at t2
        dn_t2 = roll["depth_map"][t2, b, 0].float()
        r_f = int(np.clip(v_end * GRID_H, 1, GRID_H - 2))
        c_f = int(np.clip(u_end * GRID_W, 2, GRID_W - 3))
        d_end = float(0.5 * (dn_t2[r_f, max(0, c_f - 2)] + dn_t2[r_f, min(GRID_W - 1, c_f + 2)]))

        ub = torch.tensor([u_end], device=device)
        vb = torch.tensor([v_end], device=device)
        db = torch.tensor([d_end], device=device)
        ok_all = True
        for t in range(t2 - 1, t1 - 1, -1):
            c_t = _slice_corr(roll["corr"][t + 1], b_idx)
            ub, vb, db, ok = hop_points(c_t, ub, vb, db, reverse=True)
            if not bool(ok[0]) or not (0.02 <= float(ub[0]) <= 0.98 and 0.08 <= float(vb[0]) <= 0.92):
                ok_all = False
                break
        if not ok_all:
            continue
        u0, v0, d0 = float(ub[0]), float(vb[0]), float(db[0])
        # Exclude spots hidden behind avatar at t1
        u_av1, v_av1 = float(roll["u_av"][t1, b]), float(roll["v_av"][t1, b])
        if not (0.06 <= u0 <= 0.94 and 0.14 <= v0 <= 0.78):
            continue
        if np.hypot(u0 - u_av1, v0 - (v_av1 - 0.08)) < 0.11:
            continue

        # Forward cycle-consistency verification (pure pixels!)
        uf, vf, df = torch.tensor([u0], device=device), torch.tensor([v0], device=device), torch.tensor([d0], device=device)
        for t in range(t1, t2):
            c_t = _slice_corr(roll["corr"][t + 1], b_idx)
            uf, vf, df, ok = hop_points(c_t, uf, vf, df, reverse=False)
            if not bool(ok[0]):
                ok_all = False
                break
        if not ok_all or np.hypot(float(uf[0]) - u_end, float(vf[0]) - v_end) > 0.068:
            continue

        # Classify into goto_jump (elevated target + pure-pixel jump/climb arc!) vs goto_ground
        v_av_span = roll["v_av"][t1 : t2 + 1, b].cpu().numpy()
        has_jump_arc = bool(v_av_span.min() < v_av1 - 0.065) and has_btn
        btn_frac = float((pads[t1:t2, b, 1:] > 0).any(axis=-1).mean())
        if (v0 < v_av1 - 0.11) and has_jump_arc:
            bucket = "goto_jump"
        elif btn_frac <= 0.12:
            bucket = "goto_ground"
        else:
            continue
        if added[bucket] >= max_per_bucket:
            continue
        ep, _ = _replay_tracker_segment(roll, b, t1, t2, "goto", nb, device, uv0=(u0, v0))
        replay.add(bucket, ep)
        added[bucket] += 1

    # 2. LOOK(dir): clean horizontal visual scene rotation with neutral/minimal stick motion!
    look_cands = []
    for b in range(B):
        for t1 in range(2, T - 10, 4):
            for k in (8, 14, 22):
                t2 = t1 + k
                if not clean_span(b, t1, t2):
                    continue
                du_seq = cam_du[t1 + 1 : t2 + 1, b]
                net_pan = float(du_seq.sum())
                if abs(net_pan) < 0.25:
                    continue
                # Must be monotonic pan (not oscillating left and right)
                if abs(net_pan) < 0.65 * float(np.abs(du_seq).sum() + 1e-6):
                    continue
                neutral_frac = float((pads[t1:t2, b, 0] == STICK["center"]).mean())
                if neutral_frac < 0.70:
                    continue
                # Sign law: world shifts LEFT (net_pan < 0) -> view panned RIGHT (dir = +1.0)!
                look_dir = 1.0 if net_pan < 0.0 else -1.0
                look_cands.append((b, t1, t2, look_dir, abs(net_pan)))
    rng.shuffle(look_cands)
    n_l, n_r = 0, 0
    half_cap = max(1, max_per_bucket // 2)
    for b, t1, t2, ldir, _ in look_cands:
        if added["look"] >= max_per_bucket:
            break
        if ldir > 0 and n_r >= half_cap:
            continue
        if ldir < 0 and n_l >= half_cap:
            continue
        ep, _ = _replay_tracker_segment(roll, b, t1, t2, "look", nb, device, param=ldir)
        replay.add("look", ep)
        added["look"] += 1
        if ldir > 0:
            n_r += 1
        else:
            n_l += 1

    # 3. ORBIT(u0, v0, side): foreground object tracked in view with strong signed differential parallax!
    orbit_cands = []
    for b in range(B):
        for t1 in range(2, T - 20, 10):
            t2 = min(T - 1, t1 + int(rng.choice([20, 30, 40])))
            if not clean_span(b, t1, t2):
                continue
            stalled = (sim4[t1:t2, b] > 0.980) & (bg_mot[t1:t2, b] < 0.008)
            if stalled.mean() > 0.18:
                continue
            orbit_cands.append((b, t1, t2))
    rng.shuffle(orbit_cands)
    orbit_cands = orbit_cands[:350]
    n_ol, n_or = 0, 0
    for b, t1, t2 in orbit_cands:
        if added["orbit"] >= max_per_bucket:
            break
        uv_o, ok_o = sample_pixel_targets(
            roll["depth_raw"][t1, b : b + 1].to(device),
            roll["depth_hi"][t1, b : b + 1].to(device),
            "orbit",
            rng,
        )
        ep, st = _replay_tracker_segment(roll, b, t1, t2, "orbit", nb, device, uv0=(float(uv_o[0, 0]), float(uv_o[0, 1])), param=1.0)
        par = st["cum_parallax"]
        if st["in_view_frac"] < 0.55 or abs(par) < 0.26:
            continue
        side = 1.0 if par > 0.0 else -1.0
        if side > 0 and n_or >= half_cap:
            continue
        if side < 0 and n_ol >= half_cap:
            continue
        # Set exact signed side in s_vec channel 5 (param index!)
        ep["s_vec"][:, 5] = side
        replay.add("orbit", ep)
        added["orbit"] += 1
        if side > 0:
            n_or += 1
        else:
            n_ol += 1

    # 4. HOME(I_goal): exact whole-frame visual goal hindsight across short & long horizons!
    home_cands = []
    for b in range(B):
        for t1 in range(2, T - 14, 8):
            for k in (12, 24, 40, 56):
                t2 = t1 + k
                if not clean_span(b, t1, t2):
                    continue
                stalled = (sim4[t1:t2, b] > 0.980) & (bg_mot[t1:t2, b] < 0.008)
                if stalled.mean() > 0.20:
                    continue
                c_sim = float((cls_n[t1, b] * cls_n[t2, b]).sum())
                if c_sim > 0.93:
                    continue
                home_cands.append((b, t1, t2))
    rng.shuffle(home_cands)
    for b, t1, t2 in home_cands[:max_per_bucket]:
        ep, _ = _replay_tracker_segment(roll, b, t1, t2, "home", nb, device, goal_t=t2)
        replay.add("home", ep)
        added["home"] += 1

    # 5. RECOVER: genuine visual stall -> active unstuck escape into open visual motion!
    rec_cands = []
    for b in range(B):
        for t1 in range(5, T - 18, 3):
            # Must be stalled right at/before t1!
            is_stalled_t1 = (sim4[t1, b] > 0.976) and (bg_mot[t1, b] < 0.010)
            if not is_stalled_t1:
                continue
            t2 = min(T - 1, t1 + 22)
            if not clean_span(b, t1, t2):
                continue
            # Must genuinely escape in the second half (high visual change, zero stall!)
            late_mot = float(bg_mot[t1 + 8 : t2, b].mean())
            late_stall = float(((sim4[t1 + 8 : t2, b] > 0.980) & (bg_mot[t1 + 8 : t2, b] < 0.008)).mean())
            travel = 1.0 - float((cls_n[t1, b] * cls_n[t2, b]).sum())
            if late_mot > 0.018 and late_stall < 0.15 and travel > 0.12:
                rec_cands.append((b, t1, t2))
    rng.shuffle(rec_cands)
    for b, t1, t2 in rec_cands[:max_per_bucket]:
        ep, _ = _replay_tracker_segment(roll, b, t1, t2, "recover", nb, device)
        replay.add("recover", ep)
        added["recover"] += 1

    return added
