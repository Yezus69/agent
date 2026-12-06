import numpy as np
import torch
import torch.nn.functional as F

from couch.brain.vge.motor import OUTER32, OUTER_UNIT, STILL, UNIT, measure_visual_flow
from couch.brain.vge.field import GRID_H, GRID_W, dense_visual_goal_field


def calibrate_phase0(
    env,
    eye,
    buttons: tuple[str, ...],
    device: torch.device,
    seed: int = 1,
    n_bursts: int = 40,
) -> tuple[np.ndarray, torch.Tensor, torch.Tensor, dict[str, float]]:
    """Self-supervised Phase-0 (~10s, 0 VLM, 0 telemetry): 2x2 Polar Jacobian R + DINOv3 patch/cls means."""
    b = env.n
    nb = len(buttons)
    rng = np.random.default_rng(seed)
    us_cal, fl_cal = [], []
    pm_sum = torch.zeros(768, device=device, dtype=torch.float32)
    cm_sum = torch.zeros(768, device=device, dtype=torch.float32)
    pm_n = 0

    frs = env.initial_frames().copy()
    eye.step(frs, first=np.ones(b, dtype=bool))
    for _ in range(n_bursts):
        c_probe = rng.choice(OUTER32, size=b).astype(np.uint8)
        pad = np.zeros((b, 1 + nb), dtype=np.uint8)
        pad[:, 0] = c_probe
        obs_t2 = None
        for k in range(5):
            frs = env.step(pad).copy()
            dones = env.dones()
            obs_k = eye.step(frs, first=dones)
            if k == 1:
                obs_t2 = (obs_k["p"].clone(), obs_k["depth_raw"].clone())
            elif k == 4 and obs_t2 is not None:
                fl, val = measure_visual_flow(obs_t2[0], obs_k["p"], obs_t2[1], obs_k["depth_raw"])
                ok = val.cpu().numpy() & (~dones)
                if ok.any():
                    us_cal.append(UNIT[c_probe[ok]])
                    fl_cal.append(fl[ok].cpu().numpy())
                pm_sum += obs_k["p"].mean(dim=(0, 1), dtype=torch.float32)
                cm_sum += obs_k["cls"].mean(dim=0, dtype=torch.float32)
                pm_n += 1

    U_cal = np.concatenate(us_cal, 0)
    F_cal = np.concatenate(fl_cal, 0)
    F_std = F_cal.std(axis=0, keepdims=True).clip(1e-4, None)
    Fn = F_cal / F_std
    J = np.linalg.lstsq(U_cal, Fn, rcond=None)[0].T
    Uu, _, Vt = np.linalg.svd(J)
    R = (Vt.T @ Uu.T).astype(np.float32)
    det_R = float(np.linalg.det(R))
    ang = float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))
    if det_R < 0.0:
        # Guard against rare degenerate sign flip in short calibration
        R[:, 1] *= -1.0
        det_R = float(np.linalg.det(R))
        ang = float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))
    patch_mean = pm_sum / max(1, pm_n)
    cls_mean = cm_sum / max(1, pm_n)
    return R, patch_mean, cls_mean, {"n": len(U_cal), "det_R": det_R, "angle_deg": ang}


class ReturnController:
    """Universal Pure-Pixel Visual Keyframe Chainer (H1/H4/H6/D087 strict).

    Follows any loop-pruned visual keyframe chain using:
      - Mean-centered cycle-consistent DenseVisualGoalField (cyc_dcol + hm_x)
      - Self-calibrated Phase-0 Polar Jacobian R
      - Strict pixel-aligned arrival gating (arr >= 0.43) + full backward self-healing
      - Recorded segment button-pulse replay (e.g., jumping into paintings or ledges!)
      - Persistent lateral obstacle-sweep unstick + pure-pixel text_box dialog dismissal
    """

    def __init__(self, n: int, buttons: tuple[str, ...], allowed: np.ndarray, R: np.ndarray, device: torch.device):
        self.n = int(n)
        self.buttons = tuple(buttons)
        self.nb = len(buttons)
        self.allowed = np.asarray(allowed, dtype=bool)
        self.idx_a = self.buttons.index("A") if "A" in self.buttons else 0
        self.R = np.asarray(R, dtype=np.float32)
        self.device = torch.device(device)

        self.chains: list[dict | None] = [None] * self.n
        self.req_tier = np.ones(self.n, dtype=np.int32)
        self.kf_tgt = np.zeros(self.n, dtype=np.int32)
        self.kf_ticks = np.zeros(self.n, dtype=np.int32)
        self.arrived = np.zeros(self.n, dtype=bool)
        self.gave_up = np.zeros(self.n, dtype=bool)
        self.still_age = np.zeros(self.n, dtype=np.int32)
        self.blk_age = np.zeros(self.n, dtype=np.int32)
        self.esc_left = np.zeros(self.n, dtype=np.int32)
        self.esc_cell = np.full(self.n, 14, dtype=np.uint8)
        self.esc_flips = np.zeros(self.n, dtype=np.int32)
        self.scan_dir = np.where((np.arange(self.n) % 2) == 0, 1.0, -1.0)
        self.scan_age = np.zeros(self.n, dtype=np.int32)
        self.total_ticks = np.zeros(self.n, dtype=np.int32)
        self.tier_match_ticks = np.zeros(self.n, dtype=np.int32)
        self.bridge_seq: list[np.ndarray | None] = [None] * self.n
        self.bridge_idx = np.zeros(self.n, dtype=np.int32)
        self.bridge_done_kf = np.full(self.n, -1, dtype=np.int32)

    def assign(self, b: int, chain: dict | None, req_tier: int = 1):
        self.chains[b] = chain
        self.req_tier[b] = int(req_tier)
        self.kf_tgt[b] = 0
        self.kf_ticks[b] = 0
        self.arrived[b] = False
        self.gave_up[b] = False
        self.still_age[b] = 0
        self.blk_age[b] = 0
        self.esc_left[b] = 0
        self.esc_flips[b] = 0
        self.scan_age[b] = 0
        self.total_ticks[b] = 0
        self.tier_match_ticks[b] = 0
        self.bridge_seq[b] = None
        self.bridge_idx[b] = 0
        self.bridge_done_kf[b] = -1

    def reset(self, mask: np.ndarray):
        for b in np.flatnonzero(mask):
            self.assign(int(b), None)

    @torch.no_grad()
    def step(
        self,
        active_mask: np.ndarray,
        obs: dict,
        hud: dict,
        patch_mean: torch.Tensor,
        cls_mean: torch.Tensor,
        tick: int,
        cur_tier: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute Return pads for active_mask bodies. Returns (pad[N,1+nb], arrived_now[N], gave_up_now[N])."""
        pad = np.zeros((self.n, 1 + self.nb), dtype=np.uint8)
        pad[:, 0] = STILL
        arrived_now = np.zeros(self.n, dtype=bool)
        gave_up_now = np.zeros(self.n, dtype=bool)

        idxs = [int(b) for b in np.flatnonzero(active_mask) if self.chains[int(b)] is not None]
        if not idxs:
            return pad, arrived_now, gave_up_now

        d_mid = obs["depth_map"][:, 0, 4:12, :].float()
        d_left = d_mid[:, :, :10].mean(dim=(1, 2)).cpu().numpy()
        d_right = d_mid[:, :, 10:].mean(dim=(1, 2)).cpu().numpy()

        cls_now_all = F.normalize(obs["cls"].float() - cls_mean.view(1, -1), dim=-1)

        # Evaluate each active body against its assigned keyframe chain (fast: M ~ 6..45)
        for b in idxs:
            ch = self.chains[b]
            ch_p: torch.Tensor = ch["p"]      # (M, 300, 768) fp16 on GPU
            ch_d: torch.Tensor = ch["d_raw"]  # (M, 15, 20) fp16 on GPU
            ch_c: torch.Tensor = ch["cls_u"]  # (M, 768) unit-norm mc fp32 on GPU
            ch_btn: np.ndarray = ch["btn_prob"]  # (M, nb) float32
            m = int(ch_p.shape[0])
            cur = int(min(self.kf_tgt[b], m - 1))
            self.total_ticks[b] += 1
            self.kf_ticks[b] += 1

            # Full-chain CLS check (0.02 ms) so crossing ANY room fade (Courtyard -> Castle -> Painting -> BoB)
            # IMMEDIATELY snaps cur onto the post-fade keyframes! (Never gated on req_tier=3 during intermediate rooms!)
            s_all = (cls_now_all[b : b + 1] @ ch_c.T)[0].cpu().numpy()
            c_tier_b = 99 if cur_tier is None else int(cur_tier[b])
            tier_ok = c_tier_b >= int(self.req_tier[b])
            if tier_ok:
                self.tier_match_ticks[b] += 1
            if c_tier_b >= 2:
                best_k_all = int(np.argmax(s_all))
                snap_thr = 0.52 if tier_ok else 0.58
                if best_k_all > cur and s_all[best_k_all] >= snap_thr:
                    cur = best_k_all
                    self.kf_tgt[b] = cur
                    self.kf_ticks[b] = 0
                    self.esc_flips[b] = 0
                    self.bridge_seq[b] = None

            is_txt = bool(hud["text_box"][b])
            is_fade = bool(obs["is_fade"][b])
            is_mod = is_txt or ((float(obs["sim4"][b]) > 0.985) and (float(obs["depth_mot"][b]) < 0.03) and (not is_fade))
            self.still_age[b] = (self.still_age[b] + 1) if is_mod else 0

            # If currently replaying a short own-experience motor bridge across a door/painting/jump:
            if self.bridge_seq[b] is not None:
                if is_fade:
                    # Crossed the door/painting! Cancel bridge & advance cleanly to post-fade keyframe!
                    self.bridge_seq[b] = None
                    cur = min(m - 1, cur + 1)
                    self.kf_tgt[b] = cur
                    self.kf_ticks[b] = 0
                elif is_txt or (self.still_age[b] >= 5):
                    # Dialog / Star-Select screen inside bridge -> confirm A cleanly!
                    pad[b, 0] = STILL
                    if tick % 3 == 0:
                        pad[b, 1 + self.idx_a] = 1
                    continue
                elif self.bridge_idx[b] < len(self.bridge_seq[b]):
                    b_pad = self.bridge_seq[b][self.bridge_idx[b]]
                    self.bridge_idx[b] += 1
                    pad[b, 0] = b_pad[0]
                    pad[b, 1:] = b_pad[1:] & self.allowed.astype(np.uint8)
                    continue
                else:
                    self.bridge_seq[b] = None
                    cur = min(m - 1, cur + 1)
                    self.kf_tgt[b] = cur
                    self.kf_ticks[b] = 0

            # Check arrival / relocalization against local window [0 .. min(m, cur+2)]
            hi = min(m, cur + 2)
            p_b = obs["p"][b : b + 1].expand(hi, -1, -1)
            _, _, arr_v, conf_v = dense_visual_goal_field(p_b, ch_p[:hi], patch_mean=patch_mean)
            a_r = arr_v.cpu().numpy()
            c_r = conf_v.cpu().numpy()
            s_r = s_all[:hi]

            # Check arrival at final frontier keyframe!
            # Once tier_ok holds (e.g. genuinely inside Castle or BoB!), hand off cleanly to EXPLORE
            # upon exact visual match OR once within 1 kf / 45 ticks inside target tier (never loop at door!).
            final_arr = False
            if tier_ok:
                if cur == m - 1 and (a_r[cur] >= 0.36 or (c_r[cur] >= 0.50 and s_r[cur] >= 0.42)):
                    final_arr = True
                elif cur >= m - 2 and self.kf_ticks[b] >= 45 and (not is_txt):
                    final_arr = True
                elif self.req_tier[b] == 2 and m <= 12 and self.tier_match_ticks[b] >= 80 and (not is_txt):
                    final_arr = True
            if final_arr:
                self.arrived[b] = True
                arrived_now[b] = True
                continue

            # Strict aligned-arrival forward advancement (trigger short <=1.4s interior door/painting fade bridge ONLY when c_tier_b >= 2!)
            if cur < m - 1 and (
                a_r[cur] >= 0.42
                or (a_r[cur + 1] >= 0.40 and s_r[cur + 1] >= 0.45)
                or (s_r[cur] >= 0.72 and c_r[cur] >= 0.56)
            ):
                bridges = ch.get("bridges", None)
                if (
                    c_tier_b >= 2
                    and bridges is not None
                    and cur < len(bridges)
                    and bridges[cur] is not None
                    and self.bridge_done_kf[b] != cur
                ):
                    self.bridge_seq[b] = bridges[cur]
                    self.bridge_idx[b] = 0
                    self.bridge_done_kf[b] = cur
                    b_pad = self.bridge_seq[b][0]
                    self.bridge_idx[b] = 1
                    pad[b, 0] = b_pad[0]
                    pad[b, 1:] = b_pad[1:] & self.allowed.astype(np.uint8)
                    continue
                cur = cur + 1
                self.kf_tgt[b] = cur
                self.kf_ticks[b] = 0
                self.esc_flips[b] = 0
            elif cur > 0:
                # Backward self-healing if Mario fell off a ledge or got knocked back!
                best_prev = int(np.argmax(a_r[:cur]))
                if a_r[best_prev] >= 0.46 and a_r[best_prev] > a_r[cur] + 0.14 and s_r[best_prev] >= 0.45:
                    cur = min(m - 1, best_prev + 1)
                    self.kf_tgt[b] = cur
                    self.kf_ticks[b] = 0

            # Timeout guard: generous budget for multi-room + mountain summit chains!
            max_tot = max(650, m * 120 + 400)
            if self.kf_ticks[b] > 260 or self.total_ticks[b] > max_tot:
                self.gave_up[b] = True
                gave_up_now[b] = True
                continue

            # Compute dense correspondence toward target keyframe cur
            _, gsum, _, conf_t = dense_visual_goal_field(
                obs["p"][b : b + 1],
                ch_p[cur : cur + 1],
                patch_mean=patch_mean,
                d_now=obs["depth_raw"][b : b + 1],
                d_goal=ch_d[cur : cur + 1],
            )
            gs = gsum[0].cpu().numpy()
            conf_cur = float(conf_t.item())

            is_blk = (not is_txt) and (not is_fade) and (
                ((float(obs["sim4"][b]) > 0.95) and (float(obs["depth_mot"][b]) < 0.04))
                or ((float(obs["cos16"][b]) > 0.955) and (float(obs["depth_mot"][b]) < 0.03))
            )
            self.blk_age[b] = (self.blk_age[b] + 1) if is_blk else 0
            if self.blk_age[b] >= 7 and self.esc_left[b] <= 0:
                self.esc_flips[b] += 1
                # Sweep cleanly around fences/doorframes toward open depth (alternating if repeated on same kf)
                go_right = (d_right[b] < d_left[b]) if (self.esc_flips[b] % 2 == 1) else (d_right[b] >= d_left[b])
                self.esc_cell[b] = np.uint8(14 if go_right else 10)
                self.esc_left[b] = 14 if self.esc_flips[b] >= 2 else 10
                self.blk_age[b] = 0
                if cur == 0 and m > 1:
                    self.kf_tgt[b] = 1

            if self.esc_left[b] > 0:
                pad[b, 0] = self.esc_cell[b]
                self.esc_left[b] -= 1
            elif conf_cur < 0.36:
                self.scan_age[b] += 1
                if self.scan_age[b] % 16 == 0 or float(obs["sim4"][b]) > 0.94:
                    self.scan_dir[b] = 1.0 if d_right[b] < d_left[b] else -1.0
                pad[b, 0] = np.uint8(14 if self.scan_dir[b] > 0 else 10)
            else:
                self.scan_age[b] = 0
                cyc_dc = float(gs[0])
                hm_x = float(gs[4])
                turn = float(np.clip(1.6 * hm_x - 3.0 * cyc_dc, -1.0, 1.0))
                fwd = float(np.sqrt(max(0.15, 1.0 - 0.75 * turn * turn)))
                u_des = self.R @ np.array([turn, fwd], dtype=np.float32)
                pad[b, 0] = np.uint8(OUTER32[int(np.argmax(OUTER_UNIT @ u_des))])

            # Dialog/Star-Select dismissal + recorded keyframe-transition button pulses (paintings, ledges, boss grabs!)
            if is_txt or (self.still_age[b] >= 5):
                if tick % 3 == 0:
                    pad[b, 1 + self.idx_a] = 1
            elif conf_cur >= 0.40 or self.blk_age[b] >= 2:
                bp = ch_btn[cur]
                ba = ch.get("btn_any", None)
                for bi in range(self.nb):
                    if not self.allowed[bi]:
                        continue
                    # Replay button pulse if recorded on this transition (catches single-tick painting/ledge jumps!)
                    has_ev = (ba is not None and bool(ba[cur, bi])) or (bp[bi] >= 0.04)
                    if has_ev:
                        # Trigger cleanly on contact/close alignment (never spam dry Courtyard grass!)
                        if bp[bi] >= 0.15 or self.blk_age[b] >= 2 or (cur >= m - 3 and self.req_tier[b] >= 3):
                            period = max(3, int(round(1.0 / max(0.20, min(0.35, float(bp[bi]))))))
                            if (tick + b) % period == 0:
                                pad[b, 1 + bi] = 1

        return pad, arrived_now, gave_up_now
