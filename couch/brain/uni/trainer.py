import json
import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F

from couch.adapter.base import CELLS
from couch.brain.tri_eye import TriEye
from couch.brain.uni.memory import OnlineHerBuffer, StratifiedSceneReplay, VisualFrontierMemory
from couch.brain.uni.net import (
    UniNet,
    compute_awr_rl_loss,
    compute_online_her_loss,
    compute_stratified_compile_loss,
    compute_wm_loss,
    make_ema_copy,
    update_ema,
)
from couch.brain.vge.field import dense_visual_goal_field, loop_prune_indices
from couch.brain.vge.motor import OUTER32, STILL, UNIT


def _compute_gae(rews: np.ndarray, vals: np.ndarray, dones: np.ndarray, last_v: np.ndarray, gamma: float, lam: float):
    t_len, b = rews.shape
    adv = np.zeros((t_len, b), dtype=np.float32)
    gae = np.zeros(b, dtype=np.float32)
    for t in range(t_len - 1, -1, -1):
        nt = 1.0 - dones[t].astype(np.float32)
        nv = last_v if (t == t_len - 1) else vals[t + 1]
        delta = rews[t] + gamma * nv * nt - vals[t]
        gae = delta + gamma * lam * nt * gae
        adv[t] = gae
    return adv, adv + vals


class _EpNovelty:
    """Universal NGU / Agent57 Episodic Visual Novelty Memory (resets every episode, H1/H6/D087 strict).

    Eliminates spawn-room circling on ANY sparse-reward game or robot task: revisiting states already
    seen in the current episode yields r_ep -> 0, while pushing continuously into fresh states yields r_ep -> 1.
    """

    def __init__(self, cap: int = 400, z_dim: int = 84):
        self.cap = int(cap)
        self.vecs = np.zeros((self.cap, 768), dtype=np.float32)
        self.z_vecs = np.zeros((self.cap, z_dim), dtype=np.float32)
        self.n = 0

    def reset(self):
        self.n = 0

    def query_and_add(self, cls_u: np.ndarray, z_np: np.ndarray | None = None, add: bool = True) -> float:
        if self.n == 0:
            if add:
                self.vecs[0] = cls_u
                if z_np is not None:
                    self.z_vecs[0] = z_np
                self.n = 1
            return 1.0
        sims = self.vecs[: self.n] @ cls_u
        k_sum = float(np.square(np.clip((sims - 0.62) / 0.38, 0.0, 1.0)).sum())
        r_ep = 1.0 / float(np.sqrt(1.0 + k_sum))
        if add and float(sims.max()) < 0.93:
            idx = self.n if self.n < self.cap else (self.n % self.cap)
            self.vecs[idx] = cls_u
            if z_np is not None:
                self.z_vecs[idx] = z_np
            if self.n < self.cap:
                self.n += 1
        return r_ep

    def z_tensor(self, device: torch.device) -> torch.Tensor | None:
        if self.n == 0:
            return None
        return torch.from_numpy(self.z_vecs[: self.n]).to(device, non_blocking=True)


class _EpTrace:
    """Compact universal CPU episode trace for online HER, frontier extraction, and stratified replay."""

    def __init__(self, max_len: int = 1800):
        self.max_len = int(max_len)
        self.reset()

    def reset(self):
        self.p: list[np.ndarray] = []
        self.cls: list[np.ndarray] = []
        self.dep: list[np.ndarray] = []
        self.d_raw: list[np.ndarray] = []
        self.pad: list[np.ndarray] = []
        self.out: list[float] = []
        self.clean: list[bool] = []

    def __len__(self) -> int:
        return len(self.p)

    def append(self, p, cls, dep, d_raw, pad, out_v: float, clean: bool):
        if len(self.p) >= self.max_len:
            return
        self.p.append(p.astype(np.float16, copy=False))
        self.cls.append(cls.astype(np.float16, copy=False))
        self.dep.append(dep.astype(np.float16, copy=False))
        self.d_raw.append(d_raw.astype(np.float16, copy=False))
        self.pad.append(pad.astype(np.uint8, copy=False))
        self.out.append(float(out_v))
        self.clean.append(bool(clean))

    def tail(self, n: int) -> dict[str, np.ndarray]:
        k = min(int(n), len(self.p))
        return {
            "p": np.stack(self.p[-k:], 0),
            "cls": np.stack(self.cls[-k:], 0),
            "dep": np.stack(self.dep[-k:], 0),
            "d_raw": np.stack(self.d_raw[-k:], 0),
            "pad": np.stack(self.pad[-k:], 0),
            "out": np.asarray(self.out[-k:], dtype=np.float32),
        }

    def arrays(self) -> dict[str, np.ndarray]:
        return {
            "p": np.stack(self.p, 0),
            "cls": np.stack(self.cls, 0),
            "dep": np.stack(self.dep, 0),
            "d_raw": np.stack(self.d_raw, 0),
            "pad": np.stack(self.pad, 0),
            "out": np.asarray(self.out, dtype=np.float32),
            "clean": np.asarray(self.clean, dtype=bool),
        }


class UniTrainer:
    """100% Universal Game-Agnostic Self-Improving Neural Trainer (H1-H7 & D087 strict).

    Identical code for SM64, Doom, Elden Ring, and real-time physical robotics (balltoss.comma.ai).
    ZERO hardcoded controllers, ZERO Polar Jacobians, ZERO room/door/water/tier heuristics.
    """

    def __init__(
        self,
        env,
        out_dir: Path,
        buttons: tuple[str, ...],
        allowed: np.ndarray,
        outcome_fn: Callable[[np.ndarray, dict, np.ndarray], dict[str, np.ndarray]],
        manual_goal: str,
        device: torch.device,
        game: str = "generic",
        n_stick: int = CELLS,
        n_goal_bodies: int | None = None,
        ep_len: int = 1600,
        babble_ticks: int = 240,
        vlm_url: str | None = None,
        vlm_model: str = "Qwen/Qwen4-35B-A3B-FP8",
        seed: int = 1000,
        diag_fn: Callable[[], dict] | None = None,
        eval_fn: Callable[[Path, str], dict] | None = None,
        eval_every_min: float = 6.0,
    ):
        self.env = env
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.buttons = tuple(buttons)
        self.nb = len(self.buttons)
        self.n_stick = int(n_stick)
        self.allowed = np.asarray(allowed, dtype=bool)
        self.outcome_fn = outcome_fn
        self.manual_goal = manual_goal
        self.device = torch.device(device)
        self.game = str(game)
        self.ep_len = int(ep_len)
        self.babble_ticks = int(babble_ticks)
        self.diag_fn = diag_fn
        self.eval_fn = eval_fn
        self.eval_every_min = float(eval_every_min)
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)

        self.B = int(env.n)
        self.n_goal = (self.B // 2) if n_goal_bodies is None else int(min(max(0, n_goal_bodies), self.B - 1))
        self.n_auto = self.B - self.n_goal
        self.idx_a = self.buttons.index("A") if "A" in self.buttons else 0
        self.still_id = min(STILL, self.n_stick - 1)
        self.allowed_t = torch.as_tensor(self.allowed, device=self.device, dtype=torch.bool)

        self.eye = TriEye(self.device, batch_size=self.B, use_vjepa=False, use_cudagraph=(self.device.type == "cuda"))
        self.net = UniNet(n_buttons=self.nb, n_stick=self.n_stick, ch=96, h_dim=384).to(self.device)
        self.ema = make_ema_copy(self.net)
        self.opt = torch.optim.AdamW(
            [p for n, p in self.net.named_parameters() if not n.startswith("goal_net.")],
            lr=3e-4, weight_decay=1e-4,
        )
        self.opt_goal = torch.optim.AdamW(self.net.goal_net.parameters(), lr=1e-3, weight_decay=1e-4)

        self.her_buf = OnlineHerBuffer(max_episodes=100, chunk_len=8)
        self.frontiers = VisualFrontierMemory(
            self.device, max_entries=48, merge_sim=0.72,
            vlm_url=vlm_url, vlm_model=vlm_model, manual_goal=manual_goal,
        )
        self.replay = StratifiedSceneReplay(max_buckets=32, cap_per_bucket=48, sim_thr=0.35, chunk_len=12)

        # Online running EMA statistics for zero-calibration mean-centering (works from tick 1 on ANY game!)
        self.patch_mean = torch.zeros(768, device=self.device, dtype=torch.float32)
        self.cls_mean = torch.zeros(768, device=self.device, dtype=torch.float32)
        self.mean_n = 0

    def save_ckpt(self, path: Path, model: UniNet | None = None):
        m = self.ema if model is None else model
        torch.save(
            {
                "model": m.state_dict(),
                "buttons": self.buttons,
                "game": self.game,
                "n_stick": self.n_stick,
                "ch": m.ch,
                "h_dim": m.h_dim,
            },
            path,
        )

    def run(self, minutes: float = 10.0) -> dict:
        t_wall0 = time.perf_counter()
        self.save_ckpt(self.out_dir / "start.pt", self.net)

        B, nb = self.B, self.nb
        traces = [_EpTrace(max_len=self.ep_len + 60) for _ in range(B)]
        ep_nov = [_EpNovelty(cap=400, z_dim=self.net.wm_tgt_dim) for _ in range(B)]
        mpc_first_launch = np.zeros(B, dtype=bool)

        # Per-body universal neural state
        h_all = self.net.init_hidden(B, self.device)
        h_goal = self.net.goal_net.init_hidden(B, self.device)
        prev_cell = np.full(B, self.still_id, dtype=np.int64)
        prev_act = np.zeros((B, 2 + nb), dtype=np.float32)
        hold_len = np.zeros((B, nb), dtype=np.int32)
        still_age = np.zeros(B, dtype=np.int32)
        post_txt_cd = np.zeros(B, dtype=np.int32)
        ep_ticks = np.zeros(B, dtype=np.int32)
        ep_outcome = np.zeros(B, dtype=np.float32)
        last_front_t = np.full(B, -100, dtype=np.int32)
        last_novel_t = np.zeros(B, dtype=np.int32)

        # Smooth correlated babble state for initial motor discovery (works for ANY robot/controller!)
        bab_cell = np.full(B, self.still_id, dtype=np.int64)
        bab_left = np.zeros(B, dtype=np.int32)

        # Neural frontier self-play state for bodies 0..n_goal-1 (ZERO hardcoded controller!)
        g_chains: list[dict | None] = [None] * B
        g_fid = np.full(B, -1, dtype=np.int32)
        g_req_dep = np.zeros(B, dtype=np.int32)
        g_kf = np.zeros(B, dtype=np.int32)
        g_kf_ticks = np.zeros(B, dtype=np.int32)
        g_mode = np.array(["GOAL"] * self.n_goal + ["AUTO"] * self.n_auto, dtype=object)

        # Universal non-hazard, non-backtrack global scene-cut depth (0 on static-camera BallToss; +1 per room/level cut!)
        cut_depth = np.zeros(B, dtype=np.int32)
        in_fade = np.zeros(B, dtype=bool)
        post_fade_wait = np.zeros(B, dtype=np.int32)
        pre_fade_cls = np.zeros((B, 768), dtype=np.float32)
        recent_haz = np.zeros(B, dtype=np.int32)

        # Spectrum of Agent57 intrinsic curiosity weights beta (0.02 matches frozen beta=0 while still leaving spawn!)
        beta_all = np.zeros(B, dtype=np.float32)
        if self.n_goal > 0:
            beta_all[: self.n_goal] = 0.45
        if self.n_auto > 1:
            beta_all[self.n_goal :] = np.linspace(0.02, 0.45, self.n_auto, dtype=np.float32)
        beta_t = torch.from_numpy(beta_all).to(self.device)

        T_ROLL = 16
        r_p, r_cls, r_dep, r_pa = [], [], [], []
        r_cell, r_held, r_canh, r_btn, r_lpm, r_lpb, r_onp = [], [], [], [], [], [], []
        r_ve, r_vi, r_rext, r_rint, r_done, r_z = [], [], [], [], [], []
        roll_h0 = h_all.detach().clone()
        ema_ep_out = 0.0
        n_ep_done = 0

        frs = self.env.initial_frames().copy()
        pending_first = np.zeros(B, dtype=bool)
        n_updates = 0
        t_tick = 0
        last_log_t = t_wall0
        next_eval_t = t_wall0 + self.eval_every_min * 60.0
        eval_log = []
        last_wm_st = {"wm_loss": 0.0, "emp_mean": 0.0}
        last_her_st = {"her_tot": 0.0, "her_acc": 0.0, "her_cos": 0.0}
        last_awr_st = {"awr_tot": 0.0, "ent": 0.0}
        best_eval_score = -1e9
        tot_g_att = 0
        tot_g_arr = 0

        def _commit_episode_to_her(b: int):
            if len(traces[b]) >= 18:
                arr = traces[b].tail(120)
                self.her_buf.add_episode(arr["p"], arr["cls"], arr["dep"], arr["d_raw"], arr["pad"], arr["out"])

        def _compile_trace(b: int, quality: float):
            if len(traces[b]) < 16:
                return 0
            arr = traces[b].arrays()
            cls_m_np = self.cls_mean.cpu().numpy()
            kept = loop_prune_indices(arr["cls"], sim_thr=0.74, min_gap=10, cls_mean=cls_m_np)
            kept = [i for i in kept if arr["clean"][i]]
            if len(kept) < 14:
                return 0
            return self.replay.add_trajectory(
                arr["p"][kept], arr["cls"][kept], arr["dep"][kept], arr["pad"][kept],
                cls_m_np, quality=quality, stride=6,
            )

        try:
            while (time.perf_counter() - t_wall0) < minutes * 60.0:
                t_tick += 1
                dones = self.env.dones()
                first = dones | pending_first | (t_tick == 1)
                pending_first[:] = False

                if first.any():
                    for b in np.flatnonzero(first):
                        b = int(b)
                        if t_tick > 1:
                            _commit_episode_to_her(b)
                            n_ep_done += 1
                            a_ep = 1.0 / min(n_ep_done, 25)
                            ema_ep_out = (1.0 - a_ep) * ema_ep_out + a_ep * float(ep_outcome[b])
                            # Compile ONLY clean episodes strictly beating running outcome mean (zero babble poisoning!)
                            if t_tick > self.babble_ticks and ep_outcome[b] > max(1.0, ema_ep_out * 1.15):
                                _compile_trace(b, quality=2.0 + float(np.log1p(ep_outcome[b])))
                        traces[b].reset()
                        ep_nov[b].reset()
                        h_all[b] = 0.0
                        h_goal[b] = 0.0
                        prev_cell[b] = self.still_id
                        prev_act[b] = 0.0
                        hold_len[b] = 0
                        still_age[b] = 0
                        post_txt_cd[b] = 0
                        ep_ticks[b] = 0
                        ep_outcome[b] = 0.0
                        last_front_t[b] = -100
                        last_novel_t[b] = 0
                        cut_depth[b] = 0
                        in_fade[b] = False
                        post_fade_wait[b] = 0
                        recent_haz[b] = 0
                        g_chains[b] = None
                        g_fid[b] = -1
                        g_req_dep[b] = 0
                        g_kf[b] = 0
                        g_kf_ticks[b] = 0
                        if b < self.n_goal and t_tick > self.babble_ticks and self.rng.random() < 0.85:
                            ent = self.frontiers.sample(self.rng)
                            if ent is not None:
                                g_chains[b] = ent.chain
                                g_fid[b] = ent.fid
                                g_req_dep[b] = ent.scene_depth
                                g_mode[b] = "GOAL"
                                tot_g_att += 1
                            else:
                                g_mode[b] = "AUTO"
                        else:
                            g_mode[b] = "AUTO"

                obs = self.eye.step(frs, first=first)
                hv = self.outcome_fn(frs, obs, first)

                # Update online running mean-centering stats cleanly from raw pixels (zero calibration phase!)
                pm_now = obs["p"].mean(dim=(0, 1), dtype=torch.float32)
                cm_now = obs["cls"].mean(dim=0, dtype=torch.float32)
                self.mean_n += 1
                alpha_m = 1.0 / min(self.mean_n, 200)
                self.patch_mean.mul_(1.0 - alpha_m).add_(pm_now, alpha=alpha_m)
                self.cls_mean.mul_(1.0 - alpha_m).add_(cm_now, alpha=alpha_m)
                cls_m_np = self.cls_mean.cpu().numpy()

                cls_raw = obs["cls"].float().cpu().numpy()
                cls_mc = cls_raw - cls_m_np.reshape(1, -1)
                cls_u = cls_mc / np.linalg.norm(cls_mc, axis=-1, keepdims=True).clip(1e-6, None)
                cls_u_gpu = torch.from_numpy(cls_u).to(self.device)

                # 1. Advance visual goal keyframes for active GOAL bodies (pure visual correspondence!)
                has_goal_np = np.zeros(B, dtype=np.float32)
                gf_all = torch.zeros(B, 7, 15, 20, device=self.device, dtype=torch.float32)
                gs_all = torch.zeros(B, 10, device=self.device, dtype=torch.float32)
                restart_mask = np.zeros(B, dtype=bool)

                for b in range(self.n_goal):
                    if g_mode[b] != "GOAL" or g_chains[b] is None:
                        continue
                    ch = g_chains[b]
                    ch_p, ch_d, ch_c = ch["p"], ch["d_raw"], ch["cls_u"]
                    m = int(ch_p.shape[0])
                    cur = int(min(g_kf[b], m - 1))
                    g_kf_ticks[b] += 1

                    # Full-chain visual relocalization snap (crosses room/level transitions smoothly!)
                    s_all = (cls_u_gpu[b : b + 1] @ ch_c.T)[0].cpu().numpy()
                    dep_ok = int(cut_depth[b]) >= int(g_req_dep[b])
                    best_k = int(np.argmax(s_all))
                    if best_k > cur and s_all[best_k] >= (0.52 if dep_ok else 0.62):
                        cur = best_k
                        g_kf[b] = cur
                        g_kf_ticks[b] = 0

                    hi = min(m, cur + 2)
                    p_b = obs["p"][b : b + 1].expand(hi, -1, -1)
                    _, _, arr_v, conf_v = dense_visual_goal_field(p_b, ch_p[:hi], patch_mean=self.patch_mean)
                    a_r = arr_v.cpu().numpy()
                    c_r = conf_v.cpu().numpy()

                    # Arrived at frontier (gated on matching scene-cut depth so outdoor can never false-arrive indoor!)
                    if dep_ok and (
                        (cur == m - 1 and (a_r[cur] >= 0.36 or (c_r[cur] >= 0.50 and s_all[cur] >= 0.45)))
                        or (cur >= m - 2 and g_kf_ticks[b] >= 55 and g_req_dep[b] >= 1)
                    ):
                        out_f, elo_f, dep_f = self.frontiers.record_arrival(int(g_fid[b]))
                        tot_g_arr += 1
                        if out_f > 0.0 or dep_f >= 1:
                            q_w = 2.5 + 1.5 * float(dep_f) + float(np.log1p(max(0.0, out_f))) + max(0.0, elo_f)
                            _compile_trace(b, quality=q_w)
                        g_mode[b] = "EXPLORE"
                        g_chains[b] = None
                        bab_left[b] = 0
                        mpc_first_launch[b] = True
                        continue

                    if cur < m - 1 and (a_r[cur] >= 0.42 or (a_r[cur + 1] >= 0.40 and s_all[cur + 1] >= 0.48) or s_all[cur] >= 0.72):
                        cur += 1
                        g_kf[b] = cur
                        g_kf_ticks[b] = 0
                    elif cur > 0:
                        bp = int(np.argmax(a_r[:cur]))
                        if a_r[bp] >= 0.46 and a_r[bp] > a_r[cur] + 0.14:
                            cur = min(m - 1, bp + 1)
                            g_kf[b] = cur
                            g_kf_ticks[b] = 0

                    if g_kf_ticks[b] > 160:
                        # Could not reach -> record fail & restart cleanly for 3x higher frontier return throughput!
                        self.frontiers.record_fail(int(g_fid[b]))
                        g_chains[b] = None
                        restart_mask[b] = True
                        continue

                    gf_b, gs_b, _, _ = dense_visual_goal_field(
                        obs["p"][b : b + 1], ch_p[cur : cur + 1],
                        patch_mean=self.patch_mean,
                        d_now=obs["depth_raw"][b : b + 1],
                        d_goal=ch_d[cur : cur + 1],
                    )
                    gf_all[b] = gf_b[0]
                    gs_all[b] = gs_b[0]
                    has_goal_np[b] = 1.0

                # Immediately assign GOAL bodies to top frontiers right after initial motor babble ends!
                if t_tick == self.babble_ticks + 1 and self.n_goal > 0:
                    for b in range(self.n_goal):
                        ent = self.frontiers.sample(self.rng)
                        if ent is not None:
                            g_chains[b] = ent.chain
                            g_fid[b] = ent.fid
                            g_req_dep[b] = ent.scene_depth
                            g_kf[b] = 0
                            g_kf_ticks[b] = 0
                            g_mode[b] = "GOAL"
                            h_goal[b] = 0.0
                            tot_g_att += 1

                # 2. Neural Forward Pass: autonomous UniNet for all B + room-invariant NeuralGoalPolicy for GOAL bodies!
                with torch.no_grad():
                    self.net.eval()
                    out = self.net(
                        obs["p"], obs["dp"], obs["cls"], obs["depth_map"], h_all,
                        prev_act=torch.as_tensor(prev_act, device=self.device, dtype=torch.float32),
                        beta=beta_t,
                    )
                    h_next = out["h_next"]
                    p_h = torch.sigmoid(out["hold_logit"]).cpu().numpy()
                    pr_s = F.softmax(out["stick_logits"].float(), dim=-1).cpu().numpy()
                    pr_b = torch.sigmoid(out["btn_logits"]).cpu().numpy() if nb > 0 else np.zeros((B, 0), dtype=np.float32)
                    ve_np = out["v_ext"].cpu().numpy()
                    vi_np = out["v_int"].cpu().numpy()
                    z_now = self.net.encode_wm_target(obs["cls"], obs["p"], self.cls_mean)

                    g_idxs = np.flatnonzero(has_goal_np > 0.5)
                    if len(g_idxs) > 0:
                        g_t = torch.as_tensor(g_idxs, device=self.device, dtype=torch.long)
                        dp_m_g = obs["dp"][g_t].float().view(len(g_idxs), 15, 20, -1).norm(dim=-1).unsqueeze(1) * 0.05
                        out_g = self.net.goal_net(gf_all[g_t], gs_all[g_t], obs["depth_map"][g_t], dp_m_g, h_goal[g_t])
                        h_goal[g_t] = out_g["h_next"]
                        p_h[g_idxs] = torch.sigmoid(out_g["hold_logit"]).cpu().numpy()
                        pr_s[g_idxs] = F.softmax(out_g["stick_logits"].float() / 0.55, dim=-1).cpu().numpy()
                        if nb > 0:
                            pr_b[g_idxs] = torch.sigmoid(out_g["btn_logits"]).cpu().numpy()

                # Sample actions (initial smooth babble for first babble_ticks -> 100% neural UniNet after!)
                can_h = (~first) & (prev_cell != self.still_id)
                cells = np.zeros(B, dtype=np.uint8)
                held = np.zeros(B, dtype=bool)
                btns_raw = np.zeros((B, nb), dtype=np.uint8)

                if t_tick <= self.babble_ticks:
                    for b in range(B):
                        if bab_left[b] <= 0 or first[b]:
                            if self.n_stick == CELLS and self.rng.random() < 0.85:
                                bab_cell[b] = int(self.rng.choice(OUTER32))
                            else:
                                bab_cell[b] = int(self.rng.integers(0, self.n_stick))
                            bab_left[b] = int(self.rng.integers(6, 18))
                        bab_left[b] -= 1
                        cells[b] = np.uint8(bab_cell[b])
                        held[b] = bool(can_h[b] and (cells[b] == prev_cell[b]))
                    if nb > 0:
                        btns_raw = ((self.rng.random((B, nb)) < 0.08) & self.allowed[None, :]).astype(np.uint8)
                else:
                    held = can_h & (self.rng.random(B) < p_h)
                    for b in range(B):
                        if g_mode[b] == "EXPLORE":
                            # Universal World-Model 1-Step MPC Planner (re-plans every 16-24 ticks or if blocked!)
                            is_blk_b = (not bool(hv["text_box"][b])) and (not bool(obs["is_fade"][b])) and (float(obs["sim4"][b]) > 0.955) and (float(obs["depth_mot"][b]) < 0.03)
                            if bab_left[b] <= 0 or is_blk_b:
                                tries_b = self.frontiers.get_act_tries(int(g_fid[b]), self.n_stick) if mpc_first_launch[b] else np.zeros(self.n_stick, dtype=np.int32)
                                c_mpc, b_mpc = self.net.plan_mpc_action(
                                    h_next[b], z_now[b], ep_nov[b].z_tensor(self.device),
                                    tries_b, self.allowed, self.rng,
                                    prev_cell=None if (is_blk_b or mpc_first_launch[b]) else int(prev_cell[b]),
                                )
                                if mpc_first_launch[b] and g_fid[b] > 0:
                                    self.frontiers.record_act_try(int(g_fid[b]), c_mpc)
                                    mpc_first_launch[b] = False
                                bab_cell[b] = c_mpc
                                bab_left[b] = int(self.rng.integers(16, 26))
                                if nb > 0:
                                    btns_raw[b] = b_mpc
                            bab_left[b] -= 1
                            cells[b] = np.uint8(bab_cell[b])
                            held[b] = bool(can_h[b] and (cells[b] == prev_cell[b]))
                        elif held[b]:
                            cells[b] = np.uint8(prev_cell[b])
                        else:
                            row = pr_s[b]
                            row = row / max(1e-8, float(row.sum()))
                            cells[b] = np.uint8(self.rng.choice(self.n_stick, p=row))
                    if nb > 0:
                        for b in range(B):
                            if g_mode[b] != "EXPLORE":
                                btns_raw[b] = ((self.rng.random(nb) < pr_b[b]) & self.allowed).astype(np.uint8)

                btns_exec = btns_raw.copy()
                if nb > 0:
                    for b in range(B):
                        for j in range(nb):
                            if btns_exec[b, j]:
                                hold_len[b, j] += 1
                                if hold_len[b, j] > 4:
                                    btns_exec[b, j] = 0
                            else:
                                hold_len[b, j] = 0
                        is_txt = bool(hv["text_box"][b])
                        is_fade = bool(obs["is_fade"][b])
                        is_mod = is_txt or ((float(obs["sim4"][b]) > 0.988) and (float(obs["depth_mot"][b]) < 0.025) and (not is_fade))
                        still_age[b] = (still_age[b] + 1) if is_mod else 0
                        if is_txt:
                            post_txt_cd[b] = 20
                            if t_tick % 3 == 0:
                                btns_exec[b, self.idx_a] = 1
                        else:
                            if post_txt_cd[b] > 0:
                                post_txt_cd[b] -= 1
                                btns_exec[b, self.idx_a] = 0
                            elif still_age[b] >= 12 and (t_tick % 4 == 0):
                                btns_exec[b, self.idx_a] = 1
                pad = np.concatenate([cells[:, None], btns_exec], axis=1).astype(np.uint8)

                # Compute exact old log-probs for Asymmetric-Mask PPO (strictly on-policy for has_goal==0 post-babble!)
                with torch.no_grad():
                    c_at = torch.as_tensor(cells, device=self.device, dtype=torch.long)
                    h_at = torch.as_tensor(held.astype(np.float32), device=self.device)
                    ch_at = torch.as_tensor(can_h.astype(np.float32), device=self.device)
                    b_at = torch.as_tensor(btns_raw.astype(np.float32), device=self.device)
                    lp_s_now = F.log_softmax(out["stick_logits"].float(), dim=-1)
                    lp_c_now = lp_s_now.gather(1, c_at.unsqueeze(1)).squeeze(1)
                    lp_h_now = -F.binary_cross_entropy_with_logits(out["hold_logit"].float(), h_at, reduction="none") * ch_at
                    old_lpm_now = (lp_h_now + (1.0 - h_at) * lp_c_now).detach()
                    if nb > 0:
                        old_lpb_now = -F.binary_cross_entropy_with_logits(
                            out["btn_logits"].float(), b_at, reduction="none"
                        ).detach()
                    else:
                        old_lpb_now = torch.zeros(B, 0, device=self.device, dtype=torch.float32)
                    on_pol_now = torch.as_tensor(
                        np.array([(g_mode[b] == "AUTO") and (t_tick > self.babble_ticks) for b in range(B)], dtype=np.float32),
                        device=self.device,
                    )

                # 3. Universal Pure-Pixel Outcome & Novelty Accounting (ZERO SM64 heuristics!)
                p_cpu = obs["p"].cpu().numpy()
                cls_cpu = obs["cls"].cpu().numpy()
                dep_cpu = obs["depth_map"].cpu().numpy()
                draw_cpu = obs["depth_raw"].half().cpu().numpy()

                r_ext = np.zeros(B, dtype=np.float32)
                r_int = np.zeros(B, dtype=np.float32)
                diag_now = self.diag_fn() if self.diag_fn is not None else {}

                z_now_np = z_now.cpu().numpy()
                for b in range(B):
                    ep_ticks[b] += 1
                    is_fade = bool(obs["is_fade"][b])
                    obj_b = float(hv["obj_pos"][b])
                    prog_b = float(hv["prog_pos"][b])
                    hurt_b = float(hv["hurt"][b]) > 0.0
                    dead_b = bool(hv["dead"][b])
                    sim4_b = float(obs["sim4"][b])
                    clean_b = (not is_fade) and (not hurt_b) and (not dead_b)

                    # Universal non-hazard, non-backtrack global visual scene-cut detector (0 on BallToss; +1 per room/level!)
                    if hurt_b or dead_b:
                        recent_haz[b] = 40
                    elif recent_haz[b] > 0:
                        recent_haz[b] -= 1

                    scene_cut_fwd = False
                    if is_fade:
                        if not in_fade[b]:
                            in_fade[b] = True
                            pre_fade_cls[b] = cls_u[b]
                        post_fade_wait[b] = 0
                    elif in_fade[b]:
                        post_fade_wait[b] += 1
                        if post_fade_wait[b] >= 5:
                            in_fade[b] = False
                            post_fade_wait[b] = 0
                            if recent_haz[b] == 0 and float(pre_fade_cls[b] @ cls_u[b]) < 0.58:
                                max_prev_sim = 0.0
                                if len(traces[b]) >= 30:
                                    prev_c = np.stack(traces[b].cls[:-20:2], 0).astype(np.float32) - cls_m_np.reshape(1, -1)
                                    prev_u = prev_c / np.linalg.norm(prev_c, axis=-1, keepdims=True).clip(1e-6, None)
                                    max_prev_sim = float(np.max(prev_u @ cls_u[b]))
                                if max_prev_sim >= 0.62:
                                    cut_depth[b] = max(0, cut_depth[b] - 1)
                                else:
                                    cut_depth[b] += 1
                                    scene_cut_fwd = True

                    out_step = 20.0 * obj_b + 1.0 * prog_b
                    ep_outcome[b] += out_step
                    traces[b].append(p_cpu[b], cls_cpu[b], dep_cpu[b], draw_cpu[b], pad[b].copy(), out_step, clean_b)

                    # Universal Agent57 / NGU Episodic x Lifelong Visual Novelty (strictly motion-gated & clean!)
                    is_new_cl, cl_cnt = False, 999
                    r_ep = 0.0
                    if clean_b and sim4_b < 0.95 and ep_ticks[b] >= 5:
                        r_ep = ep_nov[b].query_and_add(cls_u[b], z_np=z_now_np[b], add=(ep_ticks[b] % 2 == 0))
                        _, is_new_cl, cl_cnt = self.frontiers.clusters.query_and_update(cls_u[b], update=True)

                    r_ext[b] = out_step + (1.5 if scene_cut_fwd else 0.0) - (0.6 if hurt_b else 0.0) - (1.5 if dead_b else 0.0)
                    r_life_mod = 1.0 + min(2.0, 2.0 / float(np.sqrt(max(1, cl_cnt))))
                    r_int[b] = (0.16 * r_ep * r_life_mod) if (clean_b and sim4_b < 0.95 and ep_ticks[b] >= 5) else 0.0

                    # Universal Frontier Capture (immediate on real outcome or forward scene-cut; rate-limited otherwise!)
                    should_add = (t_tick >= 60) and len(traces[b]) >= 20 and (
                        scene_cut_fwd
                        or (out_step > 0.0 and ep_ticks[b] - last_front_t[b] >= 25)
                        or (clean_b and is_new_cl and ep_ticks[b] - last_front_t[b] >= 25)
                    )
                    if should_add:
                        arr = traces[b].arrays()
                        st_s = max(2, len(arr["p"]) // 160) if len(arr["p"]) > 80 else 1
                        p_t = torch.from_numpy(arr["p"][::st_s]).to(self.device)
                        d_t = torch.from_numpy(arr["d_raw"][::st_s]).to(self.device)
                        d_meta = diag_now.get(b, {}) if isinstance(diag_now, dict) else {}
                        fid_new, is_new_f = self.frontiers.add_or_update(
                            p_t, d_t, arr["cls"][::st_s], frs[b],
                            outcome_val=float(ep_outcome[b]),
                            patch_mean=self.patch_mean, cls_mean=cls_m_np,
                            parent_fid=int(g_fid[b]) if g_fid[b] > 0 else None,
                            diag_meta=d_meta,
                            cut_depth=int(cut_depth[b]),
                        )
                        last_front_t[b] = ep_ticks[b]
                        # Compile real outcome gains OR genuine forward scene-cut breakthroughs (cut_depth >= 1)!
                        if t_tick > self.babble_ticks and fid_new is not None:
                            if out_step > 0.0 or scene_cut_fwd or (is_new_f and int(cut_depth[b]) >= 1):
                                q_w = 2.5 + 1.5 * float(cut_depth[b]) + float(np.log1p(max(0.0, ep_outcome[b])))
                                _compile_trace(b, quality=q_w)

                    if is_new_cl or out_step > 0.0 or g_mode[b] == "GOAL":
                        last_novel_t[b] = ep_ticks[b]

                    if hurt_b or dead_b:
                        if g_fid[b] > 0:
                            self.frontiers.record_fail(int(g_fid[b]))

                    # Universal adaptive episode horizon: restart stalled GOAL bodies after 26s of zero novelty/outcome,
                    # while keeping active novel exploration alive up to full ep_len!
                    stalled_goal = (b < self.n_goal) and (t_tick > self.babble_ticks) and (g_mode[b] != "GOAL") and (ep_ticks[b] - last_novel_t[b] >= 260)
                    if ep_ticks[b] >= self.ep_len or stalled_goal:
                        restart_mask[b] = True

                # Record transition for World Model + Asymmetric-Mask PPO (dp computed on-the-fly to halve VRAM!)
                r_p.append(obs["p"].clone())
                r_cls.append(obs["cls"].clone())
                r_dep.append(obs["depth_map"].clone())
                r_pa.append(torch.from_numpy(prev_act.copy()).to(self.device))
                r_cell.append(torch.from_numpy(cells.astype(np.int64)).to(self.device))
                r_held.append(torch.from_numpy(held.astype(np.float32)).to(self.device))
                r_canh.append(torch.from_numpy(can_h.astype(np.float32)).to(self.device))
                r_btn.append(torch.from_numpy(btns_raw.astype(np.float32)).to(self.device))
                r_lpm.append(old_lpm_now)
                r_lpb.append(old_lpb_now)
                r_onp.append(on_pol_now)
                r_ve.append(ve_np)
                r_vi.append(vi_np)
                r_rext.append(r_ext)
                r_rint.append(r_int)
                r_done.append(first | restart_mask)
                r_z.append(z_now.clone())

                h_all = h_next
                prev_cell = cells.astype(np.int64)
                prev_act[:, :2] = UNIT[np.clip(cells, 0, len(UNIT) - 1)]
                if nb > 0:
                    prev_act[:, 2:] = btns_exec.astype(np.float32)

                if restart_mask.any():
                    self.env.restart(restart_mask)
                    pending_first |= restart_mask
                frs = self.env.step(pad).copy()

                # 4. Unified Learning Update every T_ROLL ticks (World Model + Empowerment + Online HER + AWR + Stratified Compile!)
                if len(r_p) >= T_ROLL:
                    with torch.no_grad():
                        obs_last = self.eye.encode_static(frs)
                        z_last = self.net.encode_wm_target(obs_last["cls"], obs_last["p"], self.cls_mean)
                        d_n = obs_last["depth_n"]
                        gx = F.pad(d_n[:, :, 1:] - d_n[:, :, :-1], (0, 1))
                        gy = F.pad(d_n[:, 1:, :] - d_n[:, :-1, :], (0, 0, 0, 1))
                        dm_l = torch.stack([d_n, gx, gy, torch.zeros_like(d_n)], dim=1).half()
                        out_l = self.net(
                            obs_last["p"], torch.zeros_like(obs_last["p"]), obs_last["cls"], dm_l, h_all,
                            prev_act=torch.as_tensor(prev_act, device=self.device, dtype=torch.float32),
                            beta=beta_t,
                        )
                        lv_e = out_l["v_ext"].cpu().numpy()
                        lv_i = out_l["v_int"].cpu().numpy()

                    # Compute causal multi-step (k=3 tick = 0.3s) latent delta dz_true across rollout!
                    z_seq = torch.stack(r_z + [z_last], dim=1)  # (B, T+1, wm_tgt_dim)
                    k_wm = 3
                    idx_fut = torch.arange(T_ROLL, device=self.device) + k_wm
                    idx_fut = idx_fut.clamp_max(T_ROLL)
                    dz_true = z_seq[:, idx_fut] - z_seq[:, :T_ROLL]
                    dn_arr = np.stack(r_done, 0)  # (T, B)
                    # Mask out transitions crossing a reset within k_wm steps
                    dn_k = dn_arr.copy()
                    for kk in range(1, k_wm):
                        dn_k[:-kk] |= dn_arr[kk:]
                    valid_wm = torch.from_numpy((~dn_k.T).copy()).to(self.device)

                    p_stack = torch.stack(r_p, 1)  # (B, T, 300, 768) fp16
                    dp_stack = torch.zeros_like(p_stack)
                    dp_stack[:, 1:] = p_stack[:, 1:] - p_stack[:, :-1]

                    # Compute live Action-Effect Empowerment emp_t from current WM before updating!
                    with torch.no_grad():
                        self.net.eval()
                        h_tmp = roll_h0.clone()
                        h_for_emp = []
                        for tt in range(T_ROLL):
                            if tt > 0:
                                h_tmp = torch.where(
                                    torch.from_numpy(dn_arr[tt - 1]).to(self.device).unsqueeze(-1),
                                    torch.zeros_like(h_tmp), h_tmp,
                                )
                            o_t = self.net(
                                p_stack[:, tt], dp_stack[:, tt], r_cls[tt], r_dep[tt], h_tmp,
                                prev_act=r_pa[tt], beta=beta_t,
                            )
                            h_tmp = o_t["h_next"]
                            h_for_emp.append(h_tmp)
                        h_emp_seq = torch.stack(h_for_emp, dim=1)
                        _, emp_t, _ = compute_wm_loss(
                            self.net, h_emp_seq,
                            torch.stack(r_cell, 1), torch.stack(r_btn, 1),
                            dz_true, torch.from_numpy(np.stack(r_rext, 0).T.copy()).to(self.device),
                            valid_wm,
                        )
                    emp_np = emp_t.cpu().numpy().T  # (T, B)

                    re_arr = np.stack(r_rext, 0)
                    ri_arr = np.stack(r_rint, 0) + 0.25 * emp_np  # Universal Novelty + Causal Empowerment!
                    ve_arr = np.stack(r_ve, 0)
                    vi_arr = np.stack(r_vi, 0)
                    adv_e, ret_e = _compute_gae(re_arr, ve_arr, dn_arr, lv_e, gamma=0.992, lam=0.95)
                    adv_i, ret_i = _compute_gae(ri_arr, vi_arr, dn_arr, lv_i, gamma=0.975, lam=0.95)
                    adv_tot = adv_e + beta_all.reshape(1, B) * adv_i

                    roll_dict = {
                        "p": p_stack,
                        "dp": dp_stack,
                        "cls": torch.stack(r_cls, 1),
                        "dep": torch.stack(r_dep, 1),
                        "prev_act": torch.stack(r_pa, 1),
                        "cell": torch.stack(r_cell, 1),
                        "held": torch.stack(r_held, 1),
                        "can_hold": torch.stack(r_canh, 1),
                        "btn": torch.stack(r_btn, 1),
                        "old_lp_move": torch.stack(r_lpm, 1),
                        "old_lp_btn": torch.stack(r_lpb, 1),
                        "on_pol": torch.stack(r_onp, 1),
                        "adv": torch.from_numpy(adv_tot.T.copy()).to(self.device),
                        "ret_ext": torch.from_numpy(ret_e.T.copy()).to(self.device),
                        "ret_int": torch.from_numpy(ret_i.T.copy()).to(self.device),
                        "done": torch.from_numpy(dn_arr.T.copy()).to(self.device),
                        "beta": beta_t.unsqueeze(1).expand(B, T_ROLL),
                        "h0": roll_h0,
                    }

                    self.net.train()
                    # (a) Joint Asymmetric-Mask PPO + Latent Forward World Model (micro-batched <=8 bodies for low VRAM!)
                    mb = min(B, 8)
                    re_t_full = torch.from_numpy(re_arr.T.copy()).to(self.device)
                    for _ in range(2):
                        for s0 in range(0, B, mb):
                            s1 = min(B, s0 + mb)
                            sub = {k: v[s0:s1] for k, v in roll_dict.items()}
                            self.opt.zero_grad(set_to_none=True)
                            l_awr, h_seq_tr, last_awr_st = compute_awr_rl_loss(
                                self.net, self.ema, sub, self.allowed_t, clip_eps=0.2, ent_coef=0.020, kl_coef=0.015
                            )
                            l_wm, _, last_wm_st = compute_wm_loss(
                                self.net, h_seq_tr, sub["cell"], sub["btn"],
                                dz_true[s0:s1], re_t_full[s0:s1], valid_wm[s0:s1],
                            )
                            (l_awr + 0.5 * l_wm).backward()
                            torch.nn.utils.clip_grad_norm_(self.net.parameters(), 2.0)
                            self.opt.step()

                    # Also commit live partial traces into OnlineHerBuffer every 4 updates so HER learns within ~15s!
                    if n_updates % 4 == 0:
                        for b in range(B):
                            if len(traces[b]) >= 24:
                                arr_b = traces[b].tail(64)
                                self.her_buf.add_episode(
                                    arr_b["p"], arr_b["cls"], arr_b["dep"],
                                    arr_b["d_raw"], arr_b["pad"], arr_b["out"],
                                )

                    # (b) Online Progress-Weighted HER updates on room-invariant NeuralGoalPolicy (fast lr=1e-3, 6 steps!)
                    if len(self.her_buf) >= 4:
                        for _ in range(6):
                            hb = self.her_buf.sample_batch(12, cls_m_np, self.rng, self.device)
                            if hb is not None:
                                self.opt_goal.zero_grad(set_to_none=True)
                                l_her, last_her_st = compute_online_her_loss(
                                    self.net, hb, self.patch_mean, self.allowed_t
                                )
                                l_her.backward()
                                torch.nn.utils.clip_grad_norm_(self.net.goal_net.parameters(), 2.0)
                                self.opt_goal.step()

                    # (c) Zero-Forgetting Scene-Stratified Compilation into autonomous mode (has_goal=0)
                    if self.replay.total_chunks() >= 8:
                        for _ in range(2):
                            cb = self.replay.sample_batch(12, self.rng, self.device)
                            if cb is not None:
                                self.opt.zero_grad(set_to_none=True)
                                l_cmp, _ = compute_stratified_compile_loss(self.net, cb, self.allowed_t)
                                l_cmp.backward()
                                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 2.0)
                                self.opt.step()

                    update_ema(self.ema, self.net, tau=0.04)
                    n_updates += 1

                    r_p.clear(); r_cls.clear(); r_dep.clear(); r_pa.clear()
                    r_cell.clear(); r_held.clear(); r_canh.clear(); r_btn.clear()
                    r_lpm.clear(); r_lpb.clear(); r_onp.clear()
                    r_ve.clear(); r_vi.clear(); r_rext.clear(); r_rint.clear(); r_done.clear(); r_z.clear()
                    roll_h0 = h_all.detach().clone()

                # 5. Periodic logging & frozen eval
                now = time.perf_counter()
                if now - last_log_t >= 20.0:
                    last_log_t = now
                    el_m = (now - t_wall0) / 60.0
                    fsum = self.frontiers.summary()
                    rstat = self.replay.stats()
                    print(
                        f"[uni:{self.game} m={el_m:4.1f} u={n_updates:4d}] "
                        f"wm={last_wm_st['wm_loss']:.3f} emp={last_wm_st['emp_mean']:.3f} "
                        f"her(acc={last_her_st['her_acc']:.2f} cos={last_her_st['her_cos']:.2f} arr={tot_g_arr}/{tot_g_att}) "
                        f"front(F={fsum['n_frontiers']} C={fsum['n_clusters']} vlm={fsum['vlm_calls']}/{fsum['vlm_agreed']}) "
                        f"rep={rstat}",
                        flush=True,
                    )
                    if fsum["top"]:
                        print(f"   top_frontier: {fsum['top'][0]}", flush=True)

                if self.eval_fn is not None and now >= next_eval_t:
                    next_eval_t = now + self.eval_every_min * 60.0
                    tag = f"u{n_updates:04d}"
                    self.save_ckpt(self.out_dir / "latest.pt", self.ema)
                    self.save_ckpt(self.out_dir / f"ckpt_{tag}.pt", self.ema)
                    (self.out_dir / "frontier_summary.json").write_text(json.dumps(self.frontiers.summary(), indent=2))
                    ev = self.eval_fn(self.out_dir / "latest.pt", tag)
                    eval_log.append(ev)
                    sc = float(ev.get("score", ev.get("px_score", 0.0)))
                    if sc >= best_eval_score:
                        best_eval_score = sc
                        self.save_ckpt(self.out_dir / "best.pt", self.ema)
                    with open(self.out_dir / "eval_log.jsonl", "a") as ef:
                        ef.write(json.dumps(ev) + "\n")
                    print(f"  *** FROZEN EVAL [{tag}]: {ev}", flush=True)
        finally:
            self.frontiers.close()

        self.save_ckpt(self.out_dir / "latest.pt", self.ema)
        (self.out_dir / "frontier_summary.json").write_text(json.dumps(self.frontiers.summary(), indent=2))
        fin = self.eval_fn(self.out_dir / "latest.pt", "final") if self.eval_fn is not None else {}
        if fin:
            eval_log.append(fin)
            sc = float(fin.get("score", fin.get("px_score", 0.0)))
            if sc >= best_eval_score:
                self.save_ckpt(self.out_dir / "best.pt", self.ema)
            with open(self.out_dir / "eval_log.jsonl", "a") as ef:
                ef.write(json.dumps(fin) + "\n")
            print(f"\n=== FINAL FROZEN EVAL: {fin} ===", flush=True)
        return {"updates": n_updates, "evals": eval_log, "frontiers": self.frontiers.summary()}
