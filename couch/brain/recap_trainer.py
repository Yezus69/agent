from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import base64
import cv2
import numpy as np
import requests
import torch
import torch.nn.functional as F

from couch.brain.nitrogen_s1 import (
    ACTION_DIM,
    ACTION_HORIZON,
    ADV_NEG,
    ADV_OPT,
    ADV_POS,
    ADV_UNCOND,
    ConditionedNitroGenS1,
    pack_pad_to_nitrogen_action,
)
from couch.brain.value_critic import DistributionalValueNet


@dataclass
class TrajectoryRecord:
    ep_id: int
    source: str  # "s2_explore" | "s1_recap" | "s1_reinflow"
    seed: int
    goal_text: str
    goal_emb: np.ndarray  # (1024,) float32
    vis_tokens: np.ndarray | None  # optional cached (T, 256, 1024) float16 (for synthetic tests)
    vis_pooled: np.ndarray  # (T, 1024) float16 (mean-pooled SigLIP2 per tick)
    actions_ng: np.ndarray  # (T, 25) float32 (packed NitroGen action per tick)
    action_mask: np.ndarray  # (25,) float32
    hud_rewards: np.ndarray  # (T,) float32
    dense_progress: np.ndarray  # (T,) float32 in [0, 1]
    success: int = 0
    terminal_progress: float = 0.0
    gvl_spearman: float = 0.0
    returns: np.ndarray | None = None
    advantages: np.ndarray | None = None
    adv_ids: np.ndarray | None = None
    subgoal_embs: np.ndarray | None = None  # optional (T, 1024) float16 live S2/Director intent embeddings
    hindsight_embs: np.ndarray | None = None  # optional (T, 1024) float16 hindsight achieved 5s subgoal embeddings (HER)
    frames_jpg: list[bytes] | None = None  # compact 256x256 JPEG bytes (~8 KB/frame, 800x smaller than vis_tokens!)

    @property
    def num_ticks(self) -> int:
        return int(self.actions_ng.shape[0])


def build_action_chunks(
    actions_ng: np.ndarray,
    steps_per_tick: int = 3,
    horizon: int = ACTION_HORIZON,
) -> np.ndarray:
    """Expand per-tick (T, 25) actions into (T, horizon, 25) flow-matching training chunks."""
    t_len = int(actions_ng.shape[0])
    out = np.zeros((t_len, horizon, ACTION_DIM), dtype=np.float32)
    n_ticks_needed = int(np.ceil(horizon / max(1, steps_per_tick)))
    for t in range(t_len):
        k = 0
        for dt in range(n_ticks_needed):
            idx = min(t_len - 1, t + dt)
            rep = min(steps_per_tick, horizon - k)
            if rep <= 0:
                break
            out[t, k : k + rep] = actions_ng[idx]
            k += rep
    return out


def compute_episode_returns(
    hud_rewards: np.ndarray,
    dense_progress: np.ndarray,
    success: int,
    *,
    terminal_progress: float | None = None,
    gamma: float = 0.997,
    progress_scale: float = 0.8,
    step_cost: float = 0.0004,
) -> np.ndarray:
    """Multi-horizon pi*0.6 RECAP returns in [-1, 1] giving full credit to early navigation leading to milestones."""
    t_len = len(hud_rewards)
    if t_len == 0:
        return np.zeros(0, dtype=np.float32)
    prog = np.asarray(dense_progress, dtype=np.float32)
    running_max = np.maximum.accumulate(prog)
    retreat = np.maximum(0.0, running_max - prog)
    dp = np.zeros(t_len, dtype=np.float32)
    if t_len > 1:
        # Credit only NEW frontier gains (running_max increases) and penalize regressions — prevents exit/re-enter farming
        frontier_gain = np.maximum(0.0, running_max[1:] - running_max[:-1])
        prog_drop = np.maximum(0.0, prog[:-1] - prog[1:])
        dp[:-1] = frontier_gain - 1.0 * prog_drop
    r = np.asarray(hud_rewards, dtype=np.float32) + progress_scale * dp - step_cost
    if success > 0:
        r[-1] += 1.0
    disc_ret = np.zeros(t_len, dtype=np.float32)
    g = 0.0
    for i in range(t_len - 1, -1, -1):
        g = float(r[i]) + gamma * g
        disc_ret[i] = g

    # Monotonic progress anchor + retreat penalty (pi*0.6 RECAP): credit early forward play, penalize re-exits/backtracking
    term_p = float(prog[-1]) if terminal_progress is None else float(terminal_progress)
    future_peak = np.maximum.accumulate(prog[::-1])[::-1]
    effective_target = np.minimum(future_peak, max(term_p, float(success)))
    speed_bonus = 1.0 - 0.25 * (np.arange(t_len, dtype=np.float32) / max(1.0, float(t_len)))
    anchor = (
        (effective_target * 0.55 + prog * 0.45) * speed_bonus
        - 0.10 * (1.0 - np.clip(term_p * 5.0, 0.0, 1.0))
    )

    ret = 0.45 * disc_ret + 0.55 * anchor - 0.75 * retreat
    return np.clip(ret, -1.0, 1.0).astype(np.float32)


class ExperienceBank:
    """Compact stratified multi-goal experience bank for RECAP (no raw multi-GB video dumps)."""

    def __init__(self, max_episodes: int = 200) -> None:
        self.max_episodes = int(max_episodes)
        self.episodes: list[TrajectoryRecord] = []
        self._next_id = 0

    def add(self, rec: TrajectoryRecord) -> TrajectoryRecord:
        rec.ep_id = self._next_id
        self._next_id += 1
        rec.returns = compute_episode_returns(
            rec.hud_rewards,
            rec.dense_progress,
            rec.success,
            terminal_progress=rec.terminal_progress,
        )
        self.episodes.append(rec)
        if len(self.episodes) > self.max_episodes:
            # Protect wins and top-progress frontiers; drop oldest low-progress duplicates
            scored = sorted(
                self.episodes,
                key=lambda e: (e.success, round(e.terminal_progress, 2), e.ep_id),
            )
            drop = scored[0]
            self.episodes = [e for e in self.episodes if e.ep_id != drop.ep_id]
        return rec

    def save(self, path: Path | str) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = [
            {
                "source": e.source,
                "seed": e.seed,
                "goal_text": e.goal_text,
                "goal_emb": e.goal_emb,
                "vis_pooled": e.vis_pooled,
                "actions_ng": e.actions_ng,
                "action_mask": e.action_mask,
                "hud_rewards": e.hud_rewards,
                "dense_progress": e.dense_progress,
                "success": e.success,
                "terminal_progress": e.terminal_progress,
                "gvl_spearman": e.gvl_spearman,
                "subgoal_embs": e.subgoal_embs,
                "hindsight_embs": e.hindsight_embs,
                "frames_jpg": e.frames_jpg,
            }
            for e in self.episodes
        ]
        torch.save({"episodes": payload}, p)
        return p

    def load(self, path: Path | str) -> int:
        data = torch.load(Path(path), map_location="cpu", weights_only=False)
        n_loaded = 0
        for d in data.get("episodes", []):
            self.add(
                TrajectoryRecord(
                    ep_id=-1,
                    source=str(d["source"]),
                    seed=int(d["seed"]),
                    goal_text=str(d["goal_text"]),
                    goal_emb=np.asarray(d["goal_emb"], dtype=np.float32),
                    vis_tokens=None if d.get("vis_tokens") is None else np.asarray(d["vis_tokens"], dtype=np.float16),
                    vis_pooled=np.asarray(d["vis_pooled"], dtype=np.float16),
                    actions_ng=np.asarray(d["actions_ng"], dtype=np.float32),
                    action_mask=np.asarray(d["action_mask"], dtype=np.float32),
                    hud_rewards=np.asarray(d["hud_rewards"], dtype=np.float32),
                    dense_progress=np.asarray(d["dense_progress"], dtype=np.float32),
                    success=int(d.get("success", 0)),
                    terminal_progress=float(d.get("terminal_progress", 0.0)),
                    gvl_spearman=float(d.get("gvl_spearman", 0.0)),
                    subgoal_embs=None if d.get("subgoal_embs") is None else np.asarray(d["subgoal_embs"], dtype=np.float16),
                    hindsight_embs=None if d.get("hindsight_embs") is None else np.asarray(d["hindsight_embs"], dtype=np.float16),
                    frames_jpg=d.get("frames_jpg"),
                )
            )
            n_loaded += 1
        return n_loaded

    def make_record_from_rollout(
        self,
        *,
        source: str,
        seed: int,
        goal_text: str,
        goal_emb: np.ndarray,
        frames_rgb: np.ndarray,
        actions: Sequence[tuple[np.ndarray, np.ndarray]],
        btn_labels: tuple[str, ...],
        hud_rewards: np.ndarray,
        dense_progress: np.ndarray,
        success: int,
        terminal_progress: float,
        gvl_spearman: float,
        s1_model: ConditionedNitroGenS1,
        encode_batch: int = 32,
        subgoal_embs: np.ndarray | None = None,
    ) -> TrajectoryRecord:
        t_len = len(actions)
        obs_frames = frames_rgb[:t_len]
        pool_chunks: list[np.ndarray] = []
        for i in range(0, t_len, encode_batch):
            feats = s1_model.encode_frame_siglip(obs_frames[i : i + encode_batch])  # (B, 256, 1024)
            pool_chunks.append(feats.float().mean(dim=1).to(torch.float16).cpu().numpy())
        vis_pooled = np.concatenate(pool_chunks, axis=0)

        # Store ultra-compact 256x256 JPEG bytes (~8 KB/frame -> ~12 MB/ep vs 1 GB vis_tokens)
        frames_jpg: list[bytes] = []
        for i in range(t_len):
            im = cv2.resize(np.asarray(obs_frames[i], dtype=np.uint8), (256, 256), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", cv2.cvtColor(im, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            frames_jpg.append(buf.tobytes() if ok else b"")

        acts = np.zeros((t_len, ACTION_DIM), dtype=np.float32)
        mask = np.zeros(ACTION_DIM, dtype=np.float32)
        for i, (c, b) in enumerate(actions):
            a, m = pack_pad_to_nitrogen_action(c, b, btn_labels)
            acts[i] = a
            mask = np.maximum(mask, m)

        return TrajectoryRecord(
            ep_id=-1,
            source=source,
            seed=int(seed),
            goal_text=str(goal_text),
            goal_emb=np.asarray(goal_emb, dtype=np.float32).reshape(1024),
            vis_tokens=None,
            vis_pooled=vis_pooled,
            actions_ng=acts,
            action_mask=mask,
            hud_rewards=np.asarray(hud_rewards[:t_len], dtype=np.float32),
            dense_progress=np.asarray(dense_progress[:t_len], dtype=np.float32),
            success=int(success),
            terminal_progress=float(terminal_progress),
            gvl_spearman=float(gvl_spearman),
            subgoal_embs=None if subgoal_embs is None else np.asarray(subgoal_embs[:t_len], dtype=np.float16),
            frames_jpg=frames_jpg,
        )


@dataclass
class RecapConfig:
    value_steps: int = 300
    policy_steps: int = 1800
    batch_size: int = 24
    value_lr: float = 3e-4
    policy_lr: float = 3e-4
    uncond_drop_prob: float = 0.15
    opt_quantile: float = 0.75
    opt_sample_frac: float = 0.75
    steps_per_tick: int = 3
    grad_clip: float = 1.0
    hist_len: int = 4


class RecapTrainer:
    """pi*0.6 RECAP: Distributional Value Critic + Advantage-Conditioned Flow Matching on NitroGen-S1."""

    def __init__(
        self,
        s1_model: ConditionedNitroGenS1,
        value_net: DistributionalValueNet,
        cfg: RecapConfig | None = None,
    ) -> None:
        self.s1 = s1_model
        self.vnet = value_net
        self.cfg = cfg or RecapConfig()
        self.device = s1_model.device_obj
        self.vnet.to(self.device)
        self.v_opt = torch.optim.AdamW(self.vnet.parameters(), lr=self.cfg.value_lr, weight_decay=1e-4)
        self.p_opt = torch.optim.AdamW(self.s1.trainable_parameters(), lr=self.cfg.policy_lr, weight_decay=1e-4)

    def _sample_hist(self, ep: TrajectoryRecord, t: int) -> np.ndarray:
        h = self.cfg.hist_len
        idxs = [max(0, t - h + 1 + k) for k in range(h)]
        return ep.vis_pooled[idxs].astype(np.float32)

    def train_value_critic(self, bank: ExperienceBank, steps: int | None = None) -> dict[str, float]:
        if not bank.episodes:
            return {"value_loss": 0.0}
        n_steps = int(steps or self.cfg.value_steps)
        rng = np.random.default_rng()
        self.vnet.train()
        losses: list[float] = []
        for _ in range(n_steps):
            ep_idxs = rng.integers(0, len(bank.episodes), size=self.cfg.batch_size)
            v_hists, goals, rets = [], [], []
            for ei in ep_idxs:
                ep = bank.episodes[int(ei)]
                if ep.num_ticks < 2 or ep.returns is None:
                    continue
                t = int(rng.integers(0, ep.num_ticks))
                v_hists.append(self._sample_hist(ep, t))
                goals.append(ep.goal_emb)
                rets.append(float(ep.returns[t]))
            if not rets:
                continue
            vh_t = torch.from_numpy(np.stack(v_hists)).to(self.device)
            g_t = torch.from_numpy(np.stack(goals)).to(self.device)
            r_t = torch.tensor(rets, device=self.device, dtype=torch.float32)
            loss = self.vnet.recap_loss(vh_t, g_t, r_t)
            self.v_opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.vnet.parameters(), self.cfg.grad_clip)
            self.v_opt.step()
            losses.append(float(loss.item()))
        self.vnet.eval()
        return {"value_loss": float(np.mean(losses)) if losses else 0.0}

    @torch.inference_mode()
    def relabel_advantages(self, bank: ExperienceBank) -> dict[str, float]:
        """Compute A_t = R_t - V_phi(o_t, g) across ALL episodes and tag RECAP indicators I_t."""
        self.vnet.eval()
        all_adv: list[float] = []
        for ep in bank.episodes:
            if ep.num_ticks == 0 or ep.returns is None:
                continue
            hists = np.stack([self._sample_hist(ep, t) for t in range(ep.num_ticks)], axis=0)
            goals = np.repeat(ep.goal_emb[None, :], ep.num_ticks, axis=0)
            vals: list[np.ndarray] = []
            for i in range(0, ep.num_ticks, 128):
                vh = torch.from_numpy(hists[i : i + 128]).to(self.device)
                gt = torch.from_numpy(goals[i : i + 128]).to(self.device)
                vals.append(self.vnet.expected_value(vh, gt).cpu().numpy())
            v_pred = np.concatenate(vals, axis=0)
            adv = ep.returns - v_pred
            ep.advantages = adv.astype(np.float32)
            all_adv.extend(adv.tolist())

        if not all_adv:
            return {"adv_mean": 0.0, "opt_thresh": 0.0}
        arr = np.asarray(all_adv, dtype=np.float32)
        best_p = max((ep.terminal_progress for ep in bank.episodes), default=0.0)
        # Keep frontier_thresh bounded in [0.20, 0.35] so one outlier never starves real mid-game breakthroughs
        frontier_thresh = max(0.20, min(0.35, 0.50 * best_p))
        has_frontier = any(
            (ep.success > 0 or ep.terminal_progress >= frontier_thresh)
            for ep in bank.episodes
            if ep.advantages is not None
        )
        if has_frontier:
            f_adv = np.concatenate(
                [
                    ep.advantages
                    for ep in bank.episodes
                    if ep.advantages is not None and (ep.success > 0 or ep.terminal_progress >= frontier_thresh)
                ]
            )
            opt_thresh = float(max(0.0, np.quantile(f_adv, 0.35)))
        else:
            opt_thresh = float(np.quantile(arr, self.cfg.opt_quantile))

        opt_cnt, pos_cnt, neg_cnt = 0, 0, 0
        for ep in bank.episodes:
            if ep.advantages is None:
                continue
            is_frontier = (not has_frontier) or (ep.success > 0) or (ep.terminal_progress >= frontier_thresh)
            ids = np.full(ep.num_ticks, ADV_NEG, dtype=np.int64)
            ids[ep.advantages > 0.0] = ADV_POS
            if is_frontier:
                ids[ep.advantages >= opt_thresh] = ADV_OPT
                if ep.success > 0:
                    ids[ep.advantages >= 0.0] = ADV_OPT
            # Never label stagnant frozen no-op frames OR backtracking/pre-exit retreat valleys as ADV_OPT
            if ep.num_ticks > 1:
                vp = ep.vis_pooled.astype(np.float32)
                dv = np.linalg.norm(vp[1:] - vp[:-1], axis=-1)
                da = np.abs(ep.actions_ng[1:] - ep.actions_ng[:-1]).sum(axis=-1)
                stagnant = np.zeros(ep.num_ticks, dtype=bool)
                stagnant[1:] = (dv < 0.08) & (da < 0.02)
                prog = np.asarray(ep.dense_progress, dtype=np.float32)
                running_max = np.maximum.accumulate(prog)
                look = min(40, max(4, ep.num_ticks // 20))
                future_prog = np.concatenate([prog[look:], np.full(look, prog[-1], dtype=np.float32)])
                retreating = (prog < running_max - 0.08) | (future_prog < prog - 0.08)
                ids[(stagnant | retreating) & (ids == ADV_OPT)] = ADV_NEG
            ep.adv_ids = ids
            opt_cnt += int((ids == ADV_OPT).sum())
            pos_cnt += int((ids == ADV_POS).sum())
            neg_cnt += int((ids == ADV_NEG).sum())
        tot = max(1, opt_cnt + pos_cnt + neg_cnt)
        return {
            "adv_mean": float(arr.mean()),
            "opt_thresh": opt_thresh,
            "frac_opt": opt_cnt / tot,
            "frac_pos": pos_cnt / tot,
            "frac_neg": neg_cnt / tot,
        }

    def train_policy_recap(self, bank: ExperienceBank, steps: int | None = None, *, lr: float | None = None) -> dict[str, float]:
        if not bank.episodes:
            return {"recap_loss": 0.0}
        n_steps = int(steps or self.cfg.policy_steps)
        base_lr = float(self.cfg.policy_lr if lr is None else lr)
        for pg in self.p_opt.param_groups:
            pg["lr"] = base_lr
        rng = np.random.default_rng()

        # Precompute action chunks + stratified OPT index pool so failures never drown breakthroughs
        chunks_cache = {
            ep.ep_id: build_action_chunks(ep.actions_ng, steps_per_tick=self.cfg.steps_per_tick)
            for ep in bank.episodes
        }
        opt_pool: list[tuple[int, int]] = []
        all_pool: list[tuple[int, int]] = []
        for ei, ep in enumerate(bank.episodes):
            if ep.num_ticks < 2 or ep.adv_ids is None:
                continue
            for t in range(ep.num_ticks):
                all_pool.append((ei, t))
                if int(ep.adv_ids[t]) == ADV_OPT:
                    opt_pool.append((ei, t))
                    # Oversample deeper-stage frontier ticks (pure visual GVL >= 0.32) so early zones don't drown later skills
                    if float(ep.dense_progress[t]) >= 0.32:
                        opt_pool.append((ei, t))
                        opt_pool.append((ei, t))
        if not all_pool:
            return {"recap_loss": 0.0, "cond_gate": float(torch.tanh(self.s1.cond_gate).item())}

        # Keep frozen backbone layers in eval mode; only adapter/LoRA layers learn
        self.s1.train()
        self.s1.base.eval()
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.p_opt, T_max=max(1, n_steps), eta_min=base_lr * 0.1
        )

        losses: list[float] = []
        n_opt_batch = int(round(self.cfg.batch_size * self.cfg.opt_sample_frac)) if opt_pool else 0
        n_all_batch = self.cfg.batch_size - n_opt_batch
        for _ in range(n_steps):
            chosen: list[tuple[int, int]] = []
            if n_opt_batch > 0:
                o_idx = rng.integers(0, len(opt_pool), size=n_opt_batch)
                chosen.extend(opt_pool[int(k)] for k in o_idx)
            if n_all_batch > 0:
                a_idx = rng.integers(0, len(all_pool), size=n_all_batch)
                chosen.extend(all_pool[int(k)] for k in a_idx)

            vis_b, jpg_b, vh_b, dz_b, pa_b, act_b, mask_b, goal_b, adv_b, w_b = [], [], [], [], [], [], [], [], [], []
            for ei, t in chosen:
                ep = bank.episodes[ei]
                if ep.frames_jpg is not None:
                    raw_j = np.frombuffer(ep.frames_jpg[t], dtype=np.uint8)
                    bgr = cv2.imdecode(raw_j, cv2.IMREAD_COLOR)
                    jpg_b.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                else:
                    assert ep.vis_tokens is not None
                    vis_b.append(ep.vis_tokens[t])
                vh_b.append(self._sample_hist(ep, t))
                prev_t = max(0, t - 1)
                dz_b.append(ep.vis_pooled[t].astype(np.float32) - ep.vis_pooled[prev_t].astype(np.float32))
                # 30% prev_action dropout keeps smooth locomotion while reducing wall-lock causal confusion
                if float(rng.random()) < 0.30:
                    pa_b.append(np.zeros(ACTION_DIM, dtype=np.float32))
                else:
                    pa_b.append(ep.actions_ng[prev_t])
                act_b.append(chunks_cache[ep.ep_id][t])
                mask_b.append(ep.action_mask)
                btn_active = bool(ep.actions_ng[t, 4:].max() > 0.5)

                if float(rng.random()) < self.cfg.uncond_drop_prob:
                    goal_b.append(np.zeros(1024, dtype=np.float32))
                    adv_b.append(ADV_UNCOND)
                    w_b.append(0.75)
                else:
                    a_id = int(ep.adv_ids[t])
                    has_her = ep.hindsight_embs is not None and float(np.linalg.norm(ep.hindsight_embs[t])) > 0.1
                    r_g = float(rng.random())
                    if a_id == ADV_OPT:
                        # Mix global objective + HER subgoals ONLY on genuinely optimal ADV_OPT ticks (never promote water fails!)
                        if has_her and r_g < 0.30:
                            goal_b.append(ep.hindsight_embs[t].astype(np.float32))
                        elif ep.subgoal_embs is not None and r_g < 0.45:
                            goal_b.append(ep.subgoal_embs[t].astype(np.float32))
                        else:
                            goal_b.append(ep.goal_emb)
                        adv_b.append(ADV_OPT)
                        base_w = 1.5 + 2.5 * max(0.0, ep.terminal_progress)
                        if float(ep.dense_progress[t]) >= 0.32:
                            base_w *= 1.6
                        if btn_active:
                            base_w *= 2.2
                        w_b.append(base_w)
                    else:
                        use_sub = (ep.subgoal_embs is not None) and (r_g < 0.35)
                        goal_b.append(ep.subgoal_embs[t].astype(np.float32) if use_sub else ep.goal_emb)
                        adv_b.append(a_id)
                        w_b.append(1.0 if a_id == ADV_POS else 0.50)
            if not act_b:
                continue

            if jpg_b:
                vis_t = self.s1.encode_frame_siglip(np.stack(jpg_b, axis=0)).to(dtype=torch.bfloat16)
            else:
                vis_t = torch.from_numpy(np.stack(vis_b)).to(device=self.device, dtype=torch.bfloat16)
            vh_t = torch.from_numpy(np.stack(vh_b)).to(self.device)
            dz_t = torch.from_numpy(np.stack(dz_b)).to(self.device)
            pa_t = torch.from_numpy(np.stack(pa_b)).to(self.device)
            act_t = torch.from_numpy(np.stack(act_b)).to(self.device)
            mask_t = torch.from_numpy(np.stack(mask_b)).to(self.device)[:, None, :].expand(-1, ACTION_HORIZON, -1)
            goal_t = torch.from_numpy(np.stack(goal_b)).to(self.device)
            adv_t = torch.tensor(adv_b, device=self.device, dtype=torch.long)
            w_t = torch.tensor(w_b, device=self.device, dtype=torch.float32)

            loss = self.s1.flow_matching_loss(
                vis_t,
                act_t,
                mask_t,
                goal_emb=goal_t,
                adv_id=adv_t,
                vis_delta=dz_t,
                prev_action=pa_t,
                vis_hist=vh_t,
                sample_weights=w_t,
            )
            self.p_opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.s1.trainable_parameters(), self.cfg.grad_clip)
            self.p_opt.step()
            sched.step()
            losses.append(float(loss.item()))

        self.s1.eval()
        return {
            "recap_loss": float(np.mean(losses)) if losses else 0.0,
            "cond_gate": float(torch.tanh(self.s1.cond_gate).item()),
        }


def label_bank_hindsight_subgoals(
    bank: ExperienceBank,
    goal_encoder: Any,
    *,
    qwen_url: str = "http://127.0.0.1:8792/v1/chat/completions",
    qwen_model: str = "Qwen/Qwen4-35B-A3B-FP8",
    window_ticks: int = 20,
    max_episodes: int = 40,
    workers: int = 8,
    force_relabel: bool = False,
) -> dict[str, int]:
    """Universal Short-Horizon (2s) Hindsight Subgoal Labeling ($0 local Qwen4-35B, H1/H6 strict).

    Auto-captions actually achieved 2s visual-motor transitions across own-play episodes so
    ConditionedNitroGenS1 learns to obey diverse short-horizon sub-intents from System 2.
    """
    import json
    import re

    # Prioritize highest-progress + newest episodes that need crisp 2s hindsight_embs
    unlabeled = [
        ep
        for ep in bank.episodes
        if (force_relabel or ep.hindsight_embs is None) and ep.frames_jpg and ep.num_ticks >= window_ticks
    ]
    unlabeled.sort(key=lambda e: (e.success, round(e.terminal_progress, 2), e.ep_id), reverse=True)
    targets = unlabeled[: max(0, int(max_episodes))]
    if not targets:
        return {"episodes_labeled": 0, "segments_labeled": 0}

    jobs: list[tuple[TrajectoryRecord, int, int, bytes]] = []
    for ep in targets:
        t_len = ep.num_ticks
        ep.hindsight_embs = np.zeros((t_len, 1024), dtype=np.float16)
        vp = ep.vis_pooled.astype(np.float32)
        for t0 in range(0, t_len - window_ticks + 1, window_ticks):
            t1 = min(t_len - 1, t0 + window_ticks - 1)
            # Skip static/stuck windows
            if float(np.linalg.norm(vp[t1] - vp[t0])) < 0.22:
                continue
            f_idxs = [t0, t0 + window_ticks // 3, t0 + (2 * window_ticks) // 3, t1]
            imgs = []
            for idx in f_idxs:
                raw = np.frombuffer(ep.frames_jpg[idx], dtype=np.uint8)  # type: ignore[index]
                im = cv2.imdecode(raw, cv2.IMREAD_COLOR)
                imgs.append(cv2.resize(im, (256, 256), interpolation=cv2.INTER_AREA))
            grid = np.concatenate([np.concatenate([imgs[0], imgs[1]], axis=1), np.concatenate([imgs[2], imgs[3]], axis=1)], axis=0)
            ok, buf = cv2.imencode(".jpg", grid, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if ok:
                jobs.append((ep, t0, t1, buf.tobytes()))

    def _caption(item: tuple[TrajectoryRecord, int, int, bytes]) -> tuple[TrajectoryRecord, int, int, str]:
        ep, t0, t1, jpg_bytes = item
        b64 = base64.b64encode(jpg_bytes).decode("ascii")
        payload = {
            "model": qwen_model,
            "messages": [
                {"role": "system", "content": "Output raw JSON only. Be concise, concrete, and visually factual."},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                "These 4 chronological frames (top-left -> top-right -> bottom-left -> bottom-right) "
                                "show a 2-second clip of an agent moving in a 3D world. Describe in ONE short 4-8 word "
                                "imperative spatial command with NO keyboard letters what the agent actually did "
                                "(e.g. 'run straight across bridge', 'climb stairs upward', 'jump forward into portal', "
                                "'turn left away from wall', 'advance dialogue text'). "
                                'Return JSON only: {"subgoal": str}'
                            ),
                        },
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    ],
                },
            ],
            "max_tokens": 48,
            "temperature": 0.1,
            "chat_template_kwargs": {"enable_thinking": False},
            "response_format": {"type": "json_object"},
        }
        try:
            r = requests.post(qwen_url, json=payload, timeout=20.0)
            r.raise_for_status()
            txt = r.json()["choices"][0]["message"]["content"]
            m = re.search(r"\{[\s\S]*\}", txt)
            sub = str(json.loads(m.group(0) if m else txt).get("subgoal", "")).strip()[:100]
            return ep, t0, t1, sub
        except Exception:
            return ep, t0, t1, ""

    seg_ok = 0
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
        for ep, t0, t1, caption in ex.map(_caption, jobs):
            if caption and ep.hindsight_embs is not None:
                emb = goal_encoder.encode(caption).detach().cpu().numpy().astype(np.float16)
                ep.hindsight_embs[t0 : t1 + 1] = emb
                seg_ok += 1
    return {"episodes_labeled": len(targets), "segments_labeled": seg_ok}
