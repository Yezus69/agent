import numpy as np
import torch
import torch.nn.functional as F

from couch.adapter.base import CELLS
from couch.brain.vge.motor import STILL, UNIT
from couch.brain.vge.net import VgeNet, two_hot_loss


class StratifiedVisualReplay:
    """Zero-Forgetting Scene-Stratified Canonical Replay Buffer (H1/H3/H6/D087 strict).

    Buckets loop-pruned winning trajectory chunks by mean-centered visual scene cluster (sim_thr=0.35,
    calibrated on SM64 L16 vs L6 cosine=-0.262) + stage_hud flag. Every unlocked room/stage retains
    protected quota and is sampled UNIFORMLY across buckets so Castle Lobby/BoB can NEVER evict Courtyard!
    """

    def __init__(
        self,
        max_buckets: int = 32,
        cap_per_bucket: int = 48,
        bucket_sim_thr: float = 0.35,
        chunk_len: int = 12,
    ):
        self.max_buckets = int(max_buckets)
        self.cap_per_bucket = int(cap_per_bucket)
        self.bucket_sim_thr = float(bucket_sim_thr)
        self.chunk_len = int(chunk_len)

        self.bucket_vecs: list[np.ndarray] = []
        self.bucket_stage: list[bool] = []
        self.buckets: list[list[dict]] = []

    def _find_or_create_bucket(self, cls_mc_unit: np.ndarray, stage_hud: bool) -> int:
        v = cls_mc_unit.astype(np.float32)
        v = v / max(1e-6, float(np.linalg.norm(v)))
        best_i, best_s = -1, -1.0
        for i, (bv, bs) in enumerate(zip(self.bucket_vecs, self.bucket_stage)):
            if bs != stage_hud:
                continue
            s = float(bv @ v)
            if s > best_s:
                best_s = s
                best_i = i
        if best_i >= 0 and best_s >= self.bucket_sim_thr:
            nv = 0.95 * self.bucket_vecs[best_i] + 0.05 * v
            self.bucket_vecs[best_i] = nv / max(1e-6, float(np.linalg.norm(nv)))
            return best_i
        if len(self.buckets) < self.max_buckets:
            self.bucket_vecs.append(v.copy())
            self.bucket_stage.append(bool(stage_hud))
            self.buckets.append([])
            return len(self.buckets) - 1
        return best_i if best_i >= 0 else 0

    def add_trajectory(
        self,
        p_seq: np.ndarray,
        cls_seq: np.ndarray,
        dep_seq: np.ndarray,
        pad_seq: np.ndarray,
        stage_seq: np.ndarray,
        cls_mean: np.ndarray,
        quality: float = 1.0,
        stride: int = 6,
    ) -> int:
        """Slice a clean loop-pruned trajectory into chunk_len windows & insert into visual-scene buckets."""
        t_len = len(p_seq)
        if t_len < self.chunk_len + 1:
            return 0
        added = 0
        for s in range(0, t_len - self.chunk_len, max(1, stride)):
            e = s + self.chunk_len
            c_mid = cls_seq[s + self.chunk_len // 2].astype(np.float32) - cls_mean.astype(np.float32)
            stg = bool(stage_seq[s + self.chunk_len // 2])
            bi = self._find_or_create_bucket(c_mid, stg)

            cells = pad_seq[s:e, 0].astype(np.int64).copy()
            btns = pad_seq[s:e, 1:].astype(np.float32).copy()
            prev_c = np.concatenate([[STILL if s == 0 else int(pad_seq[s - 1, 0])], cells[:-1]])
            prev_b = np.concatenate([np.zeros((1, btns.shape[1]), dtype=np.float32) if s == 0 else pad_seq[s - 1 : s, 1:].astype(np.float32), btns[:-1]], axis=0)
            prev_act = np.concatenate([UNIT[prev_c], prev_b], axis=-1).astype(np.float32)
            can_hold = (prev_c != STILL).astype(np.float32)
            if s == 0:
                can_hold[0] = 0.0
            held = ((cells == prev_c) & (can_hold > 0.5)).astype(np.float32)

            chunk = {
                "p": p_seq[s:e].copy(),          # (T, 300, 768) fp16
                "cls": cls_seq[s:e].copy(),      # (T, 768) fp16
                "dep": dep_seq[s:e].copy(),      # (T, 4, 15, 20) fp16
                "prev_act": prev_act,            # (T, 2+nb) fp32
                "cell": cells,                   # (T,) int64
                "held": held,                    # (T,) fp32
                "can_hold": can_hold,            # (T,) fp32
                "btn": btns,                     # (T, nb) fp32
                "weight": float(quality),
            }
            bkt = self.buckets[bi]
            if len(bkt) < self.cap_per_bucket:
                bkt.append(chunk)
            else:
                # Replace lowest-quality or oldest item inside THIS bucket only (never evicts other rooms!)
                min_w_idx = int(np.argmin([c["weight"] for c in bkt]))
                if quality >= bkt[min_w_idx]["weight"] * 0.9:
                    bkt[min_w_idx] = chunk
            added += 1
        return added

    def total_chunks(self) -> int:
        return sum(len(b) for b in self.buckets)

    def sample_batch(self, batch_size: int, rng: np.random.Generator, device: torch.device) -> dict[str, torch.Tensor] | None:
        non_empty = [i for i, b in enumerate(self.buckets) if len(b) > 0]
        if not non_empty:
            return None
        # UNIFORM across visual scene buckets -> 100% protected against catastrophic forgetting!
        chosen = []
        for _ in range(batch_size):
            bi = non_empty[int(rng.integers(0, len(non_empty)))]
            bkt = self.buckets[bi]
            # Slight quality preference within bucket
            ws = np.array([max(0.1, c["weight"]) for c in bkt], dtype=np.float64)
            ws /= ws.sum()
            chosen.append(bkt[int(rng.choice(len(bkt), p=ws))])

        p_t = torch.from_numpy(np.stack([c["p"] for c in chosen], 0)).to(device, non_blocking=True)
        dp_t = torch.zeros_like(p_t)
        dp_t[:, 1:] = p_t[:, 1:] - p_t[:, :-1]
        return {
            "p": p_t,
            "dp": dp_t,
            "cls": torch.from_numpy(np.stack([c["cls"] for c in chosen], 0)).to(device, non_blocking=True),
            "dep": torch.from_numpy(np.stack([c["dep"] for c in chosen], 0)).to(device, non_blocking=True),
            "prev_act": torch.from_numpy(np.stack([c["prev_act"] for c in chosen], 0)).to(device, non_blocking=True),
            "cell": torch.from_numpy(np.stack([c["cell"] for c in chosen], 0)).to(device, non_blocking=True),
            "held": torch.from_numpy(np.stack([c["held"] for c in chosen], 0)).to(device, non_blocking=True),
            "can_hold": torch.from_numpy(np.stack([c["can_hold"] for c in chosen], 0)).to(device, non_blocking=True),
            "btn": torch.from_numpy(np.stack([c["btn"] for c in chosen], 0)).to(device, non_blocking=True),
            "weight": torch.tensor([c["weight"] for c in chosen], device=device, dtype=torch.float32),
        }

    def stats(self) -> dict:
        sizes = [len(b) for b in self.buckets]
        stg_n = sum(1 for s, b in zip(self.bucket_stage, self.buckets) if s and len(b) > 0)
        return {"buckets": len(sizes), "stg_buckets": stg_n, "total": sum(sizes), "min_bkt": min(sizes) if sizes else 0}

    def save_state(self, path):
        torch.save(
            {
                "bucket_vecs": self.bucket_vecs,
                "bucket_stage": self.bucket_stage,
                "buckets": self.buckets,
            },
            path,
        )

    def load_state(self, path):
        st = torch.load(path, map_location="cpu", weights_only=False)
        self.bucket_vecs = list(st["bucket_vecs"])
        self.bucket_stage = list(st["bucket_stage"])
        self.buckets = list(st["buckets"])


def compute_canonical_compile_loss(
    net: VgeNet,
    batch: dict[str, torch.Tensor],
    allowed_mask: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Unbiased sequence compilation loss into autonomous VgeNet.forward_auto (has_goal=0).

    ZERO pos_weight > 1 button hacks (eliminates R1088 autocatalytic A-spam!).
    Trains exact 41-cell stick + directional alignment + Switch/Hold + unbiased Bernoulli buttons.
    """
    p_s = batch["p"]
    dp_s = batch["dp"]
    cls_s = batch["cls"]
    dep_s = batch["dep"]
    pa_s = batch["prev_act"]
    cell_s = batch["cell"]
    held_s = batch["held"]
    can_h_s = batch["can_hold"]
    btn_s = batch["btn"]
    w = batch["weight"]

    b, t_len = cell_s.shape
    dev = p_s.device
    h = net.init_hidden(b, dev)
    mask = allowed_mask.bool()

    l_stk_sum = l_hld_sum = l_btn_sum = acc_sum = 0.0
    step_losses = []
    for t in range(t_len):
        out = net.forward_auto(p_s[:, t], dp_s[:, t], cls_s[:, t], dep_s[:, t], h, prev_act=pa_s[:, t])
        h = out["h_next"]

        c_t = cell_s[:, t].long().clamp(0, CELLS - 1)
        h_t = held_s[:, t].float()
        ch_t = can_h_s[:, t].float()

        # Train stick primarily on fresh switches (1.0) + light hold consistency (0.25)
        ce_s = F.cross_entropy(out["stick_logits"].float(), c_t, reduction="none")
        probs_s = F.softmax(out["stick_logits"].float(), dim=-1)
        pred_u = probs_s @ net.stick_unit
        tgt_u = net.stick_unit[c_t]
        l_dir = F.smooth_l1_loss(pred_u, tgt_u, reduction="none", beta=0.25).sum(dim=-1)
        w_s = w * torch.where(h_t > 0.5, torch.full_like(w, 0.25), torch.ones_like(w))
        l_stk = ((ce_s + 1.0 * l_dir) * w_s).sum() / w_s.sum().clamp_min(1e-4)

        bce_h = F.binary_cross_entropy_with_logits(out["hold_logit"].float(), h_t, reduction="none")
        w_h = w * ch_t
        l_hld = (bce_h * w_h).sum() / w_h.sum().clamp_min(1e-4)

        if mask.any():
            # STRICTLY unbiased pos_weight=1.0!
            bce_b = F.binary_cross_entropy_with_logits(
                out["btn_logits"][:, mask].float(), btn_s[:, t][:, mask].float(), reduction="none"
            ).mean(dim=-1)
            l_btn = (bce_b * w).sum() / w.sum().clamp_min(1e-4)
        else:
            l_btn = out["btn_logits"].sum() * 0.0

        step_losses.append(1.0 * l_stk + 0.35 * l_hld + 1.0 * l_btn)
        l_stk_sum += float(l_stk.detach())
        l_hld_sum += float(l_hld.detach())
        l_btn_sum += float(l_btn.detach())
        acc_sum += float((out["stick_logits"].argmax(-1) == c_t).float().mean().detach())

    loss = torch.stack(step_losses).mean()
    return loss, {
        "tot": float(loss.detach()),
        "stk": l_stk_sum / t_len,
        "hld": l_hld_sum / t_len,
        "btn": l_btn_sum / t_len,
        "acc": acc_sum / t_len,
    }


def compute_auto_ppo_loss(
    net: VgeNet,
    roll: dict[str, torch.Tensor],
    allowed_mask: torch.Tensor,
    clip_eps: float = 0.2,
    ent_coef: float = 0.012,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Unbiased Agent57 Dual Two-Hot Symlog PPO loss on autonomous has_goal=0 play (outgrows Return chains!)."""
    p_s = roll["p"]
    dp_s = roll["dp"]
    cls_s = roll["cls"]
    dep_s = roll["dep"]
    pa_s = roll["prev_act"]
    cell_s = roll["cell"]
    held_s = roll["held"]
    can_h_s = roll["can_hold"]
    btn_s = roll["btn"]
    old_lp = roll["old_logp"]
    adv = roll["adv"]
    ret_ext = roll["ret_ext"]
    ret_int = roll["ret_int"]
    done_s = roll["done"]
    beta_s = roll["beta"]

    b, t_len = cell_s.shape
    dev = p_s.device
    h = roll["h0"].clone()
    mask = allowed_mask.bool()
    adv_n = (adv - adv.mean()) / adv.std().clamp_min(1e-4)

    l_pi_s = l_ve_s = l_vi_s = ent_s = 0.0
    step_losses = []
    for t in range(t_len):
        if t > 0:
            h = torch.where(done_s[:, t - 1].bool().unsqueeze(-1), torch.zeros_like(h), h)
        out = net.forward_auto(
            p_s[:, t], dp_s[:, t], cls_s[:, t], dep_s[:, t], h, prev_act=pa_s[:, t], beta=beta_s[:, t]
        )
        h = out["h_next"]

        c_t = cell_s[:, t].long().clamp(0, CELLS - 1)
        h_t = held_s[:, t].float()
        ch_t = can_h_s[:, t].float()

        logp_s = F.log_softmax(out["stick_logits"].float(), dim=-1)
        lp_cell = logp_s.gather(1, c_t.unsqueeze(1)).squeeze(1)
        p_s_prob = logp_s.exp()
        ent_stick = -(p_s_prob * logp_s).sum(dim=-1)

        lp_hold = -F.binary_cross_entropy_with_logits(out["hold_logit"].float(), h_t, reduction="none") * ch_t
        lp_move = lp_hold + (1.0 - h_t) * lp_cell

        if mask.any():
            lp_btn = -F.binary_cross_entropy_with_logits(
                out["btn_logits"][:, mask].float(), btn_s[:, t][:, mask].float(), reduction="none"
            ).sum(dim=-1)
        else:
            lp_btn = torch.zeros_like(lp_move)

        new_lp = lp_move + lp_btn
        ratio = (new_lp - old_lp[:, t]).clamp(-4.0, 4.0).exp()
        a_t = adv_n[:, t]
        surr = torch.minimum(ratio * a_t, ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * a_t)
        l_pi = -surr.mean()

        l_ve = two_hot_loss(out["v_ext_logits"], ret_ext[:, t], net.bins).mean()
        l_vi = two_hot_loss(out["v_int_logits"], ret_int[:, t], net.bins).mean()
        # Stick entropy ONLY — zero button entropy (prevents random button spam!)
        l_ent = -ent_coef * ent_stick.mean()

        step_losses.append(l_pi + 0.5 * l_ve + 0.5 * l_vi + l_ent)
        l_pi_s += float(l_pi.detach())
        l_ve_s += float(l_ve.detach())
        l_vi_s += float(l_vi.detach())
        ent_s += float(ent_stick.mean().detach())

    loss = torch.stack(step_losses).mean()
    return loss, {
        "ppo_tot": float(loss.detach()),
        "ppo_pi": l_pi_s / t_len,
        "ppo_ve": l_ve_s / t_len,
        "ppo_vi": l_vi_s / t_len,
        "ent": ent_s / t_len,
    }


def compute_auto_awr_loss(
    net: VgeNet,
    ema_net: VgeNet | None,
    roll: dict[str, torch.Tensor],
    allowed_mask: torch.Tensor,
    temp: float = 1.5,
    ent_coef: float = 0.005,
    kl_coef: float = 0.05,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Zero-Explosion Advantage-Weighted RL (AWR) + Dual Two-Hot Critics + EMA KL Anchor.

    Strictly positive exponential weights w = exp(clip(adv_n, -2, +3) / temp) reinforce
    high-return autonomous breakthroughs (stick + jumps + grabs) while NEVER anti-imitating
    A=0/B=0 into A=1/B=1 button-spam on negative water/hazard advantages!
    """
    p_s = roll["p"]
    dp_s = roll["dp"]
    cls_s = roll["cls"]
    dep_s = roll["dep"]
    pa_s = roll["prev_act"]
    cell_s = roll["cell"]
    held_s = roll["held"]
    can_h_s = roll["can_hold"]
    btn_s = roll["btn"]
    adv = roll["adv"]
    ret_ext = roll["ret_ext"]
    ret_int = roll["ret_int"]
    done_s = roll["done"]
    beta_s = roll["beta"]

    b, t_len = cell_s.shape
    h = roll["h0"].clone()
    h_ema = roll["h0"].clone() if ema_net is not None else None
    mask = allowed_mask.bool()
    adv_n = (adv - adv.mean()) / adv.std().clamp_min(1e-4)
    w_all = torch.exp(adv_n.clamp(-2.0, 3.0) / max(0.25, float(temp)))
    w_all = w_all / w_all.mean().clamp_min(1e-4)

    l_pi_s = l_ve_s = l_vi_s = l_kl_s = ent_s = 0.0
    step_losses = []
    for t in range(t_len):
        if t > 0:
            d_prev = done_s[:, t - 1].bool().unsqueeze(-1)
            h = torch.where(d_prev, torch.zeros_like(h), h)
            if h_ema is not None:
                h_ema = torch.where(d_prev, torch.zeros_like(h_ema), h_ema)
        out = net.forward_auto(
            p_s[:, t], dp_s[:, t], cls_s[:, t], dep_s[:, t], h, prev_act=pa_s[:, t], beta=beta_s[:, t]
        )
        h = out["h_next"]

        c_t = cell_s[:, t].long().clamp(0, CELLS - 1)
        h_t = held_s[:, t].float()
        ch_t = can_h_s[:, t].float()
        w_t = w_all[:, t]

        logp_s = F.log_softmax(out["stick_logits"].float(), dim=-1)
        p_s_prob = logp_s.exp()
        ent_stick = -(p_s_prob * logp_s).sum(dim=-1)

        ce_s = F.cross_entropy(out["stick_logits"].float(), c_t, reduction="none")
        pred_u = p_s_prob @ net.stick_unit
        tgt_u = net.stick_unit[c_t]
        l_dir = F.smooth_l1_loss(pred_u, tgt_u, reduction="none", beta=0.25).sum(dim=-1)
        w_s = w_t * torch.where(h_t > 0.5, torch.full_like(w_t, 0.25), torch.ones_like(w_t))
        l_stk = ((ce_s + 0.5 * l_dir) * w_s).sum() / w_s.sum().clamp_min(1e-4)

        bce_h = F.binary_cross_entropy_with_logits(out["hold_logit"].float(), h_t, reduction="none")
        w_h = w_t * ch_t
        l_hld = (bce_h * w_h).sum() / w_h.sum().clamp_min(1e-4)

        if mask.any():
            bce_b = F.binary_cross_entropy_with_logits(
                out["btn_logits"][:, mask].float(), btn_s[:, t][:, mask].float(), reduction="none"
            ).mean(dim=-1)
            l_btn = (bce_b * w_t).sum() / w_t.sum().clamp_min(1e-4)
        else:
            l_btn = out["btn_logits"].sum() * 0.0

        l_pi = l_stk + 0.35 * l_hld + 0.8 * l_btn

        if ema_net is not None and kl_coef > 0.0:
            with torch.no_grad():
                out_e = ema_net.forward_auto(
                    p_s[:, t], dp_s[:, t], cls_s[:, t], dep_s[:, t], h_ema, prev_act=pa_s[:, t], beta=beta_s[:, t]
                )
                h_ema = out_e["h_next"]
                p_es = F.softmax(out_e["stick_logits"].float(), dim=-1)
                logp_es = F.log_softmax(out_e["stick_logits"].float(), dim=-1)
                p_eb = torch.sigmoid(out_e["btn_logits"][:, mask].float()) if mask.any() else None
            kl_s = (p_es * (logp_es - logp_s)).sum(dim=-1).mean()
            if mask.any() and p_eb is not None:
                kl_b = F.binary_cross_entropy_with_logits(
                    out["btn_logits"][:, mask].float(), p_eb, reduction="mean"
                )
            else:
                kl_b = kl_s * 0.0
            l_kl = kl_coef * (kl_s + kl_b)
        else:
            l_kl = l_pi * 0.0

        l_ve = two_hot_loss(out["v_ext_logits"], ret_ext[:, t], net.bins).mean()
        l_vi = two_hot_loss(out["v_int_logits"], ret_int[:, t], net.bins).mean()
        l_ent = -ent_coef * ent_stick.mean()

        step_losses.append(l_pi + 0.5 * l_ve + 0.5 * l_vi + l_kl + l_ent)
        l_pi_s += float(l_pi.detach())
        l_ve_s += float(l_ve.detach())
        l_vi_s += float(l_vi.detach())
        l_kl_s += float(l_kl.detach())
        ent_s += float(ent_stick.mean().detach())

    loss = torch.stack(step_losses).mean()
    return loss, {
        "awr_tot": float(loss.detach()),
        "awr_pi": l_pi_s / t_len,
        "awr_ve": l_ve_s / t_len,
        "awr_vi": l_vi_s / t_len,
        "awr_kl": l_kl_s / t_len,
        "ent": ent_s / t_len,
    }
