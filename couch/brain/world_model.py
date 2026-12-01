import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from couch.adapter.base import CELLS, stick_dir


def build_stick_table(device="cpu"):
    tab = torch.zeros(CELLS, 3, dtype=torch.float32, device=device)
    for c in range(CELLS):
        ux, uy, ring = stick_dir(c)
        tab[c, 0] = ux * (ring / 2.0)
        tab[c, 1] = uy * (ring / 2.0)
        tab[c, 2] = ring / 2.0
    return tab


def encode_pad(pad, stick_table=None):
    """Universal continuous controller encoding: (..., 1+NB) -> (..., 3+NB)."""
    if stick_table is None or stick_table.device != pad.device:
        stick_table = build_stick_table(pad.device)
    s_idx = pad[..., 0].long().clamp(0, CELLS - 1)
    s_vec = stick_table[s_idx]
    btns = (pad[..., 1:] > 0).float()
    return torch.cat([s_vec, btns], dim=-1)


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return F.rms_norm(x.float(), (x.shape[-1],), self.w.float(), self.eps).to(x.dtype)


class AdaBlock(nn.Module):
    """Action-conditioned Transformer block (AdaLN-Zero + QK-RMSNorm + Dropout)."""

    def __init__(self, d, heads=8, cond_d=None, dropout=0.1):
        super().__init__()
        self.h = heads
        self.dh = d // heads
        self.n1 = RMSNorm(d)
        self.n2 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.qn = RMSNorm(self.dh)
        self.kn = RMSNorm(self.dh)
        self.drop = nn.Dropout(dropout)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * d, d))
        self.cond = nn.Linear(cond_d or d, 6 * d)
        nn.init.zeros_(self.cond.weight)
        nn.init.zeros_(self.cond.bias)

    def forward(self, x, cond):
        B, N, D = x.shape
        g1, b1, a1, g2, b2, a2 = self.cond(cond).unsqueeze(1).chunk(6, dim=-1)
        h = self.n1(x) * (1.0 + g1) + b1
        q, k, v = self.qkv(h).view(B, N, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        q, k = self.qn(q), self.kn(k)
        attn = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, D)
        x = x + (1.0 + a1) * self.drop(self.proj(attn))
        h2 = self.n2(x) * (1.0 + g2) + b2
        x = x + (1.0 + a2) * self.drop(self.mlp(h2))
        return x


class ActionWorldModel(nn.Module):
    """Non-collapsing, manifold-bounded action-conditioned spatial latent world model."""

    def __init__(self, d_token=256, n_tokens=16, act_dim=12, layers=4, heads=8, dropout=0.1):
        super().__init__()
        self.d = d_token
        self.n_tokens = n_tokens
        self.act_dim = act_dim
        self.pos = nn.Parameter(torch.randn(1, n_tokens, d_token) * 0.02)
        self.act_enc = nn.Sequential(nn.Linear(act_dim, d_token), nn.SiLU(), nn.Linear(d_token, d_token))
        self.act_tok = nn.Linear(d_token, d_token)
        self.blocks = nn.ModuleList([AdaBlock(d_token, heads=heads, cond_d=d_token, dropout=dropout) for _ in range(layers)])
        self.out_norm = RMSNorm(d_token)
        self.out_head = nn.Linear(d_token, d_token)
        nn.init.zeros_(self.out_head.weight)
        nn.init.zeros_(self.out_head.bias)

    def step(self, s_tok, act_vec):
        # s_tok: (B, 16, D), act_vec: (B, act_dim) -> bounded manifold s_next: (B, 16, D)
        c = self.act_enc(act_vec)
        x = s_tok + self.pos
        a_tok = self.act_tok(c).unsqueeze(1)
        x = torch.cat([x, a_tok], dim=1)
        for blk in self.blocks:
            x = blk(x, c)
        delta = 2.0 * torch.tanh(self.out_head(self.out_norm(x[:, :self.n_tokens])) / 2.0)
        return 6.0 * torch.tanh((s_tok + delta) / 6.0)

    def rollout(self, s0, act_seq):
        s = s0
        preds = []
        for h in range(act_seq.shape[1]):
            s = self.step(s, act_seq[:, h])
            preds.append(s)
        return torch.stack(preds, dim=1)


def wm_loss(wm, s_seq, act_seq, n_cf=7, tau=0.15, nce_w=0.15):
    """Multi-step state + delta-direction + manifold-safe counterfactual action InfoNCE loss.

    Key stability fix: counterfactual rollouts are DETACHED from repulsive gradients so they
    cannot push the shared dynamics model off the frozen V-JEPA 2 manifold or blow up rollout norms.
    """
    B, Hp1, N, D = s_seq.shape
    H = Hp1 - 1
    s0 = s_seq[:, 0]
    tgt = s_seq[:, 1:]
    pred = wm.rollout(s0, act_seq)

    # 1. Multi-step state prediction loss (per-step L1/L2)
    l_state = F.smooth_l1_loss(pred, tgt)

    # 2. Explicit delta-direction cosine loss (prevents identity copying on moving moments)
    d_pred = (pred - s0[:, None]).flatten(2)
    d_true = (tgt - s0[:, None]).flatten(2)
    move_w = d_true.norm(dim=-1).clamp(min=0.1, max=10.0)
    move_w = move_w / move_w.mean().clamp(min=1e-6)
    cos_d = F.cosine_similarity(d_pred, d_true, dim=-1)
    l_delta = (move_w * (1.0 - cos_d)).mean()

    # 3. Safe same-state counterfactual InfoNCE (stop-grad on cf_pred so dynamics stay strictly on-manifold!)
    l_nce = pred.new_tensor(0.0)
    nce_acc = 0.0
    if nce_w > 0:
        horizons = [h for h in (2, 5, H - 1) if 0 <= h < H]
        cf_acts = []
        for k in range(n_cf):
            if k == 0:
                a_cf = act_seq.clone()
                a_cf[..., 0] = -a_cf[..., 0]
                a_cf[..., 1] = -a_cf[..., 1]
            elif k == 1:
                a_cf = act_seq.clone()
                ux, uy = act_seq[..., 0].clone(), act_seq[..., 1].clone()
                a_cf[..., 0], a_cf[..., 1] = -uy, ux
            else:
                shift = (k * 7 + 1) % max(1, B - 1) + 1
                perm = (torch.arange(B, device=s_seq.device) + shift) % B
                a_cf = act_seq[perm]
            cf_acts.append(a_cf)
        cf_acts = torch.stack(cf_acts, dim=1)  # (B, n_cf, H, A)
        with torch.no_grad():
            s0_rep = s0[:, None].expand(B, n_cf, N, D).reshape(B * n_cf, N, D)
            cf_pred = wm.rollout(s0_rep, cf_acts.reshape(B * n_cf, H, -1)).view(B, n_cf, H, N, D)

        a_diff = (cf_acts - act_seq[:, None]).abs().mean(dim=(-1, -2))
        valid_cf = a_diff > 0.08
        for h in horizons:
            cand = torch.cat([pred[:, h:h + 1], cf_pred[:, :, h]], dim=1)
            cand_d = F.normalize((cand - s0[:, None]).flatten(2), dim=-1)
            true_d = F.normalize((tgt[:, h] - s0).flatten(1), dim=-1).unsqueeze(1)
            cand_s = F.normalize(cand.flatten(2), dim=-1)
            true_s = F.normalize(tgt[:, h].flatten(1), dim=-1).unsqueeze(1)
            logits = (0.5 * (cand_d * true_d).sum(-1) + 0.5 * (cand_s * true_s).sum(-1)) / tau
            mask = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=s_seq.device), valid_cf], dim=1)
            logits = logits.masked_fill(~mask, -1e4)
            has_any = valid_cf.any(dim=1)
            if has_any.any():
                targets = torch.zeros(B, dtype=torch.long, device=s_seq.device)
                l_nce = l_nce + F.cross_entropy(logits[has_any], targets[has_any]) / len(horizons)
                nce_acc += float((logits[has_any].argmax(-1) == 0).float().mean()) / len(horizons)

    total = l_state + 0.35 * l_delta + nce_w * l_nce
    return total, {
        "l_state": float(l_state.detach()),
        "l_delta": float(l_delta.detach()),
        "l_nce": float(l_nce.detach()),
        "nce_acc": nce_acc,
        "cos_d_last": float(cos_d[:, -1].mean().detach()),
    }


@torch.no_grad()
def wm_empowerment(wm, s0, candidate_acts, horizon=6):
    """World-model intrinsic empowerment: predicted latent spread across distinct held actions.

    s0: (B, 16, D)
    candidate_acts: (M, act_dim) distinct held controller prototypes
    Returns: (B,) empowerment score (mean pairwise L2 / cosine spread of predicted futures)
    """
    B, N, D = s0.shape
    M = candidate_acts.shape[0]
    s_rep = s0[:, None].expand(B, M, N, D).reshape(B * M, N, D)
    a_seq = candidate_acts[None, :, None, :].expand(B, M, horizon, -1).reshape(B * M, horizon, -1)
    fut = wm.rollout(s_rep, a_seq)[:, -1].view(B, M, N * D)  # (B, M, F)
    # Center across actions M -> variance/spread of reachable future states!
    centered = fut - fut.mean(dim=1, keepdim=True)
    # RMS distance across action-conditioned futures (monotonic lower bound on I(A; S_{t+H} | S_t))
    emp_l2 = centered.pow(2).mean(dim=-1).sqrt().mean(dim=-1)
    return emp_l2


class ContrastiveGoalBrain(nn.Module):
    """Universal Contrastive RL reachability critic + hindsight goal-conditioned policy (H1+H3+H6).

    CRITICAL INVARIANT: Goal matching V(s, g), Q(s, a, g), and pi(a | s, g) operate strictly on
    spatial layout channels (:d//2), NEVER on instantaneous velocity channels (d//2:). Otherwise
    stationary goals reward freezing in place instead of moving to the goal!
    """

    def __init__(self, d_token=256, n_tokens=16, stick_n=CELLS, n_buttons=9, act_dim=None, d_emb=256):
        super().__init__()
        self.d = d_token
        self.d_static = d_token // 2
        self.n_tokens = n_tokens
        self.stick_n = stick_n
        self.n_buttons = n_buttons
        self.act_dim = act_dim or (3 + n_buttons)
        self.d_emb = d_emb
        self.pos = nn.Parameter(torch.randn(1, n_tokens, self.d_static) * 0.02)

        # Shared spatial-place encoder (static channels only!) -> 2 attention queries -> (B, 2*d_static)
        self.s_enc = nn.Sequential(
            RMSNorm(self.d_static),
            nn.Linear(self.d_static, self.d_static),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(self.d_static, self.d_static),
        )
        self.s_attn_q = nn.Parameter(torch.randn(1, 2, self.d_static) * 0.02)

        # Contrastive RL reachability heads: V(s, g) and Q(s, a, g)
        sp_dim = 2 * self.d_static
        self.phi_s = nn.Sequential(nn.Linear(sp_dim, d_emb), nn.SiLU(), nn.Linear(d_emb, d_emb))
        self.phi_sa = nn.Sequential(nn.Linear(sp_dim + self.act_dim, d_emb), nn.SiLU(), nn.Linear(d_emb, d_emb))
        self.psi_g = nn.Sequential(nn.Linear(sp_dim, d_emb), nn.SiLU(), nn.Linear(d_emb, d_emb))
        self.log_temp = nn.Parameter(torch.tensor(math.log(10.0)))

        # Goal-conditioned policy: spatial comparison [s_static, g_static, g_static - s_static]
        self.pol_pos = nn.Parameter(torch.randn(1, n_tokens, d_token) * 0.02)
        self.pol_in = nn.Linear(3 * self.d_static, d_token)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_token, nhead=8, dim_feedforward=2 * d_token, dropout=0.15,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.pol_tr = nn.TransformerEncoder(enc_layer, num_layers=2, enable_nested_tensor=False)
        self.pol_norm = RMSNorm(d_token)
        self.pol_drop = nn.Dropout(0.15)
        self.stick_head = nn.Linear(d_token, stick_n)
        self.btn_head = nn.Linear(d_token, n_buttons)

    def pool_state(self, s_tok):
        ss = s_tok[..., :self.d_static]
        h = self.s_enc(ss + self.pos)
        q = self.s_attn_q.expand(h.shape[0], -1, -1)
        w = (q @ h.transpose(1, 2)) / math.sqrt(self.d_static)
        return (w.softmax(-1) @ h).flatten(1)

    def value_sg(self, s_tok, g_tok):
        ps = F.normalize(self.phi_s(self.pool_state(s_tok)), dim=-1)
        pg = F.normalize(self.psi_g(self.pool_state(g_tok)), dim=-1)
        temp = self.log_temp.exp().clamp(1.0, 50.0)
        return (ps * pg).sum(-1) * temp

    def crl_loss(self, s_tok, act_vec, g_tok):
        sp = self.pool_state(s_tok)
        gp = self.pool_state(g_tok)
        ps = F.normalize(self.phi_s(sp), dim=-1)
        psa = F.normalize(self.phi_sa(torch.cat([sp, act_vec], dim=-1)), dim=-1)
        pg = F.normalize(self.psi_g(gp), dim=-1)
        temp = self.log_temp.exp().clamp(1.0, 50.0)
        labels = torch.arange(len(s_tok), device=s_tok.device)
        logits_v = (ps @ pg.T) * temp
        logits_q = (psa @ pg.T) * temp
        lv = 0.5 * (F.cross_entropy(logits_v, labels) + F.cross_entropy(logits_v.T, labels))
        lq = 0.5 * (F.cross_entropy(logits_q, labels) + F.cross_entropy(logits_q.T, labels))
        adv = (logits_q.diagonal() - logits_v.diagonal()).detach()
        return lv + lq, {
            "crl_v_acc": float((logits_v.argmax(-1) == labels).float().mean()),
            "crl_q_acc": float((logits_q.argmax(-1) == labels).float().mean()),
            "adv": adv,
        }

    def policy_logits(self, s_tok, g_tok):
        ss = s_tok[..., :self.d_static]
        gg = g_tok[..., :self.d_static]
        x = self.pol_in(torch.cat([ss, gg, gg - ss], dim=-1)) + self.pol_pos
        h = self.pol_drop(self.pol_norm(self.pol_tr(x)).mean(dim=1))
        return self.stick_head(h), self.btn_head(h)

    def policy_loss(self, s_tok, g_tok, pad, weights=None):
        s_lg, b_lg = self.policy_logits(s_tok, g_tok)
        s_tgt = pad[:, 0].long().clamp(0, self.stick_n - 1)
        b_tgt = (pad[:, 1:1 + self.n_buttons] > 0).float()
        ls = F.cross_entropy(s_lg, s_tgt, reduction="none")
        lb = F.binary_cross_entropy_with_logits(b_lg, b_tgt, reduction="none").mean(dim=-1)
        loss_per = ls + lb
        if weights is not None:
            w = weights / weights.mean().clamp(min=1e-6)
            loss = (w * loss_per).mean()
        else:
            loss = loss_per.mean()
        acc = float((s_lg.argmax(-1) == s_tgt).float().mean())
        return loss, acc

    @torch.no_grad()
    def act_mpc(self, wm, s_tok, g_tok, candidate_pads, stick_table, horizon=8, policy_prior_w=0.5):
        """H3-legal world-model imagination planning + goal-conditioned policy prior.

        Scores imagined future spatial layout (:d_static) against goal layout (:d_static) via
        V_crl(s_hat_{t+H}, g) + spatial cosine + Q_crl(s_t, a, g) + policy prior.
        """
        B, N, D = s_tok.shape
        K = candidate_pads.shape[0]
        c_vec = encode_pad(candidate_pads, stick_table)  # (K, A)
        s_rep = s_tok[:, None].expand(B, K, N, D).reshape(B * K, N, D)
        a_seq = c_vec[None, :, None, :].expand(B, K, horizon, -1).reshape(B * K, horizon, -1)
        fut = wm.rollout(s_rep, a_seq)[:, -1]  # (B*K, 16, D)
        g_rep = g_tok[:, None].expand(B, K, N, D).reshape(B * K, N, D)

        # Score strictly on static spatial channels (:d_static) — zero velocity-matching bias!
        v_score = self.value_sg(fut, g_rep).view(B, K)
        # Also include direct Q(s_t, a, g) reachability score
        sp = self.pool_state(s_tok)[:, None].expand(B, K, -1).reshape(B * K, -1)
        psa = F.normalize(self.phi_sa(torch.cat([sp, c_vec[None].expand(B, K, -1).reshape(B * K, -1)], dim=-1)), dim=-1)
        pg = F.normalize(self.psi_g(self.pool_state(g_tok)), dim=-1)[:, None].expand(B, K, -1).reshape(B * K, -1)
        temp = self.log_temp.exp().clamp(1.0, 50.0)
        q_score = ((psa * pg).sum(-1) * temp).view(B, K)

        cos_score = F.cosine_similarity(
            fut[..., :self.d_static].flatten(1),
            g_rep[..., :self.d_static].flatten(1),
            dim=-1,
        ).view(B, K)
        score = v_score + 0.5 * q_score + 3.0 * cos_score

        if policy_prior_w > 0:
            s_lg, b_lg = self.policy_logits(s_tok, g_tok)
            s_lp = s_lg.log_softmax(-1)
            b_p = torch.sigmoid(b_lg)
            cand_s = candidate_pads[:, 0].long()
            cand_b = (candidate_pads[:, 1:1 + self.n_buttons] > 0).float()
            lp_s = s_lp[:, cand_s]
            lp_b = (cand_b[None] * (b_p[:, None].clamp(1e-5).log()) + (1 - cand_b[None]) * ((1 - b_p[:, None]).clamp(1e-5).log())).mean(-1)
            score = score + policy_prior_w * (lp_s + lp_b)

        best_k = score.argmax(dim=-1)
        return candidate_pads[best_k].to(torch.uint8)
