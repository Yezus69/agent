import torch
import torch.nn as nn
import torch.nn.functional as F

from couch.adapter.base import CELLS
from couch.brain.motor.tracker import T_MAP_CH
from couch.brain.tri_eye import GRID_H, GRID_W


class _ResBlock(nn.Module):
    def __init__(self, c: int, drop: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1),
            nn.GroupNorm(8, c),
            nn.SiLU(),
            nn.Dropout2d(drop) if drop > 0 else nn.Identity(),
            nn.Conv2d(c, c, 3, padding=1),
            nn.GroupNorm(8, c),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(x + self.net(x))


class MotorNet(nn.Module):
    """Unified 10 Hz 3D Embodied Visual-Motor Policy ('the 8-year-old's hands').

    Two-stream anti-memorization architecture designed specifically for 3D scene generalization:
      1. Primary 3D Geometry + Target Grounding Stream (`depth_map` 4 ch + `t_map` 6 ch = 10 ch at 15x20):
         Clean, un-dropped 3D depth layout (walls, ledges, slopes, drops) + dense target grounding canvas.
      2. Regularized Semantic Context Stream (`z_dino` 12 PCA ch at 15x20):
         Compact bottleneck + heavy spatial Dropout2d(0.40) + training noise so the network CANNOT fingerprint
         individual training scenes and MUST steer from 3D geometry, target cues, and motion feedback.
      3. Direct Intent & Proprioception Skip (`s_vec`):
         Fed into BOTH the LayerNorm-GRU working memory AND directly into the action heads.
    """

    def __init__(self, nb: int = 9, dino_dim: int = 12, hidden: int = 256):
        super().__init__()
        self.nb = int(nb)
        self.dino_dim = int(dino_dim)
        self.s_dim = 33 + self.nb
        self.hidden = int(hidden)

        # Self-fitted orthogonal PCA basis (strictly from agent's own play; zero telemetry!)
        self.register_buffer("pca_mean", torch.zeros(768))
        self.register_buffer("pca_proj", torch.zeros(768, self.dino_dim))
        self.register_buffer("pca_ready", torch.tensor(False))

        # Stream 1: Crisp 3D Geometry + Target Canvas (depth_map 4ch + t_map 6ch = 10ch)
        self.geo_net = nn.Sequential(
            nn.Conv2d(4 + T_MAP_CH, 48, 3, padding=1),
            nn.GroupNorm(8, 48),
            nn.SiLU(),
            _ResBlock(48),
            nn.Conv2d(48, 64, 3, stride=2, padding=1),  # 8x10
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            _ResBlock(64),
            nn.Conv2d(64, 64, 3, stride=2, padding=1),  # 4x5
            nn.GroupNorm(8, 64),
            nn.SiLU(),
        )
        self.geo_reduce = nn.Conv2d(64, 16, 1)  # 16 * 4 * 5 = 320

        # Stream 2: Heavily regularized semantic context (material/surface/obstacle cues without scene memorization)
        self.sem_drop = nn.Dropout2d(0.45)
        self.sem_net = nn.Sequential(
            nn.Conv2d(self.dino_dim, 24, 3, stride=2, padding=1),  # 8x10
            nn.GroupNorm(8, 24),
            nn.SiLU(),
            nn.Dropout2d(0.30),
            nn.Conv2d(24, 32, 3, stride=2, padding=1),  # 4x5
            nn.GroupNorm(8, 32),
            nn.SiLU(),
        )
        self.sem_reduce = nn.Conv2d(32, 8, 1)  # 8 * 4 * 5 = 160

        self.sp_proj = nn.Sequential(
            nn.Linear(320 + 64 + 160 + 32, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Dropout(0.15),
        )

        self.prop = nn.Sequential(
            nn.Linear(self.s_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
        )
        self.fuse_ln = nn.LayerNorm(320)
        self.gru = nn.GRU(320, self.hidden, batch_first=True)
        self.post_ln = nn.LayerNorm(self.hidden)
        self.skip_proj = nn.Linear(320, self.hidden)

        # Action heads receive GRU memory PLUS direct intent/proprioception features (fast 10 Hz reflex path!)
        head_in = self.hidden + 128
        self.stick_head = nn.Sequential(nn.Linear(head_in, 160), nn.SiLU(), nn.Dropout(0.10), nn.Linear(160, CELLS))
        self.stick_emb = nn.Embedding(CELLS, 32)
        self.btn_head = nn.Sequential(nn.Linear(head_in + 32, 128), nn.SiLU(), nn.Linear(128, self.nb))
        self.value_head = nn.Sequential(nn.Linear(head_in, 128), nn.SiLU(), nn.Linear(128, 1))
        self.arrive_head = nn.Sequential(nn.Linear(head_in, 64), nn.SiLU(), nn.Linear(64, 1))

        nn.init.constant_(self.btn_head[-1].bias, -2.0)

    @torch.no_grad()
    def fit_pca(self, patches_768: torch.Tensor):
        x = patches_768.float()
        mu = x.mean(dim=0)
        xc = x - mu
        cov = (xc.T @ xc) / max(len(x), 1)
        val, vec = torch.linalg.eigh(cov)
        top_val = val.flip(0)[: self.dino_dim].clamp_min(1e-6)
        top_vec = vec.flip(1)[:, : self.dino_dim]
        self.pca_mean.copy_(mu.to(self.pca_mean.device))
        self.pca_proj.copy_((top_vec / top_val.sqrt()).to(self.pca_proj.device))
        self.pca_ready.fill_(True)

    @torch.no_grad()
    def project_dino(self, p: torch.Tensor) -> torch.Tensor:
        b = p.shape[0]
        if bool(self.pca_ready):
            z = ((p.float() - self.pca_mean) @ self.pca_proj).clamp(-5.0, 5.0)
        else:
            z = p.float()[..., : self.dino_dim]
        return z.view(b, GRID_H, GRID_W, self.dino_dim).permute(0, 3, 1, 2).contiguous()

    def encode_obs(
        self,
        z_dino: torch.Tensor,
        depth_map: torch.Tensor,
        t_map: torch.Tensor,
        s_vec: torch.Tensor,
        use_reg: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        geo_in = torch.cat([depth_map.float(), t_map.float()], dim=1)
        geo = self.geo_net(geo_in)  # (N, 64, 4, 5)
        geo_f = torch.cat([self.geo_reduce(geo).flatten(1), geo.mean(dim=(2, 3))], dim=-1)

        zf = z_dino.float()
        if self.training and use_reg:
            zf = self.sem_drop(zf + 0.35 * torch.randn_like(zf))
            keep_s = (torch.rand(zf.shape[0], 1, 1, 1, device=zf.device) > 0.25).float()
            zf = zf * keep_s
        sem = self.sem_net(zf)  # (N, 32, 4, 5)
        sem_f = torch.cat([self.sem_reduce(sem).flatten(1), sem.mean(dim=(2, 3))], dim=-1)

        v_feat = self.sp_proj(torch.cat([geo_f, sem_f], dim=-1))
        p_feat = self.prop(s_vec.float())
        return self.fuse_ln(torch.cat([v_feat, p_feat], dim=-1)), p_feat

    def forward_seq(
        self,
        z_dino: torch.Tensor,
        depth_map: torch.Tensor,
        t_map: torch.Tensor,
        s_vec: torch.Tensor,
        h0: torch.Tensor | None = None,
        stick_cond: torch.Tensor | None = None,
        use_reg: bool = True,
    ) -> dict[str, torch.Tensor]:
        B, T = z_dino.shape[:2]
        emb, p_feat = self.encode_obs(
            z_dino.reshape(B * T, *z_dino.shape[2:]),
            depth_map.reshape(B * T, *depth_map.shape[2:]),
            t_map.reshape(B * T, *t_map.shape[2:]),
            s_vec.reshape(B * T, *s_vec.shape[2:]),
            use_reg=use_reg,
        )
        emb = emb.view(B, T, 320)
        p_feat = p_feat.view(B, T, 128)
        out, hn = self.gru(emb, h0)
        h = self.post_ln(out + self.skip_proj(emb))
        head_in = torch.cat([h, p_feat], dim=-1)
        stick_logits = self.stick_head(head_in)
        stick_pick = stick_logits.argmax(dim=-1) if stick_cond is None else stick_cond.long()
        btn_logits = self.btn_head(torch.cat([head_in, self.stick_emb(stick_pick)], dim=-1))
        value = self.value_head(head_in).squeeze(-1)
        arrive_logit = self.arrive_head(head_in).squeeze(-1)
        return {
            "stick_logits": stick_logits,
            "btn_logits": btn_logits,
            "value": value,
            "arrive_logit": arrive_logit,
            "h_feat": h,
            "hn": hn,
        }

    def step(
        self,
        z_dino: torch.Tensor,
        depth_map: torch.Tensor,
        t_map: torch.Tensor,
        s_vec: torch.Tensor,
        h: torch.Tensor | None = None,
        deterministic: bool = True,
        temp: float = 1.0,
        allowed_btn: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        emb, p_feat = self.encode_obs(z_dino, depth_map, t_map, s_vec)
        out, hn = self.gru(emb.unsqueeze(1), h)
        feat = self.post_ln(out[:, 0] + self.skip_proj(emb))
        head_in = torch.cat([feat, p_feat], dim=-1)
        stick_logits = self.stick_head(head_in)
        if deterministic:
            stick = stick_logits.argmax(dim=-1)
        else:
            stick = torch.distributions.Categorical(logits=stick_logits / max(temp, 0.1)).sample()
        btn_logits = self.btn_head(torch.cat([head_in, self.stick_emb(stick)], dim=-1))
        if allowed_btn is not None:
            btn_logits = btn_logits.masked_fill(~allowed_btn[None], -20.0)
        btn_prob = torch.sigmoid(btn_logits)
        if deterministic:
            btn = (btn_prob > 0.5).long()
        else:
            btn = torch.bernoulli(btn_prob).long()
        value = self.value_head(head_in).squeeze(-1)
        arrive = torch.sigmoid(self.arrive_head(head_in).squeeze(-1))
        return {
            "stick": stick,
            "btn": btn,
            "stick_logits": stick_logits,
            "btn_logits": btn_logits,
            "value": value,
            "arrive": arrive,
            "hn": hn,
        }
