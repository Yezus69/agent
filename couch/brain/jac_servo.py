from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from couch.adapter.base import CELLS, stick_dir
from couch.perception.encoder import Eyes

GRID_H, GRID_W = 15, 20
STILL = 12
UNIT = np.array([stick_dir(c)[:2] for c in range(CELLS)], dtype=np.float32)
RING = np.array([stick_dir(c)[2] for c in range(CELLS)], dtype=np.int64)
OUTER32 = np.flatnonzero(RING == 2)
OUTER_UNIT = UNIT[OUTER32]
DIR_BUTTONS = frozenset(("C_LEFT", "C_RIGHT", "C_UP", "C_DOWN", "D_LEFT", "D_RIGHT", "D_UP", "D_DOWN"))
OPPOSITE_BUTTONS = (("C_LEFT", "C_RIGHT"), ("C_UP", "C_DOWN"), ("D_LEFT", "D_RIGHT"), ("D_UP", "D_DOWN"))


def _make_xy_grid():
    xs = torch.linspace(-1.0 + 1.0 / GRID_W, 1.0 - 1.0 / GRID_W, GRID_W)
    ys = torch.linspace(-1.0 + 1.0 / GRID_H, 1.0 - 1.0 / GRID_H, GRID_H)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([xx, yy], dim=0)


class JacServoNet(nn.Module):
    def __init__(self, n_buttons: int, d_in: int = 768, ch: int = 96):
        super().__init__()
        self.n_buttons = int(n_buttons)
        self.ch = int(ch)
        self.J = nn.Parameter(torch.eye(2, dtype=torch.float32))
        self.register_buffer("flow_scale", torch.ones(2, dtype=torch.float32))
        self.register_buffer("stall_thr", torch.tensor(0.965, dtype=torch.float32))
        self.register_buffer("xy_grid", _make_xy_grid())

        self.proj_p = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, ch))
        self.proj_d = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, 32))
        self.proj_c = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, 32))

        self.conv1 = nn.Sequential(
            nn.Conv2d(ch + 32 + 2, ch, 3, padding=1),
            nn.GroupNorm(8, ch),
            nn.GELU(),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1, groups=ch),
            nn.Conv2d(ch, ch, 1),
            nn.GroupNorm(8, ch),
            nn.GELU(),
            nn.Dropout2d(0.15),
        )
        self.ptr = nn.Conv2d(ch, 1, 1)
        self.head = nn.Sequential(
            nn.Dropout(0.15),
            nn.Linear(ch * 3 + 32 + 2, 96),
            nn.GELU(),
            nn.Linear(96, 1 + self.n_buttons),
        )

    def forward(self, p: torch.Tensor, dp: torch.Tensor, cls: torch.Tensor):
        b = p.shape[0]
        p = p.float()
        dp = dp.float()
        cls = cls.float()

        fp = self.proj_p(p).view(b, GRID_H, GRID_W, -1).permute(0, 3, 1, 2)
        fd = self.proj_d(dp).view(b, GRID_H, GRID_W, -1).permute(0, 3, 1, 2)
        xy = self.xy_grid.unsqueeze(0).expand(b, -1, -1, -1)
        x = self.conv1(torch.cat([fp, fd, xy], dim=1))
        x = x + self.conv2(x)

        logits = self.ptr(x).flatten(1)
        w = F.softmax(logits, dim=-1)
        xy_flat = self.xy_grid.flatten(1).T
        xy_hat = w @ xy_flat

        x_flat = x.flatten(2)
        f_att = torch.bmm(x_flat, w.unsqueeze(-1)).squeeze(-1)
        f_avg = x_flat.mean(dim=-1)
        f_max = x_flat.amax(dim=-1)
        f_cls = self.proj_c(cls)

        out = self.head(torch.cat([f_att, f_avg, f_max, f_cls, xy_hat], dim=-1))
        fwd_hat = torch.tanh(out[:, 0])
        btn_logits = out[:, 1:]
        return logits, xy_hat, fwd_hat, btn_logits

    def polar_R(self) -> torch.Tensor:
        u, _, vt = torch.linalg.svd(self.J.float())
        return u @ vt


def loss_jacobian(net: JacServoNet, u: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    target = flow.float() / net.flow_scale.clamp_min(1e-4)
    pred = u.float() @ net.J.T
    return F.smooth_l1_loss(pred, target, beta=0.5)


def loss_target(
    net: JacServoNet,
    p: torch.Tensor,
    dp: torch.Tensor,
    cls: torch.Tensor,
    tgt_xy: torch.Tensor,
    tgt_f: torch.Tensor,
    tgt_b: torch.Tensor,
    allowed: torch.Tensor,
    pos_weight: torch.Tensor | None = None,
    sigma: float = 0.22,
):
    logits, xy_hat, fwd_hat, btn_logits = net(p, dp, cls)
    xy_flat = net.xy_grid.flatten(1).T.unsqueeze(0)
    dist2 = ((xy_flat - tgt_xy.unsqueeze(1)) ** 2).sum(dim=-1)
    q = F.softmax(-dist2 / (2.0 * sigma * sigma), dim=-1)
    log_q = torch.log(q.clamp_min(1e-8))
    l_map = (q * (log_q - F.log_softmax(logits, dim=-1))).sum(dim=-1).mean()
    l_xy = F.smooth_l1_loss(xy_hat, tgt_xy, beta=0.15)
    l_f = F.smooth_l1_loss(fwd_hat, tgt_f, beta=0.25)

    mask = allowed.bool()
    if mask.any():
        pw = pos_weight[mask] if pos_weight is not None else None
        l_btn = F.binary_cross_entropy_with_logits(btn_logits[:, mask], tgt_b[:, mask], pos_weight=pw)
    else:
        l_btn = btn_logits.sum() * 0.0
    total = 0.5 * l_map + 2.0 * l_xy + 1.0 * l_f + 1.0 * l_btn
    return total, {"map": float(l_map.detach()), "xy": float(l_xy.detach()), "f": float(l_f.detach()), "btn": float(l_btn.detach())}


@torch.no_grad()
def extract_bg_patches(p: torch.Tensor) -> torch.Tensor:
    b = p.shape[0]
    return F.normalize(p.float().view(b, GRID_H, GRID_W, -1)[:, 2:10].reshape(b, -1, p.shape[-1]), dim=-1)


@torch.no_grad()
def measure_visual_flow(p0: torch.Tensor, p1: torch.Tensor, d0: torch.Tensor, d1: torch.Tensor):
    b = p0.shape[0]
    dev = p0.device
    p0n = F.normalize(p0.float().view(b, GRID_H, GRID_W, -1), dim=-1)
    p1n = F.normalize(p1.float().view(b, GRID_H, GRID_W, -1), dim=-1)

    src = p0n[:, 1:12, 1:19].reshape(b, -1, p0n.shape[-1])
    dst = p1n.reshape(b, GRID_H * GRID_W, -1)
    sim = torch.bmm(src, dst.transpose(1, 2))
    topv, topi = sim.topk(5, dim=-1)
    w = F.softmax(topv * 20.0, dim=-1)

    gr = torch.arange(GRID_H, device=dev, dtype=torch.float32)[:, None].expand(GRID_H, GRID_W).reshape(-1)
    gc = torch.arange(GRID_W, device=dev, dtype=torch.float32)[None, :].expand(GRID_H, GRID_W).reshape(-1)
    qr = (w * gr[topi]).sum(dim=-1)
    qc = (w * gc[topi]).sum(dim=-1)

    pr = torch.arange(1, 12, device=dev, dtype=torch.float32)[:, None].expand(11, 18).reshape(1, -1)
    pc = torch.arange(1, 19, device=dev, dtype=torch.float32)[None, :].expand(11, 18).reshape(1, -1)
    ok = (topv[:, :, 0] > 0.62) & ((qr - pr).abs() <= 4.0) & ((qc - pc).abs() <= 6.0)

    d1_flat = d1.float().reshape(b, -1)
    d1_q = (w * torch.gather(d1_flat.unsqueeze(1).expand(-1, src.shape[1], -1), 2, topi)).sum(dim=-1)
    d0_p = d0.float()[:, 1:12, 1:19].reshape(b, -1)
    dd = d1_q - d0_p
    du = (qc - pc) / float(GRID_W)

    flow = torch.zeros(b, 2, device=dev, dtype=torch.float32)
    valid = torch.zeros(b, device=dev, dtype=torch.bool)
    for i in range(b):
        m = ok[i]
        if int(m.sum()) >= 20:
            flow[i, 0] = -du[i, m].mean()
            flow[i, 1] = dd[i, m].median()
            valid[i] = True
    return flow, valid


def steer_to_cells(
    R_np: np.ndarray,
    tx: np.ndarray,
    fwd: np.ndarray,
    gain_x: float = 1.6,
    btn_any: np.ndarray | None = None,
    fallback_x: np.ndarray | None = None,
) -> np.ndarray:
    vx = gain_x * np.asarray(tx, dtype=np.float32)
    vy = np.asarray(fwd, dtype=np.float32)
    v = np.stack([vx, vy], axis=-1)
    norm = np.linalg.norm(v, axis=-1)
    idle = norm < 0.08
    if idle.any():
        v = v.copy()
        if fallback_x is not None:
            fb = np.asarray(fallback_x, dtype=np.float32)
            v[idle, 0] = fb[idle]
            v[idle, 1] = 0.0
        else:
            v[idle, 0] = 0.0
            v[idle, 1] = 0.25
    u = v @ R_np
    dots = u @ OUTER_UNIT.T
    cells = OUTER32[dots.argmax(axis=-1)].astype(np.uint8)
    if btn_any is not None:
        cells = np.where(idle & btn_any, STILL, cells)
    return cells


def button_swap_indices(buttons: tuple[str, ...]) -> list[tuple[int, int]]:
    names = list(buttons)
    pairs = []
    for a, b in (("C_LEFT", "C_RIGHT"), ("D_LEFT", "D_RIGHT")):
        if a in names and b in names:
            pairs.append((names.index(a), names.index(b)))
    return pairs


def apply_button_hygiene(
    btn_probs: np.ndarray,
    allowed: np.ndarray,
    buttons: tuple[str, ...],
    hold_len: np.ndarray,
    thr: float = 0.5,
    max_hold: int = 4,
) -> np.ndarray:
    _, nb = btn_probs.shape
    on = (btn_probs >= thr) & allowed[None, :]
    names = list(buttons)

    for a, b in OPPOSITE_BUTTONS:
        if a in names and b in names:
            ia, ib = names.index(a), names.index(b)
            both = on[:, ia] & on[:, ib]
            if both.any():
                pick_a = btn_probs[:, ia] >= btn_probs[:, ib]
                on[both, ia] = pick_a[both]
                on[both, ib] = ~pick_a[both]

    continuous = {i for i, name in enumerate(names) if name in DIR_BUTTONS}
    for j in range(nb):
        if j in continuous:
            continue
        release = on[:, j] & (hold_len[:, j] >= max_hold)
        on[release, j] = False

    hold_len[:] = np.where(on, hold_len + 1, 0)
    return on.astype(np.uint8)


class JacServoArm:
    def __init__(self, ckpt=None, buttons=(), allowed=None, device="cuda:0", seed=0, net=None, eyes=None):
        self.buttons = tuple(buttons)
        self.nb = len(self.buttons)
        self.allowed = np.ones(self.nb, dtype=bool) if allowed is None else np.asarray(allowed, dtype=bool)
        self.device = torch.device(device)
        self.rng = np.random.default_rng(int(seed))
        self.gain_x = 1.6
        self.btn_thr = 0.5

        if net is not None:
            self.net = net.to(self.device)
            self.ckpt_btn_map = list(range(self.nb))
        elif ckpt is not None:
            ckpt_path = Path(ckpt)
            if not ckpt_path.is_file():
                raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
            data = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            ckpt_btns = tuple(data["buttons"])
            ch = int(data.get("ch", 96))
            self.net = JacServoNet(n_buttons=len(ckpt_btns), ch=ch).to(self.device).eval()
            self.net.load_state_dict(data["model"], strict=False)
            self.ckpt_btn_map = [ckpt_btns.index(b) if b in ckpt_btns else -1 for b in self.buttons]
            self.gain_x = float(data.get("gain_x", 1.6))
            self.btn_thr = float(data.get("btn_thr", 0.5))
        else:
            self.net = JacServoNet(n_buttons=self.nb).to(self.device).eval()
            self.ckpt_btn_map = list(range(self.nb))

        self.sync_calibration()
        self.eyes = eyes
        static_in = getattr(getattr(eyes, "encoder", None), "static_in", None)
        self.eyes_bs = int(static_in.shape[0]) if static_in is not None else -1
        self.n = 0

    def sync_calibration(self):
        self.R_np = self.net.polar_R().detach().cpu().numpy().astype(np.float32)
        self.stall_thr = float(self.net.stall_thr.detach().cpu().item())

    def _ensure_eyes(self, n: int):
        if self.eyes is None or self.eyes_bs != n:
            self.eyes = Eyes(self.device, hw=(240, 320), batch_size=n)
            self.eyes_bs = n

    @torch.inference_mode()
    def _warmup_net(self, n: int):
        was_train = self.net.training
        self.net.eval()
        p0 = torch.zeros(n, GRID_H * GRID_W, 768, device=self.device, dtype=torch.float16)
        c0 = torch.zeros(n, 768, device=self.device, dtype=torch.float16)
        _ = self.net(p0, p0, c0)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        if was_train:
            self.net.train()

    def reset(self, n: int):
        self.n = int(n)
        self._ensure_eyes(self.n)
        self._warmup_net(self.n)
        self.prev_p = None
        self.bg_ring = None
        self.ring_idx = 0
        self.hold_len = np.zeros((self.n, self.nb), dtype=np.int32)
        self.stall_cnt = np.zeros(self.n, dtype=np.int32)
        self.escape_left = np.zeros(self.n, dtype=np.int32)
        self.free_ticks = np.full(self.n, 100, dtype=np.int32)
        self.escape_sign = np.where((np.arange(self.n) % 2) == 0, 1.0, -1.0).astype(np.float32)

    @torch.inference_mode()
    def _encode(self, frames: np.ndarray):
        return self.eyes(frames)

    def update_state(self, p: torch.Tensor, first: np.ndarray):
        bg = extract_bg_patches(p)
        if self.prev_p is None:
            self.prev_p = p.clone()
            self.bg_ring = bg.unsqueeze(0).repeat(4, 1, 1, 1)
            self.ring_idx = 0
            dp = torch.zeros_like(p)
            sim4 = np.zeros(self.n, dtype=np.float32)
            return dp, sim4

        first_t = torch.as_tensor(first, device=p.device, dtype=torch.bool)
        prev = torch.where(first_t[:, None, None], p, self.prev_p)
        dp = p - prev
        self.prev_p = p.clone()

        prev_bg4 = self.bg_ring[self.ring_idx % 4]
        sim4 = torch.quantile((bg * prev_bg4).sum(dim=-1), 0.75, dim=-1).cpu().numpy()

        if first.any():
            for k in range(4):
                self.bg_ring[k, first_t] = bg[first_t]
            self.hold_len[first] = 0
            self.stall_cnt[first] = 0
            self.escape_left[first] = 0
            self.free_ticks[first] = 100
            sim4[first] = 0.0

        self.bg_ring[self.ring_idx % 4] = bg
        self.ring_idx += 1
        return dp, sim4

    @torch.inference_mode()
    def warm(self, frames: np.ndarray):
        p, cls = self._encode(frames)
        dp, _ = self.update_state(p, np.zeros(self.n, dtype=bool))
        _ = self.net(p, dp, cls)

    @torch.inference_mode()
    def act_from_obs(
        self,
        p: torch.Tensor,
        dp: torch.Tensor,
        cls: torch.Tensor,
        sim4: np.ndarray,
        eps_noise: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        _, xy_hat, fwd_hat, btn_logits = self.net(p, dp, cls)

        tx = xy_hat[:, 0].cpu().numpy()
        fwd = fwd_hat.cpu().numpy()
        if eps_noise > 0.0:
            gen = self.rng if rng is None else rng
            tx = np.clip(tx + gen.normal(0.0, eps_noise, size=self.n).astype(np.float32), -1.0, 1.0)

        raw_probs = torch.sigmoid(btn_logits).cpu().numpy()
        probs = np.zeros((self.n, self.nb), dtype=np.float32)
        for j, cj in enumerate(self.ckpt_btn_map):
            if cj >= 0:
                probs[:, j] = raw_probs[:, cj]

        stalled_tick = (sim4 > self.stall_thr) & (self.escape_left == 0)
        self.stall_cnt = np.where(stalled_tick, self.stall_cnt + 1, np.maximum(0, self.stall_cnt - 1))
        trigger = self.stall_cnt >= 7
        if trigger.any():
            # Keep turning the same way on consecutive stalls (exits concave corners); flip only after moving freely
            flip = trigger & (self.free_ticks >= 25)
            self.escape_sign[flip] *= -1.0
            self.escape_left[trigger] = 7
            self.stall_cnt[trigger] = 0
            self.free_ticks[trigger] = 0

        esc = self.escape_left > 0
        if esc.any():
            tx = np.where(esc, self.escape_sign, tx)
            fwd = np.where(esc, -0.25, fwd)
            self.escape_left[esc] -= 1
        self.free_ticks[~esc] += 1

        btns = apply_button_hygiene(probs, self.allowed, self.buttons, self.hold_len, thr=self.btn_thr)
        cells = steer_to_cells(
            self.R_np, tx, fwd, gain_x=self.gain_x, btn_any=btns.any(axis=1), fallback_x=self.escape_sign
        )
        return np.concatenate([cells[:, None], btns], axis=1).astype(np.uint8)

    @torch.inference_mode()
    def act(self, frames: np.ndarray, first: np.ndarray) -> np.ndarray:
        first = np.asarray(first, dtype=bool)
        p, cls = self._encode(frames)
        dp, sim4 = self.update_state(p, first)
        return self.act_from_obs(p, dp, cls, sim4)

    def observe(self, executed_pad: np.ndarray):
        pass
