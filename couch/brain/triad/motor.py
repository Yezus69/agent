import numpy as np
import torch
import torch.nn.functional as F

from couch.adapter.base import CELLS, stick_dir

GRID_H, GRID_W = 15, 20
STILL = 12
UNIT = np.array([stick_dir(c)[:2] for c in range(CELLS)], dtype=np.float32)
RING = np.array([stick_dir(c)[2] for c in range(CELLS)], dtype=np.int64)
OUTER32 = np.flatnonzero(RING == 2)
OUTER_UNIT = UNIT[OUTER32]
DIR_BUTTONS = frozenset(("C_LEFT", "C_RIGHT", "C_UP", "C_DOWN", "D_LEFT", "D_RIGHT", "D_UP", "D_DOWN"))
OPPOSITE_BUTTONS = (("C_LEFT", "C_RIGHT"), ("C_UP", "C_DOWN"), ("D_LEFT", "D_RIGHT"), ("D_UP", "D_DOWN"))


def loss_jacobian(net, u: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    target = flow.float() / net.flow_scale.clamp_min(1e-4)
    pred = u.float() @ net.J.T
    return F.smooth_l1_loss(pred, target, beta=0.5)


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
