import torch
import torch.nn.functional as F

N_BINS = 65
BIN_MIN, BIN_MAX = -8.0, 8.0


def symlog(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(x.abs())


def symexp(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.expm1(x.abs().clamp_max(12.0))


def two_hot_encode(y: torch.Tensor, bins: torch.Tensor) -> torch.Tensor:
    y_c = y.clamp(float(bins[0]), float(bins[-1]))
    step = float(bins[1] - bins[0])
    pos = (y_c - bins[0]) / step
    lo = pos.floor().long().clamp(0, len(bins) - 2)
    hi = lo + 1
    w_hi = (pos - lo.float()).clamp(0.0, 1.0)
    w_lo = 1.0 - w_hi
    out = torch.zeros(*y.shape, len(bins), device=y.device, dtype=torch.float32)
    out.scatter_add_(-1, lo.unsqueeze(-1), w_lo.unsqueeze(-1))
    out.scatter_add_(-1, hi.unsqueeze(-1), w_hi.unsqueeze(-1))
    return out


def two_hot_decode(logits: torch.Tensor, bins: torch.Tensor) -> torch.Tensor:
    probs = F.softmax(logits.float(), dim=-1)
    return symexp((probs * bins.view(*([1] * (logits.ndim - 1)), -1)).sum(dim=-1))


def two_hot_loss(logits: torch.Tensor, target_raw: torch.Tensor, bins: torch.Tensor) -> torch.Tensor:
    tgt = two_hot_encode(symlog(target_raw.float()), bins)
    return -(tgt * F.log_softmax(logits.float(), dim=-1)).sum(dim=-1)
