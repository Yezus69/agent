import numpy as np
import pytest
import torch

from couch.assessor.psi_kappa import Assessor, kappa_loss, psi_loss
from couch.assessor.thresholds import tau_from_fpr
from couch.assessor.versions import Version, next_w, phi_target

T = 8 + 80
WEIGHTS = {"end": 0.5, "pair": 1.0, "within": 0.5, "camera": 0.5, "bootstrap": 0.2}

CLIP_KEYS = {
    "f": ("float", (T, 340)),
    "valid": ("u8", (T,)),
    "goal_inputs": ("float", (936,)),
    "end_state": ("long", ()),
    "end_w": ("float", ()),
    "within": ("long", ()),
    "camera_only": ("u8", ()),
    "phi_target": ("float", (T,)),
    "bootstrap_mask": ("u8", (T,)),
}
PAIR_KEYS = {
    "f_before": ("float", (8, 340)),
    "f_after": ("float", (8, 340)),
    "goal_inputs": ("float", (936,)),
    "dt": ("float", ()),
    "answer": ("long", ()),
}


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def clips_batch(b=8, n_pairs=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    n_valid = torch.full((b,), T, dtype=torch.long)
    n_valid[::2] = 8 + 60
    valid = (torch.arange(T)[None] < n_valid[:, None]).to(torch.uint8)
    pair_idx = torch.randint(0, b, (n_pairs, 2), generator=g)
    return {
        "f": torch.randn(b, T, 340, generator=g) * valid[:, :, None],
        "valid": valid,
        "goal_inputs": torch.randn(b, 936, generator=g),
        "end_state": torch.randint(0, 4, (b,), generator=g),
        "end_w": torch.tensor([1.0, 0.5, 0.0, 1.0, 1.0, 0.5, 1.0, 0.0][:b]),
        "within": torch.tensor([1, -1, 0, 1, 0, -1, 1, 0][:b]),
        "camera_only": torch.tensor([0, 0, 1, 0, 1, 0, 0, 1][:b], dtype=torch.uint8),
        "phi_target": torch.rand(b, T, generator=g),
        "bootstrap_mask": (torch.rand(b, T, generator=g) > 0.3).to(torch.uint8) * valid,
        "pair_idx": pair_idx,
        "preferred": torch.randint(0, 2, (n_pairs,), generator=g),
    }


def pairs_batch(b=16, seed=1):
    g = torch.Generator().manual_seed(seed)
    return {
        "f_before": torch.randn(b, 8, 340, generator=g),
        "f_after": torch.randn(b, 8, 340, generator=g),
        "goal_inputs": torch.randn(b, 936, generator=g),
        "dt": torch.randint(20, 800, (b,), generator=g).float(),
        "answer": torch.randint(0, 3, (b,), generator=g),
    }


def test_batch_keys():
    c, p = clips_batch(), pairs_batch()
    for k, (_, shape) in CLIP_KEYS.items():
        assert tuple(c[k].shape[1:]) == shape, k
    assert c["pair_idx"].shape[1] == 2 and c["preferred"].shape == (c["pair_idx"].shape[0],)
    for k, (_, shape) in PAIR_KEYS.items():
        assert tuple(p[k].shape[1:]) == shape, k


def test_shapes_and_param_counts():
    a = Assessor()
    f, g = torch.randn(4, 8, 340), torch.randn(4, 936)
    assert a.window(f).shape == (4, 256)
    p = a.psi(f, g)
    assert p.shape == (4,) and ((p > 0) & (p < 1)).all()
    assert a.kappa(f, torch.randn(4, 8, 340), g, torch.tensor([10.0, 50, 100, 400])).shape == (4, 3)
    psi_params = n_params(a.inp) + a.temb.numel() + n_params(a.blocks) + n_params(a.gc) + n_params(a.psi_mlp)
    kappa, total = n_params(a.kappa_mlp), n_params(a)
    print(f"assessor params: psi {psi_params / 1e6:.2f}M, kappa mlp {kappa / 1e6:.2f}M, all {total / 1e6:.2f}M")
    assert 1.5e6 < psi_params < 3e6


def test_losses_reach_every_parameter():
    torch.manual_seed(0)
    a = Assessor()
    opt = torch.optim.Adam(a.parameters(), 1e-3)
    loss, parts = psi_loss(a, clips_batch(), WEIGHTS)
    assert set(parts) == set(WEIGHTS) and all(torch.isfinite(v) for v in parts.values())
    (loss + kappa_loss(a, pairs_batch())).backward()
    opt.step()
    opt.zero_grad()
    (psi_loss(a, clips_batch(), WEIGHTS)[0] + kappa_loss(a, pairs_batch())).backward()
    for name, p in a.named_parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0, name


def test_psi_loss_ignores_padded_ticks():
    torch.manual_seed(0)
    a = Assessor()
    c = clips_batch()
    loss, _ = psi_loss(a, c, WEIGHTS)
    pad = {k: v.clone() for k, v in c.items()}
    pad["f"][::2, 68:] = 5.0
    pad["phi_target"][::2, 68:] = 1.0
    pad["bootstrap_mask"][::2, 68:] = 1
    assert torch.allclose(psi_loss(a, pad, WEIGHTS)[0], loss)
    inside = {k: v.clone() for k, v in c.items()}
    inside["f"][::2, 60:68] = 5.0
    assert not torch.allclose(psi_loss(a, inside, WEIGHTS)[0], loss)


def test_kappa_threshold_from_fpr():
    rng = np.random.default_rng(0)
    neg, pos = rng.uniform(0, 0.6, 500), rng.uniform(0.3, 1.0, 200)
    assert tau_from_fpr(neg[:99], pos) is None
    tau = tau_from_fpr(neg, pos)
    assert tau is not None
    assert (neg >= tau).sum() <= 25 and (pos >= tau).sum() >= 100
    below = np.concatenate([neg[neg < tau], pos[pos < tau]])
    assert (neg >= below.max()).sum() > 25
    assert tau_from_fpr(neg, rng.uniform(0, 0.4, 200)) is None
    assert tau_from_fpr(np.full(200, 0.9), np.full(50, 0.9)) is None


def test_phi_target_bounds():
    cx, cy, area = np.random.default_rng(0).uniform(0, 1, (3, 1000))
    v = phi_target(1.0, cx, cy, area)
    assert (v >= 0).all() and (v <= 1).all()
    assert phi_target(1.0, 0.5, 0.5, 1.0) == pytest.approx(1.0)
    assert phi_target(0.0, 0.5, 0.5, 1.0) == 0.0
    assert phi_target(1.0, 0.0, 0.0, 0.0) == pytest.approx(0.5 * (1 - np.hypot(0.5, 0.5) / 0.71))
    half = torch.tensor([0.5, 0.5])
    t = phi_target(torch.tensor([1.0, 0.0]), half, half, torch.tensor([0.25, 1.0]))
    assert torch.allclose(t, torch.tensor([0.75, 0.0]))


def test_next_w_schedule():
    w = 1.0
    assert next_w(w, 0.69, 1000) == 1.0 and next_w(w, 0.9, 99) == 1.0
    ws = []
    for _ in range(12):
        w = next_w(w, 0.75, 150)
        ws.append(w)
    assert ws == pytest.approx([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0, 0.0, 0.0])
    assert next_w(0.5, 0.6, 1000) == 0.5


def test_version_frozen():
    torch.manual_seed(0)
    a = Assessor()
    f, g, pt = torch.randn(4, 8, 340), torch.randn(4, 936), torch.rand(4)
    v = Version(a, 0.7)
    before = v.phi(f, g, pt)
    assert torch.allclose(before, 0.7 * pt + 0.3 * a.psi(f, g).detach())
    assert not before.requires_grad and all(not p.requires_grad for p in v.net.parameters())
    opt = torch.optim.Adam(a.parameters(), 1e-2)
    for _ in range(3):
        opt.zero_grad()
        (psi_loss(a, clips_batch(), WEIGHTS)[0] + kappa_loss(a, pairs_batch())).backward()
        opt.step()
    assert not torch.allclose(a.psi(f, g).detach(), (before - 0.7 * pt) / 0.3)
    assert torch.equal(v.phi(f, g, pt), before)
