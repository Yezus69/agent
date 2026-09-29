import numpy as np
import torch

from couch.agent.world import HIST, World, features, observe


def test_live_features_match_training():
    rng = np.random.default_rng(0)
    T = 40
    tok = rng.normal(size=(T, 15, 20, 32)).astype(np.float16)
    feet = np.stack([rng.uniform(0, 320, T), rng.uniform(0, 240, T), rng.uniform(0, 1, T)], 1).astype(np.float32)
    pad = np.concatenate([rng.integers(0, 25, (T, 1)), rng.integers(0, 2, (T, 5))], 1).astype(np.int8)
    pooled, win, misc = features(tok, feet, pad)
    ts = [HIST, 17, T - 1]
    p2, w2, m2 = observe(torch.as_tensor(tok[ts]), np.stack([feet[t - HIST:t + 1] for t in ts]), np.stack([pad[t - HIST:t] for t in ts]))
    i = [t - HIST for t in ts]
    assert torch.equal(p2, pooled[i]) and torch.equal(w2, win[i])
    assert np.allclose(m2.numpy(), misc[i].numpy())


def test_distance_is_a_quasimetric():
    torch.manual_seed(0)
    m = World()
    with torch.no_grad():
        m.mix[-1].weight.mul_(20)
    z = torch.randn(64, 512) * 3
    a, b, c = z[:21], z[21:42], z[42:63]
    assert torch.allclose(m.dist(a, a), torch.zeros(21))
    assert (m.dist(a, b) >= 0).all()
    assert (m.dist(a, c) <= m.dist(a, b) + m.dist(b, c) + 1e-4).all()
    assert not torch.allclose(m.dist(a, b), m.dist(b, a))


def test_pairwise_distances_broadcast():
    torch.manual_seed(1)
    m = World()
    a, b = torch.randn(5, 512) * 3, torch.randn(7, 512) * 3
    full = m.dist(a[:, None], b[None])
    loop = torch.stack([torch.stack([m.dist(a[i], b[j]) for j in range(7)]) for i in range(5)])
    assert full.shape == (5, 7) and torch.allclose(full, loop, atol=1e-5)
