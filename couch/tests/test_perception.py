import time

import numpy as np
import pytest
import torch

from couch.perception import exposure
from couch.perception.encoder import PCA, Encoder, prep


def test_exposure_ambiguity_mask():
    assert exposure.resolve([(7, 300)], 300, 400) == (7, 0)
    assert exposure.resolve([(6, 200), (7, 300)], 300, 400) == (7, 0)
    assert exposure.resolve([(1, 0), (2, 50)], 0, 100) == (1, 1)
    assert exposure.resolve([(1, -50), (2, 70)], 0, 100) == (1, 0)
    assert exposure.resolve([(1, -50), (2, 30)], 0, 100) == (2, 0)
    assert exposure.resolve([(1, -50), (2, 45)], 0, 100) == (2, 1)
    assert exposure.resolve([], 0, 100) == (-1, 1)


def test_prep_shapes():
    x = prep(np.zeros((240, 320, 3), np.uint8))
    assert x.shape == (1, 3, 240, 320) and x.dtype == torch.float32
    assert prep(np.zeros((2, 1080, 1920, 3), np.uint8)).shape == (2, 3, 176, 320)
    assert prep(torch.zeros(720, 1280, 3, dtype=torch.uint8)).shape == (1, 3, 176, 320)
    w = prep(np.full((240, 320, 3), 255, np.uint8))
    assert torch.allclose(
        w[0, :, 0, 0], (1 - torch.tensor([0.485, 0.456, 0.406])) / torch.tensor([0.229, 0.224, 0.225])
    )


def _synth(n, p, d, g):
    scale = torch.cat([torch.logspace(0, -2, 128), torch.full((d - 128,), 1e-3)])
    X = torch.randn(n, p, d, generator=g) * scale + torch.randn(d, generator=g)
    cls = torch.randn(n, d, generator=g) * scale
    return X.to(torch.bfloat16), cls


def test_pca_shapes_whitening_desc(tmp_path):
    g = torch.Generator().manual_seed(0)
    X, cls = _synth(40, 300, 768, g)
    pca = PCA().fit(X, cls)
    F, c, desc = pca(X, cls)
    assert F.shape == (40, 300, 128) and c.shape == (40, 192) and desc.shape == (40, 256)
    assert F.dtype == c.dtype == desc.dtype == torch.float16
    assert torch.allclose(desc.float().norm(dim=1), torch.ones(40), atol=2e-3)
    var = F.float().reshape(-1, 128).var(0)
    assert torch.allclose(var[:8], torch.ones(8), atol=0.05)
    assert (var[-8:] < 0.5).all() and (var[-8:] > 0).all()
    lam = (pca.W_p[:, 0].norm() ** -2, pca.W_p[:, -1].norm() ** -2)
    assert lam[1] == pytest.approx(0.01 * lam[0], rel=1e-3)
    assert not torch.allclose(c.float().var(0)[:8], torch.ones(8), atol=0.05)
    pca.save(tmp_path / "pca.pt")
    F2, c2, desc2 = PCA.load(tmp_path / "pca.pt", "cpu")(X, cls)
    assert torch.equal(F, F2) and torch.equal(c, c2) and torch.equal(desc, desc2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="cuda")
def test_dinov3_graphed():
    enc = Encoder("cuda:0")
    assert (enc.P, enc.R, enc.C) == (300, 15, 20)
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 256, (240, 320, 3), dtype=np.uint8)
    X, cls = enc.one(frame)
    assert X.shape == (1, 300, 768) and cls.shape == (1, 768)
    assert torch.isfinite(X.float()).all() and torch.isfinite(cls.float()).all()
    Xe, ce = enc(prep(frame, "cuda:0"))
    assert (X.float() - Xe.float()).abs().max() < 0.1 and (cls.float() - ce.float()).abs().max() < 0.1
    Xb, cb = enc(prep(rng.integers(0, 256, (4, 240, 320, 3), dtype=np.uint8), "cuda:0"))
    assert Xb.shape == (4, 300, 768) and cb.shape == (4, 768)
    for _ in range(10):
        enc.one(frame)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(100):
        enc.one(frame)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 10
    x1, x64 = prep(frame, "cuda:0"), prep(rng.integers(0, 256, (64, 240, 320, 3), dtype=np.uint8), "cuda:0")
    for _ in range(3):
        enc(x1), enc(x64)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(50):
        enc(x1)
    torch.cuda.synchronize()
    ms_eager = (time.perf_counter() - t0) * 20
    t0 = time.perf_counter()
    for _ in range(10):
        enc(x64)
    torch.cuda.synchronize()
    fps64 = 640 / (time.perf_counter() - t0)
    print(f"one() graphed {ms:.2f} ms, eager {ms_eager:.2f} ms, B=64 {fps64:.0f} frames/s (compiled={enc.compiled})")
    pca = PCA().fit(Xb, cb)
    F, c, desc = pca(X, cls)
    assert F.shape == (1, 300, 128) and torch.isfinite(F.float()).all()
