import numpy as np
import pytest
import torch

from couch.adapter import sm64_process as m
from couch.adapter.base import STICK
from couch.adapter.sm64 import SPEC, Sm64
from couch.configs import load
from couch.perception.encoder import PCA, Encoder
from couch.runtime import probe
from couch.runtime.calib import MAP_CALIB_S, Calibration
from couch.tests.test_adapter_sm64 import BOOT_FRAMES, FakeGame, acts, pad

CFG = load("sm64")
HZ = CFG["runtime"]["tick_hz"]
NEUTRAL = np.array([12] + [0] * 14, np.int16)


@pytest.fixture
def games(monkeypatch):
    games = []
    monkeypatch.setattr(m, "_verify", lambda exe: None)
    monkeypatch.setattr(
        m.subprocess,
        "Popen",
        lambda cmd, cwd, env, stdout, stderr: games.append(FakeGame(int(env["SM64_RL_PORT"]))) or games[-1],
    )
    return games


def test_probe_schedule():
    ctl = probe.controls(SPEC)
    cells = [c for c in STICK.values() if c != STICK["center"]]
    assert len(ctl) == 30 and len({a.tobytes() for a in ctl}) == 30 and (probe.neutral(SPEC) == NEUTRAL).all()
    for k, a in enumerate(ctl[:14]):
        assert a.dtype == np.int16 and a[0] == 12 and a[1 + k] == 2 and (np.delete(a, 1 + k)[1:] == 0).all()
    for a, cell in zip(ctl[14:], cells, strict=True):
        assert a[0] == cell and (a[1:] == 0).all()
    s = probe.schedule(SPEC, CFG["runtime"]["probe"], HZ, np.random.default_rng(0))
    assert s.shape == (660, 15) and s.dtype == np.int16
    for k, a in enumerate(ctl):
        blk = s[12 * k : 12 * k + 12]
        assert (blk[:8] == a).all() and (blk[8:] == NEUTRAL).all() and (s[:360] == a).all(1).sum() == 8
    assert (s[:360] == NEUTRAL).all(1).sum() == 120
    for k in range(25):
        blk = s[360 + 12 * k : 372 + 12 * k]
        a = blk[0]
        assert (blk[:8] == a).all() and (blk[8:] == NEUTRAL).all()
        assert int(a[0] != 12) + int((a[1:] == 2).sum()) == 2 and (a[1:] != 1).all()
    assert np.array_equal(s, probe.schedule(SPEC, CFG["runtime"]["probe"], HZ, np.random.default_rng(0)))
    assert not np.array_equal(s, probe.schedule(SPEC, CFG["runtime"]["probe"], HZ, np.random.default_rng(1)))
    c = probe.coldstart(SPEC, CFG["runtime"]["probe"], HZ, np.random.default_rng(0))
    assert c.shape == (1410, 15) and (c[:660] == s).all() and (c[750:] == s).all() and (c[660:750] == NEUTRAL).all()


def _drive(ad):
    ids = [ad.get_frame().frame_id]
    for a in (pad(STICK["forward"], C_UP=2), pad(C_DOWN=1, C_LEFT=2), pad()):
        ad.set_pad(a)
        ids.append(ad.get_frame().frame_id)
    return ids, [(k.command_id, k.apply_ns, k.release_ns) for k in ad.acks()], ad.cmd


def test_native_capture(games, tmp_path):
    ad = Sm64(tmp_path, seed=7, executable=tmp_path / "sm64.us.strict.exe")
    assert ad.native is None
    ad.native = []
    ids, acks, cmd = _drive(ad)
    assert acts(games[0])[-9:] == [(0, 127, 8, 1)] * 3 + [(0, 0, 6, 1)] * 2 + [(0, 0, 2, 1)] + [(0, 0, 0, 1)] * 3
    assert [int(f[0, 0, 0]) for f in ad.native] == [8, 8, 8, 6, 6, 2, 0, 0, 0]
    assert all(f.shape == (4, 6, 3) and f.dtype == np.uint8 and f.flags.writeable for f in ad.native)
    assert ids == [BOOT_FRAMES + 3 * k for k in range(4)] and cmd == 3 and ad.pending == 0
    ad.native = None
    ad.set_pad(pad(A=2))
    assert ad.get_frame().frame_id == ids[-1] + 3 and acts(games[0])[-1] == (0, 0, 0x8000, 3)
    ad.close()
    ad = Sm64(tmp_path, seed=7, executable=tmp_path / "sm64.us.strict.exe")
    assert _drive(ad) == (ids, acks, cmd) and ad.native is None
    assert acts(games[1])[-4:] == [(0, 127, 8, 3), (0, 0, 6, 2), (0, 0, 2, 1), (0, 0, 0, 3)]
    ad.close()


def test_calibration_cos_samples():
    cal = Calibration(CFG["perception"], HZ)
    rng = np.random.default_rng(0)
    d = rng.standard_normal((40, 256)).astype(np.float32)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    moving = np.arange(40) % 3 != 0
    for t in range(40):
        cal.push_cos(d[t], bool(moving[t]))
        assert len(cal.samples) == int(moving[10 : t + 1].sum())
    want = [float(d[t] @ d[t - 10]) for t in range(10, 40) if moving[t]]
    assert cal.samples.dtype == np.float32 and len(want) == 20 and np.allclose(cal.samples, want, atol=1e-6)
    assert MAP_CALIB_S == 90
    frames = [np.zeros((4, 6, 3), np.uint8)] * 3
    cal.push(frames)
    assert len(cal.frames) == 3 and frames == []
    cal.push([np.ones((4, 6, 3), np.uint8)])
    assert len(cal.frames) == 4 and int(cal.frames[-1][0, 0, 0]) == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="cuda")
def test_calibration_fit_pca(tmp_path):
    cal = Calibration(CFG["perception"], HZ)
    rng = np.random.default_rng(0)
    frames = list(rng.integers(0, 256, (130, 240, 320, 3), dtype=np.uint8))
    for i in range(0, 130, 3):
        cal.push(frames[i : i + 3])
    assert len(cal.frames) == 130
    enc = Encoder("cuda:0")
    pca = cal.fit(enc, "cuda:0")
    assert cal.frames == []
    assert pca.W_p.shape == (768, 128) and pca.W_c.shape == (768, 192) and pca.W_m.shape == (768, 64)
    assert pca.W_p.device.type == "cuda"
    F, c, desc = pca(*enc.one(frames[0]))
    assert F.shape == (1, 300, 128) and c.shape == (1, 192) and desc.shape == (1, 256)
    assert F.dtype == torch.float16 and torch.isfinite(F.float()).all()
    assert desc.float().norm().item() == pytest.approx(1.0, abs=2e-3)
    pca.save(tmp_path / "pca.pt")
    F2, _, _ = PCA.load(tmp_path / "pca.pt", "cuda:0")(*enc.one(frames[0]))
    assert torch.equal(F, F2)


def test_calibration_excludes_camera_ticks():
    cal = Calibration(CFG["perception"], HZ)
    rng = np.random.default_rng(4)
    desc = rng.standard_normal((80, 256)).astype(np.float32)
    desc /= np.linalg.norm(desc, axis=1, keepdims=True)
    translation, camera = np.arange(80) % 2 == 0, np.arange(80) % 3 == 0
    buf = np.zeros(256, np.float32)
    for t in range(80):
        buf[:] = desc[t]
        cal.push_cos(buf, translation[t], camera[t])
    expected = [desc[t] @ desc[t - HZ] for t in range(HZ, 80) if translation[t] and not camera[t]]
    assert len(expected) > 0 and np.allclose(cal.samples, expected)
    assert np.percentile(cal.samples, 90) < 1.0
