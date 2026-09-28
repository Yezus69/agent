import numpy as np
import torch

from couch.agent.hindsight import BLK, Episodes, collate, losses
from couch.agent.policy import Policy


def fake(tmp_path, n=120, seed=0):
    rng = np.random.default_rng(seed)
    feet = np.zeros((n, 3), np.float32)
    feet[:, 2] = 0.9
    feet[:, 0] = 100 + np.arange(n) * 1.0
    feet[:, 1] = 160
    back = np.zeros((n, 240 // BLK, 320 // BLK, 2), np.float16)
    back[:, :, :, 0] = 2.0
    pad = np.zeros((n, 6), np.int8)
    pad[:, 0] = 14
    pad[50, 1] = 1
    tok = rng.standard_normal((n, 15, 20, 32)).astype(np.float16)
    f = tmp_path / "ep.npz"
    np.savez(f, tok=tok, feet=feet, back=back, pad=pad, babble=np.zeros(n, bool), dark=np.full(n, 100, np.float32), goal=np.zeros((n, 0), np.float32))
    return f


def test_carry_and_pack(tmp_path):
    ep = Episodes([fake(tmp_path)], kmin=10, kmax=10, warm=8)
    e = ep.e[0]
    tr = ep.carry(e, 100, 90)
    np.testing.assert_allclose(tr[90], [100 + 100 + 2 * 10, 160], atol=1e-3)
    x = ep.pack(e, 90, 100, tr, ep.verb(e, 90, 100))
    assert x["tok"].shape[0] == 18 and x["on"].sum() == 10 and x["verb"] == 0
    np.testing.assert_allclose(x["vec"][8, 5], (220 - 190) / 80, atol=1e-5)
    assert ep.verb(e, 45, 60) == 1
    b = collate([x, x], "cpu")
    net = Policy(("A", "B", "Z", "C_LEFT", "C_RIGHT"), torch.zeros(768), torch.randn(768, 32) * 0.05, gmap=1)
    loss, st = losses(net, net, b)
    assert torch.isfinite(loss) and abs(st["kl"]) < 1e-5
    rng = np.random.default_rng(0)
    s = ep.sample(rng)
    assert s is not None and s["on"].sum() == 10
    y = ep.relabel(s, s["track"][::-1])
    assert not np.allclose(y["heat"], s["heat"])


def test_planned_windows(tmp_path):
    from couch.agent.hindsight import Planned

    f = fake(tmp_path)
    z = dict(np.load(f))
    g = np.full((len(z["pad"]), 5), -1.0, np.float32)
    g[60:100] = [200, 120, 2, 150, 160]
    z["goal"] = g
    np.savez(f, **z)
    pl = Planned([f], win=20)
    x = pl.sample(np.random.default_rng(0))
    assert x["tok"].shape[0] == 20 and x["on"].any() and x["vec"][x["on"]][:, 3].all()
