import numpy as np
import torch

from couch.agent.hindsight import Planned, collate, losses
from couch.agent.policy import Policy


def test_planned_windows(tmp_path):
    n, rng = 120, np.random.default_rng(0)
    pad = np.zeros((n, 6), np.int8)
    pad[:, 0] = 14
    g = np.full((n, 5), -1.0, np.float32)
    g[60:100] = [200, 120, 2, 150, 160]
    f = tmp_path / "ep.npz"
    np.savez(f, tok=rng.standard_normal((n, 15, 20, 32)).astype(np.float16), pad=pad, dark=np.full(n, 100, np.float32), goal=g)
    pl = Planned([f], win=20)
    x = pl.sample(rng)
    assert x["tok"].shape[0] == 20 and x["on"].any() and x["vec"][x["on"]][:, 3].all()
    b = collate([x, pl.sample(rng, free=1.0)], "cpu")
    net = Policy(("A", "B", "Z", "C_LEFT", "C_RIGHT"), torch.zeros(768), torch.randn(768, 32) * 0.05, gmap=1).eval()
    loss, st = losses(net, net, b)
    assert torch.isfinite(loss) and abs(st["kl"]) < 1e-5
