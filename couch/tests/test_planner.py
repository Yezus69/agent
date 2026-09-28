import numpy as np
import torch

from couch.agent.forward import Forward, programs
from couch.agent.planner import Planner


def test_planner_picks_and_commits(tmp_path):
    torch.manual_seed(0)
    f = Forward(1227, 292)
    path = tmp_path / "f.pt"
    f.save(path)
    n = 2
    far = Planner(n, path, ("A", "B", "Z", "C_LEFT", "C_RIGHT"), device="cpu", land=-1.0)
    pl = Planner(n, path, ("A", "B", "Z", "C_LEFT", "C_RIGHT"), device="cpu", land=1e9)
    rng = np.random.default_rng(0)
    frames = (rng.random((n, 240, 320, 3)) * 255).astype(np.uint8)
    pad = np.zeros((n, 6), np.int64)
    pad[:, 0] = 12
    tok = torch.randn(n, 15, 20, 32)
    act = torch.zeros(n, 6, dtype=torch.long)
    d = np.zeros(n, bool)
    for t in range(5):
        pl.observe(frames, np.full(n, 160.0), np.full(n, 150.0), np.ones(n, bool), pad, d)
        far.observe(frames, np.full(n, 160.0), np.full(n, 150.0), np.ones(n, bool), pad, d)
    far(act, tok, [np.array([200.0, 120.0]), None], ["pound", "go"])
    assert far.kinds[[k for k, p in enumerate(far.progs) if (p == far.plan[0]).all()][0]] == "go"
    out, used = pl(act, tok, [np.array([200.0, 120.0]), None], ["pound", "go"])
    assert used.tolist() == [True, False]
    assert pl.kinds[[k for k, p in enumerate(pl.progs) if (p == pl.plan[0]).all()][0]] == "pound"
    seq = [out[0].tolist()]
    for t in range(7):
        pl.observe(frames, np.full(n, 160.0), np.full(n, 150.0), np.ones(n, bool), out.numpy(), d)
        out, used = pl(act, tok, [np.array([200.0, 120.0]), None], ["pound", "go"])
        seq.append(out[0].tolist())
    assert [s[1] for s in seq[:3]] == [1, 1, 1] and seq[6][3] == 1


def test_planner_event_heads(tmp_path):
    torch.manual_seed(0)
    path = tmp_path / "m.pt"
    Forward(1227, 292, heads=5).save(path)
    n = 2
    for th in (False, True):
        pl = Planner(n, path, ("A", "B", "Z", "C_LEFT", "C_RIGHT"), device="cpu", p=0.5, thompson=th)
        frames = (np.random.default_rng(0).random((n, 240, 320, 3)) * 255).astype(np.uint8)
        pad = np.zeros((n, 6), np.int64)
        pad[:, 0] = 12
        for t in range(5):
            pl.observe(frames, np.full(n, 160.0), np.full(n, 150.0), np.ones(n, bool), pad, np.zeros(n, bool))
        out, used = pl(torch.zeros(n, 6, dtype=torch.long), torch.randn(n, 15, 20, 32), [np.array([200.0, 120.0]), np.array([150.0, 130.0])], ["pound", "touch"], ground=[np.array([200.0, 160.0]), None])
        assert used.tolist() == [True, True] and pl.plan[0] is not None
