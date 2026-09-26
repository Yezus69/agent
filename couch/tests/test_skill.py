import numpy as np
import torch

from couch.agent.skill import FEET, Mount, cell, ground


class Fake:
    def __init__(self, seq, thr=0.5):
        self.seq, self.k, self.thr = seq, 0, thr

    def __call__(self, patches):
        p, uv = self.seq[min(self.k, len(self.seq) - 1)]
        self.k += 1
        n = len(patches)
        return torch.full((n,), p), torch.tensor([uv] * n, dtype=torch.float32), None


def test_ground_ahead_is_forward():
    v = ground(np.array([FEET[0], 140.0]), np.radians(7.7), 264.0) - ground(FEET, np.radians(7.7), 264.0)
    assert v[1] > 6 * abs(v[0])
    assert cell(v) == 22 and cell(np.array([1.0, 0.0])) == 14 and cell(np.array([-1.0, 0.0])) == 10 and cell(v, 1) == 17


def test_cycle(tmp_path):
    far = (0.9, (200.0, 130.0))
    close = (0.9, (205.0, 157.0))
    seq = [(0.1, (0.0, 0.0))] * 2 + [far] * 6 + [close] * 200
    post, mario = Fake(seq), Fake([(0.0, (0.0, 0.0))])
    m = Mount(1, post, mario, ("A", "B", "Z", "C_LEFT", "C_RIGHT"), tmp_path / "s.jsonl")
    act = torch.zeros(1, 6, dtype=torch.long)
    act[:, 0] = 3
    modes, cmds = [], []
    for t in range(80):
        out = m(act, torch.zeros(1, 300, 768), np.array([False]))
        modes.append(int(m.mode[0]))
        cmds.append(out[0].tolist())
    assert modes[:5] == [0, 0, 0, 0, 1]
    assert cmds[0][0] == 3 and cmds[4][0] != 3
    k = modes.index(2)
    assert cmds[k][1] == 1 and cmds[k + 2][1] == 1 and cmds[k + 3][1] == 0 and cmds[k + 7][0] == 12
    j = modes.index(3)
    assert j == k + 12 and cmds[j][1] == 1 and cmds[j + 3][3] == 1 and cmds[j + 4][3] == 0 and cmds[j + 18][1] == 1
    assert modes[j + 54] == 0 and cmds[j + 54][0] == 3


def test_lost_releases(tmp_path):
    seq = [(0.9, (200.0, 130.0))] * 4 + [(0.0, (0.0, 0.0))] * 30
    m = Mount(1, Fake(seq), Fake([(0.0, (0.0, 0.0))]), ("A", "B", "Z"), tmp_path / "s.jsonl")
    act = torch.zeros(1, 4, dtype=torch.long)
    modes = [int((m(act, torch.zeros(1, 300, 768), np.array([False])), m.mode[0])[1]) for _ in range(30)]
    assert 1 in modes and modes[-1] == 0 and m.rest[0] > 0
