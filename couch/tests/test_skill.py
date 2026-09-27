import json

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
        return torch.full((n,), p), torch.tensor([uv] * n, dtype=torch.float32), torch.full((n,), 40.0)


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
    for t in range(120):
        out = m(act, torch.zeros(1, 300, 768), np.array([False]))
        modes.append(int(m.mode[0]))
        cmds.append(out[0].tolist())
    assert modes[:5] == [0, 0, 0, 0, 1]
    assert cmds[0][0] == 3 and cmds[4][0] != 3
    k = modes.index(2)
    assert cmds[k][1] == 1 and cmds[k + 2][1] == 1 and cmds[k + 3][1] == 0 and cmds[k + 3][3] == 1 and cmds[k + 3][0] == 12 and cmds[k + 4][3] == 0
    j = modes.index(3)
    assert j == k + 12 and cmds[j][1] == 1 and cmds[j + 3][3] == 1 and cmds[j + 4][3] == 1 and cmds[j + 5][3] == 0 and cmds[j + 13][1] == 1
    assert modes[j + 65] == 4 and 3 in modes[j + 66:]


def test_lost_releases(tmp_path):
    seq = [(0.9, (200.0, 130.0))] * 4 + [(0.0, (0.0, 0.0))] * 30
    m = Mount(1, Fake(seq), Fake([(0.0, (0.0, 0.0))]), ("A", "B", "Z"), tmp_path / "s.jsonl")
    act = torch.zeros(1, 4, dtype=torch.long)
    modes = [int((m(act, torch.zeros(1, 300, 768), np.array([False])), m.mode[0])[1]) for _ in range(30)]
    assert 1 in modes and modes[-1] == 0 and m.rest[0] > 0


class Point:
    def __init__(self, box):
        self.box, self.pending, self.calls, self.out, self.cap = box, {}, 0, {}, 1000

    def submit(self, i, frame):
        self.pending[i] = True
        self.calls += 1
        return True

    def poll(self):
        out = {i: self.box for i in self.pending}
        self.pending = {}
        return out


def test_star_phase(tmp_path):
    far, close = (0.9, (200.0, 130.0)), (0.9, (205.0, 157.0))
    seq = [far] * 6 + [close] * 60 + [(0.0, (0.0, 0.0))] * 400
    m = Mount(1, Fake(seq), Fake([(0.9, (200.0, 156.0))]), ("A", "B", "Z"), tmp_path / "s.jsonl", pointer=Point([150.0, 60.0, 170.0, 80.0]))
    act = torch.zeros(1, 4, dtype=torch.long)
    patches = torch.zeros(1, 300, 768)
    patches[0, 4 * 20 + 9, 0] = 1.0
    patches[0, :, 1] = 0.1
    modes = []
    for t in range(200):
        out = m(act, patches, np.array([False]), np.zeros((1, 240, 320, 3), np.uint8))
        modes.append(int(m.mode[0]))
    assert 5 in modes and m.proto[0] is not None
    ev = [json.loads(l)["event"] for l in open(tmp_path / "s.jsonl")]
    assert "star" in ev and "pointed" in ev


def test_runup(tmp_path):
    far, close = (0.9, (200.0, 130.0)), (0.9, (205.0, 150.0))
    seq = [far] * 3 + [close] * 200
    m = Mount(1, Fake(seq), Fake([(0.0, (0.0, 0.0))]), ("A", "B", "Z"), tmp_path / "s.jsonl", runup=1)
    act = torch.zeros(1, 4, dtype=torch.long)
    modes, cmds = [], []
    for t in range(80):
        out = m(act, torch.zeros(1, 300, 768), np.array([False]))
        modes.append(int(m.mode[0]))
        cmds.append(out[0].tolist())
    k = modes.index(6)
    v = ground(np.array([205.0, 150.0]), np.radians(7.7), 264.0) - ground(FEET, np.radians(7.7), 264.0)
    s = m.side(v)
    assert v[0] > 0 and abs(np.degrees(np.arctan2(s[0] * v[1] - s[1] * v[0], s @ v))) > 95 and s[1] > 0
    assert cmds[k][0] == cell(s)
    assert modes[k:k + 30] == [6] * 30 and modes[k + 30] == 1 and cmds[k + 30][0] == cell(v) and 2 in modes[k + 30:]
    ev = [json.loads(l)["event"] for l in open(tmp_path / "s.jsonl")]
    assert ev[:4] == ["approach", "runup", "reapproach", "mount"]


def test_double_jump(tmp_path):
    m = Mount(1, Fake([(0.0, (0.0, 0.0))]), Fake([(0.0, (0.0, 0.0))]), ("A", "B", "Z"), tmp_path / "s.jsonl", star=Fake([(0.9, (200.0, 50.0))]), dj=True)
    m.mode[0] = 5
    act = torch.zeros(1, 4, dtype=torch.long)
    out = [m(act, torch.zeros(1, 300, 768), np.array([False]), np.zeros((1, 240, 320, 3), np.uint8))[0] for _ in range(42)]
    a, stick = [int(o[1]) for o in out], [int(o[0]) for o in out]
    assert a[:21] == [0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0] and a[21:42] == a[:21] and m.sdist[0] < 500
    assert stick[7:10] == [12] * 3 and stick[6] != 12 and stick[10] != 12


def test_dropped_rewinds(tmp_path):
    far, close = (0.9, (200.0, 130.0)), (0.9, (205.0, 157.0))
    seq = [far] * 6 + [close] * 200
    m = Mount(1, Fake(seq), Fake([(0.0, (0.0, 0.0))]), ("A", "B", "Z"), tmp_path / "s.jsonl")
    act = torch.zeros(1, 4, dtype=torch.long)
    cmds, modes = [], []
    for t in range(40):
        out = m(act, torch.zeros(1, 300, 768), np.array([False]))
        cmds.append(out[0].tolist())
        modes.append(int(m.mode[0]))
        if modes[-1] == 2 and m.t[0] == 1 and len([c for c in modes if c == 2]) == 2:
            m.dropped(np.array([True]))
    k = modes.index(2)
    z = [c[3] for c in cmds[k:k + 8]]
    a = [c[1] for c in cmds[k:k + 8]]
    assert a[:4] == [1, 1, 1, 1] and z[:5] == [0, 0, 0, 0, 1]


def test_adaptive_lead(tmp_path):
    m = Mount(2, Fake([(0.0, (0.0, 0.0))]), Fake([(0.0, (0.0, 0.0))]), ("A", "B", "Z"), tmp_path / "s.jsonl", adapt=True)
    for _ in range(200):
        m.dropped(np.zeros(2, bool), np.array([86.0, np.nan]))
    assert abs(m.extra[0] - 0.7) < 0.01 and m.extra[1] == 0.0


def test_star_search(tmp_path):
    m = Mount(1, Fake([(0.0, (0.0, 0.0))]), Fake([(0.0, (0.0, 0.0))]), ("A", "B", "Z"), tmp_path / "s.jsonl", star=Fake([(0.9, (200.0, 50.0))]), dj=True, search=True)
    m.mode[0] = 5
    act = torch.zeros(1, 4, dtype=torch.long)
    out = [m(act, torch.zeros(1, 300, 768), np.array([False]), np.zeros((1, 240, 320, 3), np.uint8))[0] for _ in range(21 * 4)]
    stick = [int(o[0]) for o in out]
    ev = [json.loads(l) for l in open(tmp_path / "s.jsonl") if '"double_jump"' in l]
    assert [e["n"] for e in ev] == [1, 2, 3, 4] and ev[0]["search"] == -1 and ev[2]["search"] >= 0 and ev[3]["search"] >= 0 and ev[2]["search"] != ev[3]["search"]
    assert stick[2 * 21 + 1] == ev[2]["search"] and stick[1] != ev[2]["search"]


def test_star_size_distance(tmp_path):
    m = Mount(1, Fake([(0.0, (0.0, 0.0))]), Fake([(0.0, (0.0, 0.0))]), ("A", "B", "Z"), tmp_path / "s.jsonl", star=Fake([(0.9, (200.0, 50.0))]), size=33000.0)
    m.mode[0] = 5
    act = torch.zeros(1, 4, dtype=torch.long)
    m(act, torch.zeros(1, 300, 768), np.array([False]), np.zeros((1, 240, 320, 3), np.uint8))
    assert abs(m.sdist[0] - (33000.0 / 40.0 - 900.0 if 33000.0 / 40.0 > 900 else 0.0)) < 1e-6


def test_lead_bandit(tmp_path):
    far, close = (0.9, (200.0, 130.0)), (0.9, (205.0, 157.0))
    seq = [far] * 6 + [close] * 200
    m = Mount(1, Fake(seq), Fake([(0.0, (0.0, 0.0))]), ("A", "B", "Z"), tmp_path / "s.jsonl", arms=(3.0, 4.0))
    act = torch.zeros(1, 4, dtype=torch.long)
    for t in range(40):
        m(act, torch.zeros(1, 300, 768), np.array([False]))
    ev = [json.loads(l) for l in open(tmp_path / "s.jsonl")]
    mount = [e for e in ev if e["event"] == "mount"]
    arm = [e for e in ev if e["event"] == "arm"]
    assert mount and mount[0]["lead"] in (3.0, 4.0) and arm and arm[0]["lead"] == mount[0]["lead"] and arm[0]["ok"] in (0, 1)
    assert m.ab.sum() == 4 + 1 and "arms" in m.stats()
