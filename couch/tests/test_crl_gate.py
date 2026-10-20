import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import crl_gate as g
from couch.agent.motor import Dyn, onehot

N, L, IDLE, FALL, JUMP = 6, 1000, 0x0C400201, 0x0100088C, 0x03000880


def fake(root):
    rng = np.random.default_rng(0)
    d = root / "r"
    (d / "store").mkdir(parents=True)
    (d / "telem").mkdir()
    R = 2 * L
    air = rng.random((R, N)) < 0.2
    air[1290:1320, 5] = False
    air[1303:1310, 5] = True
    act = np.where(air, FALL, IDLE).astype(np.uint32)
    act[1303:1310, 5] = JUMP
    pos = np.zeros((R, N, 3), np.float32)
    pos[1310:, 5, 1] = 200
    foot = np.zeros((R, N, 5), np.float16)
    foot[..., 0], foot[..., 1], foot[..., 2], foot[..., 3], foot[..., 4] = 160, 120, 1, ~air, air
    pad = np.zeros((R, N, 9), np.int8)
    pad[..., 0] = 12
    pad[1300:1303, 5, 1] = 1
    y = np.full((R, N, 4, 2), np.inf, np.float16)
    y[1300, 5, 2] = (3, -50)
    tick = np.r_[np.arange(L), np.arange(L)][:, None].repeat(N, 1).astype(np.int64)
    for c, x in (("foot", foot), ("pad", pad), ("y", y), ("flag", np.zeros((R, N), np.uint8)), ("tick", tick), ("count", np.zeros((R, N, 4), np.int16))):
        x.tofile(d / f"store/{c}.bin")
    with open(d / "store/tok.bin", "wb") as fh:
        fh.truncate(R * N * 15 * 20 * 64)
    json.dump({"n": N, "factors": g.F_, "stride": 1}, open(d / "store/meta.json", "w"))
    for k, (r0, r1) in enumerate(((0, L), (L, R))):
        z = lambda x: np.concatenate([x[r0:r1], x[r1 - 20:r1]])
        np.savez(d / f"telem/t{k * (L + 20):08d}.npz", level=np.full((L + 20, N), 9, np.int16), pos=z(pos), health=np.zeros((L + 20, N), np.int16), action=z(act),
                 stars=np.zeros((L + 20, N), np.int16), has=np.ones((L + 20, N), bool))
    s = np.zeros((R + 40, N, 2), np.uint8)
    s[1080, 5, 0] = 255
    s.tofile(d / "sense.bin")
    with open(d / "experiments.jsonl", "w") as fh:
        for env, t in ((1, 100), (5, 500), (5, 50), (2, 700)):
            fh.write(json.dumps({"kind": "forced", "env": env, "tick": t, "rank": 0}) + "\n")
    return g.Run("r", root)


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    return fake(tmp_path_factory.mktemp("gate"))


def test_launches_and_telemetry_alignment(run):
    assert run.seg == [(0, L), (L, 2 * L)]
    assert [a["telem"] for a in run.align] == [0, L + 20]
    assert all(a["corr"] > max(a["corr_pm1"]) for a in run.align)
    assert run.trow[L] == L + 20 and run.lv.min() == 9


def test_experiments_and_sense_rows(run):
    assert sorted(map(tuple, run.xp[:, :2].tolist())) == [(100, 1), (500, 5), (L + 50, 5), (L + 700, 2)]
    assert np.argwhere(run.edge).tolist() == [[1060, 5]]


def test_held_out_rows_only(run):
    rows = g.forced_rows({"r": run})["r"]
    assert len(rows) and (rows[:, 1] % 6 == 5).all()
    assert g.held(np.arange(12)).tolist() == [b % 6 == 5 for b in range(12)]


def test_raised_landing_selection(run):
    rows = g.landings(run, [5])
    assert [(r["t"], r["sl"], r["cls"], r["hold"], r["rise"]) for r in rows] == [(1300, 2, 1, 3, 200.0)]
    assert g.landings(run, [5], ctx=400) == []


def test_fetch_ends_at_t_and_derange(run):
    tok, foot, pad, flag = g.fetch(run, np.array([5]), np.array([1300]), 10)
    assert tok.shape[1] == 10 and pad.shape[1] == 9 and (pad[0, :, 1] == 0).all()
    tok, foot, pad, flag = g.fetch(run, np.array([5]), np.array([1302]), 10)
    assert pad[0, -2:, 1].tolist() == [1, 1]
    p = g.derange(1000, 3)
    assert sorted(p.tolist()) == list(range(1000)) and (p != np.arange(1000)).all()


def test_dyn_adapter_matches_forward(tmp_path):
    torch.manual_seed(0)
    dyn = Dyn(g.F_).eval()
    torch.save({"dyn": dyn.state_dict()}, tmp_path / "d.pt")
    m = g.DynM(tmp_path / "d.pt", torch.device("cpu"))
    tok = torch.randint(-60, 60, (4, 3, 15, 20, 64), dtype=torch.int8)
    foot, pads = torch.rand(4, 3, 5) * 100, torch.randint(0, 2, (4, 22, 9))
    pads[..., 0] = torch.randint(0, 25, (4, 22))
    with torch.no_grad():
        want = dyn(tok, torch.cat([onehot(pads[:, 0], g.F_), onehot(pads[:, 1], g.F_)], -1), foot, onehot(pads[:, 2:], g.F_))[0]
        got = m.roll(m.state(tok, foot, pads[:, :2], None), pads[:, 2:])["foot"]
    assert torch.allclose(want, got, atol=1e-5)


def test_crl_adapter_equals_dyn_at_warm_start(tmp_path, run):
    crl = pytest.importorskip("couch.agent.crl")
    torch.manual_seed(0)
    torch.save({"dyn": Dyn(g.F_).state_dict()}, tmp_path / "d.pt")
    crl.CRL.warm(str(tmp_path / "d.pt"), g.F_).save(tmp_path / "c.pt")
    a, c = g.DynM(tmp_path / "d.pt", torch.device("cpu")), g.load(tmp_path / "c.pt", torch.device("cpu"))
    b, t = np.array([5, 5]), np.array([1300, 1500])
    fut = g.chunks(run, b, t)
    assert torch.allclose(g.predict(a, run, b, t, [fut])[0]["foot"], g.predict(c, run, b, t, [fut])[0]["foot"], atol=1e-4)


def test_full_needs_every_tick_of_the_experiment_flagged():
    from types import SimpleNamespace
    from couch.agent.scorer import XP
    fl = np.zeros((50, 2), np.uint8)
    fl[10:16, 0] = XP
    fl[10:16, 1] = XP
    fl[13, 1] = 0
    obj = SimpleNamespace(plan=(np.arange(100, 150), fl), tk=np.arange(100, 150))
    assert g.Run.full(obj, np.array([10, 10, 10, 45]), np.array([0, 1, 0, 0]), np.array([6, 6, 7, 6])).tolist() == [True, False, False, False]
