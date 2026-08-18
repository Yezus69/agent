"""GOLDEN — ge.agent Net + replay_store: the self-drive machinery.

The load-bearing checks: (1) init_from_bc still preserves the donor
EXACTLY -- the zero-wired guarantee that lets a BC prior act unchanged
until gradients speak survives the driver heads; (2) driver heads have
the contract shapes and the label/stick maps invert; (3) a checkpoint
from before the driver heads existed still resumes (strict=False);
(4) persisted experience round-trips bit-exact and cream() keeps the
highest-advantage rows. Everything here runs CPU-only, no emulator.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
for entry in (REPO / "scripts" / "core", REPO / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from ge.agent import Net, cmd_vec, drv_label, drv_stick  # noqa: E402
from ge.bc import HEAD_SIZES, PolicyNet  # noqa: E402
from ge.replay_store import (cream, load_rows, save_rows,  # noqa: E402
                             widen_rows)


def test_donor_preserved() -> None:
    torch.manual_seed(0)
    donor = PolicyNet()
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "donor.pt"
        torch.save({"model": donor.state_dict()}, path)
        net = Net()
        net.init_from_bc(str(path), torch.device("cpu"))
    rng = np.random.default_rng(1)
    x3 = rng.integers(0, 256, (2, 96, 96, 3)).astype(np.uint8)
    junk = rng.integers(0, 256, (2, 96, 96, 5)).astype(np.uint8)
    x8 = np.concatenate([x3, junk], axis=3)
    cmd = np.stack([cmd_vec(14, True, False), cmd_vec(0, False, True)])
    with torch.no_grad():
        want = donor(torch.from_numpy(x3).permute(0, 3, 1, 2).float())
        got = net(torch.from_numpy(x8).permute(0, 3, 1, 2).float(),
                  torch.from_numpy(cmd).float())
    for name in HEAD_SIZES:
        assert torch.allclose(want[name], got[name], atol=1e-5), name
    print("PASS donor preserved through motion/mask/past/cmd wiring")


def test_widen_5ch_checkpoint() -> None:
    """A 5-channel-era live checkpoint must widen losslessly: same
    outputs on the same first-5-channel input, past channels silent."""

    torch.manual_seed(2)
    wide = Net()
    sd = {k: v.clone() for k, v in wide.state_dict().items()}
    sd["conv.0.weight"] = sd["conv.0.weight"][:, :5].clone()  # 5ch era
    w0 = sd["conv.0.weight"]
    w8 = torch.zeros(w0.shape[0], 8, *w0.shape[2:])
    w8[:, :5] = w0
    sd["conv.0.weight"] = w8
    net2 = Net()
    net2.load_state_dict(sd)
    rng = np.random.default_rng(3)
    x8 = rng.integers(0, 256, (2, 96, 96, 8)).astype(np.uint8)
    x8b = x8.copy()
    x8b[:, :, :, 5:] = 0    # past channels differ; outputs must not
    c = torch.zeros(2, Net.CMD_DIM)
    with torch.no_grad():
        a = net2(torch.from_numpy(x8).permute(0, 3, 1, 2).float(), c)
        b = net2(torch.from_numpy(x8b).permute(0, 3, 1, 2).float(), c)
    for name in HEAD_SIZES:
        assert torch.allclose(a[name], b[name], atol=1e-5), name
    print("PASS 5ch checkpoint widens with silent past channels")


def test_driver_heads() -> None:
    net = Net()
    x = torch.zeros(3, 8, 96, 96)
    c = torch.zeros(3, Net.CMD_DIM)
    out = net(x, c)
    assert not any(k.startswith("drv_") for k in out), \
        "driver heads must not leak into the act path"
    assert "value" not in out    # no critic costume (owner's audit)
    out = net(x, c, drive=True)
    assert out["drv_go"].shape == (3, 9)
    assert out["drv_jump"].shape == (3, 2)
    assert out["drv_grab"].shape == (3, 2)
    # label <-> stick inversion, every sector plus stop
    assert drv_stick(0) == 0
    for sector in range(8):
        cat = 1 + sector * 3 + 2
        lab = drv_label(cat, sector % 2 == 0, sector % 3 == 0)
        assert lab[0] == 1 + sector
        assert drv_stick(lab[0]) == cat
    assert drv_label(0, False, True) == [0, 0, 1]
    print("PASS driver head shapes and label/stick inversion")


def test_old_checkpoint_resumes() -> None:
    old = {k: v for k, v in Net().state_dict().items()
           if not k.startswith("driver")}
    gaps = Net().load_state_dict(old, strict=False)
    assert not gaps.unexpected_keys
    assert all(k.startswith("driver") for k in gaps.missing_keys)
    print("PASS pre-driver checkpoint resumes (driver heads fresh)")


def test_replay_round_trip() -> None:
    rng = np.random.default_rng(2)
    act_rows = [(rng.integers(0, 256, (96, 96, 8)).astype(np.uint8),
                 cmd_vec(k * 3 + 1, k % 2 == 0, False),
                 [k, 1, 0, 1, 0, k % 5], 0.5 + k)
                for k in range(4)]
    drv_rows = [(rng.integers(0, 256, (96, 96, 8)).astype(np.uint8),
                 cmd_vec(0, False, False), [k % 9, 1, 0], 1.0)
                for k in range(3)]
    with tempfile.TemporaryDirectory() as td:
        for name, rows in (("a.npz", act_rows), ("d.npz", drv_rows)):
            path = Path(td) / name
            assert save_rows(path, rows) == len(rows)
            back = load_rows(path)
            assert len(back) == len(rows)
            for (o, c, a, w), (o2, c2, a2, w2) in zip(rows, back):
                assert np.array_equal(o, o2)
                assert np.allclose(c, c2)
                assert list(a) == list(a2)
                assert abs(float(w) - w2) < 1e-6
        assert load_rows(Path(td) / "missing.npz") == []
    keep = cream(act_rows, 2)
    assert [float(r[3]) for r in keep] == [2.5, 3.5]  # top-w, in order
    old = [(np.full((96, 96, 5), 60, dtype=np.uint8),
            cmd_vec(0, False, False), [1, 0, 0], 1.0)]
    wide = widen_rows(old)
    assert wide[0][0].shape == (96, 96, 8)
    assert int(wide[0][0][0, 0, 5]) == 60   # gray of uniform 60 RGB
    print("PASS replay persistence round-trip, cream, widen")


if __name__ == "__main__":
    test_donor_preserved()
    test_widen_5ch_checkpoint()
    test_driver_heads()
    test_old_checkpoint_resumes()
    test_replay_round_trip()
    print("ALL PASS test_ge_agent_net")
