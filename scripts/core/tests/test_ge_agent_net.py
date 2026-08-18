"""GOLDEN — ge.agent Net + sequence engine + replay v2 + scoring.

The load-bearing checks: (1) init_from_bc preserves the donor EXACTLY
through every widening (channels, past views, command wire, driver
heads, GRU) -- zero-wired means behavior-identical until gradients
speak, and that includes independence from the hidden state at init;
(2) widen_ckpt migrates old checkpoints losslessly; (3) the sequence
engine steps on CPU, gives the driver heads gradient, and refuses to
learn from zero-advantage own commands (the own-outcome credit rule);
(4) trails round-trip bit-exact and cream stratifies by source;
(5) attempt_weight pays nothing for cold-start failures (the aw=0.5
free-credit hole, closed). CPU-only, no emulator.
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

from ge.agent import (Net, SEQ_W, cmd_vec, drv_label, drv_stick,  # noqa: E402
                      make_trail, neg_step_sequences, sample_windows,
                      train_step_sequences, widen_ckpt)
from ge.bc import HEAD_SIZES, PolicyNet  # noqa: E402
from ge.replay_store import (SRC_SELF, SRC_TEACHER, cream_trails,  # noqa: E402
                             load_trails, save_trails, trail_rows)
from ge.scoring import attempt_score, attempt_weight  # noqa: E402


def _x8(rng, n=2):
    return rng.integers(0, 256, (n, 96, 96, 8)).astype(np.uint8)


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
    x8 = torch.from_numpy(np.concatenate([x3, junk], axis=3)) \
        .permute(0, 3, 1, 2).float()
    cmd = torch.from_numpy(np.stack(
        [cmd_vec(14, True, False), cmd_vec(0, False, True)])).float()
    h_rand = torch.randn(2, Net.HID)
    with torch.no_grad():
        want = donor(torch.from_numpy(x3).permute(0, 3, 1, 2).float())
        got0, h2 = net(x8, cmd)
        got1, _ = net(x8, cmd, h_rand)
    assert h2.shape == (2, Net.HID)
    for name in HEAD_SIZES:
        assert torch.allclose(want[name], got0[name], atol=1e-5), name
        # memory is SILENT at init: outputs independent of h
        assert torch.allclose(got0[name], got1[name], atol=1e-5), name
    print("PASS donor preserved; hidden state silent at init")


def test_widen_ckpt() -> None:
    """A pre-GRU / pre-past-view checkpoint migrates losslessly:
    outputs independent of the new channels and of h."""

    torch.manual_seed(2)
    src = Net().state_dict()
    old = {}
    for k, v in src.items():
        if k.startswith("gru."):
            continue
        if k == "conv.0.weight":
            old[k] = v[:, :5].clone()
        elif k.endswith(".weight") and v.dim() == 2 \
                and v.shape[1] == 512 + Net.HID:
            old[k] = v[:, :512].clone()
        else:
            old[k] = v.clone()
    net = Net()
    gaps = net.load_state_dict(widen_ckpt(old), strict=False)
    assert all(k.startswith("gru.") for k in gaps.missing_keys)
    assert not gaps.unexpected_keys
    rng = np.random.default_rng(3)
    x = _x8(rng)
    xb = x.copy()
    xb[:, :, :, 5:] = 0
    c = torch.zeros(2, Net.CMD_DIM)
    xt = torch.from_numpy(x).permute(0, 3, 1, 2).float()
    xbt = torch.from_numpy(xb).permute(0, 3, 1, 2).float()
    with torch.no_grad():
        a, _ = net(xt, c, drive=True)
        b, _ = net(xbt, c, torch.randn(2, Net.HID), drive=True)
    for name in a:
        assert torch.allclose(a[name], b[name], atol=1e-5), name
    print("PASS widen_ckpt lossless (channels + heads + h silent)")


def test_label_maps() -> None:
    assert drv_stick(0) == 0
    for sector in range(8):
        cat = 1 + sector * 3 + 2
        lab = drv_label(cat, sector % 2 == 0, sector % 3 == 0)
        assert lab[0] == 1 + sector
        assert drv_stick(lab[0]) == cat
    assert drv_label(0, False, True) == [0, 0, 1]
    print("PASS label/stick inversion")


def _mk_trail(rng, n, w_act, w_cmd, w_self, src, lab_src=None):
    rows = []
    for t in range(n):
        lab = None
        ls = -1
        if lab_src is not None and t % 5 == 0:
            lab = [int(rng.integers(0, 9)), int(rng.integers(0, 2)), 0]
            ls = lab_src
        rows.append([rng.integers(0, 256, (96, 96, 8)).astype(np.uint8),
                     cmd_vec(int(rng.integers(0, 25)), False, False),
                     [int(rng.integers(0, HEAD_SIZES.get(h, 2)))
                      for h in ("stick", "A", "B", "Z", "Start", "C")],
                     lab, ls])
    t = make_trail(rows, w_act, w_cmd, w_self, src)
    return t


def test_sequence_engine() -> None:
    torch.manual_seed(4)
    rng = np.random.default_rng(4)
    net = Net()
    optim = torch.optim.Adam(net.parameters(), lr=1e-4)
    trails = [_mk_trail(rng, 40, 1.5, 1.5, 0.0, SRC_TEACHER,
                        lab_src=SRC_TEACHER) for _ in range(3)]
    g: dict = {}
    wins = sample_windows(trails, 6, rng)
    assert wins and all(t[0][s:s + SEQ_W].shape[0] == SEQ_W
                        for t, s in wins)
    before = {k: v.clone() for k, v in net.named_parameters()
              if k.startswith("driver")}
    st = train_step_sequences(net, optim, wins, torch.device("cpu"), g)
    assert st.get("stepped"), st
    assert st["lab_n"] > 0
    moved = any(not torch.allclose(before[k], dict(
        net.named_parameters())[k]) for k in before)
    assert moved, "driver heads got no gradient from labeled windows"
    # ZERO-ADVANTAGE OWN COMMANDS TEACH NOTHING: a self trail with
    # w_self=0 and w_act=0 must not step at all
    lazy = [_mk_trail(rng, 40, 0.0, 0.0, 0.0, SRC_SELF,
                      lab_src=SRC_SELF)]
    st2 = train_step_sequences(net, optim,
                               sample_windows(lazy, 4, rng),
                               torch.device("cpu"), {})
    assert not st2.get("stepped"), "zero-advantage self data trained"
    neg = [_mk_trail(rng, 32, 1.0, 0.0, 0.0, SRC_TEACHER)]
    assert neg_step_sequences(net, optim,
                              sample_windows(neg, 3, rng),
                              torch.device("cpu"), {})
    print("PASS sequence engine: steps, driver grads, zero-adv silence")


def test_trails_round_trip() -> None:
    rng = np.random.default_rng(5)
    trails = [_mk_trail(rng, 20, 1.0, 1.5, 0.5, SRC_TEACHER,
                        lab_src=SRC_TEACHER),
              _mk_trail(rng, 24, 2.0, 0.0, 2.0, SRC_SELF,
                        lab_src=SRC_SELF)]
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "t.npz"
        assert save_trails(path, trails) == 2
        back = load_trails(path)
        assert len(back) == 2
        for a, b in zip(trails, back):
            for k in range(5):
                assert np.array_equal(a[k], b[k]), k
            assert a[5:] == b[5:]
        assert load_trails(Path(td) / "missing.npz") == []
    big = [_mk_trail(rng, 20, float(w), 1.0, 0.0, SRC_TEACHER)
           for w in (1, 5, 3)] \
        + [_mk_trail(rng, 20, float(w), 0.0, float(w), SRC_SELF)
           for w in (2, 4)]
    kept = cream_trails(big, 60)
    assert trail_rows(kept) <= 60
    assert any(int(t[8]) == SRC_SELF for t in kept), \
        "stratification lost the self trails"
    print("PASS trails round-trip and stratified cream")


def test_attempt_weight_cold_start() -> None:
    # no per-anchor history, thin global history: teaches nothing
    assert attempt_weight(500.0, [], []) == 0.0
    glob = [200.0] * 20
    # a cold-start FAILURE against an established global baseline
    assert attempt_weight(0.0, [], glob) == 0.0
    # a cold-start success against the same baseline pays
    assert attempt_weight(500.0, [], glob) > 0.5
    # per-anchor baseline dominates when present
    assert attempt_weight(100.0, [400.0, 400.0], glob) == 0.0
    assert attempt_weight(700.0, [400.0, 400.0], glob) > 0.5
    # deaths quarter only the cell term
    full = attempt_score(80, 2, 400.0, died=False)
    dead = attempt_score(80, 2, 400.0, died=True)
    assert dead == full - 0.75 * 8.0 * 80
    print("PASS attempt weighting: cold-start failures pay zero")


if __name__ == "__main__":
    test_donor_preserved()
    test_widen_ckpt()
    test_label_maps()
    test_sequence_engine()
    test_trails_round_trip()
    test_attempt_weight_cold_start()
    print("ALL PASS test_ge_agent_net")
