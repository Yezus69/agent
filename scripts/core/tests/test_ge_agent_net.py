"""GOLDEN — ge.agent Net + sequence engine + replay v3 + scoring.

The load-bearing checks: (1) init_from_bc preserves the donor EXACTLY
through every widening (channels, past views, command wire, driver
heads, GRU) -- zero-wired means behavior-identical until gradients
speak, and that includes independence from the hidden state at init;
(2) widen_ckpt migrates old checkpoints losslessly; (3) the batched
segment unroll is numerically identical to sequential forward() calls
on a RANDOMIZED net (not just a zero-wired one); (4) the reactive
forward gives exactly zero gradient to the GRU and to every head's
memory columns -- compliance must not sculpt the memory; (5) the
sequence engine steps, gives the driver heads gradient, refuses to
learn from zero-advantage own commands, and STILL steps (entropy-only)
when every CE is floor-gated -- the floor deadlock stays dead; (6)
trails round-trip bit-exact (amask + t0 included) and cream stratifies
by source; (7) attempt_weight pays nothing for cold-start failures.
CPU-only, no emulator.
"""

from __future__ import annotations

import platform
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
for entry in (REPO / "scripts" / "core", REPO / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from ge.agent import (FLOORS, LegMap, Net, SEQ_W, _unroll,  # noqa: E402
                      cmd_vec, drv_label, drv_stick, make_segments,
                      make_trail, neg_step_sequences, pick_trails,
                      train_step_sequences, widen_ckpt)
from ge.bc import HEAD_SIZES, PolicyNet  # noqa: E402
from ge.replay_store import (SRC_SELF, SRC_TEACHER, cream_trails,  # noqa: E402
                             load_trails, save_trails, trail_rows)
from ge.scoring import attempt_score, attempt_weight  # noqa: E402


def _x8(rng, n=2):
    return rng.integers(0, 256, (n, 96, 96, 8)).astype(np.uint8)


def _randomize(net, seed=7):
    torch.manual_seed(seed)
    with torch.no_grad():
        for p in net.parameters():
            p.copy_(torch.randn_like(p) * 0.1)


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


def _mk_trail(rng, n, w_act, w_cmd, w_self, src, lab_src=None,
              t0=False):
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
                     lab, ls, int(t % 7 != 0)])
    return make_trail(rows, w_act, w_cmd, w_self, src, t0=t0)


def test_unroll_matches_forward() -> None:
    """The batched segment unroll (one conv pass + GRUCell chain) is
    the training engine's whole forward; it must equal L sequential
    net() calls exactly, on a RANDOMIZED net where the memory columns
    are live."""

    net = Net()
    _randomize(net)
    rng = np.random.default_rng(6)
    trail = _mk_trail(rng, 20, 1.0, 1.0, 0.0, SRC_TEACHER,
                      lab_src=SRC_TEACHER, t0=True)
    L = 12
    wins = [(trail, 3, 8)]
    with torch.no_grad():
        out, ct = _unroll(net, wins, L, torch.device("cpu"), True)
        h = None
        seq_logits = {k: [] for k in out}
        for t in range(L):
            x = torch.from_numpy(trail[0][3 + t][None]) \
                .permute(0, 3, 1, 2).float()
            c = torch.from_numpy(trail[1][3 + t][None]).float()
            o, h = net(x, c, h, drive=True)
            for k in o:
                seq_logits[k].append(o[k])
    for k in out:
        want = torch.cat(seq_logits[k], dim=0)
        # Float32 convolution accumulation order differs by batch shape on
        # arm64. Keep the original x86 gate and admit only the measured ARM
        # round-off envelope (max 2.1e-4 on M1 Max).
        atol = 3e-4 if platform.machine() == "arm64" else 1e-4
        assert torch.allclose(out[k], want, atol=atol), k
    print("PASS batched unroll == sequential forward (live memory)")


def test_reactive_isolates_memory() -> None:
    """The compliance path must give ZERO gradient to the GRU and to
    every head's memory columns -- shuffled one-step batches were
    training a reset-every-sample memory at the stack's highest
    cadence (the audited regression)."""

    net = Net()
    _randomize(net)
    rng = np.random.default_rng(8)
    x = torch.from_numpy(_x8(rng)).permute(0, 3, 1, 2).float()
    c = torch.from_numpy(np.stack(
        [cmd_vec(14, True, False), cmd_vec(5, False, False)])).float()
    out, h2 = net(x, c, reactive=True)
    assert float(h2.abs().sum()) == 0.0
    loss = out["stick"].sum() + out["A"].sum()
    loss.backward()
    for name, p in net.gru.named_parameters():
        assert p.grad is None or float(p.grad.abs().sum()) == 0.0, name
    for name, hd in net.heads.items():
        g = hd.weight.grad
        if g is not None:
            assert float(g[:, 512:].abs().sum()) == 0.0, name
    print("PASS reactive forward: zero gradient to memory")


def test_sequence_engine() -> None:
    torch.manual_seed(4)
    rng = np.random.default_rng(4)
    net = Net()
    optim = torch.optim.Adam(net.parameters(), lr=1e-4)
    trails = [_mk_trail(rng, 40, 1.5, 1.5, 0.0, SRC_TEACHER,
                        lab_src=SRC_TEACHER, t0=(k == 0))
              for k in range(3)]
    g: dict = {}
    picks = pick_trails(trails, 4, rng)
    wins, L = make_segments(picks, rng)
    assert wins and L >= SEQ_W
    assert all(t[0][s:s + L].shape[0] == L for t, s, _ in wins)
    before = {k: v.clone() for k, v in net.named_parameters()
              if k.startswith("driver")}
    st = train_step_sequences(net, optim, wins, L,
                              torch.device("cpu"), g)
    assert st.get("stepped"), st
    assert st["lab_n"] > 0
    moved = any(not torch.allclose(before[k], dict(
        net.named_parameters())[k]) for k in before)
    assert moved, "driver heads got no gradient from labeled segments"
    # ZERO-ADVANTAGE OWN COMMANDS TEACH NOTHING: a self trail with
    # w_self=0 and w_act=0 must not step at all (entropies healthy)
    lazy = [_mk_trail(rng, 40, 0.0, 0.0, 0.0, SRC_SELF,
                      lab_src=SRC_SELF)]
    wins2, L2 = make_segments(pick_trails(lazy, 4, rng), rng)
    st2 = train_step_sequences(net, optim, wins2, L2,
                               torch.device("cpu"), {})
    assert not st2.get("stepped"), "zero-advantage self data trained"
    neg = [_mk_trail(rng, 64, 1.0, 0.0, 0.0, SRC_TEACHER)]
    wins3, L3 = make_segments(pick_trails(neg, 3, rng), rng,
                              seg_len=64)
    assert neg_step_sequences(net, optim, wins3, L3,
                              torch.device("cpu"), {})
    # a short trail must not collapse a long batch's horizon
    mixed = [_mk_trail(rng, 100, 1.0, 1.0, 0.0, SRC_TEACHER),
             _mk_trail(rng, 80, 1.0, 1.0, 0.0, SRC_TEACHER),
             _mk_trail(rng, 20, 1.0, 1.0, 0.0, SRC_TEACHER)]
    wins4, L4 = make_segments(list(mixed), rng)
    assert L4 >= 64, L4
    print("PASS sequence engine: steps, driver grads, zero-adv silence")


def test_entropy_recovery() -> None:
    """THE FLOOR DEADLOCK STAYS DEAD (third occurrence, audit
    2026-08-18): with every head's entropy gauge under its floor,
    every CE is gated -- but the entropy bonus must STILL step, or
    nothing can ever lift a head back over its gate."""

    torch.manual_seed(9)
    rng = np.random.default_rng(9)
    net = Net()
    optim = torch.optim.Adam(net.parameters(), lr=1e-4)
    trails = [_mk_trail(rng, 40, 1.5, 1.5, 0.0, SRC_TEACHER,
                        lab_src=SRC_TEACHER, t0=True)]
    g = {name: [0.0] * 50 for name in FLOORS}   # gauges pinned under
    # every floor: the deadlock state, reproduced
    wins, L = make_segments(pick_trails(trails, 3, rng), rng)
    before = {k: v.clone() for k, v in net.named_parameters()}
    st = train_step_sequences(net, optim, wins, L,
                              torch.device("cpu"), g)
    assert st.get("stepped"), "deadlock: no step with valid data"
    moved = any(not torch.allclose(before[k], v)
                for k, v in net.named_parameters())
    assert moved, "recovery step changed nothing"
    print("PASS entropy recovery: floors cannot deadlock the engine")


def test_trails_round_trip() -> None:
    rng = np.random.default_rng(5)
    trails = [_mk_trail(rng, 20, 1.0, 1.5, 0.5, SRC_TEACHER,
                        lab_src=SRC_TEACHER, t0=True),
              _mk_trail(rng, 24, 2.0, 0.0, 2.0, SRC_SELF,
                        lab_src=SRC_SELF)]
    assert trails[0][5].min() == 0    # amask carries the stand rows
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "t.npz"
        assert save_trails(path, trails) == 2
        back = load_trails(path)
        assert len(back) == 2
        for a, b in zip(trails, back):
            for k in range(6):
                assert np.array_equal(a[k], b[k]), k
            assert a[6:] == b[6:]
        assert back[0][10] and not back[1][10]   # t0 survives
        assert load_trails(Path(td) / "missing.npz") == []
    big = [_mk_trail(rng, 20, float(w), 1.0, 0.0, SRC_TEACHER)
           for w in (1, 5, 3)] \
        + [_mk_trail(rng, 20, float(w), 0.0, float(w), SRC_SELF)
           for w in (2, 4)]
    kept = cream_trails(big, 60)
    assert trail_rows(kept) <= 60
    assert any(int(t[9]) == SRC_SELF for t in kept), \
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
    full = attempt_score(80, 2, 800.0, died=False)
    dead = attempt_score(80, 2, 800.0, died=True)
    assert dead == full - 0.75 * 2.0 * 60
    # THE ECONOMY LAW (L-49): the maximum farmable score -- capped
    # cells plus a full leg of banks -- must not outweigh ONE
    # semantic outcome (scene entry 800)
    assert attempt_score(10_000, 4, 0.0, died=False) < 800.0
    print("PASS attempt weighting: cold-start zero, farming < semantics")


def test_leg_map_tolerant() -> None:
    """EXACT KEYS ARE BLIND (L-52): place recall must fire on views
    within cell tolerance, not on bit-identical frames -- night4
    measured 4 revisit warnings and 0 give-ups across six hours of
    filmed circling on the exact-key map."""

    rng = np.random.default_rng(11)
    m = LegMap(tau=1.35)
    v1 = rng.normal(0, 1, 192).astype(np.float32)
    new, prev, mark, i1 = m.observe(v1, 100.0)
    assert new and prev is None
    # a nearby view (small camera drift) is the SAME place
    v1b = v1 + rng.normal(0, 0.02, 192).astype(np.float32)
    new, prev, mark, i2 = m.observe(v1b, 130.0)
    assert not new and i2 == i1 and prev == 100.0
    m.mark(i2, "the door")
    # a genuinely different view is a new place
    v2 = rng.normal(0, 1, 192).astype(np.float32)
    new, _, _, i3 = m.observe(v2, 131.0)
    assert new and i3 != i1
    # returning to place 1 recalls its mark and last-seen time
    new, prev, mark, _ = m.observe(v1 + 0.01, 200.0)
    assert not new and mark == "the door" and prev == 130.0
    print("PASS LegMap: tolerant recall, marks, last-seen")


if __name__ == "__main__":
    test_donor_preserved()
    test_widen_ckpt()
    test_label_maps()
    test_unroll_matches_forward()
    test_reactive_isolates_memory()
    test_sequence_engine()
    test_entropy_recovery()
    test_trails_round_trip()
    test_attempt_weight_cold_start()
    test_leg_map_tolerant()
    print("ALL PASS test_ge_agent_net")
