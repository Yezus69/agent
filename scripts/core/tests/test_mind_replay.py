"""Replay preserves contiguous history and protects rare event windows."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
for entry in (REPO / "scripts" / "core", REPO / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import numpy as np  # noqa: E402

from mind.replay import (  # noqa: E402
    EVENT_COUNTER, EVENT_DEATH, EVENT_SCENE, SequenceReplay)

SIZE = 8
VDIM = 6
_FIELDS = ("pixels", "goal_ref", "vec", "action", "reward", "base",
           "terminated", "truncated", "is_first", "scene", "source")


def _row(a: int, e: int = 0, scene=(16, 1), is_first: bool = False,
         terminated: bool = False, base=None) -> dict:
    value = (a * 7 + e * 31) % 256
    return dict(
        pixels=np.full((SIZE, SIZE, 3), value, dtype=np.uint8),
        goal_ref=a,
        vec=np.linspace(a, a + 1, VDIM).astype(np.float32),
        action=np.array([a % 25, a % 2, (a + 1) % 2, 0, a % 5],
                        dtype=np.int16),
        reward=float(a),
        base=float(a) * 0.5 if base is None else float(base),
        terminated=terminated,
        truncated=False,
        is_first=is_first,
        scene=np.array(scene, dtype=np.int32),
        source=(a % 5) + 1,
    )


def test_add_returns_stable_wrapping_slots() -> None:
    rep = SequenceReplay(2, 16, SIZE, VDIM)          # 8 slots per env
    slots = [rep.add(0, **_row(a)) for a in range(20)]
    assert slots == [a % 8 for a in range(20)]
    assert rep.total_added == 20
    assert rep.size == 8                             # ring holds the last 8
    assert rep.add(1, **_row(0, e=1)) == 0
    print("PASS add returns stable wrapping slots")


def test_sample_contiguous_never_crossing_cursor() -> None:
    rep = SequenceReplay(2, 16, SIZE, VDIM)          # 8 slots per env
    for a in range(13):                              # env0 wrapped: abs 5..12
        rep.add(0, **_row(a))
    for a in range(3):                               # env1: 3 < length+1 rows
        rep.add(1, **_row(a, e=1))
    out = rep.sample(64, 4, np.random.default_rng(7))
    assert (out["envs"] == 0).all()                  # env1 ineligible
    assert not out["protected"].any()
    assert (out["event_row"] == -1).all()            # live rows: no event
    wrapped = 0
    for b in range(64):
        r = out["reward"][b]                         # reward stores abs index
        assert (np.diff(r) == 1.0).all()             # contiguous history
        assert r[0] >= 5.0 and r[-1] <= 12.0         # only written rows
        assert (out["rows"][b] == (r.astype(np.int64) % 8)).all()
        if out["rows"][b][0] > out["rows"][b][-1]:
            wrapped += 1
    assert wrapped > 0                               # wraparound exercised
    print("PASS sample contiguous, cursor never crossed, wraparound ok")


def test_sample_excludes_unwritten_slots() -> None:
    rep = SequenceReplay(1, 8, SIZE, VDIM)           # 8 slots, 6 written
    for a in range(6):
        rep.add(0, **_row(a))
    out = rep.sample(32, 4, np.random.default_rng(3))
    for b in range(32):
        r = out["reward"][b]
        assert (np.diff(r) == 1.0).all()
        assert r[0] >= 0.0 and r[-1] <= 5.0
        assert out["rows"][b].max() <= 5             # slots 6,7 never touched
    try:
        SequenceReplay(1, 8, SIZE, VDIM).sample(4, 4,
                                                np.random.default_rng(0))
        raise AssertionError("sampled from an empty replay")
    except ValueError:
        pass
    print("PASS sample excludes unwritten slots and empty replay raises")


def test_protected_stratification_and_cap() -> None:
    # protected_per_env = 8 rows, window 4 => cap = 2 windows per stratum
    rep = SequenceReplay(1, 16, SIZE, VDIM, protected_capacity=8, seed=3,
                         protected_window=4)
    for a in range(16):
        rep.add(0, **_row(a))
    for slot in (5, 6, 7, 8, 9):
        rep.protect(0, slot, kind="death")
    stratum = rep._strata[(EVENT_DEATH, 16)]
    assert stratum["seen"] == 5
    assert len(stratum["windows"]) == 2              # cap enforced
    assert rep.protect(0, 10, kind="counter")
    assert (EVENT_COUNTER, 16) in rep._strata        # separate stratum
    assert rep.protected_size == 3
    # window placement: event of abs 15 (newest) => last 4 rows, index 3
    assert rep.protect(0, 15, kind="counter")
    newest = rep._strata[(EVENT_COUNTER, 16)]["windows"][-1]
    assert (newest["reward"] == np.array([12, 13, 14, 15],
                                         dtype=np.float32)).all()
    assert newest["event_index"] == 3 and newest["env"] == 0
    print("PASS protected stratification, cap, and window placement")


def test_protected_sampling_flag_and_stored_rewards() -> None:
    rep = SequenceReplay(1, 16, SIZE, VDIM, protected_capacity=8, seed=0,
                         protected_window=4, protected_fraction=1.0,
                         protected_warmup=1)
    for a in range(12):
        rep.add(0, **_row(a))
    assert rep.protect(0, 11, kind="scene")          # window abs 8..11
    out = rep.sample(6, 4, np.random.default_rng(5))
    assert out["protected"].all()
    assert (out["envs"] == -1).all() and (out["rows"] == -1).all()
    assert (out["event_kind"] == EVENT_SCENE).all()
    assert (out["reward"] == np.array([8, 9, 10, 11],
                                      dtype=np.float32)).all()
    # The event (abs 11) sits at window index 3; a shorter tail slice
    # shifts it by the dropped lead-in.
    assert (out["event_row"] == 3).all()
    short = rep.sample(4, 3, np.random.default_rng(5))   # tail slice
    assert short["protected"].all()
    assert (short["reward"] == np.array([9, 10, 11],
                                        dtype=np.float32)).all()
    assert (short["event_row"] == 2).all()
    print("PASS protected sampling: flag, sentinels, stored rewards kept")


def test_protected_draw_is_stratified() -> None:
    """Protected sampling balances event kinds despite unequal counts."""

    rep = SequenceReplay(1, 512, SIZE, VDIM, protected_capacity=512,
                         seed=1, protected_window=4,
                         protected_fraction=1.0, protected_warmup=1)
    for a in range(400):
        rep.add(0, **_row(a))
    for slot in range(20, 56):                 # 36 death windows
        rep.protect(0, slot, kind="death")
    rep.protect(0, 100, kind="scene")          # and one scene entry
    assert rep.protected_size == 37

    rng = np.random.default_rng(0)
    kinds = [int(k) for k in
             rep.sample(600, 4, rng)["event_kind"]]
    scenes = kinds.count(EVENT_SCENE) / len(kinds)
    assert 0.35 < scenes < 0.65, (
        f"the single scene window got {scenes:.1%} of the protected draws; "
        f"a flat draw over 37 windows would give it 2.7%")
    print(f"PASS protected draws are stratified "
          f"(1 scene window vs 36 deaths -> {scenes:.0%} of draws)")


def test_protected_draw_ramps_with_distinct_windows() -> None:
    """Protected sampling reaches its configured share only after warmup."""

    rep = SequenceReplay(1, 4096, SIZE, VDIM, protected_capacity=4096,
                         seed=1, protected_window=4,
                         protected_fraction=0.3, protected_warmup=8)
    for a in range(200):
        rep.add(0, **_row(a))
    assert rep.protected_share() == 0.0, "an empty reservoir draws nothing"

    shares = []
    for n, slot in enumerate(range(20, 32), start=1):
        rep.protect(0, slot, kind="death")
        shares.append(round(rep.protected_share(), 4))
    assert shares[0] < 0.05, shares[0]                 # 1/8 of 0.3
    assert shares == sorted(shares), shares            # monotone
    assert abs(shares[-1] - 0.3) < 1e-9, shares[-1]    # saturates, never over
    assert abs(shares[3] - 0.3 * 4 / 8) < 1e-9, shares[3]
    print(f"PASS the protected draw ramps with distinct windows "
          f"({shares[0]:.3f} at 1 window -> {shares[-1]:.3f} at 8+)")


def test_event_kind_inference() -> None:
    rep = SequenceReplay(1, 32, SIZE, VDIM, protected_capacity=24, seed=2,
                         protected_window=4)
    for a in range(11):
        kw = _row(a, base=0.0)
        if a == 6:
            kw["base"] = 50.0                        # counter bonus
        if a == 9:
            kw["base"] = -5.0                        # death penalty
        if a == 10:
            kw["scene"] = np.array([5, 1], dtype=np.int32)   # scene change
        rep.add(0, **kw)
    assert rep.protect(0, 6)
    assert rep.protect(0, 9)
    assert rep.protect(0, 10)
    assert set(rep._strata) == {(EVENT_COUNTER, 16), (EVENT_DEATH, 16),
                                (EVENT_SCENE, 5)}
    print("PASS event kind inferred: counter, death, scene")


def test_shards_are_pruned_to_the_restorable_window() -> None:
    """Shards older than the ring's capacity can never be loaded again;
    an hours-long native run must not grow them without bound."""

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        rep = SequenceReplay(1, 8, SIZE, VDIM, out_dir=out, seed=1,
                             protected_window=4)
        for round_no in range(6):                    # 6 flushes of 8 rows
            for a in range(round_no * 8, round_no * 8 + 8):
                rep.add(0, **_row(a, is_first=(a == 0)))
            rep.flush()
        shards = sorted((out / "replay").glob("env0-*.npz"))
        assert len(shards) <= 2, (
            f"{len(shards)} shards on disk; the ring holds 8 rows, so "
            f"anything past the newest ~2 shards is dead weight")
        fresh = SequenceReplay(1, 8, SIZE, VDIM, out_dir=out, seed=1,
                               protected_window=4)
        assert fresh.load()
        assert fresh.total_added == rep.total_added == 48
        for name in _FIELDS:
            assert np.array_equal(getattr(rep, name), getattr(fresh, name)), \
                f"ring field {name} differs after pruned load"
    print(f"PASS shards prune to the restorable window "
          f"({len(shards)} file(s) after 6 flushes)")


def test_flush_load_roundtrip_exact() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        rep = SequenceReplay(2, 16, SIZE, VDIM, protected_capacity=8,
                             out_dir=out, seed=1, protected_window=4)
        for a in range(6):
            rep.add(0, **_row(a, is_first=(a == 0)))
        rep.flush()                                  # shard 0: abs 0..5
        for a in range(6, 11):                       # wraps: slots 0..2 reused
            rep.add(0, **_row(a))
        for a in range(4):
            rep.add(1, **_row(a, e=1, is_first=(a == 0)))
        assert rep.protect(0, 10 % 8, kind="death")
        rep.flush()                                  # shard 1: abs 6..10
        manifest = json.loads((out / "replay" / "manifest.json")
                              .read_text(encoding="ascii"))
        assert manifest["schema"] == 2
        assert manifest["cursors"] == [11, 4]
        assert (out / "replay" / "env0-000000.npz").exists()
        assert (out / "replay" / "env0-000001.npz").exists()

        fresh = SequenceReplay(2, 16, SIZE, VDIM, protected_capacity=8,
                               out_dir=out, seed=1, protected_window=4)
        assert fresh.load()
        for name in _FIELDS:
            assert np.array_equal(getattr(rep, name), getattr(fresh, name)), \
                f"ring field {name} differs after load"
        assert fresh.total_added == rep.total_added == 15
        assert fresh.size == rep.size == 12
        assert fresh.protected_size == rep.protected_size == 1
        live = rep._strata[(3, 16)]["windows"][0]
        back = fresh._strata[(3, 16)]["windows"][0]
        for name in _FIELDS:
            assert np.array_equal(live[name], back[name])
        assert fresh._strata[(3, 16)]["seen"] == rep._strata[(3, 16)]["seen"]
        # equivalence under sampling: same rng seed => identical batches
        a1 = rep.sample(16, 4, np.random.default_rng(11))
        a2 = fresh.sample(16, 4, np.random.default_rng(11))
        for key in a1:
            assert np.array_equal(a1[key], a2[key]), f"sample {key} differs"
        # load on a missing directory reports False, never invents data
        empty = SequenceReplay(2, 16, SIZE, VDIM, out_dir=out / "nowhere")
        assert not empty.load()
    print("PASS flush/load roundtrip exact incl. wraparound and reservoir")


def test_schema_one_replay_remains_readable() -> None:
    """Schema 1 carried an extra position column; readers ignore it."""

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        rep = SequenceReplay(1, 16, SIZE, VDIM, out_dir=out)
        for a in range(4):
            rep.add(0, **_row(a, is_first=(a == 0)))
        rep.flush()

        rdir = out / "replay"
        shard = rdir / "env0-000000.npz"
        with np.load(shard) as saved:
            arrays = {name: saved[name] for name in saved.files}
        arrays["position"] = np.zeros((4, 3), dtype=np.float32)
        np.savez_compressed(shard, **arrays)
        manifest_path = rdir / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="ascii"))
        manifest["schema"] = 1
        manifest_path.write_text(json.dumps(manifest), encoding="ascii")

        fresh = SequenceReplay(1, 16, SIZE, VDIM, out_dir=out)
        assert fresh.load()
        for name in _FIELDS:
            assert np.array_equal(getattr(rep, name), getattr(fresh, name))

        state = rep.state()
        state["schema"] = 1
        fresh.restore(state)
    print("PASS schema-1 replay and checkpoint state remain readable")


def test_deterministic_sampling_under_seeded_rng() -> None:
    rep = SequenceReplay(2, 32, SIZE, VDIM, protected_capacity=16, seed=4,
                         protected_window=4, protected_fraction=0.5)
    for a in range(14):
        rep.add(0, **_row(a))
    for a in range(9):
        rep.add(1, **_row(a, e=1))
    rep.protect(0, 13, kind="death")
    rep.protect(1, 8, kind="scene")
    one = rep.sample(32, 4, np.random.default_rng(9))
    two = rep.sample(32, 4, np.random.default_rng(9))
    for key in one:
        assert np.array_equal(one[key], two[key]), f"{key} not deterministic"
    other = rep.sample(32, 4, np.random.default_rng(10))
    assert any(not np.array_equal(one[key], other[key]) for key in one)
    assert one["protected"].any() and not one["protected"].all()
    print("PASS sampling deterministic under a seeded rng")


def test_state_restore_counters() -> None:
    rep = SequenceReplay(2, 16, SIZE, VDIM, protected_capacity=8, seed=6,
                         protected_window=4)
    for a in range(10):
        rep.add(0, **_row(a))
    rep.protect(0, 9 % 8, kind="counter")           # abs 9 lives at slot 1
    state = rep.state()
    json.dumps(state)                                # checkpoint-safe
    fresh = SequenceReplay(2, 16, SIZE, VDIM, protected_capacity=8, seed=0,
                           protected_window=4)
    fresh.restore(state)
    assert fresh.total_added == rep.total_added
    again = fresh.state()
    assert again["total_added"] == state["total_added"]
    assert again["flushed"] == state["flushed"]
    assert again["shards"] == state["shards"]
    assert again["protected_seen"] == state["protected_seen"]
    assert again["rng_state"] == state["rng_state"]
    try:
        fresh.restore({"schema": 99})
        raise AssertionError("restored an unknown schema")
    except ValueError:
        pass
    print("PASS state/restore counters roundtrip")


if __name__ == "__main__":
    test_add_returns_stable_wrapping_slots()
    test_sample_contiguous_never_crossing_cursor()
    test_sample_excludes_unwritten_slots()
    test_protected_stratification_and_cap()
    test_protected_sampling_flag_and_stored_rewards()
    test_protected_draw_is_stratified()
    test_protected_draw_ramps_with_distinct_windows()
    test_event_kind_inference()
    test_shards_are_pruned_to_the_restorable_window()
    test_flush_load_roundtrip_exact()
    test_schema_one_replay_remains_readable()
    test_deterministic_sampling_under_seeded_rng()
    test_state_restore_counters()
    print("ALL PASS mind replay")
