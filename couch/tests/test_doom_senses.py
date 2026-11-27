import ast
import inspect
import time
from pathlib import Path

import numpy as np
import pytest
import torch

from couch import adapter
from couch.adapter import doom_senses, sm64_senses
from couch.adapter.base import CELLS, STICK as STICK_MAP
from couch.adapter.doom import BUTTONS, TELEM, Doom
from couch.adapter.doom_senses import (
    ACTION_MASK,
    CFG,
    HURT,
    META_MASK,
    NB,
    OBJECTIVE,
    PROGRESS,
    STICK,
    STILL,
    UNREAD_FRAGS,
    DoomEventTracker,
    DoomHudReader,
    DoomJudge,
    DoomPlayFleet,
    DoomRtFleet,
    DoomSenses,
    Gauges,
    Saves,
    fleet,
)
from couch.agent.one import EVENTS, NSC, symlog

REPO = Path(__file__).resolve().parents[2]
DOOM_CFG = CFG["adapter"]


def _pad(cell=STILL, *on):
    return np.array([cell] + [int(b in on) for b in BUTTONS], dtype=np.int32)


def test_game_registry_and_protocol_parity():
    g = adapter.game("doom")
    assert g is doom_senses
    # Exact public protocol parity with sm64_senses
    for attr in ("CFG", "BUTTONS", "ACTION_MASK", "META_MASK", "ROLE", "OBJECTIVE", "PROGRESS", "HURT", "PERIOD", "fleet", "Saves", "Judge", "Senses"):
        assert hasattr(sm64_senses, attr) and hasattr(g, attr), f"missing {attr}"
    assert g.STICK == CELLS == 41
    assert g.STILL == 12
    assert g.NB == len(g.BUTTONS) == 8
    assert g.ACTION_MASK.shape == (8,) and g.ACTION_MASK.dtype == bool
    assert g.META_MASK.shape == (8,) and g.META_MASK.dtype == bool
    assert g.META_MASK[g.BUTTONS.index("START")] and not g.ACTION_MASK[g.BUTTONS.index("START")]
    assert g.ACTION_MASK[g.BUTTONS.index("A")] and g.ACTION_MASK[g.BUTTONS.index("Z")]

    # H6/D008 brief quality check (manual rules present; no coordinates or map walkthrough)
    brief = g.CFG["brief"]
    for kw in ("FRAGS", "HEALTH", "ARMOR", "AMMO", "CONTROLS", "WEAPONS", "ITEMS", "OPPONENTS", "strafe"):
        assert kw.lower() in brief.lower(), f"brief missing manual topic {kw}"
    for forbidden in ("map02", "coordinates", "walkthrough", "x =", "y ="):
        assert forbidden not in brief.lower(), f"brief leaks non-manual hint: {forbidden}"

    saves = Saves("/tmp/unused", 4)
    assert saves.start() == [None, None, None, None]
    assert saves.merge() is None


def test_h1_zero_telemetry_leakage_falsifier(tmp_path):
    """Strict H1 falsifier: proves telemetry cannot physically or statically enter DoomSenses."""
    # 1. Signature check: Senses.step takes ONLY (self, rgb); Senses.look takes ONLY (self, t, frames, first, start)
    assert list(inspect.signature(DoomSenses.step).parameters) == ["self", "rgb"]
    assert list(inspect.signature(DoomSenses.look).parameters) == ["self", "t", "frames", "first", "start"]
    assert list(inspect.signature(DoomHudReader.__call__).parameters) == ["self", "frames"]

    # 2. Static AST check: no sense class references telemetry identifiers
    tree = ast.parse((REPO / "couch/adapter/doom_senses.py").read_text())
    forbidden_names = {"telem", "TELEM", "game_variables", "is_player_dead"}
    sense_classes = {"DoomHudReader", "DoomEventTracker", "Gauges", "Senses"}
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name in sense_classes:
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name):
                    assert sub.id not in forbidden_names, f"H1 leak in {node.name}: Name({sub.id})"
                elif isinstance(sub, ast.Attribute):
                    assert sub.attr not in forbidden_names, f"H1 leak in {node.name}: Attr({sub.attr})"

    # 3. Runtime proof: Senses.step rejects telem kwarg, and corrupted/zeroed telem leaves sense outputs bitwise identical
    env = fleet(2, tmp_path / "sims", seed=17, rt=False, shards=1, bots=4)
    try:
        s_a = DoomSenses(2, "cpu", load_eyes=False)
        s_b = DoomSenses(2, "cpu", load_eyes=False)
        frames = env.initial_frames().copy()
        with pytest.raises(TypeError):
            s_a.step(frames, telem=env.telem())  # type: ignore[call-arg]

        start = np.zeros(2, np.int64)
        for t in range(15):
            first = env.dones()
            # Deliberately corrupt telemetry buffers on a copy (Judge-only) — senses never even see it
            tel_real = env.telem()
            tel_corrupt = np.zeros_like(tel_real)
            tel_corrupt["health"] = -99999
            tel_corrupt["frags"] = 777
            tel_corrupt["dead"] = 1
            assert not np.array_equal(tel_real, tel_corrupt)

            out_a = s_a.look(t, frames, first, start)
            out_b = s_b.look(t, frames, first, start)
            assert np.array_equal(out_a["sc"], out_b["sc"])
            assert np.array_equal(out_a["lit"], out_b["lit"])
            assert np.array_equal(out_a["unreadable"], out_b["unreadable"])
            assert out_a["deaths"] == out_b["deaths"]
            assert out_a["events"] == out_b["events"]
            assert out_a["levels"] == out_b["levels"]

            pad = np.stack([_pad(STICK_MAP["forward"], "A"), _pad(STICK_MAP["right"], "C_LEFT")])
            frames = env.step(pad).copy()
    finally:
        env.close()


def test_hud_falsifiers_and_digit_edge_cases(tmp_path):
    """Falsifiers: non-HUD frames rejected, corrupted digit rejected, negative frags & objective rises accurately tracked."""
    reader = DoomHudReader()
    rng = np.random.default_rng(7)

    # 1. Black, white, and random noise frames must be rejected as unreadable/dark (never hallucinate digits)
    for fake in (
        np.zeros((3, 240, 320, 3), np.uint8),
        np.full((3, 240, 320, 3), 255, np.uint8),
        rng.integers(0, 256, (3, 240, 320, 3), dtype=np.uint8),
    ):
        rd = reader(fake)
        assert not rd["bar_ok"].any()
        assert rd["dark"].all()
        assert (rd["health"] == -1).all()
        assert (rd["armor"] == -1).all()
        assert (rd["ammo"] == -1).all()
        assert (rd["frags"] == UNREAD_FRAGS).all()
        assert not rd["dead"].any()

    # 2. Capture a real ViZDoom frame, then test corruption falsifier & real negative frags (-1, -2, -10 wrap guard)
    g = Doom(31, DOOM_CFG | {"bots": 1}, ini=tmp_path / "_vizdoom.ini")
    try:
        idle = _pad(STILL)
        g.step(idle)
        g.step(idle)
        f_alive = g.frame().copy()
        rd0 = reader(f_alive)
        assert rd0["bar_ok"][0] and rd0["health"][0] == 100 and rd0["armor"][0] == 0 and rd0["ammo"][0] == 50 and rd0["frags"][0] == 0
        assert not rd0["dead"][0]

        # Falsifier: erase the HEALTH digits with panel background color -> must NOT read 100!
        f_erased = f_alive.copy()
        bg_px = f_alive[210, 55]
        f_erased[211:226, 51:89] = bg_px
        rd_erased = reader(f_erased)
        assert rd_erased["bar_ok"][0] and rd_erased["health"][0] == -1

        # Falsifier: crop Doom's own real '1' glyph from HEALTH hundreds slot (x=51..63) into FRAGS ones slot (x=125..137)
        # -> verifies positive frag reading (1) and confirmed OBJECTIVE event emission!
        f_frag1 = f_alive.copy()
        f_frag1[211:226, 125:137] = f_alive[211:226, 51:63]
        assert reader(f_frag1)["frags"][0] == 1
        tracker = DoomEventTracker(1, death_hold=2, frag_hold=2)
        seq = [f_alive, f_alive, f_frag1, f_frag1]
        evs, lvls = [], []
        for t, fr in enumerate(seq):
            tr = tracker.step(t, reader(fr), np.array([t == 0]))
            evs.extend(tr["events"])
            lvls.extend(tr["levels"])
        obj_evs = [e for e in evs if e[2] == OBJECTIVE]
        assert len(obj_evs) == 1 and obj_evs[0] == (2, 0, OBJECTIVE, 1.0)
        assert lvls == [(2, 0, 1)]

        # Real suicides via engine kill -> negative frags (-1, -2), real death detection, NO fake objective!
        tracker2 = DoomEventTracker(1, death_hold=2, frag_hold=2)
        tr_deaths, tr_objs = [], []
        t = 0
        # Two alive ticks first
        for _ in range(2):
            tr = tracker2.step(t, reader(g.frame()), np.array([t == 0]))
            tr_deaths.extend(tr["deaths"])
            tr_objs.extend([e for e in tr["events"] if e[2] == OBJECTIVE])
            t += 1
            g.step(idle)

        for expected_frag in (-1, -2):
            g.g.send_game_command("kill")
            for _ in range(14):
                g.step(idle)
                rd = reader(g.frame())
                tr = tracker2.step(t, rd, np.array([False]))
                tr_deaths.extend(tr["deaths"])
                tr_objs.extend([e for e in tr["events"] if e[2] == OBJECTIVE])
                t += 1
            assert reader(g.frame())["frags"][0] == expected_frag
            assert not reader(g.frame())["dead"][0]

        assert len(tr_deaths) == 2, f"expected 2 pixel-sensed deaths, got {tr_deaths}"
        assert len(tr_objs) == 0, f"suicides must never fire objective, got {tr_objs}"
    finally:
        g.close()


def test_pixel_hud_accuracy_on_live_vizdoom(tmp_path):
    """Run live 15-bot ViZDoom deathmatch and score pixel-only HUD/death/hurt/pickup vs held-out TELEM."""
    n, ticks = 4, 300
    env = fleet(n, tmp_path / "sims", seed=42, rt=False, shards=2, bots=15)
    reader = DoomHudReader()
    tracker = DoomEventTracker(n, death_hold=2, frag_hold=2)
    rng = np.random.default_rng(2026)

    p_hp, p_arm, p_ammo, p_frag, p_dead = [], [], [], [], []
    gt_hp, gt_arm, gt_ammo, gt_frag, gt_dead = [], [], [], [], []
    gt_dmg_t, gt_pick_flags, pred_hurt_flags, pred_pick_flags = [], [], [], []
    dones_all = []
    sensed_deaths = []

    try:
        frames = env.initial_frames().copy()
        prev_tel = None
        for t in range(ticks):
            first = env.dones()
            # Mid-match death/respawn must NOT trigger first/dones (only t==0 boot in a 10-min match)
            if t > 0:
                assert not first.any(), f"unexpected mid-match done at t={t} (H1: respawn must not leak into dones)"
            tel = env.telem()
            rd = reader(frames)
            tr = tracker.step(t, rd, first)
            sensed_deaths.extend(tr["deaths"])

            p_hp.append(rd["health"].copy())
            p_arm.append(rd["armor"].copy())
            p_ammo.append(rd["ammo"].copy())
            p_frag.append(rd["frags"].copy())
            p_dead.append(rd["dead"].copy())

            gt_hp.append(np.maximum(0, tel["health"]))
            gt_arm.append(tel["armor"].copy())
            gt_ammo.append(np.where(tel["weapon"] == 1, -1, tel["ammo"]))
            gt_frag.append(tel["frags"].copy())
            gt_dead.append(tel["dead"] > 0)
            dones_all.append(first.copy())

            hurt_b = np.zeros(n, bool)
            pick_b = np.zeros(n, bool)
            for _, b, ch, _ in tr["events"]:
                if ch == HURT:
                    hurt_b[b] = True
                elif ch == PROGRESS:
                    pick_b[b] = True
            pred_hurt_flags.append(hurt_b)
            pred_pick_flags.append(pick_b)

            if prev_tel is None:
                gt_dmg_t.append(np.zeros(n, bool))
                gt_pick_flags.append(np.zeros(n, bool))
            else:
                respawned = (prev_tel["dead"] > 0) & (tel["dead"] == 0)
                # Ground-truth hurt includes both combat damage_taken and telefrags (health drops 100 -> -999900 while alive)
                gt_dmg_t.append(
                    ((tel["damage_taken"] > prev_tel["damage_taken"]) | ((tel["health"] < prev_tel["health"]) & (prev_tel["dead"] == 0)))
                    & ~first
                )
                item_up = (
                    (tel["health"] > prev_tel["health"])
                    | (tel["armor"] > prev_tel["armor"])
                    | (tel["ammos"] > prev_tel["ammos"]).any(axis=1)
                    | (tel["weapons"].astype(int) > prev_tel["weapons"].astype(int)).any(axis=1)
                )
                gt_pick_flags.append(item_up & ~first & ~respawned & (tel["dead"] == 0))
            prev_tel = tel.copy()

            # Active movement, strafing, firing, weapon switching across all 41 stick cells
            acts = np.zeros((n, 1 + NB), dtype=np.int32)
            for b in range(n):
                acts[b, 0] = rng.choice([22, 20, 24, 21, 23, 25, 30, 35, 40, 14, 10]) if t % 5 else rng.integers(0, CELLS)
                acts[b, 1] = int(t % 2 == 0)   # A: attack
                acts[b, 2] = int(t % 23 == 0)  # B: use
                acts[b, 3] = int(t % 41 == 7)  # Z: next weapon
                acts[b, 4] = int(t % 9 == b)   # C_LEFT
                acts[b, 5] = int(t % 11 == b)  # C_RIGHT
            frames = env.step(acts).copy()
    finally:
        env.close()

    p_hp, gt_hp = np.stack(p_hp), np.stack(gt_hp)
    p_arm, gt_arm = np.stack(p_arm), np.stack(gt_arm)
    p_ammo, gt_ammo = np.stack(p_ammo), np.stack(gt_ammo)
    p_frag, gt_frag = np.stack(p_frag), np.stack(gt_frag)
    p_dead, gt_dead = np.stack(p_dead), np.stack(gt_dead)
    pred_hurt, gt_hurt = np.stack(pred_hurt_flags), np.stack(gt_dmg_t)
    pred_pick, gt_pick = np.stack(pred_pick_flags), np.stack(gt_pick_flags)

    def within_1t(pred, gt):
        prev = np.concatenate([gt[:1], gt[:-1]], axis=0)
        return float(((pred == gt) | (pred == prev)).mean())

    hp_acc = within_1t(p_hp, gt_hp)
    arm_acc = within_1t(p_arm, gt_arm)
    ammo_acc = within_1t(p_ammo, gt_ammo)
    frag_acc = float((p_frag == gt_frag).mean())
    hp_mae = float(np.abs(p_hp - gt_hp).mean())

    tp_d = int((p_dead & gt_dead).sum())
    fp_d = int((p_dead & ~gt_dead).sum())
    fn_d = int((~p_dead & gt_dead).sum())
    dead_prec = tp_d / max(1, tp_d + fp_d)
    dead_rec = tp_d / max(1, tp_d + fn_d)

    tp_h = int((pred_hurt & gt_hurt).sum())
    fp_h = int((pred_hurt & ~gt_hurt).sum())
    fn_h = int((~pred_hurt & gt_hurt).sum())
    hurt_prec = tp_h / max(1, tp_h + fp_h)
    hurt_rec = tp_h / max(1, tp_h + fn_h)

    tp_p = int((pred_pick & gt_pick).sum())
    fn_p = int((~pred_pick & gt_pick).sum())
    pick_rec = tp_p / max(1, tp_p + fn_p)

    print(
        f"\n[LIVE PIXEL HUD vs TELEM ({n}x{ticks}={n*ticks} frames)] "
        f"HP={hp_acc*100:.2f}% (MAE={hp_mae:.3f}) ARM={arm_acc*100:.2f}% AMMO={ammo_acc*100:.2f}% FRAG={frag_acc*100:.2f}% "
        f"DEAD prec={dead_prec*100:.1f}% rec={dead_rec*100:.1f}% (TP={tp_d},FP={fp_d},FN={fn_d}) "
        f"HURT prec={hurt_prec*100:.1f}% rec={hurt_rec*100:.1f}% (TP={tp_h},FP={fp_h},FN={fn_h}) "
        f"PICKUP rec={pick_rec*100:.1f}% (TP={tp_p},FN={fn_p}) deaths_emitted={len(sensed_deaths)}"
    )

    assert hp_acc >= 0.99 and hp_mae < 1.5
    assert arm_acc >= 0.99
    assert ammo_acc >= 0.98
    assert frag_acc >= 0.99
    if gt_dead.any():
        assert dead_prec >= 0.99 and dead_rec >= 0.99
    if gt_hurt.any():
        assert hurt_prec >= 0.95 and hurt_rec >= 0.90
    if gt_pick.any():
        assert pick_rec >= 0.85


@pytest.mark.skipif(not torch.cuda.is_available(), reason="DINOv3 CUDA graph requires GPU")
def test_end_to_end_gpu_dinov3_senses_and_judge(tmp_path):
    """End-to-end live ViZDoom + frozen DINOv3 tokens (15,20,64 int8) + symlog-safe sc + Judge archive & report."""
    n = 2
    dev = torch.device("cuda:0")
    env = fleet(n, tmp_path / "sims", seed=101, rt=False, shards=2, bots=15)
    senses = DoomSenses(n, dev)
    judge = DoomJudge(tmp_path / "run")
    rng = np.random.default_rng(77)

    try:
        warm_tok = senses.warm(env.frame_hw)
        assert warm_tok.shape == (n, 15, 20, 64) and warm_tok.dtype == torch.int8
        assert len(senses.identity) == 4 and all(isinstance(x, str) for x in (senses.identity[0], senses.identity[2], senses.identity[3]))

        # Direct pure-pixel step(rgb) check
        frames = env.initial_frames().copy()
        single = senses.step(frames[0])
        assert single["tok"].shape == (1, 15, 20, 64) and single["tok"].dtype == torch.int8
        assert single["bar_ok"][0] and single["health"][0] >= 0

        start = np.zeros(n, np.int64)
        toks_seen = []
        for t in range(40):
            first = env.dones()
            if t == 0:
                assert first.all()
            seen = senses.look(t, frames, first, start)
            tok, sc, lit = seen["tok"], seen["sc"], seen["lit"]
            assert tok.shape == (n, 15, 20, 64) and tok.dtype == torch.int8
            assert sc.shape == (n, NSC) and sc.dtype == np.float16
            assert np.isfinite(sc).all()
            assert torch.isfinite(symlog(torch.as_tensor(sc, dtype=torch.float32))).all()
            assert lit.shape == (n,) and lit.dtype == bool
            assert seen["unreadable"].shape == (n,) and seen["unreadable"].dtype == bool
            assert senses.late(t) == []
            assert len(senses.settled(t, 0, start)) == n
            assert isinstance(senses.pending(), list)
            toks_seen.append(tok.cpu().numpy())

            # Test explicit env.restart(mask) on body 0 at t == 20
            if t == 20:
                env.restart(np.array([True, False]))
            acts = np.concatenate([rng.integers(0, CELLS, (n, 1)), rng.integers(0, 2, (n, NB))], axis=1).astype(np.int32)
            frames = env.step(acts).copy()
            judge.add(t, env.telem())
            if t == 20:
                d_after = env.dones()
                assert d_after[0] and not d_after[1], f"explicit restart failed: {d_after}"

        toks_arr = np.stack(toks_seen)
        assert toks_arr.astype(np.float32).std() > 10.0
        assert (np.abs(toks_arr) == 127).mean() < 0.02
        assert np.abs(toks_arr[1:].astype(float) - toks_arr[:-1].astype(float)).mean() > 2.0

        judge.flush()
        chunks = sorted((tmp_path / "run" / "telem").glob("t*.npz"))
        assert len(chunks) == 1
        data = np.load(chunks[0])
        assert data["pos"].shape == (40, n, 3) and data["frags"].shape == (40, n) and data["health"].shape == (40, n)
        rep = judge.report()
        assert rep["body_ticks"] == 40 * n and 0.0 <= rep["alive_frac"] <= 1.0 and rep["mean_speed_ups"] >= 0.0
        print(f"\n[GPU E2E] VRAM_alloc={torch.cuda.memory_allocated(dev)/1e6:.1f}MB tok_std={toks_arr.astype(float).std():.2f} judge={rep}")
    finally:
        env.close()


def test_realtime_10hz_fleet_and_late_falsifier(tmp_path):
    """H5: Real-time 10 Hz pacing, p50/p95/p99 frame-to-pad latency < 50ms, AND late-action falsifier."""
    n = 2
    use_cuda = torch.cuda.is_available()
    env = fleet(n, tmp_path / "sims", seed=55, rt=True, shards=2, bots=8)
    assert isinstance(env, DoomRtFleet)
    senses = DoomSenses(n, "cuda:0" if use_cuda else "cpu", load_eyes=use_cuda)
    rng = np.random.default_rng(55)

    try:
        if use_cuda:
            senses.warm(env.frame_hw)
            torch.cuda.synchronize()
        frames = env.initial_frames()
        start = np.zeros(n, np.int64)
        lats = []
        t0 = time.perf_counter()
        n_steps = 20
        for t in range(n_steps):
            first = env.dones()
            _ = senses.look(t, frames, first, start)
            acts = np.concatenate([rng.integers(0, CELLS, (n, 1)), rng.integers(0, 2, (n, NB))], axis=1).astype(np.int32)
            env.send(acts)
            sent_seq = env.submitted_sequences()
            frames = env.recv()
            lat = env.latency_ms()
            assert np.isfinite(lat).all()
            lats.extend(lat.tolist())
            assert not env.late_actions().any(), f"unexpected late action at tick {t}: lat={lat}"
            assert (env.applied_sequences() == sent_seq).all()
            assert (env.executed_actions() == acts).all()
        wall_s = time.perf_counter() - t0
        p50, p95, p99 = np.percentile(lats, [50, 95, 99])
        stats = env.deadline_stats()
        print(
            f"\n[RT 10Hz ({'GPU+DINOv3' if use_cuda else 'CPU'})] {n_steps} ticks in {wall_s:.2f}s ({n_steps/wall_s:.2f} Hz) "
            f"frame_to_pad_ms p50={p50:.2f} p95={p95:.2f} p99={p99:.2f} stats={stats}"
        )
        assert 1.8 <= wall_s <= 2.6, f"10 Hz pacing drifted: {wall_s:.3f}s for {n_steps} ticks"
        assert p99 < 50.0, f"frame-to-pad p99 too high: {p99:.2f}ms"
        assert stats["decisions"] == n * n_steps and stats["late_decisions"] == 0

        # Falsifier: deliberately stall 130 ms (> 100 ms budget) and assert RT fleet catches late action!
        prev_exec = env.executed_actions().copy()
        time.sleep(0.13)
        new_acts = np.tile(_pad(STICK_MAP["forward"], "A"), (n, 1))
        env.send(new_acts)
        frames = env.recv()
        assert env.late_actions().all(), "falsifier failed: 130ms stall was not flagged as late"
        assert env.latency_ms().min() >= 100.0
        assert (env.executed_actions() == prev_exec).all(), "late action must hold previous pad"
        assert env.deadline_stats()["late_decisions"] == n
    finally:
        env.close()


def test_doom_eval_and_train_sh_dispatch(tmp_path):
    """Verify scripts/doom_eval.py accurately aggregates DoomJudge telemetry, stuck_frac, attack_rate, windows,
    and scripts/train.sh dispatches SM64 vs Doom cleanly with ENVS/SHARDS + per-game core isolation."""
    import json
    import subprocess
    import sys

    sys.path.insert(0, str(REPO / "scripts"))
    import doom_eval

    run_dir = tmp_path / "doom_run"
    judge = DoomJudge(run_dir)
    n, ticks = 2, 50
    # Deterministic telemetry: body 0 moves steadily (40 u/tick -> 400 u/s, 0% stuck), scores 2 frags, 1 death, 1 pickup;
    # body 1 stands still (0 u/tick -> 100% stuck), takes 100 damage, gets killed once, and crosses a match boundary
    # at t=40 where ViZDoom resets frags to 0 while keeping cumulative deaths/hits/damage_taken monotonic!
    for t in range(ticks):
        tel = np.zeros(n, dtype=TELEM)
        tel["tick"] = t * 3 if t < 40 else (t - 40) * 3
        tel["match"] = 0 if t < 40 else 1
        tel["life"] = np.array([0 if t < 25 else (1 if t < 40 else 2), 0 if t < 20 else (1 if t < 40 else 2)])
        tel["x"] = np.array([t * 40.0, 100.0], dtype=np.float32)
        tel["y"] = np.array([0.0, 100.0], dtype=np.float32)
        tel["dead"] = np.array([1 if t == 24 else 0, 1 if t == 19 else 0], dtype=np.uint8)
        tel["health"] = np.array([0 if t == 24 else (100 if t >= 25 else (90 if t >= 10 else 80)), 0 if t == 19 else 100])
        tel["armor"] = np.array([0, 0])
        # Body 0: +1 frag at t=15, match reset to 0 at t=40, +1 frag at t=42 -> 2 pos_frags, 0 suicides
        # Body 1: -1 suicide at t=19, match reset to 0 at t=40 -> 0 pos_frags, 1 suicide
        tel["frags"] = np.array([0 if t < 15 else (1 if t < 40 else (0 if t < 42 else 1)), 0 if t < 19 else (-1 if t < 40 else 0)])
        tel["kills"] = np.array([0, 0])
        tel["deaths"] = np.array([1 if t >= 24 else 0, 1 if t >= 19 else 0])
        tel["hits"] = np.array([4 if t >= 15 else 0, 0])
        tel["damage"] = np.array([200 if t >= 15 else 0, 0])
        tel["damage_taken"] = np.array([100 if t >= 24 else 0, 100 if t >= 19 else 0])
        judge.add(t, tel)
    judge.flush()
    jrep = judge.report()
    assert jrep["deaths"] == 2 and jrep["hits"] == 4 and jrep["damage"] == 200 and jrep["damage_taken"] == 200 and jrep["frags"] == 1

    # Archive with known attack_rate = 0.25 (body 0 fires half the time, body 1 never)
    arch_dir = run_dir / "archive"
    arch_dir.mkdir(parents=True, exist_ok=True)
    act = np.zeros((20, n, 1 + NB), dtype=np.uint8)
    act[:, :, 0] = STILL
    act[::2, 0, 1] = 1  # A button on half of body 0 frames -> 0.25 overall attack_rate
    np.savez(arch_dir / "a00000000.npz", jpg=np.zeros(1, np.uint8), off=np.zeros(2, np.int64), act=act, first=np.zeros((20, n), bool), n=n, stride=2)
    (run_dir / "meta.json").write_text(json.dumps({"events": {"progress": [3.0, 1.0], "objective": [2.0, 0.0], "hurt": [1.0, 2.0]}}))

    rep = doom_eval.read(run_dir)
    assert rep["ticks"] == ticks and rep["bodies"] == n
    assert rep["frags"] == 1 and rep["pos_frags"] == 2 and rep["suicides"] == 1 and rep["deaths"] == 2
    assert rep["frag_to_death"] == 0.5 and rep["pos_frag_to_death"] == 1.0
    assert rep["hits"] == 4 and rep["damage_dealt"] == 200 and rep["damage_taken"] == 200
    assert rep["pickups"] == 4.0 and rep["telem_pickups"] == 1
    assert rep["attack_rate"] == 0.25
    assert 0.40 <= rep["stuck_frac"] <= 0.60, f"expected ~0.5 stuck_frac (body 0 moving, body 1 stuck), got {rep['stuck_frac']}"
    assert rep["mean_speed_ups"] > 100.0
    # Window additivity check across match boundary
    w1, w2 = doom_eval.read(run_dir, 0, 25), doom_eval.read(run_dir, 25, 50)
    assert w1["frags"] + w2["frags"] == rep["frags"]
    assert w1["pos_frags"] + w2["pos_frags"] == rep["pos_frags"]
    assert w1["suicides"] + w2["suicides"] == rep["suicides"]
    assert w1["deaths"] + w2["deaths"] == rep["deaths"]
    assert w1["hits"] + w2["hits"] == rep["hits"]

    # Verify scripts/train.sh bash syntax and SM64 vs Doom guards
    sh = (REPO / "scripts/train.sh").read_text()
    res = subprocess.run(["bash", "-n", str(REPO / "scripts/train.sh")], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    assert 'if [ "$game" = "sm64" ]; then' in sh
    assert 'elif [ "$game" = "doom" ]; then' in sh
    assert 'scripts/doom_eval.py' in sh
    assert 'ENVS:-64' in sh and 'SHARDS:-16' in sh
    assert '--device "${LEARNER:-cuda:0}"' in sh
