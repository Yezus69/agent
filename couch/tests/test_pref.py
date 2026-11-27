"""Unit & adversarial falsifier tests for `couch/agent/pref.py` and migrated `scripts/coach.py`.

Strict D028/D030 note: these tests verify deterministic plumbing, mathematical invariants,
H1/H6/H7 constraints, and injected-bug falsifiers (never synthetic toy learning claims;
real SM64 learning is judged strictly on recorded SM64 tapes & Astra preference data).
"""

import ast
import concurrent.futures
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import couch.agent.s2
import scripts.coach as coach
from couch.agent.one import GRID, K, NB, STILL, Net, Tape
from couch.agent.pref import (
    ActiveQuerySelector,
    PrefEnsemble,
    PrefStore,
    ReplayPriorityScorer,
    SelfOutcomePairs,
    eval_pref_metrics,
    fit_pref_ensemble,
    load_pref_ensemble,
    pref_ensemble_loss,
    pref_utility_delta,
    save_pref_ensemble,
)

REPO = Path(__file__).resolve().parents[2]


def test_pref_ensemble_shapes_goal_conditioning_and_bounded_utility():
    ens = PrefEnsemble(d=64, n_heads=5, hidden=32, goal_dim=16, dropout=0.2, score_cap=4.0, prior_scale=0.5)
    ens.eval()
    h = torch.randn(4, 12, 64)
    g = torch.randn(4, 12, 16)
    mean_s, std_s = ens(h, g=g)
    assert mean_s.shape == (4, 12) and std_s.shape == (4, 12)
    assert torch.isfinite(mean_s).all() and torch.isfinite(std_s).all()
    assert (mean_s.abs() <= 4.0 + 1e-5).all() and (std_s >= 0.0).all()

    # Goal-free forward also works cleanly when g=None
    mean_nog, std_nog = ens(h, g=None)
    assert mean_nog.shape == (4, 12) and (std_nog >= 0.0).all()

    # Bounded non-negative utility strictly in (0, 1) on valid ticks, 0.0 on masked ticks
    valid = torch.ones(4, 12, dtype=torch.bool)
    valid[:, -3:] = False
    u, u_std = ens.bounded_utility(h, valid_mask=valid, g=g)
    assert (u[valid] > 0.0).all() and (u[valid] < 1.0).all()
    assert (u[~valid] == 0.0).all()
    assert (u_std >= 0.0).all() and (u_std <= 0.5 + 1e-5).all()

    # Recency-weighted clip pooling emphasizes outcome tail over cold-start prefix
    h_seq = torch.zeros(1, 20, 64)
    h_seq[:, :10] = -1.0
    h_seq[:, 10:] = 1.0
    with torch.no_grad():
        s_unif = ens.score_clip_states(h_seq, tail_decay=0.0)
        s_tail = ens.score_clip_states(h_seq, tail_decay=3.0)
        s_last = ens.head_scores(h_seq[:, -1])
    assert float((s_tail - s_last).abs().mean()) < float((s_unif - s_last).abs().mean())


def test_falsifier_masking_sign_flip_never_rewards_wall_stuck():
    """Falsifier for the old `pref_pay` sign-flip bug (`couch/agent/one.py:1656-1661`):
    When raw preference scores have negative mean (e.g. -1.15), old `where(mask, raw, 0.0)`
    paid `+0.5` for transitioning from valid play into a wall-stuck/paused state!
    Prove that:
      (a) the injected buggy formula DOES produce a positive reward for getting wall-stuck, AND
      (b) `bounded_utility` + `pref_utility_delta` NEVER rewards getting wall-stuck or wall-bouncing!"""
    raw_scores = torch.full((2, 10), -1.8, dtype=torch.float32)  # negative raw scores like leg2 (-1.15)
    valid = torch.ones((2, 10), dtype=torch.bool)
    valid[:, 4:7] = False  # ticks 4, 5, 6 are wall-stuck / paused
    same_life = torch.ones((2, 9), dtype=torch.bool)

    # (a) Inject the exact old bug and confirm the test catches it!
    buggy_pot = torch.where(valid, raw_scores.clamp(-3.0, 3.0), torch.zeros_like(raw_scores))
    buggy_delta = (buggy_pot[:, 1:] - buggy_pot[:, :-1]).clamp(-0.5, 0.5)
    assert float(buggy_delta[:, 3].mean()) == pytest.approx(0.5), "Injected sign-flip bug must pay +0.5 on wall entry"

    # (b) Fixed bounded non-negative utility + endpoint-masked delta
    u = torch.sigmoid(raw_scores)  # strictly positive in (0, 1)
    assert (u > 0.0).all()
    # Level utility: wall-stuck (0.0) is strictly WORSE than valid play (> 0.0)
    u_level = torch.where(valid, u, torch.zeros_like(u))
    assert (u_level[:, 4] < u_level[:, 3]).all()
    # Transition delta: BOTH entering wall-stuck (t=3->4) AND leaving wall-stuck (t=6->7) yield 0.0 (never positive!)
    fixed_delta = pref_utility_delta(u, valid, same_life)
    assert (fixed_delta[:, 3] == 0.0).all(), "Entering wall-stuck must NEVER yield positive reward"
    assert (fixed_delta[:, 6] == 0.0).all(), "Wall-bouncing back to valid must NEVER be farmable"
    assert (fixed_delta[:, 4] == 0.0).all() and (fixed_delta[:, 5] == 0.0).all()

    # Genuine utility improvement on consecutive valid ticks DOES pay positive delta
    u_rise = u.clone()
    u_rise[:, 2] = 0.85
    u_rise[:, 1] = 0.25
    d_rise = pref_utility_delta(u_rise, valid, same_life)
    assert float(d_rise[:, 1].mean()) == pytest.approx(0.5)  # clipped at 0.5
    assert float(d_rise[:, 2].mean()) < 0.0  # drop back from 0.85 to sigmoid(-1.8) pays negative


def test_falsifier_label_flip_drops_held_out_accuracy_on_real_or_structured_features():
    """Adversarial falsifier: fitting `PrefEnsemble` on separable clip pairs achieves high held-out accuracy;
    flipping training labels MUST drop held-out accuracy sharply below 0.5 (proving no label leakage or trivial constant)."""
    torch.manual_seed(0)
    rng = np.random.default_rng(42)
    N, T, D = 60, 10, 32
    w_true = torch.randn(D)
    w_true = w_true / w_true.norm()

    ha, hb, ys = [], [], []
    for _ in range(N):
        xa = torch.randn(T, D) * 0.5 + 0.6 * w_true * rng.choice([-1.0, 1.0])
        xb = torch.randn(T, D) * 0.5 + 0.6 * w_true * rng.choice([-1.0, 1.0])
        diff = float((xa.mean(0) - xb.mean(0)) @ w_true)
        if abs(diff) < 0.2:
            xa = xa + 0.8 * w_true
            diff = float((xa.mean(0) - xb.mean(0)) @ w_true)
        ha.append(xa)
        hb.append(xb)
        ys.append(2.0 if diff > 0 else -2.0)

    act = [torch.ones(T, dtype=torch.bool) for _ in range(N)]
    tr, va = slice(0, 40), slice(40, N)
    keys_tr = [f"p{i}" for i in range(40)]

    ens_ok, _ = fit_pref_ensemble(ha[tr], act[tr], hb[tr], act[tr], ys[tr], keys=keys_tr, d=D, hidden=16, steps=150, seed=7)
    with torch.no_grad():
        ra_va = ens_ok.score_clip_states(torch.stack(ha[va]), torch.stack(act[va]))
        rb_va = ens_ok.score_clip_states(torch.stack(hb[va]), torch.stack(act[va]))
    m_ok = eval_pref_metrics(ra_va, rb_va, ys[va], temp=float(ens_ok.temperature.detach()))

    # Injected bug: flip all training labels
    ys_flip = [-v for v in ys[tr]]
    ens_flip, _ = fit_pref_ensemble(ha[tr], act[tr], hb[tr], act[tr], ys_flip, keys=keys_tr, d=D, hidden=16, steps=150, seed=7)
    with torch.no_grad():
        ra_vf = ens_flip.score_clip_states(torch.stack(ha[va]), torch.stack(act[va]))
        rb_vf = ens_flip.score_clip_states(torch.stack(hb[va]), torch.stack(act[va]))
    m_flip = eval_pref_metrics(ra_vf, rb_vf, ys[va], temp=float(ens_flip.temperature.detach()))

    assert m_ok["acc"] >= 0.85, f"Expected strong held-out separation, got {m_ok}"
    assert m_flip["acc"] <= 0.25, f"Flipped training labels must invert held-out predictions, got {m_flip}"
    assert m_ok["acc"] - m_flip["acc"] >= 0.65


def test_active_query_selector_ranks_disagreement_and_stops_when_confident():
    """ActiveQuerySelector selects highest std(p_k) pairs and naturally drops to 0 queries once heads agree (H7)."""
    ens = PrefEnsemble(d=16, n_heads=5, hidden=8)
    # 6 clips: clips 0 & 1 have massive inter-head disagreement; clips 2..5 have near-zero disagreement
    clip_scores = torch.tensor([
        [3.0, -3.0, 2.5, -2.5, 0.0],   # high disagreement
        [-2.5, 2.5, -3.0, 3.0, 0.0],   # high opposite disagreement -> huge std(p_k) with clip 0
        [1.0, 1.01, 0.99, 1.0, 1.0],   # unanimous
        [-1.0, -1.01, -0.99, -1.0, -1.0],
        [0.5, 0.51, 0.49, 0.5, 0.5],
        [-0.5, -0.49, -0.51, -0.5, -0.5],
    ], dtype=torch.float32)

    sel = ActiveQuerySelector(ens, min_disagree=0.05, max_uses_per_clip=1)
    picked, summary = sel.rank_pairs(clip_scores, n_select=3, rng=np.random.default_rng(0))
    assert len(picked) >= 1
    top_pair = {picked[0][0], picked[0][1]}
    assert top_pair == {0, 1}, f"Top active pair must be the maximally disagreeing pair {{0, 1}}, got {top_pair}"
    assert picked[0][2]["std_p"] > 0.35

    # When ALL clips have unanimous head agreement -> selector returns 0 pairs (H7 automatic call decay!)
    agree_scores = torch.tensor([
        [2.0, 2.01, 1.99, 2.0, 2.0],
        [-2.0, -1.99, -2.01, -2.0, -2.0],
        [0.5, 0.51, 0.49, 0.5, 0.5],
        [-0.5, -0.51, -0.49, -0.5, -0.5],
    ], dtype=torch.float32)
    picked_done, sum_done = sel.rank_pairs(agree_scores, n_select=3, rng=np.random.default_rng(0))
    assert len(picked_done) == 0 and sum_done["above_threshold"] == 0


def test_self_outcome_pair_generator_is_h1_clean_and_separates_outcomes(tmp_path):
    """SelfOutcomePairs constructs strictly separated pairs from own Tape channels only (no telemetry, H1/H6)."""
    tp = Tape(tmp_path / "tape-x", n=5, cap=400, create=True)
    T = 300
    rng = np.random.default_rng(123)
    tp.lit[:T] = True
    tp.first[:T] = False
    tp.first[0] = True
    tp.cut[:T] = False
    tp.ev[:T] = 0
    tp.went[:T] = 0
    tp.pad[:T] = 0
    tp.pad[:T, :, 0] = STILL

    # Body 0: passive zero-progress motion (safe hub / moat swimming — MUST NOT be a winner!)
    for t in range(T):
        tp.tok[t, 0] = np.clip(rng.normal(loc=40.0 * np.sin(t / 5.0), scale=25.0, size=(*GRID, K)), -120, 120).astype(np.int8)
    tp.pad[:T, 0, 0] = 0  # running

    # Body 1: wall-stuck (pushing stick continuously while frame tokens stay nearly identical)
    base_wall = rng.integers(-60, 60, size=(*GRID, K), dtype=np.int8)
    tp.tok[:T, 1] = base_wall[None]
    tp.pad[:T, 1, 0] = 0  # pushing stick != STILL -> triggers sustained blockage

    # Body 2: hurt + death
    tp.tok[:T, 2] = tp.tok[:T, 0]
    tp.ev[120, 2, 2] = 1.0  # hurt
    tp.cut[220, 2] = True   # death

    # Body 3: objective rise (star / frag / boss kill)
    tp.tok[:T, 3] = tp.tok[:T, 0]
    tp.ev[140, 3, 0] = 1.0  # objective

    # Body 4: genuine clean progress (went > 0 or prog > 0)
    tp.tok[:T, 4] = tp.tok[:T, 0]
    tp.went[80:260, 4] = 0.05

    tp.head[:] = T

    gen = SelfOutcomePairs(span=40, stride=20, seed=0)
    pairs, stats = gen.generate_pairs([tp], n_pairs=60, max_per_tape=200)
    assert len(pairs) > 0
    assert stats["buckets"]["objective"] > 0
    assert stats["buckets"]["clean_prog"] > 0
    assert stats["buckets"]["passive"] > 0
    assert stats["buckets"]["death"] > 0
    assert stats["buckets"]["hurt"] > 0
    assert stats["buckets"]["stuck"] > 0
    assert stats["pair_types"].get("prog_vs_passive", 0) > 0
    # Verify balanced signs (roughly half positive, half negative due to A/B randomization)
    ys = np.array([p["y"] for p in pairs])
    assert (ys > 0).any() and (ys < 0).any()
    assert all(p["tok_a"].shape == (41, *GRID, K) and p["pad_a"].shape == (41, 1 + NB) for p in pairs)


def test_falsifier_passive_zero_progress_hub_never_wins_self_outcome_pairs(tmp_path):
    """Falsifier (Fix #1): a passive zero-progress safe-hub window (obj=0, prog=0, went=0, hurt=0, death=0, moving=True)
    MUST NEVER be generated as a winner over an active/risky hurt/death/stuck window!"""
    tp = Tape(tmp_path / "tape-hub", n=3, cap=400, create=True)
    T = 260
    rng = np.random.default_rng(77)
    tp.lit[:T] = True
    tp.first[:T] = False
    tp.first[0] = True
    tp.cut[:T] = False
    tp.ev[:T] = 0
    tp.went[:T] = 0
    tp.pad[:T] = 0
    tp.pad[:T, :, 0] = 0  # moving

    # Body 0: passive safe hub (moving, 0 hurts, 0 deaths, 0 progress, 0 went, 0 objective — like Peach's Castle moat)
    for t in range(T):
        tp.tok[t, 0] = np.clip(rng.normal(loc=45.0 * np.sin(t / 4.0), scale=25.0, size=(*GRID, K)), -120, 120).astype(np.int8)
    # Body 1: active risky window taking hurt & dying
    tp.tok[:T, 1] = tp.tok[:T, 0]
    tp.ev[90, 1, 2] = 1.0
    tp.cut[180, 1] = True
    # Body 2: wall-stuck
    tp.tok[:T, 2] = rng.integers(-50, 50, size=(*GRID, K), dtype=np.int8)[None]
    tp.head[:] = T

    gen = SelfOutcomePairs(span=40, stride=20, seed=3)
    pairs, stats = gen.generate_pairs([tp], n_pairs=40, max_per_tape=200)
    assert stats["buckets"]["passive"] > 0 and stats["buckets"]["death"] > 0 and stats["buckets"]["hurt"] > 0
    assert stats["buckets"]["objective"] == 0 and stats["buckets"]["clean_prog"] == 0
    assert len(pairs) == 0, f"Passive zero-progress hub MUST NEVER generate winning pairs, got {stats}"

    # Now add genuine progress (ev[:, 1] > 0) on Body 0 in the second half -> ONLY those progress clips may win!
    tp.ev[160, 0, 1] = 1.0
    pairs2, stats2 = gen.generate_pairs([tp], n_pairs=40, max_per_tape=200)
    assert len(pairs2) > 0 and stats2["buckets"]["clean_prog"] > 0
    assert stats2["pair_types"].get("prog_vs_passive", 0) > 0
    assert all(p["source"].startswith(("self:obj_", "self:prog_")) for p in pairs2)


def test_replay_priority_scorer_scale_invariant_and_ladder_free():
    """ReplayPriorityScorer combines |TD-error| and epistemic variance scale-invariantly with zero ladder input."""
    scorer = ReplayPriorityScorer(w_td=0.5, w_ep=0.5, alpha=0.7, beta=0.4)
    td = np.array([0.01, 0.02, 0.01, 2.50, 0.01, 0.02], dtype=np.float32)
    ep = np.array([0.01, 0.01, 0.45, 0.01, 0.01, 0.40], dtype=np.float32)
    p1, w1, _ = scorer.score_windows(td, pref_std=ep, update_stats=False)
    assert np.isclose(p1.sum(), 1.0) and (p1 > 0).all() and (w1 > 0).all() and np.isclose(w1.max(), 1.0)
    # High-TD window (3) and high-epistemic windows (2, 5) must strictly outrank boring windows (0, 1, 4)
    assert p1[3] > p1[0] and p1[2] > p1[0] and p1[5] > p1[4]

    # Scale invariance: multiplying TD errors by 1000x gives the EXACT same sampling distribution!
    p_scaled, _, _ = scorer.score_windows(td * 1000.0, pref_std=ep, update_stats=False)
    assert np.allclose(p1, p_scaled, atol=1e-5)


def test_pref_ensemble_checkpoint_roundtrip(tmp_path):
    ens = PrefEnsemble(d=48, n_heads=5, hidden=24, goal_dim=8, score_cap=3.5, prior_scale=0.4)
    h = torch.randn(3, 48)
    g = torch.randn(3, 8)
    ens.eval()
    m0, s0 = ens(h, g=g)
    ck = tmp_path / "pref_ens.pt"
    save_pref_ensemble(ens, ck, meta={"pairs": 64})
    ens2, meta = load_pref_ensemble(ck, device="cpu")
    m1, s1 = ens2(h, g=g)
    assert meta["pairs"] == 64
    assert torch.allclose(m0, m1, atol=1e-6) and torch.allclose(s0, s1, atol=1e-6)


def test_zero_net_where_and_zero_telemetry_in_coach_and_pref():
    """H1 & Phase-2 regression gate:
    1. `scripts/coach.py` has ZERO references to `net.where`, `reader.where`, `where_loss`, or `where_at`.
    2. Neither `couch/agent/pref.py` nor `scripts/coach.py` imports or reads game telemetry (`telem`, `summit`)."""
    coach_src = (REPO / "scripts" / "coach.py").read_text()
    pref_src = (REPO / "couch" / "agent" / "pref.py").read_text()

    # Check AST attribute accesses for `.where` on any object in coach.py
    tree = ast.parse(coach_src)
    where_attrs = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute) and node.attr == "where" and not (isinstance(node.value, ast.Name) and node.value.id in ("np", "torch"))
    ]
    assert not where_attrs, f"scripts/coach.py still accesses `.where` at lines {where_attrs}!"
    assert "where_loss" not in coach_src and "where_at" not in coach_src

    # Check ZERO telemetry leakage in pref.py and coach.py
    for name, src in (("couch/agent/pref.py", pref_src), ("scripts/coach.py", coach_src)):
        low = src.lower()
        for bad in ("telem.npy", "telem/t", "from scripts import summit", "import summit"):
            assert bad not in low, f"H1 violation: found {bad!r} in {name}"


def test_coach_snap_and_prefs_work_without_net_where_and_dry_run_makes_zero_llm_calls(tmp_path, monkeypatch):
    """Verify migrated `coach.snap` and upgraded `coach.prefs --dry 1` run cleanly using `Reader` (no `net.where`)
    and `--dry 1` never invokes `S2`."""
    run, store, prefs_dir = tmp_path / "leg", tmp_path / "places", tmp_path / "prefs"
    (run / "A0").mkdir(parents=True)
    store.mkdir()
    goal = {"star": "the star", "held": [], "know": {"places": [{"name": n, "looks": "", "do": ""} for n in ("lawn", "bridge", "hill", "top")], "not_the_way": [], "last_step": ""}}
    (store / "goal.json").write_text(json.dumps(goal))
    rng = np.random.default_rng(7)
    for k in (1, 2, 3, 4):
        np.savez(store / f"p{k}.npz", tok=rng.integers(-80, 80, (4, *GRID, K), dtype=np.int8), at=np.int16(k), goal=goal["star"], ladder=coach.names_of(goal), place="p", run="r", actor="A0", body=0, t=10, kind="film")

    tp = Tape(run / "pool" / "A0-x", n=2, cap=400, create=True)
    T = 300
    tp.tok[:T] = rng.integers(-90, 90, (T, 2, *GRID, K), dtype=np.int8)
    tp.lit[:T], tp.cut[:T], tp.first[:T] = True, False, False
    tp.first[0] = True
    tp.rung[:T, 0] = 2
    tp.rung[:T, 1] = 4
    tp.top[:T, 1] = 4
    tp.head[:] = T

    # Save a checkpoint whose state_dict has ZERO `where.*` keys to prove coach.py works after net.where deletion!
    net = Net("S", ctx=32)
    state_no_where = {k: v for k, v in net.state_dict().items() if not k.startswith("where.")}
    torch.save({"net": state_no_where, "cfg": net.cfg, "updates": 1}, run / "pool" / "policy.pt")

    monkeypatch.setattr(coach, "archive", lambda actor: {0: ("f", 2, 20, 15)})
    monkeypatch.setattr(coach, "frames", lambda shots, body, ticks: [np.zeros((240, 320, 3), np.uint8)] * len(ticks))

    # 1. snap runs cleanly via kNN Reader without loading net.where
    a_snap = SimpleNamespace(run=str(run), store=str(store), device="cpu", seed=0, net="", every=20, screen=0, after=20, closes=0, edge=0.9, front_for=60, windows=0, mass=2, n=6, far=1, unsure=1, frontier=0)
    top = coach.snap(a_snap)
    assert top >= 2 and len(list((store / "pending").glob("*.npz"))) > 0

    # 2. prefs --dry 1 runs active PrefEnsemble selection and NEVER calls S2
    def _boom(**kw):
        raise AssertionError("S2 must never be called during --dry 1!")

    monkeypatch.setattr(couch.agent.s2, "S2", _boom)
    prev_dir = tmp_path / "preview"
    a_prefs = SimpleNamespace(
        run=str(run), store=str(store), prefs_dir=str(prefs_dir), game="sm64", device="cpu", seed=0,
        n=4, active=1, pref_ckpt="", min_disagree=0.0, include_front=0, frontier_min_place=0,
        max_calls=2, dry=1, preview_dir=str(prev_dir), ckpt="", net="", windows=0, model="m", effort="low", max_weekly=96,
    )
    coach.prefs(a_prefs)
    assert list(prev_dir.glob("pair_*.jpg")) and not prefs_dir.exists()

    # 3. prefs live (with mocked S2) saves cleanly via locked() + atomic save()
    asked = []

    class MockS2:
        def __init__(self, **kw):
            self.tokens = 1234

        def ask(self, text, imgs, schema=None, key="", **kw):
            asked.append({"key": key, "imgs": len(imgs)})
            f = concurrent.futures.Future()
            f.set_result({"pairs": [{"pair": i + 1, "winner": "A" if i % 2 == 0 else "B", "strength": 2, "why": "clean"} for i in range(len(imgs))]})
            return f

        def meter(self):
            return 3

        def close(self):
            pass

    monkeypatch.setattr(couch.agent.s2, "S2", MockS2)
    a_live = SimpleNamespace(**(vars(a_prefs) | {"dry": 0, "n": 2}))
    coach.prefs(a_live)
    assert len(asked) == 1 and len(list(prefs_dir.glob("pref-*.npz"))) == 2
    assert (prefs_dir / ".lock").exists() and (prefs_dir / "prefs.jsonl").exists()

    # 4. prefs --active 1 directly loads attached One-v6 `net.pref_ens` when present in checkpoint
    net_v6 = Net("S", ctx=32, pref_ens=True)
    torch.save({"net": net_v6.state_dict(), "cfg": net_v6.cfg, "updates": 2}, run / "pool" / "policy.pt")
    monkeypatch.setattr(couch.agent.s2, "S2", _boom)
    prev_dir2 = tmp_path / "preview_v6"
    a_v6 = SimpleNamespace(**(vars(a_prefs) | {"dry": 1, "preview_dir": str(prev_dir2)}))
    import io, contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        coach.prefs(a_v6)
    out_meta = json.loads(buf.getvalue())
    assert out_meta["active"]["ens_source"] == "net.pref_ens" and out_meta["active"]["mode"] == "active_epistemic"
