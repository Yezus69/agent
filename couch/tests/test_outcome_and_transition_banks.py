"""Unit tests verifying strict causality (zero future peeking), reset handling, and schema contracts."""

import numpy as np
import torch

from couch.brain.goal_attainment import GoalAttainmentDetector, GoalSpatialNet
from couch.brain.goal_latch import LifeLatchedGoalTracker
from couch.brain.outcome_bank import OutcomeBank, center_normalize_grid, trimmed_spatial_depth_sim
from couch.brain.transition_bank import (
    NUM_CELLS,
    TransitionBank,
    TransitionVerifierNet,
    center_norm_fine,
    fine_spatial_depth_sim,
)


def test_outcome_bank_causal_zero_future_peeking_and_first_reset():
    g, m, d = 3, 2, 16
    bank = OutcomeBank(
        keys=["g_00", "g_01", "g_02"],
        proto_grid=torch.zeros(g, m, 12, d),
        proto_depth=torch.zeros(g, m, 12),
        proto_valid=torch.ones(g, m, dtype=torch.bool),
        thresholds=torch.tensor([0.6, 0.7, 0.8]),
        hold_frames=3,
    )
    rng = np.random.default_rng(0)
    scores = rng.uniform(0.0, 1.0, size=(20, 4, g)).astype(np.float32)
    fade = np.zeros((20, 4), dtype=bool)
    first = np.zeros((20, 4), dtype=bool)
    first[0] = True
    first[10, 1] = True

    hits_orig = bank.apply_causal_persistence(scores, fade, first)

    # Mutate all future frames after t=8 -> hits[:9] MUST be bit-identical!
    scores_mut = scores.copy()
    scores_mut[9:] = rng.uniform(0.0, 1.0, size=(11, 4, g)).astype(np.float32)
    fade_mut = fade.copy()
    fade_mut[9:] = True
    hits_mut = bank.apply_causal_persistence(scores_mut, fade_mut, first)
    assert np.array_equal(hits_orig[:9], hits_mut[:9]), "Future mutation leaked into hits[:9]!"

    # Episode boundary at t=10 for body 1 must reset persistence run (cannot hit at t=10 or t=11 with hold=3)
    scores_hi = np.ones((20, 4, g), dtype=np.float32)
    hits_hi = bank.apply_causal_persistence(scores_hi, fade, first)
    assert not hits_hi[10, 1].any()
    assert not hits_hi[11, 1].any()
    assert hits_hi[12, 1].all()


def test_joint_norm_emphasizes_distinctive_landmark_cells():
    # Create a uniform mean cell + 29 zero-residual grass cells + 1 strong landmark cell
    cell_mean = torch.zeros(NUM_CELLS, 8)
    g1 = torch.zeros(1, NUM_CELLS, 8)
    g2 = torch.zeros(1, NUM_CELLS, 8)
    # 29 grass cells have tiny identical offset (0.01, 0, ...)
    g1[:, :29, 0] = 0.01
    g2[:, :29, 0] = 0.01
    # 1 landmark cell is completely opposite (+1.0 vs -1.0)
    g1[:, 29, 1] = 1.0
    g2[:, 29, 1] = -1.0

    # Per-cell normalization lets the 29 tiny grass cells dominate (~+0.93)
    n1_cell = center_norm_fine(g1, cell_mean, joint_norm=False)
    n2_cell = center_norm_fine(g2, cell_mean, joint_norm=False)
    d_zero = torch.zeros(1, NUM_CELLS)
    sim_per_cell = float(fine_spatial_depth_sim(n1_cell, d_zero, n2_cell, d_zero, depth_w=0.0, joint_norm=False).item())

    # Joint-tensor normalization lets the strong landmark residual dominate (~-0.99)!
    n1_joint = center_norm_fine(g1, cell_mean, joint_norm=True)
    n2_joint = center_norm_fine(g2, cell_mean, joint_norm=True)
    sim_joint = float(fine_spatial_depth_sim(n1_joint, d_zero, n2_joint, d_zero, depth_w=0.0, joint_norm=True).item())

    assert sim_per_cell > 0.85
    assert sim_joint < -0.90


class _DummyFineEncoder:
    def __init__(self):
        self.device = torch.device("cpu")

    def encode_batch(self, frames: np.ndarray) -> dict[str, torch.Tensor]:
        b = len(frames)
        # Deterministic pixel-derived features with zero cross-frame coupling
        vals = torch.from_numpy(frames[:, :4, :4, :].mean(axis=(1, 2, 3)).astype(np.float32))
        grid = torch.zeros(b, NUM_CELLS, 8, dtype=torch.float16)
        grid[:, :, 0] = (vals / 255.0).unsqueeze(1).to(torch.float16)
        grid[:, :, 1] = (1.0 - vals / 255.0).unsqueeze(1).to(torch.float16)
        depth = torch.ones(b, NUM_CELLS, dtype=torch.float32) / np.sqrt(NUM_CELLS)
        fade = torch.zeros(b, dtype=torch.bool)
        occl = torch.zeros(b, dtype=torch.bool)
        return {"grid": grid, "cls": torch.zeros(b, 8), "depth": depth, "fade": fade, "occl": occl}


def test_transition_bank_score_rollout_strictly_causal():
    v, m, k, z_dim = 4, 2, 2, 6
    ver = TransitionVerifierNet(z_dim=z_dim, num_places=v, num_transitions=k)
    bank = TransitionBank(
        place_keys=[f"p_{i}" for i in range(v)],
        trans_keys=[f"tr_{i}" for i in range(k)],
        trans_pairs=[(0, 1), (2, 3)],
        proto_grid=torch.randn(v, m, NUM_CELLS, 8).to(torch.float16),
        proto_depth=torch.ones(v, m, NUM_CELLS) / np.sqrt(NUM_CELLS),
        proto_valid=torch.ones(v, m, dtype=torch.bool),
        place_taus=torch.full((v,), -1.0),
        cell_mean=torch.zeros(NUM_CELLS, 8),
        svd_basis=torch.randn(NUM_CELLS * 8 + NUM_CELLS, z_dim),
        verifier_state=ver.state_dict(),
        trans_taus=torch.full((k,), 0.2),
        max_self_sim=2.0,
        hold_frames=3,
        joint_norm=True,
    )
    rng = np.random.default_rng(7)
    rgb = rng.integers(30, 220, size=(16, 3, 16, 16, 3), dtype=np.uint8)
    first = np.zeros((16, 3), dtype=bool)
    first[0] = True
    enc = _DummyFineEncoder()

    r1 = bank.score_rollout(rgb, first, enc, anchor_tick=3)
    rgb_mut = rgb.copy()
    rgb_mut[9:] = rng.integers(30, 220, size=(7, 3, 16, 16, 3), dtype=np.uint8)
    r2 = bank.score_rollout(rgb_mut, first, enc, anchor_tick=3)

    assert np.array_equal(r1["trans_hits"][:9], r2["trans_hits"][:9])
    assert np.array_equal(r1["place_hits"][:9], r2["place_hits"][:9])
    assert np.allclose(r1["trans_probs"][:9], r2["trans_probs"][:9], atol=1e-6)
    # Never emits transition hits at or before anchor_tick
    assert not r1["trans_hits"][:4].any()


def test_goal_attainment_strictly_causal_and_prefix_consistent():
    m = 3
    net = GoalSpatialNet(num_goals=m, cell_dim=8)
    det = GoalAttainmentDetector(
        goal_keys=[f"goal_{i:02d}" for i in range(m)],
        cell_mean=torch.zeros(NUM_CELLS, 8),
        spatial_state=net.state_dict(),
        thresholds=torch.full((m,), 0.45),
        pre_max_prob=0.95,
        min_rise=0.0,
        max_anchor_cos=2.0,
        hold_frames=3,
    )
    rng = np.random.default_rng(13)
    rgb = rng.integers(30, 220, size=(16, 4, 16, 16, 3), dtype=np.uint8)
    first = np.zeros((16, 4), dtype=bool)
    first[0] = True
    enc = _DummyFineEncoder()

    r_full = det.score_rollout(rgb, first, enc, anchor_tick=3)
    rgb_mut = rgb.copy()
    rgb_mut[9:] = rng.integers(30, 220, size=(7, 4, 16, 16, 3), dtype=np.uint8)
    r_mut = det.score_rollout(rgb_mut, first, enc, anchor_tick=3)

    # Mutating frames t >= 9 must leave everything t <= 8 bit-identical
    assert np.array_equal(r_full["attain_hits"][:9], r_mut["attain_hits"][:9])
    assert np.array_equal(r_full["state_hits"][:9], r_mut["state_hits"][:9])
    assert np.array_equal(r_full["elig_anchor"], r_mut["elig_anchor"])
    assert np.allclose(r_full["probs"][:9], r_mut["probs"][:9], atol=1e-6)
    assert not r_full["attain_hits"][:4].any()

    # Exact 4-frame prefix (t=0..3) must give identical elig_anchor & state_hits as full 16-frame rollout!
    r_pre4 = det.score_rollout(rgb[:4], first[:4], enc, anchor_tick=3)
    assert np.array_equal(r_full["elig_anchor"], r_pre4["elig_anchor"])
    assert np.array_equal(r_full["state_hits"][:4], r_pre4["state_hits"])


def test_life_latched_tracker_online_offline_identical_and_no_repeat():
    m = 2
    net = GoalSpatialNet(num_goals=m, cell_dim=8)
    det = GoalAttainmentDetector(
        goal_keys=["goal_00", "goal_01"],
        cell_mean=torch.zeros(NUM_CELLS, 8),
        spatial_state=net.state_dict(),
        thresholds=torch.tensor([0.5, 0.5]),
        pre_max_prob=0.35,
        min_rise=0.25,
        max_anchor_cos=0.65,
        hold_frames=3,
    )
    enc = _DummyFineEncoder()

    # 1. Verify online step() vs batched score_sequence() bit-identical & zero future peeking
    rng = np.random.default_rng(99)
    rgb = rng.integers(30, 220, size=(20, 3, 16, 16, 3), dtype=np.uint8)
    first = np.zeros((20, 3), dtype=bool)
    first[0] = True
    t_off = LifeLatchedGoalTracker(det, enc, num_bodies=3, stride=2)
    res_off = t_off.score_sequence(rgb, first, decision_tick=4, batch_size=6)

    t_on = LifeLatchedGoalTracker(det, enc, num_bodies=3, stride=2)
    on_fresh = []
    elig_on = None
    prev_t = 0
    for si, t in enumerate(range(0, 20, 2)):
        f_step = first[0] if si == 0 else first[prev_t + 1 : t + 1].any(axis=0)
        prev_t = t
        o = t_on.step(rgb[t], f_step, batch_size=6, tick_step=2)
        on_fresh.append(o["fresh_latch"])
        if elig_on is None and t >= 4:
            elig_on = t_on.mark_decision()
    assert np.array_equal(np.stack(on_fresh, axis=0), res_off["fresh_events"])
    assert np.array_equal(elig_on, res_off["elig_decision"])
    assert np.array_equal(t_on.latched_life, res_off["latched_life"])
    assert np.array_equal(t_on.first_latch_tick, res_off["first_latch_tick"])
    assert np.array_equal(t_on.latch_run_ticks, res_off["latch_run_ticks"])
    assert np.array_equal(t_on.latch_run_open, res_off["latch_run_censored"])

    # 2. Verify exact latch + continuous run_len + right-censoring semantics directly via _apply_step:
    tr = LifeLatchedGoalTracker(det, enc, num_bodies=1, stride=1)  # uses frozen hold_frames=3
    q_start = torch.zeros(1, NUM_CELLS * 8); q_start[0, 0] = 1.0
    q_far = torch.zeros(1, NUM_CELLS * 8); q_far[0, 1] = 1.0  # orthogonal -> anc_cos=0.0 < 0.65
    bad_f = np.array([False])
    f_true = np.array([True])
    f_false = np.array([False])

    # t=0: power-on start (low prob)
    tr._apply_step(np.array([[0.05, 0.05]], dtype=np.float32), q_start, bad_f, f_true, dt=1)
    # t=1..2: 2 frames (< hold_frames=3) -> must NOT latch!
    for _ in range(2):
        o = tr._apply_step(np.array([[0.90, 0.05]], dtype=np.float32), q_far, bad_f, f_false, dt=1)
        assert not o["latched_life"][0, 0]
    # t=3: drop -> resets
    tr._apply_step(np.array([[0.05, 0.05]], dtype=np.float32), q_start, bad_f, f_false, dt=1)
    # t=4..9: 6 consecutive frames >= 0.5 -> latches ONCE at t=6 (run_ticks counts 1 at t=6, 4 by t=9, still open/censored!)
    fresh_cnt = 0
    for _ in range(6):
        o = tr._apply_step(np.array([[0.95, 0.05]], dtype=np.float32), q_far, bad_f, f_false, dt=1)
        fresh_cnt += int(o["fresh_latch"][0, 0])
    assert fresh_cnt == 1 and tr.latched_life[0, 0] and tr.first_latch_tick[0, 0] == 6
    assert tr.latch_run_ticks[0, 0] == 4 and tr.latch_run_open[0, 0]

    # Drop below tau -> run closes (censored becomes False, run_ticks stays 4!)
    tr._apply_step(np.array([[0.05, 0.05]], dtype=np.float32), q_start, bad_f, f_false, dt=1)
    assert tr.latch_run_ticks[0, 0] == 4 and (not tr.latch_run_open[0, 0])

    # Walk back & mark_decision -> must be ineligible AND crossing again must NEVER re-latch or change run_ticks!
    elig_after = tr.mark_decision()
    assert not elig_after[0, 0]
    for _ in range(8):
        o = tr._apply_step(np.array([[0.95, 0.05]], dtype=np.float32), q_far, bad_f, f_false, dt=1)
        assert not o["fresh_latch"][0, 0]
    assert tr.latch_run_ticks[0, 0] == 4

    # New life (first=True) -> resets cleanly!
    tr._apply_step(np.array([[0.05, 0.05]], dtype=np.float32), q_start, bad_f, f_true, dt=1)
    assert not tr.latched_life[0, 0] and tr.first_latch_tick[0, 0] == -1 and tr.latch_run_ticks[0, 0] == 0
