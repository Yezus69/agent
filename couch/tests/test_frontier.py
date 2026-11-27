"""Unit tests and adversarial falsifiers for `couch/agent/frontier.py`.

Strictly compliant with Charter H1-H7 and D028/D030:
- Tests H1/H2/H6 static zero-telemetry & zero-ladder AST audit,
- Tests H7 strict `frozen=True` refusal (zero external archive at frozen exam time),
- Tests exact mathematical scale-invariance of adaptive quantile radius `r_novel`,
- Tests camera-turn/cluster deduplication and frontier-preserving eviction under capacity,
- Tests H4-clean Go-Explore goal selection, arrival -> explore_mode handoff, timeout,
  and natural-death recovery (zero savestates),
- Tests serialization roundtrip and H6 dynamic game configurations.
- Zero synthetic/toy learning claims (real-tape discovery gates run on real SM64 & ViZDoom tapes).
"""

from __future__ import annotations

import ast
import inspect

import numpy as np
import pytest
import torch

from couch.agent import frontier as fr
from couch.agent.frontier import FrontierBodyState, FrontierConfig, FrontierMemory
from couch.agent.quasimetric import QuasimetricModule, QuasimetricReachability


def test_h1_h2_h6_zero_telemetry_and_no_ladder_static_audit():
    """H1/H4/H6 compliance: AST audit verifying frontier.py contains ZERO telemetry,
    placement, SM64-specific, or 1D place ladder tokens in code."""
    tree = ast.parse(inspect.getsource(fr))
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                node.body[0].value.value = ""

    forbidden = (
        "telem", "cam_yaw", "level_id", "game_variables", "is_player_dead",
        "SETPOS", "WARP", "foes", "king", "moat", "castle", "bob_omb", "rung", "ladder",
    )
    identifiers: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            identifiers.append(node.id)
        elif isinstance(node, ast.Attribute):
            identifiers.append(node.attr)
        elif isinstance(node, ast.Import):
            identifiers.extend(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                identifiers.append(node.module)
            identifiers.extend(a.name for a in node.names)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            identifiers.append(node.value)
    joined = "\n".join(identifiers).lower()
    for token in forbidden:
        assert token.lower() not in joined, f"H1/H4/H6 violation: forbidden token `{token}` found in frontier.py!"


def test_h7_frontier_memory_strictly_refuses_frozen_mode():
    """H7 compliance: FrontierMemory is strictly training-only and must refuse frozen=True."""
    reach = QuasimetricReachability(d_in=32, d_hid=32, n_components=8, dim_per_component=4)
    with pytest.raises(RuntimeError, match="frozen=True"):
        FrontierMemory(reach, frozen=True)

    fm = FrontierMemory(reach, cfg=FrontierConfig(k_max=16), device="cpu")
    z = torch.randn(4, 3, 32)
    with pytest.raises(RuntimeError, match="frozen=True"):
        fm.observe(z, frozen=True)

    fm.observe(z)
    with pytest.raises(RuntimeError, match="frozen=True"):
        fm.select_goals(z, frozen=True)

    st = FrontierBodyState.zeros(4, 3, 32, device="cpu")
    with pytest.raises(RuntimeError, match="frozen=True"):
        fm.step_bodies(st, z, np.ones(4, dtype=np.bool_), frozen=True)


def test_scale_invariance_adaptive_quantile_radius():
    """Scale invariance (H6): scaling embeddings by any factor c > 0 must scale r_novel & r_reach
    by exactly c and produce identical admission, merge, and replacement decisions."""
    torch.manual_seed(11)
    reach = QuasimetricReachability(d_in=32, d_hid=32, n_components=8, dim_per_component=4)
    cfg = FrontierConfig(k_max=24, min_nodes_for_quantile=8)
    fm_base = FrontierMemory(reach, cfg=cfg, device="cpu")
    fm_scaled = FrontierMemory(reach, cfg=cfg, device="cpu")

    # 3 distinct batches of embeddings
    batches = [torch.randn(32, 3, 32) for _ in range(4)]
    scale = 10.0
    for b in batches:
        i1 = fm_base.observe(b)
        i2 = fm_scaled.observe(b * scale)
        assert i1["inserted"] == i2["inserted"]
        assert i1["replaced"] == i2["replaced"]
        assert i1["merged"] == i2["merged"]
        assert np.array_equal(i1["assigned"], i2["assigned"])

    assert fm_base.size == fm_scaled.size
    assert abs(fm_scaled.r_novel / max(fm_base.r_novel, 1e-8) - scale) < 1e-4
    assert abs(fm_scaled.r_reach / max(fm_base.r_reach, 1e-8) - scale) < 1e-4


def test_deduplication_and_frontier_preserving_eviction():
    """Verify:
    1. Near-duplicate states (e.g. camera turns at same spot) merge into existing nodes rather than
       wasting slots, incrementing N(m) cleanly.
    2. When full (K_max), arriving novel high-priority frontier states evict dense redundant
       low-priority cluster nodes while protecting isolated rare/objective-near frontier nodes.
    """
    torch.manual_seed(12)
    reach = QuasimetricReachability(d_in=32, d_hid=32, n_components=8, dim_per_component=4)
    cfg = FrontierConfig(k_max=12, min_nodes_for_quantile=6, novel_quantile=0.25, stream_floor_quantile=0.12)
    fm = FrontierMemory(reach, cfg=cfg, device="cpu")

    # 12 well-separated base clusters; cluster 0 gets 40 near-identical duplicates (tiny noise 1e-3)
    centers = torch.randn(12, 3, 32) * 4.0
    dups = centers[0:1] + torch.randn(40, 3, 32) * 1e-3
    stream = torch.cat([centers, dups], dim=0)
    info = fm.observe(stream)
    assert fm.size <= 12
    assert info["merged"] >= 35, f"Expected near-duplicates to merge cleanly, got merged={info['merged']}"
    assert float(fm.visits[:fm.size].max().item()) >= 35.0, "Cluster 0 visit count must accumulate merged duplicates"

    # Now fill archive with a dense sub-cluster of 6 low-value nodes + 2 isolated high-value frontier nodes
    fm2 = FrontierMemory(reach, cfg=FrontierConfig(k_max=8, min_nodes_for_quantile=4), device="cpu")
    dense_base = torch.stack([torch.randn(3, 32) * (1.2 + 0.4 * k) for k in range(6)], dim=0)
    # Seed the 6 dense nodes one by one with a tight duplicate reference so all 6 enter the archive
    tiny_ref = torch.cat([dense_base[:1], dense_base[:1] + 0.05], dim=0)
    fm2.observe(tiny_ref.repeat(2, 1, 1), utility=torch.zeros(4), uncertainty=torch.zeros(4), obj_event=torch.zeros(4))
    fm2.observe(dense_base[1:], utility=torch.full((5,), 0.1), uncertainty=torch.full((5,), 0.1), obj_event=torch.zeros(5))
    assert fm2.size == 6
    isolated_a = torch.full((1, 3, 32), 14.0)
    isolated_b = torch.full((1, 3, 32), -14.0)
    # Re-visit dense nodes heavily so they become low-priority redundant cluster nodes
    for _ in range(15):
        fm2.observe(dense_base, utility=torch.zeros(6), uncertainty=torch.zeros(6), obj_event=torch.zeros(6))
    fm2.observe(isolated_a, utility=torch.tensor([0.95]), uncertainty=torch.tensor([0.95]), obj_event=torch.tensor([1.0]))
    fm2.observe(isolated_b, utility=torch.tensor([0.95]), uncertainty=torch.tensor([0.95]), obj_event=torch.tensor([1.0]))
    assert fm2.size == 8

    # Insert 2 brand-new isolated frontier states -> MUST evict dense redundant nodes, NOT isolated_a / isolated_b!
    new_frontier = torch.randn(2, 3, 32) * 16.0
    fm2.observe(new_frontier, utility=torch.tensor([0.9, 0.9]), uncertainty=torch.tensor([0.9, 0.9]), obj_event=torch.tensor([1.0, 1.0]))
    assert fm2.size == 8
    assert fm2.total_replaced >= 2

    d_iso_a = fm2._sym_pairwise(isolated_a, fm2.z[:fm2.size]).min().item()
    d_iso_b = fm2._sym_pairwise(isolated_b, fm2.z[:fm2.size]).min().item()
    assert d_iso_a < 1e-4, f"Isolated frontier node A was wrongly evicted! min dist={d_iso_a}"
    assert d_iso_b < 1e-4, f"Isolated frontier node B was wrongly evicted! min dist={d_iso_b}"


def test_h4_goexplore_goal_selection_arrival_explore_handoff_timeout_and_death():
    """Verify complete H4-clean Go-Explore without savestates lifecycle:
    - Autonomous goal selection with fleet diversity & intermediate reachability,
    - Arrival (`d < r_reach`) logs success & transitions into `explore_mode=True` for `t_explore` ticks,
    - Expiry of `explore_mode` cleanly returns to `GOAL_REACHING` with a new goal,
    - Timeout (`t_goal`) logs unreached attempt & re-selects a fresh goal,
    - Natural death (`died=True, first=False`) exits `explore_mode` and re-assigns a goal naturally.
    """
    torch.manual_seed(13)
    reach = QuasimetricReachability(d_in=32, d_hid=32, n_components=8, dim_per_component=4)
    cfg = FrontierConfig(k_max=32, min_nodes_for_quantile=8, t_goal=5, t_explore=3)
    fm = FrontierMemory(reach, cfg=cfg, device="cpu")
    fm.observe(torch.randn(32, 3, 32) * 3.0, utility=torch.rand(32), uncertainty=torch.rand(32))
    assert fm.size >= 16

    N = 6
    rng = np.random.default_rng(77)
    st = FrontierBodyState.zeros(N, 3, 32, device="cpu")
    z_spawn = torch.randn(N, 3, 32) * 3.0
    sc_now = torch.zeros(N, 8)

    # Tick 0: first=True assigns diverse reachable frontier goals
    st, info0 = fm.step_bodies(st, z_spawn, np.ones(N, dtype=np.bool_), sc_now=sc_now, rng=rng)
    assert info0["active_goal_mask"].all()
    assert not info0["explore_mode"].any()
    assert len(np.unique(st.goal_idx)) >= 2, "Expected fleet diversification across frontier nodes"

    # Body 0 walks to its exact goal_z -> triggers arrival & explore_mode handoff!
    g0_idx = int(st.goal_idx[0])
    z_step1 = z_spawn.clone()
    z_step1[0] = st.goal_z[0]
    # Keep Body 1 far away so it will eventually time out
    z_step1[1] = -st.goal_z[1] * 4.0
    g1_idx = int(st.goal_idx[1])

    st, info1 = fm.step_bodies(st, z_step1, np.zeros(N, dtype=np.bool_), sc_now=sc_now, rng=rng)
    assert bool(info1["arrived"][0]) is True
    assert bool(info1["explore_mode"][0]) is True
    assert bool(info1["active_goal_mask"][0]) is False
    assert float(fm.reach_successes[g0_idx].item()) == 1.0
    assert float(fm.reach_attempts[g0_idx].item()) == 1.0

    # Body 0 stays in explore_mode for t_explore=3 ticks, then returns to goal-reaching
    for _ in range(cfg.t_explore - 1):
        st, info_e = fm.step_bodies(st, z_step1, np.zeros(N, dtype=np.bool_), sc_now=sc_now, rng=rng)
        assert bool(info_e["explore_mode"][0]) is True
    st, info_after = fm.step_bodies(st, z_step1, np.zeros(N, dtype=np.bool_), sc_now=sc_now, rng=rng)
    assert bool(info_after["explore_mode"][0]) is False
    assert bool(info_after["active_goal_mask"][0]) is True

    # Body 1 hits timeout after t_goal=5 ticks -> logs failed attempt and gets fresh goal
    st, info_to = fm.step_bodies(st, z_step1, np.zeros(N, dtype=np.bool_), sc_now=sc_now, rng=rng)
    assert bool(info_to["timed_out"][1]) is True
    assert float(fm.reach_attempts[g1_idx].item()) >= 1.0
    assert float(fm.reach_successes[g1_idx].item()) == 0.0
    assert bool(info_to["active_goal_mask"][1]) is True

    # Natural death on body 2 while exploring -> exits explore_mode and resumes goal-reaching from respawn!
    st.explore_mode[2] = True
    st.explore_steps[2] = 2
    st.has_goal[2] = False
    died = np.zeros(N, dtype=np.bool_)
    died[2] = True
    st, info_d = fm.step_bodies(st, z_spawn, np.zeros(N, dtype=np.bool_), died=died, sc_now=sc_now, rng=rng)
    assert bool(info_d["explore_mode"][2]) is False
    assert bool(info_d["active_goal_mask"][2]) is True


@pytest.mark.parametrize(
    "n_buttons,n_sc,n_comp,d_comp",
    [
        (9, 8, 64, 4),   # SM64
        (8, 8, 64, 4),   # ViZDoom
        (5, 4, 16, 4),   # Arbitrary game (H6)
    ],
)
def test_h6_frontier_cross_game_and_state_dict_roundtrip(n_buttons, n_sc, n_comp, d_comp):
    """Verify FrontierMemory works with QuasimetricModule across dynamic game configs & roundtrips state."""
    torch.manual_seed(14)
    mod = QuasimetricModule(
        d_model=64, d_mem=32, stick_n=41, n_buttons=n_buttons, n_sc=n_sc,
        n_components=n_comp, dim_per_component=d_comp,
    )
    fm = FrontierMemory(mod, cfg=FrontierConfig(k_max=16, min_nodes_for_quantile=6), n_sc=n_sc, device="cpu")
    u = mod.encode(torch.randn(20, 64))
    sc = torch.randn(20, n_sc)
    fm.observe(u, utility=torch.rand(20), uncertainty=torch.rand(20), obj_event=torch.rand(20), sc=sc)
    assert fm.size > 0

    sd = fm.state_dict()
    fm_loaded = FrontierMemory(mod, cfg=FrontierConfig(k_max=16, min_nodes_for_quantile=6), n_sc=n_sc, device="cpu")
    fm_loaded.load_state_dict(sd)
    assert fm_loaded.size == fm.size
    assert abs(fm_loaded.r_novel - fm.r_novel) < 1e-6
    assert torch.allclose(fm_loaded.z[:fm.size], fm.z[:fm.size])
    assert torch.allclose(fm_loaded.visits[:fm.size], fm.visits[:fm.size])
    assert torch.allclose(fm_loaded.d_sym_mat[:fm.size, :fm.size], fm.d_sym_mat[:fm.size, :fm.size])


def test_refresh_embeddings_eliminates_weight_drift_and_voronoi_discovery_handoff():
    """Regression falsifiers for Bug 2 (`FrontierMemory`):
    (a) Weight-drift staleness: perturbing `reach` weights after archive insertion breaks arrival
        even at the EXACT SAME hidden state `h_goal`; calling `refresh_embeddings(state)` re-encodes
        all stored `h`, updates `d_sym_mat`, `r_novel`, and active `state.goal_z`, restoring 0-drift
        arrival immediately (and roundtripping `h`/`h_valid` through `state_dict`).
    (b) Voronoi-basin arrival: when `r_reach <= d < 1.25 * r_novel`, body arrives iff `assigned == g_id`.
    (c) Immediate frontier-discovery exploration handoff: when archive is warm (`size >= min_nodes_for_quantile`)
        and a body discovers a novel high-merit state, `step_bodies(..., discovered=...)` immediately
        activates `explore_mode=True` for `t_explore` ticks."""
    torch.manual_seed(23)
    reach = QuasimetricReachability(d_in=32, d_hid=32, n_components=8, dim_per_component=4).eval()
    cfg = FrontierConfig(k_max=24, min_nodes_for_quantile=8, t_goal=20, t_explore=4)
    fm = FrontierMemory(reach, cfg=cfg, device="cpu")

    # Populate archive with stored hidden states `h_batch`
    h_pool = torch.randn(36, 32) * 3.0
    z_pool = reach.encode(h_pool)
    obs0 = fm.observe(z_pool, h_batch=h_pool, utility=torch.rand(36), uncertainty=torch.rand(36))
    assert fm.size >= 16 and bool(fm.h_valid[:fm.size].all().item())
    assert obs0["newly_inserted_or_replaced"].sum() == obs0["inserted"] + obs0["replaced"]

    # Assign goals to N=4 bodies
    N = 4
    rng = np.random.default_rng(99)
    st = FrontierBodyState.zeros(N, reach.n_scales, reach.d_q, device="cpu")
    h_now = torch.randn(N, 32) * 3.0
    st, _ = fm.step_bodies(st, reach.encode(h_now), np.ones(N, dtype=np.bool_), rng=rng)
    assert st.has_goal.all()
    g0 = int(st.goal_idx[0])
    h_goal0 = fm.h[g0].float().clone()

    # Simulate learner weight reload: substantially perturb reach projection weights!
    with torch.no_grad():
        reach.scale_proj.weight.add_(torch.randn_like(reach.scale_proj.weight) * 0.8)
        reach.scale_proj.bias.add_(torch.randn_like(reach.scale_proj.bias) * 0.8)

    # WITHOUT refresh_embeddings(): even the EXACT same hidden state `h_goal0` has large drift!
    z_exact_after = reach.encode(h_goal0.unsqueeze(0))
    d_stale = float(reach.distance(z_exact_after, st.goal_z[0:1]).item())
    assert d_stale > 1.0, f"Expected non-trivial weight drift before refresh, got {d_stale:.4f}"

    # WITH refresh_embeddings(st): 0-drift exact match & immediate arrival!
    ref_info = fm.refresh_embeddings(st)
    assert ref_info["refreshed"] == fm.size and ref_info["goals_updated"] == N
    assert ref_info["drift_p50"] > 0.5
    d_fresh = float(reach.distance(z_exact_after, st.goal_z[0:1]).item())
    assert d_fresh < 1e-4, f"Expected near-zero drift after refresh_embeddings, got {d_fresh:.6f}"
    # Verify d_sym_mat matches recomputed pairwise distances exactly
    d_check = fm._sym_pairwise(fm.z[:fm.size], fm.z[:fm.size])
    d_check.fill_diagonal_(float("inf"))
    assert torch.allclose(fm.d_sym_mat[:fm.size, :fm.size][torch.isfinite(d_check)], d_check[torch.isfinite(d_check)], atol=1e-4)

    # Walk body 0 to h_goal0 -> arrives cleanly!
    h_step = h_now.clone()
    h_step[0] = h_goal0
    st, fr_arr = fm.step_bodies(st, reach.encode(h_step), np.zeros(N, dtype=np.bool_), rng=rng)
    assert bool(fr_arr["arrived"][0]) and bool(fr_arr["explore_mode"][0])

    # State dict roundtrip preserves `h` and `h_valid`
    sd = fm.state_dict()
    fm_rt = FrontierMemory(reach, cfg=cfg, device="cpu")
    fm_rt.load_state_dict(sd)
    assert fm_rt.h is not None and torch.equal(fm_rt.h[:fm.size], fm.h[:fm.size])
    assert torch.equal(fm_rt.h_valid[:fm.size], fm.h_valid[:fm.size])

    # (b) Voronoi-basin arrival when r_reach <= d < 1.25 * r_novel:
    # Construct a point between r_reach and 1.25 * r_novel of body 1's goal_z via bisection along a perturbation
    g1 = int(st.goal_idx[1])
    z_g1 = st.goal_z[1:2].clone()
    delta = torch.randn_like(z_g1)
    lo_s, hi_s = 0.0, 20.0
    target_d = 1.05 * fm.r_novel  # strictly > r_reach (0.90*r_novel) and < 1.25*r_novel!
    for _ in range(30):
        mid = 0.5 * (lo_s + hi_s)
        dm = float(reach.distance(z_g1 + mid * delta, z_g1).item())
        if dm < target_d:
            lo_s = mid
        else:
            hi_s = mid
    z_mid = z_g1 + 0.5 * (lo_s + hi_s) * delta
    d_mid = float(reach.distance(z_mid, z_g1).item())
    assert fm.r_reach < d_mid < 1.25 * fm.r_novel
    z_batch_v = reach.encode(h_step)
    z_batch_v[1] = z_mid[0]
    # Wrong assigned node -> must NOT arrive!
    wrong_asgn = np.full(N, (g1 + 1) % fm.size, dtype=np.int64)
    st, fr_no = fm.step_bodies(st, z_batch_v, np.zeros(N, dtype=np.bool_), assigned=wrong_asgn, rng=rng)
    assert not bool(fr_no["arrived"][1])
    # Matching assigned node -> Voronoi-basin arrival triggers!
    right_asgn = wrong_asgn.copy()
    right_asgn[1] = g1
    st, fr_yes = fm.step_bodies(st, z_batch_v, np.zeros(N, dtype=np.bool_), assigned=right_asgn, rng=rng)
    assert bool(fr_yes["arrived"][1]) and bool(fr_yes["explore_mode"][1])

    # (c) Immediate frontier-discovery exploration handoff when warm:
    # Fill archive to capacity, then feed an extreme novel high-merit state on body 2 -> triggers discovered_frontier!
    fm.observe(torch.randn(32, 3, 32) * 5.0, h_batch=torch.randn(32, 32) * 5.0, utility=torch.zeros(32), uncertainty=torch.zeros(32))
    assert fm.size == cfg.k_max
    z_disc = reach.encode(h_step)
    h_disc = h_step.clone()
    h_disc[2] = torch.full((32,), -50.0)
    z_disc[2] = torch.full((reach.n_scales, reach.d_q), -50.0)
    obs_d = fm.observe(
        z_disc, h_batch=h_disc,
        utility=torch.tensor([0.0, 0.0, 1.0, 0.0]),
        uncertainty=torch.tensor([0.0, 0.0, 1.0, 0.0]),
        obj_event=torch.tensor([0.0, 0.0, 1.0, 0.0]),
    )
    assert bool(obs_d["newly_inserted_or_replaced"][2]) and bool(obs_d["discovered_frontier"][2])
    st.explore_mode[2] = False
    st.has_goal[2] = True
    st, fr_d = fm.step_bodies(st, z_disc, np.zeros(N, dtype=np.bool_), discovered=obs_d["discovered_frontier"], rng=rng)
    assert bool(fr_d["discovered"][2]) and bool(fr_d["explore_mode"][2]) and not bool(fr_d["arrived"][2])
    assert int(st.explore_steps[2]) == cfg.t_explore


def test_high_utility_plateau_trigger_constant_guard_selectivity_and_h7_refusal():
    """Regression tests for High-Utility Frontier Plateau Trigger & boosted priority weights:
    (a) FrontierConfig prioritizes high-utility & objective frontiers (`w_util=1.4, w_obj=1.2, w_unc=0.7, w_rarity=0.7`);
    (b) Constant-utility archive (e.g. zero-pref Doom with u == 0.5, std <= 1e-3) triggers 0.0% plateau pulses;
    (c) Warm archive with non-trivial utility spread triggers plateau pulses ONLY on valid bodies dwelling in
        top-12% utility (`>= q88`), NEVER on low-utility or invalid/paused bodies, honors dwell + cooldown,
        and resets cleanly on natural death (H4);
    (d) `high_utility_plateau_mask(..., frozen=True)` strictly refuses frozen mode (H7)."""
    cfg_def = FrontierConfig()
    assert cfg_def.w_util == 1.4 and cfg_def.w_obj == 1.2
    assert cfg_def.w_unc == 0.7 and cfg_def.w_rarity == 0.7
    assert cfg_def.plateau_quantile == 0.88 and cfg_def.plateau_min_std == 1e-3

    torch.manual_seed(107)
    reach = QuasimetricReachability(d_in=32, d_hid=32, n_components=8, dim_per_component=4).eval()
    rng = np.random.default_rng(107)

    # (b) Constant-utility guard (zero-pref Doom): std == 0 <= 1e-3 -> strictly 0.0% triggers!
    cfg_const = FrontierConfig(k_max=32, min_nodes_for_quantile=8, plateau_dwell=3, plateau_explore_ticks=6, plateau_cooldown=10)
    fm_const = FrontierMemory(reach, cfg=cfg_const, device="cpu")
    z_const = torch.randn(32, 3, 32) * 4.0
    fm_const.observe(z_const, utility=torch.full((32,), 0.5), uncertainty=torch.rand(32))
    assert fm_const.size >= 16
    st_c = FrontierBodyState.zeros(4, 3, 32, device="cpu")
    st_c.last_node[:] = np.arange(4, dtype=np.int64) % fm_const.size
    z_step = fm_const.z[:4].clone()
    # Keep goals far away so only plateau could trigger explore_mode
    fm_const.step_bodies(st_c, z_step, np.ones(4, dtype=np.bool_), rng=rng)
    st_c.last_node[:] = np.arange(4, dtype=np.int64) % fm_const.size
    st_c.goal_z.copy_(-z_step * 5.0)
    for _ in range(30):
        st_c, fi_c = fm_const.step_bodies(st_c, z_step, np.zeros(4, dtype=np.bool_), rng=rng)
        assert not fi_c["plateau"].any(), "Constant-utility archive (std <= 1e-3) falsely triggered plateau!"
    mask_c, _, std_c = fm_const.high_utility_plateau_mask(st_c)
    assert std_c <= 1e-6 and not mask_c.any()

    # (d) H7 strict frozen refusal on high_utility_plateau_mask
    with pytest.raises(RuntimeError, match="frozen=True"):
        fm_const.high_utility_plateau_mask(st_c, frozen=True)

    # (c) Warm archive with utility spread [0.10 .. 0.96]: top-12% selectivity, dwell, cooldown, invalid guard, death reset
    cfg_p = FrontierConfig(k_max=32, min_nodes_for_quantile=8, plateau_dwell=4, plateau_explore_ticks=6, plateau_cooldown=12)
    fm = FrontierMemory(reach, cfg=cfg_p, device="cpu")
    z_nodes = torch.randn(32, 3, 32) * 5.0
    u_nodes = torch.linspace(0.10, 0.96, steps=32)
    fm.observe(z_nodes, utility=u_nodes, uncertainty=torch.rand(32))
    assert fm.size >= 16
    lo_node = int(torch.argmin(fm.utility[:fm.size]).item())
    hi_node = int(torch.argmax(fm.utility[:fm.size]).item())

    N = 4  # 0: low-utility; 1: high-utility valid; 2: high-utility paused/invalid; 3: high-utility via live utility fallback
    st = FrontierBodyState.zeros(N, 3, 32, device="cpu")
    z_b = torch.stack([fm.z[lo_node], fm.z[hi_node], fm.z[hi_node], fm.z[hi_node]], dim=0)
    fm.step_bodies(st, z_b, np.ones(N, dtype=np.bool_), rng=rng)
    st.goal_z.copy_(-z_b * 6.0)
    st.goal_idx[:] = lo_node
    asgn_fixed = np.array([lo_node, hi_node, hi_node, -1], dtype=np.int64)
    st.last_node[:] = asgn_fixed
    valid_m = np.array([True, True, False, True], dtype=np.bool_)
    u_live = np.array([0.10, 0.96, 0.96, 0.96], dtype=np.float32)

    b0_trigs = b1_trigs = b2_trigs = b3_trigs = 0
    b1_trig_ticks: list[int] = []
    for tick in range(45):
        st.goal_z.copy_(-z_b * 6.0)
        st, fi = fm.step_bodies(
            st, z_b, np.zeros(N, dtype=np.bool_),
            assigned=asgn_fixed, utility=u_live, valid_mask=valid_m, rng=rng,
        )
        b0_trigs += int(fi["plateau"][0])
        b1_trigs += int(fi["plateau"][1])
        b2_trigs += int(fi["plateau"][2])
        b3_trigs += int(fi["plateau"][3])
        if fi["plateau"][1]:
            b1_trig_ticks.append(tick)
            assert bool(fi["explore_mode"][1]) and int(st.explore_steps[1]) == cfg_p.plateau_explore_ticks

    assert b0_trigs == 0, f"Low-utility body falsely triggered plateau {b0_trigs} times!"
    assert b2_trigs == 0, f"Invalid/paused high-utility body falsely triggered plateau {b2_trigs} times!"
    assert b1_trigs >= 2, f"High-utility body failed to trigger plateau cleanly: {b1_trigs}"
    assert b3_trigs >= 2, f"Live-utility fallback body failed to trigger plateau cleanly: {b3_trigs}"
    # First trigger strictly respects plateau_dwell (tick index == plateau_dwell - 1 = 3)
    assert b1_trig_ticks[0] == cfg_p.plateau_dwell - 1
    # Gap between consecutive triggers strictly respects explore_ticks + cooldown (6 + 12 = 18 ticks!)
    assert b1_trig_ticks[1] - b1_trig_ticks[0] >= cfg_p.plateau_explore_ticks + cfg_p.plateau_cooldown

    # Natural death (H4) cleanly resets last_node, plateau_cooldown, plateau_streak, and explore_mode!
    died = np.array([False, True, False, False], dtype=np.bool_)
    st, fi_d = fm.step_bodies(st, z_b, np.zeros(N, dtype=np.bool_), died=died, assigned=asgn_fixed, rng=rng)
    assert int(st.last_node[1]) == -1 and int(st.plateau_cooldown[1]) == 0 and int(st.plateau_streak[1]) == 0
    assert not bool(fi_d["explore_mode"][1]) and not bool(fi_d["plateau"][1])
