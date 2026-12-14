"""Unit & invariant tests for Subproblem B (SpatialMemory3D, SubgoalBrainNet, Osband BALD uncertainty, H1/H6)."""

import ast
import time
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from couch.brain.dynamic_actors import DynamicActorTracker3D
from couch.brain.spatial3d import _gravity_level_matrix, _zero_state
from couch.brain.spatial_memory import Candidate3D, ModalAndCausalMonitor, SpatialMemory3D, verify_subgoal_outcome
from couch.brain.subgoal_brain import CAND_DIM, EGO_CTX_DIM, SubgoalBrainNet, load_subgoal_brain, save_subgoal_brain


def test_h1_h6_ast_clean_subproblem_b():
    """Strict H1/H6 check: zero telemetry symbols and zero SM64 button names in spatial_memory & subgoal_brain."""
    forbidden_syms = ("TELEM", "TELEM2", "telem", "cam_yaw", "face_yaw", "WARP", "SETPOS")
    forbidden_btns = ("C_LEFT", "C_RIGHT", "C_UP", "C_DOWN", "START")
    for p in (
        Path("couch/brain/spatial_memory.py"),
        Path("couch/brain/subgoal_brain.py"),
        Path("couch/brain/dynamic_actors.py"),
    ):
        tree = ast.parse(p.read_text())
        tokens, strings = set(), set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                tokens.add(node.id)
            elif isinstance(node, ast.Attribute):
                tokens.add(node.attr)
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                strings.add(node.value)
        for bad in forbidden_syms:
            assert not any(bad in t for t in tokens), f"Forbidden telemetry token {bad!r} in {p}"
        for bname in forbidden_btns:
            assert bname not in strings, f"Hardcoded SM64 button string {bname!r} in {p}"


def test_spatial_memory_room_depth_and_backtrack_suppression():
    """Verify BFS topological depth, loop closure, and automatic backtrack-portal flagging."""
    R_lvl = _gravity_level_matrix(np.array([0.0, -1.0, 0.0]))
    rng = np.random.default_rng(42)
    sig0 = rng.normal(size=768).astype(np.float32)
    sig0 /= np.linalg.norm(sig0)
    sig1 = rng.normal(size=768).astype(np.float32)
    sig1 /= np.linalg.norm(sig1)
    door_feat = rng.normal(size=768).astype(np.float32)
    door_feat /= np.linalg.norm(door_feat)

    def mk_st(sig, pos, cut=False):
        st = _zero_state(240, 320, 0.0, R_lvl.T, np.zeros(3), pos, is_fade=False)
        st.R_level = R_lvl.astype(np.float32)
        st.dino_cls = sig.astype(np.float16)
        st.walkable_mask[:] = True
        st.valid_mask[:] = True
        st.scene_cut = cut
        return st

    mem = SpatialMemory3D(settle_ticks=3)

    def cut_into(sig, has_res=False, feat=None):
        mem.step(mk_st(sig, np.zeros(3), cut=True), has_resource_hud=has_res, active_target_feat=feat)
        r_out = None
        for _ in range(mem.settle_ticks - 1):
            r_out = mem.step(mk_st(sig, np.zeros(3), cut=False), has_resource_hud=has_res)
        return r_out

    # Room 0 (depth 0)
    r = mem.step(mk_st(sig0, np.zeros(3)))
    assert r["room_id"] == 0 and r["room_depth"] == 0

    # Cut -> Room 1 (depth 1)
    r = cut_into(sig1)
    assert r["room_id"] == 1 and r["room_depth"] == 1 and r["transition"] == "deeper"

    # Walk back out door_feat -> Room 0 (backtrack!)
    r = cut_into(sig0, feat=door_feat)
    assert r["room_id"] == 0 and r["transition"] == "backtrack"

    # Re-enter Room 1 -> candidate matching door_feat must be tagged backtrack & entry_portal!
    r = cut_into(sig1)
    assert r["room_id"] == 1 and r["room_depth"] == 1

    # Cut into an outdoor course (similar visual signature to Room 0, but resource HUD appears right after!)
    # Must NEVER stay falsely loop-closed to Room 0; HUD-class split creates Room 2 (depth 2)!
    r = cut_into(sig0, has_res=False)
    r = mem.step(mk_st(sig0, np.zeros(3)), has_resource_hud=True)
    assert r["room_id"] == 2 and r["room_depth"] == 2 and r["transition"] == "deeper"

    # Jump back to Room 1 and verify backtrack portal tagging still works cleanly
    r = cut_into(sig1)
    assert r["room_id"] == 1 and r["room_depth"] == 1
    cand = Candidate3D(
        cid=1,
        kind="opening",
        default_mode="enter",
        uv=np.array([0.5, 0.5], np.float32),
        rel_grav=np.array([0.0, 0.0, 2.0], np.float32),
        target_world=np.array([0.0, 0.0, 2.0], np.float32),
        dist_m=2.0,
        dy_m=0.0,
        dino_feat=door_feat,
    )
    mem.annotate_candidate(cand, mk_st(sig1, np.zeros(3)))
    assert cand.is_entry_portal and cand.fail_reason == "backtrack" and cand.fail_count >= 2


def test_subgoal_brain_gradients_osband_epistemic_separation_and_roundtrip(tmp_path):
    """Verify gradients on all trainable params, Osband OOD epistemic uncertainty separation, and checkpoint IO."""
    torch.manual_seed(0)
    net = SubgoalBrainNet(dino_dim=12, k_ens=5, prior_scale=0.6, hidden=64)
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=5e-3)

    # Create fixed in-distribution scene + 4 candidates where candidate 0 succeeds and 1..3 fail
    g_in = torch.randn(1, 12, 15, 20)
    d_in = torch.randn(1, 12, 15, 20)
    c_in = torch.randn(1, EGO_CTX_DIM)
    cf_in = torch.randn(1, 4, CAND_DIM)
    uv_in = torch.tensor([[[0.2, 0.5], [0.5, 0.5], [0.8, 0.5], [0.5, 0.8]]])
    y_prog = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    y_fail = torch.tensor([[0.0, 1.0, 1.0, 1.0]])
    y_q = torch.tensor([[2.5, -1.0, -1.0, -1.0]])
    y_mode = torch.tensor([[1, 0, 0, 0]])

    for step in range(120):
        out = net(g_in, d_in, c_in, cf_in, uv_in)
        sem_tgt = torch.zeros(1, 5, dtype=torch.long)
        loss = (
            F.cross_entropy(out["sem_logits"].reshape(-1, 4), sem_tgt.reshape(-1))
            + F.binary_cross_entropy_with_logits(out["prog_logits"], y_prog[:, None, :].expand(-1, 5, -1))
            + F.binary_cross_entropy_with_logits(out["fail_logits"], y_fail[:, None, :].expand(-1, 5, -1))
            + F.smooth_l1_loss(out["q_vals"], y_q[:, None, :].expand(-1, 5, -1))
            + F.cross_entropy(out["mode_logits"].reshape(-1, 3), y_mode.reshape(-1))
        )
        opt.zero_grad()
        loss.backward()
        if step == 0:
            for name, p in net.named_parameters():
                if p.requires_grad:
                    assert p.grad is not None and float(p.grad.abs().sum()) > 0.0, f"Zero grad on {name}"
                else:
                    assert p.grad is None, f"Frozen prior {name} must not accumulate gradients"
        opt.step()

    net.trained_updates.fill_(200)
    net.eval()
    cands = [
        Candidate3D(
            cid=j + 1,
            kind="opening",
            default_mode="enter",
            uv=uv_in[0, j].numpy(),
            rel_grav=np.array([0.0, 0.0, 3.0], np.float32),
            target_world=np.zeros(3, np.float32),
            dist_m=3.0,
            dy_m=0.0,
        )
        for j in range(4)
    ]
    sc_in = net.score_candidates(g_in, d_in, c_in, cf_in, uv_in, cands)
    assert sc_in["best_idx"] == 0 and sc_in["is_confident"]
    assert sc_in["evoi"] < 0.05 and sc_in["choice_bald"] < 0.05

    # Out-of-distribution unseen scene must exhibit HIGHER ensemble Q-std & decision uncertainty!
    sc_ood = net.score_candidates(
        torch.randn_like(g_in) * 2.5,
        torch.randn_like(d_in) * 2.5,
        torch.randn_like(c_in) * 2.5,
        torch.randn_like(cf_in) * 2.5,
        uv_in,
        cands,
    )
    assert float(sc_ood["q_std"].mean()) > float(sc_in["q_std"].mean()) * 1.5
    assert sc_ood["evoi"] > sc_in["evoi"] or sc_ood["choice_bald"] > sc_in["choice_bald"]

    ckpt_p = tmp_path / "brain.pt"
    save_subgoal_brain(ckpt_p, net, meta={"test": 1})
    net2, meta = load_subgoal_brain(ckpt_p, device="cpu")
    assert meta["meta"]["test"] == 1
    for (k1, v1), (k2, v2) in zip(net.state_dict().items(), net2.state_dict().items(), strict=True):
        assert k1 == k2 and torch.allclose(v1, v2)


def test_modal_causal_verifier():
    r, rew, ok = verify_subgoal_outcome(
        np.zeros(3),
        np.array([0.2, 0.0, 0.3]),
        max_dist_from_start=3.1,
        start_room_depth=1,
        end_room_depth=1,
        transition="",
        ticks_elapsed=20,
        mean_blk=0.3,
        had_hazard=False,
        had_resource=False,
        had_objective=False,
        cleared_modal=False,
        novelty_gain=0.0,
        arrived=False,
        mode="goto",
    )
    assert r == "slid_back" and not ok and rew < 0
    mon = ModalAndCausalMonitor(
        nb=8, allowed=np.ones(8, bool), disc_jump_btn=0, disc_cam_right_btn=3, disc_cam_left_btn=4
    )
    assert mon.best_confirm_btn() == 0
    assert mon.best_interact_btn() == 1
    # UCB1 confirm bandit must rotate cleanly across all non-cam buttons on zero-effect tries (never mod-N lock!)
    seen_btns = set()
    for _ in range(12):
        b = mon.best_confirm_btn()
        seen_btns.add(b)
        mon.confirm_tries[b] += 1.0
    assert len(seen_btns) >= 4, f"UCB1 must explore non-cam confirm buttons, only tried {seen_btns}"
    # Once a button proves causal dialog advance (hits >= 0.45), UCB1 must exploit it instead of probing untried buttons
    mon2 = ModalAndCausalMonitor(
        nb=8, allowed=np.ones(8, bool), disc_jump_btn=0, disc_cam_right_btn=3, disc_cam_left_btn=4
    )
    mon2.confirm_tries[0] = 12.0
    mon2.confirm_hits[0] = 1.35
    assert mon2.best_confirm_btn() == 0, "Verified confirm button must stay selected on multi-page dialogs"
    mon2.confirm_tries[0] = 24.0
    assert mon2.best_confirm_btn() != 0, "Stalled confirm button must still yield to exploration if it stops working"

    # Cutscene agency-loss detection: uncommanded camera pan while body is frozen triggers in_cutscene,
    # while commanded camera button rotation does NOT!
    R_lvl = _gravity_level_matrix(np.array([0.0, -1.0, 0.0]))
    st_cut = _zero_state(240, 320, 0.0, R_lvl.T, np.zeros(3), np.zeros(3), is_fade=False)
    st_cut.R_level = R_lvl.astype(np.float32)
    st_cut.walkable_mask[:] = True
    st_cut.valid_mask[:] = True
    st_cut.cam_dyaw_deg = 8.5
    st_cut.ego_speed_xz = 0.01
    fr = np.full((240, 320, 3), 100, dtype=np.uint8)
    pad_fwd = np.zeros(9, dtype=np.uint8)
    pad_fwd[0] = 2  # outer forward stick
    mon.step(fr, st_cut, prev_pad=pad_fwd)
    out2 = mon.step(fr, st_cut, prev_pad=pad_fwd)
    assert out2["in_cutscene"], "Uncommanded camera sweep with frozen body must trigger in_cutscene"
    pad_cam = np.zeros(9, dtype=np.uint8)
    pad_cam[0] = 12
    pad_cam[1 + 3] = 1  # commanded cam_right button
    out3 = mon.step(fr, st_cut, prev_pad=pad_cam)
    assert not out3["in_cutscene"], "Commanded camera rotation must NOT trigger in_cutscene"

    # Repeated modal trigger at same 3D doorway/sign flags locked_modal (first occurrence stays clean)
    mem = SpatialMemory3D()
    st_m = _zero_state(240, 320, 0.0, R_lvl.T, np.zeros(3), np.zeros(3), is_fade=False)
    st_m.R_level = R_lvl.astype(np.float32)
    st_m.walkable_mask[:] = True
    st_m.valid_mask[:] = True
    mem.step(st_m)
    pos_d = np.array([0.0, 0.0, 4.0], dtype=np.float32)
    assert not mem.record_modal_trigger(pos_d, None, "opening")
    assert mem.record_modal_trigger(pos_d, None, "opening")
    c_locked = Candidate3D(
        cid=1, kind="opening", default_mode="enter", uv=np.array([0.5, 0.5], np.float32),
        rel_grav=pos_d, target_world=pos_d, dist_m=4.0, dy_m=0.0,
    )
    mem.annotate_candidate(c_locked, st_m)
    assert c_locked.fail_reason == "locked_modal" and c_locked.fail_count >= 2

    # Completely static pixels under commanded camera-button input must trigger is_modal even with DA3 speed jitter!
    mon_pf = ModalAndCausalMonitor(
        nb=8, allowed=np.ones(8, bool), disc_jump_btn=0, disc_cam_right_btn=3, disc_cam_left_btn=4
    )
    fr_static = np.full((240, 320, 3), 80, dtype=np.uint8)
    st_jit = _zero_state(240, 320, 0.0, R_lvl.T, np.zeros(3), np.zeros(3), is_fade=False)
    st_jit.R_level = R_lvl.astype(np.float32)
    st_jit.walkable_mask[:] = True
    st_jit.valid_mask[:] = True
    st_jit.ego_speed_xz = 0.18  # noisy depth jitter on checkered floor
    pad_cam = np.zeros(9, dtype=np.uint8)
    pad_cam[0] = 12
    pad_cam[1 + 3] = 1
    out_pf = None
    for _ in range(6):
        out_pf = mon_pf.step(fr_static, st_jit, prev_pad=pad_cam)
    assert out_pf["is_modal"], "100%-static frame under commanded button input must trigger is_modal"
    # Even after suppress_closeup, a genuinely frozen frame under commanded input must still trigger is_modal
    mon_pf.suppress_closeup(45)
    for _ in range(6):
        out_pf2 = mon_pf.step(fr_static, st_jit, prev_pad=pad_cam)
    assert out_pf2["is_modal"], "Multi-page frozen dialog must NOT stall for 45 ticks under suppress_closeup"

    # Pre-cut portal view recording guarantees backtrack detection when exiting Room 1 back to Room 0
    rng = np.random.default_rng(99)
    s_grass = rng.normal(size=768).astype(np.float32)
    s_grass /= np.linalg.norm(s_grass)
    s_facade = rng.normal(size=768).astype(np.float32)
    s_facade /= np.linalg.norm(s_facade)
    s_inside = rng.normal(size=768).astype(np.float32)
    s_inside /= np.linalg.norm(s_inside)
    mem_bt = SpatialMemory3D(settle_ticks=2)

    def _mk(s, cut=False):
        st_x = _zero_state(240, 320, 0.0, R_lvl.T, np.zeros(3), np.zeros(3), is_fade=False)
        st_x.R_level = R_lvl.astype(np.float32)
        st_x.dino_cls = s.astype(np.float16)
        st_x.walkable_mask[:] = True
        st_x.valid_mask[:] = True
        st_x.scene_cut = cut
        return st_x

    mem_bt.step(_mk(s_grass))
    mem_bt.step(_mk(s_facade))  # approaches Castle facade right before cut (never sampled on % 12 tick!)
    mem_bt.step(_mk(s_inside, cut=True))
    r_in = mem_bt.step(_mk(s_inside))
    assert r_in["room_depth"] == 1 and r_in["transition"] == "deeper"
    mem_bt.step(_mk(s_facade, cut=True))
    r_out = mem_bt.step(_mk(s_facade))
    assert r_out["room_id"] == 0 and r_out["transition"] == "backtrack"


def test_dynamic_actor_tracker_velocity_ttc_and_dodge():
    """Verify DynamicActorTracker3D tracks moving actors, computes TTC, and emits perpendicular dodge."""
    R_lvl = _gravity_level_matrix(np.array([0.0, -1.0, 0.0]))
    st = _zero_state(240, 320, 0.0, R_lvl.T, np.zeros(3), np.zeros(3), is_fade=False)
    st.R_level = R_lvl.astype(np.float32)

    trk = DynamicActorTracker3D()
    from couch.brain.dynamic_actors import ActorTrack3D

    feat = np.zeros(768, dtype=np.float32)
    feat[0] = 1.0
    threat = ActorTrack3D(
        track_id=1,
        pos_world=np.array([0.0, 0.0, 3.0], dtype=np.float32),
        vel_world=np.array([0.0, 0.0, -0.4], dtype=np.float32),
        start_pos_world=np.array([0.0, 0.0, 5.0], dtype=np.float32),
        feat=feat,
        uv=np.array([0.5, 0.5], dtype=np.float32),
        depth_m=3.0,
        size_m=np.array([1.0, 1.0], dtype=np.float32),
        hits=5,
        speed_ema=0.4,
        is_moving=True,
        closing_speed=0.4,
        ttc_s=0.75,
    )
    trk.tracks = [threat]
    assert trk.incoming_threat(st) is threat
    pred = threat.predict_world(5.0)
    assert abs(float(pred[2]) - 1.0) < 1e-4
    dodge = trk.dodge_vector_grav(st, threat)
    assert abs(float(dodge[0])) > 3.0 and abs(float(dodge[2])) < 0.2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_subgoal_brain_gpu_latency():
    dev = torch.device("cuda:0")
    net = SubgoalBrainNet().to(dev).eval()
    g = torch.randn(1, 12, 15, 20, device=dev)
    d = torch.randn(1, 12, 15, 20, device=dev)
    c = torch.randn(1, EGO_CTX_DIM, device=dev)
    cf = torch.randn(1, 12, CAND_DIM, device=dev)
    uv = torch.rand(1, 12, 2, device=dev)
    with torch.inference_mode():
        for _ in range(10):
            net(g, d, c, cf, uv)
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        for _ in range(50):
            net(g, d, c, cf, uv)
        torch.cuda.synchronize(dev)
        ms = (time.perf_counter() - t0) * 1000.0 / 50
    assert ms < 3.0, f"SubgoalBrainNet took {ms:.2f} ms (must be < 3 ms)"
