import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

from couch.brain.cortex import (
    CortexArm,
    CortexNet,
    EpisodicSceneTracker,
    EpisodicViewMemory,
    EpisodicWorkingMemory,
    GOAL_DIM,
    MEM_DIM,
    MEM_SLOTS,
    ProgressSenseNet,
    STILL,
    TriEyeRND,
    VisualPlaceGraph,
    ar1_gauss_log_prob,
    encode_goal_str,
    encode_pad_vec,
    enforce_opposite_buttons,
    loss_bc_warmstart,
    loss_bt_pairs,
    loss_jacobian,
    measure_visual_flow,
    mix_gauss_log_prob,
    peak_soft_argmax,
    v_to_cells,
)
from couch.brain.s2_mind import (
    build_correct_prompt,
    build_debrief_prompt,
    build_episode_judge_prompt,
    build_goal_prompt,
    build_pair_prompt,
    build_steer_prompt,
    build_think_scout_prompt,
    encode_rgb_b64,
    parse_goal_json,
    parse_pair_json,
    parse_steer_json,
    symmetric_consensus,
)
from couch.brain.nav_graph import (
    VisualDiversityReservoir,
    depth_sectors,
    describe_tri_eye_state,
    draw_policy_crosshair,
)
from couch.brain.progress_judge import AsyncProgressJudge, GlobalProgressArchive
from couch.brain.tri_eye import GRID_H, GRID_W
from couch.configs import load as load_cfg


def _fake_seq(b=3, t=5, nb=8, dev="cpu"):
    return dict(
        p=torch.randn(b, t, GRID_H * GRID_W, 768, device=dev),
        dp=torch.randn(b, t, GRID_H * GRID_W, 768, device=dev),
        cls=torch.randn(b, t, 768, device=dev),
        depth_map=torch.randn(b, t, 4, GRID_H, GRID_W, device=dev),
        vj_grid=torch.randn(b, t, 1024, 8, 8, device=dev),
        vj_pool=torch.randn(b, t, 1024, device=dev),
        vis_map=torch.rand(b, t, 1, GRID_H, GRID_W, device=dev),
        prev_act=torch.randn(b, t, 3 + nb, device=dev),
        phys=torch.randn(b, t, 6, device=dev),
        s2_map=torch.randn(b, t, 2, GRID_H, GRID_W, device=dev),
        s2_vec=torch.randn(b, t, 3 + nb, device=dev),
        goal_emb=torch.randn(b, t, GOAL_DIM, device=dev),
    )


def test_every_trainable_param_gets_nonzero_finite_grad():
    torch.manual_seed(0)
    nb = 8
    net = CortexNet(n_buttons=nb, ch=64, gru_dim=96)
    net.train()
    allowed = torch.tensor([1, 1, 1, 1, 1, 0, 0, 0], dtype=torch.bool)

    seq = _fake_seq(b=4, t=4, nb=nb)
    resets = torch.zeros(4, 4, dtype=torch.bool)
    resets[1, 2] = True
    mem_seq = torch.randn(4, 10, MEM_DIM)
    mem_mask = torch.ones(4, 10, dtype=torch.bool)
    mem_mask[0, 5:] = False
    out = net.forward_seq(**seq, resets=resets, mem_seq=mem_seq, mem_mask=mem_mask)

    l_jac = loss_jacobian(net, torch.randn(16, 2), torch.randn(16, 2))
    l_bc, _ = loss_bc_warmstart(
        out,
        net.xy_grid,
        torch.empty(4, 2).uniform_(-0.9, 0.9),
        torch.empty(4).uniform_(-1.0, 1.0),
        torch.randint(0, 2, (4, nb)).float(),
        torch.randint(0, 2, (4,)).float(),
        allowed,
    )
    l_bt, _ = loss_bt_pairs(
        out["phi"][:2, -1],
        out["phi"][2:, -1],
        torch.tensor([1.0, -1.0]),
        out["haz_logit"][:2, -1],
        out["haz_logit"][2:, -1],
        torch.tensor([0.0, 1.0]),
        torch.tensor([1.0, 0.0]),
    )
    l_rl = (
        -mix_gauss_log_prob(torch.zeros_like(out["mu_v"]), out["mu_v"], net.log_std_v).mean() * 0.1
        + out["v_ext"].pow(2).mean()
        + out["v_sem"].pow(2).mean()
        + net.predict_motion(out["h_seq"][:, -1], seq["prev_act"][:, -1]).pow(2).mean()
    )
    (l_jac + l_bc + l_bt + l_rl).backward()

    zero = []
    for name, p in net.named_parameters():
        assert p.grad is not None, f"None grad on {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad on {name}"
        if float(p.grad.abs().max()) == 0.0:
            zero.append(name)
    assert zero == [], f"Zero-gradient parameters: {zero}"


def test_step_vs_sequence_gru_exact_equivalence():
    torch.manual_seed(1)
    nb = 5
    net = CortexNet(n_buttons=nb, ch=32, gru_dim=48).eval()
    seq = _fake_seq(b=2, t=6, nb=nb)
    resets = torch.zeros(2, 6, dtype=torch.bool)
    resets[0, 3] = True

    mem_seq = torch.randn(2, 8, MEM_DIM)
    mem_mask = torch.ones(2, 8, dtype=torch.bool)
    with torch.no_grad():
        full = net.forward_seq(**seq, resets=resets, mem_seq=mem_seq, mem_mask=mem_mask)
        h = torch.zeros(1, 2, 48)
        for k in range(6):
            if resets[:, k].any():
                h = h * (~resets[:, k]).float().view(1, 2, 1)
            step_in = {kk: vv[:, k : k + 1] for kk, vv in seq.items()}
            o_k = net.forward_seq(**step_in, h0=h, mem_seq=mem_seq, mem_mask=mem_mask)
            h = o_k["h_last"]
            assert torch.allclose(o_k["mu_v"][:, 0], full["mu_v"][:, k], atol=1e-4)
            assert torch.allclose(o_k["phi"][:, 0], full["phi"][:, k], atol=1e-4)


def test_peak_soft_argmax_avoids_bimodal_center_collapse():
    net = CortexNet(n_buttons=3, ch=32, gru_dim=32)
    logits = torch.full((1, GRID_H * GRID_W), -10.0)
    # Two strong peaks at far left (col=1) and far right (col=18), left slightly higher
    logits[0, 7 * GRID_W + 1] = 10.0
    logits[0, 7 * GRID_W + 18] = 9.5
    xy = peak_soft_argmax(logits, net.xy_grid, radius=2)
    assert float(xy[0, 0]) < -0.75, f"Expected left peak, got {float(xy[0, 0])}"


def test_episodic_scene_tracker_detects_new_depth_and_revolving_backtrack():
    trk = EpisodicSceneTracker(n=1, match_thr=0.84, min_fade=2, skip_post_fade=2, settle=3)
    rng = np.random.default_rng(42)
    e_grounds = rng.normal(size=768).astype(np.float32)
    e_doorstep = rng.normal(size=768).astype(np.float32)  # visually orthogonal to spawn grass!
    e_castle = rng.normal(size=768).astype(np.float32)
    e_course = rng.normal(size=768).astype(np.float32)

    def feed(emb, fade, n_ticks, first=False):
        evs = []
        for i in range(n_ticks):
            ev, d = trk.step(emb[None], np.array([fade]), np.array([first and i == 0]))
            evs.append((int(ev[0]), int(d[0])))
        return evs

    # Settle in starting area (depth 0), walk across bridge onto visually distinct doorstep (6+ ticks fills pre-iris ring)
    assert feed(e_grounds, False, 5, first=True)[-1] == (0, 0)
    assert feed(e_doorstep, False, 7)[-1] == (0, 0)
    # Fade into Scene 1 (e.g. interior) -> +1 event, depth 1 (anchors e_doorstep into Scene 0 bank!)
    feed(e_doorstep, True, 3)
    evs1 = feed(e_castle, False, 8)
    assert (1, 1) in evs1
    # Revolving-door fade BACK OUT onto e_doorstep (NOT spawn grass!) -> MUST fire -1 backtrack, depth 0!
    feed(e_castle, True, 3)
    evs_back = feed(e_doorstep, False, 8)
    assert (-1, 0) in evs_back
    # Re-entering Scene 1 (already visited) -> 0 (NOT rewarded again!), depth 1
    feed(e_doorstep, True, 3)
    evs_re = feed(e_castle, False, 8)
    assert all(e == 0 for e, _ in evs_re) and evs_re[-1][1] == 1
    # Entering brand-new Scene 2 -> +1 event, depth 2
    feed(e_castle, True, 3)
    evs2 = feed(e_course, False, 8)
    assert (1, 2) in evs2
    # Death fade into an unfamiliar angle of a hub MUST NOT create fake depth=3!
    e_respawn = rng.normal(size=768).astype(np.float32)
    for _ in range(3):
        trk.step(e_course[None], np.array([True]), np.array([False]), recent_dead=np.array([True]))
    evs_dead = [
        tuple(int(x[0]) for x in trk.step(e_respawn[None], np.array([False]), np.array([False]), recent_dead=np.array([True])))
        for _ in range(8)
    ]
    assert all(e != 1 for e, _ in evs_dead) and evs_dead[-1][1] <= 1, f"Death fade spawned fake deeper scene: {evs_dead}"


def test_progress_sense_net_per_depth_heads_unbounded():
    torch.manual_seed(0)
    pn = ProgressSenseNet().eval()
    feat = torch.randn(2, 768 + 48 + 1024 + 4)
    feat[1] = feat[0].clone()
    with torch.no_grad():
        phi0, _ = pn(feat, depth=torch.tensor([0, 2]))
    assert float((phi0[0] - phi0[1]).abs()) > 1e-4, "depth=0 and depth=2 must use independent heads"


def test_v_to_cells_and_mix_gauss_log_prob():
    R = np.eye(2, dtype=np.float32)
    cells = v_to_cells(np.array([[0.0, 0.0], [0.0, 0.9], [0.9, 0.0], [0.0, -0.9]], dtype=np.float32), R)
    assert cells[0] == STILL
    assert cells[1] != STILL and cells[2] != STILL and cells[3] != STILL
    assert len(set(cells.tolist())) == 4
    mu = torch.tensor([[0.0, 0.8]])
    ls = torch.tensor([-1.55, -1.55])
    lp_close = mix_gauss_log_prob(torch.tensor([[0.0, 0.8]]), mu, ls)
    lp_far = mix_gauss_log_prob(torch.tensor([[0.0, -0.8]]), mu, ls)
    assert float(lp_close) > float(lp_far)
    assert torch.isfinite(lp_close) and torch.isfinite(lp_far)


def test_s2_prompts_h6_strict_and_symmetric_consensus():
    for game in ("sm64", "doom"):
        brief = load_cfg(game)["brief"].strip()
        for fn in (build_steer_prompt, build_pair_prompt, build_goal_prompt):
            p = fn(game)
            assert brief in p
            shared = p.replace(brief, "").lower()
            for leaked in ("castle", "painting", "mario", "bowser", "goomba", "doom", "fists", "shotgun", "rocket", "frag"):
                assert leaked not in shared, f"Game leak {leaked!r} in {fn.__name__}"
    assert parse_goal_json('{"goal": "COURSE 1 - SUMMIT"}') == "COURSE 1 - SUMMIT"
    assert parse_goal_json('{"goal": "none"}') == ""

    btns = ["A", "B", "Z", "C_LEFT", "C_RIGHT"]
    r = parse_steer_json('{"s":"moving right","x":0.8,"y":0.4,"f":1.0,"b":["A","C_LEFT","C_RIGHT"],"haz":false}', btns)
    assert r["ok"] and r["x"] == 0.8 and r["b"] == ["A", "C_LEFT"]

    # Symmetric consensus eliminates position bias and produces soft hazard scores
    c_agree = symmetric_consensus(
        parse_pair_json('{"winner":"A","haz_a":false,"haz_b":true}'),
        parse_pair_json('{"winner":"B","haz_a":true,"haz_b":false}'),
    )
    assert c_agree["agreed"] and c_agree["pref"] == 1.0 and c_agree["haz_a"] == 0.0 and c_agree["haz_b"] == 1.0

    c_partial_haz = symmetric_consensus(
        parse_pair_json('{"winner":"tie","haz_a":true,"haz_b":false}'),
        parse_pair_json('{"winner":"tie","haz_a":false,"haz_b":false}'),
    )
    assert (not c_partial_haz["agreed"]) and c_partial_haz["haz_a"] == 0.5 and c_partial_haz["haz_b"] == 0.0

    c_bias = symmetric_consensus(
        parse_pair_json('{"winner":"B","haz_a":false,"haz_b":false}'),
        parse_pair_json('{"winner":"B","haz_a":false,"haz_b":false}'),
    )
    assert not c_bias["agreed"] and c_bias["pref"] == 0.0


def test_cortex_arm_interface_no_vllm_and_button_mask():
    assert "vllm" not in sys.modules
    buttons = ("A", "B", "Z", "C_LEFT", "C_RIGHT")
    allowed = np.array([True, True, False, True, False])

    net = CortexNet(n_buttons=len(buttons), ch=32, gru_dim=32)
    with tempfile.TemporaryDirectory() as td:
        p_ck = Path(td) / "ckpt.pt"
        torch.save({"model": net.state_dict(), "buttons": buttons, "ch": 32, "gru_dim": 32}, p_ck)
        arm = CortexArm(ckpt=p_ck, buttons=buttons, allowed=allowed, device="cpu", seed=0)

    class StubEye:
        bs = 2

        def reset(self, n):
            self.bs = n

        def step(self, frames, first=None):
            b = len(frames)
            return {
                "p": torch.randn(b, GRID_H * GRID_W, 768),
                "dp": torch.randn(b, GRID_H * GRID_W, 768),
                "cls": torch.randn(b, 768),
                "depth_map": torch.randn(b, 4, GRID_H, GRID_W),
                "vj_grid": torch.randn(b, 1024, 8, 8),
                "vj_pool": torch.randn(b, 1024),
                "sim4": np.full(b, 0.8, dtype=np.float32),
                "vj_dyn": np.full(b, 5.0, dtype=np.float32),
                "is_fade": np.zeros(b, dtype=bool),
            }

    arm.eye = StubEye()
    arm.reset(2)
    frames = np.zeros((2, 240, 320, 3), dtype=np.uint8)
    arm.warm(frames)
    pad = arm.act(frames, np.ones(2, dtype=bool))
    assert pad.shape == (2, 1 + len(buttons))
    assert pad.dtype == np.uint8
    assert (pad[:, 1 + 2] == 0).all()
    assert (pad[:, 1 + 4] == 0).all()
    arm.observe(pad)
    assert "vllm" not in sys.modules


def test_progress_sense_net_bt_fit_and_nonzero_grads():
    torch.manual_seed(0)
    pn = ProgressSenseNet()
    fa = ProgressSenseNet.extract_feat(torch.randn(4, 768), torch.randn(4, 4, GRID_H, GRID_W), torch.randn(4, 1024), torch.randn(4, 4))
    fb = ProgressSenseNet.extract_feat(torch.randn(4, 768), torch.randn(4, 4, GRID_H, GRID_W), torch.randn(4, 1024), torch.randn(4, 4))
    ge = torch.randn(4, GOAL_DIM)
    pa, ha = pn(fa, goal_emb=ge)
    pb, hb = pn(fb, goal_emb=ge)
    loss, parts = loss_bt_pairs(pa, pb, torch.tensor([1.0, -1.0, 1.0, -1.0]), ha, hb, torch.zeros(4), torch.ones(4))
    loss.backward()
    assert torch.isfinite(loss) and parts["bt"] > 0
    for nm, p in pn.named_parameters():
        assert p.grad is not None and float(p.grad.abs().max()) > 0, f"Zero grad on {nm}"


def test_goal_encoder_and_visual_place_graph_and_working_memory():
    g0 = encode_goal_str("")
    assert g0.shape == (GOAL_DIM,) and float(np.abs(g0).max()) == 0.0
    g1 = encode_goal_str("COURSE 1 - BIG BOSS ON THE SUMMIT")
    g2 = encode_goal_str("COURSE 2 - FOOTRACE TO THE FLAG")
    assert np.allclose(g1, encode_goal_str("course 1 - big boss on the summit"))
    assert abs(float(np.dot(g1, g2))) < 0.5

    pg = VisualPlaceGraph(n=1, cap=32, match_thr=0.87)
    rng = np.random.default_rng(7)
    e0 = rng.normal(size=768).astype(np.float32)
    e1 = rng.normal(size=768).astype(np.float32)
    r0 = pg.step(e0[None], np.array([False]), np.array([True]))
    assert r0["place_id"][0] == 0 and r0["n_places"][0] == 1 and r0["place_nov"][0] == pytest.approx(1.0)
    r1 = pg.step(e1[None], np.array([False]), np.array([False]))
    assert r1["place_id"][0] == 1 and r1["n_places"][0] == 2
    r2 = pg.step(e0[None], np.array([False]), np.array([False]), loop_trapped=np.array([True]))
    assert r2["place_id"][0] == 0 and r2["place_nov"][0] < 0.8 and r2["place_dead"][0] > 0.0

    # Zero-init goal_proj guarantees 100% backward compatibility with older checkpoints
    net = CortexNet(n_buttons=5, ch=32, gru_dim=32).eval()
    seq = _fake_seq(b=2, t=3, nb=5)
    with torch.no_grad():
        o_g = net.forward_seq(**seq)
        seq_no_g = {k: v for k, v in seq.items() if k != "goal_emb"}
        o_0 = net.forward_seq(**seq_no_g)
        assert torch.allclose(o_g["mu_v"], o_0["mu_v"], atol=1e-6)

    # 30-second round-robin + full-episode neural working memory test
    wm = EpisodicWorkingMemory(n=2, device=torch.device("cpu"), stride=2)
    for k in range(6):
        ms, mm, tok = wm.step(
            torch.randn(2, 768),
            torch.randn(2, 1024),
            torch.randn(2, 4, GRID_H, GRID_W),
            torch.randn(2, 8),
            torch.zeros(2, 8),
            first=np.array([k == 0, k == 0]),
            is_fade=np.array([False, False]),
            is_event=np.array([k == 3, False]),
        )
    assert ms.shape == (2, MEM_SLOTS, MEM_DIM) and mm.shape == (2, MEM_SLOTS) and tok.shape == (2, MEM_DIM)
    assert int(mm[0].sum().item()) >= 4


def test_cortex_rl_4d_memory_ar1_logp_global_progress_judge_and_h6_purity():
    torch.manual_seed(7)
    rng = np.random.default_rng(19)

    # 1. Exact bit-for-bit equivalence between tick-by-tick 3D mem_seq and full-sequence 4D mem_seq!
    nb = 5
    net = CortexNet(n_buttons=nb, ch=32, gru_dim=48).eval()
    seq = _fake_seq(b=2, t=5, nb=nb)
    resets = torch.zeros(2, 5, dtype=torch.bool)
    resets[0, 2] = True
    mem_4d = torch.randn(2, 5, 10, MEM_DIM)
    mask_3d = torch.ones(2, 5, 10, dtype=torch.bool)
    mask_3d[1, :, 6:] = False
    mask_3d[0, 0, :] = False  # empty memory edge case!
    with torch.no_grad():
        full = net.forward_seq(**seq, resets=resets, mem_seq=mem_4d, mem_mask=mask_3d)
        h = torch.zeros(1, 2, 48)
        for k in range(5):
            if resets[:, k].any():
                h = h * (~resets[:, k]).float().view(1, 2, 1)
            step_in = {kk: vv[:, k : k + 1] for kk, vv in seq.items()}
            o_k = net.forward_seq(**step_in, h0=h, mem_seq=mem_4d[:, k], mem_mask=mask_3d[:, k])
            h = o_k["h_last"]
            assert torch.allclose(o_k["mu_v"][:, 0], full["mu_v"][:, k], atol=1e-4)
            assert torch.allclose(o_k["phi"][:, 0], full["phi"][:, k], atol=1e-4)

    # 2. Exact AR(1) conditional Gaussian log-density (finite & peaks at conditional mean mu + rho * eps_prev!)
    mu = torch.tensor([[0.2, 0.7]])
    ls = torch.tensor([-1.5, -1.5])
    ep = torch.tensor([[-0.1, 0.2]])
    lp_peak = ar1_gauss_log_prob(mu + 0.72 * ep, mu, ls, ep, rho=0.72)
    lp_off = ar1_gauss_log_prob(mu - 0.5, mu, ls, ep, rho=0.72)
    assert torch.isfinite(lp_peak) and float(lp_peak) > float(lp_off)

    # 2b. Lifelong TriEyeRND novelty decays on repeated features while staying high on unseen features!
    rnd = TriEyeRND()
    opt_r = torch.optim.AdamW(rnd.pred.parameters(), lr=5e-3)
    seen_f = torch.randn(16, 768 + 48 + 1024 + 4)
    unseen_f = torch.randn(16, 768 + 48 + 1024 + 4)
    for _ in range(30):
        rnd.update(seen_f, opt_r)
    assert float(rnd.score(unseen_f).mean()) > float(rnd.score(seen_f).mean()) * 2.0

    # 3. GlobalProgressArchive ID-safe diversity eviction, win chains, BT fitting & AsyncProgressJudge sync!
    arch = GlobalProgressArchive(cap=6, dedup_thr=0.98)
    feat_dim = 768 + 48 + 1024 + 4
    dummy_clip = [np.zeros((24, 32, 3), dtype=np.uint8) for _ in range(3)]
    cands = []
    for k in range(8):
        cu = rng.normal(size=768).astype(np.float32)
        cu /= np.linalg.norm(cu)
        cands.append({"feat": torch.randn(feat_dim), "cls_u": cu, "clip": dummy_clip, "meta": f"stage={k}"})
    arch.add_candidates(cands[:6], max_add=6)
    assert len(arch) == 6
    pairs = arch.select_pairs(8, rng)
    assert len(pairs) > 0
    # Force an eviction and ensure ZERO stale dangling pair IDs remain
    arch.record_judgments(pairs, [{"pref": 1.0, "haz_a": 0.0, "haz_b": 0.5} for _ in pairs])
    arch.add_candidates(cands[6:], max_add=2)
    assert len(arch) == 6
    for ia, ib, _, _ in arch.prefs:
        assert ia in arch.items and ib in arch.items

    # Zero-VLM win chain injection
    n_wp = arch.add_win_chain(cands[4:7], rng)
    assert n_wp >= 3

    pn = ProgressSenseNet(n_depths=1)
    class StubPairCoach:
        def judge_pairs_symmetric(self, game, pair_clips, goals=None, metas=None, scale=1, timeout=120.0):
            out = []
            for ma, mb in (metas or [("", "")] * len(pair_clips)):
                sa = int(ma.split("=")[1]) if "=" in ma else 0
                sb = int(mb.split("=")[1]) if "=" in mb else 0
                pref = 1.0 if sa > sb else (-1.0 if sb > sa else 0.0)
                out.append({"pref": pref, "haz_a": 1.0 if sa == 0 else 0.0, "haz_b": 1.0 if sb == 0 else 0.0, "agreed": pref != 0.0})
            return out, 0.05

    with tempfile.TemporaryDirectory() as td:
        judge = AsyncProgressJudge(StubPairCoach(), "sm64", pn, pairs_per_batch=6, cap=16, seed=3)
        st = judge.warmup_sync(cands, pn, n_batches=1, audit_path=Path(td) / "audit.jpg")
        assert st["items"] == 8 and st["prefs"] > 0 and (Path(td) / "audit.jpg").is_file()
        judge.save_archive(Path(td) / "arch.pt")
        assert judge.load_archive(Path(td) / "arch.pt") == 8

    # 4. Strict H6 purity on build_pair_prompt (Reasoning-First JSON) & progress_judge.py!
    for game in ("sm64", "doom"):
        brief = load_cfg(game)["brief"].strip()
        for fn in (build_pair_prompt, build_think_scout_prompt, build_episode_judge_prompt, build_debrief_prompt):
            pr = fn(game)
            assert brief in pr
            shared = pr.replace(brief, "").lower()
            for leaked in ("castle", "painting", "mario", "bowser", "goomba", "bob-omb", "doom", "fists", "shotgun", "rocket", "frag", "elden", "fortnite"):
                assert leaked not in shared, f"H6 violation: {leaked!r} in {fn.__name__}"
    pj_src = (Path(__file__).resolve().parents[1] / "brain" / "progress_judge.py").read_text().lower()
    for bad_w in ("mario", "peach", "bowser", "bob-omb", "lakitu", "koopa", "goomba", "doom"):
        assert bad_w not in pj_src, f"H6 violation: {bad_w!r} in progress_judge.py"


def test_retro_counterfactual_reservoir_hires_png_and_h6_purity():
    rng = np.random.default_rng(11)
    # 1. VisualDiversityReservoir keeps rare distinct rooms while evicting redundant duplicates
    rv = VisualDiversityReservoir(cap=4, dedup_thr=0.98)
    bases = [rng.normal(size=768).astype(np.float32) for _ in range(4)]
    bases = [b / np.linalg.norm(b) for b in bases]
    # Add 3 distinct rooms + 1 near-duplicate of room 0 -> then add room 3 (unique): duplicate must be evicted, never rare rooms!
    rv.add({"cls_u": bases[0], "tag": "room0_a"})
    rv.add({"cls_u": bases[1], "tag": "room1"})
    rv.add({"cls_u": bases[2], "tag": "room2"})
    dup0 = bases[0] + 0.35 * bases[1]
    rv.add({"cls_u": dup0 / np.linalg.norm(dup0), "tag": "room0_dup"})
    assert len(rv) == 4
    status = rv.add({"cls_u": bases[3], "tag": "room3"})
    assert status == "evicted_add" and len(rv) == 4
    tags = {it["tag"] for it in rv.items}
    assert {"room1", "room2", "room3"}.issubset(tags)

    # Round-trip state dict
    rv2 = VisualDiversityReservoir()
    rv2.load_state_dict(rv.state_dict())
    assert len(rv2) == 4

    # 2. Zero-loss TriEye depth description + crosshair drawing + lossless PNG encoding
    d_wall = np.zeros((GRID_H, GRID_W), dtype=np.float32)
    d_wall[:, 8:] = 1.2
    d_wall[:, :4] = -0.8
    secs, open_idx, margin = depth_sectors(d_wall)
    assert open_idx == 0 and margin > 1.0
    desc, info = describe_tri_eye_state(d_wall, loop_sim=0.96, stuck_ticks=20)
    assert info["open_idx"] == 0 and "FAR_LEFT" in desc and "STUCK/LOOPING" in desc

    img = np.zeros((360, 480, 3), dtype=np.uint8)
    over = draw_policy_crosshair(img, 0.5, 0.5)
    assert over.shape == img.shape and int(over[:, :, 0].max()) >= 250
    b64_png = encode_rgb_b64(over, png=True)
    assert b64_png.startswith("iVBOR")  # lossless PNG signature!

    # 3. H6 purity check on build_correct_prompt and nav_graph.py
    for game in ("sm64", "doom"):
        brief = load_cfg(game)["brief"].strip()
        p = build_correct_prompt(game)
        assert brief in p
        shared = p.replace(brief, "").lower()
        for leaked in ("castle", "painting", "mario", "bowser", "goomba", "doom", "fists", "shotgun", "rocket", "frag"):
            assert leaked not in shared, f"H6 violation: {leaked!r} in build_correct_prompt"
    ng_src = (Path(__file__).resolve().parents[1] / "brain" / "nav_graph.py").read_text().lower()
    for bad_w in ("mario", "peach", "bowser", "bob-omb", "lakitu", "koopa", "goomba", "doom"):
        assert bad_w not in ng_src, f"H6 violation: {bad_w!r} in nav_graph.py"


def test_cortex_evolve_landmarks_sandbox_compiler_and_h6_purity():
    import copy
    import math
    from couch.brain.evolve_env import (
        LandmarkBank,
        SkillObs,
        SkillRunner,
        TrajectoryBank,
        compile_trajectories_into_cortex,
        detect_moving_object,
        render_annotated_frame,
        validate_skill_code,
    )
    from scripts.evolve import build_scientist_system_prompt, prune_messages_for_128k

    rng = np.random.default_rng(77)

    # 1. LandmarkBank exact DINOv3 patch recovery + save/load roundtrip
    p = rng.normal(size=(GRID_H, GRID_W, 768)).astype(np.float32)
    target_vec = rng.normal(size=768).astype(np.float32)
    target_vec /= np.linalg.norm(target_vec)
    p[4:7, 15:18] = target_vec  # centered around r=5 (y≈0.37), c=16 (x≈0.825)
    p /= np.maximum(np.linalg.norm(p, axis=-1, keepdims=True), 1e-6)
    p_flat = p.reshape(GRID_H * GRID_W, 768)
    cls_u = rng.normal(size=768).astype(np.float32)
    cls_u /= np.linalg.norm(cls_u)
    dep = np.zeros((GRID_H, GRID_W), dtype=np.float32)
    dep[5, 16] = -0.6

    lb = LandmarkBank()
    r_reg = lb.register("goal_arch", p_flat, cls_u, x=0.82, y=0.36, radius=1, note="v1")
    assert r_reg["ok"] and r_reg["views"] == 1
    found, sim, lx, ly, ld = lb.locate("goal_arch", p_flat, dep, thr=0.75)
    assert found and sim > 0.95 and abs(lx - 0.825) < 0.08 and abs(ly - 0.367) < 0.08
    assert lb.scene_sim("goal_arch", cls_u) > 0.99
    assert not lb.locate("nonexistent_lm", p_flat, dep)[0]

    with tempfile.TemporaryDirectory() as td:
        lp = Path(td) / "lm.pt"
        lb.save(lp)
        lb2 = LandmarkBank()
        assert lb2.load(lp) == 1
        assert lb2.locate("goal_arch", p_flat, dep)[0]
        assert lb2.delete("goal_arch") and len(lb2) == 0

    # 2. detect_moving_object ignores HUD & feet while locating real motion spike
    dp = np.full((GRID_H, GRID_W, 768), 0.01, dtype=np.float32)
    dp[0, 5] = 5.0   # HUD row -> masked out
    dp[13, 10] = 5.0  # avatar feet -> masked out
    dp[6, 4] = 2.0    # real moving object at x=0.225, y=0.433
    m_f, m_st, mx, my, _ = detect_moving_object(dp.reshape(GRID_H * GRID_W, 768), dep, ratio_thr=2.0)
    assert m_f and m_st > 5.0 and abs(mx - 0.225) < 0.06 and abs(my - 0.433) < 0.08

    # 3. SkillRunner sandbox enforcement + dry-run validation + safe runtime fallback
    assert not validate_skill_code("import os\nclass Skill:\n  def act(self, obs): return (0,0,[])")[0]
    assert not validate_skill_code("class Skill:\n  def act(self, obs): return obs.__class__")[0]
    assert not validate_skill_code("class Skill:\n  def act(self, obs): return open('/etc/passwd')")[0]

    good_code = """
import math
class Skill:
    def reset(self, body_id: int):
        self.t = 0
    def act(self, obs):
        self.t += 1
        if not hasattr(self, "seen"):
            self.seen = 0
        f, s, lx, ly, _ = obs.locate("goal_arch")
        if f:
            vx, vy = obs.steer_toward(lx, ly, 1.0)
            return vx, vy, ["A"]
        _ = obs.sim_ago(5.0)
        vx, vy = obs.steer_toward(obs.novel_x, 0.5, 0.9)
        return vx, vy, []
"""
    runner = SkillRunner(good_code)
    s_obs = SkillObs(
        body_id=0, tick=20, stage_ticks=10,
        p_norm=p_flat, cls_norm=cls_u, depth=dep, dp=dp.reshape(GRID_H * GRID_W, 768),
        cortex_v=np.array([0.1, 0.8], dtype=np.float32), cortex_btn_probs={"A": 0.9, "B": 0.05},
        allowed_buttons=("A", "B"), phi=2.5, d_phi=0.1, haz=0.05, loop_sim=0.4, loop_ticks=0,
        sim4=0.6, view_nov=0.3, n_places=4, place_dead=0.0, is_fade=False, bright_menu=False,
        text_box=False, stage_hud=True, obj_total=0.0, prog_total=1.0, hurt=0.0, dead=False,
        health_vis=False, health_val=-1.0, active_goal="GOAL", landmarks=lb, rng=rng,
        novelty_map=np.ones((GRID_H, GRID_W), dtype=np.float32) * 0.5,
        recent_phi=[1.0, 1.5, 2.0, 2.5], cls_hist_1hz=[cls_u],
    )
    vx, vy, btns, fb = runner.step_body(0, s_obs, {"A", "B"})
    assert (not fb) and vx > 0.5 and vy == 1.0 and btns == ["A"]
    assert s_obs.sim_ago(1.0) > 0.99 and s_obs.phi_trend > 0.5

    # Runtime exception inside Skill.act falls back cleanly to CortexNet
    bad_rt = """
class Skill:
    def reset(self, body_id): self.n = 0
    def act(self, obs):
        if obs.tick == 20:
            raise ValueError("boom")
        return 0.0, 0.0, []
"""
    ok_b, _ = runner.load(bad_rt)
    assert ok_b
    vx, vy, btns, fb = runner.step_body(0, s_obs, {"A", "B"})
    assert fb and len(runner.last_errors) == 1

    # 4. Annotated frame rendering
    ann = render_annotated_frame(np.zeros((360, 480, 3), dtype=np.uint8), 7, {"body": 0, "t": 20, "phi": 2.5}, lb.locate_all(p_flat, dep), (m_f, m_st, mx, my, 0.0))
    assert ann.shape == (360, 480, 3) and int(ann[:, :, 1].max()) >= 250

    # 5. TrajectoryBank + H3 Neural Compiler gradient step
    with tempfile.TemporaryDirectory() as td:
        tb = TrajectoryBank(Path(td) / "trajs")
        L, nb = 80, 4
        net = CortexNet(n_buttons=nb)
        net_ref = copy.deepcopy(net).eval()
        opt = torch.optim.AdamW(net.parameters(), lr=1e-4)
        tensors = {
            "p": torch.randn(L, GRID_H * GRID_W, 768, dtype=torch.float16),
            "cls": torch.randn(L, 768, dtype=torch.float16),
            "depth_map": torch.randn(L, 4, GRID_H, GRID_W, dtype=torch.float16),
            "vj_grid": torch.randn(L, 1024, 8, 8, dtype=torch.float16),
            "vj_pool": torch.randn(L, 1024, dtype=torch.float16),
            "vis_map": torch.zeros(L, 1, GRID_H, GRID_W, dtype=torch.float16),
            "prev_act": torch.zeros(L, net.act_dim, dtype=torch.float32),
            "phys": torch.zeros(L, 6, dtype=torch.float32),
            "goal_emb": torch.zeros(L, GOAL_DIM, dtype=torch.float32),
            "mem_tok": torch.randn(L, MEM_DIM, dtype=torch.float16),
            "resets": np.zeros(L, dtype=bool),
            "act_v": np.zeros((L, 2), dtype=np.float32),
            "act_cell": np.zeros(L, dtype=np.int64),
            "act_btn": np.zeros((L, nb), dtype=np.float32),
            "mot_tgt": np.zeros((L, 2), dtype=np.float32),
            "phi_tgt": np.zeros(L, dtype=np.float32),
            "haz_tgt": np.zeros(L, dtype=np.float32),
            "tick_w": np.ones(L, dtype=np.float32),
            "btn_w": np.ones((L, nb), dtype=np.float32),
        }
        tb.add("win", 100.0, L, tensors, tag="t0")
        assert len(tb) == 1
        cs = compile_trajectories_into_cortex(
            net, net_ref, opt, tb, torch.ones(nb, dtype=torch.bool), torch.device("cpu"), rng, steps=2, batch_size=2, seq_len=32
        )
        assert cs["steps"] == 2 and math.isfinite(cs["stick"]) and math.isfinite(cs["kl"])

    # 6. prune_messages_for_128k keeps latest PNGs and never orphans tool messages
    msgs = [{"role": "system", "content": "sys"}]
    for k in range(5):
        msgs.append({"role": "assistant", "content": "x" * 200, "tool_calls": [{"id": f"c{k}", "type": "function", "function": {"name": "view_frames", "arguments": "{}"}}]})
        msgs.append({"role": "tool", "tool_call_id": f"c{k}", "content": "{}"})
        msgs.append({"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}}]})
    pruned = prune_messages_for_128k(msgs, keep_images=2, max_text_chars=100000)
    imgs_left = sum(1 for m in pruned if isinstance(m.get("content"), list) for pt in m["content"] if pt.get("type") == "image_url")
    assert imgs_left == 2 and pruned[1]["role"] != "tool"

    # 7. Strict H6 purity on evolve_env.py and build_scientist_system_prompt
    ev_src = (Path(__file__).resolve().parents[1] / "brain" / "evolve_env.py").read_text().lower()
    for bad_w in ("mario", "peach", "bowser", "bob-omb", "lakitu", "koopa", "goomba", "doom", "elden", "fortnite"):
        assert bad_w not in ev_src, f"H6 violation: {bad_w!r} in evolve_env.py"
    for game in ("sm64", "doom"):
        brief = load_cfg(game)["brief"].strip()
        sp = build_scientist_system_prompt(game, ["A", "B"])
        assert brief in sp
        shared = sp.replace(brief, "").lower()
        for leaked in ("castle", "painting", "mario", "bowser", "goomba", "bob-omb", "doom", "fists", "shotgun", "rocket", "frag", "elden", "fortnite"):
            assert leaked not in shared, f"H6 violation: {leaked!r} in build_scientist_system_prompt"


def test_heterogeneous_multi_horizon_ar1_exact_on_policy_ratio():
    # Verify exact ratio == 1.0 across heterogeneous per-body/per-tick (rho, std_scale) AR(1) schedules!
    torch.manual_seed(7)
    B, T = 6, 16
    mu = torch.randn(B, T, 2) * 0.4
    log_std = torch.tensor([-1.5, -1.6])
    rho = torch.tensor([0.72, 0.72, 0.90, 0.90, 0.96, 0.96]).view(B, 1, 1).expand(B, T, 1)
    sc = torch.tensor([0.75, 0.75, 1.65, 1.65, 2.35, 2.35]).view(B, 1, 1).expand(B, T, 1)
    eps_prev = torch.zeros(B, T, 2)
    v_raw = torch.zeros(B, T, 2)
    lp_step = torch.zeros(B, T)
    ep = torch.zeros(B, 2)
    std_base = log_std.clamp(-2.1, -1.0).exp()
    for t in range(T):
        eps_prev[:, t] = ep
        rt = rho[:, t]
        sct = sc[:, t]
        innov = (1.0 - rt * rt).sqrt()
        ep_new = rt * ep + innov * (std_base * sct) * torch.randn(B, 2)
        v_raw[:, t] = mu[:, t] + ep_new
        lp_step[:, t] = ar1_gauss_log_prob(v_raw[:, t], mu[:, t], log_std, ep, rho=rt, std_scale=sct)
        ep = ep_new
    lp_seq = ar1_gauss_log_prob(v_raw, mu, log_std, eps_prev, rho=rho, std_scale=sc)
    ratio = (lp_seq - lp_step).exp()
    assert torch.allclose(ratio, torch.ones_like(ratio), atol=1e-5)


def test_lifelong_ngu_first_visit_decay_and_debias():
    from couch.brain.cortex import LifelongNGU

    rng = np.random.default_rng(7)
    ngu = LifelongNGU(n_bodies=2, cap=64, sim_thr=0.88)
    # 20 orthogonal visual places
    vecs = rng.normal(size=(20, 768)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    feats = rng.normal(size=(20, 1844)).astype(np.float32)

    # First visit to place 0 -> +2.0 and is_new=True
    o1 = ngu.step(vecs[0:2], feats[0:2], np.array([True, True]), np.array([True, True]), np.array([0.5, 0.5]), np.array([False, False]))
    assert o1["is_new"][0] and abs(float(o1["r_ngu"][0]) - 2.0) < 1e-4

    # Revisiting same place 0 in SAME life -> ZERO reward (anti-loop guarantee!)
    o2 = ngu.step(vecs[0:2], feats[0:2], np.array([True, True]), np.array([False, False]), np.array([0.5, 0.5]), np.array([False, False]))
    assert float(o2["r_ngu"][0]) == 0.0 and not o2["is_new"][0]

    # Stationary camera spin (sim4 >= 0.96) on existing place 1 in a fresh episode -> ZERO reward
    o_spin = ngu.step(vecs[0:2], feats[0:2], np.array([True, True]), np.array([True, True]), np.array([0.98, 0.98]), np.array([False, False]))
    assert float(o_spin["r_ngu"][0]) == 0.0

    # Visit place 0 across 30 lives while stuck -> flagged dead end, pays 0.0, and generates debias pairs vs rare places!
    for k in range(1, 15):
        ngu.step(np.stack([vecs[k], vecs[k]]), np.stack([feats[k], feats[k]]), np.array([True, False]), np.array([False, False]), np.array([0.4, 0.4]), np.array([False, False]))
    for _ in range(30):
        ngu.step(np.stack([vecs[0], vecs[1]]), np.stack([feats[0], feats[1]]), np.array([True, False]), np.array([True, False]), np.array([0.4, 0.4]), np.array([True, False]))
    o_dead = ngu.step(np.stack([vecs[0], vecs[1]]), np.stack([feats[0], feats[1]]), np.array([True, False]), np.array([True, False]), np.array([0.4, 0.4]), np.array([True, False]))
    assert bool(o_dead["is_dead_end"][0]) and float(o_dead["r_ngu"][0]) == 0.0
    deb = ngu.harvest_debias_pairs(rng, max_pairs=4)
    assert len(deb) == 4


def test_progress_archive_within_stage_stratified_pairs():
    from couch.brain.progress_judge import GlobalProgressArchive

    rng = np.random.default_rng(13)
    arch = GlobalProgressArchive(cap=100, dedup_thr=0.99)
    # 10 hub items (stage_hud=NO) and 10 active-stage items (stage_hud=YES)
    vecs = rng.normal(size=(20, 768)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    for i in range(20):
        st = "YES" if i >= 10 else "NO"
        arch.add_candidate({
            "feat": torch.randn(1844),
            "cls_u": vecs[i],
            "clip": [np.zeros((16, 16, 3), np.uint8)],
            "meta": f"stage_hud={st} prog=0",
        })
    pairs = arch.select_pairs(20, rng)
    assert len(pairs) == 20
    both_stage = sum(1 for a, b in pairs if "stage_hud=YES" in arch.items[a]["meta"] and "stage_hud=YES" in arch.items[b]["meta"])
    assert both_stage >= 10, f"Expected >=50% within-stage pairs, got {both_stage}/20"








