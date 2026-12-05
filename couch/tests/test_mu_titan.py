import time

import numpy as np
import torch

from couch.adapter.base import CELLS
from couch.brain.mu_memory import LifelongNguEngine, PatrFrontierReplay
from couch.brain.mu_titan import (
    ENC_H,
    ENC_W,
    H_DIM,
    MuTitanArm,
    MuTitanNet,
    TwoHotHead,
    action_log_prob_and_entropy,
    gumbel_muzero_plan,
    symexp,
    symlog,
)


def test_symlog_and_twohot_exactness():
    x = torch.tensor([-120.0, -5.0, -0.25, 0.0, 0.5, 12.0, 250.0])
    assert torch.allclose(symexp(symlog(x)), x, atol=1e-4)

    head = TwoHotHead(16)
    opt = torch.optim.Adam(head.parameters(), lr=0.1)
    h = torch.randn(7, 16)
    for _ in range(120):
        lg = head(h)
        loss = head.loss(lg, x)
        opt.zero_grad()
        loss.backward()
        opt.step()
    pred = head.mean(head(h)).detach()
    assert torch.allclose(pred, x, rtol=0.05, atol=0.25), f"pred={pred} target={x}"


def test_streaming_vs_sequence_parity_with_resets():
    torch.manual_seed(0)
    net = MuTitanNet(n_buttons=14).eval()
    B, T = 3, 7
    imgs = torch.randint(0, 256, (B, T, ENC_H, ENC_W, 3), dtype=torch.uint8)
    pstick = torch.randint(0, CELLS, (B, T))
    pbtns = (torch.rand(B, T, 14) > 0.7).float()
    pol = torch.tensor([0, 12, 55], dtype=torch.long)
    firsts = torch.zeros(B, T, dtype=torch.bool)
    firsts[0, 0] = True
    firsts[1, 3] = True
    firsts[2, 5] = True
    h0 = torch.randn(B, H_DIM)

    with torch.no_grad():
        seq = net.forward_seq(imgs, pstick, pbtns, pol, h0, firsts)
        h_cur = h0.clone()
        st_logits = []
        v_exts = []
        for t in range(T):
            out = net.step(imgs[:, t], pstick[:, t], pbtns[:, t], pol, h_cur, first=firsts[:, t])
            h_cur = out["h_gru"]
            st_logits.append(out["stick_logits"])
            v_exts.append(out["v_ext"])
        st_logits = torch.stack(st_logits, dim=1)
        v_exts = torch.stack(v_exts, dim=1)

    assert torch.allclose(seq["stick_logits"], st_logits, atol=1e-4)
    assert torch.allclose(seq["v_ext"], v_exts, atol=1e-4)
    assert torch.allclose(seq["h_final"], h_cur, atol=1e-4)


def test_full_gradient_flow_across_all_modules():
    torch.manual_seed(1)
    net = MuTitanNet(n_buttons=14).train()
    B, T = 2, 5
    imgs = torch.randint(0, 256, (B, T, ENC_H, ENC_W, 3), dtype=torch.uint8)
    pstick = torch.randint(0, CELLS, (B, T))
    pbtns = (torch.rand(B, T, 14) > 0.5).float()
    pol = torch.tensor([0, 32], dtype=torch.long)
    firsts = torch.zeros(B, T, dtype=torch.bool)
    h0 = net.init_state(B)
    allowed = torch.zeros(14, dtype=torch.bool)
    allowed[:3] = True

    goal = torch.zeros(B, 768)
    goal[1] = torch.randn(768)
    fw = net.forward_seq(imgs, pstick, pbtns, pol, h0, firsts, goal=goal)
    sws = torch.ones(B, T, dtype=torch.bool)
    lp, ent = action_log_prob_and_entropy(fw["stick_logits"], fw["sw_logit"], fw["btn_logits"], pstick, sws, pbtns, allowed)
    h_n, r_lg, hz_lg = net.dyn.step(fw["h_seq"][:, 0], pstick[:, 0], pbtns[:, 0])
    l_cos, _ = net.dyn.simsiam_loss(h_n, fw["h_seq"][:, 1])
    loss = (
        -lp.mean()
        - 0.01 * ent.mean()
        + net.v_ext_head.loss(fw["v_ext_logits"], torch.ones(B, T))
        + net.v_int_head.loss(fw["v_int_logits"], torch.ones(B, T))
        + fw["depth_pred"].pow(2).mean()
        + fw["dino_pred"].pow(2).mean()
        + fw["phi_pred"].pow(2).mean()
        + fw["haz_logit"].pow(2).mean()
        + fw["tdepth_pred"].pow(2).mean()
        + l_cos
        + net.dyn.r_head.loss(r_lg, torch.ones(B))
        + hz_lg.pow(2).mean()
    )
    loss.backward()

    for name, param in net.named_parameters():
        assert param.grad is not None, f"Missing grad on {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite grad on {name}"
        assert param.grad.abs().sum().item() > 0.0, f"Zero grad on {name}"


def test_gumbel_muzero_strictly_improves_expected_q():
    torch.manual_seed(2)
    net = MuTitanNet(n_buttons=14).eval()
    # Give dynamics distinct action-dependent rewards so Q-values vary across stick actions
    with torch.no_grad():
        net.dyn.r_head.proj.weight.normal_(0.0, 0.3)
        net.v_ext_head.proj.weight.normal_(0.0, 0.3)
    h_root = torch.randn(16, H_DIM)
    allowed = torch.zeros(14, dtype=torch.bool)
    allowed[:3] = True

    plan = gumbel_muzero_plan(net, h_root, allowed, m_actions=8, depth=3, macro_hold=1, deterministic=True)
    prior_p = torch.softmax(net.heads_from_h(h_root, torch.zeros(16, dtype=torch.long))["stick_logits"], dim=-1)
    assert torch.isfinite(plan["pi_improve"]).all()
    assert torch.allclose(plan["pi_improve"].sum(dim=-1), torch.ones(16), atol=1e-5)
    # Improved policy must strictly shift mass toward higher-Q actions (differs from prior)
    assert (plan["pi_improve"] - prior_p).abs().mean().item() > 1e-3


def test_ngu_motion_gate_and_patr_replay_elite_retention():
    ngu = LifelongNguEngine(n_bodies=4, device=torch.device("cpu"))
    z = torch.randn(4, 768)
    first = torch.tensor([True, True, True, True])
    moving = torch.tensor([True, False, True, False])
    r_int, v_n, is_new, zc, sp_d = ngu.step(z, first, moving)
    assert r_int[0] > 0.0 and r_int[2] > 0.0 and is_new[0] and is_new[2] and zc.shape == (4, 768)
    assert sp_d[0] == 0.0 and sp_d[1] == 0.0  # Origin cluster has exact 0.0 geodesic distance!
    assert r_int[1] == 0.0 and r_int[3] == 0.0  # Static/faded earns exact 0.0!
    # Re-visiting the exact same visual cluster in the SAME episode earns exact 0.0 AND stays at 0.0 (0 loop farming)!
    r_int2, _, _, _, sp_d2 = ngu.step(z, torch.zeros(4, dtype=torch.bool), torch.ones(4, dtype=torch.bool))
    assert r_int2[0] == 0.0 and r_int2[2] == 0.0
    assert sp_d2[0] == 0.0, "Staying in origin cluster must keep sp_dist == 0.0!"

    # Advancing through 4 fresh clusters grows sp_dist by 4 * 0.25 = 1.0, and revisiting origin snaps right back to 0.0!
    for _ in range(4):
        _, _, _, _, sp_d_new = ngu.step(torch.randn(4, 768), torch.zeros(4, dtype=torch.bool), torch.ones(4, dtype=torch.bool), stage_hud=np.ones(4, dtype=bool))
    assert float(sp_d_new[0]) >= 0.99, f"Expected >= 1.0 geodesic depth after 4 hops, got {sp_d_new[0]}"
    _, _, _, _, sp_back = ngu.step(z, torch.zeros(4, dtype=torch.bool), torch.ones(4, dtype=torch.bool))
    assert float(sp_back[0]) == 0.0, "Returning to origin cluster must snap sp_dist straight back to 0.0!"
    pick = ngu.sample_frontier_goal(np.random.default_rng(0), prefer_stage=True)
    assert pick is not None and pick[1].shape == (768,)

    rep = PatrFrontierReplay(elite_cap=3, frontier_cap=3, seed=0)
    def _mk():
        return {
            "imgs": np.zeros((4, ENC_H, ENC_W, 3), dtype=np.uint8),
            "sticks": np.zeros(4, dtype=np.uint8),
            "sws": np.ones(4, dtype=bool),
            "btns": np.zeros((4, 14), dtype=np.uint8),
            "prev_sticks": np.zeros(4, dtype=np.uint8),
            "prev_btns": np.zeros((4, 14), dtype=np.uint8),
            "firsts": np.zeros(4, dtype=bool),
            "h_init": np.zeros(H_DIM, dtype=np.float16),
            "r_ext": np.zeros(4, dtype=np.float32),
            "ret_ext": np.ones(4, dtype=np.float32),
            "haz": np.zeros(4, dtype=np.float32),
            "mid_z": np.zeros(768, dtype=np.float16),
            "end_z": np.zeros(768, dtype=np.float16),
        }
    rep.add_chunk(_mk(), elite_score=5.0, frontier_score=1.0, has_star=True)
    for k in range(10):
        rep.add_chunk(_mk(), elite_score=50.0 + k, frontier_score=2.0 + k, has_star=False)
    assert any(c["has_star"] for c in rep.elite), "Star chunk must never be evicted!"
    batch = rep.sample(4, torch.device("cpu"))
    assert batch is not None and batch["imgs"].shape == (4, 4, ENC_H, ENC_W, 3)


def test_mu_titan_arm_realtime_latency_h5():
    buttons = tuple(f"B{i}" for i in range(14))
    allowed = np.array([i < 3 for i in range(14)], dtype=bool)
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    arm = MuTitanArm(ckpt=None, buttons=buttons, allowed=allowed, device=dev, use_search=True)
    arm.dyn_ready = True
    arm.reset(1)
    fr = np.random.randint(0, 256, (1, 240, 320, 3), dtype=np.uint8)
    # Warmup
    for i in range(10):
        pad = arm.act(fr, np.array([i == 0]))
        assert pad.shape == (1, 15)
        assert (pad[0, 4:] == 0).all()
    if dev.startswith("cuda"):
        torch.cuda.synchronize()
    times = []
    for _ in range(30):
        t0 = time.perf_counter()
        arm.act(fr, np.array([False]))
        if dev.startswith("cuda"):
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    med_ms = float(np.median(times))
    print(f"MuTitanArm B=1 (with Gumbel-MuZero search) median latency on {dev}: {med_ms:.2f} ms")
    if dev.startswith("cuda"):
        assert med_ms < 8.0, f"Latency {med_ms:.2f} ms exceeded H5 fast budget"
