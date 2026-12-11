import numpy as np
import torch

from couch.adapter.base import CELLS
from couch.brain.uni import (
    OnlineHerBuffer,
    StratifiedSceneReplay,
    UniNet,
    VisualFrontierMemory,
    compute_awr_rl_loss,
    compute_online_her_loss,
    compute_stratified_compile_loss,
    compute_wm_loss,
    make_ema_copy,
)
from couch.brain.vge.field import GRID_H, GRID_W


def test_uni_net_wm_her_awr_compile_grads():
    torch.manual_seed(0)
    net = UniNet(n_buttons=3, n_stick=CELLS, d_dino=768, ch=32, h_dim=64, z_dim=32)
    ema = make_ema_copy(net)
    b, t_len = 2, 6
    p = torch.randn(b, t_len, GRID_H * GRID_W, 768) * 0.2
    dp = torch.zeros_like(p)
    cls = torch.randn(b, t_len, 768)
    dep = torch.randn(b, t_len, 4, GRID_H, GRID_W)
    d_raw = torch.rand(b, t_len, GRID_H, GRID_W) * 3.0
    pa = torch.zeros(b, t_len, 5)
    cells = torch.randint(0, CELLS, (b, t_len))
    held = torch.zeros(b, t_len)
    canh = torch.ones(b, t_len)
    btns = torch.zeros(b, t_len, 3)
    done = torch.zeros(b, t_len, dtype=torch.bool)
    allowed = torch.tensor([True, True, True])

    # 1. Asymmetric-Mask PPO + WM joint backward + causal empowerment
    roll = {
        "p": p, "dp": dp, "cls": cls, "dep": dep, "prev_act": pa,
        "cell": cells, "held": held, "can_hold": canh, "btn": btns,
        "old_lp_move": torch.full((b, t_len), -3.2),
        "old_lp_btn": torch.full((b, t_len, 3), -0.08),
        "on_pol": torch.ones(b, t_len),
        "adv": torch.full((b, t_len), -4.0) + torch.randn(b, t_len) * 0.1,
        "ret_ext": torch.full((b, t_len), -2.0),
        "ret_int": torch.zeros(b, t_len),
        "done": done, "beta": torch.full((b, t_len), 0.2),
        "h0": net.init_hidden(b, torch.device("cpu")),
    }
    l_awr, h_seq, _ = compute_awr_rl_loss(net, ema, roll, allowed)
    dz = torch.randn(b, t_len, net.wm_tgt_dim)
    r_ext = torch.zeros(b, t_len)
    l_wm, emp, _ = compute_wm_loss(net, h_seq, cells, btns, dz, r_ext, ~done)
    assert torch.isfinite(l_awr) and torch.isfinite(l_wm)
    assert emp.shape == (b, t_len) and float(emp.min()) >= 0.0
    (l_awr + 0.5 * l_wm).backward()
    for nm in ("conv1.0.weight", "gru.weight_hh", "stick_head.weight", "wm_act.0.weight", "v_ext_head.3.weight"):
        param = dict(net.named_parameters())[nm]
        assert param.grad is not None and float(param.grad.abs().max()) > 1e-6, f"Zero grad on {nm}"

    # Verify zero button explosion under negative advantage!
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3)
    for _ in range(8):
        opt.zero_grad()
        la, _, _ = compute_awr_rl_loss(net, ema, roll, allowed)
        la.backward()
        opt.step()
    with torch.no_grad():
        out = net(p[:, 0], dp[:, 0], cls[:, 0], dep[:, 0], roll["h0"])
        assert float(torch.sigmoid(out["btn_logits"]).mean()) < 0.15

    # 2. Online HER (prev_act strictly masked when has_goal=1!)
    net.zero_grad()
    her_b = {
        "p": p, "dp": dp, "cls": cls, "dep": dep, "d_raw": d_raw,
        "goal_p": p[:, -1], "goal_d": d_raw[:, -1],
        "cell": cells, "held": held, "can_hold": canh, "btn": btns,
        "weight": torch.ones(b, t_len),
    }
    l_her, _ = compute_online_her_loss(net, her_b, torch.zeros(768), allowed)
    assert torch.isfinite(l_her)
    l_her.backward()
    assert float(net.goal_net.conv[0].weight.grad.abs().max()) > 1e-6

    # 3. Stratified Compile
    net.zero_grad()
    cmp_b = {
        "p": p, "dp": dp, "cls": cls, "dep": dep, "prev_act": pa,
        "cell": cells, "held": held, "can_hold": canh, "btn": btns,
        "weight": torch.ones(b),
    }
    l_cmp, _ = compute_stratified_compile_loss(net, cmp_b, allowed)
    assert torch.isfinite(l_cmp)
    l_cmp.backward()

    # 4. World-Model 1-Step MPC Planner
    c_mpc, b_mpc = net.plan_mpc_action(
        torch.randn(net.h_dim), torch.randn(net.wm_tgt_dim), torch.randn(10, net.wm_tgt_dim),
        np.zeros(CELLS, dtype=np.int32), np.array([True, True, True]), np.random.default_rng(0),
    )
    assert 0 <= c_mpc < CELLS and b_mpc.shape == (3,)


def test_uni_memory_her_frontiers_and_stratified_replay():
    rng = np.random.default_rng(42)
    cls_mean = np.zeros(768, dtype=np.float32)

    her = OnlineHerBuffer(max_episodes=8, chunk_len=6)
    p = rng.normal(size=(24, GRID_H * GRID_W, 768)).astype(np.float16)
    c = rng.normal(size=(24, 768)).astype(np.float16)
    d = np.zeros((24, 4, GRID_H, GRID_W), dtype=np.float16)
    dr = np.zeros((24, GRID_H, GRID_W), dtype=np.float16)
    pad = np.zeros((24, 4), dtype=np.uint8)
    her.add_episode(p, c, d, dr, pad, np.ones(24, dtype=np.float32))
    hb = her.sample_batch(4, cls_mean, rng, torch.device("cpu"))
    assert hb is not None and hb["p"].shape == (4, 6, GRID_H * GRID_W, 768)

    # Zero-forgetting pure visual scene stratification
    rep = StratifiedSceneReplay(max_buckets=8, cap_per_bucket=4, sim_thr=0.35, chunk_len=6)
    v1 = rng.normal(size=768).astype(np.float32); v1 /= np.linalg.norm(v1)
    v2 = rng.normal(size=768).astype(np.float32); v2 -= (v2 @ v1) * v1; v2 /= np.linalg.norm(v2)
    rep.add_trajectory(p[:16], np.tile(v1, (16, 1)).astype(np.float16), d[:16], pad[:16], cls_mean)
    for _ in range(20):
        rep.add_trajectory(p[:16], np.tile(v2, (16, 1)).astype(np.float16), d[:16], pad[:16], cls_mean)
    assert rep.stats()["buckets"] == 2 and len(rep.buckets[0]) > 0

    # Outcome-prioritized universal frontier memory
    fm = VisualFrontierMemory(torch.device("cpu"), max_entries=8, vlm_url=None)
    rgb = np.zeros((64, 64, 3), dtype=np.uint8)
    f1, _ = fm.add_or_update(torch.from_numpy(p[:16]), torch.from_numpy(dr[:16]), np.tile(v1, (16, 1)), rgb, 0.0, torch.zeros(768), cls_mean)
    f2, _ = fm.add_or_update(torch.from_numpy(p[:16]), torch.from_numpy(dr[:16]), np.tile(v2, (16, 1)), rgb, 15.0, torch.zeros(768), cls_mean)
    assert f1 is not None and f2 is not None
    fm.record_act_try(f1, CELLS - 1)
    assert fm.get_act_tries(f1, CELLS)[-1] == 1
    assert fm.get_act_tries(f2, CELLS).sum() == 0
    assert fm.summary()["top"][0]["fid"] == f2  # Higher real outcome automatically ranks #1!
