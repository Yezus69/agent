import numpy as np
import torch

from couch.brain.triad.memory import EpisodicWorkingMemory, GRID_H, GRID_W, MODES, PatchTracker, PixelOutcomeSensor
from couch.brain.triad.system1 import (
    TriadNet,
    apply_goal_dropout,
    build_visual_patch_her_batch,
    compute_triad_losses,
    compute_triad_sequence_loss,
    mode_directional_prior,
)
from couch.brain.triad.system2 import BeliefLog, parse_system2_json, render_grounded_frame


def test_triad_net_all_params_receive_gradients():
    torch.manual_seed(0)
    net = TriadNet(n_buttons=3, d_dino=768, ch=32, h_dim=64)
    b = 4
    batch = {
        "p": torch.randn(b, GRID_H * GRID_W, 768),
        "dp": torch.randn(b, GRID_H * GRID_W, 768) * 0.1,
        "cls": torch.randn(b, 768),
        "depth_map": torch.randn(b, 4, GRID_H, GRID_W),
        "mem_maps": torch.rand(b, 3, GRID_H, GRID_W),
        "m_scene": torch.rand(b, 12),
        "goal_hm": torch.softmax(torch.randn(b, GRID_H * GRID_W), dim=-1).view(b, GRID_H, GRID_W),
        "has_goal": torch.tensor([1.0, 0.0, 1.0, 0.0]),
        "mode_idx": torch.tensor([0, 1, 2, 5]),
        "h_prev": torch.randn(b, 64) * 0.5,
        "ptr_weight": torch.ones(b),
        "tgt_xy": torch.rand(b, 2),
        "q_weight": torch.ones(b),
        "tgt_patch_idx": torch.randint(0, GRID_H * GRID_W, (b,)),
        "q_target": torch.randn(b),
        "ret": torch.randn(b),
        "motor_weight": torch.ones(b),
        "exec_v": torch.randn(b, 2).clamp(-1, 1),
        "prior_v": torch.randn(b, 2).clamp(-1, 1),
        "exec_btn": (torch.rand(b, 3) > 0.5).float(),
    }
    allowed = torch.tensor([True, True, True])
    loss, stats = compute_triad_losses(net, batch, allowed)
    assert torch.isfinite(loss)
    loss.backward()

    # Every trainable network parameter (except self-supervised J & logstd) must have non-zero finite grad
    skip = {"J", "stick_logstd"}
    zero_grad = []
    for name, p in net.named_parameters():
        if name in skip or not p.requires_grad:
            continue
        assert p.grad is not None, f"Missing grad on {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad on {name}"
        if float(p.grad.abs().max()) == 0.0:
            zero_grad.append(name)
    assert not zero_grad, f"Zero gradients on submodules: {zero_grad}"
    assert stats["tot"] > 0.0


def test_patch_tracker_fast_forward_eliminates_lag_drift():
    torch.manual_seed(1)
    dev = torch.device("cpu")
    tracker = PatchTracker(n=1, device=dev, ring_len=16)

    # Create a distinctive landmark token that moves across the frame over 5 ticks
    base = torch.randn(1, GRID_H, GRID_W, 768) * 0.25
    landmark = torch.randn(768)
    landmark = landmark / landmark.norm()
    dep = torch.zeros(1, GRID_H, GRID_W)

    positions = [(7, 4), (7, 6), (7, 8), (7, 10), (7, 12)]
    for t, (r, c) in enumerate(positions, start=1):
        p = base.clone()
        p[0, r - 1 : r + 2, c - 1 : c + 2] = landmark * 3.0
        tracker.push_and_track(t, p.view(1, -1, 768), dep, np.array([t == 1]))

    # Bind late at t=5 referencing frame t=1 where landmark was at (7, 4)
    x_req = (4 + 0.5) / GRID_W
    y_req = (7 + 0.5) / GRID_H
    ok = tracker.bind_subgoal(0, req_tick=1, mode_str="APPROACH", x=x_req, y=y_req, commit_s=3.0)
    assert ok
    # Fast-forward must land near (7, 12), NOT stale (7, 4)!
    assert abs(tracker.cur_r[0] - 7.0) < 1.2
    assert abs(tracker.cur_c[0] - 12.0) < 1.5
    assert tracker.conf[0] > 0.85


def test_episodic_working_memory_flags_locked_door_patch():
    torch.manual_seed(2)
    dev = torch.device("cpu")
    mem = EpisodicWorkingMemory(n=1, device=dev, cap=32)

    cls_lobby = torch.randn(768)
    cls_lobby = cls_lobby / cls_lobby.norm()
    door_patch = torch.randn(768)
    door_patch = door_patch / door_patch.norm()

    mem.write_slot(0, tick=50, cls_u=cls_lobby, patch_u=door_patch, outcome="DIALOG_LOCKED", force=True)

    # 200 ticks later, same lobby view with the locked door at (6, 14)
    grid = torch.randn(1, GRID_H, GRID_W, 768)
    grid = grid / grid.norm(dim=-1, keepdim=True)
    grid[0, 6, 14] = door_patch
    maps, summary = mem.query(tick=250, cls_u=cls_lobby[None], desc_grid=grid)

    assert float(maps[0, 0, 6, 14]) > 0.85  # bad_map strongly marks locked door!
    assert float(maps[0, 0, 2, 2]) < 0.25   # unrelated patch stays clean
    assert float(summary[0, 0]) > 0.95      # familiarity recognizes lobby


def test_system2_json_parsing_and_belief_log():
    raw = (
        '<think>Door had 3-star sign and gave locked dialog. Should turn left to find 0-star door.</think>\n'
        '{"scene":"castle lobby facing 3-star door","mode":"RETREAT","x":0.15,"y":0.60,'
        '"commit_s":3.0,"target_desc":"open lobby floor left","dead_end":"3-star door is locked",'
        '"discovery":"","objective":""}'
    )
    out = parse_system2_json(raw)
    assert out["ok"]
    assert out["mode"] == "RETREAT"
    assert abs(out["x"] - 0.15) < 1e-6
    assert "3-star" in out["dead_end"]

    bl = BeliefLog()
    bl.update_from_reply(out)
    bl.update_from_reply(out)  # dedupe check
    assert len(bl.dead_ends) == 1

    # Verify coordinate ruler rendering works cleanly
    b64 = render_grounded_frame(np.zeros((240, 320, 3), dtype=np.uint8), draw_grid=True, prev_xy=(0.7, 0.5), prev_failed=True)
    assert len(b64) > 500


def test_mode_directional_prior_sanity():
    vx, vy = mode_directional_prior(
        np.array([0.85, 0.15, 0.50, 0.50]),
        np.array([0.40, 0.40, 0.50, 0.50]),
        np.array([0, 0, 4, 6]),  # APPROACH right, APPROACH left, SCAN_LEFT, RETREAT
        np.array([True, True, True, True]),
        np.array([1.0, -1.0, 1.0, -1.0]),
    )
    assert vx[0] > 0.5 and vy[0] > 0.0
    assert vx[1] < -0.5 and vy[1] > 0.0
    assert vx[2] < -0.8
    assert vy[3] < -0.5


def test_sequence_bptt_trains_gru_weight_hh_from_zero_init():
    torch.manual_seed(3)
    net = TriadNet(n_buttons=3, d_dino=768, ch=32, h_dim=64)
    b, t_len = 2, 4
    seq = {
        "p": torch.randn(b, t_len, GRID_H * GRID_W, 768),
        "dp": torch.randn(b, t_len, GRID_H * GRID_W, 768) * 0.1,
        "cls": torch.randn(b, t_len, 768),
        "depth_map": torch.randn(b, t_len, 4, GRID_H, GRID_W),
        "mem_maps": torch.rand(b, t_len, 3, GRID_H, GRID_W),
        "m_scene": torch.rand(b, t_len, 12),
        "goal_hm": torch.softmax(torch.randn(b, t_len, GRID_H * GRID_W), dim=-1).view(b, t_len, GRID_H, GRID_W),
        "has_goal": torch.ones(b, t_len),
        "mode_idx": torch.zeros(b, t_len, dtype=torch.long),
        "h_init": net.init_hidden(b, torch.device("cpu")),
        "done": torch.zeros(b, t_len, dtype=torch.bool),
        "ptr_weight": torch.ones(b, t_len),
        "tgt_xy": torch.rand(b, t_len, 2),
        "q_weight": torch.ones(b, t_len),
        "tgt_patch_idx": torch.randint(0, GRID_H * GRID_W, (b, t_len)),
        "q_target": torch.randn(b, t_len),
        "ret": torch.randn(b, t_len),
        "motor_weight": torch.ones(b, t_len),
        "exec_v": torch.randn(b, t_len, 2).clamp(-1, 1),
        "prior_v": torch.randn(b, t_len, 2).clamp(-1, 1),
        "exec_btn": (torch.rand(b, t_len, 3) > 0.5).float(),
    }
    loss, _ = compute_triad_sequence_loss(net, seq, torch.tensor([True, True, True]))
    loss.backward()
    assert net.gru.weight_hh.grad is not None
    assert float(net.gru.weight_hh.grad.abs().max()) > 1e-6


def test_mode_directional_prior_lower_foreground_retreats():
    vx, vy = mode_directional_prior(
        np.array([0.50, 0.50]),
        np.array([0.40, 0.92]),
        np.array([0, 0]),
        np.array([False, False]),
        np.array([1.0, 1.0]),
    )
    assert vy[0] > 0.4
    assert vy[1] < -0.5


def test_ptr_auto_masked_when_has_goal_and_goal_dropout_compiles():
    torch.manual_seed(4)
    net = TriadNet(n_buttons=3, d_dino=768, ch=32, h_dim=64)
    b, t_len = 2, 4
    seq = {
        "p": torch.randn(b, t_len, GRID_H * GRID_W, 768),
        "dp": torch.randn(b, t_len, GRID_H * GRID_W, 768) * 0.1,
        "cls": torch.randn(b, t_len, 768),
        "depth_map": torch.randn(b, t_len, 4, GRID_H, GRID_W),
        "mem_maps": torch.rand(b, t_len, 3, GRID_H, GRID_W),
        "m_scene": torch.rand(b, t_len, 12),
        "goal_hm": torch.softmax(torch.randn(b, t_len, GRID_H * GRID_W), dim=-1).view(b, t_len, GRID_H, GRID_W),
        "has_goal": torch.ones(b, t_len),
        "mode_idx": torch.full((b, t_len), 6, dtype=torch.long),
        "h_init": net.init_hidden(b, torch.device("cpu")),
        "done": torch.zeros(b, t_len, dtype=torch.bool),
        "ptr_weight": torch.ones(b, t_len),
        "tgt_xy": torch.full((b, t_len, 2), 0.90),
        "q_weight": torch.zeros(b, t_len),
        "tgt_patch_idx": torch.zeros(b, t_len, dtype=torch.long),
        "q_target": torch.zeros(b, t_len),
        "ret": torch.zeros(b, t_len),
        "motor_weight": torch.ones(b, t_len),
        "exec_v": torch.zeros(b, t_len, 2),
        "prior_v": torch.zeros(b, t_len, 2),
        "exec_btn": torch.zeros(b, t_len, 3),
    }
    _, st_guided = compute_triad_sequence_loss(net, seq, torch.tensor([True, True, True]))
    assert st_guided["ptr"] == 0.0  # never cheat via ghm!

    dropped = apply_goal_dropout(seq, drop_prob=1.0, rng=np.random.default_rng(0))
    assert float(dropped["has_goal"].abs().max()) == 0.0
    assert float(dropped["goal_hm"].abs().max()) == 0.0
    assert float(dropped["prior_v"][:, :, 1].mean()) < -0.4  # tgt_xy y=0.90 retreats in solo prior!
    net.zero_grad()
    loss_d, st_d = compute_triad_sequence_loss(net, dropped, torch.tensor([True, True, True]))
    assert st_d["ptr"] > 0.0
    loss_d.backward()
    assert float(net.ptr_auto.weight.grad.abs().max()) > 1e-6


def test_visual_patch_her_tracks_1_5s_landmark_and_preserves_critic():
    torch.manual_seed(5)
    net = TriadNet(n_buttons=3, d_dino=768, ch=32, h_dim=64)
    b, t_len = 2, 16
    landmark = torch.randn(768)
    landmark = landmark / landmark.norm()
    p = torch.randn(b, t_len, GRID_H, GRID_W, 768) * 0.2
    cls = torch.randn(b, t_len, 768)
    # Body 0 moves cleanly toward landmark sliding from row 3 -> row 11 over 1.5s
    for t in range(t_len):
        r = int(round(3 + (8.0 * t) / (t_len - 1)))
        p[0, t, max(0, r - 1) : min(GRID_H, r + 2), 9:12] = landmark * 3.0
    cls[0, 0] = torch.randn(768)
    cls[0, -1] = -cls[0, 0]  # moved strongly

    seq = {
        "p": p.view(b, t_len, GRID_H * GRID_W, 768),
        "dp": torch.zeros(b, t_len, GRID_H * GRID_W, 768),
        "cls": cls,
        "depth_map": torch.zeros(b, t_len, 4, GRID_H, GRID_W),
        "mem_maps": torch.zeros(b, t_len, 3, GRID_H, GRID_W),
        "m_scene": torch.zeros(b, t_len, 12),
        "goal_hm": torch.zeros(b, t_len, GRID_H, GRID_W),
        "has_goal": torch.zeros(b, t_len),
        "mode_idx": torch.zeros(b, t_len, dtype=torch.long),
        "h_init": net.init_hidden(b, torch.device("cpu")),
        "done": torch.zeros(b, t_len, dtype=torch.bool),
        "ptr_weight": torch.ones(b, t_len),
        "tgt_xy": torch.full((b, t_len, 2), 0.5),
        "q_weight": torch.ones(b, t_len),
        "tgt_patch_idx": torch.zeros(b, t_len, dtype=torch.long),
        "q_target": torch.ones(b, t_len),
        "ret": torch.zeros(b, t_len),
        "motor_weight": torch.ones(b, t_len),
        "exec_v": torch.full((b, t_len, 2), 0.4),
        "prior_v": torch.zeros(b, t_len, 2),
        "exec_btn": torch.zeros(b, t_len, 3),
    }
    her_b = build_visual_patch_her_batch(seq, net.xy_grid, idx_a=0)
    assert her_b is not None
    assert float(her_b["has_goal"].min()) == 1.0
    assert float(her_b["ptr_weight"].abs().max()) == 0.0
    assert float(her_b["val_weight"].abs().max()) == 0.0
    # Heatmap must start high (row ~3) and arrive low (row ~11)
    hm0 = her_b["goal_hm"][0, 0]
    hm15 = her_b["goal_hm"][0, -1]
    r0 = int(hm0.argmax() // GRID_W)
    r15 = int(hm15.argmax() // GRID_W)
    assert r0 <= 5 and r15 >= 9

    net.zero_grad()
    loss_h, st_h = compute_triad_sequence_loss(net, her_b, torch.tensor([True, True, True]))
    assert st_h["ptr"] == 0.0 and st_h["val"] == 0.0 and st_h["stk"] > 0.0
    loss_h.backward()
    assert net.value_head[0].weight.grad is None or float(net.value_head[0].weight.grad.abs().max()) == 0.0
    assert float(net.stick_res.weight.grad.abs().max()) > 1e-6


def test_patch_tracker_retreat_and_fade_scene_changed():
    dev = torch.device("cpu")
    tracker = PatchTracker(n=1, device=dev, ring_len=8)
    assert tracker.bind_subgoal(0, req_tick=1, mode_str="RETREAT", x=0.50, y=0.80, commit_s=4.0)
    assert tracker.commit_ticks[0] <= 25
    out = tracker.push_and_track(2, torch.randn(1, GRID_H * GRID_W, 768), torch.zeros(1, GRID_H, GRID_W), np.array([False]))
    assert out["ty"][0] > 0.88 and not out["lost"][0]

    # Test iris-wipe black fade (even when sim_pre=0.81) & white painting fade!
    sensor = PixelOutcomeSensor("sm64", 1, dev)
    try:
        cls_a = torch.zeros(1, 768)
        cls_a[0, 0] = 1.0
        cls_b = torch.zeros(1, 768)
        cls_b[0, 0] = 0.81
        cls_b[0, 1] = float(np.sqrt(1.0 - 0.81**2))
        lums_black = [110, 36, 12, 2, 0, 0, 6, 17, 34, 50]
        fired = []
        for t, lv in enumerate(lums_black):
            fr = np.full((1, 240, 320, 3), lv, dtype=np.uint8)
            cu = cls_a if t < 5 else cls_b
            res = sensor.step(fr, torch.from_numpy(fr), cu, np.array([0.5]), np.array([0.5]), np.array([t == 0]), tracker, out)
            if res["scene_changed"][0]:
                fired.append((t, lv))
        assert fired == [(9, 50)], f"Expected clean post-fade SCENE_CHANGED at (9, 50), got {fired}"

        lums_white = [110, 250, 255, 255, 248, 120]
        fired_w = []
        for t, lv in enumerate(lums_white):
            fr = np.full((1, 240, 320, 3), lv, dtype=np.uint8)
            res = sensor.step(fr, torch.from_numpy(fr), cls_a, np.array([0.5]), np.array([0.5]), np.array([False]), tracker, out)
            if res["scene_changed"][0]:
                fired_w.append((t, lv))
        assert fired_w == [(5, 120)], f"Expected clean post-white-fade SCENE_CHANGED at (5, 120), got {fired_w}"
    finally:
        sensor.close()
