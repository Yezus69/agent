import numpy as np
import torch

from couch.brain.triad.memory import EpisodicWorkingMemory, GRID_H, GRID_W, MODES, PatchTracker
from couch.brain.triad.system1 import (
    TriadNet,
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
