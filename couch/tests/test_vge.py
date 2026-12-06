import numpy as np
import torch

from couch.adapter.base import CELLS
from couch.brain.vge.archive import FrontierArchive
from couch.brain.vge.field import (
    GRID_H,
    GRID_W,
    dense_visual_goal_field,
    extract_keyframe_chain,
    loop_prune_indices,
)
from couch.brain.vge.net import VgeNet, compute_her_loss, make_ema_copy
from couch.brain.vge.replay import (
    StratifiedVisualReplay,
    compute_auto_awr_loss,
    compute_auto_ppo_loss,
    compute_canonical_compile_loss,
)


def test_dense_visual_goal_field_shift_and_arrival():
    torch.manual_seed(0)
    base = torch.randn(1, GRID_H, GRID_W, 64) * 0.2
    landmark = torch.randn(3, 3, 64)
    landmark = landmark / landmark.norm(dim=-1, keepdim=True)

    p_now = base.clone()
    p_goal = torch.randn(1, GRID_H, GRID_W, 64) * 0.2
    p_now[0, 6:9, 13:16] = landmark * 4.0
    p_goal[0, 6:9, 7:10] = landmark * 4.0

    fld, gsum, arr_far, conf_far = dense_visual_goal_field(p_now.view(1, -1, 64), p_goal.view(1, -1, 64))
    _, _, arr_same, _ = dense_visual_goal_field(p_now.view(1, -1, 64), p_now.view(1, -1, 64))
    assert fld.shape == (1, 7, GRID_H, GRID_W)
    assert gsum.shape == (1, 10)
    assert float(arr_same.item()) > 0.99
    assert float(arr_same.item()) > float(arr_far.item()) + 0.1
    assert float(conf_far.item()) < 0.85
    assert float(fld[0, 0, 7, 14]) > 0.80
    assert float(fld[0, 2, 7, 14]) < -0.15


def test_loop_prune_and_adaptive_keyframe_chain():
    rng = np.random.default_rng(1)
    vA = rng.normal(size=64).astype(np.float32)
    vB = rng.normal(size=64).astype(np.float32)
    vC = rng.normal(size=64).astype(np.float32)
    cls_seq = []
    for i in range(60):
        if i < 15 or (30 <= i < 45):
            v = vA + rng.normal(0, 0.05, 64)
        elif i < 30:
            v = vB + rng.normal(0, 0.05, 64)
        else:
            v = vC + rng.normal(0, 0.05, 64)
        cls_seq.append(v)
    cls_arr = np.stack(cls_seq, axis=0)
    kept = loop_prune_indices(cls_arr, sim_thr=0.88, min_gap=10)
    assert all(not (15 <= k < 45) for k in kept), f"Loop not excised: {kept}"
    assert any(k >= 45 for k in kept), f"Destination C missing: {kept}"

    p_seq = torch.randn(60, GRID_H * GRID_W, 32)
    chain = extract_keyframe_chain(p_seq, cls_arr, loop_thr=0.88, conf_overlap_thr=0.62, min_step=6, max_step=12)
    assert len(chain) >= 2 and chain[-1] >= 45


def test_vge_net_return_her_and_auto_grads():
    torch.manual_seed(2)
    net = VgeNet(n_buttons=3, d_dino=768, ch=32, h_dim=64)
    b, t_len = 2, 6
    p_seq = torch.randn(b, t_len, GRID_H * GRID_W, 768) * 0.2
    dep_seq = torch.randn(b, t_len, 4, GRID_H, GRID_W)
    d_now_seq = torch.rand(b, t_len, GRID_H, GRID_W) * 5.0
    p_goal = torch.randn(b, GRID_H * GRID_W, 768) * 0.2
    d_goal = torch.randn(b, GRID_H, GRID_W)
    cells = torch.randint(0, CELLS, (b, t_len))
    held = (torch.rand(b, t_len) > 0.5).float()
    can_hold = torch.ones(b, t_len)
    btns = (torch.rand(b, t_len, 3) > 0.7).float()
    done = torch.zeros(b, t_len, dtype=torch.bool)
    allowed = torch.tensor([True, True, True])

    loss, stats = compute_her_loss(
        net.ret, p_seq, dep_seq, d_now_seq, p_goal, d_goal, cells, held, can_hold, btns, done, allowed
    )
    assert torch.isfinite(loss)
    loss.backward()
    for nm in ("conv.0.weight", "gru.weight_hh", "stick_head.weight", "hold_head.weight", "btn_head.weight"):
        p = dict(net.ret.named_parameters())[nm]
        assert p.grad is not None and float(p.grad.abs().max()) > 1e-6, f"Zero grad on ret.{nm}"
    assert stats["tot"] > 0.0

    # Verify compile + PPO losses give non-zero grads on ALL autonomous VgeNet parameters
    net.zero_grad()
    batch = {
        "p": p_seq,
        "dp": torch.zeros_like(p_seq),
        "cls": torch.randn(b, t_len, 768),
        "dep": dep_seq,
        "prev_act": torch.zeros(b, t_len, 5),
        "cell": cells,
        "held": held,
        "can_hold": can_hold,
        "btn": btns,
        "weight": torch.ones(b),
    }
    lc, stc = compute_canonical_compile_loss(net, batch, allowed)
    assert torch.isfinite(lc) and stc["tot"] > 0.0
    lc.backward()
    for nm in ("conv1.0.weight", "gru.weight_hh", "stick_head.weight", "hold_head.weight", "btn_head.weight"):
        p = dict(net.named_parameters())[nm]
        assert p.grad is not None and float(p.grad.abs().max()) > 1e-6, f"Zero grad on compile.{nm}"

    net.zero_grad()
    roll = dict(batch)
    roll.update(
        {
            "old_logp": torch.full((b, t_len), -3.0),
            "adv": torch.randn(b, t_len),
            "ret_ext": torch.randn(b, t_len),
            "ret_int": torch.randn(b, t_len),
            "done": done,
            "beta": torch.full((b, t_len), 0.2),
            "h0": net.init_hidden(b, p_seq.device),
        }
    )
    lp, _ = compute_auto_ppo_loss(net, roll, allowed)
    assert torch.isfinite(lp)
    lp.backward()
    for nm in ("conv1.0.weight", "gru.weight_hh", "v_ext_head.3.weight", "v_int_head.3.weight"):
        p = dict(net.named_parameters())[nm]
        assert p.grad is not None and float(p.grad.abs().max()) > 1e-6, f"Zero grad on ppo.{nm}"


def test_stratified_replay_zero_forgetting_and_archive_dead_end():
    rng = np.random.default_rng(7)
    rep = StratifiedVisualReplay(max_buckets=8, cap_per_bucket=4, bucket_sim_thr=0.35, chunk_len=6)
    cls_mean = np.zeros(768, dtype=np.float32)

    # Room 1 (Courtyard) vector & Room 2 (Castle Lobby) orthogonal vector
    v_court = rng.normal(size=768).astype(np.float32)
    v_court /= np.linalg.norm(v_court)
    v_lobby = rng.normal(size=768).astype(np.float32)
    v_lobby -= (v_lobby @ v_court) * v_court
    v_lobby /= np.linalg.norm(v_lobby)

    def _add_room(v, n_traj):
        for _ in range(n_traj):
            p = rng.normal(size=(16, GRID_H * GRID_W, 768)).astype(np.float16)
            c = np.tile(v, (16, 1)).astype(np.float16)
            d = np.zeros((16, 4, GRID_H, GRID_W), dtype=np.float16)
            pad = np.zeros((16, 4), dtype=np.uint8)
            stg = np.zeros(16, dtype=bool)
            rep.add_trajectory(p, c, d, pad, stg, cls_mean, quality=1.0, stride=4)

    _add_room(v_court, 2)
    assert rep.stats()["buckets"] == 1
    # Flood Room 2 with 30 trajectories — Courtyard bucket MUST NEVER be evicted!
    _add_room(v_lobby, 30)
    st = rep.stats()
    assert st["buckets"] == 2 and len(rep.buckets[0]) > 0 and len(rep.buckets[1]) == 4

    # Verify FrontierArchive dead-end sector avoidance
    arch = FrontierArchive(torch.device("cpu"), max_entries=16, vlm_url=None)
    p_seq = torch.randn(30, GRID_H * GRID_W, 768)
    d_seq = torch.rand(30, GRID_H, GRID_W)
    cls_seq = np.tile(v_lobby, (30, 1))
    pad_seq = np.zeros((30, 4), dtype=np.uint8)
    fade = np.zeros(30, dtype=bool)
    rgb = np.zeros((64, 64, 3), dtype=np.uint8)
    fid, added = arch.add_or_update(
        p_seq, d_seq, cls_seq, pad_seq, fade, rgb, tier=2, stage_hud=False,
        patch_mean=torch.zeros(768), cls_mean=cls_mean
    )
    assert added and fid is not None
    for _ in range(5):
        arch.record_dead_end(fid, sector=0)
    picks = [arch.pick_explore_sector(fid, rng) for _ in range(40)]
    assert picks.count(0) <= 2, f"Dead-end sector 0 picked too often: {picks.count(0)}"


def test_awr_zero_button_explosion_and_state_roundtrip(tmp_path):
    torch.manual_seed(3)
    net = VgeNet(n_buttons=3, d_dino=768, ch=32, h_dim=64)
    ema = make_ema_copy(net)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3)
    b, t_len = 2, 6
    roll = {
        "p": torch.randn(b, t_len, GRID_H * GRID_W, 768) * 0.2,
        "dp": torch.zeros(b, t_len, GRID_H * GRID_W, 768),
        "cls": torch.randn(b, t_len, 768),
        "dep": torch.randn(b, t_len, 4, GRID_H, GRID_W),
        "prev_act": torch.zeros(b, t_len, 5),
        "cell": torch.randint(0, CELLS, (b, t_len)),
        "held": torch.zeros(b, t_len),
        "can_hold": torch.ones(b, t_len),
        "btn": torch.zeros(b, t_len, 3),  # ZERO button presses under strongly negative hazard rewards!
        "adv": torch.full((b, t_len), -5.0) + torch.randn(b, t_len) * 0.1,
        "ret_ext": torch.full((b, t_len), -3.0),
        "ret_int": torch.zeros(b, t_len),
        "done": torch.zeros(b, t_len, dtype=torch.bool),
        "beta": torch.full((b, t_len), 0.2),
        "h0": net.init_hidden(b, torch.device("cpu")),
    }
    allowed = torch.tensor([True, True, True])
    for _ in range(10):
        opt.zero_grad()
        loss, _ = compute_auto_awr_loss(net, ema, roll, allowed)
        assert torch.isfinite(loss)
        loss.backward()
        opt.step()
    with torch.no_grad():
        out = net.forward_auto(roll["p"][:, 0], roll["dp"][:, 0], roll["cls"][:, 0], roll["dep"][:, 0], roll["h0"])
        p_btn = float(torch.sigmoid(out["btn_logits"]).mean().item())
    assert p_btn < 0.15, f"AWR exploded button probability under negative adv: {p_btn}"

    # Verify archive bridge extraction + save/load roundtrip
    arch = FrontierArchive(torch.device("cpu"), max_entries=8, vlm_url=None)
    p_seq = torch.randn(24, GRID_H * GRID_W, 768)
    d_seq = torch.rand(24, GRID_H, GRID_W)
    cls_seq = np.random.default_rng(0).normal(size=(24, 768)).astype(np.float32)
    full_pad = np.zeros((48, 4), dtype=np.uint8)
    full_pad[10:20, 1] = 1  # recorded jump across transition!
    fade = np.zeros(24, dtype=bool)
    fade[12] = True
    fid, added = arch.add_or_update(
        p_seq, d_seq, cls_seq, full_pad[::2], fade, np.zeros((64, 64, 3), dtype=np.uint8),
        tier=2, stage_hud=False, patch_mean=torch.zeros(768), cls_mean=np.zeros(768, dtype=np.float32),
        full_pad_seq=full_pad, pad_stride=2,
    )
    assert added and fid is not None
    assert any(br is not None for br in arch.entries[fid].chain["bridges"])
    p_arch = tmp_path / "arch.pt"
    arch.save_state(p_arch)
    arch2 = FrontierArchive(torch.device("cpu"), max_entries=8, vlm_url=None)
    arch2.load_state(p_arch)
    assert fid in arch2.entries and len(arch2.entries[fid].chain["bridges"]) == len(arch.entries[fid].chain["bridges"])
